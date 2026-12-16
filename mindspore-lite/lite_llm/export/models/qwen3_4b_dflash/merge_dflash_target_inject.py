# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the MIT License.
"""Wire lowered DFlash v6 target/features into injection before OMG compilation.

Consumes the quantized ONNX graphs with inplace cache operators, not OMC files.
The result must be compiled for seq=block_size and chunk before packaging.
External tensors are linked/copied without loading the model's weights into RAM.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import onnx
from onnx import compose

if __package__:
    from .dflash_norm import lower_encoder_norm
else:
    from dflash_norm import lower_encoder_norm


def tensors(graph):
    """Enumerate external tensor storage in the supported flat graph format."""
    if graph.sparse_initializer:
        raise ValueError("sparse initializers are not supported")
    yield from graph.initializer
    for node in graph.node:
        for attr in node.attribute:
            if attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS):
                raise ValueError("expected lowered flat target/inject graphs")
            if attr.type == onnx.AttributeProto.TENSOR:
                yield attr.t
            if attr.type == onnx.AttributeProto.TENSORS:
                yield from attr.tensors


def relocate(model, source, destination, prefix):
    """Retain offsets/lengths while making every external blob self-contained."""
    copied = {}
    for tensor in tensors(model.graph):
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        location = next((item for item in tensor.external_data if item.key == "location"), None)
        if location is None:
            raise ValueError(f"external tensor {tensor.name} has no location")
        original = (source.parent / location.value).resolve(strict=True)
        if not original.is_relative_to(source.parent.resolve()) or not original.is_file():
            raise ValueError("external data must be a file within the source graph directory")
        if original not in copied:
            relative = Path(prefix) / f"weights_{len(copied)}.bin"
            output = destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(original, output)
            except OSError:
                shutil.copyfile(original, output)
            copied[original] = relative.as_posix()
        location.value = copied[original]


def rename(graph, aliases):
    """Replace tensor names, including graph ports and shape annotations."""
    for node in graph.node:
        for names in (node.input, node.output):
            for index, name in enumerate(names):
                names[index] = aliases.get(name, name)
    for value in (*graph.input, *graph.output, *graph.value_info, *graph.initializer):
        value.name = aliases.get(value.name, value.name)


def _validate_abi(target, inject):
    """Reject local functions or mismatched IR and opset versions."""
    if target.functions or inject.functions or target.ir_version != inject.ir_version:
        raise ValueError("expected matching IR versions without local functions")
    versions = {entry.domain: entry.version for entry in target.opset_import}
    for entry in inject.opset_import:
        if entry.domain in versions and versions[entry.domain] != entry.version:
            raise ValueError(f"opset mismatch for {entry.domain}")


def _validate_ports(target, inject, config):
    """Require the lowered target and injection ports in compiled order."""
    if [port.name for port in target.graph.output] != ["logits", "target_features"]:
        raise ValueError("target must expose logits/features with cache outputs already lowered")
    expected_target = ["valid_seq_len", "lmhead_idx", "rope_cos", "rope_sin", "inputs_embeds",
                       "attention_mask", "embedding_weight", "embedding_scale"]
    expected_target += [f"past_{kind}_{i}" for i in range(config["num_target_layers"]) for kind in ("key", "val")]
    if [port.name for port in target.graph.input] != expected_target:
        raise ValueError("unexpected target input order")
    expected = ["features", "rope_cos", "rope_sin", "cache_position"]
    expected += [f"past_{kind}_{i}" for i in range(config["num_layers"]) for kind in ("key", "val")]
    if [port.name for port in inject.graph.input] != expected:
        raise ValueError("unexpected injection input order")
    outputs = [f"inject_q_{i}" for i in range(config["num_layers"])]
    if [port.name for port in inject.graph.output] != outputs:
        raise ValueError("injection must retain every cache-write completion output")


def _validate_connections(target, inject):
    """Check dtype, rank and static shapes of the merged injection boundary."""
    target_ports = {port.name: port for port in (*target.graph.input, *target.graph.output)}
    links = {"features": "target_features", "rope_cos": "rope_cos", "rope_sin": "rope_sin",
             "cache_position": "valid_seq_len"}
    for port in inject.graph.input[:4]:
        target_name = links.get(port.name)
        target_port = target_ports.get(target_name) if target_name else None
        if target_port is None:
            raise ValueError(f"unexpected injection input: {port.name}")
        left = port.type.tensor_type
        right = target_port.type.tensor_type
        if left.elem_type != right.elem_type or len(left.shape.dim) != len(right.shape.dim):
            raise ValueError(f"incompatible connection: {port.name}")
        for lhs, rhs in zip(left.shape.dim, right.shape.dim):
            if lhs.HasField("dim_value") and rhs.HasField("dim_value") and lhs.dim_value != rhs.dim_value:
                raise ValueError(f"incompatible connection shape: {port.name}")


def _validate_cache_capacity(target, inject, config):
    """Require physical cache dimensions to match the packaged capacity."""
    for graph in (target.graph, inject.graph):
        for port in graph.input:
            axis = 3 if port.name == "attention_mask" else 2 if port.name.startswith("past_") else None
            if axis is None:
                continue
            dims = port.type.tensor_type.shape.dim
            if len(dims) <= axis or dims[axis].dim_value != config["max_length"]:
                raise ValueError(f"physical cache capacity mismatch: {port.name}")


def validate(target, inject, config):
    """Reject ABI or opset differences before writing any output files."""
    _validate_abi(target, inject)
    _validate_ports(target, inject, config)
    _validate_connections(target, inject)
    _validate_cache_capacity(target, inject, config)
    # Fully traverse now so unsupported nested graphs fail before relocation.
    list(tensors(target.graph))
    list(tensors(inject.graph))


def set_sequence_axes(graph):
    """Correlate every sequence port, including statically traced chunk axes."""
    axes = {"lmhead_idx": 0, "rope_cos": 1, "rope_sin": 1, "inputs_embeds": 1,
            "attention_mask": 2, "logits": 1, "target_features": 1}
    axes.update({port.name: 2 for port in graph.output if port.name.startswith("inject_q_")})
    for port in (*graph.input, *graph.output, *graph.value_info):
        if port.name in axes:
            dimensions = port.type.tensor_type.shape.dim
            if axes[port.name] >= len(dimensions):
                raise ValueError(f"missing sequence axis: {port.name}")
            dimensions[axes[port.name]].dim_param = "seq"


def compiler_shapes(graph, gears):
    """Describe correlated sequence gears for the merged graph's actual ports."""
    shapes = []
    dynamic_count = 0
    for port in graph.input:
        dims = []
        for dim in port.type.tensor_type.shape.dim:
            if dim.HasField("dim_value"):
                dims.append(str(dim.dim_value))
            else:
                dims.append("-1")
                dynamic_count += 1
        shapes.append(port.name + ":" + ",".join(dims))
    return {"input_shape": ";".join(shapes),
            "dynamic_dims": ";".join(",".join([str(gear)] * dynamic_count) for gear in gears)}


def merge(target_path, inject_path, config_path, output, chunk):
    """Export one NPU graph with target KV followed by distinct draft KV inputs."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["version"] != 6 or config["quantization"] != "s16s4" or config["cache_layout"] != "NZ":
        raise ValueError("expected DFlash v6 S16S4 NZ source graphs")
    if chunk <= 0 or config["max_length"] % chunk or config["max_length"] % config["block_size"]:
        raise ValueError("physical cache capacity must be divisible by chunk and block sizes")
    target = onnx.load(target_path, load_external_data=False)
    inject = onnx.load(inject_path, load_external_data=False)
    validate(target, inject, config)
    output.mkdir(parents=True, exist_ok=False)
    relocate(target, target_path, output, "target_weights")
    relocate(inject, inject_path, output, "inject_weights")
    normalized = lower_encoder_norm(inject.graph, output)
    inject = compose.add_prefix(inject, "inject/")
    aliases = {"inject/features": "target_features", "inject/rope_cos": "rope_cos",
               "inject/rope_sin": "rope_sin", "inject/cache_position": "valid_seq_len"}
    aliases.update({f"inject/past_{kind}_{i}": f"draft_past_{kind}_{i}"
                    for i in range(config["num_layers"]) for kind in ("key", "val")})
    aliases.update({f"inject/inject_q_{i}": f"inject_q_{i}" for i in range(config["num_layers"])})
    rename(inject.graph, aliases)
    target.graph.node.extend(inject.graph.node)
    target.graph.initializer.extend(inject.graph.initializer)
    # Source annotations describe the traced chunk (often 64), not every gear.
    # Let OMG infer intermediates from each selected set of input dimensions.
    del target.graph.value_info[:]
    target.graph.input.extend(inject.graph.input[4:])
    features = onnx.ValueInfoProto()
    features.CopyFrom(target.graph.output[1])
    target.graph.value_info.append(features)
    del target.graph.output[1:]
    target.graph.output.extend(inject.graph.output)
    set_sequence_axes(target.graph)
    known = {entry.domain for entry in target.opset_import}
    target.opset_import.extend(entry for entry in inject.opset_import if entry.domain not in known)
    path = output / "target_inject.onnx"
    onnx.save_model(target, path)
    onnx.checker.check_model(str(path))
    metadata = {"kind": "dflash_target_inject", "config": config, "chunk": chunk,
                "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "lowered_encoder_norms": normalized,
                "inputs": [port.name for port in target.graph.input],
                "outputs": [port.name for port in target.graph.output],
                "sequence_gears": sorted({config["block_size"], chunk})}
    metadata.update(compiler_shapes(target.graph, metadata["sequence_gears"]))
    (output / "merge.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return path


def main():
    """Merge sources; compilation remains an explicit subsequent export step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-onnx", type=Path, required=True)
    parser.add_argument("--inject-onnx", type=Path, required=True)
    parser.add_argument("--draft-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=64)
    args = parser.parse_args()
    print(merge(args.target_onnx, args.inject_onnx, args.draft_config, args.output_dir, args.chunk))


if __name__ == "__main__":
    main()
