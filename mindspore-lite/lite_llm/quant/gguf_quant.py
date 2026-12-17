# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Local HF or Q4_0 GGUF -> Q4_0 or Q3_0 GGUF, independent of the export CLI.

Q4_0 supports dense Qwen2/Qwen3 checkpoints. Q3_0 keeps the tied Qwen2
contract (private GGUF type 41) and accepts any size whose config-derived
geometry satisfies the MsQuant3N0Group32 capability limits. Embeddings remain
Q4_0; normalization weights and biases are F32. No importance-based type
promotion.
"""

import argparse
import json
import logging
from importlib import import_module
from pathlib import Path

import numpy as np

# The source tree uses quant; the wheel installs it as mslite_llm_quant.
# Resolve the absolute names under the package that loaded this entry point.
_package_name = __package__ or "mslite_llm_quant"
_generation_policy = import_module(f"{_package_name}.generation_policy")
_q3_0 = import_module(f"{_package_name}.q3_0")

GGUF_GENERATION_CONFIG_KEY = _generation_policy.GGUF_GENERATION_CONFIG_KEY
load_generation_policy = _generation_policy.load_generation_policy
Q3_0_BLOCK_BYTES = _q3_0.BLOCK_BYTES
Q3_0_BLOCK_SIZE = _q3_0.BLOCK_SIZE
decoder_matmul_shapes = _q3_0.decoder_matmul_shapes
quantize_q3_0_blocks = _q3_0.quantize_q3_0_blocks
register_private_q3_0_type = _q3_0.register_private_q3_0_type
validate_q3_0_geometry = _q3_0.validate_q3_0_geometry


def config_geometry(config):
    """Derive the decoder geometry from an HF config, with no size table."""
    fields = ("hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads")
    geometry = {}
    for name in fields:
        value = getattr(config, name, None)
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"HF config {name}={value!r} must be a positive integer")
        geometry[name] = value
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        hidden_size = geometry.get("hidden_size")
        num_heads = geometry.get("num_attention_heads")
        if hidden_size is None or num_heads is None:
            raise ValueError("HF config must define hidden_size and num_attention_heads")
        head_dim, remainder = divmod(hidden_size, num_heads)
        if remainder:
            raise ValueError(f"HF config hidden_size={hidden_size} is not divisible by num_attention_heads={num_heads}")
    geometry["head_dim"] = int(head_dim)
    return geometry


def validate_config(config, quant_type="q4_0"):
    """Validate the HF family and the operator capability, never a model size."""
    if quant_type not in ("q4_0", "q3_0"):
        raise ValueError("quant_type must be q4_0 or q3_0")
    if quant_type == "q4_0":
        if getattr(config, "model_type", None) not in ("qwen2", "qwen3"):
            raise ValueError("q4_0 supports dense Qwen2/Qwen3 HF checkpoints only")
        return
    model_type = getattr(config, "model_type", None)
    if model_type != "qwen2":
        raise ValueError(f"q3_0 supports tied Qwen2 HF checkpoints only; model_type={model_type!r}")
    if not getattr(config, "tie_word_embeddings", False):
        raise ValueError("q3_0 requires tie_word_embeddings=True: the Q4_0 embedding is shared with lm_head")
    validate_q3_0_geometry(config_geometry(config))


def _gguf_name(name):
    """Map supported Qwen2 HF tensor names to their GGUF counterparts."""
    replacements = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
        "model.layers.": "blk.",
        ".self_attn.q_proj.": ".attn_q.",
        ".self_attn.k_proj.": ".attn_k.",
        ".self_attn.v_proj.": ".attn_v.",
        ".self_attn.o_proj.": ".attn_output.",
        ".self_attn.q_norm.": ".attn_q_norm.",
        ".self_attn.k_norm.": ".attn_k_norm.",
        ".mlp.gate_proj.": ".ffn_gate.",
        ".mlp.up_proj.": ".ffn_up.",
        ".mlp.down_proj.": ".ffn_down.",
        ".input_layernorm.": ".attn_norm.",
        ".post_attention_layernorm.": ".ffn_norm.",
    }
    for source, target in replacements.items():
        name = name.replace(source, target)
    return name


def _checkpoint_files(model_dir):
    """Resolve local HF shards, preferring safetensors over pickle checkpoints."""
    root = Path(model_dir).resolve()
    for filename in ("model.safetensors.index.json", "model.safetensors",
                     "pytorch_model.bin.index.json", "pytorch_model.bin"):
        source = root / filename
        if not source.is_file():
            continue
        if filename.endswith(".json"):
            with source.open(encoding="utf-8") as stream:
                names = sorted(set(json.load(stream)["weight_map"].values()))
        else:
            names = [filename]
        paths = [(root / name).resolve() for name in names]
        if not paths or any(not path.is_relative_to(root) or not path.is_file() for path in paths):
            raise ValueError("HF checkpoint index contains missing or out-of-directory shards")
        return paths
    raise ValueError("HF directory must contain safetensors or pytorch_model.bin weights")


def _checkpoint_tensors(model_dir):
    """Read one tensor/shard at a time, without constructing an HF model."""
    import torch
    from safetensors import safe_open

    for path in _checkpoint_files(model_dir):
        if path.suffix == ".safetensors":
            with safe_open(path, framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    yield name, shard.get_tensor(name).to(torch.float32).numpy()
        else:
            shard = torch.load(path, map_location="cpu", weights_only=True)
            for name, tensor in shard.items():
                yield name, tensor.to(torch.float32).numpy()


def _add_tokenizer(writer, config, tokenizer, model_dir):
    """Keep tokenizer vocabulary, merges and generation IDs in the container."""
    from gguf import TokenType

    vocab = tokenizer.get_vocab()
    reverse = {index: token for token, index in vocab.items()}
    tokens = [reverse.get(index, f"[PAD{index}]") for index in range(config.vocab_size)]
    special = set(tokenizer.all_special_tokens)
    added = tokenizer.get_added_vocab()
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen2")
    writer.add_token_list(tokens)
    writer.add_token_types([
        TokenType.CONTROL if token in special else
        TokenType.USER_DEFINED if token in added else TokenType.NORMAL
        for token in tokens
    ])
    with (Path(model_dir) / "tokenizer.json").open(encoding="utf-8") as stream:
        merges = json.load(stream)["model"].get("merges", [])
    writer.add_token_merges([" ".join(merge) if isinstance(merge, list) else merge for merge in merges])
    if tokenizer.bos_token_id is not None:
        writer.add_bos_token_id(tokenizer.bos_token_id)
    writer.add_eos_token_id(tokenizer.eos_token_id)
    policy = load_generation_policy(tokenizer, model_dir)
    writer.add_string(GGUF_GENERATION_CONFIG_KEY, json.dumps({
        "eos_token_id": policy["stop_token_ids"],
        "suppress_tokens": policy["suppress_token_ids"],
    }))
    if tokenizer.pad_token_id is not None:
        writer.add_pad_token_id(tokenizer.pad_token_id)
    writer.add_add_bos_token(bool(getattr(tokenizer, "add_bos_token", False)))
    if tokenizer.chat_template:
        writer.add_chat_template(tokenizer.chat_template)


def _add_metadata(writer, config, tokenizer, model_dir):
    """Record architecture metadata needed for a self-contained skeleton."""
    writer.add_name(Path(model_dir).name)
    writer.add_context_length(config.max_position_embeddings)
    writer.add_embedding_length(config.hidden_size)
    writer.add_block_count(config.num_hidden_layers)
    writer.add_feed_forward_length(config.intermediate_size)
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv(config.num_key_value_heads)
    writer.add_rope_dimension_count(getattr(config, "head_dim", None) or
                                    config.hidden_size // config.num_attention_heads)
    writer.add_rope_freq_base(config.rope_theta)
    writer.add_layer_norm_rms_eps(config.rms_norm_eps)
    # general.file_type is a GGUFFileType, not the private tensor type 41.
    # Omit it for the type-41 extension; each tensor records its true type.
    writer.add_quantization_version(2)
    _add_tokenizer(writer, config, tokenizer, model_dir)


def _add_weights(writer, model_dir, quant_type="q4_0", tie_word_embeddings=True):
    """Write uniformly quantized matrices; Q3 uses a standard Q4 embedding.

    gguf's canonical Q4_0 quantizer emits 32-value / 18-byte blocks. Do not
    promote any projections to Q4_1/Q6_K, including output or large matrices.
    """
    from gguf import GGMLQuantizationType
    from gguf.quants import quantize

    if quant_type not in ("q4_0", "q3_0"):
        raise ValueError("quant_type must be q4_0 or q3_0")
    q3_type = register_private_q3_0_type() if quant_type == "q3_0" else None
    for name, array in _checkpoint_tensors(model_dir):
        name = _gguf_name(name)
        if name == "output.weight" and tie_word_embeddings:
            # Tied lm_head is reconstructed from token_embd by the consumer.
            continue
        if not np.isfinite(array).all():
            raise ValueError(f"HF tensor {name} contains non-finite values")
        if array.ndim == 2:
            if array.shape[1] % Q3_0_BLOCK_SIZE:
                raise ValueError(f"HF tensor {name} requires K divisible by {Q3_0_BLOCK_SIZE}")
            if quant_type == "q4_0" or name == "token_embd.weight":
                data = quantize(np.ascontiguousarray(array), GGMLQuantizationType.Q4_0)
                wire_type = GGMLQuantizationType.Q4_0
            else:
                data = quantize_q3_0_blocks(np.ascontiguousarray(array.T))
                # Keep logical [K,N] dimensions, not a flattened [K*N] tensor.
                data = data.reshape(array.shape[0], array.shape[1] // Q3_0_BLOCK_SIZE * Q3_0_BLOCK_BYTES)
                wire_type = q3_type
            writer.add_tensor(name, data, raw_dtype=wire_type)
        elif array.ndim == 1:
            # llama.cpp --pure keeps normalization weights/biases in F32.
            writer.add_tensor(name, np.ascontiguousarray(array, dtype=np.float32))
        else:
            raise ValueError(f"Unsupported HF tensor {name} with shape {array.shape}")


def _gguf_geometry(reader):
    """Read and validate the Qwen2 decoder dimensions from GGUF metadata."""
    def positive(key):
        field = reader.fields.get(f"qwen2.{key}")
        value = field.contents() if field else None
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"GGUF qwen2.{key} must be a positive integer")
        return value

    arch = reader.fields.get("general.architecture")
    if not arch or arch.contents() != "qwen2":
        raise ValueError("GGUF conversion supports Qwen2 only")
    hidden = positive("embedding_length")
    heads = positive("attention.head_count")
    key_length = reader.fields.get("qwen2.attention.key_length")
    if key_length is None and hidden % heads:
        raise ValueError("GGUF embedding length must be divisible by attention head count")
    geometry = {
        "hidden_size": hidden,
        "intermediate_size": positive("feed_forward_length"),
        "num_attention_heads": heads,
        "num_key_value_heads": positive("attention.head_count_kv"),
        "head_dim": positive("attention.key_length") if key_length is not None else hidden // heads,
    }
    if heads % geometry["num_key_value_heads"]:
        raise ValueError("GGUF attention head count must be divisible by KV head count")
    rope_dim = reader.fields.get("qwen2.rope.dimension_count")
    if rope_dim is not None and rope_dim.contents() != geometry["head_dim"]:
        raise ValueError("GGUF partial RoPE is unsupported: rope dimension must match head dimension")
    vocab_field = reader.fields.get("qwen2.vocab_size")
    tokens = reader.fields.get("tokenizer.ggml.tokens")
    geometry["vocab_size"] = positive("vocab_size") if vocab_field else len(tokens.data) if tokens else None
    validate_q3_0_geometry(geometry)
    return geometry, positive("block_count")


def _validate_gguf_embedding(reader, tensors, geometry):
    """Check the tied output and vocabulary dimensions."""
    import gguf

    embedding = tensors.get("token_embd.weight")
    vocab = geometry["vocab_size"]
    if len(tensors) != len(reader.tensors) or embedding is None:
        raise ValueError("GGUF requires a Q4_0 token embedding matching hidden and vocabulary sizes")
    if embedding.tensor_type != gguf.GGMLQuantizationType.Q4_0 or len(embedding.shape) != 2:
        raise ValueError("GGUF requires a Q4_0 token embedding matching hidden and vocabulary sizes")
    if int(embedding.shape[0]) != geometry["hidden_size"] or int(embedding.shape[1]) <= 0:
        raise ValueError("GGUF requires a Q4_0 token embedding matching hidden and vocabulary sizes")
    if vocab is not None and int(embedding.shape[1]) != vocab:
        raise ValueError("GGUF requires a Q4_0 token embedding matching hidden and vocabulary sizes")
    head = tensors.get("output.weight")
    if head is not None and tuple(head.shape) != tuple(embedding.shape):
        raise ValueError("GGUF output.weight must match the token embedding shape")


def _validate_gguf_vectors(tensors, geometry, layer_count):
    """Check normalization weights and attention projection biases."""
    import gguf

    norms = ["output_norm.weight"]
    norms.extend(f"blk.{layer}.{role}_norm.weight" for layer in range(layer_count) for role in ("attn", "ffn"))
    for name in norms:
        tensor = tensors.get(name)
        if (tensor is None or tuple(tensor.shape) != (geometry["hidden_size"],)
                or tensor.tensor_type not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)):
            raise ValueError(f"GGUF requires compatible normalization tensor {name}")
    shapes = decoder_matmul_shapes(geometry)
    for layer in range(layer_count):
        for role in ("attn_q", "attn_k", "attn_v"):
            _, width = shapes[role]
            name = f"blk.{layer}.{role}.bias"
            tensor = tensors.get(name)
            if (tensor is None or tuple(tensor.shape) != (width,)
                    or tensor.tensor_type not in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16)):
                raise ValueError(f"GGUF requires compatible attention bias {name}")


def _validate_gguf_tensors(reader, geometry, layer_count):
    """Reject missing, mixed-type or incorrectly shaped decoder projections."""
    import gguf

    expected = {
        f"blk.{layer}.{role}.weight": (k_dim, n_dim)
        for layer in range(layer_count)
        for role, (k_dim, n_dim) in decoder_matmul_shapes(geometry).items()
    }
    tensors = {tensor.name: tensor for tensor in reader.tensors}
    _validate_gguf_embedding(reader, tensors, geometry)
    _validate_gguf_vectors(tensors, geometry, layer_count)
    for name in tensors:
        is_projection = name.startswith("blk.") and name.endswith(".weight") and not name.endswith("_norm.weight")
        if is_projection and name not in expected:
            raise ValueError(f"Unsupported GGUF decoder weight {name}")
    for name, shape in expected.items():
        tensor = tensors.get(name)
        if tensor is None or tensor.tensor_type != gguf.GGMLQuantizationType.Q4_0 or tuple(tensor.shape) != shape:
            raise ValueError(f"GGUF decoder weight {name} must be Q4_0 with shape {shape}")
    return expected


class _RawMetadata(bytes):
    """A GGUF metadata value including its original type tag."""


def _copy_gguf_metadata(reader, writer):
    """Copy encoded metadata verbatim, except the stale overall quantization type."""
    for field in reader.fields.values():
        if field.name.startswith("GGUF.") or field.name in ("general.architecture", "general.file_type"):
            continue
        value = _RawMetadata(b"".join(part.tobytes() for part in field.parts[2:]))
        writer.add_key_value(field.name, value, field.types[0])
    writer.data_alignment = reader.alignment


def _write_converted_tensor(writer, tensor, projections, q3_type, dequantize):
    """Write one source tensor, requantizing decoder projections to Q3 or skipping the head."""
    if tensor.name == "output.weight":
        return
    if tensor.name in projections:
        values = dequantize(tensor.data, tensor.tensor_type)
        data = quantize_q3_0_blocks(values.T)
        data = data.reshape(values.shape[0], values.shape[1] // Q3_0_BLOCK_SIZE * Q3_0_BLOCK_BYTES)
        writer.add_tensor(tensor.name, data, raw_dtype=q3_type)
    else:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)


def _convert_gguf(model, output, quant_type):
    """Requantize Q4 decoder rows while retaining the Q4 embedding and metadata."""
    import gguf
    from gguf.quants import dequantize

    class MetadataWriter(gguf.GGUFWriter):
        """Preserve the original metadata representation."""

        def _pack_val(self, val, vtype, add_vtype, sub_type=None):
            if isinstance(val, _RawMetadata):
                return val
            return super()._pack_val(val, vtype, add_vtype, sub_type)

    source, target = Path(model), Path(output)
    if source.resolve() == target.resolve() or (target.exists() and source.samefile(target)):
        raise ValueError("GGUF input and output must be different files")
    if quant_type != "q3_0":
        raise ValueError("GGUF input only supports conversion to q3_0")
    reader = gguf.GGUFReader(source)
    if reader.endianess != gguf.GGUFEndian.LITTLE:
        raise ValueError("GGUF conversion requires little-endian input")
    geometry, layers = _gguf_geometry(reader)
    projections = _validate_gguf_tensors(reader, geometry, layers)
    q3_type = register_private_q3_0_type()
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = MetadataWriter(str(target), "qwen2", use_temp_file=True)
    try:
        _copy_gguf_metadata(reader, writer)
        for tensor in reader.tensors:
            _write_converted_tensor(writer, tensor, projections, q3_type, dequantize)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
    finally:
        writer.close()
    return str(target)


def export_gguf(model_dir, output, quant_type="q4_0"):
    """Write local HF weights or convert an existing Q4_0 GGUF."""
    if Path(model_dir).is_file():
        return _convert_gguf(model_dir, output, quant_type)

    import gguf
    from transformers import AutoConfig, AutoTokenizer

    if not Path(model_dir).is_dir():
        raise ValueError("--model must name a local HF model directory")
    config = AutoConfig.from_pretrained(model_dir, trust_remote_code=False, local_files_only=True)
    validate_config(config, quant_type)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False, local_files_only=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(output), config.model_type, use_temp_file=True)
    try:
        _add_metadata(writer, config, tokenizer, model_dir)
        _add_weights(writer, model_dir, quant_type, getattr(config, "tie_word_embeddings", False))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=True)
    finally:
        writer.close()
    return str(output)


def build_parser():
    """Build the standalone quantization CLI."""
    parser = argparse.ArgumentParser(
        prog="mslite-llm-quantize-gguf",
        description="Quantize a local HF model or Q4_0 GGUF to Q4_0/Q3_0 (no DDK required).",
        epilog="Q4_0: dense Qwen2/Qwen3 HF. Q3_0: Qwen2 (private GGUF type 41).",
    )
    parser.add_argument("--model", required=True, help="Local HF model directory or Q4_0 GGUF file")
    parser.add_argument("--output", required=True, help="Output GGUF path")
    parser.add_argument("--quant-type", choices=("q4_0", "q3_0"), default="q4_0",
                        help="Matrix quantization (default: q4_0); Q3 embedding stays Q4_0")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    return parser


def main(argv=None):
    """Console entry point; upstream quantization only, never .omc/.msl export."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    result = export_gguf(args.model, args.output, args.quant_type)
    logging.getLogger(__name__).info("wrote %s", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
