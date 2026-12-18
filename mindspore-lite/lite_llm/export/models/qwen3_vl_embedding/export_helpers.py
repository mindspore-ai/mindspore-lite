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
"""Qwen3-VL embedding export pipeline, geometry and graph contracts."""

from dataclasses import dataclass
import json
import logging
import math
import os
import subprocess

import onnx

from utils.omc_compiler import (
    EXTERNAL_WEIGHT_FILE,
    OmgCompileOptions,
    build_omg_invocation,
    compile_omc,
    resolve_omg,
)
from utils.export_quant import QuantizationConfig
from utils.export_tokenizer import export_tokenizer
from utils.msl_pack import SingleFileMslRequest, build_single_file_msl
from utils.quantization import QuantType, get_quant_preset
from utils.onnx_postprocess import NNRT_NON_KV_INPUTS, validate_io_names

from .config import EmbeddingExportOptions, EmbeddingWeightRequest
from .qwen3_vl_embedding_gguf_loader import build_skeleton_from_gguf as build_qwen3_vl_skeleton

logger = logging.getLogger(__name__)

# GGUF Q4_0 and the embedding pipeline use W4A16 group-32 weights.
GGUF_QUANT = "W4A16"


def embedding_input_shapes(config, max_seq_len):
    """Describe the text graph inputs: dense embeddings, DeepStack rows and KV caches."""
    hidden = config["hidden_size"]
    head = int(config.get("head_dim") or hidden // config["num_heads"])
    parts = ["valid_seq_len:1", "lmhead_idx:1",
             f"rope_cos:1,-1,{head}", f"rope_sin:1,-1,{head}",
             f"inputs_embeds:1,-1,{hidden}", f"attention_mask:1,1,-1,{max_seq_len}"]
    parts += [f"deepstack_embeds_{i}:1,-1,{hidden}" for i in range(config.get("num_deepstack", 0))]
    parts += [f"past_{kind}_{i}:1,{config['num_kv_heads']},{max_seq_len},{head}"
              for i in range(config["num_layers"]) for kind in ("key", "val")]
    return parts


def validate_embedding_contract(model_path, num_layers, num_deepstack):
    """Check Qwen3-VL text graph I/O, including ordered DeepStack and cache tensors."""
    model = onnx.load(model_path)
    inputs = NNRT_NON_KV_INPUTS[:6] + [f"deepstack_embeds_{i}" for i in range(num_deepstack)]
    inputs += [f"past_{kind}_{i}" for i in range(num_layers) for kind in ("key", "val")]
    outputs = ["embedding"] + [f"out_{kind}_{i}" for i in range(num_layers) for kind in ("key", "val")]
    validate_io_names(model, inputs, outputs)
    logger.info("NNRT embedding contract OK: %d inputs / %d outputs", len(inputs), len(outputs))
    return True


def resolve_mmproj(args):
    """Locate the mmproj (vision-tower) GGUF for a qwen3_vl GGUF input.

    Prefers ``--mmproj``; otherwise looks for a sibling ``mmproj*.gguf`` next
    to the text GGUF.
    """
    if args.mmproj:
        if not os.path.isfile(args.mmproj):
            raise ValueError(f"--mmproj not found: {args.mmproj}")
        return args.mmproj
    gguf_dir = os.path.dirname(os.path.abspath(args.model))
    for name in sorted(os.listdir(gguf_dir)):
        if name.startswith("mmproj") and name.endswith(".gguf"):
            return os.path.join(gguf_dir, name)
    raise ValueError(
        "qwen3_vl GGUF export needs the mmproj vision file: pass --mmproj or "
        "place an mmproj*.gguf next to the text GGUF"
    )


def parse_vision_image_size(raw):
    """``"448x448"`` -> (448, 448); ``"256x1024"`` -> (256, 1024) (H x W).

    kirin9030 legality: each side must be a multiple of 64 (even grid dims)
    and H*W <= 576*576 (the measured RunSync task ceiling).
    """
    text = str(raw).strip().lower()
    if "x" not in text:
        raise ValueError(f"--vision-image-size must be HxW (e.g., 448x448): {raw}")
    h, w = text.split("x", 1)
    parsed = (int(h), int(w))
    if parsed[0] <= 0 or parsed[1] <= 0:
        raise ValueError(f"--vision-image-size invalid: {raw}")
    if parsed[0] % 64 or parsed[1] % 64:
        raise ValueError(
            f"--vision-image-size sides must be multiples of 64 on kirin9030 "
            f"(e.g., 256x256 / 448x576): {raw}"
        )
    if parsed[0] * parsed[1] > 576 * 576:
        raise ValueError(
            f"--vision-image-size H*W must stay <= 576*576 on kirin9030 "
            f"(RunSync task ceiling): {raw}"
        )
    return parsed


def compile_vision_omc(onnx_path, n_patches, patch_bytes, omc_path=None, platform="kirin9020",
                       save_external_weights=False):
    """Compile the fixed-grid vision ONNX -> .omc (static single shape).

    The vision graph has one static input ``pixel_values`` of shape
    ``[n_patches, C * temporal_patch_size * P * P]`` and no dynamic dims.
    Returns the .omc path.
    """
    if omc_path is None:
        omc_path = os.path.splitext(onnx_path)[0]
    omg = resolve_omg()
    cmd = build_omg_invocation(omg) + [
        f"--model={onnx_path}",
        "--framework=5",
        f"--output={omc_path}",
        "--target=omc",
        f"--platform={platform}",
        f"--input_shape=pixel_values:{n_patches},{patch_bytes}",
    ]
    if save_external_weights:
        cmd.append("--save_weights_as_external_data=true")
    logger.info("Running omg (vision): %s", " ".join(cmd))
    env = os.environ.copy()
    # Same AscendC kernel-store requirement as the text graph: --platform does
    # not reach the store, SOC_VERSION does (see compile_omc).
    env["SOC_VERSION"] = platform
    subprocess.run(cmd, check=True, env=env)
    if save_external_weights:
        # In external-data mode omg treats --output as a directory and writes
        # <output>/<basename(output)>.omc plus SubGraph_0.weight.
        return os.path.join(omc_path, os.path.basename(omc_path) + ".omc")
    return omc_path + ".omc"


@dataclass
class EmbeddingGraphs:
    """Selected text, vision and embedding-weight artifacts."""
    text: str
    vision: str
    embedding: str


@dataclass
class CompiledEmbedding:
    """Compiled graphs and their optional external-weight files."""
    text: str
    vision: str
    text_weights: str
    vision_weights: str


def _prepare_embedding_graphs(args, work_dir, mt, vision_cfg, mmproj):
    """Inject GGUF weights when needed and select the traced graph artifacts."""
    image_h, image_w = parse_vision_image_size(args.vision_image_size)
    grid_h = image_h // int(vision_cfg["patch_size"])
    grid_w = image_w // int(vision_cfg["patch_size"])
    if mmproj is not None:
        # Random-weight skeletons: replace text Q4 + norms + embedding bin and
        # vision NZF blobs (Q4_0 mmproj passes through, F16/Q8_0 are
        # requantized) with the real GGUF pair contents.
        onnx_path = os.path.join(work_dir, mt["gguf_name"])
        vision_onnx_path = os.path.join(work_dir, mt["vision_gguf_name"])
        embedding_bin = os.path.join(work_dir, "embedding_weight.bin")
        mt["gguf_loader"](
            EmbeddingWeightRequest(
                gguf_path=args.model,
                mmproj_path=mmproj,
                onnx_input_path=os.path.join(work_dir, mt["quant_name"]),
                vision_onnx_input_path=os.path.join(work_dir, mt["vision_quant_name"]),
                onnx_output_path=onnx_path,
                vision_onnx_output_path=vision_onnx_path,
                embedding_weight_save_path=embedding_bin,
                layers=mt["layers"],
                deepstack_visual_indexes=vision_cfg["deepstack_visual_indexes"],
                grid_h=grid_h,
                grid_w=grid_w,
                merge_size=int(vision_cfg["spatial_merge_size"]),
                num_grid_per_side=math.isqrt(int(vision_cfg["num_position_embeddings"])),
            ),
        )
    else:
        # HF path: real weights already live in the traced graph; the exporter
        # produced the quantized skeletons (W4A16 is the always-on format).
        onnx_path = os.path.join(work_dir, mt["quant_name"])
        vision_onnx_path = os.path.join(work_dir, mt["vision_quant_name"])
        embedding_bin = os.path.join(work_dir, "embedding_quant.bin")

    return EmbeddingGraphs(onnx_path, vision_onnx_path, embedding_bin)


def _compile_embedding_vision(args, work_dir, mt, vision_cfg, vision_onnx_path):
    """Compile the vision graph with its static grid and weight policy."""
    image_h, image_w = parse_vision_image_size(args.vision_image_size)
    grid_h = image_h // int(vision_cfg["patch_size"])
    grid_w = image_w // int(vision_cfg["patch_size"])
    use_external_weights = bool(mt.get("external_weights", False))
    patch_bytes = (
        int(vision_cfg.get("in_channels", 3))
        * int(vision_cfg["temporal_patch_size"])
        * int(vision_cfg["patch_size"]) ** 2
    )
    vision_omc_dir = os.path.join(work_dir, "vision_model")
    return compile_vision_omc(
        onnx_path=vision_onnx_path,
        n_patches=grid_h * grid_w,
        patch_bytes=patch_bytes,
        omc_path=vision_omc_dir,
        platform=args.target,
        save_external_weights=use_external_weights,
    )


def _compile_embedding_graphs(args, work_dir, mt, architecture, graphs):
    """Compile both graphs and require their separately stored external weights."""
    # No decode phase: only the prefill chunk gear is compiled.
    # External weights are required on BOTH platforms: kirin9030 rejects a
    # large embedded .omc at Compilation_Build (buffer + file API), while its
    # InitWeights delivery of external blobs is verified working on-device.
    use_external_weights = bool(mt.get("external_weights", False))
    text_omc_dir = os.path.join(work_dir, "model")
    omc_path = compile_omc(
        onnx_path=graphs.text,
        config=architecture,
        max_seq_len=args.max_length,
        chunk_sizes=(args.chunk_size,),
        embedding_quant=GGUF_QUANT,
        options=OmgCompileOptions(
            omc_path=text_omc_dir,
            platform=args.target,
            input_shapes=embedding_input_shapes(architecture, args.max_length),
            save_external_weights=use_external_weights,
        ),
    )
    vision_omc_path = _compile_embedding_vision(args, work_dir, mt, architecture["vision"], graphs.vision)
    vision_omc_dir = os.path.join(work_dir, "vision_model")
    external_weight_path = None
    vision_external_weight_path = None
    if use_external_weights:
        # omg writes <output-dir>/SubGraph_0.weight next to each .omc; the
        # text/vision dirs keep the same-named blobs apart on disk.
        external_weight_path = os.path.join(text_omc_dir, EXTERNAL_WEIGHT_FILE)
        vision_external_weight_path = os.path.join(vision_omc_dir, EXTERNAL_WEIGHT_FILE)
        for weight_path in (external_weight_path, vision_external_weight_path):
            if not os.path.isfile(weight_path):
                raise RuntimeError(f"omg did not produce external weights at {weight_path}")

    return CompiledEmbedding(omc_path, vision_omc_path, external_weight_path, vision_external_weight_path)


def _package_embedding(args, work_dir, mt, architecture, artifacts):
    """Package tokenizer, model artifacts and the embedding runtime contract."""
    graphs, compiled = artifacts
    tokenizer_dir = os.path.join(work_dir, "tokenizer")
    vocab_path = export_tokenizer(
        model_dir=args.model,
        output_dir=tokenizer_dir,
        chat_template=mt["embedding_retrieval_template"],
    )
    policy_path = os.path.join(tokenizer_dir, "generation_policy.json")
    with open(policy_path, encoding="utf-8") as f:
        generation_policy = json.load(f)

    npu_config = {
        "max_length": args.max_length,
        "chunk_size": args.chunk_size,
        "embedding_quant": GGUF_QUANT is not None,
        "scale_gp_size": QuantizationConfig(GGUF_QUANT).group_size or 32,
    }
    # The runtime requires the compact-phase4 marker for W4A16 embedding
    # assets (the same contract applies to generation packages).
    if QuantType.parse(GGUF_QUANT) is QuantType.Q4_0:
        npu_config["q4_0_weight_layout"] = get_quant_preset(QuantType.Q4_0).packing_layout.value

    result = build_single_file_msl(
        SingleFileMslRequest(
            omc_path=compiled.text,
            vocab_path=vocab_path,
            embedding_path=graphs.embedding,
            rope_cos=os.path.join(work_dir, "rope_cos.bin"),
            rope_sin=os.path.join(work_dir, "rope_sin.bin"),
            attention_mask=os.path.join(work_dir, "attention_mask.bin"),
            architecture=architecture,
            npu_config=npu_config,
            generation_policy=generation_policy,
            package_name=os.path.splitext(os.path.basename(args.output))[0],
            output_path=args.output,
            external_weight_path=compiled.text_weights,
            vision_omc_path=compiled.vision,
            vision_external_weight_path=compiled.vision_weights,
            task="embedding",
        )
    )
    logger.info("exported %s", result)
    return result


def run_embedding_pipeline(args, work_dir, mt, model_kind):
    """Dual-graph embedding pipeline: text + vision skeletons -> 2 omc -> .msl."""
    try:
        parse_vision_image_size(args.vision_image_size)
    except ValueError as exc:
        raise ValueError(f"Invalid vision image size: {args.vision_image_size!r}: {exc}") from exc
    skeleton = None
    mmproj = None
    if QuantType.parse(args.quant_type) is not QuantType.Q4_0:
        raise ValueError(
            f"--quant-type {args.quant_type} is not supported for Qwen3-VL embedding; use q4_0 (W4A16)"
        )
    if model_kind == "gguf":
        mmproj = resolve_mmproj(args)
        logger.info("building qwen3_vl skeleton from GGUF metadata (mmproj: %s)", mmproj)
        skeleton, _ = build_qwen3_vl_skeleton(args.model, mmproj)

    mt["exporter"](
        model_dir=args.model,
        output_dir=work_dir,
        skeleton_model=skeleton,
        options=EmbeddingExportOptions(
            max_length=args.max_length,
            chunk_size=args.chunk_size,
            embedding_quant=GGUF_QUANT,
            decoder_quant=GGUF_QUANT,
            model_name=mt["model_name"],
            vision_image_size=args.vision_image_size,
            vision_quant=GGUF_QUANT,
        ),
    )

    with open(os.path.join(work_dir, "architecture.json"), encoding="utf-8") as f:
        architecture = json.load(f)
    # The tokenizer template is pinned into vocab.bin below; the runtime
    # selects system + user wrapping from the qwen3_vl architecture.
    architecture["embedding_instruction"] = "Represent the user's input."
    graphs = _prepare_embedding_graphs(args, work_dir, mt, architecture["vision"], mmproj)
    compiled = _compile_embedding_graphs(args, work_dir, mt, architecture, graphs)
    return _package_embedding(args, work_dir, mt, architecture, (graphs, compiled))
