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
"""One-click LLM -> single-file ``.msl`` exporter (qwen2_5 / qwen3 / qwen3_vl_embedding).

Orchestrates the internal pipeline modules (all internal API, no CLI):

    models/qwen2_5/qwen2_5_exporter.py     Qwen2.5 (any size) HF/GGUF -> ONNX skeleton
    models/qwen2_5/qwen2_5_gguf_loader.py  Qwen2.5 GGUF Q4_0/Q3_0 raw weight injection
    models/qwen3/qwen3_exporter.py         Qwen3 dense HF/GGUF -> ONNX skeleton
    models/qwen3/qwen3_gguf_loader.py      Qwen3 dense GGUF Q4_0 raw weight injection
    models/qwen3_vl_embedding/qwen3_vl_embedding_exporter.py
                                           Qwen3-VL-Embedding-2B HF -> dual ONNX (text + vision)
    models/qwen3_vl_embedding/qwen3_vl_embedding_gguf_loader.py
                                           Qwen3-VL GGUF pair (LLM + mmproj) weight injection
    utils/omc_compiler.py                  DDK omg -> .omc (unconditional)
    utils/export_tokenizer.py              tokenizer -> vocab.bin + policy (含 chat template IR)
    utils/export_quant.py                  quant configs + weight packing + graph quantization
    utils/msl_pack.py                      artifacts -> single-file .msl (v1) + pack/unpack

Interface (see ``README.md`` in this directory):

    mslite-llm-export --target TARGET --model MODEL --output OUTPUT [options]

Preconditions (documented in README): ``pip install -r ../requirements.txt``,
CANN DDK sourced (omg resolved from ``DDK_PATH``, Ms* ops installed).
The final .msl is produced by the bundled Python ``msl_pack`` (no external
packing tool).
"""

import argparse
import copy
import importlib.util
import json
import logging
import os
import shutil
import sys
import tempfile

# Register the export-tree top-level packages by content so ``models.*``,
# ``utils.*``, and ``lora.*`` resolve without mutating sys.path. Unconditional registration
# mirrors the previous sys.path.insert(0, export_dir) bootstrap: the source
# tree wins over any installed copy.
_PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))


def _bootstrap_package(name):
    """Register an export-tree top-level package without touching sys.path."""
    pkg_dir = os.path.join(_PACKAGE_ROOT, name)
    spec = importlib.util.spec_from_file_location(name, os.path.join(pkg_dir, "__init__.py"),
                                                  submodule_search_locations=[pkg_dir])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


_bootstrap_package("models")
_bootstrap_package("utils")
_bootstrap_package("lora")

# pylint: disable=wrong-import-position  # packages bootstrapped above, not via sys.path
from models.qwen2_5.qwen2_5_exporter import (  # noqa: E402
    QWEN2_5_NEUTRAL_NAMES, export_qwen2_5, resolve_qwen2_5_artifact_names, validate_qwen2_5_source_layers,
)
from models.qwen2_5.qwen2_5_gguf_loader import gguf_loader as qwen2_5_gguf_loader  # noqa: E402
from models.qwen3.qwen3_exporter import Qwen3Onnx, export_qwen3  # noqa: E402
from models.qwen3.qwen3_gguf_loader import gguf_loader as qwen3_gguf_loader  # noqa: E402
from models.minicpm.minicpm_exporter import export_minicpm  # noqa: E402
from models.minicpm.minicpm_gguf_loader import gguf_loader as minicpm_gguf_loader  # noqa: E402
from models.qwen3_vl_embedding.qwen3_vl_embedding_exporter import (  # noqa: E402
    export_qwen3_vl_embedding,
)
from models.qwen3_vl_embedding.qwen3_vl_embedding_gguf_loader import (  # noqa: E402
    gguf_loader as qwen3_vl_pair_loader,
)
from models.qwen3_vl_embedding.export_helpers import (  # noqa: E402
    run_embedding_pipeline,
)
from utils.omc_compiler import EXTERNAL_WEIGHT_FILE, compile_omc, resolve_omg  # noqa: E402
from utils.msl_pack import SingleFileMslRequest, build_single_file_msl  # noqa: E402
from utils.onnx_postprocess import append_sample_node  # noqa: E402
from utils.quantization import (  # noqa: E402
    EXPORT_QUANT_TYPES, EmbeddingFormat, QuantType, get_quant_preset, quant_support_skip_lmhead,
)
from utils.export_tokenizer import export_tokenizer  # noqa: E402
from utils.gguf_mapping import detect_gguf_quantization, open_gguf_reader  # noqa: E402

logger = logging.getLogger(__name__)

SUPPORTED_TARGETS = ("kirin9020", "kirin9030")

# Model metadata architecture -> MODEL_TYPES key.  Both the HF ``model_type``
# ("qwen3_vl") and the llama.cpp GGUF arch ("qwen3vl") route to the embedding
# model (dual graph: text decoder + vision tower).
MODEL_TYPE_BY_ARCH = {
    "qwen2": "qwen2_5",
    "qwen3": "qwen3",
    "minicpm": "minicpm",
    "qwen3_vl": "qwen3_vl_embedding",
    "qwen3vl": "qwen3_vl_embedding",
}

# Pinned ChatML template for the Qwen2.5 / Qwen3 template family.
# Real HF/GGUF tokenizer metadata carries the full tool-call Jinja template,
# which is deliberately outside the v1 restricted-IR subset ({% if tools %}
# folds to false, no implicit system injection, no tool branches).  The v1
# runtime interprets exactly this IR, so the template is pinned at export time
# instead of being taken verbatim from model metadata.
QWEN_CHAT_TEMPLATE = (
    "{%- if tools %}\n"
    "    {{- '<|im_start|>system\\n' }}\n"
    "{%- endif %}\n"
    "{%- for message in messages %}\n"
    "    {{- '<|im_start|>' + message['role'] + '\\n' + message['content'] + "
    "'<|im_end|>' + '\\n' }}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n' }}\n"
    "{%- endif %}\n"
)

# NNRT omg dynamic-dims decode gear (prefill gear is ``args.chunk_size``).
DECODE_GEAR = 1

# Per-model-type pipeline knobs.
MODEL_TYPES = {
    "qwen2_5": {
        "exporter": export_qwen2_5,
        "gguf_loader": qwen2_5_gguf_loader,
        "layers": None,
        "onnx_name": QWEN2_5_NEUTRAL_NAMES["onnx_name"],
        "quant_name": QWEN2_5_NEUTRAL_NAMES["quant_name"],
        "gguf_name": QWEN2_5_NEUTRAL_NAMES["gguf_name"],
        "model_name": QWEN2_5_NEUTRAL_NAMES["model_name"],
        "resolve_names": resolve_qwen2_5_artifact_names,
        "validate_source": validate_qwen2_5_source_layers,
        "quant_types": (QuantType.Q4_0, QuantType.Q3_0),
        # Keep the compact NZF decoder payload outside the executable OMC.
        # Both resources remain bundled in the single-file .msl package.
        "external_weights": True,
    },
    "qwen3": {
        "exporter": export_qwen3,
        "gguf_loader": qwen3_gguf_loader,
        "layers": Qwen3Onnx.SUPPORTED_LAYER_COUNTS,
        "external_weights": True,
        "quant_types": (QuantType.Q4_0, QuantType.S16S4),
        "onnx_name": "qwen3.onnx",
        "quant_name": "qwen3_quant.onnx",
        "gguf_name": "qwen3_gguf.onnx",
        "model_name": "qwen3",
    },
    "minicpm": {
        "exporter": export_minicpm,
        "gguf_loader": minicpm_gguf_loader,
        "layers": 40,
        "quant_types": (QuantType.Q4_0,),
        "onnx_name": "minicpm_2b.onnx",
        "quant_name": "minicpm_2b_quant.onnx",
        "gguf_name": "minicpm_2b_gguf.onnx",
        "model_name": "minicpm-2b",
        # MiniCPM uses the <用户>/<AI> turn format, not ChatML — the Qwen
        # template must not be reused.  Restricted to the v1 IR subset
        # (message loop + add_generation_prompt) like QWEN_CHAT_TEMPLATE.
        "chat_template": (
            "{%- for message in messages %}\n"
            "    {%- if message['role'] == 'user' %}\n"
            "        {{- '<用户>' + message['content'] + '<AI>' }}\n"
            "    {%- else %}\n"
            "        {{- message['content'] }}\n"
            "    {%- endif %}\n"
            "{%- endfor %}\n"
            "{%- if add_generation_prompt %}\n"
            "    {{- '' }}\n"
            "{%- endif %}\n"
        ),
    },
    "qwen3_vl_embedding": {
        "exporter": export_qwen3_vl_embedding,
        "gguf_loader": qwen3_vl_pair_loader,
        "layers": 28,
        "onnx_name": "qwen3_vl_embed_text.onnx",
        "quant_name": "qwen3_vl_embed_text_quant.onnx",
        "gguf_name": "qwen3_vl_embed_text_gguf.onnx",
        "vision_onnx_name": "qwen3_vl_embed_vision.onnx",
        "vision_quant_name": "qwen3_vl_embed_vision_quant.onnx",
        "vision_gguf_name": "qwen3_vl_embed_vision_gguf.onnx",
        "model_name": "qwen3-vl-embedding-2b",
        "task": "embedding",
        # Dual ~1GB omcs embed their weights in SubGraph_0.weight blobs so
        # each .omc file stays small (fed to NNRT via the buffer API).
        "external_weights": True,
        # The technical report pools the end-of-text token after the assistant header.
        "embedding_retrieval_template": (
            "{%- for message in messages %}"
            "{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
            "{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n<|endoftext|>' }}{%- endif %}"
        ),
    },
}


def detect_model_kind(model):
    """Return ``"gguf"`` or ``"hf"`` based on the ``--model`` argument."""
    if os.path.isfile(model):
        if model.endswith(".gguf"):
            return "gguf"
        raise ValueError(f"--model is a file but not a .gguf: {model}")
    if os.path.isdir(model):
        return "hf"
    raise ValueError(f"--model does not exist: {model}")


def detect_model_type(model):
    """Detect the MODEL_TYPES key from model metadata (config.json / GGUF).

    A None layer whitelist allows any size; family validate_source hooks can
    cross-check the detected count against the weight source.
    """
    if os.path.isfile(model) and model.endswith(".gguf"):
        reader = open_gguf_reader(model)
        try:
            arch = reader.fields["general.architecture"].parts[-1].tobytes().decode("utf-8")
            layers = int(reader.fields[f"{arch}.block_count"].parts[-1].item())
        except KeyError as exc:
            raise ValueError(f"GGUF metadata missing required field: {exc}") from exc
    else:
        with open(os.path.join(model, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        arch = config.get("model_type")
        # Multimodal configs nest the text decoder's layer count (the validated
        # skeleton dimension for the NNRT text graph).
        layers = config.get("num_hidden_layers")
        if layers is None and isinstance(config.get("text_config"), dict):
            layers = config["text_config"].get("num_hidden_layers")
        if arch is None or layers is None:
            raise ValueError("HF config.json missing model_type or num_hidden_layers")

    key = MODEL_TYPE_BY_ARCH.get(arch)
    if key is None:
        raise ValueError(f"unsupported model architecture: {arch}")
    allowed = MODEL_TYPES[key]["layers"]
    if allowed is not None and not isinstance(allowed, (tuple, list)):
        allowed = (allowed,)
    layers = int(layers)
    if allowed is not None and layers not in allowed:
        raise ValueError(
            f"unsupported model size: {arch} with {layers} layers "
            f"(supported: {list(allowed)})"
        )
    return key, layers


def validate_s16s4_source(model, layers):
    """Require original F16/BF16 projections; reject second-order quantization."""
    if not os.path.isfile(model) or not model.endswith(".gguf"):
        return
    from gguf import GGMLQuantizationType, GGUFReader

    suffixes = (
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    )
    tensors = {tensor.name: tensor for tensor in GGUFReader(model).tensors}
    invalid = []
    for layer in range(layers):
        for suffix in suffixes:
            name = f"blk.{layer}.{suffix}.weight"
            tensor = tensors.get(name)
            if tensor is None:
                invalid.append(name + ":missing")
            elif tensor.tensor_type not in (GGMLQuantizationType.F16, GGMLQuantizationType.BF16):
                invalid.append(f"{name}:{tensor.tensor_type}")
    if invalid:
        raise ValueError(
            "S16S4 requires original F16/BF16 decoder projections; "
            f"invalid tensors: {', '.join(invalid[:8])}"
        )


ARTIFACT_NAME_KEYS = ("onnx_name", "quant_name", "gguf_name", "model_name")


def _apply_resolved_names(model_type, mt, resolve_names, model_path):
    """Validate family artifact names before applying them to the pipeline."""
    try:
        names = resolve_names(model_path)
    except Exception as exc:
        raise ValueError(f"model type {model_type}: resolve_names hook failed: {exc}") from exc
    if not isinstance(names, dict):
        raise ValueError(f"model type {model_type}: resolve_names returned {type(names).__name__}, expected dict")
    missing = sorted(set(ARTIFACT_NAME_KEYS) - names.keys())
    unexpected = sorted(names.keys() - set(ARTIFACT_NAME_KEYS), key=str)
    if missing or unexpected:
        raise ValueError(f"model type {model_type}: resolve_names missing={missing}, unexpected={unexpected}")
    for key in ARTIFACT_NAME_KEYS:
        if not isinstance(names[key], str) or not names[key]:
            raise ValueError(f"model type {model_type}: resolve_names invalid value for {key}")
    return dict(mt, **names)



def _base_lora_manifest(args, export_config):
    """Return base-package LoRA KV, omitting group_size from MSL metadata."""
    if not getattr(args, "input_lora_meta", None):
        return None
    lora_cfg = dict(export_config.get("lora") or {})
    lora_cfg.pop("group_size", None)
    lora_cfg["present"] = True
    lora_cfg["input_name"] = "lora_weights"
    return lora_cfg


def _base_lora_id(args):
    """Return lora_id as the SHA-256 of the exact shared meta file bytes."""
    if not getattr(args, "input_lora_meta", None):
        return None
    from lora.lora_layout import lora_id_from_meta_bytes, load_lora_meta_bytes
    payload = load_lora_meta_bytes(args.input_lora_meta)[1]
    return lora_id_from_meta_bytes(payload)


def _packed_lora_total_bytes(args, export_config):
    """Return lora_weights bytes when --input-lora-meta was requested."""
    if not getattr(args, "input_lora_meta", None):
        return None
    lora_cfg = export_config.get("lora") or {}
    if lora_cfg.get("total_bytes") is None:
        raise ValueError("LoRA export is missing lora_weights total_bytes")
    return int(lora_cfg["total_bytes"])


def run_pipeline(args, work_dir):
    """Execute the full export pipeline inside ``work_dir``. Returns the .msl path."""
    if getattr(args, "input_lora_meta", None) and args.target != "kirin9030":
        raise ValueError("--input-lora-meta requires kirin9030: MsLoraA/MsLoraB are not available on this target")
    if getattr(args, "input_lora_meta", None):
        if args.chunk_size not in (1, 64, 128):
            raise ValueError("LoRA --chunk-size must be 1, 64, or 128")
        from lora.lora_pack import _validate_distinct_paths
        _validate_distinct_paths((args.input_lora_meta, args.output))
    model_kind = detect_model_kind(args.model)
    model_type, model_layers = detect_model_type(args.model)
    logger.info("model kind: %s (%s), type: %s layers: %d", model_kind, args.model, model_type, model_layers)
    mt = MODEL_TYPES[model_type]
    if getattr(args, "input_lora_meta", None):
        if model_type != "qwen2_5":
            raise ValueError("--input-lora-meta is only supported for Qwen2.5 in this prototype")
        from lora.lora_layout import load_lora_meta_bytes
        _, payload = load_lora_meta_bytes(args.input_lora_meta)
        args = copy.copy(args)
        with tempfile.NamedTemporaryFile(prefix=".lora_meta_", suffix=".json", dir=work_dir, delete=False) as snapshot:
            snapshot.write(payload)
            args.input_lora_meta = snapshot.name
    validate_source = mt.get("validate_source")
    if validate_source:
        validate_source(args.model, model_layers)
    resolve_names = mt.get("resolve_names")
    if resolve_names:
        mt = _apply_resolved_names(model_type, mt, resolve_names, args.model)
    use_external_weights = bool(mt.get("external_weights", False))

    if mt.get("task") == "embedding":
        if getattr(args, "backend_sampling", False):
            raise RuntimeError("--backend-sampling applies to generation models only; "
                               "embedding models have no sampling stage")
        return run_embedding_pipeline(args, work_dir, mt, model_kind)

    # ── Step 1: skeleton export (HF/GGUF -> ONNX + assets) ────────────────
    quant_type = QuantType(args.quant_type)
    if quant_type not in EXPORT_QUANT_TYPES:
        raise ValueError(f"unsupported quant_type: {quant_type}; choose from {list(EXPORT_QUANT_TYPES)}")
    if quant_type not in mt["quant_types"]:
        raise ValueError(f"quant_type {quant_type.value} is not supported by {model_type}; "
                         f"supported: {[supported.value for supported in mt['quant_types']]}")
    preset = get_quant_preset(quant_type)
    preset.validate_target(args.target)
    embedding_quant = QuantType.Q4_0 if quant_type is QuantType.Q3_0 else quant_type
    embedding_preset = get_quant_preset(embedding_quant)
    if model_kind == "gguf" and model_type == "qwen2_5":
        decoder, _ = detect_gguf_quantization(open_gguf_reader(args.model))
        if decoder != quant_type:
            raise ValueError(f"GGUF decoder uses {decoder}; select --quant-type {decoder}")
    if quant_type is QuantType.S16S4:
        validate_s16s4_source(args.model, model_layers)

    logger.info("export quantization: %s, group size: %d", quant_type, preset.group_size)
    exporter_kwargs = {}
    if getattr(args, "input_lora_meta", None):
        exporter_kwargs["lora_meta"] = args.input_lora_meta
    export_config_path = mt["exporter"](
        model_dir=args.model,
        output_dir=work_dir,
        max_length=args.max_length,
        chunk_size=args.chunk_size,
        embedding_quant=embedding_quant,
        decoder_quant=quant_type,
        layers=model_layers,
        model_name=mt["model_name"],
        onnx_name=mt["onnx_name"],
        **exporter_kwargs,
    )
    with open(export_config_path, encoding="utf-8") as stream:
        export_config = json.load(stream)
    onnx_path = os.path.join(work_dir, mt["quant_name"])
    if not os.path.exists(onnx_path):
        raise RuntimeError(f"expected {quant_type} model not produced: {onnx_path}")
    embedding_bin = os.path.join(work_dir, "embedding_quant.bin")
    if quant_type in (QuantType.Q4_0, QuantType.Q3_0) and model_kind == "gguf":
        # Preserve original GGUF blocks and scales instead of requantizing them.
        quant_onnx = onnx_path
        onnx_path = os.path.join(work_dir, mt["gguf_name"])
        embedding_bin = os.path.join(work_dir, "embedding_weight.bin")
        mt["gguf_loader"](
            gguf_path=args.model,
            onnx_input_path=quant_onnx,
            onnx_output_path=onnx_path,
            embedding_weight_save_path=embedding_bin,
            layers=model_layers,
            embedding_quantize_config=QuantType.Q4_0,
            decoder_quantize_config=quant_type,
        )

    arch_path = os.path.join(work_dir, "architecture.json")
    with open(arch_path, encoding="utf-8") as f:
        architecture = json.load(f)
    if getattr(args, "input_lora_meta", None):
        from utils.onnx_postprocess import validate_contract
        validate_contract(
            onnx_path,
            int(architecture["num_layers"]),
            embedding_quant_method=embedding_quant,
            embedding_format=export_config["npu"].get("embedding_format", embedding_preset.embedding_format),
            inplace_cache=True,
            has_lora=True,
        )

    # ── Step 1b: backend sampling (optional, default off) ─────────────────
    backend_sampling = bool(getattr(args, "backend_sampling", False))
    if backend_sampling:
        append_sample_node(onnx_path, max_new_tokens=args.max_length)

    # ── Step 2: omg compile (ONNX -> .omc, unconditional) ─────────────────

    omc_path = compile_omc(
        onnx_path=onnx_path,
        config=architecture,
        max_seq_len=args.max_length,
        chunk_sizes=(DECODE_GEAR, args.chunk_size),  # decode=1 / prefill=chunk_size
        embedding_quant=embedding_quant,
        omc_path=os.path.join(work_dir, "model"),
        platform=args.target,
        save_external_weights=use_external_weights,
        lora_total_bytes=_packed_lora_total_bytes(args, export_config),
        backend_sampling=backend_sampling,
    )

    # ── Step 3: tokenizer -> vocab.bin ────────────────────────────────────
    # Chat template is pinned per model type (Qwen: canonical ChatML IR;
    # MiniCPM: its own turn format).  Real GGUF metadata templates
    # (tool-call Jinja) are outside the v1 IR subset.
    tokenizer_dir = os.path.join(work_dir, "tokenizer")
    vocab_path = export_tokenizer(
        model_dir=args.model,
        output_dir=tokenizer_dir,
        chat_template=mt.get("chat_template", QWEN_CHAT_TEMPLATE),
    )
    policy_path = os.path.join(tokenizer_dir, "generation_policy.json")
    with open(policy_path, encoding="utf-8") as f:
        generation_policy = json.load(f)

    # ── Step 4: package into single-file .msl ─────────────────────────────
    package_name = os.path.splitext(os.path.basename(args.output))[0]
    # Runtime architecture policies use the canonical family, independent of the package name.
    architecture["name"] = mt["model_name"]
    npu_config = {
        "max_length": args.max_length,
        "chunk_size": args.chunk_size,
        "embedding_quant": embedding_quant is not None,
        # Group size and runtime layout follow the selected quantization.
        "scale_gp_size": embedding_preset.group_size,
        "embedding_format": (export_config["npu"].get("embedding_format", embedding_preset.embedding_format)
                             if embedding_quant is not None else EmbeddingFormat.FP16),
    }
    if quant_support_skip_lmhead(embedding_quant):
        # S16S4/Q4_0 graphs swap the tied lm_head to their LM head shell op.
        npu_config["skip_lmhead"] = True
    if embedding_quant == QuantType.Q4_0:
        npu_config["q4_0_weight_layout"] = embedding_preset.packing_layout.value
    if backend_sampling:
        # Off exports omit the key entirely (manifest readers default off).
        npu_config["backend_sampling"] = True
    external_weight_path = None
    if use_external_weights:
        external_weight_path = os.path.join(os.path.dirname(omc_path), EXTERNAL_WEIGHT_FILE)
        if not os.path.isfile(external_weight_path):
            raise RuntimeError(f"omg did not produce external weights at {external_weight_path}")

    result = build_single_file_msl(
        SingleFileMslRequest(
            omc_path=omc_path,
            vocab_path=vocab_path,
            embedding_path=embedding_bin,
            rope_cos=os.path.join(work_dir, "rope_cos.bin"),
            rope_sin=os.path.join(work_dir, "rope_sin.bin"),
            attention_mask=os.path.join(work_dir, "attention_mask.bin"),
            architecture=architecture,
            npu_config=npu_config,
            generation_policy=generation_policy,
            package_name=package_name,
            output_path=args.output,
            external_weight_path=external_weight_path,
            lora=_base_lora_manifest(args, export_config),
            package_kind="base_model" if getattr(args, "input_lora_meta", None) else None,
            lora_id=_base_lora_id(args),
            lora_meta_path=args.input_lora_meta if getattr(args, "input_lora_meta", None) else None,
        )
    )
    logger.info("exported %s", result)
    return result


def _parse_quant_type(value):
    """Accept canonical quantization names and supported precision aliases."""
    try:
        return QuantType(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid quantization {value!r}; use q3_0 for 3-bit") from exc


def build_parser():
    """Build the CLI argument parser for mslite-llm-export."""
    parser = argparse.ArgumentParser(
        prog="mslite-llm-export",
        description="One-click LLM (Qwen2.5 / dense Qwen3 / Qwen3-VL-Embedding-2B, "
                    "GGUF or HF) -> single-file .msl",
    )
    parser.add_argument("--target", default="kirin9020",
                        help=f"Deployment chip (default: kirin9020), one of {list(SUPPORTED_TARGETS)}")
    parser.add_argument("--model", default=None, help="Base-model GGUF file (.gguf) or HF model directory")
    parser.add_argument("--output", required=True, help="Output .msl path")
    parser.add_argument("--quant-type", "--quant_type", dest="quant_type",
                        type=_parse_quant_type, choices=EXPORT_QUANT_TYPES,
                        default=QuantType.Q4_0.value,
                        help="Decoder quantization (default: q4_0); q3_0 keeps Q4 embedding/head")
    parser.add_argument("--max-length", type=int, default=1024,
                        help="Max sequence length (default: 1024)")
    parser.add_argument("--chunk-size", type=int, default=64, help="Prefill chunk size (default: 64)")
    parser.add_argument("--vision-image-size", default="256x256",
                        help="HxW, e.g. 256x256."
                             "Must be 64-aligned and H*W <= 576*576, NPU limits.")
    parser.add_argument("--mmproj", default=None,
                        help="mmproj (vision-tower) GGUF for "
                             "GGUF export; auto-detected as a sibling mmproj*.gguf when omitted")
    parser.add_argument("--keep-artifacts", action="store_true", help="Retain ONNX and OMC for verification")
    parser.add_argument("--backend-sampling", "--backend_sampling", dest="backend_sampling",
                        action="store_true",
                        help="Append the fused in-graph MsSample node so decode returns token_id "
                             "directly (default: off, host sampling)")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")
    parser.add_argument("--lora", default=None,
                        help="LoRA adapter GGUF to pack into a LoRA .msl (mutually exclusive with --model)")
    parser.add_argument("--output-lora-meta", default=None,
                        help="Write the shared lora_meta.json layout produced by --lora")
    parser.add_argument("--input-lora-meta", default=None,
                        help="Canonical lora_meta.json layout. Required to compile a LoRA branch into a "
                             "base model; optional when exporting a LoRA package to verify a layout")
    return parser


def _infer_ddk_root(omg_path, target):
    """Walk up from the omg binary to the DDK root (has ``tools/platform/<target>``)."""
    d = os.path.dirname(os.path.abspath(omg_path))
    for _ in range(6):
        if os.path.isdir(os.path.join(d, "tools", "platform", target)):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            return None
        d = parent
    return None


def _log_ddk_env(target):
    """Log DDK / omg environment facts early so misconfiguration fails fast.

    ``omg`` dlopens the DDK platform libraries (``libai_npucore_itf.so``) and
    the Ms* custom op library (``libcustom_op.so``) only at the final compile
    step; when the DDK env was not sourced those dirs are missing from
    LD_LIBRARY_PATH and the failure surfaces minutes after the export started.
    Printing them up front lets a developer confirm the setup before the slow
    pipeline runs. omg is resolved relative to ``DDK_PATH``, not assumed to be
    on PATH.
    """
    omg = None
    omg_error = ""
    try:
        omg = resolve_omg()
    except (RuntimeError, FileNotFoundError) as exc:
        omg_error = str(exc)
    logger.info("DDK environment (target=%s):", target)
    logger.info("  DDK_PATH=%s", os.environ.get("DDK_PATH") or "(not set)")
    logger.info("  ASCEND_HOME_PATH=%s", os.environ.get("ASCEND_HOME_PATH") or "(not set)")
    logger.info("  omg=%s", omg or "(not resolved from DDK_PATH)")
    logger.info("  LD_LIBRARY_PATH=%s", os.environ.get("LD_LIBRARY_PATH") or "(not set)")
    if omg is None:
        logger.warning(
            "omg not resolved from DDK_PATH: %s; source the DDK env first "
            "(e.g. `source $DDK/tools/tools_ascendc/set_ascendc_env.sh`)",
            omg_error,
        )
        return

    ddk_root = _infer_ddk_root(omg, target)
    if ddk_root is None:
        logger.warning("  (could not infer DDK root from omg location)")
        return
    logger.info("  inferred DDK root: %s", ddk_root)

    platform = os.path.join(ddk_root, "tools", "platform", target)
    checks = [
        ("runtime", os.path.join(platform, "lib64"), "libai_npucore_itf.so"),
        ("custom ops", os.path.join(platform, "lib64"), "libcustom_op.so"),
        (
            "custom ops tiling",
            os.path.join(platform, "customize", "op_impl", "ai_core", "tbe", "op_tiling"),
            "libcustom_op.so",
        ),
    ]
    ldl = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    missing = []
    for label, lib_dir, lib_name in checks:
        lib = os.path.join(lib_dir, lib_name)
        ok = os.path.isfile(lib) and lib_dir in ldl
        missing.append(not ok)
        if ok:
            logger.info("  [OK] %s %s (%s)", label, lib_name, lib)
        else:
            hint = "file absent" if not os.path.isfile(lib) else "dir not in LD_LIBRARY_PATH"
            logger.warning("  [MISSING] %s %s (%s)", label, lib_name, hint)

    if any(missing):
        logger.warning(
            "DDK libraries not fully available: source the DDK env before exporting, "
            "e.g. `source $DDK/tools/tools_ascendc/set_ascendc_env.sh`"
        )


def main(argv=None):
    """CLI entry point: validate args, run the export pipeline, report the .msl path."""
    args = build_parser().parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.target not in SUPPORTED_TARGETS:
        raise ValueError(f"--target {args.target} not supported; choose from {list(SUPPORTED_TARGETS)}")
    if bool(args.lora) == bool(args.model):
        raise ValueError("specify exactly one of --lora or --model")
    if args.lora:
        if not os.path.isfile(args.lora):
            raise ValueError(f"--lora file not found: {args.lora}")
        if args.input_lora_meta and not os.path.isfile(args.input_lora_meta):
            raise ValueError(f"--input-lora-meta file not found: {args.input_lora_meta}")
        from lora.lora_pack import export_lora_package
        export_lora_package(
            args.lora,
            args.output,
            output_meta=args.output_lora_meta,
            ref_meta_path=args.input_lora_meta,
        )
        logger.info("exported LoRA package %s", args.output)
        return 0
    if args.output_lora_meta:
        raise ValueError("--output-lora-meta requires --lora")
    get_quant_preset(args.quant_type).validate_target(args.target)
    if args.input_lora_meta and not os.path.isfile(args.input_lora_meta):
        raise ValueError(f"--input-lora-meta file not found: {args.input_lora_meta}")
    if args.input_lora_meta:
        from lora.lora_pack import _validate_distinct_paths
        _validate_distinct_paths((args.input_lora_meta, args.output))
        if args.chunk_size not in (1, 64, 128):
            raise ValueError("LoRA --chunk-size must be 1, 64, or 128")
    if args.max_length <= 0:
        raise ValueError("--max-length must be positive")
    if args.max_length % args.chunk_size != 0:
        logger.warning(
            "--max-length (%d) is not a multiple of --chunk-size (%d); the prefill "
            "tail chunk will be padded. Prefer a multiple for optimal NPU throughput.",
            args.max_length,
            args.chunk_size,
        )

    # Fail fast on DDK misconfiguration: omg only errors at the final compile
    # step, minutes after the export started.
    _log_ddk_env(args.target)

    output_dir = os.path.dirname(os.path.abspath(args.output)) or "."
    os.makedirs(output_dir, exist_ok=True)

    work_dir = tempfile.mkdtemp(prefix=".msl_export_", dir=output_dir)
    try:
        result = run_pipeline(args, work_dir)
        logger.info("%s", result)
        return 0
    finally:
        # Intermediate artifacts (ONNX / .omc / assets) are scratch; the .msl
        # is self-contained.  Remove the work dir to keep the tree clean.
        if args.keep_artifacts:
            logger.info("Retained export artifacts: %s", work_dir)
        else:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
