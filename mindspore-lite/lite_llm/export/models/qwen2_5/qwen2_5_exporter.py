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
"""Qwen2.5 ONNX exporter for the mslite-llm NNRT (Kirin NPU) runtime.

Geometry (layers, hidden/intermediate size, head counts, head_dim, vocabulary,
tied embeddings) is derived from config.json or GGUF metadata; no size-related
hyper-parameter is hard-coded. Only operator capability constraints
(MsAttention alignment, weight-quantization grouping) restrict supported
shapes, and each is a named constant below.

Ported from ``mindspore-lite-llm/llm_converter/qwen2.5/qwen_2_5_exporter.py``
and adapted to the graph I/O contract consumed by the mslite-llm NNRT executor
(``lite_llm/src/backend/nnrt/models/single_graph_decoder.cc``):

    inputs:  [valid_seq_len, lmhead_idx, rope_cos, rope_sin, inputs_embeds,
              attention_mask, embedding_weight] + past_key_i/past_val_i (per layer)
    outputs: [logits]   (past_key_i/past_val_i are writable inputs updated in place)

Contract differences vs the reference exporter:

* ``kvcache_mask`` input removed.  KV update happens inside the fused
  ``MsTransRopeScatterNDUpdate`` operator at ``pos=valid_seq_len``.
* ``embedding_weight`` (tied lm_head weight) is inserted as a graph input at
  index 6 by ``apply_shared_weight`` (see ``utils/quant/quantize.py``), which
  matches the executor's 7-input shape check.
* Fused inference ops (same contract as Qwen3): ``MsTransRopeScatterNDUpdate``
  performs BSND->BNSD, RoPE and the in-place packed-NZ cache update and returns
  only ``rope_q``; ``MsAttention`` fuses scores + mask + softmax + value.  The
  graph exposes ``logits`` as its sole output and keeps ``past_key_i`` /
  ``past_val_i`` as writable inputs.  ``MsRmsNorm`` / ``MsAddRmsNorm`` (post-
  export fusion) and the quantization ops are unchanged.

External step (not part of this package): compile the exported ONNX to a
Kirin ``.omc`` offline model, e.g. with ``omg --model=... --framework=5
--target=omc --platform=kirinx90 --dynamic_dims="128;1"`` (see
``export_omc_chunked.py`` in the sibling converter for the exact
``--input_shape`` string).
"""

import json
import logging
import os
import re
from glob import glob
from typing import Optional

import numpy as np
import onnx
import torch
from onnxslim import slim
from torch.onnx import OperatorExportTypes
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from mslite_llm_quant.q3_0 import (
    decoder_matmul_shapes, register_private_q3_0_type, validate_q3_0_geometry,
)
from lora.apply_lora import apply_lora_file
from lora.lora_layout import END_TO_END_RANK, LORA_WEIGHTS_INPUT, load_lora_meta
from utils.onnx_postprocess import (
    _save_onnx,
    duplicate_shared_initializers,
    fuse_add_rmsnorm,
    validate_contract,
)
from utils.export_quant import LiteTurboConfig, ModelConfig, QuantizationConfig
from utils.export_quant import (
    apply_quant,
    apply_shared_weight,
    EmbeddingAsset,
)

from utils.quantization import QuantType

from .qwen2_5_wrapper import Qwen2NnrtWrapper, resolve_head_dim

logger = logging.getLogger(__name__)

DEVICE = "cpu"

# Operator capability constraints (named constants, never model sizes).
# MsAttention cache/tile alignment (same values as ``qwen3_exporter.py:75-76``).
ATTENTION_CACHE_ALIGNMENT = 64
ATTENTION_TILE_ALIGNMENT = 16
# Weight-quantization capability: Q4_0/Q3_0 group the reduction axis by 32 and
# need the output axis fractal-aligned; s16s4 blocks the reduction axis by 512.
QUANT_GROUP_SIZE = 32
QUANT_OUTPUT_ALIGNMENT = 16
S16S4_K_ALIGNMENT = 512
dtype = torch.float16


def _preserve_gguf_bias_slots(model):
    """Keep bias Add nodes until their real GGUF values are injected.

    Transformers initializes projection biases to zero in a metadata-only
    skeleton. Simplification would remove those Add nodes, making later weight
    injection impossible. Nonzero placeholders preserve the graph slots; the
    GGUF loader must replace every bias, including real all-zero bias tensors.
    """
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(".bias"):
                parameter.fill_(1)


def validate_qwen2_5_geometry(config) -> dict:
    """Validate config-derived geometry against the supported attention contract."""
    model_type = getattr(config, "model_type", None)
    if model_type != "qwen2":
        raise ValueError(f"model_type={model_type!r}, expected qwen2")
    fields = ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
              "num_key_value_heads", "vocab_size", "max_position_embeddings")
    geometry = {name: getattr(config, name, None) for name in fields}
    for name, value in geometry.items():
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name}={value!r} must be a positive integer")
    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        if geometry["hidden_size"] % geometry["num_attention_heads"]:
            raise ValueError(f"hidden_size={geometry['hidden_size']} is not divisible by "
                             f"num_attention_heads={geometry['num_attention_heads']}")
        head_dim = geometry["hidden_size"] // geometry["num_attention_heads"]
    if not isinstance(head_dim, int) or isinstance(head_dim, bool) or head_dim <= 0:
        raise ValueError(f"head_dim={head_dim!r} must be a positive integer")
    if geometry["num_attention_heads"] % geometry["num_key_value_heads"]:
        raise ValueError(f"num_attention_heads={geometry['num_attention_heads']} is not divisible by "
                         f"num_key_value_heads={geometry['num_key_value_heads']}")
    if head_dim % ATTENTION_TILE_ALIGNMENT:
        raise ValueError(f"head_dim={head_dim} must be divisible by "
                         f"{ATTENTION_TILE_ALIGNMENT} (ATTENTION_TILE_ALIGNMENT)")
    geometry["head_dim"] = head_dim
    return geometry


def validate_attention_shapes(max_seq_len, chunk_size, head_dim):
    """Validate MsAttention cache and prefill/decode alignment."""
    if max_seq_len <= 0 or max_seq_len % ATTENTION_CACHE_ALIGNMENT:
        raise ValueError(f"max_seq_len={max_seq_len} must be positive and divisible by {ATTENTION_CACHE_ALIGNMENT}")
    if head_dim <= 0 or head_dim % ATTENTION_TILE_ALIGNMENT:
        raise ValueError(f"head_dim={head_dim} must be positive and divisible by {ATTENTION_TILE_ALIGNMENT}")
    if chunk_size <= 0 or chunk_size > max_seq_len or (chunk_size != 1 and chunk_size % ATTENTION_TILE_ALIGNMENT):
        raise ValueError(f"chunk_size={chunk_size} must fit max_seq_len={max_seq_len} and be 1 or divisible by 16")


def validate_quant_capability(geometry, quant_type):
    """Validate every quantized decoder matmul against operator capability.

    ``geometry`` comes from config.json / GGUF metadata (see
    ``validate_qwen2_5_geometry``); only operator capability is checked here, so
    any model size whose derived dimensions satisfy the constraints is allowed.
    Errors name the tensor role, the actual K/N and the required divisor.
    """
    if quant_type is None:
        return
    quant_type = QuantType.parse(quant_type)
    if quant_type is QuantType.Q3_0:
        validate_q3_0_geometry(geometry)
        return
    if quant_type is QuantType.Q4_0:
        k_align, n_align = QUANT_GROUP_SIZE, QUANT_OUTPUT_ALIGNMENT
        k_name, n_name = "QUANT_GROUP_SIZE", "QUANT_OUTPUT_ALIGNMENT"
    elif quant_type is QuantType.S16S4:
        k_align, n_align = S16S4_K_ALIGNMENT, QUANT_OUTPUT_ALIGNMENT
        k_name, n_name = "S16S4_K_ALIGNMENT", "QUANT_OUTPUT_ALIGNMENT"
    else:
        raise ValueError(f"decoder quantization {quant_type} is not supported for qwen2.5; "
                         f"supported: {[QuantType.Q4_0.value, QuantType.Q3_0.value]}")
    for role, k_dim, n_dim in decoder_matmul_shapes(geometry):
        if k_dim % k_align:
            raise ValueError(f"quant_type {quant_type.value}: {role}.weight K={k_dim} must be divisible by "
                             f"{k_align} ({k_name}); derived from hidden_size="
                             f"{geometry['hidden_size']} / intermediate_size={geometry['intermediate_size']}")
        if n_dim % n_align:
            raise ValueError(f"quant_type {quant_type.value}: {role}.weight N={n_dim} must be divisible by "
                             f"{n_align} ({n_name}); derived from hidden_size="
                             f"{geometry['hidden_size']} / intermediate_size={geometry['intermediate_size']}")


def _canonical_model_scale(label) -> Optional[str]:
    """Normalize an exact model size tag such as 0.5B or 1.5B, or return None."""
    if not isinstance(label, str):
        return None
    match = re.fullmatch(r"(\d+(?:\.\d+)?)[bB]", label.strip())
    return match.group(1) + "b" if match else None


def qwen2_5_artifact_stem(label) -> str:
    """Convert a model size tag to the historical ONNX filename stem."""
    normalized = _canonical_model_scale(label)
    if normalized is None:
        raise ValueError(f"invalid model size: {label!r}")
    size = normalized[:-1].replace(".", "b") if "." in normalized else normalized
    return f"qwen2_5_{size}"


QWEN2_5_NEUTRAL_NAMES = {"onnx_name": "qwen2_5.onnx", "quant_name": "qwen2_5_quant.onnx",
                         "gguf_name": "qwen2_5_gguf.onnx", "model_name": "qwen2.5"}


def resolve_qwen2_5_artifact_names(model_path) -> dict:
    """Resolve names from GGUF metadata or the source path name."""
    label = None
    if os.path.isfile(model_path) and str(model_path).endswith(".gguf"):
        from gguf import GGUFReader

        field = GGUFReader(model_path).fields.get("general.size_label")
        try:
            label = _canonical_model_scale(field.parts[-1].tobytes().decode("utf-8")) if field else None
        except (AttributeError, IndexError, UnicodeDecodeError):
            label = None
    if not label:
        basename = os.path.basename(os.path.normpath(model_path))
        if basename.endswith(".gguf") and os.path.isfile(model_path):
            basename = basename[:-5]
        match = re.search(r"(?<![\w.])(\d+(?:\.\d+)?)[bB](?![\w.])", basename)
        label = _canonical_model_scale(match.group()) if match else None
    if not label:
        logger.warning("Cannot determine model size for %s; using neutral names", model_path)
        return dict(QWEN2_5_NEUTRAL_NAMES)
    stem = qwen2_5_artifact_stem(label)
    return {"onnx_name": f"{stem}.onnx", "quant_name": f"{stem}_quant.onnx",
            "gguf_name": f"{stem}_gguf.onnx", "model_name": f"qwen2.5-{label}"}


def validate_qwen2_5_source_layers(model_path, layers):
    """Cross-check layers against GGUF, a safetensors index or all safetensors headers.

    Raise ValueError if no supported source exists or the layer indices do not match.
    """
    if os.path.isfile(model_path) and str(model_path).endswith(".gguf"):
        from gguf import GGUFReader

        names = (tensor.name for tensor in GGUFReader(model_path).tensors)
        pattern = r"^blk\.(\d+)\."
    else:
        index_path = os.path.join(model_path, "model.safetensors.index.json")
        if os.path.isfile(index_path):
            with open(index_path, encoding="utf-8") as stream:
                names = json.load(stream)["weight_map"]
        else:
            files = sorted(glob(os.path.join(model_path, "*.safetensors")))
            if not files:
                raise ValueError(f"cannot determine weight layer count for {model_path}: expected GGUF, "
                                 "model.safetensors.index.json or *.safetensors")
            from safetensors import safe_open

            names = []
            for path in files:
                with safe_open(path, framework="numpy") as stream:
                    names.extend(stream.keys())
        pattern = r"^model\.layers\.(\d+)\."
    matches = (re.match(pattern, name) for name in names)
    found = {int(match.group(1)) for match in matches if match}
    expected = set(range(layers))
    if found != expected:
        missing = sorted(expected - found)[:8]
        extra = sorted(found - expected)[:8]
        raise ValueError(f"config layers={layers}, weight layers={len(found)}, "
                         f"missing indices={missing}, extra indices={extra}")


# ─────────────────────────────────────────────────────────────────────────────
# Part 3: exporter
# ─────────────────────────────────────────────────────────────────────────────


class Qwen2Onnx:
    """Export config-derived Qwen2.5 geometry subject to MsAttention constraints."""

    def __init__(self):
        self.model = None
        self.config = None
        self.tokenizer = None
        self.num_layers = 0
        self.hidden_size = 0
        self.num_kv_heads = 0
        self.model_name = "qwen2.5"

    def load(self, model_path, layers=None):
        """Load in fp16 and validate the size selected by the model config.

        Only an explicit ``layers`` overrides the HF config layer count.

        GGUF payloads are injected after quantization; loading/dequantizing the
        full checkpoint via transformers is unnecessary and cannot handle the
        private Q3_0 wire type. No second HF model/config is involved.
        """
        is_gguf = os.path.isfile(model_path) and model_path.endswith(".gguf")
        if is_gguf:
            from gguf import GGUFReader
            from transformers.modeling_gguf_pytorch_utils import load_gguf_checkpoint

            register_private_q3_0_type()
            metadata = load_gguf_checkpoint(model_path, return_tensors=False)["config"]
            self.config = AutoConfig.for_model(**metadata)
            key_length = GGUFReader(model_path).fields.get("qwen2.attention.key_length")
            if key_length is not None:
                self.config.head_dim = int(key_length.contents())
            self.config.tie_word_embeddings = True
            validate_qwen2_5_geometry(self.config)
            self.model = AutoModelForCausalLM.from_config(self.config, torch_dtype=dtype, attn_implementation="eager")
            if key_length is not None:
                attention = self.model.model.layers[0].self_attn
                expected_q = self.config.num_attention_heads * self.config.head_dim
                expected_kv = self.config.num_key_value_heads * self.config.head_dim
                if (attention.head_dim != self.config.head_dim or attention.q_proj.out_features != expected_q
                        or attention.k_proj.out_features != expected_kv or attention.v_proj.out_features != expected_kv
                        or attention.o_proj.in_features != expected_q):
                    raise ValueError("Installed Transformers cannot construct the GGUF attention head dimension")
            _preserve_gguf_bias_slots(self.model)
        else:
            self.config = AutoConfig.from_pretrained(model_path)
            if layers is not None:
                self.config.num_hidden_layers = layers
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                config=self.config,
                device_map=DEVICE,
                dtype=dtype,
                attn_implementation="eager",
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        if is_gguf and layers is not None and layers != self.config.num_hidden_layers:
            raise ValueError(f"requested layers={layers}, GGUF config layers={self.config.num_hidden_layers}")
        validate_qwen2_5_geometry(self.config)
        self.model = self.model.eval()

        self.num_layers = self.model.config.num_hidden_layers
        self.hidden_size = self.model.config.hidden_size
        self.num_kv_heads = self.model.config.num_key_value_heads
        logger.info("model loaded: %s", model_path)

    def export(self, model_path, max_seq_len=1024, chunk_size=128):
        """Trace the logits-only graph; KV caches are updated in place."""
        # Same resolution rule as ``Qwen2OpSet`` so the traced rope/cache shapes and
        # the operator attribute cannot drift when the config sets ``head_dim`` explicitly.
        head_dim = resolve_head_dim(self.model.config)
        validate_attention_shapes(max_seq_len, chunk_size, head_dim)
        if max_seq_len > self.model.config.max_position_embeddings:
            raise ValueError(f"max_seq_len={max_seq_len} exceeds "
                             f"max_position_embeddings={self.model.config.max_position_embeddings}")

        input_names = [
            "valid_seq_len",
            "lmhead_idx",
            "rope_cos",
            "rope_sin",
            "inputs_embeds",
            "attention_mask",
        ]
        kv_names = [(f"past_key_{i}", f"past_val_{i}") for i in range(self.num_layers)]
        kv_names = [name for kv in kv_names for name in kv]
        input_names = input_names + kv_names
        out_kv_names = [(f"out_key_{i}", f"out_val_{i}") for i in range(self.num_layers)]
        out_kv_names = [name for kv in out_kv_names for name in kv]

        valid_seq_len = torch.tensor([0], dtype=torch.int32).to(DEVICE)
        lmhead_idx = torch.tensor([0], dtype=torch.int32).to(DEVICE)

        rope_cos = torch.zeros((1, chunk_size, head_dim), device=DEVICE, dtype=dtype)
        rope_sin = torch.zeros((1, chunk_size, head_dim), device=DEVICE, dtype=dtype)

        past_key_or_value = torch.zeros(
            (1, self.num_kv_heads, max_seq_len, head_dim), device=DEVICE, dtype=dtype
        )
        past_key_values = [[past_key_or_value] * 2] * self.num_layers

        inputs_embeds = torch.zeros((1, chunk_size, self.hidden_size), device=DEVICE, dtype=dtype)
        attention_mask = torch.zeros(1, 1, chunk_size, max_seq_len, dtype=dtype)

        inputs = (
            None,  # input_ids (not an input: embedding lookup is CPU-side)
            valid_seq_len,
            lmhead_idx,
            rope_cos,
            rope_sin,
            inputs_embeds,
            attention_mask,
            past_key_values,
        )
        # Trace the NNRT wrapper (Ms* ops + submodule refs) instead of the HF
        # model — the wrapper's forward emits ``custom::`` ONNX nodes directly,
        # so no transformers monkey-patch is needed.
        wrapper = Qwen2NnrtWrapper(self.model, self.config)
        # The fused cache op is inference-only and rejects grad-carrying inputs;
        # eval() does not disable autograd and the legacy exporter traces with
        # grad enabled, so disable grad at the export boundary.
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                inputs,
                model_path,
                input_names=input_names,
                do_constant_folding=True,
                output_names=["logits", *out_kv_names],
                opset_version=18,
                operator_export_type=OperatorExportTypes.ONNX_FALLTHROUGH,
                dynamo=False,  # legacy TorchScript exporter: required for Ms* custom symbolic ops
            )

        # MsTransRopeScatterNDUpdate writes past_key_i/past_val_i in place, so the
        # KV outputs returned by the wrapper only alias those writable inputs.
        # Drop them before slimming/quantizing: the NNRT runtime reuses the input
        # buffers and expects logits as the sole graph output.
        traced = onnx.load(model_path)
        traced_outputs = [out.name for out in traced.graph.output]
        expected_outputs = ["logits", *out_kv_names]
        if traced_outputs != expected_outputs:
            raise ValueError(
                f"traced graph outputs {traced_outputs} do not match the expected "
                f"logits + per-layer KV aliases {expected_outputs}; refusing to drop outputs"
            )
        del traced.graph.output[1:]
        _save_onnx(traced, model_path)

        new_model = slim(model_path, skip_fusion_patterns=["FusionGemm"])
        _save_onnx(new_model, model_path)

        fuse_add_rmsnorm(model_path, model_path)

        new_model = onnx.load(model_path)
        duplicate_shared_initializers(new_model)
        _save_onnx(new_model, model_path)
        logger.info("Export + slim + add-rmsnorm fusion done: %s", model_path)

    def embedding_weight_save(self, embedding_weight_save_path, embedding_asset: EmbeddingAsset):
        """Save the shared graph payload without repeating quantization."""
        embedding_asset.save(embedding_weight_save_path)
        logger.info("Saved embedding weight to %s", embedding_weight_save_path)

    def rope_sin_cos_save(self, cos_path, sin_path, seq_len):
        """Save the RoPE cos/sin constants (fp16, [seq_len, head_dim] flattened).

        RoPE lives on ``Qwen2Model.rotary_emb``; forward takes position_ids and
        returns [batch, seq_len, head_dim].
        """
        input_embed = torch.rand(1, seq_len, self.hidden_size, dtype=torch.float16).to(DEVICE)
        position_ids = torch.arange(0, seq_len).unsqueeze(0)

        rotary_layer = self.model.model.rotary_emb
        rope_cos, rope_sin = rotary_layer(input_embed, position_ids)
        rope_cos = rope_cos[0]
        rope_sin = rope_sin[0]

        rope_cos = rope_cos.detach().numpy().astype(np.float16)
        rope_sin = rope_sin.detach().numpy().astype(np.float16)

        rope_cos.flatten().tofile(cos_path)
        rope_sin.flatten().tofile(sin_path)
        logger.info("Saved rope cos/sin to %s / %s", cos_path, sin_path)

    @staticmethod
    def attention_mask_save(attention_mask_path, max_seq_len):
        """Save the causal attention mask (fp16, [1,1,max_seq_len,max_seq_len])."""
        mask = torch.full((max_seq_len, max_seq_len), torch.finfo(dtype).min)
        mask_cond = torch.arange(mask.size(-1))
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        mask = mask.to(dtype)
        attention_mask = mask[None, None, :, :].expand(1, 1, max_seq_len, max_seq_len)
        attention_mask.to(torch.float16).detach().numpy().tofile(attention_mask_path)
        logger.info("Saved attention mask to %s", attention_mask_path)

    def build_config(self, max_length, chunk_size, embedding_quant_config, decoder_quant_config):
        """Build the packager-consumable model config (architecture/generation/assets/npu)."""
        arch = self.model.config
        model_name = os.path.basename(getattr(arch, "_name_or_path", "") or "") or self.model_name or "qwen2.5"
        return {
            "model_name": model_name,
            "architecture": {
                "num_layers": int(arch.num_hidden_layers),
                "hidden_size": int(arch.hidden_size),
                "intermediate_size": int(arch.intermediate_size),
                "num_heads": int(arch.num_attention_heads),
                "num_kv_heads": int(arch.num_key_value_heads),
                "head_dim": resolve_head_dim(arch),
                "vocab_size": int(arch.vocab_size),
                "max_position_embeddings": int(arch.max_position_embeddings),
                "rope_theta": float(getattr(arch, "rope_theta", 10000.0)),
                "norm_eps": float(getattr(arch, "rms_norm_eps", 1e-6)),
                "tie_word_embeddings": int(bool(arch.tie_word_embeddings)),
            },
            "generation": {
                "stop_token_ids": [
                    int(t)
                    for t in ([arch.eos_token_id] if getattr(arch, "eos_token_id", None) is not None else [])
                ],
                "suppress_token_ids": [],
            },
            "npu": {
                "max_length": int(max_length),
                "chunk_size": int(chunk_size),
                "embedding_quant": embedding_quant_config.asdict() if embedding_quant_config.is_quant else None,
                "decoder_quant": decoder_quant_config.asdict() if decoder_quant_config.is_quant else None,
                **({"q4_0_weight_layout": "q4_0_nzf_compact_phase4"}
                   if embedding_quant_config.is_quant and embedding_quant_config.quant_method == QuantType.Q4_0
                   else {}),
            },
            "sampling": LiteTurboConfig(
                max_length=max_length,
                chunk_size=chunk_size,
                vocab_size=int(arch.vocab_size),
                hidden_size=int(arch.hidden_size),
                num_attention_heads=int(arch.num_attention_heads),
                num_key_value_heads=int(arch.num_key_value_heads),
                eos_id=int(arch.eos_token_id) if getattr(arch, "eos_token_id", None) is not None else -1,
                scale_gp_size=embedding_quant_config.group_size if embedding_quant_config.is_quant else 32,
                embedding_quant=bool(embedding_quant_config.is_quant),
            ).asdict(),
        }


def export_qwen2_5(
    model_dir: str,
    output_dir: str,
    max_length: int = 1024,
    chunk_size: int = 128,
    embedding_quant: Optional[str] = None,
    decoder_quant: Optional[str] = None,
    layers: Optional[int] = None,
    model_name: Optional[str] = None,
    onnx_name: str = QWEN2_5_NEUTRAL_NAMES["onnx_name"],
    lora_meta: Optional[str] = None,
):
    """Export a supported Qwen2.5 model to the mslite-llm NNRT contract.

    Produces, under ``output_dir``:
      * ``<onnx_name>`` — the ONNX graph (default: qwen2_5.onnx; custom Ms* ops, 7-input contract)
      * ``embedding.bin`` / ``embedding_quant.bin`` — embedding weight
      * ``rope_cos.bin`` / ``rope_sin.bin`` — RoPE constants
      * ``attention_mask.bin`` — precomputed causal mask
      * ``qwen2_5_config.json`` — packager-consumable config

    Returns the path to ``qwen2_5_config.json``.
    """
    embedding_quant_config = QuantizationConfig(embedding_quant)
    decoder_quant_config = QuantizationConfig(decoder_quant)
    embedding_quant = embedding_quant_config.quant_method
    decoder_quant = decoder_quant_config.quant_method
    if embedding_quant == QuantType.Q3_0:
        raise ValueError("q3_0 is decoder-only; use q4_0 for embedding/lm_head")
    if max_length <= 0 or chunk_size <= 0 or max_length % chunk_size != 0:
        raise ValueError(f"max_length {max_length} must be a positive multiple of chunk_size {chunk_size}")
    if max_length % chunk_size != 0:
        raise ValueError("max_length must be a multiple of chunk_size (NNRT chunked prefill contract)")

    os.makedirs(output_dir, exist_ok=True)

    exporter = Qwen2Onnx()
    exporter.load(model_dir, layers)
    exporter.model_name = model_name if model_name is not None else exporter.model_name
    # Capability check on the metadata-derived geometry (no size table).
    geometry = validate_qwen2_5_geometry(exporter.config)
    validate_quant_capability(geometry, decoder_quant)

    onnx_path = os.path.join(output_dir, onnx_name)
    exporter.export(onnx_path, max_seq_len=max_length, chunk_size=chunk_size)

    if embedding_quant_config.is_quant or decoder_quant_config.is_quant:
        model_config = ModelConfig(
            max_length=max_length,
            chunk_size=chunk_size,
            vocab_size=exporter.config.vocab_size,
            hidden_size=exporter.config.hidden_size,
            num_attention_heads=exporter.config.num_attention_heads,
            num_key_value_heads=exporter.config.num_key_value_heads,
            head_dim=geometry["head_dim"],
            eos_id=exporter.config.eos_token_id,
            embedding_quant=embedding_quant_config,
            decoder_quant=decoder_quant_config,
        )
        path, name = os.path.split(onnx_path)
        name, ext = os.path.splitext(name)
        quant_model_path = os.path.join(path, name + "_quant" + ext)
        apply_quant(onnx_path, quant_model_path, model_config)
        onnx_path = quant_model_path  # the .omc is compiled from the quantized graph

    embedding_bin = os.path.join(output_dir, "embedding_quant.bin" if embedding_quant else "embedding.bin")
    model = onnx.load(onnx_path)
    embedding_asset = apply_shared_weight(model)
    _save_onnx(model, onnx_path)

    if lora_meta:
        apply_lora_file(onnx_path, lora_meta, onnx_path)

    validate_contract(
        onnx_path,
        exporter.num_layers,
        embedding_quant_method=embedding_quant_config.quant_method,
        embedding_format=embedding_quant_config.embedding_format,
        inplace_cache=True,
        has_lora=bool(lora_meta),
    )

    config = exporter.build_config(max_length, chunk_size, embedding_quant_config, decoder_quant_config)
    _attach_lora_config(config, lora_meta)
    return _write_qwen2_5_sidecar_artifacts(config, output_dir, exporter, embedding_bin, embedding_asset,
                                           max_length, onnx_path)


def _attach_lora_config(config, lora_meta):
    """Attach the manifest LoRA contract when a package layout was provided."""
    if not lora_meta:
        return
    lora_meta_data = load_lora_meta(lora_meta)
    config["lora"] = {
        "present": True,
        "input_name": LORA_WEIGHTS_INPUT,
        "total_bytes": int(lora_meta_data["total_bytes"]),
        "rank": END_TO_END_RANK,
    }


def _write_qwen2_5_sidecar_artifacts(config, output_dir, exporter, embedding_bin, embedding_asset,
                                     max_length, onnx_path):
    """Write packager-consumable JSON and binary fragments; return the config path."""
    with open(os.path.join(output_dir, "architecture.json"), "w", encoding="utf-8") as f:
        json.dump(config["architecture"], f, indent=2)
    with open(os.path.join(output_dir, "generation_policy.json"), "w", encoding="utf-8") as f:
        json.dump(config["generation"], f, indent=2)

    exporter.embedding_weight_save(embedding_bin, embedding_asset)

    cos_path = os.path.join(output_dir, "rope_cos.bin")
    sin_path = os.path.join(output_dir, "rope_sin.bin")
    exporter.rope_sin_cos_save(cos_path, sin_path, max_length)

    mask_path = os.path.join(output_dir, "attention_mask.bin")
    exporter.attention_mask_save(mask_path, max_length)

    config["assets"] = {
        "embedding": os.path.basename(embedding_bin),
        "rope_sin": os.path.basename(sin_path),
        "rope_cos": os.path.basename(cos_path),
        "attention_mask": os.path.basename(mask_path),
    }
    config["onnx"] = os.path.basename(onnx_path)

    config_path = os.path.join(output_dir, "qwen2_5_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    logger.info("Qwen2.5 export complete. Config: %s", config_path)
    return config_path
