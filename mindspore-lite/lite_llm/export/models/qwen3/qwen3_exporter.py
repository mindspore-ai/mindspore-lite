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
"""Dense Qwen3 ONNX exporter for the mslite-llm NNRT (Kirin NPU) runtime.

Mirror of the Qwen2.5 exporter (``models/qwen2_5/qwen2_5_exporter.py``)
adapted to the Qwen3 architecture and writable-cache operator contract consumed
by the NNRT executor (``lite_llm/src/backend/nnrt/models/single_graph_decoder.cc``):

    inputs:  [valid_seq_len, lmhead_idx, rope_cos, rope_sin, inputs_embeds,
              attention_mask, embedding_weight] + past_key_i/past_val_i (per layer)
    outputs: [logits]   (persistent KV inputs updated in place on device)

Qwen3-specific differences vs Qwen2.5:

* per-head Q/K RMSNorm (``q_norm`` / ``k_norm``) — extra ``MsRmsNorm`` nodes
  with ``[head_dim]`` weights, injected from the GGUF in ``qwen3_gguf_loader``;
* bias-free projections (``attention_bias=False``) — no ``Add`` bias nodes;
* head_dim may differ from ``hidden // heads`` (MiniMind-3: 96), handled by
  the GGUF loading shim ``_ensure_qwen3_gguf_head_dim_mapping`` below.
"""

import json
import logging
import os
from typing import Optional

import numpy as np
import onnx
import torch
from onnxslim import slim
from torch.onnx import OperatorExportTypes
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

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

from .qwen3_wrapper import Qwen3NnrtWrapper
from .inplace_cache import lower_inplace_cache

logger = logging.getLogger(__name__)

DEVICE = "cpu"
dtype = torch.float16

QWEN3_SHARED_HEAD_LAYERS = 36
QWEN3_SHARED_HEAD_SCALE = 128.0
DEFAULT_ACTIVATION_SCALE = 1024.0
QWEN3_06B_GEOMETRY = (1024, 3072, 16, 8)
QWEN3_4B_GEOMETRY = (2560, 9728, 32, 8)
QWEN3_06B_DECODER_SCALE = 32.0
ATTENTION_CACHE_ALIGNMENT = 64
ATTENTION_TILE_ALIGNMENT = 16


def _ensure_qwen3_gguf_head_dim_mapping():
    """Best-effort GGUF loading shim: ensure the dense ``qwen3`` GGUF config
    mapping carries ``attention.key_length -> head_dim``.

    transformers' ``GGUF_CONFIG_MAPPING["qwen3"]`` historically omits
    key_length (only ``qwen3_moe`` carries it), so dense Qwen3 checkpoints with
    ``head_dim != hidden_size // num_attention_heads`` (MiniMind-3: 96 vs
    768/8) load with the wrong default head_dim=128 and fail on weight shapes.
    This touches only the GGUF *loading* mapping (a transformers loading
    concern), not the forward path, and degrades gracefully if transformers
    restructures the mapping.
    """
    try:
        import transformers

        mapping = transformers.integrations.ggml.GGUF_CONFIG_MAPPING["qwen3"]
        mapping.setdefault("attention.key_length", "head_dim")
    except (KeyError, AttributeError, ImportError) as exc:  # pragma: no cover
        logger.warning("qwen3 GGUF head_dim mapping shim skipped: %s", exc)

# ─────────────────────────────────────────────────────────────────────────────
# Part 3: exporter
# ─────────────────────────────────────────────────────────────────────────────


class Qwen3Onnx:
    """Export a supported dense Qwen3 GGUF/HF model to the NNRT ONNX contract."""

    SUPPORTED_LAYER_COUNTS = (8, 28, 36)

    def __init__(self):
        self.model = None
        self.config = None
        self.tokenizer = None
        self.num_layers = 0
        self.hidden_size = 0
        self.num_kv_heads = 0

    def load(self, model_path, layers=None):
        """Load the model in fp16 and validate the dense Qwen3 architecture.

        ``model_path`` may be a HF directory or a ``.gguf`` file.  GGUF
        skeletons are dequantized by transformers via the ``gguf_file=`` kwarg
        (requires transformers >= 4.57); the real Q4_0 weights are injected
        afterwards by ``qwen3_gguf_loader``.
        """
        is_gguf = os.path.isfile(model_path) and model_path.endswith(".gguf")
        if is_gguf:
            # Best-effort GGUF loading shim (qwen3 dense head_dim mapping); see
            # ``_ensure_qwen3_gguf_head_dim_mapping`` docstring.
            _ensure_qwen3_gguf_head_dim_mapping()
            self.model = AutoModelForCausalLM.from_pretrained(
                os.path.dirname(os.path.abspath(model_path)),
                gguf_file=os.path.basename(model_path),
                trust_remote_code=True,
                device_map=DEVICE,
                dtype=dtype,
                attn_implementation="eager",
            )
            self.config = self.model.config
            self._normalize_gguf_tied_embeddings()
        else:
            self.config = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
            self.config._attn_implementation = "eager"  # pylint: disable=W0212
            if layers is not None:
                self.config.num_hidden_layers = layers
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=False,
                config=self.config,
                device_map=DEVICE,
                dtype=dtype,
                attn_implementation="eager",
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        self._validate_config()
        self.model = self.model.eval()

        self.num_layers = self.model.config.num_hidden_layers
        self.hidden_size = self.model.config.hidden_size
        self.num_kv_heads = self.model.config.num_key_value_heads
        logger.info("model loaded: %s", model_path)

    def _normalize_gguf_tied_embeddings(self):
        """Accept a GGUF's duplicate output embedding as a tied checkpoint.

        Some GGUF exporters keep ``output.weight`` even when it is byte-for-byte
        equivalent to ``token_embd.weight`` and consequently report
        ``tie_word_embeddings=False``.  The runtime can represent that case by
        sharing the identical weight, but must still reject genuinely distinct
        input and output embeddings.
        """
        if getattr(self.config, "tie_word_embeddings", False):
            return

        input_embeddings = self.model.get_input_embeddings()
        output_embeddings = self.model.get_output_embeddings()
        input_weight = getattr(input_embeddings, "weight", None)
        output_weight = getattr(output_embeddings, "weight", None)
        if (input_weight is None or output_weight is None
                or input_weight.shape != output_weight.shape
                or not torch.equal(input_weight.detach(), output_weight.detach())):
            return

        self.config.tie_word_embeddings = True
        self.model.tie_weights()
        logger.info(
            "GGUF output embedding is identical to the input embedding; "
            "using the runtime's tied-weight contract"
        )

    def _validate_config(self):
        """Reject checkpoints outside the supported dense Qwen3 contract."""
        config = self.config
        if config.model_type != "qwen3":
            raise ValueError(f"Model type must be qwen3, got {config.model_type}")
        if config.num_hidden_layers not in self.SUPPORTED_LAYER_COUNTS:
            raise ValueError(
                f"Unsupported Qwen3 layer count {config.num_hidden_layers}; "
                f"supported: {list(self.SUPPORTED_LAYER_COUNTS)}"
            )
        if getattr(config, "hidden_act", "silu") != "silu":
            raise ValueError(f"Unsupported Qwen3 activation {config.hidden_act!r}; expected 'silu'")
        if getattr(config, "use_sliding_window", False):
            raise ValueError("Sliding-window Qwen3 checkpoints are not supported")
        if getattr(config, "num_experts", 0) not in (None, 0):
            raise ValueError("Qwen3 MoE checkpoints are not supported")
        if not getattr(config, "tie_word_embeddings", False):
            raise ValueError("The Qwen3 runtime contract requires tied input and output embeddings")

    @torch.no_grad()
    def export(self, model_path, max_seq_len=1024, chunk_size=128):
        """Trace functional KV outputs; export_qwen3 lowers them after quantization."""
        head_dim = getattr(self.model.config, "head_dim", None) or (
            self.model.config.hidden_size // self.model.config.num_attention_heads
        )
        if max_seq_len <= 0 or max_seq_len % ATTENTION_CACHE_ALIGNMENT or head_dim % ATTENTION_TILE_ALIGNMENT:
            raise ValueError("MsAttention requires KV capacity divisible by 64 and head_dim divisible by 16")
        if (chunk_size <= 0 or chunk_size > max_seq_len
                or (chunk_size != 1 and chunk_size % ATTENTION_TILE_ALIGNMENT)):
            raise ValueError("MsAttention requires a prefill chunk divisible by 16, or decode chunk 1")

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

        cache_shape = (1, self.num_kv_heads, max_seq_len, head_dim)
        past_key_values = [
            [torch.zeros(cache_shape, device=DEVICE, dtype=dtype) for _ in range(2)]
            for _ in range(self.num_layers)
        ]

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
        wrapper = Qwen3NnrtWrapper(self.model, self.config)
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

        RoPE lives on ``Qwen3Model.rotary_emb``; forward takes
        (hidden_states, position_ids) and returns [batch, seq_len, head_dim].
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

    def build_config(self, max_length, chunk_size, embedding_quant_config, decoder_quant_config, model_name):
        """Build the packager-consumable model config (architecture/generation/assets/npu)."""
        arch = self.model.config
        return {
            "model_name": model_name,
            "architecture": {
                "num_layers": int(arch.num_hidden_layers),
                "hidden_size": int(arch.hidden_size),
                "intermediate_size": int(arch.intermediate_size),
                "num_heads": int(arch.num_attention_heads),
                "num_kv_heads": int(arch.num_key_value_heads),
                "head_dim": int(getattr(arch, "head_dim", None) or arch.hidden_size // arch.num_attention_heads),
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
                "embedding_format": embedding_quant_config.embedding_format,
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


def _set_static_activation_scales(config, embedding_quant, decoder_quant):
    """Apply model-specific S16S4 ranges to the decoder and shared head.

    The static activation scales are temporary workarounds for the NNRT S16S4 quantization contract,
    and should be replaced by a formal quantization calibration procedure in the future.
    The current values are based on empirical observations.

                       qwen3-0.6b qwen3-4b
    Embedding scale    1024       128
    Decoder scale      32         128
    """
    if embedding_quant.quant_method == QuantType.S16S4:
        embedding_quant.activation_scale = (
            QWEN3_SHARED_HEAD_SCALE
            if config.model_type == "qwen3" and config.num_hidden_layers == QWEN3_SHARED_HEAD_LAYERS
            else DEFAULT_ACTIVATION_SCALE
        )
    architecture = (config.hidden_size, config.intermediate_size,
                    config.num_attention_heads, config.num_key_value_heads)
    if architecture == QWEN3_06B_GEOMETRY:
        # Qwen3-0.6B needs a wider decoder range (approximately +/-1024).
        # Keep the shared embedding/LM head at its default A1024 encoding.
        if decoder_quant.quant_method == QuantType.S16S4:
            decoder_quant.activation_scale = QWEN3_06B_DECODER_SCALE
        return
    if architecture != QWEN3_4B_GEOMETRY:
        return
    # Scale 128 covers approximately +/-256. Smaller scales lose precision;
    # 256 and 1024 caused more clipping error in the full-model CPU sweep.
    # The shared head must use the matching A128 embedding scale encoding.
    if decoder_quant.quant_method == QuantType.S16S4:
        decoder_quant.activation_scale = QWEN3_SHARED_HEAD_SCALE


def export_qwen3(
    model_dir: str,
    output_dir: str,
    max_length: int = 1024,
    chunk_size: int = 128,
    embedding_quant: Optional[str] = None,
    decoder_quant: Optional[str] = None,
    layers: Optional[int] = None,
    model_name: str = "qwen3",
    onnx_name: str = "qwen3.onnx",
):
    """Export a supported dense Qwen3 model to the mslite-llm NNRT contract.

    Produces, under ``output_dir``:
      * ``<onnx_name>`` — the ONNX graph (custom Ms* ops, 7-input contract)
      * ``embedding.bin`` / ``embedding_quant.bin`` — embedding weight
      * ``rope_cos.bin`` / ``rope_sin.bin`` — RoPE constants
      * ``attention_mask.bin`` — precomputed causal mask
      * ``qwen3_config.json`` — packager-consumable config

    Returns the path to ``qwen3_config.json``.
    """
    embedding_quant_config = QuantizationConfig(embedding_quant)
    decoder_quant_config = QuantizationConfig(decoder_quant)
    embedding_quant = embedding_quant_config.quant_method
    decoder_quant = decoder_quant_config.quant_method
    if max_length <= 0 or chunk_size <= 0 or max_length % chunk_size != 0:
        raise ValueError(f"max_length {max_length} must be a positive multiple of chunk_size {chunk_size}")
    if max_length % chunk_size != 0:
        raise ValueError("max_length must be a multiple of chunk_size (NNRT chunked prefill contract)")

    os.makedirs(output_dir, exist_ok=True)

    exporter = Qwen3Onnx()
    exporter.load(model_dir, layers)

    _set_static_activation_scales(exporter.config, embedding_quant_config, decoder_quant_config)

    onnx_path = os.path.join(output_dir, onnx_name)
    exporter.export(onnx_path, max_seq_len=max_length, chunk_size=chunk_size)


    if embedding_quant_config.is_quant or decoder_quant_config.is_quant:
        head_dim = int(getattr(exporter.config, "head_dim", None) or (
            exporter.config.hidden_size // exporter.config.num_attention_heads
        ))
        model_config = ModelConfig(
            max_length=max_length,
            chunk_size=chunk_size,
            vocab_size=exporter.config.vocab_size,
            hidden_size=exporter.config.hidden_size,
            num_attention_heads=exporter.config.num_attention_heads,
            num_key_value_heads=exporter.config.num_key_value_heads,
            eos_id=exporter.config.eos_token_id,
            embedding_quant=embedding_quant_config,
            decoder_quant=decoder_quant_config,
            head_dim=head_dim,
        )
        path, name = os.path.split(onnx_path)
        name, ext = os.path.splitext(name)
        quant_model_path = os.path.join(path, name + "_quant" + ext)
        apply_quant(onnx_path, quant_model_path, model_config)
        onnx_path = quant_model_path  # the .omc is compiled from the quantized graph

    embedding_bin = os.path.join(output_dir, "embedding_quant.bin" if embedding_quant else "embedding.bin")
    model = onnx.load(onnx_path)
    embedding_asset = apply_shared_weight(model)
    lower_inplace_cache(model, exporter.num_layers)
    _save_onnx(model, onnx_path)

    validate_contract(
        onnx_path,
        exporter.num_layers,
        embedding_quant_method=embedding_quant_config.quant_method,
        embedding_format=embedding_quant_config.embedding_format,
        inplace_cache=True,
    )

    config = exporter.build_config(
        max_length, chunk_size, embedding_quant_config, decoder_quant_config, model_name
    )

    # Standalone packager-consumable fragments (same content as the config json).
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

    config_path = os.path.join(output_dir, "qwen3_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    logger.info("Qwen3 export complete. Config: %s", config_path)
    return config_path
