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
"""Compile the quantized ONNX to a Kirin .omc offline model via DDK omg.

Requires the CANN/DDK environment. The omg tool is located inside the DDK tree
relative to the ``DDK_PATH`` env var (``$DDK_PATH/tools/tools_omg/omg``) and is
*not* expected to be on PATH; source the DDK env first, e.g.
``source $DDK/tools/tools_ascendc/set_ascendc_env.sh``. The Ms* custom ops must
already be registered in the DDK; build and install them from the AscendC
operator repository (see the README appendix, ``build.sh --all --install``).
"""

import logging
import os
import subprocess
from typing import NamedTuple, Optional, Sequence

from utils.omc_kernel_bins import sanitize_omc_kernel_pads
from utils.onnx_postprocess import resolved_sample_knob_shapes
from utils.quantization import QuantType, get_quant_preset, quant_support_skip_lmhead

from utils import load_custom_op

logger = logging.getLogger(__name__)

# Fixed filename produced by omg when external model weights are enabled.
EXTERNAL_WEIGHT_FILE = "SubGraph_0.weight"

# Candidate omg locations relative to DDK_PATH, newest layout first.
_OMG_RELATIVE_CANDIDATES = (
    os.path.join("tools", "tools_omg", "omg"),  # ddk_0820+ (version wrapper)
    os.path.join("tools", "tools_omg", "master", "omg"),  # ddk_0820+ (binary)
    os.path.join("tools", "n", "omg"),  # older CANN Kit layout
)


def resolve_omg(ddk_path=None):
    """Return the DDK omg tool path under ``DDK_PATH``.

    The DDK env script only adds the ascendc/compiler dirs to PATH, so omg must
    be located relative to ``DDK_PATH`` instead of assumed to be on PATH. Raise
    a clear error when ``DDK_PATH`` is unset or contains no known omg location.
    """
    if ddk_path is None:
        ddk_path = (os.environ.get("DDK_PATH") or "").strip()
    if not ddk_path:
        raise RuntimeError(
            "DDK_PATH is not set; source the DDK environment first, e.g. "
            "`source $DDK/tools/tools_ascendc/set_ascendc_env.sh`"
        )
    ddk_root = os.path.realpath(ddk_path)
    for rel in _OMG_RELATIVE_CANDIDATES:
        omg = os.path.join(ddk_root, rel)
        if os.path.isfile(omg):
            return omg
    raise FileNotFoundError(
        "no omg tool under DDK_PATH=%s (tried %s)"
        % (ddk_root, ", ".join(_OMG_RELATIVE_CANDIDATES))
    )


def build_omg_invocation(omg):
    """How to invoke omg: version wrapper scripts may lack the exec bit."""
    try:
        with open(omg, "rb") as f:
            if f.read(2) == b"#!":
                return ["bash", omg]
    except OSError:
        pass
    return [omg]


def embedding_weight_elems(vocab_size, hidden_size, quant: Optional[QuantType]):
    """Byte-element count of the embedding_weight graph input.

    W4A16 (compact g32 NZF): vocab * hidden / 32 * 18 bytes
    W4A8  (g128): ceil(vocab,16) * (hidden/2 + hidden/128*4)
    """
    quant = QuantType.parse(quant)
    if quant is None:
        return vocab_size * hidden_size
    preset = get_quant_preset(quant)
    if quant == QuantType.S16S4:
        return vocab_size * hidden_size // 2
    if quant == QuantType.Q4_0:
        quant_op_class = load_custom_op("MsQuant4N0Group32")

        return quant_op_class.weight_blob_size(hidden_size, vocab_size)
    if quant == QuantType.W4A8:
        ceil_v = (vocab_size + 15) // 16 * 16
        return ceil_v * (hidden_size // 2 + hidden_size // preset.group_size * preset.scale_encoding.byte_size)
    raise ValueError(f"quant {quant} not supported")


def _resolve_lora_total_bytes(config, lora_total_bytes):
    """Return the packed LoRA byte size from an explicit argument or config."""
    if lora_total_bytes is not None:
        return int(lora_total_bytes)
    lora = config.get("lora") if isinstance(config, dict) else None
    if isinstance(lora, dict) and lora.get("total_bytes") is not None:
        return int(lora["total_bytes"])
    return None


def validate_generation_input_shape_order(input_shapes):
    """Require lora_weights to sit immediately before the first KV input."""
    names = [part.split(":", 1)[0] for part in input_shapes]
    kv_indices = [index for index, name in enumerate(names)
                  if name.startswith("past_key_") or name.startswith("past_val_")]
    kv_at = kv_indices[0] if kv_indices else len(names)
    if "lora_weights" not in names:
        return
    if names.count("lora_weights") != 1:
        raise ValueError("lora_weights must appear exactly once in --input_shape")
    lora_at = names.index("lora_weights")
    if lora_at != kv_at - 1:
        raise ValueError(
            "lora_weights must sit immediately before KV inputs in --input_shape "
            f"(index {lora_at}, first KV index {kv_at})"
        )


def _insert_packed_lora_shape(parts, lora_total_bytes):
    """Place lora_weights after the fixed inputs and before per-layer KV."""
    total = int(lora_total_bytes)
    if total <= 0:
        raise ValueError(f"lora_weights size must be positive, got {total}")
    insert_at = len(parts)
    for index, part in enumerate(parts):
        name = part.split(":", 1)[0]
        if name.startswith("past_key_") or name.startswith("past_val_"):
            insert_at = index
            break
    parts.insert(insert_at, f"lora_weights:{total}")


class OmgOptions(NamedTuple):
    """Optional omg command settings shared by build_omg_command."""
    platform: str = "kirin9020"
    omg: Optional[str] = None
    save_external_weights: bool = False
    input_shapes: Optional[Sequence[str]] = None
    lora_total_bytes: Optional[int] = None
    backend_sampling: bool = False


class OmgCompileOptions(NamedTuple):
    """Optional compile_omc settings, including its output and omg override."""
    omc_path: Optional[str] = None
    platform: str = "kirin9020"
    omg: Optional[str] = None
    save_external_weights: bool = False
    input_shapes: Optional[Sequence[str]] = None
    lora_total_bytes: Optional[int] = None
    backend_sampling: bool = False


def _generation_head_dim(config, hidden_size):
    """Resolve explicit head_dim or derive it from hidden_size and attention heads."""
    num_heads = config.get("num_heads", config.get("num_attention_heads"))
    return int(config.get("head_dim") or hidden_size // num_heads)


def _embedding_input_shapes(config, embedding_quant, hidden_size):
    """Describe the embedding weight inputs for the selected quantization."""
    vocab_size = config["vocab_size"]
    if embedding_quant == QuantType.S16S4:
        preset = get_quant_preset(embedding_quant)
        return [
            f"embedding_weight:{vocab_size},{hidden_size // 2}",
            f"embedding_scale:{vocab_size // 128},{hidden_size // preset.group_size},128,"
            f"{preset.scale_encoding.byte_size}",
        ]
    return [f"embedding_weight:{embedding_weight_elems(vocab_size, hidden_size, embedding_quant)}"]


def _generation_input_shapes(config, max_seq_len, embedding_quant, lora_total_bytes=None,
                             backend_sampling=False):
    """Describe the generation graph inputs, including the tied LM-head weights."""
    embedding_quant = QuantType.parse(embedding_quant)
    num_layers = config.get("num_layers", config.get("num_hidden_layers"))
    hidden_size = config["hidden_size"]
    num_kv_heads = config.get("num_kv_heads", config.get("num_key_value_heads"))
    head_dim = _generation_head_dim(config, hidden_size)

    parts = ["valid_seq_len:1", "lmhead_idx:1"]
    parts += [f"rope_cos:1,-1,{head_dim}", f"rope_sin:1,-1,{head_dim}"]
    parts += [f"inputs_embeds:1,-1,{hidden_size}"]
    parts += [f"attention_mask:1,1,-1,{max_seq_len}"]
    parts += _embedding_input_shapes(config, embedding_quant, hidden_size)
    if quant_support_skip_lmhead(embedding_quant):
        # S16S4/Q4_0 graphs swap the tied lm_head to their shell op, whose
        # runtime skip switch is a plain INT32 scalar (like valid_seq_len).
        parts += ["skip_lmhead:1"]
    lora_bytes = _resolve_lora_total_bytes(config, lora_total_bytes)
    if lora_bytes is not None:
        _insert_packed_lora_shape(parts, lora_bytes)
    for i in range(num_layers):
        parts += [f"past_key_{i}:1,{num_kv_heads},{max_seq_len},{head_dim}"]
        parts += [f"past_val_{i}:1,{num_kv_heads},{max_seq_len},{head_dim}"]
    if backend_sampling:
        for name, _, shape in resolved_sample_knob_shapes(max_seq_len):
            parts += [f"{name}:{','.join(str(d) for d in shape)}"]
    validate_generation_input_shape_order(parts)
    return parts


def build_omg_command(onnx_path, omc_path, config, max_seq_len, chunk_sizes, embedding_quant,
                      options=None):
    """Build a text-graph command using generation inputs or explicit model inputs."""
    if options is None:
        options = OmgOptions()
    embedding_quant = QuantType.parse(embedding_quant)
    if embedding_quant is not None:
        preset = get_quant_preset(embedding_quant)
        if preset.export_targets:
            preset.validate_target(options.platform)
    omg = options.omg
    if omg is None:
        omg = resolve_omg()
    input_shapes = options.input_shapes
    if input_shapes is None:
        input_shapes = _generation_input_shapes(
            config, max_seq_len, embedding_quant, lora_total_bytes=options.lora_total_bytes,
            backend_sampling=options.backend_sampling)
    validate_generation_input_shape_order(input_shapes)
    input_shape = ";".join(input_shapes)
    # Every dynamic axis uses the same sequence-length gear.
    dynamic_rank = sum(shape.split(":", 1)[1].split(",").count("-1") for shape in input_shapes)
    dynamic_dims = ";".join(",".join([str(c)] * dynamic_rank) for c in chunk_sizes)

    cmd = build_omg_invocation(omg) + [
        f"--model={onnx_path}",
        "--framework=5",
        f"--output={omc_path}",
        "--target=omc",
        f"--platform={options.platform}",
        f"--input_shape={input_shape}",
        f"--dynamic_dims={dynamic_dims}",
    ]
    if options.save_external_weights:
        cmd.append("--save_weights_as_external_data=true")
    return cmd


def _to_build_options(options: OmgCompileOptions) -> OmgOptions:
    """Convert compile options to the shared build option record."""
    return OmgOptions(
        platform=options.platform,
        omg=options.omg,
        save_external_weights=options.save_external_weights,
        input_shapes=options.input_shapes,
        lora_total_bytes=options.lora_total_bytes,
        backend_sampling=options.backend_sampling,
    )


def compile_omc(onnx_path, config, max_seq_len=1024, chunk_sizes=(128,), embedding_quant=QuantType.Q4_0,
                options=None):
    """Compile onnx -> .omc. Returns the .omc path."""
    if options is None:
        options = OmgCompileOptions()
    omc_path = options.omc_path
    if omc_path is None:
        omc_path = os.path.splitext(onnx_path)[0]
    cmd = build_omg_command(
        onnx_path, omc_path, config, max_seq_len, chunk_sizes,
        embedding_quant, _to_build_options(options))
    logger.info("Running omg: %s", " ".join(cmd))
    env = os.environ.copy()
    # The AscendC kernel store reads SOC_VERSION while it initializes platform
    # information.  --platform selects OMG's output target but does not provide
    # this environment value to the store, so a clean CI shell otherwise fails
    # with "initialize platform info failed" before checking custom operators.
    env["SOC_VERSION"] = options.platform
    subprocess.run(cmd, check=True, env=env)
    if options.save_external_weights:
        # In external-data mode omg treats --output as a directory and writes
        # <output>/<basename(output)>.omc plus SubGraph_0.weight.
        result = os.path.join(omc_path, os.path.basename(omc_path) + ".omc")
    else:
        result = omc_path + ".omc"
    # OH 6.1+ CheckISALimitForCustomOP scans the 256-byte alignment padding of
    # every CUBE kernel-bin as if it were code, and fused OMG leaves that
    # padding uninitialized.  The risk is computed from the padding word count
    # and the mask, not measured on real devices: a typical 0.5B W4A16 artifact
    # has about 464 padding words (26 CUBE kernels, 1856 B of alignment padding
    # in total), each word matches the rule with probability 1/4096 under
    # random data, i.e. about 11% probability of being refused on device.  Zero
    # it here.  This is the only caller of sanitize_omc_kernel_pads and it runs
    # on omg output for a graph whose platform defaults to kirin9020, so
    # non-Kirin export paths are unaffected.  The OMC layout is only verified
    # for DDK 6.1.1 / kirin9020: if the layout assumption does not hold, the
    # whole export fails.  Deliberately not best-effort and deliberately no
    # skip switch - an unparsable OMC means the padding interval is unknown,
    # and shipping a model that may be refused (or, worse, one whose live
    # bytes were overwritten) is the bad outcome.  When that happens, upgrade
    # the export tooling or contact the lite_llm export maintainers to confirm
    # the new DDK layout.
    sanitize_omc_kernel_pads(result)
    return result
