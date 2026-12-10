#!/usr/bin/env python3
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Produce or regenerate the accuracy fixture, or dump the fused logits.

``--mode reference`` is an offline tool, not something the test runs.  It
writes ``accuracy_reference.npz`` for the fixed 128-token text prompt: prefill
logits at four sampled positions, a top-1 id for every prompt position, and a
greedy decode roll-out (``--max-new-tokens``, default 32) with the margin that
chose every token.  The fused path replays exactly the same request.

``--mode reference`` and ``--mode fused`` are two separate runs: A writes the
fixture, B replays the same request on the boosted model.  The pytest case runs
both, in that order, only when no fixture is staged; with a fixture it runs B
alone.  Each run loads the checkpoint once, so the no-fixture path pays for one
extra process, not a second model in memory at the same time.

The reference runs fp16, not the float32 the 9B suite uses: this
checkpoint is ~140 GB in float32, more than the 187 GB host can hold next to
its page cache and more than two 48 GB dies.  The dtype is still an explicit
option (``--dtype``) so a larger host can produce a float32 fixture.

By default (``--device cpu``) it runs stock transformers on the host -- no
LiteBoost import, no sharding, no patched forward -- which is the independent
baseline.  For this checkpoint the host CPU decode is pathological, though:
transformers falls back to a grouped ``conv1d`` for the GDN layers, and fp16
runs it about 20x slower than fp32 on CPU (one 128-token prefill takes ~8
minutes, one decode step ~8 minutes).  ``--device npu`` therefore shards the
checkpoint over TP-2 with the deployment's loader, installs only the
all-reduce wrappers (no fused attention, no custom GDN/MoE kernels, no NZ
packing, no graphs) and runs the framework's eager forwards, which keeps every
kernel under test out of the reference.  The test suite does not use the CPU
path: with no staged fixture it runs A on the NPU, as one eager prefill plus a
greedy loop over the 32 decode tokens, and then B as a second run.
``--device npu`` needs torchrun:

    accuracy_runner.py --mode reference --device npu --model-dir <fp16 dir> \
        --out accuracy_reference.npz   # under torchrun --nproc_per_node=2

    accuracy_runner.py --mode reference --model-dir <fp16 dir> \
        --out accuracy_reference.npz   # host CPU baseline

``--mode fused`` runs the boosted model on the NPUs -- the same TP slice,
fused ops, NZ weights and captured graphs a request uses -- and writes logits
at the fixture's positions, a top-1 id for every prompt position, and five
greedy decode sequences: a single-row request, a three-row request padded to
the four-row batch bucket (first use, captures that bucket), the same padded
request again (reusing the captured graphs), and the single-row request twice
more continued from a cached prefix (the first half of the prompt is prefilled
on its own and forked), once alone and once as the bucketed request.  Both
must reproduce their uncached counterparts: a prefix cache changes how the
prompt's state is computed, never what it is.  One batch mixes three real
prompt lengths in a single padded rectangle -- each row keeps the fixture text
in its tail, so a row that ignored its length would decode the longer prompt --
and runs it uncached, from the cached prefix, and through the plain captured
graph as well.  The fixture stores only the stored prompt ids, so both sides
see one request independent of the tokenizer version.

The default prompt is 128 tokens because that is the deployed batch shape; the
adapter front-pads its prompt kernel, so any length runs exactly.

To A/B the tester's own request, ``--mode reference`` accepts ``--text-file``
(the prompt is used as-is, no truncation); the resulting fixture is handed to
the pytest case through ``--reference`` (see ``README.md``).

    torchrun --nproc_per_node=2 accuracy_runner.py --mode fused \
        --model-dir <fp16 dir> --input-ids accuracy_reference.npz --out x.npz
"""
from __future__ import annotations

import argparse
import importlib
import logging
import os
import time
from typing import NamedTuple

import numpy as np
import torch

from presets import OPTS

logger = logging.getLogger(__name__)

# A paragraph of WikiText-2 (wikitext-2-raw-v1 train split, CC BY-SA 3.0),
# kept verbatim: tokenizing it yields the 137-token prompt, enough for the
# 128-token fixture shape without repeating.
SEED_TEXT = (
    " Michael Jeffrey Jordan ( born February 17 , 1963 ) , also known"
    " by his initials , MJ , is an American retired professional bask"
    "etball player . He is also a businessman , and principal owner "
    "and chairman of the Charlotte Hornets . Jordan played 15 seasons "
    "in the National Basketball Association ( NBA ) for the Chicago B"
    "ulls and Washington Wizards . His biography on the NBA website s"
    'tates : " By acclamation , Michael Jordan is the greatest basket'
    'ball player of all time . " Jordan was one of the most effective'
    "ly marketed athletes of his generation and was considered instru"
    "mental in popularizing the NBA around the world in the 19"
    "80s and 1990s . "
)

# The fixture prompt is the deployed batch shape, and the smallest one that
# still gives four sampled positions.
PROMPT_LEN = 128
# Positions whose full logits are part of the fixture, spread over the prompt
# and ending on the last token (the one that decides the first decoded id).
REFERENCE_POSITIONS = (31, 63, 95, 127)
# Drafted tokens per MTP round; the shipped decode path.
NUM_SPEC = 4
# A three-row request pads to the four-row bucket, and the second request on
# the same bucket must reuse the captured graphs instead of capturing again.
BUCKET_SIZES = (1, 4)
PADDED_BATCH = 3
# The same decode budget the perf sweep uses, so the accuracy case and the
# latency case exercise the same number of decode steps.  Token position 0 is
# the prefill token; positions 1..N-1 come from the spec decoder.
DEFAULT_MAX_NEW_TOKENS = 32
# Matches the test's DECISIVE_MARGIN.  Generation refuses a fixture whose
# FIRST decoded token is a near tie: with free-running greedy, a flipped first
# token makes every later one incomparable.
DECISIVE_MARGIN = 1.0

REFERENCE_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _positive_int(value):
    """Argparse type for counts that must be at least one."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return number


def _parse_args():
    """Parse the command-line arguments for either mode."""
    parser = argparse.ArgumentParser(
        description="Qwen3.5-35B-A3B logits reference.")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--mode", choices=("reference", "fused"), required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--input-ids", type=str, default=None,
                        help="npz fixture whose prompt ids to reuse "
                             "(reference and fused modes)")
    parser.add_argument("--text-file", type=str, default=None,
                        help="UTF-8 file holding the reference prompt, used "
                             "as-is instead of the built-in seed prompt")
    parser.add_argument("--decode-ids", type=str, default=None,
                        help="npz whose decode_tokens are verified with one "
                             "teacher-forced forward instead of a free-running "
                             "decode; replaces one forward per token with one "
                             "pass over prompt+ids")
    parser.add_argument("--device", default="cpu", choices=("cpu", "npu"),
                        help="Where the stock reference runs: 'cpu' is the "
                             "independent host baseline (default); 'npu' runs "
                             "the framework's eager forwards on a TP-2 slice "
                             "and is the only practical option for this "
                             "checkpoint")
    parser.add_argument("--dtype", default="float16",
                        choices=sorted(REFERENCE_DTYPES),
                        help="Arithmetic of the stock reference forward; fp16 "
                             "is the deployed dtype and the default because "
                             "float32 does not fit the host or the two dies")
    parser.add_argument("--parallel-mode", default="tp", choices=("tp",),
                        help="Multi-card scheme; this adapter implements tp")
    parser.add_argument("--device-id", type=int, default=0,
                        help="NPU index inside ASCEND_RT_VISIBLE_DEVICES for "
                             "1p runs")
    parser.add_argument("--opts", default="fp16", choices=sorted(OPTS),
                        help="Optimization preset for --mode fused; the perf "
                             "runner's presets are the same dictionaries")
    parser.add_argument("--max-new-tokens", type=_positive_int,
                        default=DEFAULT_MAX_NEW_TOKENS,
                        help="Greedy decode steps, including the token prefill "
                             "produces; use one value for reference and fused "
                             "so the sequences line up")
    return parser.parse_args()


def _make_prompt(tokenizer, length: int):
    """Repeat the seed text to exactly ``length`` token ids."""
    seed = tokenizer(SEED_TEXT, add_special_tokens=False).input_ids
    if not seed:
        raise ValueError("tokenizer produced an empty seed prompt")
    repeats = (length + len(seed) - 1) // len(seed)
    return torch.tensor([(seed * repeats)[:length]], dtype=torch.long)


def sampled_positions(length: int):
    """Four positions spread over the prompt, ending on the deciding one."""
    positions = [length // 4, length // 2, (3 * length) // 4, length - 1]
    return torch.tensor(sorted(set(positions)), dtype=torch.long)


def _custom_text(args):
    """Return the prompt read from ``--text-file``, or None."""
    if args.text_file is None:
        return None
    with open(args.text_file, "r", encoding="utf-8") as handle:
        text = handle.read().strip()
    if not text:
        raise ValueError(f"{args.text_file} is empty")
    return text


def _load_input_ids(args, tokenizer):
    """Reuse the fixture prompt, or tokenize the built-in / supplied text."""
    if args.input_ids:
        with np.load(args.input_ids) as data:
            ids = torch.from_numpy(np.asarray(data["input_ids"], dtype=np.int64))
        return ids.unsqueeze(0) if ids.dim() == 1 else ids
    text = _custom_text(args)
    if text is None:
        return _make_prompt(tokenizer, PROMPT_LEN)
    # No truncation and no chat template: the caller's text is the request,
    # so the fixture and the fused run see exactly the same token ids at
    # exactly the same length.
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if not ids:
        raise ValueError("the supplied prompt tokenized to an empty sequence")
    return torch.tensor([ids], dtype=torch.long)


def _decode_reference(model, prefill, max_new_tokens):
    """Greedy decode reference: the ids plus the margin that chose each one.

    A manual loop rather than ``model.generate``: the checkpoint's generation
    config could apply logits processors the boosted path's raw argmax never
    sees, and "exactly ``max_new_tokens``, never stop on EOS" is a stop-criteria
    puzzle there.  The loop mirrors what the decode graph does -- argmax, feed
    the token back, no stop -- so a flipped id is a real disagreement.

    ``prefill`` is the cached prefill forward whose logits also serve the
    fixture's sampled positions: one prefill feeds both halves, which matters
    because a 128-token prefill costs minutes on the host.
    """
    tokens = []
    margins = []
    with torch.no_grad():
        cache = prefill.past_key_values
        step_logits = prefill.logits[0, -1].float()
        for position in range(max_new_tokens):
            top2 = torch.topk(step_logits, 2)
            tokens.append(int(top2.indices[0]))
            margins.append(float(top2.values[0] - top2.values[1]))
            if position + 1 == max_new_tokens:
                break
            out = model(
                input_ids=torch.tensor(
                    [[tokens[-1]]], dtype=torch.long,
                    device=step_logits.device),
                past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            step_logits = out.logits[0, -1].float()
    if margins[0] < DECISIVE_MARGIN:
        raise ValueError(
            f"reference: the first decoded token is a near tie (margin "
            f"{margins[0]:.3f} < {DECISIVE_MARGIN}); free-running greedy would "
            f"make every later token incomparable -- use another prompt")
    logger.info("reference: greedy decode %d tokens, first-token margin %.3f",
                max_new_tokens, margins[0])
    return {
        "decode_tokens": np.asarray(tokens, dtype=np.int64),
        "decode_margins": np.asarray(margins, dtype=np.float32),
    }


def _load_decode_ids(args):
    """Recorded greedy ids to verify, or None for a free-running decode."""
    if args.decode_ids is None:
        return None
    with np.load(args.decode_ids) as data:
        ids = np.asarray(data["decode_tokens"], dtype=np.int64)
    return torch.from_numpy(ids).view(1, -1)


def _teacher_forced(logits, prompt_len, decode_ids):
    """Verify recorded greedy ids with one forward over the whole sequence.

    A causal model's logits at position ``p`` depend only on the tokens before
    ``p``, so one pass over ``prompt + ids[:-1]`` reproduces every step of the
    free-running decode: step ``k`` is row ``prompt_len - 1 + k``.  A mismatch
    there is a step where this implementation would have emitted a different
    token, so the check is exactly as strong as re-decoding -- at one forward
    instead of one per token, which is what makes the CPU baseline affordable.

    Returns the ids and the margin that chose each one.
    """
    steps = decode_ids.shape[1]
    rows = logits[prompt_len - 1:prompt_len - 1 + steps].float()
    top2 = torch.topk(rows, 2, dim=-1)
    picked = top2.indices[:, 0]
    margins = top2.values[:, 0] - top2.values[:, 1]
    expected = decode_ids[0, :steps].to(rows.device)
    for step in (picked != expected).nonzero().flatten().tolist():
        if float(margins[step]) >= DECISIVE_MARGIN:
            raise ValueError(
                f"reference: teacher forcing disagrees at step {step}: "
                f"{int(picked[step])} vs recorded {int(expected[step])}, "
                f"margin {float(margins[step]):.3f}; the recorded ids are not "
                f"this implementation's greedy roll-out")
    if float(margins[0]) < DECISIVE_MARGIN:
        raise ValueError(
            f"reference: the first decoded token is a near tie (margin "
            f"{float(margins[0]):.3f} < {DECISIVE_MARGIN}); free-running greedy "
            f"would make every later token incomparable -- use another prompt")
    logger.info("reference: verified %d decode ids with one teacher-forced "
                "forward, first-token margin %.3f", steps, float(margins[0]))
    return {
        "decode_tokens": expected.cpu().numpy(),
        "decode_margins": margins.cpu().numpy().astype(np.float32),
    }


def _reference_payload(model, input_ids, args):
    """Prefill once, then build the fixture from that forward and its decode.

    One cached prefill feeds both halves: the sampled-position logits and the
    greedy roll-out.  With ``--decode-ids`` the roll-out costs nothing extra:
    the same forward runs over ``prompt + ids[:-1]`` and its first
    ``prompt_len`` rows still carry the sampled-position logits.  ``input_ids``
    is on the model's device.
    """
    decode_ids = _load_decode_ids(args)
    if decode_ids is not None:
        decode_ids = decode_ids.to(input_ids.device)
    prompt_len = input_ids.shape[1]
    start = time.time()
    with torch.no_grad():
        if decode_ids is None:
            prefill = model(input_ids=input_ids, use_cache=True)
            logits = prefill.logits[0].float().cpu()
        else:
            full = torch.cat([input_ids, decode_ids[:, :-1]], dim=1)
            logits = model(input_ids=full, use_cache=False).logits[0].float().cpu()
    logger.info("reference: %d tokens in %.1fs%s", prompt_len,
                time.time() - start,
                "" if decode_ids is None else " (teacher-forced)")

    positions = torch.tensor(REFERENCE_POSITIONS)
    if _custom_text(args) is not None or int(positions.max()) >= prompt_len:
        # A caller's prompt keeps its own length, so sample
        # quarter/half/three-quarter/last of the request.
        positions = sampled_positions(prompt_len)
    prompt_logits = logits[:prompt_len]
    payload = {
        "input_ids": input_ids[0].cpu().numpy(),
        "positions": positions.numpy(),
        "logits": prompt_logits.index_select(0, positions).numpy(),
        "top1": prompt_logits.argmax(-1).numpy().astype(np.int64),
    }
    if decode_ids is None:
        payload.update(_decode_reference(model, prefill, args.max_new_tokens))
    else:
        payload.update(_teacher_forced(logits, prompt_len, decode_ids))
    return payload


def _save_reference(args, payload, device):
    """Write the fixture and report what it contains."""
    np.savez(args.out, **payload, model=np.asarray(args.model_dir),
             dtype=np.asarray(args.dtype), device=np.asarray(device))
    logger.info("wrote %s (%s): logits %s at positions %s, top-1 for every "
                "position, and %d decode tokens", args.out, device,
                tuple(payload["logits"].shape), payload["positions"].tolist(),
                payload["decode_tokens"].size)


def _write_reference(args):
    """Stock transformers on the host: no LiteBoost import, no sharding."""
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    input_ids = _load_input_ids(args, tokenizer)
    start = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, dtype=REFERENCE_DTYPES[args.dtype],
        attn_implementation="eager", low_cpu_mem_usage=True,
    )
    model.eval()
    logger.info("reference: loaded on CPU in %.1fs (%s)",
                time.time() - start, args.dtype)
    _save_reference(args, _reference_payload(model, input_ids, args), "cpu")


def _write_reference_npu(args):
    """The framework's own eager forwards on the NPU, without any boost.

    The host CPU path is unusably slow for this checkpoint: transformers'
    grouped ``conv1d`` fallback runs fp16 about 20x slower than fp32, and the
    140 GB fp32 weights do not fit host memory either (nor one 48 GB die).
    So the reference shards the checkpoint over TP-2 with the same loader the
    deployment uses, installs only the all-reduce wrappers (no fused attention,
    no custom GDN/MoE kernels, no NZ packing, no graphs) and runs the HF eager
    forwards.  What it shares with the tested path is weight slicing, never the
    kernels under test.
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world < 2:
        raise SystemExit(
            "--device npu needs `torchrun --nproc_per_node=2`: the fp16 "
            "checkpoint does not fit one 300IDUO die")
    if args.dtype == "float32":
        raise SystemExit(
            "--device npu cannot hold float32: about 140 GB over two 48 GB "
            "dies; use float16 (the deployed dtype)")
    _setup_env()  # before torch_npu: ACL reads the task-queue level at init

    # Registers the torch.npu backend; nothing from the module is referenced.
    importlib.import_module("torch_npu")

    from lite_boost.model.qwen3_5_35b_a3b import (
        load_qwen3_5_moe_tp, wrap_sharded_qwen3_5_moe_tp,
    )
    from transformers import AutoTokenizer

    rank, world, device = _setup_device(args.device_id)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    input_ids = _load_input_ids(args, tokenizer).to(device)

    start = time.time()
    model = load_qwen3_5_moe_tp(args.model_dir, rank, world,
                                dtype=REFERENCE_DTYPES[args.dtype])
    wrap_sharded_qwen3_5_moe_tp(model, rank, world)
    model.to(device)
    model.eval()
    torch.npu.synchronize()
    logger.info("reference: loaded TP slice on %s in %.1fs (%s)",
                device, time.time() - start, args.dtype)

    payload = _reference_payload(model, input_ids, args)
    if rank == 0:
        _save_reference(args, payload, f"npu-tp{world}")
    _shutdown_dist()


def _setup_env():
    """Pin the environment the captured decode path needs, before ACL init."""
    # Multi-card accuracy must be reproducible run to run.
    os.environ.setdefault("HCCL_DETERMINISTIC", "true")
    # Graph capture refuses the level-2 async task queue.
    os.environ["TASK_QUEUE_ENABLE"] = "1"
    # The runner always calls the HF model with attention_mask=None, so the
    # mask HF derives carries causality only, never padding; the ragged cases
    # thread each row's real length separately.  Allowing multi-row forwards to
    # ignore that mask therefore cannot hide padding.
    os.environ["LB_BATCH_FULL_LEN"] = "1"
    os.environ.setdefault("LB_MOE_FUSED", "2")
    os.environ.setdefault("LB_MOE_DECODE_GROUPED", "1")
    os.environ.setdefault("LB_ADD_RMSNORM", "1")


def _setup_device(device_id: int):
    """Initialize HCCL when launched under torchrun; return (rank, world, device)."""
    import torch.distributed as dist

    if dist.is_available() and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        from lite_boost.parallel import initialize_usp

        torch.npu.set_device(int(os.environ.get("RANK", "0")))
        initialize_usp()
        rank = dist.get_rank()
        return rank, dist.get_world_size(), f"npu:{rank}"
    torch.npu.set_device(device_id)
    return 0, 1, f"npu:{device_id}"


def _load_fused(args):
    """Load the TP slice, boost it, attach the MTP head and pack NZ weights."""
    # Registers the torch.npu backend; nothing from the module is referenced.
    importlib.import_module("torch_npu")

    from lite_boost.model.qwen3_5_35b_a3b import (
        BoostOptions, boost_mtp_head, boost_qwen3_5_35b_a3b,
        convert_linear_weights_to_nz, convert_moe_weights_to_nz,
        convert_mtp_weights_to_nz, load_mtp_head, load_qwen3_5_moe_tp,
    )

    rank, world, device = _setup_device(args.device_id)
    model = load_qwen3_5_moe_tp(args.model_dir, rank, world,
                                dtype=torch.float16)
    boost_qwen3_5_35b_a3b(
        model, mode=args.parallel_mode,
        options=BoostOptions(world_size=world, **OPTS[args.opts]))
    # The head shares embed_tokens / lm_head / rotary_emb with the text model,
    # so it has to be built before the model leaves the host.
    head = load_mtp_head(args.model_dir, model, rank, world)
    boost_mtp_head(head, rank, world)
    model.to(device)
    head.to(device)
    model.eval()
    torch.npu.synchronize()

    convert_moe_weights_to_nz(model)
    convert_linear_weights_to_nz(model)
    convert_mtp_weights_to_nz(head)
    torch.npu.synchronize()
    return model, head, rank, device


def _prefill_logits(model, input_ids, device):
    """All-position logits of one prefill forward, on the host as float32."""
    prompt_len = input_ids.shape[1]
    position_ids = torch.arange(
        prompt_len, dtype=torch.long, device=device).view(1, -1)
    # Same request shape as a served prefill (cache included); the returned
    # cache is dropped right away and only the logits are kept.
    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=None,
                    position_ids=position_ids, past_key_values=None,
                    use_cache=True)
    return out.logits[0].float().cpu()


def _last_logits(model, input_ids, lengths, device):
    """Each row's logits at its own last real token, one eager prefill.

    Keeps one row per request, unlike :func:`_prefill_logits`, so a ragged
    batch row can be compared against the same request run alone.
    """
    batch, width = input_ids.shape
    starts = torch.as_tensor(lengths, dtype=torch.long, device=device)
    positions = torch.arange(
        width, dtype=torch.long, device=device).view(1, -1)
    positions = positions.expand(batch, -1)
    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=None,
                    position_ids=positions, past_key_values=None,
                    use_cache=True)
    rows = torch.arange(batch, device=device)
    return out.logits[rows, starts - 1].float().cpu()


def _spec_tokens(decoder, input_ids, max_new_tokens, lengths=None):
    """Prefill and spec-decode; one id list per bucket row.

    Rows past the real request are the bucket's padding, so the caller reads
    the first ``decoder.num_sequences`` entries for request ids and may use
    the rest to check that the padding did not change row 0.

    ``inference_mode``, like the benchmark's decode loop: the captured GDN
    path caches its rms-norm gamma tensors, and a forward that runs with
    autograd enabled next to those inference tensors makes the NPU rms-norm
    op try to save one for backward.
    """
    with torch.inference_mode():
        pending = decoder.prefill(input_ids, lengths)
        emitted = decoder.decode(max_new_tokens - 1)
    return [[int(pending[row])] + emitted[row][:max_new_tokens - 1]
            for row in range(decoder.batch)]


def _plain_tokens(model, text_model, input_ids, max_new_tokens, lengths=None):
    """Greedy decode one ragged request through the plain captured graph.

    The prefill runs the text stack directly (the model's own forward would
    build a causal mask and route the GDN layers off the fast path) and then
    the static-cache step replays with one position per row.  This is the
    non-speculative path; it is the cheapest way to check that each row's
    static KV, conv window and recurrent state stop at its own last token.
    """
    if lengths is None:
        lengths = [input_ids.shape[1]] * input_ids.shape[0]
    return _plain_replay(model, text_model, input_ids, lengths,
                         max_new_tokens)


def _plain_prefill(model, text_model, input_ids, starts, device):
    """Prefill the text stack and take each row's next token from its start."""
    from transformers.cache_utils import DynamicCache

    from lite_boost.model.qwen3_5_35b_a3b import text_forward

    batch, prompt_len = input_ids.shape
    positions = torch.arange(
        prompt_len, dtype=torch.long, device=device).view(1, -1)
    positions = positions.expand(batch, -1)
    cache = DynamicCache(config=text_model.config)
    hidden = text_forward(text_model, input_ids, positions, cache, starts)
    rows = torch.arange(batch, device=device)
    tokens = model.lm_head(hidden[rows, starts - 1]).argmax(dim=-1).tolist()
    return tokens, cache


def _plain_replay(model, text_model, input_ids, lengths, max_new_tokens):
    """Prefill the text stack, then decode through the captured graph."""
    from lite_boost.model import qwen3_5_35b_a3b as adapter

    device = input_ids.device
    starts = torch.as_tensor(lengths, dtype=torch.long, device=device)
    with torch.inference_mode():
        tokens, cache = _plain_prefill(model, text_model, input_ids, starts,
                                       device)
        max_len = input_ids.shape[1] + max_new_tokens + 64
        graph = adapter.DecodeGraph(
            model, adapter.build_static_cache(model, cache, starts, max_len),
            device).capture()
        return _plain_decode(graph, tokens,
                             [int(start) for start in starts],
                             max_new_tokens)


def _plain_decode(graph, tokens, cursor, max_new_tokens):
    """Replay the static-cache graph until each row has ``max_new_tokens``."""
    generated = [[token] for token in tokens]
    for _ in range(max_new_tokens - 1):
        tokens = graph.step(tokens, cursor)
        cursor = [position + 1 for position in cursor]
        for row, token in enumerate(tokens):
            generated[row].append(token)
    return generated


def _ragged_requests(input_ids, lengths):
    """One request per row, distinct past the shared head.

    Equal rows would send every token to the same experts, so a batch that only
    repeated one prompt never exercises the distinct-expert path a deployment
    sees.  Every row keeps the first ``width // 2`` tokens identical -- the
    cached-prefix run below has to keep hitting -- and past that takes its own
    tail: the fixture's tail reversed.  Each rectangle row keeps the fixture's
    remaining tail, so a row that ignored its declared length would prefill
    more text and decode from it.

    Returns the padded rectangle and each request on its own.
    """
    width = input_ids.shape[1]
    shared = input_ids[:, :width // 2]
    heads = [torch.cat([shared, input_ids[:, width // 2:length].flip(-1)], dim=1)
             for length in lengths[:-1]]
    heads.append(input_ids)
    rows = [torch.cat([head, input_ids[:, length:]], dim=1)
            for head, length in zip(heads, lengths)]
    return torch.cat(rows, dim=0), heads


def _load_fixture(model, args, device):
    """Load the fixture prompt and its eager reference logits."""
    with np.load(args.input_ids) as data:
        ids = torch.from_numpy(np.asarray(data["input_ids"], dtype=np.int64))
        positions = torch.from_numpy(
            np.asarray(data["positions"], dtype=np.int64))
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    input_ids = ids.to(device)
    return input_ids, positions, _prefill_logits(model, input_ids, device)


def _spec_decoder(model, head, args, input_ids, device):
    """Build the spec decoder over the fixture's lookahead and warm it up."""
    from lite_boost.model.qwen3_5_35b_a3b import SpecDecoder

    # A round drafts NUM_SPEC tokens past the verified block, so the cache has
    # to cover that lookahead as well as the decode budget.
    max_len = input_ids.shape[1] + args.max_new_tokens + 4 * NUM_SPEC + 64
    decoder = SpecDecoder(
        model, head, max_len, NUM_SPEC, device,
        verify_graph=True, draft_graph=True, batch_buckets=BUCKET_SIZES)
    # Shape warmup: the first capture compiles kernels and runs host copies
    # that accuracy does not measure, and the second prefill exercises reload.
    _ = _spec_tokens(decoder, input_ids, 8)
    return decoder


def _bucket_results(decoder, input_ids, args):
    """Single-row, padded-bucket and prefix-cached requests."""
    from lite_boost.model.qwen3_5_35b_a3b import PrefixCache

    single = _spec_tokens(decoder, input_ids, args.max_new_tokens)[0]
    padded_ids = input_ids.repeat(PADDED_BATCH, 1)
    first = _spec_tokens(decoder, padded_ids, args.max_new_tokens)
    # What the decoder actually ran: 3 real rows padded onto the smallest
    # configured bucket, not just the constants the request was built from.
    padded_batch = int(padded_ids.shape[0])
    padded_bucket = int(decoder.batch)
    reused = _spec_tokens(decoder, padded_ids, args.max_new_tokens)

    # The same request once more, this time continued from a cached head: the
    # prefix is prefilled on its own, then the request's suffix runs from the
    # forked state.  A serving deployment reuses one of a few system prompts
    # this way; the ids must not depend on the split.
    prefix_len = input_ids.shape[1] // 2
    prefix_cache = PrefixCache(decoder.text_model)
    prefix_cache.capture(input_ids[:, :prefix_len])
    decoder.prefix_cache = prefix_cache
    cached = _spec_tokens(decoder, input_ids, args.max_new_tokens)[0]
    # The same bucketed request from the cached prefix: every row shares the
    # head, so the forked state has to broadcast over the padded batch too.
    cached_padded = _spec_tokens(decoder, padded_ids, args.max_new_tokens)
    return {
        "decode_tokens": np.asarray(single, dtype=np.int64),
        "padded_batch": np.asarray(padded_batch),
        "padded_bucket": np.asarray(padded_bucket),
        "padded_decode_tokens": np.asarray(first[0], dtype=np.int64),
        "reused_decode_tokens": np.asarray(reused[0], dtype=np.int64),
        "padded_rows_agree": np.asarray(
            all(row == first[0] for row in first)),
        "prefix_len": np.asarray(prefix_len),
        "prefix_decode_tokens": np.asarray(cached, dtype=np.int64),
        "prefix_padded_decode_tokens": np.asarray(cached_padded[0],
                                                  dtype=np.int64),
        "prefix_padded_rows_agree": np.asarray(
            all(row == cached_padded[0] for row in cached_padded)),
        "prefix_cache": prefix_cache,
    }


class _RaggedBatch(NamedTuple):
    """The ragged request set: declared lengths, padded rows and row requests."""

    lengths: list
    ids: torch.Tensor
    heads: list


def _ragged_batch(input_ids):
    """Build the three-row ragged request and its declared lengths."""
    prompt_len = input_ids.shape[1]
    lengths = sorted({max(1, prompt_len * 3 // 4),
                      max(1, prompt_len * 7 // 8), prompt_len})
    ids, heads = _ragged_requests(input_ids, lengths)
    return _RaggedBatch(lengths, ids, heads)


def _ragged_prefill_results(model, ragged_ids, ragged_heads, ragged_lengths,
                            device):
    """Prefill agreement of each ragged row against the same request alone."""
    # Distinct rows land in different MoE groups, so each batch composition
    # rounds slightly differently and a near-tie can flip a later greedy id.
    # Cosine and top-1 at the last real token check the semantics (same
    # distribution, same next token) without demanding bit equality from fp16
    # kernels.
    ragged_last = _last_logits(model, ragged_ids, ragged_lengths, device)
    ragged_last_single = [
        _last_logits(model, row, [length], device)[0]
        for row, length in zip(ragged_heads, ragged_lengths)]
    ragged_cos = [float(torch.nn.functional.cosine_similarity(a, b, dim=0))
                  for a, b in zip(ragged_last, ragged_last_single)]
    ragged_top1_agree = [
        int(a.argmax()) == int(b.argmax())
        for a, b in zip(ragged_last, ragged_last_single)]
    return ragged_cos, ragged_top1_agree


def _ragged_plain_results(model, decoder, ragged_ids, ragged_heads,
                          ragged_lengths, args):
    """The ragged rows, and each alone, through the plain captured graph."""
    ragged_plain = _plain_tokens(model, decoder.text_model, ragged_ids,
                                 args.max_new_tokens, ragged_lengths)
    ragged_plain_single = [
        _plain_tokens(model, decoder.text_model, row,
                      args.max_new_tokens)[0]
        for row in ragged_heads]
    return ragged_plain, ragged_plain_single


def _ragged_results(model, decoder, input_ids, args, device, prefix_cache):
    """Ragged batch through the spec, cached-prefix and plain paths.

    Every row keeps the fixture prompt past its declared length, so a row that
    ignored that length would prefill the longer text and decode from it; past
    the shared head the rows also carry different content, so they route to
    different experts.  The two short rows have no full-length counterpart, so
    their own single-row requests are the reference; the longest row must
    match the single-row request.
    """
    # The bucket requests left their prefix cache attached; the first ragged
    # pass runs without it and the cached run below re-attaches it explicitly.
    decoder.prefix_cache = None
    batch = _ragged_batch(input_ids)
    ragged_cos, ragged_top1_agree = _ragged_prefill_results(
        model, batch.ids, batch.heads, batch.lengths, device)
    ragged = _spec_tokens(decoder, batch.ids, args.max_new_tokens,
                          batch.lengths)
    ragged_single = [_spec_tokens(decoder, row, args.max_new_tokens)[0]
                     for row in batch.heads[:-1]]
    decoder.prefix_cache = prefix_cache
    ragged_cached = _spec_tokens(decoder, batch.ids, args.max_new_tokens,
                                 batch.lengths)
    decoder.prefix_cache = None
    ragged_plain, ragged_plain_single = _ragged_plain_results(
        model, decoder, batch.ids, batch.heads, batch.lengths, args)
    real = len(batch.lengths)
    return {
        "ragged_lengths": np.asarray(batch.lengths, dtype=np.int64),
        "ragged_decode_tokens": np.asarray(ragged[:real], dtype=np.int64),
        "ragged_single_decode_tokens": np.asarray(ragged_single,
                                                  dtype=np.int64),
        "ragged_bucket_rows_agree": np.asarray(
            all(row == ragged[0] for row in ragged[real:])),
        "ragged_prefill_cos": np.asarray(ragged_cos, dtype=np.float32),
        "ragged_prefill_top1_agree": np.asarray(ragged_top1_agree),
        "ragged_prefix_decode_tokens": np.asarray(ragged_cached[:real],
                                                  dtype=np.int64),
        "ragged_plain_decode_tokens": np.asarray(ragged_plain,
                                                 dtype=np.int64),
        "ragged_plain_single_decode_tokens": np.asarray(
            ragged_plain_single, dtype=np.int64),
    }


def _measure_fused(model, head, args, device):
    """Run the single-row, padded-bucket and prefix-cache requests."""
    input_ids, positions, all_logits = _load_fixture(model, args, device)
    decoder = _spec_decoder(model, head, args, input_ids, device)
    bucketed = _bucket_results(decoder, input_ids, args)
    ragged = _ragged_results(model, decoder, input_ids, args, device,
                             bucketed.pop("prefix_cache"))
    decoder.close()
    payload = {"logits": all_logits[positions].numpy(),
               "top1": all_logits.argmax(-1).numpy().astype(np.int64)}
    payload.update(bucketed)
    payload.update(ragged)
    return payload


def _shutdown_dist():
    """Tear down the torchrun process group, if one was initialized."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def _run_fused(args):
    """LiteBoost sharding + fused ops + the captured spec-decode path."""
    _setup_env()
    model, head, rank, device = _load_fused(args)
    payload = _measure_fused(model, head, args, device)
    if rank == 0:
        np.savez(args.out, **payload)
        logger.info("saved logits %s, %d decode tokens, padded batch %d on "
                    "bucket %d, reused ids identical=%s to %s",
                    tuple(payload["logits"].shape),
                    payload["decode_tokens"].size, PADDED_BATCH,
                    BUCKET_SIZES[-1],
                    bool(np.array_equal(payload["padded_decode_tokens"],
                                        payload["reused_decode_tokens"])),
                    args.out)
    _shutdown_dist()


def main():
    """Write the reference fixture, or run the fused accuracy measurement."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    if args.mode == "reference":
        if args.device == "npu":
            _write_reference_npu(args)
        else:
            _write_reference(args)
        return
    _run_fused(args)


if __name__ == "__main__":
    main()
