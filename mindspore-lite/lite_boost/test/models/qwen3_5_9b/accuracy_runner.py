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

``--mode reference`` is an offline tool, not something the test runs: it loads
the untouched checkpoint from transformers (no LiteBoost import, no sharding,
no patched forward) and writes ``accuracy_reference.npz`` next to the test.
One fixture covers both request kinds -- the fixed text prompt and one image
request -- so the tests read all their inputs from the same file and a plain
Python forward never has to run inside the test.  Each half records a prefill
reference plus a greedy decode roll-out (``--max-new-tokens``, default 32)
with the margin that chose every token.  The text half runs float32 on the
host; the image half runs bf16 on the NPU for the reason given at
``_image_reference``, so generating the fixture needs one free card.

    accuracy_runner.py --mode reference --model-dir <bf16 dir> \
        --image <sample image> --out accuracy_reference.npz

The image is a required input of the image half; without ``--image`` the
fixture is text-only. The sample image is not checked in (see the test README
for where to download one).

``--mode fused`` runs the boosted model on the NPUs through the same pooled
prefill and decode graphs a request uses, and writes logits at the fixture's
prefill positions, a top-1 id for every prompt position, and the greedy decode
sequence (``--max-new-tokens`` ids).  ``--kind`` selects the keys it reads:
``text`` uses the fixture's ``input_ids`` so both sides see one prompt
independent of the tokenizer version, ``image`` replays the fixture's stored
vision embeds (plus the placeholder ``input_ids`` and M-RoPE metadata) and
skips the vision tower on both sides.

To A/B the tester's own request, ``--mode reference`` accepts ``--text-file``
(the prompt is used as-is, no truncation) next to ``--image``; the resulting
fixture is then handed to the pytest case through ``--reference`` (see
``README.md``).

    torchrun --nproc_per_node=2 accuracy_runner.py --mode fused \
        --model-dir <bf16 dir> --input-ids accuracy_reference.npz --out x.npz \
        [--kind text|image] [--parallel-mode tp|cp]
"""
from __future__ import annotations

import argparse
import logging
import os
import time

import numpy as np
import torch

from image_inputs import (DEFAULT_IMAGE_PROMPT, IMAGE_KEY_MAP,
                          build_image_inputs)
from presets import OPTS

logger = logging.getLogger(__name__)

# The fused side reads the pooled prefill output buffer, like the request path.
# pylint: disable=protected-access

SEED_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Artificial intelligence systems reason over long contexts, and prefilling "
    "those contexts dominates the end-to-end latency of large language models. "
)

# Positions whose full logits are part of the fixture, evenly spread over the
# 64-token prompt and ending on the last token.  The fixture stays small (four
# vocab-sized vectors) while still covering early and late context.
REFERENCE_POSITIONS = (15, 31, 47, 63)
PROMPT_LEN = 64
# Same prefill buckets the benchmark sweeps; the fused run captures all of them
# and lets the runner pick the smallest one that holds the prompt.
DEFAULT_BUCKETS = (128, 256, 512, 1024, 2048)
# Not a latency warmup: the eager steps before each capture compile kernels and
# run the host-side copies, and a copy inside the capture fails (107030), so
# the capture needs them even though accuracy does not measure time.
NUM_WARMUP = 2

# Decode half default: the same budget the perf sweep uses, so the accuracy
# case and the latency case exercise the same number of decode steps.  Token
# position 0 is the prefill token; positions 1..N-1 come from the decode graph.
# Only ids and margins are stored: the decode graph's logits live in a static
# output buffer that each replay overwrites, so a test cannot sample them
# without a new hook inside the adapter -- the id sequence is the gate.
DEFAULT_MAX_NEW_TOKENS = 32
# Matches the test's DECISIVE_MARGIN.  Generation refuses a fixture whose
# FIRST decoded token is a near tie: with free-running greedy, a flipped first
# token makes every later one incomparable, so the case would silently stop
# testing decode.
DECISIVE_MARGIN = 1.0


def _positive_int(value):
    """Argparse type for counts that must be at least one."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return number


def _parse_args():
    """Parse the command-line arguments for either mode."""
    parser = argparse.ArgumentParser(description="Qwen3.5-9B logits reference.")
    parser.add_argument("--model-dir", type=str, required=True)
    parser.add_argument("--mode", choices=("reference", "fused"), required=True)
    parser.add_argument("--kind", choices=("text", "image"), default="text",
                        help="Request kind; picks the fixture keys (fused mode)")
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--input-ids", type=str, default=None,
                        help="npz fixture whose inputs to reuse (fused mode)")
    parser.add_argument("--text-file", type=str, default=None,
                        help="UTF-8 file holding the reference prompt, used "
                             "as-is instead of the built-in seed prompt")
    parser.add_argument("--image", default=None,
                        help="Image to build the image half of the reference "
                             "fixture from; without it the fixture is "
                             "text-only")
    parser.add_argument("--parallel-mode", default="tp", choices=("tp", "cp"),
                        help="Multi-card scheme used when WORLD_SIZE > 1.")
    parser.add_argument("--device-id", type=int, default=0,
                        help="NPU index inside ASCEND_RT_VISIBLE_DEVICES for "
                             "1p runs (reference image half or fused run).")
    parser.add_argument("--opts", default="mid", choices=sorted(OPTS),
                        help="Optimization preset for --mode fused; the perf "
                             "runner's presets are the same dictionaries.")
    parser.add_argument("--max-new-tokens", type=_positive_int,
                        default=DEFAULT_MAX_NEW_TOKENS,
                        help="Greedy decode steps per half, including the token "
                             "prefill produces; use one value for reference and "
                             "fused so the sequences line up.")
    return parser.parse_args()


def _make_prompt(tokenizer, length: int):
    seed = tokenizer(SEED_TEXT, add_special_tokens=False).input_ids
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


def _load_input_ids(args):
    """Reuse the fixture prompt, or tokenize the built-in / supplied text."""
    if args.input_ids:
        with np.load(args.input_ids) as data:
            ids = torch.from_numpy(np.asarray(data["input_ids"], dtype=np.int64))
        # The fixture stores the prompt as a flat [prompt_len] vector.
        return ids.unsqueeze(0) if ids.dim() == 1 else ids
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    text = _custom_text(args)
    if text is None:
        return _make_prompt(tokenizer, PROMPT_LEN)
    # No truncation and no chat template: the caller's text is the request,
    # so the fixture and the fused run see exactly the same token ids.
    ids = tokenizer(text, add_special_tokens=False).input_ids
    if not ids:
        raise ValueError("the supplied prompt tokenized to an empty sequence")
    return torch.tensor([ids], dtype=torch.long)


def _decode_reference(model, max_new_tokens, prefill, first=None):
    """Greedy decode reference: the ids plus the margin that chose each one.

    A manual loop rather than ``model.generate``: the checkpoint's generation
    config could apply logits processors (penalties, watermarks) that the
    boosted path's raw argmax never sees, and "exactly ``max_new_tokens``,
    never stop on EOS" is a stop-criteria puzzle there.  The loop mirrors what
    the decode graph does -- argmax, feed the token back, no stop -- so a
    flipped id is a real disagreement.  Entry ``i`` comes from the logits after
    ``i`` forwards, matching the pooled side's position numbering (position 0
    is the prefill token).

    ``prefill`` returns the first forward's output (with cache).  ``first``
    lets a caller that already ran it -- the image half replays its vision
    embeds once and judges the same forward -- pass that output in instead.
    """
    tokens = []
    margins = []
    with torch.no_grad():
        out = prefill() if first is None else first
        cache = out.past_key_values
        step_logits = out.logits[0, -1].float()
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
            f"make every later token incomparable -- use another prompt/image")
    logger.info("reference: greedy decode %d tokens, first-token margin %.3f",
                max_new_tokens, margins[0])
    return {
        "decode_tokens": np.asarray(tokens, dtype=np.int64),
        "decode_margins": np.asarray(margins, dtype=np.float32),
    }


def _text_reference(args, model):
    """Fixed text prompt: reuse the fixture prompt, or tokenize the seed text."""
    input_ids = _load_input_ids(args)
    start = time.time()
    with torch.no_grad():
        logits = model(input_ids=input_ids, use_cache=False).logits.float()
    logger.info("reference: prefill %d tokens in %.1fs",
                input_ids.shape[1], time.time() - start)

    if _custom_text(args) is None:
        positions = torch.tensor(REFERENCE_POSITIONS)
    else:
        # The built-in prompt has its documented four positions; a caller's
        # prompt keeps its own length, so sample quarter/half/three-quarter/last.
        positions = sampled_positions(input_ids.shape[1])
    payload = {
        "input_ids": input_ids[0].numpy(),
        "positions": positions.numpy(),
        "logits": logits[0].index_select(0, positions).numpy(),
        "top1": logits[0].argmax(-1).numpy().astype(np.int64),
    }
    payload.update(_decode_reference(
        model, args.max_new_tokens,
        lambda: model(input_ids=input_ids, use_cache=True)))
    return payload


def _replay_image_prefill(model, inputs, image_embeds):
    """Stock forward on stored vision embeds, with the vision tower skipped.

    Mirrors ``graph_decode._prepare_prefill_inputs``: embed the prompt,
    splice the embeds into the placeholder span, build the M-RoPE positions
    from ``input_ids`` + ``mm_token_type_ids`` + ``image_grid_thw`` (the model
    cannot derive them from ``inputs_embeds`` alone), then run one forward.
    Both fixture sides use this path, so the only thing the case measures is
    the language tower LiteBoost actually changes.
    """
    text_model = model.model
    device = image_embeds.device
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    inputs_embeds = text_model.get_input_embeddings()(input_ids)
    image_mask, _ = text_model.get_placeholder_mask(
        input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(
        image_mask, image_embeds.to(inputs_embeds.dtype))
    position_ids = text_model.compute_3d_position_ids(
        input_ids=input_ids,
        image_grid_thw=inputs["image_grid_thw"].to(device),
        video_grid_thw=None,
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        past_key_values=None,
        mm_token_type_ids=inputs["mm_token_type_ids"].to(device),
    )
    if isinstance(position_ids, tuple):
        position_ids = position_ids[0]
    return model(inputs_embeds=inputs_embeds, position_ids=position_ids,
                 attention_mask=attention_mask, use_cache=True)


def _image_reference(args):
    """One image request through the stock checkpoint, in the deployed dtype.

    The image half runs bf16 on the NPU rather than float32 on the host because
    the vision tower's bf16 rounding dwarfs the text tower's: at one
    image-token position the float32 and bf16 runs are only cosine 0.66 apart
    on the same CPU host (0.77 across host and NPU), while the boosted run is
    0.9977+ from the stock bf16 run. Judging LiteBoost against float32 would
    need a tolerance wide enough to hide real regressions, so the image
    baseline is the stock model in the arithmetic the deployment actually
    uses. LiteBoost still has to reproduce a run it did not produce.

    The vision tower runs once here and only its output is frozen, as float32
    (bf16 -> float32 is lossless): the fixture then replays the embeds on both
    sides.  A fixture that stored pixel values instead would make the image
    case depend on the processor and vision weights of whichever transformers
    release generated it -- and neither side of the comparison is supposed to
    be testing the tower.
    """
    import torch_npu  # noqa: F401  # pylint: disable=unused-import  (npu backend)
    from transformers import AutoModelForImageTextToText

    torch.npu.set_device(args.device_id)
    device = f"npu:{args.device_id}"
    _, inputs = build_image_inputs(args.model_dir, args.image,
                                   DEFAULT_IMAGE_PROMPT)
    length = inputs["input_ids"].shape[1]
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, attn_implementation="eager",
        low_cpu_mem_usage=True).to(device).eval()
    start = time.time()
    with torch.no_grad():
        image_embeds = torch.cat(
            model.model.get_image_features(
                inputs["pixel_values"].to(device),
                inputs["image_grid_thw"].to(device),
                return_dict=True).pooler_output, dim=0).float().cpu()
    vision_seconds = time.time() - start
    start = time.time()
    with torch.no_grad():
        prefill = _replay_image_prefill(
            model, inputs, image_embeds.to(device))
        logits = prefill.logits[0].float().cpu()
    logger.info("reference: image prefill %d tokens in %.1fs (bf16, %s; "
                "vision %d tokens in %.1fs, replayed from stored embeds)",
                length, time.time() - start, device, image_embeds.shape[0],
                vision_seconds)

    positions = sampled_positions(length)
    payload = {
        "image_input_ids": inputs["input_ids"].numpy(),
        "image_attention_mask": inputs["attention_mask"].numpy(),
        "image_grid_thw": inputs["image_grid_thw"].numpy(),
        "image_mm_token_type_ids": inputs["mm_token_type_ids"].numpy(),
        "image_embeds": image_embeds.numpy(),
        "image_positions": positions.numpy(),
        "image_logits": logits.index_select(0, positions).numpy(),
        "image_top1": logits.argmax(-1).numpy().astype(np.int64),
        "image_prompt": np.asarray(DEFAULT_IMAGE_PROMPT),
        "image_source": np.asarray(os.path.basename(args.image)),
        "image_dtype": np.asarray("bfloat16"),
    }
    decode = _decode_reference(model, args.max_new_tokens, prefill=None,
                               first=prefill)
    payload.update({f"image_{name}": value for name, value in decode.items()})
    return payload


def _write_reference(args):
    """Stock transformers: no LiteBoost import, no sharding, no patches."""
    from transformers import AutoModelForImageTextToText

    # A caller-supplied text prompt produces a text-only fixture: the image
    # half would load a model on the NPU and replay an unrelated request.
    text_only = _custom_text(args) is not None or args.image is None
    payload = {} if text_only else _image_reference(args)

    start = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, dtype=torch.float32, attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    model.eval()
    logger.info("reference: loaded on CPU in %.1fs (float32)",
                time.time() - start)
    payload.update(_text_reference(args, model))
    payload.update(model=np.asarray(args.model_dir),
                   dtype=np.asarray("float32"))
    np.savez(args.out, **payload)
    halves = (f"text {payload['logits'].shape} at positions "
              f"{payload['positions'].tolist()}")
    if "image_logits" in payload:
        halves += (f", image {payload['image_logits'].shape} at positions "
                   f"{payload['image_positions'].tolist()}")
    logger.info("wrote %s: %s, top-1 for every position, and %d decode "
                "tokens per half", args.out, halves,
                payload["decode_tokens"].size)


def _setup_device(device_id: int):
    """Initialize HCCL when launched under torchrun; return (rank, world, device)."""
    import torch.distributed as dist

    if dist.is_available() and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        from lite_boost.parallel import initialize_usp

        initialize_usp()
        rank = dist.get_rank()
        return rank, dist.get_world_size(), f"npu:{rank}"
    torch.npu.set_device(device_id)
    return 0, 1, f"npu:{device_id}"


def _fixture_tensor(data, key, dtype=None, where=""):
    """Read one fixture array, naming the key when it is missing."""
    array = data.get(key)
    if array is None:
        raise KeyError(
            f"{where} has no {key!r}; regenerate it with accuracy_runner.py "
            f"--mode reference")
    return torch.from_numpy(np.asarray(array, dtype=dtype))


def _fused_inputs(args, device):
    """Load the request tensors from the fixture and place them on the device."""
    if not args.input_ids:
        raise ValueError("--mode fused needs --input-ids: the fixture pins the "
                         "exact prompt / image both sides see")
    with np.load(args.input_ids) as data:
        if args.kind == "image":
            tensors = {name: _fixture_tensor(data, key, where=args.input_ids)
                       for name, key in IMAGE_KEY_MAP.items()}
            positions = _fixture_tensor(
                data, "image_positions", np.int64, args.input_ids)
        else:
            tensors = {"input_ids": _fixture_tensor(
                data, "input_ids", np.int64, args.input_ids)}
            positions = _fixture_tensor(
                data, "positions", np.int64, args.input_ids)
    input_ids = tensors.pop("input_ids")
    # The text fixture stores a flat [prompt_len] prompt; the image fixture
    # stores the processor's batched tensors directly.
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    # Positions stay on the host: they index the CPU logits the fused run saves.
    return (input_ids.to(device),
            {name: tensor.to(device) for name, tensor in tensors.items()},
            positions)


def _load_fused(args):
    """Load, shard and place the boosted model; returns its rank."""
    # Multi-card accuracy must be reproducible run to run: pin HCCL to its
    # deterministic algorithm set before torch_npu initializes the comm domain.
    # Only the accuracy path sets this; the perf sweep leaves HCCL at default.
    os.environ.setdefault("HCCL_DETERMINISTIC", "true")
    import torch_npu  # noqa: F401  # pylint: disable=unused-import  (npu backend)
    from transformers import AutoModelForImageTextToText

    from lite_boost.model.qwen3_5_9b import boost_qwen3_5_9b

    rank, world, device = _setup_device(args.device_id)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, torch_dtype=torch.bfloat16, attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    # The preset dictionaries live in presets.py, shared with perf_runner, so
    # the case judges the same fused path the benchmark measured.
    boost_qwen3_5_9b(
        model, world_size=world, mode=args.parallel_mode,
        graph_mode=True, bucketed_prefill=True, **OPTS[args.opts],
    )
    model.to(device).eval()
    return model, rank, device


def _measure_fused(model, args, device):
    """Run the pooled prefill and decode; return logits, positions and ids."""
    from lite_boost.model.qwen3_5_9b.runner import Qwen35GraphRunner

    input_ids, extra, positions = _fused_inputs(args, device)
    if input_ids.shape[1] > max(DEFAULT_BUCKETS):
        raise ValueError(
            f"prompt is {input_ids.shape[1]} tokens, larger than the biggest "
            f"bucket {max(DEFAULT_BUCKETS)}")
    timing = {}
    # stop_token_ids=() keeps an EOS from shortening the comparison: the
    # reference was generated with the same fixed budget.
    runner = Qwen35GraphRunner(
        model, buckets=DEFAULT_BUCKETS, max_new_tokens=args.max_new_tokens,
        device=device, num_warmup=NUM_WARMUP, stop_token_ids=())
    runner.warmup(timing=timing)
    next_tok, _ = runner.prefill(input_ids, timing=timing, **extra)
    if "real_len" not in timing:
        raise KeyError("real_len")
    real_len = timing["real_len"]
    # Decode replays do not touch the pooled prefill output buffer, so the
    # prefill logits stay readable after the decode half runs.
    with torch.no_grad():
        all_logits = model.lm_head(
            runner.last_prefill_hidden[:, :real_len, :])[0].float().cpu()
    tokens = runner.decode(next_tok, real_len,
                           max_new_tokens=args.max_new_tokens,
                           timing=timing)
    return all_logits, positions, tokens, timing


def _shutdown_dist():
    """Tear down the torchrun process group, if one was initialized."""
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def _run_fused(args):
    """LiteBoost sharding + fused ops + the pooled prefill/decode graphs."""
    model, rank, device = _load_fused(args)
    all_logits, positions, tokens, timing = _measure_fused(model, args, device)

    if rank == 0:
        np.savez(
            args.out,
            logits=all_logits[positions].numpy(),
            top1=all_logits.argmax(-1).numpy().astype(np.int64),
            decode_tokens=np.asarray(tokens, dtype=np.int64),
            # Post-warmup replay timings, saved so the accuracy case can log
            # the latency of the run it just judged; no case asserts on them.
            prefill_seconds=np.array(timing.get("prefill_total", 0.0)),
            decode_seconds=np.array(timing.get("decode_replay", 0.0)),
        )
        logger.info("saved logits %s at positions %s and %d decode tokens "
                    "(kind=%s, bucket=%s) from mode=fused to %s",
                    tuple(all_logits.shape), positions.tolist(), len(tokens),
                    args.kind, timing["bucket"], args.out)
        # Same split the performance benchmark reports, so an image request's
        # latency is visible without a separate A/B script.
        prefill_ms = (timing.get("reset", 0.0) + timing.get("copy", 0.0)
                      + timing.get("replay", 0.0)) * 1000.0
        logger.info("fused timing: prefill %d tokens %.2f ms, TTFT %.2f ms, "
                    "decode %.2f ms/tok",
                    timing.get("real_len", 0), prefill_ms,
                    timing.get("prefill_total", 0.0) * 1000.0,
                    timing.get("decode_per_tok_ms", 0.0))
    _shutdown_dist()


def main():
    """Write the reference fixture or dump the fused logits, per ``--mode``."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    if args.mode == "reference":
        _write_reference(args)
        return
    _run_fused(args)


if __name__ == "__main__":
    main()
