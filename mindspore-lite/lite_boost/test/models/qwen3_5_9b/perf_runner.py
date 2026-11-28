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
"""Qwen3.5-9B LiteBoost prefill/decode benchmark (1p / TP / CP).

Usage (single card), from the directory holding this file::

    python perf_runner.py --model-dir /path/Qwen3.5-9B

or under torchrun for multi-card, ``--parallel-mode`` picking the scheme::

    torchrun --nproc_per_node=2 perf_runner.py --model-dir /path/Qwen3.5-9B \
        [--parallel-mode tp|cp]

One run sweeps both text (``--lengths``) and images (``--image-sizes``, default
256/512/1024); ``--kind text|image`` narrows it to one half.  The image content
is random noise with a fixed seed: the vision tower's latency does not depend
on it, and the accuracy case keeps the real photograph.

The script loads a bf16 checkpoint through the lite_boost adapter, applies the
selected optimization preset (``--opts``), then sweeps the prefill buckets
128/256/512/1024/2048 with one
``Qwen35GraphRunner``: startup captures every bucket's prefill graph and the
single decode graph once, and each request only replays them. Per shape it
reports

* ``prefill_ms`` -- cache reset + static-input copy + prefill graph replay,
  the same split the adapter's 403 baseline reports;
* ``first_token_ms`` -- TTFT, which adds input preparation and ``lm_head``;
* ``decode_ms_per_tok`` -- steady-state replay of the decode graph, first token
  excluded (it comes from prefill).

Image requests additionally report ``prep_ms`` -- the vision tower plus the
text embedding, run eagerly before the graph replay and included in TTFT.  The
tower is replicated on every rank, so TP/CP cannot shorten it.

It lives next to the model tests because it *is* their performance harness:
``test_qwen3_5_9b.py --mode perf`` launches it once through torchrun and checks
the numbers it reports, so the benchmark and the case that guards it cannot
drift apart. ``python/model/qwen3_5_9b/`` keeps only the model adapter itself.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch_npu  # noqa: F401  # pylint: disable=unused-import  (npu backend)

from image_inputs import build_image_request, load_processor
from presets import OPTS

logger = logging.getLogger(__name__)

DEFAULT_BUCKETS = (128, 256, 512, 1024, 2048)
DEFAULT_IMAGE_SIZES = (256, 512, 1024)
MAX_NEW_TOKENS = 32
NUM_WARMUP = 2
SEED_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "Artificial intelligence systems reason over long contexts, and prefilling "
    "those contexts dominates the end-to-end latency of large language models. "
)


def _setup_device(device_id: int):
    """Initialize HCCL when launched under torchrun; return (rank, world, device)."""
    if dist.is_available() and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        from lite_boost.parallel import initialize_usp

        initialize_usp()
        rank = dist.get_rank()
        return rank, dist.get_world_size(), f"npu:{rank}"
    torch.npu.set_device(device_id)
    return 0, 1, f"npu:{device_id}"


def _parse_ints(text: str):
    """Parse a comma-separated integer list."""
    return tuple(int(part) for part in text.split(",") if part.strip())


def _make_prompt(tokenizer, length: int, device: str):
    """Build a deterministic prompt of exactly ``length`` token ids."""
    seed_ids = tokenizer(SEED_TEXT, add_special_tokens=False).input_ids
    if not seed_ids:
        raise ValueError("tokenizer produced an empty seed prompt")
    repeats = (length + len(seed_ids) - 1) // len(seed_ids)
    ids = (seed_ids * repeats)[:length]
    return torch.tensor([ids], dtype=torch.long, device=device)


def _load_model(model_dir: str, world_size: int, opts: str, device: str,
                parallel_mode: str = "tp"):
    """Load the bf16 checkpoint, boost it, and place it on the device."""
    from transformers import AutoModelForImageTextToText

    from lite_boost.model.qwen3_5_9b import boost_qwen3_5_9b

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, attn_implementation="eager",
        low_cpu_mem_usage=True,
    )
    logger.info("%s", f"  load (CPU): {time.time() - t0:.1f}s")

    t0 = time.time()
    boost_qwen3_5_9b(
        model, world_size=world_size, mode=parallel_mode,
        graph_mode=True, bucketed_prefill=True, **OPTS[opts],
    )
    logger.info("%s", f"  boost: {time.time() - t0:.1f}s")

    t0 = time.time()
    model.to(device).eval()
    torch_npu.npu.synchronize()
    logger.info("%s", f"  to({device}): {time.time() - t0:.1f}s")
    return model


def _sync_ranks():
    """Wait for every rank to finish graph capture before timing anything."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _bench_length(runner, tokenizer, length: int, max_new_tokens: int, device: str):
    """Replay one request and report its prefill and decode latency."""
    input_ids = _make_prompt(tokenizer, length, device)
    timing = {}
    out_ids = runner.generate(
        input_ids, attention_mask=torch.ones_like(input_ids),
        max_new_tokens=max_new_tokens, timing=timing,
    )
    decode_ms = timing.get("decode_per_tok_ms", 0.0)
    return {
        "prefill_tokens": length,
        "prefill_bucket": timing.get("bucket", length),
        "prefill_ms": (timing.get("reset", 0.0) + timing.get("copy", 0.0)
                       + timing.get("replay", 0.0)) * 1000.0,
        "first_token_ms": timing.get("prefill_total", 0.0) * 1000.0,
        "decode_tokens": len(out_ids),
        "decode_ms_per_tok": decode_ms,
        "decode_tok_per_s": 1000.0 / decode_ms if decode_ms else 0.0,
        "output_ids": out_ids,
    }


def _synthetic_image(size: int):
    """Return a deterministic RGB image of ``size`` x ``size`` pixels.

    The vision tower's latency does not depend on the pixels, and the accuracy
    case covers the real photograph, so a seeded noise image is enough here.
    """
    from PIL import Image

    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)
    return Image.fromarray(pixels, mode="RGB")


def _vision_tokens(processor, grid):
    """Vision tokens left after the 2x2 spatial merge."""
    merge = int(getattr(processor.image_processor, "merge_size", 2))
    return int(grid[0] * grid[1] * grid[2] // (merge * merge))


def _bench_image(runner, processor, size: int, max_new_tokens: int, device: str):
    """Replay one image request and report vision, prefill and decode latency."""
    inputs = build_image_request(processor, _synthetic_image(size))
    prompt_len = inputs["input_ids"].shape[1]
    if prompt_len > max(DEFAULT_BUCKETS):
        raise ValueError(
            f"{size}x{size} needs {prompt_len} tokens, more than the largest "
            f"bucket {max(DEFAULT_BUCKETS)}")
    vision_tokens = _vision_tokens(processor, inputs["image_grid_thw"][0])
    device_inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
    # The capture warmed a text-only prefill, so the vision tower is cold; one
    # untimed image request keeps lazy init out of the measurement.
    runner.prefill(**device_inputs)
    timing = {}
    out_ids = runner.generate(**device_inputs, max_new_tokens=max_new_tokens,
                              timing=timing)
    decode_ms = timing.get("decode_per_tok_ms", 0.0)
    return {
        "image_size": size,
        "vision_tokens": vision_tokens,
        "prefill_tokens": prompt_len,
        "prefill_bucket": timing.get("bucket", 0),
        "prep_ms": timing.get("prep", 0.0) * 1000.0,
        "prefill_ms": (timing.get("reset", 0.0) + timing.get("copy", 0.0)
                       + timing.get("replay", 0.0)) * 1000.0,
        "first_token_ms": timing.get("prefill_total", 0.0) * 1000.0,
        "decode_tokens": len(out_ids),
        "decode_ms_per_tok": decode_ms,
        "decode_tok_per_s": 1000.0 / decode_ms if decode_ms else 0.0,
        "output_ids": out_ids,
    }


def _run_text_sweep(runner, tokenizer, args, device: str, lengths, rank: int):
    """Replay one text request per bucket and return the timing rows."""
    rows = []
    for length in lengths:
        if rank == 0:
            logger.info("%s", f"[bench] prefill {length} tokens + "
                              f"{args.max_new_tokens} decode tokens ...")
        row = _bench_length(runner, tokenizer, length, args.max_new_tokens,
                            device)
        if rank == 0:
            reply = tokenizer.decode(row.pop("output_ids"),
                                     skip_special_tokens=True)
            logger.info("%s", f"  prefill {row['prefill_ms']:.2f} ms, "
                              f"decode {row['decode_ms_per_tok']:.2f} ms/tok, "
                              f"reply={reply[:60]!r}")
        rows.append(row)
    return rows


def _run_image_sweep(runner, processor, args, device: str, sizes, rank: int):
    """Replay one synthetic image request per resolution."""
    rows = []
    for size in sizes:
        if rank == 0:
            logger.info("%s", f"[bench] image {size}x{size} + "
                              f"{args.max_new_tokens} decode tokens ...")
        row = _bench_image(runner, processor, size, args.max_new_tokens,
                           device)
        if rank == 0:
            row.pop("output_ids")
            logger.info("%s", f"  vision {row['vision_tokens']} tokens, "
                              f"prep {row['prep_ms']:.2f} ms, "
                              f"prefill {row['prefill_ms']:.2f} ms, "
                              f"TTFT {row['first_token_ms']:.2f} ms, "
                              f"decode {row['decode_ms_per_tok']:.2f} ms/tok")
        rows.append(row)
    return rows


def _log_results(rows, startup, rank: int):
    """Print the prefill/decode table and the startup numbers on rank 0."""
    if rank != 0:
        return
    logger.info("%s", "=" * 92)
    logger.info("%s", f"{'prefill':>8} {'bucket':>7} {'prefill(ms)':>12} "
                      f"{'TTFT(ms)':>10} {'decode(ms/tok)':>15} {'decode(tok/s)':>14}")
    for row in rows:
        logger.info("%s", f"{row['prefill_tokens']:>8} {row['prefill_bucket']:>7} "
                          f"{row['prefill_ms']:>12.2f} {row['first_token_ms']:>10.2f} "
                          f"{row['decode_ms_per_tok']:>15.2f} "
                          f"{row['decode_tok_per_s']:>14.2f}")
    logger.info("%s", "=" * 92)
    capture = {key.rsplit("_", 1)[-1]: round(val, 2)
               for key, val in startup.items() if key.startswith("init_capture_")}
    logger.info("%s", f"startup: prefill capture {capture} s, "
                      f"decode capture {startup.get('decode_capture', 0.0):.2f} s")


def _log_image_results(rows, startup, rank: int):
    """Print the image table and the startup numbers on rank 0."""
    if rank != 0:
        return
    logger.info("%s", "=" * 100)
    logger.info("%s", f"{'image':>6} {'vision':>7} {'tokens':>7} {'bucket':>7} "
                      f"{'prep(ms)':>10} {'prefill(ms)':>12} {'TTFT(ms)':>10} "
                      f"{'decode(ms/tok)':>15}")
    for row in rows:
        logger.info("%s", f"{row['image_size']:>6} {row['vision_tokens']:>7} "
                          f"{row['prefill_tokens']:>7} {row['prefill_bucket']:>7} "
                          f"{row['prep_ms']:>10.2f} {row['prefill_ms']:>12.2f} "
                          f"{row['first_token_ms']:>10.2f} "
                          f"{row['decode_ms_per_tok']:>15.2f}")
    logger.info("%s", "=" * 100)
    capture = {key.rsplit("_", 1)[-1]: round(val, 2)
               for key, val in startup.items() if key.startswith("init_capture_")}
    logger.info("%s", f"startup: prefill capture {capture} s, "
                      f"decode capture {startup.get('decode_capture', 0.0):.2f} s")


def _parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Qwen3.5-9B LiteBoost prefill/decode benchmark.")
    parser.add_argument("--model-dir", type=str, required=True,
                        help="Hugging Face bf16 checkpoint.")
    parser.add_argument("--device-id", type=int, default=0,
                        help="NPU index inside ASCEND_RT_VISIBLE_DEVICES for "
                             "1p runs.")
    parser.add_argument("--lengths", type=str,
                        default=",".join(map(str, DEFAULT_BUCKETS)),
                        help="Comma-separated prefill token counts to sweep.")
    parser.add_argument("--kind", default="both",
                        choices=("both", "text", "image"),
                        help="Sweep text prompts, one synthetic image per "
                             "resolution, or both (default: both).")
    parser.add_argument("--image-sizes", type=str,
                        default=",".join(map(str, DEFAULT_IMAGE_SIZES)),
                        help="Comma-separated square resolutions for "
                             "--kind image.")
    parser.add_argument("--opts", default="mid", choices=sorted(OPTS),
                        help="Optimization preset.")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
                        help="Decode tokens per shape, including the one "
                             "prefill produces.")
    parser.add_argument("--parallel-mode", default="tp", choices=("tp", "cp"),
                        help="Multi-card scheme used when WORLD_SIZE > 1.")
    parser.add_argument("--json-out", type=str, default=None,
                        help="Write the benchmark dict to this JSON file.")
    return parser.parse_args()


def _resolve_lengths(args):
    """Validate ``--lengths`` against the buckets the run captures."""
    lengths = _parse_ints(args.lengths)
    if not lengths:
        raise ValueError("--lengths is empty")
    missing = [length for length in lengths if length > max(DEFAULT_BUCKETS)]
    if missing:
        raise ValueError(
            f"lengths {missing} exceed the largest bucket {max(DEFAULT_BUCKETS)}")
    return lengths


def _resolve_sweep(args):
    """Return the text lengths and image sizes the requested kind sweeps."""
    lengths = _resolve_lengths(args) if args.kind in ("both", "text") else ()
    if args.kind == "text":
        return lengths, ()
    sizes = _parse_ints(args.image_sizes)
    if not sizes:
        raise ValueError("--image-sizes is empty")
    return lengths, sizes


def _build_runner(args, world_size, device):
    """Load the boosted model and build the graph runner plus its processor."""
    model = _load_model(args.model_dir, world_size, args.opts, device,
                        args.parallel_mode)

    from lite_boost.model.qwen3_5_9b.runner import Qwen35GraphRunner

    processor = load_processor(args.model_dir)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    # The sweep compares a fixed token count, so the checkpoint EOS stop set is
    # disabled here; production serving keeps the checkpoint default.
    runner = Qwen35GraphRunner(
        model, buckets=DEFAULT_BUCKETS, max_new_tokens=args.max_new_tokens,
        device=device, num_warmup=NUM_WARMUP, stop_token_ids=(),
    )
    return runner, processor, tokenizer


def _write_payload(args, lengths, sizes, world_size, startup, rows, image_rows):
    """Write the benchmark dict the performance case reads."""
    payload = {"kind": args.kind, "lengths": list(lengths),
               "image_sizes": list(sizes), "buckets": list(DEFAULT_BUCKETS),
               "world_size": world_size, "opts": args.opts,
               "parallel_mode": args.parallel_mode,
               "max_new_tokens": args.max_new_tokens,
               "startup": {key: val for key, val in startup.items()
                           if isinstance(val, float)},
               "results": rows, "image_results": image_rows}
    with open(args.json_out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def main():
    """Load the boosted model and run the requested sweep."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    args = _parse_args()
    lengths, sizes = _resolve_sweep(args)

    rank, world_size, device = _setup_device(args.device_id)
    if rank == 0:
        logger.info("%s", f"Model dir: {args.model_dir}")
        logger.info("%s", f"Device: {device}, world_size={world_size}, "
                          f"parallel_mode={args.parallel_mode}, opts={args.opts}, "
                          f"kind={args.kind}, lengths={list(lengths)}, "
                          f"image_sizes={list(sizes)}")
    runner, processor, tokenizer = _build_runner(args, world_size, device)

    startup = {}
    t0 = time.time()
    runner.warmup(timing=startup)
    startup["warmup_wall_s"] = time.time() - t0
    # Without this barrier a faster rank enters the sweep while the other is
    # still capturing; the first replay's collectives then wait for it and the
    # wait lands in the first measured request. Synchronize, keep the request.
    _sync_ranks()
    if rank == 0:
        logger.info("STARTUP: prefill_init=%.2fs decode_init=%.2fs wall=%.2fs",
                    startup.get("init_total", 0.0),
                    startup.get("decode_init_total", 0.0),
                    startup["warmup_wall_s"])

    rows, image_rows = [], []
    if lengths:
        rows = _run_text_sweep(runner, tokenizer, args, device, lengths, rank)
        _log_results(rows, startup, rank)
    if sizes:
        image_rows = _run_image_sweep(runner, processor, args, device, sizes,
                                      rank)
        _log_image_results(image_rows, startup, rank)

    if rank == 0 and args.json_out:
        _write_payload(args, lengths, sizes, world_size, startup, rows,
                       image_rows)
        logger.info("%s", f"Wrote {args.json_out}")

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
