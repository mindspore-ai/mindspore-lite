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
"""Qwen3.5-35B-A3B LiteBoost prefill/decode benchmark (TP-2, 300IDUO).

Usage, from the directory holding this file::

    ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 \
        perf_runner.py --model-dir /path/to/Qwen3.5-35B-A3B \
        --text-file /path/to/wikitext-2-raw/train.txt

One run loads the fp16 TP slice once, applies the tuned fp16 preset, packs NZ
weights, attaches the MTP head, and sweeps the 128/256/512/1024/2048/3072
prefill lengths.  Every length is measured twice on the same request:

* the plain decode path -- one prefill, a static KV cache and a single-token
  ACL graph captured once per length (`DecodeGraph`), reporting
  ``prefill_ms`` and ``decode_ms_per_tok``;
* the MTP speculative path -- prefill plus the draft round and multi-row
  verify graph (`SpecDecoder`, four drafts, one batch bucket), reporting
  ``spec_prefill_ms``, ``spec_decode_ms_per_tok`` and its accept rate.

Both paths are captured, not eager: decode latency is compared with the table
in ``python/model/qwen3_5_35b_a3b/README.md`` section 5 and section 5.4.  The
first token comes from prefill and is excluded from the per-token number.
Capture cost is reported once in the JSON payload (`startup`), never inside a
measured request.

The default lengths are multiples of 128 because that is the batch shape CI
runs; the set is configurable and the adapter's prompt kernel is exact at any
length (it front-pads to the kernel's alignment and masks the pad out).

Every length is the first ``length`` tokens of ``--text-file``, so each prompt
is a prefix of one contiguous text and nothing repeats.  MTP acceptance is
measured on natural prose; a short seed repeated up to the target length would
hand the model a loop it can continue, and the acceptance rate would say more
about the seed than about the decode path.  The tests point this at the
WikiText-2 raw train split; ``README.md`` gives the download link and the
expected file layout.

It lives next to the model tests because it *is* their performance harness:
``test_qwen3_5_35b_a3b.py --mode perf`` launches it once through torchrun and
checks the numbers it reports, so the benchmark and the case that guards it
cannot drift apart.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

from presets import OPTS

# Registers the torch.npu backend; nothing from the module is referenced.
importlib.import_module("torch_npu")

logger = logging.getLogger(__name__)

DEFAULT_LENGTHS = (128, 256, 512, 1024, 2048, 3072)
MAX_NEW_TOKENS = 32
NUM_SPEC = 4
DECODE_SLACK = 8


def _setup_env():
    """Pin the tuned 300IDUO defaults and the queue captured replay needs."""
    # Graph capture refuses the level-2 async task queue, and the captured
    # decode path does not need it.
    os.environ["TASK_QUEUE_ENABLE"] = "1"
    os.environ.setdefault("LB_MOE_FUSED", "2")
    os.environ.setdefault("LB_MOE_DECODE_GROUPED", "1")
    os.environ.setdefault("LB_ADD_RMSNORM", "1")


def _setup_device(device_id: int):
    """Initialize HCCL when launched under torchrun; return (rank, world, device)."""
    if dist.is_available() and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        from lite_boost.parallel import initialize_usp

        # HCCL group creation needs the device context; bind it first.
        torch.npu.set_device(int(os.environ.get("RANK", "0")))
        initialize_usp()
        rank = dist.get_rank()
        return rank, dist.get_world_size(), f"npu:{rank}"
    torch.npu.set_device(device_id)
    return 0, 1, f"npu:{device_id}"


def _parse_ints(text: str):
    """Parse a comma-separated integer list."""
    return tuple(int(part) for part in text.split(",") if part.strip())


def _load_passage(tokenizer, text_file: str, limit: int):
    """Tokenise the beginning of the prompt text, up to the longest length."""
    with open(text_file, "r", encoding="utf-8") as handle:
        text = handle.read()
    ids = tokenizer(text, add_special_tokens=False, truncation=True,
                    max_length=limit).input_ids
    if len(ids) < limit:
        raise ValueError(f"{text_file} tokenizes to {len(ids)} tokens, shorter "
                         f"than the longest swept prompt ({limit})")
    return ids


def _make_prompt(passage_ids, length: int, device: str):
    """Build a deterministic prompt of exactly ``length`` token ids."""
    return torch.tensor([passage_ids[:length]], dtype=torch.long,
                        device=device)


def _load(model_dir: str, world_size: int, opts: str, device: str, rank: int):
    """Load this rank's slice, boost it, attach the MTP head and pack NZ."""
    from lite_boost.model import qwen3_5_35b_a3b as adapter
    from transformers import AutoTokenizer

    t0 = time.time()
    model = adapter.load_qwen3_5_moe_tp(model_dir, rank, world_size,
                                        dtype=torch.float16)
    logger.info("%s", f"  load slice (CPU, fp16): {time.time() - t0:.1f}s")

    t0 = time.time()
    adapter.boost_qwen3_5_35b_a3b(
        model, mode="tp",
        options=adapter.BoostOptions(world_size=world_size, **OPTS[opts]))
    logger.info("%s", f"  boost: {time.time() - t0:.1f}s")

    # The head shares embed_tokens / lm_head / rotary_emb with the text model,
    # so it has to be built before the model leaves the host.
    t0 = time.time()
    head = adapter.load_mtp_head(model_dir, model, rank, world_size)
    adapter.boost_mtp_head(head, rank, world_size)
    logger.info("%s", f"  MTP head: {time.time() - t0:.1f}s")

    t0 = time.time()
    model.to(device)
    head.to(device)
    model.eval()
    torch.npu.synchronize()
    logger.info("%s", f"  to({device}): {time.time() - t0:.1f}s, "
                      f"npu_alloc={torch.npu.memory_allocated() / 1e9:.1f}GB")

    t0 = time.time()
    n = adapter.convert_moe_weights_to_nz(model)
    n += adapter.convert_linear_weights_to_nz(model)
    n += adapter.convert_mtp_weights_to_nz(head)
    torch.npu.synchronize()
    logger.info("%s", f"  NZ: {n} weights, {time.time() - t0:.1f}s, "
                      f"npu_alloc={torch.npu.memory_allocated() / 1e9:.1f}GB")
    return model, head, AutoTokenizer.from_pretrained(model_dir)


def _prefill(model, input_ids, device):
    """One prefill pass; returns logits of the last position and the cache."""
    prompt_len = input_ids.shape[1]
    position_ids = torch.arange(
        prompt_len, dtype=torch.long, device=device).view(1, -1)
    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=None,
                    position_ids=position_ids, past_key_values=None,
                    use_cache=True, logits_to_keep=1)
    return out.logits[:, -1:, :], out.past_key_values


def _graph_decode(graph, logits, prompt_len: int, max_new_tokens: int):
    """Greedy decode through the captured ACL graph; one id list per row."""
    tokens = logits[:, -1, :].argmax(dim=-1).reshape(-1).tolist()
    generated = [[tok] for tok in tokens]
    position = prompt_len
    for _ in range(max_new_tokens - 1):
        tokens = graph.step(tokens, position)
        position += 1
        graph.cache.reset(position)
        for row, tok in enumerate(tokens):
            generated[row].append(tok)
    return generated


def _prepare_plain_graph(model, input_ids, max_new_tokens: int, device: str):
    """Prefill once and capture the decode step; returns (logits, graph, s)."""
    from lite_boost.model.qwen3_5_35b_a3b import DecodeGraph, build_static_cache

    prompt_len = input_ids.shape[1]
    logits, cache = _prefill(model, input_ids, device)
    static = build_static_cache(model, cache, prompt_len,
                                prompt_len + max_new_tokens + DECODE_SLACK)
    t0 = time.perf_counter()
    graph = DecodeGraph(model, static, device).capture()
    torch.npu.synchronize()
    return logits, graph, time.perf_counter() - t0


def _plain_run(model, input_ids, max_new_tokens: int, device: str, graph):
    """Replay one plain request; returns (prefill_s, decode_s, ids)."""
    torch.npu.synchronize()
    t0 = time.perf_counter()
    logits, cache = _prefill(model, input_ids, device)
    torch.npu.synchronize()
    prefill_s = time.perf_counter() - t0

    graph.adopt(cache, input_ids.shape[1])
    torch.npu.synchronize()
    t0 = time.perf_counter()
    generated = _graph_decode(graph, logits, input_ids.shape[1], max_new_tokens)
    torch.npu.synchronize()
    return prefill_s, time.perf_counter() - t0, generated[0]


def _spec_run(decoder, input_ids, max_new_tokens: int):
    """Replay one MTP request; returns (prefill_s, decode_s, stats).

    ``inference_mode``, like the benchmark: the boosted GDN path caches its
    rms-norm gamma tensors, and a grad-enabled forward next to those inference
    tensors fails on the NPU rms-norm op.
    """
    before = dict(decoder.stats)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        decoder.prefill(input_ids)
    torch.npu.synchronize()
    prefill_s = time.perf_counter() - t0

    torch.npu.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        decoder.decode(max_new_tokens - 1)
    torch.npu.synchronize()
    decode_s = time.perf_counter() - t0

    stats = {"drafted": decoder.stats["drafted"] - before["drafted"],
             "accepted": decoder.stats["accepted"] - before["accepted"]}
    return prefill_s, decode_s, stats


def _plain_measure(model, input_ids, args, device: str):
    """Warm and time the plain graph path; returns ids, timings and capture."""
    # Shape warmup: op compilation for this prefill length costs seconds and
    # must not land in a timed run.
    _ = _prefill(model, input_ids, device)
    _, graph, capture_s = _prepare_plain_graph(
        model, input_ids, args.max_new_tokens, device)
    prefills, decodes, ids = [], [], None
    for _ in range(args.runs):
        prefill_s, decode_s, ids = _plain_run(
            model, input_ids, args.max_new_tokens, device, graph)
        prefills.append(prefill_s * 1e3)
        decodes.append(decode_s * 1e3 / (args.max_new_tokens - 1))
    return prefills, decodes, ids, capture_s


def _spec_measure(decoder, input_ids, args):
    """Warm and time the MTP path; returns timings, stats and warmup."""
    # Untimed: the first call captures the bucket's graphs and compiles this
    # prefill shape; later calls reload the same buffers and replay.
    torch.npu.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        decoder.prefill(input_ids)
    torch.npu.synchronize()
    warm_s = time.perf_counter() - t0
    with torch.inference_mode():
        decoder.decode(args.max_new_tokens - 1)

    prefills, decodes, stats = [], [], None
    for _ in range(args.runs):
        prefill_s, decode_s, stats = _spec_run(
            decoder, input_ids, args.max_new_tokens)
        prefills.append(prefill_s * 1e3)
        decodes.append(decode_s * 1e3 / (args.max_new_tokens - 1))
    return prefills, decodes, stats, warm_s


def _bench_length(model, decoder, input_ids, args, device: str):
    """Measure the plain and MTP paths for one prefill length."""
    plain_pf, plain_dec, plain_ids, capture_s = _plain_measure(
        model, input_ids, args, device)
    spec_pf, spec_dec, stats, warm_s = _spec_measure(
        decoder, input_ids, args)
    return {
        "prefill_tokens": int(input_ids.shape[1]),
        "prefill_ms": round(statistics.median(plain_pf), 2),
        "decode_ms_per_tok": round(statistics.median(plain_dec), 3),
        "decode_tokens": len(plain_ids),
        "spec_prefill_ms": round(statistics.median(spec_pf), 2),
        "spec_decode_ms_per_tok": round(statistics.median(spec_dec), 3),
        "spec_accept_rate": round(stats["accepted"] / stats["drafted"], 4),
        "spec_warmup_s": round(warm_s, 2),
        "plain_capture_s": round(capture_s, 2),
        "ids": [int(tok) for tok in plain_ids[:16]],
    }


def _log_rows(rows, capture_s, rank: int):
    """Print the sweep table and the capture cost on rank 0."""
    if rank != 0:
        return
    logger.info("%s", "=" * 104)
    logger.info("%s", f"{'prefill':>8} {'prefill(ms)':>12} {'decode(ms/tok)':>15} "
                      f"{'MTP prefill':>12} {'MTP(ms/tok)':>12} {'accept':>8}")
    for row in rows:
        logger.info("%s", f"{row['prefill_tokens']:>8} {row['prefill_ms']:>12.2f} "
                          f"{row['decode_ms_per_tok']:>15.2f} "
                          f"{row['spec_prefill_ms']:>12.2f} "
                          f"{row['spec_decode_ms_per_tok']:>12.2f} "
                          f"{row['spec_accept_rate']:>7.2%}")
    logger.info("%s", "=" * 104)
    logger.info("%s", f"startup: plain capture {capture_s} s")


def _resolve_lengths(text: str):
    """Parse and validate the prefill token counts to sweep."""
    lengths = _parse_ints(text)
    if not lengths:
        raise ValueError("--lengths is empty")
    bad = [length for length in lengths if length < 1]
    if bad:
        raise ValueError(f"lengths {bad} must be positive token counts")
    return lengths


def _parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Qwen3.5-35B-A3B LiteBoost prefill/decode benchmark.")
    parser.add_argument("--model-dir", type=str, required=True,
                        help="Hugging Face fp16 checkpoint.")
    parser.add_argument("--text-file", type=str, required=True,
                        help="UTF-8 text whose first tokens seed every prompt; "
                             "the tests use the WikiText-2 raw train split "
                             "(see README for the download link).")
    parser.add_argument("--device-id", type=int, default=0,
                        help="NPU index inside ASCEND_RT_VISIBLE_DEVICES for "
                             "1p runs.")
    parser.add_argument("--lengths", type=str,
                        default=",".join(map(str, DEFAULT_LENGTHS)),
                        help="Comma-separated prefill token counts to sweep.")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS,
                        help="Decode tokens per shape, including the one "
                             "prefill produces.")
    parser.add_argument("--runs", type=int, default=2,
                        help="Timed requests per shape; the median is reported.")
    parser.add_argument("--opts", default="fp16", choices=sorted(OPTS),
                        help="Optimization preset.")
    parser.add_argument("--parallel-mode", default="tp", choices=("tp",),
                        help="Multi-card scheme; this adapter implements tp.")
    parser.add_argument("--json-out", type=str, default=None,
                        help="Write the benchmark dict to this JSON file.")
    return parser.parse_args()


def _write_payload(args, lengths, world_size, startup, rows):
    """Write the benchmark dict the performance case reads."""
    payload = {"lengths": list(lengths), "batch": 1, "num_spec": NUM_SPEC,
               "max_new_tokens": args.max_new_tokens, "world_size": world_size,
               "opts": args.opts, "parallel_mode": args.parallel_mode,
               "startup": startup, "results": rows}
    with open(args.json_out, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def _make_decoder(model, head, lengths, args, device):
    """Build the speculative decoder sized for the longest swept prompt."""
    from lite_boost.model.qwen3_5_35b_a3b import SpecDecoder

    return SpecDecoder(
        model, head, max(lengths) + args.max_new_tokens + 4 * NUM_SPEC + 64,
        NUM_SPEC, device, verify_graph=True, draft_graph=True,
        batch_buckets=(1,))


def _sweep(model, decoder, tokenizer, lengths, args, device, rank,
           world_size):
    """Benchmark every prefill length; returns the JSON rows and startup data."""
    # `spec_warmup_s` is the untimed first request of each length; on the
    # first length it also contains the one-time graph capture.
    rows, startup = [], {"plain_capture_s": {}, "spec_warmup_s": {}}
    passage_ids = _load_passage(tokenizer, args.text_file, max(lengths))
    t0 = time.time()
    for length in lengths:
        input_ids = _make_prompt(passage_ids, length, device)
        row = _bench_length(model, decoder, input_ids, args, device)
        if rank == 0:
            logger.info("%s", f"[bench] {length} tokens: plain prefill "
                              f"{row['prefill_ms']:.2f} ms, decode "
                              f"{row['decode_ms_per_tok']:.2f} ms/tok; MTP "
                              f"prefill {row['spec_prefill_ms']:.2f} ms, "
                              f"decode {row['spec_decode_ms_per_tok']:.2f} "
                              f"ms/tok, accept {row['spec_accept_rate']:.2%}")
        startup["plain_capture_s"][str(length)] = row.pop("plain_capture_s")
        startup["spec_warmup_s"][str(length)] = row.pop("spec_warmup_s")
        rows.append(row)
        if world_size > 1:
            dist.barrier()
    startup["sweep_wall_s"] = round(time.time() - t0, 2)
    return rows, startup


def main():
    """Load the boosted model and sweep the configured prefill lengths."""
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        stream=sys.stdout)
    args = _parse_args()
    lengths = _resolve_lengths(args.lengths)

    _setup_env()
    rank, world_size, device = _setup_device(args.device_id)
    if rank == 0:
        logger.info("%s", f"Model dir: {args.model_dir}")
        logger.info("%s", f"Device: {device}, world_size={world_size}, "
                          f"opts={args.opts}, lengths={list(lengths)}")
    model, head, tokenizer = _load(args.model_dir, world_size, args.opts,
                                   device, rank)
    decoder = _make_decoder(model, head, lengths, args, device)
    rows, startup = _sweep(model, decoder, tokenizer, lengths, args, device,
                           rank, world_size)
    decoder.close()

    _log_rows(rows, startup["plain_capture_s"], rank)
    if rank == 0 and args.json_out:
        _write_payload(args, lengths, world_size, startup, rows)
        logger.info("%s", f"Wrote {args.json_out}")

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
