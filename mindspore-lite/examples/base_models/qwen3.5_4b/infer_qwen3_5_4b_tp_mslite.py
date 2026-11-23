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
"""Qwen3.5-4B TP=2 inference (prefill + decode, image or text-only).

Two processes (one rank per chip, provider=ge + HCCL AllReduce). Vision is a
separate 1p model executed once on rank0's chip; with --no-image the vision
tower is skipped and the host merges text embeddings only.

Prefill uses the host-merged ``inputs_embeds`` graph with dynamic seq buckets
(256/512/1024/2048/4096).  Decode uses the dynamic KV gears
(256/512/1024/2048/4608) and resizes to the smallest gear that fits.  Generated
tokens are produced by rank0 (lm_head is replicated) and broadcast to rank1.

The rank graphs carry the Ascend 300IDUO state contract, so `--soc`
accepts 300IDUO only; Atlas 800I A2 uses the 1p script instead.
"""

import os

os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "21500-21600")

# The HCCL port range must be set before mindspore_lite loads HCCL.
# pylint: disable=wrong-import-position
import argparse
import gc
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np
EX = Path(__file__).resolve().parent
sys.path.insert(0, str(EX))

import mindspore_lite as mslite  # noqa: E402
from infer_qwen3_5_4b_mslite import (  # noqa: E402
    Qwen354BInferencer, _build_mslite_inputs, _build_position_ids,
    _build_vision_tensors, _resize_dynamic_model_inputs,
)
# pylint: enable=wrong-import-position

BUCKETS = (256, 512, 1024, 2048, 4096)
# KV capacities compiled for the TP Decode graph (dynamic online gear set).
DECODE_KV_GEARS = (256, 512, 1024, 2048, 4608)
PF_ORDER = ["inputs_embeds", "position_ids", "attn_mask"]
DC_ORDER = ["input_ids", "attention_mask", "position_ids",
            "past_conv_states", "past_recurrent_states", "past_kv_cache"]


def pick_bucket(n):
    for b in BUCKETS:
        if b >= n:
            return b
    raise ValueError(f"sequence {n} exceeds max bucket {BUCKETS[-1]}")


def write_rank_table(device_ids, run_dir):
    devs = ",".join(f'{{"device_id":"{d}","rank_id":"{i}"}}'
                    for i, d in enumerate(device_ids))
    table = ('{"version":"1.0","server_count":"1","server_list":['
             '{"server_id":"127.0.0.1","device":[' + devs + '],'
             '"host_nic_ip":"reserve"}],"status":"completed"}')
    p = Path(run_dir) / "rank_table.json"
    p.write_text(table)
    return str(p)


def write_rank_config(run_dir, rank, table, buckets):
    """Write the per-rank GE config for the dynamic-seq prefill graph.

    The Prefill graph consumes host-merged ``inputs_embeds``, so image and
    no-image prompts share this one config (no pinned ``image_embeds`` rows).
    """
    cache = Path(run_dir) / f"ge_cache_rank{rank}"
    cache.mkdir(parents=True, exist_ok=True)
    # GE requires >= 2 distinct dynamic-dims profiles; always compile the full
    # bucket set (Model.resize then selects the prompt's bucket).
    profiles = list(buckets)
    if len(set(profiles)) < 2:
        profiles = list(BUCKETS)
    entries = [f"{b},{b},{b},{b}" for b in profiles]
    cfg = Path(run_dir) / f"config_rank{rank}.ini"
    cfg.write_text(
        "[ascend_context]\n"
        f"rank_table_file={table}\n"
        "plugin_custom_ops=All\n"
        "\n"
        "[ge_session_options]\n"
        "ge.constLifecycle=session\n"
        "ge.exec.atomicCleanPolicy=1\n"
        "ge.event=notify\n"
        "ge.exec.staticMemoryPolicy=2\n"
        "ge.exec.precision_mode=force_fp16\n"
        "ge.externalWeight=2\n"
        f"ge.graph_compiler_cache_dir={cache}\n"
        "\n"
        "[ge_graph_options]\n"
        "ge.inputShape=inputs_embeds:1,-1,2560;position_ids:4,1,-1;"
        "attn_mask:1,1,-1,-1\n"
        f"ge.dynamicDims={';'.join(entries)}\n"
        "ge.dynamicNodeType=1\n")
    return str(cfg)


def write_decode_config(run_dir, rank, table, gears=DECODE_KV_GEARS):
    """Write the per-rank GE config for the gear-bucketed decode graph."""
    cache = Path(run_dir) / f"ge_cache_decode_rank{rank}"
    cache.mkdir(parents=True, exist_ok=True)
    graph_options = ""
    if gears:
        profiles = ";".join(f"{gear},{gear}" for gear in gears)
        graph_options = (
            "\n[ge_graph_options]\n"
            "ge.inputShape=input_ids:1,1;attention_mask:1,-1;"
            "position_ids:4,1,1;past_conv_states:24,1,4096,3;"
            "past_recurrent_states:24,1,16,128,128;"
            "past_kv_cache:16,1,2,-1,256\n"
            f"ge.dynamicDims={profiles}\n"
            "ge.dynamicNodeType=1\n")
    cfg = Path(run_dir) / f"config_decode_rank{rank}.ini"
    cfg.write_text(
        "[ascend_context]\n"
        f"rank_table_file={table}\n"
        "plugin_custom_ops=All\n"
        "\n"
        "[ge_session_options]\n"
        "ge.constLifecycle=session\n"
        "ge.exec.atomicCleanPolicy=1\n"
        "ge.event=notify\n"
        "ge.exec.staticMemoryPolicy=2\n"
        "ge.exec.precision_mode=force_fp16\n"
        "ge.externalWeight=2\n"
        f"ge.graph_compiler_cache_dir={cache}\n"
        + graph_options)
    return str(cfg)


def build_feed(args):
    """Tokenize the prompt, run the vision tower, and build the prefill feed."""
    inf = Qwen354BInferencer(
        vision_model_path="", prefill_model_path="", decode_model_path="",
        processor_id=args.processor, device="cpu", device_id=0,
        image_size=args.image_size, no_image=args.no_image)
    if args.no_image:
        ids, mask, types, _, grid = inf._prepare_inputs("", args.prompt)
        image_tokens = 0
        embeds = None
        vision_ms = 0.0
    else:
        ids, mask, types, pix, grid = inf._prepare_inputs(args.image, args.prompt)
        image_tokens = int((ids == int(inf.cfg.image_token_id)).sum())
        ctx = mslite.Context()
        ctx.target = ["ascend"]
        ctx.ascend.device_id = int(args.device_ids.split(",")[0])
        vm = mslite.Model()
        vm.build_from_file(args.vision_model, mslite.ModelType.MINDIR, ctx)
        vision_names = {getattr(tensor, "name", "") for tensor in vm.get_inputs()}
        vision_feed = {"pixel_values": np.asarray(pix, dtype=np.float16)}
        vision_order = ["pixel_values"]
        if "pos_indices" in vision_names:
            vcfg = inf.cfg.vision_config
            side = int(round(int(vcfg.num_position_embeddings) ** 0.5))
            indices, weights, position_ids = _build_vision_tensors(
                grid, side, int(vcfg.spatial_merge_size)
            )
            vision_feed.update({
                "pos_indices": indices,
                "pos_weights": weights,
                "vision_position_ids": position_ids,
            })
            vision_order += ["pos_indices", "pos_weights", "vision_position_ids"]
        _resize_dynamic_model_inputs(vm, vision_feed, preferred_order=vision_order)
        t0 = time.perf_counter()
        out = vm.predict(_build_mslite_inputs(
            vm, vision_feed, preferred_order=vision_order))
        vision_ms = (time.perf_counter() - t0) * 1000
        embeds = out[0].get_data_to_numpy().astype(np.float16)
        del out, vm
        gc.collect()
        if embeds.shape[0] != image_tokens:
            raise RuntimeError(f"image_embeds {embeds.shape[0]} != {image_tokens}")

    base = int(ids.shape[1])
    real_len = base
    bucket = pick_bucket(base)
    pad = bucket - base
    if pad:
        # Right-pad with a filler id and attention_mask=0; the last real token
        # stays at index real_len-1 so the first generated token is read from
        # logits[real_len-1].
        ids = np.concatenate([ids, np.full((1, pad), 220, np.int64)], axis=1)
        types = np.concatenate([types, np.zeros((1, pad), np.int64)], axis=1)
        mask = np.concatenate([mask, np.zeros((1, pad), np.int64)], axis=1)
    pos, _ = _build_position_ids(inf.cfg, ids, mask, types, grid)
    neg = np.float16(-65504.0)
    ar = np.arange(bucket)
    am = np.where(ar[None, :] > ar[:, None], neg, np.float16(0.0))[None, None]
    merged = inf._get_text_embedding().merge(
        ids, embeds, int(inf.cfg.image_token_id))
    feed = {
        "inputs_embeds": merged,
        "position_ids": pos.astype(np.int32),
        "attn_mask": am.astype(np.float16),
    }
    return feed, bucket, real_len, image_tokens, vision_ms


def _unpack_dynamic_kv(kv_raw, seq):
    """Read the stacked KV output of a dynamic-seq Prefill graph.

    The device output buffer is allocated with the largest compiled gear on
    the KV axis, but the graph writes the real ``[layers, batch, 2, seq, dim]``
    tensor contiguously from offset 0.  Indexing the buffer with its own
    (gear-width) stride would scatter the layers, so reshape the contiguous
    prefix instead.
    """
    seq = int(seq)
    if kv_raw.ndim != 5 or int(kv_raw.shape[3]) == seq:
        return kv_raw.astype(np.float16)[:, :, :, :seq, :]
    lead = tuple(int(v) for v in kv_raw.shape[:3])
    dim = int(kv_raw.shape[4])
    count = int(np.prod(lead)) * seq * dim
    if kv_raw.size < count:
        raise RuntimeError(
            f"KV output buffer {kv_raw.shape} cannot hold [{lead}, {seq}, {dim}]")
    return (kv_raw.reshape(-1)[:count].reshape(lead + (seq, dim))
            .astype(np.float16))


def _prefill_forward(rank, ctx, dev, prefill_path, cfg, feed, bucket,
                     real_len, barrier, token_q):
    """Build one rank's prefill model, run it, and return the states."""
    pf = mslite.Model()
    t0 = time.perf_counter()
    pf.build_from_file(prefill_path, mslite.ModelType.MINDIR, ctx, cfg)
    pf_build = (time.perf_counter() - t0) * 1000
    ins = pf.get_inputs()
    names = [t.name for t in ins]
    shapes = {"inputs_embeds": [1, bucket, 2560],
              "position_ids": [4, 1, bucket],
              "attn_mask": [1, 1, bucket, bucket]}
    pf.resize(ins, [shapes[n] for n in names])
    pf_inputs = _build_mslite_inputs(pf, feed, preferred_order=PF_ORDER)
    # GE checks output sizes against the largest compiled bucket.
    max_seq = max(BUCKETS)
    tpl = pf.get_outputs()
    pf_bufs = [
        _make_buf(tpl[0], [1, max_seq, 248320], mslite.DataType.FLOAT16, dev),
        _make_buf(tpl[1], [24, 1, 4096, 3], mslite.DataType.FLOAT16, dev),
        _make_buf(tpl[2], [24, 1, 16, 128, 128], mslite.DataType.FLOAT32, dev),
        _make_buf(tpl[3], [16, 1, 2, max_seq, 256], mslite.DataType.FLOAT16, dev),
    ]
    barrier.wait()
    pf.predict(pf_inputs, pf_bufs)  # warmup (compiles all buckets)
    barrier.wait()
    t0 = time.perf_counter()
    out = pf.predict(pf_inputs, pf_bufs)
    pf_ms = (time.perf_counter() - t0) * 1000
    logits = out[0].get_data_to_numpy().astype(np.float32)
    conv = out[1].get_data_to_numpy().astype(np.float16)
    rec = out[2].get_data_to_numpy().astype(np.float32)
    kv = _unpack_dynamic_kv(out[3].get_data_to_numpy(), bucket)
    del out
    token = int(np.argmax(logits[0, real_len - 1])) if rank == 0 else None
    if rank == 0:
        token_q.put(token)
    else:
        token = token_q.get()
    barrier.wait()
    return pf_ms, pf_build, conv, rec, kv, token


def _make_buf(tpl, shape, dtype, dev):
    tensor = mslite.Tensor(shape=list(shape), dtype=dtype, device=dev)
    tensor.name = tpl.name
    tensor.format = tpl.format
    return tensor


def _build_decode_model(ctx, decode_path, dc_cfg):
    dc = mslite.Model()
    t0 = time.perf_counter()
    dc.build_from_file(decode_path, mslite.ModelType.MINDIR, ctx, dc_cfg)
    dc_build = (time.perf_counter() - t0) * 1000
    return dc, dc_build


def _decode_canonical_shapes(capacity):
    """Concrete per-rank Decode input shapes for one KV capacity."""
    return [
        [1, 1],
        [1, capacity],
        [4, 1, 1],
        [24, 1, 4096, 3],
        [24, 1, 16, 128, 128],
        [16, 1, 2, capacity, 256],
    ]


def _resize_decode_capacity(dc, capacity):
    """Resize the gear-bucketed Decode graph to one compiled KV capacity."""
    inputs = dc.get_inputs()
    canonical = _decode_canonical_shapes(capacity)
    if [int(dim) for dim in inputs[1].shape] == [1, capacity] and \
            [int(dim) for dim in inputs[5].shape] == [16, 1, 2, capacity, 256]:
        return
    print(f"Resizing Decode KV cache to capacity {capacity}", flush=True)
    dc.resize(inputs, canonical)


def _make_decode_states(bucket, cap, conv, rec, kv, real_len):
    """Pack the prefill states into the Decode gear's padded state buffers."""
    past_conv = np.zeros((24, 1, 4096, 3), dtype=np.float16)
    past_conv[...] = conv
    past_rec = np.zeros((24, 1, 16, 128, 128), dtype=np.float32)
    past_rec[...] = rec
    past_kv = np.zeros((16, 1, 2, cap, 256), dtype=np.float16)
    keep = min(int(bucket), int(cap))
    past_kv[:, :, :, :keep] = kv[..., :keep, :]
    attn = np.zeros((1, cap), dtype=np.int32)
    # The next token is written at cache slot ``real_len``; prefill padding
    # sits at the tail and must not be marked valid.
    attn[0, :real_len + 1] = 1
    return past_conv, past_rec, past_kv, attn


def _decode_loop(rank, dc, past_conv, past_rec, past_kv, attn, token, real_len,
                 cap, max_new, barrier, token_q):
    """Run the synchronized decode loop and return tokens and per-step latency."""
    del cap
    generated = [token]
    step_ms = []
    warm_feed = {
        "input_ids": np.array([[token]], dtype=np.int32),
        "attention_mask": attn.copy(),
        "position_ids": np.full((4, 1, 1), real_len, dtype=np.int32),
        "past_conv_states": past_conv,
        "past_recurrent_states": past_rec,
        "past_kv_cache": past_kv,
    }
    barrier.wait()
    dc.predict(_build_mslite_inputs(dc, warm_feed, preferred_order=DC_ORDER))
    barrier.wait()
    for step in range(max_new - 1):
        pos_val = real_len + step
        dc_feed = {
            "input_ids": np.array([[token]], dtype=np.int32),
            "attention_mask": attn,
            "position_ids": np.full((4, 1, 1), pos_val, dtype=np.int32),
            "past_conv_states": past_conv,
            "past_recurrent_states": past_rec,
            "past_kv_cache": past_kv,
        }
        dc_inputs = _build_mslite_inputs(dc, dc_feed, preferred_order=DC_ORDER)
        barrier.wait()
        t0 = time.perf_counter()
        dout = dc.predict(dc_inputs)
        step_ms.append((time.perf_counter() - t0) * 1000)
        lg = dout[0].get_data_to_numpy().astype(np.float32)
        past_conv = dout[1].get_data_to_numpy().astype(np.float16)
        past_rec = dout[2].get_data_to_numpy().astype(np.float32)
        past_kv = dout[3].get_data_to_numpy().astype(np.float16)
        del dout
        nxt = int(np.argmax(lg[0, 0])) if rank == 0 else None
        if rank == 0:
            token_q.put(nxt)
        else:
            nxt = token_q.get()
        barrier.wait()
        token = nxt
        generated.append(token)
        attn[0, real_len + step + 1] = 1
    return generated, step_ms


def worker(rank, device_id, prefill_path, decode_path, cfg, dc_cfg, feed, bucket,
           real_len, cap, max_new, barrier, token_q, result_q):
    """Run one rank's process: prefill, build decode, and generate tokens."""
    os.environ["HCCL_NPU_SOCKET_PORT_RANGE"] = "21500-21600"
    ctx = mslite.Context()
    ctx.target = ["ascend"]
    ctx.ascend.device_id = int(device_id)
    ctx.ascend.rank_id = int(rank)
    ctx.ascend.provider = "ge"
    dev = f"ascend:{device_id}"

    pf_ms, pf_build, conv, rec, kv, token = _prefill_forward(
        rank, ctx, dev, prefill_path, cfg, feed, bucket, real_len,
        barrier, token_q)
    dc, dc_build = _build_decode_model(ctx, decode_path, dc_cfg)
    _resize_decode_capacity(dc, cap)
    past_conv, past_rec, past_kv, attn = _make_decode_states(
        bucket, cap, conv, rec, kv, real_len)
    generated, step_ms = _decode_loop(
        rank, dc, past_conv, past_rec, past_kv, attn, token, real_len, cap,
        max_new, barrier, token_q)

    if rank == 0:
        result_q.put({"tokens": generated, "prefill_ms": pf_ms,
                      "decode_ms": step_ms, "pf_build": pf_build,
                      "dc_build": dc_build})
    else:
        result_q.put({"rank": 1})


def _parse_args():
    """Parse the command line arguments."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill-dir", type=str, required=True,
                    help="dir with rank0/rank1 qwen3_5_llm_prefill_rank*_graph.mindir")
    ap.add_argument("--decode-dir", type=str, required=True,
                    help="dir with rank0/rank1 qwen3_5_llm_decode_rank*_graph.mindir")
    ap.add_argument("--processor", type=str, default=str(EX / "Qwen3.5-4B"))
    ap.add_argument("--vision-model", type=str, default="")
    ap.add_argument("--image", type=str, default="./demo.jpeg")
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--prompt", type=str, default="Describe this image.")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--device-ids", type=str, default="0,1")
    ap.add_argument("--soc", type=str, default="300IDUO", choices=["300IDUO", "Atlas800IA2"],
                    help="Target SoC; TP=2 is implemented for 300IDUO only")
    return ap.parse_args()


def _check_soc(soc):
    """Reject SoCs whose state contract the TP rank graphs do not implement."""
    # The TP graphs hard-code the Ascend 300IDUO contract: FP32 recurrent state, IFA fed
    # with GQA expanded to MHA, vendor RecurrentGatedDeltaRule. Atlas 800I A2 needs the
    # CANN built-ins that the TP exporter does not emit, so fail fast before
    # loading models or spawning rank workers.
    if soc != "300IDUO":
        sys.exit("Error: TP=2 is implemented for Atlas 300I Duo (--soc 300IDUO) "
                 "only; for Atlas 800I A2 use the 1p path: "
                 "infer_qwen3_5_4b_mslite.py.")


def _prepare_work_dir():
    """Create the run directory and drop stale compile caches."""
    # rank_table.json and the per-rank GE configs/caches live here; delete the
    # directory to force a full recompilation.
    work = EX / "tp_work"
    work.mkdir(parents=True, exist_ok=True)
    stale_dirs = list(EX.glob("model_build_cache_*")) + list(EX.glob("kernel_meta*"))
    for stale in stale_dirs:
        shutil.rmtree(stale, ignore_errors=True)
    return work


def _pick_decode_capacity(required):
    """Pick the smallest Decode KV gear that covers prefill + generation."""
    capacity = next((gear for gear in DECODE_KV_GEARS if gear >= required), None)
    if capacity is None:
        raise ValueError(
            f"decode needs KV capacity {required}, exceeding the largest "
            f"gear {DECODE_KV_GEARS[-1]}")
    print(f"decode capacity gear={capacity} (required={required})", flush=True)
    return capacity


def _launch_workers(args, work, feed, bucket, real_len, capacity):
    """Spawn one process per rank and return the result queue and processes."""
    devices = [int(x) for x in args.device_ids.split(",")]
    table = write_rank_table(devices, work)
    cfgs = [write_rank_config(work, r, table, BUCKETS) for r in (0, 1)]
    dc_cfgs = [write_decode_config(work, r, table) for r in (0, 1)]
    ctx_mp = mp.get_context("spawn")
    barrier = ctx_mp.Barrier(2)
    token_q = ctx_mp.Queue()
    result_q = ctx_mp.Queue()
    procs = []
    for r in (1, 0):
        pf = Path(args.prefill_dir) / f"rank{r}" / f"qwen3_5_llm_prefill_rank{r}_graph.mindir"
        dc = Path(args.decode_dir) / f"rank{r}" / f"qwen3_5_llm_decode_rank{r}_graph.mindir"
        p = ctx_mp.Process(target=worker, args=(
            r, devices[r], str(pf), str(dc), cfgs[r], dc_cfgs[r], feed, bucket,
            real_len, capacity, args.max_new_tokens,
            barrier, token_q, result_q))
        p.start()
        procs.append(p)
        if r == 1:
            time.sleep(10)
    return result_q, procs


def _collect_results(procs, result_q, timeout=3600):
    """Gather one result per worker, then join the processes."""
    res = []
    deadline = time.time() + timeout
    while len(res) < len(procs) and time.time() < deadline:
        try:
            res.append(result_q.get(timeout=5))
        except Exception:
            if all(not p.is_alive() for p in procs):
                break
    for p in procs:
        p.join(timeout=60)
    return res


def _decode_text(args, toks):
    """Decode the generated token ids with the processor tokenizer."""
    return Qwen354BInferencer(
        "", "", "", args.processor, device="cpu", image_size=args.image_size
    ).processor.tokenizer.decode(toks, skip_special_tokens=True)


def main():
    args = _parse_args()
    _check_soc(args.soc)
    work = _prepare_work_dir()

    if not args.no_image and not args.vision_model:
        raise ValueError("--vision-model is required unless --no-image is set")
    feed, bucket, real_len, image_tokens, vision_ms = build_feed(args)
    print(f"prompt real_len={real_len} bucket={bucket} "
          f"image_tokens={image_tokens} vision={vision_ms:.2f} ms", flush=True)

    capacity = _pick_decode_capacity(real_len + args.max_new_tokens)
    result_q, procs = _launch_workers(args, work, feed, bucket, real_len, capacity)
    res = _collect_results(procs, result_q)
    gen_list = [r for r in res if "tokens" in r]
    if not gen_list:
        print("TP inference workers failed; see tracebacks above.", flush=True)
        return
    gen = gen_list[0]
    toks = gen["tokens"]
    print(f"prefill {gen['prefill_ms']:.1f} ms, decode "
          f"{np.mean(gen['decode_ms']):.1f} ms/token (first token included)")
    print("Generated:", _decode_text(args, toks))


if __name__ == "__main__":
    main()
