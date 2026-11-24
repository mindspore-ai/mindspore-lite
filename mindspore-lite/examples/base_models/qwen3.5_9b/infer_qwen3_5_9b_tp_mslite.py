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
"""Qwen3.5-9B TP=2 inference (prefill + decode, image or text-only).

Two processes (one rank per chip, provider=ge + HCCL AllReduce). Vision is a
separate single-chip model executed once on rank0's chip; with --no-image the
vision tower is skipped and a 16-row dummy image embedding is used.

Prefill runs the dynamic-seq graph (bucket = next of 256/512/1024/2048/4096).
Decode runs the single fixed-capacity graph exported for this model.
Conv/recurrent/KV states stay on the device and ping-pong through pre-allocated
output buffers; only the logits (rank0) are read back each step.
"""

import os

os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "21500-21600")

# The HCCL port range must be set before mindspore_lite loads HCCL.
# pylint: disable=wrong-import-position
import argparse
import gc
import itertools
import multiprocessing as mp
import queue
import shutil
import sys
import time
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import mindspore_lite as mslite
    from transformers import AutoConfig, AutoProcessor
except ImportError:
    print("Error: mindspore_lite or transformers package not found.")
    print("Please install them first.")
    sys.exit(1)
# pylint: enable=wrong-import-position

EX = Path(__file__).resolve().parent

# Gears compiled into the TP Prefill graph.  Keep this list in sync with the
# GE cache you are reusing: changing it re-compiles every gear (~30 min on a
# loaded host).
BUCKETS = (256, 512, 1024, 2048, 4096)
PF_ORDER = ["input_ids", "position_ids", "image_embeds", "attn_mask"]
DC_ORDER = ["input_ids", "attention_mask", "position_ids",
            "past_conv_states", "past_recurrent_states", "past_kv_cache"]


# ---------------------------------------------------------------------------
# Processor / image helpers (shared by the vision stage and prefill feed)
# ---------------------------------------------------------------------------

def _load_image(image_path_or_url: str) -> Image.Image:
    """Load an image from a local path or URL."""
    if image_path_or_url.startswith("http://") or image_path_or_url.startswith("https://"):
        with urllib.request.urlopen(image_path_or_url) as resp:
            data = resp.read()
        return Image.open(BytesIO(data)).convert("RGB")
    return Image.open(image_path_or_url).convert("RGB")


def _pad_to_square(image: Image.Image) -> Image.Image:
    """Pad an image to square so the patch count matches an exported gear."""
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    out = Image.new("RGB", (side, side), (0, 0, 0))
    out.paste(image, ((side - w) // 2, (side - h) // 2))
    return out


def _get_vision_position_ids(start_position, grid_thw, spatial_merge_size):
    """3-axis (t/h/w) mRoPE positions for one image grid."""
    llm_grid_t = int(grid_thw[0])
    llm_grid_h = int(grid_thw[1]) // spatial_merge_size
    llm_grid_w = int(grid_thw[2]) // spatial_merge_size

    position_temporal = np.arange(llm_grid_t, dtype=np.int64)
    position_width = np.arange(llm_grid_w, dtype=np.int64) + start_position
    position_height = np.arange(llm_grid_h, dtype=np.int64) + start_position

    position_width = np.tile(position_width, llm_grid_h * llm_grid_t)
    position_height = np.repeat(position_height, llm_grid_w)
    position_height = np.tile(position_height, llm_grid_t)
    position_temporal = np.repeat(position_temporal, llm_grid_h * llm_grid_w) + start_position

    return np.stack([position_temporal, position_height, position_width], axis=0)


def _get_rope_index(input_ids, mm_token_type_ids, image_grid_thw, attention_mask,
                    spatial_merge_size):
    """mRoPE position ids and per-sample rope deltas."""
    bsz, seq_len = input_ids.shape
    position_ids = np.zeros((3, bsz, seq_len), dtype=np.int64)
    mrope_position_deltas = []
    image_iter = iter(image_grid_thw) if image_grid_thw is not None else iter([])

    for b in range(bsz):
        cur_types = mm_token_type_ids[b]
        if attention_mask is not None:
            cur_mask = attention_mask[b].astype(bool)
            cur_types = cur_types[cur_mask]

        input_type_group = []
        for key, group in itertools.groupby(enumerate(cur_types.tolist()), lambda x: x[1]):
            grp = list(group)
            start_index = grp[0][0]
            end_index = grp[-1][0] + 1
            input_type_group.append((key, start_index, end_index))

        current_pos = 0
        llm_pos_ids_list = []
        for modality_type, start_idx, end_idx in input_type_group:
            if modality_type == 0:
                text_len = end_idx - start_idx
                text_pos = np.arange(text_len, dtype=np.int64)
                text_pos = np.broadcast_to(text_pos.reshape(1, -1), (3, text_len)) + current_pos
                llm_pos_ids_list.append(text_pos)
                current_pos += text_len
            elif modality_type in (1, 2):
                grid = next(image_iter)
                vision_pos = _get_vision_position_ids(
                    current_pos, grid, spatial_merge_size
                )
                llm_pos_ids_list.append(vision_pos)
                current_pos += max(int(grid[1]), int(grid[2])) // spatial_merge_size
            else:
                raise ValueError(f"Unsupported modality_type: {modality_type}")

        llm_positions = np.concatenate(llm_pos_ids_list, axis=1).reshape(3, -1)
        if attention_mask is not None:
            mask_bool = attention_mask[b].astype(bool)
            position_ids[:, b, mask_bool] = llm_positions
        else:
            position_ids[:, b] = llm_positions

        n_tokens = int(attention_mask[b].sum()) if attention_mask is not None else seq_len
        mrope_position_deltas.append(int(llm_positions.max()) + 1 - n_tokens)

    mrope_position_deltas = np.array(
        mrope_position_deltas, dtype=np.int64
    ).reshape(-1, 1)
    return position_ids, mrope_position_deltas


def _build_position_ids(cfg, input_ids, attention_mask, mm_token_type_ids, image_grid_thw):
    """Build the [4, 1, seq] position ids the exported graphs expect."""
    position_ids_3, rope_deltas = _get_rope_index(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
        spatial_merge_size=cfg.vision_config.spatial_merge_size,
    )
    text_pos = attention_mask.astype(np.int64).cumsum(axis=-1) - 1
    text_pos = np.where(attention_mask == 0, 0, text_pos)
    position_ids_4 = np.concatenate(
        [text_pos.reshape(1, *text_pos.shape), position_ids_3], axis=0
    ).astype(np.int64)
    return position_ids_4, rope_deltas


def _force_processor_image_size(processor, image_size):
    """Pin the processor to a fixed square resolution."""
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "size"):
        size_pixels = int(image_size) * int(image_size)
        processor.image_processor.size = {
            "shortest_edge": size_pixels,
            "longest_edge": size_pixels,
        }


def _mslite_tensor(np_array):
    """Convert a numpy array (or pass through) a MindSpore Lite tensor."""
    if isinstance(np_array, mslite.Tensor):
        return np_array
    return mslite.Tensor(np_array)


def _device_output_tensor(template, shape, device):
    """Create an Ascend output tensor matching a model output descriptor."""
    tensor = mslite.Tensor(shape=list(shape), dtype=template.dtype, device=device)
    tensor.name = template.name
    tensor.format = template.format
    return tensor


def _build_mslite_inputs(model, feed_dict, preferred_order=None):
    """Build MindSpore Lite input tensors by name (order as a fallback)."""
    inputs = model.get_inputs()
    if not inputs:
        if preferred_order:
            return [_mslite_tensor(feed_dict[k]) for k in preferred_order]
        return [_mslite_tensor(v) for v in feed_dict.values()]
    tensors = []
    ok_by_name = True
    for t in inputs:
        name = getattr(t, "name", None)
        if name is None or name not in feed_dict:
            ok_by_name = False
            break
    if ok_by_name:
        for t in inputs:
            tensors.append(_mslite_tensor(feed_dict[t.name]))
        return tensors
    if preferred_order:
        return [_mslite_tensor(feed_dict[k]) for k in preferred_order]
    raise RuntimeError(
        f"input mismatch. model inputs={[getattr(x, 'name', '') for x in inputs]} "
        f"feed keys={list(feed_dict.keys())}"
    )


class ProcessorBundle:
    """Config + processor + chat-template tokenization (no model build)."""

    def __init__(self, processor_id, image_size=128, no_image=False):
        print(f"Loading processor from {processor_id}...")
        self.cfg = AutoConfig.from_pretrained(processor_id)
        text_cfg = getattr(self.cfg, "text_config", self.cfg)
        self.hidden_size = int(text_cfg.hidden_size)
        self.processor = AutoProcessor.from_pretrained(processor_id)
        self.no_image = bool(no_image)
        _force_processor_image_size(self.processor, image_size)

    def _prepare_inputs(self, image_path_or_url, prompt):
        """Apply the chat template and return ids/mask/types/(pixels/grid)."""
        if self.no_image:
            messages = [{"role": "user", "content": [
                {"type": "text", "text": prompt}]}]
        else:
            image = _pad_to_square(_load_image(image_path_or_url))
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ]}
            ]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        )
        input_ids = inputs.input_ids.numpy().astype(np.int64)
        attention_mask = inputs.attention_mask.numpy().astype(np.int64)
        mm_token_type_ids = inputs.mm_token_type_ids.numpy().astype(np.int64)
        if self.no_image:
            return input_ids, attention_mask, mm_token_type_ids, None, None
        pixel_values = inputs.pixel_values.numpy().astype(np.float16)
        image_grid_thw = inputs.image_grid_thw.numpy().astype(np.int64)
        return input_ids, attention_mask, mm_token_type_ids, pixel_values, image_grid_thw


# ---------------------------------------------------------------------------
# Graph / rank setup
# ---------------------------------------------------------------------------

def pick_bucket(n):
    for b in BUCKETS:
        if b >= n:
            return b
    raise ValueError(f"sequence {n} exceeds max bucket {BUCKETS[-1]}")


def decode_mindir_path(decode_dir, rank):
    """Per-rank decode MindIR (one fixed-capacity graph)."""
    return Path(decode_dir) / f"rank{rank}" / \
        f"qwen3_5_llm_decode_rank{rank}_graph.mindir"


def decode_capacity(dc):
    """KV capacity declared by the decode graph's ``past_kv_cache`` input."""
    inputs = dc.get_inputs()
    past_kv = None
    for tensor in inputs:
        if getattr(tensor, "name", "") == "past_kv_cache":
            past_kv = tensor
            break
    if past_kv is None and len(inputs) == len(DC_ORDER):
        # Some runtimes drop input names; fall back to the declared order.
        past_kv = inputs[DC_ORDER.index("past_kv_cache")]
    if past_kv is not None:
        shape = list(past_kv.shape)
        if len(shape) == 5:
            return int(shape[3])
    raise RuntimeError("decode graph is missing the past_kv_cache input")


def write_rank_table(device_ids, run_dir):
    devs = ",".join(f'{{"device_id":"{d}","rank_id":"{i}"}}'
                    for i, d in enumerate(device_ids))
    table = ('{"version":"1.0","server_count":"1","server_list":['
             '{"server_id":"127.0.0.1","device":[' + devs + '],'
             '"host_nic_ip":"reserve"}],"status":"completed"}')
    p = Path(run_dir) / "rank_table.json"
    p.write_text(table)
    return str(p)


def tp_dims(cfg):
    """Per-rank tensor shapes derived from the text config (TP_SIZE=2)."""
    tc = getattr(cfg, "text_config", cfg)
    n_lin = sum(1 for lt in tc.layer_types if lt == "linear_attention")
    n_full = sum(1 for lt in tc.layer_types if lt == "full_attention")
    conv_dim = (2 * int(tc.linear_num_key_heads) * int(tc.linear_key_head_dim)
                + int(tc.linear_num_value_heads) * int(tc.linear_value_head_dim))
    return {
        "hidden": int(tc.hidden_size),
        "vocab": int(tc.vocab_size),
        "conv": [n_lin, 1, conv_dim // 2, int(tc.linear_conv_kernel_dim) - 1],
        "rec": [n_lin, 1, int(tc.linear_num_value_heads) // 2,
                int(tc.linear_key_head_dim), int(tc.linear_value_head_dim)],
        "kv": [2 * n_full, 1, int(tc.num_key_value_heads) // 2,
               int(getattr(tc, "head_dim",
                           int(tc.hidden_size) // int(tc.num_attention_heads)))],
    }


def write_rank_config(run_dir, rank, table, buckets, image_tokens, hidden):
    """Write the per-rank GE config for the dynamic-seq prefill graph."""
    cache = Path(run_dir) / f"ge_cache_rank{rank}"
    if cache.exists() and os.environ.get("TP_KEEP_GE_CACHE", "0") != "1":
        shutil.rmtree(cache)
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
        f"ge.inputShape=input_ids:1,-1;position_ids:4,1,-1;"
        f"image_embeds:{image_tokens},{hidden};attn_mask:1,1,-1,-1\n"
        f"ge.dynamicDims={';'.join(entries)}\n"
        "ge.dynamicNodeType=1\n")
    return str(cfg)


def write_decode_config(run_dir, rank, table):
    """Write the per-rank GE config for the decode graph.

    The Decode graph is always recompiled: restoring it from the GE graph
    cache makes its HcomAllReduce task fail to load ("call hccl op ...
    load task fail").
    """
    cache = Path(run_dir) / f"ge_cache_decode_rank{rank}"
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)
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
        f"ge.graph_compiler_cache_dir={cache}\n")
    return str(cfg)


def build_feed(args):
    """Tokenize the prompt, run the vision tower, and build the prefill feed."""
    inf = ProcessorBundle(args.processor, image_size=args.image_size,
                          no_image=args.no_image)
    dims = tp_dims(inf.cfg)
    if args.no_image:
        ids, mask, types, _, grid = inf._prepare_inputs("", args.prompt)
        image_tokens = 16
        embeds = np.zeros((16, dims["hidden"]), dtype=np.float16)
        vision_ms = 0.0
    else:
        ids, mask, types, pix, grid = inf._prepare_inputs(args.image, args.prompt)
        image_tokens = int((ids == int(inf.cfg.image_token_id)).sum())
        ctx = mslite.Context()
        ctx.target = ["ascend"]
        ctx.ascend.device_id = int(args.device_ids.split(",")[0])
        vm = mslite.Model()
        vm.build_from_file(args.vision_model, mslite.ModelType.MINDIR, ctx)
        t0 = time.perf_counter()
        out = vm.predict(_build_mslite_inputs(
            vm, {"pixel_values": pix}, preferred_order=["pixel_values"]))
        vision_ms = (time.perf_counter() - t0) * 1000
        embeds = out[0].get_data_to_numpy().astype(np.float16)
        del out, vm
        gc.collect()
        if embeds.shape[0] != image_tokens:
            raise RuntimeError(f"image_embeds {embeds.shape[0]} != {image_tokens}")

    # Right-pad to the smallest compiled gear and keep the pads masked, so the
    # prediction is read from the last real token (index base-1).  Padding at
    # the end also keeps the pad rows out of every real token's causal context.
    base = int(ids.shape[1])
    bucket = pick_bucket(base)
    pad = bucket - base
    pad_id = getattr(inf.processor.tokenizer, "pad_token_id", None) or 220
    ids = np.concatenate([ids, np.full((1, pad), pad_id, np.int64)], axis=1)
    types = np.concatenate([types, np.zeros((1, pad), np.int64)], axis=1)
    mask = np.concatenate([np.ones((1, base), np.int64),
                           np.zeros((1, pad), np.int64)], axis=1)
    pos, _ = _build_position_ids(inf.cfg, ids, mask, types, grid)
    neg = np.float16(-65504.0)
    ar = np.arange(bucket)
    causal = ar[None, :] > ar[:, None]
    pad_col = mask[0] == 0
    am = np.where(causal | pad_col[None, :], neg, np.float16(0.0))[None, None]
    feed = {
        "input_ids": ids.astype(np.int32),
        "position_ids": pos.astype(np.int32),
        "image_embeds": embeds,
        "attn_mask": am.astype(np.float16),
    }
    return feed, bucket, base, image_tokens, vision_ms, dims


def _prefill_forward(rank, ctx, dev, prefill_path, cfg, feed, bucket, base,
                     image_tokens, dims, barrier, token_q):
    """Build one rank's prefill model, run it, and return the states."""
    pf, _, _ = _build_with_retry(prefill_path, ctx, cfg, rank)
    ins = pf.get_inputs()
    names = [t.name for t in ins]
    shapes = {"input_ids": [1, bucket], "position_ids": [4, 1, bucket],
              "image_embeds": [image_tokens, dims["hidden"]],
              "attn_mask": [1, 1, bucket, bucket]}
    pf.resize(ins, [shapes[n] for n in names])
    pf_inputs = _build_mslite_inputs(pf, feed, preferred_order=PF_ORDER)
    # GE rejects output buffers smaller than the largest compiled gear, yet it
    # writes the *runtime* (bucket-sized) dynamic output contiguously from the
    # base pointer.  So allocate the max gear and re-interpret the first
    # bucket-sized block (see the reshape after predict).
    max_seq = max(BUCKETS)
    kv_shape = dims["kv"][:3] + [max_seq, dims["kv"][3]]
    tpl = pf.get_outputs()
    pf_bufs = [
        _make_buf(tpl[0], [1, max_seq, dims["vocab"]], mslite.DataType.FLOAT16, dev),
        _make_buf(tpl[1], dims["conv"], mslite.DataType.FLOAT16, dev),
        _make_buf(tpl[2], dims["rec"], mslite.DataType.FLOAT32, dev),
        _make_buf(tpl[3], kv_shape, mslite.DataType.FLOAT16, dev),
    ]
    _bwait(barrier)
    pf.predict(pf_inputs, pf_bufs)  # warmup (compiles all buckets)
    _bwait(barrier)
    t0 = time.perf_counter()
    out = pf.predict(pf_inputs, pf_bufs)
    pf_ms = (time.perf_counter() - t0) * 1000
    conv = out[1].get_data_to_numpy().astype(np.float16)
    rec = out[2].get_data_to_numpy().astype(np.float32)
    kv = np.asarray(out[3].get_data_to_numpy()).reshape(-1)[
        : int(np.prod(dims["kv"][:3])) * bucket * dims["kv"][3]
    ].reshape(dims["kv"][:3] + [bucket, dims["kv"][3]])
    # The logits output is declared at the max gear ([1, 4096, vocab] = 2.0 GB)
    # even for a 256-token prompt, so every read-back costs a full 2 GB D2H.
    # Only rank 0 needs the logits (argmax); rank 1 skips it.
    readback_ms = 0.0
    if rank == 0:
        t_rb = time.perf_counter()
        # GE wrote bucket-sized dynamic outputs contiguously into the max-gear
        # buffers; reinterpret the valid prefix instead of reading the buffer's
        # declared (max-gear) shape, which would alias every slice but the first.
        logits = np.asarray(out[0].get_data_to_numpy()).reshape(-1)[
            : bucket * dims["vocab"]].reshape(1, bucket, dims["vocab"])
        readback_ms = (time.perf_counter() - t_rb) * 1000
        token = int(np.argmax(logits[0, base - 1]))
        del logits
        token_q.put(token)
    else:
        token = token_q.get()
    del out
    _bwait(barrier)
    return pf_ms, conv, rec, kv, token, readback_ms


def _bwait(barrier):
    """Barrier with a timeout so a crashed peer aborts instead of hanging."""
    barrier.wait(timeout=int(os.environ.get("TP_BARRIER_TIMEOUT", "3600")))


def _build_with_retry(path, ctx, cfg, rank):
    """Build a MindIR model, retrying GE init on shared-host port clashes.

    On a busy box another job can hold the Ascend ``device_ip:16666`` socket
    for a few seconds; GE then fails with ``Communication_Error_Bind_IP_Port``
    and ``build_from_file`` raises.  A fresh ``Model`` on a short backoff
    clears it instead of aborting the whole TP pair (rank 1 would otherwise
    wait forever at the barrier).
    """
    tries = int(os.environ.get("TP_BUILD_RETRIES", "4"))
    last = None
    for attempt in range(tries):
        model = mslite.Model()
        t0 = time.perf_counter()
        try:
            model.build_from_file(path, mslite.ModelType.MINDIR, ctx, cfg)
            return model, (time.perf_counter() - t0) * 1000, attempt
        except Exception as exc:  # pylint: disable=broad-except
            last = exc
            print(f"rank{rank}: build attempt {attempt + 1}/{tries} failed: {exc}",
                  flush=True)
            time.sleep(min(60, 15 * (attempt + 1)))
    raise RuntimeError(f"rank{rank}: build failed after {tries} attempts: {last}")


def _make_buf(tpl, shape, dtype, dev):
    tensor = mslite.Tensor(shape=list(shape), dtype=dtype, device=dev)
    tensor.name = tpl.name
    tensor.format = tpl.format
    return tensor


def _build_decode_model(ctx, decode_path, dc_cfg, rank=0):
    dc, _, _ = _build_with_retry(decode_path, ctx, dc_cfg, rank)
    return dc


def _init_decode_device_states(dc, dev, past_conv, past_rec, past_kv):
    """Upload decode states and allocate ping-pong device output buffers.

    The fixed-capacity Decode graph keeps KV at the same shape for input and
    output, so both can ping-pong (a growing KV would need a fresh buffer).
    """
    tpl = dc.get_outputs()
    if len(tpl) != 4:
        raise RuntimeError(f"expected 4 Decode outputs, got {len(tpl)}")
    t0 = time.perf_counter()
    states = {
        "conv": mslite.Tensor(np.ascontiguousarray(past_conv, np.float16),
                              device=dev),
        "rec": mslite.Tensor(np.ascontiguousarray(past_rec, np.float32),
                             device=dev),
        "kv": mslite.Tensor(np.ascontiguousarray(past_kv, np.float16),
                            device=dev),
    }
    buffers = {
        "conv": [_device_output_tensor(tpl[1], states["conv"].shape, dev)
                 for _ in range(2)],
        "rec": [_device_output_tensor(tpl[2], states["rec"].shape, dev)
                for _ in range(2)],
        "kv": [_device_output_tensor(tpl[3], states["kv"].shape, dev)
               for _ in range(2)],
        "logits": _device_output_tensor(tpl[0], [1, 1, int(tpl[0].shape[-1])],
                                        dev),
    }
    return states, buffers, (time.perf_counter() - t0) * 1000


def _make_decode_states(bucket, base, cap, conv, rec, kv):
    past_conv = np.ascontiguousarray(conv, dtype=np.float16)
    past_rec = np.ascontiguousarray(rec, dtype=np.float32)
    past_kv = np.zeros(kv.shape[:-2] + (cap, kv.shape[-1]), dtype=np.float16)
    past_kv[:, :, :, :bucket] = kv
    attn = np.zeros((1, cap), dtype=np.int32)
    attn[0, :base + 1] = 1
    return past_conv, past_rec, past_kv, attn


def _decode_loop(rank, dc, past_conv, past_rec, past_kv, attn, token, base,
                 max_new, barrier, token_q, dev):
    """Run the synchronized decode loop and return tokens and per-step latency.

    The conv/recurrent/KV states never leave the device: they are uploaded once
    and ping-ponged through pre-allocated output buffers, so each step only
    reads back the 0.5 MB logits (rank 0).
    """
    generated = [token]
    step_ms = []
    step_wall_ms = []
    states, buffers, init_ms = _init_decode_device_states(
        dc, dev, past_conv, past_rec, past_kv)
    state_conv, state_rec, state_kv = (
        states["conv"], states["rec"], states["kv"])
    warm_feed = {
        "input_ids": np.array([[token]], dtype=np.int32),
        "attention_mask": attn.copy(),
        "position_ids": np.full((4, 1, 1), base, dtype=np.int32),
        "past_conv_states": state_conv,
        "past_recurrent_states": state_rec,
        "past_kv_cache": state_kv,
    }
    _bwait(barrier)
    warm_inputs = _build_mslite_inputs(dc, warm_feed, preferred_order=DC_ORDER)
    dc.predict(warm_inputs, [buffers["logits"], buffers["conv"][0],
                             buffers["rec"][0], buffers["kv"][0]])
    _bwait(barrier)
    for step in range(max_new - 1):
        wall0 = time.perf_counter()
        pos_val = base + step
        dc_feed = {
            "input_ids": np.array([[token]], dtype=np.int32),
            "attention_mask": attn,
            "position_ids": np.full((4, 1, 1), pos_val, dtype=np.int32),
            "past_conv_states": state_conv,
            "past_recurrent_states": state_rec,
            "past_kv_cache": state_kv,
        }
        dc_inputs = _build_mslite_inputs(dc, dc_feed, preferred_order=DC_ORDER)
        ping = step & 1
        output_buffers = [buffers["logits"], buffers["conv"][ping],
                          buffers["rec"][ping], buffers["kv"][ping]]
        _bwait(barrier)
        t0 = time.perf_counter()
        dout = dc.predict(dc_inputs, output_buffers)
        step_ms.append((time.perf_counter() - t0) * 1000)
        # Keep the states on the device; only rank 0 reads the logits.
        if rank == 0:
            lg = dout[0].get_data_to_numpy().astype(np.float32)
            nxt = int(np.argmax(lg[0, 0]))
        else:
            nxt = None
        state_conv, state_rec, state_kv = dout[1], dout[2], dout[3]
        del dout
        if rank == 0:
            token_q.put(nxt)
        else:
            nxt = token_q.get()
        token = nxt
        generated.append(token)
        attn[0, base + step + 1] = 1
        step_wall_ms.append((time.perf_counter() - wall0) * 1000)
        _bwait(barrier)
    return generated, step_ms, step_wall_ms, init_ms


def worker(rank, device_id, prefill_path, decode_path, cfg, dc_cfg, feed, bucket,
           base, image_tokens, dims, max_new, barrier, token_q, result_q):
    """Run one rank's process: prefill, build decode, and generate tokens."""
    os.environ["HCCL_NPU_SOCKET_PORT_RANGE"] = "21500-21600"
    # Isolate the per-process TBE kernel_meta tree: both ranks otherwise compile
    # into the same ./kernel_meta (cwd) and the TBE subprocesses can race.
    rank_cwd = Path(cfg).resolve().parent / f"rank{rank}_cwd"
    rank_cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(rank_cwd)
    ctx = mslite.Context()
    ctx.target = ["ascend"]
    ctx.ascend.device_id = int(device_id)
    ctx.ascend.rank_id = int(rank)
    ctx.ascend.provider = "ge"
    dev = f"ascend:{device_id}"

    (pf_ms, conv, rec, kv, token,
     pf_readback_ms) = _prefill_forward(
        rank, ctx, dev, prefill_path, cfg, feed, bucket, base, image_tokens,
        dims, barrier, token_q)
    dc = _build_decode_model(ctx, decode_path, dc_cfg, rank)
    cap = decode_capacity(dc)
    if bucket + max_new > cap:
        raise ValueError(
            f"prompt bucket {bucket} + max_new_tokens {max_new} exceeds the "
            f"Decode KV capacity {cap}; re-export with a larger --max-seq-len")
    past_conv, past_rec, past_kv, attn = _make_decode_states(
        bucket, base, cap, conv, rec, kv)
    generated, step_ms, step_wall_ms, state_init_ms = (
        _decode_loop(rank, dc, past_conv, past_rec, past_kv, attn, token,
                     base, max_new, barrier, token_q, dev=dev))

    if rank == 0:
        result_q.put({"tokens": generated, "prefill_ms": pf_ms,
                      "decode_ms": step_ms, "step_wall_ms": step_wall_ms,
                      "state_init_ms": state_init_ms,
                      "prefill_readback_ms": pf_readback_ms})
    else:
        # Rank 1 reports its own timings too: the per-step latency is bounded by
        # the slower rank, so symmetric numbers are what the A/B must compare.
        result_q.put({"rank": 1, "decode_ms": step_ms,
                      "step_wall_ms": step_wall_ms})


def _parse_args():
    """Parse command-line options."""
    ap = argparse.ArgumentParser(
        description="Qwen3.5-9B TP=2 inference (prefill + decode)")
    ap.add_argument("--prefill-dir", type=str, required=True,
                    help="dir with rank0/rank1 qwen3_5_llm_prefill_rank*_graph.mindir")
    ap.add_argument("--decode-dir", type=str, required=True,
                    help="dir with rank0/rank1 qwen3_5_llm_decode_rank*_graph.mindir")
    ap.add_argument("--processor", type=str, default=str(EX / "Qwen3.5-9B"))
    ap.add_argument("--vision-model", type=str, default="")
    ap.add_argument("--image", type=str, default="./demo.jpeg")
    ap.add_argument("--image-size", type=int, default=128)
    ap.add_argument("--prompt", type=str, default="Describe this image.")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--device-ids", type=str, default="0,1")
    ap.add_argument("--work-dir", type=str, default="./qwen3_5_9b_tp_run",
                    help="directory for rank_table.json and per-rank GE cache")
    return ap.parse_args()


def _prepare_run(args):
    """Validate inputs, build the prefill feed and the per-rank job list."""
    # Workers chdir into their own GE-cache directory, so every path handed to
    # them (models, configs, rank table) must be absolute.
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    for stale in list(EX.glob("model_build_cache_*")) + list(EX.glob("kernel_meta*")):
        shutil.rmtree(stale, ignore_errors=True)

    if not args.no_image and not args.vision_model:
        raise ValueError("--vision-model is required unless --no-image is set")
    if not args.no_image:
        args.vision_model = str(Path(args.vision_model).resolve())
        if not Path(args.vision_model).is_file():
            raise FileNotFoundError(f"vision MindIR not found: {args.vision_model}")
    feed, bucket, base, image_tokens, vision_ms, dims = build_feed(args)
    print(f"prompt tokens={bucket} image_tokens={image_tokens} "
          f"vision={vision_ms:.2f} ms", flush=True)

    prefill_root = Path(args.prefill_dir).resolve()
    decode_root = Path(args.decode_dir).resolve()
    jobs = []
    for r in (0, 1):
        pf = prefill_root / f"rank{r}" / f"qwen3_5_llm_prefill_rank{r}_graph.mindir"
        dc = decode_mindir_path(decode_root, r)
        for role, path in (("prefill", pf), ("decode", dc)):
            if not path.is_file():
                raise FileNotFoundError(
                    f"{role} MindIR for rank{r} not found: {path}\n"
                    "expected qwen3_5_llm_prefill_rank<r>_graph.mindir / "
                    "qwen3_5_llm_decode_rank<r>_graph.mindir under each rank "
                    "subdirectory; check --prefill-dir / --decode-dir")
        jobs.append((r, pf, dc))

    devices = [int(x) for x in args.device_ids.split(",")]
    return work, feed, bucket, base, image_tokens, dims, jobs, devices


def _reap_workers(procs):
    """Join the workers, terminating/killing any rank that will not exit."""
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            # Never leave a half-dead rank behind: it would hold the chip and
            # the next build would fail with "session is nullptr".
            print(f"worker {p.pid} did not exit; terminating", flush=True)
            p.terminate()
            p.join(timeout=20)
            if p.is_alive():
                p.kill()


def _run_ranks(work, feed, bucket, base, image_tokens, dims, jobs, devices,
               max_new):
    """Write the per-rank configs, launch both ranks and collect their results."""
    table = write_rank_table(devices, work)
    cfgs = [write_rank_config(work, r, table, BUCKETS, image_tokens, dims["hidden"])
            for r in (0, 1)]
    dc_cfgs = [write_decode_config(work, r, table) for r in (0, 1)]
    ctx_mp = mp.get_context("spawn")
    barrier = ctx_mp.Barrier(2)
    token_q = ctx_mp.Queue()
    result_q = ctx_mp.Queue()
    procs = []
    for r, pf, dc in reversed(jobs):
        p = ctx_mp.Process(target=worker, args=(
            r, devices[r], str(pf), str(dc), cfgs[r], dc_cfgs[r], feed, bucket,
            base, image_tokens, dims, max_new,
            barrier, token_q, result_q))
        p.start()
        procs.append(p)
        if r == 1:
            time.sleep(10)
    res = []
    deadline = time.time() + 3600
    while len(res) < len(procs) and time.time() < deadline:
        try:
            res.append(result_q.get(timeout=5))
        except queue.Empty:
            if all(not p.is_alive() for p in procs):
                break
    _reap_workers(procs)
    return res


def _report_results(res, args):
    """Print the per-rank timings and the generated text."""
    gen_list = [r for r in res if "tokens" in r]
    if not gen_list:
        print("TP inference workers failed; see tracebacks above.", flush=True)
        return
    gen = gen_list[0]
    for r1 in res:
        if r1.get("rank") == 1 and r1.get("decode_ms"):
            print(f"rank1 predict {np.mean(r1['decode_ms']):.1f} ms/token, "
                  f"wall {np.mean(r1.get('step_wall_ms') or [0.0]):.1f} ms/token",
                  flush=True)
    toks = gen["tokens"]
    if gen["decode_ms"]:
        print(f"prefill {gen['prefill_ms']:.1f} ms, decode "
              f"{np.mean(gen['decode_ms']):.1f} ms/token (first token included)")
        wall = gen.get("step_wall_ms") or []
        if wall:
            print(f"decode wall {np.mean(wall):.1f} ms/token "
                  f"(state upload {gen.get('state_init_ms', 0.0):.1f} ms once)")
        print(f"prefill logits read-back (rank0): "
              f"{gen.get('prefill_readback_ms', 0.0):.1f} ms", flush=True)
    else:
        print(f"prefill {gen['prefill_ms']:.1f} ms (no decode steps requested)")
    text = ProcessorBundle(
        args.processor, image_size=args.image_size
    ).processor.tokenizer.decode(toks, skip_special_tokens=True)
    print("Generated:", text)


def main():
    """Run the TP=2 prefill + decode pipeline."""
    args = _parse_args()
    work, feed, bucket, base, image_tokens, dims, jobs, devices = _prepare_run(args)
    res = _run_ranks(work, feed, bucket, base, image_tokens, dims, jobs, devices,
                     args.max_new_tokens)
    _report_results(res, args)


if __name__ == "__main__":
    main()
