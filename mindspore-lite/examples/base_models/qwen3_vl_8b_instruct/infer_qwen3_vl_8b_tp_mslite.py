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
"""Qwen3-VL-8B-Instruct TP=2 inference (vision + prefill + decode).

Two processes, one rank per chip (provider=ge + HCCL AllReduce).  The vision
tower is a 1p model executed once on rank0's chip; its outputs (image embeds +
deepstack embeds) are padded to the width baked into the prefill graph and fed
to both ranks.  Token generation is done by rank0 (lm_head is replicated) and
broadcast to rank1 every step.

Prefill uses the dynamic-seq graph (GE gears, default 128/256/512/1024/2048).
Decode uses the smallest exported static KV bucket that fits the request (the
delivered package ships a single KV=4608 graph).
"""

import os

os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "21500-21600")

# The HCCL port range must be set before mindspore_lite loads HCCL.
# pylint: disable=wrong-import-position
import argparse
import gc
import json
import multiprocessing as mp
import re
import shutil
import sys
import time
import urllib.request
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

EX = Path(__file__).resolve().parent
sys.path.insert(0, str(EX))

import mindspore_lite as mslite  # noqa: E402
# pylint: enable=wrong-import-position

# Default prefill gears, used when --gears-config is not provided.  The gear
# list itself lives in a JSON config file (see configs/prefill_gears.json) and
# is written into the per-rank GE config (ge.dynamicDims).  Every gear is
# compiled on the first inference, so a shorter list means a shorter warm-up.
DEFAULT_GEARS = (128, 256, 512, 1024, 2048)
BUCKETS = tuple(DEFAULT_GEARS)


def load_gears(path):
    """Read the prefill gear list from a JSON config file."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        print(f"[warn] {cfg_path} not found, using {list(DEFAULT_GEARS)}",
              flush=True)
        return tuple(DEFAULT_GEARS)
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    gears = tuple(int(x) for x in data.get("gears", DEFAULT_GEARS))
    if not gears:
        return tuple(DEFAULT_GEARS)
    return gears
PF_ORDER = ["input_ids", "position_ids", "image_embeds", "deepstack_embeds",
            "attn_mask", "last_index"]
DC_ORDER = ["input_ids", "attention_mask", "position_ids", "past_key_values",
            "cache_pos"]


def _load_image(image_path_or_url: str) -> Image.Image:
    if image_path_or_url.startswith("http://") or image_path_or_url.startswith(
        "https://"
    ):
        with urllib.request.urlopen(image_path_or_url) as resp:
            data = resp.read()
        return Image.open(BytesIO(data)).convert("RGB")
    return Image.open(image_path_or_url).convert("RGB")


def _pad_to_square(image: Image.Image) -> Image.Image:
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    out = Image.new("RGB", (side, side), (0, 0, 0))
    out.paste(image, ((side - w) // 2, (side - h) // 2))
    return out


def _get_vision_position_ids(start_position, grid_thw, spatial_merge_size, device):
    """
    Get vision position ids for Qwen3-VL-8B-Instruct.
    """
    import torch

    llm_grid_t = int(grid_thw[0].item())
    llm_grid_h = int(grid_thw[1].item()) // spatial_merge_size
    llm_grid_w = int(grid_thw[2].item()) // spatial_merge_size
    image_seq_length = llm_grid_h * llm_grid_w * llm_grid_t
    position_width = torch.arange(
        start_position, start_position + llm_grid_w, device=device
    ).repeat(llm_grid_h * llm_grid_t)
    position_height = torch.arange(
        start_position, start_position + llm_grid_h, device=device
    ).repeat_interleave(llm_grid_w * llm_grid_t)
    position_temporal = torch.full(
        (image_seq_length,), start_position, device=device, dtype=torch.long
    )
    return torch.stack([position_temporal, position_height, position_width], dim=0)


def _get_rope_index(
    input_ids, mm_token_type_ids, image_grid_thw, attention_mask, spatial_merge_size
):
    """
    Get rope index for Qwen3-VL-8B-Instruct.
    """
    import torch

    bsz, seq_len = input_ids.shape
    position_ids = torch.zeros(
        (3, bsz, seq_len), dtype=torch.long, device=input_ids.device
    )
    mrope_position_deltas = []
    image_iter = iter(image_grid_thw) if image_grid_thw is not None else iter([])

    for b in range(bsz):
        cur_types = mm_token_type_ids[b]
        cur_mask = attention_mask[b].bool() if attention_mask is not None else None
        if cur_mask is not None:
            cur_types = cur_types[cur_mask]
        cur_types_list = cur_types.tolist()
        groups = []
        start = 0
        for i in range(1, len(cur_types_list) + 1):
            if i == len(cur_types_list) or cur_types_list[i] != cur_types_list[start]:
                groups.append((cur_types_list[start], start, i))
                start = i

        current_pos = 0
        llm_pos_ids_list = []
        for modality_type, start_idx, end_idx in groups:
            if modality_type == 0:
                text_len = end_idx - start_idx
                llm_pos_ids_list.append(
                    torch.arange(text_len, device=input_ids.device)
                    .view(1, -1)
                    .expand(3, -1)
                    + current_pos
                )
                current_pos += text_len
            elif modality_type == 1:
                grid = next(image_iter)
                vision_pos = _get_vision_position_ids(
                    current_pos, grid, spatial_merge_size, device=input_ids.device
                )
                llm_pos_ids_list.append(vision_pos)
                current_pos += (
                    max(int(grid[1].item()), int(grid[2].item())) // spatial_merge_size
                )
            else:
                raise ValueError(
                    f"Unsupported modality_type in this tutorial: {modality_type}"
                )

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        if attention_mask is not None:
            position_ids[:, b, attention_mask[b].bool()] = llm_positions.to(
                position_ids.device
            )
        else:
            position_ids[:, b] = llm_positions.to(position_ids.device)

        n_tokens = (
            int(attention_mask[b].sum().item())
            if attention_mask is not None
            else seq_len
        )
        mrope_position_deltas.append(llm_positions.max() + 1 - n_tokens)

    mrope_position_deltas = torch.tensor(
        mrope_position_deltas, device=input_ids.device, dtype=torch.long
    ).unsqueeze(1)
    return position_ids, mrope_position_deltas


def _build_position_ids(
    cfg, input_ids, attention_mask, mm_token_type_ids, image_grid_thw
):
    """
    Build position ids for Qwen3-VL-8B-Instruct.
    """
    import torch

    position_ids_3, rope_deltas = _get_rope_index(
        input_ids=input_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=image_grid_thw,
        attention_mask=attention_mask,
        spatial_merge_size=cfg.vision_config.spatial_merge_size,
    )
    text_pos = attention_mask.long().cumsum(-1) - 1
    text_pos = text_pos.masked_fill(attention_mask == 0, 0)
    position_ids_4 = torch.cat([text_pos.unsqueeze(0), position_ids_3], dim=0).to(
        torch.long
    )
    return position_ids_4, rope_deltas


def _force_processor_image_size(processor, image_size: int):
    if hasattr(processor, "image_processor") and hasattr(
        processor.image_processor, "size"
    ):
        if isinstance(image_size, (list, tuple)) and len(image_size) == 2:
            size_pixels = int(image_size[0]) * int(image_size[1])
        else:
            size_pixels = int(image_size) * int(image_size)
        processor.image_processor.size = {
            "shortest_edge": size_pixels,
            "longest_edge": size_pixels,
        }


def _parse_image_size(image_size: str):
    s = str(image_size).strip().lower()
    if "x" in s:
        h, w = s.split("x", 1)
        return int(h), int(w)
    if "," in s:
        h, w = s.split(",", 1)
        return int(h), int(w)
    return int(s)


def _mslite_tensor(np_array: np.ndarray) -> mslite.Tensor:
    return mslite.Tensor(np_array)


def _build_mslite_inputs(model: mslite.Model, feed_dict, preferred_order=None):
    """
    Build MindSpore Lite inputs for Qwen3-VL-8B-Instruct.
    """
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
        "input mismatch. model inputs={[getattr(x, 'name', '') for x in inputs]} "
        "feed keys={list(feed_dict.keys())}"
    )


def resolve_bucket(n):
    """Smallest prefill gear that fits ``n`` tokens, extending the set if needed.

    The gear list in ``configs/prefill_gears.json`` fixes which gears GE
    pre-compiles (each gear costs compile time).  When the prompt is longer
    than the largest configured gear the set is extended with the next
    512-aligned gear and a warning is printed, so a long prompt never fails
    just because the configured list was short.
    """
    for b in BUCKETS:
        if b >= n:
            return b, list(BUCKETS)
    grown = min(((n + 511) // 512) * 512, 8192)
    print(f"[warn] prompt {n} tokens exceeds the compiled gears {BUCKETS}; "
          f"adding gear {grown} (extra GE compile time)", flush=True)
    return grown, sorted(set(list(BUCKETS) + [grown]))


def _named_decode_caps(decode_dir):
    """KV capacities of the ``..._kv<cap>_graph.mindir`` decode buckets."""
    caps = set()
    pattern = "rank0/qwen3_vl_llm_decode_rank0_kv*_graph.mindir"
    for path in Path(decode_dir).glob(pattern):
        match = re.search(r"kv(\d+)", path.name)
        if match:
            caps.add(int(match.group(1)))
    return sorted(caps)


def pick_decode_cap(decode_dir, needed, fallback):
    """Smallest exported decode KV bucket that fits ``needed`` tokens."""
    caps = _named_decode_caps(decode_dir)
    if not caps:
        return fallback
    fitting = [c for c in caps if c >= needed]
    return fitting[0] if fitting else caps[-1]


def decode_path(decode_dir, rank, cap):
    """Per-rank decode MindIR for a KV bucket (falls back to the bare name)."""
    rank_dir = Path(decode_dir) / f"rank{rank}"
    named = rank_dir / f"qwen3_vl_llm_decode_rank{rank}_kv{cap}_graph.mindir"
    if named.exists():
        return named
    return rank_dir / f"qwen3_vl_llm_decode_rank{rank}_graph.mindir"


def prefill_mindir_path(prefill_dir, rank):
    """Per-rank prefill MindIR."""
    return Path(prefill_dir) / f"rank{rank}" / f"qwen3_vl_llm_prefill_rank{rank}_graph.mindir"


def write_rank_table(device_ids, run_dir):
    """HCCL rank table for one server, one process per device."""
    devs = ",".join(f'{{"device_id":"{d}","rank_id":"{i}"}}'
                    for i, d in enumerate(device_ids))
    table = ('{"version":"1.0","server_count":"1","server_list":['
             '{"server_id":"127.0.0.1","device":[' + devs + '],'
             '"host_nic_ip":"reserve"}],"status":"completed"}')
    path = Path(run_dir) / "rank_table.json"
    path.write_text(table)
    return str(path)


def tp_dims(cfg):
    """Per-rank tensor shapes derived from the text config (TP_SIZE=2)."""
    tc = getattr(cfg, "text_config", cfg)
    num_layers = int(tc.num_hidden_layers)
    return {
        "hidden": int(tc.hidden_size),
        "vocab": int(tc.vocab_size),
        "layers": num_layers,
        "kv": [2 * num_layers, 1, int(tc.num_key_value_heads) // 2,
               int(tc.head_dim)],
        "deepstack": len(getattr(cfg.vision_config, "deepstack_visual_indexes", [])
                         or []),
    }


def write_rank_config(run_dir, rank, table, buckets, image_tokens, dims):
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
    # Per profile: input_ids(S), position_ids(S), attn_mask(Q, K) -- four -1 dims.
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
        f"image_embeds:{image_tokens},{dims['hidden']};"
        f"deepstack_embeds:{dims['deepstack']},{image_tokens},{dims['hidden']};"
        f"attn_mask:1,1,-1,-1;last_index:1\n"
        f"ge.dynamicDims={';'.join(entries)}\n"
        "ge.dynamicNodeType=1\n")
    return str(cfg)


def write_decode_config(run_dir, rank, table):
    """Write the per-rank GE config for the decode graph.

    The decode graph is always recompiled: restoring it from the GE graph cache
    makes its HcomAllReduce task fail to load.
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


def load_processor(processor_id, image_size):
    """Load the config + processor without building any Lite model."""
    from transformers import AutoConfig, AutoProcessor

    cfg = AutoConfig.from_pretrained(processor_id)
    processor = AutoProcessor.from_pretrained(processor_id)
    _force_processor_image_size(processor, image_size)
    return cfg, processor


def prepare_inputs(processor, image_path_or_url, prompt, no_image):
    """Tokenize one chat turn (optionally with an image), like the 1p script."""
    import torch

    if no_image:
        messages = [{"role": "user",
                     "content": [{"type": "text", "text": prompt}]}]
    else:
        image = _pad_to_square(_load_image(image_path_or_url))
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ]}]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    input_ids = inputs.input_ids.to(torch.long).numpy().astype(np.int64)
    attention_mask = inputs.attention_mask.to(torch.long).numpy().astype(np.int64)
    if hasattr(inputs, "mm_token_type_ids") and inputs.mm_token_type_ids is not None:
        types = inputs.mm_token_type_ids.to(torch.int64).numpy().astype(np.int64)
    else:
        types = np.zeros_like(input_ids)
    if no_image:
        return input_ids, attention_mask, types, None, None
    pixel_values = inputs.pixel_values.to(torch.float16).numpy().astype(np.float16)
    grid = inputs.image_grid_thw.to(torch.long).numpy().astype(np.int64)
    return input_ids, attention_mask, types, pixel_values, grid


def build_feed(args):
    """Tokenize the prompt, run the vision tower, and build the prefill feed."""
    image_size = _parse_image_size(args.image_size)
    cfg, processor = load_processor(args.processor, image_size)
    dims = tp_dims(cfg)
    if args.no_image:
        ids, mask, types, _, grid = prepare_inputs(
            processor, "", args.prompt, True)
        image_tokens = int((ids == int(cfg.image_token_id)).sum())
        if image_tokens == 0:
            image_tokens = 1
        embeds = np.zeros((image_tokens, dims["hidden"]), dtype=np.float16)
        deepstack = np.zeros((dims["deepstack"], image_tokens, dims["hidden"]),
                             dtype=np.float16)
        vision_ms = 0.0
    else:
        if not args.vision_model:
            raise ValueError("--vision-model is required unless --no-image is set")
        ids, mask, types, pix, grid = prepare_inputs(
            processor, args.image, args.prompt, False)
        image_tokens = int((ids == int(cfg.image_token_id)).sum())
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
        deepstack = out[1].get_data_to_numpy().astype(np.float16)
        del out, vm
        gc.collect()
        if embeds.shape[0] != image_tokens:
            raise RuntimeError(f"image_embeds {embeds.shape[0]} != {image_tokens}")

    # Right-pad to the smallest compiled gear; pads stay masked so the answer is
    # read from the last real token (index base-1).  Padding at the end keeps
    # pad rows out of every real token's causal context.
    base = int(ids.shape[1])
    forced = getattr(args, "force_bucket", 0)
    if forced:
        bucket, buckets = forced, list(BUCKETS)
    else:
        bucket, buckets = resolve_bucket(base)
    if bucket < base:
        raise ValueError(f"--force-bucket {bucket} is smaller than the prompt {base}")
    pad = bucket - base
    pad_id = getattr(processor.tokenizer, "pad_token_id", None) or 220
    ids = np.concatenate([ids, np.full((1, pad), pad_id, np.int64)], axis=1)
    # Keep the real mm_token_type_ids (1 = image token): the mrope positions
    # depend on them.  Pads are text tokens.
    types = np.concatenate(
        [types[:, :base], np.zeros((1, pad), np.int64)], axis=1)
    mask = np.concatenate([np.ones((1, base), np.int64),
                           np.zeros((1, pad), np.int64)], axis=1)
    # ``_build_position_ids`` is written against torch tensors (it indexes with
    # boolean masks); feed it CPU tensors and come back to numpy.
    import torch

    pos_t, rope_t = _build_position_ids(
        cfg, torch.from_numpy(ids), torch.from_numpy(mask),
        torch.from_numpy(types), None if grid is None else torch.from_numpy(grid))
    pos = pos_t.numpy()
    rope_deltas = rope_t.numpy()
    neg = np.float16(-65504.0)
    ar = np.arange(bucket)
    causal = ar[None, :] > ar[:, None]
    pad_col = mask[0] == 0
    am = np.where(causal | pad_col[None, :], neg, np.float16(0.0))[None, None]

    # Pad the vision outputs to the width baked into the prefill graph.  The
    # gather inside the graph only consumes the first image_tokens rows.
    pf_tokens = int(args.prefill_image_tokens)
    if pf_tokens < image_tokens:
        raise ValueError(f"image has {image_tokens} tokens but the prefill graph "
                         f"only accepts {pf_tokens}")
    embeds_pad = np.zeros((pf_tokens, dims["hidden"]), dtype=np.float16)
    embeds_pad[:image_tokens] = embeds
    ds_pad = np.zeros((dims["deepstack"], pf_tokens, dims["hidden"]),
                      dtype=np.float16)
    ds_pad[:, :image_tokens] = deepstack

    feed = {
        "input_ids": ids.astype(np.int32),
        "position_ids": pos.astype(np.int32),
        "image_embeds": embeds_pad,
        "deepstack_embeds": ds_pad,
        "attn_mask": am.astype(np.float16),
        "last_index": np.array([base - 1], dtype=np.int32),
    }
    return feed, bucket, buckets, base, image_tokens, vision_ms, dims, rope_deltas, processor


def _make_buf(tpl, shape, dtype, dev):
    """Device buffer reusing a model-output template's name/format."""
    tensor = mslite.Tensor(shape=list(shape), dtype=dtype, device=dev)
    tensor.name = tpl.name
    tensor.format = tpl.format
    return tensor


def _prefill_forward(rank, ctx, dev, prefill_path, cfg, feed, bucket, buckets,
                     dims, barrier, token_q):
    """Build one rank's prefill model, run it, and return the states."""
    pf = mslite.Model()
    pf.build_from_file(prefill_path, mslite.ModelType.MINDIR, ctx, cfg)
    ins = pf.get_inputs()
    names = [t.name for t in ins]
    shapes = {"input_ids": [1, bucket], "position_ids": [4, 1, bucket],
              "image_embeds": list(feed["image_embeds"].shape),
              "deepstack_embeds": list(feed["deepstack_embeds"].shape),
              "attn_mask": [1, 1, bucket, bucket],
              "last_index": [1]}
    pf.resize(ins, [shapes[n] for n in names])
    pf_inputs = _build_mslite_inputs(pf, feed, preferred_order=PF_ORDER)
    # GE rejects output buffers smaller than the largest compiled gear, yet it
    # writes the *runtime* (bucket-sized) dynamic output contiguously from the
    # base pointer.  Allocate the max gear and reinterpret the valid prefix.
    max_seq = max(buckets)
    kv_shape = dims["kv"][:3] + [max_seq, dims["kv"][3]]
    tpl = pf.get_outputs()
    pf_bufs = [
        _make_buf(tpl[0], [1, 1, dims["vocab"]], mslite.DataType.FLOAT16, dev),
        _make_buf(tpl[1], kv_shape, mslite.DataType.FLOAT16, dev),
    ]
    barrier.wait()
    pf.predict(pf_inputs, pf_bufs)  # warmup (compiles all gears)
    barrier.wait()
    times = []
    for _ in range(max(1, int(os.environ.get("TP_PREFILL_REPEAT", "1")))):
        t0 = time.perf_counter()
        out = pf.predict(pf_inputs, pf_bufs)
        times.append((time.perf_counter() - t0) * 1000)
    pf_ms = min(times)
    # The graph already selected the last real token, so logits is (1, 1, vocab).
    lg_tail = np.asarray(out[0].get_data_to_numpy(),
                         dtype=np.float32).reshape(-1)[:dims["vocab"]].copy()
    kv = np.asarray(out[1].get_data_to_numpy()).reshape(-1)[
        : int(np.prod(dims["kv"][:3])) * bucket * dims["kv"][3]
    ].reshape(dims["kv"][:3] + [bucket, dims["kv"][3]])
    del out
    token = int(np.argmax(lg_tail)) if rank == 0 else None
    if rank == 0:
        token_q.put(token)
    else:
        token = token_q.get()
    barrier.wait()
    return pf_ms, kv, token, lg_tail


def _make_decode_states(bucket, base, cap, kv):
    """Pad the prefill KV into the decode graph's fixed-capacity cache."""
    past_kv = np.zeros(kv.shape[:-2] + (cap, kv.shape[-1]), dtype=np.float16)
    past_kv[:, :, :, :bucket] = kv
    attn = np.zeros((1, cap), dtype=np.int32)
    attn[0, :base + 1] = 1
    return past_kv, attn


def _decode_loop(rank, dc, past_kv, attn, token, base, cap, rope_deltas,
                 max_new, barrier, token_q):
    """Run the synchronized decode loop and return tokens and per-step latency."""
    del cap
    generated = [token]
    step_ms = []
    step_logits = []
    cache_pos = np.zeros(1, dtype=np.int32)
    warm_feed = {
        "input_ids": np.array([[token]], dtype=np.int32),
        "attention_mask": attn.copy(),
        "position_ids": np.full((4, 1, 1), base, dtype=np.int32),
        "past_key_values": past_kv,
        "cache_pos": np.array([base], dtype=np.int32),
    }
    barrier.wait()
    dc.predict(_build_mslite_inputs(dc, warm_feed, preferred_order=DC_ORDER))
    barrier.wait()
    for step in range(max_new - 1):
        pos_val = base + step
        text_pos = np.array([[[pos_val]]], dtype=np.int32)
        mm_pos = (text_pos + rope_deltas.reshape(1, 1, 1)).repeat(3, axis=0)
        position_ids = np.concatenate([text_pos, mm_pos], axis=0).astype(np.int32)
        cache_pos[0] = pos_val
        dc_feed = {
            "input_ids": np.array([[token]], dtype=np.int32),
            "attention_mask": attn,
            "position_ids": position_ids,
            "past_key_values": past_kv,
            "cache_pos": cache_pos,
        }
        dc_inputs = _build_mslite_inputs(dc, dc_feed, preferred_order=DC_ORDER)
        barrier.wait()
        t0 = time.perf_counter()
        dout = dc.predict(dc_inputs)
        step_ms.append((time.perf_counter() - t0) * 1000)
        lg = dout[0].get_data_to_numpy().astype(np.float32)
        step_logits.append(lg[0, 0].copy())
        past_kv = dout[1].get_data_to_numpy().astype(np.float16)
        del dout
        nxt = int(np.argmax(lg[0, 0])) if rank == 0 else None
        if rank == 0:
            token_q.put(nxt)
        else:
            nxt = token_q.get()
        barrier.wait()
        token = nxt
        generated.append(token)
        attn[0, base + step + 1] = 1
    return generated, step_ms, step_logits


def _causal_attn_mask(seq):
    """[1, 1, seq, seq] additive causal mask (fp16)."""
    neg = np.float16(-65504.0)
    ar = np.arange(seq)
    return np.where(ar[None, :] > ar[:, None], neg,
                    np.float16(0.0))[None, None]


def _bench_prefill_gears(rank, pf, feed, dims, gears, reps, dev, barrier):
    """Time several prefill gears in one process (one GE build)."""
    missing = [g for g in gears if g not in BUCKETS]
    if missing:
        raise ValueError(f"--bench-gears {missing} not compiled: the GE graph only "
                         f"has {BUCKETS} (add them to configs/prefill_gears.json)")
    ins = pf.get_inputs()
    names = [t.name for t in ins]
    max_seq = max(gears)
    tpl = pf.get_outputs()
    bufs = [
        _make_buf(tpl[0], [1, 1, dims["vocab"]], mslite.DataType.FLOAT16, dev),
        _make_buf(tpl[1], dims["kv"][:3] + [max_seq, dims["kv"][3]],
                  mslite.DataType.FLOAT16, dev),
    ]
    img = np.zeros(feed["image_embeds"].shape, np.float16)
    ds = np.zeros(feed["deepstack_embeds"].shape, np.float16)
    results = []
    for g in gears:
        shapes = {"input_ids": [1, g], "position_ids": [4, 1, g],
                  "image_embeds": list(img.shape),
                  "deepstack_embeds": list(ds.shape),
                  "attn_mask": [1, 1, g, g],
                  "last_index": [1]}
        pf.resize(ins, [shapes[n] for n in names])
        gear_feed = {
            "input_ids": np.full((1, g), 200, np.int32),
            "position_ids": np.broadcast_to(
                np.arange(g, dtype=np.int32).reshape(1, 1, g), (4, 1, g)).copy(),
            "image_embeds": img,
            "deepstack_embeds": ds,
            "attn_mask": _causal_attn_mask(g),
            "last_index": np.array([g - 1], dtype=np.int32),
        }
        pf_inputs = _build_mslite_inputs(pf, gear_feed, preferred_order=PF_ORDER)
        barrier.wait()
        pf.predict(pf_inputs, bufs)
        barrier.wait()
        times = []
        for _ in range(reps):
            barrier.wait()
            t0 = time.perf_counter()
            pf.predict(pf_inputs, bufs)
            times.append((time.perf_counter() - t0) * 1000)
            barrier.wait()
        best = min(times)
        results.append((g, best))
        if rank == 0:
            print(f"prefill gear {g}: min {best:.2f} ms  "
                  f"all {' '.join(f'{t:.2f}' for t in times)}", flush=True)
    return results


def worker(rank, device_id, pf_path, dc_path, cfg, dc_cfg, feed, bucket, buckets,
           base, dims, cap, max_new, rope_deltas, barrier, token_q, result_q,
           prefill_only=False, bench_gears=None, bench_reps=3):
    """Run one rank's process: prefill, build decode, and generate tokens."""
    os.environ["HCCL_NPU_SOCKET_PORT_RANGE"] = "21500-21600"
    # Isolate the per-process TBE kernel_meta tree: both ranks otherwise
    # compile into the same ./kernel_meta (cwd) and the TBE subprocesses race.
    rank_cwd = Path(cfg).resolve().parent / f"rank{rank}_cwd"
    rank_cwd.mkdir(parents=True, exist_ok=True)
    os.chdir(rank_cwd)
    ctx = mslite.Context()
    ctx.target = ["ascend"]
    ctx.ascend.device_id = int(device_id)
    ctx.ascend.rank_id = int(rank)
    ctx.ascend.provider = "ge"
    dev = f"ascend:{device_id}"

    if bench_gears:
        pf = mslite.Model()
        t0 = time.perf_counter()
        pf.build_from_file(pf_path, mslite.ModelType.MINDIR, ctx, cfg)
        if rank == 0:
            print(f"prefill build {1000 * (time.perf_counter() - t0):.0f} ms",
                  flush=True)
        res = _bench_prefill_gears(rank, pf, feed, dims, bench_gears,
                                   bench_reps, dev, barrier)
        result_q.put({"bench": res} if rank == 0 else {"rank": 1})
        return

    pf_ms, kv, token, lg_tail = _prefill_forward(
        rank, ctx, dev, pf_path, cfg, feed, bucket, buckets, dims,
        barrier, token_q)
    if prefill_only:
        generated, step_ms, step_logits = [token], [], []
    else:
        dc = mslite.Model()
        dc.build_from_file(dc_path, mslite.ModelType.MINDIR, ctx, dc_cfg)
        past_kv, attn = _make_decode_states(bucket, base, cap, kv)
        generated, step_ms, step_logits = _decode_loop(
            rank, dc, past_kv, attn, token, base, cap, rope_deltas, max_new,
            barrier, token_q)

    if rank == 0:
        result_q.put({"tokens": generated, "prefill_ms": pf_ms,
                      "decode_ms": step_ms, "logits_tail": lg_tail,
                      "base": base, "bucket": bucket, "step_logits": step_logits,
                      "kv": kv})
    else:
        result_q.put({"rank": 1})


def _parse_args():
    """Parse command-line options."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefill-dir", type=str, required=True,
                    help="dir with rank{0,1}/qwen3_vl_llm_prefill_rank*_graph.mindir")
    ap.add_argument("--decode-dir", type=str, required=True,
                    help="dir with rank{0,1}/qwen3_vl_llm_decode_rank*_graph.mindir")
    ap.add_argument("--processor", type=str, default=str(EX / "Qwen3-VL-8B-Instruct"))
    ap.add_argument("--vision-model", type=str, default="")
    ap.add_argument("--image", type=str,
                    default="https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg")
    ap.add_argument("--image-size", type=str, default="256",
                    help="256 / 512 / 1024 (must match the vision model)")
    ap.add_argument("--prompt", type=str, default="Describe this image.")
    ap.add_argument("--no-image", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=4608)
    ap.add_argument("--device-ids", type=str, default="0,1")
    ap.add_argument("--prefill-image-tokens", type=int, default=1024,
                    help="padded image-embedding width baked into the prefill graph")
    ap.add_argument("--dump-out", type=str, default="",
                    help="save tokens/logits/latency (npz) for accuracy comparison")
    ap.add_argument("--dump-inputs", type=str, default="",
                    help="also save the prefill feed (npz) for the torch reference")
    ap.add_argument("--force-bucket", type=int, default=0)
    ap.add_argument("--force-cap", type=int, default=0)
    ap.add_argument("--prefill-only", action="store_true",
                    help="skip the decode graph entirely (prefill benchmarking)")
    ap.add_argument("--bench-gears", type=str, default="",
                    help="comma-separated prefill gears to time in one process")
    ap.add_argument("--bench-reps", type=int, default=3)
    ap.add_argument("--gears-config", type=str,
                    default=str(EX / "configs" / "prefill_gears.json"),
                    help="JSON file with the prefill gears (ge.dynamicDims)")
    ap.add_argument("--work-dir", type=str, default="./qwen3_vl_8b_tp_run")
    return ap.parse_args()


def _prepare_run(args):
    """Load gears, build the prefill feed and pick the decode capacity."""
    # Workers chdir into their own kernel_meta sandbox, so every path that
    # crosses into a worker must be absolute.
    global BUCKETS
    BUCKETS = load_gears(args.gears_config)
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    prefill_dir = Path(args.prefill_dir).resolve()
    decode_dir = Path(args.decode_dir).resolve()
    for stale in list(EX.glob("model_build_cache_*")) + list(EX.glob("kernel_meta*")):
        shutil.rmtree(stale, ignore_errors=True)

    (feed, bucket, buckets, base, image_tokens, vision_ms, dims, rope_deltas,
     processor) = build_feed(args)
    if args.force_cap:
        cap = args.force_cap
    else:
        cap = pick_decode_cap(decode_dir, bucket + args.max_new_tokens,
                              args.max_seq_len)
    print(f"prompt tokens={base} gear={bucket} image_tokens={image_tokens} "
          f"decode_kv_cap={cap} vision={vision_ms:.2f} ms", flush=True)
    devices = [int(x) for x in args.device_ids.split(",")]
    return {
        "work": work, "prefill_dir": prefill_dir, "decode_dir": decode_dir,
        "feed": feed, "bucket": bucket, "buckets": buckets, "base": base,
        "dims": dims, "rope_deltas": rope_deltas, "processor": processor,
        "cap": cap, "devices": devices,
    }


def _reap_workers(procs):
    """Join the workers, terminating any rank that will not exit."""
    for proc in procs:
        proc.join(timeout=60)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=10)


def _run_ranks(run, args):
    """Write the per-rank configs, launch both ranks and collect results."""
    work = run["work"]
    devices = run["devices"]
    table = write_rank_table(devices, work)
    cfgs = [write_rank_config(work, r, table, run["buckets"],
                              int(run["feed"]["image_embeds"].shape[0]),
                              run["dims"])
            for r in (0, 1)]
    dc_cfgs = [write_decode_config(work, r, table) for r in (0, 1)]
    bench_gears = [int(x) for x in args.bench_gears.split(",") if x.strip()]
    ctx_mp = mp.get_context("spawn")
    barrier = ctx_mp.Barrier(2)
    token_q = ctx_mp.Queue()
    result_q = ctx_mp.Queue()
    procs = []
    for r in (1, 0):
        pf = prefill_mindir_path(run["prefill_dir"], r)
        dc = decode_path(run["decode_dir"], r, run["cap"])
        proc = ctx_mp.Process(target=worker, args=(
            r, devices[r], str(pf), str(dc), cfgs[r], dc_cfgs[r], run["feed"],
            run["bucket"], run["buckets"], run["base"], run["dims"], run["cap"],
            args.max_new_tokens, run["rope_deltas"], barrier, token_q, result_q,
            args.prefill_only, bench_gears, args.bench_reps))
        proc.start()
        procs.append(proc)
        if r == 1:
            time.sleep(10)
    res = []
    deadline = time.time() + 3600
    try:
        while len(res) < len(procs) and time.time() < deadline:
            try:
                res.append(result_q.get(timeout=5))
            except Exception:  # pylint: disable=broad-except
                if all(not p.is_alive() for p in procs):
                    break
    finally:
        # A rank that dies early leaves the other one spinning on its HCCL
        # barrier and the device socket bound; always reap the whole pair.
        _reap_workers(procs)
    return res


def _report_bench(res):
    """Print the prefill-gear benchmark table; return True when it ran."""
    bench_list = [r for r in res if "bench" in r]
    if not bench_list:
        return False
    print("=== TP prefill gears (min of repeats) ===", flush=True)
    for gear, ms in bench_list[0]["bench"]:
        print(f"seq {gear:5d}: {ms:8.2f} ms", flush=True)
    return True


def _dump_outputs(args, run, gen, toks):
    """Save the npz inputs/outputs requested on the command line."""
    if args.dump_inputs:
        np.savez_compressed(
            args.dump_inputs,
            input_ids=run["feed"]["input_ids"],
            position_ids=run["feed"]["position_ids"],
            image_embeds=run["feed"]["image_embeds"],
            deepstack_embeds=run["feed"]["deepstack_embeds"],
            attn_mask=run["feed"]["attn_mask"],
            base=np.array([run["base"]]), bucket=np.array([run["bucket"]]),
            rope_deltas=np.asarray(run["rope_deltas"], dtype=np.int64))
        print(f"Saved inputs {args.dump_inputs}")
    if not args.dump_out:
        return
    payload = {
        "tokens": np.asarray(toks, dtype=np.int64),
        "logits_tail": np.asarray(gen["logits_tail"], dtype=np.float32),
        "base": np.array([int(gen["base"])]),
        "bucket": np.array([int(gen["bucket"])]),
        "prefill_ms": np.array([gen["prefill_ms"]]),
        "decode_ms": np.asarray(gen["decode_ms"], dtype=np.float64),
        "base_tokens": np.asarray(toks[:1], dtype=np.int64),
    }
    # The full KV dump is large past short prompts (72×4×seq×128 fp16);
    # keep it for smoke/short sequences only (TP_DUMP_KV=1 forces it).
    dump_kv = os.environ.get(
        "TP_DUMP_KV", "1" if int(gen["bucket"]) <= 512 else "0")
    if dump_kv == "1" and "kv" in gen:
        payload["kv"] = np.asarray(gen["kv"], dtype=np.float16)
    if gen["step_logits"]:
        payload["step_logits"] = np.stack(
            [np.asarray(gen["logits_tail"], dtype=np.float32)]
            + list(gen["step_logits"]), axis=0)
    np.savez_compressed(args.dump_out, **payload)
    print(f"Saved {args.dump_out}")


def _report_results(res, args, run):
    """Print timings and the generated text, then write any npz dumps."""
    if _report_bench(res):
        return
    gen_list = [r for r in res if "tokens" in r]
    if not gen_list:
        print("TP inference workers failed; see tracebacks above.", flush=True)
        return
    gen = gen_list[0]
    toks = gen["tokens"]
    if gen["decode_ms"]:
        print(f"prefill {gen['prefill_ms']:.1f} ms, decode "
              f"{np.mean(gen['decode_ms']):.1f} ms/token (first token included)")
        print(f"decode sample ms: "
              f"{' '.join(f'{m:.1f}' for m in gen['decode_ms'][:8])}")
    else:
        print(f"prefill {gen['prefill_ms']:.1f} ms (decode skipped)")
    text = run["processor"].tokenizer.decode(toks, skip_special_tokens=True)
    print("Generated:", text)
    _dump_outputs(args, run, gen, toks)


def main():
    """Parse arguments and run the two-rank TP worker processes."""
    args = _parse_args()
    run = _prepare_run(args)
    res = _run_ranks(run, args)
    _report_results(res, args, run)


if __name__ == "__main__":
    main()
