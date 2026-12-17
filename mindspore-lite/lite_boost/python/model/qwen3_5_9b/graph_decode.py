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
"""Graph-mode greedy decode for Qwen3.5-9B LiteBoost."""
from __future__ import annotations

# The graph path drives HuggingFace internals directly (StaticCache layer
# buffers, swapped forwards, per-layer overrides) and has to keep the upstream
# call signatures, so touching protected members is deliberate here.
# pylint: disable=protected-access,unused-argument

import logging
import time
from typing import NamedTuple

import torch
import torch_npu  # noqa: F401
from transformers import StaticCache

from .model import DEFAULT_PREFILL_BUCKETS

logger = logging.getLogger(__name__)


def _sync_npu():
    """Block until all pending NPU work on all streams has completed."""
    torch_npu.npu.synchronize()


def _make_static_cache(model, input_ids, max_cache_len):
    """Build a StaticCache pre-allocated to `max_cache_len`."""
    text_model = model.model if hasattr(model, "model") else model
    if hasattr(text_model, "language_model"):
        config = text_model.language_model.config
    else:
        config = text_model.config
    cache = StaticCache(config=config, max_batch_size=1, max_cache_len=max_cache_len)
    return cache


def prefill_warmup(model, input_ids, attention_mask, pixel_values=None,
                   image_grid_thw=None, mm_token_type_ids=None, device="npu:0"):
    """Run one throwaway prefill to absorb first-call lazy-init / aclnn compile."""
    extra = {}
    if pixel_values is not None:
        extra["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        extra["image_grid_thw"] = image_grid_thw
    if mm_token_type_ids is not None:
        extra["mm_token_type_ids"] = mm_token_type_ids
    with torch.inference_mode():
        _ = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            **extra,
        )
    torch_npu.npu.synchronize()


def _get_inner_model(model):
    """Return the model that holds `rope_deltas` (Qwen3_5Model or Qwen3_5TextModel)."""
    inner = model.model if hasattr(model, "model") else model
    return inner


def _decode_position_ids(model, past_len, batch_size, device):
    """Build 3D mRoPE position_ids for a single decode step."""
    inner_model = _get_inner_model(model)
    rope_deltas = getattr(inner_model, "rope_deltas", None)
    if rope_deltas is None:
        rope_deltas = torch.zeros(batch_size, 1, dtype=torch.long, device=device)
    pos_2d = torch.arange(past_len, past_len + 1, dtype=torch.long, device=device)
    pos_2d = pos_2d.view(1, 1).expand(batch_size, 1)
    pos_2d = pos_2d + rope_deltas.to(device=device, dtype=torch.long)
    position_ids = pos_2d.unsqueeze(0).expand(3, batch_size, 1)
    return position_ids


def _snapshot_state(state):
    """Clone a linear-attention state container (per-state dict or tensor)."""
    if isinstance(state, dict):
        return {k: (v.clone() if torch.is_tensor(v) else None) for k, v in state.items()}
    return state.clone() if torch.is_tensor(state) else None


def _restore_state(state, saved):
    """Copy a snapshot back in place, keeping the graph-baked device addresses."""
    if saved is None:
        return
    if isinstance(state, dict):
        for k, v in saved.items():
            if v is None:
                continue
            if torch.is_tensor(state.get(k)):
                state[k].copy_(v)
            else:
                state[k] = v.clone()
    elif torch.is_tensor(state):
        state.copy_(saved)


def _save_cache_state(cache):
    """Snapshot per-layer cache state for a post-warmup rewind."""
    with torch.inference_mode():
        saved = ([], [])
        for lyr in cache.layers:
            cl = getattr(lyr, "cumulative_length", None)
            saved[0].append(cl.clone() if torch.is_tensor(cl) else None)
            # transformers 5.x stores the linear-attention states in per-state
            # dicts (`conv_states[0]`), so snapshot those too -- without them a
            # rewind leaves the GDN state as far advanced as the throwaway
            # warmup / capture steps.
            saved[1].append(
                (_snapshot_state(getattr(lyr, "conv_states", None)),
                 _snapshot_state(getattr(lyr, "recurrent_states", None))))
    return saved


def _rewind_cache_state(cache, saved):
    """Restore cache state saved by `_save_cache_state` (undo warmup effects)."""
    with torch.inference_mode():
        for lyr, cl in zip(cache.layers, saved[0]):
            if cl is not None:
                lyr.cumulative_length.copy_(cl)
        for lyr, (cs, rs) in zip(cache.layers, saved[1]):
            _restore_state(getattr(lyr, "conv_states", None), cs)
            _restore_state(getattr(lyr, "recurrent_states", None), rs)


def _reset_static_decode_mask(model, cache, valid_len, device):
    """Make the static decode mask cover exactly `valid_len` positions.

    Full-attention decode reads an additive `[batch, 1, max_cache_len]` mask that
    is created lazily and then updated in place, one position per step. Every
    forward that runs before the replay loop (prefill, decode warmup, graph
    capture) leaves extra rows unlocked, and the KV slots behind them hold
    whatever those throwaway steps wrote -- so the mask has to be rebuilt from
    scratch whenever the loop starts from a rewound state.
    """
    from lite_boost.model.qwen3_5_9b.model import _get_static_buffers

    text_model = model.model if hasattr(model, "model") else model
    inner = text_model.language_model if hasattr(text_model, "language_model") else text_model
    with torch.inference_mode():
        for i, layer in enumerate(inner.layers):
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                continue
            cache_layer = cache.layers[i] if hasattr(cache, "layers") else None
            max_cache_len = getattr(cache_layer, "max_cache_len", None)
            if max_cache_len is None:
                continue
            buf = _get_static_buffers(attn.layer_idx, 1, max_cache_len, device)
            buf["mask"].fill_(-1e4)
            if valid_len > 0:
                buf["mask"][:, :, :valid_len] = 0


def graph_generate(
    model,
    input_ids,
    attention_mask,
    pixel_values=None,
    image_grid_thw=None,
    mm_token_type_ids=None,
    max_new_tokens: int = 256,
    device: str = "npu:0",
    num_warmup: int = 3,
    num_priming: int = 1,
    capture_graph: bool = True,
    stream=None,
    timing: dict | None = None,
):
    """Greedy decode with optional `torch.npu.graph` capture."""
    def _sync():
        torch_npu.npu.synchronize()

    prompt_len = input_ids.shape[1]
    max_cache_len = prompt_len + max_new_tokens + 16
    cache = _make_static_cache(model, input_ids, max_cache_len)

    extra_prefill = {}
    if pixel_values is not None:
        extra_prefill["pixel_values"] = pixel_values
    if image_grid_thw is not None:
        extra_prefill["image_grid_thw"] = image_grid_thw
    if mm_token_type_ids is not None:
        extra_prefill["mm_token_type_ids"] = mm_token_type_ids

    generated = []

    _sync()
    t_prefill_0 = time.time()
    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=cache,
            use_cache=True,
            **extra_prefill,
        )
    _sync()
    t_prefill = time.time() - t_prefill_0
    if timing is not None:
        timing["prefill"] = t_prefill
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    generated.append(next_tok.item())
    # The prefill wrote `prompt_len` positions into the KV cache; the decode
    # mask is created lazily by the first decode step, so seed it with exactly
    # that window (and with the right length) here.
    _reset_static_decode_mask(model, cache, input_ids.shape[1], device)

    _sync()
    t_prime_0 = time.time()
    for _ in range(num_priming):
        past_len = int(cache.get_seq_length())
        position_ids = _decode_position_ids(model, past_len, 1, device)
        with torch.inference_mode():
            out = model(
                input_ids=next_tok,
                attention_mask=None,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
            )
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        generated.append(next_tok.item())
    _sync()
    t_prime = time.time() - t_prime_0
    if timing is not None:
        timing["prime"] = t_prime

    remaining = max_new_tokens - 1 - num_priming
    if remaining <= 0:
        return generated

    if not capture_graph:
        _sync()
        t_loop_0 = time.time()
        for _ in range(remaining):
            past_len = int(cache.get_seq_length())
            position_ids = _decode_position_ids(model, past_len, 1, device)
            with torch.inference_mode():
                out = model(
                    input_ids=next_tok,
                    attention_mask=None,
                    position_ids=position_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            generated.append(next_tok.item())
        _sync()
        t_loop = time.time() - t_loop_0
        if timing is not None:
            timing["decode_loop"] = t_loop
            timing["decode_per_tok_ms"] = t_loop / remaining * 1000
        return generated

    static_input_ids = torch.zeros(1, 1, dtype=input_ids.dtype, device=device)
    static_input_ids.copy_(next_tok)

    static_position_ids = torch.zeros(3, 1, 1, dtype=torch.long, device=device)
    past_len = int(cache.get_seq_length())
    static_position_ids.copy_(_decode_position_ids(model, past_len, 1, device))

    capture_stream = stream or torch_npu.npu.Stream(device=device)

    saved_state = _save_cache_state(cache)

    _sync()
    t_warmup_0 = time.time()
    with torch_npu.npu.stream(capture_stream):
        for _ in range(num_warmup):
            with torch.inference_mode():
                _ = model(
                    input_ids=static_input_ids,
                    attention_mask=None,
                    position_ids=static_position_ids,
                    past_key_values=cache,
                    use_cache=True,
                )
    capture_stream.synchronize()
    _sync()
    t_warmup = time.time() - t_warmup_0
    if timing is not None:
        timing["warmup"] = t_warmup

    _rewind_cache_state(cache, saved_state)
    _sync()

    _sync()
    t_capture_0 = time.time()
    g = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(g, stream=capture_stream):
        with torch.inference_mode():
            static_out = model(
                input_ids=static_input_ids,
                attention_mask=None,
                position_ids=static_position_ids,
                past_key_values=cache,
                use_cache=True,
            )
    _sync()
    t_capture = time.time() - t_capture_0
    if timing is not None:
        timing["capture"] = t_capture

    # Capturing ran one real decode step on the cache; rewind it so the replay
    # loop feeds the same token at the same position, and rebuild the mask
    # because the warmup and capture steps unlocked rows past the sequence.
    _rewind_cache_state(cache, saved_state)
    replay_from = int(cache.get_seq_length())
    _reset_static_decode_mask(model, cache, replay_from, device)

    _sync()
    t_replay_0 = time.time()
    t_copy_total = 0.0
    t_replay_only = 0.0
    t_argmax_total = 0.0
    for _ in range(remaining):
        past_len = int(cache.get_seq_length())
        new_pos = _decode_position_ids(model, past_len, 1, device)
        t_c0 = time.time()
        static_input_ids.copy_(next_tok)
        static_position_ids.copy_(new_pos)
        t_copy_total += time.time() - t_c0
        t_r0 = time.time()
        g.replay()
        capture_stream.synchronize()
        t_replay_only += time.time() - t_r0
        t_a0 = time.time()
        next_tok = static_out.logits[:, -1:, :].argmax(dim=-1)
        t_argmax_total += time.time() - t_a0
        generated.append(next_tok.item())
    _sync()
    t_replay = time.time() - t_replay_0
    if timing is not None:
        timing["decode_replay"] = t_replay
        timing["decode_per_tok_ms"] = t_replay / remaining * 1000
        timing["decode_copy_ms"] = t_copy_total / remaining * 1000
        timing["decode_replay_only_ms"] = t_replay_only / remaining * 1000
        timing["decode_argmax_ms"] = t_argmax_total / remaining * 1000

    return generated


def _get_text_model_and_inner(model):
    """Return (text_model, inner_model) for Qwen3_5ForConditionalGeneration."""
    text_model = model.model if hasattr(model, "model") else model
    inner = text_model.language_model if hasattr(text_model, "language_model") else text_model
    return text_model, inner


def _prepare_prefill_inputs(
    model, input_ids, attention_mask, pixel_values, image_grid_thw,
    mm_token_type_ids, bucket, device, extra_token_embeds=None,
):
    """Eagerly run vision + 3D position_ids, then pad inputs_embeds to bucket."""
    import torch.nn.functional as F
    text_model = model.model if hasattr(model, "model") else model

    with torch.no_grad():
        inputs_embeds = text_model.get_input_embeddings()(input_ids)

        image_embeds = None
        if pixel_values is not None:
            image_outputs = text_model.get_image_features(
                pixel_values, image_grid_thw, return_dict=True,
            )
            image_embeds_list = image_outputs.pooler_output
            image_embeds = torch.cat(image_embeds_list, dim=0).to(device)
        if extra_token_embeds is not None:
            if image_embeds is not None:
                raise ValueError(
                    "pass either pixel_values or extra_token_embeds, not both")
            image_embeds = extra_token_embeds.to(
                device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        if image_embeds is not None:
            image_mask, _ = text_model.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds,
            )
            inputs_embeds = inputs_embeds.masked_scatter(
                image_mask, image_embeds.to(inputs_embeds.dtype),
            )

        position_ids = text_model.compute_3d_position_ids(
            input_ids=input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=None,
            mm_token_type_ids=mm_token_type_ids,
        )
        if isinstance(position_ids, tuple):
            position_ids = position_ids[0]
        if position_ids is None:
            position_ids = torch.arange(
                input_ids.shape[1], dtype=torch.long, device=input_ids.device,
            ).view(1, 1, -1).expand(3, 1, input_ids.shape[1]).contiguous()

        real_len = input_ids.shape[1]
        pad_len = bucket - real_len

        if pad_len > 0:
            inputs_embeds = F.pad(inputs_embeds, (0, 0, 0, pad_len), value=0)
            attention_mask_padded = F.pad(attention_mask, (0, pad_len), value=0)
            position_ids_padded = F.pad(position_ids, (0, pad_len), value=0)
        else:
            attention_mask_padded = attention_mask
            position_ids_padded = position_ids

    return inputs_embeds, attention_mask_padded, position_ids_padded, real_len


def _build_causal_pad_mask(bucket, real_len, device):
    """Build [1, 1, bucket, bucket] int8 causal+pad mask for PFA."""
    causal = torch.triu(
        torch.full((bucket, bucket), -1e4, dtype=torch.float16, device=device),
        diagonal=1,
    )
    if real_len < bucket:
        pad_rows = torch.zeros(bucket, bucket, dtype=torch.float16, device=device)
        pad_rows[real_len:, :] = -1e4
        pad_rows[:, real_len:] = -1e4
        mask = torch.minimum(causal, pad_rows)
    else:
        mask = causal
    int8_mask = torch.where(
        mask == 0,
        torch.zeros((), dtype=torch.int8, device=device),
        torch.full((), -128, dtype=torch.int8, device=device),
    )
    return int8_mask.unsqueeze(0).unsqueeze(0)


def _reset_cache_for_prefill(model, cache, real_len, bucket, device):
    """Reset StaticCache + per-layer static buffers before prefill replay."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    text_model = model.model if hasattr(model, "model") else model
    inner = text_model.language_model if hasattr(text_model, "language_model") else text_model

    with torch.inference_mode():
        for layer_cache in getattr(cache, "layers", []):
            cl = getattr(layer_cache, "cumulative_length", None)
            if cl is not None and torch.is_tensor(cl):
                cl.fill_(0)
            elif hasattr(layer_cache, "cumulative_length"):
                layer_cache.cumulative_length = 0

    with torch.inference_mode():
        if not hasattr(model, "_prefill_mask_buffers"):
            model._prefill_mask_buffers = {}
        mask_key = (bucket, str(device))
        prefill_mask = model._prefill_mask_buffers.get(mask_key)
        fresh_mask = _build_causal_pad_mask(bucket, real_len, device)
        if prefill_mask is None:
            prefill_mask = fresh_mask
            model._prefill_mask_buffers[mask_key] = prefill_mask
        else:
            prefill_mask.copy_(fresh_mask)

        if not hasattr(model, "_lb_shared_reset_buffers"):
            model._lb_shared_reset_buffers = {}
        shared = model._lb_shared_reset_buffers.get(str(device))
        if shared is None:
            shared = {
                "seq_len": torch.zeros(8, dtype=torch.int32, device=device),
                "conv_idx": torch.zeros(4, dtype=torch.int64, device=device),
            }
            model._lb_shared_reset_buffers[str(device)] = shared
        shared["seq_len"].fill_(real_len)
        pad_key = (bucket, str(device))
        if not hasattr(model, "_lb_pad_row_buffers"):
            model._lb_pad_row_buffers = {}
        pad_bufs = model._lb_pad_row_buffers.get(pad_key)
        if pad_bufs is None:
            pad_bufs = {
                "pos": torch.arange(bucket, dtype=torch.int32, device=device),
                "pad_rows": torch.empty(bucket, dtype=torch.bool, device=device),
            }
            model._lb_pad_row_buffers[pad_key] = pad_bufs
        pad_bufs["pad_rows"].copy_(pad_bufs["pos"] >= shared["seq_len"][:1])
        first_la = None
        for la in inner.layers:
            if (isinstance(getattr(la, "linear_attn", None), Qwen3_5GatedDeltaNet)
                    and getattr(la.linear_attn, "conv_kernel_size", None) is not None):
                first_la = la
                break
        if first_la is not None:
            k_size = int(first_la.linear_attn.conv_kernel_size)
            conv_idx = torch.arange(
                max(real_len - k_size, 0), real_len,
                dtype=torch.int64, device=device,
            )
            cur = shared["conv_idx"]
            if cur.numel() != conv_idx.numel():
                shared["conv_idx"] = conv_idx
            else:
                cur.copy_(conv_idx)

        for _, layer in enumerate(inner.layers):
            attn = getattr(layer, "self_attn", None)
            if attn is not None and getattr(attn, "_bucketed_prefill", False):
                attn._prefill_mask = prefill_mask
            la = getattr(layer, "linear_attn", None)
            if la is not None and isinstance(la, Qwen3_5GatedDeltaNet):
                la._static_actual_seq_len = shared["seq_len"][:1]
                la._static_seq_len8 = shared["seq_len"]
                la._static_prefill_conv_idx = shared["conv_idx"]
                la._static_pad_rows = pad_bufs["pad_rows"]
                la._lb_prefill_exact = real_len == bucket
                la._lb_bucketed_exec = True

    # The prefill writes the whole bucket into the KV cache, padding rows
    # included, so the decode mask must expose exactly the real prompt.
    _reset_static_decode_mask(model, cache, real_len, device)


def init_bucket_pipelines(
    model,
    buckets=DEFAULT_PREFILL_BUCKETS,
    device="npu:0",
    num_warmup: int = 3,
    stream=None,
    timing: dict | None = None,
    max_new_tokens: int = 0,
):
    """Init-time pooled prefill capture for continuous serving (prefill only).

    ``max_new_tokens`` only sizes the pooled cache, so the same cache can hold
    the decode steps of a request.  It does not change prefill computation or
    capture order; the default 0 keeps the original prefill-only capacity.
    """
    def _sync():
        torch_npu.npu.synchronize()

    buckets = tuple(sorted(int(b) for b in buckets))
    if not buckets:
        raise ValueError("buckets must be a non-empty sequence")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be non-negative")

    _, inner = _get_text_model_and_inner(model)
    if not getattr(inner, "_bucketed_prefill", False):
        raise RuntimeError(
            "init_bucket_pipelines requires boost_qwen3_5_9b(..., "
            "graph_mode=True, bucketed_prefill=True)")

    max_cache_len = max(buckets) + max_new_tokens + 16
    cache = _make_static_cache(model, None, max_cache_len)
    model._pool_cache = cache
    model._pool_graphs = {}
    model._pool_outs = {}
    # A new cache/mask invalidates any decode graph captured against the old one.
    model._pool_decode_graph = None
    model._pool_decode_static_input_ids = None
    model._pool_decode_static_position_ids = None
    model._pool_decode_static_out = None
    capture_stream = stream or torch_npu.npu.Stream(device=device)
    model._pool_stream = capture_stream

    def _force_tail_fill():
        for layer in inner.layers:
            la = getattr(layer, "linear_attn", None)
            if la is not None:
                la._lb_prefill_exact = False

    _sync()
    t_init_0 = time.time()
    for bucket in buckets:
        dummy_ids = torch.zeros(1, bucket, dtype=torch.long, device=device)
        dummy_mask = torch.ones(1, bucket, dtype=torch.long, device=device)
        inputs_embeds, attn_mask_padded, position_ids_padded, _ = \
            _prepare_prefill_inputs(
                model, dummy_ids, dummy_mask, None, None, None, bucket, device)

        if not hasattr(model, "_bucket_buffers"):
            model._bucket_buffers = {}
        buffers = model._bucket_buffers.get(bucket)
        if buffers is None:
            buffers = {
                "inputs_embeds": torch.zeros(
                    1, bucket, inputs_embeds.shape[-1],
                    dtype=inputs_embeds.dtype, device=device),
                "attn_mask": torch.zeros(
                    1, bucket, dtype=attn_mask_padded.dtype, device=device),
                "position_ids": torch.zeros(
                    3, 1, bucket, dtype=torch.long, device=device),
            }
            model._bucket_buffers[bucket] = buffers
        static_inputs_embeds = buffers["inputs_embeds"]
        static_attn_mask = buffers["attn_mask"]
        static_position_ids = buffers["position_ids"]

        _reset_cache_for_prefill(model, cache, bucket, bucket, device)
        _force_tail_fill()
        static_inputs_embeds.copy_(inputs_embeds)
        static_attn_mask.copy_(attn_mask_padded)
        static_position_ids.copy_(position_ids_padded)

        prev_internal_fmt = getattr(
            torch.npu.config, "allow_internal_format", True)
        try:
            torch.npu.config.allow_internal_format = False

            _sync()
            t_warmup_0 = time.time()
            with torch_npu.npu.stream(capture_stream):
                for _ in range(num_warmup):
                    _reset_cache_for_prefill(
                        model, cache, bucket, bucket, device)
                    _force_tail_fill()
                    with torch.inference_mode():
                        inner(
                            inputs_embeds=static_inputs_embeds,
                            attention_mask=static_attn_mask,
                            position_ids=static_position_ids,
                            past_key_values=cache,
                            use_cache=True,
                        )
            capture_stream.synchronize()
            _sync()
            t_warmup = time.time() - t_warmup_0

            with torch_npu.npu.stream(capture_stream):
                _reset_cache_for_prefill(
                    model, cache, bucket, bucket, device)
                _force_tail_fill()
            capture_stream.synchronize()
            _sync()

            _sync()
            t_capture_0 = time.time()
            g_prefill = torch_npu.npu.NPUGraph()
            with torch_npu.npu.graph(g_prefill, stream=capture_stream):
                with torch.inference_mode():
                    inner_out = inner(
                        inputs_embeds=static_inputs_embeds,
                        attention_mask=static_attn_mask,
                        position_ids=static_position_ids,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    static_prefill_out = inner_out.last_hidden_state
            _sync()
            t_capture = time.time() - t_capture_0
        finally:
            torch.npu.config.allow_internal_format = prev_internal_fmt

        model._pool_graphs[bucket] = g_prefill
        model._pool_outs[bucket] = static_prefill_out
        if timing is not None:
            timing[f"init_warmup_{bucket}"] = t_warmup
            timing[f"init_capture_{bucket}"] = t_capture
        logger.info("%s", f"[pool-init] bucket={bucket} "
              f"warmup={t_warmup * 1000:.0f}ms "
              f"capture={t_capture * 1000:.0f}ms")

    _sync()
    if timing is not None:
        timing["init_total"] = time.time() - t_init_0
    return cache


def pooled_prefill(
    model,
    input_ids,
    attention_mask=None,
    pixel_values=None,
    image_grid_thw=None,
    mm_token_type_ids=None,
    extra_token_embeds=None,
    device="npu:0",
    timing: dict | None = None,
):
    """One prefill request on the pooled pipelines (prefill only, no decode)."""
    graphs = getattr(model, "_pool_graphs", None)
    if not graphs:
        raise RuntimeError(
            "pooled_prefill: init_bucket_pipelines(model, buckets, device) "
            "must run first (no pooled bucket graphs on this model)")

    real_len = input_ids.shape[1]
    eligible = [b for b in graphs if b >= real_len]
    if not eligible:
        raise ValueError(
            f"pooled_prefill: prompt length {real_len} exceeds the largest "
            f"pooled bucket {max(graphs)} — route to an overflow path "
            f"(e.g. graph_generate) instead")
    bucket = min(eligible)

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)

    torch_npu.npu.synchronize()
    t_prep_0 = time.time()
    inputs_embeds, attn_mask_padded, position_ids_padded, real_len = \
        _prepare_prefill_inputs(
            model, input_ids, attention_mask, pixel_values, image_grid_thw,
            mm_token_type_ids, bucket, device,
            extra_token_embeds=extra_token_embeds)
    torch_npu.npu.synchronize()
    t_prep = time.time() - t_prep_0

    t_reset_0 = time.time()
    _reset_cache_for_prefill(model, model._pool_cache, real_len, bucket, device)
    _, inner = _get_text_model_and_inner(model)
    torch_npu.npu.synchronize()
    t_reset = time.time() - t_reset_0

    buffers = model._bucket_buffers[bucket]
    t_copy_0 = time.time()
    buffers["inputs_embeds"].copy_(inputs_embeds)
    buffers["attn_mask"].copy_(attn_mask_padded)
    buffers["position_ids"].copy_(position_ids_padded)
    t_copy = time.time() - t_copy_0

    t_replay_0 = time.time()
    graphs[bucket].replay()
    model._pool_stream.synchronize()
    torch_npu.npu.synchronize()
    t_replay = time.time() - t_replay_0

    for layer in inner.layers:
        la = getattr(layer, "linear_attn", None)
        if la is not None:
            la._lb_bucketed_exec = False

    t_lm_0 = time.time()
    prefill_out = pooled_prefill_output(model, bucket)
    last_hidden = prefill_out[:, real_len - 1:real_len, :]
    with torch.no_grad():
        logits = model.lm_head(last_hidden)
    next_tok = int(logits.argmax(dim=-1).item())
    t_lm = time.time() - t_lm_0

    if timing is not None:
        timing.update({
            "bucket": bucket, "real_len": real_len,
            "prep": t_prep, "reset": t_reset, "copy": t_copy,
            "replay": t_replay, "lm_head": t_lm,
            "prefill_total": (t_prep + t_reset + t_copy + t_replay + t_lm),
        })
    return next_tok, logits


def pooled_prefill_output(model, bucket):
    """Static prefill output tensor captured for ``bucket`` by ``pooled_prefill``.

    Public accessor for callers outside this module (e.g. the serving runner);
    ``pooled_prefill`` fills ``model._pool_outs[bucket]`` during graph capture
    and the buffer is reused (overwritten) by every replay of that bucket.
    """
    return model._pool_outs[bucket]


def _set_cache_seq_length(cache, length):
    """Set the logical sequence length of every cache layer in place."""
    with torch.inference_mode():
        for layer_cache in getattr(cache, "layers", []):
            cl = getattr(layer_cache, "cumulative_length", None)
            if cl is not None and torch.is_tensor(cl):
                cl.fill_(length)
            elif hasattr(layer_cache, "cumulative_length"):
                layer_cache.cumulative_length = length


def _prepare_decode_state(model, cache):
    """Validate linear-attention state and clear prefill-only trace flags.

    ``init_bucket_pipelines`` must run first: each bucket capture executes a
    real prefill, which allocates the KV / GDN state buffers the decode graph
    bakes in and leaves ``has_previous_state`` true so the trace takes the
    incremental linear-attention branch.
    """
    _, inner = _get_text_model_and_inner(model)
    for layer_idx, layer in enumerate(inner.layers):
        if getattr(layer, "linear_attn", None) is None:
            continue
        state_flags = getattr(cache.layers[layer_idx], "has_previous_state", None)
        if not isinstance(state_flags, dict) or not all(state_flags.values()):
            raise RuntimeError(
                "init_decode_pipeline: linear-attention state is not initialized; "
                "run init_bucket_pipelines (its captures execute a real prefill) "
                "before capturing decode")
        # Prefill-only trace flags must not leak into the decode graph.
        layer.linear_attn._lb_bucketed_exec = False


def _warmup_decode(model, static_input_ids, static_position_ids,
                   capture_stream, num_warmup):
    """Run ``num_warmup`` real decode steps on the capture stream.

    Returns the wall-clock warmup duration in seconds.
    """
    t_warmup_0 = time.time()
    with torch_npu.npu.stream(capture_stream):
        for _ in range(num_warmup):
            with torch.inference_mode():
                _ = model(
                    input_ids=static_input_ids,
                    attention_mask=None,
                    position_ids=static_position_ids,
                    past_key_values=model._pool_cache,
                    use_cache=True,
                )
    capture_stream.synchronize()
    _sync_npu()
    return time.time() - t_warmup_0


def _capture_decode_graph(model, static_input_ids, static_position_ids,
                          capture_stream, step_times):
    """Capture one decode step as an NPU graph; returns (graph, static output).

    ``step_times["capture"]`` receives the wall-clock capture duration
    (including the trailing synchronization).
    """
    t_capture_0 = time.time()
    g_decode = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(g_decode, stream=capture_stream):
        with torch.inference_mode():
            static_decode_out = model(
                input_ids=static_input_ids,
                attention_mask=None,
                position_ids=static_position_ids,
                past_key_values=model._pool_cache,
                use_cache=True,
            )
    _sync_npu()
    step_times["capture"] = time.time() - t_capture_0
    return g_decode, static_decode_out


def _record_decode_init_timing(timing, t_init_0, step_times):
    """Fill the decode-capture timing entries and log the latency summary."""
    if timing is not None:
        timing["decode_warmup"] = step_times["warmup"]
        timing["decode_capture"] = step_times["capture"]
        timing["decode_init_total"] = time.time() - t_init_0
    logger.info("%s", f"[decode-init] warmup={step_times['warmup'] * 1000:.0f}ms "
          f"capture={step_times['capture'] * 1000:.0f}ms")


def init_decode_pipeline(model, device="npu:0", num_warmup: int = 3,
                         stream=None, timing: dict | None = None):
    """Capture the decode NPU graph once, on the post-prefill pooled cache.

    ``init_bucket_pipelines`` must run first: each bucket capture executes a
    real prefill, which allocates the KV / GDN state buffers the decode graph
    bakes in and leaves ``has_previous_state`` true so the trace takes the
    incremental linear-attention branch.  The capture executes one real decode
    step, so its cache mutation is rewound afterwards.
    """
    cache = getattr(model, "_pool_cache", None)
    if cache is None or not getattr(model, "_pool_graphs", None):
        raise RuntimeError(
            "init_decode_pipeline: init_bucket_pipelines(model, buckets, device) "
            "must run first")
    if getattr(model, "_pool_decode_graph", None) is not None:
        return model._pool_decode_graph

    capture_stream = stream or getattr(model, "_pool_stream", None)
    if capture_stream is None:
        capture_stream = torch_npu.npu.Stream(device=device)

    _prepare_decode_state(model, cache)

    _sync_npu()
    t_init_0 = time.time()
    saved_state = _save_cache_state(cache)
    static_input_ids = torch.zeros(1, 1, dtype=torch.long, device=device)
    static_position_ids = torch.zeros(3, 1, 1, dtype=torch.long, device=device)
    static_position_ids.copy_(
        _decode_position_ids(model, int(cache.get_seq_length()), 1, device))

    step_times = {"warmup": _warmup_decode(model, static_input_ids,
                                           static_position_ids, capture_stream,
                                           num_warmup)}
    _rewind_cache_state(cache, saved_state)
    _sync_npu()

    g_decode, static_decode_out = _capture_decode_graph(
        model, static_input_ids, static_position_ids, capture_stream, step_times)

    # Warmup and capture advanced the cache and unlocked extra mask rows; undo
    # both so the first request replays from its own post-prefill state.
    _rewind_cache_state(cache, saved_state)
    _reset_static_decode_mask(model, cache, int(cache.get_seq_length()), device)

    model._pool_decode_graph = g_decode
    model._pool_decode_static_input_ids = static_input_ids
    model._pool_decode_static_position_ids = static_position_ids
    model._pool_decode_static_out = static_decode_out
    model._pool_decode_stream = capture_stream
    model._pool_decode_max_cache_len = cache.get_max_length()
    model._pool_decode_device = str(static_input_ids.device)

    _record_decode_init_timing(timing, t_init_0, step_times)
    return g_decode


# Stop tokens are only checked once per block in the non-synchronizing loop;
# a block is at most this many steps, so a hit wastes at most the rest of it.
_STOP_CHECK_BLOCK = 8


class _DecodePipeline(NamedTuple):
    """Static buffers and metadata captured by ``init_decode_pipeline``."""

    graph: object
    cache: object
    input_ids: object
    position_ids: object
    out: object
    stream: object
    max_cache_len: int


class _DecodeReplay(NamedTuple):
    """Outcome of one pooled-decode replay pass.

    ``t_copy`` / ``t_replay`` / ``t_argmax`` accumulate the per-stage seconds
    (zero for the non-synchronizing pass, which cannot observe them per step);
    ``t_total`` is the whole replay duration.
    """

    generated: object
    executed: int
    stop_token: object
    finish_reason: str
    t_copy: float
    t_replay: float
    t_argmax: float
    t_total: float


def _fetch_decode_pipeline(model):
    """Load the captured decode pipeline, validating the pooled cache matches."""
    g_decode = getattr(model, "_pool_decode_graph", None)
    if g_decode is None:
        raise RuntimeError(
            "pooled_decode: init_bucket_pipelines + init_decode_pipeline "
            "must run first")
    cache = model._pool_cache
    max_cache_len = getattr(model, "_pool_decode_max_cache_len", None)
    if max_cache_len is None or cache.get_max_length() != max_cache_len:
        raise RuntimeError(
            "pooled_decode: the pooled cache no longer matches the captured "
            "decode graph; do not mix pooled paths with graph_generate "
            "in the same process")
    return _DecodePipeline(
        graph=g_decode,
        cache=cache,
        input_ids=model._pool_decode_static_input_ids,
        position_ids=model._pool_decode_static_position_ids,
        out=model._pool_decode_static_out,
        stream=getattr(model, "_pool_decode_stream", None),
        max_cache_len=max_cache_len,
    )


def _resolve_stop_ids(stop_token_ids):
    """Normalize ``stop_token_ids`` (None / int / iterable) into a frozenset."""
    if stop_token_ids is None:
        return frozenset()
    if isinstance(stop_token_ids, int):
        return frozenset((stop_token_ids,))
    return frozenset(int(tok) for tok in stop_token_ids)


def _decode_pos_offset(model):
    """Return the mRoPE delta to add to the next decode position."""
    inner_model = _get_inner_model(model)
    rope_deltas = getattr(inner_model, "rope_deltas", None)
    return 0 if rope_deltas is None else int(rope_deltas.item())


def _fill_zero_decode_timing(timing, finish_reason, stop_token):
    """Fill zeroed decode timing entries for a zero-step request."""
    if timing is not None:
        timing["decode_replay"] = 0.0
        timing["decode_per_tok_ms"] = 0.0
        timing["decode_copy_ms"] = 0.0
        timing["decode_replay_only_ms"] = 0.0
        timing["decode_argmax_ms"] = 0.0
        timing["decode_steps"] = 0
        timing["finish_reason"] = finish_reason
        timing["stop_token"] = stop_token


def _replay_decode_no_sync(pipeline, next_tok, static_pos_value, remaining,
                           stop_ids):
    """Replay the decode graph in blocks without per-step host sync.

    The generated ids are only visible on the host once a block completes, so
    stop tokens are checked every ``_STOP_CHECK_BLOCK`` steps; a hit wastes at
    most the rest of that block.
    """
    generated = torch.zeros(
        remaining, dtype=torch.long, device=pipeline.input_ids.device)
    executed = remaining
    stop_token = None
    finish_reason = "length"
    t_total_0 = time.time()
    with torch_npu.npu.stream(pipeline.stream):
        if stop_ids:
            for block_0 in range(0, remaining, _STOP_CHECK_BLOCK):
                block_len = min(_STOP_CHECK_BLOCK, remaining - block_0)
                for step in range(block_0, block_0 + block_len):
                    pipeline.input_ids.copy_(next_tok)
                    pipeline.position_ids.fill_(static_pos_value)
                    pipeline.graph.replay()
                    next_tok = pipeline.out.logits[:, -1:, :].argmax(dim=-1)
                    generated[step] = next_tok.view(-1)
                    static_pos_value += 1
                pipeline.stream.synchronize()
                block_tokens = generated[
                    block_0:block_0 + block_len].cpu().tolist()
                hit = next(
                    (idx for idx, tok in enumerate(block_tokens)
                     if tok in stop_ids), None)
                if hit is not None:
                    executed = block_0 + hit + 1
                    stop_token = int(block_tokens[hit])
                    finish_reason = "stop"
                    break
                executed = block_0 + block_len
        else:
            for step in range(remaining):
                pipeline.input_ids.copy_(next_tok)
                pipeline.position_ids.fill_(static_pos_value)
                pipeline.graph.replay()
                next_tok = pipeline.out.logits[:, -1:, :].argmax(dim=-1)
                generated[step] = next_tok.view(-1)
                static_pos_value += 1
    _sync_npu()
    return _DecodeReplay(generated, executed, stop_token, finish_reason,
                         0.0, 0.0, 0.0, time.time() - t_total_0)


def _replay_decode_sync(pipeline, next_tok, static_pos_value, remaining,
                        stop_ids):
    """Replay the decode graph step-by-step with per-step synchronization.

    The three ``marks`` entries accumulate the copy / graph-replay / argmax
    wall-clock seconds so per-stage latencies can be reported per token.
    """
    generated = torch.zeros(
        remaining, dtype=torch.long, device=pipeline.input_ids.device)
    executed = remaining
    stop_token = None
    finish_reason = "length"
    marks = [0.0, 0.0, 0.0]
    t_total_0 = time.time()
    for step in range(remaining):
        t_stage_0 = time.time()
        pipeline.input_ids.copy_(next_tok)
        pipeline.position_ids.fill_(static_pos_value)
        marks[0] += time.time() - t_stage_0
        t_stage_0 = time.time()
        pipeline.graph.replay()
        if pipeline.stream is not None:
            pipeline.stream.synchronize()
        marks[1] += time.time() - t_stage_0
        t_stage_0 = time.time()
        next_tok = pipeline.out.logits[:, -1:, :].argmax(dim=-1)
        generated[step] = next_tok.view(-1)
        marks[2] += time.time() - t_stage_0
        static_pos_value += 1
        executed = step + 1
        if stop_ids:
            token = int(next_tok.item())
            if token in stop_ids:
                stop_token = token
                finish_reason = "stop"
                break
    _sync_npu()
    return _DecodeReplay(generated, executed, stop_token, finish_reason,
                         marks[0], marks[1], marks[2], time.time() - t_total_0)


def pooled_decode(model, first_token, real_len: int, max_new_tokens: int,
                  device="npu:0", timing: dict | None = None,
                  opt_no_decode_sync: bool = False, stop_token_ids=None):
    """Replay the startup-captured decode graph for one request.

    ``first_token`` comes from ``pooled_prefill``, so ``max_new_tokens`` counts
    it and the function runs up to ``max_new_tokens - 1`` graph steps.  When
    ``stop_token_ids`` is given (an int or an iterable of ints), generation
    ends as soon as one of those ids is produced and ``timing`` reports
    ``finish_reason="stop"`` (plus ``stop_token``); otherwise it runs the full
    budget and reports ``"length"``.  Per-token latencies average over the
    steps actually run, and ``timing["decode_steps"]`` counts them.  The
    pooled cache is left advanced; the next ``pooled_prefill`` resets it.
    """
    pipeline = _fetch_decode_pipeline(model)
    first_token = int(first_token)
    stop_ids = _resolve_stop_ids(stop_token_ids)
    if first_token in stop_ids:
        _fill_zero_decode_timing(timing, "stop", first_token)
        return [first_token]
    remaining = int(max_new_tokens) - 1
    if remaining <= 0:
        _fill_zero_decode_timing(timing, "length", None)
        return [first_token]
    if real_len + remaining > pipeline.max_cache_len:
        raise ValueError(
            f"pooled_decode: real_len={real_len} + {remaining} decode steps "
            f"exceeds pooled cache capacity {pipeline.max_cache_len}; call "
            f"init_bucket_pipelines(..., max_new_tokens={max_new_tokens})")

    # pooled_prefill leaves cumulative_length at the padded bucket; the decode
    # graph writes at the logical end of the real prompt.
    _set_cache_seq_length(pipeline.cache, real_len)
    static_pos_value = real_len + _decode_pos_offset(model)
    next_tok = torch.tensor(
        [[first_token]], dtype=pipeline.input_ids.dtype,
        device=pipeline.input_ids.device)

    replay = (_replay_decode_no_sync(pipeline, next_tok, static_pos_value,
                                     remaining, stop_ids)
              if opt_no_decode_sync else
              _replay_decode_sync(pipeline, next_tok, static_pos_value,
                                  remaining, stop_ids))

    generated = [first_token]
    generated.extend(replay.generated[:replay.executed].cpu().tolist())
    if timing is not None:
        timing["decode_replay"] = replay.t_total
        timing["decode_per_tok_ms"] = replay.t_total / replay.executed * 1000
        timing["decode_copy_ms"] = replay.t_copy / replay.executed * 1000
        timing["decode_replay_only_ms"] = replay.t_replay / replay.executed * 1000
        timing["decode_argmax_ms"] = replay.t_argmax / replay.executed * 1000
        timing["decode_steps"] = replay.executed
        timing["finish_reason"] = replay.finish_reason
        timing["stop_token"] = replay.stop_token
    return generated
