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
"""ACL-graph decode for the 300IDUO Qwen3.5-35B-A3B LiteBoost path.

The eager decode step is host-submission bound: a 35B step launches ~1950
kernels and the 300IDUO needs ~20 us per launch, so the device sits idle for
roughly half of every 94.5 ms token (msprof: 47.7 ms busy, 70 ms free under
the profiler).  Qwen3-30B-A3B lost that overhead by capturing the whole step
into an ACL graph (143 ms/token eager -> 28.4 ms captured), and this module
does the same for the hybrid 35B model, taking the 3072-token decode from
94.5 to 32.1 ms/token - 32.2 ms of which is kernel time, i.e. the step is
device bound afterwards:

* :class:`StaticKVCache` replaces HF's dynamic cache with dense buffers whose
  shapes never change.  The 10 full-attention layers get a
  ``[1, kv_heads, max_len, 256]`` KV pair written through ``index_copy_`` at a
  *position buffer*; the 30 GDN layers adopt the conv/SSM state tensors of the
  prefill cache, which the fused conv and recurrent kernels already update in
  place.
* :class:`DecodeGraph` captures ``embed -> 40 layers -> norm -> lm_head ->
  argmax``.  The causal mask is derived from the position buffer *inside* the
  graph, so a step is one 4-byte host write, one 8-byte write and a replay.

Two details are 300IDUO-specific and are why this could not simply reuse the
30B module:

* Qwen3.5's attention heads are 256 wide, and IFA on this SoC rejects that
  width *when gqa > 1*.  Repeating the KV heads to the query-head count makes
  gqa == 1, which skips the check while keeping IFA's dense-cache path (PFA
  refuses any mask unless Qs == Kvs, so it cannot serve a padded cache).
  The buffers therefore store one KV copy per query head and the step only
  replicates the new token, not the whole padded cache per layer.
* ``recurrent_gated_delta_rule`` returns a *clone* of the state, i.e. the
  eager path advances the state by rebinding a Python name.  A replay runs no
  Python, so the captured step copies the op's output back into the state
  buffer it read from.
"""
from __future__ import annotations

__all__ = ["StaticKVCache", "DecodeGraph", "build_static_cache"]

import importlib

import torch

from .model import _get_text_model, _gdn_op_layout_state

_FULL_ATTN = "full_attention"


class _GdnLayerState:
    """The part of HF's linear-attention cache the GDN fast path reads."""

    def __init__(self, conv_state=None, recurrent_state=None):
        self.conv_states = [conv_state]
        self.recurrent_states = [recurrent_state]
        # The fast path only runs when the layer reports a previous state, so
        # an empty static layer stays on HF's prefill path on purpose.
        self.has_previous_state = [conv_state is not None
                                   and recurrent_state is not None]
        self.record_past = False


class StaticKVCache:
    """Dense static attention/GDN state usable under ACL graph replay.

    Mimics ``transformers.Cache`` for the two layer kinds the model mixes, and
    is pick-up-and-play with the already-patched forwards: the full-attention
    forward calls ``update(key, value, layer_idx)`` and the GDN fast path reads
    ``layers[layer_idx].conv_states[0]`` / ``.recurrent_states[0]``.

    ``batch`` sequences advance one token per step, but not necessarily from
    the same position: a batch of prompts with different lengths keeps each
    row's own cursor, so the buffers are the only batch-dependent part: KV
    gains a leading row dimension, and the GDN state keeps the batch its
    prefill produced.
    """

    def __init__(self, config, device, max_len: int, dtype=torch.float16,
                 expand_kv_heads: bool = True, batch: int = 1):
        self.max_len = int(max_len)
        self.batch = int(batch)
        self.seq_len = 0
        self.device = device
        self.layer_types = list(config.layer_types)
        self.num_layers = len(self.layer_types)
        # Per-layer write cursor for the non-captured path: each layer appends
        # its own step, so one shared `seq_len` would make layer 0's append move
        # every later layer's start.
        self._fill = [0] * self.num_layers
        self.source_kv_heads = int(config.num_key_value_heads)
        # IFA refuses 256-wide heads while gqa > 1, so the captured step needs
        # one KV copy per query head.  Storing them here keeps that replication
        # to the new token - replicating the whole padded cache inside every
        # replay cost 45 us x 20 launches per token.
        self.num_kv_heads = (int(config.num_attention_heads) if expand_kv_heads
                             else self.source_kv_heads)
        head_dim = getattr(config, "head_dim", None)
        self.head_dim = int(head_dim or
                            config.hidden_size // config.num_attention_heads)
        self.k: list = [None] * self.num_layers
        self.v: list = [None] * self.num_layers
        self.layers: list = [None] * self.num_layers
        for idx, kind in enumerate(self.layer_types):
            if kind == _FULL_ATTN:
                shape = (self.batch, self.num_kv_heads, self.max_len,
                         self.head_dim)
                self.k[idx] = torch.zeros(shape, dtype=dtype, device=device)
                self.v[idx] = torch.zeros(shape, dtype=dtype, device=device)
            else:
                self.layers[idx] = _GdnLayerState()
        # Set by DecodeGraph: writing to a buffer, not a Python index, is what
        # lets the scatter survive capture.
        self.graph_mode = False
        self.pos_idx = None
        self.graph_mask = None
        # Row offsets are short tables over a fixed shape, so build them once
        # here instead of on the first step.
        self._head_offsets = torch.arange(
            self.num_kv_heads, dtype=torch.long, device=device) * self.max_len
        self._batch_offsets = (
            torch.arange(self.batch, dtype=torch.long, device=device)
            * (self.num_kv_heads * self.max_len)).view(-1, 1)

    def __len__(self) -> int:
        return self.num_layers

    def reset(self, seq_len: int = 0) -> None:
        """Rewind the write cursor (buffers keep their contents)."""
        self.seq_len = int(seq_len)
        self._fill = [self.seq_len] * self.num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return the number of KV rows already written to the shared cache."""
        del layer_idx  # HF accepts a per-layer query; this cache is shared
        return self.seq_len

    def get_max_cache_shape(self) -> int:
        """Return the capacity, in KV rows, of the static cache buffers."""
        return self.max_len

    def update(self, key_states, value_states, layer_idx: int,
               cache_kwargs=None):
        """Append one step of KV and return the whole dense cache."""
        del cache_kwargs  # HF passes position metadata the static cache ignores
        if self.graph_mode:
            rows = self._graph_rows()
            self.k[layer_idx].view(-1, self.head_dim).index_copy_(
                0, rows, self.to_cache_heads(key_states).reshape(
                    -1, self.head_dim))
            self.v[layer_idx].view(-1, self.head_dim).index_copy_(
                0, rows, self.to_cache_heads(value_states).reshape(
                    -1, self.head_dim))
            return self.k[layer_idx], self.v[layer_idx]
        start = self._fill[layer_idx]
        end = start + key_states.shape[2]
        if end > self.max_len:
            raise RuntimeError(
                f"static KV cache overflow: {end} > {self.max_len}")
        self.k[layer_idx][:, :, start:end].copy_(
            self.to_cache_heads(key_states))
        self.v[layer_idx][:, :, start:end].copy_(
            self.to_cache_heads(value_states))
        self._fill[layer_idx] = end
        self.seq_len = max(self._fill)
        return (self.k[layer_idx][:, :, :end],
                self.v[layer_idx][:, :, :end])

    def to_cache_heads(self, kv):
        """Replicate KV heads up to the count the buffers store."""
        if self.num_kv_heads == self.source_kv_heads:
            return kv
        rep = self.num_kv_heads // self.source_kv_heads
        return kv.repeat_interleave(rep, dim=1)

    def _head_rows(self):
        """Row offset of each KV head inside the flattened cache."""
        return self._head_offsets

    def _graph_rows(self):
        """Flat row of every (sequence, head) slot one step writes."""
        rows = self._head_rows().view(1, -1) + self.pos_idx.view(-1, 1)
        return (rows + self._batch_offsets).reshape(-1)


def _cache_device_dtype(past, dtype):
    """Device and dtype of the prefill cache, taken from a layer that has state."""
    for layer in past.layers:
        keys = getattr(layer, "keys", None)
        if keys is not None:
            return keys.device, dtype or keys.dtype
    conv = getattr(past.layers[0], "conv_states", None)
    if conv and conv[0] is not None:
        return conv[0].device, dtype or conv[0].dtype
    raise TypeError("prefill cache exposes neither KV nor conv state")


def _cache_batch(past) -> int:
    """Sequence count the prefill produced, read from the first populated layer."""
    for layer in past.layers:
        keys = getattr(layer, "keys", None)
        if keys is not None:
            return int(keys.shape[0])
    conv = getattr(past.layers[0], "conv_states", None)
    if conv and conv[0] is not None:
        return int(conv[0].shape[0])
    raise TypeError("prefill cache exposes neither KV nor conv state")


def _start_vector(lengths, device):
    """Per-row prompt lengths as a ``long`` device tensor.

    ``lengths`` may be one shared count, the common full-prompt case, or one
    count per row for a right-padded batch.
    """
    if torch.is_tensor(lengths):
        return lengths.to(device=device, dtype=torch.long).reshape(-1)
    if isinstance(lengths, int):
        return torch.tensor([lengths], dtype=torch.long, device=device)
    return torch.as_tensor(lengths, dtype=torch.long,
                           device=device).reshape(-1)


def build_static_cache(model, past, lengths, max_len: int,
                       dtype=None) -> StaticKVCache:
    """Adopt a finished prefill cache into the static buffers.

    The attention KV is copied into the padded buffers; the GDN conv/SSM state
    tensors are adopted by reference, exactly as the eager fast path does, so
    the captured step starts from the state prefill produced.  ``dtype``
    defaults to the cache's own, so a bf16 model does not silently get fp16
    buffers.  The batch comes from the prefill itself: the captured step
    serves exactly the sequences that prefill ran.

    ``lengths`` is each row's real prompt length (one count for a full batch).
    The whole prefill rectangle is copied, not just the longest prompt: the
    rows that stop earlier keep their pad tail in the buffer, and the step's
    per-row mask hides it.
    """
    text_model = _get_text_model(model)
    device, dtype = _cache_device_dtype(past, dtype)
    cache = StaticKVCache(text_model.config, device, max_len, dtype=dtype,
                          batch=_cache_batch(past))
    starts = _start_vector(lengths, device)
    if int(starts.max().item()) > max_len:
        raise RuntimeError(
            f"prompt {int(starts.max().item())} exceeds the static cache "
            f"{max_len}")
    width = _kv_width(past, starts)
    for idx, kind in enumerate(cache.layer_types):
        layer = past.layers[idx]
        if kind == _FULL_ATTN:
            cache.k[idx][:, :, :width].copy_(
                cache.to_cache_heads(layer.keys))
            cache.v[idx][:, :, :width].copy_(
                cache.to_cache_heads(layer.values))
        else:
            cache.layers[idx] = _GdnLayerState(
                layer.conv_states[0], layer.recurrent_states[0])
    cache.reset(int(starts.max().item()))
    return cache


def _kv_width(past, starts):
    """Columns of the prefill KV rectangle to copy into the static buffers."""
    for layer in past.layers:
        keys = getattr(layer, "keys", None)
        if keys is not None:
            return int(keys.shape[2])
    return int(starts.max().item())


class DecodeGraph:
    """Captured single-token decode step over ``cache.batch`` sequences.

    Usage::

        cache = build_static_cache(model, past, prompt_len, max_len)
        graph = DecodeGraph(model, cache, device).capture()
        position = [prompt_len] * cache.batch    # one start per row
        for _ in range(max_new_tokens):
            tokens = graph.step(tokens, position)
            position = [value + 1 for value in position]
            cache.reset(max(position))
    """

    def __init__(self, model, cache: StaticKVCache, device,
                 warmup_runs: int = 2):
        self.model = model
        self.text_model = _get_text_model(model)
        self.cache = cache
        self.device = device
        self.batch = cache.batch
        self.warmup_runs = max(1, int(warmup_runs))

        # 1-D buffers: aclnn's in-place fill rejects a 2-D target on 300IDUO, and
        # the graph widens them with view().  One entry per sequence.
        self.input_ids = torch.zeros(self.batch, dtype=torch.long,
                                     device=device)
        self.position_ids = torch.zeros(self.batch, dtype=torch.long,
                                        device=device)
        cache.pos_idx = self.position_ids
        self.mask_cols = torch.arange(
            cache.max_len, dtype=torch.long, device=device).view(1, 1, 1, -1)
        # Registers ``torch.npu``; nothing from the module is referenced here.
        importlib.import_module("torch_npu")
        self.graph = torch.npu.NPUGraph()
        self.logits = None
        self.next_token = None
        self._captured = False

    def _run(self):
        """One forward pass of ``embed -> layers -> norm -> lm_head``."""
        text_model = self.text_model
        pos = self.position_ids.view(-1, 1)
        # The mask is data, not shape: deriving it inside the graph is what
        # leaves the captured step with no per-token host work beyond the two
        # buffer writes.  It is built per row because a right-padded batch's
        # rows decode from their own starts, and a row must not see the pad
        # columns the prefill left after its prompt.
        self.cache.graph_mask = self.mask_cols > self.position_ids.view(
            -1, 1, 1, 1)
        hidden = text_model.embed_tokens(self.input_ids.view(-1, 1))
        position_embeddings = text_model.rotary_emb(hidden, position_ids=pos)
        for layer in text_model.layers:
            hidden = layer(
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=None,
                position_ids=pos,
                past_key_values=self.cache,
                use_cache=True,
            )
        self.logits = self.model.lm_head(text_model.norm(hidden))
        self.next_token = self.logits[:, -1, :].argmax(dim=-1)
        return self.logits

    def capture(self):
        """Capture the step at a scratch position past the usable range."""
        if self._captured:
            return self
        import torch_npu
        scratch = self.cache.max_len - 1
        snapshot = self._snapshot_states()
        self.cache.graph_mode = True
        try:
            self.position_ids.fill_(scratch)
            self.input_ids.zero_()
            with torch.inference_mode():
                for _ in range(self.warmup_runs):
                    _ = self._run()
                torch_npu.npu.synchronize()
                with torch.npu.graph(self.graph):
                    _ = self._run()
            torch_npu.npu.synchronize()
        finally:
            # The state tensors were produced by the inference-mode prefill, so
            # writing them back needs the same mode.
            with torch.inference_mode():
                self._restore_states(snapshot)
        self._captured = True
        return self

    def step(self, tokens, position):
        """Replay one decode step and return the greedy next token per row.

        ``position`` is one ordinal for a lockstep batch or one per row for a
        right-padded batch, where each row's next token goes right after its
        own prompt.  The step's mask is built from this buffer inside the
        graph, so a per-row position hides the pad tail of every short row.
        """
        if not self._captured:
            _ = self.capture()
        if isinstance(position, int):
            if not 0 <= position < self.cache.max_len:
                raise RuntimeError(
                    f"decode position {position} outside the static cache "
                    f"[0, {self.cache.max_len})")
            self.position_ids.fill_(position)
        else:
            if not torch.is_tensor(position) \
                    and any(not 0 <= p < self.cache.max_len
                            for p in position):
                # A host list is cheap to check; a device tensor would need a
                # sync per step, so the caller keeps it in range instead.
                raise RuntimeError(
                    f"decode position outside the static cache "
                    f"[0, {self.cache.max_len}): {position}")
            self.position_ids.copy_(_start_vector(position, self.device))
        if isinstance(tokens, int):
            self.input_ids.fill_(tokens)
        else:
            self.input_ids.copy_(torch.tensor(
                tokens, dtype=torch.long, device=self.device))
        self.graph.replay()
        return self.next_token.reshape(-1).tolist()

    def adopt(self, past, lengths):
        """Refill every buffer from a new prefill of the same shape.

        The captured graph reads fixed addresses, so a second request cannot
        build a fresh cache: the new prefill's KV and GDN state are copied into
        the buffers the capture already points at.  ``lengths`` is each row's
        real prompt length; the KV copy takes the whole rectangle so a row
        that stops earlier still has its pad tail in place, masked per row.
        """
        starts = _start_vector(lengths, self.device)
        width = _kv_width(past, starts)
        self.cache.reset(int(starts.max().item()))
        # Same reason as the restore path: every buffer here was created by the
        # inference-mode prefill, so the copies have to run under that mode.
        with torch.inference_mode():
            for idx, kind in enumerate(self.cache.layer_types):
                layer = past.layers[idx]
                if kind == _FULL_ATTN:
                    self.cache.k[idx][:, :, :width].copy_(
                        self.cache.to_cache_heads(layer.keys))
                    self.cache.v[idx][:, :, :width].copy_(
                        self.cache.to_cache_heads(layer.values))
                    continue
                static_layer = self.cache.layers[idx]
                static_layer.conv_states[0].copy_(layer.conv_states[0])
                static_layer.recurrent_states[0].copy_(
                    layer.recurrent_states[0])
                static_layer.has_previous_state[0] = True
            for idx, module in self._gdn_state_modules():
                # The fast path keeps its own op-layout view of the state, and
                # re-seeding it would allocate a buffer the graph does not know.
                live = getattr(module, "lb_state", None)
                if live is not None:
                    live.copy_(_gdn_op_layout_state(
                        past.layers[idx].recurrent_states[0]))

    def _gdn_state_modules(self):
        """``(layer index, module)`` for every layer that carries GDN state.

        The fast path keeps ``lb_state`` on the GDN attention module, so this
        yields ``linear_attn``, not the decoder layer around it: a state
        reached through the decoder layer would be a second buffer that the
        captured step never reads, and rewinding it would leave the buffer the
        step does read at the value the scratch passes left behind.
        """
        pairs = []
        for idx, (layer, kind) in enumerate(
                zip(self.text_model.layers, self.cache.layer_types)):
            if kind != _FULL_ATTN:
                pairs.append((idx, layer.linear_attn))
        return pairs

    def _snapshot_states(self):
        """Copy the GDN state before the scratch passes advance it.

        Warmup and capture run the step ``warmup_runs`` + 1 times at the
        scratch position, and every run updates the conv window and the SSM
        state, so the state prefill produced has to be put back afterwards.
        Both copies come from the cache rather than from ``module.lb_state``
        because the fast path has not created that buffer yet on the first
        capture; ``_restore_states`` rewinds it afterwards if it exists.
        """
        snapshot = []
        for idx, module in self._gdn_state_modules():
            state = self.cache.layers[idx]
            snapshot.append((module, state.conv_states[0].clone(),
                             state.recurrent_states[0].clone()))
        return snapshot

    def _restore_states(self, snapshot):
        for module, conv, state in snapshot:
            self.cache.layers[module.layer_idx].conv_states[0].copy_(conv)
            # In place: the captured step reads this buffer's address, so it
            # must be rewound, not rebound.
            live = getattr(module, "lb_state", None)
            if live is not None:
                live.copy_(_gdn_op_layout_state(state))
