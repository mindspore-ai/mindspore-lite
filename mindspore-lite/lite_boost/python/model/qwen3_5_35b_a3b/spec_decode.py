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
"""MTP speculative decode for the 300IDUO Qwen3.5-35B-A3B LiteBoost path.

One round drafts ``num_spec`` tokens with the MTP head, runs the text model
once over ``pending + drafts`` rows, and keeps the accepted prefix.  The text
model pass is exact greedy arithmetic, so the emitted ids are the ids a plain
decode of the same prompt would produce; only the number of rows per round
changes.

Three things make this work on a hybrid GDN model, where a naive rewind is not
available:

* the recurrent GDN op takes one state slot per *row*, so a verify block needs
  no snapshot: every row writes its post-state into its own ring slot, and the
  next pass starts from the accepted row's slot (``_gdn_verify_step`` in
  ``model.py``).  Each sequence advances its own cursor, which is why batches
  may accept different draft prefixes.
* the full-attention verify runs the eager-matmul ``_attn_spec``: 300IDUO's IFA
  refuses ``q_len > 1`` at head_dim 256 and PFA refuses a mask unless
  ``Qs == Kvs``, so no NPU attention kernel serves a masked multi-row query.
* the KV rows of a block start at each sequence's own position, so both caches
  write at a per-sequence start and mask the padded tail per sequence.

The MTP side follows vLLM's Eagle schedule.  An MTP entry for token ``u`` is
``(embedding of u, main-model hidden of u - 1)`` stored at row ``u - 1`` with
RoPE position ``u - 1``, and it predicts the token at position ``u + 1``.  Each
round's first pass feeds the *accepted block's* successors with the main
model's verify hidden, which is what keeps the draft KV complete even when a
whole block is accepted; the remaining drafts chain from the MTP's own hidden.
"""
from __future__ import annotations

__all__ = ["SpecDecoder", "SpecCache", "SpecVerifyGraph",
           "SpecDraftGraph", "MtpKVCache"]

import importlib
import logging

import torch

from .model import _get_text_model
from .prefix_cache import PrefixMatch, text_forward

logger = logging.getLogger(__name__)

_SEED_CHUNK = 128


def _row_index(starts, q_len, num_kv_heads, max_len):
    """Flat ``(sequence, head, row)`` index of one block of KV rows."""
    device = starts.device
    batch = starts.shape[0]
    pos = starts.view(batch, 1) + torch.arange(
        q_len, dtype=starts.dtype, device=device).view(1, q_len)
    heads = torch.arange(num_kv_heads, dtype=starts.dtype,
                         device=device).view(1, num_kv_heads, 1) * max_len
    base = torch.arange(batch, dtype=starts.dtype,
                        device=device).view(batch, 1, 1) * (
                            num_kv_heads * max_len)
    return (base + heads + pos.unsqueeze(1)).reshape(-1)


class _SpecKV:
    """Dense KV rows with per-sequence write starts.

    Stores one KV head per checkpoint head (no GQA expansion): ``_attn_spec``
    broadcasts a single KV head across the query heads for free, and expanding
    would cost 8x the cache memory for a bandwidth-bound verify.

    ``write_start`` is set once per forward, not advanced by ``update``, because
    every layer of the forward writes the same rows.  The returned buffers are
    the whole allocation unless ``kv_end`` narrows them, so no device sync per
    layer is needed to learn where the data ends; the mask ignores stale rows.
    """

    def __init__(self, layer_indices, num_kv_heads, head_dim, batch, max_len,
                 device, dtype):
        self.layer_indices = list(layer_indices)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.max_len = int(max_len)
        self.batch = int(batch)
        self.device = device
        shape = (self.batch, self.num_kv_heads, self.max_len, self.head_dim)
        self.k = {idx: torch.zeros(shape, dtype=dtype, device=device)
                  for idx in self.layer_indices}
        self.v = {idx: torch.zeros(shape, dtype=dtype, device=device)
                  for idx in self.layer_indices}
        self.starts = torch.zeros(self.batch, dtype=torch.long, device=device)
        self.write_start = self.starts
        self.attn_starts = None
        self.kv_end = None

    def set_write_start(self, starts, end=None):
        """Point this forward at each sequence's rows and expose the mask."""
        self.write_start = starts
        self.attn_starts = starts
        self.kv_end = end

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        """Write ``key_states`` at this forward's rows and return the cache."""
        del cache_kwargs  # HF passes position metadata the spec cache ignores
        q_len = key_states.shape[2]
        index = _row_index(self.write_start, q_len, self.num_kv_heads,
                           self.max_len)
        self.k[layer_idx].view(-1, self.head_dim).index_copy_(
            0, index, key_states.reshape(-1, self.head_dim))
        self.v[layer_idx].view(-1, self.head_dim).index_copy_(
            0, index, value_states.reshape(-1, self.head_dim))
        if self.kv_end is None:
            return self.k[layer_idx], self.v[layer_idx]
        return (self.k[layer_idx][:, :, :self.kv_end],
                self.v[layer_idx][:, :, :self.kv_end])


class MtpKVCache(_SpecKV):
    """The MTP layer's KV: one layer, rows indexed by absolute position.

    The MTP entry for token ``u`` lives at row ``u - 1``, so the row index *is*
    the RoPE position and needs no separate slot mapping.
    """

    def __init__(self, config, batch, max_len, device, dtype=torch.float16):
        super().__init__([0], config.num_key_value_heads, config.head_dim,
                         batch, max_len, device, dtype)
        self.spec_mode = True


class _GdnSpecLayer:
    """The linear-attention state a verify block reads and rewrites."""

    def __init__(self, conv_state, pool, batch):
        self.conv_states = {0: conv_state}
        self.recurrent_states = {0: pool}
        self.has_previous_state = {0: True}
        self.record_past = False
        # Ring cursor of every sequence: row ``i`` of a block reads and
        # rewrites slot ``(cursor + i) % slots`` of its own sequence.  A device
        # tensor, not a list: the verify forward turns it into the op's slot
        # index on the device, which is what lets the forward be captured.
        self.cursor = torch.zeros(batch, dtype=torch.long,
                                  device=conv_state.device)
        self.window = None
        # Conv taps for the rewind in ``commit``: the state is kernel-wide, so
        # the next window starts at the accepted row.  Built once here so the
        # per-round commit stays a fixed number of launches per layer.
        self.taps = torch.arange(conv_state.shape[-1],
                                 device=conv_state.device).view(1, 1, -1)

    def reload(self, past_layer):
        """Take a new request's prefill state, dropping the previous one."""
        self.conv_states[0].copy_(past_layer.conv_states[0])
        pool = self.recurrent_states[0]
        slots = pool.shape[0] // self.cursor.numel()
        pooled = pool.view(self.cursor.numel(), slots, *pool.shape[1:])
        pooled[:, 0].copy_(past_layer.recurrent_states[0].transpose(-1, -2))
        self.cursor.zero_()


class SpecCache(_SpecKV):
    """Dense KV plus slot-pooled GDN state for the multi-row verify.

    Lives for the whole decode: unlike ``StaticKVCache`` it is not captured, so
    sequences may advance by different numbers of accepted rows per round.
    ``spec_mode`` sends the GDN layers to the multi-row recurrent op and the
    full-attention layers to ``_attn_spec``.
    """

    def __init__(self, config, past, starts, max_len, slots, device,
                 dtype=torch.float16):
        self.layer_types = list(config.layer_types)
        self.seq_len = int(starts.max().item())
        self.slots = int(slots)
        self.dtype = dtype
        full = [idx for idx, kind in enumerate(self.layer_types)
                if kind == "full_attention"]
        super().__init__(full, config.num_key_value_heads, config.head_dim,
                         self._batch(past), max_len, device, dtype)
        self.spec_mode = True
        self.layers = [None] * len(self.layer_types)
        kv_len = self._kv_len(past)
        for idx, kind in enumerate(self.layer_types):
            if kind == "full_attention":
                self.k[idx][:, :, :kv_len].copy_(past.layers[idx].keys)
                self.v[idx][:, :, :kv_len].copy_(past.layers[idx].values)
            else:
                self.layers[idx] = self._make_gdn_layer(past.layers[idx])

    @staticmethod
    def _batch(past):
        for layer in past.layers:
            keys = getattr(layer, "keys", None)
            if keys is not None:
                return int(keys.shape[0])
        raise TypeError("prefill cache exposes no attention keys")

    @staticmethod
    def _kv_len(past):
        """Width of the prompt rectangle the full-attention cache holds."""
        for layer in past.layers:
            keys = getattr(layer, "keys", None)
            if keys is not None:
                return int(keys.shape[2])
        raise TypeError("prefill cache exposes no attention keys")

    def _make_gdn_layer(self, past_layer):
        """Adopt the prefill conv state and park the recurrent state in slot 0."""
        conv = past_layer.conv_states[0].clone()
        state = past_layer.recurrent_states[0]
        batch, v_heads, key_dim, value_dim = state.shape
        pool = torch.zeros(batch * self.slots, v_heads, value_dim, key_dim,
                           dtype=state.dtype, device=state.device)
        for b in range(batch):
            pool[b * self.slots].copy_(state[b].transpose(-1, -2))
        return _GdnSpecLayer(conv, pool, batch)

    def reset(self, starts):
        """Point the next block at each sequence's pending position."""
        self.set_write_start(starts)
        self.starts = starts.clone()

    def reload(self, past, starts):
        """Adopt a new request's prefill state into the existing buffers.

        Only the cursor slot of the GDN pool is live state, so the previous
        request's other slots cannot leak into the new one; the KV rows past
        the new prompt stay stale until the first block overwrites them, and
        the per-sequence mask hides them until then.  Overwriting in place is
        what lets a captured graph keep pointing at these buffers.

        ``starts`` is each row's real prompt length, so the copy takes the whole
        padded rectangle: on a mixed-length batch the rows differ, and the
        per-row masks in the first block hide every column past a row's start.
        """
        if self._batch(past) != self.batch:
            raise ValueError("prefill batch does not match the cache batch")
        kv_len = self._kv_len(past)
        for idx, kind in enumerate(self.layer_types):
            if kind == "full_attention":
                self.k[idx][:, :, :kv_len].copy_(past.layers[idx].keys)
                self.v[idx][:, :, :kv_len].copy_(past.layers[idx].values)
            else:
                self.layers[idx].reload(past.layers[idx])
        self.seq_len = int(starts.max().item())
        self.reset(starts)

    def get_seq_length(self, layer_idx=0):
        """Return the longest row's KV length in the shared speculative cache."""
        del layer_idx  # HF accepts a per-layer query; this cache is shared
        return int(self.starts.max().item())

    def get_max_cache_shape(self):
        """Return the capacity, in KV rows, of the speculative cache buffers."""
        return self.max_len

    def commit(self, accepted):
        """Keep the accepted prefix of the verify block.

        ``accepted`` is the number of rows kept per sequence (the pending token
        plus the matched drafts).  The attention rows past it are overwritten by
        the next block, while the GDN state has to move to the accepted row's
        slot and the conv window has to drop the rejected tail.

        Both rewinds are one device op per layer over the whole batch: a
        per-sequence Python loop reads ``accepted`` back to the host, and that
        sync sits on the critical path of every round.
        """
        keep = accepted.view(-1, 1, 1)
        for layer in self.layers:
            if layer is None:
                continue
            window = layer.window
            # The conv state carries the kernel-sized window itself, so the
            # next window is exactly the taps starting at the accepted row
            # inside ``window`` (conv state, then this block's rows).
            index = (keep + layer.taps).expand(-1, window.shape[1], -1)
            layer.conv_states[0].copy_(torch.gather(window, 2, index))
            layer.cursor.copy_((layer.cursor + accepted - 1) % self.slots)
        self.starts = self.write_start + accepted
        self.attn_starts = None
        self.write_start = self.starts


class SpecVerifyGraph:
    """The verify forward of one spec round, captured as an ACL graph.

    A round's verify -- embed, 40 layers, norm, lm_head, argmax over the fixed
    ``1 + num_spec`` row block -- launches the same kernels every round, so it
    can be captured exactly as the plain decode step was.  The three data
    buffers the step varies (token ids, positions, per-sequence write starts)
    are the only host writes; the KV scatter and the per-sequence attention
    mask are derived from them inside the graph.

    Accept, commit and the MTP draft stay eager: their shapes follow the
    accepted prefix, which is device data.
    """

    def __init__(self, text_model, lm_head, num_spec, cache, device,
                 warmup_runs=2):
        # Deliberately no reference to the decoder: the decoder owns the graph,
        # and a reference back would make the pair a cycle that survives its
        # ``del`` until a gc pass.  Each leaked graph holds ACL capture events,
        # and a benchmark that builds one decoder per run exhausts them.
        self.text_model = text_model
        self.lm_head = lm_head
        self.cache = cache
        self.device = device
        self.batch = cache.batch
        self.rows = num_spec + 1
        self.input_ids = torch.zeros(self.batch, self.rows, dtype=torch.long,
                                     device=device)
        self.position_ids = torch.zeros(self.batch, self.rows,
                                        dtype=torch.long, device=device)
        self.starts = torch.zeros(self.batch, dtype=torch.long, device=device)
        self.warmup_runs = max(1, int(warmup_runs))
        # Registers ``torch.npu``; nothing from the module is referenced here.
        importlib.import_module("torch_npu")
        self.graph = torch.npu.NPUGraph()
        self.hidden = None
        self.pred = None
        self._captured = False

    def _run(self):
        """One verify forward from the three buffers."""
        self.cache.set_write_start(self.starts)
        self.hidden = text_forward(self.text_model, self.input_ids,
                                    self.position_ids, self.cache)
        self.pred = self.lm_head(self.hidden).argmax(dim=-1)

    def capture(self):
        """Capture the block at a scratch position past the usable range.

        The scratch passes advance the GDN state and write KV below the
        buffer end, so the state is snapshotted first and put back afterwards;
        the scratch rows are above anything the decode reaches and the mask
        never reads them.
        """
        if self._captured:
            return self
        import torch_npu
        scratch = self.cache.max_len - self.rows
        snapshot = self._snapshot()
        self.cache.graph_mode = True
        try:
            self.input_ids.zero_()
            self.starts.fill_(scratch)
            arange = torch.arange(self.rows, device=self.device)
            self.position_ids.copy_(scratch + arange)
            with torch.inference_mode():
                for _ in range(self.warmup_runs):
                    self._run()
                torch_npu.npu.synchronize()
                with torch.npu.graph(self.graph):
                    self._run()
            torch_npu.npu.synchronize()
        finally:
            with torch.inference_mode():
                self._restore(snapshot)
        self._captured = True
        return self

    def run(self, tokens, positions, starts):
        """Replay one verify; returns its hidden block and greedy ids."""
        if not self._captured:
            _ = self.capture()
        self.input_ids.copy_(tokens)
        self.position_ids.copy_(positions)
        self.starts.copy_(starts)
        self.graph.replay()
        return self.hidden, self.pred

    def reset(self):
        """Release the captured graph, and with it its ACL resources."""
        self.graph.reset()
        self._captured = False

    def _snapshot(self):
        """Copy the state the scratch passes advance: one slot per sequence.

        A block has exactly one row per slot, so the scratch passes touch
        every slot, but only the cursor slot is live afterwards and the first
        real block rewrites all of them.  Saving slot 0 per sequence is
        therefore the whole state to put back, and it stays small enough at
        batch 4 not to matter next to the weights.
        """
        return [(layer, layer.conv_states[0].clone(),
                 self._live_state(layer).clone(), layer.cursor.clone())
                for layer in self.cache.layers if layer is not None]

    def _live_state(self, layer):
        """The cursor slot of every sequence: the state the next round reads."""
        pool = layer.recurrent_states[0]
        pooled = pool.view(self.batch, self.cache.slots, *pool.shape[1:])
        rows = torch.arange(self.batch, device=pool.device)
        return pooled[rows, layer.cursor]

    def _restore(self, snapshot):
        for layer, conv, live, cursor in snapshot:
            layer.conv_states[0].copy_(conv)
            pool = layer.recurrent_states[0]
            pooled = pool.view(self.batch, self.cache.slots, *pool.shape[1:])
            rows = torch.arange(self.batch, device=pool.device)
            pooled.index_put_((rows, cursor), live)
            layer.cursor.copy_(cursor)


class SpecDraftGraph:
    """The MTP draft round, captured as an ACL graph.

    One first pass over the accepted block plus ``num_spec - 1`` chained
    single-row steps -- the same shapes every round, so the graph can be
    captured like the verify.  The first pass always runs the full
    ``1 + num_spec`` rows; rows past a sequence's accepted prefix are masked
    out of every read that matters and their KV rows are rewritten by the
    next round before anything can read them.

    Only the MTP KV moves here; the text model's GDN state is untouched, so
    capture needs no snapshot.
    """

    def __init__(self, mtp, cache, num_spec, device, batch, hidden_size,
                 dtype, warmup_runs=2):
        self.mtp = mtp
        self.cache = cache
        self.device = device
        self.batch = int(batch)
        self.num_spec = int(num_spec)
        self.rows = self.num_spec + 1
        self.tokens = torch.zeros(self.batch, self.rows, dtype=torch.long,
                                  device=device)
        self.hidden = torch.zeros(self.batch, self.rows, hidden_size,
                                  dtype=dtype, device=device)
        self.positions = torch.zeros(self.batch, self.rows, dtype=torch.long,
                                     device=device)
        self.starts = torch.zeros(self.batch, dtype=torch.long, device=device)
        self.valid = torch.zeros(self.batch, dtype=torch.long, device=device)
        self.drafts = torch.zeros(self.batch, self.num_spec, dtype=torch.long,
                                  device=device)
        self.warmup_runs = max(1, int(warmup_runs))
        # Registers ``torch.npu``; nothing from the module is referenced here.
        importlib.import_module("torch_npu")
        self.graph = torch.npu.NPUGraph()
        self._captured = False

    def _run(self):
        """First pass plus the chained drafts, all from the buffers."""
        mtp, cache = self.mtp, self.cache
        cache.set_write_start(self.starts)
        last = mtp(self.tokens, self.hidden, self.positions, cache)
        rows = torch.arange(self.batch, device=self.device)
        index = (self.valid - 1).clamp(min=0)
        current = last[rows, index].unsqueeze(1)
        draft = mtp.draft_tokens(current)
        self.drafts[:, 0].copy_(draft)
        row = self.starts + self.valid
        for slot in range(1, self.num_spec):
            cache.set_write_start(row)
            current = mtp(draft.view(-1, 1), current, row.view(-1, 1), cache)
            draft = mtp.draft_tokens(current)
            self.drafts[:, slot].copy_(draft)
            row = row + 1

    def capture(self):
        """Capture at a scratch block, one accept short of the buffer end."""
        if self._captured:
            return self
        import torch_npu
        # A full accept chains through ``rows + num_spec - 2`` MTP rows.
        scratch = self.cache.max_len - 2 * self.num_spec
        self.tokens.zero_()
        self.hidden.zero_()
        self.starts.fill_(scratch)
        self.valid.fill_(self.rows)
        arange = torch.arange(self.rows, device=self.device)
        self.positions.copy_(scratch + arange)
        with torch.inference_mode():
            for _ in range(self.warmup_runs):
                self._run()
            torch_npu.npu.synchronize()
            with torch.npu.graph(self.graph):
                self._run()
        torch_npu.npu.synchronize()
        self._captured = True
        return self

    def run(self, hidden, block_tokens, positions, starts, valid):
        """Replay one draft round; returns one id buffer per draft slot."""
        if not self._captured:
            _ = self.capture()
        self.tokens.zero_()
        self.tokens[:, :block_tokens.shape[1]].copy_(block_tokens)
        self.hidden.copy_(hidden)
        self.positions.copy_(positions)
        self.starts.copy_(starts)
        self.valid.copy_(valid)
        self.graph.replay()
        return [self.drafts[:, slot] for slot in range(self.num_spec)]

    def reset(self):
        """Release the captured graph, and with it its ACL resources."""
        self.graph.reset()
        self._captured = False


class SpecDecoder:
    """Greedy MTP speculative decode over ``batch`` lockstep sequences.

    A captured graph is bound to its caches' buffers, so one request per batch
    size would recapture on every arrival.  ``batch_buckets`` turns each batch
    size in the list into a reusable slot: a request is padded up to the
    smallest bucket that fits it, and the slot's caches, after being reloaded
    in place, keep the same graph.  ``num_sequences`` is the real row count,
    ``batch`` the padded one.
    """

    def __init__(self, model, mtp, max_len, num_spec, device,
                 verify_graph=False, draft_graph=False, batch_buckets=None,
                 prefix_cache=None):
        self.model = model
        self.mtp = mtp
        self.prefix_cache = prefix_cache
        self.text_model = _get_text_model(model)
        self.device = device
        self.max_len = int(max_len)
        self.num_spec = int(num_spec)
        if self.num_spec < 1:
            raise ValueError("num_spec must be >= 1")
        self.spec_cache = None
        self.mtp_cache = None
        self._buckets = (sorted({int(bucket) for bucket in batch_buckets})
                         if batch_buckets else ())
        self._pool = {}
        self.batch = 0
        self.num_sequences = 0
        self.pending = None
        self.pos = None
        self._drafts = []
        self._want_graph = bool(verify_graph)
        self._want_draft = bool(draft_graph)
        self.verify_graph = None
        self.draft_graph = None
        self.stats = {"rounds": 0, "drafted": 0, "accepted": 0}

    def prefill(self, token_ids, lengths=None):
        """Run the text model over the prompt and prime the MTP draft rounds.

        ``token_ids`` is a rectangle: row ``b``'s request is the first
        ``lengths[b]`` tokens, and the columns past it are ignored.  Without
        ``lengths`` every row is a full prompt, which is what a caller that
        has no ragged requests should pass.  Padding never leaks into a row
        that declares its length: the causal mask keeps every real token from
        seeing its own tail, the GDN chunk op stops each row's recurrence at
        ``lengths[b]``, and the conv window and first pending token are moved
        to each row's real last token.  The rows are padded up to the batch
        bucket, with the extra rows duplicating row 0.

        With a ``prefix_cache`` hit only the suffix reaches the text model:
        the forked cache already holds the prefix's KV rows and GDN state.  A
        row shorter than the matched prefix cannot use it (its request does
        not contain the whole head), so the match is limited to prefixes
        shorter than every row.

        Returns the first pending token per sequence, including the padded
        rows; every later token comes from ``decode``.
        """
        from transformers.cache_utils import DynamicCache

        real_batch = int(token_ids.shape[0])
        prompt_len = int(token_ids.shape[1])
        lengths = self._real_lengths(lengths, real_batch, prompt_len)
        self.batch = self._bucket_for(real_batch)
        self.num_sequences = real_batch
        if self.batch > real_batch:
            # The bucket's extra rows repeat row 0; every per-row tensor below
            # therefore has to be extended the same way.
            pad = self.batch - real_batch
            token_ids = torch.cat(
                [token_ids, token_ids[:1].repeat(pad, 1)], dim=0)
            lengths = torch.cat([lengths, lengths[:1].repeat(pad)])
        match = self._resolve_prefix(token_ids, lengths)
        past = match.cache
        if past is None:
            past = DynamicCache(config=self.text_model.config)
        suffix = lengths - match.prefix_len
        hidden = self._forward_text(match.input_ids, match.position_ids, past,
                                    suffix)
        # The pending token is each row's own last real token, not the last
        # column: on a right-padded batch the last column is a pad for every
        # row but the longest.
        rows = torch.arange(self.batch, device=self.device)
        pending = self.mtp.lm_head(hidden[rows, suffix - 1]).argmax(dim=-1)

        (self.spec_cache, self.mtp_cache, self.verify_graph,
         self.draft_graph) = self._acquire(past, lengths, hidden.dtype)
        self.pending = pending
        self.pos = lengths.clone()

        self._prime_drafts(token_ids, hidden, pending, match, suffix)
        return pending

    def _real_lengths(self, lengths, batch, prompt_len):
        """Validate the per-row token counts, defaulting to full prompts."""
        if lengths is None:
            return torch.full((batch,), prompt_len, dtype=torch.long,
                              device=self.device)
        lengths = torch.as_tensor(lengths, dtype=torch.long).reshape(-1)
        if lengths.numel() != batch:
            raise ValueError(
                f"got {lengths.numel()} prompt lengths for {batch} rows")
        lengths = lengths.to(self.device)
        shortest = int(lengths.min().item())
        longest = int(lengths.max().item())
        if shortest < 1 or longest > prompt_len:
            raise ValueError(
                f"prompt lengths must lie in [1, {prompt_len}], got "
                f"[{shortest}, {longest}]")
        return lengths

    def _resolve_prefix(self, token_ids, lengths):
        """The cached prefix to fork, or ``prefix_len == 0`` for a full pass."""
        if self.prefix_cache is not None:
            shortest = int(lengths.min().item())
            return self.prefix_cache.resolve(token_ids, min_len=shortest)
        prompt_len = int(token_ids.shape[1])
        positions = torch.arange(prompt_len, device=self.device).view(1, -1)
        positions = positions.expand(int(token_ids.shape[0]), -1)
        return PrefixMatch(None, 0, None, token_ids, positions, None)

    def _prime_drafts(self, token_ids, hidden, pending, match, suffix):
        """Write the prompt's MTP rows and draft the first round.

        The prompt is one accepted block.  Without a forked prefix the first
        pass walks MTP rows ``0 .. prompt_len - 1`` in one go.  With one, the
        rows inside the prefix are rebuilt from the entry's stored hidden
        states, because the MTP cache is per request, and the suffix pass
        starts at row ``prefix_len - 1``: the last prefix hidden pairs with
        the suffix's first token.

        Each row's first pending token has to sit right after its own real
        last token, not at the rectangle's last column.  The MTP entry for
        that row pairs the pending token with the last real token's hidden, so
        the tail columns of a short row are overwritten and the pass declares
        the row's real length.
        """
        start = 0 if match.prefix_len == 0 else match.prefix_len - 1
        if match.prefix_len >= 2:
            self._prime_mtp_prefix(match)
        if match.prefix_len == 0:
            tokens = torch.cat([token_ids[:, 1:], pending.view(-1, 1)], dim=1)
            valid = suffix
        else:
            tokens = torch.cat([match.input_ids, pending.view(-1, 1)], dim=1)
            hidden = torch.cat([match.hidden[:, -1:], hidden], dim=1)
            valid = suffix + 1
        width = tokens.shape[1]
        positions = torch.arange(start, start + width, device=self.device)
        positions = positions.view(1, -1).expand(self.batch, width)
        starts = torch.full((self.batch,), start, dtype=torch.long,
                            device=self.device)
        rows = torch.arange(self.batch, device=self.device)
        tokens[rows, valid - 1] = pending
        self._drafts = self._draft_round(tokens, hidden, positions, starts,
                                         valid)

    def _prime_mtp_prefix(self, match):
        """Rebuild the fork's MTP rows ``0 .. prefix_len - 2``."""
        valid = match.prefix_len - 1
        positions = torch.arange(valid, device=self.device).view(1, -1)
        positions = positions.expand(self.batch, -1)
        starts = torch.zeros(self.batch, dtype=torch.long, device=self.device)
        rows = torch.full((self.batch,), valid, dtype=torch.long,
                          device=self.device)
        with torch.no_grad():
            self._mtp_first_pass(match.prefix_ids[:, 1:],
                                 match.hidden[:, :-1], positions, starts, rows)

    def _bucket_for(self, batch):
        """The smallest configured bucket that fits ``batch``."""
        if not self._buckets:
            return batch
        for bucket in self._buckets:
            if bucket >= batch:
                return bucket
        raise ValueError(f"batch {batch} exceeds the largest bucket "
                         f"{self._buckets[-1]}")

    def _acquire(self, past, starts, dtype):
        """The bucket's caches and graphs, captured on first use."""
        slot = self._pool.get(self.batch) if self._buckets else None
        if slot is not None:
            slot[0].reload(past, starts)
            return slot
        cache = SpecCache(self.text_model.config, past, starts,
                          self.max_len, self.num_spec + 1, self.device,
                          dtype=dtype)
        cache.reset(starts)
        mtp_cache = MtpKVCache(self.text_model.config, self.batch,
                               self.max_len, self.device, dtype=dtype)
        verify = None
        if self._want_graph:
            verify = SpecVerifyGraph(
                self.text_model, self.mtp.lm_head, self.num_spec, cache,
                self.device).capture()
        draft = None
        if self._want_draft:
            draft = SpecDraftGraph(
                self.mtp, mtp_cache, self.num_spec, self.device, self.batch,
                self.text_model.config.hidden_size, dtype).capture()
        slot = (cache, mtp_cache, verify, draft)
        if self._buckets:
            self._pool[self.batch] = slot
        return slot

    def decode(self, num_tokens):
        """Run rounds until every sequence has emitted ``num_tokens`` tokens.

        Returns the per-sequence emitted ids, not counting the pending token
        ``prefill`` returned.
        """
        emitted = [[] for _ in range(self.batch)]
        rounds = 0
        while min(len(ids) for ids in emitted) < num_tokens:
            # A round drafts past its block, so the MTP rows reach
            # pos + 2 * num_spec - 1 even though the verify stops at pos + num_spec.
            if int(self.pos.max().item()) + 2 * self.num_spec + 1 > self.max_len:
                raise RuntimeError("spec decode ran past the cache max_len")
            tokens, _ = self.step()
            for b in range(self.batch):
                # The first block repeats the pending token prefill already
                # returned; every later block starts with a fresh one.
                row = tokens[b][1:] if rounds == 0 else tokens[b]
                room = num_tokens - len(emitted[b])
                if room > 0:
                    # A sequence whose rounds accept more than the others can
                    # already be past the target; it emits nothing this round.
                    emitted[b].extend(row[:room])
            rounds += 1
        self.stats["rounds"] = rounds
        return [ids[:num_tokens] for ids in emitted]

    def step(self):
        """One draft + verify round; returns per-sequence accepted tokens."""
        tokens = torch.cat(
            [self.pending.view(-1, 1)] + [d.view(-1, 1) for d in self._drafts],
            dim=1)
        q_len = tokens.shape[1]
        block_start = self.pos
        positions = block_start.view(-1, 1) + torch.arange(
            q_len, dtype=torch.long, device=self.device).view(1, -1)

        if self.verify_graph is not None:
            hidden, pred = self.verify_graph.run(tokens, positions, block_start)
        else:
            self.spec_cache.set_write_start(block_start)
            hidden = self._forward_text(tokens, positions, self.spec_cache)
            pred = self.mtp.lm_head(hidden).argmax(dim=-1)

        accepted, matched = self._accept(pred)
        emitted = [tokens[b, :int(accepted[b])].tolist()
                   for b in range(self.batch)]
        self.spec_cache.commit(accepted)

        # Prime the next round from the accepted block: every accepted token's
        # successor paired with the verify hidden of its own row.
        block_tokens = self._block_tokens(pred, accepted)
        if self.draft_graph is not None:
            self._drafts = self.draft_graph.run(
                hidden, block_tokens, positions, block_start, accepted)
        else:
            self._drafts = self._draft_round(block_tokens, hidden, positions,
                                             block_start, accepted)
        self.pending = pred.gather(1, (accepted - 1).view(-1, 1)).view(-1)
        self.pos = self.spec_cache.starts.clone()

        # Padded rows only exist to fill the captured block; counting them
        # would inflate the accept rate's denominator.
        self.stats["drafted"] += self.num_sequences * len(self._drafts)
        self.stats["accepted"] += int(
            matched[:self.num_sequences].sum().item())
        return emitted, accepted

    def close(self):
        """Release every captured graph; a later use would capture again.

        The graph's ACL capture events are a finite device resource, so a
        process that builds one decoder per request has to give them back.
        """
        graphs = []
        for slot in self._pool.values():
            for graph in slot[2:]:
                if graph is not None:
                    graphs.append(graph)
        for graph in (self.verify_graph, self.draft_graph):
            if graph is not None:
                graphs.append(graph)
        for graph in {id(graph): graph for graph in graphs}.values():
            graph.reset()
        self._pool.clear()
        self.verify_graph = None
        self.draft_graph = None

    def _accept(self, pred):
        """Leading draft prefix each sequence's target rows agree with."""
        drafts = torch.stack(self._drafts, dim=1)
        matched = drafts == pred[:, :self.num_spec]
        run = torch.cumprod(matched.to(torch.long), dim=1)
        counts = run.sum(dim=1)
        return counts + 1, counts

    def _block_tokens(self, pred, accepted):
        """The successor of every accepted token, zero-padded to the max keep.

        The successor of the last accepted token is the verify's own prediction
        on that row, i.e. the next pending token.
        """
        rows = int(accepted.max().item())
        out = torch.zeros(self.batch, rows, dtype=torch.long,
                          device=self.device)
        for b in range(self.batch):
            keep = int(accepted[b].item())
            successors = [self._drafts[i][b] for i in range(keep - 1)]
            successors.append(pred[b, keep - 1])
            out[b, :keep] = torch.stack(successors)
        return out

    def _draft_round(self, tokens, hidden, positions, starts, valid):
        """First pass over the accepted block, then the chained drafts."""
        last = self._mtp_first_pass(tokens, hidden, positions, starts, valid)
        drafts = [self.mtp.draft_tokens(last)]
        current = last.unsqueeze(1)
        row = starts + valid
        for _ in range(self.num_spec - 1):
            self.mtp_cache.set_write_start(row)
            out = self.mtp(drafts[-1].view(-1, 1), current, row.view(-1, 1),
                           self.mtp_cache)
            drafts.append(self.mtp.draft_tokens(out))
            current = out
            row = row + 1
        self.mtp_cache.starts = row
        return drafts

    def _mtp_first_pass(self, tokens, hidden, positions, starts, valid):
        """Chunked MTP pass; returns each sequence's last accepted-row hidden."""
        rows = torch.arange(self.batch, device=self.device)
        # ``starts`` is an absolute position during decode, so the chunk end
        # has to be offset by it; the longest start keeps every sequence's rows
        # reachable and the per-sequence mask trims whatever is ahead of it.
        base = int(starts.max().item())
        last = None
        for lo in range(0, tokens.shape[1], _SEED_CHUNK):
            hi = min(tokens.shape[1], lo + _SEED_CHUNK)
            # Rows past this chunk cannot be seen yet, so the attention may
            # stop at the chunk end instead of walking the whole allocation.
            self.mtp_cache.set_write_start(starts + lo, end=base + hi)
            out = self.mtp(tokens[:, lo:hi], hidden[:, lo:hi],
                           positions[:, lo:hi], self.mtp_cache)
            # A short row's last real token can sit in an earlier chunk, so
            # each chunk contributes the hidden of the rows that end inside it
            # and rows that already ended keep what they carried forward.
            index = (valid - 1 - lo).clamp(0, out.shape[1] - 1)
            row_hidden = out[rows, index]
            if last is None:
                last = row_hidden
            else:
                here = ((valid > lo) & (valid <= hi)).view(-1, 1)
                last = torch.where(here, row_hidden, last)
        return last

    def _forward_text(self, tokens, positions, cache, lengths=None):
        """The eager verify forward; the captured path runs the same stack."""
        return text_forward(self.text_model, tokens, positions, cache, lengths)
