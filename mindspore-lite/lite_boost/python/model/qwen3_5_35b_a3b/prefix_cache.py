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
"""Reuse the prefill of a repeated prompt prefix across requests.

A serving deployment usually starts every request with one of a few long
system prompts.  Prefilling such a prefix is pure repeated work: a prefix token
cannot see the suffix, so the KV rows and the GDN state right after the prefix
are the same for every request that shares it.  ``PrefixCache`` computes that
state once, forks it per request, and runs only the suffix through the text
model.

A fork is a private copy.  Full-attention layers get their own copy of the
prefix's KV rows; GDN layers get copies of the conv window and the recurrent
state, because the model updates those tensors in place and would otherwise
write the request's suffix into the snapshot.

Matching is exact and longest-first: a request reuses an entry only when the
tokens of its head are identical, and the entry must leave at least one suffix
token.  The first generated token comes from the hidden state of the last
prompt token, which only a suffix prefill produces.

Memory: one entry holds ``prefix_len`` rows of full-attention KV, the GDN
recurrent state and the prefix's hidden states.  On the TP-2 300IDUO deployment a
2048-token prefix costs about 36 MiB (10 KV layers at 1 KV head x 256 wide
fp16, 30 GDN layers at 8 heads x 128 x 128 fp16, 2048 x 2048 hidden fp16), so
four entries stay under 150 MiB.
"""
from __future__ import annotations

__all__ = ["PrefixCache", "PrefixEntry", "PrefixMatch", "text_forward"]

import collections
import logging
from typing import NamedTuple

import torch

logger = logging.getLogger(__name__)


def text_forward(text_model, tokens, positions, cache, lengths=None):
    """embed -> layers -> final norm, without a caller-supplied mask.

    ``Qwen3_5MoeTextModel.forward`` would build a causal mask and route the GDN
    layers away from the fast paths, so the stack is run here directly;
    ``attention_mask=None`` is what selects them.

    ``tokens`` may be a right-padded rectangle: ``lengths`` then carries each
    row's real token count, and the GDN layers stop that row's convolution
    window and recurrence at it instead of at the rectangle's end.  The
    full-attention layers need no mask for this -- causal attention already
    keeps a real token from seeing its own tail -- but the cache ends up
    holding that tail, so a caller continuing the rows has to track
    ``lengths``.
    """
    ragged = False
    if lengths is not None:
        lengths = torch.as_tensor(lengths, dtype=torch.long).reshape(-1)
        lengths = lengths.to(tokens.device)
        # A rectangle whose rows are all full needs no per-row handling, and
        # leaving the attribute unset keeps the single-row TND fast path and
        # its many layers free of a per-layer host sync.
        ragged = int(lengths.min().item()) < tokens.shape[1]
    if ragged:
        # By name: the GDN layers read the same attribute off the cache, and
        # a caller holding an HF cache should not have to know about it.
        setattr(cache, "lb_lengths", lengths)
    elif getattr(cache, "lb_lengths", None) is not None:
        # The same cache can serve a ragged pass and then a full one; a stale
        # per-row length would truncate the GDN layers of the second pass.
        setattr(cache, "lb_lengths", None)
    hidden = text_model.embed_tokens(tokens)
    position_embeddings = text_model.rotary_emb(hidden, position_ids=positions)
    for layer in text_model.layers:
        hidden = layer(
            hidden,
            position_embeddings=position_embeddings,
            attention_mask=None,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
        )
    return text_model.norm(hidden)


class PrefixMatch(NamedTuple):
    """A request split into a forked prefix and the suffix still to prefill."""

    cache: object
    prefix_len: int
    prefix_ids: torch.Tensor | None
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    hidden: torch.Tensor | None


class PrefixEntry:
    """The post-prefix state of one token sequence, keyed by its token ids.

    ``keys``/``values``/``conv``/``recurrent`` are indexed by layer; the
    full-attention layers appear in the KV dicts and the GDN layers in the
    state dicts.  ``hidden`` is the per-token final hidden of the prefix, kept
    because the MTP draft layer needs it to rebuild its own KV rows for the
    prefix when a request forks this entry.
    """

    def __init__(self, token_ids, layer_types):
        self.token_ids = token_ids
        self.layer_types = tuple(layer_types)
        self.keys = {}
        self.values = {}
        self.conv = {}
        self.recurrent = {}
        self.hidden = None

    @property
    def length(self):
        """The number of prefix tokens."""
        return int(self.token_ids.shape[1])

    @property
    def last_hidden(self):
        """The hidden state of the last prefix token: row ``length - 1``."""
        return self.hidden[:, -1:, :]

    def fork(self, config, batch=1):
        """A fresh ``DynamicCache`` holding this prefix, ready to be extended.

        ``batch`` replicates the single captured row, which is what a padded
        decode bucket needs.  The KV tensors are materialised rather than
        expanded: the model appends to them with ``cat`` but updates the GDN
        states in place, and an expanded view cannot be written in place.
        """
        from transformers.cache_utils import DynamicCache

        cache = DynamicCache(config=config)
        for idx, kind in enumerate(self.layer_types):
            layer = cache.layers[idx]
            if kind == "full_attention":
                keys = self.keys[idx].expand(batch, *self.keys[idx].shape[1:])
                values = self.values[idx].expand(
                    batch, *self.values[idx].shape[1:])
                layer.lazy_initialization(keys, values)
                layer.keys = keys.clone()
                layer.values = values.clone()
            else:
                self._fork_gdn_layer(layer, idx, batch)
        return cache

    def _fork_gdn_layer(self, layer, idx, batch):
        conv = self.conv[idx].expand(batch, *self.conv[idx].shape[1:])
        recurrent = self.recurrent[idx].expand(
            batch, *self.recurrent[idx].shape[1:])
        layer.lazy_initialization(conv_states=conv, recurrent_states=recurrent,
                                  conv_kernel_size=conv.shape[-1])
        layer.conv_states[0].copy_(conv)
        layer.recurrent_states[0].copy_(recurrent)
        layer.has_previous_state[0] = True


class PrefixCache:
    """A bounded, longest-match cache of prefilled prompt prefixes.

    ``capture`` runs one prefill and keeps the state; ``resolve`` splits a
    later request into the cached head and the suffix that still needs the
    text model.  Entries are evicted least-recently-used once ``max_entries``
    is exceeded; matched entries count as used.
    """

    def __init__(self, text_model, max_entries=4):
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.text_model = text_model
        self.config = text_model.config
        self.layer_types = list(self.config.layer_types)
        self.max_entries = int(max_entries)
        self._entries = collections.OrderedDict()

    def __len__(self):
        return len(self._entries)

    def clear(self):
        """Drop every entry and the device memory it holds."""
        self._entries.clear()

    def capture(self, token_ids):
        """Prefill one prefix row ``[1, prefix_len]`` and keep its state."""
        if token_ids.dim() != 2 or token_ids.shape[0] != 1:
            raise ValueError("capture takes one prefix row, shape [1, length]")
        length = int(token_ids.shape[1])
        if length < 1:
            raise ValueError("the prefix must hold at least one token")
        cache = self._new_cache()
        positions = torch.arange(length, device=token_ids.device).view(1, -1)
        with torch.no_grad():
            hidden = text_forward(self.text_model, token_ids, positions, cache)
            entry = self._extract(token_ids, cache, hidden)
        key = tuple(token_ids[0].tolist())
        self._entries.pop(key, None)
        self._entries[key] = entry
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
        logger.info("%s", f"[prefix-cache] captured {length} tokens "
                          f"({len(self._entries)}/{self.max_entries} entries)")
        return entry

    def match(self, token_ids, min_len=None):
        """The longest entry heading ``token_ids``, as ``(entry, length)``.

        Every row of a batched request must share the same head, but the rows
        may differ after it: that is the case a shared system prompt with
        different user texts produces.  ``min_len`` is the shortest row's real
        token count; a prefix that long or longer would leave that row without
        a suffix, and its request does not even contain the whole head, so
        such an entry cannot be forked.
        """
        total = int(token_ids.shape[1])
        if total < 2:
            return None, 0
        limit = total if min_len is None else min(total, int(min_len))
        best = None
        best_key = None
        for key, entry in self._entries.items():
            size = len(key)
            if size >= limit or (best is not None and size <= len(best_key)):
                continue
            if tuple(token_ids[0, :size].tolist()) != key:
                continue
            head = token_ids[:, :size]
            if bool((head == head[:1]).all().item()):
                best, best_key = entry, key
        if best is None:
            return None, 0
        self._entries.move_to_end(best_key)
        return best, len(best_key)

    def resolve(self, token_ids, min_len=None):
        """Split a request into a forked prefix cache and its suffix.

        Without a match the result carries ``prefix_len == 0``, the whole
        prompt as ``input_ids`` and ``cache = None``, so a caller can use one
        code path for hits and misses.
        """
        entry, prefix_len = self.match(token_ids, min_len)
        total = int(token_ids.shape[1])
        positions = torch.arange(prefix_len, total, dtype=torch.long,
                                 device=token_ids.device).view(1, -1)
        positions = positions.expand(token_ids.shape[0], -1)
        if entry is None:
            return PrefixMatch(None, 0, None, token_ids, positions, None)
        batch = int(token_ids.shape[0])
        cache = entry.fork(self.config, batch=batch)
        # Every row shares the head (``match`` checked it), so the prefix ids
        # and hidden states broadcast over the rows; the MTP setup rebuilds
        # its per-sequence rows from them.
        prefix_ids = entry.token_ids.to(token_ids.device).expand(batch, -1)
        hidden = entry.hidden.expand(batch, -1, -1)
        return PrefixMatch(cache, prefix_len, prefix_ids,
                           token_ids[:, prefix_len:], positions, hidden)

    def _new_cache(self):
        from transformers.cache_utils import DynamicCache

        return DynamicCache(config=self.config)

    def _extract(self, token_ids, cache, hidden):
        """Copy the layer state out of a just-filled prefill cache."""
        entry = PrefixEntry(token_ids.detach().to("cpu").clone(),
                            self.layer_types)
        for idx, kind in enumerate(self.layer_types):
            layer = cache.layers[idx]
            if kind == "full_attention":
                entry.keys[idx] = layer.keys.detach().clone()
                entry.values[idx] = layer.values.detach().clone()
            else:
                entry.conv[idx] = layer.conv_states[0].detach().clone()
                entry.recurrent[idx] = \
                    layer.recurrent_states[0].detach().clone()
        entry.hidden = hidden.detach()
        return entry
