#
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#/
"""Construct the two-graph manifest from explicit exporter dimensions."""

import argparse
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path


def _is_int(value):
    """Return whether a value is a JSON integer rather than a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class Geometry:
    """Explicit exported geometry and token policy for a target/draft pair."""

    hidden: int
    vocab: int
    head: int
    heads: int
    target_layers: int
    draft_layers: int
    features: int
    context: int
    capacity: int
    chunk: int
    block: int
    mask: int
    quantized: bool
    target_heads: int = None
    activation_scale: float = None
    stop_token_ids: tuple = ()
    name: str = "dflash"

    def __post_init__(self):
        if self.target_heads is None:
            self.target_heads = self.heads
        self._validate_dimensions()
        self._validate_capacity()
        self._validate_quantization()
        self._validate_stop_tokens()

    def _validate_dimensions(self):
        """Require positive integer dimensions and an int32-sized context."""
        metadata = {"mask", "quantized", "activation_scale", "stop_token_ids", "name"}
        for name, value in asdict(self).items():
            if name not in metadata and (not _is_int(value) or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        if not _is_int(self.mask) or not 0 <= self.mask < self.vocab or self.block < 2:
            raise ValueError("invalid mask or block size")
        if not isinstance(self.quantized, bool):
            raise ValueError("quantized must be a boolean")
        if self.context > 2**31 - 1:
            raise ValueError("context must fit the runtime int32 position")

    def _validate_capacity(self):
        """Require a cache padded for every gear and the logical context."""
        if self.capacity % self.chunk or self.capacity % self.block:
            raise ValueError("capacity must be divisible by both gears")
        if self.capacity < self.context + max(self.chunk, self.block) - 1:
            raise ValueError("capacity must include padding space for every gear")

    def _validate_quantization(self):
        """Check the S16S4 dimension alignment and activation scale pairing."""
        if self.quantized and (self.hidden % 128 or self.vocab % 128):
            raise ValueError("S16S4 dimensions must be multiples of 128")
        if self.quantized and self.activation_scale is None:
            raise ValueError("S16S4 requires an explicit positive activation_scale")
        if self.quantized and (not math.isfinite(self.activation_scale) or self.activation_scale <= 0):
            raise ValueError("S16S4 requires an explicit positive activation_scale")
        if not self.quantized and self.activation_scale is not None:
            raise ValueError("activation_scale is only used by S16S4")

    def _validate_stop_tokens(self):
        """Require stop tokens to be integers inside the exported vocabulary."""
        if any(not _is_int(token) or not 0 <= token < self.vocab for token in self.stop_token_ids):
            raise ValueError("stop token IDs must belong to the exported vocabulary")


def tensor(name, role, shape, dtype="fp16", **extra):
    """Declare a real graph port in compiled order."""
    return {"name": name, "role": role, "dtype": dtype, "shape": shape, **extra}


def caches(layers, prefix="", heads="kv_heads"):
    """Declare interleaved K/V graph inputs independently of pipeline wiring."""
    ports = []
    for kind in ("key", "val"):
        name = f"{prefix}past_{kind}_{{layer}}"
        ports.append(
            tensor(
                name, "kv_cache", [1, heads, "cache_capacity", "head_dim"], inplace=True
            )
        )
    return {"repeat": {"var": "layer", "count": layers}, "tensors": ports}


def schedule(geometry):
    """Three stages; target features feed injection inside the merged graph."""
    stages = []
    for name, node, gear, iteration in (
            ("prefill", "target", "prefill", "per_chunk"),
            ("predict", "predict", "block", "per_step"),
            ("verify", "target", "verify", "per_step"),
    ):
        stages.append({"id": name, "graph": node, "gear": gear, "iterate": iteration})
    pairs = [(f"draft_past_{kind}_{layer}", f"past_{kind}_{layer}")
             for layer in range(geometry.draft_layers) for kind in ("key", "val")]
    pairs.append(("embedding_weight", "embedding_weight"))
    if geometry.quantized:
        pairs.append(("embedding_scale", "embedding_scale"))
    sharing = [{
        "id": "draft_state_and_head",
        "from": {"stage": "prefill", "inputs": [source for source, _ in pairs]},
        "to": {"stage": "predict", "inputs": [destination for _, destination in pairs]},
    }]
    return {"id": "generation", "request": {}, "stages": stages,
            "sharing": sharing, "bindings": []}


class ManifestBuilder:
    """Keep each compiled graph's contract readable and independently reviewable."""

    def __init__(self, geometry):
        self.cfg = geometry
        self.dims = {
            "hidden_size": geometry.hidden,
            "vocab_size": geometry.vocab,
            "head_dim": geometry.head,
            "kv_heads": geometry.heads,
            "cache_capacity": geometry.capacity,
            "feature_width": geometry.features,
        }
        self.rope = [
            tensor(f"rope_{kind}", f"rope_{kind}", [1, "seq", "head_dim"], table=f"assets/rope_{kind}.bin")
            for kind in ("cos", "sin")
        ]
        self.mask = tensor(
            "attention_mask", "attention_mask", [1, 1, "seq", "cache_capacity"], table="assets/attention_mask.bin"
        )
        self.logits = tensor("logits", "logits", [1, "seq", "vocab_size"], "fp32")
        self.options = (
            {"embedding_format": "s16s4", "embedding_activation_scale": geometry.activation_scale}
            if geometry.quantized
            else {"embedding_format": "fp16"}
        )
        self.options["logical_context_length"] = geometry.context

    def weights(self):
        """The quantized embedding blob contains packed weights then FP16 scales."""
        cfg = self.cfg
        if cfg.quantized:
            table = "assets/embedding_quant.bin"
            ports = [
                tensor("embedding_weight", "embedding_weight", [cfg.vocab, cfg.hidden // 2], "int8", table=table),
                tensor(
                    "embedding_scale",
                    "embedding_scale",
                    [cfg.vocab // 128, cfg.hidden // 128, 128, 2],
                    "int8",
                    table=table,
                ),
            ]
        else:
            ports = [
                tensor(
                    "embedding_weight", "embedding_weight", [cfg.vocab, cfg.hidden], table="assets/embedding.bin"
                )
            ]
        return ports

    def graph(self, kind, path, gears, ports):
        """Backend-neutral graph declaration plus NNRT build settings."""
        return {
            "kind": kind,
            "backend": "nnrt",
            "backend_options": {"extreme_performance": True},
            "file": path,
            "weights": str(Path(path).parent / "SubGraph_0.weight"),
            "dims": self.dims.copy(),
            "options": {},
            "gears": {name: {"seq": size} for name, size in gears.items()},
            "inputs": ports[0],
            "outputs": ports[1],
        }

    def target(self):
        """Merged target/injection owns both caches; hidden features stay internal."""
        cfg = self.cfg
        inputs = [
            tensor("valid_seq_len", "seq_len", [1], "int32"),
            tensor("lmhead_idx", "lmhead_index", ["seq"], "int32"),
            *self.rope,
            tensor("inputs_embeds", "token_embeds", [1, "seq", "hidden_size"]),
            self.mask,
            *self.weights(),
            caches(cfg.target_layers, heads="target_kv_heads"),
            caches(cfg.draft_layers, prefix="draft_"),
        ]
        outputs = [self.logits] + [
            tensor(f"inject_q_{layer}", "feature", [1, "kv_heads", "seq", "head_dim"])
            for layer in range(cfg.draft_layers)
        ]
        graph = self.graph(
            "dflash_target",
            "target_inject/model.omc",
            {"prefill": cfg.chunk, "verify": cfg.block},
            (inputs, outputs),
        )
        graph["options"] = self.options.copy()
        graph["dims"]["target_kv_heads"] = cfg.target_heads
        return graph

    def predict(self):
        """Prediction imports target LM-head inputs and merged target's draft KV."""
        cfg = self.cfg
        inputs = [
            tensor("embeddings", "token_embeds", [1, "seq", "hidden_size"]),
            *self.rope,
            tensor("cache_position", "seq_len", [1], "int32"),
            self.mask,
            *self.weights(),
            caches(cfg.draft_layers),
        ]
        graph = self.graph("dflash_predict", "draft/model.omc", {"block": cfg.block}, (inputs, [self.logits]))
        graph["options"] = {"mask_token_id": cfg.mask, **self.options}
        return graph

    def manifest(self):
        """Return one complete runtime contract; there is no extra runtime graph."""
        return {
            "format_version": "1.0",
            "model": {
                "name": self.cfg.name,
                "version": "1.0",
                "task": "generation",
                "tokenizer": "vocab/vocab.bin",
            },
            "generation": {
                "stop_token_ids": list(self.cfg.stop_token_ids),
                "suppress_token_ids": [],
            },
            "graphs": [
                {"id": "target", **self.target()},
                {"id": "predict", **self.predict()},
            ],
            "pipelines": [schedule(self.cfg)],
        }


def make_manifest(**dimensions):
    """Validate dimensions and construct the manifest used by packaging and tests."""
    return ManifestBuilder(Geometry(**dimensions)).manifest()


def main():
    """Write a readable manifest without modifying model binaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, required=True, help="JSON geometry and token policy from export")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.output.write_text(json.dumps(make_manifest(**config), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
