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
# ============================================================================
"""Local calibration data, shared input transforms and sequential model propagation."""

from __future__ import annotations

import hashlib
import json
import random

import numpy as np

__all__ = ["load_tokens", "smooth_scale", "smooth_input", "FakeQuant", "cache_hidden", "propagate_block"]


def _sample_windows(stream, count, length, rng):
    """Sample complete, non-overlapping windows without replacement."""
    if count <= 0 or length <= 0 or count > len(stream) // length:
        raise ValueError(f"Cannot sample {count} windows of length {length} from {len(stream)} tokens")
    indices = rng.sample(range(len(stream) // length), count)
    return [stream[i * length:(i + 1) * length] for i in indices]


def _wikitext_tokens(args, key, tokenizer):
    """Salesforce/wikitext, wikitext-2-raw-v1, revision b08601e0."""
    import pyarrow.parquet as pq

    split = "train" if key == "cal" else "test"
    expected = {
        "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
        "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    }
    path = args.dataset_dir / f"{split}-00000-of-00001.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected.get(split):
        raise ValueError(f"WikiText-2 source checksum mismatch: {path}")
    rows = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    stream = tokenizer("\n\n".join(rows), add_special_tokens=False, truncation=False,
                       return_attention_mask=False, verbose=False)["input_ids"]
    if key == "test":
        return stream
    return _sample_windows(stream, args.calib_samples, args.calib_seqlen, random.Random(args.seed))


def _coig_documents(path):
    """Deduplicate normalized documents and order by digest before shuffling."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != "6af8a6b85167a9aed17b061cd5f6e5dad27fb90e86e20d770859a9f5ccccbcad":
        raise ValueError(f"COIG source checksum mismatch: {path}")
    docs = {}
    for line in data.splitlines():
        if not line.strip():
            continue
        text = json.loads(line).get("text")
        if not isinstance(text, str):
            raise ValueError(f"Invalid COIG document in {path}")
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if text:
            docs[hashlib.sha256(text.encode()).hexdigest()] = text
    return [text for _, text in sorted(docs.items())]


def _coig_stream(pool, tokenizer):
    """Join tokenized documents with one EOS between nonempty stream prefixes."""
    stream = []
    for start in range(0, len(pool), 64):
        batch = pool[start:start + 64]
        for tokens in tokenizer(batch, add_special_tokens=False, verbose=False)["input_ids"]:
            if stream:
                stream.append(tokenizer.eos_token_id)
            stream.extend(tokens)
    return stream


def _coig_tokens(args, key, tokenizer):
    """Replay coig-doc-v1. Keep the document split fixed even for custom calibration seeds."""
    docs = _coig_documents(args.dataset_dir / "calibrate_coig_cqia.jsonl")
    if tokenizer.eos_token_id is None:
        raise ValueError("COIG requires an EOS token between documents")
    rng = random.Random(1234)
    rng.shuffle(docs)
    train_end = len(docs) * 7 // 10
    dev_end = train_end + len(docs) // 10
    train = _coig_stream(docs[:train_end], tokenizer)
    if key == "cal":
        if args.seed != 1234:
            rng = random.Random(args.seed)
        return _sample_windows(train, args.calib_samples, args.calib_seqlen, rng)
    # The historical test offsets depend on the train and dev sampling draws.
    _sample_windows(train, 256, 1024, rng)
    del train
    _sample_windows(_coig_stream(docs[train_end:dev_end], tokenizer), 64, 1024, rng)
    return _sample_windows(_coig_stream(docs[dev_end:], tokenizer), 128, 1024, rng)


def _file_tokens(path, key):
    """Do not resample or concatenate pre-tokenized sequences."""
    import torch

    if path.suffix == ".npy":
        data = np.load(path, allow_pickle=False)
        if not isinstance(data, np.ndarray) or not np.issubdtype(data.dtype, np.integer):
            raise ValueError("Expected integer token IDs in .npy file")
        return torch.from_numpy(data.astype(np.int64, copy=False))
    if path.suffix != ".safetensors":
        raise ValueError("Expected .npy or .safetensors token file")
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as tensors:
        if key not in tensors.keys():
            raise ValueError(f"Missing {key} tensor in {path}")
        return tensors.get_tensor(key)


def _read_tokens(args, key):
    """Select a token file or a frozen named corpus for the requested split."""
    import torch

    if key == "cal":
        path, name = args.calib_tokens, args.calib_dataset
    elif key == "test":
        path, name = args.test_tokens, args.ppl_dataset
    else:
        raise ValueError(f"Unknown token split: {key}")
    if (path is None) == (name is None):
        raise ValueError(f"Select exactly one token file or named dataset for {key}")
    if path is not None:
        return _file_tokens(path, key)
    loader = {"wikitext2": _wikitext_tokens, "coig": _coig_tokens}.get(name)
    if loader is None or args.dataset_dir is None:
        raise ValueError("Named data requires wikitext2 or coig and --dataset-dir")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    return torch.tensor(loader(args, key, tokenizer), dtype=torch.long)


def load_tokens(args, key, config):
    """Return CPU token IDs and their little-endian int64 SHA256 for calibration or PPL."""
    import torch

    ids = _read_tokens(args, key)
    ranks = (2,) if key == "cal" else (1, 2)
    if ids.ndim not in ranks or ids.dtype not in (torch.int32, torch.int64) or not ids.numel():
        raise ValueError(f"Invalid {key} token tensor: {ids.shape}, {ids.dtype}")
    if ids.ndim == 2 and ids.shape[1] > config.max_position_embeddings:
        raise ValueError("Token window exceeds model capacity")
    if key == "test" and ids.shape[-1] < 2:
        raise ValueError("Each test sequence needs at least two tokens")
    if ids.min() < 0 or ids.max() >= config.vocab_size:
        raise ValueError("Token outside model vocabulary")
    ids = ids.long().contiguous()
    return ids, hashlib.sha256(ids.numpy().astype("<i8", copy=False).tobytes()).hexdigest()


def smooth_scale(inputs, projections, alpha):
    """Share a single FP32 input-channel scale across parallel projections."""
    import torch

    width = inputs.shape[-1]
    if alpha is None:
        return torch.ones(width, device='cuda', dtype=torch.float32)
    act_max = torch.zeros(width, device="cuda", dtype=torch.float32)
    weight_max = torch.zeros_like(act_max)
    for sample in inputs:
        act_max = torch.maximum(act_max, sample.cuda().abs().amax(0).float())
    for layer in projections:
        if layer.in_features != width:
            raise ValueError("inconsistent input width for shared SmoothQuant scale")
        for rows in layer.weight.split(4096):
            weight_max = torch.maximum(weight_max, rows.cuda().abs().amax(0).float())
    if not torch.isfinite(act_max).all() or not torch.isfinite(weight_max).all():
        raise ValueError("nonfinite calibration inputs or weights")
    active = (act_max > 0) & (weight_max > 0)
    scale = torch.ones_like(act_max)
    scale[active] = act_max[active].pow(alpha) / weight_max[active].pow(1.0 - alpha)
    return scale


def smooth_input(inputs, smooth):
    """Divide each input channel in FP32 and restore the activation dtype."""
    return (inputs.float() / smooth).to(inputs.dtype)


class FakeQuant:
    """Offline positive/negative peaks, independent of the simulator's scale records."""

    def __init__(self, args, saved=None):
        self.calibrating = saved is None
        self.parts = tuple(args.fakequant)
        self.accum = args.accum
        previous = (saved or {}).get('config', {})
        self.bits = args.output_bits if args.output_bits is not None else previous.get('output_bits', 16)
        self.reserve = args.reserve_bits if args.reserve_bits is not None else previous.get('reserve_bits', 2)
        self.granularity = args.output_granularity or previous.get('output_granularity', 'per-channel')
        if not 2 <= self.bits <= 32 or not 0 <= self.reserve <= self.bits - 2:
            raise ValueError('Invalid physical or reserved output width')
        if self.granularity not in ('per-channel', 'per-tensor'):
            raise ValueError('Invalid output granularity')
        self.peaks = {} if self.calibrating else saved.get('peaks', {})
        self.steps = {}
        if not self.calibrating and self.enabled('output') and not self.peaks:
            raise ValueError('Output FakeQuant needs offline calibration: quantize with --mode fakequant first')

    def enabled(self, field):
        """Check whether the named operand or output is quantized on this pass."""
        return field in self.parts

    def config(self):
        """Describe the active replay switches and signed output grid."""
        return {'parts': list(self.parts), 'accum': self.accum, 'output_bits': self.bits,
                'reserve_bits': self.reserve, 'output_granularity': self.granularity}

    def observe(self, name, x, weight):
        """Measure before bias across all samples, keeping both signs for either granularity."""
        import torch
        from ..operators.kernel import fakequant_mm

        if not self.calibrating or name in self.steps:
            raise ValueError(f'Cannot update frozen scales: {name}')
        blocks = []
        for part in weight.split(4096, dim=0):
            y = fakequant_mm(x, part, self.accum).reshape(-1, len(part))
            low, high = torch.aminmax(y, dim=0)
            blocks.append(torch.stack((high, -low)).clamp_min_(0))
        peaks = torch.cat(blocks, dim=1)
        self.peaks[name] = torch.maximum(self.peaks[name], peaks) if name in self.peaks else peaks

    def _step(self, name, y):
        """Derive fixed output steps from stored peaks, never from test activations."""
        import torch

        if name not in self.peaks:
            raise ValueError(f'Missing offline FakeQuant peaks: {name}')
        bounds = torch.as_tensor(self.peaks[name], dtype=torch.float32, device=y.device)
        if bounds.shape != (2, y.shape[-1]) or not torch.isfinite(bounds).all() or (bounds < 0).any():
            raise ValueError(f'Invalid FakeQuant peak values: {name}')
        if self.granularity == 'per-tensor':
            bounds = bounds.amax(1, keepdim=True)
        target = 1 << (self.bits - self.reserve - 1)
        step = torch.maximum(bounds[0] / (target - 1), bounds[1] / target)
        return torch.where(step == 0, 1., step)

    def project(self, name, x, weight, bias):
        """Round to the offline grid, saturating only at the physical signed boundaries."""
        from ..operators.kernel import fakequant_mm

        y = fakequant_mm(x, weight, self.accum)
        if self.enabled('output'):
            if name not in self.steps:
                self.steps[name] = self._step(name, y)
            step = self.steps[name]
            codes = self.output_codes(y, step)
            y = codes * step
        y = y.half()
        return y if bias is None else y + bias

    def output_codes(self, y, step):
        """Saturate in S32: the positive upper bound can round up on an FP32 grid."""
        import torch

        limit = 1 << (self.bits - 1)
        rounded = (y.float() / step).round()
        bounded = rounded.clamp(-limit, limit)
        # Never convert +2**31 directly to int32, even on lanes discarded by where.
        overflow = bounded >= limit
        return torch.where(overflow, limit - 1, bounded.masked_fill(overflow, 0).int())

    def export(self):
        """Serialize finite calibration peaks independently of the chosen output grid."""
        import torch

        if not self.peaks or not all(torch.isfinite(p).all() for p in self.peaks.values()):
            raise ValueError('Missing or nonfinite FakeQuant calibration output')
        return {'config': self.config(), 'peaks': {key: p.tolist() for key, p in self.peaks.items()}}


def cache_hidden(inputs, transform, width):
    """Run one sample at a time on the GPU and cache its FP16 result on the CPU."""
    import torch

    result = torch.empty((*inputs.shape[:-1], width), dtype=torch.float16, device="cpu")
    for source, dest in zip(inputs.split(1), result.split(1)):
        dest.copy_(transform(source.cuda()))
    return result


def _residual(hidden, projection, inputs):
    """Accumulate each projected sample into its matching cached residual in place."""
    for dest, source in zip(hidden.split(1), inputs.split(1)):
        dest.add_(projection(source.cuda()).cpu())


def propagate_block(layer, hidden, positions, prefix, fit_group):
    """Propagate one block in order, fitting each projection group before using it."""
    from torch import nn

    position_ids, rotary = positions
    attention = layer.self_attn
    mlp = layer.mlp
    inputs = cache_hidden(hidden, layer.input_layernorm, hidden.shape[-1])
    fit_group(attention, ("q_proj", "k_proj", "v_proj"), inputs, f"{prefix}.self_attn")

    def attend(sample):
        return attention(sample, position_embeddings=rotary, position_ids=position_ids,
                         attention_mask=None, cache=None)[0]

    # Collect the input to O using native Qwen3 RoPE, Q/K norms and causal SDPA.
    output = attention.o_proj
    attention.o_proj = nn.Identity()
    try:
        context = cache_hidden(inputs, attend, output.in_features)
    finally:
        attention.o_proj = output
    del inputs, output
    fit_group(attention, ("o_proj",), context, f"{prefix}.self_attn")
    _residual(hidden, attention.o_proj, context)
    del context
    inputs = cache_hidden(hidden, layer.post_attention_layernorm, hidden.shape[-1])
    fit_group(mlp, ("gate_proj", "up_proj"), inputs, f"{prefix}.mlp")
    values = cache_hidden(inputs, lambda x: mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x), mlp.down_proj.in_features)
    del inputs
    fit_group(mlp, ("down_proj",), values, f"{prefix}.mlp")
    _residual(hidden, mlp.down_proj, values)
