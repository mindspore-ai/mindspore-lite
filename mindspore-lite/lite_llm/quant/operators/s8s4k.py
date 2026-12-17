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
"""Sequential Qwen3 calibration for static or dynamic S8 and group-128 S4."""

import logging
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from . import kernel as vk
from ..calibration.calib import smooth_input, smooth_scale, FakeQuant, load_tokens, propagate_block, cache_hidden
from ..model.model_weights import model_hashes, save_json, sha256_file
from ..algorithms.gptq import solve_gptq_group128
from .s16s4 import GROUP_SIZE

_ROW_CHUNK = 4096
_LOGGER = logging.getLogger(__name__)
ARITHMETIC = 's32-sat-post1-fp32-rne-v2'
STATIC_ARITHMETIC = 's16-sat-static-v1'


@dataclass(frozen=True)
class _Config:
    """The activation mode determines the accumulator, never an independent switch."""
    input_mode: str = 'dynamic'
    smooth_alpha: float = 0.3
    output_bits: int = 16
    reserve_bits: int = 2
    output_granularity: str = 'per-channel'

    def __post_init__(self):
        if self.input_mode not in ('dynamic', 'static-sym', 'static-asym'):
            raise ValueError('Invalid S8S4K input mode')
        if self.smooth_alpha is not None and not 0 <= self.smooth_alpha <= 1:
            raise ValueError('SmoothQuant alpha must lie in [0,1]')
        if self.output_granularity not in ('per-tensor', 'per-channel'):
            raise ValueError('Invalid S8S4K output granularity')
        if not 2 <= self.output_bits <= 32 or not 0 <= self.reserve_bits <= self.output_bits - 2:
            raise ValueError('Invalid S8S4K output or reserved width')
        if self.input_mode != 'dynamic' and self.output_bits - self.reserve_bits > 16:
            raise ValueError('Static S8S4K calibration target exceeds the S16 accumulator')

    def report(self):
        """Record the arithmetic and accumulator width selected by the input mode."""
        dynamic = self.input_mode == 'dynamic'
        return {**asdict(self), 'accumulator': 's32' if dynamic else 's16',
                'arithmetic': ARITHMETIC if dynamic else STATIC_ARITHMETIC}

    def step(self, tensors):
        """Derive output scales from saved peaks at the requested granularity."""
        if 'positive' not in tensors or 'negative' not in tensors:
            raise ValueError('Output recalibration requires saved S8S4K peaks')
        mode = 'tensor' if self.output_granularity == 'per-tensor' else 'channel'
        return vk.output_step(tensors['positive'], tensors['negative'], mode, self.output_bits - self.reserve_bits)


@dataclass(frozen=True)
class _Fit:
    directory: Path
    fakequant: object
    config: _Config


def _input_params(inputs, projections, config):
    """Use one zero-inclusive S8 grid for the entire smoothed calibration set."""
    smooth = smooth_scale(inputs, projections, config.smooth_alpha)
    if config.input_mode == 'dynamic':
        return {'smooth': smooth}
    low = torch.zeros(1, device=smooth.device, dtype=torch.float32)
    high = low.clone()
    for sample in inputs.split(1):
        lo, hi = torch.aminmax(smooth_input(sample.to(smooth.device), smooth))
        low = torch.minimum(low, lo.float())
        high = torch.maximum(high, hi.float())
    if not (torch.isfinite(low) & torch.isfinite(high)).all():
        raise ValueError('Nonfinite static activation bounds')
    affine = config.input_mode == 'static-asym'
    step = (high - low) / 255 if affine else torch.maximum(high / 127, -low / 128)
    step = torch.where(step > 0, step, 1.)
    zero = torch.zeros_like(step, dtype=torch.int32)
    if affine:
        zero = torch.where(high > low, (-128 - low / step).round().clamp(-128, 127).int(), zero)
    return {'smooth': smooth, 'xs': step, 'zp': zero}


def _activation(inputs, params, fakequant):
    scaled = smooth_input(inputs, params['smooth'])
    if fakequant is not None and not fakequant.enabled('input'):
        return scaled
    restored = vk.encode(scaled, params.get('xs'), params.get('zp', 0))[2]
    return restored.half() if fakequant is not None else restored


def _input_gram(inputs, params, fakequant):
    """Use the same activation as the selected projection path for fitting."""
    width = inputs.shape[-1]
    gram = torch.zeros((width, width), device="cuda", dtype=torch.float32)
    for sample in inputs.split(1):
        restored = _activation(sample.cuda(), params, fakequant)
        rows = restored.reshape(-1, width).float()
        gram.addmm_(rows.T, rows)
    return gram.div_(inputs.numel() // width)


def _solve(weight, smooth, gram):
    """Solve logical S4 groups without the S16S4 packing or XOR bias."""
    outputs, width = weight.shape
    codes = torch.empty((outputs, width), device="cuda", dtype=torch.int8)
    scales = torch.empty((width // GROUP_SIZE, outputs), device="cuda", dtype=torch.float32)
    for start in range(0, outputs, _ROW_CHUNK):
        rows = slice(start, start + _ROW_CHUNK)
        # Preserve the FP16 round-trip before the GPTQ solver promotes to FP32.
        scaled = (weight[rows].cuda().float() * smooth).half()
        result = solve_gptq_group128(scaled.T, gram)
        codes[rows].copy_(torch.from_numpy(result.weight_s4))
        scales[:, rows].copy_(torch.from_numpy(result.scales))
    return vk.pack_w(codes), scales


def _calibrate(inputs, smooth, params):
    positive = torch.zeros_like(params["bias"], dtype=torch.float32)
    negative = torch.zeros_like(positive)
    for sample in inputs.split(1):
        high, low = vk.peak_bounds(smooth_input(sample.cuda(), smooth), params)
        positive = torch.maximum(positive, high)
        negative = torch.maximum(negative, low)
    if not torch.isfinite(positive).all() or not torch.isfinite(negative).all():
        raise ValueError("nonfinite S8S4K output bounds")
    return positive, negative


def _prepare(tensors, output_scale):
    static = (tensors['xs'], tensors['zp']) if 'xs' in tensors else None
    return vk.prepare(tensors['w'], tensors['sw'], static, output_scale, tensors['bias'])


def _fit_rows(layer, rows, inputs, activation, gram):
    packed, scales = _solve(layer.weight[rows], activation['smooth'], gram)
    bias = layer.bias[rows].cuda() if layer.bias is not None else None
    unit = torch.ones(scales.shape[1], device="cuda", dtype=torch.float32)
    trial = _prepare({**activation, 'w': packed, 'sw': scales, 'bias': bias}, unit)
    positive, negative = _calibrate(inputs, activation['smooth'], trial)
    return {'w': packed, 'sw': scales, 'bias': trial['bias'], 'positive': positive, 'negative': negative}


def _materialize(tensors, config):
    """Select one scale grid only after all N chunks have contributed their peaks."""
    tensors['os'] = config.step(tensors)
    params = _prepare(tensors, tensors['os'])
    for key in ('scale0', 'scale1'):
        tensors[key] = vk.records(params[key])


class _Linear(nn.Module):
    """Inference wrapper for one already prepared CUDA projection."""

    def __init__(self, smooth, params):
        super().__init__()
        self.smooth = smooth
        self.params = params

    def forward(self, inputs):
        """Scale exactly once, before S8 quantization."""
        return vk.forward(smooth_input(inputs, self.smooth), self.params)


def _dense_weight(params, smooth, original, quantized):
    """Reconstruct [N,K] in N tiles, using raw GPTQ steps, never the simulator's scale0."""
    packed = params["w"]
    width, half_n = packed.shape
    outputs = half_n * 2
    if not quantized and (original is None or original.weight.shape != (outputs, width)):
        raise ValueError("Weight FakeQuant disabled: expected the matching original projection")
    dense = torch.empty((outputs, width), dtype=torch.float16, device=smooth.device)
    # pack_w stores N blocks first; its final [K,N/2] shape is only a byte view.
    tiles = packed.reshape(outputs // GROUP_SIZE, width // 64, GROUP_SIZE, 32)
    for start in range(0, outputs, _ROW_CHUNK):
        end = min(start + _ROW_CHUNK, outputs)
        if not quantized:
            dense[start:end] = (original.weight[start:end].to(smooth.device).float() * smooth).half()
            continue
        part = tiles[start // GROUP_SIZE:end // GROUP_SIZE].transpose(1, 2).to(smooth.device)
        codes = torch.stack(((part << 4) >> 4, part >> 4), dim=-1).reshape(end - start, -1, GROUP_SIZE)
        steps = params["sw"][:, start:end].T.to(device=smooth.device, dtype=torch.float16)
        dense[start:end] = (codes.half() * steps.unsqueeze(-1)).reshape(end - start, width)
    return dense


class _FakeQuantLinear(nn.Module):
    """Hold the selected dense weights once for both observation and inference."""

    def __init__(self, name, fakequant, tensors, original):
        super().__init__()
        self.name = name
        self.fakequant = fakequant
        self.register_buffer("smooth", tensors["smooth"])
        self.register_buffer('xs', tensors.get('xs'))
        self.register_buffer('zp', tensors.get('zp'))
        self.register_buffer("bias", tensors["bias"].to(self.smooth.device))
        self.register_buffer("weight", _dense_weight(tensors, self.smooth, original, fakequant.enabled("weight")))

    def _input(self, inputs):
        params = {'smooth': self.smooth, 'xs': self.xs, 'zp': self.zp if self.zp is not None else 0}
        return _activation(inputs, params, self.fakequant)

    def observe(self, inputs):
        """Freeze the full projection's peaks over all samples before its first forward."""
        for sample in inputs.split(1):
            x = self._input(sample.to(self.smooth.device))
            self.fakequant.observe(self.name, x, self.weight)

    def forward(self, inputs):
        """Apply the configured input, weight and output FakeQuant stages."""
        x = self._input(inputs)
        return self.fakequant.project(self.name, x, self.weight, self.bias)


def load_linear(tensors, fakequant=None, name=None, original=None, override=None):
    """Load a projection from its on-device tensors and check its scale records."""
    smooth = tensors['smooth']
    if smooth.shape != (tensors['w'].size(0),) or smooth.dtype != torch.float32:
        raise ValueError(f'Invalid smoothing vector: {name}')
    if not torch.isfinite(smooth).all() or (smooth <= 0).any() or not torch.isfinite(tensors['bias']).all():
        raise ValueError(f'Invalid smoothing scale or bias: {name}')
    params = _prepare(tensors, tensors['os'])
    for key in ("scale0", "scale1"):
        decoded = vk.from_records(tensors[key])
        if not torch.equal(params[key], decoded):
            raise ValueError(f"inconsistent S8S4K {key} record")
        params[key] = decoded
    if fakequant is not None:
        if not name:
            raise ValueError("Expected a projection name for FakeQuant")
        return _FakeQuantLinear(name, fakequant, tensors, original)
    if override is not None:
        params = _prepare(tensors, override.step(tensors))
    return _Linear(tensors["smooth"], params)


def _save(path, tensors):
    save_file({key: value.cpu().contiguous() for key, value in tensors.items()}, str(path))


def _fit_head(head, inputs, fit):
    """Keep tied embeddings on CPU and bound the temporary output to 4096 rows."""
    activation = _input_params(inputs, [head], fit.config)
    gram = _input_gram(inputs, activation, fit.fakequant)
    parts = []
    for start in range(0, head.out_features, _ROW_CHUNK):
        rows = slice(start, start + _ROW_CHUNK)
        parts.append(_fit_rows(head, rows, inputs, activation, gram))
        _LOGGER.info("lm_head: %d/%d rows", min(rows.stop, head.out_features), head.out_features)
    # Packed NZN tiles are consecutive in N, not columns of the [K,N/2] view.
    packed = torch.cat([part["w"].flatten() for part in parts])
    merged = {**activation, "w": packed.reshape(head.in_features, head.out_features // 2)}
    for key in ("sw", "bias", "positive", "negative"):
        axis = 1 if key == "sw" else 0
        merged[key] = torch.cat([part[key] for part in parts], dim=axis)
    del parts, gram
    _materialize(merged, fit.config)
    _save(fit.directory / "lm_head.safetensors", merged)
    if fit.fakequant is not None:
        # Observe one logical projection, not an independent scale per output chunk.
        _FakeQuantLinear("lm_head", fit.fakequant, merged, head).observe(inputs)


def _fit_group(owner, names, inputs, prefix, fit):
    """Share the calibrated input across parallel projections and fit their weights separately."""
    layers = [getattr(owner, name) for name in names]
    activation = _input_params(inputs, layers, fit.config)
    gram = _input_gram(inputs, activation, fit.fakequant)
    for name, layer in zip(names, layers):
        tensors = _fit_rows(layer, slice(None), inputs, activation, gram)
        tensors.update(activation)
        _materialize(tensors, fit.config)
        key = f"{prefix}.{name}"
        _save(fit.directory / f"{key}.safetensors", tensors)
        projection = load_linear(tensors, fit.fakequant, key, layer)
        if fit.fakequant is not None:
            projection.observe(inputs)
        setattr(owner, name, projection)


@torch.inference_mode()
def quantize(model, ids: torch.Tensor, output_dir: Path, fakequant=None, config=_Config()) -> None:
    """Consume a CPU FP16 Qwen3 model and save one S8S4K file per projection.

    Use a fresh output directory. The caller loads the model in SDPA evaluation
    mode. Each layer is released after propagating its quantized residuals.
    """
    directory = output_dir / "weights"
    fit = _Fit(directory, fakequant, config)
    fit_group = partial(_fit_group, fit=fit)
    directory.mkdir()
    backbone = model.model
    hidden = backbone.embed_tokens(ids)
    position_ids = torch.arange(ids.shape[1], device="cuda")[None, :]
    rotary = backbone.rotary_emb.cuda()(hidden[:1].cuda(), position_ids)
    for index, layer in enumerate(backbone.layers):
        propagate_block(layer.cuda(), hidden, (position_ids, rotary), f"model.layers.{index}", fit_group)
        backbone.layers[index] = nn.Identity()
        del layer
        torch.cuda.empty_cache()
        _LOGGER.info("Calibrated block %d/%d", index + 1, len(backbone.layers))
    normalized = cache_hidden(hidden, backbone.norm.cuda(), hidden.shape[-1])
    del hidden
    _fit_head(model.lm_head, normalized, fit)


def _layout(model):
    """Verify the Qwen3 projection set and packed tile dimensions."""
    if model.config.model_type != 'qwen3' or model.lm_head.weight is not model.get_input_embeddings().weight:
        raise ValueError('Expected Qwen3 with tied input and output embeddings')
    projections = ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                   'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')
    names = {f'model.layers.{i}.{key}' for i in range(len(model.model.layers)) for key in projections}
    names.add('lm_head')
    layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear)}
    if names != set(layers):
        raise ValueError('Unexpected Qwen3 Linear layout')
    if any(layer.in_features % 128 or layer.out_features % 128 for layer in layers.values()):
        raise ValueError('S8S4K requires complete 128-channel tiles')
    return sorted(names)


def fit_s8s4k(args, model):
    """Quantize from the local source and publish its manifest after all projections are saved."""
    names = _layout(model)
    fakequant = FakeQuant(args) if args.mode == 'fakequant' else None
    bits, reserve = args.output_bits, args.reserve_bits
    if fakequant and args.input_mode != 'dynamic' and bits - reserve > 16:
        _LOGGER.info('Keeping independent S14 simulation records for the static S16 accumulator')
        bits, reserve = 16, 2
    config = _Config(args.input_mode, args.smooth_alpha, bits, reserve, args.output_granularity)
    report = config.report()
    ids, digest = load_tokens(args, 'cal', model.config)
    source = model_hashes(args.model)
    args.output.mkdir(parents=True, exist_ok=False)
    quantize(model, ids, args.output, fakequant, config)
    weights = args.output / 'weights'
    hashes = {f'{name}.safetensors': sha256_file(weights / f'{name}.safetensors') for name in names}
    save_json(args.output / 'manifest.json', {
        'format': 's8s4k-v2', 'model': source, 'weights_sha256': hashes,
        'solver': 'gptq', 'group_size': GROUP_SIZE, 'damp_percent': 0.01, 's8s4k_config': report,
        'cal_sha256': digest, 'cal_shape': list(ids.shape), 'torch': str(torch.__version__),
        'gpu': torch.cuda.get_device_name(), 'seed': args.seed,
        'arithmetic': 'fakequant' if fakequant else report['arithmetic'],
        **({'fakequant': fakequant.export()} if fakequant else {}),
        'cal_source': args.calib_dataset or str(args.calib_tokens), 'model_id': args.model_id or args.model.name,
    })


def _saved_config(meta):
    """Accept the original fixed dynamic settings or complete v2 simulation metadata."""
    if meta.get('format') == 's8s4k-dynamic-v1':
        if meta.get('input') != 'dynamic-token-s8' or meta.get('accumulator') != 's32':
            raise ValueError('Expected dynamic per-token S8 and S32 accumulation')
        return _Config()
    saved = meta.get('s8s4k_config')
    if meta.get('format') != 's8s4k-v2' or not isinstance(saved, dict):
        raise ValueError('Invalid S8S4K manifest')
    try:
        config = _Config(**{key: saved[key] for key in asdict(_Config())})
    except (TypeError, KeyError) as exc:
        raise ValueError('Invalid S8S4K configuration') from exc
    if config.report() != saved:
        raise ValueError('Inconsistent S8S4K accumulation or arithmetic')
    return config


def _validate_activation(data, config, name):
    """Reject missing or incompatible static parameters rather than switching arithmetic."""
    if config.smooth_alpha is None and (data['smooth'] != 1).any():
        raise ValueError(f'Unexpected SmoothQuant transformation: {name}')
    if config.input_mode == 'dynamic':
        if 'xs' in data or 'zp' in data:
            raise ValueError(f'Unexpected static S8 parameters: {name}')
        return
    step, zero = data.get('xs'), data.get('zp')
    valid_step = step is not None and step.shape == (1,) and step.dtype == torch.float32
    if not valid_step or not torch.isfinite(step) or step <= 0:
        raise ValueError(f'Invalid static step: {name}')
    valid_zero = zero is not None and zero.shape == (1,) and zero.dtype == torch.int32
    if not valid_zero or not -128 <= zero <= 127:
        raise ValueError(f'Invalid static zero point: {name}')
    if config.input_mode == 'static-sym' and zero != 0:
        raise ValueError(f'Nonzero offset for symmetric S8: {name}')


def _output_override(args, config, fakequant):
    """Only the simulator may recompute hardware scales from saved output peaks."""
    fields = ('output_bits', 'reserve_bits', 'output_granularity')
    requested = {key: getattr(args, key) for key in fields if getattr(args, key) is not None}
    effective = replace(config, **requested) if fakequant is None and requested else config
    args.s8s4k_config = effective.report()
    return effective if effective != config else None


def reload_s8s4k(model, args, meta, fakequant=None):
    """Validate source and projection hashes before installing quantized layers."""
    names = _layout(model)
    if meta.get('group_size') != GROUP_SIZE or meta.get('model') != model_hashes(args.model):
        raise ValueError('Incompatible model or S8S4K format')
    config = _saved_config(meta)
    override = _output_override(args, config, fakequant)
    hashes = meta['weights_sha256']
    if set(hashes) != {f'{name}.safetensors' for name in names}:
        raise ValueError('Incomplete projection manifest')
    for name in names:
        path = args.quant_weights / 'weights' / f'{name}.safetensors'
        if sha256_file(path) != hashes[path.name]:
            raise ValueError(f'Weight checksum mismatch: {name}')
        data = load_file(str(path), device='cuda:0')
        layer = model.get_submodule(name)
        if data['w'].shape != (layer.in_features, layer.out_features // 2):
            raise ValueError(f'Invalid packed weights: {name}')
        _validate_activation(data, config, name)
        parent, _, key = name.rpartition('.')
        projection = load_linear(data, fakequant, name, layer, override)
        setattr(model.get_submodule(parent) if parent else model, key, projection)
    if any(isinstance(m, torch.nn.Linear) for m in model.modules()):
        raise RuntimeError('Unconverted Linear after reload')
    return model.cuda().eval()
