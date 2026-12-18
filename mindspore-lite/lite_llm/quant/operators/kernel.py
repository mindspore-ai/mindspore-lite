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
"""Offline CUDA simulation of static per-tensor or dynamic per-token S8 by grouped S4.

The output calibration target sets the scale only. Static and dynamic inputs
select signed saturating S16 and S32 accumulation respectively.
"""
import torch
import triton
import triton.language as tl

_GROUP = 128
_S8_MIN, _S8_MAX = -128, 127
_MIN_HALF = 2 ** -24


def _valid_tiles(n, k):
    return min(n, k) > 0 and n % _GROUP == 0 and k % _GROUP == 0


def pack_w(qw_nk):
    """Pack logical signed S4 [N,K] into NZN 128x64 tiles, low nibble first."""
    n, k = qw_nk.shape
    if qw_nk.dtype != torch.int8 or not _valid_tiles(n, k):
        raise ValueError("expected int8 codes with positive N and K divisible by 128")
    if (qw_nk < -8).any() or (qw_nk > 7).any():
        raise ValueError("weight outside signed S4 range")
    tiles = qw_nk.reshape(n // _GROUP, _GROUP, k // 64, 64).transpose(1, 2)
    return ((tiles[..., ::2] & 15) | (tiles[..., 1::2] << 4)).contiguous().reshape(k, n // 2)


def records(s):
    """Interleave FP32 scales and zero offsets, returning byte records."""
    scales = s.float().contiguous()
    return torch.stack((scales, torch.zeros_like(scales)), -1).flatten(-2).view(torch.int8)


def from_records(b):
    """Decode eight-byte records; nonzero offsets are not valid in this mode."""
    if b.dtype != torch.int8 or b.size(-1) % 8:
        raise ValueError("invalid scale records")
    pairs = b.contiguous().view(torch.float32)
    if (pairs[..., 1::2] != 0).any():
        raise ValueError("nonzero scale record offset")
    return pairs[..., ::2].contiguous()


def encode(x, xs=None, zp=0):
    """Quantize with a fixed scalar pair or derive a symmetric scale for each token."""
    rows = x.reshape(-1, x.size(-1))
    if xs is not None:
        step = torch.as_tensor(xs, dtype=torch.float32, device=x.device).reshape(1, 1).expand(len(rows), 1)
        zero = torch.as_tensor(zp, dtype=torch.int32, device=x.device).reshape(())
        codes = (torch.round(rows.float() / step) + zero).clamp_(_S8_MIN, _S8_MAX).to(torch.int8)
        return codes.reshape(x.shape), step, ((codes.float() - zero) * step).reshape(x.shape)
    if zp != 0:
        raise ValueError('Dynamic S8 requires a zero offset')
    raw = torch.maximum(rows.amax(1).float() / _S8_MAX, rows.amin(1).float() / _S8_MIN)
    step = torch.where(raw == 0, 1., raw).half().float().clamp_min_(_MIN_HALF).reshape(-1, 1)
    codes = torch.round(rows.float() / step).clamp_(_S8_MIN, _S8_MAX).to(torch.int8)
    return codes.reshape(x.shape), step, (codes.float() * step).reshape(x.shape)


def output_step(pos, neg, output_mode='channel', bits=14):
    """Round the signed calibration step upward in FP16; keep one record per channel."""
    if output_mode not in ('channel', 'tensor') or pos.shape != neg.shape or not 2 <= bits <= 32:
        raise ValueError("invalid output calibration mode, peaks or signed bit count")
    limit = 1 << (bits - 1)
    step = torch.maximum(pos.float() / (limit - 1), neg.float() / limit)
    if output_mode == 'tensor':
        step = step.amax().expand_as(pos)
    step = torch.where(step == 0, 1., step)
    half = step.half()
    result = torch.where(half.float() < step, torch.nextafter(half, torch.full_like(half, float('inf'))), half)
    if not (torch.isfinite(result) & (result > 0)).all():
        raise ValueError("invalid FP16 output step")
    return result.float()


def prepare(w, sw, xs, os, bias):
    """Fold the static (step, zero point) pair's step into group scales only."""
    k, half_n = w.shape
    n = 2 * half_n
    if w.dtype != torch.int8 or not _valid_tiles(n, k):
        raise ValueError("invalid S8S4K weights")
    bad_bias = bias is not None and bias.shape != (n,)
    if sw.shape != (k // _GROUP, n) or os.shape != (n,) or bad_bias:
        raise ValueError("invalid S8S4K group scales, output scales or bias shape")
    scales = sw.to(w.device, torch.float32).contiguous()
    output = os.to(w.device, torch.float32).contiguous()
    if not (torch.isfinite(output) & (output > 0) & (output == output.half().float())).all():
        raise ValueError("expected positive FP16-representable output steps")
    sx, zp = None, 0
    if xs is not None:
        sx = torch.as_tensor(xs[0], device=w.device, dtype=torch.float32).reshape(())
        zp = torch.as_tensor(xs[1], device=w.device, dtype=torch.int32).reshape(())
        if not torch.isfinite(sx) or sx <= 0 or not _S8_MIN <= zp <= _S8_MAX:
            raise ValueError('Invalid static S8 scale or zero point')
    group = (scales if sx is None else scales * sx) / output
    if not torch.isfinite(group).all():
        raise ValueError("nonfinite group scale")
    if bias is None:
        bias = torch.zeros(n, device=w.device, dtype=torch.float16)
    return {'w': w.contiguous(), 'sw': scales, 'scale0': group, 'scale1': output,
            'bias': bias.to(w.device, torch.float16).contiguous(), 'sx': sx, 'zp': zp}


@triton.jit
def _truncate_half(value):
    return tl.inline_asm_elementwise('cvt.rz.f16.f32 $0,$1;', constraints='=h,f', args=[value],
                                     dtype=tl.float16, is_pure=True, pack=1).to(tl.float32)


@triton.jit
def _round_sat_s32(value):
    # Convert directly: the S32 positive limit is not exactly representable in FP32.
    return tl.inline_asm_elementwise('cvt.rni.sat.s32.f32 $0,$1;', constraints='=r,f', args=[value],
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _add_sat_s32(acc, term):
    return tl.inline_asm_elementwise('add.sat.s32 $0,$1,$2;', constraints='=r,r,r', args=[acc, term],
                                     dtype=tl.int32, is_pure=True, pack=1)


@triton.jit
def _accumulate_s16(acc, value):
    """Saturate each term, then detect signed overflow from both operand sign changes."""
    return tl.inline_asm_elementwise('''{
        .reg .s16 term, sum, a, b, bound;
        .reg .pred overflow;
        cvt.rni.sat.s16.f32 term, $2;
        add.s16 sum, $1, term;
        xor.b16 a, sum, $1;
        xor.b16 b, sum, term;
        and.b16 a, a, b;
        setp.lt.s16 overflow, a, 0;
        shr.s16 bound, $1, 15;
        xor.b16 bound, bound, 32767;
        selp.s16 $0, bound, sum, overflow;
    }''', constraints='=h,h,f', args=[acc, value], dtype=tl.int16, is_pure=True, pack=1)


@triton.jit
def _unpack(weights, cols, channels, width: tl.constexpr):
    tile = cols[None, :] // 128 * (width // 64) + channels[:, None] // 64
    offset = (tile * 128 + cols[None, :] % 128) * 32 + channels[:, None] % 64 // 2
    packed = tl.load(weights + offset).to(tl.int32)
    return ((((packed >> (channels[:, None] % 2 * 4)) & 15) ^ 8) - 8).to(tl.int8)


@triton.jit
def _group_dot(inputs, weights, tile, group, shape: tl.constexpr):
    """Apply the static zero-point correction to the S32 dot before conversion."""
    rows, cols = tile
    channels = group * 128 + tl.arange(0, 128)
    xq = tl.load(inputs[0] + rows[:, None] * shape[2] + channels[None, :], rows[:, None] < shape[0], other=0)
    wq = _unpack(weights, cols, channels, shape[2])
    dot = tl.dot(xq, wq, out_dtype=tl.int32)
    if shape[3]:
        dot -= (tl.load(inputs[2]) * tl.sum(wq.to(tl.int32), 0))[None, :]
    return dot.to(tl.float32)


@triton.jit
def _store_projection(output, tile, values, weights, shape: tl.constexpr):
    """Only dynamic inputs need the first post-process; round to FP16 before bias."""
    rows, cols = tile
    acc, sx = values
    if shape[3]:
        first = acc
    else:
        first = _round_sat_s32(acc.to(tl.float32) * sx[:, None])
    second = first.to(tl.float32) * _truncate_half(tl.load(weights[2] + cols))[None, :]
    result = second.to(tl.float16).to(tl.float32) + tl.load(weights[3] + cols).to(tl.float32)[None, :]
    tl.store(output + rows[:, None] * shape[1] + cols[None, :], result.to(tl.float16), rows[:, None] < shape[0])


@triton.jit
def _observe_group(dot, scale, sx, state):
    """Track signed group and ordered prefix peaks before cancellation."""
    prefix, positive, negative = state
    part = dot * scale[None, :]
    prefix += part
    scaled_part = part * sx[:, None]
    scaled_prefix = prefix * sx[:, None]
    positive = tl.maximum(positive, tl.maximum(scaled_part, scaled_prefix))
    negative = tl.maximum(negative, tl.maximum(-scaled_part, -scaled_prefix))
    return prefix, positive, negative


@triton.jit
def _matmul(input_pair, weight_bundle, output, shape: tl.constexpr, peak: tl.constexpr):
    """Observe prefix peaks or replay the input mode's fixed-width arithmetic."""
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 32 + tl.arange(0, 32)
    sx = tl.load(input_pair[1] + rows, rows < shape[0], other=0)
    prefix = tl.full((16, 32), 0., tl.float32)
    positive = prefix
    negative = prefix
    acc = tl.full((16, 32), 0, tl.int16 if shape[3] else tl.int32)
    for group in range(shape[2] // 128):
        dot = _group_dot(input_pair, weight_bundle[0], (rows, cols), group, shape)
        scale = tl.load(weight_bundle[1] + group * shape[1] + cols)
        if peak:
            prefix, positive, negative = _observe_group(dot, scale, sx, (prefix, positive, negative))
        elif shape[3]:
            acc = _accumulate_s16(acc, dot * _truncate_half(scale)[None, :])
        else:
            acc = _add_sat_s32(acc, _round_sat_s32(dot * _truncate_half(scale)[None, :]))
    if peak:
        tl.atomic_max(output + cols, tl.max(positive, 0), sem='relaxed')
        tl.atomic_max(output + shape[1] + cols, tl.max(negative, 0), sem='relaxed')
    else:
        _store_projection(output, (rows, cols), (acc, sx), weight_bundle, shape)


def _run(x, p, peak):
    """Launch the projection on the activation device with the selected scale records."""
    k = p['w'].size(0)
    n = p['w'].size(1) * 2
    same_device = x.is_cuda and x.device == p['w'].device
    if not same_device or x.size(-1) != k or not x.numel():
        raise ValueError("expected nonempty CUDA activations matching the packed weights")
    codes, steps, _ = encode(x, p['sx'], p['zp'])
    rows = codes.reshape(-1, k).contiguous()
    if peak:
        result = torch.zeros((2, n), device=x.device, dtype=torch.float32)
    else:
        result = torch.empty((*x.shape[:-1], n), device=x.device, dtype=torch.float16)
    params = (p['w'], p['sw'] if peak else p['scale0'], p['scale1'], p['bias'])
    grid = (triton.cdiv(len(rows), 16), n // 32)
    with torch.cuda.device(x.device):
        shape = (len(rows), n, k, p['sx'] is not None)
        _matmul[grid]((rows, steps.contiguous(), p['zp']), params, result, shape, peak, enable_fp_fusion=False)
    return result


def peak_bounds(x, p):
    """Positive and negative extrema over group terms and ordered prefix sums."""
    return tuple(_run(x, p, True).unbind(0))


def forward(x, p):
    """Apply the integer simulation to an already smoothed input, returning FP16."""
    return _run(x, p, False)


@triton.jit
def _fakequant_dot(x, weight, out, shape: tl.constexpr):
    """Use the requested accumulator type throughout the reduction."""
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    acc = tl.zeros((32, 64), dtype=out.dtype.element_ty)
    for block in range(tl.cdiv(shape[2], 32)):
        k = block * 32 + tl.arange(0, 32)
        a = tl.load(x + rows[:, None] * shape[2] + k[None, :],
                    (rows[:, None] < shape[0]) & (k[None, :] < shape[2]), other=0)
        b = tl.load(weight + cols[:, None] * shape[2] + k[None, :],
                    (cols[:, None] < shape[1]) & (k[None, :] < shape[2]), other=0)
        acc = tl.dot(a, tl.trans(b), acc, out_dtype=out.dtype.element_ty)
    tl.store(out + rows[:, None] * shape[1] + cols[None, :], acc,
             (rows[:, None] < shape[0]) & (cols[None, :] < shape[1]))


def fakequant_mm(x, weight, accum):
    """Multiply FP16 [..., K] by [N, K] transposed, without bias or a final cast."""
    if accum not in ('fp16', 'fp32'):
        raise ValueError('FakeQuant accumulation must be fp16 or fp32')
    same_device = x.is_cuda and x.device == weight.device
    if not same_device or x.dtype != torch.float16 or weight.dtype != torch.float16:
        raise ValueError('FakeQuant requires FP16 inputs and weights on the same CUDA device')
    valid_shape = x.ndim >= 1 and weight.ndim == 2 and x.shape[-1] == weight.shape[1]
    if not valid_shape or not x.numel() or not weight.numel():
        raise ValueError('Expected nonempty FakeQuant inputs [..., K] and weights [N, K]')
    n, k = weight.shape
    m = x.numel() // k
    dtype = torch.float16 if accum == 'fp16' else torch.float32
    out = torch.empty((*x.shape[:-1], n), dtype=dtype, device=x.device)
    grid = (triton.cdiv(m, 32), triton.cdiv(n, 64))
    with torch.cuda.device(x.device):
        _fakequant_dot[grid](x.contiguous(), weight.contiguous(), out, (m, n, k))
    return out
