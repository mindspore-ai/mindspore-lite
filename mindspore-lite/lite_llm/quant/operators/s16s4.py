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
"""S16S4 (`MsMatmulS16S4`) packing contract and weight materialization.

One format, one file: the frozen operator/hardware constants and the code that
turns logical weights into the byte layout the operator consumes live together
(same shape as ``q3_0.py``).

The constants are dictated by the operator ABI and the L311 hardware path; none
of them is a tunable parameter.

The three artifacts produced here are consumed verbatim by the operator:

- ``w``       packed signed-S4, ``[N, K/2]`` int8
- ``w_scale`` FP16 effective group scales ``scale / x_scale``, ``[N/128, K/128, 128, 2]`` int8
- ``bias``    low-byte-XOR compensation from the same rounded scales, ``[N]`` fp16

plus ``x_scale`` (required, chosen offline per projection) and the logical
intermediates (``weight_s4``, ``scales``) the dense research cache derives from.

Numerical fidelity matters more than elegance here: every arithmetic step is
written in the exact dtype the reference implementation uses, because the
downstream checks are byte-for-byte.
"""

from __future__ import annotations

__all__ = [
    "GROUP_SIZE",
    "K_TILE",
    "N_SUBTILE",
    "N_TILE",
    "RECORD_BYTES",
    "ROUND_HALF",
    "S4_MAX",
    "S4_MIN",
    "S4_OFFSET",
    "S4_PER_BYTE",
    "expected_packed_shape",
    "expected_record_shape",
    "S16S4Artifacts",
    "XOR_BIAS_UNITS",
    "corrected_bias",
    "dense_from_records",
    "effective_scales",
    "inverse_scale",
    "materialize_group128",
    "materialize_rtn_group128",
    "materialize_s4_group128",
    "pack_s4_nz",
    "quantize_group128",
    "reload_s16s4",
    "rtn_group128",
    "scale_records",
    "scales_from_records",
    "signed_max_per_group",
    "unpack_s4_nz",
]

from dataclasses import dataclass
from typing import Dict

import numpy as np

#: Rows per scale record tile (`N` must be a multiple of this).
N_TILE = 128

#: Columns per packing tile (`K` must be a multiple of this).
K_TILE = 64

#: Weight quantization group size along `K`. Also the `group_size` node attribute.
GROUP_SIZE = 128

# NB: there is deliberately no default activation scale here. Every projection
# carries its own x_scale, fitted during online calibration. The
# materialize/gptq entry points take it as a required keyword argument so a
# missing value is a TypeError instead of a silent 1024.

#: Lowest / highest logical signed-S4 weight value.
S4_MIN = -8
S4_MAX = 7

#: Offset that maps a logical signed-S4 value into the unsigned 0..15 code
#: domain (and back): ``code = round(value) + S4_OFFSET``.
S4_OFFSET = -S4_MIN

#: Added before truncation to round half away from zero in the code domain.
ROUND_HALF = 0.5

#: Signed-S4 weights packed two per byte.
S4_PER_BYTE = 2

#: Rows per sub-block inside a packing tile (see :func:`pack_s4_nz`).
N_SUBTILE = 16

#: One scale record is the FP16 effective scale ``scale / x_scale``.
RECORD_BYTES = np.dtype(np.float16).itemsize

#: Bias compensation factor: the kernel XORs the activation low byte with 0x80,
#: which adds 128 unsigned units per element.
XOR_BIAS_UNITS = 128.0


def _check_geometry(k: int, n: int, k_tile: int, n_tile: int) -> None:
    if k <= 0 or n <= 0:
        raise ValueError(f"invalid weight shape: K={k}, N={n}")
    if k % k_tile or n % n_tile:
        raise ValueError(
            f"weight shape must satisfy K%{k_tile}=0 and N%{n_tile}=0: K={k}, N={n}"
        )


def expected_packed_shape(k: int, n: int) -> tuple:
    """Shape of the packed signed-S4 weight for a ``[K, N]`` projection."""
    _check_geometry(k, n, K_TILE, N_TILE)
    return (n, k // S4_PER_BYTE)


def expected_record_shape(k: int, n: int) -> tuple:
    """Shape of the FP16 scale records for a ``[K, N]`` projection."""
    _check_geometry(k, n, GROUP_SIZE, N_TILE)
    return (n // N_TILE, k // GROUP_SIZE, N_TILE, RECORD_BYTES)


def pack_s4_nz(weight_kn: np.ndarray) -> np.ndarray:
    """Pack logical signed-S4 ``[K, N]`` int8 into the L311 ``[N, K/2]`` byte layout.

    Layout: within each ``128 x 64`` tile the elements are reordered to
    ``(n_tile, k_tile, n_sub, 16, 64)``; two consecutive elements of the
    innermost 64-run share one byte, the lower index in the low nibble.
    """
    weight_kn = np.ascontiguousarray(weight_kn, dtype=np.int8)
    if weight_kn.ndim != 2:
        raise ValueError("weight must be rank-2 [K, N]")
    k, n = weight_kn.shape
    _check_geometry(k, n, K_TILE, N_TILE)
    if weight_kn.min(initial=0) < S4_MIN or weight_kn.max(initial=0) > S4_MAX:
        raise ValueError(f"weight values must lie in [{S4_MIN}, {S4_MAX}]")

    tiled = (
        weight_kn.T.reshape(n // N_TILE, N_TILE, k // K_TILE, K_TILE)
        .transpose(0, 2, 1, 3)
        .reshape(n // N_TILE, k // K_TILE, N_TILE // N_SUBTILE, N_SUBTILE, K_TILE)
        .reshape(-1)
    )
    low = tiled[0::S4_PER_BYTE].astype(np.uint8) & np.uint8(0x0F)
    high = (tiled[1::S4_PER_BYTE].astype(np.uint8) & np.uint8(0x0F)) << np.uint8(4)
    return np.ascontiguousarray(
        (low | high).view(np.int8).reshape(expected_packed_shape(k, n))
    )


def unpack_s4_nz(packed: np.ndarray, k: int, n: int) -> np.ndarray:
    """Inverse of :func:`pack_s4_nz`; returns logical signed-S4 ``[K, N]`` int8."""
    packed = np.ascontiguousarray(packed, dtype=np.int8)
    _check_geometry(k, n, K_TILE, N_TILE)
    if packed.size != n * k // S4_PER_BYTE:
        raise ValueError(f"packed size {packed.size} does not match K={k}, N={n}")

    flat = packed.view(np.uint8).reshape(-1)
    interleaved = np.empty(k * n, dtype=np.uint8)
    interleaved[0::S4_PER_BYTE] = flat & np.uint8(0x0F)
    interleaved[1::S4_PER_BYTE] = flat >> np.uint8(4)
    # Reinterpret the high nibble as the sign of a 4-bit two's complement value.
    # Shape passed as one tuple: astroid's ndarray.reshape stub is (shape, order),
    # so positional dims trip pylint E1121 although NumPy accepts both forms.
    signed = ((interleaved.astype(np.int8) << 4) >> 4).reshape(
        (n // N_TILE, k // K_TILE, N_TILE // N_SUBTILE, N_SUBTILE, K_TILE)
    )
    return np.ascontiguousarray(
        signed.transpose(0, 2, 3, 1, 4).reshape(n, k).T
    )


def signed_max_per_group(grouped: np.ndarray) -> np.ndarray:
    """Signed value of largest magnitude per group, first on ties.

    Mirrors the kernel's reduction: all-zero groups keep ``+0.0``.
    """
    index = np.argmax(np.abs(grouped), axis=-1)
    max_vals = np.take_along_axis(grouped, index[..., None], axis=-1)[..., 0]
    return np.where(np.abs(max_vals) != 0, max_vals, np.float32(0.0))


def inverse_scale(max_vals: np.ndarray, divisor: int) -> tuple[np.ndarray, np.ndarray]:
    """``scale = max / -divisor`` and ``inverse = 1/scale`` (0 where scale is 0)."""
    scale = (max_vals / np.float32(-divisor)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.float32(1.0) / scale
    return scale, np.where(scale != 0, inverse, np.float32(0.0)).astype(np.float32)


def rtn_group128(weight_kn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Round-to-nearest symmetric per-group(128) weights (the no-clip baseline).

    Returns ``(weight_nk_s4 [N, K] int8, scales_gn [K/128, N] fp16)``.
    This is the baseline the algorithm ladder replaces, so it must reproduce the
    reference byte-for-byte (see `lite_llm/tests/py/quant/test_rtn_weight_dir_golden.py`).
    Equivalent to :func:`quantize_group128` with ``clip_ratios=None``.
    """
    return quantize_group128(weight_kn, None)


def quantize_group128(
    weight_kn: np.ndarray, clip_ratios: np.ndarray | float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-group(128) quantization with an optional per-(row, group) clip.

    With ``clip_ratios=None`` (or ``1.0``) this is bit-identical to
    :func:`rtn_group128`. Otherwise each group is quantized with a symmetric
    threshold ``clip * max(|g|)`` — values beyond the threshold saturate to +-7 —
    and the scale is ``(max/-8) * clip``. ``clip_ratios`` may be a scalar or an
    ``[N, K/128]`` array of values in ``(0, 1]``.

    Returns ``(weight_nk_s4 [N, K] int8, scales_gn [K/128, N] fp16)``; the logical
    signed-S4 weights and the fp16 scales are what :func:`pack_s4_nz`,
    :func:`scale_records` and :func:`corrected_bias` consume unchanged.
    """
    weight_kn = np.ascontiguousarray(weight_kn)
    if weight_kn.ndim != 2:
        raise ValueError("weight must be rank-2 [K, N]")
    k, n = weight_kn.shape
    _check_geometry(k, n, GROUP_SIZE, N_TILE)
    if not np.isfinite(weight_kn).all():
        raise ValueError("weight contains NaN or infinity")

    groups = k // GROUP_SIZE
    grouped = weight_kn.T.astype(np.float32, copy=False).reshape(n, groups, GROUP_SIZE)

    ratio = _group_clip_ratios(clip_ratios, n, groups)

    signed_max = signed_max_per_group(grouped)
    base_scale, _ = inverse_scale(signed_max, S4_OFFSET)
    scale = base_scale * np.ascontiguousarray(ratio)
    with np.errstate(divide="ignore", invalid="ignore"):
        inverse = np.float32(1.0) / scale
    inverse = np.where(scale != 0, inverse, np.float32(0.0)).astype(np.float32)

    threshold = np.abs(signed_max) * np.ascontiguousarray(ratio)
    clamped = np.clip(grouped, -threshold[..., None], threshold[..., None])
    quantized = np.minimum(
        S4_MAX - S4_MIN,
        (clamped * inverse[..., None] + np.float32(S4_OFFSET + ROUND_HALF)).astype(np.int64),
    ) - S4_OFFSET
    weight_nk_s4 = np.ascontiguousarray(quantized.reshape(n, k), dtype=np.int8)
    if weight_nk_s4.min(initial=0) < S4_MIN or weight_nk_s4.max(initial=0) > S4_MAX:
        raise RuntimeError("quantization produced values outside signed int4")
    return weight_nk_s4, np.ascontiguousarray(scale.T.astype(np.float16))


def _group_clip_ratios(clip_ratios, n, groups):
    """Expand a scalar clip or validate one value per row and group."""
    if clip_ratios is None:
        return np.ones((n, groups), dtype=np.float32)
    ratio = np.asarray(clip_ratios, dtype=np.float32)
    if ratio.ndim == 0:
        ratio = np.full((n, groups), float(ratio), dtype=np.float32)
    elif ratio.shape != (n, groups):
        raise ValueError(f"clip_ratios must be scalar or [{n}, {groups}], got {ratio.shape}")
    if float(ratio.min()) <= 0.0 or float(ratio.max()) > 1.0:
        raise ValueError("clip_ratios must lie in (0, 1]")
    return ratio


def effective_scales(scales_gn: np.ndarray, activation_scale: float) -> np.ndarray:
    """FP16 ``scale / activation_scale`` per ``[groups, N]``, as the kernel reads it.

    The rounding to FP16 (subnormals included) is part of the contract: the
    records and the XOR bias must both use these rounded values.
    """
    scales_gn = np.ascontiguousarray(scales_gn, dtype=np.float16)
    with np.errstate(over="ignore", under="ignore"):
        effective = (scales_gn.astype(np.float32) / np.float32(activation_scale)).astype(np.float16)
    if not np.isfinite(effective).all():
        raise ValueError("S16S4 effective scales overflow FP16")
    return effective


def scale_records(scales_gn: np.ndarray, activation_scale: float) -> np.ndarray:
    """Encode ``[groups, N]`` fp16 scales as ``[N/128, groups, 128, 2]`` FP16 records."""
    scales_gn = np.ascontiguousarray(scales_gn, dtype=np.float16)
    if scales_gn.ndim != 2 or scales_gn.shape[1] % N_TILE:
        raise ValueError(f"invalid grouped scale shape: {scales_gn.shape}")
    groups, n = scales_gn.shape
    effective = effective_scales(scales_gn, activation_scale)
    ordered = effective.T.reshape(n // N_TILE, N_TILE, groups).transpose(0, 2, 1)
    return np.ascontiguousarray(
        np.ascontiguousarray(ordered).view(np.int8).reshape(
            expected_record_shape(groups * GROUP_SIZE, n)
        )
    )


def corrected_bias(
    weight_nk: np.ndarray, scales_gn: np.ndarray, activation_scale: float
) -> np.ndarray:
    """Compensate the activation low-byte XOR of the L311 S16 path.

    The kernel XORs each quantized activation low byte with ``0x80``, which adds
    ``128`` unsigned units per element; the compensation is therefore
    ``128 * sum_k(w * effective_g)`` per output row, with ``effective_g`` the
    FP16-rounded ``scale_g / activation_scale`` the kernel actually applies.
    """
    weight_nk = np.ascontiguousarray(weight_nk, dtype=np.int8)
    scales_gn = np.ascontiguousarray(scales_gn, dtype=np.float16)
    n, k = weight_nk.shape
    groups, scale_n = scales_gn.shape
    if scale_n != n or k != groups * GROUP_SIZE:
        raise ValueError(
            f"weight/scales mismatch: {weight_nk.shape} vs {scales_gn.shape}"
        )
    effective = effective_scales(scales_gn, activation_scale).astype(np.float64)
    grouped = weight_nk.astype(np.float64).reshape(n, groups, GROUP_SIZE)
    correction = (grouped * effective.T[..., None]).sum(axis=(1, 2))
    return np.ascontiguousarray((XOR_BIAS_UNITS * correction).astype(np.float16))


@dataclass(frozen=True)
class S16S4Artifacts:
    """Everything needed to build one `MsMatmulS16S4` node plus its research cache."""

    w: np.ndarray          # packed signed-S4 [N, K/2] int8
    w_scale: np.ndarray    # FP16 effective-scale records [N/128, K/128, 128, 2] int8
    bias: np.ndarray       # XOR compensation [N] fp16
    x_scale: np.ndarray    # fixed activation scale [1] fp16
    weight_s4: np.ndarray  # logical signed-S4 [N, K] int8
    scales: np.ndarray     # grouped scales [K/128, N] fp16

    def as_legacy_dict(self) -> Dict[str, np.ndarray]:
        """Dict with the key names historically used by export ``quantize_weight_s16s4_rtn128``."""
        return {
            "w": self.w,
            "bias": self.bias,
            "w_scale": self.w_scale,
            "x_scale": self.x_scale,
            "weight_s4": self.weight_s4,
            "scales": self.scales,
        }


def materialize_rtn_group128(
    weight_kn: np.ndarray, *, activation_scale: float
) -> S16S4Artifacts:
    """Materialize one ``[K, N]`` projection with the RTN baseline (no clip).

    ``weight_kn`` is the logical dense weight with shape ``[K, N]`` (ONNX MatMul
    second input layout). Torch ``nn.Linear.weight`` is ``[N, K]`` and must be
    transposed before calling this function.
    """
    return materialize_group128(weight_kn, None, activation_scale=activation_scale)


def materialize_s4_group128(
    weight_nk: np.ndarray, scales_gn: np.ndarray, *,
    activation_scale: float,
) -> S16S4Artifacts:
    """Pack final signed-INT4 ``[N,K]`` codes and fp16 ``[K/128,N]`` scales.

    No quantization is performed. This entry preserves codes optimized by a
    rounding algorithm such as GPTQ, including zero and negative group scales.
    Floating codes and non-fp16 scales are rejected instead of silently cast.
    """
    weight_nk = np.asarray(weight_nk)
    scales_gn = np.asarray(scales_gn)
    if weight_nk.ndim != 2 or weight_nk.dtype != np.int8:
        raise ValueError("final weight codes must be rank-2 [N,K] int8")
    n, k = weight_nk.shape
    _check_geometry(k, n, GROUP_SIZE, N_TILE)
    if scales_gn.dtype != np.float16 or scales_gn.shape != (k // GROUP_SIZE, n):
        raise ValueError(f"final scales must be fp16 [{k // GROUP_SIZE},{n}]")
    if not np.isfinite(scales_gn).all():
        raise ValueError("final scales contain NaN or infinity")
    activation_scale = float(np.float16(activation_scale))
    if not np.isfinite(activation_scale) or activation_scale <= 0:
        raise ValueError("activation scale must be positive finite fp16")
    # Own the logical arrays so a caller cannot mutate their packed counterpart.
    codes = np.array(weight_nk, copy=True, order="C")
    scales = np.array(scales_gn, copy=True, order="C")
    packed = pack_s4_nz(codes.T)
    with np.errstate(over="ignore"):
        bias = corrected_bias(codes, scales, activation_scale)
    if not np.isfinite(bias).all():
        raise ValueError("final codes/scales produce non-finite fp16 XOR bias")
    return S16S4Artifacts(
        w=packed,
        w_scale=scale_records(scales, activation_scale),
        bias=bias,
        x_scale=np.array([activation_scale], dtype=np.float16),
        weight_s4=codes,
        scales=scales,
    )


def materialize_group128(
    weight_kn: np.ndarray,
    clip_targets: np.ndarray | float | None = None,
    *,
    activation_scale: float,
) -> S16S4Artifacts:
    """Materialize one ``[K, N]`` projection with optional per-(row, group) clip.

    ``weight_kn`` layout is ``[K, N]`` (see :func:`materialize_rtn_group128`).
    """
    weight_nk_s4, scales_gn = quantize_group128(weight_kn, clip_targets)
    k, n = weight_kn.shape
    if not np.isfinite(activation_scale) or not 0 < float(activation_scale) <= float(np.finfo(np.float16).max):
        raise ValueError("activation scale must be positive and representable in FP16")
    scale_fp16 = np.float16(activation_scale)
    if float(scale_fp16) != float(activation_scale):
        raise ValueError("activation scale must be exactly representable in FP16")
    packed = pack_s4_nz(weight_nk_s4.T)
    if not np.array_equal(unpack_s4_nz(packed, k, n).T, weight_nk_s4):
        raise RuntimeError("internal pack/unpack verification failed")
    with np.errstate(over="ignore"):
        bias = corrected_bias(weight_nk_s4, scales_gn, scale_fp16)
    if not np.isfinite(bias).all():
        raise ValueError("S16S4 activation scale causes FP16 correction bias overflow")
    return S16S4Artifacts(
        w=packed,
        w_scale=scale_records(scales_gn, float(scale_fp16)),
        bias=bias,
        x_scale=np.array([scale_fp16], dtype=np.float16),
        weight_s4=weight_nk_s4,
        scales=scales_gn,
    )


def scales_from_records(w_scale: np.ndarray, activation_scale: float) -> np.ndarray:
    """Decode records ``[N/128, G, 128, 2]`` back to grouped scales ``[G, N]`` fp16.

    Each record stores the FP16 effective scale ``scale / activation_scale``;
    the result is what the runtime reconstructs, rounding included.
    """
    raw = np.ascontiguousarray(w_scale, dtype=np.int8)
    if raw.ndim != 4 or raw.shape[2:] != (N_TILE, RECORD_BYTES):
        raise ValueError(f"unexpected S16S4 scale record layout: {raw.shape}")
    n_tiles, groups = raw.shape[0], raw.shape[1]
    records = raw.view(np.float16).reshape(n_tiles, groups, N_TILE)
    scales = (
        records.astype(np.float32) * np.float32(activation_scale)
    ).transpose(1, 0, 2).reshape(groups, n_tiles * N_TILE)
    return np.ascontiguousarray(scales.astype(np.float16))


def dense_from_records(
    packed: np.ndarray, w_scale: np.ndarray, k: int, n: int,
    activation_scale: float,
) -> np.ndarray:
    """Rebuild fp16 weights ``[N, K]`` from packed bytes and FP16 scale records.

    The dense copy is always derived from the delivered bytes, never carried
    alongside them.
    """
    groups = k // GROUP_SIZE
    scales_gn = scales_from_records(w_scale, activation_scale)
    if scales_gn.shape != (groups, n):
        raise ValueError(f"unexpected scale count: {scales_gn.shape} for K={k}, N={n}")
    logical = unpack_s4_nz(packed, k, n).T  # [N, K]
    grouped = logical.reshape(n, groups, GROUP_SIZE).astype(np.float32)
    dequant = (grouped * scales_gn.T.astype(np.float32)[:, :, None]).reshape(n, k)
    return np.ascontiguousarray(dequant.astype(np.float16))


def _projection_arrays(store, key, layer, *, decode=True):
    """Decode the operator records, not the optional pre-rounding research cache."""
    k, n = layer.in_features, layer.out_features
    meta = store.manifest["tensors"][key]
    if layer.bias is not None or (meta.get("k"), meta.get("n")) != (k, n):
        raise ValueError(f"{key}: expected a bias-free S16S4 projection with K={k}, N={n}")
    arrays = store.lookup(key)
    if ('smooth' in arrays) != (store.manifest.get('smooth_alpha') is not None):
        raise ValueError(f'{key}: inconsistent SmoothQuant metadata')
    return _decode_arrays(arrays, k, n, decode)


def _decode_arrays(arrays, k, n, decode):
    """Use identical materialized records for sequential calibration and weight-dir replay."""
    layout = {
        "w": (expected_packed_shape(k, n), np.int8),
        "w_scale": (expected_record_shape(k, n), np.int8),
        "bias": ((n,), np.float16),
        "x_scale": ((1,), np.float16),
    }
    for name, (shape, dtype) in layout.items():
        if arrays[name].shape != shape or arrays[name].dtype != dtype:
            raise ValueError(f"invalid S16S4 {name}, expected {shape} {dtype}")
    decoded = {'xs': arrays['x_scale']}
    if 'smooth' in arrays:
        smooth = arrays['smooth']
        if smooth.shape != (k,) or smooth.dtype != np.float32 or not np.all(np.isfinite(smooth) & (smooth > 0)):
            raise ValueError('Expected positive finite FP32 smoothing vector of length K')
        decoded['smooth'] = smooth
    if not decode:
        return decoded
    weight = np.ascontiguousarray(unpack_s4_nz(arrays["w"], k, n).T)
    records = arrays["w_scale"].view(np.float16).reshape(n // N_TILE, k // GROUP_SIZE, N_TILE)
    scales = np.ascontiguousarray(records.transpose(1, 0, 2).reshape(k // GROUP_SIZE, n))
    decoded.update(w=weight, s=scales, bias=arrays['bias'])
    return decoded


def _s16_accumulate(pair, weights, scales):
    """Batch only independent dot products; never reduce across groups in FP32."""
    import torch

    acc = torch.zeros((pair.shape[1], weights.shape[2]), device=pair.device, dtype=torch.float16)
    for start in range(0, scales.shape[0], 8):
        dots = torch.bmm(pair[start:start + 8], weights[start:start + 8])
        for index, dot in enumerate(dots):
            acc = (acc.float() + dot * scales[start + index]).half()
    return acc


def _s16_project(inputs, weight, scales, bias):
    """V3-65/66 reference: independent low/high dots and ordered FP16 group updates."""
    import torch

    groups = scales.shape[0]
    rows = inputs.shape[0]
    low = (inputs & 255) - 128
    pair = torch.cat((low, inputs >> 8)).reshape(2 * rows, groups, GROUP_SIZE)
    pair = pair.transpose(0, 1).float()
    weights = weight.reshape(-1, groups, GROUP_SIZE).permute(1, 2, 0).float()
    lo, hi = _s16_accumulate(pair, weights, scales).split(rows)
    return hi * 256 + lo + bias


def _s16_fakequant_linear(fakequant):
    """Use signed S4 codes directly: the split-byte XOR correction is not a model bias."""
    import torch
    from ..calibration.calib import smooth_input

    class S16FakeQuantLinear(torch.nn.Module):
        """Replay S16 input and logical S4 weight FakeQuant independently."""

        def __init__(self, name, layer, arrays):
            super().__init__()
            self.name = name
            self.in_features, self.out_features = layer.in_features, layer.out_features
            self.register_buffer("xs", torch.from_numpy(arrays["xs"]).cuda())
            self.register_buffer('smooth', torch.from_numpy(arrays['smooth']).cuda() if 'smooth' in arrays else None)
            if fakequant.enabled("weight"):
                codes = torch.from_numpy(arrays["w"]).cuda().view(self.out_features, -1, GROUP_SIZE)
                scales = torch.from_numpy(arrays["s"]).cuda().T * self.xs
                weight = (codes * scales.unsqueeze(-1)).view(self.out_features, self.in_features)
            else:
                weight = layer.weight.detach().cuda()
                if self.smooth is not None:
                    weight = (weight.float() * self.smooth).half()
            if weight.dtype != torch.float16:
                raise ValueError(f"{name}: S16S4 FakeQuant requires FP16 weights")
            self.register_buffer("weight", weight)

        def _input(self, inputs):
            if self.smooth is not None:
                inputs = smooth_input(inputs, self.smooth)
            if not fakequant.enabled("input"):
                return inputs
            # As in simulation, round the FP16 product and clamp before dequantization.
            codes = (inputs.half() * self.xs).float().round().clamp_(-32768, 32767)
            return (codes / self.xs).half()

        def observe(self, inputs):
            """Collect output peaks from the selected input and weight representations."""
            return fakequant.observe(self.name, self._input(inputs), self.weight)

        def forward(self, inputs):
            """Replay the projection with the configured FakeQuant stages."""
            return fakequant.project(self.name, self._input(inputs), self.weight, None)

    return S16FakeQuantLinear


def _s16_linear():
    """Keep torch optional for the CPU RTN writer."""
    import torch
    from ..calibration.calib import smooth_input

    class S16Linear(torch.nn.Module):
        """Run the static input scale and low-byte XOR compensation from the weight-dir."""

        def __init__(self, arrays):
            super().__init__()
            for name, array in arrays.items():
                self.register_buffer(name, torch.from_numpy(array))

        def forward(self, inputs):
            """Bound temporary dot buffers by chunking both tokens and output channels."""
            n, k = self.w.shape
            if hasattr(self, 'smooth'):
                inputs = smooth_input(inputs, self.smooth)
            raw = (inputs.reshape(-1, k).half() * self.xs).float().round()
            codes = raw.clamp(-32768, 32767).int()
            outputs = []
            for start in range(0, n, 8192):
                part = slice(start, start + 8192)
                chunks = [_s16_project(x, self.w[part], self.s[:, part], self.bias[part])
                          for x in codes.split(128)]
                outputs.append(torch.cat(chunks))
            return torch.cat(outputs, dim=-1).reshape(*inputs.shape[:-1], n)

    return S16Linear


def reload_s16s4(model, store, fakequant=None):
    """Replace HF Qwen3 projections with the PR S16S4 software reference for evaluation."""
    import torch

    if model.config.model_type != "qwen3":
        raise ValueError("S16S4 evaluation expects an HF Qwen3 model")
    layers = {name: layer for name, layer in model.named_modules() if isinstance(layer, torch.nn.Linear)}
    if "lm_head" not in layers or set(store.tensor_keys()) != {name + ".weight" for name in layers}:
        raise ValueError("S16S4 weight-dir does not match the model's Linear projections")
    linear = _s16_fakequant_linear(fakequant) if fakequant is not None else _s16_linear()
    for name in tuple(layers):
        layer = layers.pop(name)
        decode = fakequant is None or fakequant.enabled("weight")
        arrays = _projection_arrays(store, name + ".weight", layer, decode=decode)
        replacement = linear(arrays) if fakequant is None else linear(name, layer, arrays)
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, child, replacement)
    return model.cuda().eval()


_MSE_STRIDE = 64


def _input_scale(inputs, smooth):
    """Choose one multiplier for the shared input from sampled activation errors."""
    from ..calibration.act_scale import accumulate_mse, effective_candidates, select_scale
    from ..calibration.calib import smooth_input

    grid = effective_candidates()
    scores = sum(accumulate_mse(smooth_input(row[::_MSE_STRIDE].cuda(), smooth).cpu().numpy(), grid)
                 for row in inputs)
    return select_scale(dict(zip(grid, scores)))['scale']


def _input_stats(inputs, smooth, args, fakequant):
    """Select the S16 grid after optional smoothing; use all tokens for the GPTQ Gram."""
    import torch
    from ..calibration.calib import smooth_input

    scale = _input_scale(inputs, smooth)
    if args.quant_algo == 'rtn':
        return scale, None
    width = inputs.shape[-1]
    gram = torch.zeros((width, width), device=smooth.device, dtype=torch.float32)
    for row in inputs:
        x = smooth_input(row.cuda(), smooth)
        if fakequant is None or fakequant.enabled('input'):
            x = ((x * scale).float().round().clamp_(-32768, 32767) / scale).half()
        x = x.float()
        gram.addmm_(x.T, x)
    return scale, gram.div_(inputs.numel() // width)


def _online_records(layer, smooth, stats, solver, alpha):
    """Keep vocabulary-sized weights on CPU; each chunk contains complete N tiles."""

    if layer.bias is not None:
        raise ValueError('S16S4 requires bias-free projections')
    scale, gram = stats
    chunks = []
    for rows in layer.weight.split(4096):
        weight = (rows.cuda().float() * smooth).half().T
        if gram is None:
            part = materialize_rtn_group128(weight.cpu().numpy(), activation_scale=scale)
        else:
            part = solver(weight, gram, activation_scale=scale).artifacts
        chunks.append(part.as_legacy_dict())
    result = {'x_scale': chunks[0]['x_scale']}
    if alpha is not None:
        result['smooth'] = smooth.cpu().numpy()
    for key in ('w', 'w_scale', 'bias', 'weight_s4', 'scales'):
        result[key] = np.concatenate([chunk[key] for chunk in chunks], axis=int(key == 'scales'))
    return result


class _OnlineFit:
    """Quantize each shared input once, then propagate through the actual replay layer."""

    def __init__(self, args, solver):
        from ..calibration.calib import FakeQuant

        self.args = args
        self.solver = solver
        self.artifacts = {}
        self.fakequant = FakeQuant(args) if args.mode == 'fakequant' else None
        self.simulator = _s16_linear()
        self.fake_linear = _s16_fakequant_linear(self.fakequant) if self.fakequant else None

    def group(self, owner, names, inputs, prefix):
        """QKV and Gate/Up share both the smoothing vector and the scalar activation scale."""
        from ..calibration.calib import smooth_scale

        layers = [getattr(owner, name) for name in names]
        smooth = smooth_scale(inputs, layers, self.args.smooth_alpha)
        stats = _input_stats(inputs, smooth, self.args, self.fakequant)
        for name, layer in zip(names, layers):
            full_name = f'{prefix}.{name}'
            records = _online_records(layer, smooth, stats, self.solver, self.args.smooth_alpha)
            self.artifacts[full_name + '.weight'] = records
            setattr(owner, name, self._projection(full_name, layer, records, inputs))

    def _projection(self, name, layer, records, inputs):
        decode = self.fakequant is None or self.fakequant.enabled('weight')
        arrays = _decode_arrays(records, layer.in_features, layer.out_features, decode)
        if self.fakequant is None:
            return self.simulator(arrays).cuda()
        projection = self.fake_linear(name, layer, arrays)
        self._observe(projection, inputs)
        return projection

    @staticmethod
    def _observe(projection, inputs):
        for sample in inputs.split(1):
            projection.observe(sample.cuda())

    def head(self, model, inputs):
        """Tied embeddings have only a scalar activation scale on export; leave their channels unchanged."""
        import torch
        from ..calibration.calib import smooth_scale

        layer = model.lm_head
        if layer.weight is model.get_input_embeddings().weight:
            smooth = torch.ones(layer.in_features, dtype=torch.float32, device='cuda')
        else:
            smooth = smooth_scale(inputs, [layer], self.args.smooth_alpha)
        stats = _input_stats(inputs, smooth, self.args, self.fakequant)
        records = _online_records(layer, smooth, stats, self.solver, self.args.smooth_alpha)
        self.artifacts['lm_head.weight'] = records
        if self.fakequant:
            arrays = _decode_arrays(records, layer.in_features, layer.out_features, self.fakequant.enabled('weight'))
            self._observe(self.fake_linear('lm_head', layer, arrays), inputs)


def _fit_backbone(model, ids, fit):
    """Propagate quantized decoder outputs into each subsequent projection and the head."""
    import torch
    from ..calibration.calib import cache_hidden, propagate_block

    backbone = model.model
    hidden = backbone.embed_tokens(ids)
    positions = torch.arange(ids.size(1), device='cuda')[None, :]
    rotary = backbone.rotary_emb.cuda()(hidden[:1].cuda(), positions)
    for index, layer in enumerate(backbone.layers):
        propagate_block(layer.cuda(), hidden, (positions, rotary), f'model.layers.{index}', fit.group)
        backbone.layers[index] = torch.nn.Identity()
        del layer
    fit.head(model, cache_hidden(hidden, backbone.norm.cuda(), hidden.shape[-1]))


def fit_s16_online(args, model, solver, write_weight_dir):
    """Calibrate and fit each S16 projection in propagation order, with optional smoothing."""
    from ..calibration.act_scale import DEFAULT_SCALE_FLOOR, effective_candidates, shared_input_groups
    from ..calibration.calib import load_tokens
    from ..model.model_weights import source_fingerprint

    if model.config.model_type != 'qwen3':
        raise ValueError('Online S16S4 calibration expects an HF Qwen3 model')
    ids, digest = load_tokens(args, 'cal', model.config)
    fit = _OnlineFit(args, solver)
    _fit_backbone(model, ids, fit)
    extra = {'smooth_alpha': args.smooth_alpha, 'cal_sha256': digest, 'cal_shape': list(ids.shape),
             'cal_source': args.calib_dataset or str(args.calib_tokens), 'seed': args.seed, 'arithmetic': args.mode}
    if fit.fakequant:
        extra['fakequant'] = fit.fakequant.export()
    if args.quant_algo == 'gptq':
        extra['damp_percent'] = args.damp_percent
    write_weight_dir(args.output, fit.artifacts, algo=args.quant_algo, quant_type='s16s4',
                     model_id=args.model_id or args.model.name, x_scale_groups=shared_input_groups(fit.artifacts),
                     x_scale_floor=DEFAULT_SCALE_FLOOR, x_scale_candidates=effective_candidates(),
                     act_scale_plan={'method': 'online S16 MSE', 'stride': _MSE_STRIDE,
                                     'calib_tokens_sha256': digest, 'samples': len(ids)},
                     source=source_fingerprint(args.model), extra_manifest=extra)
    return args.output
