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
"""Static-order GPTQ with the target RTN grid and direct S16S4 delivery.

Import this optional module explicitly; the NumPy-only package API does not
import PyTorch. Model calibration and evaluation belong on L20.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..operators.s16s4 import (
    GROUP_SIZE,
    N_TILE,
    ROUND_HALF,
    S4_MAX,
    S4_MIN,
    S4_OFFSET,
    S16S4Artifacts,
    inverse_scale,
    signed_max_per_group,
    materialize_s4_group128,
)


@dataclass(frozen=True)
class GptqWeights:
    """Logical S4 codes [N,K] and signed fp16 scales [K/128,N], before packing."""

    weight_s4: np.ndarray
    scales: np.ndarray
    damping: float
    dead_columns: int
    estimated_damped_loss: float


@dataclass(frozen=True)
class GptqResult:
    """GPTQ output: S16S4 artifacts plus damping and loss diagnostics."""

    artifacts: S16S4Artifacts
    damping: float
    dead_columns: int
    estimated_damped_loss: float


def _grid_parameters(weight_nk: np.ndarray, clip_ratios) -> tuple[np.ndarray, np.ndarray]:
    """Return per-group RTN inverse scales ``[N,G]`` and delivered fp16 scales ``[G,N]``."""
    n, k = weight_nk.shape
    groups = k // GROUP_SIZE
    ratio = np.asarray(1.0 if clip_ratios is None else clip_ratios, dtype=np.float32)
    if ratio.ndim == 0:
        ratio = np.full((n, groups), float(ratio), dtype=np.float32)
    if ratio.shape != (n, groups) or not np.isfinite(ratio).all():
        raise ValueError(f"clip ratios must be finite scalar or [{n},{groups}]")
    if np.any(ratio <= 0) or np.any(ratio > 1):
        raise ValueError("clip ratios must lie in (0,1]")
    grouped = weight_nk.reshape(n, groups, GROUP_SIZE)
    signed_max = signed_max_per_group(grouped)
    base_scale, _ = inverse_scale(signed_max, S4_OFFSET)
    scale = base_scale * ratio
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        inverse = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
        delivered = scale.T.astype(np.float16)
    if not np.isfinite(inverse).all() or not np.isfinite(delivered).all():
        raise ValueError("group grid cannot be represented by finite inverse and fp16 scales")
    return np.ascontiguousarray(inverse), np.ascontiguousarray(delivered)


def _validate_gptq_inputs(weight_kn, hessian_kk, block_size: int, damp_percent: float) -> None:
    """Reject malformed weight/Hessian/geometry arguments (checked in a fixed order)."""
    if weight_kn.ndim != 2 or not weight_kn.is_floating_point():
        raise ValueError("weight must be floating [K,N]")
    k, n = weight_kn.shape
    if min(k, n) <= 0 or k % GROUP_SIZE or n % N_TILE:
        raise ValueError("weight requires K%128=0 and N%128=0")
    if (hessian_kk.shape != (k, k) or not hessian_kk.is_floating_point() or
            hessian_kk.device != weight_kn.device):
        raise ValueError("Hessian must be floating [K,K] on the weight device")
    _validate_gptq_options(block_size, damp_percent)
    if not torch.isfinite(weight_kn).all() or not torch.isfinite(hessian_kk).all():
        raise ValueError("weight/Hessian contains NaN or infinity")


def _validate_gptq_options(block_size: int, damp_percent: float) -> None:
    """Reject non-multiple-of-128 blocks and negative/nonfinite damping."""
    if block_size <= 0 or block_size % GROUP_SIZE:
        raise ValueError("block size must be a positive multiple of 128")
    if not np.isfinite(damp_percent) or damp_percent < 0:
        raise ValueError("damp percent must be finite and nonnegative")


def _mask_dead_inputs(weight: torch.Tensor, hessian: torch.Tensor):
    """Check Hessian sanity and neutralize unobserved inputs in place.

    Returns the (live, in-place) Hessian diagonal view and the dead-column mask.
    """
    if not torch.allclose(hessian, hessian.T, rtol=1e-5, atol=1e-6):
        raise ValueError("Hessian is not symmetric")
    diagonal = hessian.diagonal()
    if torch.any(diagonal < 0) or not torch.any(diagonal > 0):
        raise ValueError("Hessian has negative diagonal or no observed input")
    dead = diagonal == 0
    if torch.any(dead):
        if torch.any(hessian[dead].abs() > 1e-6):
            raise ValueError("unobserved input has nonzero cross moments")
        diagonal[dead] = 1
        weight[:, dead] = 0
    return diagonal, dead


def _inverse_hessian_upper(hessian: torch.Tensor) -> torch.Tensor:
    """Upper Cholesky factor of the inverse of the (already damped) Hessian."""
    try:
        lower = torch.linalg.cholesky(hessian)
        upper = torch.linalg.cholesky(torch.cholesky_inverse(lower), upper=True)
    except RuntimeError as error:
        raise ValueError("damped Hessian inverse is not positive definite") from error
    if not torch.isfinite(upper).all() or torch.any(upper.diagonal() <= 0):
        raise ValueError("invalid inverse-Hessian Cholesky factor")
    return upper


@dataclass(frozen=True)
class _GroupGrid:
    """Static per-group quantization grid as ``[N,G]`` tensors."""

    inverse: torch.Tensor  # RTN inverse scale: value * inverse -> code domain
    scales: torch.Tensor  # delivered fp16 scale (held as float32) used to dequantize

    @classmethod
    def from_weight(cls, weight, clip_ratios):
        """Return a device grid paired with the original FP16 scales for delivery."""
        inverse, scales = _grid_parameters(weight.cpu().numpy(), clip_ratios)
        grid = cls(torch.from_numpy(inverse).to(weight.device),
                   torch.from_numpy(scales.T.copy()).to(weight.device).float())
        return grid, scales

    def encode(self, values, group):
        """Clamp feedback-adjusted values and preserve the shifted RTN tie rule."""
        normalized = (values * self.inverse[:, group]).clamp(S4_MIN, S4_MAX)
        code = (normalized + (S4_OFFSET + ROUND_HALF)).to(torch.int64) - S4_OFFSET
        return code, values - code.float() * self.scales[:, group]


def _quantize_block(block, upper_block, start: int, grid: _GroupGrid, codes):
    """Quantize one column block with GPTQ feedback; returns ``(errors, block_loss)``.

    ``block`` is updated in place and the int8 codes are written into ``codes``.
    """
    errors = torch.zeros_like(block)
    block_loss = torch.zeros_like(block)
    for offset in range(block.shape[1]):
        column = start + offset
        code, difference = grid.encode(block[:, offset], column // GROUP_SIZE)
        factor = upper_block[offset, offset]
        error = difference / factor
        codes[:, column] = code.to(torch.int8)
        block_loss[:, offset] = difference.square() / factor.square() / 2
        block[:, offset:] -= error[:, None] * upper_block[offset, offset:][None, :]
        errors[:, offset] = error
    return errors, block_loss


def _solve_blocks(weight, upper, grid, block_size):
    """Apply the completed block's feedback once to all unprocessed columns."""
    n, k = weight.shape
    codes = torch.empty((n, k), device=weight.device, dtype=torch.int8)
    loss = torch.zeros((), device=weight.device, dtype=torch.float32)
    for start in range(0, k, block_size):
        stop = min(start + block_size, k)
        block = weight[:, start:stop].clone()
        errors, block_loss = _quantize_block(block, upper[start:stop, start:stop], start, grid, codes)
        if stop < k:
            weight[:, stop:] -= errors @ upper[start:stop, stop:]
        loss += block_loss.sum()
    if not torch.isfinite(loss):
        raise ValueError("GPTQ compensation produced nonfinite loss")
    return codes, loss


@torch.no_grad()
def solve_gptq_group128(
    weight_kn: torch.Tensor,
    hessian_kk: torch.Tensor,
    *,
    damp_percent: float = 0.01,
    block_size: int = GROUP_SIZE,
    clip_ratios=None,
) -> GptqWeights:
    """Quantize ``[K,N]`` weights using a ``[K,K]`` input Gram/Hessian.

    The initial group grids are static and follow the RTN signed-extreme
    convention. Feedback reconstructs each code using the delivered fp16 scale.
    Columns stay in their original order. Inputs are not mutated. The reported
    loss is the GPTQ damped step estimate, not held-out output error.
    """
    _validate_gptq_inputs(weight_kn, hessian_kk, block_size, damp_percent)
    weight = weight_kn.T.contiguous().float().clone()
    hessian = hessian_kk.float().clone()
    diagonal, dead = _mask_dead_inputs(weight, hessian)
    grid, scales_gn = _GroupGrid.from_weight(weight, clip_ratios)
    damping = float(damp_percent * diagonal.mean().item())
    diagonal.add_(damping)
    upper = _inverse_hessian_upper(hessian)
    del hessian, diagonal
    codes, loss = _solve_blocks(weight, upper, grid, block_size)
    return GptqWeights(codes.cpu().numpy(), scales_gn, damping, int(dead.sum().item()), float(loss.item()))


def gptq_group128(
    weight_kn: torch.Tensor,
    hessian_kk: torch.Tensor,
    *,
    damp_percent: float = 0.01,
    block_size: int = GROUP_SIZE,
    clip_ratios=None,
    activation_scale: float,
) -> GptqResult:
    """Solve GPTQ and materialize the original S16S4 operator records."""
    result = solve_gptq_group128(
        weight_kn, hessian_kk, damp_percent=damp_percent, block_size=block_size, clip_ratios=clip_ratios
    )
    artifacts = materialize_s4_group128(result.weight_s4, result.scales, activation_scale=activation_scale)
    return GptqResult(artifacts, result.damping, result.dead_columns, result.estimated_damped_loss)
