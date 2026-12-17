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
"""Small weight-free GPTQ invariants; no pretrained model forward."""

from __future__ import annotations

import importlib

import numpy as np
import pytest

from mslite_llm_quant.operators.s16s4 import dense_from_records, materialize_group128

torch = pytest.importorskip("torch")
# gptq imports torch at module scope, so it is loaded only after the skip check.
gptq_group128 = importlib.import_module("mslite_llm_quant.algorithms.gptq").gptq_group128

# The S16S4 materializer requires an explicit activation scale.
TEST_ACTIVATION_SCALE = 1024.0


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    """Avoid threading overhead on small solves and restore the caller's thread count."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def weights():
    """Build a repeatable FP16 matrix spanning two input groups."""
    rng = np.random.default_rng(20261012)
    return rng.uniform(-1, 1, (256, 128)).astype(np.float16)


@pytest.mark.parametrize("ratio", [None, 0.9])
def test_diagonal_hessian_preserves_rtn_grid_and_bytes(ratio):
    """A diagonal Hessian reproduces RTN bytes and leaves the inputs untouched."""
    source = weights()
    original_source = source.copy()
    reference = materialize_group128(source, ratio, activation_scale=TEST_ACTIVATION_SCALE)
    w = torch.from_numpy(source)
    h = torch.diag(torch.linspace(0.5, 2, 256))
    original_h = h.clone()
    result = gptq_group128(w, h, clip_ratios=ratio, activation_scale=TEST_ACTIVATION_SCALE)
    for name, value in reference.as_legacy_dict().items():
        assert np.array_equal(result.artifacts.as_legacy_dict()[name], value), name
    assert torch.equal(h, original_h)
    assert np.array_equal(w.numpy(), original_source)
    assert result.dead_columns == 0


def test_logical_gptq_skips_s16s4_materialization(monkeypatch):
    """Logical S4 must match the legacy path without calling the S16S4 packer."""
    module = importlib.import_module("mslite_llm_quant.algorithms.gptq")
    w = torch.from_numpy(weights())
    h = torch.eye(256)
    h[0, 1] = h[1, 0] = 0.5
    legacy = gptq_group128(w, h, activation_scale=TEST_ACTIVATION_SCALE)
    monkeypatch.setattr(module, "materialize_s4_group128", lambda *a, **kw: pytest.fail("unexpected packing"))
    logical = module.solve_gptq_group128(w, h)
    assert logical.weight_s4.dtype == np.int8 and logical.scales.dtype == np.float16
    np.testing.assert_array_equal(logical.weight_s4, legacy.artifacts.weight_s4)
    np.testing.assert_array_equal(logical.scales, legacy.artifacts.scales)
    assert logical.estimated_damped_loss == legacy.estimated_damped_loss


def test_correlated_hessian_reduces_actual_reconstruction_loss():
    """GPTQ beats RTN on Hessian-weighted loss for correlated inputs."""
    source = weights()
    distance = np.abs(np.arange(256)[:, None] - np.arange(256)[None, :])
    h = np.power(0.95, distance).astype(np.float32)
    reference = materialize_group128(source, activation_scale=TEST_ACTIVATION_SCALE)
    result = gptq_group128(
        torch.from_numpy(source), torch.from_numpy(h), activation_scale=TEST_ACTIVATION_SCALE
    )

    def actual_loss(artifacts):
        """Recover weights from delivered records rather than internal solver buffers."""
        dense = dense_from_records(
            artifacts.w, artifacts.w_scale, 256, 128, activation_scale=TEST_ACTIVATION_SCALE
        ).astype(np.float64)
        delta = source.T.astype(np.float64) - dense
        return float(np.sum((delta @ h.astype(np.float64)) * delta))

    assert actual_loss(result.artifacts) < actual_loss(reference)


def test_unobserved_columns_are_zero_and_all_empty_hessian_rejected():
    """Zero individual dead columns but reject an entirely unobserved input."""
    h = torch.eye(256)
    h[0, 0] = 0
    result = gptq_group128(
        torch.from_numpy(weights()), h, activation_scale=TEST_ACTIVATION_SCALE
    )
    assert result.dead_columns == 1
    assert not np.any(result.artifacts.weight_s4[:, 0])
    with pytest.raises(ValueError, match="no observed input"):
        gptq_group128(
            torch.from_numpy(weights()), torch.zeros_like(h),
            activation_scale=TEST_ACTIVATION_SCALE,
        )


def test_invalid_hessian_and_geometry_rejected():
    """Asymmetric, indefinite or misshaped inputs raise ValueError."""
    w = torch.from_numpy(weights())
    with pytest.raises(ValueError, match="symmetric"):
        h = torch.eye(256)
        h[0, 1] = 1
        gptq_group128(w, h, activation_scale=TEST_ACTIVATION_SCALE)
    with pytest.raises(ValueError, match="positive definite"):
        h = torch.eye(256)
        h[0, 1] = h[1, 0] = 2
        gptq_group128(w, h, damp_percent=0, activation_scale=TEST_ACTIVATION_SCALE)
    with pytest.raises(ValueError, match="K%128"):
        gptq_group128(w[:127], torch.eye(127), activation_scale=TEST_ACTIVATION_SCALE)
    with pytest.raises(ValueError, match="block size"):
        gptq_group128(
            w, torch.eye(256), block_size=64, activation_scale=TEST_ACTIVATION_SCALE
        )


def test_s8s4k_signed_grid_and_dynamic_steps():
    """Full signed ranges, zero tokens, and independent output channels."""
    pytest.importorskip('triton')
    kernel = importlib.import_module('mslite_llm_quant.operators.kernel')
    x = torch.tensor([[-128., 127.], [0., 0.], [-256., 254.]])
    codes, steps, restored = kernel.encode(x)
    assert torch.equal(codes, torch.tensor([[-128, 127], [0, 0], [-128, 127]], dtype=torch.int8))
    assert torch.equal(steps.flatten(), torch.tensor([1., 1., 2.]))
    assert torch.equal(restored, x)
    step = kernel.output_step(torch.tensor([8191., 0.]), torch.tensor([0., 16384.]))
    assert torch.equal(step, torch.tensor([1., 2.]))
    assert torch.equal(kernel.from_records(kernel.records(step)), step)
    weights_s4 = torch.full((128, 128), -8, dtype=torch.int8)
    weights_s4[:, 1::2] = 7
    assert torch.all(kernel.pack_w(weights_s4) == 0x78)


def test_eval_windows_score_every_target_once():
    """Validate overlap and tail handling without loading a checkpoint."""
    evaluation = importlib.import_module('mslite_llm_quant.eval')
    ids = torch.arange(299078)
    targets = [window[first:] for window, first in evaluation.score_windows(ids)]
    assert len(targets) == 292
    assert torch.equal(torch.cat(targets), ids[1:])


def test_static_codes_and_output_granularity():
    """Apply a zero point after ties-to-even rounding and calibrate both signs jointly."""
    pytest.importorskip('triton')
    kernel = importlib.import_module('mslite_llm_quant.operators.kernel')
    x = torch.tensor([[-100., -0.75, -0.25], [0.25, 0.75, 100.]])
    codes, steps, restored = kernel.encode(x, torch.tensor(0.5), torch.tensor(3, dtype=torch.int32))
    assert codes.tolist() == [[-128, 1, 3], [3, 5, 127]]
    assert torch.equal(restored, (codes.float() - 3) * 0.5)
    assert steps.tolist() == [[0.5], [0.5]]
    pos, neg = torch.tensor([127., 0.]), torch.tensor([0., 256.])
    assert kernel.output_step(pos, neg, 'channel', 8).tolist() == [1., 2.]
    assert kernel.output_step(pos, neg, 'tensor', 8).tolist() == [2., 2.]
    with pytest.raises(ValueError):
        kernel.output_step(pos, neg, 'tensor', 1)


@pytest.mark.parametrize('zero', [0, -17, 63])
def test_static_s16_prefix_saturation(zero):
    """Check signed group saturation, prefix cancellation, RNE, peak bounds and masked tail rows."""
    pytest.importorskip('triton')
    if not torch.cuda.is_available():
        pytest.skip('requires CUDA')
    kernel = importlib.import_module('mslite_llm_quant.operators.kernel')
    w = torch.zeros((128, 384), dtype=torch.int8, device='cuda')
    w[:, ::128] = 1
    x = torch.full((17, 384), 0.5, device='cuda', dtype=torch.float16)
    x[-1].zero_()
    sw = torch.zeros((3, 128), device='cuda')
    # Input code minus zero point is 1, sw*sx/os = sw, and only one weight per group is nonzero.
    sw[:, :6] = torch.tensor([[24000, -24000, 40000, -40000, 2.5, -3.5],
                             [24000, -24000, -32768, 32768, 0, 0],
                             [-32000, 32000, 0, 0, 0, 0]], device='cuda')
    params = kernel.prepare(kernel.pack_w(w), sw, (0.5, zero), torch.full((128,), 0.5), None)
    high, low = kernel.peak_bounds(x, params)
    assert high[:6].tolist() == [24000, 16000, 20000, 16384, 1.25, 0]
    assert low[:6].tolist() == [16000, 24000, 16384, 20000, 0, 1.75]
    result = kernel.forward(x, params)
    assert result[:-1, :6].tolist() == [[383.5, -384, -0.5, -0.5, 1, -2]] * 16
    assert not result[-1].any()
