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
"""Host-side checks for the Kirin 9030 MatmulS16S4 materializer."""

import importlib

import numpy as np
import pytest

onnx = pytest.importorskip("onnx")
export_quant = importlib.import_module("utils.export_quant")


@pytest.mark.parametrize("k_dim,n_dim", [(768, 384), (2432, 768), (128, 16512)])
def test_minimind_signed_s4_pack_round_trip(k_dim, n_dim):
    """Validate minimind s16s4 pack"""
    rng = np.random.default_rng(k_dim + n_dim)
    result = export_quant.quantize_weight_s16s4_rtn128(rng.normal(0, 0.1, (k_dim, n_dim)).astype(np.float16))
    logical = result["weight_s4"].T
    packed = result["w"]
    assert packed.dtype == np.int8
    assert packed.shape == (n_dim, k_dim // 2)
    np.testing.assert_array_equal(export_quant.unpack_s16s4_nz(packed, k_dim, n_dim), logical)
    effective = (result["scales"].astype(np.float32) / 1024).astype(np.float16)
    records = result["w_scale"].view(np.float16).reshape(n_dim // 128, k_dim // 128, 128)
    restored = records.transpose(1, 0, 2).reshape(k_dim // 128, n_dim)
    np.testing.assert_array_equal(restored, effective)
    grouped = result["weight_s4"].astype(np.float64).reshape(n_dim, k_dim // 128, 128)
    expected_bias = (128 * (grouped * effective.T[..., None]).sum(axis=(1, 2))).astype(np.float16)
    np.testing.assert_array_equal(result["bias"], expected_bias)


def test_rtn128_materializer_shapes_and_fp16_records():
    """Validate materialized weights and FP16 scale records."""
    rng = np.random.default_rng(7)
    weight = rng.normal(0.0, 0.1, size=(768, 384)).astype(np.float16)
    result = export_quant.quantize_weight_s16s4_rtn128(weight)

    assert result["x_scale"].dtype == np.float16
    assert result["x_scale"].tolist() == [1024.0]
    assert result["w"].shape == (384, 384)
    assert result["bias"].shape == (384,)
    assert result["w_scale"].shape == (3, 6, 128, 2)

    records = result["w_scale"].view(np.float16).reshape(3, 6, 128)
    effective = records.transpose(1, 0, 2).reshape(6, 384)
    np.testing.assert_allclose(
        effective, (result["scales"].astype(np.float32) / 1024.0).astype(np.float16), rtol=0, atol=0
    )
    recovered = export_quant.unpack_s16s4_nz(result["w"], 768, 384).T
    np.testing.assert_array_equal(recovered, result["weight_s4"])


def test_zero_weight_is_deterministic_and_finite():
    """Verify all-zero weights produce finite and deterministic output."""
    result = export_quant.quantize_weight_s16s4_rtn128(
        np.zeros((768, 128), dtype=np.float16)
    )
    assert not np.any(result["w"])
    assert not np.any(result["bias"])
    assert not np.any(result["w_scale"].view(np.float16))


def test_s16s4_quant_config_is_group128():
    """Verify that S16S4 selects groups of 128 weights."""
    config = export_quant.QuantizationConfig("S16S4")
    assert config.is_quant
    assert config.bits == 4
    assert config.group_size == 128


def test_quant_node_has_five_input_abi_and_attrs():
    """Check the five-input S16S4 node contract."""
    weight = np.ones((768, 128), dtype=np.float16)
    initializer = onnx.numpy_helper.from_array(weight, "decoder.weight")
    matmul = onnx.helper.make_node(
        "MatMul", ["hidden", initializer.name], ["out"], name="decoder/MatMul"
    )
    nodes, initializers = export_quant.quant_node_s16s4(
        matmul, {initializer.name: initializer}, activation_scale=128.0
    )
    assert len(nodes) == 1
    node = next(node for node in nodes if node.op_type == "MsMatmulS16S4")
    assert node.input[0] == "hidden" and list(node.output) == ["out"]
    attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
    assert node.op_type == "MsMatmulS16S4"
    assert node.domain == "custom"
    assert len(node.input) == 5
    assert attrs == {"group_size": 128, "w_shape": [768, 128]}
    arrays = {init.name: onnx.numpy_helper.to_array(init) for init in initializers}
    assert arrays["decoder.weight_s16s4_x_scale"].tolist() == [128.0]
    assert arrays["decoder.weight_quant"].shape == (128, 384)
    assert arrays["decoder.weight_s16s4_w_scale"].shape == (1, 6, 128, 2)


@pytest.mark.parametrize("activation_scale", [16.0, 32.0, 128.0, 512.0, 1024.0])
def test_static_scale_updates_bias_and_fp16_scales_together(activation_scale):
    """Changing activation range preserves weights and compensation algebra."""
    weight = np.random.default_rng(37).normal(0, 0.1, (256, 128)).astype(np.float16)
    baseline = export_quant.quantize_weight_s16s4_rtn128(weight)
    result = export_quant.quantize_weight_s16s4_rtn128(weight, activation_scale)
    np.testing.assert_array_equal(result["w"], baseline["w"])
    np.testing.assert_array_equal(result["scales"], baseline["scales"])
    assert result["x_scale"].tolist() == [activation_scale]
    effective = result["w_scale"].view(np.float16).reshape(2, 128)
    expected_scales = (result["scales"].astype(np.float32) / activation_scale).astype(np.float16)
    np.testing.assert_array_equal(effective, expected_scales)
    logical = result["weight_s4"].reshape(128, 2, 128)
    scaled = logical.astype(np.float64) * effective.T.astype(np.float64)[..., None]
    expected = (128 * scaled.sum(axis=(1, 2))).astype(np.float16)
    np.testing.assert_array_equal(result["bias"], expected)


@pytest.mark.parametrize("scale", [0, -1, np.nan, np.inf, 65536, 1e-12, 1.0001])
def test_static_scale_rejects_invalid_fp16_values(scale):
    """Reject nonrepresentable or invalid static scales."""
    with pytest.raises(ValueError, match="activation scale"):
        export_quant.quantize_weight_s16s4_rtn128(np.ones((128, 128), np.float16), scale)


def test_static_scale_rejects_correction_bias_overflow():
    """A representable multiplier must also produce finite FP16 compensation."""
    with np.errstate(over="raise"), pytest.raises(ValueError, match="correction bias overflow"):
        export_quant.quantize_weight_s16s4_rtn128(np.ones((128, 128), np.float16), 0.125)


def test_fp16_subnormal_rounding_is_shared_with_bias():
    """A rounded effective scale must not leave the old FP32 correction bias."""
    weight = np.full((256, 128), 0.00123, dtype=np.float16)
    result = export_quant.quantize_weight_s16s4_rtn128(weight, 128.0)
    before = result["scales"].astype(np.float32) / 128.0
    effective = result["w_scale"].view(np.float16).reshape(2, 128).astype(np.float64)
    assert np.any(before != effective)
    grouped = result["weight_s4"].reshape(128, 2, 128).astype(np.float64)
    expected = (128 * (grouped * effective.T[..., None]).sum(axis=(1, 2))).astype(np.float16)
    stale = (128 * (grouped * before.T[..., None]).sum(axis=(1, 2))).astype(np.float16)
    np.testing.assert_array_equal(result["bias"], expected)
    assert np.any(result["bias"] != stale)
