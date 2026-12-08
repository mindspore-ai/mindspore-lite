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
"""
Test for MindSpore Lite ascend_context.enable_weight_prefetch (Cmo weight prefetch).

The switch is consumed by the ACL flow: converter_lite reads the config file and
inserts the Cmo ops while converting the model, so the converter INFO logs are
used as the observation point.
"""

import os
import subprocess

import pytest
import mindspore_lite as mslite
import numpy as np

pytestmark = pytest.mark.backend("mslite_large_model_inference_arm_ascend910B")

MODEL_FILE = "single_matmul_model.onnx"
CONFIG_SECTION = "[ascend_context]\nenable_weight_prefetch={}\n"
INSERT_LOG = "Insert Cmo op"
SKIP_LOG = "Skip inserting Cmo for weight prefetch"
INVALID_VALUE_LOG = 'only "on" or "off" is supported'


def _write_config(work_dir, value=None):
    """Write a config file with enable_weight_prefetch, return empty path when value is None."""
    if value is None:
        return ""
    config_path = os.path.join(work_dir, "weight_prefetch.config")
    with open(config_path, "w", encoding="utf-8") as file_handle:
        file_handle.write(CONFIG_SECTION.format(value))
    return config_path


def _run_converter(so_path, mindir_dir, work_dir, config_path=""):
    """Convert the matmul model with the ACL flow, return the MindIR path and converter output."""
    converter_lite = os.path.join(so_path, "tools/converter/converter/converter_lite")
    model_path = os.path.join(mindir_dir, MODEL_FILE)
    output_path = os.path.join(work_dir, "single_matmul_model")
    custom_env = os.environ.copy()
    custom_env["GLOG_v"] = "1"
    cmd_list = [
        converter_lite,
        "--modelFile=" + model_path,
        "--fmk=ONNX",
        "--optimize=ascend_oriented",
        "--inputShape=input:1,4",
        "--saveType=MINDIR",
        "--outputFile=" + output_path,
    ]
    if config_path:
        cmd_list.append("--configFile=" + config_path)
    result = subprocess.run(cmd_list, shell=False, capture_output=True, text=True, check=False,
                            env=custom_env)
    output = result.stdout + result.stderr
    if result.returncode != 0:
        raise RuntimeError("model convert failed, return code: {}, output:\n{}".format(
            result.returncode, output))
    mindir_path = output_path + ".mindir"
    if not os.path.exists(mindir_path):
        raise RuntimeError("model convert failed, {} not found, output:\n{}".format(mindir_path, output))
    return mindir_path, output


def _run_benchmark(so_path, model_path):
    """Run benchmark on the default ACL backend and return its stdout and stderr."""
    custom_env = os.environ.copy()
    custom_env.pop("ASCEND_BACK_POLICY", None)
    cmd_list = [
        os.path.join(so_path, "tools/benchmark/benchmark"),
        "--modelFile=" + model_path,
        "--modelType=MindIR",
        "--device=Ascend",
        "--loopCount=1",
    ]
    result = subprocess.run(cmd_list, shell=False, capture_output=True, text=True, check=False,
                            env=custom_env)
    output = result.stdout + result.stderr
    if result.returncode != 0:
        raise RuntimeError("benchmark run failed, return code: {}, output:\n{}".format(
            result.returncode, output))
    return output


def _predict(model_path, device_id):
    """Build the model on Ascend, run it with a fixed input and return the output as numpy."""
    os.environ.pop("ASCEND_BACK_POLICY", None)
    context = mslite.Context()
    context.target = ["ascend"]
    context.ascend.device_id = device_id
    model = mslite.Model()
    model.build_from_file(model_path=model_path, model_type=mslite.ModelType.MINDIR, context=context)
    input_data = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)
    outputs = model.predict([mslite.Tensor(input_data)])
    return outputs[0].get_data_to_numpy()


def test_weight_prefetch_01_enable(mindir_dir, so_path, tmp_path, device_id):
    """
    enable_weight_prefetch=on inserts one Cmo op for the matmul, the model runs, and the
    prefetch does not change the inference result.
    """
    enabled_dir = os.path.join(str(tmp_path), "enabled")
    disabled_dir = os.path.join(str(tmp_path), "disabled")
    os.makedirs(enabled_dir)
    os.makedirs(disabled_dir)
    config_path = _write_config(enabled_dir, "on")
    model_path, output = _run_converter(so_path, mindir_dir, enabled_dir, config_path)
    assert INSERT_LOG in output
    assert SKIP_LOG not in output
    benchmark_output = _run_benchmark(so_path, model_path)
    assert "Run Benchmark" in benchmark_output
    # Precision guard: the Cmo inserted for weight prefetch must not alter the inference result.
    ref_model_path, _ = _run_converter(so_path, mindir_dir, disabled_dir, _write_config(disabled_dir, "off"))
    prefetch_output = _predict(model_path, device_id[0])
    reference_output = _predict(ref_model_path, device_id[0])
    assert prefetch_output.shape == reference_output.shape
    np.testing.assert_allclose(prefetch_output, reference_output, rtol=1e-5, atol=1e-5)


def test_weight_prefetch_02_disable(mindir_dir, so_path, tmp_path):
    """
    enable_weight_prefetch=off keeps the graph unchanged.
    """
    config_path = _write_config(str(tmp_path), "off")
    _, output = _run_converter(so_path, mindir_dir, str(tmp_path), config_path)
    assert SKIP_LOG in output
    assert INSERT_LOG not in output


def test_weight_prefetch_03_default(mindir_dir, so_path, tmp_path):
    """
    Without the config option the feature is disabled by default.
    """
    _, output = _run_converter(so_path, mindir_dir, str(tmp_path))
    assert SKIP_LOG in output
    assert INSERT_LOG not in output


@pytest.mark.parametrize("value", ["true", "1", "enable", "ON"])
def test_weight_prefetch_04_invalid_value(mindir_dir, so_path, tmp_path, value):
    """
    Only on/off are accepted, any other value fails the conversion with a clear message.
    """
    config_path = _write_config(str(tmp_path), value)
    with pytest.raises(RuntimeError) as exc_info:
        _run_converter(so_path, mindir_dir, str(tmp_path), config_path)
    assert INVALID_VALUE_LOG in str(exc_info.value)
