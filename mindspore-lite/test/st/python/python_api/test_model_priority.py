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
Test for the ascend_context ge.priority option of the ascend_acl backend.

The option is parsed into a non-negative int32 and applied as
ACL_MDL_PRIORITY_INT32 when the model is loaded through aclmdlLoadWithConfig.
"""

import ctypes
import os
import subprocess
import sys

import ml_dtypes
import numpy as np
import pytest

import mindspore_lite as mslite

MODEL_FILE = "./matmul_bf16.onnx.mindir"
DEVICE_ID = int(os.environ.get('ASCEND_DEVICE_ID', '0'))
INPUT_SHAPES = ((2, 4), (4, 3))

_PRIORITY_BUILD_SCRIPT = """
import os
import sys

import mindspore_lite as mslite

model_file, priority = sys.argv[1], sys.argv[2]
context = mslite.Context()
context.target = ["ascend"]
context.ascend.device_id = int(os.environ.get("ASCEND_DEVICE_ID", "0"))
model = mslite.Model()
model.build_from_file(model_file, mslite.ModelType.MINDIR, context,
                      config_dict={"ascend_context": {"ge.priority": priority}})
"""


def _create_context():
    context = mslite.Context()
    context.target = ["ascend"]
    context.ascend.device_id = DEVICE_ID
    return context


def _build_model(model_path, config_dict=None):
    model = mslite.Model()
    model.build_from_file(model_path, mslite.ModelType.MINDIR, _create_context(),
                          config_dict=config_dict)
    return model


def _predict_acl(config_dict=None):
    rng = np.random.default_rng(0)
    inputs_data = [rng.random(shape).astype(ml_dtypes.bfloat16) for shape in INPUT_SHAPES]
    model = _build_model(MODEL_FILE, config_dict=config_dict)
    inputs = model.get_inputs()
    for tensor, data in zip(inputs, inputs_data):
        tensor.set_data_from_numpy(data)
    return model.predict(inputs)[0].get_data_to_numpy()


def _read_captured_stderr(capfd):
    """
    MS_LOG is backed by MindSpore glog, which writes to stderr. Flush the C
    streams first so the freshly written log is visible to pytest.
    """
    ctypes.CDLL(None).fflush(None)
    return capfd.readouterr().err


def _build_with_priority_in_subprocess(priority):
    """
    The default log level is WARNING, so the INFO priority log is only emitted
    when GLOG_v=1 is set before the log adapter is initialized. Run the build in
    a fresh process to make sure this setting is not affected by other test
    modules that already loaded mindspore_lite.
    """
    env = dict(os.environ, GLOG_v="1")
    return subprocess.run([sys.executable, "-c", _PRIORITY_BUILD_SCRIPT, MODEL_FILE, priority],
                          capture_output=True, text=True, check=False, env=env, shell=False)


@pytest.mark.parametrize("priority", ("0", "1"))
def test_acl_priority_keeps_result(priority):
    """
    A valid priority must load the model through aclmdlLoadWithConfig without
    changing the inference result, and the INFO log must confirm it was applied.
    """
    expected = _predict_acl()
    actual = _predict_acl(config_dict={"ascend_context": {"ge.priority": priority}})
    assert np.array_equal(actual, expected)
    result = _build_with_priority_in_subprocess(priority)
    assert result.returncode == 0, result.stderr
    assert f"Set model priority to {priority}" in result.stderr


@pytest.mark.parametrize("priority", ("-1", "8", "abc", "1.5", "999999999999", ""))
def test_acl_priority_invalid_value(priority):
    """
    A negative, greater than 7, non-numeric or out-of-int32-range priority must
    fail the build.
    """
    with pytest.raises(RuntimeError):
        _predict_acl(config_dict={"ascend_context": {"ge.priority": priority}})


@pytest.mark.parametrize("inner_option", (
    {"inner_sharing_workspace": "true"},
    {"inner_calc_workspace_size": "true"},
    {"inner_pids": "1"},
    {"bundle_model": "true"},
    {"inner_sharable_handle": "1"},
))
def test_acl_priority_rejected_on_unsupported_load_path(inner_option, capfd):
    """
    The bundle model, multi-process weight sharing and shared memory paths load
    the model without aclmdlLoadWithConfig, so they cannot apply the priority and
    must fail explicitly instead of ignoring it.
    """
    config_dict = {"ascend_context": {"ge.priority": "1"}, "inner_common": inner_option}
    with pytest.raises(RuntimeError):
        _predict_acl(config_dict=config_dict)
    captured_err = _read_captured_stderr(capfd)
    assert ("The model priority is not supported on the bundle model, multi-process weight sharing "
            "or shared memory load path.") in captured_err
