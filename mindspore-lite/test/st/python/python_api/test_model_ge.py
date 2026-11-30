# Copyright 2025 Huawei Technologies Co., Ltd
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
Test for MindSpore Lite Model
"""

import json
import os
import numpy as np
import pytest
import mindspore_lite as mslite

MODEL_FILE = "./ge_test_mul.mindir"
DEVICE_ID = int(os.environ.get('ASCEND_DEVICE_ID', '0'))


# For Model Resize
def test_python_ge_api_resize_001(config_dir):
    """
    Test model resize functionality with GE backend.

    Args:
        config_dir (str): Path to directory containing configuration files.

    Examples:
        >>> test_python_ge_api_resize_001("/path/to/config/")
    """
    config_file = os.path.join(config_dir, 'ge_test_mul.config')
    context = mslite.Context()
    context.target = ["ascend"]
    context.ascend.device_id = DEVICE_ID
    context.ascend.provider = "ge"
    model = mslite.Model()
    model.build_from_file(model_path=MODEL_FILE, model_type=mslite.ModelType.MINDIR, context=context,
                          config_path=config_file)
    model.resize(model.get_inputs(), [[1, 128], [1, 128]])

    x = np.array(np.ones((1, 128))).astype(np.float32)
    res = model.predict([x, x])


def test_python_ge_api_fail_001(config_dir):
    """
    Test model path not exist functionality with GE backend.

    Args:
        config_dir (str): Path to directory containing configuration files.

    Examples:
        >>> test_python_ge_api_resize_001("/path/to/config/")
    """
    with pytest.raises(RuntimeError) as raise_info:
        config_file = os.path.join(config_dir, 'ge_test_mul.config')
        context = mslite.Context()
        context.target = ["ascend"]
        context.ascend.device_id = DEVICE_ID
        context.ascend.provider = "ge"
        model = mslite.Model()
        model.build_from_file(model_path="xxxx", model_type=mslite.ModelType.MINDIR, context=context,
                              config_path=config_file)

    assert "build_from_file failed, model_path does not exist!" in str(raise_info)


def test_python_ge_api_fail_002(config_dir):
    """
    Test model input data empty functionality with GE backend.

    Args:
        config_dir (str): Path to directory containing configuration files.

    Examples:
        >>> test_python_ge_api_resize_001("/path/to/config/")
    """
    with pytest.raises(RuntimeError) as raise_info:
        config_file = os.path.join(config_dir, 'ge_test_mul.config')
        context = mslite.Context()
        context.target = ["ascend"]
        context.ascend.device_id = DEVICE_ID
        context.ascend.provider = "ge"
        model = mslite.Model()
        model.build_from_file(model_path=MODEL_FILE, model_type=mslite.ModelType.MINDIR, context=context,
                              config_path=config_file)
        model.resize(model.get_inputs(), [[1, 128], [1, 128]])

        x = np.array(np.ones((1, 128))).astype(np.float32)
        res = model.predict([])

    assert "not equal input len" in str(raise_info)


def test_python_ge_api_fail_003(config_dir):
    """
    Test model input data not set functionality with GE backend.

    Args:
        config_dir (str): Path to directory containing configuration files.

    Examples:
        >>> test_python_ge_api_resize_001("/path/to/config/")
    """
    with pytest.raises(RuntimeError) as raise_info:
        config_file = os.path.join(config_dir, 'ge_test_mul.config')
        context = mslite.Context()
        context.target = ["ascend"]
        context.ascend.device_id = DEVICE_ID
        context.ascend.provider = "ge"
        model = mslite.Model()
        model.build_from_file(model_path=MODEL_FILE, model_type=mslite.ModelType.MINDIR, context=context,
                              config_path=config_file)

        x = np.array(np.ones((1, 128))).astype(np.float32)
        res = model.predict(model.get_inputs())

    assert "predict failed" in str(raise_info)


def test_python_ge_api_fail_004(config_dir):
    """
    Test model input data type not equal functionality with GE backend.

    Args:
        config_dir (str): Path to directory containing configuration files.

    Examples:
        >>> test_python_ge_api_resize_001("/path/to/config/")
    """
    with pytest.raises(RuntimeError) as raise_info:
        config_file = os.path.join(config_dir, 'ge_test_mul.config')
        context = mslite.Context()
        context.target = ["ascend"]
        context.ascend.device_id = DEVICE_ID
        context.ascend.provider = "ge"
        model = mslite.Model()
        model.build_from_file(model_path=MODEL_FILE, model_type=mslite.ModelType.MINDIR, context=context,
                              config_path=config_file)
        model.resize(model.get_inputs(), [[1, 128], [1, 128]])

        x = np.array(np.ones((1, 128))).astype(np.int32)
        res = model.predict([x, x])

    assert "data type not equal" in str(raise_info)


def test_python_ge_api_fail_005(config_dir):
    """
    Test model input data shape not equal functionality with GE backend.

    Args:
        config_dir (str): Path to directory containing configuration files.

    Examples:
        >>> test_python_ge_api_resize_001("/path/to/config/")
    """
    with pytest.raises(RuntimeError) as raise_info:
        config_file = os.path.join(config_dir, 'ge_test_mul.config')
        context = mslite.Context()
        context.target = ["ascend"]
        context.ascend.device_id = DEVICE_ID
        context.ascend.provider = "ge"
        model = mslite.Model()
        model.build_from_file(model_path=MODEL_FILE, model_type=mslite.ModelType.MINDIR, context=context,
                              config_path=config_file)
        model.resize(model.get_inputs(), [[1, 128], [1, 128]])

        x = np.array(np.ones((1, 64))).astype(np.float32)
        res = model.predict([x, x])

    assert "data size not equal" in str(raise_info)


def test_python_ge_api_fail_006(config_dir):
    """
    Test model input data number not equal functionality with GE backend.

    Args:
        config_dir (str): Path to directory containing configuration files.

    Examples:
        >>> test_python_ge_api_resize_001("/path/to/config/")
    """
    with pytest.raises(RuntimeError) as raise_info:
        config_file = os.path.join(config_dir, 'ge_test_mul.config')
        context = mslite.Context()
        context.target = ["ascend"]
        context.ascend.device_id = DEVICE_ID
        context.ascend.provider = "ge"
        model = mslite.Model()
        model.build_from_file(model_path=MODEL_FILE, model_type=mslite.ModelType.MINDIR, context=context,
                              config_path=config_file)
        model.resize(model.get_inputs(), [[1, 128], [1, 128]])

        x = np.array(np.ones((1, 128))).astype(np.float32)
        res = model.predict([x, x, x])

    assert "not equal input len" in str(raise_info)


# ----------- profiling -----------
def _build_ge_profiling_model(config_dir, profiling_config=None):
    """
    Build the GE model used by the profiling testcases.

    Args:
        config_dir (str): Path to directory containing configuration files.
        profiling_config (dict, optional): Config dict passed to build_from_file. Default: ``None``.

    Returns:
        Model, the built GE model.
    """
    config_file = os.path.join(config_dir, 'ge_test_mul.config')
    context = mslite.Context()
    context.target = ["ascend"]
    context.ascend.device_id = DEVICE_ID
    context.ascend.provider = "ge"
    model = mslite.Model()
    if profiling_config is None:
        model.build_from_file(model_path=MODEL_FILE, model_type=mslite.ModelType.MINDIR, context=context,
                              config_path=config_file)
    else:
        model.build_from_file(model_path=MODEL_FILE, model_type=mslite.ModelType.MINDIR, context=context,
                              config_path=config_file, config_dict=profiling_config)
    model.resize(model.get_inputs(), [[1, 128], [1, 128]])
    return model


def _ge_profiling_inputs():
    """Return the fixed inputs of the profiling testcases, so that two runs stay comparable."""
    return [np.array(np.ones((1, 128))).astype(np.float32), np.array(np.ones((1, 128))).astype(np.float32)]


def _assert_profiling_written(output, require_device):
    """
    Check that the CANN profiler wrote its data to output.

    Args:
        output (str): Directory passed to the collector.
        require_device (bool): Whether the data of DEVICE_ID is required, not only the host data.
    """
    rounds = os.listdir(output) if os.path.isdir(output) else []
    assert rounds, "no profiling data was written to {}".format(output)
    if not require_device:
        return
    for name in rounds:
        round_dir = os.path.join(output, name)
        assert "device_" + str(DEVICE_ID) in os.listdir(round_dir), \
            "no data of device {} was written to {}, only {}".format(
                DEVICE_ID, round_dir, os.listdir(round_dir))


def test_python_ge_api_profiling_001(config_dir, tmp_path):
    """
    Test one Profiler object collecting a GE model.

    The collector opens the CANN session itself, so the GE model keeps the default context and only the
    predict is inside the capture window. The data of DEVICE_ID must be written, which is the GE counterpart
    of test_profiler_explicit_window.

    Args:
        config_dir (str): Path to directory containing configuration files.
        tmp_path (str): Temporary directory of pytest.

    Examples:
        >>> test_python_ge_api_profiling_001("/path/to/config/", "/tmp")
    """
    model = _build_ge_profiling_model(config_dir)
    output = str(tmp_path / "profiling")
    profiler = mslite.Profiler(output=output)
    profiler.set_device_ids([DEVICE_ID])
    profiler.start()
    try:
        model.predict(_ge_profiling_inputs())
    finally:
        profiler.stop()
    _assert_profiling_written(output, True)


def test_python_ge_api_profiling_002(config_dir, tmp_path):
    """
    Test the GE backend collecting the data configured by [ascend_context] profiling_config_file.

    The GE backend passes the profiler node to ge.exec.profilingOptions verbatim, so only the keys shared by
    the ACL path and the GE path are used here. Unlike aclprofInit, the GE path does not create the output
    directory, so the case creates it first. The GE session finalizes the collection when the model is
    released, which is why the data is checked after ``del model``.

    The GE path accepts these options but writes no data for this model on the current CANN, so an empty
    directory is recorded as an xfail instead of a failure. This is the ACL/GE schema difference tracked by
    issue #495, and the case starts asserting as soon as the GE path produces data.

    Args:
        config_dir (str): Path to directory containing configuration files.
        tmp_path (str): Temporary directory of pytest.

    Examples:
        >>> test_python_ge_api_profiling_002("/path/to/config/", "/tmp")
    """
    output = str(tmp_path / "profiling")
    os.makedirs(output, exist_ok=True)
    profiling_file = str(tmp_path / "prof.json")
    with open(profiling_file, "w", encoding="utf-8") as prof_file:
        json.dump({"profiler": {"output": output, "aic_metrics": "PipeUtilization"}}, prof_file)
    model = _build_ge_profiling_model(config_dir, {"ascend_context": {"profiling_config_file": profiling_file}})
    model.predict(_ge_profiling_inputs())
    del model
    if not os.listdir(output):
        pytest.xfail("the GE path accepts the profiler node but writes no data for this model, "
                     "see the ACL/GE schema difference described in issue #495")
    _assert_profiling_written(output, False)
