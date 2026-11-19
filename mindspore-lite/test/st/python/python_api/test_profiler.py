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
Test for mindspore_lite.Profiler on Ascend.

The model is the same one used by test_acl_profiling.py; override it with the env
variable MSLITE_PROFILER_MODEL when running outside the ST data directory.
"""

import logging
import os

import numpy as np
import pytest
import mindspore_lite as mslite
from mindspore_lite import profiler as profiler_module

MODEL_FILE = os.environ.get("MSLITE_PROFILER_MODEL", "./sd1.5_unet.onnx_graph.mindir")
DEVICE_ID = int(os.environ.get('ASCEND_DEVICE_ID', '0'))
ROUNDS = 3


def _build_model():
    """Build the SD1.5 UNet model used by the profiling tests."""
    context = mslite.Context()
    context.target = ["ascend"]
    context.ascend.device_id = DEVICE_ID
    model = mslite.Model()
    model.build_from_file(model_path=MODEL_FILE, model_type=mslite.ModelType.MINDIR, context=context)
    model.resize(model.get_inputs(), [[2, 4, 96, 96], [1], [2, 77, 768]])
    return model


def _predict(model):
    """Run one inference so that the capture window has something to collect."""
    inputs = [np.random.rand(2, 4, 96, 96).astype(np.float32),
              np.random.rand(1).astype(np.float32),
              np.random.rand(2, 77, 768).astype(np.float32)]
    return model.predict(inputs)


def _assert_data_written(output, rounds):
    """Check that aclprof wrote one readable capture directory per cycle."""
    rounds_found = os.listdir(output)
    assert len(rounds_found) == rounds
    for name in rounds_found:
        prof_path = os.path.join(output, name)
        prof_file_list = os.listdir(prof_path)
        assert "device_" + str(DEVICE_ID) in prof_file_list
        assert "host" in prof_file_list


def test_profiler_param_check(tmp_path):
    """
    test Profiler parameter check

    The checks run before the CANN profiler library is loaded, so they do not need a device.
    """
    with pytest.raises(TypeError) as raise_info:
        mslite.Profiler(output=1)
    assert "output must be str" in str(raise_info.value)

    with pytest.raises(ValueError) as raise_info:
        mslite.Profiler(output=str(tmp_path), aic_metrics="Bad")
    assert "aic_metrics should be one of" in str(raise_info.value)

    with pytest.raises(ValueError) as raise_info:
        mslite.Profiler(output=str(tmp_path), profiler_level=9)
    assert "profiler_level should be one of" in str(raise_info.value)

    with pytest.raises(TypeError) as raise_info:
        mslite.Profiler(output=str(tmp_path), hccl="on")
    assert "hccl must be bool" in str(raise_info.value)


def test_profiler_explicit_window(tmp_path):
    """
    test Profiler without any profiling json file
    """
    model = _build_model()
    profiler = mslite.Profiler(output=str(tmp_path), aic_metrics="PipeUtilization", hccl=False)
    profiler.set_device_ids([DEVICE_ID])
    profiler.start()
    _predict(model)
    profiler.stop()
    _assert_data_written(str(tmp_path), 1)


def test_profiler_context_manager(tmp_path):
    """
    test Profiler used as a context manager
    """
    model = _build_model()
    profiler = mslite.Profiler(output=str(tmp_path))
    profiler.set_device_ids([DEVICE_ID])
    with profiler:
        _predict(model)
        assert profiler.output == os.path.realpath(str(tmp_path))
    _assert_data_written(str(tmp_path), 1)


def test_profiler_repeat_windows(tmp_path):
    """
    test Profiler opened and closed several times in one process

    The CANN profiler may append a new timestamped directory per cycle or reuse the existing one, so only the
    presence of readable data is asserted here.
    """
    model = _build_model()
    profiler = mslite.Profiler(output=str(tmp_path))
    profiler.set_device_ids([DEVICE_ID])
    for _ in range(ROUNDS):
        profiler.start()
        _predict(model)
        profiler.stop()
    assert os.listdir(str(tmp_path))
    assert any(os.path.isdir(os.path.join(str(tmp_path), name)) for name in os.listdir(str(tmp_path)))


def test_profiler_per_window_output(tmp_path):
    """
    test one capture window per output directory, the pattern the real inference flows use
    """
    model = _build_model()
    for index in range(ROUNDS):
        output = tmp_path / ("round_%d" % index)
        profiler = mslite.Profiler(output=str(output), aic_metrics="PipeUtilization")
        profiler.set_device_ids([DEVICE_ID])
        with profiler:
            _predict(model)
        _assert_data_written(str(output), 1)


def test_profiler_two_models_one_window(tmp_path):
    """
    test one capture window covering two models of the same process,
    which is the multi-model flow the json config cannot collect
    """
    encoder = _build_model()
    decoder = _build_model()
    profiler = mslite.Profiler(output=str(tmp_path))
    profiler.set_device_ids([DEVICE_ID])
    with profiler:
        _predict(encoder)
        _predict(decoder)
    _assert_data_written(str(tmp_path), 1)


class _FakeProfilerLib:
    """Minimal stand-in for libmsprofiler.so, so the mask logic and the error paths need no hardware."""

    # The attribute names must mirror the C symbols the Profiler calls.
    # pylint: disable=invalid-name

    def __init__(self):
        """Init the fake with every aclprof call succeeding."""
        self.ret = {}
        self.calls = []
        self.config_count = 0
        self.null_config = False
        self.config_devices = []

    def _record(self, name):
        """Record a call and return the configured status of that symbol."""
        self.calls.append(name)
        return self.ret.get(name, 0)

    def aclprofInit(self, *_args):
        """Fake aclprofInit."""
        return self._record("init")

    def aclprofCreateConfig(self, device_array, device_num, *_args):
        """Fake aclprofCreateConfig, returns a fresh handle unless null_config is set."""
        self._record("create")
        self.config_devices = [device_array[index] for index in range(device_num)]
        if self.null_config:
            return 0
        self.config_count += 1
        return self.config_count

    def aclprofStart(self, *_args):
        """Fake aclprofStart."""
        return self._record("start")

    def aclprofStop(self, *_args):
        """Fake aclprofStop."""
        return self._record("stop")

    def aclprofDestroyConfig(self, *_args):
        """Fake aclprofDestroyConfig."""
        return self._record("destroy")

    def aclprofFinalize(self):
        """Fake aclprofFinalize."""
        return self._record("finalize")


def _use_fake_lib(monkeypatch):
    """Swap the CANN profiler library for a fake and return it."""
    fake = _FakeProfilerLib()
    monkeypatch.setattr(profiler_module, "_load_profiler_lib", lambda: fake)
    return fake


@pytest.mark.parametrize("profiler_level, expected_mask", [(0, 0x003), (1, 0x007), (2, 0x107), (3, 0x19F)])
def test_profiler_level_mask(monkeypatch, tmp_path, profiler_level, expected_mask):
    """
    test that every profiler_level maps to the documented switch combination
    """
    _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path), profiler_level=profiler_level)
    assert profiler.mask == expected_mask


def test_profiler_ctor_switches(monkeypatch, tmp_path):
    """
    test that hccl and l2 add their bits on top of profiler_level
    """
    _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path), profiler_level=0, hccl=True, l2=True)
    # ACL_API | TASK_TIME | HCCL_TRACE | L2CACHE
    assert profiler.mask == 0x003 | 0x020 | 0x010


def test_profiler_set_mask_toggles(monkeypatch, tmp_path):
    """
    test that a switch can be turned off and on again, and that a repeated call is a no-op
    """
    _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path))  # profiler_level 1 == 0x007
    profiler.set_mask(aicore_metrics=False)
    assert profiler.mask == 0x003
    profiler.set_mask(aicore_metrics=True)
    assert profiler.mask == 0x007
    profiler.set_mask(aicore_metrics=True)  # already on, must not toggle it off
    assert profiler.mask == 0x007
    profiler.set_mask(runtime_api=True, task_time_l0=True, acl_api=False)
    # TASK_TIME | AICORE_METRICS | RUNTIME_API | TASK_TIME_L0, ACL_API cleared
    assert profiler.mask == 0x906


def test_profiler_set_mask_example_combo(monkeypatch, tmp_path):
    """
    test the switch combination the qwen3_8b example relies on
    """
    _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path), aic_metrics="PipeUtilization", profiler_level=0, hccl=True)
    profiler.set_mask(acl_api=False, task_time=True, aicore_metrics=True, task_time_l0=True)
    # TASK_TIME | AICORE_METRICS | HCCL_TRACE | TASK_TIME_L0 = 0x2 | 0x4 | 0x20 | 0x800
    assert profiler.mask == 0x826


def test_profiler_set_mask_rejects_bad_input(monkeypatch, tmp_path):
    """
    test that an invalid switch is rejected and leaves the mask untouched
    """
    _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path))  # 0x007
    with pytest.raises(ValueError) as raise_info:
        profiler.set_mask(hccl=True, not_a_switch=True)
    assert "switch not_a_switch is not supported" in str(raise_info.value)
    assert profiler.mask == 0x007  # 原子性：前面合法的 hccl 不能被应用
    with pytest.raises(TypeError) as raise_info:
        profiler.set_mask(hccl="on")
    assert "hccl must be bool" in str(raise_info.value)
    assert profiler.mask == 0x007


@pytest.mark.parametrize("device_ids, exc_type, message", [
    ("0", TypeError, "device_ids should be an int or a list/tuple of int"),
    (True, TypeError, "device_ids should be an int or a list/tuple of int"),
    ([0, "1"], TypeError, "device_ids element must be int"),
    ([0, True], TypeError, "device_ids element must be int"),
    ([], ValueError, "device_ids cannot be empty"),
    ((), ValueError, "device_ids cannot be empty"),
    ([0, -1], ValueError, "device_ids should be non-negative"),
])
def test_profiler_set_device_ids_invalid(monkeypatch, tmp_path, device_ids, exc_type, message):
    """
    test the device id validation, and that a rejected call keeps the value set before it
    """
    _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path))
    profiler.set_device_ids([2])
    with pytest.raises(exc_type) as raise_info:
        profiler.set_device_ids(device_ids)
    assert message in str(raise_info.value)
    assert profiler.device_ids == [2]


@pytest.mark.parametrize("device_ids, expected", [
    (0, [0]),
    (1, [1]),
    ([0, 1], [0, 1]),
    ((0, 1), [0, 1]),
    ([0, 1, 0], [0, 1]),
])
def test_profiler_set_device_ids_forms(monkeypatch, tmp_path, device_ids, expected):
    """
    test that a single id, a list and a tuple are accepted, that a repeated id is dropped once, and that the
    normalized list is what reaches aclprofCreateConfig
    """
    fake = _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path))
    profiler.set_device_ids(device_ids)
    assert profiler.device_ids == expected
    profiler.start()
    profiler.stop()
    assert fake.config_devices == expected


def test_profiler_rejects_bad_output(monkeypatch, tmp_path):
    """
    test that output must be a path the Profiler can use as a directory
    """
    _use_fake_lib(monkeypatch)
    occupied = tmp_path / "occupied"
    occupied.write_text("not a directory")
    with pytest.raises(ValueError) as raise_info:
        mslite.Profiler(output=str(occupied))
    assert "For Profiler, output" in str(raise_info.value)
    with pytest.raises(ValueError) as raise_info:
        mslite.Profiler(output=str(occupied / "child"))
    assert "For Profiler, output" in str(raise_info.value)


def test_profiler_library_not_found(monkeypatch, tmp_path):
    """
    test the message when no CANN profiler library can be loaded
    """
    monkeypatch.setattr(profiler_module, "_candidate_libs", lambda: iter(["/nonexistent/libmsprofiler.so"]))
    with pytest.raises(RuntimeError) as raise_info:
        mslite.Profiler(output=str(tmp_path))
    message = str(raise_info.value)
    assert "cannot load the CANN profiler library" in message
    assert "/nonexistent/libmsprofiler.so" in message


@pytest.mark.parametrize("stage, message", [
    ("init", "aclprofInit failed with ret"),
    ("start", "aclprofStart failed with ret"),
    ("stop", "aclprofStop failed with ret"),
    ("finalize", "aclprofFinalize failed with ret"),
])
def test_profiler_reports_aclprof_failure(monkeypatch, tmp_path, stage, message):
    """
    test that a failing aclprof call is reported with its return code and still
    releases the process-wide session marker
    """
    fake = _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path))
    fake.ret[stage] = 507033
    with pytest.raises(RuntimeError) as raise_info:
        profiler.start()
        profiler.stop()
    assert message in str(raise_info.value)
    assert "507033" in str(raise_info.value)
    fake.ret.clear()
    other = profiler_module.Profiler(output=str(tmp_path / "again"))
    other.start()
    other.stop()


def test_profiler_create_config_failure(monkeypatch, tmp_path):
    """
    test that a null aclprofConfig is reported and the Profiler stays usable
    """
    fake = _use_fake_lib(monkeypatch)
    fake.null_config = True
    profiler = mslite.Profiler(output=str(tmp_path))
    with pytest.raises(RuntimeError) as raise_info:
        profiler.start()
    assert "aclprofCreateConfig failed" in str(raise_info.value)
    fake.null_config = False
    profiler.start()
    profiler.stop()


def test_profiler_stop_without_window(monkeypatch, tmp_path, caplog):
    """
    test that stop() without an open window only warns and calls no aclprof API
    """
    fake = _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path))
    with caplog.at_level(logging.WARNING):
        profiler.stop()
    assert "without a capture window" in caplog.text
    assert not fake.calls


def test_profiler_closes_window_on_error(monkeypatch, tmp_path):
    """
    test that a failing with-block still closes the capture window and keeps the exception
    """
    fake = _use_fake_lib(monkeypatch)
    profiler = mslite.Profiler(output=str(tmp_path))
    with pytest.raises(ZeroDivisionError):
        with profiler:
            _ = 1 / 0
    assert fake.calls == ["init", "create", "start", "stop", "destroy", "finalize"]


def test_profiler_warns_without_device_data(monkeypatch, tmp_path, caplog):
    """
    test the warning when a session produced host data only, which usually means a wrong device id
    """
    _use_fake_lib(monkeypatch)
    empty_device = tmp_path / "no_device"
    os.makedirs(os.path.join(str(empty_device), "cycle", "host"))
    with caplog.at_level(logging.WARNING):
        profiler = mslite.Profiler(output=str(empty_device))
        profiler.start()
        profiler.stop()
    assert "no device-side data" in caplog.text

    caplog.clear()
    with_device = tmp_path / "with_device"
    os.makedirs(os.path.join(str(with_device), "cycle", "device_0"))
    os.makedirs(os.path.join(str(with_device), "cycle", "host"))
    with caplog.at_level(logging.WARNING):
        profiler = mslite.Profiler(output=str(with_device))
        profiler.start()
        profiler.stop()
    assert "no device-side data" not in caplog.text


def test_profiler_keeps_result(tmp_path):
    """
    test that collecting does not change the inference result
    """
    model = _build_model()
    inputs = [np.full((2, 4, 96, 96), 0.5, np.float32), np.full((1,), 0.5, np.float32),
              np.full((2, 77, 768), 0.5, np.float32)]
    baseline = [tensor.get_data_to_numpy().copy() for tensor in model.predict(inputs)]
    profiler = mslite.Profiler(output=str(tmp_path))
    profiler.set_device_ids([DEVICE_ID])
    with profiler:
        profiled = model.predict(inputs)
    assert len(baseline) == len(profiled)
    for expected, actual in zip(baseline, profiled):
        assert np.array_equal(expected, actual.get_data_to_numpy())


def test_profiler_releases_session_after_failed_stop(tmp_path, monkeypatch):
    """
    test that a failed finalize does not keep the process-wide session marker,
    which would make every later start() fail
    """
    fake = _use_fake_lib(monkeypatch)
    profiler = profiler_module.Profiler(output=str(tmp_path / "first"))
    profiler.start()
    fake.ret["finalize"] = 507033
    with pytest.raises(RuntimeError) as raise_info:
        profiler.stop()
    assert "aclprofFinalize failed" in str(raise_info.value)
    fake.ret.clear()
    # the marker was released, so another capture session can start again
    other = profiler_module.Profiler(output=str(tmp_path / "second"))
    other.start()
    other.stop()


def test_profiler_second_session_rejected(tmp_path):
    """
    test that a second live capture session is rejected with a readable error
    """
    with mslite.Profiler(output=str(tmp_path)) as profiler:
        assert profiler.mask > 0
        with pytest.raises(RuntimeError) as raise_info:
            mslite.Profiler(output=str(tmp_path.joinpath("second"))).start()
        assert "another profiling session is already running" in str(raise_info.value)
