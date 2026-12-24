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
"""NPU-free unit tests for the shared ``liteboost_ci`` pytest harness."""
import os
import signal
import subprocess
from types import SimpleNamespace

import pytest

import liteboost_ci

pytestmark = [pytest.mark.L0, pytest.mark.ascend_a2]


def _mark(name):
    """Build a marker stand-in carrying only the name used by the harness."""
    return SimpleNamespace(name=name)


def _item(directory, marks=(), fspath_only=False):
    """Build a collected-item stand-in backed by ``path`` or ``fspath``."""
    path = os.path.join(os.sep, "models", directory, "test_example.py")

    def iter_markers():
        return iter([_mark(name) for name in marks])

    attrs = {"iter_markers": iter_markers}
    attrs["fspath" if fspath_only else "path"] = path
    return SimpleNamespace(**attrs)


def _config(options=None):
    """Build a pytest config stand-in exposing options and a hook recorder."""
    options = options or {}
    hook = SimpleNamespace(deselected=[])

    def deselect(items):
        hook.deselected.extend(items)

    def getoption(name, default=None):
        return options.get(name, default)

    hook.pytest_deselected = deselect
    return SimpleNamespace(options=options, hook=hook, getoption=getoption)


def _demo_spec():
    """Return a small suite table for resolve_parallel tests."""
    return liteboost_ci.SuiteSpec(
        "demo", "tp", 1, {"tp": (1, 2), "cp": (2,)})


class _FakePopen:
    """Stand-in for ``subprocess.Popen`` with a configurable timeout."""

    def __init__(self, returncode=0, timed_out=False,
                 output=("stdout", "stderr")):
        self.pid = 4321
        self.returncode = returncode
        self.timed_out = timed_out
        self.output = output
        self.communicate_calls = 0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        del exc_type, exc_value, traceback
        self.closed = True
        return False

    def communicate(self, timeout=None):
        """Return configured output, or time out on the first call."""
        self.communicate_calls += 1
        if self.timed_out and self.communicate_calls == 1:
            raise subprocess.TimeoutExpired(cmd="torchrun", timeout=timeout)
        return self.output


def _capture_torchrun_env(monkeypatch, **run_kwargs):
    """Run torchrun with a fake Popen and return the captured launch kwargs."""
    captured = {}

    def fake_popen(cmd, **kwargs):
        """Record the launch arguments instead of spawning a child."""
        captured["cmd"] = cmd
        captured.update(kwargs)
        return _FakePopen()

    monkeypatch.setattr(liteboost_ci.subprocess, "Popen", fake_popen)
    liteboost_ci.run_torchrun("entry.py", [], **run_kwargs)
    return captured


def test_resolve_parallel_accepts_defaults_and_overrides():
    """resolve_parallel fills suite defaults and accepts valid overrides."""
    spec = _demo_spec()
    assert liteboost_ci.resolve_parallel(spec, None, None) == \
        liteboost_ci.ParallelConfig(1, "tp")
    assert liteboost_ci.resolve_parallel(spec, 2, "cp") == \
        liteboost_ci.ParallelConfig(2, "cp")
    assert liteboost_ci.resolve_parallel(spec, "2", None) == \
        liteboost_ci.ParallelConfig(2, "tp")


def test_resolve_parallel_rejects_bad_scheme_or_world():
    """resolve_parallel rejects unknown schemes and unsupported worlds."""
    spec = _demo_spec()
    with pytest.raises(pytest.UsageError, match="unknown parallel scheme"):
        liteboost_ci.resolve_parallel(spec, None, "dp")
    with pytest.raises(pytest.UsageError, match="runs at world size"):
        liteboost_ci.resolve_parallel(spec, 1, "cp")
    with pytest.raises(pytest.UsageError, match="runs at world size"):
        liteboost_ci.resolve_parallel(spec, 4, "tp")


def test_suite_for_reads_path_and_fspath():
    """suite_for resolves the suite on pytest 7 ``path`` and pytest 6 ``fspath``."""
    assert liteboost_ci.suite_for(_item("qwen3_5_9b")).key == "qwen3_5_9b"
    assert liteboost_ci.suite_for(
        _item("qwen3_5_9b", fspath_only=True)).key == "qwen3_5_9b"
    with pytest.raises(pytest.UsageError, match="not inside"):
        liteboost_ci.suite_for(SimpleNamespace())


def test_reject_shared_options_needs_two_suites(monkeypatch):
    """Shared options are accepted for one suite and rejected across two."""
    monkeypatch.setitem(liteboost_ci.SUITES, "demo", _demo_spec())
    items = [_item("qwen3_5_9b"), _item("demo", fspath_only=True)]
    with pytest.raises(pytest.UsageError, match="--tp"):
        liteboost_ci.pytest_collection_modifyitems(
            _config({"mode": "all", "tp": 2}), items)
    liteboost_ci.pytest_collection_modifyitems(
        _config({"mode": "all"}), items)
    liteboost_ci.pytest_collection_modifyitems(
        _config({"mode": "all", "tp": 2}), [items[0]])


def test_deselect_other_mode_filters_cases():
    """--mode keeps matching and unmarked cases and deselects the other kind."""
    accuracy = _item("qwen3_5_9b", ("accuracy",))
    perf = _item("qwen3_5_9b", ("perf",))
    plain = _item("qwen3_5_9b", ("L0",))
    items = [accuracy, perf, plain]
    config = _config({"mode": "accuracy"})
    liteboost_ci.pytest_collection_modifyitems(config, items)
    assert items == [accuracy, plain]
    assert config.hook.deselected == [perf]

    all_items = [accuracy, perf, plain]
    liteboost_ci.pytest_collection_modifyitems(
        _config({"mode": "all"}), all_items)
    assert all_items == [accuracy, perf, plain]


def test_torchrun_env_deterministic_default(monkeypatch):
    """Accuracy runs default HCCL_DETERMINISTIC and slice visible cards."""
    monkeypatch.delenv("HCCL_DETERMINISTIC", raising=False)
    monkeypatch.delenv("TORCH_NPU_DEVICE_CAPABILITY", raising=False)
    monkeypatch.setenv(liteboost_ci.DEVICE_ENV, "4,5,6")
    env = _capture_torchrun_env(monkeypatch, world_size=2)["env"]
    assert env["HCCL_DETERMINISTIC"] == "true"
    assert env["TORCH_NPU_DEVICE_CAPABILITY"] == "8.0"
    assert env[liteboost_ci.DEVICE_ENV] == "4,5"


def test_torchrun_env_opt_out_and_override(monkeypatch):
    """deterministic=False leaves HCCL unset; extra_env still overrides."""
    monkeypatch.delenv(liteboost_ci.DEVICE_ENV, raising=False)
    monkeypatch.delenv("HCCL_DETERMINISTIC", raising=False)
    env = _capture_torchrun_env(
        monkeypatch, world_size=1, deterministic=False)["env"]
    assert "HCCL_DETERMINISTIC" not in env
    env = _capture_torchrun_env(
        monkeypatch, world_size=1,
        extra_env={"HCCL_DETERMINISTIC": "0"})["env"]
    assert env["HCCL_DETERMINISTIC"] == "0"


def test_torchrun_env_defaults_visible_cards(monkeypatch):
    """Without visible cards, world_size maps to consecutive card ids."""
    monkeypatch.delenv(liteboost_ci.DEVICE_ENV, raising=False)
    env = _capture_torchrun_env(monkeypatch, world_size=2)["env"]
    assert env[liteboost_ci.DEVICE_ENV] == "0,1"


def test_torchrun_env_rejects_short_card_list(monkeypatch):
    """A visible-card list shorter than world size fails before launching."""
    monkeypatch.setenv(liteboost_ci.DEVICE_ENV, "4")
    captured = None
    with pytest.raises(ValueError, match="needs 2 cards"):
        captured = _capture_torchrun_env(monkeypatch, world_size=2)
    assert captured is None


def test_torchrun_returns_child_output(monkeypatch):
    """A successful child run returns its stdout."""
    monkeypatch.delenv(liteboost_ci.DEVICE_ENV, raising=False)
    proc = _FakePopen(returncode=0, output=("hello\n", ""))

    def fake_popen(cmd, **kwargs):
        """Return the prepared process for the single launch."""
        assert cmd[0] == liteboost_ci.sys.executable
        assert kwargs["start_new_session"] is True
        return proc

    monkeypatch.setattr(liteboost_ci.subprocess, "Popen", fake_popen)
    assert liteboost_ci.run_torchrun("entry.py", [], 1) == "hello\n"


def test_torchrun_timeout_kills_process_group(monkeypatch):
    """A timeout kills the whole child process group and reports output."""
    monkeypatch.delenv(liteboost_ci.DEVICE_ENV, raising=False)
    monkeypatch.delenv("HCCL_DETERMINISTIC", raising=False)
    proc = _FakePopen(returncode=-9, timed_out=True)
    launched = {}

    def fake_popen(cmd, **kwargs):
        """Record the launch arguments and return the timing-out child."""
        launched["cmd"] = cmd
        launched.update(kwargs)
        return proc

    killed = []
    monkeypatch.setattr(liteboost_ci.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        liteboost_ci.os, "killpg",
        lambda pid, sig: killed.append((pid, sig)))
    with pytest.raises(AssertionError, match="timed out after 5s"):
        liteboost_ci.run_torchrun("entry.py", [], 1, timeout=5)
    assert killed == [(4321, signal.SIGKILL)]
    assert launched["start_new_session"] is True
    assert proc.communicate_calls == 2


def test_torchrun_retries_port_conflict_with_new_port(monkeypatch):
    """A port-conflict failure is retried once with a fresh master port."""
    monkeypatch.delenv(liteboost_ci.DEVICE_ENV, raising=False)
    monkeypatch.delenv("HCCL_DETERMINISTIC", raising=False)
    ports = iter([1111, 2222])
    monkeypatch.setattr(liteboost_ci, "_free_port", lambda: next(ports))
    procs = iter([
        _FakePopen(returncode=1, output=("", "Address already in use")),
        _FakePopen(returncode=0, output=("ok", "")),
    ])
    launches = []

    def fake_popen(cmd, **kwargs):
        """Record each launch and return the next prepared process."""
        launches.append((cmd, kwargs))
        return next(procs)

    monkeypatch.setattr(liteboost_ci.subprocess, "Popen", fake_popen)
    assert liteboost_ci.run_torchrun("entry.py", [], 1) == "ok"
    assert len(launches) == 2
    assert "--master_port=1111" in launches[0][0]
    assert "--master_port=2222" in launches[1][0]


def test_torchrun_does_not_retry_other_failures(monkeypatch):
    """A non-port failure is raised without a second launch."""
    monkeypatch.delenv(liteboost_ci.DEVICE_ENV, raising=False)
    monkeypatch.delenv("HCCL_DETERMINISTIC", raising=False)
    proc = _FakePopen(returncode=2, output=("out", "boom"))
    launches = []

    def fake_popen(cmd, **kwargs):
        """Record the single launch and return the failing process."""
        launches.append((cmd, kwargs))
        return proc

    monkeypatch.setattr(liteboost_ci.subprocess, "Popen", fake_popen)
    with pytest.raises(AssertionError, match="exit 2"):
        liteboost_ci.run_torchrun("entry.py", [], 1)
    assert len(launches) == 1
