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
"""Fixtures shared by the Qwen3.5-9B end-to-end tests.

The end-to-end cases need a bf16 Qwen3.5-9B checkpoint and free NPUs, which the
default CI image does not have. Both are command-line options; the only
environment variable this suite reads is the CI data root:

    --model-dir                              bf16 checkpoint directory;
                                             default: LITEBOOST_MODEL_ROOT/
                                             <model>/weights
    --allow-input-skip                       skip instead of fail on missing
                                             inputs (hand-runs only)
    --tp                                     parallel world size (default 1)
    --parallel-mode                          multi-card scheme, tp or cp
    --device-ids / ASCEND_RT_VISIBLE_DEVICES cards handed to torchrun
    --reference                              fixture to judge against; default:
                                             beside the checkpoint

Performance cases print what they measure instead of enforcing a latency
threshold: the numbers are compared with the documented baseline by the job
that owns the hardware.

CI exports one base path (``LITEBOOST_MODEL_ROOT``) and the checkpoint is
looked up under the directory name of this suite, so no second path option is
needed:

    <root>/qwen3_5_9b/weights/                  HF bf16 checkpoint
    <root>/qwen3_5_9b/accuracy_reference.npz    fixture, same name per model

Without ``--reference`` the fixture is taken from the checkpoint's own tree:
the file next to the checkpoint directory (``weights``'s sibling), which is
where CI stages it. There is no fallback to a path inside the repository. A
missing input fails the case:
a model case that skipped validates nothing, so a job that lost the checkpoint
or the fixture must not report a green build. A hand-run without the checkpoint
can ask for the old behaviour with ``--allow-input-skip``.

The cases share one module and are split by the suite-wide ``--mode`` option
(registered in ``test/conftest.py``): cases marked ``accuracy`` or ``perf`` are
deselected when the other mode is requested. Each mode has its own torchrun
entry next to this file -- ``accuracy_runner.py`` and ``perf_runner.py`` --
named after the ``--mode`` value they serve.
"""
import os
import subprocess
import sys

import pytest

MODEL_ROOT_ENV = "LITEBOOST_MODEL_ROOT"
DEFAULT_TP = 1
DEFAULT_MODE = "tp"
PARALLEL_MODES = ("tp", "cp")
TORCHRUN_TIMEOUT_S = 3600

_HERE = os.path.dirname(os.path.abspath(__file__))
ACCURACY_RUNNER = os.path.join(_HERE, "accuracy_runner.py")
MODEL_KEY = os.path.basename(_HERE)
REFERENCE_NAME = "accuracy_reference.npz"
WEIGHTS_DIR = "weights"

MODE_MARKERS = frozenset({"accuracy", "perf"})


def pytest_addoption(parser):
    """Register the fixture override used for a hand-run A/B."""
    parser.addoption("--reference", action="store", default=None,
                     help="reference npz to judge against (default: beside "
                          "the checkpoint, then this directory)")


def pytest_collection_modifyitems(config, items):
    """Deselect the cases that belong to the other ``--mode`` group."""
    mode = config.getoption("--mode", default="all")
    if mode == "all":
        return
    kept, deselected = [], []
    for item in items:
        marks = {marker.name for marker in item.iter_markers()}
        if mode in marks or not marks & MODE_MARKERS:
            kept.append(item)
        else:
            deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


def _option(config, option, default=None):
    """Return a command-line value, or ``default`` when it was not given."""
    value = config.getoption(option, default=None)
    return default if value is None or value == "" else value


def _missing(config, message):
    """Fail the calling case, unless the run explicitly allows skipping inputs."""
    if config.getoption("allow_input_skip", default=False):
        pytest.skip(message)
    pytest.fail(message, pytrace=False)


def _root_model_dir():
    """Return ``<LITEBOOST_MODEL_ROOT>/<model>/weights``, or None."""
    root = os.environ.get(MODEL_ROOT_ENV)
    if not root:
        return None
    return os.path.join(root, MODEL_KEY, WEIGHTS_DIR)


def _reference_beside(checkpoint):
    """Return where the fixture lives in the checkpoint's own tree."""
    path = os.path.normpath(checkpoint)
    if os.path.basename(path) == WEIGHTS_DIR:
        path = os.path.dirname(path)
    return os.path.join(path, REFERENCE_NAME)


def tp_size(config=None):
    """Return the configured parallel world size."""
    if config is None:
        return DEFAULT_TP
    return int(_option(config, "tp", str(DEFAULT_TP)))


def _parallel_mode(config=None):
    """Return the configured multi-card scheme (``tp`` or ``cp``)."""
    if config is None:
        return DEFAULT_MODE
    mode = _option(config, "parallel_mode", DEFAULT_MODE)
    if mode not in PARALLEL_MODES:
        raise ValueError(f"--parallel-mode must be one of {PARALLEL_MODES}, "
                         f"got {mode!r}")
    return mode


def run_torchrun(entry: str, args, world_size: int, timeout: int = TORCHRUN_TIMEOUT_S):
    """Launch ``entry`` with torchrun and return its stdout (raises on failure)."""
    cmd = [sys.executable, "-m", "torch.distributed.run",
           f"--nproc_per_node={world_size}", entry, *args]
    env = dict(os.environ)
    env.setdefault("ASCEND_RT_VISIBLE_DEVICES",
                   ",".join(str(i) for i in range(world_size)))
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          timeout=timeout, env=env, check=False)
    if proc.returncode != 0:
        tail_out, tail_err = proc.stdout[-4000:], proc.stderr[-4000:]
        raise AssertionError(
            f"torchrun failed (exit {proc.returncode})\n--- stdout ---\n"
            f"{tail_out}\n--- stderr ---\n{tail_err}")
    return proc.stdout


@pytest.fixture(scope="session")
def model_dir(pytestconfig):
    """Return the bf16 checkpoint directory, or skip the calling test."""
    path = pytestconfig.getoption("model_dir", default=None)
    if not path:
        path = _root_model_dir()
    if not path or not os.path.isdir(path):
        _missing(pytestconfig,
                 f"checkpoint not found; pass --model-dir or set "
                 f"{MODEL_ROOT_ENV} (expects "
                 f"{MODEL_KEY}/{WEIGHTS_DIR} below it)")
    return path


@pytest.fixture(scope="session")
def reference_path(model_dir, pytestconfig):  # pylint: disable=redefined-outer-name
    """Return the fixture to judge against.

    ``--reference`` wins, so a hand-run can point the same cases at a fixture
    generated for another prompt or image; without it, the fixture beside the
    checkpoint.
    """
    override = _option(pytestconfig, "reference", None)
    if override:
        if not os.path.isfile(override):
            _missing(pytestconfig, f"reference fixture {override} not found")
        return override
    path = _reference_beside(model_dir)
    if not os.path.isfile(path):
        _missing(pytestconfig,
                 f"{REFERENCE_NAME} not found beside {model_dir}; pass "
                 f"--reference or generate it with accuracy_runner.py "
                 f"--mode reference (see README)")
    return path


@pytest.fixture(scope="session")
def parallel_size(pytestconfig):
    """Return the parallel world size after checking enough cards are visible."""
    world = tp_size(pytestconfig)
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    if visible and len(visible.split(",")) < world:
        _missing(pytestconfig,
                 f"TP={world} needs {world} cards in "
                 f"ASCEND_RT_VISIBLE_DEVICES (got {visible})")
    return world


@pytest.fixture(scope="session")
def parallel_mode(pytestconfig):
    """Return the multi-card scheme (``tp``/``cp``) the runners must use."""
    return _parallel_mode(pytestconfig)
