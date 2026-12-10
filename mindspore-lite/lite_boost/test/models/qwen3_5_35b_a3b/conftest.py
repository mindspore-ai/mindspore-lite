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
"""Fixtures shared by the Qwen3.5-35B-A3B end-to-end tests.

The end-to-end cases need an fp16 Qwen3.5-35B-A3B checkpoint and two free
300IDUO dies, which the default CI image does not have. Both are command-line
options; the only environment variable this suite reads is the CI data root:

    --model-dir                              fp16 checkpoint directory;
                                             default: LITEBOOST_MODEL_ROOT/
                                             <model>/weights
    --allow-input-skip                       skip instead of fail on missing
                                             inputs (hand-runs only)
    --tp                                     parallel world size (default 2)
    --parallel-mode                          multi-card scheme; only tp is
                                             implemented by this adapter
    --device-ids / ASCEND_RT_VISIBLE_DEVICES cards handed to torchrun
    --text-file                              UTF-8 text whose first tokens
                                             seed every performance prompt;
                                             default: the train text beside
                                             the checkpoint (see below)

Performance cases print what they measure instead of enforcing a latency
threshold: the numbers are compared with the documented baseline by the job
that owns the hardware.

CI exports one base path (``LITEBOOST_MODEL_ROOT``) and the checkpoint is
looked up under the directory name of this suite, so no second path option is
needed:

    <root>/qwen3_5_35b_a3b/weights/                  HF fp16 checkpoint
    <root>/qwen3_5_35b_a3b/accuracy_reference.npz    fixture, same name per model
    <root>/qwen3_5_35b_a3b/wikitext2_train.txt       performance prompt text

The fixture and the prompt text are taken from the checkpoint's own tree: the
files next to the checkpoint directory (``weights``'s sibling), which is where
CI stages them. There is no fallback to a path inside the repository.
``--reference`` overrides the fixture location when the option is registered,
which ``run.sh`` has because it collects every model directory in one pytest
session; this file must not register it a second time, or collection of that
session aborts with "option names already added".

The fixture is optional. With one staged, the accuracy case runs only the
fused comparison (B). Without one, it first generates the reference on the NPU
(A, ``accuracy_runner.py --mode reference``) and then runs B, in two separate
torchrun processes; that keeps the unboosted and boosted paths in their own
runs instead of holding both models in one process. A missing checkpoint or
prompt text still fails the case: a model case that skipped validates nothing.
A hand-run without the checkpoint can ask for the old behaviour with
``--allow-input-skip``.

The performance prompt is the beginning of the prompt text, sliced to each
swept length, so no prompt repeats its own content; the README links the
WikiText-2 dataset the file comes from.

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
# The deployment is TP-2 on 300IDUO: one die cannot hold the 35.8 GB fp16 slice
# together with the static caches the decode graphs bind.
DEFAULT_TP = 2
DEFAULT_MODE = "tp"
# The adapter implements tensor parallelism only; CP would need sequence
# splitting inside the GDN state, which has no cheap rollback on this stack.
PARALLEL_MODES = ("tp",)
TORCHRUN_TIMEOUT_S = 3600

_HERE = os.path.dirname(os.path.abspath(__file__))
ACCURACY_RUNNER = os.path.join(_HERE, "accuracy_runner.py")
MODEL_KEY = os.path.basename(_HERE)
REFERENCE_NAME = "accuracy_reference.npz"
TEXT_NAME = "wikitext2_train.txt"
WEIGHTS_DIR = "weights"

MODE_MARKERS = frozenset({"accuracy", "perf"})


def pytest_addoption(parser):
    """Register the text the performance prompts are prefixes of."""
    parser.addoption("--text-file", action="store", default=None,
                     help="UTF-8 text whose first tokens seed every "
                          "performance prompt; default: "
                          f"{TEXT_NAME} beside the checkpoint")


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


def _text_beside(checkpoint):
    """Return where the performance prompt text lives beside the checkpoint."""
    path = os.path.normpath(checkpoint)
    if os.path.basename(path) == WEIGHTS_DIR:
        path = os.path.dirname(path)
    return os.path.join(path, TEXT_NAME)


def tp_size(config=None):
    """Return the configured parallel world size."""
    if config is None:
        return DEFAULT_TP
    return int(_option(config, "tp", str(DEFAULT_TP)))


def _parallel_mode(config=None):
    """Return the configured multi-card scheme (currently always ``tp``)."""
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
    """Return the fp16 checkpoint directory, or fail the calling test."""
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
def reference_path(request, pytestconfig):
    """Return the fixture to judge against, or None when none is staged.

    ``--reference`` wins when the option is registered (``run.sh`` collects
    this suite with the model suite that defines it); a standalone run of this
    directory takes the fixture beside the checkpoint.  An explicit override
    that does not exist is still an error, but an absent beside-the-checkpoint
    fixture is not: the accuracy case generates A first (see README).
    """
    override = _option(pytestconfig, "reference", None)
    if override:
        if not os.path.isfile(override):
            _missing(pytestconfig, f"reference fixture {override} not found")
        return override
    resolved_dir = request.getfixturevalue("model_dir")
    path = _reference_beside(resolved_dir)
    return path if os.path.isfile(path) else None


@pytest.fixture(scope="session")
def text_file(request, pytestconfig):
    """Return the text the performance prompts are prefixes of.

    ``--text-file`` wins; a standalone run takes the text beside the
    checkpoint, which is where CI stages it.
    """
    override = _option(pytestconfig, "text_file", None)
    if override:
        if not os.path.isfile(override):
            _missing(pytestconfig, f"prompt text {override} not found")
        return override
    resolved_dir = request.getfixturevalue("model_dir")
    path = _text_beside(resolved_dir)
    if not os.path.isfile(path):
        _missing(pytestconfig,
                 f"{TEXT_NAME} not found beside {resolved_dir}; download the "
                 f"WikiText-2 raw train split (link in README) or pass "
                 f"--text-file")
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
    """Return the multi-card scheme the runners must use."""
    return _parallel_mode(pytestconfig)
