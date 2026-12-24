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
"""Shared pytest harness for every lite_boost model suite.

Every model directory under ``test/models/`` describes itself once in
``SUITES`` and then gets the same options, fixtures and torchrun wrapper. The
suite is resolved from the test module's directory name, so one pytest run can
carry several models without either of them having a ``conftest.py`` of its
own: pytest imports every ``conftest.py`` under the bare module name
``conftest``, and two model directories doing that silently shadow each other
(the 30B suite stopped collecting when the 9B conftest grew an option). One
registered harness removes that class of failure.

Inputs are command-line options, never exports:

    --model-dir   checkpoint directory (lives per suite, so a hand-run names it)
    --reference   fixture npz to judge against
    --tp          parallel world size
    --parallel-mode  parallel scheme (suite-specific name)
    --device-ids  cards handed to torchrun (also sets the visible-card list)
    --allow-input-skip  skip instead of fail on missing inputs (hand-runs only)

CI keeps one tree per model below ``LITEBOOST_MODEL_ROOT`` and passes none of
the path options:

    <root>/<model>/weights/
    <root>/<model>/accuracy_reference.npz

A missing input fails the calling case by default: a model case that silently
skips validates nothing, and a green build with every case skipped is exactly
how a misconfigured CI job escapes notice. ``--allow-input-skip`` restores the
old skip behaviour for hand-runs.

The three single-value options (``--model-dir``, ``--reference``, ``--tp``,
``--parallel-mode``) only make sense when one suite is selected; a run that
picks cases from two models and still passes them is rejected with
``UsageError`` rather than silently feeding one model's value to the other.

Case levels: cases are marked ``L0`` or ``L1`` and selected by CI's ``-m``
expression; ``--mode accuracy|perf`` only splits the two kinds inside a model.
``L0`` is the PR gate (one cheap accuracy case per model in its mainstream
deployment shape), ``L1`` is the nightly gate (every implemented parallel
scheme, still accuracy only). Performance cases stay out of both levels: their
numbers are compared with the documented baseline by the job that owns the
hardware.
"""
import os
import signal
import socket
import subprocess
import sys
from typing import NamedTuple

import pytest

MODEL_ROOT_ENV = "LITEBOOST_MODEL_ROOT"
DEVICE_ENV = "ASCEND_RT_VISIBLE_DEVICES"
WEIGHTS_DIR = "weights"
REFERENCE_NAME = "accuracy_reference.npz"
TORCHRUN_TIMEOUT_S = 7200
PORT_CONFLICT_MARKERS = (
    "Address already in use",
    "address already in use",
    "EADDRINUSE",
    "Failed to bind",
    "failed to bind",
)
MODE_CHOICES = ("all", "accuracy", "perf")
MODE_MARKERS = frozenset({"accuracy", "perf"})
# Options that carry one value for the whole run; two suites in one run would
# have to share it, which is never what the caller means.
SHARED_OPTIONS = ("model_dir", "reference", "tp", "parallel_mode")


class SuiteSpec(NamedTuple):
    """Everything the harness needs to know about one model directory.

    ``schemes`` maps a parallel scheme name to the world sizes that scheme is
    implemented for; the default scheme/world is what a bare ``pytest
    test/models/<model>`` runs. ``qwen3_5_9b`` uses the names its model
    documentation already uses, so a case can print exactly what the README
    calls the configuration.
    """

    key: str
    default_scheme: str
    default_world: int
    schemes: dict


SUITES = {
    "qwen3_5_9b": SuiteSpec("qwen3_5_9b", "tp", 1, {"tp": (1, 2), "cp": (1, 2)}),
}


class ParallelConfig(NamedTuple):
    """One resolved run shape: world size plus the scheme name to report."""

    size: int
    scheme: str


def pytest_addoption(parser):
    """Register the options every model suite shares."""
    group = parser.getgroup("liteboost")
    group.addoption("--mode", action="store", default="all",
                    choices=MODE_CHOICES,
                    help="Which model cases to run: 'accuracy', 'perf', or "
                         "'all' (default). Cases without either marker are "
                         "always kept.")
    group.addoption("--model-dir", action="store", default=None,
                    help="checkpoint directory (default: "
                         "LITEBOOST_MODEL_ROOT/<model>/weights)")
    group.addoption("--reference", action="store", default=None,
                    help="reference npz to judge against (default: beside "
                         "the checkpoint)")
    group.addoption("--allow-input-skip", action="store_true", default=False,
                    help="skip instead of failing when a model input "
                         "(checkpoint, reference data, cards) is missing; "
                         "hand-runs only -- CI must not use it")
    group.addoption("--tp", action="store", default=None, type=int,
                    help="parallel world size (default: the suite's)")
    group.addoption("--parallel-mode", action="store", default=None,
                    help="parallel scheme, named per suite (default: the "
                         "suite's)")
    group.addoption("--device-ids", action="store", default=None,
                    help="cards handed to torchrun as a comma-separated list "
                         "(default: ASCEND_RT_VISIBLE_DEVICES)")


def pytest_configure(config):
    """Apply ``--device-ids`` before any torchrun child is launched."""
    device_ids = config.getoption("device_ids")
    if device_ids:
        os.environ[DEVICE_ENV] = device_ids


def pytest_collection_modifyitems(config, items):
    """Split accuracy/perf cases and reject one value shared by two suites."""
    _reject_shared_options(config, items)
    _deselect_other_mode(config, items)


def _deselect_other_mode(config, items):
    """Deselect the cases that belong to the other ``--mode`` group."""
    mode = config.getoption("mode")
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


def _item_dir_name(item):
    """Return the directory name of the module behind a collected item.

    pytest 7 moved the location onto ``item.path`` (a ``pathlib.Path``); the
    gate's smoke environment still runs pytest 6.2, whose items only carry
    ``item.fspath`` (a ``py.path.local``). Accept both so the harness works on
    either runner.
    """
    path = getattr(item, "path", None) or getattr(item, "fspath", None)
    if path is None:
        return None
    return os.path.basename(os.path.dirname(str(path)))


def _selected_suites(items):
    """Return the suite keys the selected cases belong to."""
    keys = set()
    for item in items:
        key = _item_dir_name(item)
        if key in SUITES:
            keys.add(key)
    return keys


def _reject_shared_options(config, items):
    """Refuse per-run values that the caller meant for a single model."""
    keys = _selected_suites(items)
    if len(keys) < 2:
        return
    given = [option for option in SHARED_OPTIONS
             if config.getoption(option, default=None) is not None]
    if given:
        names = ", ".join("--" + option.replace("_", "-") for option in given)
        raise pytest.UsageError(
            f"{names} can only be used with one model suite; this run "
            f"selects {sorted(keys)}. Pass no shared option and let each "
            f"suite use its defaults, or select one suite at a time.")


def _option(config, option):
    """Return a command-line value, or None when it was not given."""
    value = config.getoption(option, default=None)
    return None if value is None or value == "" else value


def _missing(config, message):
    """Fail the calling case, unless the run explicitly allows skipping inputs."""
    if config.getoption("allow_input_skip", default=False):
        pytest.skip(message)
    pytest.fail(message, pytrace=False)


def suite_for(node):
    """Return the ``SuiteSpec`` a test module belongs to (by directory name)."""
    key = _item_dir_name(node)
    spec = SUITES.get(key) if key else None
    if spec is None:
        location = getattr(node, "path", None) or getattr(node, "fspath", key)
        raise pytest.UsageError(
            f"{location} is not inside a registered model suite; register "
            f"it in liteboost_ci.SUITES (known: {sorted(SUITES)})")
    return spec


def resolve_parallel(spec, size, scheme):
    """Validate one world size / scheme pair against the suite's table."""
    scheme = scheme or spec.default_scheme
    if scheme not in spec.schemes:
        raise pytest.UsageError(
            f"{spec.key}: unknown parallel scheme {scheme!r}; choose from "
            f"{sorted(spec.schemes)}")
    world = spec.default_world if size is None else int(size)
    allowed = spec.schemes[scheme]
    if world not in allowed:
        raise pytest.UsageError(
            f"{spec.key}: scheme {scheme!r} runs at world size {list(allowed)}, "
            f"got {world}")
    return ParallelConfig(world, scheme)


def _visible_cards():
    """Return the visible card ids, or an empty list when the run is open."""
    return [card for card in os.environ.get(DEVICE_ENV, "").split(",")
            if card]


# The fixtures are declared under underscored function names with an explicit
# ``name=``: a fixture that takes another fixture in this module as a parameter
# otherwise shadows the module-level name and trips the repo's pylint gate,
# which forbids inline disables.
@pytest.fixture(name="suite")
def _suite(request):
    """Return the ``SuiteSpec`` of the model directory the case lives in."""
    return suite_for(request.node)


@pytest.fixture(name="parallel_config")
def _parallel_config(request, pytestconfig):
    """Return the run shape this case asks for.

    A case pins its own shape with an indirect parameter
    (``@pytest.mark.parametrize("parallel_config", [(2, "cp")],
    indirect=True)``), so the L1 matrix stays readable in the test file;
    without one the run-level ``--tp`` / ``--parallel-mode`` and finally the
    suite defaults apply. Only one of the two spellings can win, which keeps a
    global ``--tp`` from silently reaching a case that pinned another shape.
    """
    spec = suite_for(request.node)
    override = getattr(request, "param", None)
    if override is not None:
        size, scheme = override
        return resolve_parallel(spec, size, scheme)
    return resolve_parallel(spec, pytestconfig.getoption("tp", default=None),
                            pytestconfig.getoption("parallel_mode",
                                                   default=None))


@pytest.fixture(name="parallel_mode")
def _parallel_mode(parallel_config):
    """Return the scheme name the runner must report and the case prints."""
    return parallel_config.scheme


@pytest.fixture(name="parallel_size")
def _parallel_size(parallel_config, pytestconfig):
    """Return the world size after checking enough cards are visible."""
    world = parallel_config.size
    cards = _visible_cards()
    if cards and len(cards) < world:
        _missing(pytestconfig,
                 f"world size {world} needs {world} cards in {DEVICE_ENV} "
                 f"(got {','.join(cards)})")
    return world


def _root_model_dir(key):
    """Return ``<LITEBOOST_MODEL_ROOT>/<model>/weights``, or None."""
    root = os.environ.get(MODEL_ROOT_ENV)
    if not root:
        return None
    return os.path.join(root, key, WEIGHTS_DIR)


def reference_beside(checkpoint):
    """Return where the fixture lives in the checkpoint's own tree."""
    path = os.path.normpath(checkpoint)
    if os.path.basename(path) == WEIGHTS_DIR:
        path = os.path.dirname(path)
    return os.path.join(path, REFERENCE_NAME)


@pytest.fixture(name="model_dir")
def _model_dir(pytestconfig, suite):
    """Return the checkpoint directory, failing (or skipping) when missing."""
    path = _option(pytestconfig, "model_dir") or _root_model_dir(suite.key)
    if not path or not os.path.isdir(path):
        _missing(pytestconfig,
                 f"checkpoint not found; pass --model-dir or set "
                 f"{MODEL_ROOT_ENV} (expects {suite.key}/{WEIGHTS_DIR} "
                 f"below it)")
    return path


@pytest.fixture(name="reference_path")
def _reference_path(pytestconfig, model_dir):
    """Return the fixture to judge against.

    ``--reference`` wins, so a hand-run can point the same cases at a fixture
    generated for another prompt or image; without it, the fixture beside the
    checkpoint.
    """
    override = _option(pytestconfig, "reference")
    if override and not os.path.isfile(override):
        _missing(pytestconfig, f"reference fixture {override} not found")
    path = override or reference_beside(model_dir)
    if not os.path.isfile(path):
        _missing(pytestconfig,
                 f"{REFERENCE_NAME} not found beside {model_dir}; pass "
                 f"--reference or regenerate it with accuracy_runner.py "
                 f"--mode reference (see the suite README)")
    return path


def _free_port():
    """Grab a free TCP port for the next torchrun master."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _torchrun_env(world_size, extra_env, deterministic=True):
    """Return the child environment with exactly ``world_size`` cards."""
    env = dict(os.environ)
    if deterministic:
        env.setdefault("HCCL_DETERMINISTIC", "true")
    # torch 2.13's collective wrappers ask for the CUDA capability of every
    # pseudo-CUDA tensor, and torch_npu's transfer_to_npu makes NPU tensors
    # report is_cuda=True. Without this emulated capability get_device_capability
    # returns None and broadcast_object_list crashes on `None[0]`.
    env.setdefault("TORCH_NPU_DEVICE_CAPABILITY", "8.0")
    cards = _visible_cards()
    if cards and len(cards) < world_size:
        raise ValueError(f"world size {world_size} needs {world_size} cards "
                         f"in {DEVICE_ENV} (got {','.join(cards)})")
    env[DEVICE_ENV] = ",".join(cards[:world_size]) if cards else \
        ",".join(str(index) for index in range(world_size))
    env.update(extra_env or {})
    return env


def _run_torchrun_once(cmd, env, timeout):
    """Run one torchrun attempt in its own process group and collect output."""
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, env=env, start_new_session=True) as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
            raise AssertionError(
                f"torchrun timed out after {timeout}s\n--- stdout ---\n"
                f"{stdout[-4000:]}\n--- stderr ---\n{stderr[-4000:]}") from exc
        returncode = proc.returncode
    return returncode, stdout, stderr


def run_torchrun(entry, args, world_size, extra_env=None,
                 timeout=TORCHRUN_TIMEOUT_S, deterministic=True):
    """Launch ``entry`` with torchrun and return its stdout (raises on failure).

    The child sees only the first ``world_size`` visible cards, so two cases
    on different card slices can run back to back without rewriting the
    parent's card list. With ``deterministic=True`` (the accuracy default)
    ``HCCL_DETERMINISTIC`` is set to true: a fixture is generated once and
    compared many times, and a collective that reorders its reduction changes
    the bits between runs. Performance cases pass ``deterministic=False`` so
    the sweep leaves HCCL at its inherited default and stays comparable with
    a direct ``perf_runner.py`` run. A port race is retried once with a fresh
    port because the master port is only probed before launch.
    """
    env = _torchrun_env(world_size, extra_env, deterministic)
    for attempt in range(2):
        cmd = [sys.executable, "-m", "torch.distributed.run",
               f"--nproc_per_node={world_size}",
               f"--master_port={_free_port()}", entry, *args]
        returncode, stdout, stderr = _run_torchrun_once(cmd, env, timeout)
        if returncode == 0:
            return stdout
        combined = f"{stdout}\n{stderr}"
        if attempt == 0 and any(marker in combined
                                for marker in PORT_CONFLICT_MARKERS):
            continue
        raise AssertionError(
            f"torchrun failed (exit {returncode})\n--- stdout ---\n"
            f"{stdout[-4000:]}\n--- stderr ---\n{stderr[-4000:]}")
    raise AssertionError("torchrun failed without a return code")
