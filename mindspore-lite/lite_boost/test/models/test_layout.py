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
"""Guard the one-layout-per-model rule the shared harness depends on.

pytest imports every ``conftest.py`` under the bare module name ``conftest``.
Two model directories that both ship one therefore overwrite each other in
``sys.modules``, and ``from conftest import run_torchrun`` binds whichever file
won -- the failure is silent until a suite stops collecting for an option it
never registered. Every model suite now registers itself in
``liteboost_ci.SUITES`` and has no conftest; this case keeps it that way, and
also keeps a newly added model directory from being invisible to the harness
(a module without a ``SuiteSpec`` cannot resolve its checkpoint or its cards).
"""
import ast
import os

import pytest

from liteboost_ci import SUITES

MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
# Every model suite now registers itself and uses the shared fixtures; a
# directory that still ships its own conftest is listed here only while it
# migrates. Keep the list in steady state limited to suites that predate the
# shared harness.
LEGACY_DIRS = frozenset({
    "booguimage",
    "qwen3_30b_a3b",
    "qwen3_5_35b_a3b",
    "qwen_image_edit",
})


def _model_dirs():
    """Yield ``(name, path)`` for every model directory below this file."""
    for name in sorted(os.listdir(MODELS_DIR)):
        path = os.path.join(MODELS_DIR, name)
        if os.path.isdir(path) and not name.startswith((".", "__")):
            yield name, path


def _test_modules(path):
    """Return ``test_*.py`` and ``*_test.py`` modules in a model directory."""
    modules = []
    for name in os.listdir(path):
        if not name.endswith(".py"):
            continue
        if name.startswith("test_") or name.endswith("_test.py"):
            modules.append(name)
    return sorted(modules)


def _imports_conftest(path):
    """Return True when the module's import statements reference conftest."""
    with open(path, "r", encoding="utf-8") as src:
        tree = ast.parse(src.read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "conftest"
                   for alias in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            module = (node.module or "").split(".")[0]
            if module == "conftest":
                return True
            if node.level and any(alias.name == "conftest"
                                  for alias in node.names):
                return True
    return False


@pytest.mark.L0
@pytest.mark.ascend_a2
def test_model_dirs_are_registered():
    """Every model directory is in SUITES or explicitly listed as legacy."""
    unregistered = [
        name for name, _ in _model_dirs()
        if name not in SUITES and name not in LEGACY_DIRS
    ]
    assert not unregistered, (
        f"model directories without a SuiteSpec: {unregistered}; register "
        f"them in liteboost_ci.SUITES or list them in LEGACY_DIRS while they "
        f"migrate")


@pytest.mark.L0
@pytest.mark.ascend_a2
def test_registered_suites_have_no_conftest():
    """A registered suite carries no conftest of its own."""
    offenders = []
    for name, path in _model_dirs():
        conftest = os.path.join(path, "conftest.py")
        if name in SUITES and os.path.isfile(conftest):
            offenders.append(conftest)
    assert not offenders, (
        f"{offenders} must not exist: the shared harness in "
        f"test/liteboost_ci.py already provides the fixtures, and a per-model "
        f"conftest shadows the others by module name")


@pytest.mark.L0
@pytest.mark.ascend_a2
def test_model_modules_import_the_harness():
    """A model module imports from the harness, never from ``conftest``."""
    offenders = []
    for name, path in _model_dirs():
        if name not in SUITES:
            continue
        for module in _test_modules(path):
            module_path = os.path.join(path, module)
            if _imports_conftest(module_path):
                offenders.append(module_path)
    assert not offenders, (
        f"{offenders} import from conftest by name; import from liteboost_ci "
        f"instead so the module cannot bind another suite's conftest")
