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
"""Shared pytest hooks for the lite_llm Python test suite.

``tests/data/golden_v1.msl`` is gitignored and deterministically
regenerable (``gen_golden.py``).  Without provisioning a fresh checkout
fails the three ``test_msl_golden`` tests with ``FileNotFoundError`` —
both here and in the C++ suite.  This hook generates it once per session
when missing; an existing file is left untouched (so an externally
provisioned golden, if any, wins).  Byte-level correctness is still
guarded by the committed ``golden_v1.expected.json`` cross-check.
"""

import importlib.util
import logging
import os
import subprocess
import sys

logging.basicConfig(level=logging.INFO)

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TESTS_DIR, "..", "data")
GEN_GOLDEN = os.path.join(DATA_DIR, "gen_golden.py")
GOLDEN_MSL = os.path.join(DATA_DIR, "golden_v1.msl")

# Register the export-tree top-level packages by content so test modules can
# keep plain ``from utils.x import`` / ``from models.y import`` statements
# without mutating sys.path (pytest imports this conftest before any test
# module).  Unconditional registration mirrors the previous sys.path.insert(0,
# EXPORT_DIR) bootstrap: the source tree wins over any installed copy.
EXPORT_DIR = os.path.join(TESTS_DIR, "..", "..", "export")


def _register_package(name, pkg_dir=None):
    """Register an export-tree top-level package without touching sys.path."""
    pkg_dir = pkg_dir or os.path.join(EXPORT_DIR, name)
    spec = importlib.util.spec_from_file_location(name, os.path.join(pkg_dir, "__init__.py"),
                                                  submodule_search_locations=[pkg_dir])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


_register_package("utils")
_register_package("models")
_register_package("lora")
_register_package("mslite_llm_quant", os.path.join(EXPORT_DIR, "..", "quant"))


def pytest_sessionstart(session):
    """Generate ``golden_v1.msl`` if missing (deterministic; see gen_golden.py)."""
    del session  # hook signature; not used
    if os.path.exists(GOLDEN_MSL):
        return
    proc = subprocess.run(
        [sys.executable, GEN_GOLDEN],
        check=False, capture_output=True, text=True,
    )
    if proc.returncode != 0 or not os.path.exists(GOLDEN_MSL):
        raise RuntimeError(
            f"auto-generating golden_v1.msl failed (rc={proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )
    logging.info("[conftest] generated missing golden fixture: %s", GOLDEN_MSL)
