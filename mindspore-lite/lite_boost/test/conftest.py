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
"""Entry point for the lite_boost test tree.

The harness lives in ``liteboost_ci.py`` and is loaded here as a plugin.
``pytest_plugins`` is only honoured in the rootdir conftest, which is exactly
why the options and fixtures are there and not in per-model ``conftest.py``
files: pytest imports every conftest under the bare module name ``conftest``,
so two model directories that both ship one shadow each other (the 30B suite
stopped collecting once the 9B conftest grew a new option). A model directory
now registers itself in ``liteboost_ci.SUITES`` instead, and
``models/test_layout.py`` keeps it that way.

A model directory follows one layout so every case is discoverable and the
``--mode`` names line up with the files that implement them:

    <model>/test_<model>.py       pytest cases (marks, assertions)
    <model>/accuracy_runner.py    torchrun entry for --mode reference/fused
    <model>/perf_runner.py        torchrun entry for --mode perf (optional)
    <model>/README.md             run commands, fixture layout, thresholds
    <model>/*.yaml                optional static boost configs

The runners are plain scripts: they stay runnable by hand with torchrun, and
pytest only wraps them to judge their output.
"""
import os
import sys

# Add test/ explicitly before loading the plugin: pytest >= 7 can do this via
# `pythonpath = .`, but the smoke gate still runs pytest 6.2.5, which ignores
# that option and would not find liteboost_ci / liteboost_ci_runtime.
_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
if _TEST_DIR not in sys.path:
    sys.path.append(_TEST_DIR)

pytest_plugins = ("liteboost_ci",)
