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
"""Options shared by the whole lite_boost test tree.

Model inputs (checkpoint, reference data, card count) are command-line options,
so a hand-run case needs no exports beyond the CANN environment:

    pytest test/models/qwen3_5_9b --model-dir /path/to/Qwen3.5-9B --tp 2 ...

CI keeps one tree per model under ``LITEBOOST_MODEL_ROOT`` and needs no extra
path option; the reference fixture is found next to the checkpoint (same file
name for every model):

    <root>/qwen3_5_9b/weights/
    <root>/qwen3_5_9b/accuracy_reference.npz

    LITEBOOST_MODEL_ROOT=<root> pytest test/models/qwen3_5_9b \\
        --mode accuracy

Model inputs are resolved by the model directories that have adopted this
convention (currently ``qwen3_5_9b`` and ``qwen3_5_35b_a3b``): a missing
checkpoint, reference fixture or too-small card list fails the calling case by
default -- a model case that silently skips validates nothing, and a green
build with every case skipped is exactly how a misconfigured CI job escapes
notice. A hand-run on a machine without the checkpoint can opt into the old
skip behaviour with
``--allow-input-skip``. Directories that have not moved over yet (currently
``qwen3_30b_a3b``) keep their environment-variable lookup and skip on a
missing input until their conftest implements the same option-first order.

``--mode`` lets the model test files keep accuracy and performance cases in one
module while still running them separately (the end-to-end cases load a
multi-GB checkpoint, so nobody wants to pay that twice):

    python -m pytest models/qwen3_5_9b/test_qwen3_5_9b.py --mode accuracy
    python -m pytest models/qwen3_5_9b/test_qwen3_5_9b.py --mode perf
    python -m pytest models/qwen3_30b_a3b/test_qwen3_30b_a3b.py --mode accuracy
    python -m pytest models/qwen3_30b_a3b/test_qwen3_30b_a3b.py --mode perf

The model conftests implement the deselection with the ``accuracy`` / ``perf``
markers; ``all`` (the default) keeps the historical behaviour of running
everything pytest selects.

A model directory follows one layout so every case is discoverable and the
mode names line up with the files that implement them:

    <model>/test_<model>.py       pytest cases (marks, assertions)
    <model>/conftest.py           checkpoint / parallel-size fixtures, --mode
    <model>/accuracy_runner.py    torchrun entry for --mode accuracy
    <model>/perf_runner.py        torchrun entry for --mode perf
    <model>/*.yaml                optional static boost configs

The two runners are plain scripts: they stay runnable by hand with torchrun,
and pytest only wraps them to judge their output. New model directories are
expected to use these names.
"""
import os

MODE_OPTION = "--mode"
MODE_CHOICES = ("all", "accuracy", "perf")
MODE_HELP = (
    "Select which model cases to run: 'accuracy', 'perf', or 'all' "
    "(default). Cases without either marker are always kept."
)

MODEL_DIR_OPTION = "--model-dir"
ALLOW_INPUT_SKIP_OPTION = "--allow-input-skip"
TP_OPTION = "--tp"
PARALLEL_MODE_OPTION = "--parallel-mode"
DEVICE_IDS_OPTION = "--device-ids"


def pytest_addoption(parser):
    """Register the suite-wide switch and the model input options."""
    parser.addoption(MODE_OPTION, action="store", default="all",
                     choices=MODE_CHOICES, help=MODE_HELP)
    parser.addoption(MODEL_DIR_OPTION, action="store", default=None,
                     help="bf16 checkpoint directory (default: "
                          "LITEBOOST_MODEL_ROOT/<model>/weights)")
    parser.addoption(ALLOW_INPUT_SKIP_OPTION, action="store_true", default=False,
                     help="skip instead of failing when a model input "
                          "(checkpoint, reference data, cards) is missing; "
                          "hand-runs only -- CI must not use it")
    parser.addoption(TP_OPTION, action="store", default=None,
                     help="parallel world size (default: 1)")
    parser.addoption(PARALLEL_MODE_OPTION, action="store", default=None,
                     choices=("tp", "cp"),
                     help="multi-card scheme (default: tp)")
    parser.addoption(DEVICE_IDS_OPTION, action="store", default=None,
                     help="cards handed to torchrun as a comma-separated list "
                          "(default: ASCEND_RT_VISIBLE_DEVICES or 0..TP-1)")


def pytest_configure(config):
    """Apply ``--device-ids`` before any torchrun child is launched."""
    device_ids = config.getoption("device_ids")
    if device_ids:
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = device_ids
