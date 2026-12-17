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
"""The CLI and the weight reader must stay importable without the GPU runtime."""

import subprocess
import sys
from pathlib import Path

QUANT_ROOT = Path(__file__).resolve().parents[3] / "quant"

_PROBE = """
import importlib.util
import sys

pkg_dir = sys.argv[1]
spec = importlib.util.spec_from_file_location(
    "mslite_llm_quant", pkg_dir + "/__init__.py", submodule_search_locations=[pkg_dir]
)
module = importlib.util.module_from_spec(spec)
sys.modules["mslite_llm_quant"] = module
spec.loader.exec_module(module)

import mslite_llm_quant.operators.s16s4
import mslite_llm_quant.calibration.x_scale_rules
import mslite_llm_quant.model.quantized_weights
import mslite_llm_quant.cli

print(",".join(name for name in ("torch", "transformers") if name in sys.modules))
"""


def test_quant_entry_points_do_not_import_torch():
    """The CLI and weight reader must not drag torch/transformers in."""
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, str(QUANT_ROOT)],
        capture_output=True, text=True, check=True,
    )
    loaded = proc.stdout.strip()
    assert loaded == "", (
        "importing the quantization modules pulled in: " + loaded
    )
