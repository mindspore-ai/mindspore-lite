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
"""Check mslite-embed JSON handling without loading a model."""

import subprocess
import sys
import tempfile
from pathlib import Path


def run_cli(executable, directory, payload):
    """Run the CLI with one input document and a nonexistent model."""
    document = directory / "samples.json"
    document.write_text(payload, encoding="utf-8")
    return subprocess.run(
        [executable, "missing.msl", "--input", str(document)],
        cwd=directory, capture_output=True, encoding="utf-8", check=False,
    )


def main(executable):
    """Check Unicode decoding and ensure malformed input stops before model loading."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        valid = run_cli(executable, directory, r'[{"t\u0065xt":"\u4E2D\uD83D\uDE00"}]')
        if not (valid.returncode == 1 and "missing.msl" in valid.stderr):
            raise AssertionError(valid.stderr)

        image = run_cli(executable, directory, r'[{"image":"\u4E2D\uD83D\uDE00.png"}]')
        if not (image.returncode == 2 and "cannot open image: 中😀.png" in image.stderr):
            raise AssertionError(image.stderr)

        for payload in (
            '[{"text":"complete"}, [{"text":"partial"}',
            '[{"text":"complete"}',
            '{"queries":[{"text":"complete"}],"documents":[{"text":"partial"}]',
            r'[{"text":"\u12"}]',
            r'[{"text":"\uD83D\u0041"}]',
            r'[{"text":"\uDE00"}]',
            r'[{"text":"\u0000"}]',
            '[{"text":"raw\nnewline"}]',
            '[{"text":"complete"}] trailing',
        ):
            result = run_cli(executable, directory, payload)
            if not (result.returncode == 2 and "--input JSON:" in result.stderr):
                raise AssertionError((payload, result.stderr))


if __name__ == "__main__":
    main(sys.argv[1])
