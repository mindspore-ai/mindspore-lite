#!/usr/bin/env python3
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

"""Analyze real translation units while reporting findings in changed files."""

import argparse
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
import tempfile

logger = logging.getLogger(__name__)

_SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx"}
_HEADER_SUFFIXES = {".h", ".hh", ".hpp"}
_DIAGNOSTIC = re.compile(r"^(.+):\d+:\d+: (error|warning|style|performance|portability): ")


def _changed_files(root, file_list):
    paths = {root / line for line in file_list.read_text(encoding="utf-8").splitlines()}
    return {path.resolve() for path in paths
            if path.suffix in _SOURCE_SUFFIXES | _HEADER_SUFFIXES and path.is_file()}


def _project_sources(project):
    entries = json.loads(project.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError("compile_commands.json must contain an array")
    return {(project.parent / entry["directory"] / entry["file"]).resolve() for entry in entries}


def _report_diagnostics(stream, root, changed):
    """Keep actionable diagnostics and reject incomplete quoted-include resolution."""
    missing_include = False
    for line in stream:
        if line.rstrip().endswith("[missingInclude]"):
            logger.error("%s", line.replace(": information:", ": error:", 1).rstrip("\n"))
            missing_include = True
            continue
        match = _DIAGNOSTIC.match(line)
        # Analysis errors must remain visible even in unchanged dependencies.
        if not match or match.group(2) == "error" or (root / match.group(1)).resolve() in changed:
            logger.error("%s", line.rstrip("\n"))
    return missing_include


def main():
    """Return cppcheck's status, keeping execution failures distinct from findings."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("file_list", type=Path)
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    project = args.project.resolve()
    try:
        changed = _changed_files(root, args.file_list)
        sources = _project_sources(project)
        missing = {path for path in changed if path.suffix in _SOURCE_SUFFIXES} - sources
        if missing:
            raise ValueError("compilation database omits changed sources: "
                             + ", ".join(str(path) for path in sorted(missing)))
        command = [
            "cppcheck", "--enable=style,missingInclude", "--inline-suppr", "--error-exitcode=2",
            "--library=googletest", "--relative-paths=" + str(root),
            "--template={file}:{line}:{column}: {severity}: {message} [{id}]",
            "--project=" + str(project),
        ]
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as diagnostics:
            result = subprocess.run(command, cwd=root, stderr=diagnostics, check=False)
            diagnostics.seek(0)
            missing_include = _report_diagnostics(diagnostics, root, changed)
        return 1 if missing_include else result.returncode
    except (OSError, ValueError, KeyError, TypeError) as error:
        logger.error("cppcheck configuration error: %s", error)
        logger.error("Set CPPCHECK_COMPILE_COMMANDS to a compilation database covering changed "
                     "sources and consumers of changed headers; generate it with "
                     "CMAKE_EXPORT_COMPILE_COMMANDS=ON.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
