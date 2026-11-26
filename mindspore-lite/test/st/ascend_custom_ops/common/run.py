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
# ============================================================================
"""Run the Ascend custom single-operator cases of one SoC directory.

    source $CANN/set_env.sh
    python3 run.py --case-dir <.../ascend_300iduo>
                         --vendor <.../mslite_custom_ops> [--device 0]
                         [--only inner_batch_matmul] [--iters 50] [--list]

Discovers every ``test_*.py`` module under ``--case-dir`` (shared helpers live
in this ``common/`` directory next to the runner, so plain imports keep
working). Per-operator output is buffered into ``--log-dir`` at fd level (both
stdout and stderr, so CANN C-library messages are captured too) and printed in
full ONLY for operators with failures; a fully passing run stays silent apart
from one status line per operator and the final summary table.
"""
import argparse
import contextlib
import fnmatch
import glob
import importlib
import os
import sys
import time
import traceback

import aclnn_runtime as rt


def discover(case_dir, pattern):
    """Import the ``test_*.py`` modules of ``case_dir``, filtered by ``pattern``."""
    if case_dir not in sys.path:
        sys.path.insert(0, case_dir)
    mods = []
    for path in sorted(glob.glob(os.path.join(case_dir, "test_*.py"))):
        mod = os.path.basename(path)[:-3]
        module = importlib.import_module(mod)
        # Helper modules carry no OP: not operator suites.
        if getattr(module, "OP", None):
            mods.append(module)
    if pattern:
        pats = [pat.strip() for pat in pattern.split(",") if pat.strip()]
        mods = [module for module in mods
                if any(fnmatch.fnmatch(module.__name__, f"test_{pat}") or
                       fnmatch.fnmatch(getattr(module, "OP", ""), pat) or pat in module.__name__
                       for pat in pats)]
    return mods


class OpLogCapture:
    """fd-level stdout+stderr capture into one per-operator log file.

    The capture must sit at fd level, not Python ``sys.stdout`` level: the
    interesting custom-op failures (e.g. EZ1009 "SoC version ... verification
    failed") are printed by the CANN C libraries straight to fd 1/2, invisible
    to a Python-level redirect. Both fds are dup2'ed onto the same open log
    file so C and Python output interleave in one place.
    """

    def __init__(self, path):
        self.path = path
        self._log = None
        self._save_out = -1
        self._save_err = -1

    def __enter__(self):
        self._log = open(self.path, "w", encoding="utf-8")
        sys.stdout.flush()
        sys.stderr.flush()
        self._save_out = os.dup(1)
        self._save_err = os.dup(2)
        os.dup2(self._log.fileno(), 1)
        os.dup2(self._log.fileno(), 2)
        return self

    def __exit__(self, *_exc):
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(self._save_out, 1)
        os.dup2(self._save_err, 2)
        os.close(self._save_out)
        os.close(self._save_err)
        self._log.close()
        return False


def run_module(runtime, mod, case_filter):
    """Run one module's cases; returns (total, failed)."""
    op = getattr(mod, "OP", mod.__name__)
    print(f"# ---- {op} ----")
    try:
        cases = mod.cases(runtime)
    except Exception:
        print(f"[FUNC] op={op} case=<build> status=FAIL "
              f"detail={traceback.format_exc(limit=1).strip()}")
        return 1, 1
    op_total = op_failed = 0
    for case in cases:
        if case_filter and case_filter not in case.name:
            continue
        op_total += 1
        try:
            ok = runtime.run_case(case)
        except Exception:
            print(f"[FUNC] op={op} case={case.name} status=FAIL "
                  f"detail={traceback.format_exc(limit=1).strip()}")
            ok = False
        if not ok:
            op_failed += 1
    return op_total, op_failed


def run_all(runtime, mods, case_filter, log_dir):
    """Run every module under per-op log capture; returns (total, failed, stats).

    ``op_stats`` maps each op to ``(total, failed, wall_seconds)`` where the
    wall time covers the whole per-op block (case build + run + check).
    """
    total = failed = 0
    op_stats = {}
    for mod in mods:
        op = getattr(mod, "OP", mod.__name__)
        log_path = os.path.join(log_dir, f"{op}.log") if log_dir else ""
        capture = OpLogCapture(log_path) if log_path else contextlib.nullcontext()
        start = time.perf_counter()
        with capture:
            op_total, op_failed = run_module(runtime, mod, case_filter)
        op_stats[op] = (op_total, op_failed, time.perf_counter() - start)
        total += op_total
        failed += op_failed
        report_op(op, op_total, op_failed, log_path)
    return total, failed, op_stats


def report_op(op, op_total, op_failed, log_path):
    """One status line per op; the full buffered log only for a failed op."""
    passed = op_total - op_failed
    if op_failed == 0:
        print(f"{op}: {passed}/{op_total} pass")
        return
    print(f"---- {op}: {passed}/{op_total} failed, full log ----")
    if log_path and os.path.isfile(log_path):
        with open(log_path, encoding="utf-8") as log:
            sys.stdout.write(log.read())
    print(f"---- {op}: end of full log ----")


def print_summary(env, op_stats):
    """Print the final per-op table; Result column is 'passed/total status'."""
    env = (env or "ascend_custom_ops") + ":"
    print("BENCHMARK RESULT PRINT BEGIN")
    # Time is the op's TOTAL wall time in seconds (case build + run + check).
    print(f"{'env':<25}{'Testcase':<100}{'Time(s)':<8}{'Result':<12}")
    for op, (op_total, op_failed, wall_s) in op_stats.items():
        passed = op_total - op_failed
        status = "pass" if op_failed == 0 else "failed"
        print(f"{env:<25}{op:<100}{wall_s:<8.2f}{passed}/{op_total} {status}")
    print("BENCHMARK RESULT PRINT END")


def main():
    ap = argparse.ArgumentParser()
    rt.add_args(ap)
    ap.add_argument("--case-dir", required=True,
                    help="SoC directory holding the test_*.py case modules")
    ap.add_argument("--only", default="", help="comma separated module/op filters")
    ap.add_argument("--case-filter", default="", help="substring filter on case name")
    ap.add_argument("--list", action="store_true", help="list cases and exit")
    ap.add_argument("--log-dir", default="",
                    help="buffer per-op logs here; failed ops print their log")
    ap.add_argument("--env", default="", help="env name for the summary table")
    args = ap.parse_args()

    if not os.path.isdir(args.case_dir):
        print(f"case dir not found: {args.case_dir}", file=sys.stderr)
        return 2
    mods = discover(args.case_dir, args.only)
    if not mods:
        print("no test_*.py case module matched", file=sys.stderr)
        return 2
    if args.list:
        # Cases need a device runtime to allocate tensors, so list modules only.
        for module in mods:
            print(f"{module.__name__}: {getattr(module, 'OP', '?')}")
        return 0
    if not args.vendor:
        print("--vendor or MSLITE_CUSTOM_OPP is required", file=sys.stderr)
        return 2
    if args.log_dir:
        os.makedirs(args.log_dir, exist_ok=True)

    runtime = rt.AclnnRuntime(args.vendor, args.device, args.iters, args.warmup)
    print(f"# vendor={runtime.vendor} device={args.device} "
          f"iters={args.iters} warmup={args.warmup}")
    try:
        total, failed, op_stats = run_all(runtime, mods, args.case_filter, args.log_dir)
    finally:
        runtime.close()
    if total == 0:
        print("no case ran (empty case modules or --case-filter matched nothing)",
              file=sys.stderr)
        return 2
    print(f"# SUMMARY total={total} failed={failed} passed={total - failed}")
    print_summary(args.env, op_stats)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    rc = main()
    rt.exit_hard(rc)
