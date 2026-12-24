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
"""Logging helpers shared by the model pytest cases and their runners.

The runners print progress and machine-readable ``RESULT`` lines on stdout,
and accuracy cases print one uniform ``PERF`` latency line. Keeping the logger
and latency formatter here lets every suite emit the same shape without each
runner reimplementing stream setup.
"""
import logging
import sys


def console_logger(name):
    """Return a logger that writes message-only records to stdout.

    The runners and the cases report progress and machine-readable ``RESULT``
    lines on stdout. The default logging handler writes to stderr and prefixes
    every record, so the logger gets a private stdout handler: callers keep
    using the logging module without changing what the harness parses.
    """
    logger = logging.getLogger(name)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def log_latency(logger, label, latency_ms, **context):
    """Log one ``PERF`` line with an accuracy case's end-to-end latency.

    Every suite reports the same quantity: the inference time of the measured
    request in milliseconds, excluding checkpoint load, graph capture and the
    warmup run. ``context`` carries what the number belongs to -- input tokens,
    sampler steps, resolution, frame count -- so a line is readable without the
    pytest case id. The ``PERF`` prefix keeps the lines greppable in a CI log;
    the value is only observed, never asserted on.
    """
    fields = [f"latency_ms={latency_ms:.1f}"]
    fields.extend(f"{key}={value}" for key, value in context.items())
    logger.info("PERF %s %s", label, " ".join(fields))
