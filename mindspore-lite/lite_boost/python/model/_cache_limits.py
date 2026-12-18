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
"""Environment controls for the bounded model-adapter caches."""

import logging
import os

logger = logging.getLogger(__name__)


def cache_limit_from_env(env_name, default):
    """Read a positive cache-entry limit from ``env_name``.

    A missing or invalid value falls back to ``default`` so the caches always
    remain bounded.  Users can raise the limit when NPU memory allows it.
    """
    raw = os.environ.get(env_name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "Invalid %s=%r: expected a positive integer; using %d",
            env_name, raw, default)
        return default
    if value < 1:
        logger.warning(
            "Invalid %s=%r: expected a positive integer; using %d",
            env_name, raw, default)
        return default
    return value
