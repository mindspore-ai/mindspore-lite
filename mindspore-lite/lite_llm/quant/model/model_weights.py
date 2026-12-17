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
"""Load local Hugging Face models and fingerprint the source used for quantization."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import struct
from typing import Any, Dict

logger = logging.getLogger(__name__)

SOURCE_FINGERPRINT_METHOD_HF = "hf-config+safetensors-headers-sha256"
_SAFETENSORS_HEADER_LEN_BYTES = 8


def sha256_file(path: str) -> str:
    """Hex sha256 of a whole file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safetensors_header_sha256(path: str) -> str:
    """Hash names, dtypes, shapes and offsets, not the tensor payloads."""
    with open(path, "rb") as handle:
        raw = handle.read(_SAFETENSORS_HEADER_LEN_BYTES)
        if len(raw) != _SAFETENSORS_HEADER_LEN_BYTES:
            raise ValueError(f"not a safetensors file: {path}")
        length = struct.unpack("<Q", raw)[0]
        if length > os.fstat(handle.fileno()).st_size - _SAFETENSORS_HEADER_LEN_BYTES:
            raise ValueError(f"truncated safetensors header: {path}")
        header = handle.read(length)
        if len(header) != length:
            raise ValueError(f"truncated safetensors header: {path}")
    return hashlib.sha256(header).hexdigest()


def source_fingerprint(model_path: str) -> Dict[str, Any]:
    """Fingerprint the HF config and shard headers for S16S4 quantization and replay."""
    if not os.path.isdir(model_path):
        raise ValueError(f"expected a local HF model directory: {model_path}")
    config_path = os.path.join(model_path, "config.json")
    if not os.path.isfile(config_path):
        raise ValueError(f"HF model directory has no config.json: {model_path}")
    shards = sorted(
        name
        for name in os.listdir(model_path)
        if name.endswith(".safetensors") and not name.startswith(".")
    )
    if not shards:
        raise ValueError(f"no .safetensors files under {model_path}")
    digest = hashlib.sha256()
    for shard in shards:
        digest.update(shard.encode("utf-8"))
        digest.update(_safetensors_header_sha256(os.path.join(model_path, shard)).encode("ascii"))
    return {
        "method": SOURCE_FINGERPRINT_METHOD_HF,
        "config_sha256": sha256_file(config_path),
        "weights_sha256": digest.hexdigest(),
        "shards": len(shards),
    }


def save_json(path, report):
    """Publish a complete report atomically."""
    data = json.dumps(report, indent=2, allow_nan=False)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(data + '\n', encoding='utf-8')
    temporary.replace(path)
    logger.info("%s", data if 'ppl' in report else path)


def model_hashes(path):
    """Include all local HF weight shards, not only the model configuration."""
    files = [path / 'config.json', *sorted(path.glob('*.safetensors*')), *sorted(path.glob('pytorch_model*.bin*'))]
    if not any(file.is_file() and file.suffix in ('.safetensors', '.bin') for file in files):
        raise ValueError(f'Cannot fingerprint model weights in {path}')
    return {file.name: sha256_file(file) for file in files if file.is_file()}


def load_cuda_model(args):
    """Open a local FP16 model for calibration or evaluation, without importing torch at CLI startup."""
    import torch
    from transformers import AutoModelForCausalLM

    if torch.cuda.device_count() != 1:
        raise ValueError('Select one CUDA GPU with CUDA_VISIBLE_DEVICES')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(getattr(args, 'seed', 1234))
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model), local_files_only=True, dtype=torch.float16, attn_implementation='sdpa'
    ).eval()
    model.config.use_cache = False
    return model
