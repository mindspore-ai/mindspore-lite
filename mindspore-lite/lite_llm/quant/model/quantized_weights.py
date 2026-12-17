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
"""Read and write S16S4 weight directories for offline evaluation.

Layout::

    <weight-dir>/
      manifest.json
      tensors/<key>.npz   # keys: w, w_scale, bias, x_scale

``key`` is the Hugging Face projection weight name, e.g.
``model.layers.0.self_attn.q_proj.weight`` or ``lm_head.weight``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

import numpy as np

from ..operators.s16s4 import GROUP_SIZE, S4_PER_BYTE, S16S4Artifacts
from ..calibration.x_scale_rules import (
    WEIGHT_DIR_SCHEMA_VERSION,
    assert_grid_x_scale,
    assert_weight_dir_schema,
    projection_role,
)

logger = logging.getLogger(__name__)

#: Only schema 2 is written and read. Schema 1 weight-dirs (single hard-coded
#: activation scale) are rejected and must be regenerated.
SCHEMA_VERSION = WEIGHT_DIR_SCHEMA_VERSION

#: The online calibrator selects each group's activation multiplier.
X_SCALE_MODE = "adaptive"

#: The head uses the same calibration rule as the decoder.
LM_HEAD_X_SCALE_RULE = "calibrated"

REQUIRED_ARRAYS = ("w", "w_scale", "bias", "x_scale")


def _safe_key_to_filename(key: str) -> str:
    """Map an HF weight name to a single path segment under tensors/."""
    if not key or key in (".", "..") or any(separator in key for separator in ("/", "\\")):
        raise ValueError(f"invalid tensor key: {key!r}")
    return f"{key}.npz"


def write_weight_dir(
    output_dir: str,
    artifacts_by_key: Mapping[str, S16S4Artifacts | Mapping[str, np.ndarray]],
    *,
    algo: str = "rtn",
    quant_type: str = "s16s4",
    model_id: str | None = None,
    x_scale_groups: Mapping[str, Any] | None = None,
    x_scale_candidates: Any = None,
    x_scale_floor: Optional[float] = None,
    act_scale_plan: Mapping[str, Any] | None = None,
    source: Mapping[str, Any] | None = None,
    extra_manifest: Mapping[str, Any] | None = None,
) -> str:
    """Write ``manifest.json`` + ``tensors/*.npz`` and return ``output_dir``.

    The per-tensor ``x_scale`` is authoritative inside each ``.npz``; the
    manifest carries the same values in ``x_scales`` so replay can cross-check
    them, plus the shared-input groups, the candidate grid and calibration
    provenance.
    """
    if quant_type != "s16s4":
        raise ValueError(f"only supports quant_type=s16s4, got {quant_type}")
    if algo not in ("rtn", "gptq"):
        raise ValueError(f"unsupported algo: {algo}")
    options = _ManifestOptions(
        quant_type=quant_type,
        algo=algo,
        model_id=model_id,
        x_scale_groups=x_scale_groups,
        x_scale_candidates=x_scale_candidates,
        x_scale_floor=x_scale_floor,
        act_scale_plan=act_scale_plan,
        source=source,
    )
    return _publish_weight_dir(output_dir, artifacts_by_key, options, extra_manifest)


def _publish_weight_dir(output_dir, artifacts_by_key, options, extra_manifest):
    """Publish the index only after all projections and their scales have been written."""
    tensors_dir = os.path.join(output_dir, "tensors")
    os.makedirs(tensors_dir, exist_ok=True)
    tensor_index: Dict[str, Any] = {}
    x_scales: Dict[str, float] = {}
    for key, artifact in artifacts_by_key.items():
        tensor_index[key], x_scales[key] = _write_tensor(tensors_dir, key, artifact)
    manifest = _base_manifest(tensor_index, x_scales, options)
    _merge_extra_manifest(manifest, extra_manifest)
    with open(os.path.join(output_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return output_dir


def _write_tensor(tensors_dir: str, key: str, artifact) -> tuple[Dict[str, Any], float]:
    """Save one projection's ``.npz``; return its manifest index entry and ``x_scale``."""
    if isinstance(artifact, S16S4Artifacts):
        arrays = artifact.as_legacy_dict()
    else:
        arrays = dict(artifact)
    missing = [name for name in REQUIRED_ARRAYS if name not in arrays]
    if missing:
        raise ValueError(f"{key}: missing arrays {missing}")
    filename = _safe_key_to_filename(key)
    path = os.path.join(tensors_dir, filename)
    payload = {name: np.ascontiguousarray(arrays[name]) for name in REQUIRED_ARRAYS}
    if 'smooth' in arrays:
        payload['smooth'] = np.ascontiguousarray(arrays['smooth'])
        _check_smooth(payload, key, payload['w'].shape[1] * S4_PER_BYTE)
    # Optional research fields; replay ignores them.
    for optional in ("weight_s4", "scales"):
        if optional in arrays:
            payload[optional] = np.ascontiguousarray(arrays[optional])
    np.savez(path, **payload)
    w = payload["w"]
    # packed w is [N, K/2]
    n, half_k = int(w.shape[0]), int(w.shape[1])
    entry = {
        "file": f"tensors/{filename}",
        "k": half_k * S4_PER_BYTE,
        "n": n,
    }
    return entry, float(np.asarray(payload["x_scale"]).reshape(()))


@dataclass(frozen=True)
class _ManifestOptions:
    """Writer options recorded in the manifest (see :func:`write_weight_dir`)."""

    quant_type: str
    algo: str
    model_id: Optional[str]
    x_scale_groups: Optional[Mapping[str, Any]]
    x_scale_candidates: Any
    x_scale_floor: Optional[float]
    act_scale_plan: Optional[Mapping[str, Any]]
    source: Optional[Mapping[str, Any]]


def _base_manifest(
    tensor_index: Dict[str, Any], x_scales: Dict[str, float], options: _ManifestOptions
) -> Dict[str, Any]:
    """Build the schema-2 manifest from the written tensors and writer options."""
    x_scale_floor = options.x_scale_floor
    distinct = set(x_scales.values())
    return {
        "schema_version": SCHEMA_VERSION,
        "quant_type": options.quant_type,
        "algo": options.algo,
        "group_size": GROUP_SIZE,
        "x_scale_mode": X_SCALE_MODE,
        # Hint only; the authoritative per-projection values are in x_scales.
        "x_scale": next(iter(distinct)) if len(distinct) == 1 else None,
        "x_scales": x_scales,
        "x_scale_groups": dict(options.x_scale_groups or {}),
        "x_scale_candidates": list(options.x_scale_candidates or []),
        "x_scale_floor": None if x_scale_floor is None else float(x_scale_floor),
        "act_scale_plan": dict(options.act_scale_plan or {}),
        "source": dict(options.source or {}),
        "lm_head_x_scale_rule": LM_HEAD_X_SCALE_RULE,
        "symmetric": True,
        "act_order": False,
        "model_id": options.model_id,
        "produced_by": "mslite-llm-quant",
        "tensor_layout": "weight_kn_K_by_N",
        "tensors": tensor_index,
    }


def _merge_extra_manifest(manifest: Dict[str, Any], extra_manifest) -> None:
    """Add caller fields; only ``model_id`` may override a writer-owned key."""
    if extra_manifest:
        for key, value in extra_manifest.items():
            if key in manifest and key != "model_id":
                raise ValueError(f"extra_manifest cannot override {key}")
            manifest[key] = value


# ---------------------------------------------------------------------------
def load_replay_store(directory, model_path):
    """Verify model provenance and activation scales before replacing any projections."""
    from ..calibration.x_scale_rules import validate_weight_dir_x_scales

    store = load_quant_weights(directory)
    assert_source_matches(store, model_path)
    validate_weight_dir_x_scales(store)
    return store


def _check_smooth(arrays, key, width):
    """Reject incompatible input-channel smoothing before writing or loading a layer."""
    smooth = arrays.get('smooth')
    if smooth is None or smooth.dtype != np.float32 or smooth.shape != (width,):
        raise ValueError(f'{key}: expected an FP32 SmoothQuant vector of length {width}')
    if not np.isfinite(smooth).all() or (smooth <= 0).any():
        raise ValueError(f'{key}: SmoothQuant vector must be finite and positive')


class QuantWeightsStore:
    """In-memory view of one S16S4 weight-dir."""

    def __init__(self, root: str, manifest: Mapping[str, Any], tensors: Mapping[str, Dict[str, np.ndarray]]):
        self.root = root
        self.manifest = dict(manifest)
        self._tensors = dict(tensors)

    @classmethod
    def load(cls, path: str) -> "QuantWeightsStore":
        """Load and validate a weight-dir; raise on contract mismatch."""
        root = os.path.abspath(path)
        manifest_path = os.path.join(root, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise ValueError(f"quant-weights missing manifest.json: {root}")
        with open(manifest_path, encoding="utf-8") as handle:
            manifest = json.load(handle)
        assert_weight_dir_schema(manifest, root=root)
        if manifest.get("quant_type") != "s16s4":
            raise ValueError(
                f"quant-weights quant_type must be s16s4, got {manifest.get('quant_type')!r}"
            )
        if int(manifest.get("group_size", -1)) != GROUP_SIZE:
            raise ValueError(
                f"quant-weights group_size must be {GROUP_SIZE}, "
                f"got {manifest.get('group_size')!r}"
            )
        if manifest.get("symmetric") is not True:
            raise ValueError("quant-weights must declare symmetric=true")
        if manifest.get("act_order") is not False:
            raise ValueError("quant-weights must declare act_order=false")
        index = manifest.get("tensors")
        if not isinstance(index, dict) or not index:
            raise ValueError("quant-weights manifest.tensors must be a non-empty object")

        tensors: Dict[str, Dict[str, np.ndarray]] = {}
        for key, meta in index.items():
            rel = meta.get("file") if isinstance(meta, dict) else None
            if not rel:
                raise ValueError(f"quant-weights tensor {key!r} missing file")
            abs_path = os.path.join(root, rel)
            if not os.path.isfile(abs_path):
                raise ValueError(f"quant-weights tensor file missing: {abs_path}")
            with np.load(abs_path) as handle:
                arrays = {name: np.array(handle[name], copy=True) for name in (*REQUIRED_ARRAYS, 'smooth')
                          if name in handle.files}
            missing = [name for name in REQUIRED_ARRAYS if name not in arrays]
            if missing:
                raise ValueError(f"quant-weights {key}: missing arrays {missing}")
            assert_grid_x_scale(arrays["x_scale"], context=f"quant-weights {key}")
            if manifest.get('smooth_alpha') is not None:
                _check_smooth(arrays, key, arrays['w'].shape[1] * S4_PER_BYTE)
            elif 'smooth' in arrays:
                raise ValueError(f'{key}: unexpected SmoothQuant vector without smooth_alpha')
            tensors[key] = arrays
        return cls(root, manifest, tensors)

    def items(self):
        """Public view of ``(key, arrays)`` pairs (for weight validators)."""
        return self._tensors.items()

    def tensor_keys(self):
        """Public iterable of weight keys in this store."""
        return self._tensors.keys()

    def lookup(self, weight_name: str) -> Dict[str, np.ndarray]:
        """Resolve the HF projection name recorded by the quantizer."""
        if weight_name in self._tensors:
            return self._tensors[weight_name]
        known = ", ".join(sorted(self._tensors)[:8])
        raise KeyError(
            f"quant-weights has no entry for weight={weight_name!r}; "
            f"known keys include: {known}..."
        )


def load_quant_weights(path: str) -> QuantWeightsStore:
    """Load the manifest and stored projection tensors."""
    return QuantWeightsStore.load(path)


def lm_head_activation_scale(quant_weights) -> float:
    """Return the calibrated input multiplier of the stored output head."""
    found = {
        key: float(np.asarray(arrays["x_scale"]).reshape(()))
        for key, arrays in quant_weights.items()
        if projection_role(key) == "lm_head"
    }
    if not found:
        raise ValueError(
            f"quant-weights {getattr(quant_weights, 'root', '')} has no lm_head "
            "tensor; the shared embedding activation scale is unknown"
        )
    values = set(found.values())
    if len(values) > 1:
        raise ValueError(f"quant-weights has conflicting lm_head x_scale values: {found}")
    return values.pop()


def assert_source_matches(quant_weights, model_path: str, *, allow_mismatch: bool = False) -> None:
    """Fail when the weight-dir was quantized from a different checkpoint.

    Shapes and scales cannot tell two checkpoints of the same geometry apart,
    so replay checks the recorded fingerprint against the selected HF model.
    """
    from .model_weights import source_fingerprint

    recorded = (quant_weights.manifest or {}).get("source") or {}
    if not recorded:
        raise ValueError(
            "quant-weights manifest has no source fingerprint; regenerate the "
            "weight-dir with python -m quant.cli quantize"
        )
    actual = source_fingerprint(model_path)
    if recorded.get("method") != actual.get("method"):
        message = (
            f"quant-weights was fingerprinted with {recorded.get('method')!r} but "
            f"--model {model_path} yields {actual.get('method')!r}"
        )
    elif (recorded.get("config_sha256") != actual.get("config_sha256")
          or recorded.get("weights_sha256") != actual.get("weights_sha256")):
        message = (
            f"quant-weights was produced from a different checkpoint than --model "
            f"{model_path} (source fingerprint mismatch); replay would mix "
            "decoder weights of one model with the norms and rope of another"
        )
    else:
        return
    if allow_mismatch:
        logger.warning("%s; continuing because the mismatch was explicitly allowed", message)
        return
    raise ValueError(message + ". Re-run python -m quant.cli quantize against this model.")
