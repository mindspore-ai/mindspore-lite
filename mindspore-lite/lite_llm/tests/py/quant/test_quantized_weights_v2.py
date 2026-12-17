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
"""weight-dir schema 2 round-trip and the replay contract validation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mslite_llm_quant.calibration.act_scale import effective_candidates, shared_input_groups
from mslite_llm_quant.operators.s16s4 import materialize_rtn_group128
from mslite_llm_quant.calibration.x_scale_rules import DEFAULT_SCALE_FLOOR
from mslite_llm_quant.model.quantized_weights import (
    assert_source_matches,
    lm_head_activation_scale,
    write_weight_dir,
)

from mslite_llm_quant.model.quantized_weights import load_quant_weights
from mslite_llm_quant.calibration.x_scale_rules import validate_weight_dir_x_scales

QKV = (
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
)
HEAD = "lm_head.weight"


def _weight(seed=0):
    """Generate a deterministic FP16 projection for a given tensor index."""
    return np.random.default_rng(seed).normal(0, 0.05, (256, 128)).astype(np.float16)


def _build(tmp_path, scales, *, floor=32.0, name="wd"):
    """Materialize a weight directory with prescribed projection multipliers."""
    artifacts = {
        key: materialize_rtn_group128(_weight(index), activation_scale=scale)
        for index, (key, scale) in enumerate(scales.items())
    }
    return write_weight_dir(
        str(tmp_path / name),
        artifacts,
        algo="rtn",
        model_id="unit-test",
        x_scale_groups=shared_input_groups(artifacts),
        x_scale_candidates=list(effective_candidates(floor)) if floor >= 0.5 else [],
        x_scale_floor=floor,
        act_scale_plan={"path": "/plan/act_scale_plan.json", "sha256": "0" * 64},
    )


def _patch_manifest(out, **changes):
    """Change only the manifest to exercise the loader's cross-checks."""
    path = Path(out, "manifest.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest.update(changes)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


def test_manifest_v2_fields_and_roundtrip(tmp_path):
    """Schema-2 manifest carries scales, groups, grid, floor and plan hash."""
    out = _build(tmp_path, {QKV[0]: 128.0, QKV[1]: 128.0, HEAD: 128.0})
    manifest = json.loads(Path(out, "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["x_scale_mode"] == "adaptive"
    assert manifest["x_scales"] == {QKV[0]: 128.0, QKV[1]: 128.0, HEAD: 128.0}
    assert manifest["x_scale_groups"]["0:qkv"] == sorted(QKV)
    assert manifest["x_scale_candidates"] == list(effective_candidates(32.0))
    assert manifest["x_scale_floor"] == 32.0
    assert manifest["lm_head_x_scale_rule"] == "calibrated"
    assert manifest["act_scale_plan"]["sha256"] == "0" * 64
    assert "x_scales_unique" not in manifest
    # Hint field: single value when uniform, null when the plan mixes scales.
    assert manifest["x_scale"] == 128.0

    store = load_quant_weights(out)
    validate_weight_dir_x_scales(store)
    assert float(store.lookup(QKV[0])["x_scale"].reshape(())) == 128.0


def test_mixed_scales_across_groups_are_valid(tmp_path):
    """Different scales in different groups validate; the x_scale hint is null."""
    out = _build(
        tmp_path,
        {
            QKV[0]: 64.0,
            QKV[1]: 64.0,
            "model.layers.0.mlp.down_proj.weight": 512.0,
            HEAD: 128.0,
        },
    )
    store = load_quant_weights(out)
    validate_weight_dir_x_scales(store)
    assert store.manifest["x_scale"] is None


def test_group_inconsistency_is_rejected(tmp_path):
    """Projections sharing an input cannot disagree on the activation multiplier."""
    out = _build(tmp_path, {QKV[0]: 64.0, QKV[1]: 128.0, HEAD: 128.0})
    with pytest.raises(ValueError, match="mixed x_scale values"):
        validate_weight_dir_x_scales(load_quant_weights(out))


def test_lm_head_scale_is_free_inside_grid_and_floor(tmp_path):
    """lm_head is calibrated: any on-grid value at or above the floor passes."""
    for head_scale in (32.0, 128.0, 1024.0):
        out = _build(
            tmp_path,
            {QKV[0]: 128.0, QKV[1]: 128.0, HEAD: head_scale},
            name=f"wd-head-{head_scale:g}",
        )
        validate_weight_dir_x_scales(load_quant_weights(out))
        assert lm_head_activation_scale(load_quant_weights(out)) == head_scale


def test_lm_head_below_hard_floor_rejected(tmp_path):
    """The hard floor 32 binds for lm_head exactly as for decoder projections."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 16.0})
    with pytest.raises(ValueError, match="below the S16S4 hard minimum"):
        validate_weight_dir_x_scales(load_quant_weights(out))


def test_lm_head_off_grid_scale_rejected(tmp_path):
    """An lm_head scale outside the candidate grid is refused by the loader."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 128.0})
    npz = Path(out, "tensors", f"{HEAD}.npz")
    with np.load(npz) as handle:
        arrays = {name: handle[name] for name in handle.files}
    arrays["x_scale"] = np.array([96.0], dtype=np.float16)
    np.savez(npz, **arrays)
    with pytest.raises(ValueError, match="not a power of two"):
        load_quant_weights(out)


def test_lm_head_non_finite_or_non_positive_scale_rejected(tmp_path):
    """Non-finite and non-positive lm_head scales never reach the kernel."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 128.0})
    npz = Path(out, "tensors", f"{HEAD}.npz")
    for bad in (np.float16("inf"), np.float16(0.0), np.float16(-128.0)):
        with np.load(npz) as handle:
            arrays = {name: handle[name] for name in handle.files}
        arrays["x_scale"] = np.array([bad], dtype=np.float16)
        np.savez(npz, **arrays)
        with pytest.raises(ValueError):
            load_quant_weights(out)


def test_lm_head_group_is_its_own_shared_input(tmp_path):
    """lm_head forms a one-member shared-input group named 'lm_head'."""
    out = _build(tmp_path, {QKV[0]: 128.0, QKV[1]: 128.0, HEAD: 512.0})
    manifest = json.loads(Path(out, "manifest.json").read_text(encoding="utf-8"))
    assert manifest["x_scale_groups"]["lm_head"] == [HEAD]


def test_off_grid_scale_rejected_by_loader(tmp_path):
    """Reject an off-grid multiplier even when the manifest is valid."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 128.0})
    npz = Path(out, "tensors", f"{QKV[0]}.npz")
    with np.load(npz) as handle:
        arrays = {name: handle[name] for name in handle.files}
    arrays["x_scale"] = np.array([100.0], dtype=np.float16)
    np.savez(npz, **arrays)
    with pytest.raises(ValueError, match="not a power of two"):
        load_quant_weights(out)


def test_scale_below_manifest_floor_rejected(tmp_path):
    """A manifest may be stricter than the hard floor; its own floor still binds."""
    out = _build(tmp_path, {QKV[0]: 32.0, HEAD: 128.0})
    _patch_manifest(out, x_scale_floor=64.0)
    with pytest.raises(ValueError, match="below the calibrated floor"):
        validate_weight_dir_x_scales(load_quant_weights(out))


def test_manifest_floor_below_s16s4_hard_floor_rejected(tmp_path):
    """A1: the weight-dir cannot lower the safety line by self-reporting a floor."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 128.0})
    _patch_manifest(out, x_scale_floor=0.5)
    with pytest.raises(ValueError, match="below the S16S4 hard minimum"):
        validate_weight_dir_x_scales(load_quant_weights(out))


def test_tiny_scale_with_self_reported_floor_rejected(tmp_path):
    """A1 trigger from review: --x-scale-floor 0.5 weight-dir (down_proj 0.5)."""
    out = _build(tmp_path, {QKV[0]: 0.5, HEAD: 128.0}, floor=0.5)
    manifest = json.loads(Path(out, "manifest.json").read_text(encoding="utf-8"))
    assert manifest["x_scale_floor"] == 0.5 and manifest["x_scales"][QKV[0]] == 0.5
    with pytest.raises(ValueError, match="below the S16S4 hard minimum"):
        validate_weight_dir_x_scales(load_quant_weights(out))


def test_s16s4_hard_floor_is_independent_of_the_manifest(tmp_path):
    """Even a manifest claiming the hard floor cannot smuggle a smaller scale."""
    out = _build(tmp_path, {QKV[0]: 0.5, HEAD: 128.0}, floor=0.5)
    _patch_manifest(out, x_scale_floor=DEFAULT_SCALE_FLOOR)
    with pytest.raises(ValueError, match="below the S16S4 hard minimum"):
        validate_weight_dir_x_scales(load_quant_weights(out))


def test_manifest_and_npz_must_agree(tmp_path):
    """Reject contradictory on-grid values in manifest and packed tensor metadata."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 128.0})
    _patch_manifest(out, x_scales={QKV[0]: 256.0, HEAD: 128.0})
    with pytest.raises(ValueError, match="disagrees with the value stored"):
        validate_weight_dir_x_scales(load_quant_weights(out))


def test_non_finite_bias_rejected(tmp_path):
    """Small scales inflate bias = 128*sum(w*scale_g)/x_scale toward fp16 overflow."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 128.0})
    store = load_quant_weights(out)
    arrays = dict(store.lookup(QKV[0]))
    arrays["bias"] = np.full_like(arrays["bias"], np.float16("inf"))
    patched = SimpleNamespace(
        manifest=store.manifest,
        root=store.root,
        items=lambda: [(QKV[0], arrays)],
    )
    with pytest.raises(ValueError, match="bias contains NaN/Inf"):
        validate_weight_dir_x_scales(patched)


def test_tiny_scale_overflows_bias_in_materialize():
    """Defense in depth: quant side refuses to emit a non-finite XOR bias."""
    weight = np.full((256, 128), 2000.0, dtype=np.float16)
    with pytest.raises(ValueError, match="FP16 correction bias overflow"):
        materialize_rtn_group128(weight, activation_scale=0.5)


def _hf_model_dir(tmp_path, name, *, hidden=1024, tensor=b"a"):
    """Minimal HF-looking directory: config.json plus one safetensors shard."""
    model = tmp_path / name
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": hidden,
                "intermediate_size": 3072,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "num_hidden_layers": 28,
            }
        ),
        encoding="utf-8",
    )
    header = json.dumps({"w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]},
                         "__metadata__": {"tag": tensor.decode()}}).encode("utf-8")
    with open(model / "model.safetensors", "wb") as handle:
        handle.write(len(header).to_bytes(8, "little"))
        handle.write(header)
        handle.write(b"\x00\x00")
    return str(model)


def test_source_fingerprint_requires_local_hf_directory(tmp_path):
    """Reject standalone files before trying to load their weights."""
    from mslite_llm_quant.model.model_weights import source_fingerprint

    standalone = tmp_path / 'model.gguf'
    standalone.write_bytes(b'GGUF')
    with pytest.raises(ValueError, match='local HF model directory'):
        source_fingerprint(standalone)


def test_source_fingerprint_rejects_oversized_header(tmp_path):
    """Reject a corrupt header length without allocating the declared size."""
    from mslite_llm_quant.model.model_weights import source_fingerprint

    (tmp_path / 'config.json').write_text('{}', encoding='utf-8')
    (tmp_path / 'model.safetensors').write_bytes(b'\xff' * 8)
    with pytest.raises(ValueError, match='truncated safetensors header'):
        source_fingerprint(tmp_path)


def test_source_fingerprint_matches_and_mismatch_is_rejected(tmp_path):
    """F2: a weight-dir quantized from another checkpoint is refused by default."""
    from mslite_llm_quant.model.model_weights import source_fingerprint

    model = _hf_model_dir(tmp_path, "model-a")
    other = _hf_model_dir(tmp_path, "model-b", tensor=b"b")
    artifacts = {QKV[0]: materialize_rtn_group128(_weight(0), activation_scale=128.0)}
    out = write_weight_dir(
        str(tmp_path / "wd-src"),
        artifacts,
        algo="rtn",
        x_scale_floor=32.0,
        source=source_fingerprint(model),
    )
    store = load_quant_weights(out)
    assert_source_matches(store, model)
    with pytest.raises(ValueError, match="different checkpoint"):
        assert_source_matches(store, other)
    # The explicit opt-in is the only way through.
    assert_source_matches(store, other, allow_mismatch=True)


def test_missing_source_fingerprint_is_rejected(tmp_path):
    """An old weight-dir without a fingerprint must be regenerated."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 128.0}, name="wd-nosrc")
    _patch_manifest(out, source={})
    with pytest.raises(ValueError, match="no source fingerprint"):
        assert_source_matches(load_quant_weights(out), str(tmp_path))


def test_schema_v1_rejected_with_regenerate_hint(tmp_path):
    """Direct users of the old global-scale schema to regenerate their weights."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 128.0})
    _patch_manifest(out, schema_version=1, x_scales_unique=[128.0])
    with pytest.raises(ValueError, match="Regenerate it"):
        load_quant_weights(out)


def test_unknown_schema_version_rejected(tmp_path):
    """Do not infer a supported schema from absent or unknown version numbers."""
    out = _build(tmp_path, {QKV[0]: 128.0, HEAD: 128.0})
    _patch_manifest(out, schema_version=7)
    with pytest.raises(ValueError, match="unsupported weight-dir schema_version"):
        load_quant_weights(out)
    _patch_manifest(out, schema_version=None)
    with pytest.raises(ValueError, match="no schema_version"):
        load_quant_weights(out)
