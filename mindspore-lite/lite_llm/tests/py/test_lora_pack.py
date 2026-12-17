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
"""Tests for LoRA packing, Q8_0 unpack, alignment, and layout reuse."""

from collections import OrderedDict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lora.lora_layout import (
    ALIGNMENT,
    END_TO_END_RANK,
    GROUP_SIZE,
    canonical_meta,
    jcs_dumps,
    load_lora_meta_bytes,
    lora_id_from_meta_bytes,
    meta_tensor_name,
    validate_ab_shapes,
    validate_meta,
)
from lora.lora_pack import (
    extract_q8_0_weight_and_scale,
    pack_tensors,
    pack_tensors_with_meta,
)


@pytest.mark.parametrize(("suffix", "dtype"), [
    ("lora_a/weight", np.float16),
    ("lora_a/scale", np.int8),
    ("lora_b/weight", np.int8),
])
def test_packing_rejects_wrong_role_dtype(suffix, dtype):
    """A payload cannot claim a dtype incompatible with its kernel role."""
    from lora.lora_pack import pack_tensor_map
    tensors = _module_tensors(0, "self_attn/q_proj", 128, 128)
    name = meta_tensor_name(0, "self_attn/q_proj", suffix)
    tensors[name] = tensors[name].astype(dtype)
    with pytest.raises(ValueError, match="must have dtype"):
        pack_tensor_map(tensors)


@pytest.mark.parametrize("name", ["adapter.other.weight.lora_a", "blk.0.attn_q.lora_b"])
def test_unsupported_lora_tensor_names_rejected(monkeypatch, name):
    """An adapter with unrecognized LoRA tensors must not be partially exported."""
    pytest.importorskip("gguf")
    from utils import gguf_mapping
    from lora.lora_pack import collect_lora_tensors_from_gguf
    monkeypatch.setattr(gguf_mapping, "open_gguf_reader",
                        lambda _: SimpleNamespace(tensors=[SimpleNamespace(name=name)]))
    with pytest.raises(ValueError, match="unsupported LoRA tensor name"):
        collect_lora_tensors_from_gguf("adapter.gguf")




def test_write_lora_meta_temp_removes_file_when_write_fails(tmp_path, monkeypatch):
    """Failed meta writes must not leave .lora_meta_* temps behind."""
    from lora import lora_pack
    from utils import msl_pack

    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"adapter")
    output = tmp_path / "adapter.msl"
    metadata = tmp_path / "layout.meta"
    before = {path.name for path in tmp_path.iterdir()}

    def boom_fdopen(fd, mode):
        raise OSError("disk full")

    monkeypatch.setattr(lora_pack.os, "fdopen", boom_fdopen)
    monkeypatch.setattr(
        lora_pack, "collect_lora_tensors_from_gguf",
        lambda unused: _module_tensors(0, "self_attn/q_proj", 128, 128))
    monkeypatch.setattr(msl_pack, "pack_lora_adapter_msl", lambda **kwargs: None)
    with pytest.raises(OSError, match="disk full"):
        lora_pack.export_lora_package(str(adapter), str(output), str(metadata))
    leftover = [
        path.name for path in tmp_path.iterdir()
        if path.name not in before and path.name.startswith(".lora_meta_")
    ]
    assert leftover == [], leftover


def test_adapter_export_preserves_unrelated_temporary_files(tmp_path, monkeypatch):
    """A failing export must not overwrite or remove another process's files."""
    from lora import lora_pack
    from utils import msl_pack
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"adapter")
    output = tmp_path / "adapter.msl"
    unrelated = tmp_path / "adapter.msl.tmp"
    unrelated.write_bytes(b"other process")
    monkeypatch.setattr(lora_pack, "collect_lora_tensors_from_gguf",
                        lambda _: _module_tensors(0, "self_attn/q_proj", 128, 128))

    def fail_pack(**kwargs):
        with open(kwargs["output_path"], "wb") as handle:
            handle.write(b"partial")
        raise OSError("failed pack")

    monkeypatch.setattr(msl_pack, "pack_lora_adapter_msl", fail_pack)
    with pytest.raises(OSError, match="failed pack"):
        lora_pack.export_lora_package(str(adapter), str(output))
    assert unrelated.read_bytes() == b"other process"
    assert not output.exists()


def test_adapter_export_leaves_other_temporary_outputs_untouched(tmp_path, monkeypatch):
    """Publishing both outputs must not reuse predictable temporary paths."""
    from lora import lora_pack
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"adapter")
    output = tmp_path / "adapter.msl"
    metadata = tmp_path / "layout.json"
    sentinels = [tmp_path / "adapter.msl.tmp", tmp_path / "layout.json.tmp"]
    for path in sentinels:
        path.write_bytes(b"other process")
    monkeypatch.setattr(lora_pack, "collect_lora_tensors_from_gguf",
                        lambda _: _module_tensors(0, "self_attn/q_proj", 128, 128))
    lora_pack.export_lora_package(str(adapter), str(output), str(metadata))
    assert output.is_file()
    assert load_lora_meta_bytes(str(metadata))[0]["num_tensors"] == 3
    assert all(path.read_bytes() == b"other process" for path in sentinels)


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("failure", ["directory", "permission"])
def test_adapter_export_rolls_back_failed_layout_publish(tmp_path, monkeypatch, existing, failure):
    """A failed layout publish preserves any existing package."""
    from lora import lora_pack
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"adapter")
    output = tmp_path / "adapter.msl"
    metadata = tmp_path / "layout.json"
    if existing:
        output.write_bytes(b"old package")
    if failure == "directory":
        metadata.mkdir()
        (metadata / "keep").write_bytes(b"old layout")
    else:
        metadata.write_bytes(b"old layout")
        replace = lora_pack.os.replace

        def fail_layout(src, dst):
            if str(dst) == str(metadata):
                raise PermissionError("layout is not writable")
            return replace(src, dst)

        monkeypatch.setattr(lora_pack.os, "replace", fail_layout)
    monkeypatch.setattr(lora_pack, "collect_lora_tensors_from_gguf",
                        lambda _: _module_tensors(0, "self_attn/q_proj", 128, 128))
    with pytest.raises(OSError):
        lora_pack.export_lora_package(str(adapter), str(output), str(metadata))
    if existing:
        assert output.read_bytes() == b"old package"
    else:
        assert not output.exists()
    assert (metadata / "keep" if failure == "directory" else metadata).read_bytes() == b"old layout"


def test_adapter_export_replaces_existing_pair(tmp_path, monkeypatch):
    """Both outputs are replaced after a successful publish."""
    from lora import lora_pack
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"adapter")
    output = tmp_path / "adapter.msl"
    metadata = tmp_path / "layout.json"
    output.write_bytes(b"old package")
    metadata.write_bytes(b"old layout")
    monkeypatch.setattr(lora_pack, "collect_lora_tensors_from_gguf",
                        lambda _: _module_tensors(0, "self_attn/q_proj", 128, 128))
    lora_pack.export_lora_package(str(adapter), str(output), str(metadata))
    assert output.read_bytes() != b"old package"
    assert load_lora_meta_bytes(str(metadata))[0]["num_tensors"] == 3


def test_adapter_export_retains_backup_if_restore_fails(tmp_path, monkeypatch):
    """Keep the original package backup if restoration fails."""
    from lora import lora_pack
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"adapter")
    output = tmp_path / "adapter.msl"
    metadata = tmp_path / "layout.json"
    output.write_bytes(b"old package")
    metadata.write_bytes(b"old layout")
    replace = lora_pack.os.replace

    def fail_publish_and_restore(src, dst):
        if str(dst) == str(metadata) or Path(src).name.startswith(".lora_backup_"):
            raise PermissionError("injected failure")
        return replace(src, dst)

    monkeypatch.setattr(lora_pack.os, "replace", fail_publish_and_restore)
    monkeypatch.setattr(lora_pack, "collect_lora_tensors_from_gguf",
                        lambda _: _module_tensors(0, "self_attn/q_proj", 128, 128))
    with pytest.raises(RuntimeError, match="original package backup"):
        lora_pack.export_lora_package(str(adapter), str(output), str(metadata))
    assert metadata.read_bytes() == b"old layout"
    backups = list(tmp_path.glob(".lora_backup_*"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == b"old package"


@pytest.mark.parametrize("collision", ["source_msl", "source_meta", "outputs", "case", "symlink", "hardlink"])
def test_adapter_export_rejects_path_collisions_before_writing(tmp_path, collision):
    """Aliased destinations cannot replace the adapter or each other."""
    from lora.lora_pack import export_lora_package
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"original adapter")
    output = tmp_path / "adapter.msl"
    metadata = tmp_path / "layout.json"
    if collision == "source_msl":
        output = adapter
    elif collision == "source_meta":
        metadata = adapter
    elif collision == "outputs":
        metadata = output
    elif collision == "case":
        metadata = output.with_name(output.name.upper())
    elif collision == "symlink":
        metadata.symlink_to(adapter)
    else:
        metadata.hardlink_to(adapter)
    with pytest.raises(ValueError, match="same file"):
        export_lora_package(str(adapter), str(output), str(metadata))
    assert adapter.read_bytes() == b"original adapter"
    if output != adapter:
        assert not output.exists()


@pytest.mark.parametrize("resource", ["lora_weights.bin", "lora_meta.json"])
def test_pack_gguf_rejects_source_as_output(tmp_path, resource):
    """The directory-based packer must not replace its input GGUF."""
    from lora.lora_pack import pack_gguf
    adapter = tmp_path / resource
    adapter.write_bytes(b"original adapter")
    with pytest.raises(ValueError, match="same file"):
        pack_gguf(str(adapter), str(tmp_path))
    assert adapter.read_bytes() == b"original adapter"
    assert not (tmp_path / ("lora_meta.json" if resource == "lora_weights.bin" else "lora_weights.bin")).exists()


def test_pack_tensors_rejects_aliased_outputs(tmp_path):
    """The two directory-based outputs cannot alias each other."""
    weights = tmp_path / "lora_weights.bin"
    weights.write_bytes(b"original")
    (tmp_path / "lora_meta.json").symlink_to(weights)
    with pytest.raises(ValueError, match="same file"):
        pack_tensors(_module_tensors(0, "self_attn/q_proj", 128, 128), str(tmp_path))
    assert weights.read_bytes() == b"original"


@pytest.mark.parametrize("packer", ["adapter", "gguf", "tensors"])
def test_weight_output_never_overwrites_reference_layout(tmp_path, packer):
    """The reference input cannot be overwritten by the weight output."""
    from lora.lora_pack import export_lora_package, pack_gguf

    reference = tmp_path / "lora_weights.bin"
    reference.write_bytes(b"original reference")
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"original adapter")
    with pytest.raises(ValueError, match="same file"):
        if packer == "adapter":
            export_lora_package(str(adapter), str(reference), ref_meta_path=str(reference))
        elif packer == "gguf":
            pack_gguf(str(adapter), str(tmp_path), ref_meta_path=str(reference))
        else:
            pack_tensors_with_meta({}, str(reference), str(tmp_path))
    assert reference.read_bytes() == b"original reference"
    assert adapter.read_bytes() == b"original adapter"


@pytest.mark.parametrize("collision", ["same", "symlink", "hardlink"])
@pytest.mark.parametrize("packer", ["adapter", "gguf", "tensors"])
def test_meta_output_never_overwrites_reference_layout(tmp_path, collision, packer):
    """Protect the reference layout from every output path alias."""
    from lora.lora_pack import export_lora_package, pack_gguf
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    reference = tmp_path / "reference.json"
    reference.write_bytes(b"original reference")
    metadata = output_dir / "lora_meta.json"
    if collision == "same":
        reference.rename(metadata)
        reference = metadata
    elif collision == "symlink":
        metadata.symlink_to(reference)
    else:
        metadata.hardlink_to(reference)
    adapter = tmp_path / "adapter.gguf"
    adapter.write_bytes(b"original adapter")
    with pytest.raises(ValueError, match="same file"):
        if packer == "adapter":
            export_lora_package(str(adapter), str(output_dir / "task.msl"), str(metadata), str(reference))
        elif packer == "gguf":
            pack_gguf(str(adapter), str(output_dir), str(reference))
        else:
            pack_tensors_with_meta({}, str(reference), str(output_dir))
    assert reference.read_bytes() == b"original reference"
    assert not (output_dir / "lora_weights.bin").exists()
    assert not (output_dir / "task.msl").exists()


def _q8_0_blocks(rows, cols, scale=0.5):
    """Build raw Q8_0 bytes with a constant scale and increasing int8 values."""
    assert cols % GROUP_SIZE == 0
    blocks = cols // GROUP_SIZE
    payload = np.zeros((rows, blocks, 34), dtype=np.uint8)
    scale_bits = np.array([scale], dtype=np.float16).view(np.uint8)
    for row in range(rows):
        for block in range(blocks):
            payload[row, block, :2] = scale_bits
            values = np.arange(GROUP_SIZE, dtype=np.int8) + np.int8((row + block) % 7)
            payload[row, block, 2:] = values.view(np.uint8)
    return payload.reshape(-1)


def test_extract_q8_0_transposes_weight_and_scale():
    """Q8_0 blocks unpack to transposed INT8 weight and FP16 scale."""
    rows, cols = 16, 32
    raw = _q8_0_blocks(rows, cols, scale=0.25)
    qweight, scale = extract_q8_0_weight_and_scale(raw, (rows, cols))
    assert qweight.shape == (cols, rows)
    assert scale.shape == (cols // GROUP_SIZE, rows)
    assert qweight.dtype == np.int8
    assert scale.dtype == np.float16
    assert scale[0, 0] == np.float16(0.25)
    # First logical row, first group stays in column 0 after transpose.
    expected = (np.arange(GROUP_SIZE, dtype=np.int8) + np.int8(0)).tolist()
    assert qweight[:GROUP_SIZE, 0].tolist() == expected


@pytest.mark.parametrize("byte_order", ["I", "S"])
def test_collect_q8_scales_respects_reader_byte_order(monkeypatch, byte_order):
    """Packed scales retain their values for both GGUF reader byte orders."""
    gguf = pytest.importorskip("gguf")
    from utils import gguf_mapping
    from lora.lora_pack import collect_lora_tensors_from_gguf
    raw = _q8_0_blocks(END_TO_END_RANK, 128, scale=0.25).reshape(-1, 34)
    if byte_order == "S":
        raw[:, :2] = raw[:, :2][:, ::-1]
    tensors = [
        SimpleNamespace(name="blk.0.attn_q.weight.lora_a", shape=np.array([128, END_TO_END_RANK]),
                        tensor_type=gguf.GGMLQuantizationType.Q8_0, data=raw),
        SimpleNamespace(name="blk.0.attn_q.weight.lora_b", shape=np.array([END_TO_END_RANK, 128]),
                        tensor_type=gguf.GGMLQuantizationType.F16,
                        data=np.ones((128, END_TO_END_RANK), dtype=np.float16)),
    ]
    monkeypatch.setattr(gguf_mapping, "open_gguf_reader",
                        lambda _: SimpleNamespace(tensors=tensors, byte_order=byte_order))
    packed = collect_lora_tensors_from_gguf("adapter.gguf", fold_scale=False)
    scale = packed[meta_tensor_name(0, "self_attn/q_proj", "lora_a/scale")]
    np.testing.assert_array_equal(scale, np.full((4, END_TO_END_RANK), 0.25, dtype=np.float16))


def _module_tensors(layer, proj, in_features, out_features, rank=END_TO_END_RANK):
    """Build one valid A/B/scale set for packing tests."""
    qweight = np.arange(in_features * rank, dtype=np.int8).reshape(in_features, rank)
    scale = np.ones((in_features // GROUP_SIZE, rank), dtype=np.float16)
    b_weight = np.arange(rank * out_features, dtype=np.float16).reshape(rank, out_features)
    return OrderedDict((
        (meta_tensor_name(layer, proj, "lora_a/weight"), qweight),
        (meta_tensor_name(layer, proj, "lora_a/scale"), scale),
        (meta_tensor_name(layer, proj, "lora_b/weight"), b_weight),
    ))


def test_pack_tensors_aligns_and_roundtrips(tmp_path):
    """Packed offsets and total size stay 32-byte aligned and round-trip."""
    tensors = _module_tensors(0, "self_attn/q_proj", 128, 128)
    tensors.update(_module_tensors(0, "mlp/down_proj", 128, 256))
    meta = pack_tensors(tensors, str(tmp_path))
    assert meta["total_bytes"] % ALIGNMENT == 0
    assert meta["format_name"] == "mslite_lora"
    assert meta["format_version"] == "0.1"
    assert meta["rank"] == 16
    offsets = [entry["offset"] for entry in meta["tensors"]]
    assert all(offset % ALIGNMENT == 0 for offset in offsets)
    blob = (tmp_path / "lora_weights.bin").read_bytes()
    meta_bytes = (tmp_path / "lora_meta.json").read_bytes()
    assert len(blob) == meta["total_bytes"]
    assert meta_bytes.endswith(b"}") and not meta_bytes.endswith(b"}\n")
    assert not meta_bytes.startswith(b"\xef\xbb\xbf")
    assert "group_size" not in meta
    assert "weights_sha256" not in meta
    assert "lora_id" not in meta
    assert meta_bytes == jcs_dumps(canonical_meta(meta))
    assert len(lora_id_from_meta_bytes(meta_bytes)) == 64
    for entry in meta["tensors"]:
        raw = blob[entry["offset"]:entry["offset"] + entry["size"]]
        array = tensors[entry["name"]]
        assert raw == array.tobytes()


def test_pack_tensors_with_meta_rejects_shape_change(tmp_path):
    """Reuse of a layout rejects tensors whose shapes changed."""
    tensors = _module_tensors(0, "self_attn/q_proj", 128, 128)
    pack_tensors(tensors, str(tmp_path / "first"))
    meta_path = tmp_path / "first" / "lora_meta.json"
    broken = OrderedDict(tensors)
    name = meta_tensor_name(0, "self_attn/q_proj", "lora_b/weight")
    broken[name] = np.zeros((END_TO_END_RANK, 256), dtype=np.float16)
    with pytest.raises(ValueError, match="input-lora-meta mismatch|total_bytes|shape"):
        pack_tensors_with_meta(broken, str(meta_path), str(tmp_path / "second"))


def test_pack_tensors_with_meta_rejects_missing_tensor(tmp_path):
    """Reuse of a layout rejects a package missing required tensors."""
    tensors = _module_tensors(0, "self_attn/q_proj", 128, 128)
    pack_tensors(tensors, str(tmp_path / "first"))
    meta_path = tmp_path / "first" / "lora_meta.json"
    incomplete = OrderedDict(list(tensors.items())[:-1])
    with pytest.raises(ValueError, match="input-lora-meta mismatch|num_tensors|missing"):
        pack_tensors_with_meta(incomplete, str(meta_path), str(tmp_path / "second"))


def test_layout_mismatch_preserves_existing_package(tmp_path):
    """A failed repack in the reference directory leaves both files intact."""
    tensors = _module_tensors(0, "self_attn/q_proj", 128, 128)
    pack_tensors(tensors, str(tmp_path))
    meta_path = tmp_path / "lora_meta.json"
    weights_path = tmp_path / "lora_weights.bin"
    meta_before, weights_before = meta_path.read_bytes(), weights_path.read_bytes()
    incomplete = OrderedDict(list(tensors.items())[:-1])
    with pytest.raises(ValueError):
        pack_tensors_with_meta(incomplete, str(meta_path), str(tmp_path))
    assert meta_path.read_bytes() == meta_before
    assert weights_path.read_bytes() == weights_before


def test_validate_meta_rejects_overlap_and_rank():
    """Invalid rank, K alignment, and overlapping offsets are rejected."""
    with pytest.raises(ValueError, match="divisible by 128"):
        validate_ab_shapes([64, 16], [2, 16], [16, 128])
    with pytest.raises(ValueError, match="rank must be 16"):
        validate_ab_shapes([128, 32], [4, 32], [32, 128])
    bad = {
        "format_name": "mslite_lora",
        "format_version": "0.1",
        "rank": 16,
        "num_tensors": 2,
        "total_bytes": 64,
        "tensors": [
            {"name": "a", "shape": [16, 2], "dtype": "int8", "offset": 0, "size": 32},
            {"name": "b", "shape": [16, 2], "dtype": "int8", "offset": 16, "size": 32},
        ],
    }
    with pytest.raises(ValueError, match="overlapping|aligned"):
        validate_meta(bad)


def test_validate_meta_rejects_non16_rank():
    """The shared layout identity pins rank to the end-to-end value."""
    meta = {
        "format_name": "mslite_lora",
        "format_version": "0.1",
        "rank": 32,
        "num_tensors": 1,
        "total_bytes": 2048,
        "tensors": [
            {"name": "a", "shape": [128, 16], "dtype": "int8", "offset": 0, "size": 2048},
        ],
    }
    with pytest.raises(ValueError, match="rank must be 16"):
        validate_meta(meta)


def test_msl_pack_accepts_lora_container_version(tmp_path):
    """LoRA packages are v1 containers with model.format_version 1.0."""
    import utils.msl_pack as mp
    out = tmp_path / "lora.msl"
    mp.pack(str(out), {"model.format_version": "1.0", "package.kind": "lora"}, [])
    version = int.from_bytes(out.read_bytes()[4:8], "little")
    assert version == mp.VERSION
    kv = mp.unpack(str(out), str(tmp_path / "unpacked"))
    assert kv["model.format_version"] == "1.0"


def test_adapter_package_contains_layout_and_weights_without_digest(tmp_path):
    """Adapter packages preserve their payload without a weight digest."""
    import utils.msl_pack as mp

    meta = b'{"layout":"example"}'
    weights = b"\x01\x02\x03\x04"
    output = tmp_path / "adapter.msl"
    mp.pack_lora_adapter_msl(str(output), meta, weights, "layout-id")
    extracted = tmp_path / "unpacked"
    kv = mp.unpack(str(output), str(extracted))
    assert kv["lora_id"] == "layout-id"
    assert kv["lora.total_bytes"] == len(weights)
    assert "lora.weight_sha256" not in kv
    assert (extracted / "lora_meta.json").read_bytes() == meta
    assert (extracted / "lora_weights.bin").read_bytes() == weights


def test_pack_tensors_is_stable_under_reversed_input(tmp_path):
    """Independently packing a reversed tensor map yields the same layout bytes."""
    tensors = _module_tensors(0, "self_attn/q_proj", 128, 128)
    tensors.update(_module_tensors(0, "mlp/down_proj", 128, 256))
    pack_tensors(tensors, str(tmp_path / "forward"))
    reversed_map = OrderedDict(reversed(list(tensors.items())))
    pack_tensors(reversed_map, str(tmp_path / "reversed"))
    assert (tmp_path / "forward" / "lora_meta.json").read_bytes() == (
        tmp_path / "reversed" / "lora_meta.json"
    ).read_bytes()
    assert (tmp_path / "forward" / "lora_weights.bin").read_bytes() == (
        tmp_path / "reversed" / "lora_weights.bin"
    ).read_bytes()
    names = [entry["name"] for entry in json.loads((tmp_path / "forward" / "lora_meta.json").read_text())["tensors"]]
    assert names == sorted(names)


def test_fold_lora_scale_multiplies_b_weights():
    """Training scale is folded into B and leaves A untouched."""
    from lora.lora_pack import fold_lora_scale, lora_scale_factor
    tensors = _module_tensors(0, "self_attn/q_proj", 128, 128)
    scale = lora_scale_factor(32, 16, use_rslora=False)
    assert scale == 2.0
    folded = fold_lora_scale(tensors, scale)
    a_name = meta_tensor_name(0, "self_attn/q_proj", "lora_a/weight")
    b_name = meta_tensor_name(0, "self_attn/q_proj", "lora_b/weight")
    assert np.array_equal(folded[a_name], tensors[a_name])
    expected = (tensors[b_name].astype(np.float32) * np.float32(2.0)).astype(np.float16)
    assert np.array_equal(folded[b_name], expected)
    rs_scale = lora_scale_factor(16, 16, use_rslora=True)
    assert abs(rs_scale - 4.0) < 1e-6


@pytest.mark.parametrize(("value", "scale"), [
    (65504.0, 2.0), (65505.0, 1.0), (float("inf"), 1.0), (float("nan"), 1.0), (1.0, float("inf")),
])
def test_fold_lora_scale_rejects_unrepresentable_b(value, scale):
    """Scaling overflow, inf or nan in the B tensor is rejected, not clamped."""
    from lora.lora_pack import fold_lora_scale
    name = meta_tensor_name(0, "self_attn/q_proj", "lora_b/weight")
    tensors = OrderedDict(((name, np.array([[value]], dtype=np.float32)),))
    with pytest.raises(ValueError, match="scaled LoRA B tensor.*lora_b/weight"):
        fold_lora_scale(tensors, scale)


def test_fold_lora_scale_accepts_float16_limit():
    """The largest finite fp16 value (65504) survives the fold unchanged."""
    from lora.lora_pack import fold_lora_scale
    name = meta_tensor_name(0, "self_attn/q_proj", "lora_b/weight")
    folded = fold_lora_scale(OrderedDict(((name, np.array([[32752.0]], dtype=np.float32)),)), 2.0)
    assert folded[name][0, 0] == 65504.0


def test_pack_tensors_with_meta_rejects_layout_drift(tmp_path):
    """A reference layout is compared after independent derivation, not copied."""
    tensors = _module_tensors(0, "self_attn/q_proj", 128, 128)
    pack_tensors(tensors, str(tmp_path / "first"))
    meta_path = tmp_path / "first" / "lora_meta.json"
    other = _module_tensors(0, "self_attn/k_proj", 128, 128)
    with pytest.raises(ValueError, match="input-lora-meta mismatch|tensor"):
        pack_tensors_with_meta(other, str(meta_path), str(tmp_path / "second"))
    assert not (tmp_path / "second" / "lora_meta.json").exists()
    assert not (tmp_path / "second" / "lora_weights.bin").exists()



def test_layout_difference_reports_aligned_offset_and_tensor(tmp_path):
    """Report the tensor and offsets when equal-sized layouts differ."""
    tensors = _module_tensors(0, "self_attn/q_proj", 128, 128)
    pack_tensors(tensors, str(tmp_path / "first"))
    reference = tmp_path / "first" / "lora_meta.json"
    meta = json.loads(reference.read_bytes())
    first, second = meta["tensors"][:2]
    first["offset"], second["offset"] = second["size"], first["offset"]
    reference.write_bytes(jcs_dumps(meta))
    with pytest.raises(ValueError) as error:
        pack_tensors_with_meta(tensors, str(reference), str(tmp_path / "second"))
    message = str(error.value)
    assert first["name"] in message
    assert "offset" in message
    assert f"expected {first['offset']}" in message
    assert "actual 0" in message
    assert not (tmp_path / "second" / "lora_weights.bin").exists()


def test_validate_meta_rejects_group_size_and_unknown_fields():
    """Shared layout files must omit group_size and unknown keys."""
    tensors = [
        {"name": "a", "shape": [128, 16], "dtype": "int8", "offset": 0, "size": 2048},
    ]
    base = {
        "format_name": "mslite_lora",
        "format_version": "0.1",
        "rank": 16,
        "num_tensors": 1,
        "total_bytes": 2048,
        "tensors": tensors,
    }
    with pytest.raises(ValueError, match="group_size"):
        validate_meta(dict(base, group_size=32))
    with pytest.raises(ValueError, match="unknown fields"):
        validate_meta(dict(base, extra=1))


def test_load_lora_meta_preserves_canonical_bytes(tmp_path):
    """Canonical layout loading preserves the exact bytes used for the ID."""
    meta = pack_tensors(_module_tensors(0, "self_attn/q_proj", 128, 128), str(tmp_path))
    meta_path = tmp_path / "lora_meta.json"
    payload = meta_path.read_bytes()
    loaded, exact_bytes = load_lora_meta_bytes(str(meta_path))
    assert loaded == canonical_meta(meta)
    assert exact_bytes == payload


@pytest.mark.parametrize("encoding", [
    "spaces", "newline", "key_order", "tensor_order", "escape", "duplicate_key", "number",
])
def test_load_lora_meta_rejects_noncanonical_bytes(tmp_path, encoding):
    """Equivalent JSON cannot silently change the shared layout's byte identity."""
    meta = pack_tensors(_module_tensors(0, "self_attn/q_proj", 128, 128), str(tmp_path))
    meta_path = tmp_path / "lora_meta.json"
    canonical = canonical_meta(meta)
    payload = meta_path.read_bytes()
    if encoding == "spaces":
        payload = json.dumps(canonical, sort_keys=True).encode()
    elif encoding == "newline":
        payload += b"\n"
    elif encoding == "key_order":
        payload = json.dumps(canonical, separators=(",", ":")).encode()
    elif encoding == "tensor_order":
        canonical["tensors"].reverse()
        payload = jcs_dumps(canonical)
    elif encoding == "escape":
        payload = payload.replace(b"/model", b"\\/model")
    elif encoding == "duplicate_key":
        payload = payload.replace(b'"rank":16', b'"rank":16,"rank":16')
    else:
        payload = payload.replace(b'"rank":16', b'"rank":16.0')
    meta_path.write_bytes(payload)
    with pytest.raises(ValueError, match="canonical"):
        load_lora_meta_bytes(str(meta_path))
    assert meta_path.read_bytes() == payload
