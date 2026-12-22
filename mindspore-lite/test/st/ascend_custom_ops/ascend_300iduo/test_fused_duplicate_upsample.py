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
"""FusedDuplicateUpsample case matrix (Atlas 300I Duo).

Unified op with mode attribute (x fp16 NC1HWC0 [N, C, H, W, 16] and
optional crop oh/ow/lh/lw; lh/lw == 0 selects the full H/W):
    mode 0 (plain): 2x2 spatial repeat, C -> C
    mode 1 (sel):   keep odd channels (C -> C/2), then 2x2 spatial repeat
    mode 2 (half):  channel pairs (2c, 2c+1) become output rows (2h, 2h+1)
                    of channel c and the width is doubled
Pure data movement, so the golden is bit-exact (raw uint16 payloads).
NC1HWC0 inputs are registered with a 4-D logical view and 5-D storage
[N, C/16, H, W, 16]; the 4-D storage-descriptor fallback path is covered
explicitly (fb4d_*) for each mode.

The matrix has 284 cases (102 mode 0 + 91 mode 1 + 91 mode 2), including 24
exact Qwen-Image-2.1 VAE quadrant scenarios (4 crop origins per model node:
plain q1152_h45/q1152_h77/q576_h140/q288_h266, sel q1152_h140, half q576_h266).
The case matrix, bit-exact uint16 golden and rejection matrix are defined
inline in this file.
"""

import zlib

import numpy as np

from aclnn_runtime import (ACL_FORMAT_NC1HWC0, BaseCase, pack_nc1hwc0,
                           unpack_nc1hwc0)
from test_utils import PATTERNS, gen

OP = "FusedDuplicateUpsample"


MODE_BY_KIND = {"plain": 0, "sel": 1, "half": 2}
W_LIMIT = {"plain": 1920, "sel": 480, "half": 384}


def _effective_crop(shape, lh, lw):
    h, w = shape[2], shape[3]
    return (h if lh == 0 else lh), (w if lw == 0 else lw)


def _reference_bits(x, kind, oh, ow, lh, lw):
    """Bit-exact golden computed on uint16 views (pure move, no arithmetic)."""
    xb = np.ascontiguousarray(x).view(np.uint16)
    n, c, h, w = xb.shape
    elh, elw = _effective_crop(xb.shape, lh, lw)
    xc = xb[:, :, oh:oh + elh, ow:ow + elw]
    if kind == "plain":
        y = xc
    elif kind == "sel":
        y = xc[:, 1::2]
    elif kind == "half":
        even = xc[:, 0::2]
        odd = xc[:, 1::2]
        y = np.stack((even, odd), axis=3).reshape(n, c // 2, elh * 2, elw)
        y = np.repeat(y, 2, axis=3)
    else:
        raise ValueError(f"unknown kind {kind}")
    if kind in ("plain", "sel"):
        y = np.repeat(np.repeat(y, 2, axis=2), 2, axis=3)
    return np.ascontiguousarray(y).view(np.float16)


def _make(runtime, op, kind, emit_mode, name, shape, crop=(0, 0, 0, 0),
          pattern="normal", seed=0, fallback4d=False, stress=0,
          lazy_ref=False):
    """Build one FusedDuplicateUpsample accuracy case with a bit-exact golden."""
    shape = tuple(int(v) for v in shape)
    oh, ow, lh, lw = (int(v) for v in crop)
    n, c, h, w = shape
    x = gen(shape, pattern, seed)
    ref = None if lazy_ref else _reference_bits(x, kind, oh, ow, lh, lw)
    out_c = c if kind == "plain" else c // 2
    elh, elw = _effective_crop(shape, lh, lw)
    out_h, out_w = 2 * elh, 2 * elw
    out_shape = (n, out_c, out_h, out_w)

    if fallback4d:
        # 4-D storage descriptor fallback: the bytes are still packed NC1HWC0,
        # but view/storage are both described as rank-4 NCHW; tiling takes the
        # 4-D branch and the kernel still reads/writes NC1HWC0 order.
        packed = pack_nc1hwc0(x)
        t_x = runtime.tensor(packed.reshape(n, c, h, w), ACL_FORMAT_NC1HWC0,
                             "x", view_shape=(n, c, h, w),
                             storage_shape=(n, c, h, w))
        t_y = runtime.out(out_shape, np.float16, ACL_FORMAT_NC1HWC0, "y",
                          storage_shape=out_shape)

        def decode(raw):
            raw5 = raw.reshape(n, out_c // 16, out_h, out_w, 16)
            return unpack_nc1hwc0(raw5, channels=out_c)
    else:
        t_x = runtime.tensor_nc1hwc0(x, "x")
        t_y = runtime.out_nc1hwc0(out_shape, np.float16, "y")

        def decode(raw):
            return unpack_nc1hwc0(raw, channels=out_c)

    args = [t_x, oh, ow, lh, lw]
    if emit_mode:
        args.append(int(MODE_BY_KIND[kind]))
    args.append(t_y)

    def check(outs):
        got = np.ascontiguousarray(outs["y"])
        want = _reference_bits(x, kind, oh, ow, lh, lw) if ref is None else ref
        exact = int(got.shape == want.shape and
                    np.array_equal(got.view(np.uint16), want.view(np.uint16)))
        return {
            "shape_match": (int(got.shape == want.shape),
                            got.shape == want.shape),
            "exact_bits": (exact, exact == 1),
        }

    case_name = (f"{name}__{kind}_x{'x'.join(map(str, shape))}"
                 f"_crop{oh}_{ow}_{lh}_{lw}_{pattern}"
                 f"{'_4d' if fallback4d else ''}")
    return BaseCase(case_name, op, args, [t_y], "x".join(map(str, shape)),
                    check, decode={"y": (np.float16, decode)}, seed=seed,
                    refs=None if ref is None else {"y": ref}, stress=stress)


def _meta_out(runtime, n, c_out, h, w, name="y"):
    n = max(0, int(n))
    c_out = max(1, int(c_out))
    h = max(1, int(h))
    w = max(1, int(w))
    view = (n, c_out, h, w)
    storage = (n, max(1, (c_out + 15) // 16), h, w, 16)
    return runtime.tensor_meta(view, np.float16, ACL_FORMAT_NC1HWC0, name,
                               storage_shape=storage)


def reject_case(runtime, op, kind, emit_mode, name, in_view, in_storage=None,
                crop=(0, 0, 0, 0), mode_value=None, dtype=np.float16, seed=0):
    """Metadata-only rejection case: tiling/support-list must refuse."""
    oh, ow, lh, lw = (int(v) for v in crop)
    in_view = tuple(int(v) for v in in_view)
    if in_storage is not None:
        in_storage = tuple(int(v) for v in in_storage)
    t_x = runtime.tensor_meta(in_view, dtype, ACL_FORMAT_NC1HWC0, "x",
                              storage_shape=in_storage)
    if len(in_view) == 4:
        n, c, h, w = in_view
        c_out = c if kind == "plain" else max(1, c // 2)
        # Keep the output descriptor non-empty: aclnn short-circuits the
        # workspace query when the output has zero elements, which would
        # bypass the tiling checks under test.
        out_n = max(1, n)
        out_h = 2 * max(1, (lh or h))
        out_w = 2 * max(1, (lw or w))
    else:
        out_n, c_out, out_h, out_w = 1, (32 if kind == "plain" else 16), 2, 2
    t_y = _meta_out(runtime, out_n, c_out, out_h, out_w)
    args = [t_x, oh, ow, lh, lw]
    if emit_mode:
        mode = MODE_BY_KIND[kind] if mode_value is None else mode_value
        args.append(int(mode))
    args.append(t_y)
    return BaseCase(name, op, args, [], "reject", lambda unused_outs: {},
                    expect_error=True, query_only=True, seed=seed)


def _rejection_cases(runtime, op, kind, emit_mode):
    """Build the shape/crop rejection matrix for one mode."""
    out = []

    def add(name, in_view, **kwargs):
        if emit_mode:
            name = f"{kind}_{name}"
        out.append(reject_case(runtime, op, kind, emit_mode, name, in_view,
                               seed=20000 + MODE_BY_KIND[kind] * 1000
                               + len(out), **kwargs))

    # Rank / layout / last-dim guard
    add("reject_rank2", (32, 16), in_storage=(32, 16))
    add("reject_rank3", (1, 32, 16), in_storage=(1, 32, 16))
    add("reject_rank6", (1, 1, 1, 2, 4, 16), in_storage=(1, 1, 1, 2, 4, 16))
    add("reject_5d_last_dim8", (1, 1, 4, 4, 8), in_storage=(1, 1, 4, 4, 8))
    add("reject_5d_last_dim32", (1, 1, 4, 4, 32), in_storage=(1, 1, 4, 4, 32))
    add("reject_4d_c8", (1, 8, 4, 4), in_storage=(1, 8, 4, 4))
    # Degenerate dimensions
    add("reject_n0", (0, 32, 4, 4))
    add("reject_c0", (1, 0, 4, 4))
    add("reject_h0", (1, 32, 0, 4))
    add("reject_w0", (1, 32, 4, 0))
    # Crop validation
    add("reject_crop_oh_neg", (1, 32, 4, 4), crop=(-1, 0, 4, 4))
    add("reject_crop_ow_neg", (1, 32, 4, 4), crop=(0, -1, 4, 4))
    add("reject_crop_lh_neg", (1, 32, 4, 4), crop=(0, 0, -1, 4))
    add("reject_crop_lw_neg", (1, 32, 4, 4), crop=(0, 0, 4, -1))
    add("reject_crop_h_overflow", (1, 32, 4, 4), crop=(3, 0, 2, 4))
    add("reject_crop_w_overflow", (1, 32, 4, 4), crop=(0, 3, 4, 2))
    add("reject_crop_lh0_with_oh", (1, 32, 4, 4), crop=(1, 0, 0, 4))
    add("reject_crop_lw0_with_ow", (1, 32, 4, 4), crop=(0, 1, 4, 0))
    # Task-count overflow: n*c1(*/2)*h = 65536*65536 = 2^32 > UINT32_MAX
    ov_shape = ((1, 1048576, 65536, 4) if kind == "plain"
                else (1, 2097152, 65536, 4))
    add("reject_rows_overflow", ov_shape)
    # UB width ceiling for this mode (w = max+1 must be refused)
    add("reject_w_ub", (1, 32, 1, W_LIMIT[kind] + 1))
    # Channel-count constraint of the channel-folding modes
    if kind in ("sel", "half"):
        add("reject_c1_odd_16", (1, 16, 4, 4))
        add("reject_c1_odd_48", (1, 48, 4, 4))
        add("reject_4d_c1_odd", (1, 48, 4, 4), in_storage=(1, 48, 4, 4))
    # Input dtype
    add("reject_dtype_fp32", (1, 32, 4, 4), dtype=np.float32)
    if emit_mode:
        # mode attribute domain is {0 plain, 1 sel, 2 half}
        add("reject_mode_neg", (1, 32, 4, 4), mode_value=-1)
        add("reject_mode_3", (1, 32, 4, 4), mode_value=3)
    return out


def build_cases(runtime, op, kind, emit_mode=False):
    """Full scenario matrix for one op flavour (shape/crop/boundary/reject)."""
    if kind not in MODE_BY_KIND:
        raise ValueError(f"unknown kind {kind}")
    specs = []

    def add(name, shape, crop=(0, 0, 0, 0), pattern="normal",
            fallback4d=False, stress=0):
        specs.append({"name": name, "shape": tuple(shape),
                      "crop": tuple(crop), "pattern": pattern,
                      "fallback4d": fallback4d, "stress": stress,
                      "seed": 10000 + MODE_BY_KIND[kind] * 4096
                      + zlib.crc32(name.encode()) % 10000})

    # A. Deployment-like shapes
    if kind == "plain":
        add("deploy_512x64", (1, 512, 64, 64))
        add("deploy_512x32_crop", (1, 512, 32, 32), (4, 4, 24, 24))
    else:
        add("deploy_512x32", (1, 512, 32, 32))
        add("deploy_512x32_crop", (1, 512, 32, 32), (4, 4, 24, 24))

    # A0. Exact Qwen-Image-2.1 VAE quadrant graph scenarios.
    # The decoder splits the image into four overlapping quadrants; every rank
    # sees the same geometry with a different crop origin (r0=(0,0),
    # r1=(0,6), r2=(6,0), r3=(6,6)).  The crop halo is 12 latent pixels
    # (6 per side after the 2x upsample) and lh/lw are the pre-upsample crop
    # sizes.
    origins = ((0, 0), (0, 6), (6, 0), (6, 6))
    if kind == "plain":
        model_specs = (
            ("q1152_h45", (1, 1152, 45, 45), 39),
            ("q1152_h77", (1, 1152, 77, 77), 71),
            ("q576_h140", (1, 576, 140, 140), 134),
            ("q288_h266", (1, 288, 266, 266), 260),
        )
    elif kind == "sel":
        model_specs = (("q1152_h140", (1, 1152, 140, 140), 134),)
    else:
        model_specs = (("q576_h266", (1, 576, 266, 266), 260),)
    for label, shape, crop_hw in model_specs:
        for rank, (oh, ow) in enumerate(origins):
            # Model cases are large; compute the bit-exact golden lazily in
            # the check instead of keeping a second copy per origin resident.
            specs.append({
                "name": f"model_{label}_r{rank}",
                "shape": tuple(shape),
                "crop": (oh, ow, crop_hw, crop_hw),
                "pattern": "normal",
                "fallback4d": False,
                "stress": 0,
                "lazy_ref": True,
                "seed": 10000 + MODE_BY_KIND[kind] * 4096
                + zlib.crc32(f"model_{label}_r{rank}".encode()) % 10000,
            })
    # B. Batch (N > 1)
    for shape in ((2, 32, 3, 5), (3, 64, 5, 7), (2, 32, 1, 1)):
        add("batch_" + "x".join(map(str, shape)), shape)
    # C. Channel sweep (c1 block boundary; sel/half need even c1)
    channels = (16, 32, 48, 64, 128, 256, 512) if kind == "plain" \
        else (32, 64, 96, 128, 256, 512)
    for c in channels:
        add(f"chan_{c}", (1, c, 3, 4))
    # D. Spatial sweep (task-block and row/warp boundaries)
    for h, w in ((1, 1), (1, 2), (2, 1), (2, 3), (3, 4), (4, 5), (7, 8),
                 (8, 8), (9, 15), (15, 16), (16, 16), (17, 33), (31, 31),
                 (32, 32), (33, 17), (64, 64)):
        add(f"sp_{h}x{w}", (1, 32, h, w))
    # E. UB width ceiling: max accepted width per mode
    if kind == "plain":
        add("wmax_1920", (1, 16, 1, 1920))
    elif kind == "sel":
        add("wmax_480", (1, 32, 1, 480))
    else:
        add("wmax_384", (1, 32, 1, 384))
    # F. Crop sweep: full/default, origin, partial, edge, 1x1, single-axis
    for crop in ((0, 0, 0, 0), (0, 0, 8, 8), (0, 0, 4, 4), (2, 3, 4, 5),
                 (4, 3, 4, 5), (0, 0, 0, 4), (0, 0, 4, 0), (1, 1, 7, 7),
                 (3, 5, 1, 1), (7, 7, 1, 1), (0, 0, 6, 7)):
        add(f"crop_{crop[0]}_{crop[1]}_{crop[2]}_{crop[3]}", (1, 32, 8, 8),
            crop)
    # G. 4-D descriptor fallback path (packed bytes described as rank-4)
    base_c = 32
    add("fb4d_full", (1, base_c, 3, 4), fallback4d=True)
    add("fb4d_crop", (1, base_c, 2, 3), (1, 1, 1, 2), fallback4d=True)
    if kind == "plain":
        add("fb4d_c16", (1, 16, 2, 3), fallback4d=True)
    # H. Data patterns at a nominal shape with a partial crop
    pat_shape = (1, 32, 4, 5) if kind == "plain" else (1, 64, 4, 5)
    for pat in PATTERNS:
        add(f"pat_{pat}", pat_shape, (1, 1, 2, 3), pattern=pat)
    # I. Soak / determinism stress
    add("stress_soak", (1, 64, 4, 5), (1, 1, 3, 4), stress=3)

    out = [_make(runtime, op, kind, emit_mode, **spec) for spec in specs]
    out.extend(_rejection_cases(runtime, op, kind, emit_mode))
    return out


def cases(runtime):
    """Full matrix for mode 0/1/2: deployment, batch, channel/spatial/crop
    boundaries, 4-D fallback, patterns, stress, and rejection cases."""
    out = []
    for kind in ("plain", "sel", "half"):
        out.extend(build_cases(runtime, OP, kind, emit_mode=True))
    return out
