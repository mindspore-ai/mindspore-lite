/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef FUSED_L2_NORM_SCALE_H
#define FUSED_L2_NORM_SCALE_H

#include "kernel_operator.h"                  // NOLINT(build/include_subdir)
#include "fused_l2_norm_scale_tiling_data.h"  // NOLINT(build/include_subdir)

using namespace AscendC;  // NOLINT(build/namespaces)

namespace FusedL2NormScale {

// ---------------------------------------------------------------------------
// FusedL2NormScale: per-row L2 normalisation with an output scale for Atlas
// 300I Duo (dav_m200). Pure-vector kernel (AICore task, no Cube).
//
// Math (per row, x is fp16, everything in the reduction is fp32):
//   s    = sum_d x[d]^2                       (fp32, x promoted in-kernel)
//   inv  = scale / sqrt(s + eps)
//   y[d] = fp16(float(x[d]) * inv)            (one fp16 rounding at the output)
// The Qwen3.5 GDN site uses eps = 1e-6 and scale = 1/sqrt(head_dim) with
// head_dim = 128.
//
// Layout / execution model (ND, rows = every dim but the last):
//   - Rows are striped over cores in blocks of rowBlock rows. Each block is a
//     contiguous [rows, d] slice of the flat [m, d] buffer, so both the copy-in
//     and the copy-out are ONE contiguous DataCopy (d % 64 == 0 keeps every row
//     base 128B aligned; dav_m200 has no DataCopyPad).
//   - The whole block is cast to fp32 and squared in place, then reduced with
//     WholeReduceSum over 64-lane repeats. One reduce call per 64-column group
//     with dstRepStride = 1 lays each row's partials contiguously, so the
//     per-row partials of a column group are one contiguous [rows] vector; the
//     groups are accumulated with a plain Add. For d = 128 that is 2 reduce
//     instructions + 1 Add for the whole block.
//   - The normalisation constant chain (add eps -> sqrt -> reciprocal -> mul
//     scale) is BATCHED over the block's [rows] fp32 vector: 4 small vector
//     instructions per block, then ONE V_S readback of `rows` scalars into the
//     scalar register file. This avoids any per-row barrier -- the same
//     discipline as FusedAddRmsNormSmoothQuant's batched invRms chain.
//   - pass 2 re-promotes the block (the fp16 x tile is intact) and does one
//     fp32 Muls per row against the row's scalar constant, then ONE Cast to
//     fp16 into a separate y tile. fp32 is required, not cosmetic: at
//     |x| ~ 1e4 the constant is ~1e-6, a fp16 subnormal, and an fp16 scalar
//     Muls there loses up to ~6% (offline emulation: cos 0.99976 at
//     4096x16x128); the fp32 path writes y with the op's single fp16 rounding.
//     The y tile is separate so the x tile stays intact until re-promoted.
//   - x and y tiles are both double buffered: MTE2 prefetches block b+1 while V
//     normalises block b and MTE3 drains block b-1. Four event channels
//     (MTE2_V / V_MTE2 / V_MTE3 / MTE3_V) are paired 1:1 and consumed FIFO,
//     exactly as in FusedGeluTanhNZ (there yH_ could NOT be staged in the x
//     tile: MTE2 copy-in of the next iteration is not ordered by any V-side
//     wait, so a shared tile is overwritten mid-flight).
//
// Numerics: squares, the sum and the normalisation are fp32 (fp16 x is
// promoted exactly); the fp16 input is never squared in fp16, so the
// |x| = 65504 corner cannot overflow the accumulator, and the normalise
// constant is never narrowed to fp16 (it can underflow to a fp16 subnormal).
// y is written with a single fp16 rounding.
// ---------------------------------------------------------------------------
constexpr uint32_t kReduceLanes = 64;  // fp32 lanes per reduce repeat
constexpr uint32_t kFp32PerBlock = 8;  // fp32 elements per 32B block
constexpr uint32_t kMaxRowBlock = 64;  // mirrors the tiling cap

class FusedL2NormScale {
 public:
  __aicore__ inline FusedL2NormScale() {}

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const tiling_detail::FusedL2NormScaleTilingData *__restrict tiling,
                              TPipe *pipe) {
    blockIdx_ = GetBlockIdx();
    coreNum_ = tiling->coreNum;
    m_ = tiling->m;
    d_ = tiling->d;
    rowBlock_ = tiling->rowBlock;
    eps_ = tiling->eps;
    scale_ = tiling->scale;
    // Defensive clamp: a malformed tiling can never index past the local
    // scalar array or the per-block staging.
    if (rowBlock_ == 0 || rowBlock_ > kMaxRowBlock) {
      rowBlock_ = 1;
    }
    if (coreNum_ == 0) {
      coreNum_ = 1;
    }

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));

    // 12B per element: 2x fp16 x + 2x fp16 y (ping-pong pairs) + 1x fp32
    // square/reduce scratch. Per-block per-row scalars are two tiny fp32
    // vectors (sum + partial) of rowBlock elements.
    const uint32_t tileElems = rowBlock_ * d_;
    pipe->InitBuffer(xBuf_[0], tileElems * sizeof(half));
    pipe->InitBuffer(xBuf_[1], tileElems * sizeof(half));
    pipe->InitBuffer(yBuf_[0], tileElems * sizeof(half));
    pipe->InitBuffer(yBuf_[1], tileElems * sizeof(half));
    pipe->InitBuffer(tmpF32Buf_, tileElems * sizeof(float));
    pipe->InitBuffer(sumBuf_, kMaxRowBlock * sizeof(float));
    pipe->InitBuffer(partBuf_, kMaxRowBlock * sizeof(float));

    xH_[0] = xBuf_[0].Get<half>();
    xH_[1] = xBuf_[1].Get<half>();
    yH_[0] = yBuf_[0].Get<half>();
    yH_[1] = yBuf_[1].Get<half>();
    tmpF32_ = tmpF32Buf_.Get<float>();
    sumF32_ = sumBuf_.Get<float>();
    partF32_ = partBuf_.Get<float>();
  }

  __aicore__ inline void Process() {
    if (rowBlock_ == 0U) {
      return;
    }
    // Same value as the "(m + rowBlock - 1) / rowBlock" ceiling, but written so
    // the addition can never wrap in the 32-bit domain for m near UINT32_MAX.
    const uint32_t totalBlocks = m_ / rowBlock_ + ((m_ % rowBlock_ != 0U) ? 1U : 0U);
    if (totalBlocks == 0) {
      return;
    }
    // Contiguous block range per core: integer split, no block shared.
    const uint32_t bStart = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_) * totalBlocks / coreNum_);
    const uint32_t bEnd = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_ + 1) * totalBlocks / coreNum_);
    if (bStart >= bEnd) {
      return;
    }

    // Prologue: block 0 -> x tile 0, then seed the MTE3_V channel so the first
    // loop iteration's wait has a (trivially complete) set to consume.
    LoadX(bStart, 0);
    SetFlag<HardEvent::MTE2_V>(0);
    SetFlag<HardEvent::MTE3_V>(0);

    uint32_t cur = 0;
    for (uint32_t b = bStart; b < bEnd; ++b) {
      const uint32_t rows = RowsOf(b);
      // x tile `cur` landed.
      WaitFlag<HardEvent::MTE2_V>(0);
      ComputeInv(cur, rows);
      // x tile `cur` is fully consumed by V: hand it to MTE2 and prefetch the
      // next block, which drains under normalise + MTE3 below.
      SetFlag<HardEvent::V_MTE2>(0);
      WaitFlag<HardEvent::V_MTE2>(0);
      if (b + 1 < bEnd) {
        LoadX(b + 1, cur ^ 1u);
        SetFlag<HardEvent::MTE2_V>(0);
      }
      // y tile `cur` was drained by the block two iterations ago.
      WaitFlag<HardEvent::MTE3_V>(0);
      Normalize(cur, rows);
      SetFlag<HardEvent::V_MTE3>(0);
      WaitFlag<HardEvent::V_MTE3>(0);
      DataCopy(yGm_[static_cast<uint64_t>(b) * rowBlock_ * d_], yH_[cur], rows * d_);
      SetFlag<HardEvent::MTE3_V>(0);
      cur ^= 1u;
    }
    // Drain the last copy-out before the kernel completes.
    WaitFlag<HardEvent::MTE3_V>(0);
  }

 private:
  __aicore__ inline uint32_t RowsOf(uint32_t block) const {
    const uint32_t m0 = block * rowBlock_;
    const uint32_t left = m_ - m0;
    return (left < rowBlock_) ? left : rowBlock_;
  }

  // One contiguous MTE2 copy of the block's [rows, d] slice.
  __aicore__ inline void LoadX(uint32_t block, uint32_t slot) {
    const uint32_t rows = RowsOf(block);
    DataCopy(xH_[slot], xGm_[static_cast<uint64_t>(block) * rowBlock_ * d_], rows * d_);
  }

  // Pass 1: promote to fp32, square, reduce per row, batch the
  // sqrt/reciprocal/scale chain, then ONE V_S readback into invLocal_.
  __aicore__ inline void ComputeInv(uint32_t slot, uint32_t rows) {
    const uint32_t elems = rows * d_;
    // Cast and Mul both issue on the V pipe and retire in program order on
    // dav_m200, so no explicit PipeBarrier<PIPE_V> is needed between them
    // (same per-element chain as inner_batch_matmul, which is bit-identical).
    Cast(tmpF32_, xH_[slot], RoundMode::CAST_NONE, elems);
    Mul(tmpF32_, tmpF32_, tmpF32_, elems);

    // WholeReduceSum writes one scalar per repeat (64 lanes). dstRepStride = 1
    // makes a call's per-row results contiguous: [rows] fp32 for one 64-column
    // group. srcRepStride is one row = d/8 32B blocks.
    const uint32_t groups = d_ / kReduceLanes;
    const uint32_t srcRepStride = d_ / kFp32PerBlock;
    WholeReduceSum(sumF32_, tmpF32_, static_cast<int32_t>(kReduceLanes), static_cast<int32_t>(rows), 1, 1,
                   static_cast<int32_t>(srcRepStride));
    for (uint32_t g = 1; g < groups; ++g) {
      WholeReduceSum(partF32_, tmpF32_[g * kReduceLanes], static_cast<int32_t>(kReduceLanes),
                     static_cast<int32_t>(rows), 1, 1, static_cast<int32_t>(srcRepStride));
      Add(sumF32_, sumF32_, partF32_, rows);
    }

    // inv = scale / sqrt(sum + eps), batched over the whole row block. V-pipe
    // ops execute in order, so no intra-chain barrier is needed.
    Adds(sumF32_, sumF32_, eps_, rows);
    Sqrt(sumF32_, sumF32_, rows);
    Reciprocal(sumF32_, sumF32_, rows);
    Muls(sumF32_, sumF32_, scale_, rows);
    PipeBarrier<PIPE_V>();
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
    for (uint32_t r = 0; r < rows; ++r) {
      // Kept in fp32 on purpose: for large-magnitude rows (|x| ~ 1e4) the
      // normalisation constant is ~1e-6, i.e. a fp16 SUBNORMAL (min normal
      // 6.1e-5, ~4 mantissa bits), so an fp16 scalar Muls loses up to ~6%
      // there (offline emulation: cos 0.99976 at 4096x16x128). Normalising in
      // fp32 with ONE fp16 rounding at the output keeps the error at the
      // output's own ULP.
      invLocal_[r] = sumF32_.GetValue(r);
    }
  }

  // Pass 2: re-promote x (the fp16 tile is intact and the fp32 scratch is free
  // again) and write y through the single fp16 rounding of the whole op.
  __aicore__ inline void Normalize(uint32_t slot, uint32_t rows) {
    Cast(tmpF32_, xH_[slot], RoundMode::CAST_NONE, rows * d_);
    for (uint32_t r = 0; r < rows; ++r) {
      Muls(tmpF32_[r * d_], tmpF32_[r * d_], invLocal_[r], d_);
    }
    Cast(yH_[slot], tmpF32_, RoundMode::CAST_NONE, rows * d_);
  }

  uint32_t blockIdx_ = 0;
  uint32_t coreNum_ = 1;
  uint32_t m_ = 0;
  uint32_t d_ = 0;
  uint32_t rowBlock_ = 1;
  float eps_ = 1e-6f;
  float scale_ = 1.0f;
  float invLocal_[kMaxRowBlock]{};

  GlobalTensor<half> xGm_;
  GlobalTensor<half> yGm_;

  TBuf<TPosition::VECCALC> xBuf_[2];
  TBuf<TPosition::VECCALC> yBuf_[2];
  TBuf<TPosition::VECCALC> tmpF32Buf_;
  TBuf<TPosition::VECCALC> sumBuf_;
  TBuf<TPosition::VECCALC> partBuf_;

  LocalTensor<half> xH_[2];
  LocalTensor<half> yH_[2];
  LocalTensor<float> tmpF32_;
  LocalTensor<float> sumF32_;
  LocalTensor<float> partF32_;
};

}  // namespace FusedL2NormScale

#endif  // FUSED_L2_NORM_SCALE_H
