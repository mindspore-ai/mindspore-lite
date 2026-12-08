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

#ifndef FUSED_MODULATED_RESIDUAL_LAYER_NORM_H
#define FUSED_MODULATED_RESIDUAL_LAYER_NORM_H

#include "kernel_operator.h"                                  // NOLINT(build/include_subdir)
#include "fused_modulated_residual_layer_norm_tiling_data.h"  // NOLINT(build/include_subdir)

using namespace AscendC;  // NOLINT(build/namespaces)

namespace FusedModulatedResidualLayerNorm {

// ---------------------------------------------------------------------------
// FusedModulatedResidualLayerNorm: the DiT "modulated residual + LayerNorm +
// modulation scale" chain collapsed into ONE pure-vector kernel (Atlas 300I
// Duo / 310P / dav_m200). Two outputs, no Cube, no workspace.
//
// Semantics (per row m, per channel j):
//   sel(m) = 1 if m < splitRow else 0          (row 1 = text, row 0 = image)
//   r[m,j] = x1[m,j] + x2Scale * tanh(gate[sel(m),j]) * x2[m,j]
//   y[m,j] = LN(r[m,:])[j] * (1 + scale[sel(m),j])
// biased (divide-by-N) variance, no gamma/beta.
//
// Numerics -- double rounding is part of the contract:
//   * r is formed in fp32, rounded ONCE to fp16 for the r output, and the
//     statistics run on that rounded value (accumulated in fp32).
//   * two-pass statistics: mean = sum(r16)/N, var = sum((r16-mean)^2)/N;
//     rstd = 1/sqrt(var + eps) with two Newton refinements (dav_m200 Sqrt/
//     Reciprocal are only ~2^-8.5 accurate; err' ~= 1.5*err^2 lands at fp32
//     rounding accuracy).
//   * y = fp16( fp16((r16-mean)*rstd) * fp16(1+scale16) ).
//
// v2 (2026-11-28) rewrite. v1 exhibited a codegen defect in which the THIRD
// operand of count-form vector ops read as src1[k % 16] (readings pinned to
// the operand's first 16 lanes). v2 is written in the exact idiom of the
// sibling FusedAddRmsNormSmoothQuant / FusedRmsNormNZ kernels (proven on
// this harness), with this discipline:
//   * every arithmetic step is in-place or two-operand; a value is brought
//     into the destination buffer with Cast (the one intrinsic that never
//     showed the defect);
//   * the modulation tables live in TWO separate base-positioned TBufs
//     (eg0/eg1, es0/es1) selected by a runtime tensor choice, so no vector
//     op ever gets a table through an element-offset view;
//   * row statistics use the halving tree Add(t, t, t[span], span)
//     (FusedAddRmsNormSmoothQuant Pass1Chunk), no BlockReduceSum and no
//     user mask state at all.
//
// Layout / scheduling (unchanged from v1, proven by the x1-passthrough
// probe): ND is the current registration, FRACTAL_NZ storage is still handled
// behind the isNz_ run-time flag.
// NZ storage of a logical [P..., M, N] fp16 tensor is [P..., n1, m1t, 16,
// 16]; one row is N/16 segments of 16 fp16 (32B) sitting m1t*512B apart,
// gathered/scattered with one strided DataCopyParams copy per row. R rows
// per block, blocks striped over cores by integer block ranges, two tile
// sets (kSets = 2) so block k+1's x1/x2 load under block k's compute/stores.
// The input tiles double as the r (x2 tile) and y (x1 tile) fp16 staging.
//
// dav_m200 constraints honoured: no DataCopyPad (N % 16 == 0 keeps every
// row/segment 32B aligned), DataCopyParams strides are uint16, plain
// count-form ops capped at 16384 flat lanes, Exp chunked to 2048 lanes
// (the 16384-lane Exp silently returns zeros on this platform).
// ---------------------------------------------------------------------------
constexpr uint32_t kSets = 2;               // input double buffer depth
constexpr uint32_t kModulationRows = 2;     // gate/scale are [2, N]
constexpr uint32_t kMaxRowBlock = 8;        // R hard upper bound
constexpr uint32_t kSlotStrideF32 = 8;      // one 32B slot per row
constexpr uint32_t kNewtonRefinements = 2;  // rsqrt Newton passes
constexpr uint32_t kMaxFlatCount = 16384;   // verified counter-mode ceiling
constexpr uint32_t kTanhChunkMax = 2048;    // per-Exp chunk (16384 is unsafe)
constexpr uint32_t kNzInnerDim = 16;        // NZ 16x16 fractal inner size
constexpr uint32_t kNzFractalElems = kNzInnerDim * kNzInnerDim;
constexpr uint32_t kF32PerBlk = 8;               // fp32 lanes in one 32B block
constexpr int32_t kVcgSrcRepStride = 8;          // vcgadd source stride (8 x 32B)
constexpr uint32_t kUbBudgetBytes = 200 * 1024;  // conservative per-core cap
constexpr uint32_t kUbMarginBytes = 4 * 1024;    // proven ~196KB envelope
constexpr uint32_t kUbSlackBytes = 512;          // TBuf 32B-alignment slack
constexpr float kTanhClamp = 8.8f;               // fp32 tanh has saturated here

// Exact InitBuffer footprint for one rowBlock candidate, in bytes. Mirrored by
// the host tiling's FootprintBytes (a stale tiling can only make the kernel
// clamp R down, never over-allocate).
//   kSets * 2 * R*n fp16   input double buffer (x1 + x2 per set)
//   2 * R*n fp32          work / scratch rows
//   2 * n fp32             eg tables (row 0, row 1 -- separate TBufs)
//   2 * n fp16             es tables (row 0, row 1 -- separate TBufs)
//   3 * [R, 8] fp32        sum / invStd / Newton slots
__aicore__ inline uint32_t AlignUp32(uint32_t v) { return (v + 31U) & ~31U; }

__aicore__ inline uint32_t FootprintBytes(uint32_t n, uint32_t r) {
  uint32_t bytes = AlignUp32(kSets * 2U * r * n * sizeof(half));
  bytes += AlignUp32(2U * r * n * sizeof(float));
  bytes += AlignUp32(2U * n * sizeof(float));
  bytes += AlignUp32(2U * n * sizeof(half));
  bytes += AlignUp32(3U * r * kSlotStrideF32 * sizeof(float));
  return bytes + kUbSlackBytes;
}

class FusedModulatedResidualLayerNormKernel {
 public:
  // All GM addresses in one bundle: keeps Init at three parameters and makes
  // the r/y order explicit at the call site.
  struct GmAddrs {
    GM_ADDR x1;
    GM_ADDR x2;
    GM_ADDR gate;
    GM_ADDR scale;
    GM_ADDR r;
    GM_ADDR y;
  };

  __aicore__ inline void Init(const GmAddrs &addrs, const FusedModulatedResidualLayerNormTilingData *__restrict tiling,
                              TPipe *pipe) {
    blockIdx_ = GetBlockIdx();
    coreNum_ = tiling->coreNum;
    rows_ = tiling->rows;
    n_ = tiling->hidden;
    splitRow_ = tiling->splitRow;
    epsilon_ = tiling->epsilon;
    x2Scale_ = tiling->x2Scale;
    invN_ = tiling->invHidden;
    m1t_ = tiling->m1t;
    isNz_ = (tiling->isNz != 0U);
    if (!InitGeometry(tiling)) {
      return;
    }
    InitBuffers(addrs, pipe);
    InitEvents();
    BuildTables();
  }

  __aicore__ inline void Process() {
    if (myRows_ == 0) {
      return;
    }
    IssueLoad(rowStart_, RowsInBlock(rowStart_), 0);
    for (uint32_t k = 0; k < myBlocks_; ++k) {
      const uint32_t cur = k % kSets;
      const uint32_t m0 = rowStart_ + k * rowBlock_;
      const uint32_t rows = RowsInBlock(m0);
      WaitFlag<HardEvent::MTE2_V>(evLoad_[cur]);
      armedLoad_[cur] = false;
      if (k + 1 < myBlocks_) {
        const uint32_t nxt = (k + 1) % kSets;
        if (armedFree_[nxt]) {
          WaitFlag<HardEvent::MTE3_MTE2>(evFree_[nxt]);
          armedFree_[nxt] = false;
        }
        const uint32_t nm0 = m0 + rowBlock_;
        IssueLoad(nm0, RowsInBlock(nm0), nxt);
      }
      ComputeBlock(cur, m0, rows);
      SetFlag<HardEvent::MTE3_MTE2>(evFree_[cur]);
      armedFree_[cur] = true;
    }
    for (uint32_t s = 0; s < kSets; ++s) {
      if (armedLoad_[s]) {
        WaitFlag<HardEvent::MTE2_V>(evLoad_[s]);
        armedLoad_[s] = false;
      }
      if (armedFree_[s]) {
        WaitFlag<HardEvent::MTE3_MTE2>(evFree_[s]);
        armedFree_[s] = false;
      }
    }
  }

 private:
  // Core/row-range mapping and the vcgadd ladder plan; sets myRows_ = 0 when
  // this core has nothing to do. The tiling never sends an unusable n.
  __aicore__ inline bool InitGeometry(const FusedModulatedResidualLayerNormTilingData *tiling) {
    if (coreNum_ == 0 || rows_ == 0 || n_ == 0) {
      myRows_ = 0;
      return false;
    }
    rowBlock_ = ClampRowBlock(tiling->rowBlock);
    if (rowBlock_ == 0) {
      myRows_ = 0;
      return false;
    }
    blocks_ = (rows_ + rowBlock_ - 1) / rowBlock_;
    const uint32_t bStart = blockIdx_ * blocks_ / coreNum_;
    const uint32_t bEnd = (blockIdx_ + 1) * blocks_ / coreNum_;
    rowStart_ = bStart * rowBlock_;
    uint32_t rowEnd = bEnd * rowBlock_;
    if (rowEnd > rows_) {
      rowEnd = rows_;
    }
    myRows_ = (rowEnd > rowStart_) ? (rowEnd - rowStart_) : 0;
    if (myRows_ == 0) {
      return false;
    }
    myBlocks_ = (myRows_ + rowBlock_ - 1) / rowBlock_;
    // One ladder level folds kF32PerBlk lanes into one slot; the ladder runs
    // while the per-row live count is a whole number of 32B blocks (n % 16 == 0
    // is enforced by the tiling, so n % 8 == 0 holds).
    redLevels_ = 0;
    uint32_t perRow = n_;
    while (perRow >= kF32PerBlk && (perRow & (kF32PerBlk - 1U)) == 0U) {
      perRow /= kF32PerBlk;
      ++redLevels_;
    }
    redLand_ = perRow;
    if (redLevels_ == 0U || redLand_ < 1U) {
      myRows_ = 0;  // no ladder plan (the tiling never sends such an n)
      return false;
    }
    n1_ = n_ / kNzInnerDim;
    if (isNz_ && m1t_ == 0U) {
      myRows_ = 0;  // NZ path without a row-fractal count would divide by zero
      return false;
    }
    rowsPerPrefix_ = m1t_ * kNzInnerDim;
    return true;
  }

  // GM bindings, the per-core UB buffers and their tensor views.
  __aicore__ inline void InitBuffers(const GmAddrs &addrs, TPipe *pipe) {
    x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.x1));
    x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.x2));
    gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.gate));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.scale));
    rGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.r));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.y));
    pipe->InitBuffer(x1Buf_, AlignUp32(kSets * rowBlock_ * n_ * sizeof(half)));
    pipe->InitBuffer(x2Buf_, AlignUp32(kSets * rowBlock_ * n_ * sizeof(half)));
    pipe->InitBuffer(workBuf_, AlignUp32(rowBlock_ * n_ * sizeof(float)));
    pipe->InitBuffer(tmpBuf_, AlignUp32(rowBlock_ * n_ * sizeof(float)));
    pipe->InitBuffer(eg0Buf_, AlignUp32(n_ * sizeof(float)));
    pipe->InitBuffer(eg1Buf_, AlignUp32(n_ * sizeof(float)));
    pipe->InitBuffer(es0Buf_, AlignUp32(n_ * sizeof(half)));
    pipe->InitBuffer(es1Buf_, AlignUp32(n_ * sizeof(half)));
    pipe->InitBuffer(sumBuf_, AlignUp32(rowBlock_ * kSlotStrideF32 * sizeof(float)));
    pipe->InitBuffer(invBuf_, AlignUp32(rowBlock_ * kSlotStrideF32 * sizeof(float)));
    pipe->InitBuffer(newtBuf_, AlignUp32(rowBlock_ * kSlotStrideF32 * sizeof(float)));
    x1T_ = x1Buf_.Get<half>();
    x2T_ = x2Buf_.Get<half>();
    workF_ = workBuf_.Get<float>();
    tmpF_ = tmpBuf_.Get<float>();
    eg0F_ = eg0Buf_.Get<float>();
    eg1F_ = eg1Buf_.Get<float>();
    es0H_ = es0Buf_.Get<half>();
    es1H_ = es1Buf_.Get<half>();
    sumF_ = sumBuf_.Get<float>();
    invF_ = invBuf_.Get<float>();
    newtF_ = newtBuf_.Get<float>();
  }

  // One hardware event ID per double-buffer set plus the shared V-side events.
  __aicore__ inline void InitEvents() {
    for (uint32_t s = 0; s < kSets; ++s) {
      evLoad_[s] = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
      evFree_[s] = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    }
    evV2_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    evStore_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    evVS_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
  }

  __aicore__ inline uint32_t RowsInBlock(uint32_t m0) const {
    const uint32_t left = rowStart_ + myRows_ - m0;
    return (left < rowBlock_) ? left : rowBlock_;
  }

  // Largest row block the footprint budget allows for this n, clamped into
  // [1, kMaxRowBlock] and to the verified flat-vector count ceiling. Mirrors
  // the host tiling selection (Cos2 == AlignUp32 on the host side too).
  __aicore__ inline uint32_t ClampRowBlock(uint32_t rowBlock) const {
    if (n_ == 0) {
      return 0;
    }
    uint32_t cap = 0;
    for (uint32_t cand = kMaxRowBlock; cand > 0; --cand) {
      if (FootprintBytes(n_, cand) <= kUbBudgetBytes - kUbMarginBytes && cand * n_ <= kMaxFlatCount) {
        cap = cand;
        break;
      }
    }
    if (cap == 0) {
      return 0;
    }
    if (rowBlock == 0) {
      return 1;
    }
    return (rowBlock > cap) ? cap : rowBlock;
  }

  // GM element offset of the FIRST column segment of flattened row `row`:
  // fractal index (prefix p, column block 0, row block m1) * 256 + m0*16.
  __aicore__ inline uint64_t NzRowBase(uint32_t row) const {
    const uint32_t p = row / rowsPerPrefix_;
    const uint32_t m = row - p * rowsPerPrefix_;
    return (static_cast<uint64_t>(p) * n1_ * m1t_ + (m / kNzInnerDim)) * kNzFractalElems +
           (m % kNzInnerDim) * kNzInnerDim;
  }

  // One block's x1/x2 into `set`: NZ = one strided gather per row (16-element,
  // i.e. 32B segments m1t*512B apart); ND = one contiguous copy.
  __aicore__ inline void LoadRows(const GlobalTensor<half> &gm, const LocalTensor<half> &dst, uint32_t row0,
                                  uint32_t rows) {
    if (isNz_) {
      DataCopyParams params(static_cast<uint16_t>(n_ / kNzInnerDim), 1, static_cast<uint16_t>(m1t_ * kNzInnerDim - 1),
                            0);
      for (uint32_t i = 0; i < rows; ++i) {
        DataCopy(dst[i * n_], gm[NzRowBase(row0 + i)], params);
      }
    } else {
      DataCopy(dst, gm[static_cast<uint64_t>(row0) * n_], rows * n_);
    }
  }

  // Inverse of LoadRows.
  __aicore__ inline void StoreRows(const GlobalTensor<half> &gm, const LocalTensor<half> &src, uint32_t row0,
                                   uint32_t rows) {
    if (isNz_) {
      DataCopyParams params(static_cast<uint16_t>(n_ / kNzInnerDim), 1, 0,
                            static_cast<uint16_t>(m1t_ * kNzInnerDim - 1));
      for (uint32_t i = 0; i < rows; ++i) {
        DataCopy(gm[NzRowBase(row0 + i)], src[i * n_], params);
      }
    } else {
      DataCopy(gm[static_cast<uint64_t>(row0) * n_], src, rows * n_);
    }
  }

  __aicore__ inline void IssueLoad(uint32_t row0, uint32_t rows, uint32_t set) {
    const uint32_t base = set * rowBlock_ * n_;
    LoadRows(x1Gm_, x1T_[base], row0, rows);
    LoadRows(x2Gm_, x2T_[base], row0, rows);
    SetFlag<HardEvent::MTE2_V>(evLoad_[set]);
    armedLoad_[set] = true;
  }

  __aicore__ inline uint32_t TableRow(uint32_t row) const {
    // Text rows (index < splitRow) take gate/scale row 1, image rows row 0.
    return (row < splitRow_) ? 1U : 0U;
  }

  __aicore__ inline LocalTensor<float> EgTable(uint32_t sel) const { return (sel == 0) ? eg0F_ : eg1F_; }
  __aicore__ inline LocalTensor<half> EsTable(uint32_t sel) const { return (sel == 0) ? es0H_ : es1H_; }

  // ---------------------------------------------------------------------
  // MODULATION TABLES (fixed 2026-11-28, devW4g): four GM rows are staged in
  // FOUR distinct fp16 tiles and only ONE MTE2->V barrier is used, after all
  // four copies are issued. The previous version reused a single staging tile
  // ("set 0's x1 tile") with only an MTE2->V wait per copy and NO V->MTE2
  // dependency before the next copy overwrote it. The MTE2 pipe runs ahead of
  // the vector pipe, so the Cast that was supposed to read gate[c] could read
  // the *later* scale copy (and vice versa). Observed signatures: eg1 ==
  // tanh(scale[1])*x2Scale, es0 == fp16(1+scale[1]), i.e. r wrong only when
  // split_row > 0 and y wrong even when split_row == 0.
  //   gate  row 0/1 -> es0 / es1 tile (reused: read as fp16, then overwritten
  //                    by the fp16 table only after the fp32 eg is built)
  //   scale row 0/1 -> x1 set 0 / x1 set 0 second row (both free until the
  //                    first IssueLoad, which is ordered by the trailing
  //                    V->MTE2 barrier)
  // After the copies EVERYTHING is vector-only, in place on the destination
  // table, so no cross-pipe hazard remains.
  // ---------------------------------------------------------------------
  __aicore__ inline void BuildTables() {
    LocalTensor<half> gate0 = es0H_;
    LocalTensor<half> gate1 = es1H_;
    LocalTensor<half> sc0 = x1T_[0];
    LocalTensor<half> sc1 = x1T_[n_];
    DataCopy(gate0, gateGm_[0], n_);
    DataCopy(gate1, gateGm_[n_], n_);
    DataCopy(sc0, scaleGm_[0], n_);
    DataCopy(sc1, scaleGm_[n_], n_);
    SetFlag<HardEvent::MTE2_V>(evLoad_[0]);
    WaitFlag<HardEvent::MTE2_V>(evLoad_[0]);
    for (uint32_t row = 0; row < kModulationRows; ++row) {
      LocalTensor<half> gstage = (row == 0) ? gate0 : gate1;
      LocalTensor<half> sstage = (row == 0) ? sc0 : sc1;
      LocalTensor<float> eg = EgTable(row);
      Cast(eg, gstage, RoundMode::CAST_NONE, n_);
      ApplyTanhX2Scale(eg);
      LocalTensor<half> es = EsTable(row);
      Cast(tmpF_, sstage, RoundMode::CAST_NONE, n_);
      Adds(tmpF_, tmpF_, 1.0f, n_);
      Cast(es, tmpF_, RoundMode::CAST_NONE, n_);
    }
    SetFlag<HardEvent::V_MTE2>(evV2_);
    WaitFlag<HardEvent::V_MTE2>(evV2_);
  }

  // eg = tanh(eg) * x2Scale, in place. tanh(x) = (e^2x - 1)/(e^2x + 1):
  // clamp, double, Exp, then build the denominator in the scratch and Div
  // in place. Chunked at 2048 lanes (Exp above that silently returns 0).
  __aicore__ inline void ApplyTanhX2Scale(const LocalTensor<float> &eg) {
    for (uint32_t base = 0; base < n_; base += kTanhChunkMax) {
      const uint32_t left = n_ - base;
      const uint32_t chunk = (left < kTanhChunkMax) ? left : kTanhChunkMax;
      Mins(eg[base], eg[base], kTanhClamp, chunk);
      Maxs(eg[base], eg[base], -kTanhClamp, chunk);
      Muls(eg[base], eg[base], 2.0f, chunk);
      Exp(eg[base], eg[base], chunk);
      Adds(tmpF_[base], eg[base], 1.0f, chunk);
      Adds(eg[base], eg[base], -1.0f, chunk);
      Div(eg[base], eg[base], tmpF_[base], chunk);
      Muls(eg[base], eg[base], x2Scale_, chunk);
    }
  }

  // Sum `rows` fp32 rows (length n_ == whole number of 32B fp32 blocks) in
  // place: kRedLevels_ hardware vcgadd levels fold 8 lanes into 1 each (one
  // instruction per level instead of a dependent halving-tree chain), then the
  // remaining kRedLand_ partials of each row fold with a short Add loop. On
  // return row j's scalar sits at base[j * kRedLand_].
  // Mask-state discipline (as the sibling kernels): SetMaskCount + counter mask
  // around the vcgadd levels, SetMaskNorm + ResetMask to close the bracket, one
  // PipeBarrier per level because the mask registers change.
  __aicore__ inline void LadderSum(const LocalTensor<float> &base, uint32_t rows) {
    uint32_t lv = n_;
    PipeBarrier<PIPE_V>();
    SetMaskCount();
    for (uint32_t level = 0; level < redLevels_; ++level) {
      SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<int32_t>(rows * lv));
      BlockReduceSum<float, false>(base, base, 1, MASK_PLACEHOLDER, 1, 1, kVcgSrcRepStride);
      lv /= kF32PerBlk;
      PipeBarrier<PIPE_V>();
    }
    SetMaskNorm();
    ResetMask();
    uint32_t live = redLand_;
    while (live > 1) {
      if ((live & 1U) == 0U) {
        live >>= 1;
        for (uint32_t j = 0; j < rows; ++j) {
          LocalTensor<float> r = base[j * redLand_];
          Add(r, r, r[live], live);
        }
      } else {
        for (uint32_t j = 0; j < rows; ++j) {
          LocalTensor<float> r = base[j * redLand_];
          Add(r, r, r[live - 1], 1);
        }
        live -= 1;
      }
    }
  }

  // dst = src * eg[sel]: the table is a base-positioned TBuf member chosen by
  // a plain branch (never an element-offset view) -- the FusedRmsNormNZ /
  // FusedAddRmsNormSmoothQuant call shape.
  __aicore__ inline void ModulateMul(const LocalTensor<float> &dst, const LocalTensor<float> &src, uint32_t sel) {
    if (sel == 0) {
      Mul(dst, src, eg0F_, n_);
    } else {
      Mul(dst, src, eg1F_, n_);
    }
  }

  __aicore__ inline void ScaleMul(const LocalTensor<half> &dst, const LocalTensor<half> &src, uint32_t sel) {
    if (sel == 0) {
      Mul(dst, src, es0H_, n_);
    } else {
      Mul(dst, src, es1H_, n_);
    }
  }

  // ---------------------------------------------------------------------
  // One row block (R rows starting at m0) out of tile set `cur`:
  //   (1) per row: r = x1 + eg*x2 in fp32 (in place), rounded once to fp16
  //       into the set's x2 tile (also the statistics input)
  //   (2) store r -- overlaps the statistics
  //   (3) mean: exact copy of r16 -> halving tree -> one scalar per row
  //   (4) centre (in place) -> squares -> tree -> var -> batched rstd chain
  //   (5) y = fp16( fp16((r-mean)*rstd) * es ) (double rounding), then store
  // ---------------------------------------------------------------------
  __aicore__ inline void ComputeBlock(uint32_t cur, uint32_t m0, uint32_t rows) {
    const uint32_t rh = rowBlock_ * n_;
    LocalTensor<half> x1s = x1T_[cur * rh];  // -> y staging
    LocalTensor<half> x2s = x2T_[cur * rh];  // -> r16 staging
    ComputeResidual(x1s, x2s, m0, rows);
    // (2) residual out; the store overlaps the statistics and the LN.
    SetFlag<HardEvent::V_MTE3>(evStore_);
    WaitFlag<HardEvent::V_MTE3>(evStore_);
    StoreRows(rGm_, x2s, m0, rows);
    float mean[kMaxRowBlock];
    ComputeMean(x2s, rows, mean);
    float rstd[kMaxRowBlock];
    ComputeRstd(rows, mean, rstd);
    ComputeOutput(x1s, m0, rows, rstd);
  }

  // (1) r path, one row at a time, every step in place; the zeroed slots are
  // the reduction destinations of step (4).
  __aicore__ inline void ComputeResidual(const LocalTensor<half> &x1s, const LocalTensor<half> &x2s, uint32_t m0,
                                         uint32_t rows) {
    Duplicate(sumF_, 0.0f, rows * kSlotStrideF32);
    for (uint32_t j = 0; j < rows; ++j) {
      LocalTensor<float> w = workF_[j * n_];
      LocalTensor<float> t = tmpF_[j * n_];
      LocalTensor<half> r16 = x2s[j * n_];
      Cast(w, x1s[j * n_], RoundMode::CAST_NONE, n_);  // w = f32(x1)
      Cast(t, r16, RoundMode::CAST_NONE, n_);          // t = f32(x2)
      ModulateMul(t, t, TableRow(m0 + j));             // t *= eg
      Add(w, w, t, n_);                                // w = x1 + eg*x2
      Cast(r16, w, RoundMode::CAST_NONE, n_);          // r output (one rounding)
      Cast(w, r16, RoundMode::CAST_NONE, n_);          // statistics see r16
    }
  }

  // (3) mean = sum(r16)/N. The tree destroys its input, so it runs on an exact
  // copy of r16 brought in with Cast (r16 is fp16-representable).
  __aicore__ inline void ComputeMean(const LocalTensor<half> &x2s, uint32_t rows, float *mean) {
    for (uint32_t j = 0; j < rows; ++j) {
      Cast(tmpF_[j * n_], x2s[j * n_], RoundMode::CAST_NONE, n_);
    }
    LadderSum(tmpF_, rows);
    SetFlag<HardEvent::V_S>(evVS_);
    WaitFlag<HardEvent::V_S>(evVS_);
    for (uint32_t j = 0; j < rows; ++j) {
      mean[j] = tmpF_.GetValue(j * redLand_) * invN_;
    }
  }

  // (4) centre in place, squares, var = sum(sq)/N into the freed slots, then
  // the batched rstd chain.
  __aicore__ inline void ComputeRstd(uint32_t rows, const float *mean, float *rstd) {
    const uint32_t lanes8 = rows * kSlotStrideF32;
    Duplicate(sumF_, 0.0f, lanes8);
    for (uint32_t j = 0; j < rows; ++j) {
      LocalTensor<float> w = workF_[j * n_];
      LocalTensor<float> t = tmpF_[j * n_];
      Adds(t, w, -mean[j], n_);  // t = r - mean  (kept for step (5))
      Mul(w, t, t, n_);          // w = squares (r is dead after this step)
    }
    LadderSum(workF_, rows);
    for (uint32_t j = 0; j < rows; ++j) {
      Adds(sumF_[j * kSlotStrideF32], workF_[j * redLand_], 0.0f, 1);
    }
    // Batched chain over the R*8 contiguous slot lanes (pad lanes hold sum 0 ->
    // eps -> sqrt(eps) -> finite, never read), two Newton passes.
    Muls(sumF_, sumF_, invN_, lanes8);
    Adds(sumF_, sumF_, epsilon_, lanes8);
    Sqrt(invF_, sumF_, lanes8);
    Reciprocal(invF_, invF_, lanes8);
    for (uint32_t it = 0; it < kNewtonRefinements; ++it) {
      Mul(newtF_, invF_, invF_, lanes8);
      Mul(newtF_, newtF_, sumF_, lanes8);
      Muls(newtF_, newtF_, -1.0f, lanes8);
      Adds(newtF_, newtF_, 3.0f, lanes8);
      Mul(newtF_, newtF_, invF_, lanes8);
      Muls(invF_, newtF_, 0.5f, lanes8);
    }
    SetFlag<HardEvent::V_S>(evVS_);
    WaitFlag<HardEvent::V_S>(evVS_);
    for (uint32_t j = 0; j < rows; ++j) {
      rstd[j] = invF_.GetValue(j * kSlotStrideF32);
    }
  }

  // (5) y = fp16( fp16((r-mean)*rstd) * fp16(1+scale) ): the first Cast is the
  // graph LayerNorm's fp16 output rounding, the fp16 Mul is the graph's
  // modulation Mul -- exactly the deployed double rounding. tmpF_ still holds
  // r - mean from step (4).
  __aicore__ inline void ComputeOutput(const LocalTensor<half> &x1s, uint32_t m0, uint32_t rows, const float *rstd) {
    for (uint32_t j = 0; j < rows; ++j) {
      LocalTensor<float> t = tmpF_[j * n_];
      LocalTensor<half> yrow = x1s[j * n_];
      Muls(t, t, rstd[j], n_);
      Cast(yrow, t, RoundMode::CAST_NONE, n_);
      ScaleMul(yrow, yrow, TableRow(m0 + j));
    }
    SetFlag<HardEvent::V_MTE3>(evStore_);
    WaitFlag<HardEvent::V_MTE3>(evStore_);
    StoreRows(yGm_, x1s, m0, rows);
  }

  uint32_t blockIdx_ = 0;
  uint32_t coreNum_ = 0;
  uint32_t rows_ = 0;
  uint32_t n_ = 0;
  uint32_t rowBlock_ = 1;
  uint32_t splitRow_ = 0;
  uint32_t blocks_ = 0;
  uint32_t myBlocks_ = 0;
  uint32_t rowStart_ = 0;
  uint32_t myRows_ = 0;
  uint32_t redLevels_ = 0;
  uint32_t redLand_ = 0;
  uint32_t n1_ = 0;
  uint32_t rowsPerPrefix_ = 0;
  uint32_t m1t_ = 0;
  bool isNz_ = false;
  float epsilon_ = 1e-5f;
  float x2Scale_ = 1.0f;
  float invN_ = 0.0f;

  GlobalTensor<half> x1Gm_;
  GlobalTensor<half> x2Gm_;
  GlobalTensor<half> gateGm_;
  GlobalTensor<half> scaleGm_;
  GlobalTensor<half> rGm_;
  GlobalTensor<half> yGm_;

  TBuf<TPosition::VECCALC> x1Buf_;
  TBuf<TPosition::VECCALC> x2Buf_;
  TBuf<TPosition::VECCALC> workBuf_;
  TBuf<TPosition::VECCALC> tmpBuf_;
  TBuf<TPosition::VECCALC> eg0Buf_;
  TBuf<TPosition::VECCALC> eg1Buf_;
  TBuf<TPosition::VECCALC> es0Buf_;
  TBuf<TPosition::VECCALC> es1Buf_;
  TBuf<TPosition::VECCALC> sumBuf_;
  TBuf<TPosition::VECCALC> invBuf_;
  TBuf<TPosition::VECCALC> newtBuf_;

  LocalTensor<half> x1T_;
  LocalTensor<half> x2T_;
  LocalTensor<half> es0H_;
  LocalTensor<half> es1H_;
  LocalTensor<float> workF_;
  LocalTensor<float> tmpF_;
  LocalTensor<float> eg0F_;
  LocalTensor<float> eg1F_;
  LocalTensor<float> sumF_;
  LocalTensor<float> invF_;
  LocalTensor<float> newtF_;

  event_t evLoad_[kSets];
  event_t evFree_[kSets];
  event_t evV2_ = static_cast<event_t>(0);
  event_t evStore_ = static_cast<event_t>(0);
  event_t evVS_ = static_cast<event_t>(0);
  bool armedLoad_[kSets] = {false, false};
  bool armedFree_[kSets] = {false, false};
};

}  // namespace FusedModulatedResidualLayerNorm

#endif  // FUSED_MODULATED_RESIDUAL_LAYER_NORM_H
