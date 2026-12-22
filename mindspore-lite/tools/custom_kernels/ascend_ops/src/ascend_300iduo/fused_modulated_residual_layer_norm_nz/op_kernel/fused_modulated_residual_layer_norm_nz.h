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

#ifndef OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_H
#define OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_H

#include "kernel_operator.h"                                     // NOLINT(build/include_subdir)
#include "fused_modulated_residual_layer_norm_nz_tiling_data.h"  // NOLINT(build/include_subdir)

using namespace AscendC;  // NOLINT(build/namespaces)

namespace FusedModulatedResidualLayerNormNz {

// ---------------------------------------------------------------------------
// FusedModulatedResidualLayerNormNz: FusedModulatedResidualLayerNorm whose y output is
// written directly in FRACTAL_NZ storage, Atlas 300I Duo (dav_m200), fp16.
//
// Semantics identical to FusedModulatedResidualLayerNorm:
//   r[m,j] = x1[m,j] + x2Scale * tanh(gate[sel,j]) * x2[m,j]
//   y[m,:] = LN(r[m,:], eps) * (1 + scale[sel,:])     (biased var, no gamma/beta)
// with the same double-rounding contract:
//   r is rounded once to fp16; statistics run on that rounded value;
//   rstd = 1/sqrt(var + eps) with two Newton refinements;
//   y = fp16( fp16((r16 - mean) * rstd) * fp16(1 + scale) ).
//
// Layout / schedule: the op works in 16-row groups (one NZ row fractal of y).
// Each core owns a contiguous range of groups (rows m0..m0+15):
//   phase 1: stream rows x1/x2 through two 1-row slots (double buffered) and
//            compute the fp16 residual r16 into a 16-row UB row-major hold
//            tile; one MTE3 DataCopy writes the whole tile as the ND r output.
//   stats  : per row Cast + LadderSum for the mean; per row Cast/centre/square
//            + LadderSum for the variance; one batched rstd vector chain over
//            16 slots; only two V_S syncs per 16-row group.
//   phase 2: overwrite the hold tile row by row with the fp16 y values.
//   store  : 128-column chunks are transposed in UB with two TransDataTo5HD
//            passes (row-major -> contiguous [chunkN1][16][16] NZ chunk), then
//            one MTE3 DataCopy writes chunkN1 512B bursts into the NZ y
//            output (dst fractal stride m1 * 16 blocks); double-buffered out
//            tile overlaps MTE3 with the next chunk / next group.
//
// UB budget (n = 4096): hold 128 KB + scratch arena 64 KB (x1/x2 slots +
// work/tmp f32 rows, also 4 contiguous rows for batched stats) + eg tables
// 32 KB + es row-0 table 8 KB + out double buffer 16 KB + slot 128 B = 248.1 KB.
// ---------------------------------------------------------------------------
constexpr uint32_t kGroupRows = 16;                        // rows per y NZ fractal group
constexpr uint32_t kRowSlots = 2;                          // x1/x2 row double buffer depth
constexpr uint32_t kModulationRows = 2;                    // gate/scale are [2, N]
constexpr uint32_t kSlotStride = 8;                        // one 32B slot per row (fp32)
constexpr uint32_t kBatchRows = 4;                         // batched RowSum rows (kBatchRows * n <= 16384)
constexpr uint32_t kSlotLanes = kBatchRows * kSlotStride;  // 32 statistics lanes
constexpr uint32_t kNewtonRefinements = 2;
constexpr uint32_t kTanhChunkMax = 2048;  // per-Exp chunk (16384 unsafe)
constexpr uint32_t kChunkCols = 256;      // y NZ store transpose chunk (columns)
constexpr uint32_t kNzInnerDim = 16;
constexpr uint32_t kNzFractalElems = kNzInnerDim * kNzInnerDim;
constexpr uint32_t kF32PerBlk = 8;
constexpr int32_t kVcgSrcRepStride = 8;  // vcgadd source stride (8 x 32B)
constexpr float kTanhClamp = 8.8f;       // fp32 tanh has saturated here

__aicore__ inline uint32_t AlignUp32(uint32_t v) { return (v + 31U) & ~31U; }

class FusedModulatedResidualLayerNormNz {
 public:
  struct GmAddrs {
    GM_ADDR x1;
    GM_ADDR x2;
    GM_ADDR gate;
    GM_ADDR scale;
    GM_ADDR r;
    GM_ADDR y;
  };

  __aicore__ inline void Init(const GmAddrs &addrs,
                              const tiling_detail::FusedModulatedResidualLayerNormNzTilingData *__restrict tiling,
                              TPipe *pipe) {
    blockIdx_ = GetBlockIdx();
    coreNum_ = tiling->coreNum;
    rows_ = tiling->rows;
    n_ = tiling->hidden;
    splitRow_ = tiling->splitRow;
    m1_ = tiling->m1;
    n1_ = tiling->n1;
    epsilon_ = tiling->epsilon;
    x2Scale_ = tiling->x2Scale;
    invN_ = tiling->invHidden;
    if (coreNum_ == 0 || rows_ == 0 || n_ == 0 || m1_ == 0 || n1_ == 0) {
      myGroups_ = 0;
      return;
    }
    gStart_ = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_) * m1_ / coreNum_);
    gEnd_ = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_ + 1) * m1_ / coreNum_);
    myGroups_ = (gEnd_ > gStart_) ? (gEnd_ - gStart_) : 0;
    if (myGroups_ == 0) {
      return;
    }
    // LadderSum plan for one full row of n fp32 lanes (n % 16 == 0 proven by
    // the tiling, so n % 8 == 0 holds).
    redLevels_ = 0;
    uint32_t perRow = n_;
    while (perRow >= kF32PerBlk && (perRow & (kF32PerBlk - 1U)) == 0U) {
      perRow /= kF32PerBlk;
      ++redLevels_;
    }
    redLand_ = perRow;
    if (redLevels_ == 0U || redLand_ == 0U) {
      myGroups_ = 0;
      return;
    }
    chunkCols_ = (n_ < kChunkCols) ? n_ : kChunkCols;
    chunkN1_ = chunkCols_ / kNzInnerDim;
    chunkElems_ = kGroupRows * chunkCols_;
    InitBuffers(addrs, pipe);
    InitEvents();
    BuildTables();
  }

  __aicore__ inline void Process() {
    if (myGroups_ == 0) {
      return;
    }
    outSeq_ = 0;
    for (uint32_t g = gStart_; g < gEnd_; ++g) {
      const uint32_t m0 = g * kGroupRows;
      if (g > gStart_) {
        // Previous group's vector work (es1 scratch / transpose temp) has
        // finished reading x1/x2 before MTE2 reloads the row slots.
        WaitFlag<HardEvent::V_MTE2>(evFree_[0]);
      }
      LoadRow(m0, 0);
      SetFlag<HardEvent::MTE2_V>(evLoad_[0]);
      LoadRow(m0 + 1U, 1);
      SetFlag<HardEvent::MTE2_V>(evLoad_[1]);
      Phase1(g, m0);
      // r (ND) output: one 128 KB copy from the hold tile; overlaps stats.
      SetFlag<HardEvent::V_MTE3>(evV2M3_);
      WaitFlag<HardEvent::V_MTE3>(evV2M3_);
      DataCopyParams rParams(static_cast<uint16_t>(kGroupRows), static_cast<uint16_t>(n_ / kNzInnerDim), 0, 0);
      DataCopy(rGm_[static_cast<uint64_t>(m0) * n_], holdH_, rParams);
      SetFlag<HardEvent::MTE3_V>(evM32V_);

      float mean[kGroupRows];
      float rstd[kGroupRows];
      if (m0 >= splitRow_ && n_ >= 96U) {
        ComputeStatsFast(mean, rstd, kGroupRows);
      } else {
        ComputeStats(g, m0, mean, rstd, kGroupRows);
      }
      ComputeOutput(m0, mean, rstd);
      StoreY(g, m0);
      if (g + 1U < gEnd_) {
        SetFlag<HardEvent::V_MTE2>(evFree_[0]);
      }
    }
    if (outSeq_ > 0U) {
      WaitFlag<HardEvent::MTE3_V>(evOutV_[0]);
    }
    if (outSeq_ > 1U) {
      WaitFlag<HardEvent::MTE3_V>(evOutV_[1]);
    }
  }

 private:
  __aicore__ inline void InitBuffers(const GmAddrs &addrs, TPipe *pipe) {
    x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.x1));
    x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.x2));
    gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.gate));
    scaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.scale));
    rGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.r));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(addrs.y));
    pipe->InitBuffer(holdBuf_, AlignUp32(kGroupRows * n_ * sizeof(half)));
    // One 4*n fp32 scratch arena:
    //   bytes [0, 4n)   x1 row slots (2n fp16) / stats row 0
    //   bytes [4n, 8n)  x2 row slots (2n fp16) / stats row 1
    //   bytes [8n, 12n) workF (n fp32)        / stats row 2
    //   bytes [12n, 16n) tmpF (n fp32)        / stats row 3
    // Stats treats the whole arena as four contiguous fp32 rows so one
    // RowSum call reduces kBatchRows rows at once (quarter the mask-change
    // barriers; 4*n <= 16384 lanes for n <= 4096). StoreY reuses the arena
    // base (x1All_[0]) for the 16 x chunkCols transpose temp.
    // The same arena doubles as StoreY's 16 x chunkCols fp32 transpose temp
    // via x1All_; for small n the transpose temp is larger than 4*n floats,
    // so size the arena for both users to avoid overflowing into the
    // following UB buffers (hold / eg / out).
    const uint32_t statsBytes = 4U * n_ * sizeof(float);
    const uint32_t tempBytes = kGroupRows * chunkCols_ * sizeof(half);
    pipe->InitBuffer(scratchBuf_, AlignUp32((statsBytes > tempBytes) ? statsBytes : tempBytes));
    pipe->InitBuffer(eg0Buf_, AlignUp32(n_ * sizeof(float)));
    pipe->InitBuffer(eg1Buf_, AlignUp32(n_ * sizeof(float)));
    pipe->InitBuffer(es0Buf_, AlignUp32(n_ * sizeof(half)));
    pipe->InitBuffer(outBuf_, AlignUp32(2U * chunkElems_ * sizeof(half)));
    pipe->InitBuffer(slotBuf_, AlignUp32(kSlotLanes * sizeof(float)));
    holdH_ = holdBuf_.Get<half>();
    scratchH_ = scratchBuf_.Get<half>();
    scratchF_ = scratchBuf_.Get<float>();
    // Row slots are interleaved [x1_s0, x2_s0, x1_s1, x2_s1] so each slot's
    // x1/x2 pair is contiguous and casts in one call.
    x1All_ = scratchH_[0];
    x2All_ = scratchH_[n_];
    workF_ = scratchF_[2U * n_];
    tmpF_ = scratchF_[3U * n_];
    slotF_ = slotBuf_.Get<float>();
    eg0F_ = eg0Buf_.Get<float>();
    eg1F_ = eg1Buf_.Get<float>();
    es0H_ = es0Buf_.Get<half>();
    outH_ = outBuf_.Get<half>();
  }

  __aicore__ inline void InitEvents() {
    for (uint32_t s = 0; s < kRowSlots; ++s) {
      evLoad_[s] = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
      evFree_[s] = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    }
    evV2M3_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    evM32V_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    evVS_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    evTailVS_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    evTailSV_ = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    for (uint32_t s = 0; s < 2U; ++s) {
      evV2M3Out_[s] = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
      evOutV_[s] = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    }
  }

  __aicore__ inline void LoadRow(uint32_t row, uint32_t slot) {
    const uint64_t ofs = static_cast<uint64_t>(row) * n_;
    DataCopy(x1All_[slot * 2U * n_], x1Gm_[ofs], n_);
    DataCopy(x2All_[slot * 2U * n_], x2Gm_[ofs], n_);
  }

  __aicore__ inline uint32_t TableRow(uint32_t row) const { return (row < splitRow_) ? 1U : 0U; }

  __aicore__ inline void ModulateMul(const LocalTensor<float> &dst, const LocalTensor<float> &src, uint32_t sel) {
    if (sel == 0) {
      Mul(dst, src, eg0F_, n_);
    } else {
      Mul(dst, src, eg1F_, n_);
    }
  }

  __aicore__ inline void ScaleMul(const LocalTensor<half> &dst, const LocalTensor<half> &src, uint32_t sel,
                                  const LocalTensor<half> &es1) {
    if (sel == 0) {
      Mul(dst, src, es0H_, n_);
    } else {
      Mul(dst, src, es1, n_);
    }
  }

  // Build tanh(gate)*x2Scale (fp32) for both rows and fp16(1+scale) for row 0
  // using the row slots as staging; one MTE2->V barrier. Row 1's scale table
  // is built per group into a scratch slot when needed (only groups that
  // intersect rows < splitRow).
  __aicore__ inline void BuildTables() {
    LocalTensor<half> gate0 = x1All_[0];
    LocalTensor<half> gate1 = x1All_[2U * n_];
    LocalTensor<half> sc0 = x2All_[0];
    DataCopy(gate0, gateGm_[0], n_);
    DataCopy(gate1, gateGm_[n_], n_);
    DataCopy(sc0, scaleGm_[0], n_);
    SetFlag<HardEvent::MTE2_V>(evLoad_[0]);
    WaitFlag<HardEvent::MTE2_V>(evLoad_[0]);
    Cast(eg0F_, gate0, RoundMode::CAST_NONE, n_);
    ApplyTanhX2Scale(eg0F_);
    Cast(eg1F_, gate1, RoundMode::CAST_NONE, n_);
    ApplyTanhX2Scale(eg1F_);
    Cast(tmpF_, sc0, RoundMode::CAST_NONE, n_);
    Adds(tmpF_, tmpF_, 1.0f, n_);
    Cast(es0H_, tmpF_, RoundMode::CAST_NONE, n_);
    SetFlag<HardEvent::V_MTE2>(evFree_[0]);
    WaitFlag<HardEvent::V_MTE2>(evFree_[0]);
  }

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

  // Sum one fp32 row in place (whole number of 32B blocks): kRedLevels_
  // hardware vcgadd levels fold 8 lanes into 1 each; redLand_ == 1 puts the
  // scalar sum at workF_[0].
  __aicore__ inline void ReduceTail(LocalTensor<float> &base, uint32_t rows) {
    if (redLand_ == 1U) {
      return;
    }
    SetFlag<HardEvent::V_S>(evTailVS_);
    WaitFlag<HardEvent::V_S>(evTailVS_);
    for (uint32_t r = 0; r < rows; ++r) {
      const uint32_t ofs = r * redLand_;
      float sum = 0.0f;
      for (uint32_t i = 0; i < redLand_; ++i) {
        sum += base.GetValue(ofs + i);
      }
      base.SetValue(r, sum);
    }
    SetFlag<HardEvent::S_V>(evTailSV_);
    WaitFlag<HardEvent::S_V>(evTailSV_);
  }

  __aicore__ inline void RowSum(LocalTensor<float> &base, uint32_t rows) {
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
    ReduceTail(base, rows);
  }

  // Same reduction ladder as RowSum, but keeps src intact by writing the
  // level-0 partial sums to dst (dst must hold rows * n / 8 floats).
  __aicore__ inline void RowSumDistinct(LocalTensor<float> &dst, const LocalTensor<float> &src, uint32_t rows) {
    uint32_t lv = n_;
    PipeBarrier<PIPE_V>();
    SetMaskCount();
    SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<int32_t>(rows * lv));
    BlockReduceSum<float, false>(dst, src, 1, MASK_PLACEHOLDER, 1, 1, kVcgSrcRepStride);
    lv /= kF32PerBlk;
    PipeBarrier<PIPE_V>();
    for (uint32_t level = 1; level < redLevels_; ++level) {
      SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<int32_t>(rows * lv));
      BlockReduceSum<float, false>(dst, dst, 1, MASK_PLACEHOLDER, 1, 1, kVcgSrcRepStride);
      lv /= kF32PerBlk;
      PipeBarrier<PIPE_V>();
    }
    SetMaskNorm();
    ResetMask();
    ReduceTail(dst, rows);
  }

  // Phase 1: stream 16 rows through two row slots and fill the hold tile with
  // r16; drains the two V_MTE2 events at the end.
  __aicore__ inline void Phase1(uint32_t g, uint32_t m0) {
    (void)g;
    for (uint32_t j = 0; j < kGroupRows; ++j) {
      const uint32_t cur = j & 1U;
      WaitFlag<HardEvent::MTE2_V>(evLoad_[cur]);
      LocalTensor<half> x1s = x1All_[cur * 2U * n_];
      LocalTensor<half> r16 = holdH_[j * n_];
      // [x1_slot, x2_slot] are contiguous: one Cast fills workF_ then tmpF_.
      Cast(workF_, x1s, RoundMode::CAST_NONE, 2U * n_);
      ModulateMul(tmpF_, tmpF_, TableRow(m0 + j));
      Add(workF_, workF_, tmpF_, n_);
      Cast(r16, workF_, RoundMode::CAST_NONE, n_);
      SetFlag<HardEvent::V_MTE2>(evFree_[cur]);
      if (j >= 1U && j + 1U < kGroupRows) {
        const uint32_t prev = (j - 1U) & 1U;
        WaitFlag<HardEvent::V_MTE2>(evFree_[prev]);
        LoadRow(m0 + j + 1U, prev);
        SetFlag<HardEvent::MTE2_V>(evLoad_[prev]);
      }
    }
    WaitFlag<HardEvent::V_MTE2>(evFree_[0]);
    WaitFlag<HardEvent::V_MTE2>(evFree_[1]);
  }

  // Mean, variance and batched rstd for all 16 rows in 4-row batches.
  // scratchF_ is treated as 4 contiguous fp32 rows; RowSum(rows=4) packs its
  // four sums at rowsF[0..3] (one mask-change ladder per batch). slotF_ keeps
  // batch b's four statistics at [b*8, +4); the 32-lane rstd chain runs once
  // over all slots (pad lanes stay zero and stay finite).
  __aicore__ inline void ComputeStats(uint32_t g, uint32_t m0, float *mean, float *rstd, uint32_t count) {
    (void)g;
    (void)m0;
    LocalTensor<float> rowsF = scratchF_;
    constexpr uint32_t kBatches = kGroupRows / kBatchRows;
    for (uint32_t b = 0; b < kBatches; ++b) {
      const uint32_t row0 = b * kBatchRows;
      for (uint32_t r = 0; r < kBatchRows; ++r) {
        Cast(rowsF[r * n_], holdH_[(row0 + r) * n_], RoundMode::CAST_NONE, n_);
      }
      RowSum(rowsF, kBatchRows);
      Adds(slotF_[b * kSlotStride], rowsF, 0.0f, kBatchRows);
    }
    SetFlag<HardEvent::V_S>(evVS_);
    WaitFlag<HardEvent::V_S>(evVS_);
    for (uint32_t b = 0; b < kBatches; ++b) {
      for (uint32_t r = 0; r < kBatchRows; ++r) {
        mean[b * kBatchRows + r] = slotF_.GetValue(b * kSlotStride + r) * invN_;
      }
    }
    Duplicate(slotF_, 0.0f, kSlotLanes);
    for (uint32_t b = 0; b < kBatches; ++b) {
      const uint32_t row0 = b * kBatchRows;
      for (uint32_t r = 0; r < kBatchRows; ++r) {
        LocalTensor<float> row = rowsF[r * n_];
        Cast(row, holdH_[(row0 + r) * n_], RoundMode::CAST_NONE, n_);
        Adds(row, row, -mean[row0 + r], n_);
        Mul(row, row, row, n_);
      }
      RowSum(rowsF, kBatchRows);
      Adds(slotF_[b * kSlotStride], rowsF, 0.0f, kBatchRows);
    }
    LocalTensor<float> invT = rowsF[0];
    LocalTensor<float> newtT = rowsF[kSlotLanes];
    Muls(slotF_, slotF_, invN_, kSlotLanes);
    Adds(slotF_, slotF_, epsilon_, kSlotLanes);
    Sqrt(invT, slotF_, kSlotLanes);
    Reciprocal(invT, invT, kSlotLanes);
    for (uint32_t it = 0; it < kNewtonRefinements; ++it) {
      Mul(newtT, invT, invT, kSlotLanes);
      Mul(newtT, newtT, slotF_, kSlotLanes);
      Muls(newtT, newtT, -1.0f, kSlotLanes);
      Adds(newtT, newtT, 3.0f, kSlotLanes);
      Mul(newtT, newtT, invT, kSlotLanes);
      Muls(invT, newtT, 0.5f, kSlotLanes);
    }
    SetFlag<HardEvent::V_S>(evVS_);
    WaitFlag<HardEvent::V_S>(evVS_);
    for (uint32_t b = 0; b < kBatches; ++b) {
      for (uint32_t r = 0; r < kBatchRows; ++r) {
        rstd[b * kBatchRows + r] = invT.GetValue(b * kSlotStride + r);
      }
    }
    (void)count;
  }

  // Single-pass statistics for groups at/after splitRow_ (eg1F_ is dead
  // there): Cast each 4-row batch once, reduce sum(x) into eg1F_ while
  // keeping the fp32 rows, then square and reduce in place. The second pass
  // Cast/Adds pair and the mid-stats V->S scalar wait are removed; variance
  // uses the identity sumsq/n - mean^2 (fp32, one clamp at zero). Means are
  // parked in eg1F_[n/2, +16) past the level-0 reduction output; the 32-lane
  // rstd chain runs once over slotF_ with the padding lanes left at zero.
  __aicore__ inline void ComputeStatsFast(float *mean, float *rstd, uint32_t count) {
    LocalTensor<float> rowsF = scratchF_;
    LocalTensor<float> sumDst = eg1F_;
    constexpr uint32_t kBatches = kGroupRows / kBatchRows;
    const uint32_t meanStore = n_ / 2;
    const uint32_t sqStore = meanStore + kGroupRows;
    const uint32_t tmpStore = sqStore + kGroupRows;
    for (uint32_t b = 0; b < kBatches; ++b) {
      const uint32_t row0 = b * kBatchRows;
      Cast(rowsF, holdH_[row0 * n_], RoundMode::CAST_NONE, kBatchRows * n_);
      RowSumDistinct(sumDst, rowsF, kBatchRows);
      Muls(sumDst, sumDst, invN_, kBatchRows);
      Adds(sumDst[meanStore + b * kBatchRows], sumDst, 0.0f, kBatchRows);
      Mul(rowsF, rowsF, rowsF, kBatchRows * n_);
      RowSum(rowsF, kBatchRows);
      Adds(sumDst[sqStore + b * kBatchRows], rowsF, 0.0f, kBatchRows);
    }
    // All 16 rows are contiguous now: one batched variance + rstd chain.
    LocalTensor<float> meanArr = sumDst[meanStore];
    LocalTensor<float> sqArr = sumDst[sqStore];
    LocalTensor<float> tmpArr = sumDst[tmpStore];
    LocalTensor<float> invT = rowsF[0];
    LocalTensor<float> newtT = rowsF[kGroupRows];
    Muls(sqArr, sqArr, invN_, kGroupRows);
    Mul(tmpArr, meanArr, meanArr, kGroupRows);
    Sub(sqArr, sqArr, tmpArr, kGroupRows);
    Maxs(sqArr, sqArr, 0.0f, kGroupRows);
    Adds(sqArr, sqArr, epsilon_, kGroupRows);
    Sqrt(invT, sqArr, kGroupRows);
    Reciprocal(invT, invT, kGroupRows);
    for (uint32_t it = 0; it < kNewtonRefinements; ++it) {
      Mul(newtT, invT, invT, kGroupRows);
      Mul(newtT, newtT, sqArr, kGroupRows);
      Muls(newtT, newtT, -1.0f, kGroupRows);
      Adds(newtT, newtT, 3.0f, kGroupRows);
      Mul(newtT, newtT, invT, kGroupRows);
      Muls(invT, newtT, 0.5f, kGroupRows);
    }
    SetFlag<HardEvent::V_S>(evVS_);
    WaitFlag<HardEvent::V_S>(evVS_);
    for (uint32_t r = 0; r < count; ++r) {
      mean[r] = meanArr.GetValue(r);
      rstd[r] = invT.GetValue(r);
    }
  }

  // Phase 2: overwrite the hold tile with y (double-rounded fp16). The r MTE3
  // copy from the hold tile must have finished first. Row 1's scale table is
  // built on demand into x2All_[0] using tmpF_ when this group has any
  // row < splitRow.
  __aicore__ inline void ComputeOutput(uint32_t m0, const float *mean, const float *rstd) {
    LocalTensor<half> es1 = x2All_[0];
    if (m0 < splitRow_) {
      DataCopy(es1, scaleGm_[n_], n_);
      SetFlag<HardEvent::MTE2_V>(evLoad_[0]);
      WaitFlag<HardEvent::MTE2_V>(evLoad_[0]);
      Cast(tmpF_, es1, RoundMode::CAST_NONE, n_);
      Adds(tmpF_, tmpF_, 1.0f, n_);
      Cast(es1, tmpF_, RoundMode::CAST_NONE, n_);
    }
    WaitFlag<HardEvent::MTE3_V>(evM32V_);
    for (uint32_t j = 0; j < kGroupRows; ++j) {
      LocalTensor<half> yrow = holdH_[j * n_];
      Cast(tmpF_, yrow, RoundMode::CAST_NONE, n_);
      Adds(tmpF_, tmpF_, -mean[j], n_);
      Muls(tmpF_, tmpF_, rstd[j], n_);
      Cast(yrow, tmpF_, RoundMode::CAST_NONE, n_);
      ScaleMul(yrow, yrow, TableRow(m0 + j), es1);
    }
  }

  // Write the hold tile as y NZ in 256-column chunks. Two TransDataTo5HD
  // (16x16 transpose) passes move the chunk from row-major hold into a
  // contiguous [chunkN1][16][16] NZ buffer, then one DataCopy writes chunkN1
  // 512B bursts straight into the NZ fractals (stride m1 * 16 blocks of 32B).
  // x1All_[0] is the transpose temp; outH_ is a double buffer, so MTE3
  // overlaps the next chunk's vector work and the next group's phase 1.
  // Fixed pointer tables are prepared once per call; only the 16 hold row
  // pointers advance between chunks.
  __aicore__ inline void StoreY(uint32_t g, uint32_t m0);

  uint32_t blockIdx_ = 0;
  uint32_t coreNum_ = 0;
  uint32_t rows_ = 0;
  uint32_t n_ = 0;
  uint32_t splitRow_ = 0;
  uint32_t m1_ = 0;
  uint32_t n1_ = 0;
  uint32_t gStart_ = 0;
  uint32_t gEnd_ = 0;
  uint32_t myGroups_ = 0;
  uint32_t redLevels_ = 0;
  uint32_t redLand_ = 0;
  uint32_t chunkCols_ = 0;
  uint32_t chunkN1_ = 0;
  uint32_t chunkElems_ = 0;
  uint32_t outSeq_ = 0;
  float epsilon_ = 1e-5f;
  float x2Scale_ = 1.0f;
  float invN_ = 0.0f;

  GlobalTensor<half> x1Gm_;
  GlobalTensor<half> x2Gm_;
  GlobalTensor<half> gateGm_;
  GlobalTensor<half> scaleGm_;
  GlobalTensor<half> rGm_;
  GlobalTensor<half> yGm_;

  TBuf<TPosition::VECCALC> holdBuf_;
  TBuf<TPosition::VECCALC> scratchBuf_;
  TBuf<TPosition::VECCALC> slotBuf_;
  TBuf<TPosition::VECCALC> eg0Buf_;
  TBuf<TPosition::VECCALC> eg1Buf_;
  TBuf<TPosition::VECCALC> es0Buf_;
  TBuf<TPosition::VECCALC> outBuf_;

  LocalTensor<half> holdH_;
  LocalTensor<half> scratchH_;
  LocalTensor<float> scratchF_;
  LocalTensor<half> x1All_;
  LocalTensor<half> x2All_;
  LocalTensor<float> workF_;
  LocalTensor<float> tmpF_;
  LocalTensor<float> slotF_;
  LocalTensor<float> eg0F_;
  LocalTensor<float> eg1F_;
  LocalTensor<half> es0H_;
  LocalTensor<half> outH_;

  event_t evLoad_[kRowSlots];
  event_t evFree_[kRowSlots];
  event_t evV2M3_ = static_cast<event_t>(0);
  event_t evM32V_ = static_cast<event_t>(0);
  event_t evVS_ = static_cast<event_t>(0);
  event_t evTailVS_ = static_cast<event_t>(0);
  event_t evTailSV_ = static_cast<event_t>(0);
  event_t evV2M3Out_[2];
  event_t evOutV_[2];
};

}  // namespace FusedModulatedResidualLayerNormNz

#include "fused_modulated_residual_layer_norm_nz_store.h"  // NOLINT(build/include_subdir)

#endif  // OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_H
