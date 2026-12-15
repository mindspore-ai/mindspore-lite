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

#ifndef FUSED_ADD_RMS_NORM_MIXED_H
#define FUSED_ADD_RMS_NORM_MIXED_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir)
#include "./fused_add_rms_norm_mixed_tiling_data.h"

using namespace AscendC;  // NOLINT(build/namespaces)

namespace FusedAddRmsNormMixedKrn {
// ---------------------------------------------------------------------------
// FusedAddRmsNormMixed: residual add + RMSNorm with a mixed-precision residual
// stream for Atlas 300I Duo (dav_m200). Pure-vector kernel (AICore task).
//
// Math (per row, x is fp16, everything else fp32):
//   r        = residual + fp32(x)                 (fp32, exact promotion)
//   sumsq    = sum_d r[d]^2                       (fp32)
//   y[d]     = fp16(r[d] * rsqrt(sumsq * invD + eps) * gamma[d])
//   residual_out = r
// The add, the reduction and the normalisation are fp32; y is rounded once.
//
// Replacement target: Cast(x f16->f32) -> InplaceAddRmsNorm(f32) -> Cast(f32->f16).
// Keeping x fp16 and emitting y fp16 removes the two Casts and halves the
// per-element traffic (~30B -> ~24B in-kernel UB / 12B of GM traffic).
//
// Layout / execution model (ND, rows = every dim but the last):
//   - Rows are striped over cores in blocks of rowBlock rows; a block is one
//     contiguous [rows, d] slice, so x / residual / y are each ONE DataCopy.
//   - x and residual tiles are double buffered on MTE2 (prefetch b+1 while V
//     works on b); the y tile is double buffered on MTE3. The residual_out copy
//     reads the fp32 work tile asynchronously and is ordered against the next
//     block's overwrite by a dedicated MTE3->V flag pair (work is never written
//     inside its own block after the copy is issued: pass 2 uses its own tile).
//   - Reduction: WholeReduceSum per 64-lane group (dstRepStride = 1 lays the
//     per-row partials contiguously), groups accumulated with a plain Add.
//   - The rsqrt chain (Muls invD -> Adds eps -> Sqrt -> Reciprocal) is batched
//     over the block's [rows] fp32 vector, then ONE V_S readback of `rows`
//     scalars; pass 2 applies the per-row scalar with a Muls per row and gamma
//     with a plain Mul per row (gamma is contiguous per row, so a per-row loop
//     avoids the stride-0/wrap problem of a single broadcast Mul).
//   - gamma is loaded once at the start and kept resident.
//
// Numerics: the fp16 x is promoted exactly; no fp16 square/add ever happens;
// the output y carries the op's single fp16 rounding.
// ---------------------------------------------------------------------------
constexpr uint32_t kReduceLanes = 64;         // fp32 lanes per reduce repeat
constexpr uint32_t kFp32PerBlock = 8;         // fp32 elements per 32B block
constexpr uint32_t kMaxRowBlock = 8;          // mirrors the tiling cap
constexpr uint32_t kGammaUbBytes = 8 * 1024;  // gamma staging cap (d <= 2048)
constexpr uint32_t kMaxD = kGammaUbBytes / sizeof(float);

// The five tensor addresses are passed as one aggregate so Init/InitCore stay
// within the five-parameter rule.
struct FusedAddRmsNormMixedTensors {
  GM_ADDR x;
  GM_ADDR residual;
  GM_ADDR gamma;
  GM_ADDR y;
  GM_ADDR residualOut;
};

class FusedAddRmsNormMixed {
 public:
  __aicore__ inline void Init(const FusedAddRmsNormMixedTensors &tensors,
                              const tiling_detail::FusedAddRmsNormMixedTilingData *__restrict tiling, TPipe *pipe) {
    blockIdx_ = GetBlockIdx();
    if (!LoadTiling(tiling)) {
      return;
    }
    InitCore(tensors, pipe);
  }

  __aicore__ inline void Process() {
    if (d_ == 0 || m_ == 0) {
      return;
    }
    const uint32_t totalBlocks = (m_ + rowBlock_ - 1) / rowBlock_;
    const uint32_t bStart = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_) * totalBlocks / coreNum_);
    const uint32_t bEnd = static_cast<uint32_t>(static_cast<uint64_t>(blockIdx_ + 1) * totalBlocks / coreNum_);
    if (bStart >= bEnd) {
      return;
    }

    // gamma is tiny and reused by every block: load once.
    DataCopy(gammaF_, gammaGm_, d_);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);

    LoadX(bStart, 0);
    LoadRes(bStart, 0);
    SetFlag<HardEvent::MTE2_V>(0);
    // Seed the ping-pong channels for the first iteration's waits.
    SetFlag<HardEvent::MTE3_V>(0);  // y tile 0 is free
    SetFlag<HardEvent::MTE3_V>(1);  // work tile is free

    uint32_t cur = 0;
    for (uint32_t b = bStart; b < bEnd; ++b) {
      ProcessBlock(b, bEnd, cur);
      cur ^= 1u;
    }
    WaitFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(1);
  }

 private:
  __aicore__ inline bool LoadTiling(const tiling_detail::FusedAddRmsNormMixedTilingData *__restrict tiling) {
    coreNum_ = tiling->coreNum;
    m_ = tiling->m;
    d_ = tiling->d;
    rowBlock_ = tiling->rowBlock;
    eps_ = tiling->eps;
    invD_ = tiling->invD;
    if (rowBlock_ == 0 || rowBlock_ > kMaxRowBlock) {
      rowBlock_ = 1;
    }
    if (coreNum_ == 0) {
      coreNum_ = 1;
    }
    // Tiling rejects this too; clearing d_ makes Process a safe no-op if a
    // stale tiling ever reaches the device with an oversized gamma.
    if (d_ == 0U || d_ > kMaxD) {
      d_ = 0;
      return false;
    }
    return true;
  }

  __aicore__ inline void InitCore(const FusedAddRmsNormMixedTensors &tensors, TPipe *pipe) {
    BindGlobalBuffers(tensors);
    InitBuffers(pipe);
    BindLocalTensors();
  }

  __aicore__ inline void BindGlobalBuffers(const FusedAddRmsNormMixedTensors &tensors) {
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tensors.x));
    resGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tensors.residual));
    gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tensors.gamma));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tensors.y));
    resOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tensors.residualOut));
  }

  __aicore__ inline void InitBuffers(TPipe *pipe) {
    const uint32_t tileElems = rowBlock_ * d_;
    // 24B/element: x ping-pong (2*2B) + residual ping-pong (2*4B) + y ping-pong
    // (2*2B) + the fp32 add tile (4B) + the fp32 pass-2 tile (4B).
    pipe->InitBuffer(xBuf_[0], tileElems * sizeof(half));
    pipe->InitBuffer(xBuf_[1], tileElems * sizeof(half));
    pipe->InitBuffer(resBuf_[0], tileElems * sizeof(float));
    pipe->InitBuffer(resBuf_[1], tileElems * sizeof(float));
    pipe->InitBuffer(yBuf_[0], tileElems * sizeof(half));
    pipe->InitBuffer(yBuf_[1], tileElems * sizeof(half));
    pipe->InitBuffer(workBuf_, tileElems * sizeof(float));
    pipe->InitBuffer(sqBuf_, tileElems * sizeof(float));
    pipe->InitBuffer(gammaBuf_, kGammaUbBytes);
    pipe->InitBuffer(sumBuf_, kMaxRowBlock * sizeof(float));
    pipe->InitBuffer(partBuf_, kMaxRowBlock * sizeof(float));
  }

  __aicore__ inline void BindLocalTensors() {
    xH_[0] = xBuf_[0].Get<half>();
    xH_[1] = xBuf_[1].Get<half>();
    resF_[0] = resBuf_[0].Get<float>();
    resF_[1] = resBuf_[1].Get<float>();
    yH_[0] = yBuf_[0].Get<half>();
    yH_[1] = yBuf_[1].Get<half>();
    workF_ = workBuf_.Get<float>();
    sqF_ = sqBuf_.Get<float>();
    gammaF_ = gammaBuf_.Get<float>();
    sumF_ = sumBuf_.Get<float>();
    partF_ = partBuf_.Get<float>();
  }

  __aicore__ inline uint32_t RowsOf(uint32_t block) const {
    const uint32_t m0 = block * rowBlock_;
    const uint32_t left = m_ - m0;
    return (left < rowBlock_) ? left : rowBlock_;
  }

  __aicore__ inline void LoadX(uint32_t block, uint32_t slot) {
    const uint32_t rows = RowsOf(block);
    DataCopy(xH_[slot], xGm_[static_cast<uint64_t>(block) * rowBlock_ * d_], rows * d_);
  }

  __aicore__ inline void LoadRes(uint32_t block, uint32_t slot) {
    const uint32_t rows = RowsOf(block);
    DataCopy(resF_[slot], resGm_[static_cast<uint64_t>(block) * rowBlock_ * d_], rows * d_);
  }

  // One block: pass 1 (add -> residual_out -> sumsq/rsqrt), next-block prefetch
  // and pass 2 (per-row scale -> gamma -> y). The op order is the pipeline
  // contract: DataCopy / SetFlag / WaitFlag pairs must not be reordered.
  __aicore__ inline void ProcessBlock(uint32_t b, uint32_t bEnd, uint32_t cur) {
    const uint32_t rows = RowsOf(b);
    const uint32_t elems = rows * d_;
    WaitFlag<HardEvent::MTE2_V>(0);
    // work is free once the previous block's residual_out copy has drained.
    WaitFlag<HardEvent::MTE3_V>(1);

    Cast(workF_, xH_[cur], RoundMode::CAST_NONE, elems);
    Add(workF_, workF_, resF_[cur], elems);

    // residual_out <- r (asynchronous; ordered by MTE3_V(1) next block).
    event_t evOut = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(evOut);
    WaitFlag<HardEvent::V_MTE3>(evOut);
    DataCopy(resOutGm_[static_cast<uint64_t>(b) * rowBlock_ * d_], workF_, elems);
    SetFlag<HardEvent::MTE3_V>(1);

    // x / residual tiles are consumed by V: hand them to MTE2 and prefetch.
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);
    if (b + 1 < bEnd) {
      LoadX(b + 1, cur ^ 1u);
      LoadRes(b + 1, cur ^ 1u);
      SetFlag<HardEvent::MTE2_V>(0);
    }

    ComputeInv(rows, elems);

    // y tile `cur` was drained two iterations ago.
    WaitFlag<HardEvent::MTE3_V>(0);
    for (uint32_t r = 0; r < rows; ++r) {
      Muls(sqF_[r * d_], workF_[r * d_], invLocal_[r], d_);
    }
    for (uint32_t r = 0; r < rows; ++r) {
      Mul(sqF_[r * d_], sqF_[r * d_], gammaF_, d_);
    }
    Cast(yH_[cur], sqF_, RoundMode::CAST_NONE, elems);
    event_t evY = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(evY);
    WaitFlag<HardEvent::V_MTE3>(evY);
    DataCopy(yGm_[static_cast<uint64_t>(b) * rowBlock_ * d_], yH_[cur], elems);
    SetFlag<HardEvent::MTE3_V>(0);
  }

  // Pass 1: sumsq of r, batched rsqrt chain, ONE V_S readback into invLocal_.
  __aicore__ inline void ComputeInv(uint32_t rows, uint32_t elems) {
    Mul(sqF_, workF_, workF_, elems);
    const uint32_t groups = d_ / kReduceLanes;
    const uint32_t srcRepStride = d_ / kFp32PerBlock;
    WholeReduceSum(sumF_, sqF_, static_cast<int32_t>(kReduceLanes), static_cast<int32_t>(rows), 1, 1,
                   static_cast<int32_t>(srcRepStride));
    for (uint32_t g = 1; g < groups; ++g) {
      WholeReduceSum(partF_, sqF_[g * kReduceLanes], static_cast<int32_t>(kReduceLanes), static_cast<int32_t>(rows), 1,
                     1, static_cast<int32_t>(srcRepStride));
      Add(sumF_, sumF_, partF_, rows);
    }
    // inv = rsqrt(sumsq * invD + eps), batched over the row block; V ops are
    // ordered within the pipe, so no intra-chain barrier is needed.
    Muls(sumF_, sumF_, invD_, rows);
    Adds(sumF_, sumF_, eps_, rows);
    Sqrt(sumF_, sumF_, rows);
    Reciprocal(sumF_, sumF_, rows);
    PipeBarrier<PIPE_V>();
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
    for (uint32_t r = 0; r < rows; ++r) {
      invLocal_[r] = sumF_.GetValue(r);
    }
  }

  uint32_t blockIdx_ = 0;
  uint32_t coreNum_ = 1;
  uint32_t m_ = 0;
  uint32_t d_ = 0;
  uint32_t rowBlock_ = 1;
  float eps_ = 1e-6f;
  float invD_ = 0.0f;
  float invLocal_[kMaxRowBlock] = {};

  GlobalTensor<half> xGm_;
  GlobalTensor<float> resGm_;
  GlobalTensor<float> gammaGm_;
  GlobalTensor<half> yGm_;
  GlobalTensor<float> resOutGm_;

  TBuf<TPosition::VECCALC> xBuf_[2];
  TBuf<TPosition::VECCALC> resBuf_[2];
  TBuf<TPosition::VECCALC> yBuf_[2];
  TBuf<TPosition::VECCALC> workBuf_;
  TBuf<TPosition::VECCALC> sqBuf_;
  TBuf<TPosition::VECCALC> gammaBuf_;
  TBuf<TPosition::VECCALC> sumBuf_;
  TBuf<TPosition::VECCALC> partBuf_;

  LocalTensor<half> xH_[2];
  LocalTensor<float> resF_[2];
  LocalTensor<half> yH_[2];
  LocalTensor<float> workF_;
  LocalTensor<float> sqF_;
  LocalTensor<float> gammaF_;
  LocalTensor<float> sumF_;
  LocalTensor<float> partF_;
};

}  // namespace FusedAddRmsNormMixedKrn

#endif  // FUSED_ADD_RMS_NORM_MIXED_H
