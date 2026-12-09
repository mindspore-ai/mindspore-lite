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

/*!
 * \file inner_gemma_rms_norm.cpp
 * \brief Device-kernel entry for InnerGemmaRmsNorm (A2 / arch22, AIV-only).
 *
 * Optimized variant of the CANN built-in GemmaRmsNorm. Instead of the built-in's per-head 4D
 * tiling (measured at ~0.1TB/s on head-wise 4D inputs), the norm input is
 * consumed as flat rows over the LAST dim (rows = numel / H), so per-head q_norm/k_norm tensors
 * and flat hidden norms share one full-bandwidth code path.
 *
 * ``add_residual`` selects between the two node forms the decoder layers need:
 *   pure mode:  norm_in = x1
 *   add mode:   sum = x1 + x2 (fp16 RNE, written out as the carried residual); norm_in = sum
 * The add-mode norm input is the *rounded* fp16 sum promoted back to fp32 (exact widening), which
 * makes the pair numerically identical to a standalone Add feeding the pure-mode kernel.
 *
 * Per row (fp32 compute, one fp16 rounding on the way out):
 *   rstd = rsqrt(mean(norm_in^2) + epsilon), the square sum via a two-stage WholeReduceSum:
 *     stage 1: ceil(H/64) repeats with dstRepStride=1 pack per-repeat partials at consecutive
 *              element offsets (groupnorm-proven layout);
 *     stage 2: one repeat with mask=reps1 folds the partials into sum2[0];
 *   y = norm_in * rstd * (1 + gamma) with (1 + gamma) pre-broadcast in fp32 once per core.
 * The reduce tail [H, ceil(H/64)*64) is zeroed once at Init and never rewritten afterwards.
 */

#include "kernel_operator.h"
#include "inner_gemma_rms_norm_tiling_data.h"

namespace InnerGemmaRmsNormKrn {

using namespace AscendC;

constexpr int32_t REDUCE_REPEAT = 64;   // fp32 elements covered by one whole-reduce repeat
constexpr int32_t SRC_REP_STRIDE = 8;   // 64 fp32 = 256B = 8 x 32B between stage-1 repeats
constexpr int32_t RSTD_BLOCK = 8;       // fp32 lanes in one reduce result block
constexpr int32_t RSTD_BYTES = 4;       // one fp32 rstd scalar written per row
constexpr int32_t SUM_BUF_ELEMS = 128;  // stage-1 partials (reps1 <= 64) + overlap lanes
constexpr int32_t BLK_BYTES = 32;       // UB row buffers rounded up to one block
constexpr int32_t QUEUE_DEPTH = 2;      // row queues double-buffer one in-flight copy

// GM tensor set bound at init. The addresses travel as one bundle so the init signature stays
// within the parameter-count guideline; the kernel entry keeps the argument list its op def fixes.
struct InnerGemmaRmsNormTensors {
  GM_ADDR x1;
  GM_ADDR x2;
  GM_ADDR gamma;
  GM_ADDR y;
  GM_ADDR sum;
  GM_ADDR rstd;
};

class InnerGemmaRmsNorm {
 public:
  __aicore__ inline InnerGemmaRmsNorm(TPipe *pipe, const tiling_detail::InnerGemmaRmsNormTilingData *td)
      : pipe_(pipe), td_(td) {}

  __aicore__ inline void Init(const InnerGemmaRmsNormTensors &tensors) {
    InitGlobalBuffers(tensors);
    InitUbBuffers();
    evM2V_ = pipe_->FetchEventID(HardEvent::MTE2_V);
    evVS_ = pipe_->FetchEventID(HardEvent::V_S);
    LoadGamma();
  }

  // Binds the GM tensors and caches the shape fields the row loop needs.
  __aicore__ inline void InitGlobalBuffers(const InnerGemmaRmsNormTensors &tensors) {
    rows_ = td_->rows;
    h_ = td_->h;
    hPad_ = td_->reps1 * REDUCE_REPEAT;
    addResidual_ = td_->addResidual != 0;
    const int64_t numel = rows_ * h_;
    x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tensors.x1), numel);
    x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tensors.x2), numel);
    gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tensors.gamma), h_);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tensors.y), numel);
    sumGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(tensors.sum), numel);
    rstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(tensors.rstd), rows_);
  }

  // Reserves the double-buffered row queues and the fp32 scratch rails of one core.
  __aicore__ inline void InitUbBuffers() {
    const uint32_t rowUb = static_cast<uint32_t>((h_ * sizeof(half) + BLK_BYTES - 1) / BLK_BYTES * BLK_BYTES);
    pipe_->InitBuffer(in1Que_, QUEUE_DEPTH, rowUb);
    pipe_->InitBuffer(in2Que_, QUEUE_DEPTH, rowUb);
    pipe_->InitBuffer(outYQue_, QUEUE_DEPTH, rowUb);
    pipe_->InitBuffer(outSumQue_, QUEUE_DEPTH, rowUb);
    pipe_->InitBuffer(outRstdQue_, QUEUE_DEPTH, RSTD_BLOCK * sizeof(float));
    pipe_->InitBuffer(xFBuf_, hPad_ * sizeof(float));   // fp32 working row (norm input)
    pipe_->InitBuffer(x2FBuf_, hPad_ * sizeof(float));  // x2 fp32, then reused as the y working row
    pipe_->InitBuffer(xSqBuf_, hPad_ * sizeof(float));  // norm_input^2 row (padded tail kept zero)
    pipe_->InitBuffer(gFBuf_, h_ * sizeof(float));      // (1 + gamma) fp32, loaded once
    pipe_->InitBuffer(gUbBuf_, rowUb);
    pipe_->InitBuffer(sumBuf_, SUM_BUF_ELEMS * sizeof(float));

    xF_ = xFBuf_.Get<float>(hPad_);
    x2F_ = x2FBuf_.Get<float>(hPad_);
    xSq_ = xSqBuf_.Get<float>(hPad_);
    gF_ = gFBuf_.Get<float>(h_);
    sum_ = sumBuf_.Get<float>(SUM_BUF_ELEMS);
  }

  __aicore__ inline void Process() {
    const int64_t blockDim = GetBlockNum();
    const int64_t rowsPerCore = (rows_ + blockDim - 1) / blockDim;
    const int64_t rowEnd = Min(GetBlockIdx() * rowsPerCore + rowsPerCore, rows_);
    for (int64_t r = GetBlockIdx() * rowsPerCore; r < rowEnd; ++r) {
      if (addResidual_) {
        ProcessAddRow(r);
      } else {
        ProcessNormRow(r);
      }
    }
  }

 private:
  __aicore__ inline static int64_t Min(int64_t a, int64_t b) { return a < b ? a : b; }

  // (1 + gamma) in fp32, plus the once-only zeroing of the reduce tail xSq_[h, hPad).
  __aicore__ inline void LoadGamma() {
    auto gUb = gUbBuf_.Get<half>(h_);
    DataCopyPad(gUb, gammaGm_, {1, static_cast<uint32_t>(h_ * sizeof(half)), 0, 0, 0},
                DataCopyPadExtParams<half>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(evM2V_);
    WaitFlag<HardEvent::MTE2_V>(evM2V_);
    Cast(gF_, gUb, RoundMode::CAST_NONE, static_cast<uint32_t>(h_));
    Adds(gF_, gF_, 1.0F, static_cast<uint32_t>(h_));  // Gemma: y = x * rstd * (1 + gamma)
    if (td_->pad > 0) {
      Duplicate<float>(xSq_[h_], 0.0F, static_cast<uint32_t>(td_->pad));
    }
  }

  // Square-sum -> rstd for the fp32 row already staged in xF_; stores the scalar to GM and returns
  // it. The caller owns xF_ afterwards.
  __aicore__ inline float ReduceRstd(int64_t r) {
    const uint32_t hU = static_cast<uint32_t>(h_);
    Mul(xSq_, xF_, xF_, hU);
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sum_, xSq_, REDUCE_REPEAT, static_cast<int32_t>(td_->reps1), 1, 1, SRC_REP_STRIDE);
    PipeBarrier<PIPE_V>();
    // stage 2 folds the partials into the queued rstd block; it runs on all 8 result lanes to stay
    // correct regardless of the reduce replication semantics, then rstd is read back as a scalar.
    // The block travels through the VECOUT queue: its buffer reuse and the UB->GM 4B copy are then
    // ordered by the same handshake as the y rows -- a bare sum2_ rail would let the next row's
    // reduce overwrite the source of a copy that MTE3 has not picked up yet.
    auto rstdUb = outRstdQue_.AllocTensor<float>();
    WholeReduceSum(rstdUb, sum_, static_cast<int32_t>(td_->reps1), 1, RSTD_BLOCK, 1, 1);
    PipeBarrier<PIPE_V>();
    Muls(rstdUb, rstdUb, td_->invH, RSTD_BLOCK);
    Adds(rstdUb, rstdUb, td_->epsilon, RSTD_BLOCK);
    Rsqrt(rstdUb, rstdUb, RSTD_BLOCK);
    SetFlag<HardEvent::V_S>(evVS_);
    WaitFlag<HardEvent::V_S>(evVS_);
    const float rstd = rstdUb.GetValue(0);
    outRstdQue_.EnQue(rstdUb);
    auto rstdOut = outRstdQue_.DeQue<float>();
    DataCopyPad(rstdGm_[r], rstdOut, {1, RSTD_BYTES, 0, 0, 0});
    outRstdQue_.FreeTensor(rstdOut);
    return rstd;
  }

  // y = norm_in * rstd * (1 + gamma) from the fp32 row in xF_; stages the fp16 result in yOut.
  __aicore__ inline void WriteY() {
    const uint32_t hU = static_cast<uint32_t>(h_);
    Mul(x2F_, xF_, gF_, hU);
    Muls(x2F_, x2F_, rstd_, hU);
    auto yUb = outYQue_.AllocTensor<half>();
    Cast(yUb, x2F_, RoundMode::CAST_RINT, hU);
    outYQue_.EnQue(yUb);
  }

  // Pure mode: one fp16 row in, the normed row out; x2 stays untouched and sum is not written.
  __aicore__ inline void ProcessNormRow(int64_t r) {
    const uint32_t hU = static_cast<uint32_t>(h_);
    const uint32_t rowBytes = static_cast<uint32_t>(h_ * sizeof(half));

    auto xUb = in1Que_.AllocTensor<half>();
    DataCopyPad(xUb, x1Gm_[r * h_], {1, rowBytes, 0, 0, 0}, DataCopyPadExtParams<half>{false, 0, 0, 0});
    in1Que_.EnQue(xUb);
    auto xDeq = in1Que_.DeQue<half>();
    Cast(xF_, xDeq, RoundMode::CAST_NONE, hU);
    in1Que_.FreeTensor(xDeq);

    rstd_ = ReduceRstd(r);
    WriteY();
    auto yOut = outYQue_.DeQue<half>();
    DataCopyPad(yGm_[r * h_], yOut, {1, rowBytes, 0, 0, 0});
    outYQue_.FreeTensor(yOut);
  }

  // Add mode: sum = x1 + x2 (fp16 RNE, both outputs build on the rounded value), then the norm.
  __aicore__ inline void ProcessAddRow(int64_t r) {
    const uint32_t hU = static_cast<uint32_t>(h_);
    const uint32_t rowBytes = static_cast<uint32_t>(h_ * sizeof(half));

    auto x1Ub = in1Que_.AllocTensor<half>();
    auto x2Ub = in2Que_.AllocTensor<half>();
    DataCopyPad(x1Ub, x1Gm_[r * h_], {1, rowBytes, 0, 0, 0}, DataCopyPadExtParams<half>{false, 0, 0, 0});
    DataCopyPad(x2Ub, x2Gm_[r * h_], {1, rowBytes, 0, 0, 0}, DataCopyPadExtParams<half>{false, 0, 0, 0});
    in1Que_.EnQue(x1Ub);
    in2Que_.EnQue(x2Ub);
    auto x1Deq = in1Que_.DeQue<half>();
    auto x2Deq = in2Que_.DeQue<half>();
    Cast(xF_, x1Deq, RoundMode::CAST_NONE, hU);
    Cast(x2F_, x2Deq, RoundMode::CAST_NONE, hU);
    in1Que_.FreeTensor(x1Deq);
    in2Que_.FreeTensor(x2Deq);

    // sum = x1 + x2, rounded to fp16 exactly once (the value both outputs build on).
    Add(xF_, xF_, x2F_, hU);
    auto sumUb = outSumQue_.AllocTensor<half>();
    Cast(sumUb, xF_, RoundMode::CAST_RINT, hU);
    PipeBarrier<PIPE_V>();
    // Norm input is the *rounded* sum promoted back to fp32 (exact widening), matching an Add
    // node feeding the standalone norm kernel; x2F_ is free from here on and becomes the y row.
    Cast(xF_, sumUb, RoundMode::CAST_NONE, hU);
    outSumQue_.EnQue(sumUb);

    rstd_ = ReduceRstd(r);
    WriteY();

    auto sumOut = outSumQue_.DeQue<half>();
    DataCopyPad(sumGm_[r * h_], sumOut, {1, rowBytes, 0, 0, 0});
    outSumQue_.FreeTensor(sumOut);
    auto yOut = outYQue_.DeQue<half>();
    DataCopyPad(yGm_[r * h_], yOut, {1, rowBytes, 0, 0, 0});
    outYQue_.FreeTensor(yOut);
  }

  TPipe *pipe_;
  const tiling_detail::InnerGemmaRmsNormTilingData *td_;
  int64_t rows_ = 0;
  int64_t h_ = 0;
  int64_t hPad_ = 0;
  bool addResidual_ = false;
  float rstd_ = 0.0F;
  GlobalTensor<half> x1Gm_;
  GlobalTensor<half> x2Gm_;
  GlobalTensor<half> gammaGm_;
  GlobalTensor<half> yGm_;
  GlobalTensor<half> sumGm_;
  GlobalTensor<float> rstdGm_;
  TQue<QuePosition::VECIN, QUEUE_DEPTH> in1Que_;
  TQue<QuePosition::VECIN, QUEUE_DEPTH> in2Que_;
  TQue<QuePosition::VECOUT, QUEUE_DEPTH> outYQue_;
  TQue<QuePosition::VECOUT, QUEUE_DEPTH> outSumQue_;
  TQue<QuePosition::VECOUT, QUEUE_DEPTH> outRstdQue_;
  TBuf<TPosition::VECCALC> xFBuf_;
  TBuf<TPosition::VECCALC> x2FBuf_;
  TBuf<TPosition::VECCALC> xSqBuf_;
  TBuf<TPosition::VECCALC> gFBuf_;
  TBuf<TPosition::VECCALC> gUbBuf_;
  TBuf<TPosition::VECCALC> sumBuf_;
  LocalTensor<float> xF_;
  LocalTensor<float> x2F_;
  LocalTensor<float> xSq_;
  LocalTensor<float> gF_;
  LocalTensor<float> sum_;
  int32_t evM2V_ = 0;
  int32_t evVS_ = 0;
};
}  // namespace InnerGemmaRmsNormKrn

using AscendC::TPipe;

extern "C" __global__ __aicore__ void inner_gemma_rms_norm(GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR y,
                                                           GM_ADDR sum, GM_ADDR rstd, GM_ADDR workspaceGM,
                                                           GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(tiling_detail::InnerGemmaRmsNormTilingData);
  GET_TILING_DATA(tilingData, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  (void)workspaceGM;  // pure-AIV kernel, no workspace
  InnerGemmaRmsNormKrn::InnerGemmaRmsNorm op(&pipe, &tilingData);
  op.Init({x1, x2, gamma, y, sum, rstd});
  op.Process();
}
