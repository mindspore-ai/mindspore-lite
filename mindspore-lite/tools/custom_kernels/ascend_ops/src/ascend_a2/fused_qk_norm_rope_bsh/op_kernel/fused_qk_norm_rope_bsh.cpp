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
 * \file fused_qk_norm_rope_bsh.cpp
 * \brief Device-kernel entry for FusedQKNormRopeBSH (A2 / arch22, AIV-only).
 *
 * A2 counterpart of the Atlas 300I Duo FusedQKNormRopeBSH: flat BSH q/k rows and half-form
 * rotary tables. Fuses the per-head qk-norm + partial-RoPE chain
 *   per-head RMSNorm(q), per-head RMSNorm(k), 2 transposes,
 *   Slice/Concat/Neg/Add/Mul/Add (partial NeoX RoPE on the first ROT dims)
 * into ONE vector pass with a single fp16 rounding at the very end.
 *
 * Semantics per head row (x = row[head*D : head*D + D], fp32 compute):
 *   ms   = (1/D) * sum_d x[d]^2
 *   rstd = rsqrt(ms + epsilon)                       (2 Newton steps: rstd must not inherit
 *                                                     the hardware rsqrt approximation)
 *   xn   = x * (1 + gamma[d]) * rstd                 (Gemma-style zero-centred weight)
 *   out[0:H)    = xn[0:H)   * cos[0:H)    - xn[H:ROT) * sin[0:H)
 *   out[H:ROT)  = xn[H:ROT) * cos[0:H)    + xn[0:H)   * sin[0:H)          H = ROT/2
 *   out[ROT:D)  = xn[ROT:D)
 * cos/sin are the NeoX half-form tables ([M..., ROT/2]) and serve both halves of the rotation.
 * Only the final store is rounded to fp16 (CAST_RINT = RNE).
 *
 * Blocking: a block is `tokenBlock` tokens, i.e. tokenBlock*hq q head rows followed by
 * tokenBlock*hkv k head rows, staged as ONE contiguous fp16 copy per stream (q[m, :] is
 * contiguous in GM) and converted to one contiguous fp32 [nRows, D] tile. All rows of a block
 * share the token's rotary rows, so cos/sin are converted once per token.
 *
 * Reduction: per-row sum(x^2) is one raw vcadd (WholeReduceSum) per 64-lane half of every row --
 * mask = 64 lanes, repeatTimes = nRows with srcRepStride = one row, dstRepStride = 1 so the
 * per-repeat partials land contiguously at sums[0 .. nRows) and the d/64 halves are folded with
 * plain Adds. rstd is expanded to [nRows, D] with one Broadcast and applied with plain Muls.
 *
 * PIPELINE: MTE2 (in queue, depth 2) is prefetched one block ahead of the compute; MTE3 drains
 * through an out queue of depth 2. No workspace, no cross-core sync.
 */

#include "kernel_operator.h"
#include "fused_qk_norm_rope_bsh_tiling_data.h"

namespace FusedQKNormRopeBSHKrn {

using namespace AscendC;

constexpr int32_t kReduceLanes = 64;  // fp32 elements folded by one vcadd repeat (256 B)
constexpr int32_t kLaneChunk = 64;    // fp32 lanes covered by one level-0 mask word
constexpr int32_t kBlkF32 = 8;        // fp32 elements per 32 B block
constexpr int32_t kHalfAlign = 16;    // fp16 elements per 32 B block
constexpr int32_t kNewtonSteps = 2;   // rsqrt refinement steps (quadratic: 2 is ~1e-9)
constexpr int32_t kQueDepth = 2;      // MTE2/MTE3 double buffering
constexpr int32_t kAlignBytes = 32;   // InitBuffer sizes rounded to one block
constexpr uint32_t kRotaryTabs = 2;   // cos and sin staged by the same block copy
constexpr uint32_t kWorkTiles = 2;    // fp32 input tile and its square tile share one buffer
constexpr uint32_t kSumRegions = 3;   // sum | ms | Newton temporary
constexpr uint32_t kGammaTabs = 2;    // (1 + gamma_q) | (1 + gamma_k)
constexpr uint32_t kMaskWords = 2;    // 128 lanes = two 64-bit mask words
constexpr uint32_t kShapeDims = 2;    // [rows, cols] extents handed to Broadcast

__aicore__ inline uint32_t AlignUp(uint32_t value, uint32_t align) { return (value + align - 1) / align * align; }

class FusedQKNormRopeBSH {
 public:
  __aicore__ inline FusedQKNormRopeBSH(TPipe *pipe, const tiling_detail::FusedQKNormRopeBSHTilingData *td)
      : pipe_(pipe), td_(td) {}

  __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR gammaQ, GM_ADDR gammaK, GM_ADDR cos, GM_ADDR sin,
                              GM_ADDR qOut, GM_ADDR kOut) {
    tokens_ = td_->tokens;
    hq_ = td_->hq;
    hkv_ = td_->hkv;
    d_ = td_->d;
    half_ = td_->half;
    tb_ = td_->tokenBlock;
    coreNum_ = td_->coreNum;
    rowsPerTok_ = td_->rowsPerToken;
    reduceHalves_ = td_->reduceHalves;
    eps_ = td_->epsilon;
    invD_ = td_->invD;

    qGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(q), static_cast<uint64_t>(tokens_) * hq_ * d_);
    kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(k), static_cast<uint64_t>(tokens_) * hkv_ * d_);
    gqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gammaQ), d_);
    gkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gammaK), d_);
    cosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(cos), static_cast<uint64_t>(tokens_) * half_);
    sinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(sin), static_cast<uint64_t>(tokens_) * half_);
    qoGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(qOut), static_cast<uint64_t>(tokens_) * hq_ * d_);
    koGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(kOut), static_cast<uint64_t>(tokens_) * hkv_ * d_);

    const uint32_t rowElemsMax = tb_ * rowsPerTok_ * d_;            // halves of q|k rows
    const uint32_t csElemsMax = tb_ * half_;                        // halves per rotary table
    csBase_ = AlignUp(rowElemsMax, kHalfAlign);                     // 32 B aligned sub-slice
    const uint32_t sumElems = AlignUp(tb_ * rowsPerTok_, kBlkF32);  // 3 regions: sum | ms | newton tmp

    pipe_->InitBuffer(inQue_, kQueDepth, AlignUp((csBase_ + kRotaryTabs * csElemsMax) * sizeof(half), kAlignBytes));
    pipe_->InitBuffer(outQue_, kQueDepth, AlignUp(rowElemsMax * sizeof(half), kAlignBytes));
    pipe_->InitBuffer(xBuf_, kWorkTiles * rowElemsMax * sizeof(float));   // x tile + square tile
    pipe_->InitBuffer(csBuf_, kRotaryTabs * csElemsMax * sizeof(float));  // cos / sin fp32
    pipe_->InitBuffer(sumBuf_, kSumRegions * sumElems * sizeof(float));   // sum | ms | newton tmp
    // Rope scratch: one token's rows, one [nRowsTok, half] fp32 temp.
    const uint32_t ropeRowsMax = hq_ > hkv_ ? hq_ : hkv_;
    pipe_->InitBuffer(ropeBuf_, AlignUp(ropeRowsMax * half_, kBlkF32) * sizeof(float));
    pipe_->InitBuffer(gBuf_, kGammaTabs * AlignUp(d_, kBlkF32) * sizeof(float));  // (1+gamma_q) | (1+gamma_k)
    pipe_->InitBuffer(gStageBuf_, kGammaTabs * AlignUp(d_, kHalfAlign) * sizeof(half));

    xF_ = xBuf_.Get<float>();
    sqF_ = xBuf_.Get<float>()[rowElemsMax];
    cosF_ = csBuf_.Get<float>();
    sinF_ = csBuf_.Get<float>()[csElemsMax];
    sumF_ = sumBuf_.Get<float>();
    msF_ = sumBuf_.Get<float>()[sumElems];
    newtF_ = sumBuf_.Get<float>()[(kSumRegions - 1) * sumElems];
    ropeTmp_ = ropeBuf_.Get<float>();
    gqF_ = gBuf_.Get<float>();
    gkF_ = gBuf_.Get<float>()[AlignUp(d_, kBlkF32)];

    evM2V_ = static_cast<int32_t>(pipe_->FetchEventID(HardEvent::MTE2_V));
    LoadGamma();
  }

  __aicore__ inline void Process() {
    const uint32_t blocks = (tokens_ + tb_ - 1) / tb_;
    const uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
    bStart_ = blockIdx * blocks / coreNum_;
    bEnd_ = (blockIdx + 1) * blocks / coreNum_;
    if (bStart_ >= bEnd_) {
      return;  // more cores than blocks: this core has nothing to do
    }
    LoadBlock(bStart_);
    for (uint32_t b = bStart_; b < bEnd_; ++b) {
      LocalTensor<half> in = inQue_.DeQue<half>();
      if (b + 1 < bEnd_) {
        LoadBlock(b + 1);  // MTE2 of the next block overlaps this block's compute
      }
      LocalTensor<half> out = outQue_.AllocTensor<half>();
      ComputeBlock(in, out, BlockTokens(b));
      inQue_.FreeTensor(in);
      outQue_.EnQue(out);
      LocalTensor<half> outDeq = outQue_.DeQue<half>();
      CopyOut(b, outDeq);
      outQue_.FreeTensor(outDeq);
    }
  }

 private:
  __aicore__ inline uint32_t BlockTokens(uint32_t b) const {
    const uint32_t left = tokens_ - b * tb_;
    return left < tb_ ? left : tb_;
  }

  // (1 + gamma) in fp32 for both streams, once per core.
  __aicore__ inline void LoadGamma() {
    const uint32_t d = d_;
    auto stage = gStageBuf_.Get<half>();
    DataCopyPad(stage, gqGm_, {1, d * static_cast<uint32_t>(sizeof(half)), 0, 0, 0},
                DataCopyPadExtParams<half>{false, 0, 0, 0});
    DataCopyPad(stage[AlignUp(d, kHalfAlign)], gkGm_, {1, d * static_cast<uint32_t>(sizeof(half)), 0, 0, 0},
                DataCopyPadExtParams<half>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(evM2V_));
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(evM2V_));
    Cast(gqF_, stage, RoundMode::CAST_NONE, static_cast<int32_t>(d));
    Adds(gqF_, gqF_, 1.0F, static_cast<int32_t>(d));  // Gemma: scale by (1 + gamma)
    Cast(gkF_, stage[AlignUp(d, kHalfAlign)], RoundMode::CAST_NONE, static_cast<int32_t>(d));
    Adds(gkF_, gkF_, 1.0F, static_cast<int32_t>(d));
  }

  // One block of tokens: q rows (tb*hq) then k rows (tb*hkv), contiguous in both GM and UB.
  __aicore__ inline void LoadBlock(uint32_t b) {
    const uint32_t nt = BlockTokens(b);
    const uint32_t t0 = b * tb_;
    const uint32_t qElems = nt * hq_ * d_;
    const uint32_t kElems = nt * hkv_ * d_;
    const uint32_t csElems = nt * half_;
    auto t = inQue_.AllocTensor<half>();
    DataCopyPad(t, qGm_[static_cast<uint64_t>(t0) * hq_ * d_],
                {1, qElems * static_cast<uint32_t>(sizeof(half)), 0, 0, 0}, DataCopyPadExtParams<half>{false, 0, 0, 0});
    DataCopyPad(t[qElems], kGm_[static_cast<uint64_t>(t0) * hkv_ * d_],
                {1, kElems * static_cast<uint32_t>(sizeof(half)), 0, 0, 0}, DataCopyPadExtParams<half>{false, 0, 0, 0});
    // The rotary tables sit at the block-max row offset (csBase_), not right after the actual
    // rows: on the last, short block the two offsets differ, and ComputeBlock always reads
    // csBase_. The gap is dead space; every offset here is a multiple of half_ halves (>= 32 B).
    DataCopyPad(t[csBase_], cosGm_[static_cast<uint64_t>(t0) * half_],
                {1, csElems * static_cast<uint32_t>(sizeof(half)), 0, 0, 0},
                DataCopyPadExtParams<half>{false, 0, 0, 0});
    DataCopyPad(t[csBase_ + csElems], sinGm_[static_cast<uint64_t>(t0) * half_],
                {1, csElems * static_cast<uint32_t>(sizeof(half)), 0, 0, 0},
                DataCopyPadExtParams<half>{false, 0, 0, 0});
    inQue_.EnQue(t);
  }

  __aicore__ inline void CopyOut(uint32_t b, const LocalTensor<half> &out) {
    const uint32_t nt = BlockTokens(b);
    const uint32_t t0 = b * tb_;
    const uint32_t qElems = nt * hq_ * d_;
    const uint32_t kElems = nt * hkv_ * d_;
    DataCopyPad(qoGm_[static_cast<uint64_t>(t0) * hq_ * d_], out,
                {1, qElems * static_cast<uint32_t>(sizeof(half)), 0, 0, 0});
    DataCopyPad(koGm_[static_cast<uint64_t>(t0) * hkv_ * d_], out[qElems],
                {1, kElems * static_cast<uint32_t>(sizeof(half)), 0, 0, 0});
  }

  __aicore__ inline void ComputeBlock(const LocalTensor<half> &in, const LocalTensor<half> &out, uint32_t nt) {
    const uint32_t nq = nt * hq_;
    const uint32_t nk = nt * hkv_;
    const uint32_t nRows = nq + nk;
    const uint32_t rowElems = nRows * d_;
    const uint32_t csElems = nt * half_;
    const int32_t nRowsI = static_cast<int32_t>(nRows);

    // Rotary tables and the q|k row tile -> fp32 (one contiguous rail each).
    Cast(cosF_, in[csBase_], RoundMode::CAST_NONE, static_cast<int32_t>(csElems));
    Cast(sinF_, in[csBase_ + csElems], RoundMode::CAST_NONE, static_cast<int32_t>(csElems));
    Cast(xF_, in, RoundMode::CAST_NONE, static_cast<int32_t>(rowElems));
    Mul(sqF_, xF_, xF_, static_cast<int32_t>(rowElems));
    PipeBarrier<PIPE_V>();

    // Per-row sum(x^2). The D/64 column halves are folded first with repeat-strided level-0
    // Adds (one instruction per pair covers every row), so the block needs ONE vcadd instead
    // of D/64: on this part vcadd is by far the slowest vector instruction of the chain.
    const int32_t rowStrideBlk = static_cast<int32_t>(d_ / kBlkF32);
    {
      uint64_t laneMask[kMaskWords] = {~0ULL, 0ULL};
      const uint8_t rowBlocks = static_cast<uint8_t>(rowStrideBlk);
      const BinaryRepeatParams foldParams(1, 1, 1, rowBlocks, rowBlocks, rowBlocks);
      const uint8_t repeats = static_cast<uint8_t>(nRows);
      for (uint32_t step = 1; step < reduceHalves_; step <<= 1) {
        for (uint32_t h = 0; h + step < reduceHalves_; h += step << 1) {
          Add(sqF_[h * kLaneChunk], sqF_[h * kLaneChunk], sqF_[(h + step) * kLaneChunk], laneMask, repeats, foldParams);
        }
        if ((step << 1) < reduceHalves_) {
          PipeBarrier<PIPE_V>();
        }
      }
    }
    PipeBarrier<PIPE_V>();
    WholeReduceSum(sumF_, sqF_, kReduceLanes, nRowsI, 1, 1, rowStrideBlk);
    PipeBarrier<PIPE_V>();

    // ms = sum/D + eps; rstd = rsqrt(ms) driven to fp32 accuracy by Newton steps
    // (y <- y * (1.5 - 0.5 * ms * y^2)) so the result does not depend on the hardware
    // rsqrt approximation. ms is kept: it is the Newton input.
    Muls(msF_, sumF_, invD_, nRowsI);
    Adds(msF_, msF_, eps_, nRowsI);
    Rsqrt(sumF_, msF_, nRowsI);
    PipeBarrier<PIPE_V>();
    for (int32_t it = 0; it < kNewtonSteps; ++it) {
      Mul(newtF_, sumF_, sumF_, nRowsI);
      Mul(newtF_, newtF_, msF_, nRowsI);
      Muls(newtF_, newtF_, -0.5F, nRowsI);
      Adds(newtF_, newtF_, 1.5F, nRowsI);
      Mul(sumF_, sumF_, newtF_, nRowsI);
      PipeBarrier<PIPE_V>();
    }

    // rstd [nRows, 1] -> [nRows, D] in the dead square tile: one instruction, no scalar
    // round trip (vector operands must stay 32 B aligned and the packed rstd is not).
    uint32_t dstShape[kShapeDims] = {nRows, d_};
    uint32_t srcShape[kShapeDims] = {nRows, 1};
    Broadcast<float, kShapeDims, 1>(sqF_, sumF_, dstShape, srcShape);
    PipeBarrier<PIPE_V>();

    // (1 + gamma) and the rotation both run with repeat-strided level-0 instructions: one
    // instruction covers all rows of a stream (or all rows of one token), the weight / rotary
    // row is reused with a zero repeat stride. rstd is one uniform scalar per row and the
    // rotation is linear, so it is applied last as one elementwise pass over the whole block.
    ApplyGamma(xF_, nq, gqF_);
    ApplyGamma(xF_[nq * d_], nk, gkF_);
    for (uint32_t t = 0; t < nt; ++t) {
      const LocalTensor<float> cosRow = cosF_[t * half_];
      const LocalTensor<float> sinRow = sinF_[t * half_];
      RopeRows(xF_[t * hq_ * d_], hq_, cosRow, sinRow);
      RopeRows(xF_[(nq + t * hkv_) * d_], hkv_, cosRow, sinRow);
    }
    Mul(xF_, xF_, sqF_, static_cast<int32_t>(rowElems));
    Cast(out, xF_, RoundMode::CAST_RINT, static_cast<int32_t>(rowElems));  // the only fp16 rounding
  }

  // rows[d] *= (1 + gamma)[d] for nRowsTok consecutive rows (row stride d). One level-0 Mul
  // per 64-lane chunk of the row; the gamma chunk is reused for every row (src1RepStride = 0).
  __aicore__ inline void ApplyGamma(const LocalTensor<float> &rows, uint32_t nRowsTok, const LocalTensor<float> &gTab) {
    const uint8_t repeats = static_cast<uint8_t>(nRowsTok);
    const uint8_t rowBlocks = static_cast<uint8_t>(d_ / kBlkF32);
    uint64_t mask[kMaskWords] = {~0ULL, 0ULL};  // 64 fp32 lanes (D % 64 == 0 is enforced by tiling)
    const BinaryRepeatParams params(1, 1, 1, rowBlocks, rowBlocks, 0);
    for (uint32_t c = 0; c < d_; c += kLaneChunk) {
      Mul(rows[c], rows[c], gTab[c], mask, repeats, params);
    }
  }

  // NeoX rotate-half on the first rot dims of nRowsTok consecutive rows (row stride d), with
  // the half-form table serving both halves:
  //   outA = A*cos - B*sin, outB = B*cos + A*sin,  A = row[0:H), B = row[H:ROT), H = ROT/2
  // Five level-0 instructions per 64-lane chunk handle the rows of one token at once: the
  // rotary chunk is reused for every row (src1RepStride = 0) and both halves stay 32 B aligned.
  __aicore__ inline void RopeRows(const LocalTensor<float> &rows, uint32_t nRowsTok, const LocalTensor<float> &cosRow,
                                  const LocalTensor<float> &sinRow) {
    const uint8_t repeats = static_cast<uint8_t>(nRowsTok);
    const uint8_t rowBlocks = static_cast<uint8_t>(d_ / kBlkF32);
    const uint8_t tmpRowBlocks = static_cast<uint8_t>(half_ / kBlkF32);
    const BinaryRepeatParams rowParams(1, 1, 1, rowBlocks, rowBlocks, 0);     // cos/sin reused
    const BinaryRepeatParams tmpParams(1, 1, 1, tmpRowBlocks, rowBlocks, 0);  // dst = scratch
    const BinaryRepeatParams subParams(1, 1, 1, rowBlocks, rowBlocks, tmpRowBlocks);
    for (uint32_t c = 0; c < half_; c += kLaneChunk) {
      const uint32_t cnt = (half_ - c) < kLaneChunk ? (half_ - c) : kLaneChunk;
      uint64_t mask[kMaskWords] = {(cnt >= kLaneChunk) ? ~0ULL : ((1ULL << cnt) - 1ULL), 0ULL};
      const LocalTensor<float> t = ropeTmp_[c];                                    // per-token [nRowsTok, H] scratch
      Mul(t, rows[half_ + c], sinRow[c], mask, repeats, tmpParams);                // t   = B*sin
      Mul(rows[half_ + c], rows[half_ + c], cosRow[c], mask, repeats, rowParams);  // B = B*cos
      MulAddDst(rows[half_ + c], rows[c], sinRow[c], mask, repeats, rowParams);    // + A*sin
      Mul(rows[c], rows[c], cosRow[c], mask, repeats, rowParams);                  // A = A*cos
      Sub(rows[c], rows[c], t, mask, repeats, subParams);                          // A -= B*sin
    }
  }

  TPipe *pipe_;
  const tiling_detail::FusedQKNormRopeBSHTilingData *td_;
  uint32_t tokens_ = 0;
  uint32_t hq_ = 0;
  uint32_t hkv_ = 0;
  uint32_t d_ = 0;
  uint32_t half_ = 0;
  uint32_t tb_ = 0;
  uint32_t coreNum_ = 1;
  uint32_t rowsPerTok_ = 0;
  uint32_t reduceHalves_ = 0;
  uint32_t csBase_ = 0;
  uint32_t bStart_ = 0;
  uint32_t bEnd_ = 0;
  float eps_ = 1e-6F;
  float invD_ = 0.0F;
  int32_t evM2V_ = 0;

  GlobalTensor<half> qGm_;
  GlobalTensor<half> kGm_;
  GlobalTensor<half> gqGm_;
  GlobalTensor<half> gkGm_;
  GlobalTensor<half> cosGm_;
  GlobalTensor<half> sinGm_;
  GlobalTensor<half> qoGm_;
  GlobalTensor<half> koGm_;

  TQue<QuePosition::VECIN, kQueDepth> inQue_;
  TQue<QuePosition::VECOUT, kQueDepth> outQue_;
  TBuf<TPosition::VECCALC> xBuf_;
  TBuf<TPosition::VECCALC> csBuf_;
  TBuf<TPosition::VECCALC> sumBuf_;
  TBuf<TPosition::VECCALC> ropeBuf_;
  TBuf<TPosition::VECCALC> gBuf_;
  TBuf<TPosition::VECCALC> gStageBuf_;

  LocalTensor<float> xF_;
  LocalTensor<float> sqF_;
  LocalTensor<float> cosF_;
  LocalTensor<float> sinF_;
  LocalTensor<float> sumF_;
  LocalTensor<float> msF_;
  LocalTensor<float> newtF_;
  LocalTensor<float> ropeTmp_;
  LocalTensor<float> gqF_;
  LocalTensor<float> gkF_;
};

}  // namespace FusedQKNormRopeBSHKrn

using AscendC::TPipe;

extern "C" __global__ __aicore__ void fused_qk_norm_rope_bsh(GM_ADDR q, GM_ADDR k, GM_ADDR gamma_q, GM_ADDR gamma_k,
                                                             GM_ADDR cos, GM_ADDR sin, GM_ADDR q_out, GM_ADDR k_out,
                                                             GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(tiling_detail::FusedQKNormRopeBSHTilingData);
  GET_TILING_DATA(tilingData, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  (void)workspaceGM;  // pure-AIV kernel, no workspace
  TPipe pipe;
  FusedQKNormRopeBSHKrn::FusedQKNormRopeBSH op(&pipe, &tilingData);
  op.Init(q, k, gamma_q, gamma_k, cos, sin, q_out, k_out);
  op.Process();
}
