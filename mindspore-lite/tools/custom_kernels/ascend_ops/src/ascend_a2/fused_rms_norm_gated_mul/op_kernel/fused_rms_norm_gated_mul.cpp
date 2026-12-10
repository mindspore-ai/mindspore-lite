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
 * \file fused_rms_norm_gated_mul.cpp
 * \brief Device-kernel entry for FusedRmsNormGatedMul (A2 / arch22, AIV-only vector).
 *
 * Fuses the Gated DeltaNet gated-RMSNorm chain (RmsNorm + Sigmoid + Mul + Mul) over a flat
 * [rows, d] fp16 tensor, reproducing the network chain's two fp16 rounding points:
 *
 *   mean = (1/d) * sum_d float(x16[d])^2          # fp32 accumulation
 *   inv  = 1 / sqrt(mean + epsilon)               # fp32
 *   n16  = fp16(float(x16) * inv)                 # ROUNDING POINT 1
 *   t16  = fp16(float(w16) * float(n16))          # ROUNDING POINT 2 (exact fp16 multiply)
 *   y    = fp16(float(t16) * silu(float(g16)))    # silu fp32, final fp16 rounding
 *
 * Layout.  Rows are processed in UB row-blocks of blockRows rows held in a padded
 * [rows, dPad] tile (dPad = ceil(d/64)*64), so every 64-lane chunk boundary coincides with a
 * row boundary:
 *   - the row sums are one square pass per 64-lane chunk into a fp32 [rows, 64] accumulator (the
 *     first chunk squares the fp32 x copy already in bufG, the rest use the mixed-precision
 *     MulAddDst - a half x half product is exact in fp32, so both match the fp32 square-and-add
 *     they replace) plus ONE WholeReduceSum over the whole block;
 *   - the per-row rstd is broadcast with a single Brcb and applied directly in the x*inv multiply
 *     (level-0 Mul reading the 8-lane rstd block of row r for every 64-lane chunk), so no fully
 *     expanded rstd tile is ever materialised;
 *   - silu, the two fp16 rounding points, the weight multiply and the final mul are one vector
 *     op (count form) or one level-0 op per 64-lane chunk per block; a half repeat covers 128
 *     lanes, so for dPad <= 128 the fp16 weight multiply handles a whole padded row in one
 *     instruction (wider rows fall back to 64-lane chunks).
 * The kernel is vector-issue bound (measured 2.4 cycles per 64-lane repeat-op on the AIV pipe, with
 * the MTE2+MTE3 floor at ~17 us for the 50 MB working set when it is L2-hot), so the fp32 working
 * set is kept to two full-block buffers: bufG (gate fp32 -> x fp32 -> n16/t16 fp32 -> y fp32) and
 * bufD (silu). The block's first square-accumulate pass reuses bufG directly (no accumulator
 * clear), and the remaining 64-lane pass uses the mixed-precision MulAddDst (a half x half product
 * is exact in fp32, so it matches the fma it replaces).
 *
 * I/O is pipelined on MTE2 by two row-blocks: while block k computes, the copies of block
 * k+2 are already in flight (per-input TQue depth 3).
 */

#include "kernel_operator.h"
#include "fused_rms_norm_gated_mul_tiling_data.h"

namespace FusedRmsNormGatedMulKrn {

using namespace AscendC;

constexpr int32_t LANES_FP32 = 64;              // fp32 lanes per vector repeat
constexpr int32_t BLK_FP32 = 8;                 // fp32 lanes per 32B block
constexpr int32_t BLK_HALF = 16;                // half lanes per 32B block
constexpr int32_t PREFETCH = 2;                 // row-blocks kept in flight ahead of the compute block
constexpr int32_t IN_QUE_DEPTH = PREFETCH + 1;  // k in compute + k+1/k+2 prefetching
constexpr int32_t OUT_QUE_DEPTH = 2;            // result block + one in flight
constexpr int32_t HALF_REPEAT_LANES = 128;      // half lanes one vector repeat covers

__aicore__ inline int64_t MinI64(int64_t a, int64_t b) { return a < b ? a : b; }

class FusedRmsNormGatedMul {
 public:
  __aicore__ inline FusedRmsNormGatedMul(TPipe *pipe, const tiling_detail::FusedRmsNormGatedMulTilingData *td)
      : pipe_(pipe), td_(td) {}

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR gate, GM_ADDR y) {
    d_ = td_->d;
    dPad_ = td_->dPad;
    blockRows_ = td_->blockRows;
    rowBlocksF_ = dPad_ / BLK_FP32;
    rowBlocksH_ = dPad_ / BLK_HALF;
    chunks_ = td_->fullChunks;
    padN_ = dPad_ - d_;
    const int64_t numel = td_->rows * d_;
    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x), numel);
    gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate), numel);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), numel);
    wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(weight), d_);

    const uint32_t inBytes = static_cast<uint32_t>(blockRows_ * dPad_ * sizeof(half));
    const uint32_t fBytes = static_cast<uint32_t>(blockRows_ * dPad_ * sizeof(float));
    pipe_->InitBuffer(inXQue_, IN_QUE_DEPTH, inBytes);  // k in compute + k+1/k+2 prefetching
    pipe_->InitBuffer(inGQue_, IN_QUE_DEPTH, inBytes);
    pipe_->InitBuffer(outYQue_, OUT_QUE_DEPTH, inBytes);  // n16/t16/final y scratch + result
    pipe_->InitBuffer(bufGBuf_, fBytes);                  // gate fp32 -> x fp32 -> n16 fp32 -> y fp32
    pipe_->InitBuffer(bufDBuf_, fBytes);                  // -gate -> exp(-gate)+1 -> silu
    pipe_->InitBuffer(rowAccBuf_, static_cast<uint32_t>(blockRows_ * LANES_FP32 * sizeof(float)));
    pipe_->InitBuffer(rstd8Buf_, static_cast<uint32_t>(blockRows_ * BLK_FP32 * sizeof(float)));
    pipe_->InitBuffer(onesBuf_, static_cast<uint32_t>(LANES_FP32 * sizeof(float)));
    pipe_->InitBuffer(sumBuf_, static_cast<uint32_t>(LANES_FP32 * sizeof(float)));
    pipe_->InitBuffer(wUbBuf_, static_cast<uint32_t>(dPad_ * sizeof(half)));

    bufG_ = bufGBuf_.Get<float>();
    bufD_ = bufDBuf_.Get<float>();
    rowAcc_ = rowAccBuf_.Get<float>();
    rstd8_ = rstd8Buf_.Get<float>();
    ones_ = onesBuf_.Get<float>();
    sum_ = sumBuf_.Get<float>();
    wUb_ = wUbBuf_.Get<half>();
    Duplicate(ones_, 1.0F, LANES_FP32);
    LoadWeight();
  }

  __aicore__ inline void Process() {
    const int64_t rows = td_->rows;
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * td_->rowsPerCore;
    if (start >= rows) {
      return;
    }
    const int64_t n = MinI64(td_->rowsPerCore, rows - start);
    const int64_t nBlocks = (n + blockRows_ - 1) / blockRows_;
    IssueBlock(start, 0, n);
    if (nBlocks > 1) {
      IssueBlock(start, 1, n);
    }
    for (int64_t b = 0; b < nBlocks; ++b) {
      auto xT = inXQue_.DeQue<half>();
      auto gT = inGQue_.DeQue<half>();
      if (b + PREFETCH < nBlocks) {
        IssueBlock(start, b + PREFETCH, n);
      }
      const int64_t row0 = start + b * blockRows_;
      ComputeBlock(xT, gT, row0, MinI64(blockRows_, n - b * blockRows_));
      inXQue_.FreeTensor(xT);
      inGQue_.FreeTensor(gT);
    }
  }

 private:
  // fp16 weight -> wUb, pad lanes zero. The weight is kept in fp16 (no fp32 copy): the second
  // rounding point is a true fp16 multiply, t16 = fp16(w16 * n16).
  __aicore__ inline void LoadWeight() {
    if (padN_ > 0) {
      // The pad tail starts at a d*2 byte offset, which is only 32B aligned for d % 16 == 0, so
      // it cannot be written by a vector op. Zero the whole padded row first and let the copy
      // overwrite the real lanes.
      Duplicate(wUb_, static_cast<half>(0.0F), static_cast<int32_t>(dPad_));
      SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
      WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    }
    DataCopyPad(wUb_, wGm_, {1, static_cast<uint32_t>(d_ * sizeof(half)), 0, 0, 0},
                DataCopyPadExtParams<half>{false, 0, 0, 0});
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  }

  // Contiguous rows [row0, row0+rows) of `gm` -> one UB block. Unpadded rows (dPad == d) go in
  // one DataCopy; padded rows use one DataCopyPad per row (pad lanes are zeroed per block before
  // the row sums).
  __aicore__ inline void LoadRows(const LocalTensor<half> &dst, const GlobalTensor<half> &gm, int64_t row0,
                                  int64_t rows) {
    if (dPad_ == d_) {
      DataCopy(dst, gm[row0 * d_], static_cast<uint32_t>(rows * d_));
      return;
    }
    const uint32_t rowBytes = static_cast<uint32_t>(d_ * sizeof(half));
    for (int64_t r = 0; r < rows; ++r) {
      DataCopyPad(dst[r * dPad_], gm[(row0 + r) * d_], {1, rowBytes, 0, 0, 0},
                  DataCopyPadExtParams<half>{false, 0, 0, 0});
    }
  }

  __aicore__ inline void CopyOut(const LocalTensor<half> &src, int64_t row0, int64_t rows) {
    if (dPad_ == d_) {
      DataCopy(yGm_[row0 * d_], src, static_cast<uint32_t>(rows * d_));
      return;
    }
    const uint32_t rowBytes = static_cast<uint32_t>(d_ * sizeof(half));
    for (int64_t r = 0; r < rows; ++r) {
      DataCopyPad(yGm_[(row0 + r) * d_], src[r * dPad_], {1, rowBytes, 0, 0, 0});
    }
  }

  __aicore__ inline void IssueBlock(int64_t start, int64_t blockIdx, int64_t n) {
    const int64_t rows = MinI64(blockRows_, n - blockIdx * blockRows_);
    const int64_t row0 = start + blockIdx * blockRows_;
    auto xT = inXQue_.AllocTensor<half>();
    LoadRows(xT, xGm_, row0, rows);
    inXQue_.EnQue(xT);
    auto gT = inGQue_.AllocTensor<half>();
    LoadRows(gT, gGm_, row0, rows);
    inGQue_.EnQue(gT);
  }

  __aicore__ inline void ComputeBlock(const LocalTensor<half> &xT, const LocalTensor<half> &gT, int64_t row0,
                                      int64_t rows) {
    const int32_t n32 = static_cast<int32_t>(rows * dPad_);
    const uint64_t maskH = static_cast<uint64_t>(dPad_);
    const uint8_t rep = static_cast<uint8_t>(rows);
    const uint8_t rF = static_cast<uint8_t>(rowBlocksF_);
    const uint8_t rH = static_cast<uint8_t>(rowBlocksH_);
    const uint64_t mask64 = static_cast<uint64_t>(LANES_FP32);
    auto yT = outYQue_.AllocTensor<half>();

    // silu(gate): bufG = float(gate), bufD = silu(gate) = gate / (1 + exp(-gate)).
    Cast(bufG_, gT, RoundMode::CAST_NONE, n32);
    Muls(bufD_, bufG_, -1.0F, n32);
    Exp(bufD_, bufD_, n32);
    Adds(bufD_, bufD_, 1.0F, n32);
    Div(bufD_, bufG_, bufD_, n32);  // bufG is dead after this point

    // x -> fp32 in bufG (reused).
    Cast(bufG_, xT, RoundMode::CAST_NONE, n32);
    if (padN_ > 0) {
      // Padded d only: the per-row DataCopyPad left the lane tail untouched. The zeros go into
      // the fp32 copy, whose tail starts at a 32B boundary for every d % 8 == 0 (the tiling
      // contract); the fp16 view is only 32B aligned for d % 16 == 0, so writing there trips the
      // VEC alignment check for e.g. d = 8 or 136. It must also happen before the chunk-0 square
      // below, which reads this buffer.
      for (int64_t r = 0; r < rows; ++r) {
        Duplicate(bufG_[static_cast<int32_t>(r * dPad_ + d_)], 0.0F, static_cast<int32_t>(padN_));
      }
    }

    // Row sums: fp32 accumulator [rows, 64]; each 64-lane chunk of every row is added once
    // (mixed precision MulAddDst: half x half is exact in fp32 and the accumulate rounds like
    // the fp32 Add it replaces). One WholeReduceSum then packs one fp32 sum per row
    // (dstRepStride = 1 element).
    // Chunk 0 is a plain fp32 square of the x copy already in bufG (a fp16 square is exact in
    // fp32, so this is bit-identical to accumulating it into a zeroed accumulator); it replaces
    // both the accumulator clear and one pass over it. Remaining chunks accumulate.
    Mul(rowAcc_, bufG_, bufG_, mask64, rep, {1, 1, 1, BLK_FP32, rF, rF});
    if (padN_ > 0) {
      // Accumulate from the zeroed fp32 copy: the fp16 tail may still hold stale queue data.
      for (int64_t c = 1; c < chunks_; ++c) {
        MulAddDst(rowAcc_, bufG_[c * LANES_FP32], bufG_[c * LANES_FP32], mask64, rep, {1, 1, 1, BLK_FP32, rF, rF});
      }
    } else {
      for (int64_t c = 1; c < chunks_; ++c) {
        MulAddDst(rowAcc_, xT[c * LANES_FP32], xT[c * LANES_FP32], mask64, rep, {1, 1, 1, BLK_FP32, rH, rH});
      }
    }
    WholeReduceSum(sum_, rowAcc_, LANES_FP32, static_cast<int32_t>(rows), 1, 1, BLK_FP32);

    // inv = 1 / sqrt(mean + eps), one op over the rows lanes (<= 64 lanes).
    Muls(sum_, sum_, td_->invD, static_cast<int32_t>(rows));
    Adds(sum_, sum_, td_->epsilon, static_cast<int32_t>(rows));
    Sqrt(sum_, sum_, static_cast<int32_t>(rows));
    Div(sum_, ones_, sum_, static_cast<int32_t>(rows));

    // Expand inv to the whole block: Brcb replicates each value over its 8-lane block; the
    // x*inv Mul reads the 8-lane block of row r for every 64-lane chunk of that row
    // (src1BlkStride = 0, src1RepStride = 1 block).
    Brcb(rstd8_, sum_, static_cast<uint8_t>((rows + BLK_FP32 - 1) / BLK_FP32), {1, BLK_FP32});
    for (int64_t c = 0; c < chunks_; ++c) {
      Mul(bufG_[c * LANES_FP32], bufG_[c * LANES_FP32], rstd8_, mask64, rep, {1, 1, 0, rF, rF, 1});
    }
    Cast(yT, bufG_, RoundMode::CAST_RINT, n32);  // ROUNDING POINT 1: n16 = fp16(x * inv)

    // ROUNDING POINT 2: t16 = fp16(w * n16), a true fp16 multiply. When a padded row is at most
    // one half repeat wide (dPad <= 128, which includes the deployment dPad = 128 and dPad = 64),
    // one instruction handles a whole row and the weight tile is re-read from its start for every
    // row (src1RepStride = 0). Wider rows fall back to one 64-lane op per chunk.
    if (dPad_ <= HALF_REPEAT_LANES) {
      Mul(yT, yT, wUb_, maskH, rep, {1, 1, 1, rH, rH, 0});
    } else {
      for (int64_t c = 0; c < chunks_; ++c) {
        Mul(yT[c * LANES_FP32], yT[c * LANES_FP32], wUb_[c * LANES_FP32], mask64, rep, {1, 1, 1, rH, rH, 0});
      }
    }
    Cast(bufG_, yT, RoundMode::CAST_NONE, n32);  // float(t16), exact
    Mul(bufG_, bufG_, bufD_, n32);               // float(t16) * silu, fp32
    Cast(yT, bufG_, RoundMode::CAST_RINT, n32);  // final fp16 cast
    outYQue_.EnQue(yT);

    auto yD = outYQue_.DeQue<half>();
    CopyOut(yD, row0, rows);
    outYQue_.FreeTensor(yD);
  }

  TPipe *pipe_;
  const tiling_detail::FusedRmsNormGatedMulTilingData *td_;
  int64_t d_ = 0;
  int64_t dPad_ = 0;
  int64_t blockRows_ = 0;
  int64_t rowBlocksF_ = 0;
  int64_t rowBlocksH_ = 0;
  int64_t chunks_ = 0;
  int64_t padN_ = 0;
  GlobalTensor<half> xGm_;
  GlobalTensor<half> gGm_;
  GlobalTensor<half> yGm_;
  GlobalTensor<half> wGm_;
  TQue<QuePosition::VECIN, IN_QUE_DEPTH> inXQue_;
  TQue<QuePosition::VECIN, IN_QUE_DEPTH> inGQue_;
  TQue<QuePosition::VECOUT, OUT_QUE_DEPTH> outYQue_;
  TBuf<TPosition::VECCALC> bufGBuf_;
  TBuf<TPosition::VECCALC> bufDBuf_;
  TBuf<TPosition::VECCALC> rowAccBuf_;
  TBuf<TPosition::VECCALC> rstd8Buf_;
  TBuf<TPosition::VECCALC> onesBuf_;
  TBuf<TPosition::VECCALC> sumBuf_;
  TBuf<TPosition::VECCALC> wUbBuf_;
  LocalTensor<float> bufG_;
  LocalTensor<float> bufD_;
  LocalTensor<float> rowAcc_;
  LocalTensor<float> rstd8_;
  LocalTensor<float> ones_;
  LocalTensor<float> sum_;
  LocalTensor<half> wUb_;
};

}  // namespace FusedRmsNormGatedMulKrn

using AscendC::TPipe;

extern "C" __global__ __aicore__ void fused_rms_norm_gated_mul(GM_ADDR x, GM_ADDR weight, GM_ADDR gate, GM_ADDR y,
                                                               GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(tiling_detail::FusedRmsNormGatedMulTilingData);
  GET_TILING_DATA(tilingData, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  (void)workspaceGM;  // pure-AIV kernel, no workspace
  FusedRmsNormGatedMulKrn::FusedRmsNormGatedMul op(&pipe, &tilingData);
  op.Init(x, weight, gate, y);
  op.Process();
}
