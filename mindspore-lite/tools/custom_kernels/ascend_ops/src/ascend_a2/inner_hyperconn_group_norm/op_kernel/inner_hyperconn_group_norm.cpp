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

/* inner_hyperconn_group_norm.cpp InnerHyperconnGroupNorm device entry (ascend910b, AIV vector only).

   One kernel replacing lite_boost model.py::_fused_grouped_rms_norm_forward
   (4x npu_rms_norm over the [.., G, group_size] view + torch.stack, 6 kernels,
   ~302 MB/call at prefill): per-stream RMS norm with per-stream gamma, all
   streams of a row in flight at once.

   Per row (cols = numStreams * groupSize, bf16 in / bf16 out):

     for each stream s (contiguous groupSize lanes of the last dim):
       sq    = fp32(x_s) * fp32(x_s)                  (fp32 accumulate contract)
       sum   = tree-reduce(sq)                        (vendor ReduceSumHalfInterval
                                                       order: halving-interval Add
                                                       + 64-lane WholeReduceSum)
       rstd_s = 1 / sqrt(sum * (1/groupSize) + eps)   (Sqrt + Div, NOT Rsqrt —
                                                       mirrors the vendor norm)
       out_s = fp32(x_s) * rstd_s * fp32(gamma_s)     (rounded to bf16 once)

   The summation order, the avg-factor placement (mul before/after the reduce
   is bit-identical: power-of-two scaling), the Sqrt+Div reciprocal and the
   single final bf16 rounding all mirror the CANN rms_norm kernel family that
   npu_rms_norm dispatches to, so the fused output tracks the 4x-npu_rms_norm
   chain to within the fp32 reduce-order tolerance (measured in NOTES.md).

   Parallelization: rows (B*T) split into contiguous row blocks of rowsPerCore
   strided across AIVs; gamma is staged to UB once per core (fp32 cast), each
   row is one MTE2 load + one vector pass + one MTE3 store (single DRAM round
   trip per direction). The per-stream rstd is computed on a packed [ns] fp32
   vector (one WholeReduceSum element per stream) and broadcast with the CANN
   rms_norm doPerformanceRstd idiom — Brcb(repeatTimes=ns, {1, 8}) fills one
   8-lane fp32 block per stream — so the apply-phase Mul reads an all-lanes
   window with src1BlkStride=0/src1RepStride=0. Zero V<->S scalar round trips
   in the hot loop.
*/

#include "kernel_operator.h"
#include "inner_hyperconn_group_norm_tiling_data.h"

using namespace AscendC;

using inner_hyperconn_group_norm_tiling_detail::HGN_ALIGN_LANES;
using inner_hyperconn_group_norm_tiling_detail::HGN_BF16_BYTES;
using inner_hyperconn_group_norm_tiling_detail::HGN_BRCB_BLK;
using inner_hyperconn_group_norm_tiling_detail::HGN_FP32_BYTES;
using inner_hyperconn_group_norm_tiling_detail::HGN_ONES_LANES;

namespace {

constexpr int64_t UB_ALIGN_BYTES = 32;  // vector-unit UB allocation alignment

__aicore__ inline void SyncMte2ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_V));
  SetFlag<HardEvent::MTE2_V>(id);
  WaitFlag<HardEvent::MTE2_V>(id);
}
__aicore__ inline void SyncVToMte3(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_MTE3));
  SetFlag<HardEvent::V_MTE3>(id);
  WaitFlag<HardEvent::V_MTE3>(id);
}
__aicore__ inline void SyncMte3ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE3_V));
  SetFlag<HardEvent::MTE3_V>(id);
  WaitFlag<HardEvent::MTE3_V>(id);
}
// Cross-queue orderings that gate the NEXT row's MTE2 load on (a) the V pipe
// being done with the shared staging buffer and (b) the MTE3 store having
// drained. Without these the MTE2 loads free-run ahead of the (much deeper) V
// pipeline and overwrite the staging buffer while earlier rows' stores are
// still pending behind their V->MTE3 flags — stores then read a later row's
// raw load (device-verified: out row r contained row r+2's raw input).
__aicore__ inline void SyncVToMte2(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_MTE2));
  SetFlag<HardEvent::V_MTE2>(id);
  WaitFlag<HardEvent::V_MTE2>(id);
}
__aicore__ inline void SyncMte3ToMte2(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE3_MTE2));
  SetFlag<HardEvent::MTE3_MTE2>(id);
  WaitFlag<HardEvent::MTE3_MTE2>(id);
}

struct UbScratch {
  TBuf<TPosition::VECCALC> buf;
  LocalTensor<bfloat16_t> gammaB;  // [cols]
  LocalTensor<float> gammaF;       // [cols] fp32 cast, staged once per core
  LocalTensor<float> onesV;        // [HGN_ONES_LANES]
  LocalTensor<float> rstdPacked;   // [ns + pad] packed per-stream sums -> rstds
  LocalTensor<float> rstdFill;     // [ns*HGN_BRCB_BLK*HGN_BRCB_BLK] Brcb fill: block s = rstd[s]
  LocalTensor<bfloat16_t> xB;      // [cols] row staging bf16 (reused as out staging)
  LocalTensor<float> xF;           // [cols] row fp32
  LocalTensor<float> sq;           // [groupSize] squares of one stream
};

__aicore__ inline void InitScratch(TPipe *pipe, UbScratch &ub, int64_t cols, int64_t groupSize, int64_t ns) {
  auto align = [](int64_t x) { return (x + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES; };
  int64_t o = 0;
  const int64_t oGammaB = o;
  o = align(o + cols * HGN_BF16_BYTES);
  const int64_t oGammaF = o;
  o = align(o + cols * HGN_FP32_BYTES);
  const int64_t oOnes = o;
  o = align(o + HGN_ONES_LANES * HGN_FP32_BYTES);
  const int64_t oRstdPacked = o;
  o = align(o + (ns + HGN_BRCB_BLK) * HGN_FP32_BYTES);
  const int64_t oRstdFill = o;
  o = align(o + ns * HGN_BRCB_BLK * HGN_BRCB_BLK * HGN_FP32_BYTES);
  const int64_t oXB = o;
  o = align(o + cols * HGN_BF16_BYTES);
  const int64_t oXF = o;
  o = align(o + cols * HGN_FP32_BYTES);
  const int64_t oSq = o;
  o = align(o + groupSize * HGN_FP32_BYTES);
  pipe->InitBuffer(ub.buf, static_cast<uint32_t>(o));

  ub.gammaB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cols), static_cast<uint32_t>(oGammaB));
  ub.gammaF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cols), static_cast<uint32_t>(oGammaF));
  ub.onesV = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(HGN_ONES_LANES), static_cast<uint32_t>(oOnes));
  ub.rstdPacked =
    ub.buf.GetWithOffset<float>(static_cast<uint32_t>(ns + HGN_BRCB_BLK), static_cast<uint32_t>(oRstdPacked));
  ub.rstdFill = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(ns * HGN_BRCB_BLK * HGN_BRCB_BLK),
                                            static_cast<uint32_t>(oRstdFill));
  ub.xB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cols), static_cast<uint32_t>(oXB));
  ub.xF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cols), static_cast<uint32_t>(oXF));
  ub.sq = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(groupSize), static_cast<uint32_t>(oSq));
}

}  // namespace

extern "C" __global__ __aicore__ void inner_hyperconn_group_norm(GM_ADDR hyper_input, GM_ADDR gamma, GM_ADDR normed,
                                                                 GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(inner_hyperconn_group_norm_tiling_detail::InnerHyperconnGroupNormTilingData);
  GET_TILING_DATA(tiling, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if ASCEND_IS_AIV {
    (void)workspaceGM;
    const int64_t rows = tiling.rows;
    const int64_t cols = tiling.cols;
    const int64_t groupSize = tiling.groupSize;
    const int64_t ns = tiling.numStreams;
    const int64_t rowsPerCore = tiling.rowsPerCore;
    const int64_t cores = tiling.usedCoreNum;
    const float eps = tiling.eps;
    const float avgFactor = tiling.avgFactor;

    const int64_t nBlocks = (rows + rowsPerCore - 1) / rowsPerCore;
    const int64_t bid = static_cast<int64_t>(GetBlockIdx());

    GlobalTensor<bfloat16_t> xGm, gammaGm, outGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(hyper_input), rows * cols);
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gamma), cols);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(normed), rows * cols);

    TPipe pipe;
    UbScratch ub;
    InitScratch(&pipe, ub, cols, groupSize, ns);

    // Per-core constants: gamma cast to fp32 once, ones for the reciprocal Div.
    DataCopy(ub.gammaB, gammaGm, static_cast<uint32_t>(cols));
    SyncMte2ToV(&pipe);
    Cast(ub.gammaF, ub.gammaB, RoundMode::CAST_NONE, static_cast<uint32_t>(cols));
    PipeBarrier<PIPE_V>();
    Duplicate(ub.onesV, 1.0F, static_cast<uint32_t>(HGN_ONES_LANES));
    PipeBarrier<PIPE_V>();

    // Broadcast-Mul params: src0 walks the row (64-lane repeats, 8-block
    // stride), src1 stays on the stream's rstd block — src1BlkStride=0 makes
    // every block of the 64-lane window read the stream's own 8-lane Brcb
    // block, src1RepStride=0 keeps it there across repeats.
    BinaryRepeatParams bpBcast;
    bpBcast.dstBlkStride = 1;
    bpBcast.src0BlkStride = 1;
    bpBcast.src1BlkStride = 0;
    bpBcast.dstRepStride = static_cast<uint8_t>(HGN_ALIGN_LANES / HGN_BRCB_BLK);
    bpBcast.src0RepStride = static_cast<uint8_t>(HGN_ALIGN_LANES / HGN_BRCB_BLK);
    bpBcast.src1RepStride = 0;

    for (int64_t blk = bid; blk < nBlocks; blk += cores) {
      const int64_t r0 = blk * rowsPerCore;
      const int64_t nR = (rows - r0) < rowsPerCore ? (rows - r0) : rowsPerCore;
      for (int64_t i = 0; i < nR; i++) {
        const int64_t row = r0 + i;
        DataCopy(ub.xB, xGm[row * cols], static_cast<uint32_t>(cols));
        SyncMte2ToV(&pipe);
        Cast(ub.xF, ub.xB, RoundMode::CAST_NONE, static_cast<uint32_t>(cols));
        PipeBarrier<PIPE_V>();

        // Per-stream sum of squares: vendor rms_norm ReduceSumHalfInterval
        // order — fold the tail (non-power-of-two widths), then halving-interval
        // Add down to a 64-lane window, then one 64-lane WholeReduceSum. WRS
        // (v220) writes exactly one element per repeat, so the per-stream dsts
        // at element offsets 0..ns-1 pack the sums contiguously (the CANN
        // ReduceSumMultiN packed layout relies on the same property).
        for (int64_t s = 0; s < ns; s++) {
          const int64_t base = s * groupSize;
          Mul(ub.sq, ub.xF[base], ub.xF[base], static_cast<uint32_t>(groupSize));
          PipeBarrier<PIPE_V>();
          if (groupSize > HGN_ALIGN_LANES) {
            int64_t body = 1;
            while (body * 2 <= groupSize) {
              body *= 2;
            }
            const int64_t tail = groupSize - body;
            if (tail > 0) {
              Add(ub.sq, ub.sq, ub.sq[body], static_cast<uint32_t>(tail));
              PipeBarrier<PIPE_V>();
            }
            while (body > HGN_ALIGN_LANES) {
              body /= 2;
              Add(ub.sq, ub.sq, ub.sq[body], static_cast<uint32_t>(body));
              PipeBarrier<PIPE_V>();
            }
          }
          WholeReduceSum(ub.rstdPacked[s], ub.sq, static_cast<uint32_t>(HGN_ALIGN_LANES), 1, 0, 1, 0);
          PipeBarrier<PIPE_V>();
        }

        // rstd_s = 1 / sqrt(mean_s + eps) on the packed vector, then broadcast
        // per stream with the vendor doPerformanceRstd Brcb idiom: repeat s
        // broadcasts packed element s into the contiguous 8-lane fp32 block s.
        const int32_t nsI = static_cast<int32_t>(ns);
        Muls(ub.rstdPacked, ub.rstdPacked, avgFactor, nsI);
        PipeBarrier<PIPE_V>();
        Adds(ub.rstdPacked, ub.rstdPacked, eps, nsI);
        PipeBarrier<PIPE_V>();
        Sqrt(ub.rstdPacked, ub.rstdPacked, nsI);
        PipeBarrier<PIPE_V>();
        Div(ub.rstdPacked, ub.onesV, ub.rstdPacked, nsI);
        PipeBarrier<PIPE_V>();
        Brcb(ub.rstdFill, ub.rstdPacked, static_cast<uint8_t>(nsI),
             BrcbRepeatParams(1, static_cast<uint16_t>(HGN_BRCB_BLK)));
        PipeBarrier<PIPE_V>();

        // out_s = (x_s * rstd_s) * gamma_s (fp32), single bf16 rounding at the
        // end — the CANN recipes rms_norm family order, device-verified as the
        // closest of three tried apply orderings vs the torch chain:
        //   (x*rstd)*gamma  67 lanes of 37.7M at prefill flip 1 bf16 ulp
        //   (x*gamma)*rstd  205 lanes (and nonzero at every shape)
        //   x*(rstd*gamma)  248 lanes (and nonzero at every shape)
        // The residual is the shipped npu_rms_norm's internal fp32 rounding
        // path, which no simple reordering reproduces (fp64 oracle: neither
        // side systematically closer, 37:30 — pure last-ulp rounding noise).
        for (int64_t s = 0; s < ns; s++) {
          const int64_t base = s * groupSize;
          Mul(ub.xF[base], ub.xF[base], ub.rstdFill[s * HGN_BRCB_BLK], static_cast<uint32_t>(HGN_ALIGN_LANES),
              static_cast<uint8_t>(groupSize / HGN_ALIGN_LANES), bpBcast);
          PipeBarrier<PIPE_V>();
          Mul(ub.xF[base], ub.xF[base], ub.gammaF[base], static_cast<uint32_t>(groupSize));
          PipeBarrier<PIPE_V>();
        }
        // fp32 -> bf16 downcast: CAST_NONE is a silent no-op on dav_c220
        // (asserts in kernel_operator_vec_vconv_impl.h); CAST_RINT is the
        // round-to-nearest-even conversion that matches torch .to(bfloat16).
        Cast(ub.xB, ub.xF, RoundMode::CAST_RINT, static_cast<uint32_t>(cols));
        SyncVToMte3(&pipe);
        DataCopy(outGm[row * cols], ub.xB, static_cast<uint32_t>(cols));
        // The next row's Cast reads xB and its DataCopy overwrites it, so both
        // must wait for this row's MTE3 read to finish (MTE3_V), and the next
        // row's MTE2 load must not overwrite the staging buffer until V is
        // done with it (V_MTE2) and the store has drained (MTE3_MTE2). Keep
        // all three cross-queue waits: dropping V_MTE2 relies on the MTE3
        // drain implying V completion, which is exactly the kind of implicit
        // ordering the device-verified row-overwrite bug (NOTES.md bug 2)
        // came from. Ping-pong double buffering is a follow-up optimization.
        SyncMte3ToV(&pipe);
        SyncVToMte2(&pipe);
        SyncMte3ToMte2(&pipe);
      }
    }
  }
}
