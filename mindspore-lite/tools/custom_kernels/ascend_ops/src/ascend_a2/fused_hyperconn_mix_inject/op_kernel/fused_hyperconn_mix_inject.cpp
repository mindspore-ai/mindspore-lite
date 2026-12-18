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

/* fused_hyperconn_mix_inject.cpp FusedHyperconnMixInject device entry (ascend910b, AIV vector only).

   One kernel replacing the elementwise/reduce segment of lite_boost
   model.py::_gated_residual_forward plus the decoder-layer injection combine
   (sigmoid + mul + mean + broadcast-mul + add, ~8 kernels, ~0.8-1.0 GB/call
   at prefill):

     mixed[b,t,d]   = (1/S) * sum_s fp32( bf16( sigmoid(mix_gate_s)[b,t,d] *
                                             normed_s[b,t,d] ) )
     new_hidden[b,t,s*hs+d] = bf16( fp32(hyper_input[b,t,s*hs+d]) +
                                    fp32( bf16( fp32(inj_s) * fp32(block_out[b,t,d]) ) ) )
       with inj_s = bf16(2 * sigmoid(fp32(inject_logits[b,t,s] / 4)))

   Bit-exactness contract vs the torch chain: every intermediate
   the torch chain materializes as a bf16 TENSOR is re-rounded to bf16 here
   (the y = logits/4 sigmoid input, the sigmoid output, the per-stream
   injection scalars, the per-stream products), and the mean accumulates in
   fp32. ascend910b vector units have no bf16 arithmetic (only
   half/float/int16/int32), so — exactly like the CANN aclnn kernels underneath
   torch — every elementwise op runs in fp32 on the exact upcast of the bf16
   operands. The sigmoid sequence bf16(-y) -> Exp -> +1 -> reciprocal-Div -> x2
   replicates aclnnSigmoid's op-for-op: the output is bit-identical to the
   torch chain (device-verified, 37.7M lanes at prefill, 0 mismatches).

   Per-stream scalars (the injection weights) are rounded to bf16 exactly as
   the torch chain materializes them, then fanned out to a 64-lane UB window
   per stream with Duplicate and applied with rep-stride-0 broadcast Muls.
   The scalar fan-out uses the CANN add_rms_norm V<->S idiom (one SetFlag/
   GetValue/SetFlag round trip per row — two event pairs, the same pattern
   the production norm kernels run per row).
   with_inject=false (the model-level mixer) skips the inject phase entirely:
   block_out / hyper_input are never read, only `mixed` is written.
   with_mix=false (the decoder's re-injection pass) skips the mix phase
   instead: normed / mix_gate are never read, the weighted mean and the
   `mixed` store are dropped, and the new_hidden segment (unchanged code) is
   bit-identical to a full mix+inject call.

   Parallelization: rows (B*T) split into contiguous row blocks of rowsPerCore
   strided across AIVs. Each row is one MTE2 pass (normed+mix_gate [+block_out+
   hyper_input]), one vector pass, one/two MTE3 stores: a single DRAM round
   trip per direction per tensor.
*/

#include "kernel_operator.h"
#include "fused_hyperconn_mix_inject_tiling_data.h"

using namespace AscendC;

namespace {

constexpr int32_t BLK_F32 = 8;  // fp32 elements per 32B block
// UB-layout constants shared with the host tiling (see
// fused_hyperconn_mix_inject_tiling_data.h) so the host budget and the
// InitScratch offsets below cannot drift apart.
using fused_hyperconn_mix_inject_tiling_detail::HMI_BYTES_BF16;
using fused_hyperconn_mix_inject_tiling_detail::HMI_BYTES_F32;
using fused_hyperconn_mix_inject_tiling_detail::HMI_INJ_PAD;
using fused_hyperconn_mix_inject_tiling_detail::HMI_ONES_LANES;
using fused_hyperconn_mix_inject_tiling_detail::HMI_VEC_LANES;

__aicore__ inline void SyncMte2ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_V));
  SetFlag<HardEvent::MTE2_V>(id);
  WaitFlag<HardEvent::MTE2_V>(id);
}
__aicore__ inline void SyncVToS(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_S));
  SetFlag<HardEvent::V_S>(id);
  WaitFlag<HardEvent::V_S>(id);
}
__aicore__ inline void SyncSToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::S_V));
  SetFlag<HardEvent::S_V>(id);
  WaitFlag<HardEvent::S_V>(id);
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
// Cross-queue orderings gating MTE2 loads on (a) the V pipe being done with
// the buffers they overwrite and (b) pending MTE3 stores having drained.
// Without them the MTE2 loads free-run ahead of the V pipeline: the block_out
// load into the reused mixOutB staging landed before V's mixed-downcast wrote
// it (overwritten) and before the mixed store read it, so the inject path read
// the stale mixed values instead of block_out (device-verified).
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
  LocalTensor<float> onesV;             // [HMI_ONES_LANES]
  LocalTensor<bfloat16_t> injBpad;      // [rowsPerCore*ns + pad] inject_logits row staging (head used)
  LocalTensor<float> injF;              // [ns + pad] per-row fp32 inject temp
  LocalTensor<bfloat16_t> injPackedBf;  // [ns + pad] rounded inj scalars (torch contract)
  LocalTensor<float> injFillF;          // [ns*HMI_VEC_LANES] fp32 broadcast window per stream
                                        // (all lanes = fp32(bf16(inj_s)))
  LocalTensor<bfloat16_t> normedB;      // [cols] (reused as newB out staging)
  LocalTensor<bfloat16_t> mixB;         // [cols] (reused as hyperB staging)
  LocalTensor<float> mixF;              // [cols] (stream-s slot reused as normedF / prodF / hyperF)
  LocalTensor<float> sigF;              // [hs] fp32 temp (sigmoid / product / sum)
  LocalTensor<bfloat16_t> sigB;         // [hs]
  LocalTensor<bfloat16_t> prodBf;       // [hs]
  LocalTensor<float> accF;              // [hs] fp32 mean accumulator (reused as prod readback)
  LocalTensor<bfloat16_t> mixOutB;      // [hs] (reused as blockB staging)
  LocalTensor<float> blockF;            // [hs] fp32 block_out row (inject path)
};

__aicore__ inline void InitScratch(TPipe *pipe, UbScratch &ub, int64_t cols, int64_t hs, int64_t ns,
                                   int64_t rowsPerCore) {
  auto align = [](int64_t x) { return (x + 31) / 32 * 32; };
  int64_t o = 0;
  const int64_t oOnes = o;
  o = align(o + HMI_ONES_LANES * HMI_BYTES_F32);
  const int64_t oInjPad = o;
  o = align(o + (rowsPerCore * ns + HMI_ONES_LANES) * HMI_BYTES_BF16);
  const int64_t oInjF = o;
  o = align(o + (ns + HMI_INJ_PAD) * HMI_BYTES_F32);
  const int64_t oInjPackedBf = o;
  o = align(o + (ns + HMI_INJ_PAD) * HMI_BYTES_BF16);
  const int64_t oInjFillF = o;
  o = align(o + ns * HMI_VEC_LANES * HMI_BYTES_F32);
  const int64_t oNormedB = o;
  o = align(o + cols * HMI_BYTES_BF16);
  const int64_t oMixB = o;
  o = align(o + cols * HMI_BYTES_BF16);
  const int64_t oMixF = o;
  o = align(o + cols * HMI_BYTES_F32);
  const int64_t oSigF = o;
  o = align(o + hs * HMI_BYTES_F32);
  const int64_t oSigB = o;
  o = align(o + hs * HMI_BYTES_BF16);
  const int64_t oProdBf = o;
  o = align(o + hs * HMI_BYTES_BF16);
  const int64_t oAccF = o;
  o = align(o + hs * HMI_BYTES_F32);
  const int64_t oMixOutB = o;
  o = align(o + hs * HMI_BYTES_BF16);
  const int64_t oBlockF = o;
  o = align(o + hs * HMI_BYTES_F32);
  pipe->InitBuffer(ub.buf, static_cast<uint32_t>(o));

  ub.onesV = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(HMI_ONES_LANES), static_cast<uint32_t>(oOnes));
  ub.injBpad = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(rowsPerCore * ns + HMI_ONES_LANES),
                                                static_cast<uint32_t>(oInjPad));
  ub.injF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(ns + HMI_INJ_PAD), static_cast<uint32_t>(oInjF));
  ub.injPackedBf =
    ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(ns + HMI_INJ_PAD), static_cast<uint32_t>(oInjPackedBf));
  ub.injFillF =
    ub.buf.GetWithOffset<float>(static_cast<uint32_t>(ns * HMI_VEC_LANES), static_cast<uint32_t>(oInjFillF));
  ub.normedB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cols), static_cast<uint32_t>(oNormedB));
  ub.mixB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cols), static_cast<uint32_t>(oMixB));
  ub.mixF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cols), static_cast<uint32_t>(oMixF));
  ub.sigF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(hs), static_cast<uint32_t>(oSigF));
  ub.sigB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(hs), static_cast<uint32_t>(oSigB));
  ub.prodBf = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(hs), static_cast<uint32_t>(oProdBf));
  ub.accF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(hs), static_cast<uint32_t>(oAccF));
  ub.mixOutB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(hs), static_cast<uint32_t>(oMixOutB));
  ub.blockF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(hs), static_cast<uint32_t>(oBlockF));
}

}  // namespace

extern "C" __global__ __aicore__ void fused_hyperconn_mix_inject(GM_ADDR normed, GM_ADDR mix_gate,
                                                                 GM_ADDR inject_logits, GM_ADDR block_out,
                                                                 GM_ADDR hyper_input, GM_ADDR mixed, GM_ADDR new_hidden,
                                                                 GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(fused_hyperconn_mix_inject_tiling_detail::FusedHyperconnMixInjectTilingData);
  GET_TILING_DATA(tiling, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if ASCEND_IS_AIV {
    (void)workspaceGM;
    const int64_t rows = tiling.rows;
    const int64_t cols = tiling.cols;
    const int64_t hs = tiling.hiddenSize;
    const int64_t ns = tiling.numStreams;
    const int64_t rowsPerCore = tiling.rowsPerCore;
    const int64_t cores = tiling.usedCoreNum;
    const int64_t withInject = tiling.withInject;
    const int64_t withMix = tiling.withMix;
    const float avgFactor = tiling.avgFactor;
    const int32_t nsI = static_cast<int32_t>(ns);

    const int64_t nBlocks = (rows + rowsPerCore - 1) / rowsPerCore;
    const int64_t bid = static_cast<int64_t>(GetBlockIdx());

    GlobalTensor<bfloat16_t> normedGm, mixGm, logitsGm, blockGm, hyperGm, mixedGm, newGm;
    normedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(normed), rows * cols);
    mixGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mix_gate), rows * cols);
    logitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inject_logits), rows * ns);
    blockGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(block_out), rows * hs);
    hyperGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(hyper_input), rows * cols);
    mixedGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(mixed), rows * hs);
    newGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(new_hidden), rows * cols);

    TPipe pipe;
    UbScratch ub;
    InitScratch(&pipe, ub, cols, hs, ns, rowsPerCore);

    Duplicate(ub.onesV, 1.0F, static_cast<uint32_t>(HMI_ONES_LANES));
    PipeBarrier<PIPE_V>();

    // Broadcast windows: fp32 sigmoid reciprocal (ones — every window block is
    // 1.0, so the lanewise Div is a true scalar broadcast) and the fp32 inj
    // windows (64 lanes pre-filled with Duplicate from the rounded scalar).
    // src1 stays on one window while the other operand walks the row.
    BinaryRepeatParams bpDivBcast;
    bpDivBcast.dstBlkStride = 1;
    bpDivBcast.src0BlkStride = 1;
    bpDivBcast.src1BlkStride = 1;
    bpDivBcast.dstRepStride = static_cast<uint8_t>(HMI_VEC_LANES / BLK_F32);
    bpDivBcast.src0RepStride = 0;  // ones broadcast
    bpDivBcast.src1RepStride = static_cast<uint8_t>(HMI_VEC_LANES / BLK_F32);
    BinaryRepeatParams bpMulBcastF32;
    bpMulBcastF32.dstBlkStride = 1;
    bpMulBcastF32.src0BlkStride = 1;
    bpMulBcastF32.src1BlkStride = 1;
    bpMulBcastF32.dstRepStride = static_cast<uint8_t>(HMI_VEC_LANES / BLK_F32);
    bpMulBcastF32.src0RepStride = static_cast<uint8_t>(HMI_VEC_LANES / BLK_F32);
    bpMulBcastF32.src1RepStride = 0;  // inj scalar broadcast
    BinaryRepeatParams bpSingle;
    bpSingle.dstBlkStride = 1;
    bpSingle.src0BlkStride = 1;
    bpSingle.src1BlkStride = 1;
    bpSingle.dstRepStride = static_cast<uint8_t>(HMI_VEC_LANES / BLK_F32);
    bpSingle.src0RepStride = static_cast<uint8_t>(HMI_VEC_LANES / BLK_F32);
    bpSingle.src1RepStride = static_cast<uint8_t>(HMI_VEC_LANES / BLK_F32);

    for (int64_t blk = bid; blk < nBlocks; blk += cores) {
      const int64_t r0 = blk * rowsPerCore;
      const int64_t nR = (rows - r0) < rowsPerCore ? (rows - r0) : rowsPerCore;
      for (int64_t i = 0; i < nR; i++) {
        const int64_t row = r0 + i;
        if (withMix == 1) {
          DataCopy(ub.normedB, normedGm[row * cols], static_cast<uint32_t>(cols));
          DataCopy(ub.mixB, mixGm[row * cols], static_cast<uint32_t>(cols));
          SyncMte2ToV(&pipe);

          // ---- mixed = mean_s( bf16(sigmoid(mix_gate_s)) (*) normed_s ) ----
          // c220 vector units have no bf16 arithmetic: run fp32 on the exact
          // upcasts and re-round to bf16 at every point the torch chain
          // materializes a bf16 tensor (sigmoid out, per-stream product).
          Cast(ub.mixF, ub.mixB, RoundMode::CAST_NONE, static_cast<uint32_t>(cols));
          PipeBarrier<PIPE_V>();
          Duplicate(ub.accF, 0.0F, static_cast<uint32_t>(hs));
          PipeBarrier<PIPE_V>();
          for (int64_t s = 0; s < ns; s++) {
            const int64_t base = s * hs;
            Muls(ub.sigF, ub.mixF[base], -1.0F, static_cast<uint32_t>(hs));
            PipeBarrier<PIPE_V>();
            Exp(ub.sigF, ub.sigF, static_cast<uint32_t>(hs));
            PipeBarrier<PIPE_V>();
            Adds(ub.sigF, ub.sigF, 1.0F, static_cast<uint32_t>(hs));
            PipeBarrier<PIPE_V>();
            Div(ub.sigF, ub.onesV, ub.sigF, HMI_VEC_LANES, static_cast<uint8_t>(hs / HMI_VEC_LANES), bpDivBcast);
            PipeBarrier<PIPE_V>();
            Cast(ub.sigB, ub.sigF, RoundMode::CAST_RINT,
                 static_cast<uint32_t>(
                   hs));  // torch sigmoid out: bf16 (CAST_RINT: fp32->bf16 CAST_NONE is a no-op on dav_c220)
            PipeBarrier<PIPE_V>();
            Cast(ub.sigF, ub.sigB, RoundMode::CAST_NONE, static_cast<uint32_t>(hs));  // exact upcast
            PipeBarrier<PIPE_V>();
            Cast(ub.mixF[base], ub.normedB[base], RoundMode::CAST_NONE,
                 static_cast<uint32_t>(hs));  // normedF (slot dead)
            PipeBarrier<PIPE_V>();
            Mul(ub.sigF, ub.sigF, ub.mixF[base], static_cast<uint32_t>(hs));  // fp32 product
            PipeBarrier<PIPE_V>();
            Cast(ub.prodBf, ub.sigF, RoundMode::CAST_RINT, static_cast<uint32_t>(hs));  // torch product: bf16
            PipeBarrier<PIPE_V>();
            Cast(ub.mixF[base], ub.prodBf, RoundMode::CAST_NONE, static_cast<uint32_t>(hs));  // exact upcast
            PipeBarrier<PIPE_V>();
            Add(ub.accF, ub.accF, ub.mixF[base], static_cast<uint32_t>(hs));
            PipeBarrier<PIPE_V>();
          }
          Muls(ub.accF, ub.accF, avgFactor, static_cast<uint32_t>(hs));
          PipeBarrier<PIPE_V>();
          Cast(ub.mixOutB, ub.accF, RoundMode::CAST_RINT, static_cast<uint32_t>(hs));
          SyncVToMte3(&pipe);
          DataCopy(mixedGm[row * hs], ub.mixOutB, static_cast<uint32_t>(hs));
        }

        // ---- new_hidden = hyper_input + inj_s (*) block_out_s ----
        if (withInject == 1) {
          SyncMte3ToV(&pipe);  // mixed staging (== blockB) free again
          // Gate the two reloads on: V done writing mixOutB (mixed downcast)
          // and reading mixB (mix_gate cast); the mixed store drained. Without
          // these the block load lands while V is still behind and the mixed
          // downcast overwrites it (stale-mixed new_hidden bug).
          SyncVToMte2(&pipe);
          SyncMte3ToMte2(&pipe);
          DataCopy(ub.mixB, hyperGm[row * cols], static_cast<uint32_t>(cols));  // hyperB (mixB dead)
          DataCopy(ub.mixOutB, blockGm[row * hs], static_cast<uint32_t>(hs));   // blockB (mixed staged out)
          // Stage this row's [ns] logits at the 32B-aligned head of injBpad.
          // A block staging of [nR, ns] put row i at source byte 2*i*ns, which
          // the VEC Cast rejects as misaligned whenever nR > 1 and ns is not a
          // multiple of 16; one tiny per-row copy keeps every Cast aligned.
          DataCopyExtParams injExt{1, static_cast<uint32_t>(ns * 2), 0, 0, 0};
          DataCopyPadExtParams<bfloat16_t> injPad;
          DataCopyPad(ub.injBpad, logitsGm[row * ns], injExt, injPad);
          SyncMte2ToV(&pipe);

          // Model chain (model.py:238-239 / harness eager_new_hidden):
          //   y    = bf16(logits / 4)          -- bf16 tensor materialized by torch
          //   sig  = bf16(sigmoid(fp32(y)))    -- aclnnSigmoid: 1/(1+exp(-y))
          //   inj  = 2 * sig                   -- exact (exponent shift)
          // so the exp must run on the NEGATED y and y itself must be re-rounded
          // to bf16 first. bf16 RNE is sign-symmetric, so rounding -logits/4
          // directly yields -bf16(logits/4) — exactly the exp input.
          Cast(ub.injF, ub.injBpad, RoundMode::CAST_NONE, nsI);
          PipeBarrier<PIPE_V>();
          Muls(ub.injF, ub.injF, -0.25F, nsI);
          PipeBarrier<PIPE_V>();
          Cast(ub.injPackedBf, ub.injF, RoundMode::CAST_RINT,
               nsI);  // bf16 y (negated; buffer free until the final inj rounding below)
          PipeBarrier<PIPE_V>();
          Cast(ub.injF, ub.injPackedBf, RoundMode::CAST_NONE, nsI);
          PipeBarrier<PIPE_V>();
          Exp(ub.injF, ub.injF, nsI);  // exp(-y)
          PipeBarrier<PIPE_V>();
          Adds(ub.injF, ub.injF, 1.0F, nsI);
          PipeBarrier<PIPE_V>();
          Div(ub.injF, ub.onesV, ub.injF, nsI, 1, bpSingle);  // sigmoid(y)
          PipeBarrier<PIPE_V>();
          Muls(ub.injF, ub.injF, 2.0F, nsI);
          PipeBarrier<PIPE_V>();
          Cast(ub.injPackedBf, ub.injF, RoundMode::CAST_RINT, nsI);
          PipeBarrier<PIPE_V>();
          // Exact upcast of the rounded scalars; the S-domain GetValue must
          // run on fp32 (the backend rejects scalar bf16 handling).
          Cast(ub.injF, ub.injPackedBf, RoundMode::CAST_NONE, nsI);
          PipeBarrier<PIPE_V>();

          // Fan each rounded scalar out to its 64-lane fp32 broadcast window
          // with the vendor add_rms_norm V<->S idiom (GetValue + Duplicate);
          // the window holds the exact upcast of the bf16-rounded scalar.
          SyncVToS(&pipe);
          float injScalars[fused_hyperconn_mix_inject_tiling_detail::HMI_MAX_STREAMS];
          for (int32_t s = 0; s < nsI; s++) {
            injScalars[s] = ub.injF.GetValue(s);
          }
          SyncSToV(&pipe);
          for (int32_t s = 0; s < nsI; s++) {
            Duplicate(ub.injFillF[s * HMI_VEC_LANES], injScalars[s], static_cast<uint32_t>(HMI_VEC_LANES));
          }
          PipeBarrier<PIPE_V>();

          Cast(ub.blockF, ub.mixOutB, RoundMode::CAST_NONE, static_cast<uint32_t>(hs));
          PipeBarrier<PIPE_V>();
          for (int64_t s = 0; s < ns; s++) {
            const int64_t base = s * hs;
            // inj_used_s = bf16(fp32(bf16(inj_s)) * fp32(block_out)) — fp32
            // datapath, re-rounded exactly where torch materializes bf16.
            Mul(ub.sigF, ub.blockF, ub.injFillF[s * HMI_VEC_LANES], HMI_VEC_LANES,
                static_cast<uint8_t>(hs / HMI_VEC_LANES), bpMulBcastF32);
            PipeBarrier<PIPE_V>();
            Cast(ub.prodBf, ub.sigF, RoundMode::CAST_RINT, static_cast<uint32_t>(hs));
            PipeBarrier<PIPE_V>();
            Cast(ub.accF, ub.prodBf, RoundMode::CAST_NONE, static_cast<uint32_t>(hs));  // exact upcast (accF dead)
            PipeBarrier<PIPE_V>();
            Cast(ub.mixF[base], ub.mixB[base], RoundMode::CAST_NONE, static_cast<uint32_t>(hs));  // hyperF
            PipeBarrier<PIPE_V>();
            Add(ub.mixF[base], ub.mixF[base], ub.accF, static_cast<uint32_t>(hs));  // fp32 sum
            PipeBarrier<PIPE_V>();
            Cast(ub.normedB[base], ub.mixF[base], RoundMode::CAST_RINT,
                 static_cast<uint32_t>(hs));  // newB (normedB dead)
            PipeBarrier<PIPE_V>();
          }
          SyncVToMte3(&pipe);
          DataCopy(newGm[row * cols], ub.normedB, static_cast<uint32_t>(cols));
        }
        SyncMte3ToV(&pipe);
        // Gate the NEXT row's MTE2 loads (normedB / mixB) on: V done with these
        // buffers (mix_gate/hyper casts, new_hidden downcast) and this row's
        // stores drained (mixed store reads mixOutB; new_hidden store reads
        // normedB).
        SyncVToMte2(&pipe);
        SyncMte3ToMte2(&pipe);
      }
    }
  }
}
