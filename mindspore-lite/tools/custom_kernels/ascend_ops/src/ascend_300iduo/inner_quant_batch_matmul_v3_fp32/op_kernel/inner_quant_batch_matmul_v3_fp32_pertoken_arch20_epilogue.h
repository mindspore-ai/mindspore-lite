/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INNER_QUANT_BATCH_MATMUL_V3_FP32_PERTOKEN_ARCH20_EPILOGUE_H
#define INNER_QUANT_BATCH_MATMUL_V3_FP32_PERTOKEN_ARCH20_EPILOGUE_H

// Out-of-class member definitions of InnerQuantBatchMatmulV3Fp32PertokenArch20
// (epilogue + GEMM loop), split from inner_quant_batch_matmul_v3_fp32_pertoken_arch20.h
// to keep both headers under the code-check size limit. Included from inside
// that header after its namespace closes; the same namespace is reopened here
// so the file also parses standalone.
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
namespace PpMatMulNS {

template <uint32_t SwizzleDir, bool BiasFlag, CubeFormat FormatA, CubeFormat FormatB, CubeFormat FormatY,
          typename IN_DTYPE, typename DESCALE_TYPE, typename BIAS_TYPE, typename OUT_TYPE>
__aicore__ FORCE_INLINE void
InnerQuantBatchMatmulV3Fp32PertokenArch20<SwizzleDir, BiasFlag, FormatA, FormatB, FormatY, IN_DTYPE, DESCALE_TYPE,
                                          BIAS_TYPE, OUT_TYPE>::EpilogueStore(const LoopCtx &ctx, uint32_t hb,
                                                                              uint32_t passBlocks, uint32_t nPassRound,
                                                                              uint64_t gmPassOff, bool lastPass) {
  const uint64_t &b_idx = ctx.b_idx;
  const uint64_t &m_idx = ctx.m_idx;
  const uint64_t &n_idx = ctx.n_idx;
  const uint32_t &m_actual = ctx.m_actual;
  const uint32_t &m_round = ctx.m_round;
  const uint32_t &m_org_up = ctx.m_org_up;
  const uint32_t &n_org_up = ctx.n_org_up;
  uint32_t dst_offset = 0;
  // fp32 y is stored without a cast: ub_c already aliases ub_c_fp32 (see
  // Init), so the dequant result is the store source as-is.
  if constexpr (Arch20IsSame<OUT_TYPE, half>::VALUE) {
    uint32_t repeat_count = (m_round * nPassRound / CONST_64) / MAX_REPEAT_TIMES;
    uint32_t repeat_remainder = (m_round * nPassRound / CONST_64) % MAX_REPEAT_TIMES;
    SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
    for (uint32_t i = 0; i < repeat_count; ++i) {
      AscendC::Cast<half, float, false>(ub_c[i * MAX_NUMEL_INST_B32],                         // dst
                                        ub_c_fp32[i * MAX_NUMEL_INST_B32],                    // src
                                        AscendC::RoundMode::CAST_NONE,                        // roundMode
                                        (uint64_t)0,                                          // count(unuse)
                                        MAX_REPEAT_TIMES,                                     // repeatTime
                                        AscendC::UnaryRepeatParams(1, 1, CONST_4, CONST_8));  // repeatParams
    }
    AscendC::Cast<half, float, false>(ub_c[repeat_count * MAX_NUMEL_INST_B32],              // dst
                                      ub_c_fp32[repeat_count * MAX_NUMEL_INST_B32],         // src
                                      AscendC::RoundMode::CAST_NONE,                        // roundMode
                                      (uint64_t)0,                                          // count(unuse)
                                      repeat_remainder,                                     // repeatTime
                                      AscendC::UnaryRepeatParams(1, 1, CONST_4, CONST_8));  // repeatParams
  }

  if (lastPass) {
    // scale/pertoken UB regions are shared across passes:
    // released to the next work item's MTE2 reload only
    // after the last pass consumed them.
    SET_FLAG(V, MTE2, EVENT_ID1);
  }
  if (m_actual == 1) {
    // Zero the pad row right after the single real row. The mask (0xffff)
    // selects 16 elements, i.e. exactly one row of a column strip at either
    // element width, and ub_c is the store source for both y dtypes.
    SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
    OUT_TYPE zero = 0;
    for (uint32_t i = 0; i < passBlocks; i++) {
      uint64_t curr_offset_c = i * m_round * BLOCK_SIZE_16 + m_actual * BLOCK_SIZE_16;
      AscendC::Muls<OUT_TYPE, false>(ub_c[curr_offset_c],                                  // dst
                                     ub_c[curr_offset_c],                                  // src0
                                     zero,                                                 // src1
                                     (uint64_t)0,                                          // count(unuse)
                                     1,                                                    // repeatTime
                                     AscendC::UnaryRepeatParams(1, 1, CONST_2, CONST_2));  // repeatParams
    }
  }
  if (lastPass) {
    // L0C release to the next work item's Mmad: this position
    // is past every pass's fixpipe read (conservative, same
    // release point as the vendor sequence).
    SET_FLAG(V, M, EVENT_ID0);
  }
  SET_FLAG(V, MTE3, EVENT_ID0);
  WAIT_FLAG(V, MTE3, EVENT_ID0);

  if constexpr (FormatY == CubeFormat::ND) {
    // The NZ->ND DMA path is only wired for the 2-byte output (no vendor
    // op instantiates it; the op def pins FORMAT_Y_NZ).
    static_assert(Arch20IsSame<OUT_TYPE, half>::VALUE, "the FormatY==ND store path supports fp16 y only");
    dst_offset = b_idx * m_org_up * n_org_up + m_idx * m0_ * n_org_up + n_idx * n0_ + hb * BLOCK_SIZE_16;
    AscendC::DataCopy(gm_c[dst_offset], ub_c, AscendC::Nz2NdParamsFull(1, m_round, nPassRound, 0, m_round, n_, 0));
  } else {
    dst_offset = b_idx * m_org_up * n_org_up + n_idx * n0_ * m_org_up + m_idx * m0_ * BLOCK_SIZE_16;
    // The NZ store is element-width aware: the fp32 specialization of
    // ub_to_gm doubles the 32B-block counts per 16-element row (see
    // inner_quant_batch_matmul_v3_fp32_ub_to_gm.h).
    ub_to_gm<ArchKind::ASCEND_V200, OUT_TYPE, DataFormat::NZ, DataFormat::NZ>(
      gm_c[dst_offset + gmPassOff], ub_c, m_round, m_round, m_org_up, nPassRound, nPassRound, n_org_up);
  }

  SET_FLAG(MTE3, V, EVENT_ID0);
}

template <uint32_t SwizzleDir, bool BiasFlag, CubeFormat FormatA, CubeFormat FormatB, CubeFormat FormatY,
          typename IN_DTYPE, typename DESCALE_TYPE, typename BIAS_TYPE, typename OUT_TYPE>
__aicore__ FORCE_INLINE void
InnerQuantBatchMatmulV3Fp32PertokenArch20<SwizzleDir, BiasFlag, FormatA, FormatB, FormatY, IN_DTYPE, DESCALE_TYPE,
                                          BIAS_TYPE, OUT_TYPE>::EpilogueScale(const LoopCtx &ctx, uint32_t passBlocks,
                                                                              uint32_t scaleBase) {
  const uint32_t &m_round = ctx.m_round;
  uint32_t count = passBlocks;
  uint32_t m_repeat_count = m_round / MAX_REPEAT_TIMES;
  uint32_t m_repeat_remainder = m_round % MAX_REPEAT_TIMES;
  SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
  for (uint32_t i = 0; i < count; ++i) {
    if (m_repeat_count > 0) {  // m_round == 256 is split in two halves (UB caps at 128K elements)
      AscendC::Mul<float, false>(ub_c_fp32[i * m_round * BLOCK_SIZE_16],   // dst
                                 ub_c_fp32[i * m_round * BLOCK_SIZE_16],   // src0
                                 ub_scale[scaleBase + i * BLOCK_SIZE_16],  // src1
                                 (uint64_t)0,                              // count(unuse)
                                 MAX_REPEAT_TIMES,                         // repeatTime
                                 AscendC::BinaryRepeatParams(1,            // dstBlockStride
                                                             1,            // src0BlockStride
                                                             1,            // src1BlockStride
                                                             CONST_2,      // dstRepeatStride
                                                             CONST_2,      // src0RepeatStride
                                                             0));          // src1RepeatStride
    }

    // when m_repeat_count is 0 this single Mul covers all m_round repeats
    AscendC::Mul<float, false>(
      ub_c_fp32[i * m_round * BLOCK_SIZE_16 + m_repeat_count * MAX_REPEAT_TIMES * BLOCK_SIZE_16],  // dst
      ub_c_fp32[i * m_round * BLOCK_SIZE_16 + m_repeat_count * MAX_REPEAT_TIMES * BLOCK_SIZE_16],  // src0
      ub_scale[scaleBase + i * BLOCK_SIZE_16],                                                     // src1
      (uint64_t)0,                                                                                 // count(unuse)
      m_repeat_remainder,                                                                          // repeatTime
      AscendC::BinaryRepeatParams(1,                                                               // dstBlockStride
                                  1,                                                               // src0BlockStride
                                  1,                                                               // src1BlockStride
                                  CONST_2,                                                         // dstRepeatStride
                                  CONST_2,                                                         // src0RepeatStride
                                  0));                                                             // src1RepeatStride
  }
  AscendC::PipeBarrier<PIPE_V>();

  // dequant x2 scale perToken
  SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
  for (uint32_t i = 0; i < count; ++i) {
    AscendC::Mul<float, false>(ub_c_fp32[i * m_round * BLOCK_SIZE_16],  // dst
                               ub_c_fp32[i * m_round * BLOCK_SIZE_16],  // src0
                               ub_pertoken_scale_calc,                  // src1
                               (uint64_t)0,                             // count(unuse)
                               m_round / CONST_4,                       // repeatTime
                               AscendC::BinaryRepeatParams(1,           // dstBlockStride
                                                           1,           // src0BlockStride
                                                           1,           // src1BlockStride
                                                           CONST_8,     // dstRepeatStride
                                                           CONST_8,     // src0RepeatStride
                                                           CONST_8));   // src1RepeatStride
  }

  AscendC::PipeBarrier<PIPE_V>();

  // add fp32 bias after dequant, reuse ub_bias; same per-N broadcast as x2Scale Mul
  if constexpr (BiasFlag && IS_FP32_BIAS) {
    SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
    for (uint32_t i = 0; i < count; ++i) {
      if (m_repeat_count > 0) {
        AscendC::Add<float, false>(ub_c_fp32[i * m_round * BLOCK_SIZE_16],  // dst
                                   ub_c_fp32[i * m_round * BLOCK_SIZE_16],  // src0
                                   ub_bias[scaleBase + i * BLOCK_SIZE_16],  // src1
                                   (uint64_t)0,                             // count(unuse)
                                   MAX_REPEAT_TIMES,                        // repeatTime
                                   AscendC::BinaryRepeatParams(1,           // dstBlockStride
                                                               1,           // src0BlockStride
                                                               1,           // src1BlockStride
                                                               CONST_2,     // dstRepeatStride
                                                               CONST_2,     // src0RepeatStride
                                                               0));         // src1RepeatStride
      }
      AscendC::Add<float, false>(
        ub_c_fp32[i * m_round * BLOCK_SIZE_16 + m_repeat_count * MAX_REPEAT_TIMES * BLOCK_SIZE_16],
        ub_c_fp32[i * m_round * BLOCK_SIZE_16 + m_repeat_count * MAX_REPEAT_TIMES * BLOCK_SIZE_16],
        ub_bias[scaleBase + i * BLOCK_SIZE_16],
        (uint64_t)0,                          // count(unuse)
        m_repeat_remainder,                   // repeatTime
        AscendC::BinaryRepeatParams(1,        // dstBlockStride
                                    1,        // src0BlockStride
                                    1,        // src1BlockStride
                                    CONST_2,  // dstRepeatStride
                                    CONST_2,  // src0RepeatStride
                                    0));      // src1RepeatStride
    }
    AscendC::PipeBarrier<PIPE_V>();
  }

  // cast fp32->fp16
}

template <uint32_t SwizzleDir, bool BiasFlag, CubeFormat FormatA, CubeFormat FormatB, CubeFormat FormatY,
          typename IN_DTYPE, typename DESCALE_TYPE, typename BIAS_TYPE, typename OUT_TYPE>
__aicore__ FORCE_INLINE void
InnerQuantBatchMatmulV3Fp32PertokenArch20<SwizzleDir, BiasFlag, FormatA, FormatB, FormatY, IN_DTYPE, DESCALE_TYPE,
                                          BIAS_TYPE, OUT_TYPE>::EpiloguePass(const LoopCtx &ctx, uint32_t hb,
                                                                             uint32_t passBlocks, uint32_t nPassRound,
                                                                             uint32_t l0cPassOff, uint64_t gmPassOff,
                                                                             uint32_t scaleBase, bool lastPass) {
  const uint64_t &b_idx = ctx.b_idx;
  const uint64_t &m_idx = ctx.m_idx;
  const uint64_t &n_idx = ctx.n_idx;
  const uint32_t &m_actual = ctx.m_actual;
  const uint32_t &m_round = ctx.m_round;
  const uint32_t &m_org_up = ctx.m_org_up;
  const uint32_t &n_org_up = ctx.n_org_up;

  WAIT_FLAG(MTE3, V, EVENT_ID0);
  // copy mmOut l0C->UB (this pass's column strips)
  l0c_to_ub<ArchKind::ASCEND_V200, int32_t, int32_t>(ub_c_i32, l0c.ReinterpretCast<int32_t>()[l0cPassOff],
                                                     (uint16_t)passBlocks,                 // nBurst
                                                     (uint16_t)(m_round / BLOCK_SIZE_16),  // lenBurst
                                                     (uint16_t)0,                          // srcStride
                                                     (uint16_t)0);                         // dstStride
  AscendC::PipeBarrier<PIPE_V>();

  // cast int32->fp32
  SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
  uint32_t repeat_count = (m_round * nPassRound / CONST_64) / MAX_REPEAT_TIMES;
  uint32_t repeat_remainder = (m_round * nPassRound / CONST_64) % MAX_REPEAT_TIMES;
  for (uint32_t i = 0; i < repeat_count; ++i) {
    AscendC::Cast<float, int32_t, false>(ub_c_fp32[i * MAX_NUMEL_INST_B32],                    // dst
                                         ub_c_i32[i * MAX_NUMEL_INST_B32],                     // src
                                         AscendC::RoundMode::CAST_NONE,                        // roundMode
                                         (uint64_t)0,                                          // count(unuse)
                                         MAX_REPEAT_TIMES,                                     // repeatTime
                                         AscendC::UnaryRepeatParams(1, 1, CONST_8, CONST_8));  // repeatParams
  }
  AscendC::Cast<float, int32_t, false>(ub_c_fp32[repeat_count * MAX_NUMEL_INST_B32],         // dst
                                       ub_c_i32[repeat_count * MAX_NUMEL_INST_B32],          // src
                                       AscendC::RoundMode::CAST_NONE,                        // roundMode
                                       (uint64_t)0,                                          // count(unuse)
                                       repeat_remainder,                                     // repeatTime
                                       AscendC::UnaryRepeatParams(1, 1, CONST_8, CONST_8));  // repeatParams

  AscendC::PipeBarrier<PIPE_V>();

  // dequant x1 scale perChannel (ub_scale indexed by GLOBAL
  // n-block: this pass covers [scaleBase, scaleBase+nPassRound))
  EpilogueScale(ctx, passBlocks, scaleBase);
  EpilogueStore(ctx, hb, passBlocks, nPassRound, gmPassOff, lastPass);
}

template <uint32_t SwizzleDir, bool BiasFlag, CubeFormat FormatA, CubeFormat FormatB, CubeFormat FormatY,
          typename IN_DTYPE, typename DESCALE_TYPE, typename BIAS_TYPE, typename OUT_TYPE>
__aicore__ FORCE_INLINE void
InnerQuantBatchMatmulV3Fp32PertokenArch20<SwizzleDir, BiasFlag, FormatA, FormatB, FormatY, IN_DTYPE, DESCALE_TYPE,
                                          BIAS_TYPE, OUT_TYPE>::RunEpiloguePasses(const LoopCtx &ctx) {
  const uint32_t &m_round = ctx.m_round;
  const uint32_t &n_round = ctx.n_round;
  const uint32_t &m_org_up = ctx.m_org_up;
  uint32_t totalBlocks = n_round / BLOCK_SIZE_16;
  uint32_t blocksPerPass = (UB_BIAS_OFFSET - UB_C_TEMP_OFFSET) / (m_round * CONST_4 * BLOCK_SIZE_16);
  if (blocksPerPass == 0) {  // paranoia: m_round is host-capped at 256 -> >= 8
    blocksPerPass = 1;
  }
  for (uint32_t hb = 0; hb < totalBlocks; hb += blocksPerPass) {
    const uint32_t passBlocks = hb + blocksPerPass < totalBlocks ? blocksPerPass : totalBlocks - hb;
    const uint32_t nPassRound = passBlocks * BLOCK_SIZE_16;
    const uint32_t l0cPassOff = hb * m_round * BLOCK_SIZE_16;                         // int32 elems, column-strip major
    const uint64_t gmPassOff = static_cast<uint64_t>(hb) * BLOCK_SIZE_16 * m_org_up;  // fp16 elems
    const uint32_t scaleBase = hb * BLOCK_SIZE_16;                                    // this pass's global n offset
    const bool lastPass = hb + blocksPerPass >= totalBlocks;
    EpiloguePass(ctx, hb, passBlocks, nPassRound, l0cPassOff, gmPassOff, scaleBase, lastPass);
  }
}

template <uint32_t SwizzleDir, bool BiasFlag, CubeFormat FormatA, CubeFormat FormatB, CubeFormat FormatY,
          typename IN_DTYPE, typename DESCALE_TYPE, typename BIAS_TYPE, typename OUT_TYPE>
__aicore__ FORCE_INLINE void
InnerQuantBatchMatmulV3Fp32PertokenArch20<SwizzleDir, BiasFlag, FormatA, FormatB, FormatY, IN_DTYPE, DESCALE_TYPE,
                                          BIAS_TYPE, OUT_TYPE>::PrepareDequant(const LoopCtx &ctx) {
  const uint64_t &b_idx = ctx.b_idx;
  const uint64_t &n_idx = ctx.n_idx;
  const uint32_t &m_round = ctx.m_round;
  const uint32_t &n_round = ctx.n_round;
  const uint64_t &offset_pertoken_scalar = ctx.offset_pertoken_scalar;
  const uint32_t &m_org_up = ctx.m_org_up;
  AscendC::PipeBarrier<PIPE_MTE2>();
  WAIT_FLAG(V, MTE2, EVENT_ID1);
  // copy x1Scale
  gm_to_ub<ArchKind::ASCEND_V200, DESCALE_TYPE>(ub_scale, gm_scale[n_idx * n0_],
                                                0,                              // sid
                                                1,                              // nBurst
                                                n_round / UB_SCALE_BLOCK_SIZE,  // lenBurst
                                                0,                              // srcStride
                                                0);                             // dstStride
  // copy x2Scale
  gm_to_ub<ArchKind::ASCEND_V220, float>(ub_pertoken_scale, gm_pertoken_scale[offset_pertoken_scalar],
                                         0,                              // sid
                                         1,                              // nBurst
                                         m_round / UB_SCALE_BLOCK_SIZE,  // lenBurst
                                         0,                              // srcStride
                                         0);                             // dstStride
  if constexpr (BiasFlag && IS_FP32_BIAS) {
    uint64_t bias_offset = BiasWithBatch ? b_idx * n_ + n_idx * n0_ : n_idx * n0_;
    gm_to_ub<ArchKind::ASCEND_V200, BIAS_TYPE>(ub_bias, gm_bias[bias_offset],
                                               0,                  // sid
                                               1,                  // nBurst
                                               n_round / CONST_8,  // lenBurst
                                               0,                  // srcStride
                                               0);                 // dstStride
  }
  SET_FLAG(MTE2, V, EVENT_ID0);
  WAIT_FLAG(MTE2, V, EVENT_ID0);

  // broc x2Scale
  Brcb(ub_pertoken_scale_calc, ub_pertoken_scale, CeilDiv<CONST_8>(m_round), {CONST_2, CONST_16});
  AscendC::DataCopy(ub_pertoken_scale_calc[CONST_8], ub_pertoken_scale_calc, AscendC::DataCopyParams(m_round, 1, 1, 1));

  SET_FLAG(M, V, EVENT_ID0);
  WAIT_FLAG(M, V, EVENT_ID0);
  SET_FLAG(MTE2, V, EVENT_ID1);
  WAIT_FLAG(MTE2, V, EVENT_ID1);

  // WIDE-TILE COLUMN-PASS EPILOGUE (vendor fork
  // of this kernel): the int32/fp32 work region
  // [UB_C_TEMP_OFFSET, UB_BIAS_OFFSET) = 128KB and the fp16 out
  // region [UB_C_OFFSET, UB_C_TEMP_OFFSET) = 64KB both cap one
  // epilogue pass at m_round*n_round <= 32768 elements.
  // Search-derived tilings (host kUbLimitPertoken parity,
  // m0*n0*4 <= 128KB) always fit a single pass and emit the vendor
  // op sequence verbatim; wide tiles (m0*n0*4 <= l0cSize, host
  // env/override channel only -- the (256,256) AI=128 lever) drain
  // in column-block passes sized to the budget. L0C is
  // column-block-major ([n/16][m_round*16] int32 strips; addressing
  // proven by the bias broadcast path and by S2/S4 (128,256)
  // bit-identity), so pass p reads strips [hb, hb+passBlocks) at
  // l0c[hb*m_round*16] and stores GM column strips at
  // +hb*16*m_org_up (NZ GM layout [n/16][m_org_up*16]). All math
  // is element-wise on identical int32 accumulations -> bit-identity
  // holds by construction.
}

template <uint32_t SwizzleDir, bool BiasFlag, CubeFormat FormatA, CubeFormat FormatB, CubeFormat FormatY,
          typename IN_DTYPE, typename DESCALE_TYPE, typename BIAS_TYPE, typename OUT_TYPE>
__aicore__ FORCE_INLINE void
InnerQuantBatchMatmulV3Fp32PertokenArch20<SwizzleDir, BiasFlag, FormatA, FormatB, FormatY, IN_DTYPE, DESCALE_TYPE,
                                          BIAS_TYPE, OUT_TYPE>::RunGemm(const LoopCtx &ctx, uint32_t &l1_ping_pong) {
  const uint32_t &last_kloop = ctx.last_kloop;
  const uint32_t &m_actual = ctx.m_actual;
  const uint32_t &n_actual = ctx.n_actual;
  const uint32_t &m_round = ctx.m_round;
  const uint32_t &n_round = ctx.n_round;
  const uint32_t &k_part_len = ctx.k_part_len;
  const uint64_t &b_idx = ctx.b_idx;
  const uint64_t &m_idx = ctx.m_idx;
  const uint64_t &n_idx = ctx.n_idx;
  const uint32_t &k_org_up = ctx.k_org_up;
  const uint32_t &m_org_up = ctx.m_org_up;
  const uint32_t &n_org_up = ctx.n_org_up;
  for (uint32_t k_idx = 0; k_idx < k_loop_; ++k_idx) {
    uint32_t k_actual = (k_idx == k_loop_ - 1) ? k_ - k_idx * k0_ : k0_;
    uint32_t k_round = RoundUp<BLOCK_SIZE_32>(k_actual);

    AscendC::LocalTensor<IN_DTYPE> l1_a = l1_ping_pong ? l1_a_ping : l1_a_pong;
    AscendC::LocalTensor<IN_DTYPE> l1_b = l1_ping_pong ? l1_b_ping : l1_b_pong;

    event_t l1_a_event = l1_ping_pong ? EVENT_ID0 : EVENT_ID1;
    event_t l1_b_event = l1_ping_pong ? EVENT_ID2 : EVENT_ID3;

    PrefetchNextTiles(ctx, k_idx, l1_ping_pong);

    MmadKPart(ctx, k_idx, l1_ping_pong);
    l1_ping_pong = 1 - l1_ping_pong;
  }
}
}  // namespace PpMatMulNS

#endif
#endif  // INNER_QUANT_BATCH_MATMUL_V3_FP32_PERTOKEN_ARCH20_EPILOGUE_H
