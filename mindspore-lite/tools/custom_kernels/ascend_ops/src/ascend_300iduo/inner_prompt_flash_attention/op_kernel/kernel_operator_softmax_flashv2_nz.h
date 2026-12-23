/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_operator_softmax_flashv2_nz.h
 * \brief Local (bit-exact) implementation of the CANN SoftmaxFlashV2 path used by innerPFA for
 *        the half-src / float-max-sum NZ softmax (the HighPerformanceNZ template running the
 *        high-precision softmax branch).
 *
 * The upstream CANN library implements this dtype/format combination through the "generic NZ"
 * fallback (softmax_flashv2_nz_impl.h).  The kernel invokes it once per SInner tile through
 * SoftmaxFlashV2(...isDataFormatNZ=true).  This header re-implements exactly that algorithm
 * locally so that the pure-bit-exact reductions below can be applied:
 *
 *   - element-wise phases (half->float Cast, Exp, float->half Cast) are issued over the whole
 *     contiguous tile instead of one K-block at a time (fewer instructions / barriers);
 *   - the max/sum reduction chains are seeded from the first two K-blocks instead of copying
 *     block 0 with a Muls-by-1.0 (exact in fp32: saves one vector pass per reduction);
 *   - the M chunk is grown from the (very conservative) CANN tiling to the largest 16-row
 *     multiple that fits the work buffer.  Rows are independent and the K-reduction order is
 *     unchanged, so the result is identical; each vector instruction then covers more rows.
 *
 * Both changes are value-preserving: every element receives the exact same instruction with
 * the exact same operands as in the upstream code (the max is order-independent; the sum keeps
 * its (((b0+b1)+b2)+...+b7) association).  The upstream reduction order is preserved.
 *
 * The helper routines reused unchanged from AscendC are the NZ block reduce / broadcast /
 * special-mask helpers (ReduceMaxBlockNZImpl, ReduceSumBlockNZImpl, BroadCastNZImpl,
 * ContinuousColumnBrcbImpl, BinaryComputeWithSpecialMask, UnaryComputeWithSpecialMask).
 */
#ifndef KERNEL_OPERATOR_SOFTMAX_FLASHV2_NZ_H
#define KERNEL_OPERATOR_SOFTMAX_FLASHV2_NZ_H

#include "kernel_tensor.h"  // NOLINT(build/include_subdir)
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"   // NOLINT(build/include_subdir)
#include "kernel_cube_intf.h"  // NOLINT(build/include_subdir)
#include "adv_api/activation/softmax.h"
#include "adv_api/activation/softmaxflashv2.h"
#endif
#include "kernel_operator.h"  // NOLINT(build/include_subdir)
#include "kernel_tiling/kernel_tiling.h"

#pragma begin_pipe(V)
namespace pfa310 {
using namespace AscendC;  // NOLINT(build/namespaces)
// Minimum K-block count for seeding the accumulator directly from block0 and block1.
constexpr uint32_t kDirectSeedMinBlocks = 3;

// CANN 8.3 spells the softmax broadcast helper "ContinusColumnBrcbImpl"; 9.x renamed it
// to "ContinuousColumnBrcbImpl".
__aicore__ inline void ContinuousColumnBrcbImplPFA(const LocalTensor<float> &dstLocal,
                                                   const LocalTensor<float> &srcLocal, uint32_t repeat,
                                                   uint32_t brcbCount) {
#if ASC_DEVKIT_MAJOR >= 9
  ContinuousColumnBrcbImpl(dstLocal, srcLocal, repeat, brcbCount);
#else
  ContinusColumnBrcbImpl(dstLocal, srcLocal, repeat, brcbCount);
#endif
}

// Seed the max-reduction scratch with max(block0, block1) instead of a Muls-by-1.0 copy of
// block 0 followed by a Max.  Max is exact and order independent, so the result is identical.
__aicore__ inline void ReduceMaxLastNZImplSeed(const LocalTensor<float> &dst, const LocalTensor<float> &src,
                                               uint64_t mask[2], const ReduceLastND &reduceParam) {
  const uint32_t splitNZBlockCount = reduceParam.srcK / SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t splitOffset = reduceParam.dstM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t splitCount = reduceParam.originalSrcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t lastBlockMaskLen = reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT != 0
                                      ? reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT
                                      : SOFTMAX_SHAPE_NZ_BASIC_COUNT;

  if (unlikely(splitNZBlockCount == 1 && lastBlockMaskLen != SOFTMAX_SHAPE_NZ_BASIC_COUNT)) {
    SingleUnAlignedReduceMaxNZImpl(dst, src, lastBlockMaskLen, reduceParam);
  } else {
    if (unlikely(splitNZBlockCount == 1)) {
      ReduceMaxBlockNZImpl(dst, src, reduceParam);
    } else {
      SetMaskCount();
      SetVectorMask<float, MaskMode::COUNTER>(0, splitCount);
      // Seed the accumulator from the first two K-blocks instead of copying block 0 with a
      // Muls-by-1.0.  Max is exact and order independent, so the reduction result is identical;
      // this drops one full-tile vector pass (and its barrier) per reduction.
      if (splitNZBlockCount >= kDirectSeedMinBlocks) {
        Max<float, false>(dst, src, src[splitOffset], MASK_PLACEHOLDER, 1,
                          {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
        for (uint32_t j = 2; j < splitNZBlockCount - 1; j++) {
          Max<float, false>(dst, dst, src[splitOffset * j], MASK_PLACEHOLDER, 1,
                            {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
        }
      } else {
        // splitNZBlockCount == 2: the last block is still folded in by the special-mask Max
        // below, so seed with a plain copy of block 0 (upstream shape).
        Muls<float, false>(dst, src, 1.0, MASK_PLACEHOLDER, 1, {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
      }
      SetMaskNorm();
      ResetMask();

      BinaryComputeWithSpecialMask(dst, dst, src[splitOffset * (splitNZBlockCount - 1)], mask, lastBlockMaskLen,
                                   splitCount, Max<float>);

      PipeBarrier<PIPE_V>();
      ReduceMaxBlockNZImpl(dst, dst, reduceParam);
    }

    if (reduceParam.originalSrcM % DEFAULT_REPEAT_STRIDE == 0) {
      PipeBarrier<PIPE_V>();
      BroadCastNZImpl(dst, dst, reduceParam.originalSrcM);
    } else {
      event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
      SetFlag<HardEvent::V_S>(eventIdVToS);
      WaitFlag<HardEvent::V_S>(eventIdVToS);

      ContinuousColumnBrcbImplPFA(dst, dst, reduceParam.originalSrcM, SOFTMAX_SHAPE_NZ_BASIC_COUNT);
      ResetMask();
    }
  }
}

// Same seeding trick for the sum reduction.  The association is kept exactly as upstream:
// (((b0 + b1) + b2) + ... + b_last), so the fp32 result is bit identical.
__aicore__ inline void ReduceSumLastNZImplSeed(const LocalTensor<float> &dst, const LocalTensor<float> &src,
                                               uint64_t mask[2], const struct ReduceLastND &reduceParam) {
  const uint32_t splitOffset = reduceParam.dstM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t splitCount = reduceParam.originalSrcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t splitNZBlockCount = reduceParam.srcK / SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t lastBlockMaskLen = reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT != 0
                                      ? reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT
                                      : SOFTMAX_SHAPE_NZ_BASIC_COUNT;

  if (unlikely(splitNZBlockCount == 1 && lastBlockMaskLen != SOFTMAX_SHAPE_NZ_BASIC_COUNT)) {
    SingleUnAlignedReduceSumNZImpl(dst, src, lastBlockMaskLen, reduceParam);
  } else {
    if (unlikely(splitNZBlockCount == 1)) {
      ReduceSumBlockNZImpl(dst, src, reduceParam);
    } else {
      SetMaskCount();
      SetVectorMask<float, MaskMode::COUNTER>(0, splitCount);
      // Same seed for the sum.  The addition order is kept exactly as upstream
      // (((b0 + b1) + b2) + ... + b_last), so the fp32 result is bit identical.
      if (splitNZBlockCount >= 3) {
        Add<float, false>(dst, src, src[splitOffset], MASK_PLACEHOLDER, 1,
                          {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
        for (uint32_t j = 2; j < splitNZBlockCount - 1; j++) {
          Add<float, false>(dst, dst, src[splitOffset * j], MASK_PLACEHOLDER, 1,
                            {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
        }
      } else {
        // splitNZBlockCount == 2: the last block is added by the special-mask Add below.
        Muls<float, false>(dst, src, 1.0, MASK_PLACEHOLDER, 1, {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
      }
      SetMaskNorm();
      ResetMask();

      BinaryComputeWithSpecialMask(dst, dst, src[splitOffset * (splitNZBlockCount - 1)], mask, lastBlockMaskLen,
                                   splitCount, Add<float>);

      PipeBarrier<PIPE_V>();
      ReduceSumBlockNZImpl(dst, dst, reduceParam);
    }

    if (reduceParam.originalSrcM % DEFAULT_REPEAT_STRIDE == 0) {
      PipeBarrier<PIPE_V>();
      BroadCastNZImpl(dst, dst, reduceParam.originalSrcM);
    } else {
      event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
      SetFlag<HardEvent::V_S>(eventIdVToS);
      WaitFlag<HardEvent::V_S>(eventIdVToS);

      ContinuousColumnBrcbImplPFA(dst, dst, reduceParam.originalSrcM, SOFTMAX_SHAPE_NZ_BASIC_COUNT);
      ResetMask();
    }
  }
}

// No-update ("first inner tile") generic NZ softmax, half src / float max-sum.
__aicore__ inline void SoftMaxGenericNZImplHalfF32NZ(const LocalTensor<half> &dst, const LocalTensor<float> &sumTensor,
                                                     const LocalTensor<float> &maxTensor, const LocalTensor<half> &src,
                                                     const LocalTensor<float> &workLocal, const SoftMaxTiling &tiling,
                                                     uint64_t mask[2], const uint32_t &offset1, const uint32_t &offset2,
                                                     const uint32_t &splitCount, const ReduceLastND &reduceParam) {
  LocalTensor<float> tmpBuffer0 = workLocal;
  LocalTensor<float> tmpBuffer1 = workLocal[tiling.splitSize];
  const uint32_t lastBlockMaskLen = reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT != 0
                                      ? reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT
                                      : SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t splitOffset = tiling.splitM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t splitNZBlockCount = tiling.srcK / SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t lastSplitNZBlockOffset = splitOffset * (splitNZBlockCount - 1);
  const uint16_t copyBlockCount = splitCount / SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  // Elementwise Exp runs in place on the work buffer, whose K-blocks are contiguous
  // (dst block stride == splitOffset == splitCount), so it can always be one instruction.
  // The half<->float Casts read the NZ half tile (strided by srcM per K-block), so they can
  // only be merged when splitM == srcM.
  const bool mergeExp = (lastBlockMaskLen == SOFTMAX_SHAPE_NZ_BASIC_COUNT) && (splitCount == splitOffset) &&
                        (splitNZBlockCount > 1) && (splitCount * splitNZBlockCount <= 32768U);  // mask-counter guard
  const bool mergeTile = mergeExp && (splitOffset == tiling.srcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT);

  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, mergeTile ? splitCount * splitNZBlockCount : splitCount);
  if (mergeTile) {
    Cast<float, half, false>(tmpBuffer0, src[offset1], RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1,
                             {1, 1, DEFAULT_REPEAT_STRIDE, HALF_REPEAT_STRIDE});
  } else {
    for (uint32_t j = 0; j < splitNZBlockCount; j++) {
      Cast<float, half, false>(tmpBuffer0[splitOffset * j],
                               src[offset1 + j * tiling.srcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT], RoundMode::CAST_NONE,
                               MASK_PLACEHOLDER, 1, {1, 1, DEFAULT_REPEAT_STRIDE, HALF_REPEAT_STRIDE});
    }
  }
  SetMaskNorm();
  ResetMask();
  PipeBarrier<PIPE_V>();

  ReduceMaxLastNZImplSeed(tmpBuffer1, tmpBuffer0, mask, reduceParam);
  PipeBarrier<PIPE_V>();
  DataCopy(maxTensor[offset2], tmpBuffer1, {copyBlockCount, 1, 1, 0});
  PipeBarrier<PIPE_V>();

  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, splitCount);
  for (uint32_t j = 0; j < splitNZBlockCount - 1; j++) {
    Sub<float, false>(tmpBuffer0[splitOffset * j], tmpBuffer0[splitOffset * j], tmpBuffer1, MASK_PLACEHOLDER, 1,
                      {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  }
  SetMaskNorm();
  ResetMask();
  BinaryComputeWithSpecialMask(tmpBuffer0[lastSplitNZBlockOffset], tmpBuffer0[lastSplitNZBlockOffset], tmpBuffer1, mask,
                               lastBlockMaskLen, splitCount, Sub<float>);

  PipeBarrier<PIPE_V>();
  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, mergeExp ? splitCount * splitNZBlockCount : splitCount);
  if (mergeExp) {
    Exp<float, false>(tmpBuffer0, tmpBuffer0, MASK_PLACEHOLDER, 1,
                      {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  } else {
    for (uint32_t j = 0; j < splitNZBlockCount - 1; j++) {
      Exp<float, false>(tmpBuffer0[splitOffset * j], tmpBuffer0[splitOffset * j], MASK_PLACEHOLDER, 1,
                        {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
    }
  }
  SetMaskNorm();
  ResetMask();
  if (!mergeExp) {
    UnaryComputeWithSpecialMask(tmpBuffer0[lastSplitNZBlockOffset], tmpBuffer0[lastSplitNZBlockOffset], mask,
                                lastBlockMaskLen, splitCount, Exp<float>);
  }

  PipeBarrier<PIPE_V>();
  ReduceSumLastNZImplSeed(tmpBuffer1, tmpBuffer0, mask, reduceParam);
  PipeBarrier<PIPE_V>();

  DataCopy(sumTensor[offset2], tmpBuffer1, {copyBlockCount, 1, 1, 0});
  PipeBarrier<PIPE_V>();
  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, mergeTile ? splitCount * splitNZBlockCount : splitCount);
  if (mergeTile) {
    Cast<half, float, false>(dst[offset1], tmpBuffer0, FLOAT2HALF_ROUND_MODE, MASK_PLACEHOLDER, 1,
                             {1, 1, HALF_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  } else {
    for (uint32_t j = 0; j < splitNZBlockCount; j++) {
      Cast<half, float, false>(dst[offset1 + j * tiling.srcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT],
                               tmpBuffer0[splitOffset * j], FLOAT2HALF_ROUND_MODE, MASK_PLACEHOLDER, 1,
                               {1, 1, HALF_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
    }
  }
  SetMaskNorm();
  ResetMask();
}

// Update ("subsequent inner tile") generic NZ softmax, half src / float max-sum.
// #lizard forgives
__aicore__ inline void FlashV2NZUpdateGenericImplHalfF32NZ(
  const LocalTensor<half> &dst, const LocalTensor<float> &sumTensor, const LocalTensor<float> &maxTensor,
  const LocalTensor<half> &src, const LocalTensor<half> &expMaxTensor, const LocalTensor<float> &inSumTensor,
  const LocalTensor<float> &inMaxTensor, const LocalTensor<float> &workLocal, const SoftMaxTiling &tiling,
  uint64_t mask[2], const uint32_t &offset1, const uint32_t &offset2, const uint32_t &splitCount,
  const ReduceLastND &reduceParam) {
  LocalTensor<float> tmpBuffer0 = workLocal;
  LocalTensor<float> tmpBuffer1 = workLocal[tiling.splitSize];  // default len splitM * 16
  LocalTensor<float> inMaxTmp = workLocal[tiling.splitSize + tiling.reduceSize + tiling.reduceSize];
  LocalTensor<float> inSumTmp = workLocal[tiling.splitSize + tiling.reduceSize + tiling.reduceSize + tiling.reduceSize];
  const uint32_t splitOffset = tiling.splitM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t splitNZBlockCount = tiling.srcK / SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint32_t lastSplitNZBlockOffset = splitOffset * (splitNZBlockCount - 1);
  const uint32_t lastBlockMaskLen = reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT != 0
                                      ? reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT
                                      : SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  const uint16_t copyBlockCount = splitCount / SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  // Elementwise Exp runs in place on the work buffer, whose K-blocks are contiguous
  // (dst block stride == splitOffset == splitCount), so it can always be one instruction;
  // the half<->float Casts keep the stronger splitM == srcM condition.
  const bool mergeExp = (lastBlockMaskLen == SOFTMAX_SHAPE_NZ_BASIC_COUNT) && (splitCount == splitOffset) &&
                        (splitNZBlockCount > 1) && (splitCount * splitNZBlockCount <= 32768U);  // mask-counter guard
  const bool mergeTile = mergeExp && (splitOffset == tiling.srcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT);

  DataCopy(inMaxTmp, inMaxTensor[offset2], {1, copyBlockCount, 0, 0});

  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, mergeTile ? splitCount * splitNZBlockCount : splitCount);
  if (mergeTile) {
    Cast<float, half, false>(tmpBuffer0, src[offset1], RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1,
                             {1, 1, DEFAULT_REPEAT_STRIDE, HALF_REPEAT_STRIDE});
  } else {
    for (uint32_t j = 0; j < splitNZBlockCount; j++) {
      Cast<float, half, false>(tmpBuffer0[splitOffset * j],
                               src[offset1 + j * tiling.srcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT], RoundMode::CAST_NONE,
                               MASK_PLACEHOLDER, 1, {1, 1, DEFAULT_REPEAT_STRIDE, HALF_REPEAT_STRIDE});
    }
  }
  SetMaskNorm();
  ResetMask();

  PipeBarrier<PIPE_V>();
  ReduceMaxLastNZImplSeed(tmpBuffer1, tmpBuffer0, mask, reduceParam);
  PipeBarrier<PIPE_V>();
  // 64B to 32B
  DataCopy(maxTensor[offset2], tmpBuffer1, {copyBlockCount, 1, 1, 0});
  PipeBarrier<PIPE_V>();

  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, splitCount / B16_BYTE_SIZE);
  Max<float, false>(maxTensor[offset2], inMaxTmp, maxTensor[offset2], MASK_PLACEHOLDER, 1,
                    {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  PipeBarrier<PIPE_V>();
  Sub<float, false>(inMaxTmp, inMaxTmp, maxTensor[offset2], MASK_PLACEHOLDER, 1,
                    {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  PipeBarrier<PIPE_V>();
  Exp<float, false>(inMaxTmp, inMaxTmp, MASK_PLACEHOLDER, 1, {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  PipeBarrier<PIPE_V>();
  SetMaskNorm();
  ResetMask();

  DataCopy(tmpBuffer1, inMaxTmp, {copyBlockCount, 1, 0, 1});
  DataCopy(tmpBuffer1[FLOAT_NUM_PER_BLK], inMaxTmp, {copyBlockCount, 1, 0, 1});

  PipeBarrier<PIPE_V>();

  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, splitCount);
  Cast<half, float, false>(expMaxTensor[offset2 * B16_BYTE_SIZE], tmpBuffer1, FLOAT2HALF_ROUND_MODE, MASK_PLACEHOLDER,
                           1, {1, 1, HALF_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  SetMaskNorm();
  ResetMask();

  DataCopy(tmpBuffer1, maxTensor[offset2], {copyBlockCount, 1, 0, 1});
  DataCopy(tmpBuffer1[FLOAT_NUM_PER_BLK], maxTensor[offset2], {copyBlockCount, 1, 0, 1});

  PipeBarrier<PIPE_V>();

  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, splitCount);
  for (uint32_t j = 0; j < splitNZBlockCount - 1; j++) {
    Sub<float, false>(tmpBuffer0[splitOffset * j], tmpBuffer0[splitOffset * j], tmpBuffer1, MASK_PLACEHOLDER, 1,
                      {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  }
  SetMaskNorm();
  ResetMask();
  BinaryComputeWithSpecialMask(tmpBuffer0[lastSplitNZBlockOffset], tmpBuffer0[lastSplitNZBlockOffset], tmpBuffer1, mask,
                               lastBlockMaskLen, splitCount, Sub<float>);

  PipeBarrier<PIPE_V>();
  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, mergeExp ? splitCount * splitNZBlockCount : splitCount);
  if (mergeExp) {
    Exp<float, false>(tmpBuffer0, tmpBuffer0, MASK_PLACEHOLDER, 1,
                      {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  } else {
    for (uint32_t j = 0; j < splitNZBlockCount - 1; j++) {
      Exp<float, false>(tmpBuffer0[splitOffset * j], tmpBuffer0[splitOffset * j], MASK_PLACEHOLDER, 1,
                        {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
    }
  }
  SetMaskNorm();
  ResetMask();
  if (!mergeExp) {
    UnaryComputeWithSpecialMask(tmpBuffer0[lastSplitNZBlockOffset], tmpBuffer0[lastSplitNZBlockOffset], mask,
                                lastBlockMaskLen, splitCount, Exp<float>);
  }

  PipeBarrier<PIPE_V>();
  DataCopy(inSumTmp, inSumTensor[offset2], {1, copyBlockCount, 0, 0});

  ReduceSumLastNZImplSeed(tmpBuffer1, tmpBuffer0, mask, reduceParam);
  PipeBarrier<PIPE_V>();

  DataCopy(sumTensor[offset2], tmpBuffer1, {copyBlockCount, 1, 1, 0});
  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, mergeTile ? splitCount * splitNZBlockCount : splitCount);
  if (mergeTile) {
    Cast<half, float, false>(dst[offset1], tmpBuffer0, FLOAT2HALF_ROUND_MODE, MASK_PLACEHOLDER, 1,
                             {1, 1, HALF_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  } else {
    for (uint32_t j = 0; j < splitNZBlockCount; j++) {
      Cast<half, float, false>(dst[offset1 + j * tiling.srcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT],
                               tmpBuffer0[splitOffset * j], FLOAT2HALF_ROUND_MODE, MASK_PLACEHOLDER, 1,
                               {1, 1, HALF_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
    }
  }

  SetVectorMask<float, MaskMode::COUNTER>(0, splitCount / B16_BYTE_SIZE);
  // update sum = expmax * insum + sum
  Mul<float, false>(inMaxTmp, inMaxTmp, inSumTmp, MASK_PLACEHOLDER, 1,
                    {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  PipeBarrier<PIPE_V>();
  Add<float, false>(sumTensor[offset2], inMaxTmp, sumTensor[offset2], MASK_PLACEHOLDER, 1,
                    {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  SetMaskNorm();
  ResetMask();
}

__aicore__ inline void SoftmaxFlashV2NZNoUpdateImplHalfF32NZ(
  const LocalTensor<half> &dstTensor, const LocalTensor<float> &sumTensor, const LocalTensor<float> &maxTensor,
  const LocalTensor<half> &srcTensor, const LocalTensor<float> &workLocal, const LastAxisShapeND &originalSrcShape,
  const SoftMaxTiling &tiling) {
  const ReduceLastND &mainReduceParam = {tiling.splitM, originalSrcShape.k, tiling.splitM,
                                         tiling.splitK, tiling.splitM,      SOFTMAX_SHAPE_NZ_BASIC_COUNT};
  const ReduceLastND &tailReduceParam = {tiling.tailM,  originalSrcShape.k, tiling.splitM,
                                         tiling.splitK, tiling.splitM,      SOFTMAX_SHAPE_NZ_BASIC_COUNT};
  uint32_t lastBlockMaskLen = originalSrcShape.k % SOFTMAX_SHAPE_NZ_BASIC_COUNT != 0
                                ? originalSrcShape.k % SOFTMAX_SHAPE_NZ_BASIC_COUNT
                                : SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  uint64_t mask[2] = {0, 0};
  CreateSpecialFormatMask(mask[0], lastBlockMaskLen, FLOAT_REPEAT_SIZE / SOFTMAX_SHAPE_NZ_BASIC_COUNT);

  uint32_t offset1 = 0;
  uint32_t offset2 = 0;
  uint32_t splitCount = tiling.splitM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  uint32_t paddingTailCount = (tiling.srcM - originalSrcShape.m) * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  for (uint32_t i = 0; i < tiling.rangeM; i++) {
    offset1 = i * splitCount;
    offset2 = i * tiling.reduceSize;
    if (tiling.tailM == 0 && i == tiling.rangeM - 1 && splitCount > paddingTailCount) {
      splitCount -= paddingTailCount;
    }
    SoftMaxGenericNZImplHalfF32NZ(dstTensor, sumTensor, maxTensor, srcTensor, workLocal, tiling, mask, offset1, offset2,
                                  splitCount, mainReduceParam);
  }
  PipeBarrier<PIPE_V>();
  if (tiling.tailM != 0) {
    offset1 = tiling.rangeM * splitCount;
    offset2 = tiling.rangeM * tiling.reduceSize;
    splitCount = tiling.tailM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
    if (splitCount > paddingTailCount) {
      splitCount -= paddingTailCount;
    }
    SoftMaxGenericNZImplHalfF32NZ(dstTensor, sumTensor, maxTensor, srcTensor, workLocal, tiling, mask, offset1, offset2,
                                  splitCount, tailReduceParam);
  }
}

__aicore__ inline void SoftmaxFlashV2NZUpdateImplHalfF32NZ(
  const LocalTensor<half> &dstTensor, const LocalTensor<float> &sumTensor, const LocalTensor<float> &maxTensor,
  const LocalTensor<half> &srcTensor, const LocalTensor<half> &expMaxTensor, const LocalTensor<float> &inSumTensor,
  const LocalTensor<float> &inMaxTensor, const LocalTensor<float> &workLocal, const LastAxisShapeND &originalSrcShape,
  const SoftMaxTiling &tiling) {
  const ReduceLastND &mainReduceParam = {tiling.splitM, originalSrcShape.k, tiling.splitM,
                                         tiling.splitK, tiling.splitM,      SOFTMAX_SHAPE_NZ_BASIC_COUNT};
  const ReduceLastND &tailReduceParam = {tiling.tailM,  originalSrcShape.k, tiling.splitM,
                                         tiling.splitK, tiling.splitM,      SOFTMAX_SHAPE_NZ_BASIC_COUNT};
  uint32_t lastBlockMaskLen = originalSrcShape.k % SOFTMAX_SHAPE_NZ_BASIC_COUNT != 0
                                ? originalSrcShape.k % SOFTMAX_SHAPE_NZ_BASIC_COUNT
                                : SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  uint64_t mask[2] = {0, 0};
  CreateSpecialFormatMask(mask[0], lastBlockMaskLen, FLOAT_REPEAT_SIZE / SOFTMAX_SHAPE_NZ_BASIC_COUNT);

  uint32_t offset1 = 0;
  uint32_t offset2 = 0;
  uint32_t splitCount = tiling.splitM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  uint32_t paddingTailCount = (tiling.srcM - originalSrcShape.m) * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  for (uint32_t i = 0; i < tiling.rangeM; i++) {
    offset1 = i * splitCount;
    offset2 = i * tiling.reduceSize;
    if (tiling.tailM == 0 && i == tiling.rangeM - 1 && splitCount > paddingTailCount) {
      splitCount -= paddingTailCount;
    }
    FlashV2NZUpdateGenericImplHalfF32NZ(dstTensor, sumTensor, maxTensor, srcTensor, expMaxTensor, inSumTensor,
                                        inMaxTensor, workLocal, tiling, mask, offset1, offset2, splitCount,
                                        mainReduceParam);
  }
  PipeBarrier<PIPE_V>();
  if (tiling.tailM != 0) {
    offset1 = tiling.rangeM * splitCount;
    offset2 = tiling.rangeM * tiling.reduceSize;
    splitCount = tiling.tailM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
    if (splitCount > paddingTailCount) {
      splitCount -= paddingTailCount;
    }
    FlashV2NZUpdateGenericImplHalfF32NZ(dstTensor, sumTensor, maxTensor, srcTensor, expMaxTensor, inSumTensor,
                                        inMaxTensor, workLocal, tiling, mask, offset1, offset2, splitCount,
                                        tailReduceParam);
  }
}

// Entry: same argument layout as the CANN SoftmaxFlashV2<half, float, ..., isDataFormatNZ=true> call.
template <bool isUpdate>
__aicore__ inline void SoftmaxFlashV2HalfF32NZ(const LocalTensor<half> &dst, const LocalTensor<float> &sumTensor,
                                               const LocalTensor<float> &maxTensor, const LocalTensor<half> &srcTensor,
                                               const LocalTensor<half> &expMaxTensor,
                                               const LocalTensor<float> &inSumTensor,
                                               const LocalTensor<float> &inMaxTensor,
                                               const LocalTensor<uint8_t> &sharedTmpBuffer, const SoftMaxTiling &tiling,
                                               const SoftMaxShapeInfo &softmaxShapeInfo) {
  // The shape must be known to recompute the NZ tiling; otherwise keep the upstream path.
  if (softmaxShapeInfo.srcM == 0 || softmaxShapeInfo.srcK == 0) {
    SoftmaxFlashV2<half, isUpdate, true, true, true>(dst, sumTensor, maxTensor, srcTensor, expMaxTensor, inSumTensor,
                                                     inMaxTensor, sharedTmpBuffer, tiling, softmaxShapeInfo);
    return;
  }
  auto workLocal = sharedTmpBuffer.ReinterpretCast<float>();
  if (workLocal.GetSize() < SOFTMAX_SHAPE_NZ_BASIC_COUNT * SOFTMAX_NZ_TILING_NEEDBLOCK + softmaxShapeInfo.srcK) {
    PopStackBuffer<float, TPosition::LCM>(workLocal);
  }
  SoftMaxTiling newTiling = SoftMaxFlashV2TilingFuncImpl(softmaxShapeInfo.srcM, softmaxShapeInfo.srcK, sizeof(half),
                                                         sizeof(float), workLocal.GetSize(), isUpdate, false, true);

  // Grow the M chunk to the largest 16-row multiple whose true work-buffer
  // footprint (splitM*srcK + 4*reduceSize floats) fits.  Rows are independent and
  // the K-reduction order is unchanged, so the result is value-identical; a bigger
  // splitM only makes every vector instruction cover more rows (and cuts the
  // number of dependent K-reduction chains by the same factor).
  {
    const uint32_t perRow = newTiling.srcK + 4U * (ONE_BLK_SIZE / sizeof(float));
    uint32_t cand = (perRow != 0U) ? (workLocal.GetSize() / perRow) : 0U;
    if (cand > newTiling.srcM) {
      cand = newTiling.srcM;
    }
    if (cand >= 16U) {
      cand = (cand / 16U) * 16U;
      // [ipfa8 fix] Never create an M tail chunk: the SoftmaxFlashV2 NZ tail-chunk
      // reduce (ReduceMax/SumLastNZImplSeed -> Reduce*BlockNZImpl) sizes its work
      // from reduceParam.srcM (= tiling.splitM), not from the per-chunk valid rows,
      // so a partial tail (srcM % splitM != 0) over-reads uninitialised work-buffer
      // rows and mis-reduces the last tailM rows of every SOuter block. Observed on
      // 310P for D=256 (bool mask, inner_precise 1/3 - the half/float NZ path):
      // rows [112,128) of each 128-row block turn wrong while rows [0,112) stay
      // correct. Rows are independent and the K-reduction order is unchanged, so
      // shrinking splitM to a divisor of srcM only regroups rows: every already
      // tail-free (splitM == srcM) shape is bit-identical (verified on the official
      // 100 cases and the typical production shapes) and the broken tail chunk disappears.
      if ((newTiling.srcM % 16U) == 0U && (newTiling.srcM % cand) != 0U) {
        uint32_t div = cand;
        while (div > 16U && (newTiling.srcM % div) != 0U) {
          div -= 16U;
        }
        cand = div;
      }
      if (cand > newTiling.splitM) {
        newTiling.splitM = cand;
        newTiling.reduceM = cand;
        newTiling.reduceSize = cand * (ONE_BLK_SIZE / sizeof(float));
        newTiling.splitSize = cand * newTiling.srcK;
        newTiling.rangeM = newTiling.srcM / cand;
        newTiling.tailM = newTiling.srcM % cand;
        newTiling.tailSplitSize = newTiling.tailM * newTiling.srcK;
        newTiling.tailReduceSize = newTiling.tailM * (ONE_BLK_SIZE / sizeof(float));
      }
    }
  }

  LastAxisShapeND originalSrcShape = {softmaxShapeInfo.oriSrcM, softmaxShapeInfo.oriSrcK};

  SetMaskNorm();
  ResetMask();
  if constexpr (!isUpdate) {
    SoftmaxFlashV2NZNoUpdateImplHalfF32NZ(dst, sumTensor, maxTensor, srcTensor, workLocal, originalSrcShape, newTiling);
  } else {
    SoftmaxFlashV2NZUpdateImplHalfF32NZ(dst, sumTensor, maxTensor, srcTensor, expMaxTensor, inSumTensor, inMaxTensor,
                                        workLocal, originalSrcShape, newTiling);
  }
}

}  // namespace pfa310
#pragma end_pipe
#endif  // KERNEL_OPERATOR_SOFTMAX_FLASHV2_NZ_H
