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
using namespace AscendC;

// Number of NZ K blocks (16 elements each) in srcK.  The host tiling pads srcK to whole
// blocks; the clamp keeps a degenerate srcK < SOFTMAX_SHAPE_NZ_BASIC_COUNT at one block so
// that every "splitNZBlockCount - 1" offset/loop bound below stays in range instead of
// wrapping around as an unsigned value.
__aicore__ inline uint32_t GetNzKBlockCountNZ(uint32_t srcK) {
  const uint32_t blockCount = srcK / SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  return (blockCount == 0U) ? 1U : blockCount;
}

// Seed the max-reduction scratch with max(block0, block1) instead of a Muls-by-1.0 copy of
// block 0 followed by a Max.  Max is exact and order independent, so the result is identical.
__aicore__ inline void ReduceMaxLastNZImplSeed(const LocalTensor<float> &dst, const LocalTensor<float> &src,
                                               uint64_t mask[2], const ReduceLastND &reduceParam) {
  const uint32_t splitNZBlockCount = GetNzKBlockCountNZ(reduceParam.srcK);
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
      // The first two K blocks seed the reduction, so only shapes with more than two blocks
      // reach here; the last block is folded in by the special-mask step below.
      constexpr uint32_t kSeedNZBlockCount = 2U;
      if (splitNZBlockCount > kSeedNZBlockCount) {
        Max<float, false>(dst, src, src[splitOffset], MASK_PLACEHOLDER, 1,
                          {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
        for (uint32_t j = kSeedNZBlockCount; j < splitNZBlockCount - 1; j++) {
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

      ContinuousColumnBrcbImpl(dst, dst, reduceParam.originalSrcM, SOFTMAX_SHAPE_NZ_BASIC_COUNT);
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
  const uint32_t splitNZBlockCount = GetNzKBlockCountNZ(reduceParam.srcK);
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
      // The first two K blocks seed the reduction, so only shapes with more than two blocks
      // reach here; the last block is folded in by the special-mask step below.
      constexpr uint32_t kSeedNZBlockCount = 2U;
      if (splitNZBlockCount > kSeedNZBlockCount) {
        Add<float, false>(dst, src, src[splitOffset], MASK_PLACEHOLDER, 1,
                          {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
        for (uint32_t j = kSeedNZBlockCount; j < splitNZBlockCount - 1; j++) {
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

      ContinuousColumnBrcbImpl(dst, dst, reduceParam.originalSrcM, SOFTMAX_SHAPE_NZ_BASIC_COUNT);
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
  const uint32_t splitNZBlockCount = GetNzKBlockCountNZ(tiling.srcK);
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

// Work tensors and per-tile constants of the update path. Keeping them together lets every
// phase helper stay inside the argument budget while the instruction order is exactly the one
// of the upstream SoftmaxFlashV2 update path.
struct FlashV2NZUpdateCtxNZ {
  LocalTensor<float> buffer0;   // half->float staging buffer, then the exp values
  LocalTensor<float> buffer1;   // reduction scratch / broadcast staging
  LocalTensor<float> inMaxTmp;  // running-max delta, later exp(delta)
  LocalTensor<float> inSumTmp;  // running sum
  ReduceLastND reduceParam{};
  uint64_t mask[2]{0, 0};
  uint32_t offset1{0};  // element offset of this tile inside src/dst
  uint32_t offset2{0};  // block offset of this tile inside sum/max
  uint32_t splitCount{0};
  uint32_t splitOffset{0};
  uint32_t splitNZBlockCount{0};
  uint32_t lastSplitNZBlockOffset{0};
  uint32_t lastBlockMaskLen{0};
  uint32_t srcM{0};
  uint16_t copyBlockCount{0};
  bool mergeExp{false};
  bool mergeTile{false};
};

// half src -> float work buffer. The Cast is one instruction when the NZ K-blocks are contiguous.
__aicore__ inline void FlashV2NZUpdateCastInNZ(FlashV2NZUpdateCtxNZ &ctx, const LocalTensor<half> &src) {
  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, ctx.mergeTile ? ctx.splitCount * ctx.splitNZBlockCount : ctx.splitCount);
  if (ctx.mergeTile) {
    Cast<float, half, false>(ctx.buffer0, src[ctx.offset1], RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1,
                             {1, 1, DEFAULT_REPEAT_STRIDE, HALF_REPEAT_STRIDE});
  } else {
    for (uint32_t j = 0; j < ctx.splitNZBlockCount; j++) {
      Cast<float, half, false>(ctx.buffer0[ctx.splitOffset * j],
                               src[ctx.offset1 + j * ctx.srcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT], RoundMode::CAST_NONE,
                               MASK_PLACEHOLDER, 1, {1, 1, DEFAULT_REPEAT_STRIDE, HALF_REPEAT_STRIDE});
    }
  }
  SetMaskNorm();
  ResetMask();
}

// Reduce the tile max, fold it into the running max and emit exp(running_max - max).
__aicore__ inline void FlashV2NZUpdateMaxNZ(FlashV2NZUpdateCtxNZ &ctx, const LocalTensor<float> &maxTensor,
                                            const LocalTensor<half> &expMaxTensor) {
  PipeBarrier<PIPE_V>();
  ReduceMaxLastNZImplSeed(ctx.buffer1, ctx.buffer0, ctx.mask, ctx.reduceParam);
  PipeBarrier<PIPE_V>();
  // 64B to 32B
  DataCopy(maxTensor[ctx.offset2], ctx.buffer1, {ctx.copyBlockCount, 1, 1, 0});
  PipeBarrier<PIPE_V>();

  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, ctx.splitCount / B16_BYTE_SIZE);
  Max<float, false>(maxTensor[ctx.offset2], ctx.inMaxTmp, maxTensor[ctx.offset2], MASK_PLACEHOLDER, 1,
                    {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  PipeBarrier<PIPE_V>();
  Sub<float, false>(ctx.inMaxTmp, ctx.inMaxTmp, maxTensor[ctx.offset2], MASK_PLACEHOLDER, 1,
                    {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  PipeBarrier<PIPE_V>();
  Exp<float, false>(ctx.inMaxTmp, ctx.inMaxTmp, MASK_PLACEHOLDER, 1,
                    {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  PipeBarrier<PIPE_V>();
  SetMaskNorm();
  ResetMask();

  DataCopy(ctx.buffer1, ctx.inMaxTmp, {ctx.copyBlockCount, 1, 0, 1});
  DataCopy(ctx.buffer1[FLOAT_NUM_PER_BLK], ctx.inMaxTmp, {ctx.copyBlockCount, 1, 0, 1});

  PipeBarrier<PIPE_V>();

  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, ctx.splitCount);
  Cast<half, float, false>(expMaxTensor[ctx.offset2 * B16_BYTE_SIZE], ctx.buffer1, FLOAT2HALF_ROUND_MODE,
                           MASK_PLACEHOLDER, 1, {1, 1, HALF_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  SetMaskNorm();
  ResetMask();
}

// Rescale the tile by the running max and exponentiate it in place.
__aicore__ inline void FlashV2NZUpdateExpNZ(FlashV2NZUpdateCtxNZ &ctx, const LocalTensor<float> &maxTensor) {
  DataCopy(ctx.buffer1, maxTensor[ctx.offset2], {ctx.copyBlockCount, 1, 0, 1});
  DataCopy(ctx.buffer1[FLOAT_NUM_PER_BLK], maxTensor[ctx.offset2], {ctx.copyBlockCount, 1, 0, 1});

  PipeBarrier<PIPE_V>();

  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, ctx.splitCount);
  for (uint32_t j = 0; j < ctx.splitNZBlockCount - 1; j++) {
    Sub<float, false>(ctx.buffer0[ctx.splitOffset * j], ctx.buffer0[ctx.splitOffset * j], ctx.buffer1, MASK_PLACEHOLDER,
                      1, {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  }
  SetMaskNorm();
  ResetMask();
  BinaryComputeWithSpecialMask(ctx.buffer0[ctx.lastSplitNZBlockOffset], ctx.buffer0[ctx.lastSplitNZBlockOffset],
                               ctx.buffer1, ctx.mask, ctx.lastBlockMaskLen, ctx.splitCount, Sub<float>);

  PipeBarrier<PIPE_V>();
  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, ctx.mergeExp ? ctx.splitCount * ctx.splitNZBlockCount : ctx.splitCount);
  if (ctx.mergeExp) {
    Exp<float, false>(ctx.buffer0, ctx.buffer0, MASK_PLACEHOLDER, 1,
                      {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  } else {
    for (uint32_t j = 0; j < ctx.splitNZBlockCount - 1; j++) {
      Exp<float, false>(ctx.buffer0[ctx.splitOffset * j], ctx.buffer0[ctx.splitOffset * j], MASK_PLACEHOLDER, 1,
                        {1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
    }
  }
  SetMaskNorm();
  ResetMask();
  if (!ctx.mergeExp) {
    UnaryComputeWithSpecialMask(ctx.buffer0[ctx.lastSplitNZBlockOffset], ctx.buffer0[ctx.lastSplitNZBlockOffset],
                                ctx.mask, ctx.lastBlockMaskLen, ctx.splitCount, Exp<float>);
  }
}

// Reduce the tile sum, write the fp16 softmax result and fold the running sum.
__aicore__ inline void FlashV2NZUpdateSumNZ(FlashV2NZUpdateCtxNZ &ctx, const LocalTensor<half> &dst,
                                            const LocalTensor<float> &sumTensor,
                                            const LocalTensor<float> &inSumTensor) {
  PipeBarrier<PIPE_V>();
  DataCopy(ctx.inSumTmp, inSumTensor[ctx.offset2], {1, ctx.copyBlockCount, 0, 0});

  ReduceSumLastNZImplSeed(ctx.buffer1, ctx.buffer0, ctx.mask, ctx.reduceParam);
  PipeBarrier<PIPE_V>();

  DataCopy(sumTensor[ctx.offset2], ctx.buffer1, {ctx.copyBlockCount, 1, 1, 0});
  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, ctx.mergeTile ? ctx.splitCount * ctx.splitNZBlockCount : ctx.splitCount);
  if (ctx.mergeTile) {
    Cast<half, float, false>(dst[ctx.offset1], ctx.buffer0, FLOAT2HALF_ROUND_MODE, MASK_PLACEHOLDER, 1,
                             {1, 1, HALF_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  } else {
    for (uint32_t j = 0; j < ctx.splitNZBlockCount; j++) {
      Cast<half, float, false>(dst[ctx.offset1 + j * ctx.srcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT],
                               ctx.buffer0[ctx.splitOffset * j], FLOAT2HALF_ROUND_MODE, MASK_PLACEHOLDER, 1,
                               {1, 1, HALF_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
    }
  }

  SetVectorMask<float, MaskMode::COUNTER>(0, ctx.splitCount / B16_BYTE_SIZE);
  // update sum = expmax * insum + sum
  Mul<float, false>(ctx.inMaxTmp, ctx.inMaxTmp, ctx.inSumTmp, MASK_PLACEHOLDER, 1,
                    {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  PipeBarrier<PIPE_V>();
  Add<float, false>(sumTensor[ctx.offset2], ctx.inMaxTmp, sumTensor[ctx.offset2], MASK_PLACEHOLDER, 1,
                    {1, 1, 1, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE, DEFAULT_REPEAT_STRIDE});
  SetMaskNorm();
  ResetMask();
}

// Update ("subsequent inner tile") generic NZ softmax, half src / float max-sum.
__aicore__ inline void FlashV2NZUpdateGenericImplHalfF32NZ(
  const LocalTensor<half> &dst, const LocalTensor<float> &sumTensor, const LocalTensor<float> &maxTensor,
  const LocalTensor<half> &src, const LocalTensor<half> &expMaxTensor, const LocalTensor<float> &inSumTensor,
  const LocalTensor<float> &inMaxTensor, const LocalTensor<float> &workLocal, const SoftMaxTiling &tiling,
  uint64_t mask[2], const uint32_t &offset1, const uint32_t &offset2, const uint32_t &splitCount,
  const ReduceLastND &reduceParam) {
  FlashV2NZUpdateCtxNZ ctx;
  ctx.buffer0 = workLocal;
  ctx.buffer1 = workLocal[tiling.splitSize];  // default len splitM * 16
  ctx.inMaxTmp = workLocal[tiling.splitSize + tiling.reduceSize + tiling.reduceSize];
  ctx.inSumTmp = workLocal[tiling.splitSize + tiling.reduceSize + tiling.reduceSize + tiling.reduceSize];
  ctx.reduceParam = reduceParam;
  ctx.mask[0] = mask[0];
  ctx.mask[1] = mask[1];
  ctx.offset1 = offset1;
  ctx.offset2 = offset2;
  ctx.splitCount = splitCount;
  ctx.splitOffset = tiling.splitM * SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  ctx.splitNZBlockCount = GetNzKBlockCountNZ(tiling.srcK);
  ctx.lastSplitNZBlockOffset = ctx.splitOffset * (ctx.splitNZBlockCount - 1);
  ctx.lastBlockMaskLen = reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT != 0
                           ? reduceParam.originalSrcK % SOFTMAX_SHAPE_NZ_BASIC_COUNT
                           : SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  ctx.srcM = tiling.srcM;
  ctx.copyBlockCount = splitCount / SOFTMAX_SHAPE_NZ_BASIC_COUNT;
  // Elementwise Exp runs in place on the work buffer, whose K-blocks are contiguous
  // (dst block stride == splitOffset == splitCount), so it can always be one instruction;
  // the half<->float Casts keep the stronger splitM == srcM condition.
  ctx.mergeExp = (ctx.lastBlockMaskLen == SOFTMAX_SHAPE_NZ_BASIC_COUNT) && (splitCount == ctx.splitOffset) &&
                 (ctx.splitNZBlockCount > 1) && (splitCount * ctx.splitNZBlockCount <= 32768U);  // mask-counter guard
  ctx.mergeTile = ctx.mergeExp && (ctx.splitOffset == tiling.srcM * SOFTMAX_SHAPE_NZ_BASIC_COUNT);

  DataCopy(ctx.inMaxTmp, inMaxTensor[offset2], {1, ctx.copyBlockCount, 0, 0});

  FlashV2NZUpdateCastInNZ(ctx, src);
  FlashV2NZUpdateMaxNZ(ctx, maxTensor, expMaxTensor);
  FlashV2NZUpdateExpNZ(ctx, maxTensor);
  FlashV2NZUpdateSumNZ(ctx, dst, sumTensor, inSumTensor);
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
      // so a partial tail (srcM % splitM != 0) over-reads uninitialized work-buffer
      // rows and mis-reduces the last tailM rows of every SOuter block. Observed on
      // 310P for D=256 (bool mask, inner_precise 1/3 - the half/float NZ path):
      // rows [112,128) of each 128-row block turn wrong while rows [0,112) stay
      // correct. Rows are independent and the K-reduction order is unchanged, so
      // shrinking splitM to a divisor of srcM only regroups rows: every already
      // tail-free (splitM == srcM) shape is bit-identical (verified on the official
      // 100 cases and the QwenImage shapes) and the broken tail chunk disappears.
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
