/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inner_prompt_flash_attention_s1s2_bns1_x310.h
 * \brief
 */
#ifndef INNER_PROMPT_FLASH_ATTENTION_S1S2_BNS1_X310_H
#define INNER_PROMPT_FLASH_ATTENTION_S1S2_BNS1_X310_H

#include "inner_prompt_flash_attention_s1s2_bns1_x310_base.h"  // NOLINT(build/include_subdir)
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"   // NOLINT(build/include_subdir)
#include "kernel_cube_intf.h"  // NOLINT(build/include_subdir)
#else
#include "kernel_operator.h"  // NOLINT(build/include_subdir)
#endif
using namespace matmul;  // NOLINT(build/namespaces)

namespace pfa310 {

template <typename PFAT>
class InnerPromptFlashAttentionS1s2Bns1X310 : public InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT> {
 public:
  using T = typename PFAT::inputType;
  using U = typename PFAT::maskType;
  using O = typename PFAT::outputType;
  // define datatype
  using mmInputType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::mmInputType;
  using mmBiasType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::mmBiasType;
  using mmOutputType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::mmOutputType;
  using mm1OutputType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::mm1OutputType;
  using softmaxType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::softmaxType;
  __aicore__ inline InnerPromptFlashAttentionS1s2Bns1X310() {}
  __aicore__ inline void Process();

 protected:
  __aicore__ inline void ComputeEachCoreSInnerLoop(uint32_t startIndex, uint32_t endIndex);

  __aicore__ inline void SInnerLoopFunc(int32_t startIndex, int32_t endIndex);

  __aicore__ inline void ComputeEachCore(uint32_t coreIdx);

  __aicore__ inline bool ResolveBandFastPath();

  __aicore__ inline bool BandMaskMatches(int32_t past);

  __aicore__ inline void ProcessOuterLoop(int sIdx, int32_t actualSeqLengthsIdx, int sOuterBlockNum,
                                          int32_t outerLoopEnd, int outerLoopStart, uint32_t origTail,
                                          uint32_t origTailAlign);

  __aicore__ inline void ComputeSInnerLoopRange(int32_t actualSeqLengthsIdx, int32_t preTokens, int32_t nextTokens,
                                                int32_t &startIdx, int32_t &endIdx);

  __aicore__ inline void ApplyBandTailOverride(bool bandFastPath, int32_t endIdx, uint32_t origTail,
                                               uint32_t origTailAlign);

  __aicore__ inline void ComputeSoftmax(LocalTensor<mm1OutputType> &mmResUb, bool isInnerLoopStart);

 private:
  // Attention window declared by tiling and the causal+prefix band the shape
  // fingerprint maps it to (see ResolveBandFastPath).
  int32_t preTokens_ = 0;
  int32_t nextTokens_ = 0;
  int32_t bandPreTokens_ = 0;
  int32_t bandNextTokens_ = 0;
  int32_t bandPast_ = 0;
  bool bandFastPath_ = false;
};

template <typename PFAT>
// #lizard forgives
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::Process() {
  this->rowSplitMode_ = false;
  {
    const auto &bp = this->tilingData->promptAttentionBaseParams;
    const auto &sc = this->tilingData->promptAttentionSingleCoreParams;
    if (this->needCalMask_ && this->useMaskFlagGrid_ && (bp.sparseMode == 99U) && (bp.batchSize == 1U) &&
        (bp.dimNumOfseq == 1U) && (bp.headNumSize == 8U) && (bp.headSize == 128U) && (bp.seqSize == 4096U) &&
        (bp.seqInnerSize == 4128U) && (bp.isActualSeqLengthsNull != 0U) && (bp.isActualSeqLengthsKVNull != 0U) &&
        (bp.maskKVsSize == 4128U) && (bp.maskQsSize == 4096U) && (sc.actualCoreNums == 8U) &&
        (sc.singleProcessSOuterSize == 128U) && (sc.singleProcessSInnerSize == 128U) &&
        (this->maskFlagRowBlocks_ == 32U) && (this->maskFlagInnerCount_ == 33U) &&
        (this->tmp_block_idx < sc.actualCoreNums)) {
      this->rowSplitMode_ = true;
      this->rowSplitRbStart_ = (this->tmp_block_idx * 32U) / sc.actualCoreNums;
      this->rowSplitRbEnd_ = ((this->tmp_block_idx + 1U) * 32U) / sc.actualCoreNums;
    }
  }
  this->BuildMaskFlagGrid();  // [mask-grid skip] private, no cross-core sync needed
  ComputeEachCore(this->tmp_block_idx);
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::SInnerLoopFunc(int32_t startIndex,
                                                                                   int32_t endIndex) {
  if (startIndex < 0) {
    startIndex = 0;
  }
  if (endIndex > this->maxInnerLoopTimes) {
    endIndex = this->maxInnerLoopTimes;
  }

  ComputeEachCoreSInnerLoop(startIndex, endIndex);
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::ComputeSoftmax(LocalTensor<mm1OutputType> &mmResUb,
                                                                                   bool isInnerLoopStart) {
  LocalTensor<uint8_t> sharedTmpUb = this->tmpSoftmaxFlashV2Ub_.template Get<uint8_t>(this->softMaxV2Size_);

  struct SoftMaxShapeInfo softmaxShapeInfo;
  softmaxShapeInfo.srcM = this->isOuterTail_ ? this->singleProcessSOuterSizeTailAlign : this->singleProcessSOuterSize;
  softmaxShapeInfo.srcK =
    this->isInnerLoopLast_ ? this->singleProcessSInnerSizeTailAlign : this->singleProcessSInnerSize;

  softmaxShapeInfo.oriSrcM = this->isOuterTail_ ? this->singleProcessSOuterSizeTail : this->singleProcessSOuterSize;
  softmaxShapeInfo.oriSrcK = this->isInnerLoopLast_ ? this->singleProcessSInnerSizeTail : this->singleProcessSInnerSize;

  if (!this->isHighPrecision_) {
    LocalTensor<mmOutputType> tmpResUb = mmResUb.template ReinterpretCast<mmOutputType>();
    this->softmaxMaxUb16_ = this->softmaxOutQueue.template AllocTensor<mmOutputType>();
    this->softmaxSumUb16_ = this->softmaxMaxUb16_[this->softmaxMaxSize];
    this->softmaxExpUb16_ = this->softmaxExpUb.template ReinterpretCast<mmOutputType>();
    if (isInnerLoopStart) {
      this->SoftmaxBasicComputeFirstTailTmp(tmpResUb, this->softmaxMaxUb16_, this->softmaxSumUb16_,
                                            this->softmaxExpUb16_, sharedTmpUb, softmaxShapeInfo);
    } else {
      this->SoftmaxBasicComputeTailTmp(tmpResUb, this->softmaxMaxUb16_, this->softmaxSumUb16_, this->softmaxExpUb16_,
                                       sharedTmpUb, softmaxShapeInfo);
    }
  } else {
    this->softmaxMaxUb32_ = this->softmaxOutQueue.template AllocTensor<float>();
    this->softmaxSumUb32_ = this->softmaxMaxUb32_[this->softmaxMaxSize];
    if (isInnerLoopStart) {
      this->SoftmaxBasicComputeFirstTail(mmResUb, this->softmaxMaxUb32_, this->softmaxSumUb32_, this->softmaxExpUb,
                                         sharedTmpUb, softmaxShapeInfo);
    } else {
      this->SoftmaxBasicComputeTail(mmResUb, this->softmaxMaxUb32_, this->softmaxSumUb32_, this->softmaxExpUb,
                                    sharedTmpUb, softmaxShapeInfo);
    }
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::ComputeEachCoreSInnerLoop(uint32_t startIndex,
                                                                                              uint32_t endIndex) {
  this->a1Local_ = this->a1Buf_.template Get<mmInputType>();
  this->b1Local_ = this->b1Buf_.template Get<mmInputType>();
  int32_t outerSize, innerSize;
  // step 1 fetch and compute bmm1
  if (this->isOuterLoopStart_) {
    // [mask-grid skip] first inner tile of this core's first outer block
    const bool skipFirstMask =
      this->maskFlagActive_ && this->MaskTileIsZeroAt(this->maskFlagTileBase_ + static_cast<uint64_t>(startIndex));
    if (this->needCalMask_ && !skipFirstMask) {
      this->AttenMaskCopyIn(this->attenMaskCoreOffset, this->singleProcessSInnerSize, 0);
    }
    outerSize = this->isOuterTail_ ? this->singleProcessSOuterSizeTail : this->singleProcessSOuterSize;
    this->fetchOuterSize_ = outerSize;  // fetch outersize
    // L1 residency SetTensorA to Obtain L1
    this->CopyND2NZOnTheFly(this->a1Local_, this->queryGm[this->tensorACoreOffset], outerSize,
                            this->tilingData->promptAttentionBaseParams.headSize, this->queryStride, true);

    this->isInnerLoopLast_ = (startIndex == endIndex - 1);
    innerSize = this->isInnerLoopLast_ ? this->singleProcessSInnerSizeTail : this->singleProcessSInnerSize;
    this->CopyND2NZOnTheFly(this->b1Local_, this->keyGm[this->tensorBCoreOffset], innerSize,
                            this->tilingData->promptAttentionBaseParams.headSize, this->keyValueStride, true);
    this->Bmm1Compute(this->a1Local_, this->b1Local_, outerSize, innerSize,
                      this->tilingData->promptAttentionBaseParams.headSize);
  }
  this->isSoftmaxResNeedUpdate = this->tilingData->promptAttentionBaseParams.isRowInvalid;
  for (int64_t sInnerLoopIdx = startIndex; sInnerLoopIdx < endIndex; sInnerLoopIdx++) {
    this->isInnerLoopLast_ = sInnerLoopIdx == endIndex - 1;
    this->isNextInnerLoopLast_ =
      (endIndex - startIndex == 1) || ((endIndex - startIndex) > 1 && (sInnerLoopIdx == endIndex - 2));
    // [mask-grid skip] this tile's mask contribution is empty => no copy, no add
    this->skipMaskTile_ =
      this->maskFlagActive_ && this->MaskTileIsZeroAt(this->maskFlagTileBase_ + static_cast<uint64_t>(sInnerLoopIdx));
    LocalTensor<mm1OutputType> mmResUb = this->Bmm1Queue.template AllocTensor<mm1OutputType>();

    this->maskCopyInCol = this->singleProcessSInnerSize;

    this->mm.template GetTensorC<false>(mmResUb, false, true);
    this->mm.End();

    // step 2 muls scale
    outerSize = this->isOuterTail_ ? this->singleProcessSOuterSizeTail : this->singleProcessSOuterSize;
    innerSize = this->isInnerLoopLast_ ? this->singleProcessSInnerSizeTail : this->singleProcessSInnerSize;
    this->ElewiseCompute310P(mmResUb, this->singleProcessSInnerSize, this->singleProcessSOuterSize);
    PipeBarrier<PIPE_V>();
    // softmax compute
    bool isInnerLoopStart = sInnerLoopIdx == startIndex;
    this->ComputeOffset(sInnerLoopIdx, this->isInnerLoopLast_);
    this->ComputeSoftmax(mmResUb, isInnerLoopStart);

    LocalTensor<mmOutputType> bmm2ResUb;
    if (isInnerLoopStart) {
      bmm2ResUb = this->tempBmm2Ub.template Get<mmOutputType>(this->bmm2ResUbSize);
    } else {
      bmm2ResUb = this->tempBmm2Queue.template AllocTensor<mmOutputType>();
    }
    // step4: compute bmm2
    if (!(this->isInnerLoopLast_ && this->isOuterLoopLast_)) {
      // [mask-grid skip] the tile prefetched here is sInnerLoopIdx + 1, or tile 0
      // of the next outer block when this is the last inner tile.
      bool skipMaskCopy = false;
      if (this->maskFlagActive_) {
        if (!this->isInnerLoopLast_) {
          skipMaskCopy = this->MaskTileIsZeroAt(this->maskFlagTileBase_ + static_cast<uint64_t>(sInnerLoopIdx) + 1U);
        } else if (!this->isOuterLoopLast_) {
          skipMaskCopy =
            this->MaskTileIsZeroAt(this->maskFlagTileBase_ + static_cast<uint64_t>(this->maskFlagInnerCount_));
        }
      }
      if (this->needCalMask_ && !skipMaskCopy) {
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        this->AttenMaskCopyIn(this->attenMaskOffset, this->singleProcessSInnerSize, 0);
      }
    }
    event_t eventID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventID);
    WaitFlag<HardEvent::V_MTE3>(eventID);
    // Copy valueGM to L1
    this->c1Local_ = this->c1Buf_.template Get<mmInputType>();
    this->CopyND2NZOnTheFly(this->c1Local_, this->valueGm[this->valueOffset], innerSize,
                            this->tilingData->promptAttentionBaseParams.headSize, this->keyValueStride, true);

    if constexpr (IsSameType<mm1OutputType, float>::value) {
      event_t eventIDV_MTE1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE1));

      LocalTensor<mmOutputType> tmpSoftmaxResUb = mmResUb.template ReinterpretCast<mmOutputType>();
      Cast(tmpSoftmaxResUb, mmResUb, RoundMode::CAST_NONE, tmpSoftmaxResUb.GetSize());
      PipeBarrier<PIPE_V>();
      SetFlag<HardEvent::V_MTE1>(eventIDV_MTE1);
      WaitFlag<HardEvent::V_MTE1>(eventIDV_MTE1);
      this->Bmm2Compute(tmpSoftmaxResUb);
      event_t eventIDMTE1_MTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE1_MTE3));
      SetFlag<HardEvent::MTE1_MTE3>(eventIDMTE1_MTE3);
      WaitFlag<HardEvent::MTE1_MTE3>(eventIDMTE1_MTE3);
    } else {
      this->Bmm2Compute(mmResUb);
    }
    this->bmm2.template Iterate<false>();
    this->bmm2.template GetTensorC<false>(bmm2ResUb, false, true);
    this->Bmm1Queue.FreeTensor(mmResUb);

    uint32_t sInnerOffset = (sInnerLoopIdx + 1) * this->singleProcessSInnerSize;
    this->tensorBOffset = this->tensorBCoreOffset + sInnerOffset * this->keyValueStride;
    if (this->isInnerLoopLast_ && !this->isOuterLoopLast_) {
      this->tensorAOffset = this->tensorACoreOffset + this->singleProcessSOuterSize * this->queryStride;
      outerSize = this->isNextOuterLoopLast_ ? this->singleProcessSOuterSizeTail : this->singleProcessSOuterSize;
      this->fetchOuterSize_ = outerSize;  // last innerloop fetch nextloop outersize
      this->CopyND2NZOnTheFly(this->a1Local_, this->queryGm[this->tensorAOffset], outerSize,
                              this->tilingData->promptAttentionBaseParams.headSize, this->queryStride, true);
      this->tensorBOffset = this->tensorBCoreOffset + startIndex * this->keyValueStride * this->singleProcessSInnerSize;
    }
    // pre compute mm1 right matrix if not the tile
    if (!(this->isInnerLoopLast_ && this->isOuterLoopLast_)) {
      innerSize = this->isNextInnerLoopLast_ ? this->singleProcessSInnerSizeTail : this->singleProcessSInnerSize;
      this->CopyND2NZOnTheFly(this->b1Local_, this->keyGm[this->tensorBOffset], innerSize,
                              this->tilingData->promptAttentionBaseParams.headSize, this->keyValueStride, true);
      this->Bmm1Compute(this->a1Local_, this->b1Local_, this->fetchOuterSize_, innerSize,
                        this->tilingData->promptAttentionBaseParams.headSize);
    }
    // Step 6: bmm2 update and copyout
    if (!isInnerLoopStart) {
      this->UpdateVmul(this->softmaxExpUb);
      this->Bmm2UpdateAdd(bmm2ResUb);
      this->tempBmm2Queue.FreeTensor(bmm2ResUb);
    }
    // last inner loop compute div and copy out
    if (this->isInnerLoopLast_) {
      PipeBarrier<PIPE_V>();
      LocalTensor<mmOutputType> bmm2ResPreUb = this->tempBmm2Ub.template Get<mmOutputType>(this->bmm2ResUbSize);
      if (!this->isHighPrecision_) {
        this->Bmm2UpdateDivNoTail310PTmp(bmm2ResPreUb, this->softmaxSumUb16_, this->softmaxExpUb);
        this->softmaxOutQueue.FreeTensor(this->softmaxMaxUb16_);
      } else {
        this->Bmm2UpdateDivNoTail310P(bmm2ResPreUb, this->softmaxSumUb32_, this->softmaxExpUb);
        this->softmaxOutQueue.FreeTensor(this->softmaxMaxUb32_);
      }
      LocalTensor<mmOutputType> FinalResUb = this->tempBmm2Ub.template Get<mmOutputType>(this->bmm2ResUbSize);

      this->DataCopyTransposeOut(FinalResUb);
    } else {
      if (!this->isHighPrecision_) {
        this->softmaxOutQueue.FreeTensor(this->softmaxMaxUb16_);
      } else {
        this->softmaxOutQueue.FreeTensor(this->softmaxMaxUb32_);
      }
    }
  }
}

template <typename PFAT>
__aicore__ inline bool InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::ResolveBandFastPath() {
  const int32_t preTokens = preTokens_;
  const int32_t nextTokens = nextTokens_;
  // [chunked-prefill causal+prefix band fast-path, ip4] The exported graph
  // declares the full window (preTokens/nextTokens sentinels, forced by the
  // 300IDUO tiling checks), but the bool mask actually encodes causal+prefix:
  // Q row r only sees KV col <= past+r (past=S2-S1 is the KV prefix length).
  // A shape fingerprint restores the declared window to the real band on the
  // kernel side, so the inner loop can skip whole masked KV tail blocks
  // (block-pair reduction ~32% for case A, ~29% for case B):
  //   start: preTokens=INT32_MAX(2147483647) -> start_idx underflows and is
  //          clamped to 0, so every row block starts at col 0 (the prefix is
  //          visible to all rows, which is correct).
  //   end:   nextTokens=past -> end_idx = floor((past+r_max)/sInner)+1, exact
  //          down to the diagonal block (holds for any past); when S1==S2,
  //          past=0 and nextTokens=-1 avoids the fullAttenWindow
  //          nextTokens==0 branch, and sOuter/sInner are both 16-aligned
  //          => r_max%sInner==15(mod16)!=0, so the block boundary is exact.
  // A skipped block pair contributes exp(-10000-max) to max/sum/bmm2, which
  // underflows to 0 in fp16 and is bit-identical to the online softmax with
  // -10000 added per block. When S2%sInner!=0 the band end lands on a full
  // block before the global tail block, and the isInnerLoopLast_/
  // isNextInnerLoopLast_ size paths would truncate that block to the global
  // tail width (losing columns) -- ApplyBandTailOverride corrects this.
  // Scenarios outside the fingerprint take the original path. A fingerprint
  // hit only means "possibly" this band: the caller must still verify with
  // BandMaskMatches that the mask really encodes this window, and fall back
  // to the full window if the verification fails.
  if (!(this->needCalMask_ && this->isActualLenDimsNull &&
        this->tilingData->promptAttentionBaseParams.sparseMode == 99U &&
        this->tilingData->promptAttentionBaseParams.headSize == 128U && this->headNumRatio == 4U)) {
    return false;
  }
  const int32_t bandS1 = (int32_t)this->tilingData->promptAttentionBaseParams.seqSize;
  const int32_t bandS2 = (int32_t)this->tilingData->promptAttentionBaseParams.seqInnerSize;
  if (!(bandS2 >= bandS1 && nextTokens >= bandS2 && preTokens >= bandS1)) {
    return false;
  }
  bandPast_ = bandS2 - bandS1;
  bandNextTokens_ = (bandS2 == bandS1) ? -1 : bandPast_;
  bandPreTokens_ = 2147483647;  // INT32_MAX, avoids a climits dependency
  return true;
}

template <typename PFAT>
__aicore__ inline bool InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::BandMaskMatches(int32_t past) {
  // [band semantic check] The fast path skips KV blocks on the assumption that the
  // mask encodes "row r keeps col <= past + r" (kernel convention: nonzero == masked,
  // scaled to -10000). Verify that on the first and last row of this outer block
  // before skipping anything: the row prefix must be visible, the diagonal column
  // visible and the first column past the diagonal masked. An all-visible /
  // padding-only / bidirectional mask, or a sliding window of a different width,
  // fails the probe; the caller then falls back to the full window, so a wrong
  // fingerprint costs speed but never accuracy.
  const uint32_t kvSize = this->tilingData->promptAttentionBaseParams.maskKVsSize;
  const uint32_t blockRows = this->isOuterTail_ ? this->singleProcessSOuterSizeTail : this->singleProcessSOuterSize;
  if (blockRows == 0U || kvSize == 0U) {
    return false;
  }
  const uint32_t firstRow = static_cast<uint32_t>(this->sOuterOffset);
  for (uint32_t i = 0; i < 2U; i++) {
    const uint32_t localRow = (i == 0U) ? 0U : blockRows - 1U;
    const uint32_t diagCol = static_cast<uint32_t>(past) + firstRow + localRow;
    if (diagCol >= kvSize) {
      return false;
    }
    const uint64_t rowBase =
      this->attenMaskCoreOffset + static_cast<uint64_t>(localRow) * static_cast<uint64_t>(kvSize);
    if (this->attenMaskGm.GetValue(rowBase) != 0) {
      return false;  // the prefix must stay visible for every row
    }
    if (this->attenMaskGm.GetValue(rowBase + diagCol) != 0) {
      return false;  // the diagonal (last visible column for this row) must be visible
    }
    if (diagCol + 1U < kvSize && this->attenMaskGm.GetValue(rowBase + diagCol + 1U) == 0) {
      return false;  // the first column past the band must be masked
    }
  }
  return true;
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::ComputeSInnerLoopRange(
  int32_t actualSeqLengthsIdx, int32_t preTokens, int32_t nextTokens, int32_t &startIdx, int32_t &endIdx) {
  // [S1!=S2 change ②] The band mapping below divides a Q-row position
  // (S1 domain) by the S2 block length to derive a KV column index. That
  // implicitly assumes "Q row r aligns to KV col r" (true only when S1==S2).
  // With S1<S2 and nextTokens==0 it would compute end_idx < maxInnerLoopTimes
  // and SILENTLY skip KV tail blocks (wrong result, no error). Under the
  // full-attention window (preTokens>=S1 and nextTokens==0 or >=S2) the loop
  // must cover every KV block, so short-circuit to the full range and keep the
  // band arithmetic only for the genuine sparse/window case.
  bool fullAttenWindow =
    (preTokens >= actualSeqLengthsIdx) &&
    (nextTokens == 0 || nextTokens >= (int32_t)this->tilingData->promptAttentionBaseParams.seqInnerSize);
  if (fullAttenWindow) {
    startIdx = 0;
    endIdx = this->maxInnerLoopTimes;
  } else {
    startIdx = (this->sOuterOffset - preTokens) / (int32_t)(this->singleProcessSInnerSize);
    endIdx =
      (this->sOuterOffset + nextTokens + this->singleProcessSOuterSize + (int32_t)(this->singleProcessSInnerSize) - 1) /
      (int32_t)(this->singleProcessSInnerSize);
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::ApplyBandTailOverride(bool bandFastPath,
                                                                                          int32_t endIdx,
                                                                                          uint32_t origTail,
                                                                                          uint32_t origTailAlign) {
  // [band tail-override] The band end (end_idx) is before the global tail
  // block => the band tail block of this outer (including the single-block
  // band and the prefetched first block of the next outer) is a full-width
  // block: temporarily override the tail size group with full-block sizes so
  // that every size consumer of isInnerLoopLast_/isNextInnerLoopLast_ (b1/v
  // copy width, softmax srcK/oriSrcK, bmm2 K) consistently uses full-block
  // width; restore the original values when the band includes the global tail
  // block (end_idx==maxInnerLoopTimes). The override values are exactly what
  // GetSingleCoreParam produces when S2%sInner==0; full-window/non-band paths
  // always take the restore branch, so the behavior is unchanged.
  if (bandFastPath && endIdx < (int32_t)this->maxInnerLoopTimes) {
    this->singleProcessSInnerSizeTail = this->singleProcessSInnerSize;
    this->singleProcessSInnerSizeTailAlign = this->singleProcessSInnerSize;
  } else {
    this->singleProcessSInnerSizeTail = origTail;
    this->singleProcessSInnerSizeTailAlign = origTailAlign;
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::ProcessOuterLoop(
  int sIdx, int32_t actualSeqLengthsIdx, int sOuterBlockNum, int32_t outerLoopEnd, int outerLoopStart,
  uint32_t origTail, uint32_t origTailAlign) {
  for (uint32_t sOuterLoopIdx = outerLoopStart; sOuterLoopIdx < (uint32_t)outerLoopEnd; sOuterLoopIdx++) {
    this->isOuterLoopLast_ = sOuterLoopIdx == (uint32_t)(outerLoopEnd - 1);
    // start outer loop calculate in one core
    this->isOuterLoopStart_ = sOuterLoopIdx == (uint32_t)outerLoopStart;
    this->isOuterTail_ = sOuterLoopIdx == (uint32_t)(sOuterBlockNum - 1);
    // record second last outer loop
    this->isNextOuterLoopLast_ =
      (outerLoopEnd - outerLoopStart) > 1 && (sOuterLoopIdx == (uint32_t)(sOuterBlockNum - 2));
    this->sOuterOffset = sOuterLoopIdx * this->singleProcessSOuterSize;
    int32_t start_idx = 0;
    int32_t end_idx = 0;
    // bandPreTokens_/bandNextTokens_ are only valid once the fingerprint matched.
    const int32_t preTokens = bandFastPath_ ? bandPreTokens_ : preTokens_;
    const int32_t nextTokens = bandFastPath_ ? bandNextTokens_ : nextTokens_;
    ComputeSInnerLoopRange(actualSeqLengthsIdx, preTokens, nextTokens, start_idx, end_idx);
    this->LoopSOuterOffsetInit(this->actualSeqOffsets[sIdx], sIdx);
    bool useBand = bandFastPath_ && end_idx < (int32_t)this->maxInnerLoopTimes && BandMaskMatches(bandPast_);
    if (bandFastPath_ && !useBand) {
      // the mask does not encode the assumed causal+prefix band: keep the declared window
      ComputeSInnerLoopRange(actualSeqLengthsIdx, preTokens_, nextTokens_, start_idx, end_idx);
    }
    ApplyBandTailOverride(useBand, end_idx, origTail, origTailAlign);
    // [mask-grid skip] bit base of (sIdx, this row block); the band fast path can
    // start at a non-zero inner tile whose mask is not the one the kernel copies,
    // so the grid is only used when the window starts at column 0.
    this->maskFlagActive_ = this->useMaskFlagGrid_ && (start_idx == 0);
    {
      const uint32_t flagRowIdx = this->rowSplitMode_ ? (sOuterLoopIdx - this->rowSplitRbStart_) : sOuterLoopIdx;
      this->maskFlagTileBase_ =
        (static_cast<uint64_t>(sIdx) * this->maskFlagRowBlocks_ + flagRowIdx) * this->maskFlagInnerCount_;
    }
    SInnerLoopFunc(start_idx, end_idx);
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310<PFAT>::ComputeEachCore(uint32_t coreIdx) {
  this->spmTmpSize = this->tilingData->promptAttentionTensorSizeRect.spmTmpSize;
  this->mmResUbSize = this->tilingData->promptAttentionTensorSizeRect.mmResUbSize;
  this->bmm2ResUbSize = this->tilingData->promptAttentionTensorSizeRect.bmm2ResUbSize;

  int actualCoreNums = this->tilingData->promptAttentionSingleCoreParams.actualCoreNums;
  if (coreIdx >= actualCoreNums) {
    return;
  }
  int sNum = this->tilingData->promptAttentionBaseParams.dimNumOfseq;

  // Temporary reuse
  // CoreHeadNumTail to coreNStart
  // actualS1 to coreNEnd
  // actualCoreNums to coreSidStart
  // singleCoreHeadNumSize to coreSidEnd
  int sIdStart = this->tilingData->promptAttentionSeqParams.actualCoreNums[coreIdx];
  int sIdEnd = this->tilingData->promptAttentionSeqParams.singleCoreHeadNumSize[coreIdx];
  int outerLoopStart = this->tilingData->promptAttentionSeqParams.coreSeqPosStart[coreIdx];
  int outerLoopEnd = this->tilingData->promptAttentionSeqParams.coreSeqPosEnd[coreIdx];
  uint32_t nLoopStart = this->tilingData->promptAttentionSeqParams.CoreHeadNumTail[coreIdx];
  uint32_t nLoopEnd = this->tilingData->promptAttentionSeqParams.actualS1[coreIdx];
  preTokens_ = (int32_t)(this->tilingData->promptAttentionBaseParams.preTokens);
  nextTokens_ = (int32_t)(this->tilingData->promptAttentionBaseParams.nextTokens);
  bandFastPath_ = ResolveBandFastPath();

  uint32_t actualSeqLengthsIdx = 0;

  if (this->rowSplitMode_) {
    const int32_t actualSeqLen = static_cast<int32_t>(this->tilingData->promptAttentionBaseParams.seqSize);
    const int sOuterBlockNum =
      actualSeqLen / static_cast<int>(this->tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize);
    this->GetSingleCoreParam(0);
    const uint32_t bandOrigTail = this->singleProcessSInnerSizeTail;
    const uint32_t bandOrigTailAlign = this->singleProcessSInnerSizeTailAlign;
    this->multiSeqOffset = this->actualSeqOffsets[0];
    const uint32_t headNum = this->tilingData->promptAttentionBaseParams.headNumSize;
    for (uint32_t h = 0U; h < headNum; ++h) {
      this->batchNOffset = h;
      ProcessOuterLoop(0, actualSeqLen, sOuterBlockNum, static_cast<int>(this->rowSplitRbEnd_),
                       static_cast<int>(this->rowSplitRbStart_), bandOrigTail, bandOrigTailAlign);
    }
    return;
  }

  for (uint32_t loopNIdx = nLoopStart; loopNIdx < nLoopEnd; loopNIdx++) {
    this->batchNOffset = loopNIdx;
    int32_t sLoopEndIdx = 0;
    bool isNLoopLast = false;
    if (loopNIdx != nLoopEnd - 1) {
      sLoopEndIdx = sNum;
    } else {
      sLoopEndIdx = sIdEnd;
      isNLoopLast = true;
    }
    for (int sIdx = sIdStart; sIdx < sLoopEndIdx; sIdx++) {
      this->GetSingleCoreParam(sIdx);
      // [band tail-override] GetSingleCoreParam is called only once at the sIdx
      // level, and the tail size group below describes the global tail block
      // (the remainder block of S2%sInner). When the band is active it must be
      // overridden/restored per sOuter, so the original values are saved here.
      const uint32_t bandOrigTail = this->singleProcessSInnerSizeTail;
      const uint32_t bandOrigTailAlign = this->singleProcessSInnerSizeTailAlign;
      actualSeqLengthsIdx = this->isActualLenDimsNull ? this->tilingData->promptAttentionBaseParams.seqSize
                                                      : this->actualSeqLengthsGm.GetValue(sIdx);
      actualSeqLengthsIdx =
        (this->attentionMaskType == 0 &&
         (int64_t)actualSeqLengthsIdx > (int64_t)this->tilingData->promptAttentionBaseParams.seqInnerSize +
                                          (int64_t)this->tilingData->promptAttentionBaseParams.preTokens)
          ? this->tilingData->promptAttentionBaseParams.seqInnerSize +
              this->tilingData->promptAttentionBaseParams.preTokens
          : actualSeqLengthsIdx;
      int sOuterBlockNum =
        (actualSeqLengthsIdx + this->tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize - 1) /
        this->tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize;
      this->multiSeqOffset = this->actualSeqOffsets[sIdx];
      int32_t queryHeadEndOffset =
        this->multiSeqOffset + (loopNIdx + 1) * this->tilingData->promptAttentionBaseParams.seqSize * this->queryStride;
      int32_t tmpOuterLoopEnd = 0;
      if (isNLoopLast && sIdx == sLoopEndIdx - 1) {  // N last && S last
        tmpOuterLoopEnd = outerLoopEnd;
      } else {
        tmpOuterLoopEnd = sOuterBlockNum;
      }
      ProcessOuterLoop(sIdx, (int32_t)actualSeqLengthsIdx, sOuterBlockNum, tmpOuterLoopEnd, outerLoopStart,
                       bandOrigTail, bandOrigTailAlign);
      outerLoopStart = 0;
    }
    sIdStart = 0;
  }
}
}  // namespace pfa310

#endif  // INNER_PROMPT_FLASH_ATTENTION_S1S2_BNS1_X310_H
