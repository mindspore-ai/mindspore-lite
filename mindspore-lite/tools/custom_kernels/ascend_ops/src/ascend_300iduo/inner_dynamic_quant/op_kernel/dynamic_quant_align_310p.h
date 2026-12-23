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
 * \brief
 */
#ifndef DYNAMIC_QUANT_ALIGN_H
#define DYNAMIC_QUANT_ALIGN_H

#include <type_traits>

#include "kernel_operator.h"  // NOLINT(build/include_subdir): AscendC op headers are included relative to the op directory

namespace DynamicQuantNDOpt {

#if __CCE_AICORE__ < 220
constexpr uint32_t DYNAMIC_QUANT_BUFFER_NUM_ONE = 1;
constexpr uint32_t DYNAMIC_QUANT_BUFFER_NUM_TWO = 2;
constexpr uint32_t DYNAMIC_QUANT_SIZE_OF_INT8 = 1;
constexpr uint32_t DYNAMIC_QUANT_SIZE_OF_HALF = 2;
constexpr uint32_t DYNAMIC_QUANT_SIZE_OF_FLOAT = 4;
constexpr uint32_t DYNAMIC_QUANT_ALIGN_NUM_SCALE = 8;
constexpr uint32_t DYNAMIC_QUANT_MAX_VALUE = 127;

using AscendC::HardEvent;

// XType is the dtype of x (half or float), fixed per kernel binary by DTYPE_X.
template <typename XType = half>
class DynamicQuantAlign310p {
 public:
  // The kernel members are assigned in InitParams / InitQueue before Process runs,
  // so an empty constructor is intentional (the device build initializes UB state first).
  // cppcheck-suppress uninitMemberVar
  __aicore__ inline DynamicQuantAlign310p() {}
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale, GM_ADDR offset,
                              const DynamicQuantTilingData *__restrict tilingData) {
    InitParams(tilingData, offset);
    InitBuffer(x, y, scale);
    InitQueue();
  }
  __aicore__ inline void Process() {
    ProcessWithHeadDoublePipLineForAlign();
    ProcessWithHeadLastComputeAndCopyOutForAlign();
  }

  __aicore__ inline void CopyIn(uint64_t progress, uint32_t calCount) {
    // alloc tensor from queue memory
    AscendC::LocalTensor<XType> inLocal = inQueue_.AllocTensor<XType>();
    // copy progress_th tile from global tensor to local tensor
    DataCopy(inLocal, inGm_[progress * lenCopyRow_], calCount);
    // enque input tensors to VECIN queue
    inQueue_.EnQue(inLocal);
  }

  // Scratch buffer sized to one row, matching XType (fp16 buffer for half so
  // the fp32 temp buffer stays free as the fp32 staging source).
  __aicore__ inline auto GetTemp() {
    if constexpr (std::is_same<XType, half>::value) {
      return fp16Buf_.Get<half>();
    } else {
      return fp32Buf_.Get<float>();
    }
  }

  // Max |x| over one row of `count` elements, as fp32.
  __aicore__ inline float RowAbsMax(AscendC::LocalTensor<XType> xRow, uint32_t count) {
    auto temp = GetTemp();
    Abs(temp, xRow, count);
    AscendC::PipeBarrier<PIPE_V>();
    ReduceMax(temp, temp, temp, count, false);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    return static_cast<float>(temp.GetValue(0));
  }

  // out = round(x * scale). fp32 is not castable to int8 on 310P in one step,
  // so it is staged through fp16, then rounded to int8. dav_m200 only supports
  // CAST_NONE (round to nearest) for float -> half; CAST_RINT asserts and
  // leaves the staging buffer untouched.
  __aicore__ inline void ScaleAndQuant(AscendC::LocalTensor<XType> xRow, AscendC::LocalTensor<int8_t> outRow,
                                       uint32_t count, float scale) {
    Muls(xRow, xRow, static_cast<XType>(scale), count);
    AscendC::PipeBarrier<PIPE_V>();
    if constexpr (std::is_same<XType, half>::value) {
      Cast(outRow, xRow, AscendC::RoundMode::CAST_ROUND, count);
    } else {
      AscendC::LocalTensor<half> staging = fp16Buf_.Get<half>();
      Cast(staging, xRow, AscendC::RoundMode::CAST_NONE, count);
      AscendC::PipeBarrier<PIPE_V>();
      Cast(outRow, staging, AscendC::RoundMode::CAST_ROUND, count);
    }
  }

  __aicore__ inline void Compute(uint32_t calRow, uint32_t sizeZ) {
    // deque input tensors from VECIN queue
    AscendC::LocalTensor<float> scaleLocal = scaleQueue_.AllocTensor<float>();
    AscendC::LocalTensor<int8_t> outLocal = outQueue_.AllocTensor<int8_t>();
    AscendC::LocalTensor<XType> inLocal = inQueue_.DeQue<XType>();
    // Zero the whole row group up front: a tail tile only fills calRow
    // slots, and the scale copy publishes the 8-row-aligned padded output,
    // so spare slots must not leak stale UB data.
    Duplicate(scaleLocal, 0.0f, static_cast<int32_t>(numCopyRow_));

    for (uint32_t i = 0; i < calRow; i++) {
      uint32_t idx = i * sizeX_;
      float maxValue = RowAbsMax(inLocal[idx], sizeH_);
      float scale = maxValue <= DYNAMIC_QUANT_EPSINON ? 0.0f : DYNAMIC_QUANT_MAX_VALUE / maxValue;
      scaleLocal.SetValue(i, maxValue);
      ScaleAndQuant(inLocal[idx], outLocal[i * sizeZ], sizeH_, scale);
    }
    Muls(scaleLocal, scaleLocal, static_cast<float>(1.0f / DYNAMIC_QUANT_MAX_VALUE), calRow);
    // enque the output tensor to VECOUT queue
    outQueue_.EnQue<int8_t>(outLocal);
    scaleQueue_.EnQue<float>(scaleLocal);
    inQueue_.FreeTensor(inLocal);
  }

  __aicore__ inline void CopyOut(uint64_t progress, uint32_t calCount) {
    // deque output tensor from VECOUT queue
    AscendC::LocalTensor<int8_t> outLocal = outQueue_.DeQue<int8_t>();
    AscendC::LocalTensor<float> scaleLocal = scaleQueue_.DeQue<float>();
    // copy progress_th tile from local tensor to global tensor
    DataCopy(outGm_[progress * lenCopyRow_], outLocal, calCount);
    DataCopy(scaleGm_[progress * numCopyRow_], scaleLocal, numCopyRow_);
    // free output tensor for reuse
    outQueue_.FreeTensor(outLocal);
    scaleQueue_.FreeTensor(scaleLocal);
  }

  __aicore__ inline void InitParams(const DynamicQuantTilingData *__restrict tilingData, GM_ADDR offset) {
    (void)offset;  // symmetric quant only; no offset tensor is ever bound
    blockIdx_ = AscendC::GetBlockIdx();
    coreNum_ = tilingData->coreNum;
    sizeH_ = tilingData->sizeH;
    sizeX_ = tilingData->sizeX;
    numCopyRow_ = tilingData->numCopyRow;
    numHeadCore_ = tilingData->numHeadCore;
    numHeadTimes_ = tilingData->numHeadTimes;
    numTailTimes_ = tilingData->numTailTimes;

    lenCopyRow_ = sizeH_ * numCopyRow_;
    numHeadRow_ = numHeadTimes_ * numCopyRow_;
    numTailRow_ = numTailTimes_ * numCopyRow_;
    lenHead_ = numHeadRow_ * sizeH_;
    lenTail_ = numTailRow_ * sizeH_;

    numLastTailRow_ = tilingData->numLastTailRow;
    lenLastTail_ = numLastTailRow_ * sizeH_;
    isTailLoop_ = numLastTailRow_ > 0 && blockIdx_ == coreNum_ - 1;

    if (blockIdx_ < numHeadCore_) {
      loopCount_ = numHeadTimes_;
    } else {
      loopCount_ = numTailTimes_;
    }
  }

  __aicore__ inline void InitBuffer(GM_ADDR x, GM_ADDR z, GM_ADDR scale) {
    if (isTailLoop_) {
      inGm_.SetGlobalBuffer((__gm__ XType *)x + static_cast<uint64_t>(numHeadCore_) * lenHead_ +
                              static_cast<uint64_t>(blockIdx_ - numHeadCore_) * lenTail_,
                            lenTail_ + lenLastTail_);
      outGm_.SetGlobalBuffer((__gm__ int8_t *)z + static_cast<uint64_t>(numHeadCore_) * lenHead_ +
                               static_cast<uint64_t>(blockIdx_ - numHeadCore_) * lenTail_,
                             lenTail_ + lenLastTail_);
      scaleGm_.SetGlobalBuffer((__gm__ float *)scale + static_cast<uint64_t>(numHeadCore_) * numHeadRow_ +
                                 static_cast<uint64_t>(blockIdx_ - numHeadCore_) * numTailRow_,
                               numTailRow_ + numCopyRow_);
    } else {
      if (blockIdx_ < numHeadCore_) {
        inGm_.SetGlobalBuffer((__gm__ XType *)x + static_cast<uint64_t>(blockIdx_) * lenHead_, lenHead_);
        outGm_.SetGlobalBuffer((__gm__ int8_t *)z + static_cast<uint64_t>(blockIdx_) * lenHead_, lenHead_);
        scaleGm_.SetGlobalBuffer((__gm__ float *)scale + static_cast<uint64_t>(blockIdx_) * numHeadRow_, numHeadRow_);
      } else {
        inGm_.SetGlobalBuffer((__gm__ XType *)x + static_cast<uint64_t>(numHeadCore_) * lenHead_ +
                                static_cast<uint64_t>(blockIdx_ - numHeadCore_) * lenTail_,
                              lenTail_);
        outGm_.SetGlobalBuffer((__gm__ int8_t *)z + static_cast<uint64_t>(numHeadCore_) * lenHead_ +
                                 static_cast<uint64_t>(blockIdx_ - numHeadCore_) * lenTail_,
                               lenTail_);
        scaleGm_.SetGlobalBuffer((__gm__ float *)scale + static_cast<uint64_t>(numHeadCore_) * numHeadRow_ +
                                   static_cast<uint64_t>(blockIdx_ - numHeadCore_) * numTailRow_,
                                 numTailRow_);
      }
    }
  }

  __aicore__ inline void InitQueue() {
    pipe_.InitBuffer(inQueue_, DYNAMIC_QUANT_BUFFER_NUM_TWO, lenCopyRow_ * sizeof(XType));
    pipe_.InitBuffer(outQueue_, DYNAMIC_QUANT_BUFFER_NUM_ONE, lenCopyRow_ * DYNAMIC_QUANT_SIZE_OF_INT8);
    pipe_.InitBuffer(scaleQueue_, DYNAMIC_QUANT_BUFFER_NUM_ONE, numCopyRow_ * DYNAMIC_QUANT_SIZE_OF_FLOAT);
    pipe_.InitBuffer(fp16Buf_, sizeH_ * DYNAMIC_QUANT_SIZE_OF_HALF);
    pipe_.InitBuffer(fp32Buf_, sizeH_ * DYNAMIC_QUANT_SIZE_OF_FLOAT);
  }

  __aicore__ inline void ProcessWithHeadDoublePipLineForAlign() {
    if (loopCount_ > 0) {
      CopyIn(0, lenCopyRow_);
      for (uint64_t i = 1; i < loopCount_; i++) {
        CopyIn(i, lenCopyRow_);
        Compute(numCopyRow_, sizeH_);
        CopyOut(i - 1, lenCopyRow_);
      }
    }
  }

  __aicore__ inline void ProcessWithHeadLastComputeAndCopyOutForAlign() {
    if (loopCount_ > 0) {
      Compute(numCopyRow_, sizeH_);
      CopyOut(loopCount_ - 1, lenCopyRow_);
    }
  }

 public:
  AscendC::TPipe pipe_;
  // create queues for input, in this case depth is equal to buffer num
  AscendC::TQue<AscendC::QuePosition::VECIN, DYNAMIC_QUANT_BUFFER_NUM_TWO> inQueue_;
  AscendC::TQue<AscendC::QuePosition::VECOUT, DYNAMIC_QUANT_BUFFER_NUM_ONE> outQueue_;
  AscendC::TQue<AscendC::QuePosition::VECOUT, DYNAMIC_QUANT_BUFFER_NUM_ONE> scaleQueue_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> fp16Buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> fp32Buf_;

  AscendC::GlobalTensor<XType> inGm_;
  AscendC::GlobalTensor<int8_t> outGm_;
  AscendC::GlobalTensor<float> scaleGm_;

  uint32_t blockIdx_;
  uint32_t coreNum_;
  uint32_t sizeH_;
  uint32_t sizeX_;
  uint32_t numCopyRow_;
  uint32_t lenCopyRow_;

  uint32_t numHeadCore_;
  uint32_t numHeadTimes_;
  uint32_t numTailTimes_;

  uint64_t lenHead_;
  uint64_t lenTail_;
  uint64_t loopCount_;
  uint64_t numHeadRow_;
  uint64_t numTailRow_;

  uint32_t numLastTailRow_;
  uint32_t lenLastTail_;
  bool isTailLoop_;
};
#endif
}  // namespace DynamicQuantNDOpt
#endif
