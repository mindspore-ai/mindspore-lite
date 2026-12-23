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
#ifndef DYNAMIC_QUANT_UNALIGN_LARGE_310P_H
#define DYNAMIC_QUANT_UNALIGN_LARGE_310P_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir): AscendC op headers are included relative to the op directory
#include "dynamic_quant_align_310p.h"  // NOLINT(build/include_subdir): AscendC op headers are included relative to the op directory

namespace DynamicQuantNDOpt {

#if __CCE_AICORE__ < 220
constexpr uint32_t BLOCK_SIZE = 32;

template <typename XType>
class DynamicQuantUnalignLarge310P : public DynamicQuantAlign310p<XType> {
 public:
  // innerLoopEle_ / innerLoopTimes_ / innerLoopTail_ are set by InitParams before the
  // kernel runs; the empty constructor matches the base kernel.
  // cppcheck-suppress uninitMemberVar
  __aicore__ inline DynamicQuantUnalignLarge310P() {}

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale, GM_ADDR offset,
                              const DynamicQuantTilingData *__restrict tilingData) {
    InitParams(tilingData, offset);
    this->InitBuffer(x, y, scale);
    InitQueue();
  }

  __aicore__ inline void Process() {
    ProcessSymmetrical();
    ProcessSymmetricalTail();
  }

  __aicore__ inline void InitParams(const DynamicQuantTilingData *__restrict tilingData, GM_ADDR offset) {
    DynamicQuantAlign310p<XType>::InitParams(tilingData, offset);
    innerLoopEle_ = tilingData->innerLoopEle;
    innerLoopTimes_ = tilingData->innerLoopTimes;
    innerLoopTail_ = tilingData->innerLoopTail;
    this->lenCopyRow_ = this->innerLoopEle_ * this->numCopyRow_;
  }

  __aicore__ inline void InitQueue() {
    this->pipe_.InitBuffer(this->inQueue_, DYNAMIC_QUANT_BUFFER_NUM_TWO, this->lenCopyRow_ * sizeof(XType));
    this->pipe_.InitBuffer(this->outQueue_, DYNAMIC_QUANT_BUFFER_NUM_ONE,
                           this->lenCopyRow_ * DYNAMIC_QUANT_SIZE_OF_INT8);
    this->pipe_.InitBuffer(this->scaleQueue_, DYNAMIC_QUANT_BUFFER_NUM_ONE,
                           this->numCopyRow_ * DYNAMIC_QUANT_SIZE_OF_FLOAT);
    this->pipe_.InitBuffer(this->fp16Buf_, innerLoopEle_ * DYNAMIC_QUANT_SIZE_OF_HALF);
    this->pipe_.InitBuffer(this->fp32Buf_, innerLoopEle_ * DYNAMIC_QUANT_SIZE_OF_FLOAT);
  }

 private:
  __aicore__ inline void ComputeGetMaxValue(uint32_t innerLoopIndex, uint32_t calRow, uint32_t calCol) {
    // deque input tensors from VECIN queue
    AscendC::LocalTensor<XType> inLocal = this->inQueue_.template DeQue<XType>();
    AscendC::LocalTensor<float> scaleLocal;
    if (innerLoopIndex == 0) {
      scaleLocal = this->scaleQueue_.template AllocTensor<float>();
      // Clear the spare 8-row-aligned slots a tail tile leaves unwritten
      // before the pooled scale is published.
      Duplicate(scaleLocal, 0.0f, static_cast<int32_t>(this->numCopyRow_));
    } else {
      scaleLocal = this->scaleQueue_.template DeQue<float>();
    }
    for (uint32_t i = 0; i < calRow; i++) {
      uint32_t idx = i * calCol;
      float maxValue = this->RowAbsMax(inLocal[idx], calCol);
      if (innerLoopIndex == 0) {
        scaleLocal.SetValue(i, maxValue);
      } else {
        maxValue = (scaleLocal.GetValue(i) > maxValue) ? scaleLocal.GetValue(i) : maxValue;
        scaleLocal.SetValue(i, maxValue);
      }
    }
    this->scaleQueue_.template EnQue<float>(scaleLocal);
    this->inQueue_.FreeTensor(inLocal);
  }

  __aicore__ inline void ComputeInnerTail(uint32_t calRow, uint32_t calCol) {
    // The tail block is copied only once; quantize it directly to produce the result
    // deque input tensors from VECIN queue
    AscendC::LocalTensor<float> scaleLocal = this->scaleQueue_.template DeQue<float>();
    AscendC::LocalTensor<int8_t> outLocal = this->outQueue_.template AllocTensor<int8_t>();
    AscendC::LocalTensor<XType> inLocal = this->inQueue_.template DeQue<XType>();

    for (uint32_t i = 0; i < calRow; i++) {
      uint32_t idx = i * calCol;
      float rowMax = scaleLocal.GetValue(i);
      AscendC::SetFlag<HardEvent::V_S>(EVENT_ID0);
      AscendC::WaitFlag<HardEvent::V_S>(EVENT_ID0);
      float maxValue = this->RowAbsMax(inLocal[idx], calCol);
      maxValue = (rowMax > maxValue) ? rowMax : maxValue;
      float scale = maxValue <= DYNAMIC_QUANT_EPSINON ? 0.0f : DYNAMIC_QUANT_MAX_VALUE / maxValue;
      scaleLocal.SetValue(i, maxValue);
      this->ScaleAndQuant(inLocal[idx], outLocal[idx], calCol, scale);
    }
    // enque the output tensor to VECOUT queue
    this->outQueue_.template EnQue<int8_t>(outLocal);
    this->scaleQueue_.template EnQue<float>(scaleLocal);
    this->inQueue_.FreeTensor(inLocal);
  }

  __aicore__ inline void QuantCompute(AscendC::LocalTensor<float> &scaleLocal, uint32_t calRow, uint32_t calCol,
                                      uint32_t startRow) {
    // The tail block is copied only once; quantize it directly to produce the result
    // deque input tensors from VECIN queue
    AscendC::LocalTensor<int8_t> outLocal = this->outQueue_.template AllocTensor<int8_t>();
    AscendC::LocalTensor<XType> inLocal = this->inQueue_.template DeQue<XType>();
    for (uint32_t i = 0; i < calRow; i++) {
      uint32_t idx = i * calCol;
      float rowMax = scaleLocal.GetValue(startRow + i);
      AscendC::SetFlag<HardEvent::S_V>(EVENT_ID0);
      AscendC::WaitFlag<HardEvent::S_V>(EVENT_ID0);
      float scale = (rowMax <= DYNAMIC_QUANT_EPSINON || rowMax == 0.0f) ? 0.0f : DYNAMIC_QUANT_MAX_VALUE / rowMax;
      this->ScaleAndQuant(inLocal[idx], outLocal[idx], calCol, scale);
      AscendC::SetFlag<HardEvent::V_S>(EVENT_ID0);
      AscendC::WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
    // enque the output tensor to VECOUT queue
    this->outQueue_.template EnQue<int8_t>(outLocal);
    this->inQueue_.FreeTensor(inLocal);
  }

  __aicore__ inline void CopyIn(uint64_t CopyinOffset, AscendC::DataCopyParams &splitCopyinParams) {
    // alloc tensor from queue memory
    AscendC::LocalTensor<XType> inLocal = this->inQueue_.template AllocTensor<XType>();
    // copy progress_th tile from global tensor to local tensor
    DataCopy(inLocal, this->inGm_[CopyinOffset], splitCopyinParams);
    // enque input tensors to VECIN queue
    this->inQueue_.EnQue(inLocal);
  }

  __aicore__ inline void CopyOut(uint64_t CopyinOffset, AscendC::DataCopyParams &splitCopyoutParams) {
    // deque output tensor from VECOUT queue
    AscendC::LocalTensor<int8_t> outLocal = this->outQueue_.template DeQue<int8_t>();
    // copy progress_th tile from local tensor to global tensor
    DataCopy(this->outGm_[CopyinOffset], outLocal, splitCopyoutParams);
    // free output tensor for reuse
    this->outQueue_.FreeTensor(outLocal);
  }

  __aicore__ inline void CopyScalesOut(AscendC::LocalTensor<float> &scaleLocal, uint64_t progress, uint32_t calRow) {
    // copy progress_th tile from local tensor to global tensor
    Muls(scaleLocal, scaleLocal, static_cast<float>(1.0f / DYNAMIC_QUANT_MAX_VALUE), calRow);
    AscendC::SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    uint32_t realNumRowAlign = this->numCopyRow_;
    if (this->isTailLoop_) {
      realNumRowAlign =
        (calRow + DYNAMIC_QUANT_ALIGN_NUM_SCALE - 1) / DYNAMIC_QUANT_ALIGN_NUM_SCALE * DYNAMIC_QUANT_ALIGN_NUM_SCALE;
    }
    DataCopy(this->scaleGm_[progress * static_cast<uint64_t>(this->numCopyRow_)], scaleLocal, realNumRowAlign);
    // free scale tensor for reuse
    this->scaleQueue_.FreeTensor(scaleLocal);
  }

  __aicore__ inline void Compute(uint64_t offsetBase, uint64_t loopIndex, uint32_t calRow, uint32_t calCol) {
    AscendC::DataCopyParams splitCopyinParams;
    AscendC::DataCopyParams splitCopyoutParams;
    // Compute the maximum of each block, split by column
    for (uint32_t innerLoopIndex = 0; innerLoopIndex < this->innerLoopTimes_; innerLoopIndex++) {
      uint64_t innerOffsetBase = offsetBase + static_cast<uint64_t>(innerLoopIndex) * calCol;
      // Copy data: copy 8 rows at once, starting at innerOffsetBase with stride sizeH_ - calCol, count calCol
      splitCopyinParams = {static_cast<uint16_t>(calRow), static_cast<uint16_t>(calCol * sizeof(XType) / BLOCK_SIZE),
                           static_cast<uint16_t>((this->sizeH_ - calCol) * sizeof(XType) / BLOCK_SIZE), 0};
      CopyIn(innerOffsetBase, splitCopyinParams);
      ComputeGetMaxValue(innerLoopIndex, calRow, calCol);
    }

    uint16_t safeCalRow;
    // If the core's rows contain a tail block
    if (innerLoopTail_ > 0) {
      safeCalRow = ((this->sizeH_ - innerLoopTail_) * sizeof(XType) / BLOCK_SIZE > UINT16_MAX) ? 1 : calRow;
      // Compute directly; this can be the last tail block transfer
      splitCopyinParams = {static_cast<uint16_t>(safeCalRow),
                           static_cast<uint16_t>(innerLoopTail_ * sizeof(XType) / BLOCK_SIZE),
                           static_cast<uint16_t>((this->sizeH_ - innerLoopTail_) * sizeof(XType) / BLOCK_SIZE), 0};
      splitCopyoutParams = {static_cast<uint16_t>(safeCalRow),
                            static_cast<uint16_t>(innerLoopTail_ * sizeof(int8_t) / BLOCK_SIZE), 0,
                            static_cast<uint16_t>((this->sizeH_ - innerLoopTail_) * sizeof(int8_t) / BLOCK_SIZE)};

      for (uint32_t rowIndex = 0; rowIndex < calRow; rowIndex += safeCalRow) {
        uint64_t tailOffsetBase = offsetBase + static_cast<uint64_t>(this->innerLoopTimes_) * calCol +
                                  static_cast<uint64_t>(rowIndex) * this->sizeH_;
        CopyIn(tailOffsetBase, splitCopyinParams);
        ComputeInnerTail(safeCalRow, this->innerLoopTail_);
        CopyOut(tailOffsetBase, splitCopyoutParams);
      }
    }

    safeCalRow = ((this->sizeH_ - calCol) * sizeof(XType) / BLOCK_SIZE > UINT16_MAX) ? 1 : calRow;
    // Copy data: copy 8 rows at once, starting at innerOffsetBase with stride sizeH_ - calCol, count calCol
    splitCopyinParams = {static_cast<uint16_t>(safeCalRow), static_cast<uint16_t>(calCol * sizeof(XType) / BLOCK_SIZE),
                         static_cast<uint16_t>((this->sizeH_ - calCol) * sizeof(XType) / BLOCK_SIZE), 0};
    splitCopyoutParams = {static_cast<uint16_t>(safeCalRow),
                          static_cast<uint16_t>(calCol * sizeof(int8_t) / BLOCK_SIZE), 0,
                          static_cast<uint16_t>((this->sizeH_ - calCol) * sizeof(int8_t) / BLOCK_SIZE)};
    AscendC::LocalTensor<float> scaleLocal = this->scaleQueue_.template DeQue<float>();
    // Quantize computation
    for (uint32_t innerLoopIndex = 0; innerLoopIndex < this->innerLoopTimes_; innerLoopIndex++) {
      for (uint32_t rowIndex = 0; rowIndex < calRow; rowIndex += safeCalRow) {
        uint64_t quantOffsetBase =
          offsetBase + static_cast<uint64_t>(innerLoopIndex) * calCol + static_cast<uint64_t>(rowIndex) * this->sizeH_;
        CopyIn(quantOffsetBase, splitCopyinParams);
        QuantCompute(scaleLocal, safeCalRow, calCol, rowIndex);
        CopyOut(quantOffsetBase, splitCopyoutParams);
      }
    }
    CopyScalesOut(scaleLocal, loopIndex, calRow);
  }

  __aicore__ inline void ProcessSymmetrical() {
    // Loop over each batch, 8 rows per batch
    for (uint64_t i = 0; i < this->loopCount_; i++) {
      uint64_t offsetBase = i * static_cast<uint64_t>(this->numCopyRow_) * this->sizeH_;
      Compute(offsetBase, i, this->numCopyRow_, innerLoopEle_);
    }
  }

  __aicore__ inline void ProcessSymmetricalTail() {
    // Compute the tail rows
    if (this->isTailLoop_) {
      uint64_t offsetBase = this->loopCount_ * static_cast<uint64_t>(this->numCopyRow_) * this->sizeH_;
      Compute(offsetBase, this->loopCount_, this->numLastTailRow_, innerLoopEle_);
    }
  }

 public:
  uint32_t innerLoopEle_;    // Column split width
  uint32_t innerLoopTimes_;  // Number of column split iterations
  uint32_t innerLoopTail_;   // Column tail size per iteration
};
#endif
}  // namespace DynamicQuantNDOpt
#endif  // DYNAMIC_QUANT_UNALIGN_LARGE_310P_H
