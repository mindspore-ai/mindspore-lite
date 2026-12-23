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
#ifndef DYNAMIC_QUANT_UNALIGN_310P_H
#define DYNAMIC_QUANT_UNALIGN_310P_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir): AscendC op headers are included relative to the op directory
#include "dynamic_quant_align_310p.h"  // NOLINT(build/include_subdir): AscendC op headers are included relative to the op directory

namespace DynamicQuantNDOpt {

#if __CCE_AICORE__ < 220
template <typename XType>
class DynamicQuantUnalign310P : public DynamicQuantAlign310p<XType> {
 public:
  __aicore__ inline DynamicQuantUnalign310P() {}

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR scale, GM_ADDR offset,
                              const DynamicQuantTilingData *__restrict tilingData) {
    this->InitParams(tilingData, offset);
    this->InitBuffer(x, y, scale);
    this->InitQueue();
  }
  __aicore__ inline void Process() {
    this->ProcessWithHeadDoublePipLineForAlign();
    ProcessWithTailCopyInForUnalign();
    this->ProcessWithHeadLastComputeAndCopyOutForAlign();
    ProcessWithTailComputeAndCopyOutForUnalign();
  }

  __aicore__ inline void CopyOutUnalign(uint64_t progress, uint32_t calCount) {
    // deque output tensor from VECOUT queue
    AscendC::LocalTensor<int8_t> outLocal = this->outQueue_.template DeQue<int8_t>();
    AscendC::LocalTensor<float> scaleLocal = this->scaleQueue_.template DeQue<float>();
    // copy progress_th tile from local tensor to global tensor
    DataCopy(this->outGm_[progress * this->lenCopyRow_], outLocal, calCount);
    uint32_t realNumRowAlign = (calCount / this->sizeH_ + DYNAMIC_QUANT_ALIGN_NUM_SCALE - 1) /
                               DYNAMIC_QUANT_ALIGN_NUM_SCALE * DYNAMIC_QUANT_ALIGN_NUM_SCALE;
    DataCopy(this->scaleGm_[progress * this->numCopyRow_], scaleLocal, realNumRowAlign);
    // free output tensor for reuse
    this->outQueue_.FreeTensor(outLocal);
    this->scaleQueue_.FreeTensor(scaleLocal);
  }

  __aicore__ inline void ProcessWithTailCopyInForUnalign() {
    if (this->isTailLoop_) {
      this->CopyIn(this->loopCount_, this->lenLastTail_);
    }
  }

  __aicore__ inline void ProcessWithTailComputeAndCopyOutForUnalign() {
    if (this->isTailLoop_) {
      this->Compute(this->numLastTailRow_, this->sizeH_);
      CopyOutUnalign(this->loopCount_, this->lenLastTail_);
    }
  }
};
#endif
}  // namespace DynamicQuantNDOpt

#endif  // DYNAMIC_QUANT_UNALIGN_310P_H
