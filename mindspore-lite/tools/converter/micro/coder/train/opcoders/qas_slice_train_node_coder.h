/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_QAS_SLICE_TRAIN_NODE_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_QAS_SLICE_TRAIN_NODE_CODER_H_

#include "tools/converter/micro/coder/train/train_node_coder.h"

namespace mindspore::lite::micro {
// QAS(qas_int8) backward coders for the slice family. The forward tensors are
// INT8 (quantized chain); gradients stay FP32-stored (grad_tensor_resolver), so
// the emitted scatter kernels are the same FP32 ones the FP32 coders use — a
// slice only moves gradient values, and kSelfInferOps keeps dy/dx on one
// quantization grid, so no requant is needed. Only validation differs: INT8
// forward tensors, element-count-based gradient sizes and an explicit
// conversion-time rejection of FP32 island slices (missing enable_all_ops).
class QasStridedSliceTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};

class QasSliceTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_QAS_SLICE_TRAIN_NODE_CODER_H_
