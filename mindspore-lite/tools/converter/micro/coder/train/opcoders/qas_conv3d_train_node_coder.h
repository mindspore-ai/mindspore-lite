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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_QAS_CONV3D_TRAIN_NODE_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_QAS_CONV3D_TRAIN_NODE_CODER_H_

#include "tools/converter/micro/coder/train/train_node_coder.h"

namespace mindspore::lite::micro {
// QAS (qas_int8) backward coder for the built-in custom Conv3D operator. The forward runs
// Conv3DBaseInt8/Conv3DBaseInt8Ndhw on the int8 chain; this coder emits one Conv3DGradInt8
// call with the baked per-tensor effective_scale = s_in * s_w / s_out (weight quantization
// is per-tensor because the forward kernel consumes a single weight scale).
class QasConv3DTrainNodeCoder final : public TrainNodeCoder {
 public:
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};
}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_QAS_CONV3D_TRAIN_NODE_CODER_H_
