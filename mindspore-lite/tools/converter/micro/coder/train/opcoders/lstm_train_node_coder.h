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

#ifndef TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_LSTM_TRAIN_NODE_CODER_H
#define TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_LSTM_TRAIN_NODE_CODER_H

#include "tools/converter/micro/coder/train/train_node_coder.h"

namespace mindspore::lite::micro {
// FP32 single-layer unidirectional LSTM backward (BPTT). The forward recurrence
// is recomputed inside the emitted kernel from the retained inputs, so no
// forward output has to be kept alive. See docs/backward-contract.md of the
// training unit for the gradient contract.
class LSTMTrainNodeCoder final : public TrainNodeCoder {
 public:
  int QueryScratchBytes(const TrainNodeScratchQueryContext &context, size_t *bytes) const override;
  int Prepare(const TrainNodeCodegenContext &context) const override;
  int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const override;
};
}  // namespace mindspore::lite::micro
#endif  // TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_LSTM_TRAIN_NODE_CODER_H
