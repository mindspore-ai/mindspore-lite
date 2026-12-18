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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAIN_NODE_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAIN_NODE_CODER_H_

#include <cstddef>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/context.h"
#include "tools/converter/micro/coder/train/training_address_resolver.h"

namespace mindspore::lite::micro {
struct TrainNodeScratchQueryContext {
  const TrainNode &node;
  const TrainingGraph &graph;
  const MicroTrainParam &train_param;
};

struct TrainNodeCodegenContext {
  const TrainNode &node;
  const TrainingGraph &graph;
  const TrainingGraphMemoryPlan &memory_plan;
  const TrainingAddressResolver &addresses;
  const MicroTrainParam &train_param;
};

class TrainNodeCoder {
 public:
  virtual ~TrainNodeCoder() = default;
  virtual int QueryScratchBytes(const TrainNodeScratchQueryContext &context, size_t *bytes) const {
    (void)context;
    if (bytes == nullptr) {
      return RET_NULL_PTR;
    }
    *bytes = 0;
    return RET_OK;
  }
  virtual int Prepare(const TrainNodeCodegenContext &context) const = 0;
  virtual int DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const = 0;
};

}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAIN_NODE_CODER_H_
