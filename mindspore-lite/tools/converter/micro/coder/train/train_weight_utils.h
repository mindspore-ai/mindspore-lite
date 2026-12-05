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
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAIN_WEIGHT_UTILS_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAIN_WEIGHT_UTILS_H_

#include <cstddef>
#include <map>
#include <string>
#include "src/tensor.h"

namespace mindspore::lite::micro {
constexpr auto kWeightSuffixName = "_const";

inline size_t TrainWeightAlignedOffset(size_t offset) {
  constexpr size_t kTrainWeightBufferAlignment = 4;
  return (offset + kTrainWeightBufferAlignment - 1) / kTrainWeightBufferAlignment * kTrainWeightBufferAlignment;
}

inline bool IsTrainWeightTensor(const std::string &name, Tensor *tensor,
                                const std::map<Tensor *, std::string> &tensors_map) {
  if (tensor == nullptr || tensor->data() == nullptr) {
    return false;
  }
  if (tensor->category() != lite::Category::CONST_TENSOR && tensor->category() != lite::Category::CONST_SCALAR) {
    return false;
  }
  auto tensor_iter = tensors_map.find(tensor);
  return tensor_iter != tensors_map.end() && name == tensor_iter->second + kWeightSuffixName;
}

inline size_t TrainWeightBufferSize(const std::map<std::string, Tensor *> &saved_weights,
                                    const std::map<Tensor *, std::string> &tensors_map) {
  size_t offset = 0;
  for (const auto &item : saved_weights) {
    if (!IsTrainWeightTensor(item.first, item.second, tensors_map)) {
      continue;
    }
    offset = TrainWeightAlignedOffset(offset);
    offset += item.second->Size();
  }
  return TrainWeightAlignedOffset(offset);
}
}  // namespace mindspore::lite::micro
#endif
