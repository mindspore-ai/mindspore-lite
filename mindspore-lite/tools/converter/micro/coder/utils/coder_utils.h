/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_UTILS_CODER_UTILS_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_UTILS_CODER_UTILS_H_

#include <set>
#include <limits>
#include <vector>
#include <memory>
#include <string>
#include "include/errorcode.h"
#include "include/securec.h"
#include "src/tensor.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/utils/common.h"

namespace mindspore::lite::micro {
bool CheckConstantTensor(const Tensor *const tensor);

std::vector<std::string> AddDumpDataInfo(const std::vector<std::string> &blocks,
                                         const std::vector<std::unique_ptr<OperatorCoder>> &opcoders);

void PrintTensorData(const lite::Tensor *tensor, std::ofstream &ofs);

template <typename T>
std::string ArrayToString(std::vector<T> array) {
  std::string result;
  std::for_each(array.begin(), array.end(), [&result](const T &t) { result += std::to_string(t) + ", "; });
  return "{" + result + "}";
}

std::string AccumulateShape(const std::vector<std::string> &shape_template, size_t start_index, size_t end_index);

inline bool IsNoopTransposePerm(const std::vector<int> &shape, const int *perm_data, int perm_size) {
  if (perm_data == nullptr || perm_size != static_cast<int>(shape.size())) {
    return false;
  }
  std::vector<bool> visited(shape.size(), false);
  int last = -1;
  for (int i = 0; i < perm_size; ++i) {
    const int axis = perm_data[i];
    if (axis < 0 || axis >= perm_size || visited[axis] || shape[axis] <= 0) {
      return false;
    }
    visited[axis] = true;
    if (shape[axis] == 1) {
      continue;
    }
    if (axis < last) {
      return false;
    }
    last = axis;
  }
  return true;
}

inline bool QuantParamsCompatible(const Tensor *input, const Tensor *output) {
  if (input == nullptr || output == nullptr || input->data_type() != output->data_type()) {
    return false;
  }
  const auto &in = input->quant_params();
  const auto &out = output->quant_params();
  if (in.size() != out.size()) {
    return false;
  }
  for (size_t i = 0; i < in.size(); ++i) {
    if (in[i].scale != out[i].scale || in[i].zeroPoint != out[i].zeroPoint) {
      return false;
    }
  }
  return true;
}

inline bool CanSkipTranspose(const std::vector<Tensor *> &inputs, const Tensor *output) {
  constexpr size_t kTransposeInputs = 2;
  if (inputs.size() != kTransposeInputs || inputs.front() == nullptr || inputs.at(1) == nullptr ||
      inputs.at(1)->data() == nullptr || inputs.at(1)->data_type() != kNumberTypeInt32 || output == nullptr) {
    return false;
  }
  return IsNoopTransposePerm(inputs.front()->shape(), static_cast<const int *>(inputs.at(1)->data()),
                             inputs.at(1)->ElementsNum()) &&
         QuantParamsCompatible(inputs.front(), output);
}

std::string GetTensorAddr(lite::Tensor *tensor, bool is_const, DynamicMemManager *dynamic_mem_manager,
                          MemoryAllocator *allocator);
}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_UTILS_CODER_UTILS_H_
