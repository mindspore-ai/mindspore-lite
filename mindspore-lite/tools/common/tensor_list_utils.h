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
#ifndef MINDSPORE_LITE_TOOLS_COMMON_TENSOR_LIST_UTILS_H_
#define MINDSPORE_LITE_TOOLS_COMMON_TENSOR_LIST_UTILS_H_

#include <cstdint>
#include <vector>
#include "include/securec.h"

namespace mindspore {
namespace lite {
// Copies the serialized int payload of a tensorlist into dst and resizes dst to the number of whole
// ints in src. Returns false when the secure copy fails, so callers do not decode stale contents.
inline bool CopyTensorListData(const std::vector<uint8_t> &src, std::vector<int> *dst) {
  if (dst == nullptr) {
    return false;
  }
  dst->resize(src.size() / sizeof(int));
  if (dst->empty()) {
    return true;
  }
  auto copy_bytes = dst->size() * sizeof(int);
  return memcpy_s(dst->data(), copy_bytes, src.data(), copy_bytes) == EOK;
}
}  // namespace lite
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TOOLS_COMMON_TENSOR_LIST_UTILS_H_
