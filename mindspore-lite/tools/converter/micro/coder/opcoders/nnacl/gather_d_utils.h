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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_GATHER_D_UTILS_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_GATHER_D_UTILS_H_

#include <vector>
#include "coder/opcoders/op_coder.h"

namespace mindspore::lite::micro::nnacl {
inline int ValidateGatherD(const Tensor *axis_tensor, const Tensor *index_tensor, const std::vector<int> &in_shape,
                           const std::vector<int> &out_shape, int *axis) {
  const int ndim = static_cast<int>(in_shape.size());
  MS_CHECK_TRUE_MSG(axis_tensor->IsConst() && axis_tensor->data() != nullptr && axis_tensor->ElementsNum() == 1,
                    RET_ERROR, "GatherD axis tensor must be a const scalar");
  int64_t axis_val = 0;
  if (axis_tensor->data_type() == kNumberTypeInt32 || axis_tensor->data_type() == kNumberTypeInt) {
    axis_val = *static_cast<const int32_t *>(axis_tensor->data());
  } else if (axis_tensor->data_type() == kNumberTypeInt64) {
    axis_val = *static_cast<const int64_t *>(axis_tensor->data());
  } else {
    MS_LOG(ERROR) << "GatherD unsupported axis data type: " << axis_tensor->data_type();
    return RET_ERROR;
  }
  if (axis_val < 0) {
    axis_val += ndim;
  }
  MS_CHECK_TRUE_MSG(axis_val >= 0 && axis_val < ndim, RET_ERROR, "GatherD axis out of range");
  *axis = static_cast<int>(axis_val);

  for (int i = 0; i < ndim; ++i) {
    MS_CHECK_TRUE_MSG(i == *axis || out_shape[i] <= in_shape[i], RET_ERROR, "GatherD non-axis dimension too large");
  }
  // Execute has no error return in inference mode. Reject indices we cannot validate at conversion time.
  MS_CHECK_TRUE_MSG(index_tensor->IsConst() && index_tensor->data() != nullptr, RET_ERROR,
                    "GatherD requires constant indices");
  const int64_t limit = in_shape[*axis];
  const auto *data = index_tensor->data();
  for (int i = 0; i < index_tensor->ElementsNum(); ++i) {
    const int64_t index = index_tensor->data_type() == kNumberTypeInt64 ? static_cast<const int64_t *>(data)[i]
                                                                        : static_cast<const int32_t *>(data)[i];
    MS_CHECK_TRUE_MSG(index >= -limit && index < limit, RET_ERROR, "GatherD index out of range");
  }
  return RET_OK;
}
}  // namespace mindspore::lite::micro::nnacl
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_GATHER_D_UTILS_H_
