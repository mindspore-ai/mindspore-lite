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

#include "coder/opcoders/nnacl/fp32/scatter_elements_fp32_coder.h"
#include <string>
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "nnacl_c/fp32/scatter_elements_fp32.h"
#include "nnacl_c/scatter_elements_parameter.h"

using mindspore::schema::PrimitiveType_ScatterElements;

namespace mindspore::lite::micro::nnacl {
namespace {
template <typename T>
int CheckConstantIndices(const Tensor *indices, int axis_size) {
  auto *indices_data = static_cast<const T *>(indices->data());
  MS_CHECK_PTR(indices_data);
  for (int i = 0; i < indices->ElementsNum(); ++i) {
    const int64_t index = static_cast<int64_t>(indices_data[i]);
    if (index < -axis_size || index >= axis_size) {
      MS_LOG(ERROR) << "ScatterElements constant index " << index << " at position " << i << " is out of range ["
                    << (-axis_size) << ", " << (axis_size - 1) << "].";
      return RET_ERROR;
    }
  }
  return RET_OK;
}
}  // namespace

int ScatterElementsFP32Coder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_RET(input_tensors_.size() == C3NUM, RET_ERROR);
  MS_CHECK_TRUE_RET(output_tensors_.size() == C1NUM, RET_ERROR);
  MS_CHECK_PTR(parameter_);
  for (auto *tensor : input_tensors_) {
    MS_CHECK_PTR(tensor);
  }
  MS_CHECK_PTR(output_tensors_.front());

  auto *data = input_tensors_.at(0);
  auto *indices = input_tensors_.at(1);
  auto *updates = input_tensors_.at(2);
  auto *output = output_tensors_.front();
  MS_CHECK_TRUE_MSG(data->data_type() == kNumberTypeFloat32 && updates->data_type() == kNumberTypeFloat32 &&
                      output->data_type() == kNumberTypeFloat32,
                    RET_NOT_SUPPORT, "ScatterElements currently only supports FP32 data and updates.");
  MS_CHECK_TRUE_MSG(indices->data_type() == kNumberTypeInt32 || indices->data_type() == kNumberTypeInt64,
                    RET_NOT_SUPPORT, "ScatterElements indices must be int32 or int64.");

  const auto &data_shape = data->shape();
  const auto &indices_shape = indices->shape();
  const auto &updates_shape = updates->shape();
  MS_CHECK_TRUE_MSG(!data_shape.empty() && data_shape.size() <= MAX_SHAPE_SIZE, RET_ERROR,
                    "ScatterElements data rank is invalid.");
  MS_CHECK_TRUE_MSG(indices_shape.size() == data_shape.size() && updates_shape == indices_shape, RET_ERROR,
                    "ScatterElements indices and updates must have the same rank and shape.");
  MS_CHECK_TRUE_MSG(output->shape() == data_shape, RET_ERROR, "ScatterElements output shape must equal data shape.");

  auto *param = reinterpret_cast<ScatterElementsParameter *>(parameter_);
  axis_ = param->axis_ < 0 ? param->axis_ + static_cast<int>(data_shape.size()) : param->axis_;
  MS_CHECK_TRUE_MSG(axis_ >= 0 && axis_ < static_cast<int>(data_shape.size()), RET_ERROR,
                    "ScatterElements axis is out of range.");
  for (size_t i = 0; i < data_shape.size(); ++i) {
    MS_CHECK_TRUE_MSG(data_shape[i] >= 0 && indices_shape[i] >= 0, RET_ERROR,
                      "ScatterElements does not support dynamic shapes.");
    MS_CHECK_TRUE_MSG(static_cast<int>(i) == axis_ || indices_shape[i] <= data_shape[i], RET_ERROR,
                      "ScatterElements indices shape exceeds data shape outside the scatter axis.");
  }
  if (indices->IsConst()) {
    const int axis_size = data_shape.at(axis_);
    int ret = indices->data_type() == kNumberTypeInt32 ? CheckConstantIndices<int32_t>(indices, axis_size)
                                                       : CheckConstantIndices<int64_t>(indices, axis_size);
    MS_CHECK_TRUE_RET(ret == RET_OK, ret);
  }
  return RET_OK;
}

int ScatterElementsFP32Coder::DoCode(CoderContext *const context) {
  auto *data = input_tensors_.at(0);
  auto *indices = input_tensors_.at(1);
  auto *updates = input_tensors_.at(2);
  auto *output = output_tensors_.front();
  Collect(context, {"nnacl_c/fp32/scatter_elements_fp32.h"}, {"scatter_elements_fp32.c"});

  NNaclFp32Serializer code;
  const auto &data_shape = data->shape();
  const auto &indices_shape = indices->shape();
  code.CodeArray("scatter_data_shape", data_shape.data(), data_shape.size(), true);
  code.CodeArray("scatter_indices_shape", indices_shape.data(), indices_shape.size(), true);
  const char *function_name =
    indices->data_type() == kNumberTypeInt32 ? "ScatterElementsFp32Int32" : "ScatterElementsFp32Int64";
  code << "  if (" << function_name << "((const float *)" << allocator_->GetRuntimeAddr(data, true) << ", "
       << (indices->data_type() == kNumberTypeInt32 ? "(const int32_t *)" : "(const int64_t *)")
       << allocator_->GetRuntimeAddr(indices, true) << ", (const float *)" << allocator_->GetRuntimeAddr(updates, true)
       << ", (float *)" << allocator_->GetRuntimeAddr(output, true) << ", scatter_data_shape, scatter_indices_shape, "
       << data_shape.size() << ", " << axis_ << ") != NNACL_OK) {\n"
       << "    return;\n"
       << "  }\n";
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kRiscV, kNumberTypeFloat32, PrimitiveType_ScatterElements,
                   CPUOpCoderCreator<ScatterElementsFP32Coder>)
REG_OPERATOR_CODER(kX86, kNumberTypeFloat32, PrimitiveType_ScatterElements, CPUOpCoderCreator<ScatterElementsFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
