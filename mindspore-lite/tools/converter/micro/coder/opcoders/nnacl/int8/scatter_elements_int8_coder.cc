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

#include "coder/opcoders/nnacl/int8/scatter_elements_int8_coder.h"
#include <cmath>
#include <string>
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "nnacl_c/int8/scatter_elements_int8.h"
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

int GetPerLayerQuantArg(const Tensor *tensor, QuantArg *quant_arg, const std::string &tensor_name) {
  MS_CHECK_PTR(tensor);
  MS_CHECK_PTR(quant_arg);
  const auto &quant_params = tensor->quant_params();
  MS_CHECK_TRUE_MSG(quant_params.size() == 1, RET_NOT_SUPPORT,
                    "ScatterElements only supports per-layer quantization for " + tensor_name + ".");
  const auto &quant_param = quant_params.front();
  MS_CHECK_TRUE_MSG(std::isfinite(quant_param.scale) && quant_param.scale > 0.0, RET_ERROR,
                    "ScatterElements has invalid quantization scale for " + tensor_name + ".");
  MS_CHECK_TRUE_MSG(quant_param.zeroPoint >= INT8_MIN && quant_param.zeroPoint <= INT8_MAX, RET_ERROR,
                    "ScatterElements has invalid int8 zero point for " + tensor_name + ".");
  quant_arg->scale_ = static_cast<float>(quant_param.scale);
  quant_arg->zp_ = quant_param.zeroPoint;
  return RET_OK;
}
}  // namespace

int ScatterElementsInt8Coder::Prepare(CoderContext *const context) {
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
  MS_CHECK_TRUE_MSG(data->data_type() == kNumberTypeInt8 && updates->data_type() == kNumberTypeInt8 &&
                      output->data_type() == kNumberTypeInt8,
                    RET_NOT_SUPPORT, "ScatterElements INT8 coder requires int8 data, updates, and output.");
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
  MS_CHECK_RET_CODE(GetPerLayerQuantArg(data, &data_quant_, "data"), "Get data quantization parameter failed.");
  MS_CHECK_RET_CODE(GetPerLayerQuantArg(updates, &updates_quant_, "updates"),
                    "Get updates quantization parameter failed.");
  MS_CHECK_RET_CODE(GetPerLayerQuantArg(output, &output_quant_, "output"), "Get output quantization parameter failed.");
  return RET_OK;
}

int ScatterElementsInt8Coder::DoCode(CoderContext *const context) {
  auto *data = input_tensors_.at(0);
  auto *indices = input_tensors_.at(1);
  auto *updates = input_tensors_.at(2);
  auto *output = output_tensors_.front();
  Collect(context, {"nnacl_c/int8/scatter_elements_int8.h"}, {"scatter_elements_int8.c"});

  NNaclInt8Serializer code;
  const auto &data_shape = data->shape();
  const auto &indices_shape = indices->shape();
  code.CodeArray("scatter_data_shape", data_shape.data(), data_shape.size(), true);
  code.CodeArray("scatter_indices_shape", indices_shape.data(), indices_shape.size(), true);
  code.CodeBaseStruct<false>("QuantArg", "scatter_data_quant", data_quant_.scale_, data_quant_.zp_);
  code.CodeBaseStruct<false>("QuantArg", "scatter_updates_quant", updates_quant_.scale_, updates_quant_.zp_);
  code.CodeBaseStruct<false>("QuantArg", "scatter_output_quant", output_quant_.scale_, output_quant_.zp_);
  const char *function_name =
    indices->data_type() == kNumberTypeInt32 ? "ScatterElementsInt8Int32" : "ScatterElementsInt8Int64";
  code << "  if (" << function_name << "((const int8_t *)" << allocator_->GetRuntimeAddr(data, true) << ", "
       << (indices->data_type() == kNumberTypeInt32 ? "(const int32_t *)" : "(const int64_t *)")
       << allocator_->GetRuntimeAddr(indices, true) << ", (const int8_t *)" << allocator_->GetRuntimeAddr(updates, true)
       << ", (int8_t *)" << allocator_->GetRuntimeAddr(output, true) << ", scatter_data_shape, scatter_indices_shape, "
       << data_shape.size() << ", " << axis_
       << ", scatter_data_quant, scatter_updates_quant, scatter_output_quant) != NNACL_OK) {\n"
       << "    return;\n"
       << "  }\n";
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kRiscV, kNumberTypeInt8, PrimitiveType_ScatterElements, CPUOpCoderCreator<ScatterElementsInt8Coder>)
REG_OPERATOR_CODER(kX86, kNumberTypeInt8, PrimitiveType_ScatterElements, CPUOpCoderCreator<ScatterElementsInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
