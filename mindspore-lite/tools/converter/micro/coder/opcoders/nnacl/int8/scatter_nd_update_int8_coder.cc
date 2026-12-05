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

#include "coder/opcoders/nnacl/int8/scatter_nd_update_int8_coder.h"
#include <cmath>
#include <string>
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "nnacl_c/int8/scatter_nd_update_int8.h"

using mindspore::schema::PrimitiveType_ScatterNdUpdate;

namespace mindspore::lite::micro::nnacl {
namespace {
int ValidateShapes(const std::vector<int> &data_shape, const std::vector<int> &indices_shape,
                   const std::vector<int> &updates_shape, const std::vector<int> &output_shape) {
  MS_CHECK_TRUE_MSG(!data_shape.empty() && data_shape.size() <= MAX_SHAPE_SIZE, RET_ERROR,
                    "ScatterND data rank is invalid.");
  MS_CHECK_TRUE_MSG(!indices_shape.empty() && indices_shape.size() <= MAX_SHAPE_SIZE, RET_ERROR,
                    "ScatterND indices rank is invalid.");
  MS_CHECK_TRUE_MSG(updates_shape.size() <= MAX_SHAPE_SIZE, RET_ERROR, "ScatterND updates rank is invalid.");
  MS_CHECK_TRUE_MSG(output_shape == data_shape, RET_ERROR, "ScatterND output shape must equal data shape.");
  for (int dim : data_shape) {
    MS_CHECK_TRUE_MSG(dim >= 0, RET_ERROR, "ScatterND does not support dynamic data shape.");
  }
  for (int dim : indices_shape) {
    MS_CHECK_TRUE_MSG(dim >= 0, RET_ERROR, "ScatterND does not support dynamic indices shape.");
  }
  for (int dim : updates_shape) {
    MS_CHECK_TRUE_MSG(dim >= 0, RET_ERROR, "ScatterND does not support dynamic updates shape.");
  }
  const int index_depth = indices_shape.back();
  MS_CHECK_TRUE_MSG(index_depth > 0 && index_depth <= static_cast<int>(data_shape.size()), RET_ERROR,
                    "ScatterND index depth is invalid.");
  const size_t expected_updates_rank = indices_shape.size() - 1 + data_shape.size() - index_depth;
  MS_CHECK_TRUE_MSG(updates_shape.size() == expected_updates_rank, RET_ERROR, "ScatterND updates rank is invalid.");
  for (size_t i = 0; i + 1 < indices_shape.size(); ++i) {
    MS_CHECK_TRUE_MSG(updates_shape[i] == indices_shape[i], RET_ERROR, "ScatterND updates prefix shape is invalid.");
  }
  for (size_t i = static_cast<size_t>(index_depth); i < data_shape.size(); ++i) {
    const size_t updates_dim = indices_shape.size() - 1 + i - index_depth;
    MS_CHECK_TRUE_MSG(updates_shape[updates_dim] == data_shape[i], RET_ERROR,
                      "ScatterND updates slice shape is invalid.");
  }
  return RET_OK;
}

template <typename T>
int CheckConstantIndices(const Tensor *indices, const std::vector<int> &data_shape) {
  auto *indices_data = static_cast<const T *>(indices->data());
  MS_CHECK_PTR(indices_data);
  const int index_depth = indices->shape().back();
  const int num_units = indices->ElementsNum() / index_depth;
  for (int i = 0; i < num_units; ++i) {
    for (int dim = 0; dim < index_depth; ++dim) {
      const int64_t coordinate = static_cast<int64_t>(indices_data[i * index_depth + dim]);
      const int dim_size = data_shape[dim];
      if (coordinate < -dim_size || coordinate >= dim_size) {
        MS_LOG(ERROR) << "ScatterND constant index " << coordinate << " at tuple " << i << ", dimension " << dim
                      << " is out of range [" << (-dim_size) << ", " << (dim_size - 1) << "].";
        return RET_ERROR;
      }
    }
  }
  return RET_OK;
}

int GetPerLayerQuantArg(const Tensor *tensor, QuantArg *quant_arg, const std::string &tensor_name) {
  MS_CHECK_PTR(tensor);
  MS_CHECK_PTR(quant_arg);
  const auto &quant_params = tensor->quant_params();
  MS_CHECK_TRUE_MSG(quant_params.size() == 1, RET_NOT_SUPPORT,
                    "ScatterND only supports per-layer quantization for " + tensor_name + ".");
  const auto &quant_param = quant_params.front();
  MS_CHECK_TRUE_MSG(std::isfinite(quant_param.scale) && quant_param.scale > 0.0, RET_ERROR,
                    "ScatterND has invalid quantization scale for " + tensor_name + ".");
  MS_CHECK_TRUE_MSG(quant_param.zeroPoint >= INT8_MIN && quant_param.zeroPoint <= INT8_MAX, RET_ERROR,
                    "ScatterND has invalid int8 zero point for " + tensor_name + ".");
  quant_arg->scale_ = static_cast<float>(quant_param.scale);
  quant_arg->zp_ = quant_param.zeroPoint;
  return RET_OK;
}
}  // namespace

int ScatterNDUpdateInt8Coder::Prepare(CoderContext *const context) {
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
                    RET_NOT_SUPPORT, "ScatterND INT8 coder requires int8 data, updates, and output.");
  MS_CHECK_TRUE_MSG(indices->data_type() == kNumberTypeInt32 || indices->data_type() == kNumberTypeInt64,
                    RET_NOT_SUPPORT, "ScatterND indices must be int32 or int64.");
  MS_CHECK_RET_CODE(ValidateShapes(data->shape(), indices->shape(), updates->shape(), output->shape()),
                    "ScatterND shape validation failed.");
  if (indices->IsConst()) {
    int ret = indices->data_type() == kNumberTypeInt32 ? CheckConstantIndices<int32_t>(indices, data->shape())
                                                       : CheckConstantIndices<int64_t>(indices, data->shape());
    MS_CHECK_TRUE_RET(ret == RET_OK, ret);
  }
  MS_CHECK_RET_CODE(GetPerLayerQuantArg(data, &data_quant_, "data"), "Get data quantization parameter failed.");
  MS_CHECK_RET_CODE(GetPerLayerQuantArg(updates, &updates_quant_, "updates"),
                    "Get updates quantization parameter failed.");
  MS_CHECK_RET_CODE(GetPerLayerQuantArg(output, &output_quant_, "output"), "Get output quantization parameter failed.");
  return RET_OK;
}

int ScatterNDUpdateInt8Coder::DoCode(CoderContext *const context) {
  auto *data = input_tensors_.at(0);
  auto *indices = input_tensors_.at(1);
  auto *updates = input_tensors_.at(2);
  auto *output = output_tensors_.front();
  Collect(context, {"nnacl_c/int8/scatter_nd_update_int8.h"}, {"scatter_nd_update_int8.c"});

  NNaclInt8Serializer code;
  const std::string suffix = std::to_string(node_index());
  const std::string data_shape_name = "scatter_nd_data_shape_" + suffix;
  const std::string indices_shape_name = "scatter_nd_indices_shape_" + suffix;
  const std::string updates_shape_name = "scatter_nd_updates_shape_" + suffix;
  const std::string data_quant_name = "scatter_nd_data_quant_" + suffix;
  const std::string updates_quant_name = "scatter_nd_updates_quant_" + suffix;
  const std::string output_quant_name = "scatter_nd_output_quant_" + suffix;
  code.CodeArray(data_shape_name, data->shape().data(), data->shape().size(), true);
  code.CodeArray(indices_shape_name, indices->shape().data(), indices->shape().size(), true);
  code.CodeArray(updates_shape_name, updates->shape().data(), updates->shape().size(), true);
  code.CodeBaseStruct<false>("QuantArg", data_quant_name, data_quant_.scale_, data_quant_.zp_);
  code.CodeBaseStruct<false>("QuantArg", updates_quant_name, updates_quant_.scale_, updates_quant_.zp_);
  code.CodeBaseStruct<false>("QuantArg", output_quant_name, output_quant_.scale_, output_quant_.zp_);
  const char *function_name =
    indices->data_type() == kNumberTypeInt32 ? "ScatterNDUpdateInt8Int32" : "ScatterNDUpdateInt8Int64";
  code << "  if (" << function_name << "((const int8_t *)" << allocator_->GetRuntimeAddr(data, true) << ", "
       << (indices->data_type() == kNumberTypeInt32 ? "(const int32_t *)" : "(const int64_t *)")
       << allocator_->GetRuntimeAddr(indices, true) << ", (const int8_t *)" << allocator_->GetRuntimeAddr(updates, true)
       << ", (int8_t *)" << allocator_->GetRuntimeAddr(output, true) << ", " << data_shape_name << ", "
       << data->shape().size() << ", " << indices_shape_name << ", " << indices->shape().size() << ", "
       << updates_shape_name << ", " << updates->shape().size() << ", " << data_quant_name << ", " << updates_quant_name
       << ", " << output_quant_name << ") != NNACL_OK) {\n"
       << "    return;\n"
       << "  }\n";
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kRiscV, kNumberTypeInt8, PrimitiveType_ScatterNdUpdate, CPUOpCoderCreator<ScatterNDUpdateInt8Coder>)
REG_OPERATOR_CODER(kX86, kNumberTypeInt8, PrimitiveType_ScatterNdUpdate, CPUOpCoderCreator<ScatterNDUpdateInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
