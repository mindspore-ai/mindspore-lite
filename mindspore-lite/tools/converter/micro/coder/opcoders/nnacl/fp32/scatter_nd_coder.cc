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

#include "coder/opcoders/nnacl/fp32/scatter_nd_coder.h"
#include <string>
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "nnacl_c/fp32/scatter_nd_fp32.h"
#include "nnacl_c/int8/scatter_nd_int8.h"

using mindspore::schema::PrimitiveType_ScatterNd;

namespace mindspore::lite::micro::nnacl {
namespace {
int ValidateShapes(const Tensor *indices, const Tensor *updates, const Tensor *shape, const Tensor *output) {
  const auto &indices_shape = indices->shape();
  const auto &updates_shape = updates->shape();
  const auto &output_shape = output->shape();
  MS_CHECK_TRUE_MSG(indices_shape.size() >= C2NUM && indices_shape.size() <= MAX_SHAPE_SIZE, RET_ERROR,
                    "ScatterNd indices rank is invalid.");
  MS_CHECK_TRUE_MSG(!output_shape.empty() && output_shape.size() <= MAX_SHAPE_SIZE, RET_ERROR,
                    "ScatterNd output rank is invalid.");
  MS_CHECK_TRUE_MSG(updates_shape.size() <= MAX_SHAPE_SIZE, RET_ERROR, "ScatterNd updates rank is invalid.");
  for (int dim : indices_shape) {
    MS_CHECK_TRUE_MSG(dim >= 0, RET_NOT_SUPPORT, "ScatterNd requires static indices shape.");
  }
  for (int dim : updates_shape) {
    MS_CHECK_TRUE_MSG(dim >= 0, RET_NOT_SUPPORT, "ScatterNd requires static updates shape.");
  }
  for (int dim : output_shape) {
    MS_CHECK_TRUE_MSG(dim >= 0, RET_NOT_SUPPORT, "ScatterNd requires static output shape.");
  }
  const int index_depth = indices_shape.back();
  MS_CHECK_TRUE_MSG(index_depth > 0 && index_depth <= static_cast<int>(output_shape.size()), RET_ERROR,
                    "ScatterNd index depth is invalid.");
  const size_t expected_rank = indices_shape.size() - 1 + output_shape.size() - index_depth;
  MS_CHECK_TRUE_MSG(updates_shape.size() == expected_rank, RET_ERROR, "ScatterNd updates rank is invalid.");
  for (size_t i = 0; i + 1 < indices_shape.size(); ++i) {
    MS_CHECK_TRUE_MSG(updates_shape[i] == indices_shape[i], RET_ERROR, "ScatterNd updates prefix is invalid.");
  }
  for (size_t i = static_cast<size_t>(index_depth); i < output_shape.size(); ++i) {
    const size_t updates_dim = indices_shape.size() - 1 + i - index_depth;
    MS_CHECK_TRUE_MSG(updates_shape[updates_dim] == output_shape[i], RET_ERROR,
                      "ScatterNd updates slice shape is invalid.");
  }
  MS_CHECK_TRUE_MSG(shape->IsConst() && shape->data_type() == kNumberTypeInt32, RET_NOT_SUPPORT,
                    "ScatterNd requires a constant int32 shape tensor.");
  MS_CHECK_TRUE_MSG(shape->ElementsNum() == static_cast<int>(output_shape.size()), RET_ERROR,
                    "ScatterNd shape tensor rank does not match output rank.");
  auto *shape_data = static_cast<const int32_t *>(shape->data());
  MS_CHECK_PTR(shape_data);
  for (size_t i = 0; i < output_shape.size(); ++i) {
    MS_CHECK_TRUE_MSG(shape_data[i] == output_shape[i], RET_ERROR,
                      "ScatterNd shape tensor does not match inferred output shape.");
  }
  return RET_OK;
}
}  // namespace

int ScatterNDCoder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_RET(input_tensors_.size() == C3NUM, RET_ERROR);
  MS_CHECK_TRUE_RET(output_tensors_.size() == C1NUM, RET_ERROR);
  auto *indices = input_tensors_.at(0);
  auto *updates = input_tensors_.at(1);
  auto *shape = input_tensors_.at(2);
  auto *output = output_tensors_.front();
  MS_CHECK_PTR(indices);
  MS_CHECK_PTR(updates);
  MS_CHECK_PTR(shape);
  MS_CHECK_PTR(output);
  MS_CHECK_TRUE_MSG(indices->data_type() == kNumberTypeInt32, RET_NOT_SUPPORT,
                    "TFLite ScatterNd indices must be int32.");
  MS_CHECK_TRUE_MSG(updates->data_type() == output->data_type(), RET_ERROR,
                    "ScatterNd updates and output dtypes must match.");
  MS_CHECK_TRUE_MSG(updates->data_type() == kNumberTypeFloat32 || updates->data_type() == kNumberTypeInt8,
                    RET_NOT_SUPPORT, "ScatterNd only supports FP32 and INT8 updates.");
  MS_CHECK_RET_CODE(ValidateShapes(indices, updates, shape, output), "ScatterNd static shape validation failed.");
  int8_mode_ = updates->data_type() == kNumberTypeInt8;
  if (int8_mode_) {
    MS_CHECK_TRUE_MSG(!updates->quant_params().empty() && !output->quant_params().empty(), RET_ERROR,
                      "ScatterNd INT8 quant parameters are missing.");
    updates_quant_ = {static_cast<float>(updates->quant_params().front().scale),
                      updates->quant_params().front().zeroPoint};
    output_quant_ = {static_cast<float>(output->quant_params().front().scale),
                     output->quant_params().front().zeroPoint};
  }
  return RET_OK;
}

int ScatterNDCoder::DoCode(CoderContext *const context) {
  auto *indices = input_tensors_.at(0);
  auto *updates = input_tensors_.at(1);
  auto *output = output_tensors_.front();
  NNaclInt8Serializer code;
  const std::string suffix = std::to_string(node_index());
  const std::string output_shape_name = "scatter_nd_output_shape_" + suffix;
  const std::string indices_shape_name = "scatter_nd_indices_shape_" + suffix;
  const std::string updates_shape_name = "scatter_nd_updates_shape_" + suffix;
  code.CodeArray(output_shape_name, output->shape().data(), output->shape().size(), true);
  code.CodeArray(indices_shape_name, indices->shape().data(), indices->shape().size(), true);
  code.CodeArray(updates_shape_name, updates->shape().data(), updates->shape().size(), true);
  if (!int8_mode_) {
    Collect(context, {"nnacl_c/fp32/scatter_nd_fp32.h"}, {"scatter_nd_fp32.c"});
    code << "  if (ScatterNDFp32Int32((const int32_t *)" << allocator_->GetRuntimeAddr(indices, true)
         << ", (const float *)" << allocator_->GetRuntimeAddr(updates, true) << ", (float *)"
         << allocator_->GetRuntimeAddr(output, true) << ", " << output_shape_name << ", " << output->shape().size()
         << ", " << indices_shape_name << ", " << indices->shape().size() << ", " << updates_shape_name << ", "
         << updates->shape().size() << ") != NNACL_OK) {\n    return;\n  }\n";
  } else {
    Collect(context, {"nnacl_c/int8/scatter_nd_int8.h"}, {"scatter_nd_int8.c"});
    const std::string updates_quant_name = "scatter_nd_updates_quant_" + suffix;
    const std::string output_quant_name = "scatter_nd_output_quant_" + suffix;
    code.CodeStruct(updates_quant_name, updates_quant_);
    code.CodeStruct(output_quant_name, output_quant_);
    code << "  if (ScatterNDInt8Int32((const int32_t *)" << allocator_->GetRuntimeAddr(indices, true)
         << ", (const int8_t *)" << allocator_->GetRuntimeAddr(updates, true) << ", (int8_t *)"
         << allocator_->GetRuntimeAddr(output, true) << ", " << output_shape_name << ", " << output->shape().size()
         << ", " << indices_shape_name << ", " << indices->shape().size() << ", " << updates_shape_name << ", "
         << updates->shape().size() << ", " << updates_quant_name << ", " << output_quant_name
         << ") != NNACL_OK) {\n    return;\n  }\n";
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kRiscV, kNumberTypeInt32, PrimitiveType_ScatterNd, CPUOpCoderCreator<ScatterNDCoder>)
REG_OPERATOR_CODER(kX86, kNumberTypeInt32, PrimitiveType_ScatterNd, CPUOpCoderCreator<ScatterNDCoder>)
}  // namespace mindspore::lite::micro::nnacl
