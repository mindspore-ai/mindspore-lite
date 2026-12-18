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

#include "coder/opcoders/nnacl/fp32/topk_fp32_coder.h"

#include <cstdint>
#include <string>
#include <vector>

#include "coder/config.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "nnacl_c/fp32/topk_fp32.h"

using mindspore::schema::PrimitiveType_TopKFusion;

namespace mindspore::lite::micro::nnacl {
namespace {
constexpr size_t kValuesOutputIndex = 0;
constexpr size_t kIndicesOutputIndex = 1;
}  // namespace

int TopKFP32Coder::Prepare(CoderContext *const context) {
  CHECK_LESS_RETURN(input_tensors_.size(), C2NUM);
  CHECK_LESS_RETURN(output_tensors_.size(), C2NUM);
  CHECK_NULL_RETURN(input_tensors_.at(FIRST_INPUT));
  CHECK_NULL_RETURN(input_tensors_.at(SECOND_INPUT));
  CHECK_NULL_RETURN(output_tensors_.at(kValuesOutputIndex));
  CHECK_NULL_RETURN(output_tensors_.at(kIndicesOutputIndex));
  const auto *topk_param = reinterpret_cast<const TopkParameter *>(OperatorCoder::parameter_);
  CHECK_NULL_RETURN(topk_param);
  return RET_OK;
}

int TopKFP32Coder::DoCode(CoderContext *const context) {
  Tensor *input = input_tensors_.at(FIRST_INPUT);
  Tensor *k_tensor = input_tensors_.at(SECOND_INPUT);
  Tensor *values = output_tensors_.at(kValuesOutputIndex);
  Tensor *indices = output_tensors_.at(kIndicesOutputIndex);
  auto input_dtype = input->data_type();
  MS_CHECK_TRUE_MSG(input_dtype == kNumberTypeFloat32 || input_dtype == kNumberTypeInt32, RET_ERROR,
                    "TopK only supports float32 and int32 in the fp32 coder");
  const auto *topk_param = reinterpret_cast<const TopkParameter *>(OperatorCoder::parameter_);
  CHECK_NULL_RETURN(topk_param);

  auto shape = input->shape();
  MS_CHECK_TRUE_MSG(!shape.empty(), RET_ERROR, "TopK input shape must not be empty");
  int axis = topk_param->axis_;
  if (axis < 0) {
    axis += static_cast<int>(shape.size());
  }
  MS_CHECK_TRUE_MSG(axis >= 0 && axis < static_cast<int>(shape.size()), RET_ERROR, "TopK axis is out of range");
  int dim_size = shape.at(static_cast<size_t>(axis));
  int outer_loop = 1;
  for (int i = 0; i < axis; ++i) {
    outer_loop *= shape.at(static_cast<size_t>(i));
  }
  int inner_loop = 1;
  for (size_t i = static_cast<size_t>(axis + 1); i < shape.size(); ++i) {
    inner_loop *= shape.at(i);
  }

  MS_CHECK_TRUE_MSG(k_tensor->data_type() == kNumberTypeInt32 && k_tensor->ElementsNum() == 1, RET_ERROR,
                    "TopK K must be an int32 scalar");
  auto output_shape = values->shape();
  MS_CHECK_TRUE_MSG(output_shape.size() == shape.size() && output_shape == indices->shape(), RET_ERROR,
                    "TopK output shapes are inconsistent");
  const int expected_k = output_shape.at(static_cast<size_t>(axis));
  shape.at(static_cast<size_t>(axis)) = expected_k;
  MS_CHECK_TRUE_MSG(expected_k >= 0 && expected_k <= dim_size && output_shape == shape, RET_ERROR,
                    "TopK output shape is invalid");

  Collect(context, {"nnacl_c/fp32/topk_fp32.h"}, {"topk_fp32.c"});

  NNaclFp32Serializer code;
  auto input_addr = allocator_->GetRuntimeAddr(input);
  auto values_addr = allocator_->GetRuntimeAddr(values);
  auto indices_addr = allocator_->GetRuntimeAddr(indices);

  code << "  TopkParameter topk_param = {0};\n";
  code << "  topk_param.axis_ = " << axis << ";\n";
  code << "  topk_param.sorted_ = " << (topk_param->sorted_ ? "true" : "false") << ";\n";
  code << "  topk_param.largest_ = " << (topk_param->largest_ ? "true" : "false") << ";\n";
  code << "  topk_param.dim_size_ = " << dim_size << ";\n";
  code << "  topk_param.outer_loop_num_ = " << outer_loop << ";\n";
  code << "  topk_param.inner_loop_num_ = " << inner_loop << ";\n";
  const auto on_error = Configurator::GetInstance()->code_mode() == CodeMode::Train ? "return RET_ERROR;" : "return;";
  if (k_tensor->data() != nullptr) {
    int32_t k = static_cast<const int32_t *>(k_tensor->data())[0];
    MS_CHECK_TRUE_MSG(k == expected_k, RET_ERROR, "TopK K does not match the output shape");
    code << "  topk_param.k_ = " << k << ";\n";
  } else {
    auto k_addr = allocator_->GetRuntimeAddr(k_tensor);
    code << "  topk_param.k_ = ((int32_t *)(" << k_addr << "))[0];\n";
    // Generated output buffers have a fixed shape even when K is a runtime input.
    code << "  if (topk_param.k_ != " << expected_k << ") { " << on_error << " }\n";
  }
  const char *node_type = input_dtype == kNumberTypeInt32 ? "TopkNodeInt32" : "TopkNode";
  code << "  topk_param.topk_node_list_ = malloc(sizeof(" << node_type << ") * topk_param.dim_size_);\n";
  code << "  if (topk_param.topk_node_list_ == NULL) { " << on_error << " }\n";

  if (input_dtype == kNumberTypeInt32) {
    code << "  TopkInt((void *)(" << input_addr << "), (void *)(" << values_addr << "), (int32_t *)(" << indices_addr
         << "), &topk_param);\n";
  } else {
    code << "  Topk((void *)(" << input_addr << "), (void *)(" << values_addr << "), (int32_t *)(" << indices_addr
         << "), &topk_param);\n";
  }
  code << "  free(topk_param.topk_node_list_);\n";

  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_TopKFusion, CPUOpCoderCreator<TopKFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_TopKFusion, CPUOpCoderCreator<TopKFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
