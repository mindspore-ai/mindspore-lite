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

#include "coder/opcoders/nnacl/int8/mat_mul_integer_coder.h"
#include <algorithm>
#include <string>
#include <vector>
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "nnacl_c/base/mat_mul_integer.h"
#include "schema/inner/model_generated.h"

using mindspore::schema::PrimitiveType_MatMulInteger;

namespace mindspore::lite::micro::nnacl {
namespace {
bool IsMatMulIntegerType(TypeId type) { return type == kNumberTypeInt8 || type == kNumberTypeUInt8; }
}  // namespace

int MatMulIntegerCoder::ValidateShapes() const {
  const auto &a_shape = input_tensors_[FIRST_INPUT]->shape();
  const auto &b_shape = input_tensors_[SECOND_INPUT]->shape();
  MS_CHECK_TRUE(a_shape.size() >= C1NUM && a_shape.size() <= DIMENSION_4D, "MatMulInteger A rank must be in [1, 4].");
  MS_CHECK_TRUE(b_shape.size() >= C1NUM && b_shape.size() <= DIMENSION_4D, "MatMulInteger B rank must be in [1, 4].");
  int output_shape[DIMENSION_4D] = {0};
  int output_rank = 0;
  int ret = MatMulIntegerInferShape(a_shape.data(), static_cast<int>(a_shape.size()), b_shape.data(),
                                    static_cast<int>(b_shape.size()), output_shape, &output_rank);
  MS_CHECK_RET_CODE(ret, "MatMulInteger operand shapes are invalid.");
  const auto &actual_output_shape = output_tensor_->shape();
  MS_CHECK_TRUE(actual_output_shape.size() == static_cast<size_t>(output_rank),
                "MatMulInteger output rank is invalid.");
  MS_CHECK_TRUE(std::equal(actual_output_shape.begin(), actual_output_shape.end(), output_shape),
                "MatMulInteger output shape is invalid.");
  if (a_zero_point_ != nullptr) {
    const auto &shape = a_zero_point_->shape();
    MS_CHECK_TRUE(shape.size() <= DIMENSION_4D, "MatMulInteger a_zero_point rank exceeds 4.");
    ret = MatMulIntegerValidateZeroPointShape(a_shape.data(), static_cast<int>(a_shape.size()), shape.data(),
                                              static_cast<int>(shape.size()), true);
    MS_CHECK_RET_CODE(ret, "MatMulInteger a_zero_point shape is invalid.");
  }
  if (b_zero_point_ != nullptr) {
    const auto &shape = b_zero_point_->shape();
    MS_CHECK_TRUE(shape.size() <= DIMENSION_4D, "MatMulInteger b_zero_point rank exceeds 4.");
    ret = MatMulIntegerValidateZeroPointShape(b_shape.data(), static_cast<int>(b_shape.size()), shape.data(),
                                              static_cast<int>(shape.size()), false);
    MS_CHECK_RET_CODE(ret, "MatMulInteger b_zero_point shape is invalid.");
  }
  return RET_OK;
}

int MatMulIntegerCoder::Prepare(CoderContext *const context) {
  (void)context;
  MS_CHECK_PTR(parameter_);
  param_ = reinterpret_cast<MatMulIntegerParameter *>(parameter_);
  size_t expected_inputs =
    TWO_TENSOR + static_cast<size_t>(param_->has_a_zero_point_) + static_cast<size_t>(param_->has_b_zero_point_);
  MS_CHECK_TRUE(input_tensors_.size() == expected_inputs && output_tensors_.size() == ONE_TENSOR,
                "MatMulInteger compact input count is invalid.");
  MS_CHECK_PTR(input_tensors_[FIRST_INPUT]);
  MS_CHECK_PTR(input_tensors_[SECOND_INPUT]);
  MS_CHECK_PTR(output_tensor_);
  a_zero_point_ = param_->has_a_zero_point_ ? input_tensors_[THIRD_INPUT] : nullptr;
  size_t b_zero_point_index = THIRD_INPUT + static_cast<size_t>(param_->has_a_zero_point_);
  b_zero_point_ = param_->has_b_zero_point_ ? input_tensors_[b_zero_point_index] : nullptr;
  MS_CHECK_TRUE(!param_->has_a_zero_point_ || a_zero_point_ != nullptr, "MatMulInteger a_zero_point is null.");
  MS_CHECK_TRUE(!param_->has_b_zero_point_ || b_zero_point_ != nullptr, "MatMulInteger b_zero_point is null.");

  TypeId a_type = input_tensors_[FIRST_INPUT]->data_type();
  TypeId b_type = input_tensors_[SECOND_INPUT]->data_type();
  MS_CHECK_TRUE(IsMatMulIntegerType(a_type) && IsMatMulIntegerType(b_type),
                "MatMulInteger supports only int8 and uint8 operands.");
  MS_CHECK_TRUE(output_tensor_->data_type() == kNumberTypeInt32, "MatMulInteger output must be int32.");
  MS_CHECK_TRUE(a_zero_point_ == nullptr || a_zero_point_->data_type() == a_type,
                "MatMulInteger a_zero_point type must match A.");
  MS_CHECK_TRUE(b_zero_point_ == nullptr || b_zero_point_->data_type() == b_type,
                "MatMulInteger b_zero_point type must match B.");
  return ValidateShapes();
}

int MatMulIntegerCoder::DoCode(CoderContext *const context) {
  Collect(context, {"nnacl_c/base/mat_mul_integer.h"}, {"mat_mul_integer.c"});
  NNaclInt8Serializer code;
  const std::string suffix = std::to_string(node_index());
  const std::string a_shape_name = "mat_mul_integer_a_shape_" + suffix;
  const std::string b_shape_name = "mat_mul_integer_b_shape_" + suffix;
  const auto &a_shape = input_tensors_[FIRST_INPUT]->shape();
  const auto &b_shape = input_tensors_[SECOND_INPUT]->shape();
  code.CodeStruct(a_shape_name, a_shape.data(), static_cast<int>(a_shape.size()));
  code.CodeStruct(b_shape_name, b_shape.data(), static_cast<int>(b_shape.size()));

  std::string a_zero_point_shape_name = "NULL";
  std::string b_zero_point_shape_name = "NULL";
  int a_zero_point_rank = 0;
  int b_zero_point_rank = 0;
  if (a_zero_point_ != nullptr) {
    const auto &shape = a_zero_point_->shape();
    a_zero_point_rank = static_cast<int>(shape.size());
    if (a_zero_point_rank > 0) {
      a_zero_point_shape_name = "mat_mul_integer_a_zero_point_shape_" + suffix;
      code.CodeStruct(a_zero_point_shape_name, shape.data(), a_zero_point_rank);
    }
  }
  if (b_zero_point_ != nullptr) {
    const auto &shape = b_zero_point_->shape();
    b_zero_point_rank = static_cast<int>(shape.size());
    if (b_zero_point_rank > 0) {
      b_zero_point_shape_name = "mat_mul_integer_b_zero_point_shape_" + suffix;
      code.CodeStruct(b_zero_point_shape_name, shape.data(), b_zero_point_rank);
    }
  }

  int a_zero_point_type =
    a_zero_point_ == nullptr ? static_cast<int>(kTypeUnknown) : static_cast<int>(a_zero_point_->data_type());
  int b_zero_point_type =
    b_zero_point_ == nullptr ? static_cast<int>(kTypeUnknown) : static_cast<int>(b_zero_point_->data_type());
  code.CodeFunction("MatMulIntegerCompute", input_tensors_[FIRST_INPUT], a_shape_name, static_cast<int>(a_shape.size()),
                    static_cast<int>(input_tensors_[FIRST_INPUT]->data_type()), input_tensors_[SECOND_INPUT],
                    b_shape_name, static_cast<int>(b_shape.size()),
                    static_cast<int>(input_tensors_[SECOND_INPUT]->data_type()), a_zero_point_, a_zero_point_shape_name,
                    a_zero_point_rank, a_zero_point_type, b_zero_point_, b_zero_point_shape_name, b_zero_point_rank,
                    b_zero_point_type, output_tensor_);
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_MatMulInteger, CPUOpCoderCreator<MatMulIntegerCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeUInt8, PrimitiveType_MatMulInteger, CPUOpCoderCreator<MatMulIntegerCoder>)
}  // namespace mindspore::lite::micro::nnacl
