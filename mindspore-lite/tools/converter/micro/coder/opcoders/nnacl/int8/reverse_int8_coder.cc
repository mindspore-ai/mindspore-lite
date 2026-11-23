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

#include "coder/opcoders/nnacl/int8/reverse_int8_coder.h"
#include <string>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"

using mindspore::schema::PrimitiveType_ReverseV2;

namespace mindspore::lite::micro::nnacl {
int ReverseInt8Coder::Prepare(CoderContext *const context) {
  auto param = reinterpret_cast<ReverseParameter *>(parameter_);
  MS_CHECK_PTR(param);
  Tensor *input = input_tensors_.at(0);
  MS_CHECK_PTR(input);
  auto in_shape = input->shape();
  int shape_size = static_cast<int>(in_shape.size());
  num_axis_ = param->num_axis_;
  MS_CHECK_TRUE_RET(num_axis_ > 0 && num_axis_ <= REVERSE_SHAPE_MAX_SIZE, RET_ERROR);
  for (int i = 0; i < num_axis_; i++) {
    axis_[i] = param->axis_[i] < 0 ? param->axis_[i] + shape_size : param->axis_[i];
    if (axis_[i] < 0 || axis_[i] >= shape_size) {
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int ReverseInt8Coder::DoCode(CoderContext *const context) {
  Tensor *input = input_tensors_.at(0);
  Tensor *output = output_tensors_.at(0);
  MS_CHECK_PTR(input);
  MS_CHECK_PTR(output);

  Collect(context,
          {
            "nnacl_c/int8/reverse_int8.h",
            "nnacl_c/reverse_parameter.h",
          },
          {
            "reverse_int8.c",
          });

  NNaclInt8Serializer code;
  code.precision(kPrecision);
  auto in_shape = input->shape();
  int shape_size = static_cast<int>(in_shape.size());
  int elem_size = input->ElementsNum();

  std::string in_addr = "(const int8_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(input, true);
  std::string out_addr = "(int8_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(output, true);

  code.CodeArray("in_shape", in_shape.data(), shape_size);
  code.CodeArray("axis_data", axis_, num_axis_);
  code.CodeFunction("DoReverseInt8", in_addr, out_addr, elem_size, "in_shape", shape_size, "axis_data", num_axis_);

  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_ReverseV2, CPUOpCoderCreator<ReverseInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
