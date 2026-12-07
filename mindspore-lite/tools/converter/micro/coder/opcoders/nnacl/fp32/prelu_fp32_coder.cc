/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "coder/opcoders/nnacl/fp32/prelu_fp32_coder.h"
#include <string>
#include "nnacl_c/fp32/prelu_fp32.h"
#include "nnacl_c/op_base.h"
#include "coder/allocator/allocator.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"

using mindspore::schema::PrimitiveType_PReLUFusion;

namespace mindspore::lite::micro::nnacl {
int PReluFP32Coder::Prepare(CoderContext *const context) {
  if (input_tensors_.size() != C2NUM) {
    return RET_ERROR;
  }
  prelu_parameter_ = reinterpret_cast<PReluParameter *>(parameter_);
  if (prelu_parameter_ == nullptr) {
    MS_LOG(ERROR) << "PReluFP32Coder Prepare failed: parameter is nullptr.";
    return RET_ERROR;
  }
  if (prelu_parameter_->rank_ <= 0 || prelu_parameter_->rank_ > MAX_SHAPE_SIZE || prelu_parameter_->element_num_ <= 0) {
    MS_LOG(ERROR) << "PReluFP32Coder Prepare failed: invalid broadcast descriptor.";
    return RET_ERROR;
  }
  if (prelu_parameter_->broadcast_mode_ != PRELU_BROADCAST_SCALAR &&
      prelu_parameter_->broadcast_mode_ != PRELU_BROADCAST_GENERIC) {
    MS_LOG(ERROR) << "PReluFP32Coder Prepare failed: unsupported broadcast mode " << prelu_parameter_->broadcast_mode_
                  << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int PReluFP32Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/prelu_fp32.h",
          },
          {
            "prelu_fp32.c",
          });
  NNaclFp32Serializer code;
  if (prelu_parameter_->broadcast_mode_ == PRELU_BROADCAST_SCALAR) {
    std::string input1_data = MemoryAllocator::GetInstance()->GetRuntimeAddr(input_tensors_[1], true);
    if (input1_data.empty()) {
      MS_LOG(ERROR) << "pointer is not allocated by the allocator";
      return RET_ERROR;
    }
    input1_data = "(" + input1_data + ")[0]";
    code.CodeFunction("PReluShareChannel", input_tensor_, output_tensor_, input1_data, 0,
                      prelu_parameter_->element_num_);
  } else {
    code.CodeArray("input_shape", prelu_parameter_->input_shape_, prelu_parameter_->rank_, true);
    code.CodeArray("slope_shape", prelu_parameter_->slope_shape_, prelu_parameter_->rank_, true);
    code.CodeArray("slope_strides", prelu_parameter_->slope_strides_, prelu_parameter_->rank_, true);
    code.CodeFunction("PReluWithBroadcastSlope", input_tensor_, output_tensor_, input_tensors_[1], "input_shape",
                      "slope_shape", "slope_strides", prelu_parameter_->rank_, prelu_parameter_->element_num_);
  }

  MS_LOG(DEBUG) << "PReluFP32Coder has been called";
  context->AppendCode(code.str());
  return lite::RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_PReLUFusion, CPUOpCoderCreator<PReluFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
