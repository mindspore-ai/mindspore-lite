/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include <vector>

#include "coder/opcoders/serializers/serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/op_coder.h"
#include "include/errorcode.h"
#include "coder/opcoders/base/reshape_base_coder.h"

using mindspore::schema::PrimitiveType_ExpandDims;
using mindspore::schema::PrimitiveType_Flatten;
using mindspore::schema::PrimitiveType_FlattenGrad;
using mindspore::schema::PrimitiveType_Reshape;
using mindspore::schema::PrimitiveType_Squeeze;
using mindspore::schema::PrimitiveType_Unsqueeze;

namespace mindspore::lite::micro {
namespace {
// Only support the specific Flatten case used in MNIST, generic reshape/flatten gradients are not yet supported.
bool IsSupportedTrainingFlatten(const Tensor *input_tensor, const Tensor *output_tensor, int type) {
  return type == PrimitiveType_Flatten && input_tensor->shape().size() == C4NUM &&
         output_tensor->shape().size() == C2NUM && input_tensor->Batch() == 1;
}
}  // namespace

int ReshapeBaseCoder::Prepare(CoderContext *const context) { return RET_OK; }

int ReshapeBaseCoder::DoCode(CoderContext *const context) {
  if (allocator_->GetRuntimeAddr(input_tensor_) == allocator_->GetRuntimeAddr(output_tensor_)) {
    return RET_OK;
  }
  Serializer coder;

  size_t size = input_tensor_->Size();
  coder.CodeFunction("memcpy", output_tensor_, input_tensor_, size);
  context->AppendCode(coder.str());
  return RET_OK;
}

int ReshapeBaseCoder::CollectTrainingInfo(TrainingMemoryPlan *plan) {
  MS_CHECK_TRUE_MSG(plan != nullptr, RET_NULL_PTR, "training memory plan is nullptr.");
  MS_CHECK_TRUE_MSG(IsSupportedTrainingFlatten(input_tensor_, output_tensor_, type()), RET_NOT_SUPPORT,
                    "reshape training only supports the current MNIST Flatten 4D-to-2D case.");
  const size_t dy_bytes = output_tensor_->ElementsNum() * sizeof(float);
  const size_t dx_bytes = input_tensor_->ElementsNum() * sizeof(float);
  TrainingTensorMemory tensor_memory(dy_bytes, dx_bytes, false);
  TrainingMemoryInfo memory_info(name(), tensor_memory);
  plan->RegisterMemory(memory_info);
  return RET_OK;
}

int ReshapeBaseCoder::DoTrainingCode(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");
  MS_CHECK_TRUE_MSG(training_memory_ != nullptr, RET_ERROR, "reshape training memory is nullptr.");
  std::string code;
  MS_CHECK_RET_CODE(BuildTrainingMemoryPlanCode(&code), "build reshape training memory plan code failed.");
  const auto dy_addr = TrainingDyAddr("float");
  const auto dx_addr = TrainingDxAddr("float");
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR, "reshape training address is empty.");
  Collect(context,
          {
            "nnacl_c/fp32/pack_fp32.h",
          },
          {
            "pack_fp32.c",
          });

  MS_CHECK_TRUE_MSG(IsSupportedTrainingFlatten(input_tensor_, output_tensor_, type()), RET_NOT_SUPPORT,
                    "reshape training only supports the current MNIST Flatten 4D-to-2D case.");
  // This is not a generic reshape/flatten gradient. The current MNIST forward path flattens an NHWC activation into
  // the NCHW order expected by FC, so the backward path only supports reversing that specific layout transform.
  code += "    PackNCHWToNHWCFp32(" + dy_addr + ", " + dx_addr + ", 1, " +
          std::to_string(input_tensor_->Height() * input_tensor_->Width()) + ", " +
          std::to_string(input_tensor_->Channel()) + ", 0, 1);\n";
  context->AppendCode(code);
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Reshape, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Reshape, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat16, PrimitiveType_Reshape, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Flatten, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Flatten, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Flatten, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_ExpandDims, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_ExpandDims, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat16, PrimitiveType_ExpandDims, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_ExpandDims, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Squeeze, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Squeeze, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat16, PrimitiveType_Squeeze, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Squeeze, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat16, PrimitiveType_Unsqueeze, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Unsqueeze, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Unsqueeze, CPUOpCoderCreator<ReshapeBaseCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Unsqueeze, CPUOpCoderCreator<ReshapeBaseCoder>)
}  // namespace mindspore::lite::micro
