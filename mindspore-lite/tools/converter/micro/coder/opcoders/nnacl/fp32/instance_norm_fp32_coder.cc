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
#include "coder/opcoders/nnacl/fp32/instance_norm_fp32_coder.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/config.h"

using mindspore::schema::PrimitiveType_InstanceNorm;

namespace mindspore::lite::micro::nnacl {
int InstanceNormFP32Coder::Prepare(CoderContext *const context) {
  param_ = reinterpret_cast<InstanceNormParameter *>(parameter_);
  MS_CHECK_TRUE_MSG(param_ != nullptr && param_->epsilon_ > 0.0f, RET_NOT_SUPPORT,
                    "InstanceNormFP32Coder requires a positive epsilon.");
  MS_CHECK_TRUE_MSG(input_tensors_.size() == C3NUM, RET_ERROR, "InstanceNorm requires parameters and three inputs.");
  const auto &shape = input_tensor_->shape();
  const bool nhwc = input_tensor_->format() == NHWC;
  MS_CHECK_TRUE_MSG(
    (nhwc || input_tensor_->format() == NCHW) && (shape.size() == DIMENSION_3D || shape.size() == DIMENSION_4D),
    RET_NOT_SUPPORT, "Unsupported InstanceNorm layout.");
  param_->batch_ = shape.front();
  param_->channel_ = nhwc ? shape.back() : shape.at(1);
  param_->inner_size_ = 1;
  for (size_t axis = nhwc ? 1 : 2; axis < shape.size() - (nhwc ? 1 : 0); ++axis) {
    MS_CHECK_TRUE_MSG(shape.at(axis) > 0 && !INT_MUL_OVERFLOW(param_->inner_size_, shape.at(axis)), RET_NOT_SUPPORT,
                      "Invalid InstanceNorm dimensions.");
    param_->inner_size_ *= shape.at(axis);
  }
  MS_CHECK_TRUE_MSG(param_->batch_ > 0 && param_->channel_ > 0 && input_tensor_->ElementsNum() > 0 &&
                      input_tensors_.at(SECOND_INPUT)->ElementsNum() == param_->channel_ &&
                      input_tensors_.at(THIRD_INPUT)->ElementsNum() == param_->channel_,
                    RET_NOT_SUPPORT, "Invalid InstanceNorm channel count.");
  // Generated calls execute task zero only.
  param_->op_parameter_.thread_num_ = 1;
  if (nhwc && !Configurator::GetInstance()->micro_minimal()) {
    tmp_src_data_ =
      reinterpret_cast<float *>(allocator_->Malloc(kNumberTypeFloat32, input_tensors_[0]->Size(), kWorkspace));
  }
  return RET_OK;
}

int InstanceNormFP32Coder::DoCode(CoderContext *const context) {
  NNaclFp32Serializer code;
  if (Configurator::GetInstance()->micro_minimal() && input_tensor_->format() == NHWC) {
    const int batch = param_->batch_;
    const int channel = param_->channel_;
    const int inner_size = param_->inner_size_;
    bool fits_u8 = batch >= 0 && batch <= UINT8_MAX && channel >= 0 && channel <= UINT8_MAX && inner_size >= 0 &&
                   inner_size <= UINT8_MAX;
    if (fits_u8) {
      InstanceNormInferParameter infer_param = {param_->epsilon_, static_cast<uint8_t>(batch),
                                                static_cast<uint8_t>(channel), static_cast<uint8_t>(inner_size)};
      code.CodeStruct("instance_norm_param", infer_param);
      code.CodeFunction("InstanceNormLowMemory", input_tensor_, output_tensor_, input_tensors_.at(SECOND_INPUT),
                        input_tensors_.at(THIRD_INPUT), "instance_norm_param");
    } else {
      MS_LOG(INFO) << "InstanceNorm dims exceed uint8, using InstanceNormInferParameter32";
      InstanceNormInferParameter32 infer_param = {param_->epsilon_, batch, channel, inner_size};
      code.CodeStruct("instance_norm_param", infer_param);
      code.CodeFunction("InstanceNormLowMemory32", input_tensor_, output_tensor_, input_tensors_.at(SECOND_INPUT),
                        input_tensors_.at(THIRD_INPUT), "instance_norm_param");
    }
    Collect(context, {"nnacl_c/fp32/instance_norm_fp32.h"}, {"instance_norm_low_memory.c"});
    context->AppendCode(code.str());
    return RET_OK;
  }
  code.CodeStruct("instance_norm_param", *param_);
  Collect(context, {"nnacl_c/fp32/pack_fp32.h", "nnacl_c/fp32/instance_norm_fp32.h"},
          {"pack_fp32.c", "instance_norm_fp32.c"});
  if (input_tensors_[0]->format() == NHWC) {
    code.CodeFunction("PackNHWCToNC4HW4NotAlignedFp32", input_tensor_, tmp_src_data_, param_->batch_,
                      param_->inner_size_, param_->channel_);
    code.CodeFunction("InstanceNormNC4HW4", tmp_src_data_, output_tensor_, input_tensors_.at(SECOND_INPUT),
                      input_tensors_.at(THIRD_INPUT), "&instance_norm_param", 0);
  } else {
    code.CodeFunction("InstanceNorm", input_tensor_, output_tensor_, input_tensors_.at(SECOND_INPUT),
                      input_tensors_.at(THIRD_INPUT), "&instance_norm_param", 0);
  }

  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_InstanceNorm,
                   CPUOpCoderCreator<InstanceNormFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
