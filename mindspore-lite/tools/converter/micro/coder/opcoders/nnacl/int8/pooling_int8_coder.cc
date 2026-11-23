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
#include "coder/opcoders/nnacl/int8/pooling_int8_coder.h"
#include <memory>
#include <vector>
#include "coder/opcoders/op_coder_register.h"
#include "nnacl_c/int8/pooling_int8.h"
#include "nnacl_c/int8/quantize.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/utils/common.h"
#include "ops_utils/op_constants.h"

using mindspore::schema::PrimitiveType_AvgPoolFusion;
using mindspore::schema::PrimitiveType_MaxPoolFusion;

namespace mindspore::lite::micro::nnacl {
const int kNumber2 = 2;
/* stride = 2, kernel_size = 2, in quant = out quant */
bool Maxpool2DConditionalJudgment(PoolingParameter *pooling_parameter, QuantArg &quant_arg_in,
                                  QuantArg &quant_arg_out) {
  if (pooling_parameter->stride_w_ != kNumber2 || pooling_parameter->stride_h_ != kNumber2 ||
      pooling_parameter->window_w_ != kNumber2 || pooling_parameter->window_h_ != kNumber2) {
    return false;
  }
  if (quant_arg_in.scale_ != quant_arg_out.scale_ || quant_arg_in.zp_ != quant_arg_out.zp_) {
    return false;
  }
  return true;
}

int PoolingInt8Coder::DoCode(CoderContext *const context) {
  // attribute
  auto *pooling_parameter = reinterpret_cast<PoolingParameter *>(parameter_);
  MS_CHECK_PTR(pooling_parameter);
  // init struct PoolingParameters
  Tensor *in_tensor = input_tensors_.at(kInputIndex);
  Tensor *out_tensor = output_tensors_.at(kOutputIndex);
  MS_CHECK_PTR(in_tensor);
  MS_CHECK_PTR(out_tensor);

  // 3D positional mapping NCW: kDim0=N, kDim1=C (occupies the H slot), kDim2=W.
  if (in_tensor->shape().size() == DIMENSION_3D) {
    // 3D (1D pooling) NCW [N, C, W]: Tensor::Batch/Height/Width only serve 2D/4D,
    // fill positionally — the channel dim takes the H slot, channel is 1.
    auto in_shape = in_tensor->shape();
    auto out_shape = out_tensor->shape();
    compute_param_.input_batch_ = in_shape[kDim0];
    compute_param_.input_channel_ = 1;
    compute_param_.input_h_ = in_shape[kDim1];
    compute_param_.input_w_ = in_shape[kDim2];
    compute_param_.output_batch_ = out_shape[kDim0];
    compute_param_.output_channel_ = 1;
    compute_param_.output_h_ = out_shape[kDim1];
    compute_param_.output_w_ = out_shape[kDim2];
  } else {
    compute_param_.input_batch_ = in_tensor->Batch();
    compute_param_.input_channel_ = in_tensor->Channel();
    compute_param_.input_h_ = in_tensor->Height();
    compute_param_.input_w_ = in_tensor->Width();
    compute_param_.output_batch_ = out_tensor->Batch();
    compute_param_.output_channel_ = out_tensor->Channel();
    compute_param_.output_h_ = out_tensor->Height();
    compute_param_.output_w_ = out_tensor->Width();
  }
  compute_param_.window_w_ = pooling_parameter->window_w_;
  compute_param_.window_h_ = pooling_parameter->window_h_;
  compute_param_.minf = INT8_MIN;
  compute_param_.maxf = INT8_MAX;

  // get quant params
  std::vector<LiteQuantParam> in_quant_args = in_tensor->quant_params();
  std::vector<LiteQuantParam> out_quant_args = out_tensor->quant_params();
  Collect(context,
          {
            "nnacl_c/int8/pooling_int8.h",
            "nnacl_c/kernel/pooling.h",
            "nnacl_c/common_func.h",
            "nnacl_c/errorcode.h",
          },
          {
            // Max/AvgPoolingInt8V1 use MinInt8/MaxInt8 from common_func.c.
            "pooling_int8.c",
            "common_func.c",
          });
  NNaclInt8Serializer code;
  code.precision(kPrecision);
  // code op parameter
  ::QuantArg quant_arg_in = {static_cast<float>(in_quant_args.at(0).scale), in_quant_args.at(0).zeroPoint};
  ::QuantArg quant_arg_out = {static_cast<float>(out_quant_args.at(0).scale), out_quant_args.at(0).zeroPoint};
  int32_t activation_min;
  int32_t activation_max;
  CalculateActivationRangeQuantized(pooling_parameter->act_type_ == ActType_Relu,
                                    pooling_parameter->act_type_ == ActType_Relu6, quant_arg_out.zp_,
                                    quant_arg_out.scale_, &activation_min, &activation_max);
  compute_param_.minf = activation_min;
  compute_param_.maxf = activation_max;

  code.CodeStruct("pooling_parameter", *pooling_parameter);
  code.CodeStruct("compute", compute_param_);
  code.CodeStruct("quant", quant_arg_in, quant_arg_out);

  if (pooling_parameter->pool_mode_ == PoolMode_MaxPool) {
    code.CodeFunction("MaxPoolingInt8V1", in_tensor, out_tensor, "&pooling_parameter", "&compute", "quant");
  } else {
    code.CodeFunction("AvgPoolingInt8", in_tensor, out_tensor, "&pooling_parameter", "&compute", "quant");
  }
  context->AppendCode(code.str());
  return lite::RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_AvgPoolFusion, CPUOpCoderCreator<PoolingInt8Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_MaxPoolFusion, CPUOpCoderCreator<PoolingInt8Coder>)

int PoolingInt8Coder::CollectTrainingInfo(TrainingMemoryPlan *plan) {
  MS_CHECK_TRUE_MSG(plan != nullptr, RET_NULL_PTR, "training memory plan is nullptr.");
  const size_t dy_bytes = output_tensor_->ElementsNum() * sizeof(float);
  const size_t dx_bytes = input_tensor_->ElementsNum() * sizeof(float);
  TrainingTensorMemory tensor_memory(dy_bytes, dx_bytes, false);
  TrainingMemoryInfo memory_info(name(), tensor_memory);
  plan->RegisterMemory(memory_info);
  return RET_OK;
}

int PoolingInt8Coder::DoTrainingCode(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");
  MS_CHECK_TRUE_MSG(training_memory_ != nullptr, RET_ERROR, "pooling training memory is nullptr.");
  auto *pooling_parameter = reinterpret_cast<PoolingParameter *>(parameter_);
  MS_CHECK_TRUE_MSG(pooling_parameter != nullptr, RET_NULL_PTR, "pooling parameter is nullptr.");
  MS_CHECK_TRUE_MSG(pooling_parameter->pool_mode_ == PoolMode_MaxPool, RET_NOT_SUPPORT,
                    "only maxpool int8 training is supported now.");

  PoolingComputeParam compute_param{};
  compute_param.input_batch_ = input_tensor_->Batch();
  compute_param.input_channel_ = input_tensor_->Channel();
  compute_param.input_h_ = input_tensor_->Height();
  compute_param.input_w_ = input_tensor_->Width();
  compute_param.output_batch_ = output_tensor_->Batch();
  compute_param.output_channel_ = output_tensor_->Channel();
  compute_param.output_h_ = output_tensor_->Height();
  compute_param.output_w_ = output_tensor_->Width();
  compute_param.window_w_ = pooling_parameter->window_w_;
  compute_param.window_h_ = pooling_parameter->window_h_;

  Collect(context,
          {
            "nnacl_c/int8_grad/pooling_grad_int8.h",
            "nnacl_c/kernel/pooling.h",
            "nnacl_c/pooling_parameter.h",
          },
          {
            "pooling_grad_int8.c",
          });

  const auto dy_addr = TrainingDyAddr("float");
  const auto dx_addr = TrainingDxAddr("float");
  const auto input_addr = allocator_->GetRuntimeAddr(input_tensor_);
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty() && !input_addr.empty(), RET_ERROR,
                    "pooling training address is empty.");

  NNaclInt8Serializer serializer;
  std::string code;
  MS_CHECK_RET_CODE(BuildTrainingMemoryPlanCode(&code), "build pooling training memory plan code failed.");
  serializer << code;
  serializer.CodeStruct("pooling_parameter", *pooling_parameter);
  serializer.CodeStruct("compute", compute_param);
  // MaxPool backward accumulates into dx because different output windows can map to the same input element.
  serializer << "    for (int i = 0; i < " << input_tensor_->ElementsNum() << "; ++i) {\n";
  serializer << "      " << dx_addr << "[i] = 0.0f;\n";
  serializer << "    }\n";
  serializer.CodeFunction("MaxPoolInt8Grad", dy_addr, input_addr, "&pooling_parameter", "&compute", dx_addr);
  context->AppendCode(serializer.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro::nnacl
