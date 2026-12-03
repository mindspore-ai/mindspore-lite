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

#include "tools/converter/micro/coder/train/opcoders/adam_train_node_coder.h"
#include <cmath>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
int AdamTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  MS_CHECK_TRUE_MSG(context.train_param.optimizer == OptimizerType::kAdam, RET_NOT_SUPPORT,
                    "Adam coder requires the Adam optimizer.");
  MS_CHECK_TRUE_MSG(std::isfinite(context.train_param.learning_rate) && context.train_param.learning_rate > 0.0f &&
                      std::isfinite(context.train_param.beta1) && context.train_param.beta1 >= 0.0f &&
                      context.train_param.beta1 < 1.0f && std::isfinite(context.train_param.beta2) &&
                      context.train_param.beta2 >= 0.0f && context.train_param.beta2 < 1.0f &&
                      std::isfinite(context.train_param.epsilon) && context.train_param.epsilon > 0.0f,
                    RET_ERROR, "Adam hyperparameters are invalid.");
  MS_CHECK_TRUE_MSG(context.node.input_tensor_ids.size() == 1 && context.node.input_grad_ids.size() == 1, RET_ERROR,
                    "Adam optimizer node requires one weight and one gradient.");
  const auto weight_id = context.node.input_tensor_ids.front();
  const auto *weight = ForwardTensorOf(context.graph, weight_id);
  MS_CHECK_RET_CODE(CheckFp32Tensor(weight, context.node.name), "check Adam weight failed.");
  const auto *grad = context.memory_plan.GetGradObject(context.node.input_grad_ids.front());
  const auto *first_moment =
    context.memory_plan.GetOptimizerStateObject(weight_id, OptimizerStateRole::kAdamFirstMoment);
  const auto *second_moment =
    context.memory_plan.GetOptimizerStateObject(weight_id, OptimizerStateRole::kAdamSecondMoment);
  const auto *step = context.memory_plan.GetOptimizerStateObject(weight_id, OptimizerStateRole::kAdamStep);
  MS_CHECK_TRUE_MSG(grad != nullptr && first_moment != nullptr && second_moment != nullptr && step != nullptr,
                    RET_ERROR, "Adam gradient or optimizer state is missing.");
  MS_CHECK_TRUE_MSG(grad->bytes == weight->tensor->Size() && first_moment->bytes == weight->tensor->Size() &&
                      second_moment->bytes == weight->tensor->Size() && step->bytes == sizeof(float),
                    RET_ERROR, "Adam weight, gradient, moment or step size does not match.");
  MS_CHECK_TRUE_MSG(first_moment->offset != second_moment->offset && first_moment->offset != step->offset &&
                      second_moment->offset != step->offset,
                    RET_ERROR, "Adam optimizer state objects must not alias.");
  return RET_OK;
}

int AdamTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto weight_id = context.node.input_tensor_ids.front();
  const auto weight_addr = context.addresses.ForwardAddr(weight_id);
  const auto grad_addr = context.addresses.GradAddr(context.node.input_grad_ids.front());
  const auto first_moment_addr = context.addresses.OptimizerStateAddr(weight_id, OptimizerStateRole::kAdamFirstMoment);
  const auto second_moment_addr =
    context.addresses.OptimizerStateAddr(weight_id, OptimizerStateRole::kAdamSecondMoment);
  const auto step_addr = context.addresses.OptimizerStateAddr(weight_id, OptimizerStateRole::kAdamStep);
  MS_CHECK_TRUE_MSG(!weight_addr.empty() && !grad_addr.empty() && !first_moment_addr.empty() &&
                      !second_moment_addr.empty() && !step_addr.empty(),
                    RET_ERROR, "Adam optimizer has an empty generated address.");
  const int elements = context.graph.forward_tensors.at(weight_id).tensor->ElementsNum();
  Collect(coder_context, {"nnacl_c/fp32_grad/adam_update_fp32.h"}, {"adam_update_fp32.c"});
  Serializer code;
  code << TrainNodeTag(context.node);
  code.CodeFunction("AdamUpdateFp32", weight_addr, grad_addr, first_moment_addr, second_moment_addr, step_addr,
                    elements, FloatLiteral(context.train_param.learning_rate), FloatLiteral(context.train_param.beta1),
                    FloatLiteral(context.train_param.beta2), FloatLiteral(context.train_param.epsilon));
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
