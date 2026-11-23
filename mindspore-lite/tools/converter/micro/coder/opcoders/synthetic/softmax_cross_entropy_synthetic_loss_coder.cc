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

#include "tools/converter/micro/coder/opcoders/synthetic/softmax_cross_entropy_synthetic_loss_coder.h"
#include <string>
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"

namespace mindspore::lite::micro {
int SoftmaxCrossEntropySyntheticLossCoder::CollectTrainingInfo(TrainingMemoryPlan *plan) {
  MS_CHECK_TRUE_MSG(plan != nullptr, RET_NULL_PTR, "training memory plan is nullptr.");

  LossCodegenInfo loss_info;
  MS_CHECK_RET_CODE(PrepareLossCodegenInfo(Configurator::GetInstance()->train_param(), &loss_info),
                    "prepare loss codegen info failed.");
  // Report dlogits as the first backward-chain tensor.
  const size_t dlogits_bytes = loss_info.element_num * sizeof(float);
  TrainingTensorMemory tensor_memory(0, dlogits_bytes, false);
  TrainingMemoryInfo memory_info(name(), tensor_memory);
  plan->RegisterMemory(memory_info);
  return RET_OK;
}

int SoftmaxCrossEntropySyntheticLossCoder::DoTrainingCode(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");

  LossCodegenInfo loss_info;
  MS_CHECK_RET_CODE(PrepareLossCodegenInfo(Configurator::GetInstance()->train_param(), &loss_info),
                    "prepare loss codegen info failed.");
  // SoftmaxCrossEntropy interprets the generic loss input as logits.
  Tensor *logits = loss_info.loss_input;
  MS_CHECK_TRUE_MSG(logits->data_type() == kNumberTypeFloat32, RET_NOT_SUPPORT,
                    "SoftmaxCrossEntropy expects fp32 logits from forward codegen.");
  const auto loss_output_addr = allocator_->GetRuntimeAddr(loss_info.loss_output);
  MS_CHECK_TRUE_MSG(!loss_output_addr.empty(), RET_ERROR, "loss output address is empty.");

  MS_CHECK_TRUE_MSG(training_memory_ != nullptr, RET_ERROR, "loss training memory is nullptr.");
  const std::string dlogits_addr = TrainingDxAddr("float");
  MS_CHECK_TRUE_MSG(!dlogits_addr.empty(), RET_ERROR, "loss dlogits address is empty.");
  std::string memory_code;
  MS_CHECK_RET_CODE(BuildTrainingMemoryPlanCode(&memory_code), "build loss training memory plan code failed.");

  Collect(context,
          {
            "nnacl_c/fp32/softmax_fp32.h",
            "nnacl_c/fp32_grad/softmax_cross_entropy_with_logits.h",
          },
          {
            "softmax_fp32.c",
            "softmax_cross_entropy_with_logits.c",
          });

  Serializer code;
  code.precision(kPrecision);
  code << memory_code;
  code << "    /* training loss: SoftmaxCrossEntropy */\n";
  code.CodeArray("loss_input_shape", loss_info.input_shape, kInputShapeSize);
  code << "    float label_one_hot[" << loss_info.element_num << "] = {0.0f};\n";
  code << "    float prob[" << loss_info.element_num << "] = {0.0f};\n";
  code << "    float sum_data[" << loss_info.batch_size << "] = {0.0f};\n";

  const auto label_addr = allocator_->GetRuntimeAddr(loss_info.label);
  const auto label_array = "(" + label_addr + ")";
  code << "    const int loss_label = " << label_array << "[0];\n";
  code << "    for (int i = 0; i < " << loss_info.element_num << "; ++i) {\n";
  code << "      label_one_hot[i] = 0.0f;\n";
  code << "    }\n";
  code << "    label_one_hot[loss_label] = 1.0f;\n";
  code.CodeFunction("Softmax", allocator_->GetRuntimeAddr(logits), "prob", "sum_data", loss_info.axis, loss_info.n_dim,
                    "loss_input_shape");
  code.CodeFunction("ForwardPostExecute", "label_one_hot", "prob", dlogits_addr, loss_output_addr, loss_info.class_num,
                    loss_info.batch_size);
  context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
