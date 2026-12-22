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
int SoftmaxCrossEntropySyntheticLossCoder::DoCodeWithGradient(CoderContext *context, const std::string &dlogits_addr) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");
  MS_CHECK_TRUE_MSG(!dlogits_addr.empty(), RET_ERROR, "loss dlogits address is empty.");

  LossCodegenInfo loss_info;
  MS_CHECK_RET_CODE(PrepareSoftmaxLossCodegenInfo(Configurator::GetInstance()->train_param(), &loss_info),
                    "prepare loss codegen info failed.");
  Tensor *logits = loss_info.loss_input;
  MS_CHECK_TRUE_MSG(logits->data_type() == kNumberTypeFloat32, RET_NOT_SUPPORT,
                    "SoftmaxCrossEntropy expects fp32 logits from forward codegen.");
  const auto loss_output_addr = allocator_->GetRuntimeAddr(loss_info.loss_output);
  MS_CHECK_TRUE_MSG(!loss_output_addr.empty(), RET_ERROR, "loss output address is empty.");

  std::string memory_code;
  memory_code += "    /* TrainingGraph loss seed: addr=" + dlogits_addr + " */\n";

  Collect(context,
          {
            "nnacl_c/fp32_grad/softmax_cross_entropy_with_logits.h",
          },
          {
            "softmax_cross_entropy_with_logits.c",
          });

  Serializer code;
  code.precision(kPrecision);
  code << memory_code;
  code << "    /* training loss: SoftmaxCrossEntropy */\n";
  const auto label_addr = allocator_->GetRuntimeAddr(loss_info.label);
  MS_CHECK_TRUE_MSG(!label_addr.empty(), RET_ERROR, "loss label address is empty.");
  code << "    for (int32_t i = 0; i < " << loss_info.batch_size << "; ++i) {\n";
  code << "      int32_t label = (" << label_addr << ")[i];\n";
  code << "      if (label < 0 || label >= " << loss_info.class_num << ") {\n";
  code << "        return RET_ERROR;\n";
  code << "      }\n";
  code << "    }\n";
  code.CodeFunctionWithCheck("SparseSoftmaxCrossEntropyWithLogitsFp32", allocator_->GetRuntimeAddr(logits), label_addr,
                             loss_output_addr, dlogits_addr, loss_info.batch_size, loss_info.class_num);
  context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
