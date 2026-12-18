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

#include "tools/converter/micro/coder/opcoders/synthetic/bce_with_logits_synthetic_loss_coder.h"
#include <string>
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"

namespace mindspore::lite::micro {
int BceWithLogitsSyntheticLossCoder::DoCodeWithGradient(CoderContext *context, const std::string &dlogits_addr) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");
  MS_CHECK_TRUE_MSG(!dlogits_addr.empty(), RET_ERROR, "loss dlogits address is empty.");

  LossCodegenInfo loss_info;
  MS_CHECK_RET_CODE(PrepareBceWithLogitsCodegenInfo(Configurator::GetInstance()->train_param(), &loss_info),
                    "prepare BCEWithLogits loss codegen info failed.");
  Tensor *logits = loss_info.loss_input;
  MS_CHECK_TRUE_MSG(logits->data_type() == kNumberTypeFloat32, RET_NOT_SUPPORT,
                    "BCEWithLogits expects fp32 logits from forward codegen.");
  const auto loss_output_addr = allocator_->GetRuntimeAddr(loss_info.loss_output);
  MS_CHECK_TRUE_MSG(!loss_output_addr.empty(), RET_ERROR, "loss output address is empty.");

  Collect(context,
          {
            "nnacl_c/fp32_grad/bce_with_logits_fp32.h",
          },
          {
            "bce_with_logits_fp32.c",
          });

  Serializer code;
  code.precision(kPrecision);
  code << "    /* TrainingGraph loss seed: addr=" + dlogits_addr + " */\n";
  code << "    /* training loss: BCEWithLogits */\n";
  const auto label_addr = allocator_->GetRuntimeAddr(loss_info.label);
  MS_CHECK_TRUE_MSG(!label_addr.empty(), RET_ERROR, "loss target address is empty.");
  code.CodeFunction("BceWithLogitsFp32", allocator_->GetRuntimeAddr(logits), label_addr, loss_output_addr, dlogits_addr,
                    loss_info.element_num);
  context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
