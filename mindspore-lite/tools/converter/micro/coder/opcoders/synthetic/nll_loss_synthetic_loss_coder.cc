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

#include "tools/converter/micro/coder/opcoders/synthetic/nll_loss_synthetic_loss_coder.h"
#include <string>
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"

namespace mindspore::lite::micro {
int NllLossSyntheticLossCoder::DoCodeWithGradient(CoderContext *context, const std::string &dlogits_addr) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");
  MS_CHECK_TRUE_MSG(!dlogits_addr.empty(), RET_ERROR, "loss dlogits address is empty.");

  LossCodegenInfo loss_info;
  MS_CHECK_RET_CODE(PrepareNllLossCodegenInfo(Configurator::GetInstance()->train_param(), &loss_info),
                    "prepare NLLLoss codegen info failed.");
  Tensor *log_probs = loss_info.loss_input;
  MS_CHECK_TRUE_MSG(log_probs->data_type() == kNumberTypeFloat32, RET_NOT_SUPPORT,
                    "NLLLoss expects fp32 log-probabilities from forward codegen.");
  const auto loss_output_addr = allocator_->GetRuntimeAddr(loss_info.loss_output);
  MS_CHECK_TRUE_MSG(!loss_output_addr.empty(), RET_ERROR, "loss output address is empty.");

  Collect(context,
          {
            "nnacl_c/fp32_grad/sparse_nll_loss_fp32.h",
          },
          {
            "sparse_nll_loss_fp32.c",
          });

  Serializer code;
  code.precision(kPrecision);
  code << "    /* TrainingGraph loss seed: addr=" + dlogits_addr + " */\n";
  code << "    /* training loss: NLLLoss */\n";
  const auto label_addr = allocator_->GetRuntimeAddr(loss_info.label);
  MS_CHECK_TRUE_MSG(!label_addr.empty(), RET_ERROR, "loss label address is empty.");
  code.CodeFunction("SparseNllLossFp32", allocator_->GetRuntimeAddr(log_probs), label_addr, loss_output_addr,
                    dlogits_addr, loss_info.batch_size, loss_info.class_num);
  context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
