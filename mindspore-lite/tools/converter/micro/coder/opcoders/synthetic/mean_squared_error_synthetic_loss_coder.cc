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

#include "tools/converter/micro/coder/opcoders/synthetic/mean_squared_error_synthetic_loss_coder.h"
#include <string>
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"

namespace mindspore::lite::micro {
int MeanSquaredErrorSyntheticLossCoder::DoCodeWithGradient(CoderContext *context, const std::string &loss_seed_addr) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");
  MS_CHECK_TRUE_MSG(!loss_seed_addr.empty(), RET_ERROR, "MSE loss seed address is empty.");

  LossCodegenInfo loss_info;
  MS_CHECK_RET_CODE(PrepareMseLossCodegenInfo(Configurator::GetInstance()->train_param(), &loss_info),
                    "prepare MSE loss codegen info failed.");
  const auto prediction_addr = allocator_->GetRuntimeAddr(loss_info.loss_input);
  const auto target_addr = allocator_->GetRuntimeAddr(loss_info.label);
  const auto loss_output_addr = allocator_->GetRuntimeAddr(loss_info.loss_output);
  MS_CHECK_TRUE_MSG(!prediction_addr.empty(), RET_ERROR, "MSE prediction address is empty.");
  MS_CHECK_TRUE_MSG(!target_addr.empty(), RET_ERROR, "MSE target address is empty.");
  MS_CHECK_TRUE_MSG(!loss_output_addr.empty(), RET_ERROR, "MSE loss output address is empty.");

  Collect(context, {"nnacl_c/fp32_grad/mse_loss_fp32.h"}, {"mse_loss_fp32.c"});

  Serializer code;
  code.precision(kPrecision);
  code << "    /* TrainingGraph loss seed: addr=" << loss_seed_addr << " */\n";
  code << "    /* training loss: MeanSquaredError */\n";
  code.CodeFunction("MseLossFp32", prediction_addr, target_addr, loss_output_addr, loss_seed_addr,
                    loss_info.element_num);
  context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
