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

#include "src/litert/kernel/cpu/int8/fill_int8_cpu_kernel.h"
#include "schema/model_generated.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Fill;

namespace mindspore::kernel {
int FillInt8CPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), C2NUM);
  CHECK_NULL_RETURN(in_tensors_.at(FIRST_INPUT));
  CHECK_NULL_RETURN(out_tensors_.at(FIRST_INPUT));
  if (in_tensors_[FIRST_INPUT]->data_type() != mindspore::kNumberTypeInt8 ||
      out_tensors_[FIRST_INPUT]->data_type() != mindspore::kNumberTypeInt8) {
    MS_LOG(ERROR) << "FillInt8 dtype error: input " << in_tensors_[FIRST_INPUT]->data_type() << ", output "
                  << out_tensors_[FIRST_INPUT]->data_type();
    return RET_ERROR;
  }

  auto in_quant_args = in_tensors_.at(FIRST_INPUT)->quant_params();
  MS_CHECK_TRUE_MSG(!in_quant_args.empty(), RET_ERROR, "FillInt8 input quant params empty");
  quant_arg_.in_scale_ = static_cast<float>(in_quant_args.front().scale);
  quant_arg_.in_zp_ = in_quant_args.front().zeroPoint;

  auto out_quant_args = out_tensors_.at(FIRST_INPUT)->quant_params();
  MS_CHECK_TRUE_MSG(!out_quant_args.empty(), RET_ERROR, "FillInt8 output quant params empty");
  quant_arg_.out_scale_ = static_cast<float>(out_quant_args.front().scale);
  quant_arg_.out_zp_ = out_quant_args.front().zeroPoint;

  if (quant_arg_.out_scale_ <= 0.0f) {
    MS_LOG(ERROR) << "FillInt8 output scale invalid: " << quant_arg_.out_scale_;
    return RET_ERROR;
  }

  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int FillInt8CPUKernel::ReSize() { return RET_OK; }

int FillInt8CPUKernel::Run() {
  auto in_tensor = in_tensors_.at(FIRST_INPUT);
  CHECK_NULL_RETURN(in_tensor);
  auto out_tensor = out_tensors_.at(FIRST_INPUT);
  CHECK_NULL_RETURN(out_tensor);
  auto input_data = static_cast<int8_t *>(in_tensor->MutableData());
  CHECK_NULL_RETURN(input_data);
  auto output_data = static_cast<int8_t *>(out_tensor->MutableData());
  CHECK_NULL_RETURN(output_data);
  int output_size = static_cast<int>(out_tensor->ElementsNum());
  FillInt8(output_data, output_size, input_data, &quant_arg_);
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_Fill, LiteKernelCreator<FillInt8CPUKernel>)
}  // namespace mindspore::kernel
