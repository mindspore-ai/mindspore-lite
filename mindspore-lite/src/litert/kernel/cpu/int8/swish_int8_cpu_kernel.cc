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

#include "src/litert/kernel/cpu/int8/swish_int8_cpu_kernel.h"
#include <cmath>
#include <limits>
#include <algorithm>
#include "nnacl_c/int8/swish_int8.h"
#include "nnacl_c/activation_parameter.h"
#include "schema/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::ActivationType_SWISH;

namespace mindspore::kernel {
// Mirrors SwishInt8Coder::CalculateSwishTableList
static void CalculateSwishTableList(int8_t *table, const lite::LiteQuantParam &input_quant,
                                    const lite::LiteQuantParam &output_quant, float alpha) {
  int32_t min_value = std::numeric_limits<int8_t>::min();
  int32_t max_value = std::numeric_limits<int8_t>::max();

  for (int i = min_value; i <= max_value; ++i) {
    // swish(x) = x * sigmoid(alpha * x) = x / (1 + exp(-alpha * x))
    const float real_input_value = input_quant.scale * (i - input_quant.zeroPoint);
    const float swish_value = real_input_value / (1.0f + std::exp(-alpha * real_input_value));
    const int32_t quantized =
      static_cast<int32_t>(std::round(swish_value / output_quant.scale) + output_quant.zeroPoint);
    int8_t out_value = static_cast<int8_t>(std::max(std::min(quantized, max_value), min_value));
    const size_t index = static_cast<size_t>(i + 128);
    table[index] = out_value;
  }
}

int SwishInt8CPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), C1NUM);
  CHECK_LESS_RETURN(out_tensors_.size(), C1NUM);
  CHECK_NULL_RETURN(in_tensors_[0]);
  CHECK_NULL_RETURN(out_tensors_[0]);
  if (in_tensors_[0]->data_type() != mindspore::kNumberTypeInt8 ||
      out_tensors_[0]->data_type() != mindspore::kNumberTypeInt8) {
    MS_LOG(ERROR) << "Datatype error, input0 data_type is " << in_tensors_[0]->data_type() << ", output data_type is "
                  << out_tensors_[0]->data_type();
    return RET_ERROR;
  }
  lite::Tensor *input = in_tensors_.at(0);
  lite::Tensor *output = out_tensors_.at(0);
  const auto input_quant_args = input->quant_params();
  const auto output_quant_args = output->quant_params();
  MS_CHECK_TRUE_RET(!input_quant_args.empty() && !output_quant_args.empty(), RET_ERROR);
  const float alpha = reinterpret_cast<ActivationParameter *>(op_parameter_)->alpha_;
  CalculateSwishTableList(table_list_, input_quant_args.front(), output_quant_args.front(), alpha);
  return RET_OK;
}

int SwishInt8CPUKernel::ReSize() { return RET_OK; }

int SwishInt8CPUKernel::DoActivation(int task_id) {
  auto input_addr = reinterpret_cast<int8_t *>(in_tensors_.at(0)->MutableData());
  MS_ASSERT(input_addr);
  auto output_addr = reinterpret_cast<int8_t *>(out_tensors_.at(0)->MutableData());
  MS_ASSERT(output_addr);
  auto length = in_tensors_.at(0)->ElementsNum();
  int stride = UP_DIV(length, op_parameter_->thread_num_);
  int count = MSMIN(stride, length - stride * task_id);

  auto ret = SwishInt8(input_addr + stride * task_id, count, output_addr + stride * task_id, table_list_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "DoActivation swish int8 task_id " << task_id << " failed.";
    return ret;
  }
  return RET_OK;
}

int SwishInt8Run(void *cdata, int task_id, float, float) {
  auto activation_kernel = reinterpret_cast<SwishInt8CPUKernel *>(cdata);
  auto error_code = activation_kernel->DoActivation(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "SwishInt8Run error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int SwishInt8CPUKernel::Run() {
  int error_code = ParallelLaunch(this->ms_context_, SwishInt8Run, this, op_parameter_->thread_num_);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "SwishInt8Run function error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace mindspore::kernel
