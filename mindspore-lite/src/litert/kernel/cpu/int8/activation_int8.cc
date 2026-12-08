/**
 * Copyright 2020-2026 Huawei Technologies Co., Ltd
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

#include "src/litert/allocator_dispatch.h"
#include "src/litert/kernel/cpu/int8/relux_int8.h"
#include "src/litert/kernel/cpu/int8/hswish_int8.h"
#include "src/litert/kernel/cpu/int8/hsigmoid_int8.h"
#include "src/litert/kernel/cpu/int8/sigmoid_int8.h"
#include "src/litert/kernel/cpu/int8/tanh_int8.h"
#include "src/litert/kernel/cpu/int8/swish_int8_cpu_kernel.h"
#include "src/litert/kernel/cpu/int8/leaky_relu_int8.h"
#include "src/litert/kernel/cpu/int8/celu_int8.h"
#include "src/litert/kernel/cpu/int8/elu_int8.h"
#include "src/litert/kernel/cpu/int8/gelu_int8.h"
#include "src/litert/kernel/cpu/int8/hard_tanh_int8_cpu_kernel.h"
#include "schema/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Activation;

namespace mindspore::kernel {
kernel::LiteKernel *CpuActivationInt8KernelCreator(const std::vector<lite::Tensor *> &inputs,
                                                   const std::vector<lite::Tensor *> &outputs, OpParameter *parameter,
                                                   const lite::InnerContext *ctx, const KernelKey &desc) {
  if (parameter == nullptr) {
    MS_LOG(ERROR) << "parameter is nullptr";
    return nullptr;
  }
  MS_ASSERT(inputs.at(0));
  auto type = (reinterpret_cast<ActivationParameter *>(parameter))->type_;
  kernel::LiteKernel *kernel = nullptr;
  switch (static_cast<schema::ActivationType>(type)) {
    case schema::ActivationType_RELU:
      kernel = new (std::nothrow) ReluInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_RELU6:
      kernel = new (std::nothrow) Relu6Int8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_HSWISH:
      kernel = new (std::nothrow) HswishInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_HSIGMOID:
      kernel = new (std::nothrow) HardSigmoidInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_SIGMOID:
      kernel = new (std::nothrow) SigmoidInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_LEAKY_RELU:
      kernel = new (std::nothrow) LeakyReluInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_CELU:
      kernel = new (std::nothrow) CeluInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_ELU:
      kernel = new (std::nothrow) EluInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_GELU:
      kernel = new (std::nothrow) GeluInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_TANH:
      kernel = new (std::nothrow) TanhInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_HARD_TANH:
      kernel = new (std::nothrow) HardTanhInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    case schema::ActivationType_SWISH:
      kernel = new (std::nothrow) SwishInt8CPUKernel(parameter, inputs, outputs, ctx);
      break;
    default:
      break;
  }
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "Create kernel failed";
    MSLiteFree(parameter);
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_Activation, CpuActivationInt8KernelCreator)
}  // namespace mindspore::kernel
