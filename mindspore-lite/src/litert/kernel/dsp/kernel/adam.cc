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

#include "src/litert/kernel/dsp/kernel/adam.h"

#include <algorithm>
#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/optimizer.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Adam;

namespace mindspore::kernel {
namespace {
constexpr int kNesterovEnabled = 1;
constexpr int kNesterovDisabled = 0;
constexpr int kUpdateStart = 0;
constexpr float kPowerLimit = 1.0f;

bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
  return false;
}

bool HasUnsettledDims(const std::vector<int> &shape) {
  return std::find_if(shape.begin(), shape.end(), [](int dim) { return dim < 0; }) != shape.end();
}

// Whether every tensor carries a shape the checks can index; an unsettled graph still hands out -1.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    if (tensor == nullptr) {
      return true;
    }
    return HasUnsettledDims(tensor->shape());
  });
  return guessing == tensors.end();
}

bool HasPositiveExtents(const std::vector<int> &shape) {
  return std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; }) == shape.end();
}

int CheckScalarTensor(const lite::Tensor *tensor, const char *name) {
  if (tensor == nullptr) {
    MS_LOG(ERROR) << "Adam " << name << " tensor is null.";
    return RET_ERROR;
  }
  if (tensor->data_type() != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "Adam " << name << " must be float32, got data type " << static_cast<int>(tensor->data_type())
                  << ".";
    return RET_ERROR;
  }
  if (tensor->ElementsNum() != kAdamScalarElements) {
    MS_LOG(ERROR) << "Adam " << name << " must hold " << kAdamScalarElements << " element, got "
                  << tensor->ElementsNum() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int CheckScalarTensors(const std::vector<lite::Tensor *> &in_tensors) {
  if (CheckScalarTensor(in_tensors[kAdamBeta1PowerIdx], "beta1_power") != RET_OK ||
      CheckScalarTensor(in_tensors[kAdamBeta2PowerIdx], "beta2_power") != RET_OK ||
      CheckScalarTensor(in_tensors[kAdamLearningRateIdx], "learning_rate") != RET_OK ||
      CheckScalarTensor(in_tensors[kAdamBeta1Idx], "beta1") != RET_OK ||
      CheckScalarTensor(in_tensors[kAdamBeta2Idx], "beta2") != RET_OK ||
      CheckScalarTensor(in_tensors[kAdamEpsilonIdx], "epsilon") != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

int CheckDeviceTensors(const std::vector<lite::Tensor *> &in_tensors, const std::vector<lite::Tensor *> &out_tensors) {
  const auto *weight = in_tensors[kAdamWeightIdx];
  const auto *moment1 = in_tensors[kAdamMoment1stIdx];
  const auto *moment2 = in_tensors[kAdamMoment2ndIdx];
  const auto *gradient = in_tensors[kAdamGradientIdx];
  const auto *output = out_tensors[kAdamOutputIdx];
  if (weight == nullptr || moment1 == nullptr || moment2 == nullptr || gradient == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "Adam weight, moments, gradient or output tensor is null.";
    return RET_ERROR;
  }
  const auto dtype = weight->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "Adam unsupported weight data type " << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  if (moment1->data_type() != dtype || moment2->data_type() != dtype || gradient->data_type() != dtype) {
    MS_LOG(ERROR) << "Adam weight, moments and gradient must share data type " << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != dtype) {
    MS_LOG(ERROR) << "Adam output data type " << static_cast<int>(output->data_type())
                  << " differs from weight data type " << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  const auto weight_shape = weight->shape();
  if (moment1->shape() != weight_shape || moment2->shape() != weight_shape || gradient->shape() != weight_shape) {
    MS_LOG(ERROR) << "Adam weight, moments and gradient must share one shape.";
    return RET_ERROR;
  }
  if (!HasPositiveExtents(weight_shape)) {
    MS_LOG(ERROR) << "Adam weight shape holds a non-positive extent.";
    return RET_ERROR;
  }
  if (weight->ElementsNum() <= 0 || weight->ElementsNum() > std::numeric_limits<int>::max()) {
    MS_LOG(ERROR) << "Adam weight holds " << weight->ElementsNum() << " elements, which the device range cannot hold.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReadFloatScalar(const lite::Tensor *tensor, const char *name, float *value) {
  if (CheckScalarTensor(tensor, name) != RET_OK) {
    return RET_ERROR;
  }
  const auto *data = reinterpret_cast<const float *>(tensor->data());
  if (data == nullptr) {
    MS_LOG(ERROR) << "Adam " << name << " data is null.";
    return RET_ERROR;
  }
  *value = data[0];
  return RET_OK;
}

struct AdamScalars {
  float beta1{0.0f};
  float beta2{0.0f};
  float beta1_power{0.0f};
  float beta2_power{0.0f};
  float eps{0.0f};
  float learning_rate{0.0f};
};

int ReadScalars(const std::vector<lite::Tensor *> &in_tensors, AdamScalars *scalars) {
  if (ReadFloatScalar(in_tensors[kAdamBeta1Idx], "beta1", &scalars->beta1) != RET_OK ||
      ReadFloatScalar(in_tensors[kAdamBeta2Idx], "beta2", &scalars->beta2) != RET_OK ||
      ReadFloatScalar(in_tensors[kAdamBeta1PowerIdx], "beta1_power", &scalars->beta1_power) != RET_OK ||
      ReadFloatScalar(in_tensors[kAdamBeta2PowerIdx], "beta2_power", &scalars->beta2_power) != RET_OK ||
      ReadFloatScalar(in_tensors[kAdamEpsilonIdx], "epsilon", &scalars->eps) != RET_OK ||
      ReadFloatScalar(in_tensors[kAdamLearningRateIdx], "learning_rate", &scalars->learning_rate) != RET_OK) {
    return RET_ERROR;
  }
  if (scalars->beta1_power >= kPowerLimit || scalars->beta2_power > kPowerLimit) {
    MS_LOG(ERROR) << "Adam requires beta1_power < 1 and beta2_power <= 1, got " << scalars->beta1_power << " and "
                  << scalars->beta2_power << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReadDevicePointers(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator,
                       const std::vector<lite::Tensor *> &in_tensors, uint64_t *weight_ptr, uint64_t *moment1_ptr,
                       uint64_t *moment2_ptr, uint64_t *gradient_ptr) {
  const auto *weight = in_tensors[kAdamWeightIdx];
  const auto *moment1 = in_tensors[kAdamMoment1stIdx];
  const auto *moment2 = in_tensors[kAdamMoment2ndIdx];
  const auto *gradient = in_tensors[kAdamGradientIdx];
  if (weight->data() == nullptr || moment1->data() == nullptr || moment2->data() == nullptr ||
      gradient->data() == nullptr) {
    MS_LOG(ERROR) << "Adam weight, moments or gradient data is null.";
    return RET_ERROR;
  }
  *weight_ptr = allocator->GetDeviceMemPtr(weight->data());
  *moment1_ptr = allocator->GetDeviceMemPtr(moment1->data());
  *moment2_ptr = allocator->GetDeviceMemPtr(moment2->data());
  *gradient_ptr = allocator->GetDeviceMemPtr(gradient->data());
  if (*weight_ptr == 0 || *moment1_ptr == 0 || *moment2_ptr == 0 || *gradient_ptr == 0) {
    MS_LOG(ERROR) << "Adam device pointer is null.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

int AdamDSPKernel::Prepare() {
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "Adam dsp runtime is null.";
    return RET_ERROR;
  }
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "Adam allocator is null.";
    return RET_ERROR;
  }
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int AdamDSPKernel::CheckSpecs() {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Adam kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kAdamInputCount) {
    MS_LOG(ERROR) << "Adam expects " << kAdamInputCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Adam expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (CheckDeviceTensors(in_tensors_, out_tensors_) != RET_OK || CheckScalarTensors(in_tensors_) != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

int AdamDSPKernel::Run() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "Adam dsp runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  auto *param = reinterpret_cast<AdamParameter *>(op_parameter_);
  if (allocator == nullptr || param == nullptr) {
    MS_LOG(ERROR) << "Adam parameter or allocator is null.";
    return RET_ERROR;
  }
  AdamScalars scalars;
  if (ReadScalars(in_tensors_, &scalars) != RET_OK) {
    return RET_ERROR;
  }
  uint64_t weight_ptr = 0;
  uint64_t moment1_ptr = 0;
  uint64_t moment2_ptr = 0;
  uint64_t gradient_ptr = 0;
  if (ReadDevicePointers(allocator, in_tensors_, &weight_ptr, &moment1_ptr, &moment2_ptr, &gradient_ptr) != RET_OK) {
    return RET_ERROR;
  }
  const auto *weight = in_tensors_[kAdamWeightIdx];
  const int dtype = static_cast<int>(weight->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int nesterov = param->use_nesterov_ ? kNesterovEnabled : kNesterovDisabled;
  const int end = static_cast<int>(weight->ElementsNum());
  const int ret = adam_func(moment1_ptr, moment2_ptr, gradient_ptr, weight_ptr, scalars.beta1, scalars.beta2,
                            scalars.beta1_power, scalars.beta2_power, scalars.eps, scalars.learning_rate, nesterov,
                            kUpdateStart, end, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Adam, DSPKernelCreator<AdamDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Adam, DSPKernelCreator<AdamDSPKernel>)
#endif
}  // namespace mindspore::kernel
