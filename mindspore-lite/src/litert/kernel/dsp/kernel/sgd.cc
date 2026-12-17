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

#include "src/litert/kernel/dsp/kernel/sgd.h"

#include <cstdint>
#include <cstring>
#include <limits>

#include "src/common/utils.h"
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/optimizer.h"
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SGD;

namespace mindspore::kernel {
namespace {
constexpr float kStatFirstStepThreshold = 0.0f;
constexpr int kNesterovEnabled = 1;
constexpr int kNesterovDisabled = 0;

int CheckFloatScalar(const lite::Tensor *tensor, const char *name) {
  if (tensor == nullptr) {
    MS_LOG(ERROR) << "SGD " << name << " tensor is null.";
    return RET_ERROR;
  }
  if (tensor->data_type() != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "SGD " << name << " must be float32, got data type " << tensor->data_type() << ".";
    return RET_ERROR;
  }
  if (tensor->ElementsNum() != kSgdScalarElements) {
    MS_LOG(ERROR) << "SGD " << name << " must hold exactly " << kSgdScalarElements << " element, got "
                  << tensor->ElementsNum() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

// sgd_func takes the learning rate, dampening, moment and weight decay as host floats instead of
// device buffers, so the three scalar inputs have to be read on the host.
int ReadFloatScalar(const lite::Tensor *tensor, const char *name, float *value) {
  if (CheckFloatScalar(tensor, name) != RET_OK) {
    return RET_ERROR;
  }
  const auto *data = reinterpret_cast<const float *>(tensor->data());
  if (data == nullptr) {
    MS_LOG(ERROR) << "SGD " << name << " data is null.";
    return RET_ERROR;
  }
  *value = data[0];
  return RET_OK;
}

int CheckDataTensors(const std::vector<lite::Tensor *> &in_tensors) {
  const lite::Tensor *weight = in_tensors[kSgdWeightIdx];
  const lite::Tensor *gradient = in_tensors[kSgdGradientIdx];
  const lite::Tensor *accumulate = in_tensors[kSgdAccumulateIdx];
  if (weight == nullptr || gradient == nullptr || accumulate == nullptr) {
    MS_LOG(ERROR) << "SGD weight, gradient or accumulate tensor is null.";
    return RET_ERROR;
  }
  const auto data_type = weight->data_type();
  if (data_type != kNumberTypeFloat32 && data_type != kNumberTypeFloat16) {
    MS_LOG(ERROR) << "SGD only supports float32 and float16 weights, got data type " << data_type << ".";
    return RET_ERROR;
  }
  if (gradient->data_type() != data_type || accumulate->data_type() != data_type) {
    MS_LOG(ERROR) << "SGD gradient and accumulate must share the weight data type " << data_type << ", got gradient "
                  << gradient->data_type() << " and accumulate " << accumulate->data_type() << ".";
    return RET_ERROR;
  }
  if (weight->shape() != gradient->shape() || weight->shape() != accumulate->shape()) {
    MS_LOG(ERROR) << "SGD weight, gradient and accumulate must have the same shape.";
    return RET_ERROR;
  }
  if (weight->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "SGD weight is empty.";
    return RET_ERROR;
  }
  // sgd_func takes the element range as two 32-bit ints, so a longer tensor would silently be
  // truncated and leave part of the weight untouched.
  if (weight->ElementsNum() > std::numeric_limits<int>::max()) {
    MS_LOG(ERROR) << "SGD weight has " << weight->ElementsNum() << " elements, more than the "
                  << std::numeric_limits<int>::max() << " the DSP kernel can address.";
    return RET_ERROR;
  }
  return RET_OK;
}

int CheckScalarTensors(const std::vector<lite::Tensor *> &in_tensors) {
  if (CheckFloatScalar(in_tensors[kSgdLrIdx], "learning rate") != RET_OK ||
      CheckFloatScalar(in_tensors[kSgdMomentIdx], "moment") != RET_OK ||
      CheckFloatScalar(in_tensors[kSgdStatIdx], "stat") != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

int CheckParameter(const OpParameter *op_parameter) {
  if (op_parameter == nullptr) {
    MS_LOG(ERROR) << "SGD parameter is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const SgdParameter *>(op_parameter);
  if (param->dampening_ < 0.0f) {
    MS_LOG(ERROR) << "SGD dampening must be at least 0.0, got " << param->dampening_ << ".";
    return RET_ERROR;
  }
  // Same contract as SgdCPUKernel::Prepare: nesterov needs a zero dampening.
  if (param->use_nesterov_ && param->dampening_ > 0.0f) {
    MS_LOG(ERROR) << "SGD nesterov requires dampening 0.0, got " << param->dampening_ << ".";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

int SgdDSPKernel::Prepare() {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "Get allocator failed!";
    return RET_ERROR;
  }
  return RET_OK;
}

int SgdDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_6) {
    MS_LOG(ERROR) << "SGD expects " << INPUT_TENSOR_SIZE_6 << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SGD expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (CheckDataTensors(in_tensors_) != RET_OK || CheckScalarTensors(in_tensors_) != RET_OK) {
    return RET_ERROR;
  }
  return CheckParameter(op_parameter_);
}

// The first optimizer step has its own formula in SgdCPUKernel::DoSgdInit: accumulate is seeded
// from the post-decay gradient and no momentum history is applied. sgd_func has no first-step form,
// but clearing accumulate turns its formula into the first-step one, because with acc == 0
//   acc = grad * (1 - dampening)  ->  grad   (dampening forced to 0 below)
//   w -= (nesterov ? acc * moment + grad : acc) * lr
//      = (nesterov ? (moment + 1) : 1) * grad * lr
// which is exactly DoSgdInit for every moment/nesterov combination.
int SgdDSPKernel::MarkFirstStepDone(void *accumulate_host, const void *gradient_host, size_t tensor_bytes) {
  // armc always folds weight decay into the gradient, so re-seed accumulate from the updated
  // gradient to match DoSgdInit. Doing it unconditionally also covers moment <= 0, where the device
  // keeps the momentum branch untaken and leaves accumulate alone.
  std::memcpy(accumulate_host, gradient_host, tensor_bytes);
  auto *stat_data = reinterpret_cast<float *>(in_tensors_[kSgdStatIdx]->MutableData());
  if (stat_data == nullptr) {
    MS_LOG(ERROR) << "SGD stat data is null.";
    return RET_ERROR;
  }
  stat_data[0] = 0.0f;
  return RET_OK;
}

int SgdDSPKernel::Run() {
  auto *param = reinterpret_cast<SgdParameter *>(op_parameter_);
  float learning_rate = 0.0f;
  float moment = 0.0f;
  float stat = 0.0f;
  if (ReadFloatScalar(in_tensors_[kSgdLrIdx], "learning rate", &learning_rate) != RET_OK ||
      ReadFloatScalar(in_tensors_[kSgdMomentIdx], "moment", &moment) != RET_OK ||
      ReadFloatScalar(in_tensors_[kSgdStatIdx], "stat", &stat) != RET_OK) {
    return RET_ERROR;
  }

  lite::Tensor *weight = in_tensors_[kSgdWeightIdx];
  lite::Tensor *accumulate = in_tensors_[kSgdAccumulateIdx];
  lite::Tensor *gradient = in_tensors_[kSgdGradientIdx];
  // Checked again: a re-inferred shape can reach Run without a new CheckSpecs, while the byte count below is used
  // to clear and re-seed accumulate and to read gradient, so all three operands have to agree here as well.
  if (weight->shape() != gradient->shape() || weight->shape() != accumulate->shape()) {
    MS_LOG(ERROR) << "SGD weight, gradient and accumulate must have the same shape at run time.";
    return RET_ERROR;
  }
  const int64_t elements_num = weight->ElementsNum();
  if (elements_num <= 0) {
    MS_LOG(ERROR) << "SGD weight is empty at run time.";
    return RET_ERROR;
  }
  const size_t tensor_bytes = static_cast<size_t>(elements_num) * lite::DataTypeSize(weight->data_type());
  void *accumulate_host = accumulate->MutableData();
  void *gradient_host = gradient->MutableData();
  if (accumulate_host == nullptr || gradient_host == nullptr) {
    MS_LOG(ERROR) << "SGD accumulate or gradient data is null.";
    return RET_ERROR;
  }

  const bool first_step = stat > kStatFirstStepThreshold;
  if (first_step) {
    std::memset(accumulate_host, 0, tensor_bytes);
  }
  const float dampening = first_step ? 0.0f : param->dampening_;
  const int nesterov = param->use_nesterov_ ? kNesterovEnabled : kNesterovDisabled;

  uint64_t weight_device_ptr = allocator_->GetDeviceMemPtr(weight->data());
  uint64_t accumulate_device_ptr = allocator_->GetDeviceMemPtr(accumulate->data());
  uint64_t gradient_device_ptr = allocator_->GetDeviceMemPtr(gradient->data());
  if (weight_device_ptr == 0 || accumulate_device_ptr == 0 || gradient_device_ptr == 0) {
    MS_LOG(ERROR) << "SGD device memory pointer is null.";
    return RET_ERROR;
  }

  int ret = sgd_func(weight_device_ptr, accumulate_device_ptr, gradient_device_ptr, learning_rate, dampening, moment,
                     param->weight_decay_, 0, static_cast<int>(elements_num), nesterov, core_mask_,
                     static_cast<int>(weight->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " Run failed!";
    return RET_ERROR;
  }

  if (first_step && MarkFirstStepDone(accumulate_host, gradient_host, tensor_bytes) != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SGD, DSPKernelCreator<SgdDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SGD, DSPKernelCreator<SgdDSPKernel>)
#endif

// FT78 only lists float32 for SGD, which the unconditional registration above already covers.
}  // namespace mindspore::kernel
