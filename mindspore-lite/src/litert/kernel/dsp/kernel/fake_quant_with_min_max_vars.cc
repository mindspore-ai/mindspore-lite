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

#include "src/litert/kernel/dsp/kernel/fake_quant_with_min_max_vars.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_FakeQuantWithMinMaxVars;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kMinIdx = 1;
constexpr size_t kMaxIdx = 2;
constexpr size_t kOutputIdx = 0;
// MindSpore declares the operator as (x, min, max): the two bounds are operands,
// not attributes, so a node with any other arity is not this operator.
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kBoundTensorCount = 2;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// Each bound is a one element fp32 tensor. The library takes the two bounds as
// plain floats and narrows them itself when the activations are half width, so
// they stay fp32 whatever the activation dtype is.
constexpr int64_t kBoundElements = 1;
constexpr TypeId kBoundDataType = kNumberTypeFloat32;
// The device quantizes to 8 bits over [0, 255] asymmetrically, which is what
// num_bits=8 with narrow_range=false stands for. Lite carries no
// FakeQuantWithMinMaxVars parameter struct, so those two schema attributes never
// reach a kernel and the operator is served with the defaults it is defined by.
constexpr int kQuantMin = 0;
constexpr int kQuantMax = 255;
constexpr int kNotSymmetric = 0;
// The device counts the elements in an int, so a longer tensor cannot be described.
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();

bool IsSupportedFakeQuantDtype(TypeId dtype) {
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
}  // namespace

// DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and
// DSPKernel::ReSize only re-runs Prepare, so the contract is settled here as well
// as at creation.
int FakeQuantWithMinMaxVarsDSPKernel::Prepare() { return CheckSpecs(); }

int FakeQuantWithMinMaxVarsDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars expects " << kInputTensorCount << " inputs (x, min, max), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars expects " << kOutputTensorCount << " output, got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], in_tensors_[kMinIdx],
                                                            in_tensors_[kMaxIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedFakeQuantDtype(data_type)) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device writes the dequantized value back in the width it read, so an
  // output of another width would not hold what the kernel puts there.
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type)
                  << "; the device writes in the width it reads.";
    return RET_ERROR;
  }
  const std::array<const lite::Tensor *, kBoundTensorCount> bounds = {in_tensors_[kMinIdx], in_tensors_[kMaxIdx]};
  const auto wrong_bound = std::find_if(bounds.begin(), bounds.end(), [](const lite::Tensor *bound) {
    return bound->data_type() != kBoundDataType || bound->ElementsNum() != kBoundElements;
  });
  if (wrong_bound != bounds.end()) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars bound " << static_cast<size_t>(wrong_bound - bounds.begin())
                  << " is dtype " << static_cast<int>((*wrong_bound)->data_type()) << " holding "
                  << (*wrong_bound)->ElementsNum() << " values; both bounds are one fp32 scalar each.";
    return RET_ERROR;
  }
  return RET_OK;
}

int FakeQuantWithMinMaxVarsDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto elements = input->ElementsNum();
  if (elements <= 0) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars input holds " << elements << " elements.";
    return RET_ERROR;
  }
  if (elements > kMaxElements) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars input holds " << elements << " elements, past the " << kMaxElements
                  << " the device counts in an int.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->ElementsNum() != elements) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars output holds " << out_tensors_[kOutputIdx]->ElementsNum()
                  << " elements against the input " << elements << "; quantization keeps the shape.";
    return RET_ERROR;
  }
  // Bounds that are already known are settled here as well. A degenerate range has to leave the operator to the
  // CPU at creation, because a Run that fails after the kernel was built fails the whole subgraph instead.
  if (in_tensors_[kMinIdx]->data() != nullptr && in_tensors_[kMaxIdx]->data() != nullptr) {
    float min_value = 0.0f;
    float max_value = 0.0f;
    if (ReadBounds(&min_value, &max_value) != RET_OK) {
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int FakeQuantWithMinMaxVarsDSPKernel::ReadBounds(float *min_value, float *max_value) const {
  if (min_value == nullptr || max_value == nullptr) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars bound output is null.";
    return RET_ERROR;
  }
  const auto *min_tensor = in_tensors_[kMinIdx];
  const auto *max_tensor = in_tensors_[kMaxIdx];
  if (min_tensor->data() == nullptr || max_tensor->data() == nullptr) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars bound data is null.";
    return RET_ERROR;
  }
  *min_value = *reinterpret_cast<const float *>(min_tensor->data());
  *max_value = *reinterpret_cast<const float *>(max_tensor->data());
  // The library divides by their difference, so an empty range would not be a
  // quantization at all, and a not-a-number bound fails the same test.
  if (!(*max_value > *min_value)) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVars max " << *max_value << " does not exceed min " << *min_value << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int FakeQuantWithMinMaxVarsDSPKernel::Run() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsDSPKernel allocator is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsDSPKernel device pointer for " << (input_ptr == 0 ? "input" : "output")
                  << " is null.";
    return RET_ERROR;
  }
  float min_value = 0.0f;
  float max_value = 0.0f;
  if (ReadBounds(&min_value, &max_value) != RET_OK) {
    return RET_ERROR;
  }
  const auto length = static_cast<int>(input->ElementsNum());
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret =
    fake_quant_with_min_max_vars_func(input_ptr, output_ptr, min_value, max_value, length, kQuantMin, kQuantMax,
                                      kNotSymmetric, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_FakeQuantWithMinMaxVars,
           DSPKernelCreator<FakeQuantWithMinMaxVarsDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_FakeQuantWithMinMaxVars,
           DSPKernelCreator<FakeQuantWithMinMaxVarsDSPKernel>)
#endif

// FT78 carries no width for this operator beyond the fp32 registered above, so there is nothing to add under
// a macro of its own.
}  // namespace mindspore::kernel
