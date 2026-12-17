/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "src/litert/kernel/dsp/kernel/mod.h"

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
using mindspore::schema::PrimitiveType_Mod;

namespace mindspore::kernel {
namespace {
constexpr size_t kXIdx = 0;
constexpr size_t kYIdx = 1;
constexpr size_t kOutIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();
// One element per axis at most: a shape of one is the one that grows to the shape of the other operand.
constexpr int64_t kBroadcastUnit = 1;

bool IsSupportedModDtype(TypeId dtype) {
  if (dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 || dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int ModDSPKernel::Prepare() { return CheckSpecs(); }

int ModDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Mod kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "Mod expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Mod expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kXIdx], in_tensors_[kYIdx],
                                                            out_tensors_[kOutIdx]};
  const std::array<const char *, kTensorCount> names = {"dividend", "divisor", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Mod " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = tensors[0]->data_type();
  if (!IsSupportedModDtype(data_type)) {
    MS_LOG(ERROR) << "Mod unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device is told one width and reads all three buffers with it.
  const auto other_width = std::find_if(tensors.begin() + 1, tensors.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (other_width != tensors.end()) {
    MS_LOG(ERROR) << "Mod " << names[static_cast<size_t>(other_width - tensors.begin())] << " is width "
                  << static_cast<int>((*other_width)->data_type()) << " against the dividend width "
                  << static_cast<int>(data_type) << "; the device reads every operand as one type.";
    return RET_ERROR;
  }
  const auto elements = tensors[0]->ElementsNum();
  if (elements <= 0 || elements > kMaxElements) {
    MS_LOG(ERROR) << "Mod dividend holds " << elements << " elements, which the device counts in an int above zero.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ModDSPKernel::CheckBroadcast() const {
  const auto &x_shape = in_tensors_[kXIdx]->shape();
  const auto &y_shape = in_tensors_[kYIdx]->shape();
  const auto &out_shape = out_tensors_[kOutIdx]->shape();
  const auto rank = std::max(x_shape.size(), y_shape.size());
  if (out_shape.size() != rank) {
    MS_LOG(ERROR) << "Mod output has rank " << out_shape.size() << " against the " << rank
                  << " the operands broadcast to.";
    return RET_ERROR;
  }
  // The operands are lined up on their last axis. An axis that is not the one that grows has to match the result, and
  // the result cannot be wider there than the larger of the two operands: with both of them one, one element is all the
  // device has to read, so a wider result would walk past their buffers.
  const std::array<const std::vector<int> *, kInputTensorCount> shapes = {&x_shape, &y_shape};
  for (size_t dim = 0; dim < rank; ++dim) {
    const int64_t expected = out_shape[rank - 1 - dim];
    int64_t largest = kBroadcastUnit;
    for (size_t operand = 0; operand < kInputTensorCount; ++operand) {
      const auto &shape = *shapes[operand];
      const int64_t extent = shape.size() <= dim ? kBroadcastUnit : shape[shape.size() - 1 - dim];
      if (extent != kBroadcastUnit && extent != expected) {
        MS_LOG(ERROR) << "Mod operand " << operand << " holds " << extent << " at trailing axis offset " << dim
                      << " against the " << expected << " of the result, and it is neither one nor that count.";
        return RET_ERROR;
      }
      largest = std::max(largest, extent);
    }
    if (expected != largest) {
      MS_LOG(ERROR) << "Mod result holds " << expected << " at trailing axis offset " << dim
                    << ", which the operands only broadcast to " << largest << " there.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int ModDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return CheckBroadcast();
}

int ModDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *dividend = in_tensors_[kXIdx];
  auto *divisor = in_tensors_[kYIdx];
  auto *output = out_tensors_[kOutIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Mod DSP allocator is null.";
    return RET_ERROR;
  }
  if (dividend->data() == nullptr || divisor->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "Mod dividend, divisor or output data is null.";
    return RET_ERROR;
  }
  const uint64_t x_ptr = allocator->GetDeviceMemPtr(dividend->data());
  const uint64_t y_ptr = allocator->GetDeviceMemPtr(divisor->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (x_ptr == 0 || y_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "Mod device pointer for " << (x_ptr == 0 ? "dividend" : (y_ptr == 0 ? "divisor" : "output"))
                  << " is null.";
    return RET_ERROR;
  }
  auto x_shape = dividend->shape();
  auto y_shape = divisor->shape();
  auto out_shape = output->shape();
  const int ret = mod_func(x_ptr, y_ptr, out_ptr, x_shape.data(), static_cast<int>(x_shape.size()), y_shape.data(),
                           static_cast<int>(y_shape.size()), out_shape.data(), static_cast<int>(out_shape.size()),
                           static_cast<unsigned int>(core_mask_), static_cast<int>(dividend->data_type()),
                           static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Mod run failed, ret=" << ret << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Mod, DSPKernelCreator<ModDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Mod, DSPKernelCreator<ModDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Mod, DSPKernelCreator<ModDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Mod, DSPKernelCreator<ModDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8 and fp64. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Mod, DSPKernelCreator<ModDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Mod, DSPKernelCreator<ModDSPKernel>)
#endif
}  // namespace mindspore::kernel
