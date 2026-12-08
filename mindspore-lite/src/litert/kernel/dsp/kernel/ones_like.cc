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
#include "src/litert/kernel/dsp/kernel/ones_like.h"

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
using mindspore::schema::PrimitiveType_OnesLike;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();

bool IsSupportedOnesLikeDtype(TypeId dtype) {
  if (dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 || dtype == kNumberTypeFloat32 ||
      dtype == kNumberTypeComplex64) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int OnesLikeDSPKernel::Prepare() { return CheckSpecs(); }

int OnesLikeDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "OnesLike kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "OnesLike expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "OnesLike expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], out_tensors_[kOutputIdx]};
  const std::array<const char *, kTensorCount> names = {"input", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "OnesLike " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = tensors[0]->data_type();
  if (!IsSupportedOnesLikeDtype(data_type)) {
    MS_LOG(ERROR) << "OnesLike unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device writes the result in the width it is told, which is the width of the input.
  if (tensors[1]->data_type() != data_type) {
    MS_LOG(ERROR) << "OnesLike output dtype " << static_cast<int>(tensors[1]->data_type()) << " against the input "
                  << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  const auto elements = tensors[0]->ElementsNum();
  if (elements <= 0 || elements > kMaxElements) {
    MS_LOG(ERROR) << "OnesLike input holds " << elements << " elements, which the device counts in an int above zero.";
    return RET_ERROR;
  }
  // The result keeps the shape, so a buffer of another geometry is not its result even when the counts agree;
  // zeros_like compares the shapes before the counts for the same reason.
  if (tensors[1]->shape() != tensors[0]->shape()) {
    MS_LOG(ERROR) << "OnesLike output shape holds " << tensors[1]->ElementsNum() << " elements against the " << elements
                  << " of the input; the result keeps the input's shape.";
    return RET_ERROR;
  }
  if (tensors[1]->ElementsNum() != elements) {
    MS_LOG(ERROR) << "OnesLike output holds " << tensors[1]->ElementsNum() << " elements against the input " << elements
                  << "; the result keeps the shape.";
    return RET_ERROR;
  }
  return RET_OK;
}

int OnesLikeDSPKernel::CheckSpecs() { return CheckOperands(); }

int OnesLikeDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "OnesLike DSP allocator is null.";
    return RET_ERROR;
  }
  if (output->data() == nullptr) {
    MS_LOG(ERROR) << "OnesLike output data is null.";
    return RET_ERROR;
  }
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (output_ptr == 0) {
    MS_LOG(ERROR) << "OnesLike output device pointer is null.";
    return RET_ERROR;
  }
  const auto length = static_cast<uint64_t>(input->ElementsNum());
  const int ret = ones_like_func(output_ptr, length, static_cast<unsigned int>(core_mask_),
                                 static_cast<int>(output->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "OnesLike run failed, ret=" << ret << ", elements=" << length << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_OnesLike, DSPKernelCreator<OnesLikeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_OnesLike, DSPKernelCreator<OnesLikeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_OnesLike, DSPKernelCreator<OnesLikeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_OnesLike, DSPKernelCreator<OnesLikeDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_OnesLike, DSPKernelCreator<OnesLikeDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_OnesLike, DSPKernelCreator<OnesLikeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_OnesLike, DSPKernelCreator<OnesLikeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_OnesLike, DSPKernelCreator<OnesLikeDSPKernel>)
#endif
}  // namespace mindspore::kernel
