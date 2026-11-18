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

#include "src/litert/kernel/dsp/kernel/dropout.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/dropout_parameter.h"
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Dropout;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kMaskIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
// Slots of the pointer table the device call is assembled from, in the order the armc function wants them.
constexpr size_t kInputPtr = 0;
constexpr size_t kMaskPtr = 1;
constexpr size_t kOutputPtr = 2;
// The mask is read as one value per input element, so the three tensors share one length.
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// keep_prob is the fraction of elements the forward pass keeps; the survivors are scaled back by its
// reciprocal, and a keep_prob of one needs no scaling at all.
constexpr float kUnitRatio = 1.0f;
constexpr float kZeroRatio = 0.0f;
constexpr float kUnitScale = 1.0f;
// An infinity and a non-number both carry an exponent of all ones, which stays true in the bits however the
// compiler was told to think about non-finite values.
constexpr uint32_t kExponentMask = 0x7f800000U;

bool IsFiniteNumber(float value) {
  uint32_t bits = 0;
  (void)memcpy(&bits, &value, sizeof(bits));
  return (bits & kExponentMask) != kExponentMask;
}
}  // namespace

int DropoutDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "Dropout expects " << kInputTensorCount << " inputs (x, mask), got " << in_tensors_.size()
                  << ". Drawing the mask on the device, as the training form of the operator does, is not "
                     "supported; the CPU kernel keeps that node.";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Dropout expects " << kOutputTensorCount << " output, got " << out_tensors_.size()
                  << ". Returning the mask as a second output is not supported on the device.";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], in_tensors_[kMaskIdx],
                                                            out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Dropout tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  const auto mismatched = std::find_if(tensors.begin(), tensors.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (mismatched != tensors.end()) {
    MS_LOG(ERROR) << "Dropout tensor " << static_cast<size_t>(mismatched - tensors.begin()) << " has dtype "
                  << (*mismatched)->data_type() << " against the input dtype " << data_type << ". The mask is read "
                  << "in the element width of the input.";
    return RET_ERROR;
  }
  // The device walks the three buffers with one length, so a shorter output would be read past its end and a
  // shorter mask would leave the tail of the input untouched.
  const auto length = in_tensors_[kInputIdx]->ElementsNum();
  const auto off_shape = std::find_if(tensors.begin(), tensors.end(),
                                      [length](const lite::Tensor *tensor) { return tensor->ElementsNum() != length; });
  if (off_shape != tensors.end()) {
    MS_LOG(ERROR) << "Dropout tensor " << static_cast<size_t>(off_shape - tensors.begin()) << " holds "
                  << (*off_shape)->ElementsNum() << " elements against the " << length << " of the input.";
    return RET_ERROR;
  }
  return RET_OK;
}

int DropoutDSPKernel::ResolveScale() {
  auto *param = reinterpret_cast<DropoutParameter *>(op_parameter_);
  if (param == nullptr) {
    MS_LOG(ERROR) << "Dropout kernel parameter is null.";
    return RET_ERROR;
  }
  // A ratio of zero would scale the survivors by an infinite factor, and one outside (0, 1] has no meaning
  // as a fraction; the CPU kernel folds both into a scale the device cannot represent.
  if (!IsFiniteNumber(param->ratio_) || param->ratio_ <= kZeroRatio || param->ratio_ > kUnitRatio) {
    MS_LOG(ERROR) << "Dropout ratio must be in (0, 1], got " << param->ratio_ << ".";
    return RET_ERROR;
  }
  scale_ = param->ratio_ >= kUnitRatio ? kUnitScale : kUnitScale / param->ratio_;
  // Passing the range test above does not mean the scaling it turns into can be held: a ratio small enough
  // overflows its own reciprocal, and a non-number slips past every comparison made with one. The scale is what
  // the device multiplies the survivors by, so the scale is what has to answer for it. The bits are read rather
  // than a call to isfinite because the kernels are compiled with -ffast-math, which lets such a call fold away.
  if (!IsFiniteNumber(scale_)) {
    MS_LOG(ERROR) << "Dropout ratio " << param->ratio_ << " scales the survivors by " << scale_
                  << ", which the device cannot represent.";
    return RET_ERROR;
  }
  return RET_OK;
}

int DropoutDSPKernel::Prepare() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveScale();
}

int DropoutDSPKernel::CheckSpecs() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveScale();
}

int DropoutDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the contract and the scale are settled again before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "Dropout DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Dropout DSP allocator is null.";
    return RET_ERROR;
  }
  const std::array<std::pair<const char *, lite::Tensor *>, kTensorCount> tensors = {
    std::make_pair("input", in_tensors_[kInputIdx]), std::make_pair("mask", in_tensors_[kMaskIdx]),
    std::make_pair("output", out_tensors_[kOutputIdx])};
  std::array<uint64_t, kTensorCount> device_ptrs{};
  std::transform(tensors.begin(), tensors.end(), device_ptrs.begin(),
                 [&allocator](const std::pair<const char *, lite::Tensor *> &item) {
                   return allocator->GetDeviceMemPtr(item.second->data());
                 });
  const auto missing = std::find_if(device_ptrs.begin(), device_ptrs.end(), [](uint64_t ptr) { return ptr == 0; });
  if (missing != device_ptrs.end()) {
    MS_LOG(ERROR) << "Dropout " << tensors[static_cast<size_t>(missing - device_ptrs.begin())].first
                  << " device ptr is null.";
    return RET_ERROR;
  }

  const auto *input = in_tensors_[kInputIdx];
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const uint64_t length = static_cast<uint64_t>(input->ElementsNum());
  const int ret = dropout_func(device_ptrs[kInputPtr], device_ptrs[kMaskPtr], device_ptrs[kOutputPtr], length, scale_,
                               static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Dropout run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Dropout, DSPKernelCreator<DropoutDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Dropout, DSPKernelCreator<DropoutDSPKernel>)
#endif
// FT78 gives the device only the float32 form of this operator, which the unconditional registration above
// already covers, so there is no SUPPORT_FT78 branch here.
}  // namespace mindspore::kernel
