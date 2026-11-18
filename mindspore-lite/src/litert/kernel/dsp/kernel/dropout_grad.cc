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

#include "src/litert/kernel/dsp/kernel/dropout_grad.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <utility>
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/dropout_parameter.h"
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_DropoutGrad;

namespace mindspore::kernel {
namespace {
constexpr size_t kDyIdx = 0;
constexpr size_t kMaskIdx = 1;
constexpr size_t kDxIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
// Slots of the pointer table the device call is assembled from, in the order the armc function wants them.
constexpr size_t kDyPtr = 0;
constexpr size_t kMaskPtr = 1;
constexpr size_t kDxPtr = 2;
// The mask is read as one value per gradient element, so the three tensors share one length.
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// keep_prob is the fraction of elements the forward pass kept; the gradient is scaled by its reciprocal so
// that the surviving elements keep the same expected value, and a keep_prob of one needs no scaling.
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

int DropoutGradDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "DropoutGrad expects " << kInputTensorCount << " inputs (dy, mask), got " << in_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "DropoutGrad expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kDyIdx], in_tensors_[kMaskIdx],
                                                            out_tensors_[kDxIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "DropoutGrad tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kDyIdx]->data_type();
  const auto mismatched = std::find_if(tensors.begin(), tensors.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (mismatched != tensors.end()) {
    MS_LOG(ERROR) << "DropoutGrad tensor " << static_cast<size_t>(mismatched - tensors.begin()) << " has dtype "
                  << (*mismatched)->data_type() << " against the dy dtype " << data_type << ". The mask is read in the "
                  << "element width of the gradient.";
    return RET_ERROR;
  }
  // The device walks the three buffers with one length, so a shorter output would be read past its end and a
  // shorter mask would leave the tail of the gradient untouched.
  const auto length = in_tensors_[kDyIdx]->ElementsNum();
  // A shape the graph never inferred carries a dimension of -1, and the product of such a shape is zero or
  // negative. The length reaches the device as an unsigned count, where a negative one turns into an enormous
  // walk past all three buffers, so it is refused here rather than converted.
  if (length <= 0) {
    MS_LOG(ERROR) << "DropoutGrad dy holds " << length << " elements, which is nothing to walk.";
    return RET_ERROR;
  }
  const auto off_shape = std::find_if(tensors.begin(), tensors.end(),
                                      [length](const lite::Tensor *tensor) { return tensor->ElementsNum() != length; });
  if (off_shape != tensors.end()) {
    MS_LOG(ERROR) << "DropoutGrad tensor " << static_cast<size_t>(off_shape - tensors.begin()) << " holds "
                  << (*off_shape)->ElementsNum() << " elements against the " << length << " of dy.";
    return RET_ERROR;
  }
  return RET_OK;
}

int DropoutGradDSPKernel::ResolveScale() {
  auto *param = reinterpret_cast<DropoutParameter *>(op_parameter_);
  if (param == nullptr) {
    MS_LOG(ERROR) << "DropoutGrad kernel parameter is null.";
    return RET_ERROR;
  }
  // A ratio of zero would scale the survivors by an infinite factor, and one outside (0, 1] has no meaning as
  // a fraction; the CPU kernel folds both into a scale the device cannot represent. The range test alone would
  // let a non-number through, since every comparison with one answers false, and a test written with isfinite
  // cannot be trusted either: the kernels are compiled with -ffast-math, which lets such a test fold away. The
  // bits are read instead.
  if (!IsFiniteNumber(param->ratio_) || param->ratio_ <= kZeroRatio || param->ratio_ > kUnitRatio) {
    MS_LOG(ERROR) << "DropoutGrad ratio must be in (0, 1], got " << param->ratio_ << ".";
    return RET_ERROR;
  }
  scale_ = param->ratio_ >= kUnitRatio ? kUnitScale : kUnitScale / param->ratio_;
  return RET_OK;
}

int DropoutGradDSPKernel::Prepare() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveScale();
}

int DropoutGradDSPKernel::CheckSpecs() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveScale();
}

int DropoutGradDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the contract and the scale are settled again before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "DropoutGrad DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "DropoutGrad DSP allocator is null.";
    return RET_ERROR;
  }
  const std::array<std::pair<const char *, lite::Tensor *>, kTensorCount> tensors = {
    std::make_pair("dy", in_tensors_[kDyIdx]), std::make_pair("mask", in_tensors_[kMaskIdx]),
    std::make_pair("dx", out_tensors_[kDxIdx])};
  std::array<uint64_t, kTensorCount> device_ptrs{};
  std::transform(tensors.begin(), tensors.end(), device_ptrs.begin(),
                 [&allocator](const std::pair<const char *, lite::Tensor *> &item) {
                   return allocator->GetDeviceMemPtr(item.second->data());
                 });
  const auto missing = std::find_if(device_ptrs.begin(), device_ptrs.end(), [](uint64_t ptr) { return ptr == 0; });
  if (missing != device_ptrs.end()) {
    MS_LOG(ERROR) << "DropoutGrad " << tensors[static_cast<size_t>(missing - device_ptrs.begin())].first
                  << " device ptr is null.";
    return RET_ERROR;
  }

  const auto *dy = in_tensors_[kDyIdx];
  const int dtype = static_cast<int>(dy->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const uint64_t length = static_cast<uint64_t>(dy->ElementsNum());
  const int ret = dropout_grad_func(device_ptrs[kDyPtr], device_ptrs[kMaskPtr], device_ptrs[kDxPtr], length, scale_,
                                    static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "DropoutGrad run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_DropoutGrad, DSPKernelCreator<DropoutGradDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_DropoutGrad, DSPKernelCreator<DropoutGradDSPKernel>)
#endif
// FT78 gives the device only the float32 form of this operator, which the unconditional registration above
// already covers, so there is no SUPPORT_FT78 branch here.
}  // namespace mindspore::kernel
