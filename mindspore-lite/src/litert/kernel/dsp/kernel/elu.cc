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

#include "src/litert/kernel/dsp/kernel/elu.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#include "src/litert/kernel/cpu/nnacl_c/activation_parameter.h"
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::ActivationType_ELU;
using mindspore::schema::PrimitiveType_Elu;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
// Slots of the pointer table the device call is assembled from, in the order the armc function wants them.
constexpr size_t kInputPtr = 0;
constexpr size_t kOutputPtr = 1;
// The window the slope has to fall in for the product with the exponential term to stay a number the device
// can hold.
constexpr float kMinAlpha = -1.0e30f;
constexpr float kMaxAlpha = 1.0e30f;
// The largest half the device can write, which narrows the window for a float16 output: the second factor of
// alpha * (exp(x) - 1) never reaches one, so the slope alone decides how far the branch goes.
constexpr float kMaxHalfAlpha = 65504.0f;
// An infinity and a non-number both carry an exponent of all ones, and that is still true in the bits however
// the compiler was told to think about non-finite values.
constexpr uint32_t kExponentMask = 0x7f800000U;

bool IsFiniteNumber(float value) {
  uint32_t bits = 0;
  (void)memcpy(&bits, &value, sizeof(bits));
  return (bits & kExponentMask) != kExponentMask;
}
}  // namespace

int EluDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "Elu expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Elu expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kInputTensorCount + kOutputTensorCount> tensors = {in_tensors_[kInputIdx],
                                                                                      out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Elu tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "Elu output has dtype " << out_tensors_[kOutputIdx]->data_type() << " against the input dtype "
                  << data_type << ".";
    return RET_ERROR;
  }
  // The activation is element by element with the same shape on both sides, and the device walks the two
  // buffers with one length. The shapes are what the comparison looks at, so the shapes are what the message
  // reports as well: two shapes can hold the same number of elements and still disagree, and an element count
  // alone would read as a contradiction when they do.
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  if (out_shape != in_shape) {
    const auto shared = std::min(out_shape.size(), in_shape.size());
    size_t dim = 0;
    while (dim < shared && out_shape[dim] == in_shape[dim]) {
      ++dim;
    }
    if (dim < shared) {
      MS_LOG(ERROR) << "Elu output holds " << out_shape[dim] << " at dimension " << dim << " against the input's "
                    << in_shape[dim] << ".";
    } else {
      MS_LOG(ERROR) << "Elu output has rank " << out_shape.size() << " against the rank " << in_shape.size()
                    << " of the input.";
    }
    return RET_ERROR;
  }
  return RET_OK;
}

int EluDSPKernel::CheckParameter() const {
  auto *param = reinterpret_cast<ActivationParameter *>(op_parameter_);
  if (param == nullptr) {
    MS_LOG(ERROR) << "Elu kernel parameter is null.";
    return RET_ERROR;
  }
  // The parameter is the one the activation family shares, so a node that reaches this kernel still names the
  // expression it wants in the subtype field; the device entry point here only knows the exponential one.
  if (param->type_ != static_cast<int>(ActivationType_ELU)) {
    MS_LOG(ERROR) << "Elu kernel was created for an activation of subtype " << param->type_ << ", which is not "
                  << "the exponential unit the device kernel computes; only that subtype is supported here.";
    return RET_ERROR;
  }
  // The slope reaches the negative branch as alpha * (exp(x) - 1), whose second factor never leaves the unit
  // interval, so a slope inside these bounds keeps every output representable. A half output narrows the
  // window further, because the same slope that a float carries overflows the buffer the device writes into.
  const auto half_output = in_tensors_[kInputIdx]->data_type() == kNumberTypeFloat16;
  const float max_alpha = half_output ? kMaxHalfAlpha : kMaxAlpha;
  // The two bounds alone would let a non-number through, since every comparison made with one answers false.
  // A test written against the constants for infinity cannot be trusted either: the kernels are compiled with
  // -ffast-math, which tells the compiler no non-finite value ever appears and lets such a test fold away.
  // The bits are read instead, which no optimization pass reinterprets.
  if (!IsFiniteNumber(param->alpha_) || param->alpha_ <= kMinAlpha || param->alpha_ >= max_alpha) {
    MS_LOG(ERROR) << "Elu alpha must be a number inside (" << kMinAlpha << ", " << max_alpha << "), got "
                  << param->alpha_ << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

// One contract, checked one way: Run settles it again, so nothing here may carry a second copy of it.
int EluDSPKernel::Prepare() { return CheckSpecs(); }

int EluDSPKernel::CheckSpecs() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return CheckParameter();
}

int EluDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the contract is settled again before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "Elu DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Elu DSP allocator is null.";
    return RET_ERROR;
  }
  const std::array<std::pair<const char *, lite::Tensor *>, kInputTensorCount + kOutputTensorCount> tensors = {
    std::make_pair("input", in_tensors_[kInputIdx]), std::make_pair("output", out_tensors_[kOutputIdx])};
  std::array<uint64_t, kInputTensorCount + kOutputTensorCount> device_ptrs{};
  std::transform(tensors.begin(), tensors.end(), device_ptrs.begin(),
                 [&allocator](const std::pair<const char *, lite::Tensor *> &item) {
                   return allocator->GetDeviceMemPtr(item.second->data());
                 });
  const auto missing = std::find_if(device_ptrs.begin(), device_ptrs.end(), [](uint64_t ptr) { return ptr == 0; });
  if (missing != device_ptrs.end()) {
    MS_LOG(ERROR) << "Elu " << tensors[static_cast<size_t>(missing - device_ptrs.begin())].first
                  << " device ptr is null.";
    return RET_ERROR;
  }

  const auto *input = in_tensors_[kInputIdx];
  auto *param = reinterpret_cast<ActivationParameter *>(op_parameter_);
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const uint64_t length = static_cast<uint64_t>(input->ElementsNum());
  const int ret = elu_func(device_ptrs[kInputPtr], device_ptrs[kOutputPtr], length, param->alpha_,
                           static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Elu run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

// The Activation key belongs to the kernel that walks the whole family through one switch, and the registry
// keeps only the last creator it is given for a key, so claiming that key here would hand every other
// activation to a class that refuses to compute it. The exponential unit goes on the primitive type no other
// kernel binds instead, which leaves the family alone.
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Elu, DSPKernelCreator<EluDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Elu, DSPKernelCreator<EluDSPKernel>)
#endif
// FT78 adds an int8 form of the activation, which the device entry point has no scale or zero point for, so
// that dtype stays with the CPU kernel and is not registered here.
}  // namespace mindspore::kernel
