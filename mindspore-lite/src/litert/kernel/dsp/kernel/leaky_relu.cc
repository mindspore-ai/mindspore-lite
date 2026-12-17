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

#include "src/litert/kernel/dsp/kernel/leaky_relu.h"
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
using mindspore::schema::ActivationType_LEAKY_RELU;
using mindspore::schema::PrimitiveType_LeakyRelu;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
// Slots of the pointer table the device call is assembled from, in the order the armc function wants them.
constexpr size_t kInputPtr = 0;
constexpr size_t kOutputPtr = 1;
// An infinity and a non-number both carry an exponent of all ones, and that is still true in the bits however
// the compiler was told to think about non-finite values.
constexpr uint32_t kExponentMask = 0x7f800000U;

bool IsFiniteNumber(float value) {
  uint32_t bits = 0;
  (void)memcpy(&bits, &value, sizeof(bits));
  return (bits & kExponentMask) != kExponentMask;
}

void LogShapeMismatch(const std::vector<int> &out_shape, const std::vector<int> &in_shape) {
  const auto shared = std::min(out_shape.size(), in_shape.size());
  size_t dim = 0;
  while (dim < shared && out_shape[dim] == in_shape[dim]) {
    ++dim;
  }
  if (dim < shared) {
    MS_LOG(ERROR) << "LeakyRelu output holds " << out_shape[dim] << " at dimension " << dim << " against the input's "
                  << in_shape[dim] << ".";
  } else {
    MS_LOG(ERROR) << "LeakyRelu output has rank " << out_shape.size() << " against the rank " << in_shape.size()
                  << " of the input.";
  }
}
}  // namespace

int LeakyReluDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "LeakyRelu expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "LeakyRelu expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kInputTensorCount + kOutputTensorCount> tensors = {in_tensors_[kInputIdx],
                                                                                      out_tensors_[kOutputIdx]};
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (tensors[i] == nullptr) {
      MS_LOG(ERROR) << "LeakyRelu tensor " << i << " is null.";
      return RET_ERROR;
    }
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "LeakyRelu output has dtype " << out_tensors_[kOutputIdx]->data_type() << " against the input "
                  << data_type << ".";
    return RET_ERROR;
  }
  if (data_type == kNumberTypeInt8) {
    // The device entry point computes alpha * x on raw int8 values and carries no scale or zero point, so the
    // result is only the quantized leaky relu when input and output share one quantization; reject otherwise so
    // the scheduler falls back to the CPU kernel, which dequantizes and requantizes.
    const auto in_quant = in_tensors_[kInputIdx]->quant_params();
    const auto out_quant = out_tensors_[kOutputIdx]->quant_params();
    if (in_quant.size() != 1 || out_quant.size() != 1 || in_quant.front().scale != out_quant.front().scale ||
        in_quant.front().zeroPoint != out_quant.front().zeroPoint) {
      MS_LOG(ERROR) << "LeakyRelu int8 needs matching input/output quantization, falling back to CPU.";
      return RET_ERROR;
    }
  }
  // The activation is element by element with the same shape on both sides, and the device walks the two
  // buffers with one length, so the shapes have to agree exactly.
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  if (out_shape != in_shape) {
    LogShapeMismatch(out_shape, in_shape);
    return RET_ERROR;
  }
  return RET_OK;
}

int LeakyReluDSPKernel::CheckParameter() const {
  auto *param = reinterpret_cast<ActivationParameter *>(op_parameter_);
  if (param == nullptr) {
    MS_LOG(ERROR) << "LeakyRelu kernel parameter is null.";
    return RET_ERROR;
  }
  // The parameter is the one the activation family shares, so a node that reaches this kernel still names the
  // expression it wants in the subtype field; the device entry point here only knows the leaky unit.
  if (param->type_ != static_cast<int>(ActivationType_LEAKY_RELU)) {
    MS_LOG(ERROR) << "LeakyRelu kernel was created for an activation of subtype " << param->type_ << ", which is not "
                  << "the leaky unit the device kernel computes; only that subtype is supported here.";
    return RET_ERROR;
  }
  // A non-number slope would poison the whole negative branch, and every comparison made with one answers false,
  // so a plain range test would let it through. The bits are read instead, which -ffast-math cannot fold away.
  if (!IsFiniteNumber(param->alpha_)) {
    MS_LOG(ERROR) << "LeakyRelu alpha must be a number, got " << param->alpha_ << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

// One contract, checked one way: Run settles it again, so nothing here may carry a second copy of it.
int LeakyReluDSPKernel::Prepare() { return CheckSpecs(); }

int LeakyReluDSPKernel::CheckSpecs() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return CheckParameter();
}

int LeakyReluDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the contract is settled again before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "LeakyRelu DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "LeakyRelu DSP allocator is null.";
    return RET_ERROR;
  }
  const std::array<std::pair<const char *, lite::Tensor *>, kInputTensorCount + kOutputTensorCount> tensors = {
    std::make_pair("input", in_tensors_[kInputIdx]), std::make_pair("output", out_tensors_[kOutputIdx])};
  std::array<uint64_t, kInputTensorCount + kOutputTensorCount> device_ptrs{};
  for (size_t i = 0; i < tensors.size(); ++i) {
    device_ptrs[i] = allocator->GetDeviceMemPtr(tensors[i].second->data());
    if (device_ptrs[i] == 0) {
      MS_LOG(ERROR) << "LeakyRelu " << tensors[i].first << " device ptr is null.";
      return RET_ERROR;
    }
  }

  const auto *input = in_tensors_[kInputIdx];
  auto *param = reinterpret_cast<ActivationParameter *>(op_parameter_);
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const uint64_t length = static_cast<uint64_t>(input->ElementsNum());
  const int ret = leaky_relu_func(device_ptrs[kInputPtr], device_ptrs[kOutputPtr], length, param->alpha_,
                                  static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "LeakyRelu run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

// The Activation key belongs to the kernel that walks the whole family through one switch, and the registry
// keeps only the last creator it is given for a key, so claiming that key here would hand every other
// activation to a class that refuses to compute it. The leaky unit goes on the primitive type no other kernel
// binds instead, which serves the nodes a model carries as a standalone LeakyRelu and leaves the family alone.
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_LeakyRelu, DSPKernelCreator<LeakyReluDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_LeakyRelu, DSPKernelCreator<LeakyReluDSPKernel>)
#endif
#ifdef SUPPORT_FT78
// FT78 lists an int8 form in operator_config.yaml. The device kernel is selected by dtype alone; the entry
// point is numeric and carries no quant scale or zero point, so the int8 path is only correct when the graph
// keeps the input and output quantization aligned.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_LeakyRelu, DSPKernelCreator<LeakyReluDSPKernel>)
#endif
}  // namespace mindspore::kernel
