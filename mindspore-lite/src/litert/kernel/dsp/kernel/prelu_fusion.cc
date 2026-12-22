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

#include "src/litert/kernel/dsp/kernel/prelu_fusion.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_PReLUFusion;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kSlopeIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr int64_t kSlopeCount = 1;
// An infinity or a non-number carries an exponent of all ones in its bits, whatever the compiler was told
// about non-finite values.
constexpr uint32_t kExponentMask = 0x7f800000U;

bool IsFiniteNumber(float value) {
  uint32_t bits = 0;
  (void)memcpy(&bits, &value, sizeof(bits));
  return (bits & kExponentMask) != kExponentMask;
}

// A half read bit by bit, the way Fp16ToFp32 in the test helper widens it.
float HalfToFloat(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exponent = (bits >> 10) & 0x1fu;
  const uint32_t mantissa = bits & 0x3ffu;
  uint32_t widened = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      widened = sign;
    } else {
      uint32_t shift = 0;
      uint32_t normalized = mantissa;
      while ((normalized & 0x400u) == 0) {
        normalized <<= 1;
        ++shift;
      }
      widened = sign | ((113u - shift) << 23) | ((normalized & 0x3ffu) << 13);
    }
  } else if (exponent == 0x1fu) {
    widened = sign | 0x7f800000u | (mantissa << 13);
  } else {
    widened = sign | ((exponent + 112u) << 23) | (mantissa << 13);
  }
  float value = 0.0f;
  (void)memcpy(&value, &widened, sizeof(value));
  return value;
}

bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int PReLUFusionDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "PReLUFusion expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "PReLUFusion expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kInputTensorCount + kOutputTensorCount> tensors = {
    in_tensors_[kInputIdx], in_tensors_[kSlopeIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "PReLUFusion tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "PReLUFusion unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "PReLUFusion output dtype " << out_tensors_[kOutputIdx]->data_type() << " against the input "
                  << data_type << ".";
    return RET_ERROR;
  }
  // The device walks the two buffers with one length, so the shapes have to agree exactly.
  if (out_tensors_[kOutputIdx]->shape() != in_tensors_[kInputIdx]->shape()) {
    MS_LOG(ERROR) << "PReLUFusion output shape differs from the input shape.";
    return RET_ERROR;
  }
  if (in_tensors_[kInputIdx]->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "PReLUFusion input holds " << in_tensors_[kInputIdx]->ElementsNum() << " elements.";
    return RET_ERROR;
  }
  if (data_type == kNumberTypeInt8) {
    return CheckSymmetricQuant();
  }
  return RET_OK;
}

int PReLUFusionDSPKernel::CheckSymmetricQuant() const {
  // The device entry point computes alpha * x on raw int8 values: it carries no scale, and the branch compares
  // raw x against 0 rather than the zero point, while the negative branch multiplies raw x directly. So the
  // quantized prelu is only exact when input and output share one symmetric quantization (zeroPoint == 0);
  // anything else falls back to the CPU kernel, which dequantizes and requantizes.
  const auto &in_quant = in_tensors_[kInputIdx]->quant_params();
  const auto &out_quant = out_tensors_[kOutputIdx]->quant_params();
  if (in_quant.size() != 1 || out_quant.size() != 1 || in_quant.front().scale != out_quant.front().scale ||
      in_quant.front().zeroPoint != out_quant.front().zeroPoint || in_quant.front().zeroPoint != 0) {
    MS_LOG(ERROR) << "PReLUFusion int8 needs matching symmetric input/output quantization, falling back to CPU.";
    return RET_ERROR;
  }
  return RET_OK;
}

int PReLUFusionDSPKernel::CheckSlope() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "PReLUFusion kernel parameter is null.";
    return RET_ERROR;
  }
  const auto *slope = in_tensors_[kSlopeIdx];
  // prelu_func is handed one scalar slope, so only a single slope value is served here; a per-channel or
  // broadcast slope stays on the CPU kernel.
  if (slope->ElementsNum() != kSlopeCount) {
    MS_LOG(ERROR) << "PReLUFusion DSP only serves a single scalar slope, got " << slope->ElementsNum() << " elements.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  // The int8 CPU kernel requires an fp32 slope; the float forms carry the slope in the input's dtype.
  const TypeId expected = data_type == kNumberTypeInt8 ? kNumberTypeFloat32 : data_type;
  if (slope->data_type() != expected) {
    MS_LOG(ERROR) << "PReLUFusion slope dtype " << static_cast<int>(slope->data_type()) << " against the expected "
                  << static_cast<int>(expected) << ".";
    return RET_ERROR;
  }
  // A constant slope's buffer is already filled when the kernel is created, so a non-finite value is refused
  // here and the node falls back to the CPU instead of failing the whole run later.
  if (slope->data() != nullptr) {
    float alpha = 0.0f;
    if (ReadSlope(&alpha) != RET_OK) {
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int PReLUFusionDSPKernel::ReadSlope(float *alpha) const {
  const auto *slope = in_tensors_[kSlopeIdx];
  if (slope->data() == nullptr || alpha == nullptr) {
    MS_LOG(ERROR) << "PReLUFusion slope data is null.";
    return RET_ERROR;
  }
  if (slope->data_type() == kNumberTypeFloat16) {
    *alpha = HalfToFloat(*reinterpret_cast<const uint16_t *>(slope->data()));
  } else {
    *alpha = *reinterpret_cast<const float *>(slope->data());
  }
  if (!IsFiniteNumber(*alpha)) {
    MS_LOG(ERROR) << "PReLUFusion slope must be a number, got " << *alpha << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int PReLUFusionDSPKernel::Prepare() { return CheckSpecs(); }

int PReLUFusionDSPKernel::CheckSpecs() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  return CheckSlope();
}

int PReLUFusionDSPKernel::Run() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "PReLUFusion DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "PReLUFusion DSP allocator is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "PReLUFusion input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "PReLUFusion device ptr is null.";
    return RET_ERROR;
  }
  float alpha = 0.0f;
  if (ReadSlope(&alpha) != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t length = static_cast<uint64_t>(input->ElementsNum());
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = prelu_func(input_ptr, output_ptr, length, alpha, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "PReLUFusion run failed, ret: " << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_PReLUFusion, DSPKernelCreator<PReLUFusionDSPKernel>)
#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_PReLUFusion, DSPKernelCreator<PReLUFusionDSPKernel>)
#endif
#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_PReLUFusion, DSPKernelCreator<PReLUFusionDSPKernel>)
#endif
}  // namespace mindspore::kernel
