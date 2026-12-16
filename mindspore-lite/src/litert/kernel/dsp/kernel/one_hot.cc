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
#include "src/litert/kernel/dsp/kernel/one_hot.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/one_hot_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_OneHot;

namespace mindspore::kernel {
namespace {
constexpr size_t kIndicesIdx = 0;
constexpr size_t kDepthIdx = 1;
constexpr size_t kOnValueIdx = 2;
constexpr size_t kOffValueIdx = 3;
constexpr size_t kOutputIdx = 0;
// The operator is (indices, depth, on_value, off_value) in and one tensor out, which is the arity the CPU kernel
// reads.
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_4;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The indices are read as whole numbers and the depth is one of them; the two answers come in the width of the
// output.
constexpr TypeId kIndicesDataType = kNumberTypeInt32;
constexpr TypeId kDepthDataType = kNumberTypeInt32;
constexpr size_t kScalarElements = 1;
// The four-input form is the one the CPU and OpenCL kernels serve: a negative index is out of range and the whole
// block there is written with the off value. The device folds a negative index into the depth instead, which is the
// behaviour of the other arity, so folding has to stay off here.
constexpr int kFoldNegativeIndices = 0;
constexpr int kMinDepth = 1;

bool IsSupportedOneHotDtype(TypeId dtype) {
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

// The value a half holds, read bit by bit: the on and off fields are the only half values this kernel widens.
float HalfToFloat(uint16_t bits) {
  const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
  const uint32_t exponent = (bits >> 10) & 0x1fu;
  const uint32_t mantissa = bits & 0x3ffu;
  uint32_t widened = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      widened = sign;
    } else {
      // A subnormal half is still a normal float: shift the mantissa up to the implicit bit and count the shifts as
      // exponent steps, the way Fp16ToFp32 in fp16_utils.h does. Keeping only the sign here would read the value as
      // zero, which is a different number.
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
  (void)std::memcpy(&value, &widened, sizeof(value));
  return value;
}

// The value one field of a one element tensor holds, read in the width the tensor carries it in.
bool ReadScalar(const lite::Tensor *tensor, float *value) {
  if (tensor->data() == nullptr || value == nullptr) {
    return false;
  }
  switch (tensor->data_type()) {
    case kNumberTypeFloat32:
      *value = *reinterpret_cast<const float *>(tensor->data());
      return true;
    case kNumberTypeFloat16: {
      const auto bits = *reinterpret_cast<const uint16_t *>(tensor->data());
      *value = HalfToFloat(bits);
      return true;
    }
    case kNumberTypeInt32:
      *value = static_cast<float>(*reinterpret_cast<const int32_t *>(tensor->data()));
      return true;
    case kNumberTypeInt16:
      *value = static_cast<float>(*reinterpret_cast<const int16_t *>(tensor->data()));
      return true;
    case kNumberTypeInt8:
      *value = static_cast<float>(*reinterpret_cast<const int8_t *>(tensor->data()));
      return true;
    case kNumberTypeFloat64:
      *value = static_cast<float>(*reinterpret_cast<const double *>(tensor->data()));
      return true;
    default:
      return false;
  }
}

// The device takes the two answers as float, so a value of a wider width has to survive that narrowing exactly; one
// that does not would be written back rounded, with nothing in the result to say so.
bool FitsDeviceFloat(const lite::Tensor *tensor) {
  if (tensor->data() == nullptr) {
    // The value is not there yet; Run checks again once it is.
    return true;
  }
  switch (tensor->data_type()) {
    case kNumberTypeInt32: {
      const auto value = *reinterpret_cast<const int32_t *>(tensor->data());
      return static_cast<int32_t>(static_cast<float>(value)) == value;
    }
    case kNumberTypeFloat64: {
      const auto value = *reinterpret_cast<const double *>(tensor->data());
      return std::isnan(value) || static_cast<double>(static_cast<float>(value)) == value;
    }
    default:
      return true;
  }
}
}  // namespace

int OneHotDSPKernel::Prepare() { return CheckSpecs(); }

int OneHotDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "OneHot kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "OneHot expects " << kInputTensorCount << " inputs (indices, depth, on, off), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "OneHot expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kIndicesIdx], in_tensors_[kDepthIdx],
                                                            in_tensors_[kOnValueIdx], in_tensors_[kOffValueIdx],
                                                            out_tensors_[kOutputIdx]};
  const std::array<const char *, kTensorCount> names = {"indices", "depth", "on value", "off value", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "OneHot " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  if (tensors[0]->data_type() != kIndicesDataType) {
    MS_LOG(ERROR) << "OneHot indices dtype " << static_cast<int>(tensors[0]->data_type()) << " against the "
                  << static_cast<int>(kIndicesDataType) << " the device reads them in.";
    return RET_ERROR;
  }
  if (tensors[1]->data_type() != kDepthDataType || tensors[1]->ElementsNum() != static_cast<int64_t>(kScalarElements)) {
    MS_LOG(ERROR) << "OneHot depth is width " << static_cast<int>(tensors[1]->data_type()) << " holding "
                  << tensors[1]->ElementsNum() << " values; it is one int32.";
    return RET_ERROR;
  }
  const auto data_type = tensors[4]->data_type();
  if (!IsSupportedOneHotDtype(data_type)) {
    MS_LOG(ERROR) << "OneHot unsupported output dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The two answers are read in the width of the output, which is the width the device writes them in.
  const std::array<const lite::Tensor *, 2> values = {tensors[2], tensors[3]};
  for (size_t i = 0; i < values.size(); ++i) {
    if (values[i]->data_type() != data_type || values[i]->ElementsNum() != static_cast<int64_t>(kScalarElements)) {
      MS_LOG(ERROR) << "OneHot " << names[2 + i] << " is width " << static_cast<int>(values[i]->data_type())
                    << " holding " << values[i]->ElementsNum() << " values, against one value in the output width "
                    << static_cast<int>(data_type) << ".";
      return RET_ERROR;
    }
    if (!FitsDeviceFloat(values[i])) {
      MS_LOG(ERROR) << "OneHot " << names[2 + i] << " is wider than the float the device takes and does not survive "
                    << "the narrowing exactly; it would be written back rounded.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int OneHotDSPKernel::ResolveGeometry(size_t *axis, int *depth) const {
  if (axis == nullptr || depth == nullptr) {
    MS_LOG(ERROR) << "OneHot geometry output is null.";
    return RET_ERROR;
  }
  const auto *depth_tensor = in_tensors_[kDepthIdx];
  if (depth_tensor->data() == nullptr) {
    MS_LOG(ERROR) << "OneHot depth operand holds no data.";
    return RET_ERROR;
  }
  const auto depth_value = *reinterpret_cast<const int32_t *>(depth_tensor->data());
  if (depth_value < kMinDepth) {
    MS_LOG(ERROR) << "OneHot depth is " << depth_value << ", which the device counts in a positive int.";
    return RET_ERROR;
  }
  const auto rank = in_tensors_[kIndicesIdx]->shape().size();
  const auto *param = reinterpret_cast<const OneHotParameter *>(op_parameter_);
  // An axis named from the back counts back from the end of the output, which is the axis the block is grown along.
  int64_t position = param->axis_;
  if (position < 0) {
    position += static_cast<int64_t>(rank) + 1;
  }
  if (position < 0 || position > static_cast<int64_t>(rank)) {
    MS_LOG(ERROR) << "OneHot names axis " << param->axis_ << " of an output with " << rank + 1 << " axes.";
    return RET_ERROR;
  }
  *axis = static_cast<size_t>(position);
  *depth = static_cast<int>(depth_value);
  return RET_OK;
}

int OneHotDSPKernel::CheckOutputShape(size_t axis, int depth) const {
  const auto &indices_shape = in_tensors_[kIndicesIdx]->shape();
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  if (out_shape.size() != indices_shape.size() + 1) {
    MS_LOG(ERROR) << "OneHot output has rank " << out_shape.size() << " against the " << indices_shape.size() + 1
                  << " the indices and the block give.";
    return RET_ERROR;
  }
  if (out_shape[axis] != depth) {
    MS_LOG(ERROR) << "OneHot output axis " << axis << " is " << out_shape[axis] << " against the depth " << depth
                  << ".";
    return RET_ERROR;
  }
  for (size_t dim = 0; dim < indices_shape.size(); ++dim) {
    const size_t mapped = (dim < axis) ? dim : dim + 1;
    if (out_shape[mapped] != indices_shape[dim]) {
      MS_LOG(ERROR) << "OneHot output axis " << mapped << " is " << out_shape[mapped] << " against the indices axis "
                    << dim << " of " << indices_shape[dim] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int OneHotDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  size_t axis = 0;
  int depth = 0;
  if (ResolveGeometry(&axis, &depth) != RET_OK) {
    return RET_ERROR;
  }
  return CheckOutputShape(axis, depth);
}

int OneHotDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  size_t axis = 0;
  int depth = 0;
  if (ResolveGeometry(&axis, &depth) != RET_OK) {
    return RET_ERROR;
  }
  float on_value = 0.0f;
  float off_value = 0.0f;
  if (!ReadScalar(in_tensors_[kOnValueIdx], &on_value) || !ReadScalar(in_tensors_[kOffValueIdx], &off_value)) {
    MS_LOG(ERROR) << "OneHot on or off value is carried in a width this kernel does not read.";
    return RET_ERROR;
  }
  auto *indices = in_tensors_[kIndicesIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "OneHot DSP allocator is null.";
    return RET_ERROR;
  }
  if (indices->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "OneHot indices or output data is null.";
    return RET_ERROR;
  }
  const uint64_t indices_ptr = allocator->GetDeviceMemPtr(indices->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (indices_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "OneHot device pointer for " << (indices_ptr == 0 ? "indices" : "output") << " is null.";
    return RET_ERROR;
  }
  auto indices_shape = indices->shape();
  const int ret = one_hot_func(indices_ptr, output_ptr, indices_shape.data(), static_cast<int>(indices_shape.size()),
                               static_cast<int>(axis), depth, kFoldNegativeIndices, on_value, off_value,
                               static_cast<unsigned int>(core_mask_), static_cast<int>(output->data_type()),
                               static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "OneHot run failed, ret=" << ret << ", axis=" << axis << ", depth=" << depth << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_OneHot, DSPKernelCreator<OneHotDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_OneHot, DSPKernelCreator<OneHotDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_OneHot, DSPKernelCreator<OneHotDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_OneHot, DSPKernelCreator<OneHotDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8 and fp64. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_OneHot, DSPKernelCreator<OneHotDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_OneHot, DSPKernelCreator<OneHotDSPKernel>)
#endif
}  // namespace mindspore::kernel
