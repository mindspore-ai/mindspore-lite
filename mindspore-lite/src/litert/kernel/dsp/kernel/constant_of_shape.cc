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

#include "src/litert/kernel/dsp/kernel/constant_of_shape.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include "nnacl_c/constant_of_shape_parameter.h"
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_ConstantOfShape;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
// constant_of_shape_func fills the half-open range it is handed, and a ConstantOfShape writes every
// element of its output.
constexpr int kFillFrom = 0;
// The parameter carries one scalar per element, so a constant of a complex type has a real part and no
// imaginary part.
constexpr float kNoImaginaryPart = 0.0f;
// The value travels to the device as a float, so an int32 constant is exact only while a float can hold it
// without losing a unit: 2^24 is the last integer for which that holds.
constexpr int64_t kExactFloatInteger = static_cast<int64_t>(1) << 24;

// The members the parameter's union carries. Which one holds the value is decided by the type it was
// populated for, and the output tensor decides which one the kernel reads.
enum class ValueMember { kFloat, kInt32, kBool, kUnknown };

ValueMember MemberOfValueType(int data_type) {
  switch (data_type) {
    case kNumberTypeFloat32:
    case kNumberTypeFloat16:
    case kNumberTypeFloat64:
    case kNumberTypeInt16:
    case kNumberTypeInt8:
    case kNumberTypeComplex64:
    case kNumberTypeComplex128:
      // Every real-valued type is carried in the fp32 member, the way the populate of this operator writes a
      // half, a quantized byte or the real part of a complex constant.
      return ValueMember::kFloat;
    case kNumberTypeInt32:
      return ValueMember::kInt32;
    case kNumberTypeBool:
      return ValueMember::kBool;
    default:
      return ValueMember::kUnknown;
  }
}

ValueMember MemberOfTensor(TypeId dtype) {
  if (dtype == kNumberTypeInt32) {
    return ValueMember::kInt32;
  }
  if (dtype == kNumberTypeBool) {
    return ValueMember::kBool;
  }
  return ValueMember::kFloat;
}

bool IsSupportedDtype(TypeId dtype) {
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

int ConstantOfShapeDSPKernel::Prepare() { return CheckTensors(); }

int ConstantOfShapeDSPKernel::CheckSpecs() { return CheckTensors(); }

int ConstantOfShapeDSPKernel::FillValue(float *value) const {
  const auto *param = reinterpret_cast<const ConstantOfShapeParameter *>(op_parameter_);
  const auto *output = out_tensors_[kOutIdx];
  const auto dtype = output->data_type();
  if (dtype == kNumberTypeInt32) {
    const int64_t raw = param->value_.int32_value_;
    if (raw > kExactFloatInteger || raw < -kExactFloatInteger) {
      MS_LOG(ERROR) << "ConstantOfShape cannot hand an int32 constant of " << raw
                    << " to the DSP, whose fill value is a float and holds integers up to " << kExactFloatInteger
                    << " exactly.";
      return RET_ERROR;
    }
    *value = static_cast<float>(raw);
    return RET_OK;
  }
  if (dtype == kNumberTypeInt8) {
    // An int8 tensor is a quantized one: the byte comes from the scale and zero point of the output, the way
    // the CPU kernel computes it, rather than from the raw value the device would only truncate.
    if (output->quant_params().empty()) {
      MS_LOG(ERROR) << "ConstantOfShape needs the scale and zero point of an int8 output, and the tensor carries none.";
      return RET_ERROR;
    }
    const auto &quant_param = output->quant_params().front();
    if (!(quant_param.scale > 0.0f)) {
      MS_LOG(ERROR) << "ConstantOfShape int8 output has a scale of " << quant_param.scale << ", which is not positive.";
      return RET_ERROR;
    }
    const int64_t quantized =
      static_cast<int64_t>(std::round(param->value_.f32_value_ / quant_param.scale)) + quant_param.zeroPoint;
    const auto low = static_cast<int64_t>(std::numeric_limits<int8_t>::min());
    const auto high = static_cast<int64_t>(std::numeric_limits<int8_t>::max());
    *value = static_cast<float>(std::min(std::max(quantized, low), high));
    return RET_OK;
  }
  *value = param->value_.f32_value_;
  return RET_OK;
}

int ConstantOfShapeDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "ConstantOfShape takes the shape as its only input, got " << in_tensors_.size() << " inputs.";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "ConstantOfShape writes one tensor, got " << out_tensors_.size() << " outputs.";
    return RET_ERROR;
  }
  auto *shape_tensor = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  if (shape_tensor == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "ConstantOfShape tensor is null.";
    return RET_ERROR;
  }
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "ConstantOfShape parameter is null.";
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<ConstantOfShapeParameter *>(op_parameter_);
  const auto dtype = output->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "ConstantOfShape output type " << static_cast<int>(dtype) << " has no DSP kernel.";
    return RET_ERROR;
  }
  // The value sits in one member of the parameter's union and the output decides which member is read, so a
  // parameter of another type is taken as long as both agree on the member. The CPU kernel reads the tensor's
  // type the same way; only a type the union cannot carry at all is refused here.
  const auto param_member = MemberOfValueType(param->data_type_);
  if (param_member == ValueMember::kUnknown || param_member != MemberOfTensor(dtype)) {
    MS_LOG(ERROR) << "ConstantOfShape value is of type " << param->data_type_ << " while the output is of type "
                  << static_cast<int>(dtype) << ", and the two do not share a member of the value.";
    return RET_ERROR;
  }
  // The shape tensor is only read to know that a shape was given: the length it names has already been
  // resolved into the output tensor.
  const auto shape_type = shape_tensor->data_type();
  if (shape_type != kNumberTypeInt32 && shape_type != kNumberTypeInt64) {
    MS_LOG(ERROR) << "ConstantOfShape shape is of type " << static_cast<int>(shape_type) << ", not integers.";
    return RET_ERROR;
  }
  // The DSP counts the range to fill with an int, and an unresolved shape leaves the length at zero.
  const auto length = output->ElementsNum();
  if (length <= 0 || length > std::numeric_limits<int>::max()) {
    MS_LOG(ERROR) << "ConstantOfShape cannot fill " << length << " elements.";
    return RET_ERROR;
  }
  // The value has to be carried by the entry point before anything is written, so the limits of that
  // carrying are checked here rather than discovered on the device.
  float value = 0.0f;
  return FillValue(&value);
}

int ConstantOfShapeDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose output shape was unknown at creation never reached CheckSpecs, and a resized graph may
  // skip Prepare, so the tensors are looked at again before anything is written.
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ConstantOfShape DSP allocator is null.";
    return RET_ERROR;
  }
  auto *output = out_tensors_[kOutIdx];
  if (output->data() == nullptr) {
    MS_LOG(ERROR) << "ConstantOfShape output data is null.";
    return RET_ERROR;
  }
  const uint64_t out_device_ptr = allocator->GetDeviceMemPtr(output->data());
  if (out_device_ptr == 0) {
    MS_LOG(ERROR) << "ConstantOfShape device ptr is null.";
    return RET_ERROR;
  }
  const auto dtype = output->data_type();
  float value = 0.0f;
  if (FillValue(&value) != RET_OK) {
    return RET_ERROR;
  }
  const int ret = constant_of_shape_func(out_device_ptr, kFillFrom, static_cast<int>(output->ElementsNum()), value,
                                         kNoImaginaryPart, static_cast<unsigned int>(core_mask_),
                                         static_cast<int>(dtype), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "ConstantOfShape run failed, dtype=" << static_cast<int>(dtype) << ", ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_ConstantOfShape, DSPKernelCreator<ConstantOfShapeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_ConstantOfShape, DSPKernelCreator<ConstantOfShapeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_ConstantOfShape, DSPKernelCreator<ConstantOfShapeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_ConstantOfShape, DSPKernelCreator<ConstantOfShapeDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_ConstantOfShape, DSPKernelCreator<ConstantOfShapeDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and complex128. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_ConstantOfShape, DSPKernelCreator<ConstantOfShapeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_ConstantOfShape, DSPKernelCreator<ConstantOfShapeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_ConstantOfShape, DSPKernelCreator<ConstantOfShapeDSPKernel>)
#endif
}  // namespace mindspore::kernel
