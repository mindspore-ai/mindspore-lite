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

#include "src/litert/kernel/dsp/kernel/pow_fusion.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "nnacl_c/pow_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_PowFusion;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kExponentIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The shape of a single exponent, which the device reads once and applies to every element.
constexpr size_t kScalarElements = 1;
const char *const kTensorNames[kTensorCount] = {"input", "exponent", "output"};

bool IsSupportedPowFusionDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  // The FT78 library raises 8-bit and 64-bit operands as well, and has no fp16 at all; the widths are the ones
  // its operator_config.yaml lists for the operator.
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64) {
    return true;
  }
#endif
  return false;
}

// Whether the exponent is one value carried over the whole operand rather than a tensor of its own. The device
// is told which of the two it is looking at; it does not work it out from the length.
bool IsScalarExponent(const lite::Tensor *exponent) { return exponent->ElementsNum() == kScalarElements; }

// Whether the width carries whole numbers only, which decides what the device can do with the two constants
// that transform the operand before it is raised.
bool IsIntegerOperand(TypeId dtype) {
#ifdef SUPPORT_FT78
  return dtype == kNumberTypeInt8 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32;
#else
  return dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32;
#endif
}

// Whether a float names a whole number: one with a fraction, or one no width can hold, has no reading over an
// integer operand.
bool IsWholeNumber(float value) { return std::isfinite(value) && std::floor(value) == value; }
}  // namespace

int PowFusionDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "PowFusion kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "PowFusion expects " << kInputTensorCount << " inputs (x, exponent), got " << in_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "PowFusion expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], in_tensors_[kExponentIdx],
                                                            out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "PowFusion " << kTensorNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedPowFusionDtype(data_type)) {
    MS_LOG(ERROR) << "PowFusion unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // One dtype is handed to the device for all three buffers: it raises the operand by an exponent read in the
  // same width and writes the result back in it.
  const auto mismatched = std::find_if(tensors.begin(), tensors.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (mismatched != tensors.end()) {
    MS_LOG(ERROR) << "PowFusion " << kTensorNames[static_cast<size_t>(mismatched - tensors.begin())] << " has dtype "
                  << static_cast<int>((*mismatched)->data_type()) << " against the input dtype "
                  << static_cast<int>(data_type) << "; the device reads all three as one type.";
    return RET_ERROR;
  }
  // The result is described by the operand being raised, not by the exponent applied to it.
  const auto &input_shape = in_tensors_[kInputIdx]->shape();
  if (out_tensors_[kOutputIdx]->shape() != input_shape) {
    MS_LOG(ERROR) << "PowFusion output holds " << out_tensors_[kOutputIdx]->shape().size() << " ranks against the "
                  << input_shape.size() << " of the input.";
    return RET_ERROR;
  }
  // The exponent either lines up with the operand element by element or is a single value carried over it.
  // Anything in between is left to the CPU: the device has no rule for aligning two shapes here.
  if (in_tensors_[kExponentIdx]->shape() != input_shape && !IsScalarExponent(in_tensors_[kExponentIdx])) {
    MS_LOG(ERROR) << "PowFusion exponent is neither the shape of the input nor a single value: "
                  << in_tensors_[kExponentIdx]->ElementsNum() << " elements against "
                  << in_tensors_[kInputIdx]->ElementsNum() << ".";
    return RET_ERROR;
  }
  // The two constants travel to the device beside the data. Over a whole-number operand it reads them in that
  // width, so a fraction loses everything below its point and answers a different function than this operator
  // promises. The CPU carries the fraction over the same operand, so the pair is left there.
  const auto *affine = reinterpret_cast<const PowParameter *>(op_parameter_);
  if (IsIntegerOperand(data_type) && !(IsWholeNumber(affine->scale_) && IsWholeNumber(affine->shift_))) {
    MS_LOG(ERROR) << "PowFusion over an integer operand takes whole-number scale and shift, got " << affine->scale_
                  << " and " << affine->shift_ << ".";
    return RET_ERROR;
  }
  // ElementsNum answers in int64 while the count travels as an unsigned long long, so the bound below is
  // one being set rather than a type being respected: the device is not asked to walk past an int.
  const auto elems = out_tensors_[kOutputIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "PowFusion invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int PowFusionDSPKernel::CheckSpecs() { return CheckOperands(); }

int PowFusionDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and a resized graph may skip
  // Prepare, so the contract is settled again here before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<PowParameter *>(op_parameter_);
  auto *input = in_tensors_[kInputIdx];
  auto *exponent = in_tensors_[kExponentIdx];
  auto *output = out_tensors_[kOutputIdx];

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "PowFusionDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {input, exponent, output};
  const auto without_data =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor->data() == nullptr; });
  if (without_data != tensors.end()) {
    MS_LOG(ERROR) << "PowFusionDSPKernel " << kTensorNames[static_cast<size_t>(without_data - tensors.begin())]
                  << " has no data.";
    return RET_ERROR;
  }
  std::array<uint64_t, kTensorCount> pointers = {};
  std::transform(tensors.begin(), tensors.end(), pointers.begin(),
                 [&allocator](const lite::Tensor *tensor) { return allocator->GetDeviceMemPtr(tensor->data()); });
  const auto unbacked = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (unbacked != pointers.end()) {
    MS_LOG(ERROR) << "PowFusionDSPKernel device pointer " << static_cast<size_t>(unbacked - pointers.begin())
                  << " is null.";
    return RET_ERROR;
  }

  const auto elems = output->ElementsNum();
  // armc takes the element count as `unsigned long long`, the same type as uint64_t on this target.
  const uint64_t length = static_cast<uint64_t>(elems);
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  // scale_ and shift_ are carried as floats; over an integer operand the device truncates them to the width it
  // reads, so a non-integral one loses its fraction there rather than here.
  const bool broadcast = in_tensors_[kExponentIdx]->shape() != input->shape();
  // pow_fusion_func answers with the dsplib status codes; kSuccess is what its siblings check, and reading
  // RET_OK here only ever agreed because both are zero.
  const auto ret = pow_fusion_func(pointers[0], pointers[1], pointers[2], length, param->scale_, param->shift_,
                                   broadcast, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "PowFusionDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_PowFusion, DSPKernelCreator<PowFusionDSPKernel>)
// Integer operands are keyed by their own width, which is also the width the result comes back in.
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_PowFusion, DSPKernelCreator<PowFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_PowFusion, DSPKernelCreator<PowFusionDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_PowFusion, DSPKernelCreator<PowFusionDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8 and float64, the widths the FT04 library raises nothing to.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_PowFusion, DSPKernelCreator<PowFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_PowFusion, DSPKernelCreator<PowFusionDSPKernel>)
#endif
}  // namespace mindspore::kernel
