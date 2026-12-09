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
#include "src/litert/kernel/dsp/kernel/instance_norm.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/instance_norm_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_InstanceNorm;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kGammaIdx = 1;
constexpr size_t kBetaIdx = 2;
constexpr size_t kOutputIdx = 0;
// Where each operand sits in the pointer array handed to the call. kOutputIdx indexes out_tensors_, which is a
// different list, so the output slot is named apart from it.
constexpr size_t kInputSlot = 0;
constexpr size_t kGammaSlot = 1;
constexpr size_t kBetaSlot = 2;
// The operator is (x, gamma, beta) in and one tensor out, which is the arity the CPU kernel and the shape inference
// read.
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The output is the slot past the three operands in the pointer array handed to the call.
constexpr size_t kOutputSlot = kInputTensorCount;
// The channel axis sits right behind the batch one: the device walks one channel of one sample as a contiguous run,
// which is the layout the normalization is defined over.
constexpr size_t kMinRank = 2;
constexpr size_t kChannelAxis = 1;
// The device counts the run of one channel and the number of channels in an int.
constexpr int64_t kMaxCount = std::numeric_limits<int>::max();
// The scale and the shift are read as fp32 whatever the activations are held in, which is how the CPU kernel takes
// them as well.
constexpr TypeId kStatisticDataType = kNumberTypeFloat32;
constexpr size_t kStatisticCount = 2;
// The bits an fp32 value is held in, and the mask of everything but its sign.
constexpr uint32_t kSignBit = 0x80000000u;
constexpr uint32_t kNotSignBits = 0x7fffffffu;
constexpr uint32_t kInfinityExponent = 0xffu;
constexpr uint32_t kExponentShift = 23;

// Only the full width is served: the device's half kernel reads the scale and the shift as half vectors, while the
// operator hands them over in fp32, so a half graph is left to the CPU rather than given vectors it would misread.
bool IsSupportedInstanceNormDtype(TypeId dtype) { return dtype == kNumberTypeFloat32; }

// True for the epsilon the device may be handed: nothing below zero, and neither an overflow nor a not-a-number. The
// reading is made on the stored bits because this tree is compiled with -ffast-math, which lets a plain finiteness test
// turn into a constant; a negative zero is a zero, which the device accepts.
bool IsNonNegativeFinite(float value) {
  uint32_t bits = 0;
  (void)std::memcpy(&bits, &value, sizeof(bits));
  const bool negative = (bits & kSignBit) != 0 && (bits & kNotSignBits) != 0;
  return !negative && (bits & kNotSignBits) < (kInfinityExponent << kExponentShift);
}
}  // namespace

int InstanceNormDSPKernel::Prepare() { return CheckSpecs(); }

int InstanceNormDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "InstanceNorm kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "InstanceNorm expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "InstanceNorm expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], in_tensors_[kGammaIdx],
                                                            in_tensors_[kBetaIdx], out_tensors_[kOutputIdx]};
  const std::array<const char *, kTensorCount> names = {"input", "gamma", "beta", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "InstanceNorm " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = tensors[0]->data_type();
  if (!IsSupportedInstanceNormDtype(data_type)) {
    MS_LOG(ERROR) << "InstanceNorm unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device is told one width for the activations and reads the vectors in it as well.
  const std::array<const lite::Tensor *, kTensorCount - 1> operands = {tensors[1], tensors[2], tensors[3]};
  const std::array<const char *, kTensorCount - 1> operand_names = {"gamma", "beta", "output"};
  for (size_t i = 0; i < operands.size(); ++i) {
    const auto expected = (i < kStatisticCount) ? kStatisticDataType : data_type;
    if (operands[i]->data_type() != expected) {
      MS_LOG(ERROR) << "InstanceNorm " << operand_names[i] << " is width " << static_cast<int>(operands[i]->data_type())
                    << " against the " << static_cast<int>(expected) << " the device reads it in.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int InstanceNormDSPKernel::ResolveGeometry(int *batch, int *channel, int *inner) const {
  if (batch == nullptr || channel == nullptr || inner == nullptr) {
    MS_LOG(ERROR) << "InstanceNorm geometry output is null.";
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  if (in_shape.size() < kMinRank) {
    MS_LOG(ERROR) << "InstanceNorm input has rank " << in_shape.size() << ", which has no channel axis to read.";
    return RET_ERROR;
  }
  if (in_shape[0] <= 0) {
    MS_LOG(ERROR) << "InstanceNorm batch is " << in_shape[0] << ".";
    return RET_ERROR;
  }
  const int64_t samples = in_shape[0];
  const int64_t channels = in_shape[kChannelAxis];
  if (channels <= 0) {
    MS_LOG(ERROR) << "InstanceNorm channel is " << channels << ".";
    return RET_ERROR;
  }
  if (samples > kMaxCount || channels > kMaxCount) {
    MS_LOG(ERROR) << "InstanceNorm input folds into " << samples << " samples of " << channels
                  << " channels, past what the device counts in an int.";
    return RET_ERROR;
  }
  int64_t units = 1;
  for (size_t dim = kChannelAxis + 1; dim < in_shape.size(); ++dim) {
    if (in_shape[dim] <= 0) {
      MS_LOG(ERROR) << "InstanceNorm input dimension " << dim << " is " << in_shape[dim] << ".";
      return RET_ERROR;
    }
    if (units > kMaxCount / in_shape[dim]) {
      MS_LOG(ERROR) << "InstanceNorm input folds into more than " << kMaxCount
                    << " units into the device, which counts them in an int.";
      return RET_ERROR;
    }
    units *= in_shape[dim];
  }
  // Every vector carries one value per channel, which is what the device indexes them by.
  const std::array<const lite::Tensor *, kStatisticCount> statistics = {in_tensors_[kGammaIdx], in_tensors_[kBetaIdx]};
  const auto wrong_length = std::find_if(statistics.begin(), statistics.end(), [channels](const lite::Tensor *tensor) {
    return tensor->ElementsNum() != channels;
  });
  if (wrong_length != statistics.end()) {
    MS_LOG(ERROR) << "InstanceNorm statistic " << static_cast<size_t>(wrong_length - statistics.begin()) << " holds "
                  << (*wrong_length)->ElementsNum() << " values for " << channels << " channels.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const InstanceNormParameter *>(op_parameter_);
  if (!IsNonNegativeFinite(param->epsilon_)) {
    MS_LOG(ERROR) << "InstanceNorm epsilon of " << param->epsilon_ << " is negative, an overflow, or not a number.";
    return RET_ERROR;
  }
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  if (out_shape != in_shape) {
    MS_LOG(ERROR) << "InstanceNorm output is not the shape of its input: normalization keeps the shape.";
    return RET_ERROR;
  }
  *batch = static_cast<int>(samples);
  *channel = static_cast<int>(channels);
  *inner = static_cast<int>(units);
  return RET_OK;
}

int InstanceNormDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  int batch = 0;
  int channel = 0;
  int inner = 0;
  return ResolveGeometry(&batch, &channel, &inner);
}

int InstanceNormDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated: the counts read below are
  // only safe once the operands have been agreed. CheckSpecs is CheckOperands plus a geometry resolution and the
  // geometry is resolved right below, so only the operand half is repeated here rather than the whole contract.
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  int batch = 0;
  int channel = 0;
  int inner = 0;
  if (ResolveGeometry(&batch, &channel, &inner) != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "InstanceNorm DSP allocator is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *gamma = in_tensors_[kGammaIdx];
  auto *beta = in_tensors_[kBetaIdx];
  auto *output = out_tensors_[kOutputIdx];
  const std::array<const lite::Tensor *, kTensorCount> operands = {input, gamma, beta, output};
  const std::array<const char *, kTensorCount> names = {"input", "gamma", "beta", "output"};
  const auto absent = std::find_if(operands.begin(), operands.end(),
                                   [](const lite::Tensor *tensor) { return tensor->data() == nullptr; });
  if (absent != operands.end()) {
    MS_LOG(ERROR) << "InstanceNorm " << names[static_cast<size_t>(absent - operands.begin())] << " data is null.";
    return RET_ERROR;
  }
  const std::array<uint64_t, kTensorCount> pointers = {
    allocator->GetDeviceMemPtr(input->data()), allocator->GetDeviceMemPtr(gamma->data()),
    allocator->GetDeviceMemPtr(beta->data()), allocator->GetDeviceMemPtr(output->data())};
  const auto missing = std::find_if(pointers.begin(), pointers.end(), [](uint64_t pointer) { return pointer == 0; });
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "InstanceNorm " << names[static_cast<size_t>(missing - pointers.begin())]
                  << " device pointer is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const InstanceNormParameter *>(op_parameter_);
  const int ret =
    instance_norm_func(pointers[kInputSlot], pointers[kOutputSlot], pointers[kGammaSlot], pointers[kBetaSlot], batch,
                       channel, inner, param->epsilon_, static_cast<unsigned int>(core_mask_),
                       static_cast<int>(input->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "InstanceNorm run failed, ret=" << ret << ", batch=" << batch << ", channel=" << channel
                  << ", inner=" << inner << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_InstanceNorm, DSPKernelCreator<InstanceNormDSPKernel>)
}  // namespace mindspore::kernel
