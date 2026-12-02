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

#include "src/litert/kernel/dsp/kernel/bias_add.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BiasAdd;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputXIdx = 0;
constexpr size_t kInputBiasIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The wrapper copies as many axes of the x shape as it is handed, so nothing on the host side trims a tall
// shape; the ceiling comes from the rest of the family, where every wrapper that can be read packs eight
// axes into its parameter block (ADD_MAX_DIMS, GREATER_MAX_DIMS and their siblings) and the device kernel
// behind bias_add is a binary. Eight is therefore kept as the highest shape this kernel carries, and a
// taller one stays with the CPU kernel rather than resting on an unreadable layout.
constexpr size_t kMaxRank = 8;
// The device is told which axis of the shape holds the channel, and it reads that axis off the end for a
// channel-last operand. The CPU kernel broadcasts the bias over the trailing shape too, so the two agree
// axis by axis rather than by a layout the host would have to trust.
constexpr int kChannelLastFormat = 1;
const char *const kOperandNames[kTensorCount] = {"x", "bias", "output"};

// A shape spelled out the way the log reads it: two shapes can hold the same number of axes and still
// disagree about what they are.
std::string DescribeShape(const std::vector<int> &shape) {
  std::string text = "{";
  for (size_t i = 0; i < shape.size(); ++i) {
    text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
  }
  return text + "}";
}

bool AreDimsPositive(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// Whether every tensor carries a shape the checks below can index. A graph that is still guessing hands out
// -1 for a dimension it has not worked out yet, and nothing about a shape that has not arrived can be
// settled or refused.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    return tensor == nullptr || !AreDimsPositive(tensor->shape());
  });
  return guessing == tensors.end();
}

bool IsSupportedBiasAddDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 ||
      dtype == kNumberTypeComplex64) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  // The FT78 library runs the operator over 8-bit, 64-bit and double-complex operands as well, and has no
  // fp16 at all; the widths are the ones its operator_config.yaml lists for the operator.
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}
}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
// DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes are final
// rather than trusted from creation. A shape that has not arrived holds nothing to settle or refuse, so an
// unsettled graph is left to the next Prepare and to Run, which verifies the same contract again.
int BiasAddDSPKernel::Prepare() {
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int BiasAddDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "BiasAdd kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "BiasAdd expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "BiasAdd expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputXIdx], in_tensors_[kInputBiasIdx],
                                                            out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "BiasAdd " << kOperandNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  auto *x = in_tensors_[kInputXIdx];
  auto *bias = in_tensors_[kInputBiasIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (!IsSupportedBiasAddDtype(x->data_type())) {
    MS_LOG(ERROR) << "BiasAdd cannot run on the device over input dtype " << static_cast<int>(x->data_type()) << ".";
    return RET_ERROR;
  }
  // The device reads the two operands with one width, so a bias of another one would be reinterpreted
  // rather than converted.
  if (bias->data_type() != x->data_type()) {
    MS_LOG(ERROR) << "BiasAdd bias dtype " << static_cast<int>(bias->data_type()) << " differs from the input dtype "
                  << static_cast<int>(x->data_type()) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != x->data_type()) {
    MS_LOG(ERROR) << "BiasAdd output dtype " << static_cast<int>(output->data_type())
                  << " differs from the input dtype " << static_cast<int>(x->data_type()) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int BiasAddDSPKernel::CheckGeometry() const {
  auto *x = in_tensors_[kInputXIdx];
  auto *bias = in_tensors_[kInputBiasIdx];
  auto *output = out_tensors_[kOutputIdx];
  const auto shape = x->shape();
  if (!AreDimsPositive(shape)) {
    MS_LOG(ERROR) << "BiasAdd needs a non-empty x with positive dims.";
    return RET_ERROR;
  }
  if (shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "BiasAdd cannot carry a rank " << shape.size() << " x to the device, which this family of "
                  << "kernels keeps to " << kMaxRank << " axes.";
    return RET_ERROR;
  }
  if (output->shape() != shape) {
    MS_LOG(ERROR) << "BiasAdd writes the x shape through, but the output holds " << DescribeShape(output->shape())
                  << " against the x " << DescribeShape(shape) << ".";
    return RET_ERROR;
  }
  if (!AreDimsPositive(bias->shape())) {
    MS_LOG(ERROR) << "BiasAdd needs a non-empty bias with positive dims.";
    return RET_ERROR;
  }
  // The channel count comes off the innermost axis of x, and the device addresses the bias by it: a bias
  // of any other length is read past its end, or leaves channels unadded.
  const auto channels = static_cast<int64_t>(shape[shape.size() - 1]);
  if (bias->ElementsNum() != channels) {
    MS_LOG(ERROR) << "BiasAdd bias holds " << bias->ElementsNum() << " entries against the " << channels
                  << " channels of the x.";
    return RET_ERROR;
  }
  return RET_OK;
}

int BiasAddDSPKernel::CheckSpecs() {
  const int operands = CheckOperands();
  if (operands != RET_OK) {
    return operands;
  }
  return CheckGeometry();
}

int BiasAddDSPKernel::Run() {
  const int specs = CheckSpecs();
  if (specs != RET_OK) {
    return specs;
  }
  auto *x = in_tensors_[kInputXIdx];
  auto *bias = in_tensors_[kInputBiasIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "BiasAddDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (x->data() == nullptr || bias->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "BiasAddDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t x_ptr = allocator->GetDeviceMemPtr(x->data());
  const uint64_t bias_ptr = allocator->GetDeviceMemPtr(bias->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (x_ptr == 0 || bias_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "BiasAddDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  // The shape travels as a mutable pointer, so it is taken off the tensor into storage this call owns.
  std::vector<int> dims = x->shape();
  const int shape_size = static_cast<int>(dims.size());
  const uint64_t length = static_cast<uint64_t>(x->ElementsNum());
  const int dtype = static_cast<int>(x->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = bias_add_func(x_ptr, bias_ptr, out_ptr, dims.data(), shape_size, kChannelLastFormat, length,
                                core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "BiasAddDSPKernel run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_BiasAdd, DSPKernelCreator<BiasAddDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_BiasAdd, DSPKernelCreator<BiasAddDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_BiasAdd, DSPKernelCreator<BiasAddDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_BiasAdd, DSPKernelCreator<BiasAddDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_BiasAdd, DSPKernelCreator<BiasAddDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, float64 and complex128. The three widths the FT04 library does not run this operator
// over, so they stay unregistered there rather than fall through to a device call that has nothing behind
// them.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_BiasAdd, DSPKernelCreator<BiasAddDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_BiasAdd, DSPKernelCreator<BiasAddDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_BiasAdd, DSPKernelCreator<BiasAddDSPKernel>)
#endif
}  // namespace mindspore::kernel
