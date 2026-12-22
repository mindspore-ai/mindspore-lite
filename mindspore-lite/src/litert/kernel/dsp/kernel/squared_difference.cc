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

#include "src/litert/kernel/dsp/kernel/squared_difference.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SquaredDifference;

namespace mindspore::kernel {
namespace {
constexpr size_t kInput0Idx = 0;
constexpr size_t kInput1Idx = 1;
constexpr size_t kOutputIdx = 0;
constexpr int kBroadcastUnit = 1;
// armc square_difference.c lays the dimensions out in eight-slot arrays (SD_MAX_DIMS), so a wider rank
// would run past the host-side parameter block before the device ever sees it.
constexpr size_t kMaxRank = 8;
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();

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

bool HasPositiveDims(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// Whether every tensor carries a shape the checks below can index; a graph still guessing hands out -1 for a
// dimension it has not worked out yet.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    return tensor == nullptr || !HasPositiveDims(tensor->shape());
  });
  return guessing == tensors.end();
}
}  // namespace

int SquaredDifferenceDSPKernel::Prepare() {
  // DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
  // DSPKernel::ReSize only re-runs Prepare, so the contract is settled here once the shapes are final. An
  // unsettled graph holds nothing to settle or refuse, and is left to the next Prepare and to Run.
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int SquaredDifferenceDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "SquaredDifference kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "SquaredDifference expects " << INPUT_TENSOR_SIZE_2 << " inputs, got " << in_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SquaredDifference expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  const auto *input0 = in_tensors_[kInput0Idx];
  const auto *input1 = in_tensors_[kInput1Idx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input0 == nullptr || input1 == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "SquaredDifference input or output is null.";
    return RET_ERROR;
  }
  const auto data_type = input0->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "SquaredDifference unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (input1->data_type() != data_type || output->data_type() != data_type) {
    MS_LOG(ERROR) << "SquaredDifference needs one width for both inputs and the output, got "
                  << static_cast<int>(data_type) << ", " << static_cast<int>(input1->data_type()) << " and "
                  << static_cast<int>(output->data_type()) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int SquaredDifferenceDSPKernel::CheckShapes() const {
  const auto &shape0 = in_tensors_[kInput0Idx]->shape();
  const auto &shape1 = in_tensors_[kInput1Idx]->shape();
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  if (shape0.size() > kMaxRank || shape1.size() > kMaxRank || out_shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "SquaredDifference ranks " << shape0.size() << ", " << shape1.size() << " and " << out_shape.size()
                  << " exceed the " << kMaxRank << " axes the device reads.";
    return RET_ERROR;
  }
  if (!HasPositiveDims(shape0) || !HasPositiveDims(shape1) || !HasPositiveDims(out_shape)) {
    MS_LOG(ERROR) << "SquaredDifference input or output holds a non-positive or empty shape.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SquaredDifferenceDSPKernel::CheckBroadcast() const {
  const auto &shape0 = in_tensors_[kInput0Idx]->shape();
  const auto &shape1 = in_tensors_[kInput1Idx]->shape();
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  const auto out_rank = out_shape.size();
  if (out_rank != std::max(shape0.size(), shape1.size())) {
    MS_LOG(ERROR) << "SquaredDifference output rank " << out_rank << " is not the wider input rank "
                  << std::max(shape0.size(), shape1.size()) << ".";
    return RET_ERROR;
  }
  const auto lead0 = out_rank - shape0.size();
  const auto lead1 = out_rank - shape1.size();
  for (size_t i = 0; i < out_rank; ++i) {
    const int dim0 = (i < lead0) ? kBroadcastUnit : shape0[i - lead0];
    const int dim1 = (i < lead1) ? kBroadcastUnit : shape1[i - lead1];
    if (dim0 != dim1 && dim0 != kBroadcastUnit && dim1 != kBroadcastUnit) {
      MS_LOG(ERROR) << "SquaredDifference cannot broadcast extent " << dim0 << " against " << dim1 << " on axis " << i
                    << ".";
      return RET_ERROR;
    }
    const int expected = (dim0 == kBroadcastUnit) ? dim1 : dim0;
    if (out_shape[i] != expected) {
      MS_LOG(ERROR) << "SquaredDifference output dimension " << i << " is " << out_shape[i] << " against the broadcast "
                    << expected << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SquaredDifferenceDSPKernel::ResolveGeometry() {
  if (CheckShapes() != RET_OK || CheckBroadcast() != RET_OK) {
    return RET_ERROR;
  }
  const auto elements0 = in_tensors_[kInput0Idx]->ElementsNum();
  const auto elements1 = in_tensors_[kInput1Idx]->ElementsNum();
  const auto elements = out_tensors_[kOutputIdx]->ElementsNum();
  if (elements0 <= 0 || elements0 > kMaxElements || elements1 <= 0 || elements1 > kMaxElements || elements <= 0 ||
      elements > kMaxElements) {
    MS_LOG(ERROR) << "SquaredDifference holds " << elements0 << ", " << elements1 << " and " << elements
                  << " elements, which the device counts in an int.";
    return RET_ERROR;
  }
  const auto &shape0 = in_tensors_[kInput0Idx]->shape();
  const auto &shape1 = in_tensors_[kInput1Idx]->shape();
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  input0_shape_.assign(shape0.begin(), shape0.end());
  input1_shape_.assign(shape1.begin(), shape1.end());
  output_shape_.assign(out_shape.begin(), out_shape.end());
  return RET_OK;
}

int SquaredDifferenceDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveGeometry();
}

int SquaredDifferenceDSPKernel::Run() {
  // Checked again: a graph whose output shape was unknown at creation never reached CheckSpecs, and a resized
  // graph may skip Prepare.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "SquaredDifference DSP allocator is null.";
    return RET_ERROR;
  }
  const auto *input0 = in_tensors_[kInput0Idx];
  const auto *input1 = in_tensors_[kInput1Idx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input0->data() == nullptr || input1->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "SquaredDifference input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t in0_ptr = allocator->GetDeviceMemPtr(input0->data());
  const uint64_t in1_ptr = allocator->GetDeviceMemPtr(input1->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in0_ptr == 0 || in1_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "SquaredDifference device ptr is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input0->data_type());
  const int ret = square_difference_func(
    in0_ptr, in1_ptr, out_ptr, input0_shape_.data(), static_cast<int>(input0_shape_.size()), input1_shape_.data(),
    static_cast<int>(input1_shape_.size()), output_shape_.data(), static_cast<int>(output_shape_.size()),
    static_cast<unsigned int>(core_mask_), dtype, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SquaredDifference, DSPKernelCreator<SquaredDifferenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_SquaredDifference, DSPKernelCreator<SquaredDifferenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_SquaredDifference, DSPKernelCreator<SquaredDifferenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_SquaredDifference, DSPKernelCreator<SquaredDifferenceDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SquaredDifference, DSPKernelCreator<SquaredDifferenceDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SquaredDifference, DSPKernelCreator<SquaredDifferenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_SquaredDifference, DSPKernelCreator<SquaredDifferenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_SquaredDifference, DSPKernelCreator<SquaredDifferenceDSPKernel>)
#endif
}  // namespace mindspore::kernel
