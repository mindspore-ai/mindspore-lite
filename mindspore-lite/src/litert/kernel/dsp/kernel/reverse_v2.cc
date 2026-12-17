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
#include "src/litert/kernel/dsp/kernel/reverse_v2.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_ReverseV2;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kAxisIdx = 1;
constexpr size_t kOutputIdx = 0;
// The operator is (input, axis) in and one tensor out, which is the arity the shape inference reads.
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The axes are carried as int32 values, and the device reads the shape as at most eight axes.
constexpr TypeId kAxisDataType = kNumberTypeInt32;
constexpr size_t kAxisRank = 1;
constexpr size_t kMinRank = 1;
constexpr size_t kMaxRank = 8;

bool IsSupportedReverseV2Dtype(TypeId dtype) {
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

int ReverseV2DSPKernel::Prepare() { return CheckSpecs(); }

int ReverseV2DSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "ReverseV2 kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "ReverseV2 expects " << kInputTensorCount << " inputs (input, axis), got " << in_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "ReverseV2 expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], in_tensors_[kAxisIdx],
                                                            out_tensors_[kOutputIdx]};
  const std::array<const char *, kTensorCount> names = {"input", "axis", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "ReverseV2 " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = tensors[0]->data_type();
  if (!IsSupportedReverseV2Dtype(data_type)) {
    MS_LOG(ERROR) << "ReverseV2 unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device is told one width and moves the elements with it, so the result has to be of that width.
  if (tensors[2]->data_type() != data_type) {
    MS_LOG(ERROR) << "ReverseV2 output dtype " << static_cast<int>(tensors[2]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (tensors[1]->data_type() != kAxisDataType) {
    MS_LOG(ERROR) << "ReverseV2 axis dtype " << static_cast<int>(tensors[1]->data_type()) << " against the "
                  << static_cast<int>(kAxisDataType) << " the device reads it in.";
    return RET_ERROR;
  }
  if (tensors[1]->shape().size() != kAxisRank) {
    MS_LOG(ERROR) << "ReverseV2 axis carries rank " << tensors[1]->shape().size() << "; the axes are one vector.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReverseV2DSPKernel::ResolveAxes(std::vector<int32_t> *axes) const {
  if (axes == nullptr) {
    MS_LOG(ERROR) << "ReverseV2 axis output is null.";
    return RET_ERROR;
  }
  const auto *axis_tensor = in_tensors_[kAxisIdx];
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  if (in_shape.size() < kMinRank || in_shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "ReverseV2 input has rank " << in_shape.size() << "; the device reads between " << kMinRank
                  << " and " << kMaxRank << " axes.";
    return RET_ERROR;
  }
  const auto rank = static_cast<int32_t>(in_shape.size());
  const auto count = axis_tensor->ElementsNum();
  if (count <= 0) {
    MS_LOG(ERROR) << "ReverseV2 axis holds " << count << " axes.";
    return RET_ERROR;
  }
  axes->clear();
  axes->reserve(static_cast<size_t>(count));
  const auto *given = reinterpret_cast<const int32_t *>(axis_tensor->data());
  for (int64_t i = 0; i < count; ++i) {
    if (given == nullptr) {
      // A graph whose axes are only known at run time still has to be refused here rather than read as zero.
      MS_LOG(ERROR) << "ReverseV2 axis data is null.";
      return RET_ERROR;
    }
    int32_t axis = given[i];
    if (axis < 0) {
      axis += rank;
    }
    if (axis < 0 || axis >= rank) {
      MS_LOG(ERROR) << "ReverseV2 names axis " << given[i] << " of an input with " << rank << " axes.";
      return RET_ERROR;
    }
    axes->push_back(axis);
  }
  return RET_OK;
}

int ReverseV2DSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  if (ResolveAxes(&axes_) != RET_OK) {
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  const auto bad_extent = std::find_if(in_shape.begin(), in_shape.end(), [](int extent) { return extent <= 0; });
  if (bad_extent != in_shape.end()) {
    MS_LOG(ERROR) << "ReverseV2 input holds an extent of " << *bad_extent << ".";
    return RET_ERROR;
  }
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  if (out_shape != in_shape) {
    MS_LOG(ERROR) << "ReverseV2 output is not the shape of its input: reversal keeps the shape.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReverseV2DSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated: the axes read below are
  // only safe once CheckSpecs has agreed what the shapes are.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ReverseV2 DSP allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "ReverseV2 input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "ReverseV2 device pointer for " << (input_ptr == 0 ? "input" : "output") << " is null.";
    return RET_ERROR;
  }
  // The shape and the axes are read on the host by the library and copied into its parameter block, so they go over as
  // they stand rather than as device addresses.
  auto shape = input->shape();
  const int ret = reverse_func(input_ptr, output_ptr, shape.data(), static_cast<int>(shape.size()), axes_.data(),
                               static_cast<int>(axes_.size()), static_cast<unsigned int>(core_mask_),
                               static_cast<int>(input->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "ReverseV2 run failed, ret=" << ret << ", axes=" << axes_.size() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_ReverseV2, DSPKernelCreator<ReverseV2DSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_ReverseV2, DSPKernelCreator<ReverseV2DSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_ReverseV2, DSPKernelCreator<ReverseV2DSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_ReverseV2, DSPKernelCreator<ReverseV2DSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_ReverseV2, DSPKernelCreator<ReverseV2DSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_ReverseV2, DSPKernelCreator<ReverseV2DSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_ReverseV2, DSPKernelCreator<ReverseV2DSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_ReverseV2, DSPKernelCreator<ReverseV2DSPKernel>)
#endif
}  // namespace mindspore::kernel
