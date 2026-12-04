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

#include "src/litert/kernel/dsp/kernel/broadcast_to.h"
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BroadcastTo;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
// broadcast_to_func hands both shapes to one DSP kernel whose element walk is indexed by an int, so a
// shape wider than this, or one holding more elements than an int counts, cannot be launched.
constexpr size_t kMaxRank = 8;
// A dimension of 1 is the one a broadcast repeats along; any other value has to reappear unchanged.
constexpr int kSingletonDim = 1;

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

const lite::Tensor *BroadcastToDSPKernel::Input() const {
  return in_tensors_.size() > kInIdx ? in_tensors_[kInIdx] : nullptr;
}

const lite::Tensor *BroadcastToDSPKernel::Output() const {
  return out_tensors_.size() > kOutIdx ? out_tensors_[kOutIdx] : nullptr;
}

int BroadcastToDSPKernel::Prepare() { return ResolveGeometry(); }

int BroadcastToDSPKernel::CheckSpecs() { return ResolveGeometry(); }

int BroadcastToDSPKernel::CheckTensors() const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 && in_tensors_.size() != INPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "BroadcastTo needs the value and, when the target shape is an input rather than an "
                     "attribute, that shape, got "
                  << in_tensors_.size() << " inputs.";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "BroadcastTo expects 1 output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (Input() == nullptr || Output() == nullptr) {
    MS_LOG(ERROR) << "BroadcastTo input or output tensor is null.";
    return RET_ERROR;
  }
  // The DSP reads the two tensors as the same width, so a dtype that differs between them would be
  // read back as garbage instead of being converted.
  if (Output()->data_type() != Input()->data_type()) {
    MS_LOG(ERROR) << "BroadcastTo output dtype " << static_cast<int>(Output()->data_type())
                  << " differs from input dtype " << static_cast<int>(Input()->data_type()) << ".";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(Input()->data_type())) {
    MS_LOG(ERROR) << "BroadcastTo unsupported dtype: " << static_cast<int>(Input()->data_type()) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int BroadcastToDSPKernel::CheckBroadcastRule() const {
  const auto &input_shape = Input()->shape();
  const auto &output_shape = Output()->shape();
  if (input_shape.size() > kMaxRank || output_shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "BroadcastTo supports at most " << kMaxRank << " dimensions, got ranks " << input_shape.size()
                  << " and " << output_shape.size() << ".";
    return RET_ERROR;
  }
  if (input_shape.size() > output_shape.size()) {
    MS_LOG(ERROR) << "BroadcastTo cannot shorten rank " << input_shape.size() << " to " << output_shape.size() << ".";
    return RET_ERROR;
  }
  const auto bad_extent =
    std::find_if(output_shape.begin(), output_shape.end(), [](int extent) { return extent <= 0; });
  if (bad_extent != output_shape.end()) {
    MS_LOG(ERROR) << "BroadcastTo output dimension " << std::distance(output_shape.begin(), bad_extent) << " is "
                  << *bad_extent << ".";
    return RET_ERROR;
  }
  if (Output()->ElementsNum() <= 0 || Output()->ElementsNum() > static_cast<int64_t>(std::numeric_limits<int>::max())) {
    MS_LOG(ERROR) << "BroadcastTo output holds " << Output()->ElementsNum() << " elements, which the DSP cannot index.";
    return RET_ERROR;
  }
  // The input lines up with the trailing dimensions of the output. A dimension of its own is kept, a
  // singleton repeats, and anything else describes a tensor the output does not contain. The pair is read
  // straight off the two shapes: ResolveGeometry runs on every inference, so nothing is gathered into
  // intermediate vectors here.
  const auto rank_gap = output_shape.size() - input_shape.size();
  for (size_t i = 0; i < input_shape.size(); ++i) {
    const int input_extent = input_shape[i];
    const int output_extent = output_shape[rank_gap + i];
    if (input_extent != kSingletonDim && input_extent != output_extent) {
      MS_LOG(ERROR) << "BroadcastTo dimension " << i << " is " << input_extent << " but the target shape has "
                    << output_extent << " there.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int BroadcastToDSPKernel::ResolveGeometry() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckBroadcastRule() != RET_OK) {
    return RET_ERROR;
  }
  // The shapes are kept because the call takes contiguous arrays of them. They are refreshed only when they
  // actually changed, so a steady graph does not allocate on every inference.
  if (input_shape_ != Input()->shape()) {
    input_shape_ = Input()->shape();
  }
  if (output_shape_ != Output()->shape()) {
    output_shape_ = Output()->shape();
  }
  return RET_OK;
}

int BroadcastToDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph whose output shape was unknown at creation never reached CheckSpecs, and a resized graph
  // may skip Prepare, so both shapes are settled again before any pointer goes over.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "BroadcastTo DSP allocator is null.";
    return RET_ERROR;
  }
  auto *input = Input();
  auto *output = Output();
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "BroadcastTo input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t in_device_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_device_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_device_ptr == 0 || out_device_ptr == 0) {
    MS_LOG(ERROR) << "BroadcastTo device ptr is null.";
    return RET_ERROR;
  }
  const auto dtype = Input()->data_type();
  const int ret =
    broadcast_to_func(in_device_ptr, out_device_ptr, input_shape_.data(), static_cast<int>(input_shape_.size()),
                      output_shape_.data(), static_cast<int>(output_shape_.size()),
                      static_cast<unsigned int>(core_mask_), static_cast<int>(dtype), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "BroadcastTo run failed, dtype=" << static_cast<int>(dtype) << ", ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_BroadcastTo, DSPKernelCreator<BroadcastToDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_BroadcastTo, DSPKernelCreator<BroadcastToDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_BroadcastTo, DSPKernelCreator<BroadcastToDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_BroadcastTo, DSPKernelCreator<BroadcastToDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_BroadcastTo, DSPKernelCreator<BroadcastToDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and complex128. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_BroadcastTo, DSPKernelCreator<BroadcastToDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_BroadcastTo, DSPKernelCreator<BroadcastToDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_BroadcastTo, DSPKernelCreator<BroadcastToDSPKernel>)
#endif
}  // namespace mindspore::kernel
