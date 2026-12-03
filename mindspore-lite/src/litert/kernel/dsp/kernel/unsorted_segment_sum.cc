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

#include "src/litert/kernel/dsp/kernel/unsorted_segment_sum.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include "include/api/data_type.h"
#include "src/litert/kernel_registry.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_UnsortedSegmentSum;

namespace mindspore::kernel {

constexpr size_t kDataIdx = 0;
constexpr size_t kSegmentIdsIdx = 1;
constexpr size_t kNumSegmentsIdx = 2;
constexpr size_t kOutputIdx = 0;
constexpr size_t kDevicePtrOutputIdx = 2;
constexpr int64_t kMinElements = 1;
constexpr int kMaxInt = 2147483647;

static bool IsSupportedDtype(TypeId dtype) {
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

static bool HasPositiveShape(const std::vector<int> &shape) {
  return !shape.empty() && std::all_of(shape.begin(), shape.end(), [](int dim) { return dim > 0; });
}

static bool HasSegmentShapePrefix(const lite::Tensor *data, const lite::Tensor *segment_ids) {
  const auto &data_shape = data->shape();
  const auto &ids_shape = segment_ids->shape();
  return ids_shape.size() <= data_shape.size() && std::equal(ids_shape.begin(), ids_shape.end(), data_shape.begin());
}

static bool HasOutputShape(const lite::Tensor *data, const lite::Tensor *segment_ids, const lite::Tensor *output,
                           int32_t id_max) {
  const auto &data_shape = data->shape();
  const auto &ids_shape = segment_ids->shape();
  const auto &out_shape = output->shape();
  if (!HasPositiveShape(out_shape) || out_shape[0] != id_max) {
    return false;
  }
  const size_t trailing_dims = data_shape.size() - ids_shape.size();
  if (out_shape.size() != trailing_dims + 1) {
    return false;
  }
  return std::equal(data_shape.begin() + ids_shape.size(), data_shape.end(), out_shape.begin() + 1);
}

static bool AreSegmentIdsValid(const lite::Tensor *segment_ids, int64_t count, int32_t id_max) {
  const auto *ids = reinterpret_cast<const int32_t *>(segment_ids->data());
  return std::all_of(ids, ids + count, [id_max](int32_t id) { return id >= 0 && id < id_max; });
}

int UnsortedSegmentSumDSPKernel::ResolveDims() {
  const auto *data = in_tensors_[kDataIdx];
  const auto *segment_ids = in_tensors_[kSegmentIdsIdx];
  if (!HasPositiveShape(data->shape()) || !HasPositiveShape(segment_ids->shape()) ||
      !HasSegmentShapePrefix(data, segment_ids)) {
    MS_LOG(ERROR) << "unsorted_segment_sum shapes do not follow the segment prefix contract.";
    return RET_ERROR;
  }
  dim0_ = segment_ids->ElementsNum();
  if (dim0_ < kMinElements || data->ElementsNum() % dim0_ != 0) {
    MS_LOG(ERROR) << "unsorted_segment_sum input element num is not divisible by segment ids.";
    return RET_ERROR;
  }
  dim1_ = data->ElementsNum() / dim0_;
  if (dim1_ < kMinElements || dim1_ > kMaxInt || dim0_ > kMaxInt) {
    MS_LOG(ERROR) << "unsorted_segment_sum dims out of int range.";
    return RET_ERROR;
  }
  return RET_OK;
}

static bool HasValidTensors(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs) {
  if (inputs.size() != INPUT_TENSOR_SIZE_3 || outputs.size() != OUTPUT_TENSOR_SIZE_1) {
    return false;
  }
  return std::all_of(inputs.begin(), inputs.end(), [](const lite::Tensor *t) { return t != nullptr; }) &&
         outputs[kOutputIdx] != nullptr;
}

static bool HasValidDtypes(const lite::Tensor *data, const lite::Tensor *segment_ids, const lite::Tensor *num_segments,
                           const lite::Tensor *output) {
  return IsSupportedDtype(data->data_type()) && output->data_type() == data->data_type() &&
         segment_ids->data_type() == kNumberTypeInt32 && num_segments->data_type() == kNumberTypeInt32 &&
         num_segments->ElementsNum() == 1;
}

int UnsortedSegmentSumDSPKernel::CheckSpecs() {
  if (!HasValidTensors(in_tensors_, out_tensors_)) {
    MS_LOG(ERROR) << "unsorted_segment_sum tensor count invalid.";
    return RET_ERROR;
  }
  const auto *data = in_tensors_[kDataIdx];
  const auto *segment_ids = in_tensors_[kSegmentIdsIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (!HasValidDtypes(data, segment_ids, in_tensors_[kNumSegmentsIdx], output)) {
    MS_LOG(ERROR) << "unsorted_segment_sum dtype mismatch.";
    return RET_ERROR;
  }
  if (ResolveDims() != RET_OK) {
    return RET_ERROR;
  }
  if (output->shape().empty() || output->ElementsNum() < kMinElements || output->ElementsNum() % dim1_ != 0) {
    MS_LOG(ERROR) << "unsorted_segment_sum output shape is invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int UnsortedSegmentSumDSPKernel::CheckRunPreconditions() {
  if (!HasValidTensors(in_tensors_, out_tensors_)) {
    MS_LOG(ERROR) << "UnsortedSegmentSumDSPKernel tensor count invalid.";
    return RET_ERROR;
  }
  const auto *data = in_tensors_[kDataIdx];
  const auto *segment_ids = in_tensors_[kSegmentIdsIdx];
  const auto *output = out_tensors_[kOutputIdx];
  const auto *num_segments = in_tensors_[kNumSegmentsIdx];
  if (!HasValidDtypes(data, segment_ids, num_segments, output) || num_segments->data() == nullptr) {
    MS_LOG(ERROR) << "UnsortedSegmentSumDSPKernel dtype mismatch or invalid num_segments.";
    return RET_ERROR;
  }
  if (ResolveDims() != RET_OK || output->ElementsNum() % dim1_ != 0) {
    MS_LOG(ERROR) << "UnsortedSegmentSumDSPKernel dims invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int UnsortedSegmentSumDSPKernel::Prepare() { return RET_OK; }

int UnsortedSegmentSumDSPKernel::GetDevicePtrs(
  std::array<uint64_t, INPUT_TENSOR_SIZE_2 + OUTPUT_TENSOR_SIZE_1> *device_ptrs) const {
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "UnsortedSegmentSumDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const std::array<const lite::Tensor *, INPUT_TENSOR_SIZE_2 + OUTPUT_TENSOR_SIZE_1> tensors = {
    in_tensors_[kDataIdx], in_tensors_[kSegmentIdsIdx], out_tensors_[kOutputIdx]};
  std::transform(tensors.begin(), tensors.end(), device_ptrs->begin(),
                 [&allocator](const lite::Tensor *tensor) { return allocator->GetDeviceMemPtr(tensor->data()); });
  const auto missing = std::find_if(device_ptrs->begin(), device_ptrs->end(), [](uint64_t ptr) { return ptr == 0; });
  if (missing != device_ptrs->end()) {
    MS_LOG(ERROR) << "UnsortedSegmentSumDSPKernel device ptr is null at " << (missing - device_ptrs->begin()) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int UnsortedSegmentSumDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "UnsortedSegmentSumDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  for (const auto *tensor : in_tensors_) {
    if (tensor->data() == nullptr) {
      MS_LOG(ERROR) << "UnsortedSegmentSumDSPKernel input data is null.";
      return RET_ERROR;
    }
  }
  auto *output = out_tensors_[kOutputIdx];
  if (output->data() == nullptr) {
    MS_LOG(ERROR) << "UnsortedSegmentSumDSPKernel output data is null.";
    return RET_ERROR;
  }
  std::array<uint64_t, INPUT_TENSOR_SIZE_2 + OUTPUT_TENSOR_SIZE_1> device_ptrs{};
  if (GetDevicePtrs(&device_ptrs) != RET_OK) {
    return RET_ERROR;
  }
  const int32_t id_max = *reinterpret_cast<const int32_t *>(in_tensors_[kNumSegmentsIdx]->data());
  if (id_max <= 0 || output->ElementsNum() != static_cast<int64_t>(id_max) * dim1_ ||
      !HasOutputShape(in_tensors_[kDataIdx], in_tensors_[kSegmentIdsIdx], output, id_max) ||
      !AreSegmentIdsValid(in_tensors_[kSegmentIdsIdx], dim0_, id_max)) {
    MS_LOG(ERROR) << "UnsortedSegmentSumDSPKernel segment id or output shape invalid.";
    return RET_ERROR;
  }
  const size_t output_bytes = static_cast<size_t>(output->ElementsNum()) * lite::DataTypeSize(output->data_type());
  std::memset(output->MutableData(), 0, output_bytes);
  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = unsorted_segment_sum_func(
    device_ptrs[kDataIdx], device_ptrs[kSegmentIdsIdx], device_ptrs[kDevicePtrOutputIdx], static_cast<int>(dim0_),
    static_cast<int>(dim1_), id_max, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_UnsortedSegmentSum, DSPKernelCreator<UnsortedSegmentSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_UnsortedSegmentSum, DSPKernelCreator<UnsortedSegmentSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_UnsortedSegmentSum, DSPKernelCreator<UnsortedSegmentSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_UnsortedSegmentSum, DSPKernelCreator<UnsortedSegmentSumDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_UnsortedSegmentSum, DSPKernelCreator<UnsortedSegmentSumDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_UnsortedSegmentSum, DSPKernelCreator<UnsortedSegmentSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_UnsortedSegmentSum, DSPKernelCreator<UnsortedSegmentSumDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_UnsortedSegmentSum, DSPKernelCreator<UnsortedSegmentSumDSPKernel>)
#endif
}  // namespace mindspore::kernel
