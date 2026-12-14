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
#include "src/litert/kernel/dsp/kernel/scatter_nd.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_ScatterNd;

namespace mindspore::kernel {
namespace {
constexpr size_t kIndicesIdx = 0;
constexpr size_t kUpdatesIdx = 1;
constexpr size_t kShapeIdx = 2;
constexpr size_t kOutputIdx = 0;
// (indices, updates) and optionally the shape the output was built from.
constexpr size_t kMinInputTensorCount = 2;
constexpr size_t kMaxInputTensorCount = 3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr TypeId kIndexDataType = kNumberTypeInt32;
constexpr size_t kMinRank = 1;
constexpr size_t kMaxRank = 8;

// Product of the extents from `first` on, or -1 when it would not fit the element count.
int64_t TailSize(const std::vector<int> &shape, size_t first) {
  int64_t size = 1;
  for (size_t i = first; i < shape.size(); ++i) {
    if (size > std::numeric_limits<int64_t>::max() / shape[i]) {
      return -1;
    }
    size *= shape[i];
  }
  return size;
}

bool IsSupportedScatterNdDtype(TypeId dtype) {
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

int ScatterNdDSPKernel::Prepare() { return CheckSpecs(); }

int ScatterNdDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "ScatterNd kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() < kMinInputTensorCount || in_tensors_.size() > kMaxInputTensorCount) {
    MS_LOG(ERROR) << "ScatterNd expects " << kMinInputTensorCount << " or " << kMaxInputTensorCount
                  << " inputs (indices, updates[, shape]), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "ScatterNd expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (in_tensors_[kIndicesIdx] == nullptr || in_tensors_[kUpdatesIdx] == nullptr ||
      out_tensors_[kOutputIdx] == nullptr) {
    MS_LOG(ERROR) << "ScatterNd indices, updates or output is null.";
    return RET_ERROR;
  }
  const auto dtype = in_tensors_[kUpdatesIdx]->data_type();
  if (!IsSupportedScatterNdDtype(dtype)) {
    MS_LOG(ERROR) << "ScatterNd unsupported updates dtype: " << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  // The device is told one width and writes the updates in it.
  if (out_tensors_[kOutputIdx]->data_type() != dtype) {
    MS_LOG(ERROR) << "ScatterNd output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the updates dtype " << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  if (in_tensors_[kIndicesIdx]->data_type() != kIndexDataType) {
    MS_LOG(ERROR) << "ScatterNd indices dtype " << static_cast<int>(in_tensors_[kIndicesIdx]->data_type())
                  << " against the " << static_cast<int>(kIndexDataType) << " the device reads them in.";
    return RET_ERROR;
  }
  if (in_tensors_.size() == kMaxInputTensorCount) {
    if (in_tensors_[kShapeIdx] == nullptr || in_tensors_[kShapeIdx]->data_type() != kIndexDataType) {
      MS_LOG(ERROR) << "ScatterNd shape input has to be the int32 values the output was built from.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int ScatterNdDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  const auto &indices_shape = in_tensors_[kIndicesIdx]->shape();
  const auto &output_shape = out_tensors_[kOutputIdx]->shape();
  if (output_shape.size() < kMinRank || output_shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "ScatterNd output has rank " << output_shape.size() << "; the device reads between " << kMinRank
                  << " and " << kMaxRank << " axes.";
    return RET_ERROR;
  }
  if (indices_shape.empty()) {
    MS_LOG(ERROR) << "ScatterNd indices carry no axes.";
    return RET_ERROR;
  }
  const auto bad_extent =
    std::find_if(output_shape.begin(), output_shape.end(), [](int extent) { return extent <= 0; });
  if (bad_extent != output_shape.end()) {
    MS_LOG(ERROR) << "ScatterNd output holds an extent of " << *bad_extent << ".";
    return RET_ERROR;
  }
  // The last axis of the indices is the length of one index tuple, which cannot exceed the rank of the output.
  const auto tuple_length = indices_shape.back();
  if (tuple_length <= 0 || static_cast<size_t>(tuple_length) > output_shape.size()) {
    MS_LOG(ERROR) << "ScatterNd index tuples of " << tuple_length << " against an output of rank "
                  << output_shape.size() << ".";
    return RET_ERROR;
  }
  if (in_tensors_.size() == kMaxInputTensorCount &&
      in_tensors_[kShapeIdx]->ElementsNum() != static_cast<int64_t>(output_shape.size())) {
    MS_LOG(ERROR) << "ScatterNd shape input holds " << in_tensors_[kShapeIdx]->ElementsNum() << " values against an "
                  << "output of rank " << output_shape.size() << ".";
    return RET_ERROR;
  }
  // The device reads one block of `inner` values per tuple and nothing bounds that read, so the operand has to
  // carry exactly the values the tuples consume.
  const auto tuple_count = in_tensors_[kIndicesIdx]->ElementsNum() / tuple_length;
  const auto inner = TailSize(output_shape, static_cast<size_t>(tuple_length));
  if (inner < 0 || in_tensors_[kUpdatesIdx]->ElementsNum() != tuple_count * inner) {
    MS_LOG(ERROR) << "ScatterNd updates hold " << in_tensors_[kUpdatesIdx]->ElementsNum() << " values against "
                  << tuple_count << " tuples of " << inner << " values.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ScatterNdDSPKernel::CheckIndexValues() const {
  const auto *given = reinterpret_cast<const int32_t *>(in_tensors_[kIndicesIdx]->data());
  if (given == nullptr) {
    MS_LOG(ERROR) << "ScatterNd index data is null.";
    return RET_ERROR;
  }
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  const auto tuple_length = in_tensors_[kIndicesIdx]->shape().back();
  const auto count = in_tensors_[kIndicesIdx]->ElementsNum();
  for (int64_t i = 0; i < count; ++i) {
    const auto axis = static_cast<size_t>(i % tuple_length);
    const auto extent = out_shape[axis];
    if (given[i] < 0 || given[i] >= extent) {
      MS_LOG(ERROR) << "ScatterNd index " << given[i] << " lands outside axis " << axis << " of extent " << extent
                    << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int ScatterNdDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *indices = in_tensors_[kIndicesIdx];
  auto *updates = in_tensors_[kUpdatesIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ScatterNd DSP allocator is null.";
    return RET_ERROR;
  }
  if (indices->data() == nullptr || updates->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "ScatterNd indices, updates or output data is null.";
    return RET_ERROR;
  }
  if (CheckIndexValues() != RET_OK) {
    return RET_ERROR;
  }
  // The device writes the scattered positions only, so the positions nobody writes stay zero: the output is cleared
  // here before it is handed over.
  std::memset(output->MutableData(), 0, output->Size());

  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  const uint64_t indices_ptr = allocator->GetDeviceMemPtr(indices->data());
  const uint64_t updates_ptr = allocator->GetDeviceMemPtr(updates->data());
  if (output_ptr == 0 || indices_ptr == 0 || updates_ptr == 0) {
    MS_LOG(ERROR) << "ScatterNd device pointer is null.";
    return RET_ERROR;
  }
  // The shapes are read on the host by the library and copied into its parameter block.
  auto out_shape = output->shape();
  auto indices_shape = indices->shape();
  const int ret =
    scatter_nd_func(output_ptr, indices_ptr, updates_ptr, out_shape.data(), static_cast<int>(out_shape.size()),
                    indices_shape.data(), static_cast<int>(indices_shape.size()), static_cast<unsigned int>(core_mask_),
                    static_cast<int>(updates->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "ScatterNd run failed, ret=" << ret << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_ScatterNd, DSPKernelCreator<ScatterNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_ScatterNd, DSPKernelCreator<ScatterNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_ScatterNd, DSPKernelCreator<ScatterNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_ScatterNd, DSPKernelCreator<ScatterNdDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_ScatterNd, DSPKernelCreator<ScatterNdDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_ScatterNd, DSPKernelCreator<ScatterNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_ScatterNd, DSPKernelCreator<ScatterNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_ScatterNd, DSPKernelCreator<ScatterNdDSPKernel>)
#endif
}  // namespace mindspore::kernel
