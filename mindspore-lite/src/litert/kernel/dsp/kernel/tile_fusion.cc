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

#include "src/litert/kernel/dsp/kernel/tile_fusion.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

#include "armc/include/operator.h"
#include "src/common/utils.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_TileFusion;

namespace mindspore::kernel {
namespace {
constexpr size_t kDataIdx = 0;
constexpr size_t kMultiplesIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr int kMaxRank = MAX_SHAPE_SIZE;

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

bool IsShapeSafe(const std::vector<int> &shape) {
  if (shape.empty() || shape.size() > kMaxRank) {
    return false;
  }
  int64_t elements = 1;
  for (const int dim : shape) {
    if (dim <= 0 || elements > INT_MAX / dim) {
      return false;
    }
    elements *= dim;
  }
  return elements <= INT_MAX;
}

bool IsIntDtype(TypeId dtype) { return dtype == kNumberTypeInt || dtype == kNumberTypeInt32; }

int ReadAxes(const TileParameter *param, int rank, int multiple_count, std::vector<int> *axes) {
  if (param->dims_size_ == 0) {
    for (int i = 0; i < multiple_count; ++i) {
      axes->push_back(i);
    }
    return RET_OK;
  }
  if (param->dims_size_ != static_cast<size_t>(multiple_count)) {
    return RET_ERROR;
  }
  axes->assign(param->dims_, param->dims_ + multiple_count);
  std::vector<bool> seen(rank, false);
  for (const int axis : *axes) {
    if (axis < 0 || axis >= rank || seen[axis]) {
      return RET_ERROR;
    }
    seen[axis] = true;
  }
  return RET_OK;
}

int ResolveAxesOnly(const lite::Tensor *multiples, const TileParameter *param, int rank, std::vector<int> *axes) {
  if (multiples == nullptr || !IsIntDtype(multiples->data_type())) {
    MS_LOG(ERROR) << "TileFusion multiples must be an int tensor.";
    return RET_ERROR;
  }
  const int multiple_count = static_cast<int>(multiples->ElementsNum());
  if (multiple_count <= 0 || multiple_count > rank || ReadAxes(param, rank, multiple_count, axes) != RET_OK) {
    MS_LOG(ERROR) << "TileFusion axes or multiple count is invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReadMultiples(const lite::Tensor *multiples, const TileParameter *param, int rank, std::vector<int> *axes,
                  std::vector<int> *multiple_values) {
  if (multiples == nullptr || multiples->data() == nullptr) {
    MS_LOG(ERROR) << "TileFusion multiples data must be allocated.";
    return RET_ERROR;
  }
  if (ResolveAxesOnly(multiples, param, rank, axes) != RET_OK) {
    return RET_ERROR;
  }
  const int multiple_count = static_cast<int>(multiples->ElementsNum());
  const auto *multiple_data = reinterpret_cast<const int32_t *>(multiples->data());
  multiple_values->assign(multiple_data, multiple_data + multiple_count);
  return RET_OK;
}

int ExpandOutputShape(const std::vector<int> &axes, const std::vector<int> &multiple_values,
                      const std::vector<int> &input_shape, std::vector<int> *output_shape) {
  *output_shape = input_shape;
  for (size_t i = 0; i < axes.size(); ++i) {
    const int axis = axes[i];
    const int multiple = multiple_values[i];
    if (multiple <= 0 || (*output_shape)[axis] > INT_MAX / multiple) {
      MS_LOG(ERROR) << "TileFusion multiple value is invalid.";
      return RET_ERROR;
    }
    (*output_shape)[axis] *= multiple;
  }
  return RET_OK;
}

int64_t ElementCount(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>());
}

bool HasActiveDim(const std::vector<int> &multiple_values) {
  return std::any_of(multiple_values.begin(), multiple_values.end(), [](int multiple) { return multiple > 1; });
}

bool IsLastActiveDim(const std::vector<int> &multiple_values, size_t index) {
  return std::none_of(multiple_values.begin() + static_cast<std::ptrdiff_t>(index + 1), multiple_values.end(),
                      [](int multiple) { return multiple > 1; });
}

int ComputeStride(const std::vector<int> &shape, int axis, int *stride) {
  const int64_t value = std::accumulate(shape.begin() + axis, shape.end(), int64_t{1}, std::multiplies<int64_t>());
  if (value > INT_MAX) {
    MS_LOG(ERROR) << "TileFusion stride exceeds int range.";
    return RET_ERROR;
  }
  *stride = static_cast<int>(value);
  return RET_OK;
}
}  // namespace

int TileFusionDSPKernel::ValidateContract(const TileParameter *param, std::vector<int> *input_shape, int *rank) const {
  if (param == nullptr || in_tensors_.size() != kInputTensorCount || out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "TileFusion parameter or tensor count is invalid.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *multiples = in_tensors_[kMultiplesIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input == nullptr || multiples == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "TileFusion input or output tensor is null.";
    return RET_ERROR;
  }
  const auto dtype = input->data_type();
  if (!IsSupportedDtype(dtype) || output->data_type() != dtype) {
    MS_LOG(ERROR) << "TileFusion unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  *input_shape = input->shape();
  *rank = static_cast<int>(input_shape->size());
  if (!IsShapeSafe(*input_shape) || *rank > kMaxRank) {
    MS_LOG(ERROR) << "TileFusion input shape is invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TileFusionDSPKernel::BuildPlan(std::vector<int> *axes, std::vector<int> *multiple_values,
                                   std::vector<int> *input_shape, bool require_data) const {
  const auto *param = reinterpret_cast<const TileParameter *>(op_parameter_);
  int rank = 0;
  if (ValidateContract(param, input_shape, &rank) != RET_OK) {
    return RET_ERROR;
  }
  const auto *multiples = in_tensors_[kMultiplesIdx];
  if (multiples->data() == nullptr) {
    if (require_data) {
      MS_LOG(ERROR) << "TileFusion multiples data must be allocated.";
      return RET_ERROR;
    }
    const auto &output_shape = out_tensors_[kOutputIdx]->shape();
    if (ResolveAxesOnly(multiples, param, rank, axes) != RET_OK || output_shape.size() != input_shape->size() ||
        !IsShapeSafe(output_shape)) {
      MS_LOG(ERROR) << "TileFusion runtime multiples contract is invalid.";
      return RET_ERROR;
    }
    return RET_OK;
  }
  if (ReadMultiples(multiples, param, rank, axes, multiple_values) != RET_OK) {
    return RET_ERROR;
  }
  std::vector<int> output_shape;
  if (ExpandOutputShape(*axes, *multiple_values, *input_shape, &output_shape) != RET_OK) {
    return RET_ERROR;
  }
  if (!IsShapeSafe(output_shape) || out_tensors_[kOutputIdx]->shape() != output_shape) {
    MS_LOG(ERROR) << "TileFusion output shape is invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TileFusionDSPKernel::CheckSpecs() {
  std::vector<int> axes;
  std::vector<int> multiple_values;
  std::vector<int> input_shape;
  return BuildPlan(&axes, &multiple_values, &input_shape, false);
}

int TileFusionDSPKernel::CheckRunPreconditions(std::vector<int> *axes, std::vector<int> *multiple_values,
                                               std::vector<int> *input_shape) const {
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TileFusionDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  return BuildPlan(axes, multiple_values, input_shape, true);
}

int TileFusionDSPKernel::ResolveDeviceBuffers(DeviceBuffers *buffers) const {
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TileFusionDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "TileFusionDSPKernel allocator is null.";
    return RET_ERROR;
  }
  for (const auto *tensor : in_tensors_) {
    if (tensor == nullptr || tensor->data() == nullptr) {
      MS_LOG(ERROR) << "TileFusion input tensor/data is null.";
      return RET_ERROR;
    }
  }
  for (const auto *tensor : out_tensors_) {
    if (tensor == nullptr || tensor->data() == nullptr) {
      MS_LOG(ERROR) << "TileFusion output tensor/data is null.";
      return RET_ERROR;
    }
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *output = out_tensors_[kOutputIdx];
  buffers->input_ptr = allocator->GetDeviceMemPtr(input->data());
  buffers->output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (buffers->input_ptr == 0 || buffers->output_ptr == 0) {
    MS_LOG(ERROR) << "TileFusionDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  buffers->dtype = input->data_type();
  buffers->element_size = lite::DataTypeSize(buffers->dtype);
  if (buffers->element_size == 0) {
    MS_LOG(ERROR) << "TileFusion element size is invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TileFusionDSPKernel::ExecuteTileStep(const TileStep &step, uint64_t output_ptr, StepResult *result) {
  int stride = 0;
  if (ComputeStride(*step.shape, step.axis, &stride) != RET_OK) {
    return RET_ERROR;
  }
  auto next_shape = *step.shape;
  next_shape[step.axis] *= step.multiple;
  void *temp = nullptr;
  uint64_t destination_ptr = output_ptr;
  if (!step.write_output) {
    const uint64_t next_bytes = static_cast<uint64_t>(ElementCount(next_shape)) * step.element_size;
    // FT04 is a 32-bit target, so this guard is live before narrowing the allocation size to size_t.
    if (next_bytes > std::numeric_limits<size_t>::max()) {
      MS_LOG(ERROR) << "TileFusion temporary buffer is too large.";
      return RET_ERROR;
    }
    auto allocator = dsp_runtime_->GetAllocator();
    if (allocator == nullptr) {
      MS_LOG(ERROR) << "TileFusionDSPKernel allocator is null.";
      return RET_ERROR;
    }
    temp = allocator->Malloc(static_cast<size_t>(next_bytes));
    if (temp == nullptr) {
      MS_LOG(ERROR) << "TileFusion temporary buffer allocation failed.";
      return RET_ERROR;
    }
    destination_ptr = allocator->GetDeviceMemPtr(temp);
    if (destination_ptr == 0) {
      allocator->Free(temp);
      MS_LOG(ERROR) << "TileFusion temporary device ptr is null.";
      return RET_ERROR;
    }
  }
  const int rank = static_cast<int>(step.shape->size());
  const int ret = tile_func(step.source_ptr, destination_ptr, step.shape->data(), rank, step.axis, step.multiple,
                            stride, static_cast<unsigned int>(core_mask_), step.dtype, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    if (temp != nullptr) {
      auto allocator = dsp_runtime_->GetAllocator();
      if (allocator != nullptr) {
        allocator->Free(temp);
      }
    }
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << step.dtype << " ret=" << ret;
    return RET_ERROR;
  }
  result->destination_ptr = destination_ptr;
  result->destination_host = temp;
  return RET_OK;
}

int TileFusionDSPKernel::ExecutePlan(const std::vector<int> &axes, const std::vector<int> &multiple_values,
                                     std::vector<int> input_shape, const DeviceBuffers &buffers) {
  if (!HasActiveDim(multiple_values)) {
    const int ret = reshape_func(buffers.input_ptr, buffers.output_ptr, ElementCount(input_shape),
                                 static_cast<unsigned int>(core_mask_), static_cast<int>(buffers.dtype),
                                 static_cast<int>(GetMemType()));
    if (ret != kSuccess) {
      MS_LOG(ERROR) << this->name() << " identity copy failed, dtype=" << buffers.dtype << " ret=" << ret;
      return RET_ERROR;
    }
    return RET_OK;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "TileFusionDSPKernel allocator is null.";
    return RET_ERROR;
  }
  uint64_t source_ptr = buffers.input_ptr;
  void *source_host = nullptr;
  for (size_t i = 0; i < axes.size(); ++i) {
    const int multiple = multiple_values[i];
    if (multiple == 1) {
      continue;
    }
    TileStep step{&input_shape,
                  source_ptr,
                  axes[i],
                  multiple,
                  buffers.element_size,
                  static_cast<int>(buffers.dtype),
                  IsLastActiveDim(multiple_values, i)};
    StepResult result;
    if (ExecuteTileStep(step, buffers.output_ptr, &result) != RET_OK) {
      if (source_host != nullptr) {
        allocator->Free(source_host);
      }
      return RET_ERROR;
    }
    if (source_host != nullptr) {
      allocator->Free(source_host);
    }
    input_shape[axes[i]] *= multiple;
    source_host = result.destination_host;
    source_ptr = result.destination_ptr;
  }
  return RET_OK;
}

int TileFusionDSPKernel::Run() {
  std::vector<int> axes;
  std::vector<int> multiple_values;
  std::vector<int> input_shape;
  if (CheckRunPreconditions(&axes, &multiple_values, &input_shape) != RET_OK) {
    return RET_ERROR;
  }
  DeviceBuffers buffers;
  if (ResolveDeviceBuffers(&buffers) != RET_OK) {
    return RET_ERROR;
  }
  return ExecutePlan(axes, multiple_values, input_shape, buffers);
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_TileFusion, DSPKernelCreator<TileFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_TileFusion, DSPKernelCreator<TileFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_TileFusion, DSPKernelCreator<TileFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_TileFusion, DSPKernelCreator<TileFusionDSPKernel>)
#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_TileFusion, DSPKernelCreator<TileFusionDSPKernel>)
#endif
#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_TileFusion, DSPKernelCreator<TileFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_TileFusion, DSPKernelCreator<TileFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_TileFusion, DSPKernelCreator<TileFusionDSPKernel>)
#endif
}  // namespace mindspore::kernel
