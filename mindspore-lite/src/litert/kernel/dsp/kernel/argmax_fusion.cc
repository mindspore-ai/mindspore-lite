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

#include "src/litert/kernel/dsp/kernel/argmax_fusion.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/arg_min_max_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_ArgMaxFusion;

namespace mindspore::kernel {
namespace {
constexpr int kMaxOutputs = 2;
constexpr int kFirstOutputIdx = 0;
constexpr int kSecondOutputIdx = 1;
constexpr int kIndexMode = 0;
constexpr int kValueMode = 1;
constexpr int kSingleTopK = 1;
constexpr int kTwoByteTopK = 2;
constexpr size_t kTwoByteElem = sizeof(uint16_t);
constexpr size_t kStrideCount = static_cast<size_t>(kArgMaxMaxDims);
constexpr int kRank0 = 0;

// The device selects one kernel family per input dtype; the FT04 build adds fp16, the FT78 build
// adds int8 and fp64 (the config lists only those dtypes for each target).
bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64) {
    return true;
  }
#endif
  return false;
}

bool IsTwoByteDtype(TypeId dtype) { return dtype == kNumberTypeFloat16 || dtype == kNumberTypeInt16; }

bool HasUnsettledDims(const std::vector<int> &shape) {
  return std::find_if(shape.begin(), shape.end(), [](int dim) { return dim < 0; }) != shape.end();
}

// Whether every tensor carries a shape the checks can index; an unsettled graph still hands out -1.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    if (tensor == nullptr) {
      return true;
    }
    return HasUnsettledDims(tensor->shape());
  });
  return guessing == tensors.end();
}

bool HasSupportedShape(const std::vector<int> &shape) {
  if (shape.empty() || shape.size() > kStrideCount) {
    return false;
  }
  int64_t elements = 1;
  for (int dim : shape) {
    if (dim <= 0 || elements > std::numeric_limits<int>::max() / dim) {
      return false;
    }
    elements *= dim;
  }
  return true;
}

int ValidateOutputShape(const std::vector<lite::Tensor *> &outputs, const std::vector<int> &expected_shape) {
  for (const auto *output : outputs) {
    if (output == nullptr) {
      MS_LOG(ERROR) << "ArgMaxFusion output tensor is null.";
      return RET_ERROR;
    }
    if (output->shape() != expected_shape) {
      MS_LOG(ERROR) << "ArgMaxFusion output shape does not match the reduced input shape.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int ValidateOutputs(const std::vector<lite::Tensor *> &outputs, TypeId in_dtype, bool out_value,
                    const std::vector<int> &expected_shape) {
  if (outputs.empty() || outputs.size() > static_cast<size_t>(kMaxOutputs)) {
    MS_LOG(ERROR) << "ArgMaxFusion expects one or two outputs, got " << outputs.size() << ".";
    return RET_ERROR;
  }
  if (ValidateOutputShape(outputs, expected_shape) != RET_OK) {
    return RET_ERROR;
  }
  if (outputs.size() == static_cast<size_t>(kMaxOutputs)) {
    if (outputs[0]->data_type() != kNumberTypeInt32 || outputs[1]->data_type() != in_dtype) {
      MS_LOG(ERROR) << "ArgMaxFusion two-output form expects int32 indices then values of the input dtype.";
      return RET_ERROR;
    }
    return RET_OK;
  }
  const auto expected_dtype = out_value ? in_dtype : kNumberTypeInt32;
  if (outputs[0]->data_type() != expected_dtype) {
    MS_LOG(ERROR) << "ArgMaxFusion single output data type " << static_cast<int>(outputs[0]->data_type())
                  << " against the " << static_cast<int>(expected_dtype) << " the selected mode writes.";
    return RET_ERROR;
  }
  return RET_OK;
}

bool ComputeStrides(const std::vector<int> &shape, std::vector<int> *strides) {
  strides->assign(kStrideCount, 0);
  int64_t stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= kRank0; --i) {
    (*strides)[static_cast<size_t>(i)] = static_cast<int>(stride);
    stride *= shape[static_cast<size_t>(i)];
    if (stride > std::numeric_limits<int>::max()) {
      return false;
    }
  }
  return true;
}

int BuildShapeArrays(const std::vector<int> &in_shape, int axis, int topk, std::vector<int> *shape_vec,
                     std::vector<int> *in_strides, std::vector<int> *out_strides) {
  shape_vec->assign(kStrideCount, 0);
  std::copy(in_shape.begin(), in_shape.end(), shape_vec->begin());
  auto reduced_shape = in_shape;
  reduced_shape[static_cast<size_t>(axis)] = topk;
  if (!ComputeStrides(in_shape, in_strides) || !ComputeStrides(reduced_shape, out_strides)) {
    MS_LOG(ERROR) << "ArgMaxFusion shape exceeds the device index range.";
    return RET_ERROR;
  }
  return RET_OK;
}

// Copies the best slice (k=0) of a top-k=2 result into the top-k=1 output tensors.
void CopyBestSlice(const uint8_t *scratch, size_t index_bytes, size_t outer, size_t inner, lite::Tensor *first_output,
                   lite::Tensor *second_output) {
  auto *index_out = reinterpret_cast<int32_t *>(first_output->MutableData());
  const auto *index_host = reinterpret_cast<const int32_t *>(scratch);
  const auto *value_host = scratch + index_bytes;
  auto *value_out = second_output != nullptr ? static_cast<uint8_t *>(second_output->MutableData()) : nullptr;
  for (size_t i = 0; i < outer; ++i) {
    for (size_t j = 0; j < inner; ++j) {
      const size_t actual = i * inner + j;
      const size_t temp = (i * static_cast<size_t>(kTwoByteTopK)) * inner + j;
      index_out[actual] = index_host[temp];
      if (value_out != nullptr) {
        std::memcpy(value_out + actual * kTwoByteElem, value_host + temp * kTwoByteElem, kTwoByteElem);
      }
    }
  }
}

int ResolvePointers(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, const lite::Tensor *input,
                    const lite::Tensor *first_output, const lite::Tensor *second_output, uint64_t *input_ptr,
                    uint64_t *first_ptr, uint64_t *value_ptr) {
  if (input->data() == nullptr || first_output->data() == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion input or first output data is null.";
    return RET_ERROR;
  }
  *input_ptr = allocator->GetDeviceMemPtr(input->data());
  *first_ptr = allocator->GetDeviceMemPtr(first_output->data());
  if (*input_ptr == 0 || *first_ptr == 0) {
    MS_LOG(ERROR) << "ArgMaxFusion input or first output device pointer is null.";
    return RET_ERROR;
  }
  if (second_output == nullptr) {
    return RET_OK;
  }
  if (second_output->data() == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion value output data is null.";
    return RET_ERROR;
  }
  *value_ptr = allocator->GetDeviceMemPtr(second_output->data());
  if (*value_ptr == 0) {
    MS_LOG(ERROR) << "ArgMaxFusion value output device pointer is null.";
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace

int ArgMaxFusionDSPKernel::Prepare() {
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion dsp runtime is null.";
    return RET_ERROR;
  }
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion allocator is null.";
    return RET_ERROR;
  }
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int ArgMaxFusionDSPKernel::CheckSpecs() {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "ArgMaxFusion expects " << INPUT_TENSOR_SIZE_1 << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kArgMaxInputIdx];
  if (input == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion input tensor is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const ArgMinMaxParameter *>(op_parameter_);
  const auto in_shape = input->shape();
  if (!HasSupportedShape(in_shape)) {
    MS_LOG(ERROR) << "ArgMaxFusion input rank or shape is not supported by the device.";
    return RET_ERROR;
  }
  const auto dtype = input->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "ArgMaxFusion unsupported input data type " << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  if (param->select_last_index_) {
    MS_LOG(ERROR) << "ArgMaxFusion select_last_index is not supported by the device.";
    return RET_ERROR;
  }
  const int rank = static_cast<int>(in_shape.size());
  const int axis = param->axis_ < 0 ? param->axis_ + rank : param->axis_;
  if (axis < 0 || axis >= rank) {
    MS_LOG(ERROR) << "ArgMaxFusion axis " << param->axis_ << " is out of range for rank " << rank << ".";
    return RET_ERROR;
  }
  if (param->topk_ <= 0 || param->topk_ > in_shape[static_cast<size_t>(axis)]) {
    MS_LOG(ERROR) << "ArgMaxFusion topk " << param->topk_ << " does not fit axis extent "
                  << in_shape[static_cast<size_t>(axis)] << ".";
    return RET_ERROR;
  }
  auto expected_shape = in_shape;
  if (param->topk_ == kSingleTopK && !param->keep_dims_) {
    expected_shape.erase(expected_shape.begin() + axis);
  } else {
    expected_shape[static_cast<size_t>(axis)] = param->topk_;
  }
  return ValidateOutputs(out_tensors_, dtype, param->out_value_, expected_shape);
}

ArgMaxFusionDSPKernel::~ArgMaxFusionDSPKernel() { FreeScratch(); }

void ArgMaxFusionDSPKernel::FreeScratch() {
  if (allocator_ != nullptr && scratch_buffer_ != nullptr) {
    allocator_->Free(scratch_buffer_);
  }
  scratch_buffer_ = nullptr;
  scratch_size_ = 0;
}

int ArgMaxFusionDSPKernel::EnsureScratch(size_t required) {
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion allocator is null.";
    return RET_ERROR;
  }
  if (scratch_buffer_ != nullptr && scratch_size_ >= required) {
    return RET_OK;
  }
  FreeScratch();
  scratch_buffer_ = allocator_->Malloc(required);
  if (scratch_buffer_ == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion allocate scratch failed, size=" << required;
    return RET_ERROR;
  }
  scratch_size_ = required;
  return RET_OK;
}

// The FT04 armc top-k=1 index path returns zeroed indices for the two 2-byte widths while top-k=2
// selects the right indices, so those widths run top-k=2 into scratch and keep the best slice.
int ArgMaxFusionDSPKernel::RunTwoByteTopKOne(const std::vector<int> &in_shape, const lite::Tensor *input,
                                             lite::Tensor *first_output, lite::Tensor *second_output, int axis) {
  const int rank = static_cast<int>(in_shape.size());
  size_t outer = 1;
  size_t inner = 1;
  for (int d = 0; d < axis; ++d) {
    outer *= static_cast<size_t>(in_shape[static_cast<size_t>(d)]);
  }
  for (int d = axis + 1; d < rank; ++d) {
    inner *= static_cast<size_t>(in_shape[static_cast<size_t>(d)]);
  }
  const size_t axis_size = static_cast<size_t>(in_shape[static_cast<size_t>(axis)]);
  const size_t out_count = outer * inner;
  if (out_count == 0 || out_count > std::numeric_limits<size_t>::max() / static_cast<size_t>(kTwoByteTopK)) {
    MS_LOG(ERROR) << "ArgMaxFusion output count is invalid.";
    return RET_ERROR;
  }
  auto *index_out = reinterpret_cast<int32_t *>(first_output->MutableData());
  if (axis_size == 1) {
    std::memset(index_out, 0, out_count * sizeof(int32_t));
    if (second_output != nullptr) {
      std::memcpy(second_output->MutableData(), input->data(), out_count * kTwoByteElem);
    }
    return RET_OK;
  }
  const size_t temp_count = out_count * static_cast<size_t>(kTwoByteTopK);
  if (temp_count > std::numeric_limits<size_t>::max() / kTwoByteElem) {
    MS_LOG(ERROR) << "ArgMaxFusion scratch size is invalid.";
    return RET_ERROR;
  }
  const size_t index_bytes = temp_count * sizeof(int32_t);
  const size_t value_bytes = second_output != nullptr ? temp_count * kTwoByteElem : 0;
  if (index_bytes > std::numeric_limits<size_t>::max() - value_bytes) {
    MS_LOG(ERROR) << "ArgMaxFusion scratch size overflows.";
    return RET_ERROR;
  }
  if (EnsureScratch(index_bytes + value_bytes) != RET_OK) {
    return RET_ERROR;
  }
  auto *scratch = static_cast<uint8_t *>(scratch_buffer_);
  const uint64_t index_dev = allocator_->GetDeviceMemPtr(scratch);
  if (index_dev == 0) {
    MS_LOG(ERROR) << "ArgMaxFusion scratch device pointer is null.";
    return RET_ERROR;
  }
  const uint64_t value_dev = second_output != nullptr ? index_dev + index_bytes : 0;
  const uint64_t input_dev = allocator_->GetDeviceMemPtr(input->data());
  if (input_dev == 0) {
    MS_LOG(ERROR) << "ArgMaxFusion input device pointer is null.";
    return RET_ERROR;
  }
  std::vector<int> shape_vec;
  std::vector<int> in_strides;
  std::vector<int> out_strides;
  if (BuildShapeArrays(in_shape, axis, kTwoByteTopK, &shape_vec, &in_strides, &out_strides) != RET_OK) {
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = arg_max_func(input_dev, index_dev, value_dev, shape_vec.data(), in_strides.data(), out_strides.data(),
                               rank, axis, kTwoByteTopK, kIndexMode, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " two-byte top-k run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  CopyBestSlice(scratch, index_bytes, outer, inner, first_output, second_output);
  return RET_OK;
}

int ArgMaxFusionDSPKernel::Run() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion dsp runtime is null.";
    return RET_ERROR;
  }
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "ArgMaxFusion allocator is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const ArgMinMaxParameter *>(op_parameter_);
  const auto *input = in_tensors_[kArgMaxInputIdx];
  auto *first_output = out_tensors_[kFirstOutputIdx];
  auto *second_output =
    out_tensors_.size() == static_cast<size_t>(kMaxOutputs) ? out_tensors_[kSecondOutputIdx] : nullptr;
  if (input->data() == nullptr || first_output->data() == nullptr ||
      (second_output != nullptr && second_output->data() == nullptr)) {
    MS_LOG(ERROR) << "ArgMaxFusion input or output data is null.";
    return RET_ERROR;
  }
  const int rank = static_cast<int>(input->shape().size());
  const int axis = param->axis_ < 0 ? param->axis_ + rank : param->axis_;
  const bool indices_needed = out_tensors_.size() == static_cast<size_t>(kMaxOutputs) || !param->out_value_;
  if (IsTwoByteDtype(input->data_type()) && param->topk_ == kSingleTopK && indices_needed) {
    return RunTwoByteTopKOne(input->shape(), input, first_output, second_output, axis);
  }
  uint64_t input_ptr = 0;
  uint64_t first_ptr = 0;
  uint64_t value_ptr = 0;
  if (ResolvePointers(allocator_, input, first_output, second_output, &input_ptr, &first_ptr, &value_ptr) != RET_OK) {
    return RET_ERROR;
  }
  int out_value = kIndexMode;
  if (second_output == nullptr && param->out_value_) {
    out_value = kValueMode;
  }
  std::vector<int> shape_vec;
  std::vector<int> in_strides;
  std::vector<int> out_strides;
  if (BuildShapeArrays(input->shape(), axis, param->topk_, &shape_vec, &in_strides, &out_strides) != RET_OK) {
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = arg_max_func(input_ptr, first_ptr, value_ptr, shape_vec.data(), in_strides.data(), out_strides.data(),
                               rank, axis, param->topk_, out_value, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_ArgMaxFusion, DSPKernelCreator<ArgMaxFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_ArgMaxFusion, DSPKernelCreator<ArgMaxFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_ArgMaxFusion, DSPKernelCreator<ArgMaxFusionDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_ArgMaxFusion, DSPKernelCreator<ArgMaxFusionDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_ArgMaxFusion, DSPKernelCreator<ArgMaxFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_ArgMaxFusion, DSPKernelCreator<ArgMaxFusionDSPKernel>)
#endif
}  // namespace mindspore::kernel
