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
#include "src/litert/kernel/cpu/fp32/scatter_elements_fp32.h"
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include "src/litert/kernel_registry.h"
#include "include/errorcode.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::lite::RET_PARAM_INVALID;
using mindspore::schema::PrimitiveType_ScatterElements;

namespace mindspore::kernel {
namespace {
template <typename T>
int ScatterElementsRun(void *cdata, int task_id, float, float) {
  auto kernel = static_cast<ScatterElementsCPUKernel *>(cdata);
  CHECK_NULL_RETURN(kernel);
  return kernel->ScatterElements<T>(task_id);
}
}  // namespace

int ScatterElementsCPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), DIMENSION_3D);
  CHECK_LESS_RETURN(out_tensors_.size(), 1);
  auto input = in_tensors_.at(kScatterInputIndex);
  auto indices = in_tensors_.at(kScatterIndicesIndex);
  auto update = in_tensors_.at(kScatterUpdateIndex);
  if (indices->data_type() != kNumberTypeInt32 && indices->data_type() != kNumberTypeInt &&
      indices->data_type() != kNumberTypeInt64) {
    MS_LOG(ERROR) << "Invalid indices data type, only support int32 and int64, but got: " << indices->data_type();
    return lite::RET_INPUT_PARAM_INVALID;
  }
  if (input->data_type() != kNumberTypeFloat32 && input->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "ScatterElements only supports float32 and int32 input, but got: " << input->data_type();
    return lite::RET_INPUT_PARAM_INVALID;
  }
  if (input->data_type() != update->data_type()) {
    MS_LOG(ERROR) << "input_x and update should have same data_type, but input_x got: " << input->data_type()
                  << " and update got: " << update->data_type();
    return lite::RET_INPUT_PARAM_INVALID;
  }
  // Duplicate indices would make parallel tasks write the same output element
  // concurrently and the result is undefined, so keep the scatter single
  // threaded as the sibling scatter kernels do.
  param_->op_parameter_.thread_num_ = 1;
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int ScatterElementsCPUKernel::ReSize() {
  CHECK_LESS_RETURN(in_tensors_.size(), DIMENSION_3D);
  auto input = in_tensors_.at(kScatterInputIndex);
  auto indices = in_tensors_.at(kScatterIndicesIndex);
  auto update = in_tensors_.at(kScatterUpdateIndex);
  auto input_shape = input->shape();
  auto indices_shape = indices->shape();
  auto update_shape = update->shape();
  input_rank_ = input_shape.size();
  const int indices_rank = static_cast<int>(indices_shape.size());
  const int update_rank = static_cast<int>(update_shape.size());
  axis_ = param_->axis_;

  // check input shape
  MS_CHECK_TRUE_MSG(input_rank_ >= DIMENSION_1D, RET_ERROR, "The rank of input must be greater equal than 1.");
  // check axis
  MS_CHECK_TRUE_MSG(axis_ < static_cast<int32_t>(input_rank_) && axis_ >= -(static_cast<int32_t>(input_rank_)),
                    RET_ERROR, "The value of axis must be between [-input_rank_, input_rank_).");
  if (axis_ < 0) {
    axis_ += input_rank_;
  }
  // check indices shape
  MS_CHECK_TRUE_MSG(indices_rank == input_rank_, RET_ERROR, "The rank of indices must be equal to input.");
  for (int i = 0; i < indices_rank; i++) {
    if (axis_ != i && input_shape[i] < indices_shape[i]) {
      MS_LOG(ERROR) << "The indices dims should be less than input dims, but got indices dim is: " << indices_shape[i]
                    << " at axis: " << i << ", while input dim is:" << input_shape[i];
      return RET_PARAM_INVALID;
    }
  }
  // check updates shape
  MS_CHECK_TRUE_MSG(update_rank == indices_rank, RET_PARAM_INVALID, "The rank of update must be equal to indices.");
  for (int i = 0; i < update_rank; i++) {
    if (update_shape[i] != indices_shape[i]) {
      MS_LOG(ERROR) << "The shape of 'indice' and the shape of 'update' should be same at axis: " << i << " , but got "
                    << "indice shape: " << indices_shape[i] << "; "
                    << "update shape: " << update_shape[i] << ".";
      return RET_PARAM_INVALID;
    }
  }

  input_axis_size_ = input_shape[axis_];
  indices_total_num_ =
    std::accumulate(indices_shape.begin(), indices_shape.end(), size_t(1), std::multiplies<size_t>());

  auto compute_strides = [](const std::vector<int> &shape, std::vector<size_t> *strides) {
    strides->resize(shape.size(), 1);
    for (size_t i = shape.size() - 1; i > 0; --i) {
      (*strides)[i - 1] = (*strides)[i] * static_cast<size_t>(shape[i]);
    }
  };
  compute_strides(indices_shape, &indices_stride_);
  compute_strides(input_shape, &output_stride_);
  return RET_OK;
}

template <typename I>
int ScatterElementsCPUKernel::Calculate(size_t *output_offset, size_t remain, size_t index, const I *indices) {
  for (int i = 0; i < input_rank_; ++i) {
    size_t output_dim_index = remain / this->indices_stride_[i];
    remain %= this->indices_stride_[i];
    if (i == this->axis_) {
      int64_t axis_index = static_cast<int64_t>(indices[index]);
      int64_t axis_size = static_cast<int64_t>(this->input_axis_size_);
      if (axis_index >= axis_size || axis_index < -axis_size) {
        MS_LOG(ERROR) << "ScatterElements index out of range: index value " << axis_index << " at position " << index
                      << " on axis " << this->axis_ << ", the valid range is [" << -axis_size << ", " << axis_size - 1
                      << "].";
        return lite::RET_PARAM_INVALID;
      }
      if (axis_index < 0) {
        axis_index += static_cast<int64_t>(this->input_axis_size_);
      }
      output_dim_index = static_cast<size_t>(axis_index);
    }
    *output_offset += this->output_stride_[i] * output_dim_index;
  }
  return RET_OK;
}

template <typename T>
int ScatterElementsCPUKernel::ScatterElements(int task_id) {
  CHECK_LESS_RETURN(in_tensors_.size(), DIMENSION_3D);
  CHECK_LESS_RETURN(out_tensors_.size(), 1);
  // ONNX ScatterElements allows int32 or int64 indices; read them with the
  // matching type like the sibling scatter/gather kernels do.
  if (in_tensors_[kScatterIndicesIndex]->data_type() == kNumberTypeInt64) {
    return ScatterElementsImpl<T, int64_t>(task_id);
  }
  return ScatterElementsImpl<T, int32_t>(task_id);
}

template <typename T, typename I>
int ScatterElementsCPUKernel::ScatterElementsImpl(int task_id) {
  auto *indices = reinterpret_cast<I *>(in_tensors_[kScatterIndicesIndex]->data());
  auto *updates = reinterpret_cast<T *>(in_tensors_[kScatterUpdateIndex]->data());
  auto *output = reinterpret_cast<T *>(out_tensors_[kOutputIndex]->data());

  size_t unit_per_thread = UP_DIV(indices_total_num_, static_cast<size_t>(param_->op_parameter_.thread_num_));
  size_t begin = unit_per_thread * static_cast<size_t>(task_id);
  size_t end = MSMIN(begin + unit_per_thread, indices_total_num_);
  for (size_t index = begin; index < end; index++) {
    size_t remain = index;
    size_t output_offset = 0;
    auto ret = Calculate<I>(&output_offset, remain, index, indices);
    if (ret != RET_OK) {
      return ret;
    }
    *(output + output_offset) = *(updates + index);
  }
  return RET_OK;
}

int ScatterElementsCPUKernel::Run() {
  CHECK_LESS_RETURN(in_tensors().size(), DIMENSION_3D);
  CHECK_LESS_RETURN(out_tensors().size(), 1);
  auto in_tensor = in_tensors().front();
  auto out_tensor = out_tensors().front();
  (void)memcpy(out_tensor->data(), in_tensor->data(), in_tensor->Size());
  auto data_type = in_tensors_[kScatterInputIndex]->data_type();
  if (data_type == kNumberTypeFloat32) {
    auto ret = ParallelLaunch(this->ms_context_, ScatterElementsRun<float>, this, op_parameter_->thread_num_);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "ParallelLaunch failed, ret: " << ret;
      return ret;
    }
  } else if (data_type == kNumberTypeInt32) {
    auto ret = ParallelLaunch(this->ms_context_, ScatterElementsRun<int>, this, op_parameter_->thread_num_);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "ParallelLaunch failed, ret: " << ret;
      return ret;
    }
  } else {
    MS_LOG(ERROR) << "ScatterElements only support int32 and float32 input tensor, but got " << data_type;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kCPU, kNumberTypeInt32, PrimitiveType_ScatterElements, LiteKernelCreator<ScatterElementsCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_ScatterElements, LiteKernelCreator<ScatterElementsCPUKernel>)
}  // namespace mindspore::kernel
