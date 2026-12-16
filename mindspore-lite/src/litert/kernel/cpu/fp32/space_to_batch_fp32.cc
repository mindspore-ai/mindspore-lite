/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include "src/litert/kernel/cpu/fp32/space_to_batch_fp32.h"
#include "src/litert/kernel_registry.h"
#include "include/errorcode.h"
#include "nnacl_c/errorcode.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_FORMAT_ERR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SpaceToBatch;
using mindspore::schema::PrimitiveType_SpaceToBatchND;

namespace mindspore::kernel {
int SpaceToBatchCPUKernel::ProcessInput() {
  const auto *block_tensor = in_tensors_.at(SECOND_INPUT);
  const auto *padding_tensor = in_tensors_.at(THIRD_INPUT);
  if (block_tensor == nullptr || padding_tensor == nullptr) {
    return RET_ERROR;
  }
  const auto *block_shape = static_cast<const int *>(block_tensor->data());
  const auto *paddings = static_cast<const int *>(padding_tensor->data());
  const auto block_count = block_tensor->ElementsNum();
  constexpr auto kPaddingCount = sizeof(param_->paddings_) / sizeof(param_->paddings_[0]);
  if (block_shape == nullptr || paddings == nullptr || (block_count != 1 && block_count != DIMENSION_2D) ||
      padding_tensor->ElementsNum() != static_cast<int64_t>(kPaddingCount)) {
    MS_LOG(ERROR) << "Invalid SpaceToBatch block shape or paddings.";
    return RET_ERROR;
  }
  param_->block_sizes_[0] = block_shape[0];
  param_->block_sizes_[1] = block_count == DIMENSION_2D ? block_shape[1] : 1;
  for (size_t i = 0; i < kPaddingCount; ++i) {
    param_->paddings_[i] = block_count == DIMENSION_2D || i < DIMENSION_2D ? paddings[i] : 0;
  }
  return RET_OK;
}

int SpaceToBatchCPUKernel::Prepare() {
  CHECK_LESS_RETURN(in_tensors_.size(), 1);
  CHECK_NULL_RETURN(in_tensors_[kInputIndex]);
  CHECK_LESS_RETURN(out_tensors_.size(), 1);
  CHECK_NULL_RETURN(out_tensors_[kOutputIndex]);
  param_->data_type_len =
    in_tensors_[kInputIndex]->data_type() == kNumberTypeFloat16 ? FP16_DATA_TYPE_LEN : sizeof(float);
  if (!InferShapeDone()) {
    return RET_OK;
  }
  return ReSize();
}

int SpaceToBatchFp32Run(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  auto op = reinterpret_cast<SpaceToBatchCPUKernel *>(cdata);
  auto ret = op->DoRun(task_id);
  return ret;
}

int SpaceToBatchCPUKernel::ReSize() {
  if (in_tensors_.size() == DIMENSION_3D) {
    if (in_tensors_.at(SECOND_INPUT) != nullptr && in_tensors_.at(SECOND_INPUT)->IsConst() &&
        in_tensors_.at(THIRD_INPUT) != nullptr && in_tensors_.at(THIRD_INPUT)->IsConst()) {
      auto ret = ProcessInput();
      if (ret != RET_OK) {
        return ret;
      }
    }
  }
  auto input_tensor = in_tensors_.at(FIRST_INPUT);
  auto output_tensor = out_tensors_.at(FIRST_INPUT);
  for (size_t i = 0; i < DIMENSION_4D; i++) {
    param_->input_shape_[i] = input_tensor->shape().at(i);
    param_->output_shape_[i] = output_tensor->shape().at(i);
  }

  int ret = ComputeStrides(param_->input_shape_, param_->in_stride_, DIMENSION_4D);
  if (ret != NNACL_OK) {
    return RET_ERROR;
  }
  ret = ComputeStrides(param_->output_shape_, param_->out_stride_, DIMENSION_4D);
  if (ret != NNACL_OK) {
    return RET_ERROR;
  }
  param_->need_paddings_ = false;
  for (size_t i = 0; i < DIMENSION_4D; i++) {
    if (param_->paddings_[i] != 0) {
      param_->need_paddings_ = true;
      break;
    }
  }
  return RET_OK;
}

int SpaceToBatchCPUKernel::DoRun(int task_id) { return DoSpaceToBatch(input_ptr_, output_ptr_, param_, task_id); }

int SpaceToBatchCPUKernel::Run() {
  input_ptr_ = in_tensors_[FIRST_INPUT]->data();
  CHECK_NULL_RETURN(input_ptr_);
  output_ptr_ = out_tensors_[FIRST_INPUT]->data();
  CHECK_NULL_RETURN(output_ptr_);
  if (in_tensors_.size() == DIMENSION_3D) {
    if (in_tensors_.at(SECOND_INPUT) == nullptr || in_tensors_.at(THIRD_INPUT) == nullptr) {
      return RET_ERROR;
    }
    if (!in_tensors_.at(SECOND_INPUT)->IsConst() || !in_tensors_.at(THIRD_INPUT)->IsConst()) {
      auto ret = ProcessInput();
      if (ret != RET_OK) {
        return ret;
      }
    }
  }
  auto ret = ParallelLaunch(this->ms_context_, SpaceToBatchFp32Run, this, op_parameter_->thread_num_);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "ParallelLaunch failed, ret: " << ret;
  }
  return ret;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_SpaceToBatch, LiteKernelCreator<SpaceToBatchCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_SpaceToBatchND, LiteKernelCreator<SpaceToBatchCPUKernel>)
#ifdef ENABLE_FP16
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_SpaceToBatch, LiteKernelCreator<SpaceToBatchCPUKernel>)
REG_KERNEL(kCPU, kNumberTypeFloat16, PrimitiveType_SpaceToBatchND, LiteKernelCreator<SpaceToBatchCPUKernel>)
#endif
}  // namespace mindspore::kernel
