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

#include "src/litert/kernel/dsp/kernel/glu.h"
#include "src/litert/kernel_registry.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_GLU;

namespace mindspore::kernel {

constexpr int kInIdx = 0;
constexpr int kOutIdx = 0;
constexpr int kMaxShapeSize = 8;

static bool IsSupportedGluDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
  return false;
}

// GluInferShape normalizes a negative axis by adding the tensor rank.
static int ResolveSplitDim(int axis, int rank) { return axis >= 0 ? axis : rank + axis; }

int GluDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "glu kernel expects one input and one output.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "glu param is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "glu input/output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedGluDtype(output->data_type()) || input->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "glu unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  const auto &in_shape = input->shape();
  const int rank = static_cast<int>(in_shape.size());
  if (rank <= 0 || rank > kMaxShapeSize) {
    MS_LOG(ERROR) << "glu input rank invalid: " << rank;
    return RET_ERROR;
  }
  const int split_dim = ResolveSplitDim(param_->axis_, rank);
  if (split_dim < 0 || split_dim >= rank || in_shape[split_dim] <= 0 || (in_shape[split_dim] & 1) != 0) {
    MS_LOG(ERROR) << "glu split_dim must be a valid axis with even size.";
    return RET_ERROR;
  }
  const auto in_elems = input->ElementsNum();
  const auto out_elems = output->ElementsNum();
  if (in_elems <= 0 || out_elems != in_elems / 2) {
    MS_LOG(ERROR) << "glu element num invalid: in=" << in_elems << " out=" << out_elems;
    return RET_ERROR;
  }
  return RET_OK;
}

int GluDSPKernel::CheckRunPreconditions(int *split_dim) {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "GluDSPKernel param is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1 ||
      in_tensors_[kInIdx] == nullptr || out_tensors_[kOutIdx] == nullptr) {
    MS_LOG(ERROR) << "GluDSPKernel input/output tensor invalid.";
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInIdx]->shape();
  const int rank = static_cast<int>(in_shape.size());
  *split_dim = ResolveSplitDim(param_->axis_, rank);
  if (rank <= 0 || rank > kMaxShapeSize || *split_dim < 0 || *split_dim >= rank || in_shape[*split_dim] <= 0 ||
      (in_shape[*split_dim] & 1) != 0) {
    MS_LOG(ERROR) << "GluDSPKernel invalid shape or split_dim.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GluDSPKernel::Prepare() { return RET_OK; }

int GluDSPKernel::Run() {
  int split_dim = 0;
  if (CheckRunPreconditions(&split_dim) != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "GluDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "GluDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "GluDSPKernel device ptr is null.";
    return RET_ERROR;
  }

  const auto &in_shape = input->shape();
  const int ndim = static_cast<int>(in_shape.size());

  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = glu_func(in_ptr, out_ptr, in_shape.data(), ndim, split_dim, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_GLU, DSPKernelCreator<GluDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_GLU, DSPKernelCreator<GluDSPKernel>)
#endif
}  // namespace mindspore::kernel
