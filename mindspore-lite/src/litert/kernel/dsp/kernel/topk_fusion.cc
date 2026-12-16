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
#include "src/litert/kernel/dsp/kernel/topk_fusion.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <vector>
#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"
using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_TopKFusion;
namespace mindspore::kernel {
namespace {
constexpr size_t kDataIdx = 0;
constexpr size_t kKIdx = 1;
constexpr size_t kValuesIdx = 0;
constexpr size_t kIndicesIdx = 1;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_2;
constexpr int kMaxRank = 4;
constexpr int32_t kScalarElements = 1;
bool IsSupportedTopKDtype(TypeId dtype) {
  if (dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 || dtype == kNumberTypeFloat32) {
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

int ResolveAxis(int axis, int rank) { return axis >= 0 ? axis : rank + axis; }

bool AreDimsPositiveAndSafe(const std::vector<int> &shape) {
  int64_t elements = 1;
  return !shape.empty() && std::all_of(shape.begin(), shape.end(), [&elements](int dim) {
    if (dim <= 0 || elements > INT_MAX / dim) {
      return false;
    }
    elements *= dim;
    return true;
  });
}

}  // namespace

int TopKFusionDSPKernel::ValidateTensorsAndMetadata() const {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "topk_fusion param is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount || out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "topk_fusion expects two inputs and two outputs.";
    return RET_ERROR;
  }
  if (!param_->sorted_) {
    MS_LOG(ERROR) << "topk_fusion only supports sorted output on DSP.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *k_tensor = in_tensors_[kKIdx];
  const auto *values = out_tensors_[kValuesIdx];
  const auto *indices = out_tensors_[kIndicesIdx];
  if (input == nullptr || k_tensor == nullptr || values == nullptr || indices == nullptr) {
    MS_LOG(ERROR) << "topk_fusion input, k or output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedTopKDtype(input->data_type()) || values->data_type() != input->data_type() ||
      indices->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "topk_fusion unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  const auto input_shape = input->shape();
  const int rank = static_cast<int>(input_shape.size());
  if (rank <= 0 || rank > kMaxRank || !AreDimsPositiveAndSafe(input_shape)) {
    MS_LOG(ERROR) << "topk_fusion input rank or dimensions invalid: rank=" << rank;
    return RET_ERROR;
  }
  return RET_OK;
}

int TopKFusionDSPKernel::ResolveAxisAndK(int *axis, int *k) const {
  const auto *input = in_tensors_[kDataIdx];
  const auto *k_tensor = in_tensors_[kKIdx];
  const auto input_shape = input->shape();
  const int rank = static_cast<int>(input_shape.size());
  *axis = ResolveAxis(param_->axis_, rank);
  if (*axis < 0 || *axis >= rank) {
    MS_LOG(ERROR) << "topk_fusion axis invalid: " << param_->axis_;
    return RET_ERROR;
  }
  if (k_tensor->data_type() != kNumberTypeInt32 || k_tensor->ElementsNum() != kScalarElements ||
      k_tensor->data() == nullptr) {
    MS_LOG(ERROR) << "topk_fusion k must be a non-null int32 scalar.";
    return RET_ERROR;
  }
  *k = *reinterpret_cast<const int32_t *>(k_tensor->data());
  if (*k <= 0 || *k > input_shape[*axis]) {
    MS_LOG(ERROR) << "topk_fusion k is out of range: k=" << *k << " axis_dim=" << input_shape[*axis];
    return RET_ERROR;
  }
  return RET_OK;
}

int TopKFusionDSPKernel::ValidateContract(int *axis, int *k) const {
  if (ValidateTensorsAndMetadata() != RET_OK || ResolveAxisAndK(axis, k) != RET_OK) {
    return RET_ERROR;
  }
  const auto *values = out_tensors_[kValuesIdx];
  const auto *indices = out_tensors_[kIndicesIdx];
  auto expected_shape = in_tensors_[kDataIdx]->shape();
  expected_shape[*axis] = *k;
  const int64_t output_elements = values->ElementsNum();
  if (values->shape() != expected_shape || indices->shape() != expected_shape || output_elements <= 0 ||
      output_elements != indices->ElementsNum()) {
    MS_LOG(ERROR) << "topk_fusion output shape or element num invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int TopKFusionDSPKernel::CheckSpecs() {
  int axis = 0, k = 0;
  return ValidateContract(&axis, &k);
}

int TopKFusionDSPKernel::CheckRunPreconditions(int *axis, int *k) const {
  if (param_ == nullptr || in_tensors_.size() != kInputTensorCount || out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "TopKFusionDSPKernel parameter or tensor count is invalid.";
    return RET_ERROR;
  }
  const auto has_null = [](const std::vector<lite::Tensor *> &tensors) {
    return std::any_of(tensors.begin(), tensors.end(),
                       [](const lite::Tensor *tensor) { return tensor == nullptr || tensor->data() == nullptr; });
  };
  if (has_null(in_tensors_) || has_null(out_tensors_)) {
    MS_LOG(ERROR) << "TopKFusionDSPKernel input or output tensor/data is null.";
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "TopKFusionDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  return ResolveAxisAndK(axis, k);
}

int TopKFusionDSPKernel::Run() {
  int axis = 0, k = 0;
  if (CheckRunPreconditions(&axis, &k) != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *values = out_tensors_[kValuesIdx];
  const auto *indices = out_tensors_[kIndicesIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "TopKFusionDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t values_ptr = allocator->GetDeviceMemPtr(values->data());
  const uint64_t indices_ptr = allocator->GetDeviceMemPtr(indices->data());
  if (input_ptr == 0 || values_ptr == 0 || indices_ptr == 0) {
    MS_LOG(ERROR) << "TopKFusionDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  auto input_shape = input->shape();
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = topk_func(input_ptr, values_ptr, indices_ptr, input_shape.data(),
                            static_cast<int>(input_shape.size()), axis, k, param_->largest_, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_TopKFusion, DSPKernelCreator<TopKFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_TopKFusion, DSPKernelCreator<TopKFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_TopKFusion, DSPKernelCreator<TopKFusionDSPKernel>)
#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_TopKFusion, DSPKernelCreator<TopKFusionDSPKernel>)
#endif
#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_TopKFusion, DSPKernelCreator<TopKFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_TopKFusion, DSPKernelCreator<TopKFusionDSPKernel>)
#endif
}  // namespace mindspore::kernel
