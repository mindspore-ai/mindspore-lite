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

#include "src/litert/kernel/dsp/kernel/affine.h"
#include <algorithm>
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "src/common/utils.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Affine;

namespace mindspore::kernel {

constexpr int kInput0Idx = 0;
constexpr int kInput1Idx = 1;
constexpr int kBiasIdx = 2;
constexpr int kOutputIdx = 0;
constexpr int kShapeRank = 3;
constexpr int kDimBatch = 0;
constexpr int kDimRow = 1;
constexpr int kDimCol = 2;
constexpr int kFullRun = 1;
constexpr int kIncrementRun = 0;
// DSP activation ids differ from schema ActivationType; map explicitly.
constexpr int kDspActivationRelu = 1;
constexpr int kDspActivationRelu6 = 2;
constexpr int kDspActivationSigmoid = 3;
constexpr int kDspActivationTanh = 4;
constexpr int kDspActivationSwish = 5;
constexpr int kDspActivationHswish = 6;
constexpr int kDspActivationHsigmoid = 7;
constexpr int kDspActivationSoftplus = 8;

static int MapActivation(int schema_activation) {
  switch (static_cast<schema::ActivationType>(schema_activation)) {
    case schema::ActivationType_NO_ACTIVATION:
      return 0;
    case schema::ActivationType_RELU:
      return kDspActivationRelu;
    case schema::ActivationType_RELU6:
      return kDspActivationRelu6;
    case schema::ActivationType_SIGMOID:
      return kDspActivationSigmoid;
    case schema::ActivationType_TANH:
      return kDspActivationTanh;
    case schema::ActivationType_SWISH:
      return kDspActivationSwish;
    case schema::ActivationType_HSWISH:
      return kDspActivationHswish;
    case schema::ActivationType_HSIGMOID:
      return kDspActivationHsigmoid;
    case schema::ActivationType_SOFTPLUS:
      return kDspActivationSoftplus;
    default:
      return 0;
  }
}

static bool IsSupportedAffineDtype(TypeId dtype) {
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

static bool IsSupportedActivation(int activation) {
  switch (static_cast<schema::ActivationType>(activation)) {
    case schema::ActivationType_NO_ACTIVATION:
    case schema::ActivationType_RELU:
    case schema::ActivationType_RELU6:
    case schema::ActivationType_SIGMOID:
    case schema::ActivationType_TANH:
    case schema::ActivationType_SWISH:
    case schema::ActivationType_HSWISH:
    case schema::ActivationType_HSIGMOID:
    case schema::ActivationType_SOFTPLUS:
      return true;
    default:
      return false;
  }
}

static bool IsRank3WithBatch1(const std::vector<int> &shape) {
  return shape.size() == kShapeRank && shape[kDimBatch] == 1;
}

AffineDSPKernel::~AffineDSPKernel() { FreeBuffers(); }

void AffineDSPKernel::FreeBuffers() {
  if (allocator_ == nullptr) {
    return;
  }
  if (full_input_buffer_ != nullptr) {
    allocator_->Free(full_input_buffer_);
    full_input_buffer_ = nullptr;
  }
  if (increment_input_buffer_ != nullptr) {
    allocator_->Free(increment_input_buffer_);
    increment_input_buffer_ = nullptr;
  }
  if (increment_output_buffer_ != nullptr) {
    allocator_->Free(increment_output_buffer_);
    increment_output_buffer_ = nullptr;
  }
  if (previous_output_buffer_ != nullptr) {
    allocator_->Free(previous_output_buffer_);
    previous_output_buffer_ = nullptr;
  }
}

int AffineDSPKernel::CheckSpecs() {
  // AffineInferShape requires 3 or 4 inputs: (input, weight, bias[, tensor_array_read]).
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3 && in_tensors_.size() != INPUT_TENSOR_SIZE_4) {
    MS_LOG(ERROR) << "affine kernel input size invalid: in=" << in_tensors_.size();
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "affine kernel output size invalid: out=" << out_tensors_.size();
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "affine param is null.";
    return RET_ERROR;
  }
  const auto inputs = {in_tensors_[kInput0Idx], in_tensors_[kInput1Idx], in_tensors_[kBiasIdx]};
  if (std::any_of(inputs.begin(), inputs.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; })) {
    MS_LOG(ERROR) << "affine input tensor is null.";
    return RET_ERROR;
  }
  auto *input0 = in_tensors_[kInput0Idx];
  auto *output = out_tensors_[kOutputIdx];
  if (output == nullptr) {
    MS_LOG(ERROR) << "affine output tensor is null.";
    return RET_ERROR;
  }
  if (!IsSupportedAffineDtype(output->data_type()) || input0->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "affine unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  if (in_tensors_[kInput1Idx]->data_type() != output->data_type() ||
      in_tensors_[kBiasIdx]->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "affine weight/bias dtype mismatch with output.";
    return RET_ERROR;
  }
  if (!IsSupportedActivation(param_->activation_type_)) {
    MS_LOG(ERROR) << "affine unsupported activation: " << param_->activation_type_;
    return RET_ERROR;
  }
  return CheckShapes();
}

int AffineDSPKernel::CheckShapes() {
  const auto &shape0 = in_tensors_[kInput0Idx]->shape();
  const auto &shape1 = in_tensors_[kInput1Idx]->shape();
  const auto &shape_bias = in_tensors_[kBiasIdx]->shape();
  const auto &shape_out = out_tensors_[kOutputIdx]->shape();
  if (!IsRank3WithBatch1(shape0) || !IsRank3WithBatch1(shape1) || !IsRank3WithBatch1(shape_bias) ||
      !IsRank3WithBatch1(shape_out)) {
    MS_LOG(ERROR) << "affine input/output must have 3D shape with leading dim 1.";
    return RET_ERROR;
  }
  const int context_size = param_->context_size_;
  if (context_size <= 0 || param_->context_ == nullptr) {
    MS_LOG(ERROR) << "affine context invalid.";
    return RET_ERROR;
  }
  // The SDK computes rows from max(context)-min(context), so the context must be strictly consecutive.
  for (int i = 1; i < context_size; ++i) {
    if (param_->context_[i] != param_->context_[i - 1] + 1) {
      MS_LOG(ERROR) << "affine context must be strictly consecutive at index " << i;
      return RET_ERROR;
    }
  }
  const int span = param_->context_[context_size - 1] - param_->context_[0];
  const int64_t expected_weight_rows = static_cast<int64_t>(shape0[kDimCol]) * context_size;
  const int rows = shape0[kDimRow] - span;
  if (shape0[kDimRow] <= span || expected_weight_rows != shape1[kDimRow] || param_->output_dim_ != shape1[kDimRow] ||
      rows <= 0 || shape_out[kDimRow] != rows || shape_out[kDimCol] != shape1[kDimCol] || shape_bias[kDimRow] != rows ||
      shape_bias[kDimCol] != shape1[kDimCol]) {
    MS_LOG(ERROR) << "affine shape/context mismatch: a=" << shape0[kDimRow] << " b=" << shape0[kDimCol]
                  << " c=" << context_size << " weight_rows=" << shape1[kDimRow]
                  << " output_dim=" << param_->output_dim_ << " out_rows=" << shape_out[kDimRow]
                  << " out_cols=" << shape_out[kDimCol] << " bias_rows=" << shape_bias[kDimRow]
                  << " bias_cols=" << shape_bias[kDimCol];
    return RET_ERROR;
  }
  return RET_OK;
}

int AffineDSPKernel::InitBuffers(size_t elem_size, int rows, int dim, int o) {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "AffineDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const size_t full_input_elems = static_cast<size_t>(rows) * dim;
  const size_t increment_input_elems = static_cast<size_t>(dim);
  const size_t increment_output_elems = static_cast<size_t>(o);
  const size_t previous_output_elems = static_cast<size_t>(rows) * o;
  if (full_input_buffer_ != nullptr && full_input_elems_ == full_input_elems &&
      increment_input_elems_ == increment_input_elems && increment_output_elems_ == increment_output_elems &&
      previous_output_elems_ == previous_output_elems) {
    return RET_OK;  // Reuse buffers so previous_output survives across incremental runs.
  }
  FreeBuffers();
  is_full_run_ = true;  // Fresh buffers have no previous_output, so the next run must be full.
  full_input_elems_ = full_input_elems;
  increment_input_elems_ = increment_input_elems;
  increment_output_elems_ = increment_output_elems;
  previous_output_elems_ = previous_output_elems;
  full_input_buffer_ = allocator_->Malloc(full_input_elems_ * elem_size);
  increment_input_buffer_ = allocator_->Malloc(increment_input_elems_ * elem_size);
  increment_output_buffer_ = allocator_->Malloc(increment_output_elems_ * elem_size);
  previous_output_buffer_ = allocator_->Malloc(previous_output_elems_ * elem_size);
  if (full_input_buffer_ == nullptr || increment_input_buffer_ == nullptr || increment_output_buffer_ == nullptr ||
      previous_output_buffer_ == nullptr) {
    MS_LOG(ERROR) << "AffineDSPKernel allocate intermediate buffers failed.";
    FreeBuffers();
    return RET_ERROR;
  }
  return RET_OK;
}

int AffineDSPKernel::ResolveShape(int *a, int *b, int *o, int *rows, int *dim) {
  const auto &shape0 = in_tensors_[kInput0Idx]->shape();
  const auto &shape1 = in_tensors_[kInput1Idx]->shape();
  const int context_size = param_->context_size_;
  *a = shape0[kDimRow];
  *b = shape0[kDimCol];
  *o = static_cast<int>(shape1[kDimCol]);
  const int span = param_->context_[context_size - 1] - param_->context_[0];
  *rows = *a - span;
  *dim = *b * context_size;
  if (*a <= 0 || *b <= 0 || *o <= 0 || *rows <= 0 || *dim <= 0) {
    MS_LOG(ERROR) << "AffineDSPKernel invalid shape params.";
    return RET_ERROR;
  }
  return RET_OK;
}

int AffineDSPKernel::Prepare() { return RET_OK; }

int AffineDSPKernel::Run() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto *input0 = in_tensors_[kInput0Idx];
  auto *input1 = in_tensors_[kInput1Idx];
  auto *output = out_tensors_[kOutputIdx];
  int a = 0;
  int b = 0;
  int o = 0;
  int rows = 0;
  int dim = 0;
  if (ResolveShape(&a, &b, &o, &rows, &dim) != RET_OK) {
    return RET_ERROR;
  }
  if (InitBuffers(lite::DataTypeSize(output->data_type()), rows, dim, o) != RET_OK) {
    return RET_ERROR;
  }

  uint64_t in0 = allocator_->GetDeviceMemPtr(input0->data());
  uint64_t in1 = allocator_->GetDeviceMemPtr(input1->data());
  uint64_t in2 = allocator_->GetDeviceMemPtr(in_tensors_[kBiasIdx]->data());
  uint64_t out = allocator_->GetDeviceMemPtr(output->data());
  uint64_t full_in = allocator_->GetDeviceMemPtr(full_input_buffer_);
  uint64_t inc_in = allocator_->GetDeviceMemPtr(increment_input_buffer_);
  uint64_t inc_out = allocator_->GetDeviceMemPtr(increment_output_buffer_);
  uint64_t prev_out = allocator_->GetDeviceMemPtr(previous_output_buffer_);
  if (in0 == 0 || in1 == 0 || out == 0 || full_in == 0 || inc_in == 0 || inc_out == 0 || prev_out == 0) {
    MS_LOG(ERROR) << "AffineDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  if (in2 == 0) {
    MS_LOG(ERROR) << "AffineDSPKernel bias device ptr is null.";
    return RET_ERROR;
  }

  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int activation = MapActivation(param_->activation_type_);
  const int full_run_flag = is_full_run_ ? kFullRun : kIncrementRun;
  int ret = affine_func(in0, in1, in2, out, full_in, inc_in, inc_out, prev_out, param_->context_, param_->context_size_,
                        a, b, o, activation, full_run_flag, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  is_full_run_ = false;
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Affine, DSPKernelCreator<AffineDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Affine, DSPKernelCreator<AffineDSPKernel>)
#endif
}  // namespace mindspore::kernel
