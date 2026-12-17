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

#include "src/litert/kernel/dsp/kernel/pad_fusion.h"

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
using mindspore::schema::PrimitiveType_PadFusion;

namespace mindspore::kernel {
namespace {
constexpr size_t kDataIdx = 0;
constexpr size_t kPaddingsIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr int kSdkDims = DIMENSION_4D;
constexpr int kPaddingEntriesPerAxis = Num2;
constexpr int kSdkPaddings = DIMENSION_4D * Num2;
constexpr int kMaxRank = DIMENSION_4D;
constexpr int kAlignDim = 1;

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

bool IsIntDtype(TypeId dtype) { return dtype == kNumberTypeInt || dtype == kNumberTypeInt32; }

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

bool IsValidMode(int mode) {
  return mode == PaddingMode_Constant || mode == PaddingMode_Reflect || mode == PaddingMode_Symmetric;
}

bool PlaneSafe(int h, int w, int *plane) {
  if (h <= 0 || w <= 0) {
    return false;
  }
  const int64_t p = static_cast<int64_t>(h) * w;
  if (p > INT_MAX) {
    return false;
  }
  *plane = static_cast<int>(p);
  return true;
}

int64_t ElementCount(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), int64_t{1}, std::multiplies<int64_t>());
}
}  // namespace

PadFusionDSPKernel::PadFusionDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                                       const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
    : DSPKernel(parameter, inputs, outputs, ctx), param_(reinterpret_cast<PadParameter *>(parameter)) {}

PadFusionDSPKernel::~PadFusionDSPKernel() { FreeTempBuffers(); }

int PadFusionDSPKernel::ValidateContract(int *rank) const {
  if (param_ == nullptr || in_tensors_.size() != kInputTensorCount || out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "PadFusion parameter or tensor count is invalid.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *paddings = in_tensors_[kPaddingsIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (ValidateTensorMetadata(input, paddings, output) != RET_OK) {
    return RET_ERROR;
  }
  return ValidateShapeContract(input, paddings, output, rank);
}

int PadFusionDSPKernel::ValidateTensorMetadata(const lite::Tensor *input, const lite::Tensor *paddings,
                                               const lite::Tensor *output) const {
  if (input == nullptr || paddings == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "PadFusion input, paddings or output tensor is null.";
    return RET_ERROR;
  }
  if (!IsValidMode(param_->pad_mode_)) {
    MS_LOG(ERROR) << "PadFusion padding mode is invalid.";
    return RET_ERROR;
  }
  const auto dtype = input->data_type();
  if (!IsSupportedDtype(dtype) || output->data_type() != dtype) {
    MS_LOG(ERROR) << "PadFusion unsupported or mismatched dtype.";
    return RET_ERROR;
  }
  if (input->format() != output->format()) {
    MS_LOG(ERROR) << "PadFusion input and output formats differ.";
    return RET_ERROR;
  }
  return RET_OK;
}

int PadFusionDSPKernel::ValidateShapeContract(const lite::Tensor *input, const lite::Tensor *paddings,
                                              const lite::Tensor *output, int *rank) const {
  const auto input_shape = input->shape();
  *rank = static_cast<int>(input_shape.size());
  if (!IsShapeSafe(input_shape) || *rank > kMaxRank) {
    MS_LOG(ERROR) << "PadFusion input shape is invalid.";
    return RET_ERROR;
  }
  if (*rank == kMaxRank && input->format() != mindspore::Format::NCHW && input->format() != mindspore::Format::NHWC) {
    MS_LOG(ERROR) << "PadFusion 4D only supports NCHW or NHWC formats.";
    return RET_ERROR;
  }
  if (!IsIntDtype(paddings->data_type()) ||
      paddings->ElementsNum() != static_cast<int64_t>(*rank) * static_cast<int64_t>(kPaddingEntriesPerAxis)) {
    MS_LOG(ERROR) << "PadFusion paddings must be an int tensor with two entries per axis.";
    return RET_ERROR;
  }
  const auto output_shape = output->shape();
  if (output_shape.size() != input_shape.size() || !IsShapeSafe(output_shape)) {
    MS_LOG(ERROR) << "PadFusion output shape is invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int PadFusionDSPKernel::ReadPaddings(int rank, std::vector<int> *paddings) const {
  const auto *padding_tensor = in_tensors_[kPaddingsIdx];
  if (padding_tensor->data() == nullptr) {
    MS_LOG(ERROR) << "PadFusion paddings data must be allocated.";
    return RET_ERROR;
  }
  const int padding_count = static_cast<int>(padding_tensor->ElementsNum());
  if (padding_count != rank * kPaddingEntriesPerAxis) {
    MS_LOG(ERROR) << "PadFusion padding count does not match rank.";
    return RET_ERROR;
  }
  const auto *padding_data = reinterpret_cast<const int32_t *>(padding_tensor->data());
  paddings->assign(padding_data, padding_data + padding_count);
  return RET_OK;
}

int PadFusionDSPKernel::BuildOutputShape(const std::vector<int> &input_shape, const std::vector<int> &paddings,
                                         std::vector<int> *output_shape) const {
  if (input_shape.size() * kPaddingEntriesPerAxis != paddings.size()) {
    MS_LOG(ERROR) << "PadFusion padding count does not match input rank.";
    return RET_ERROR;
  }
  *output_shape = input_shape;
  for (size_t i = 0; i < input_shape.size(); ++i) {
    const int before = paddings[kPaddingEntriesPerAxis * i];
    const int after = paddings[kPaddingEntriesPerAxis * i + 1];
    const int dim = input_shape[i];
    if (before < 0 || after < 0) {
      MS_LOG(ERROR) << "PadFusion paddings must be non-negative.";
      return RET_ERROR;
    }
    if ((param_->pad_mode_ == PaddingMode_Reflect && (before >= dim || after >= dim)) ||
        (param_->pad_mode_ == PaddingMode_Symmetric && (before > dim || after > dim))) {
      MS_LOG(ERROR) << "PadFusion mirror padding exceeds the supported range.";
      return RET_ERROR;
    }
    const int64_t expanded = static_cast<int64_t>(dim) + before + after;
    if (expanded <= 0 || expanded > INT_MAX) {
      MS_LOG(ERROR) << "PadFusion output dimension exceeds int range.";
      return RET_ERROR;
    }
    (*output_shape)[i] = static_cast<int>(expanded);
  }
  if (!IsShapeSafe(*output_shape)) {
    MS_LOG(ERROR) << "PadFusion output shape is invalid.";
    return RET_ERROR;
  }
  return RET_OK;
}

int PadFusionDSPKernel::BuildPlan(Plan *plan, bool require_data) const {
  int rank = 0;
  if (ValidateContract(&rank) != RET_OK) {
    return RET_ERROR;
  }
  plan->input_shape = in_tensors_[kDataIdx]->shape();
  const auto *padding_tensor = in_tensors_[kPaddingsIdx];
  if (padding_tensor->data() == nullptr) {
    if (require_data) {
      MS_LOG(ERROR) << "PadFusion paddings data must be allocated.";
      return RET_ERROR;
    }
    if (param_->pad_mode_ != PaddingMode_Constant) {
      MS_LOG(ERROR) << "PadFusion runtime mirror paddings are not supported.";
      return RET_ERROR;
    }
    return RET_OK;
  }
  if (ReadPaddings(rank, &plan->paddings) != RET_OK ||
      BuildOutputShape(plan->input_shape, plan->paddings, &plan->output_shape) != RET_OK) {
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->shape() != plan->output_shape) {
    MS_LOG(ERROR) << "PadFusion output shape does not match the expanded input shape.";
    return RET_ERROR;
  }
  return RET_OK;
}

int PadFusionDSPKernel::CheckSpecs() {
  Plan plan;
  return BuildPlan(&plan, false);
}

int PadFusionDSPKernel::CheckRunPreconditions(Plan *plan) const {
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "PadFusionDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  return BuildPlan(plan, true);
}

int PadFusionDSPKernel::ResolveDeviceBuffers(uint64_t *input_ptr, uint64_t *output_ptr, int *dtype) const {
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "PadFusionDSPKernel allocator is null.";
    return RET_ERROR;
  }
  for (const auto *tensor : in_tensors_) {
    if (tensor == nullptr || tensor->data() == nullptr) {
      MS_LOG(ERROR) << "PadFusion input tensor/data is null.";
      return RET_ERROR;
    }
  }
  for (const auto *tensor : out_tensors_) {
    if (tensor == nullptr || tensor->data() == nullptr) {
      MS_LOG(ERROR) << "PadFusion output tensor/data is null.";
      return RET_ERROR;
    }
  }
  const auto *input = in_tensors_[kDataIdx];
  const auto *output = out_tensors_[kOutputIdx];
  *input_ptr = allocator->GetDeviceMemPtr(input->data());
  *output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (*input_ptr == 0 || *output_ptr == 0) {
    MS_LOG(ERROR) << "PadFusionDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  *dtype = static_cast<int>(input->data_type());
  return RET_OK;
}

int PadFusionDSPKernel::ExecuteDirect(const Plan &plan, uint64_t input_ptr, uint64_t output_ptr, int dtype) {
  int sdk_input_shape[kSdkDims] = {kAlignDim, kAlignDim, kAlignDim, kAlignDim};
  int sdk_output_shape[kSdkDims] = {kAlignDim, kAlignDim, kAlignDim, kAlignDim};
  int sdk_paddings[kSdkPaddings] = {0};
  const int rank = static_cast<int>(plan.input_shape.size());
  const int offset = kSdkDims - rank;
  for (int i = 0; i < rank; ++i) {
    sdk_input_shape[offset + i] = plan.input_shape[i];
    sdk_output_shape[offset + i] = plan.output_shape[i];
    sdk_paddings[(offset + i) * kPaddingEntriesPerAxis] = plan.paddings[kPaddingEntriesPerAxis * i];
    sdk_paddings[(offset + i) * kPaddingEntriesPerAxis + 1] = plan.paddings[kPaddingEntriesPerAxis * i + 1];
  }
  const int ret = pad_fusion_func(input_ptr, output_ptr, sdk_input_shape, sdk_output_shape, sdk_paddings,
                                  param_->pad_mode_, param_->constant_value_, static_cast<unsigned int>(core_mask_),
                                  dtype, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

int PadFusionDSPKernel::PrepareNchwPlan(const Plan &plan, NchwPlan *nchw_plan) const {
  if (plan.input_shape.size() != static_cast<size_t>(kSdkDims) ||
      plan.output_shape.size() != static_cast<size_t>(kSdkDims)) {
    MS_LOG(ERROR) << "PadFusion NHWC transpose expects rank " << kSdkDims << ".";
    return RET_ERROR;
  }
  const auto &input_shape = plan.input_shape;
  const auto &output_shape = plan.output_shape;
  // NHWC input -> NCHW (N, C, H, W). batch/channel/plane drive the format_transpose.
  nchw_plan->input_shape = {input_shape[kNHWC_N], input_shape[kNHWC_C], input_shape[kNHWC_H], input_shape[kNHWC_W]};
  nchw_plan->input_batch = input_shape[kNHWC_N];
  nchw_plan->input_channel = input_shape[kNHWC_C];
  nchw_plan->output_shape = {output_shape[kNHWC_N], output_shape[kNHWC_C], output_shape[kNHWC_H],
                             output_shape[kNHWC_W]};
  nchw_plan->output_batch = output_shape[kNHWC_N];
  nchw_plan->output_channel = output_shape[kNHWC_C];
  if (!PlaneSafe(input_shape[kNHWC_H], input_shape[kNHWC_W], &nchw_plan->input_plane) ||
      !PlaneSafe(output_shape[kNHWC_H], output_shape[kNHWC_W], &nchw_plan->output_plane)) {
    MS_LOG(ERROR) << "PadFusion transpose plane is invalid.";
    return RET_ERROR;
  }
  const int pairs[kSdkDims] = {kNHWC_N, kNHWC_C, kNHWC_H, kNHWC_W};
  for (int i = 0; i < kSdkDims; ++i) {
    nchw_plan->paddings[kPaddingEntriesPerAxis * i] = plan.paddings[kPaddingEntriesPerAxis * pairs[i]];
    nchw_plan->paddings[kPaddingEntriesPerAxis * i + 1] = plan.paddings[kPaddingEntriesPerAxis * pairs[i] + 1];
  }
  return RET_OK;
}

int PadFusionDSPKernel::EnsureTempBuffer(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator,
                                         size_t required_bytes, void **host, size_t *capacity) {
  if (*host != nullptr && *capacity >= required_bytes) {
    return RET_OK;
  }
  if (*host != nullptr) {
    allocator->Free(*host);
    *host = nullptr;
    *capacity = 0;
  }
  *host = allocator->Malloc(required_bytes);
  if (*host == nullptr) {
    MS_LOG(ERROR) << "PadFusion temporary buffer allocation failed.";
    return RET_ERROR;
  }
  *capacity = required_bytes;
  return RET_OK;
}

int PadFusionDSPKernel::AllocateTempBuffers(const NchwPlan &nchw_plan, int dtype, TempBuffers *buffers) {
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "PadFusionDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const auto elem_size = lite::DataTypeSize(static_cast<TypeId>(dtype));
  const uint64_t input_bytes = static_cast<uint64_t>(ElementCount(nchw_plan.input_shape)) * elem_size;
  const uint64_t output_bytes = static_cast<uint64_t>(ElementCount(nchw_plan.output_shape)) * elem_size;
  if (elem_size == 0 || input_bytes > std::numeric_limits<size_t>::max() ||
      output_bytes > std::numeric_limits<size_t>::max()) {
    MS_LOG(ERROR) << "PadFusion temporary buffer size is invalid.";
    return RET_ERROR;
  }
  const size_t input_size = static_cast<size_t>(input_bytes);
  const size_t output_size = static_cast<size_t>(output_bytes);
  if (EnsureTempBuffer(allocator, input_size, &temp_input_host_, &temp_input_bytes_) != RET_OK ||
      EnsureTempBuffer(allocator, output_size, &temp_output_host_, &temp_output_bytes_) != RET_OK) {
    FreeTempBuffers();
    return RET_ERROR;
  }
  buffers->input_host = temp_input_host_;
  buffers->output_host = temp_output_host_;
  buffers->input_ptr = allocator->GetDeviceMemPtr(buffers->input_host);
  buffers->output_ptr = allocator->GetDeviceMemPtr(buffers->output_host);
  if (buffers->input_ptr == 0 || buffers->output_ptr == 0) {
    FreeTempBuffers();
    MS_LOG(ERROR) << "PadFusion temporary device ptr is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

void PadFusionDSPKernel::FreeTempBuffers() {
  if (dsp_runtime_ == nullptr) {
    return;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    return;
  }
  if (temp_input_host_ != nullptr) {
    allocator->Free(temp_input_host_);
    temp_input_host_ = nullptr;
    temp_input_bytes_ = 0;
  }
  if (temp_output_host_ != nullptr) {
    allocator->Free(temp_output_host_);
    temp_output_host_ = nullptr;
    temp_output_bytes_ = 0;
  }
}

int PadFusionDSPKernel::RunNchwPipeline(NchwPlan *nchw_plan, const TempBuffers &buffers, uint64_t input_ptr,
                                        uint64_t output_ptr, int dtype) {
  const int mtype = static_cast<int>(GetMemType());
  const unsigned int mask = static_cast<unsigned int>(core_mask_);
  const int nhwc_format = static_cast<int>(Format_NHWC);
  const int nchw_format = static_cast<int>(Format_NCHW);
  int ret = format_transpose_func(input_ptr, buffers.input_ptr, nhwc_format, nchw_format, nchw_plan->input_batch,
                                  nchw_plan->input_channel, nchw_plan->input_plane, mask, dtype, mtype);
  if (ret == kSuccess) {
    ret = pad_fusion_func(buffers.input_ptr, buffers.output_ptr, nchw_plan->input_shape.data(),
                          nchw_plan->output_shape.data(), nchw_plan->paddings, param_->pad_mode_,
                          param_->constant_value_, mask, dtype, mtype);
  }
  if (ret == kSuccess) {
    ret = format_transpose_func(buffers.output_ptr, output_ptr, nchw_format, nhwc_format, nchw_plan->output_batch,
                                nchw_plan->output_channel, nchw_plan->output_plane, mask, dtype, mtype);
  }
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " NHWC padding failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

int PadFusionDSPKernel::ExecuteNhwc4d(const Plan &plan, uint64_t input_ptr, uint64_t output_ptr, int dtype) {
  NchwPlan nchw_plan;
  if (PrepareNchwPlan(plan, &nchw_plan) != RET_OK) {
    return RET_ERROR;
  }
  TempBuffers buffers;
  if (AllocateTempBuffers(nchw_plan, dtype, &buffers) != RET_OK) {
    return RET_ERROR;
  }
  return RunNchwPipeline(&nchw_plan, buffers, input_ptr, output_ptr, dtype);
}

int PadFusionDSPKernel::Run() {
  Plan plan;
  if (CheckRunPreconditions(&plan) != RET_OK) {
    return RET_ERROR;
  }
  uint64_t input_ptr = 0;
  uint64_t output_ptr = 0;
  int dtype = 0;
  if (ResolveDeviceBuffers(&input_ptr, &output_ptr, &dtype) != RET_OK) {
    return RET_ERROR;
  }
  const bool needs_transpose = plan.input_shape.size() == static_cast<size_t>(kSdkDims) &&
                               in_tensors_[kDataIdx]->format() == mindspore::Format::NHWC;
  return needs_transpose ? ExecuteNhwc4d(plan, input_ptr, output_ptr, dtype)
                         : ExecuteDirect(plan, input_ptr, output_ptr, dtype);
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_PadFusion, DSPKernelCreator<PadFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_PadFusion, DSPKernelCreator<PadFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_PadFusion, DSPKernelCreator<PadFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_PadFusion, DSPKernelCreator<PadFusionDSPKernel>)
#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_PadFusion, DSPKernelCreator<PadFusionDSPKernel>)
#endif
#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_PadFusion, DSPKernelCreator<PadFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_PadFusion, DSPKernelCreator<PadFusionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_PadFusion, DSPKernelCreator<PadFusionDSPKernel>)
#endif
}  // namespace mindspore::kernel
