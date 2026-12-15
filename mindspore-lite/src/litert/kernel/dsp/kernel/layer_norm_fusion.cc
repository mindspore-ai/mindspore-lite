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

#include "src/litert/kernel/dsp/kernel/layer_norm_fusion.h"
#include <climits>
#include <cstdint>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_LayerNormFusion;

namespace mindspore::kernel {

namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kGammaIdx = 1;
constexpr size_t kBetaIdx = 2;
constexpr size_t kOutputIdx = 0;
constexpr int kMinRank = 1;
constexpr int kMaxRank = 8;
constexpr int kInvalidDim = -1;

bool IsSupportedDtype(TypeId dtype) {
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

int AxisToPositive(int axis, int rank) { return axis < 0 ? axis + rank : axis; }

// Product of shape[begin, end); kInvalidDim on overflow or a non-positive span.
int SpanElements(const std::vector<int> &shape, int begin, int end) {
  int64_t product = 1;
  for (int i = begin; i < end; ++i) {
    if (shape[i] <= 0) {
      return kInvalidDim;
    }
    if (product > INT_MAX / shape[i]) {
      return kInvalidDim;
    }
    product *= shape[i];
  }
  return static_cast<int>(product);
}
}  // namespace

int LayerNormFusionDSPKernel::CheckSpecs() { return CheckContract(false); }

int LayerNormFusionDSPKernel::CheckRunPreconditions(NormDims *dims) const {
  if (CheckContract(true) != RET_OK) {
    return RET_ERROR;
  }
  return ResolveDims(dims);
}

int LayerNormFusionDSPKernel::CheckContract(bool require_data) const {
  const int operands = CheckOperands(require_data);
  if (operands != RET_OK) {
    return operands;
  }
  const int dtypes = CheckDtypes();
  if (dtypes != RET_OK) {
    return dtypes;
  }
  return CheckShapes();
}

int LayerNormFusionDSPKernel::CheckOperands(bool require_data) const {
  // The device always applies gamma/beta, so only the 3-input affine form is accepted; a 1-input
  // graph (elementwise_affine = false) is left to the CPU kernel.
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "layer_norm_fusion expects 3 inputs and 1 output.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "layer_norm_fusion param is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *gamma = in_tensors_[kGammaIdx];
  auto *beta = in_tensors_[kBetaIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (input == nullptr || gamma == nullptr || beta == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "layer_norm_fusion tensor is null.";
    return RET_ERROR;
  }
  if (!require_data) {
    return RET_OK;
  }
  if (input->data() == nullptr || gamma->data() == nullptr || beta->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "layer_norm_fusion tensor data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int LayerNormFusionDSPKernel::CheckDtypes() const {
  auto *input = in_tensors_[kInputIdx];
  auto *gamma = in_tensors_[kGammaIdx];
  auto *beta = in_tensors_[kBetaIdx];
  auto *output = out_tensors_[kOutputIdx];
  const TypeId dtype = input->data_type();
  if (!IsSupportedDtype(dtype) || gamma->data_type() != dtype || beta->data_type() != dtype ||
      output->data_type() != dtype) {
    MS_LOG(ERROR) << "layer_norm_fusion unsupported or mismatched dtype: " << static_cast<int>(dtype);
    return RET_ERROR;
  }
  return RET_OK;
}

int LayerNormFusionDSPKernel::CheckShapes() const {
  NormDims dims;
  if (ResolveDims(&dims) != RET_OK) {
    return RET_ERROR;
  }
  auto *gamma = in_tensors_[kGammaIdx];
  auto *beta = in_tensors_[kBetaIdx];
  auto *output = out_tensors_[kOutputIdx];
  const int64_t input_elems = static_cast<int64_t>(dims.norm_outer) * dims.norm_inner;
  const int64_t output_elems = output->ElementsNum();
  if (output_elems != input_elems) {
    MS_LOG(ERROR) << "layer_norm_fusion input/output element count invalid: in=" << input_elems
                  << " out=" << output_elems;
    return RET_ERROR;
  }
  if (gamma->ElementsNum() != dims.param_inner || beta->ElementsNum() != dims.param_inner) {
    MS_LOG(ERROR) << "layer_norm_fusion gamma/beta element count must equal " << dims.param_inner
                  << ", got gamma=" << gamma->ElementsNum() << " beta=" << beta->ElementsNum();
    return RET_ERROR;
  }
  return RET_OK;
}

int LayerNormFusionDSPKernel::ResolveDims(NormDims *dims) const {
  auto *input = in_tensors_[kInputIdx];
  const std::vector<int> shape = input->shape();
  const int rank = static_cast<int>(shape.size());
  if (rank < kMinRank || rank > kMaxRank) {
    MS_LOG(ERROR) << "layer_norm_fusion input rank invalid: " << rank;
    return RET_ERROR;
  }
  const int norm_axis = AxisToPositive(param_->begin_norm_axis_, rank);
  const int params_axis = AxisToPositive(param_->begin_params_axis_, rank);
  if (norm_axis < 0 || norm_axis >= rank || params_axis < 0 || params_axis >= rank) {
    MS_LOG(ERROR) << "layer_norm_fusion axis invalid: norm=" << param_->begin_norm_axis_
                  << " params=" << param_->begin_params_axis_;
    return RET_ERROR;
  }
  // The shared-memory device kernel indexes gamma/beta with norm_inner (it never reads
  // param_inner_size), so it is only correct when the two axes split the tensor the same way.
  if (norm_axis != params_axis) {
    MS_LOG(ERROR) << "layer_norm_fusion only supports begin_params_axis == begin_norm_axis, got norm=" << norm_axis
                  << " params=" << params_axis;
    return RET_ERROR;
  }
  dims->norm_outer = SpanElements(shape, 0, norm_axis);
  dims->norm_inner = SpanElements(shape, norm_axis, rank);
  dims->param_outer = SpanElements(shape, 0, params_axis);
  dims->param_inner = SpanElements(shape, params_axis, rank);
  if (dims->norm_outer < 0 || dims->norm_inner < 0 || dims->param_outer < 0 || dims->param_inner < 0) {
    MS_LOG(ERROR) << "layer_norm_fusion invalid dims.";
    return RET_ERROR;
  }
  if (static_cast<int64_t>(dims->norm_outer) * dims->norm_inner > INT_MAX) {
    MS_LOG(ERROR) << "layer_norm_fusion total element count exceeds int32.";
    return RET_ERROR;
  }
  return RET_OK;
}

int LayerNormFusionDSPKernel::Prepare() { return RET_OK; }

int LayerNormFusionDSPKernel::Run() {
  NormDims dims;
  if (CheckRunPreconditions(&dims) != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "LayerNormFusionDSPKernel allocator is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *gamma = in_tensors_[kGammaIdx];
  auto *beta = in_tensors_[kBetaIdx];
  auto *output = out_tensors_[kOutputIdx];
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t gamma_ptr = allocator->GetDeviceMemPtr(gamma->data());
  const uint64_t beta_ptr = allocator->GetDeviceMemPtr(beta->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || gamma_ptr == 0 || beta_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "LayerNormFusionDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  // ResolveDims already bounds norm_outer * norm_inner to INT_MAX.
  const unsigned int length = static_cast<unsigned int>(dims.norm_outer) * static_cast<unsigned int>(dims.norm_inner);
  int ret =
    layer_norm_fusion_func(input_ptr, output_ptr, gamma_ptr, beta_ptr, dims.param_inner, dims.param_outer,
                           dims.norm_inner, dims.norm_outer, param_->epsilon_, length, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_LayerNormFusion, DSPKernelCreator<LayerNormFusionDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_LayerNormFusion, DSPKernelCreator<LayerNormFusionDSPKernel>)
#endif

// FT78 lists int8 in operator_config.yaml, but that form needs quant params the host does not apply
// and the FT78 DSP library ships no layer_norm kernel; int8 stays on the CPU kernel.
}  // namespace mindspore::kernel
