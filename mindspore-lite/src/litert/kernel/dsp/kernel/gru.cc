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

#include "src/litert/kernel/dsp/kernel/gru.h"
#include <algorithm>
#include <cstring>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_GRU;

namespace mindspore::kernel {

namespace {
constexpr size_t kInput = 0;
constexpr size_t kWeightGate = 1;
constexpr size_t kWeightRecurrence = 2;
constexpr size_t kBias = 3;
constexpr size_t kSeqLen = 4;
constexpr size_t kOutput = 0;
constexpr size_t kOutputHidden = 1;
constexpr size_t kInputCount5 = 5;
constexpr size_t kInputCount6 = 6;
constexpr size_t kOutputCount = 2;
constexpr size_t kRank3 = 3;
constexpr size_t kRank4 = 4;
constexpr int kGateNum = 3;
constexpr int kBiasGateNum = 6;
constexpr int kNumDirectionsUni = 1;
constexpr int kNumDirectionsBi = 2;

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
}  // namespace

int GruDSPKernel::CheckTensors() {
  if ((in_tensors_.size() != kInputCount5 && in_tensors_.size() != kInputCount6) ||
      out_tensors_.size() != kOutputCount) {
    MS_LOG(ERROR) << "GRU expects 5 or 6 inputs and 2 outputs.";
    return RET_ERROR;
  }
  if (std::any_of(in_tensors_.begin(), in_tensors_.end(), [](const lite::Tensor *t) { return t == nullptr; }) ||
      std::any_of(out_tensors_.begin(), out_tensors_.end(), [](const lite::Tensor *t) { return t == nullptr; })) {
    MS_LOG(ERROR) << "GRU input/output tensor is null.";
    return RET_ERROR;
  }
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "GRU param is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GruDSPKernel::CheckDtypes() {
  const auto dtype = in_tensors_[kInput]->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "GRU unsupported input dtype: " << static_cast<int>(dtype);
    return RET_ERROR;
  }
  for (size_t i = kWeightGate; i <= kBias; ++i) {
    if (in_tensors_[i]->data_type() != dtype) {
      MS_LOG(ERROR) << "GRU weight/state dtype must match input.";
      return RET_ERROR;
    }
  }
  if (in_tensors_[HiddenStateIdx()]->data_type() != dtype) {
    MS_LOG(ERROR) << "GRU hidden state dtype must match input.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutput]->data_type() != dtype || out_tensors_[kOutputHidden]->data_type() != dtype) {
    MS_LOG(ERROR) << "GRU output dtype must match input.";
    return RET_ERROR;
  }
  if (in_tensors_.size() == kInputCount6 &&
      (in_tensors_[kSeqLen]->data_type() != kNumberTypeInt32 || in_tensors_[kSeqLen]->ElementsNum() <= 0)) {
    MS_LOG(ERROR) << "GRU seq_len input must be a non-empty int32 tensor.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GruDSPKernel::CheckWeightShapes() {
  const auto &in_shape = in_tensors_[kInput]->shape();
  const auto &wg_shape = in_tensors_[kWeightGate]->shape();
  const auto &wr_shape = in_tensors_[kWeightRecurrence]->shape();
  const auto &bias_shape = in_tensors_[kBias]->shape();
  if (in_shape.size() != kRank3 || wg_shape.size() != kRank3 || wr_shape.size() != kRank3 ||
      bias_shape.size() != kOutputCount) {
    MS_LOG(ERROR) << "GRU input/weight/bias rank invalid.";
    return RET_ERROR;
  }
  if (wg_shape[1] % kGateNum != 0 || wr_shape[1] % kGateNum != 0) {
    MS_LOG(ERROR) << "GRU weight gate dim must be a multiple of " << kGateNum << ".";
    return RET_ERROR;
  }
  const int hidden_size = wg_shape[1] / kGateNum;
  const int num_dir = param_->bidirectional_ ? kNumDirectionsBi : kNumDirectionsUni;
  if (hidden_size <= 0 || wg_shape[0] != num_dir || wr_shape[0] != num_dir || bias_shape[0] != num_dir ||
      wg_shape[1] != wr_shape[1] || bias_shape[1] != hidden_size * kBiasGateNum) {
    MS_LOG(ERROR) << "GRU weight/bias shape mismatch.";
    return RET_ERROR;
  }
  if (wg_shape[2] != in_shape[2] || wr_shape[2] != hidden_size) {
    MS_LOG(ERROR) << "GRU input/weight feature size mismatch.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GruDSPKernel::CheckStateShapes() {
  const auto &in_shape = in_tensors_[kInput]->shape();
  const auto &hidden_shape = in_tensors_[HiddenStateIdx()]->shape();
  const int hidden_size = in_tensors_[kWeightGate]->shape()[1] / kGateNum;
  const int num_dir = param_->bidirectional_ ? kNumDirectionsBi : kNumDirectionsUni;
  if (hidden_shape.size() != kRank3 || hidden_shape[0] != num_dir || hidden_shape[1] != in_shape[1] ||
      hidden_shape[2] != hidden_size) {
    MS_LOG(ERROR) << "GRU hidden state shape mismatch.";
    return RET_ERROR;
  }
  const auto &out_shape = out_tensors_[kOutput]->shape();
  const auto &hidden_out_shape = out_tensors_[kOutputHidden]->shape();
  if (out_shape.size() != kRank4 || out_shape[0] != num_dir || out_shape[1] != in_shape[0] ||
      out_shape[2] != in_shape[1] || out_shape[3] != hidden_size || hidden_out_shape.size() != kRank3 ||
      hidden_out_shape != hidden_shape) {
    MS_LOG(ERROR) << "GRU output shape mismatch.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GruDSPKernel::CheckSpecs() {
  if (CheckTensors() != RET_OK || CheckDtypes() != RET_OK || CheckWeightShapes() != RET_OK ||
      CheckStateShapes() != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

int GruDSPKernel::CheckRunPreconditions() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (std::any_of(in_tensors_.begin(), in_tensors_.end(), [](const lite::Tensor *t) { return t->data() == nullptr; })) {
    MS_LOG(ERROR) << "GRU input data is null.";
    return RET_ERROR;
  }
  if (std::any_of(out_tensors_.begin(), out_tensors_.end(),
                  [](const lite::Tensor *t) { return t->data() == nullptr; })) {
    MS_LOG(ERROR) << "GRU output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GruDSPKernel::Prepare() { return RET_OK; }

int GruDSPKernel::CopyHiddenState(lite::dsp::DSPAllocator *allocator, uint64_t *hidden_out_ptr) {
  const auto *hidden_in = in_tensors_[HiddenStateIdx()];
  auto *hidden_out = out_tensors_[kOutputHidden];
  *hidden_out_ptr = allocator->GetDeviceMemPtr(hidden_out->data());
  if (*hidden_out_ptr == 0) {
    MS_LOG(ERROR) << "GruDSPKernel hidden device ptr is null.";
    return RET_ERROR;
  }
  // Tensor data() is host-mapped device memory; a normal memcpy updates the output buffer.
  const size_t hidden_bytes =
    static_cast<size_t>(hidden_in->ElementsNum()) * lite::DataTypeSize(hidden_in->data_type());
  std::memcpy(hidden_out->MutableData(), hidden_in->data(), hidden_bytes);
  return RET_OK;
}

int GruDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "GruDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInput]->shape();
  const int seq_len = in_shape[0];
  const int batch = in_shape[1];
  const int input_size = in_shape[2];
  const int hidden_size = in_tensors_[kWeightGate]->shape()[1] / kGateNum;
  int check_seq_len = seq_len;
  if (in_tensors_.size() == kInputCount6) {
    const auto *seq_len_data = reinterpret_cast<const int32_t *>(in_tensors_[kSeqLen]->data());
    check_seq_len = std::min(seq_len, std::max(0, seq_len_data[0]));
  }

  uint64_t hidden_out_ptr = 0;
  if (CopyHiddenState(allocator.get(), &hidden_out_ptr) != RET_OK) {
    return RET_ERROR;
  }

  const uint64_t out_ptr = allocator->GetDeviceMemPtr(out_tensors_[kOutput]->data());
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(in_tensors_[kInput]->data());
  const uint64_t wg_ptr = allocator->GetDeviceMemPtr(in_tensors_[kWeightGate]->data());
  const uint64_t wr_ptr = allocator->GetDeviceMemPtr(in_tensors_[kWeightRecurrence]->data());
  const uint64_t bias_ptr = allocator->GetDeviceMemPtr(in_tensors_[kBias]->data());
  if (out_ptr == 0 || in_ptr == 0 || wg_ptr == 0 || wr_ptr == 0 || bias_ptr == 0) {
    MS_LOG(ERROR) << "GruDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const size_t bias_offset =
    static_cast<size_t>(hidden_size * kGateNum) * lite::DataTypeSize(in_tensors_[kBias]->data_type());
  const uint64_t ib_ptr = bias_ptr;
  const uint64_t sb_ptr = bias_ptr + bias_offset;
  const int dtype = static_cast<int>(in_tensors_[kInput]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = gru_func(out_ptr, in_ptr, hidden_out_ptr, wg_ptr, wr_ptr, ib_ptr, sb_ptr, input_size, hidden_size, seq_len,
                     batch, static_cast<int>(param_->bidirectional_), check_seq_len, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_GRU, DSPKernelCreator<GruDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_GRU, DSPKernelCreator<GruDSPKernel>)
#endif
}  // namespace mindspore::kernel
