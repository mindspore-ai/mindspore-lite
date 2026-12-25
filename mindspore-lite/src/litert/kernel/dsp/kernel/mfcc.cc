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

#include "src/litert/kernel/dsp/kernel/mfcc.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "nnacl_c/infer/mfcc_infer.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Mfcc;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kWaveformRank = 1;
constexpr size_t kOutputRank = 2;
constexpr int64_t kMaxElements = INT32_MAX;
// A speech-model style configuration: 16 kHz audio, 512-sample STFT window (32 ms) with a
// 160-sample hop (10 ms), 40 mel channels, log-mel input, HTK scale with Slaney normalization,
// ortho DCT-II. MfccParameter
// currently carries only dct_coeff_num_ (n_mfcc), so every other setting is fixed here; a model that
// configures another STFT/filterbank is not served by this kernel yet and stays on the CPU.
constexpr int kDefaultPad = 0;
constexpr int kDefaultSampleRate = 16000;
constexpr int kDefaultDctType = 2;
constexpr int kDefaultLogMels = 1;
constexpr float kDefaultFMin = 0.0f;
constexpr float kDefaultFMax = 8000.0f;
constexpr int kDefaultNMels = 40;
constexpr int kDefaultNorm = 1;
constexpr int kDefaultNormM = 1;
constexpr int kDefaultMelScale = 0;
constexpr int kDefaultWindowType = 2;
constexpr int kDefaultNFft = 512;
constexpr int kDefaultHopLength = 160;
// The device requires win_length == n_fft (armc_lib/csrc/mfcc.c).
constexpr int kDefaultWinLength = kDefaultNFft;
constexpr float kDefaultPower = 2.0f;
constexpr int kDefaultNormalized = 0;
constexpr int kDefaultCenter = 0;
constexpr int kDefaultPadMode = 0;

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

bool HasUnsettledDims(const std::vector<int> &shape) {
  return std::find_if(shape.begin(), shape.end(), [](int dim) { return dim < 0; }) != shape.end();
}

bool AnyUnsettled(const std::vector<lite::Tensor *> &tensors) {
  const auto unsettled = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    return tensor != nullptr && HasUnsettledDims(tensor->shape());
  });
  return unsettled != tensors.end();
}
}  // namespace

int MfccDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "MFCC kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "MFCC expects " << INPUT_TENSOR_SIZE_1 << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "MFCC expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "MFCC input or output is null.";
    return RET_ERROR;
  }
  const auto dtype = input->data_type();
  if (!IsSupportedDtype(dtype)) {
    MS_LOG(ERROR) << "MFCC unsupported input dtype: " << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != dtype) {
    MS_LOG(ERROR) << "MFCC output dtype " << static_cast<int>(output->data_type()) << " against the input "
                  << static_cast<int>(dtype) << ".";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const MfccParameter *>(op_parameter_);
  if (param->dct_coeff_num_ <= 0) {
    MS_LOG(ERROR) << "MFCC dct_coeff_num_ is " << param->dct_coeff_num_ << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

// The device consumes one waveform (input_len samples) and writes [num_frames, n_mfcc]. The frame axis is
// settled by the graph (infer) and handed in on the output tensor; this check pins it to the count the
// fixed defaults produce. The current placeholder MfccInferShape still emits a 3D shape, so a graph node
// built on it is refused here until infer is aligned with the device layout, and stays on the CPU.
int MfccDSPKernel::CheckShapeContract() {
  const auto &input_shape = in_tensors_[kInputIdx]->shape();
  if (input_shape.size() != kWaveformRank) {
    MS_LOG(ERROR) << "MFCC input must be a 1D waveform [input_len], got rank " << input_shape.size() << ".";
    return RET_ERROR;
  }
  const int64_t time_len = static_cast<int64_t>(input_shape[0]);
  if (time_len <= 0) {
    MS_LOG(ERROR) << "MFCC input length is " << time_len << ".";
    return RET_ERROR;
  }
  // A 1D shape extent is an int, so time_len fits the device's int input_len and cannot exceed INT32_MAX.
  // With the fixed profile center == 0, so only the explicit pad extends the waveform.
  const int64_t length = time_len + 2LL * kDefaultPad;
  if (length < kDefaultNFft) {
    MS_LOG(ERROR) << "MFCC input length " << length << " is shorter than n_fft " << kDefaultNFft << ".";
    return RET_ERROR;
  }
  input_len_ = length;
  num_frames_ = (length - kDefaultNFft) / kDefaultHopLength + 1;
  const auto n_mfcc = static_cast<int64_t>(reinterpret_cast<const MfccParameter *>(op_parameter_)->dct_coeff_num_);
  const int64_t out_elements = num_frames_ * n_mfcc;
  if (out_elements <= 0 || out_elements > kMaxElements) {
    MS_LOG(ERROR) << "MFCC output holds " << out_elements << " elements.";
    return RET_ERROR;
  }
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  if (out_shape.size() != kOutputRank || out_shape[0] != num_frames_ || out_shape[1] != n_mfcc) {
    MS_LOG(ERROR) << "MFCC output shape does not match [" << num_frames_ << ", " << n_mfcc << "].";
    return RET_ERROR;
  }
  return RET_OK;
}

int MfccDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return CheckShapeContract();
}

int MfccDSPKernel::Prepare() {
  // A graph whose shapes are still unknown holds no settled contract yet; leave it to the next Prepare and
  // to Run instead of refusing at creation.
  if (AnyUnsettled(in_tensors_) || AnyUnsettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int MfccDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while the output shape carries -1, and a resized graph may skip
  // Prepare, so the contract is checked again before any device pointer is taken.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "MFCC DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "MFCC DSP allocator is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "MFCC input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "MFCC device ptr is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const MfccParameter *>(op_parameter_);
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = mfcc_func(input_ptr, output_ptr, static_cast<int>(input_len_), kDefaultPad, kDefaultSampleRate,
                            param->dct_coeff_num_, kDefaultDctType, kDefaultLogMels, kDefaultFMin, kDefaultFMax,
                            kDefaultNMels, kDefaultNorm, kDefaultNormM, kDefaultMelScale, kDefaultWindowType,
                            kDefaultNFft, kDefaultHopLength, kDefaultWinLength, kDefaultPower, kDefaultNormalized,
                            kDefaultCenter, kDefaultPadMode, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " Run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Mfcc, DSPKernelCreator<MfccDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 waveforms.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Mfcc, DSPKernelCreator<MfccDSPKernel>)
#endif
}  // namespace mindspore::kernel
