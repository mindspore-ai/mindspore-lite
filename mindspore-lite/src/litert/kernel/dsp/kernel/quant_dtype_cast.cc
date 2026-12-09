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

#include "src/litert/kernel/dsp/kernel/quant_dtype_cast.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_QuantDTypeCast;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_1;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
const char *const kTensorNames[kTensorCount] = {"input", "output"};
// The device reads one scale and one zero point for the whole tensor, so a per-channel list is not its contract.
constexpr size_t kPerTensorQuantParams = 1;
constexpr int32_t kMinZeroPoint = std::numeric_limits<int8_t>::min();
constexpr int32_t kMaxZeroPoint = std::numeric_limits<int8_t>::max();
}  // namespace

bool QuantDTypeCastDSPKernel::HasSupportedDirections(TypeId src, TypeId dst) const {
  // The device kernel named quantize takes a real operand and writes int8; the one named dequantize takes int8 and
  // writes the real width that names it. Anything else has no kernel behind it.
  bool src_is_real = src == kNumberTypeFloat32;
  bool dst_is_real = dst == kNumberTypeFloat32;
#ifdef SUPPORT_FT04
  src_is_real = src_is_real || src == kNumberTypeFloat16;
  dst_is_real = dst_is_real || dst == kNumberTypeFloat16;
#endif
  if (dst == kNumberTypeInt8) {
    return src_is_real;
  }
  if (src == kNumberTypeInt8) {
    return dst_is_real;
  }
  return false;
}

int QuantDTypeCastDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "QuantDTypeCast kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "QuantDTypeCast expects " << kInputTensorCount << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "QuantDTypeCast expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "QuantDTypeCast " << kTensorNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const QuantDTypeCastParameter *>(op_parameter_);
  const auto src = in_tensors_[kInputIdx]->data_type();
  const auto dst = out_tensors_[kOutputIdx]->data_type();
  if (static_cast<TypeId>(param->dstT) != dst) {
    MS_LOG(ERROR) << "QuantDTypeCast describes destination width " << param->dstT << " against the output width "
                  << static_cast<int>(dst) << ".";
    return RET_ERROR;
  }
  if (!HasSupportedDirections(src, dst)) {
    MS_LOG(ERROR) << "QuantDTypeCast has no device direction from width " << static_cast<int>(src) << " to "
                  << static_cast<int>(dst) << "; the device serves real-to-int8 and int8-to-real only.";
    return RET_ERROR;
  }
  // The cast keeps the shape: it walks one buffer and writes the other element by element.
  if (out_tensors_[kOutputIdx]->ElementsNum() != in_tensors_[kInputIdx]->ElementsNum()) {
    MS_LOG(ERROR) << "QuantDTypeCast output holds " << out_tensors_[kOutputIdx]->ElementsNum()
                  << " elements against the " << in_tensors_[kInputIdx]->ElementsNum() << " of the input.";
    return RET_ERROR;
  }
  // The quant parameters are resolved once in CheckSpecs and cached; this pass only settles the structure.
  return RET_OK;
}

int QuantDTypeCastDSPKernel::ResolveQuantParams(double *scale, int32_t *zero_point) const {
  if (scale == nullptr || zero_point == nullptr) {
    MS_LOG(ERROR) << "QuantDTypeCast quant output is null.";
    return RET_ERROR;
  }
  // The CPU kernel reads the output tensor's parameters first and its input's otherwise; it takes the output side
  // only when the parameter has been initialised, so a tensor that merely carries an empty slot does not hide a
  // scale the input side does hold. The same condition is kept here so both paths pick the same numbers.
  const auto out_params = out_tensors_[kOutputIdx]->quant_params();
  const auto in_params = in_tensors_[kInputIdx]->quant_params();
  const std::vector<lite::LiteQuantParam> *chosen = nullptr;
  if (!out_params.empty() && out_params.front().inited) {
    chosen = &out_params;
  } else if (!in_params.empty()) {
    chosen = &in_params;
  }
  if (chosen == nullptr || chosen->size() != kPerTensorQuantParams) {
    MS_LOG(ERROR) << "QuantDTypeCast needs one quant parameter for the whole tensor, got "
                  << (chosen == nullptr ? 0 : static_cast<int>(chosen->size())) << "; per-channel lists have no "
                  << "single scale the device could read.";
    return RET_ERROR;
  }
  const auto &quant = chosen->front();
  if (!(quant.scale > 0.0) || !std::isfinite(quant.scale)) {
    MS_LOG(ERROR) << "QuantDTypeCast scale is " << quant.scale << ", which cannot divide a value.";
    return RET_ERROR;
  }
  if (quant.zeroPoint < kMinZeroPoint || quant.zeroPoint > kMaxZeroPoint) {
    MS_LOG(ERROR) << "QuantDTypeCast zero point " << quant.zeroPoint << " is outside the int8 range " << kMinZeroPoint
                  << ".." << kMaxZeroPoint << ".";
    return RET_ERROR;
  }
  *scale = quant.scale;
  *zero_point = quant.zeroPoint;
  return RET_OK;
}

int QuantDTypeCastDSPKernel::CheckSpecs() {
  params_ready_ = false;
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  if (ResolveQuantParams(&scale_, &zero_point_) != RET_OK) {
    return RET_ERROR;
  }
  // ElementsNum answers in int64 while the count travels as an unsigned long long, so the bound below is one being
  // set rather than a type being respected: the device is not asked to walk past an int.
  const auto elems = out_tensors_[kOutputIdx]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "QuantDTypeCast invalid length: " << elems << ".";
    return RET_ERROR;
  }
  params_ready_ = true;
  return RET_OK;
}

int QuantDTypeCastDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and ReSize may run without a fresh
  // Prepare, so the contract (quant parameters included) is settled once here before any pointer goes over, and a
  // shape that moved without a Prepare is re-settled rather than run on a stale scale.
  if (!params_ready_) {
    if (CheckSpecs() != RET_OK) {
      return RET_ERROR;
    }
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (output->ElementsNum() != input->ElementsNum()) {
    if (CheckSpecs() != RET_OK) {
      return RET_ERROR;
    }
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "QuantDTypeCastDSPKernel DSP runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "QuantDTypeCastDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "QuantDTypeCastDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  std::array<uint64_t, kTensorCount> pointers = {allocator->GetDeviceMemPtr(input->data()),
                                                 allocator->GetDeviceMemPtr(output->data())};
  const auto missing = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "QuantDTypeCastDSPKernel device pointer for the "
                  << kTensorNames[static_cast<size_t>(missing - pointers.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto elems = output->ElementsNum();
  const uint64_t length = static_cast<uint64_t>(elems);
  const int src_dtype = static_cast<int>(input->data_type());
  const int dst_dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret = quant_dtype_cast(pointers[0], pointers[1], length, static_cast<float>(scale_), zero_point_,
                                    static_cast<unsigned int>(core_mask_), src_dtype, dst_dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "QuantDTypeCastDSPKernel run failed, ret=" << ret << ", src=" << src_dtype << ", dst=" << dst_dtype
                  << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_QuantDTypeCast, DSPKernelCreator<QuantDTypeCastDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 is quantized on the device as well.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_QuantDTypeCast, DSPKernelCreator<QuantDTypeCastDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8 on the way in, which is the dequantizing direction; FT04 takes no int8 operand here.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_QuantDTypeCast, DSPKernelCreator<QuantDTypeCastDSPKernel>)
#endif
}  // namespace mindspore::kernel
