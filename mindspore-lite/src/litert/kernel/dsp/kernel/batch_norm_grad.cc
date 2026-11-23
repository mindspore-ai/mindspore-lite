/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "src/litert/kernel/dsp/kernel/batch_norm_grad.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include "src/litert/kernel_registry.h"
#include "src/litert/kernel/cpu/nnacl_c/fp32_grad/batch_norm_parameter.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BatchNormGrad;

namespace mindspore::kernel {

namespace {
constexpr size_t kGradientIdx = 0;
constexpr size_t kInputIdx = 1;
constexpr size_t kScaleIdx = 2;
constexpr size_t kMeanIdx = 3;
constexpr size_t kVarianceIdx = 4;
constexpr size_t kReserveIdx = 5;
constexpr size_t kInputGradIdx = 0;
constexpr size_t kScaleGradIdx = 1;
constexpr size_t kBiasGradIdx = 2;
constexpr size_t kInputTensorSize = 6;
constexpr size_t kOutputTensorSize = 3;
// Everything but the channel axis folds into one unit axis, so at least two dimensions are needed.
constexpr size_t kMinRank = 2;
constexpr int64_t kMaxUnit = std::numeric_limits<int>::max();
// binary16 as stored in the tensors: one sign bit, five exponent bits biased by 15, ten mantissa bits.
constexpr uint32_t kHalfSignBitPosition = 15;
constexpr uint32_t kHalfExponentShift = 10;
constexpr uint32_t kHalfExponentMask = 0x7C00;
constexpr uint32_t kHalfMantissaMask = 0x03FF;
constexpr uint32_t kHalfExponentAllOnes = 0x1F;
constexpr uint32_t kHalfImplicitBit = 0x400;
constexpr int kHalfExponentBias = 15;
constexpr int kHalfSubnormalScale = -24;
constexpr int kHalfMinNormalExponent = -14;
constexpr int kHalfMaxNormalExponent = 15;
// binary32 for the same reading.
constexpr uint32_t kFloatSignBitPosition = 31;
constexpr uint32_t kFloatExponentShift = 23;
constexpr uint32_t kFloatExponentMask = 0xFF;
constexpr uint32_t kFloatMantissaMask = 0x7FFFFF;
// Everything but the sign: an empty one of these is a zero, whatever the sign says.
constexpr uint32_t kFloatMagnitudeMask = 0x7FFFFFFF;
constexpr int kFloatExponentBias = 127;
// An empty exponent field means the value is a zero or a binary32 subnormal, and an all ones field means it
// is already an infinity or a not-a-number. Both have to skip the exponent arithmetic, which assumes one.
constexpr uint32_t kFloatExponentNone = 0x00;
constexpr uint32_t kFloatExponentAllOnes = 0xFF;
constexpr uint32_t kFloatImplicitBit = 0x800000;
constexpr uint32_t kHalfDroppedBits = 13;
constexpr uint32_t kHalfDroppedMask = 0x1FFF;
constexpr uint32_t kHalfRoundHalfway = 0x1000;
constexpr uint32_t kHalfQuietNanBit = 0x0200;
// Shifting a 24 bit significand down by this many places leaves nothing behind to round.
constexpr int kHalfSubnormalShiftCap = 25;

uint32_t FloatBits(float value) {
  uint32_t bits = 0;
  (void)memcpy(&bits, &value, sizeof(bits));
  return bits;
}

// True for the values a square root may be taken of and a reciprocal may be divided by: no sign bit, an
// exponent field that is not all ones, and a magnitude that is not empty. The test reads the stored bits
// rather than comparing, because this tree is compiled with -ffast-math: an inverted comparison is rewritten
// into the plain one there, and a not-a-number answers neither form the way a refusal needs.
bool IsPositiveFinite(float value) {
  const uint32_t bits = FloatBits(value);
  const uint32_t exponent = (bits >> kFloatExponentShift) & kFloatExponentMask;
  return (bits >> kFloatSignBitPosition) == 0 && exponent != kFloatExponentAllOnes && (bits & kFloatMagnitudeMask) != 0;
}

float HalfToFloat(uint16_t bits) {
  const float sign = (bits & (1u << kHalfSignBitPosition)) != 0 ? -1.0f : 1.0f;
  const uint32_t exponent = (bits & kHalfExponentMask) >> kHalfExponentShift;
  const uint32_t mantissa = bits & kHalfMantissaMask;
  if (exponent == kHalfExponentAllOnes) {
    return sign * std::numeric_limits<float>::infinity();
  }
  // Without a biased exponent there is no implicit leading bit: the value is the mantissa counted in
  // steps of 2^-24.
  if (exponent == 0) {
    return sign * static_cast<float>(mantissa) * std::ldexp(1.0f, kHalfSubnormalScale);
  }
  const float significant = static_cast<float>(mantissa | kHalfImplicitBit);
  return sign * significant * std::ldexp(1.0f, static_cast<int>(exponent) - kHalfExponentBias - kHalfExponentShift);
}

// Rounds a value into binary16. Past the largest finite half the encoding has nothing left but an infinity,
// and a carry out of the mantissa is what reaches it: without that carry 65519 would come back as 32768,
// half of what it should round to. Below the smallest normal half the implicit bit is gone and the
// significand slides down into the subnormal band, and a binary32 zero or subnormal sits below even that, so
// only its sign survives.
uint16_t FloatToHalf(float value) {
  const uint32_t bits = FloatBits(value);
  const uint32_t sign = (bits >> kFloatSignBitPosition) << kHalfSignBitPosition;
  const uint32_t raw_exponent = (bits >> kFloatExponentShift) & kFloatExponentMask;
  const uint32_t mantissa = bits & kFloatMantissaMask;
  if (raw_exponent == kFloatExponentAllOnes) {
    // A not-a-number keeps being a not-a-number; only the signalling bit is quieted away.
    const uint32_t nan = mantissa == 0 ? 0U : kHalfQuietNanBit;
    return static_cast<uint16_t>(sign | (kHalfExponentAllOnes << kHalfExponentShift) | nan);
  }
  if (raw_exponent == kFloatExponentNone) {
    return static_cast<uint16_t>(sign);
  }
  const int exponent = static_cast<int>(raw_exponent) - kFloatExponentBias;
  if (exponent < kHalfMinNormalExponent) {
    const int shift = -exponent - 1;
    if (shift >= kHalfSubnormalShiftCap) {
      return static_cast<uint16_t>(sign);
    }
    // The implicit bit travels down with the rest of the significand, and the place that falls off rounds.
    const uint32_t rounded = ((mantissa | kFloatImplicitBit) + (1U << (shift - 1))) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t kept = mantissa >> kHalfDroppedBits;
  const uint32_t dropped = mantissa & kHalfDroppedMask;
  const bool round_up = dropped > kHalfRoundHalfway || (dropped == kHalfRoundHalfway && (kept & 1U) != 0);
  const uint32_t carried = kept + (round_up ? 1U : 0U);
  // What walks off the top of the mantissa is one exponent step, so it joins the exponent instead of the
  // mask discarding it.
  const uint32_t half_exponent = static_cast<uint32_t>(exponent + kHalfExponentBias) + (carried >> kHalfExponentShift);
  if (half_exponent >= kHalfExponentAllOnes) {
    return static_cast<uint16_t>(sign | (kHalfExponentAllOnes << kHalfExponentShift));
  }
  return static_cast<uint16_t>(sign | (half_exponent << kHalfExponentShift) | (carried & kHalfMantissaMask));
}

// The smallest and largest values FloatToHalf is allowed to see.
constexpr float kHalfMinNormalValue = 6.103515625e-05f;
constexpr float kHalfMaxNormalValue = 65504.0f;
}  // namespace

const lite::Tensor *BatchNormGradDSPKernel::Gradient() const {
  return in_tensors_.size() > kGradientIdx ? in_tensors_[kGradientIdx] : nullptr;
}

const lite::Tensor *BatchNormGradDSPKernel::Input() const {
  return in_tensors_.size() > kInputIdx ? in_tensors_[kInputIdx] : nullptr;
}

const lite::Tensor *BatchNormGradDSPKernel::Scale() const {
  return in_tensors_.size() > kScaleIdx ? in_tensors_[kScaleIdx] : nullptr;
}

const lite::Tensor *BatchNormGradDSPKernel::Mean() const {
  return in_tensors_.size() > kMeanIdx ? in_tensors_[kMeanIdx] : nullptr;
}

const lite::Tensor *BatchNormGradDSPKernel::Variance() const {
  return in_tensors_.size() > kVarianceIdx ? in_tensors_[kVarianceIdx] : nullptr;
}

const lite::Tensor *BatchNormGradDSPKernel::InputGrad() const {
  return out_tensors_.size() > kInputGradIdx ? out_tensors_[kInputGradIdx] : nullptr;
}

const lite::Tensor *BatchNormGradDSPKernel::ScaleGrad() const {
  return out_tensors_.size() > kScaleGradIdx ? out_tensors_[kScaleGradIdx] : nullptr;
}

const lite::Tensor *BatchNormGradDSPKernel::BiasGrad() const {
  return out_tensors_.size() > kBiasGradIdx ? out_tensors_[kBiasGradIdx] : nullptr;
}

void BatchNormGradDSPKernel::ReleaseReciprocalVariance() {
  if (allocator_ != nullptr && invar_buf_ != nullptr) {
    (void)allocator_->Free(invar_buf_);
  }
  invar_buf_ = nullptr;
  invar_buf_bytes_ = 0;
}

BatchNormGradDSPKernel::~BatchNormGradDSPKernel() {
  ReleaseReciprocalVariance();
  allocator_ = nullptr;
}

int BatchNormGradDSPKernel::Prepare() {
  allocator_ = dsp_runtime_->GetAllocator();
  return ResolveGeometry();
}

int BatchNormGradDSPKernel::CheckSpecs() { return ResolveGeometry(); }

int BatchNormGradDSPKernel::CheckTensors() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "BatchNormGrad kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorSize) {
    MS_LOG(ERROR) << "BatchNormGrad expects 6 inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorSize) {
    MS_LOG(ERROR) << "BatchNormGrad expects 3 outputs, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < kInputTensorSize; ++i) {
    if (in_tensors_[i] == nullptr) {
      MS_LOG(ERROR) << "BatchNormGrad input " << i << " is null.";
      return RET_ERROR;
    }
  }
  for (size_t i = 0; i < kOutputTensorSize; ++i) {
    if (out_tensors_[i] == nullptr) {
      MS_LOG(ERROR) << "BatchNormGrad output " << i << " is null.";
      return RET_ERROR;
    }
  }
  if (Input()->shape().size() < kMinRank) {
    MS_LOG(ERROR) << "BatchNormGrad input has rank " << Input()->shape().size() << ", which has no channel axis.";
    return RET_ERROR;
  }
  // The reserved input is not read by the gradient of an inference batch norm, so it is the tensors that
  // contribute numbers that have to agree on one dtype.
  const auto data_type = Input()->data_type();
  const std::array<std::pair<const char *, const lite::Tensor *>, 7> tensors = {
    std::make_pair("input", Input()),
    std::make_pair("gradient", Gradient()),
    std::make_pair("scale", Scale()),
    std::make_pair("mean", Mean()),
    std::make_pair("variance", Variance()),
    std::make_pair("input gradient", InputGrad()),
    std::make_pair("scale gradient", ScaleGrad())};
  const auto mismatched = std::find_if(tensors.begin(), tensors.end(),
                                       [data_type](const std::pair<const char *, const lite::Tensor *> &item) {
                                         return item.second->data_type() != data_type;
                                       });
  if (mismatched != tensors.end()) {
    MS_LOG(ERROR) << "BatchNormGrad " << mismatched->first << " has dtype " << mismatched->second->data_type()
                  << " against the input dtype " << data_type << ".";
    return RET_ERROR;
  }
  if (BiasGrad()->data_type() != data_type) {
    MS_LOG(ERROR) << "BatchNormGrad bias gradient has dtype " << BiasGrad()->data_type() << " against the input dtype "
                  << data_type << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int BatchNormGradDSPKernel::ResolveGeometry() {
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<BNGradParameter *>(op_parameter_);
  if (!IsPositiveFinite(param->epsilon_)) {
    MS_LOG(ERROR) << "BatchNormGrad epsilon of " << param->epsilon_
                  << " cannot guard the square root of a variance that is zero.";
    return RET_ERROR;
  }
  const auto &in_shape = Input()->shape();
  const auto &grad_shape = Gradient()->shape();
  if (grad_shape.size() != in_shape.size()) {
    MS_LOG(ERROR) << "BatchNormGrad gradient has rank " << grad_shape.size() << " against input rank "
                  << in_shape.size() << ".";
    return RET_ERROR;
  }
  for (size_t dim = 0; dim < in_shape.size(); ++dim) {
    if (grad_shape[dim] != in_shape[dim]) {
      MS_LOG(ERROR) << "BatchNormGrad gradient dimension " << dim << " is " << grad_shape[dim] << " but the input has "
                    << in_shape[dim] << ".";
      return RET_ERROR;
    }
  }
  const size_t rank = in_shape.size();
  channel_ = in_shape[rank - 1];
  if (channel_ <= 0) {
    MS_LOG(ERROR) << "BatchNormGrad channel is " << channel_ << ".";
    return RET_ERROR;
  }
  int64_t units = 1;
  for (size_t dim = 0; dim + 1 < rank; ++dim) {
    if (in_shape[dim] <= 0) {
      MS_LOG(ERROR) << "BatchNormGrad input dimension " << dim << " is " << in_shape[dim] << ".";
      return RET_ERROR;
    }
    units *= in_shape[dim];
  }
  if (units > kMaxUnit) {
    MS_LOG(ERROR) << "BatchNormGrad folds " << units << " units into the device, which counts them in an int.";
    return RET_ERROR;
  }
  unit_ = static_cast<int>(units);
  if (InputGrad()->shape() != in_shape) {
    MS_LOG(ERROR) << "BatchNormGrad input gradient does not describe the plane the input came from.";
    return RET_ERROR;
  }
  return CheckStatisticVectors();
}

int BatchNormGradDSPKernel::CheckStatisticVectors() const {
  const std::array<std::pair<const char *, const lite::Tensor *>, 3> vectors = {
    std::make_pair("mean", Mean()), std::make_pair("scale", Scale()), std::make_pair("variance", Variance())};
  const auto mismatched =
    std::find_if(vectors.begin(), vectors.end(), [this](const std::pair<const char *, const lite::Tensor *> &item) {
      return item.second->ElementsNum() != static_cast<int64_t>(channel_);
    });
  if (mismatched != vectors.end()) {
    MS_LOG(ERROR) << "BatchNormGrad " << mismatched->first << " carries " << mismatched->second->ElementsNum()
                  << " values for " << channel_ << " channels.";
    return RET_ERROR;
  }
  const std::array<std::pair<const char *, const lite::Tensor *>, 2> grads = {
    std::make_pair("scale gradient", ScaleGrad()), std::make_pair("bias gradient", BiasGrad())};
  const auto wrong_shape =
    std::find_if(grads.begin(), grads.end(), [this](const std::pair<const char *, const lite::Tensor *> &item) {
      return item.second->shape().size() != 1 || item.second->shape().front() != channel_;
    });
  if (wrong_shape != grads.end()) {
    MS_LOG(ERROR) << "BatchNormGrad " << wrong_shape->first << " is not one value per channel.";
    return RET_ERROR;
  }
  return RET_OK;
}

int BatchNormGradDSPKernel::ReserveReciprocalVariance(size_t bytes) {
  // A buffer that still covers this run is reused, since the channel axis commonly stays put. A shape
  // change that widened it is what the byte count is compared against.
  if (invar_buf_ != nullptr && invar_buf_bytes_ >= bytes) {
    return RET_OK;
  }
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "BatchNormGrad DSP allocator is null.";
    return RET_ERROR;
  }
  // The old buffer is dropped before the wider one is asked for, so a failed allocation leaves nothing
  // that could be written through.
  ReleaseReciprocalVariance();
  invar_buf_ = allocator_->Malloc(bytes);
  if (invar_buf_ == nullptr) {
    MS_LOG(ERROR) << "BatchNormGrad could not allocate " << bytes << " bytes for the reciprocal variances.";
    return RET_ERROR;
  }
  invar_buf_bytes_ = bytes;
  return RET_OK;
}

int BatchNormGradDSPKernel::BuildReciprocalVariance() {
  const auto data_type = Variance()->data_type();
  const size_t bytes = static_cast<size_t>(channel_) * lite::DataTypeSize(data_type);
  if (ReserveReciprocalVariance(bytes) != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<BNGradParameter *>(op_parameter_);
  const float *variance_fp32 = reinterpret_cast<const float *>(Variance()->data());
  const uint16_t *variance_fp16 = reinterpret_cast<const uint16_t *>(Variance()->data());
  float *invar_fp32 = reinterpret_cast<float *>(invar_buf_);
  uint16_t *invar_fp16 = reinterpret_cast<uint16_t *>(invar_buf_);
  for (int c = 0; c < channel_; ++c) {
    const float variance = data_type == kNumberTypeFloat16 ? HalfToFloat(variance_fp16[c]) : variance_fp32[c];
    const float guarded = variance + param->epsilon_;
    // Read on the stored bits. A comparison here would do the opposite of what it looks like: this tree is
    // compiled with -ffast-math, which rewrites an inverted comparison into the plain one, so a not-a-number
    // would answer it as an ordinary large value and the reciprocal would come out of the square root as one.
    // An overflow is refused by the same reading, which the comparison would have waved through.
    if (!IsPositiveFinite(guarded)) {
      MS_LOG(ERROR) << "BatchNormGrad channel " << c << " has variance " << variance << ", whose root with epsilon "
                    << param->epsilon_ << " cannot be divided by.";
      return RET_ERROR;
    }
    const float invar = 1.0f / std::sqrt(guarded);
    if (data_type == kNumberTypeFloat16) {
      if (invar < kHalfMinNormalValue || invar > kHalfMaxNormalValue) {
        MS_LOG(ERROR) << "BatchNormGrad channel " << c << " needs a reciprocal variance of " << invar
                      << ", which binary16 cannot hold as a normal number.";
        return RET_ERROR;
      }
      invar_fp16[c] = FloatToHalf(invar);
    } else {
      invar_fp32[c] = invar;
    }
  }
  return RET_OK;
}

int BatchNormGradDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  // A graph that runs without a Prepare step still needs the allocator the buffers come from, and the
  // buffers themselves outlive a single run, so the allocator is held here.
  auto runtime_allocator = dsp_runtime_->GetAllocator();
  if (runtime_allocator == nullptr) {
    MS_LOG(ERROR) << "BatchNormGrad DSP allocator is null.";
    return RET_ERROR;
  }
  allocator_ = runtime_allocator;
  // A graph whose shapes were unknown at creation never reached CheckSpecs, and a resized graph may skip
  // Prepare, so the geometry is settled again before any pointer goes over.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  if (BuildReciprocalVariance() != RET_OK) {
    return RET_ERROR;
  }
  auto *param = reinterpret_cast<BNGradParameter *>(op_parameter_);
  const uint64_t x_device_ptr = allocator_->GetDeviceMemPtr(Input()->data());
  const uint64_t grad_device_ptr = allocator_->GetDeviceMemPtr(Gradient()->data());
  const uint64_t scale_device_ptr = allocator_->GetDeviceMemPtr(Scale()->data());
  const uint64_t mean_device_ptr = allocator_->GetDeviceMemPtr(Mean()->data());
  const uint64_t variance_device_ptr = allocator_->GetDeviceMemPtr(Variance()->data());
  const uint64_t invar_device_ptr = allocator_->GetDeviceMemPtr(invar_buf_);
  const std::array<std::pair<const char *, uint64_t>, 6> pointers = {
    std::make_pair("input", x_device_ptr),           std::make_pair("gradient", grad_device_ptr),
    std::make_pair("scale", scale_device_ptr),       std::make_pair("mean", mean_device_ptr),
    std::make_pair("variance", variance_device_ptr), std::make_pair("reciprocal variance", invar_device_ptr)};
  const auto missing = std::find_if(pointers.begin(), pointers.end(),
                                    [](const std::pair<const char *, uint64_t> &item) { return item.second == 0; });
  if (missing != pointers.end()) {
    MS_LOG(ERROR) << "BatchNormGrad " << missing->first << " device ptr is null.";
    return RET_ERROR;
  }

  auto *input_grad = out_tensors_[kInputGradIdx];
  auto *scale_grad = out_tensors_[kScaleGradIdx];
  auto *bias_grad = out_tensors_[kBiasGradIdx];
  const uint64_t input_grad_device_ptr = allocator_->GetDeviceMemPtr(input_grad->data());
  const uint64_t scale_grad_device_ptr = allocator_->GetDeviceMemPtr(scale_grad->data());
  const uint64_t bias_grad_device_ptr = allocator_->GetDeviceMemPtr(bias_grad->data());
  if (input_grad_device_ptr == 0 || scale_grad_device_ptr == 0 || bias_grad_device_ptr == 0) {
    MS_LOG(ERROR) << "BatchNormGrad output device ptr is null.";
    return RET_ERROR;
  }
  // The two channel gradients are collected by addition, so whatever the buffers held would count as a
  // gradient of a previous run.
  const size_t vector_bytes = static_cast<size_t>(channel_) * lite::DataTypeSize(input_grad->data_type());
  std::memset(scale_grad->MutableData(), 0, vector_bytes);
  std::memset(bias_grad->MutableData(), 0, vector_bytes);

  const int is_train = param->is_training_ ? 1 : 0;
  int ret = batch_norm_grad_func(x_device_ptr, grad_device_ptr, input_grad_device_ptr, mean_device_ptr,
                                 invar_device_ptr, scale_device_ptr, bias_grad_device_ptr, scale_grad_device_ptr, unit_,
                                 channel_, is_train, static_cast<unsigned int>(core_mask_),
                                 static_cast<int>(input_grad->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "BatchNormGrad run failed, ret: " << ret;
    return RET_ERROR;
  }
  // The device writes the scale gradient as invar * sum(dy * (x - mean)) already, which is the value the CPU
  // backward finishes its accumulation with, so no output is rescaled here.
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_BatchNormGrad, DSPKernelCreator<BatchNormGradDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_BatchNormGrad, DSPKernelCreator<BatchNormGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
