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
#include "src/litert/kernel/dsp/kernel/lsh_projection.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_LshProjection;

namespace mindspore::kernel {
namespace {
constexpr size_t kSeedIdx = 0;
constexpr size_t kFeatureIdx = 1;
constexpr size_t kWeightIdx = 2;
constexpr size_t kOutputIdx = 0;
// The form this kernel serves is the two operand one: the seeds and the features. The three operand form carries a
// weight per feature, which the device reads in the width of its own kernel; it is left to the CPU.
constexpr size_t kMinInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kWeightedInputTensorCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kMinInputTensorCount + kOutputTensorCount;
// The seeds are a matrix of one row per group, and the features one vector.
constexpr size_t kSeedRank = 2;
constexpr size_t kFeatureRank = 1;
// One group's answer is one 32 bit slot, so a group of more seeds than the slot holds cannot be packed into it.
constexpr int64_t kMaxBitsPerGroup = 32;
constexpr int64_t kMaxCount = std::numeric_limits<int>::max();
constexpr TypeId kSeedDataType = kNumberTypeFloat32;
constexpr TypeId kFeatureDataType = kNumberTypeInt32;
constexpr TypeId kOutputDataType = kNumberTypeInt32;
// The weight of the unweighted form: nothing stands in front of a feature's hash score.
constexpr uint64_t kNoWeight = 0;
}  // namespace

int LshProjectionDSPKernel::Prepare() { return CheckSpecs(); }

int LshProjectionDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "LshProjection kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() == kWeightedInputTensorCount) {
    MS_LOG(ERROR) << "LshProjection with a weight per feature is read in the width of the device kernel it selects, "
                  << "which this kernel does not carry; the operator is left to the CPU.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kMinInputTensorCount) {
    MS_LOG(ERROR) << "LshProjection expects " << kMinInputTensorCount << " inputs (seeds, features), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "LshProjection expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kSeedIdx], in_tensors_[kFeatureIdx],
                                                            out_tensors_[kOutputIdx]};
  const std::array<const char *, kTensorCount> names = {"seed", "feature", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "LshProjection " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  // The seeds are read as floats, the features as 32 bit values, and the answer is written as one 32 bit integer per
  // group.
  const std::array<std::pair<const lite::Tensor *, TypeId>, kTensorCount> widths = {
    std::make_pair(tensors[0], kSeedDataType), std::make_pair(tensors[1], kFeatureDataType),
    std::make_pair(tensors[2], kOutputDataType)};
  for (size_t i = 0; i < widths.size(); ++i) {
    if (widths[i].first->data_type() != widths[i].second) {
      MS_LOG(ERROR) << "LshProjection " << names[i] << " is width " << static_cast<int>(widths[i].first->data_type())
                    << " against the " << static_cast<int>(widths[i].second) << " the device reads it in.";
      return RET_ERROR;
    }
  }
  if (tensors[0]->shape().size() != kSeedRank || tensors[1]->shape().size() != kFeatureRank) {
    MS_LOG(ERROR) << "LshProjection seeds are a matrix of one row per group and the features one vector, got rank "
                  << tensors[0]->shape().size() << " and " << tensors[1]->shape().size() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int LshProjectionDSPKernel::ResolveGeometry(int *hash_group_num, int *bits_per_hash, int *feature_num) const {
  if (hash_group_num == nullptr || bits_per_hash == nullptr || feature_num == nullptr) {
    MS_LOG(ERROR) << "LshProjection geometry output is null.";
    return RET_ERROR;
  }
  const auto &seed_shape = in_tensors_[kSeedIdx]->shape();
  const auto groups = seed_shape[0];
  const auto bits = seed_shape[1];
  if (groups <= 0 || bits <= 0) {
    MS_LOG(ERROR) << "LshProjection seeds describe " << groups << " groups of " << bits << " bits.";
    return RET_ERROR;
  }
  // Each group is written into one int32 of the output, one seed per bit: a group wider than that slot has no room for
  // its sign bits, and the device would either truncate the answer or write past the end of the output.
  if (bits > kMaxBitsPerGroup) {
    MS_LOG(ERROR) << "LshProjection seeds describe " << bits << " bits per group, of which one output slot holds "
                  << kMaxBitsPerGroup << ".";
    return RET_ERROR;
  }
  if (groups > kMaxCount || bits > kMaxCount) {
    MS_LOG(ERROR) << "LshProjection seeds describe " << groups << " groups of " << bits
                  << " bits, past what the device counts in an int.";
    return RET_ERROR;
  }
  const auto features = in_tensors_[kFeatureIdx]->ElementsNum();
  if (features <= 0 || features > kMaxCount) {
    MS_LOG(ERROR) << "LshProjection holds " << features << " features, which the device counts in an int above zero.";
    return RET_ERROR;
  }
  if (in_tensors_[kSeedIdx]->ElementsNum() != groups * bits) {
    MS_LOG(ERROR) << "LshProjection seeds hold " << in_tensors_[kSeedIdx]->ElementsNum() << " values against the "
                  << groups * bits << " the shape describes.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->ElementsNum() != groups) {
    MS_LOG(ERROR) << "LshProjection output holds " << out_tensors_[kOutputIdx]->ElementsNum() << " values against the "
                  << groups << " groups the seeds describe.";
    return RET_ERROR;
  }
  *hash_group_num = static_cast<int>(groups);
  *bits_per_hash = static_cast<int>(bits);
  *feature_num = static_cast<int>(features);
  return RET_OK;
}

int LshProjectionDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  int hash_group_num = 0;
  int bits_per_hash = 0;
  int feature_num = 0;
  return ResolveGeometry(&hash_group_num, &bits_per_hash, &feature_num);
}

int LshProjectionDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated. CheckSpecs is
  // CheckOperands plus a geometry resolution and the geometry is resolved right below, so only the operand half is
  // repeated here rather than the whole contract.
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  int hash_group_num = 0;
  int bits_per_hash = 0;
  int feature_num = 0;
  if (ResolveGeometry(&hash_group_num, &bits_per_hash, &feature_num) != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "LshProjection DSP allocator is null.";
    return RET_ERROR;
  }
  auto *seeds = in_tensors_[kSeedIdx];
  auto *features = in_tensors_[kFeatureIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (seeds->data() == nullptr || features->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "LshProjection seed, feature or output data is null.";
    return RET_ERROR;
  }
  const uint64_t seed_ptr = allocator->GetDeviceMemPtr(seeds->data());
  const uint64_t feature_ptr = allocator->GetDeviceMemPtr(features->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (seed_ptr == 0 || feature_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "LshProjection device pointer for "
                  << (seed_ptr == 0 ? "seed" : (feature_ptr == 0 ? "feature" : "output")) << " is null.";
    return RET_ERROR;
  }
  const int ret =
    lsh_projection_func(seed_ptr, feature_ptr, kNoWeight, output_ptr, hash_group_num, bits_per_hash, feature_num,
                        static_cast<unsigned int>(core_mask_), kSeedDataType, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "LshProjection run failed, ret=" << ret << ", groups=" << hash_group_num
                  << ", bits=" << bits_per_hash << ", features=" << feature_num << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_LshProjection, DSPKernelCreator<LshProjectionDSPKernel>)

#ifdef SUPPORT_FT78
// FT78 only: the int8 and fp64 forms, registered for that image as operator_config.yaml lists them. The contract here
// serves the seeds-in-fp32 form, so a node of these widths is turned down by CheckSpecs and stays on the CPU until it
// has been exercised on the board that carries the kernel.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_LshProjection, DSPKernelCreator<LshProjectionDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_LshProjection, DSPKernelCreator<LshProjectionDSPKernel>)
#endif
}  // namespace mindspore::kernel
