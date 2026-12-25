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

#include "src/litert/kernel/dsp/kernel/custom_extract_features.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "armc/include/operator.h"
#include "src/common/string_utils.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_CustomExtractFeatures;

namespace mindspore::kernel {
namespace {
#if defined(SUPPORT_FT04) && defined(SUPPORT_FT78)
#error "custom_extract_features: SUPPORT_FT04 and SUPPORT_FT78 must not be defined together"
#endif
#ifdef SUPPORT_FT78
constexpr size_t kPtrBytes = sizeof(uint32_t);
#else
constexpr size_t kPtrBytes = sizeof(uint64_t);
#endif
constexpr size_t kOutputShapeRank = 1;
constexpr int64_t kEmptyOutputCount = 1;
constexpr uint64_t kMaxLabelDimension = 1000000u;
// The armc table lists this operator only for int16, which becomes the i16 kernel name prefix.
constexpr TypeId kArmcDtype = kNumberTypeInt16;
const char *const kBlacklist[] = {"<S>", "<E>", "<S> <E>"};
constexpr size_t kBlacklistCount = sizeof(kBlacklist) / sizeof(kBlacklist[0]);

bool CheckedMul(size_t a, size_t b, size_t *result) {
  if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
    return false;
  }
  *result = a * b;
  return true;
}

bool CheckedAdd(size_t a, size_t b, size_t *result) {
  if (b > std::numeric_limits<size_t>::max() - a) {
    return false;
  }
  *result = a + b;
  return true;
}

void StoreDevicePtr(void *table, size_t index, uint64_t ptr) {
  std::memcpy(static_cast<char *>(table) + index * kPtrBytes, &ptr, kPtrBytes);
}

bool IsBlacklisted(const lite::StringPack &source) {
  for (size_t i = 0; i < kBlacklistCount; ++i) {
    const size_t len = std::strlen(kBlacklist[i]);
    if (static_cast<size_t>(source.len) == len && (len == 0 || std::memcmp(source.data, kBlacklist[i], len) == 0)) {
      return true;
    }
  }
  return false;
}

// The armc kernel hashes labels with 32-bit FNV while the Lite CPU kernel uses StringHash64; rewrite the
// labels on the host so the same graph produces the same result on both backends.
void ApplyCpuLabels(const std::vector<lite::StringPack> &sources, int32_t *label_data, std::vector<char> *scratch) {
  for (size_t i = 0; i < sources.size(); ++i) {
    const auto &source = sources[i];
    if (IsBlacklisted(source)) {
      label_data[i] = 0;
      continue;
    }
    const size_t len = static_cast<size_t>(source.len);
    if (len == 0) {
      label_data[i] =
        source.data == nullptr ? 0 : static_cast<int32_t>(lite::StringHash64(source.data, 0) % kMaxLabelDimension);
      continue;
    }
    // Copy the bytes to aligned host storage before the 64-bit CityHash reads: the string tensor lives
    // in DDR-backed allocator memory where unaligned 64-bit loads fault on the board.
    scratch->resize(len);
    std::memcpy(scratch->data(), source.data, len);
    label_data[i] = static_cast<int32_t>(lite::StringHash64(scratch->data(), len) % kMaxLabelDimension);
  }
}

struct CefLayout {
  size_t string_table{0};
  size_t blacklist_table{0};
  size_t string_lens{0};
  size_t blacklist_lens{0};
  size_t weight{0};
  size_t string_bytes{0};
  size_t blacklist_bytes{0};
  size_t total{0};
};

bool BuildLayout(size_t out_count, size_t string_bytes, size_t blacklist_bytes, CefLayout *layout) {
  size_t string_table_bytes = 0;
  size_t blacklist_table_bytes = 0;
  size_t lens_bytes = 0;
  size_t blacklist_lens_bytes = 0;
  if (!CheckedMul(out_count, kPtrBytes, &string_table_bytes) ||
      !CheckedMul(kBlacklistCount, kPtrBytes, &blacklist_table_bytes) ||
      !CheckedMul(out_count, sizeof(int32_t), &lens_bytes) ||
      !CheckedMul(kBlacklistCount, sizeof(int32_t), &blacklist_lens_bytes)) {
    return false;
  }
  size_t offset = 0;
  layout->string_table = offset;
  if (!CheckedAdd(offset, string_table_bytes, &offset)) {
    return false;
  }
  layout->blacklist_table = offset;
  if (!CheckedAdd(offset, blacklist_table_bytes, &offset)) {
    return false;
  }
  layout->string_lens = offset;
  if (!CheckedAdd(offset, lens_bytes, &offset)) {
    return false;
  }
  layout->blacklist_lens = offset;
  if (!CheckedAdd(offset, blacklist_lens_bytes, &offset)) {
    return false;
  }
  layout->weight = offset;
  if (!CheckedAdd(offset, lens_bytes, &offset)) {
    return false;
  }
  layout->string_bytes = offset;
  if (!CheckedAdd(offset, string_bytes, &offset)) {
    return false;
  }
  layout->blacklist_bytes = offset;
  if (!CheckedAdd(offset, blacklist_bytes, &offset)) {
    return false;
  }
  layout->total = offset;
  return true;
}

bool ComputeStringBytes(const std::vector<lite::StringPack> &sources, size_t *string_bytes) {
  for (const auto &source : sources) {
    if (source.len < 0) {
      MS_LOG(ERROR) << "CustomExtractFeatures string length is negative: " << source.len;
      return false;
    }
    const size_t len = static_cast<size_t>(source.len);
    if ((len > 0 && source.data == nullptr) || !CheckedAdd(*string_bytes, len, string_bytes)) {
      MS_LOG(ERROR) << "CustomExtractFeatures string data or total length is invalid.";
      return false;
    }
  }
  return true;
}

bool ComputeBlacklistBytes(size_t *blacklist_bytes) {
  for (size_t i = 0; i < kBlacklistCount; ++i) {
    const size_t len = std::strlen(kBlacklist[i]);
    if (!CheckedAdd(*blacklist_bytes, len, blacklist_bytes)) {
      MS_LOG(ERROR) << "CustomExtractFeatures blacklist length overflows.";
      return false;
    }
  }
  return true;
}

void FillStringTables(uint8_t *base, uint64_t base_dev, const std::vector<lite::StringPack> &sources,
                      const CefLayout &layout) {
  auto *string_lens = reinterpret_cast<int32_t *>(base + layout.string_lens);
  size_t offset = 0;
  for (size_t i = 0; i < sources.size(); ++i) {
    const size_t len = static_cast<size_t>(sources[i].len);
    StoreDevicePtr(base + layout.string_table, i, base_dev + layout.string_bytes + offset);
    if (len > 0) {
      std::memcpy(base + layout.string_bytes + offset, sources[i].data, len);
    }
    string_lens[i] = sources[i].len;
    offset += len;
  }
}

void FillBlacklistTables(uint8_t *base, uint64_t base_dev, const CefLayout &layout) {
  auto *blacklist_lens = reinterpret_cast<int32_t *>(base + layout.blacklist_lens);
  size_t offset = 0;
  for (size_t i = 0; i < kBlacklistCount; ++i) {
    const size_t len = std::strlen(kBlacklist[i]);
    StoreDevicePtr(base + layout.blacklist_table, i, base_dev + layout.blacklist_bytes + offset);
    std::memcpy(base + layout.blacklist_bytes + offset, kBlacklist[i], len);
    blacklist_lens[i] = static_cast<int32_t>(len);
    offset += len;
  }
}

void ConvertWeights(const int32_t *weight_int, float *weight_data, int string_num) {
  for (int i = 0; i < string_num; ++i) {
    weight_data[i] = static_cast<float>(weight_int[i]);
  }
}
}  // namespace

CustomExtractFeaturesDSPKernel::~CustomExtractFeaturesDSPKernel() { FreeBuffer(); }

void CustomExtractFeaturesDSPKernel::FreeBuffer() {
  if (allocator_ != nullptr && device_buffer_ != nullptr) {
    allocator_->Free(device_buffer_);
  }
  device_buffer_ = nullptr;
  device_buffer_size_ = 0;
}

int CustomExtractFeaturesDSPKernel::EnsureBuffer(size_t required) {
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures allocator is null.";
    return RET_ERROR;
  }
  if (device_buffer_ != nullptr && device_buffer_size_ >= required) {
    return RET_OK;
  }
  FreeBuffer();
  device_buffer_ = allocator_->Malloc(required);
  if (device_buffer_ == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures allocate buffer failed, size=" << required;
    return RET_ERROR;
  }
  device_buffer_size_ = required;
  return RET_OK;
}

int CustomExtractFeaturesDSPKernel::CheckOutputTensors(int string_num) const {
  if (string_num < 0) {
    MS_LOG(ERROR) << "CustomExtractFeatures string count is negative: " << string_num;
    return RET_ERROR;
  }
  const int64_t out_count = string_num > 0 ? static_cast<int64_t>(string_num) : kEmptyOutputCount;
  for (size_t i = 0; i < OUTPUT_TENSOR_SIZE_2; ++i) {
    const auto *output = out_tensors_[i];
    const auto shape = output->shape();
    if (output->ElementsNum() != out_count || shape.size() != kOutputShapeRank ||
        static_cast<int64_t>(shape.front()) != out_count) {
      MS_LOG(ERROR) << "CustomExtractFeatures output " << i << " shape does not hold " << out_count << " elements.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int CustomExtractFeaturesDSPKernel::Prepare() {
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures dsp runtime is null.";
    return RET_ERROR;
  }
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures allocator is null.";
    return RET_ERROR;
  }
  return CheckSpecs();
}

int CustomExtractFeaturesDSPKernel::CheckSpecs() {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "CustomExtractFeatures expects 1 input and 2 outputs, got " << in_tensors_.size() << " and "
                  << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kCefInputIdx];
  const auto *label = out_tensors_[kCefLabelOutputIdx];
  const auto *weight = out_tensors_[kCefWeightOutputIdx];
  if (input == nullptr || label == nullptr || weight == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures tensor is null.";
    return RET_ERROR;
  }
  if (input->data_type() != kObjectTypeString || label->data_type() != kNumberTypeInt32 ||
      weight->data_type() != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "CustomExtractFeatures expects a string input, int32 labels and float32 weights.";
    return RET_ERROR;
  }
  if (input->data() != nullptr) {
    const int string_num = lite::GetStringCount(input->data());
    if (CheckOutputTensors(string_num) != RET_OK) {
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int CustomExtractFeaturesDSPKernel::Run() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures dsp runtime is null.";
    return RET_ERROR;
  }
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures allocator is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kCefInputIdx];
  auto *label_output = out_tensors_[kCefLabelOutputIdx];
  auto *weight_output = out_tensors_[kCefWeightOutputIdx];
  if (input->data() == nullptr || label_output->data() == nullptr || weight_output->data() == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures input or output data is null.";
    return RET_ERROR;
  }
  const int string_num = lite::GetStringCount(input->data());
  if (CheckOutputTensors(string_num) != RET_OK) {
    return RET_ERROR;
  }
  auto *label_data = reinterpret_cast<int32_t *>(label_output->MutableData());
  auto *weight_data = reinterpret_cast<float *>(weight_output->MutableData());
  if (label_data == nullptr || weight_data == nullptr) {
    MS_LOG(ERROR) << "CustomExtractFeatures output data is null.";
    return RET_ERROR;
  }
  if (string_num == 0) {
    label_data[0] = 0;
    weight_data[0] = 0.0f;
    return RET_OK;
  }
  return RunStrings(input, label_output, weight_output, string_num);
}

int CustomExtractFeaturesDSPKernel::RunStrings(lite::Tensor *input, lite::Tensor *label_output,
                                               lite::Tensor *weight_output, int string_num) {
  const std::vector<lite::StringPack> sources = lite::ParseTensorBuffer(input);
  if (sources.size() != static_cast<size_t>(string_num)) {
    MS_LOG(ERROR) << "CustomExtractFeatures string count mismatch: " << sources.size() << " vs " << string_num;
    return RET_ERROR;
  }
  size_t string_bytes = 0, blacklist_bytes = 0;
  if (!ComputeStringBytes(sources, &string_bytes)) {
    return RET_ERROR;
  }
  if (!ComputeBlacklistBytes(&blacklist_bytes)) {
    return RET_ERROR;
  }
  CefLayout layout;
  if (!BuildLayout(static_cast<size_t>(string_num), string_bytes, blacklist_bytes, &layout)) {
    MS_LOG(ERROR) << "CustomExtractFeatures buffer layout overflows.";
    return RET_ERROR;
  }
  if (EnsureBuffer(layout.total) != RET_OK) {
    return RET_ERROR;
  }
  auto *base = static_cast<uint8_t *>(device_buffer_);
  const uint64_t base_dev = allocator_->GetDeviceMemPtr(base);
  if (base_dev == 0) {
    MS_LOG(ERROR) << "CustomExtractFeatures buffer device pointer is null.";
    return RET_ERROR;
  }
  FillStringTables(base, base_dev, sources, layout);
  FillBlacklistTables(base, base_dev, layout);
  auto *label_data = reinterpret_cast<int32_t *>(label_output->MutableData());
  auto *weight_data = reinterpret_cast<float *>(weight_output->MutableData());
  const uint64_t label_dev = allocator_->GetDeviceMemPtr(label_data);
  if (label_dev == 0) {
    MS_LOG(ERROR) << "CustomExtractFeatures label device pointer is null.";
    return RET_ERROR;
  }
  const int ret = custom_extract_features_func(
    base_dev + layout.string_table, base_dev + layout.blacklist_table, label_dev, base_dev + layout.weight,
    base_dev + layout.string_lens, string_num, base_dev + layout.blacklist_lens, static_cast<int>(kBlacklistCount),
    core_mask_, static_cast<int>(kArmcDtype), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, ret=" << ret;
    return RET_ERROR;
  }
  ApplyCpuLabels(sources, label_data, &hash_scratch_);
  const auto *weight_int = reinterpret_cast<const int32_t *>(base + layout.weight);
  ConvertWeights(weight_int, weight_data, string_num);
  return RET_OK;
}

REG_KERNEL(kDSP, kObjectTypeString, PrimitiveType_CustomExtractFeatures,
           DSPKernelCreator<CustomExtractFeaturesDSPKernel>)
}  // namespace mindspore::kernel
