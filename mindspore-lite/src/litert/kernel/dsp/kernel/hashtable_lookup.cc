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

#include "src/litert/kernel/dsp/kernel/hashtable_lookup.h"
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::lite::StringPack;
using mindspore::schema::PrimitiveType_HashtableLookup;

namespace mindspore::kernel {

namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kKeysIdx = 1;
constexpr size_t kValuesIdx = 2;
constexpr size_t kOutputIdx = 0;
constexpr size_t kHitsIdx = 1;
// FT04 runs 64-bit device pointers, FT78 runs 32-bit ones (see armc_lib/utils/utils.h).
#if defined(SUPPORT_FT04) && defined(SUPPORT_FT78)
#error "hashtable_lookup: SUPPORT_FT04 and SUPPORT_FT78 must not be defined together"
#endif
#ifdef SUPPORT_FT78
constexpr size_t kPtrBytes = sizeof(uint32_t);
#else
constexpr size_t kPtrBytes = sizeof(uint64_t);
#endif
constexpr uint8_t kHitFlag = 1;
constexpr char kEmptyString[] = "";

void StoreDevicePtr(void *table, size_t index, uint64_t ptr) {
  std::memcpy(static_cast<char *>(table) + index * kPtrBytes, &ptr, kPtrBytes);
}

uint64_t LoadDevicePtr(const void *table, size_t index) {
  uint64_t ptr = 0;
  std::memcpy(&ptr, static_cast<const char *>(table) + index * kPtrBytes, kPtrBytes);
  return ptr;
}
}  // namespace

HashtableLookupDSPKernel::~HashtableLookupDSPKernel() { FreeBuffers(); }

void HashtableLookupDSPKernel::FreeBuffers() {
  if (allocator_ != nullptr) {
    if (string_buffer_ != nullptr) {
      allocator_->Free(string_buffer_);
    }
    if (value_table_buffer_ != nullptr) {
      allocator_->Free(value_table_buffer_);
    }
    if (out_table_buffer_ != nullptr) {
      allocator_->Free(out_table_buffer_);
    }
  }
  string_buffer_ = nullptr;
  string_buffer_size_ = 0;
  value_table_buffer_ = nullptr;
  value_table_size_ = 0;
  out_table_buffer_ = nullptr;
  out_table_size_ = 0;
}

int HashtableLookupDSPKernel::CheckSpecs() { return CheckContract(false); }

// CheckSpecs is skipped by the scheduler while the output shape still holds -1, and dtype checks
// cannot be deferred to the device: ParseTensorBuffer reads the values tensor as a string layout, so
// a wrong dtype here would index it at the wrong width.
int HashtableLookupDSPKernel::CheckRunPreconditions() { return CheckContract(true); }

int HashtableLookupDSPKernel::CheckContract(bool require_data) {
  const int operands = CheckOperands(require_data);
  if (operands != RET_OK) {
    return operands;
  }
  const int dtypes = CheckDtypes();
  if (dtypes != RET_OK) {
    return dtypes;
  }
  const int counts = CheckElementCounts();
  if (counts != RET_OK) {
    return counts;
  }
  // When the key table is already materialized at scheduling time, reject a table the device's binary
  // search cannot read so the scheduler falls back to the CPU kernel.
  if (in_tensors_[kKeysIdx]->data() != nullptr) {
    return CheckKeysSorted();
  }
  return RET_OK;
}

int HashtableLookupDSPKernel::CheckOperands(bool require_data) const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_3 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_2) {
    MS_LOG(ERROR) << "hashtable_lookup expects 3 inputs and 2 outputs.";
    return RET_ERROR;
  }
  const bool has_null = in_tensors_[kInputIdx] == nullptr || in_tensors_[kKeysIdx] == nullptr ||
                        in_tensors_[kValuesIdx] == nullptr || out_tensors_[kOutputIdx] == nullptr ||
                        out_tensors_[kHitsIdx] == nullptr;
  if (has_null) {
    MS_LOG(ERROR) << "hashtable_lookup tensor is null.";
    return RET_ERROR;
  }
  if (!require_data) {
    return RET_OK;
  }
  const bool missing_data = in_tensors_[kInputIdx]->data() == nullptr || in_tensors_[kKeysIdx]->data() == nullptr ||
                            in_tensors_[kValuesIdx]->data() == nullptr || out_tensors_[kOutputIdx]->data() == nullptr ||
                            out_tensors_[kHitsIdx]->data() == nullptr;
  if (missing_data) {
    MS_LOG(ERROR) << "hashtable_lookup tensor data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int HashtableLookupDSPKernel::CheckDtypes() const {
  if (in_tensors_[kInputIdx]->data_type() != kNumberTypeInt32 ||
      in_tensors_[kKeysIdx]->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "hashtable_lookup input and keys must be int32.";
    return RET_ERROR;
  }
  if (in_tensors_[kValuesIdx]->data_type() != kObjectTypeString ||
      out_tensors_[kOutputIdx]->data_type() != kObjectTypeString) {
    MS_LOG(ERROR) << "hashtable_lookup values and output must be string tensors.";
    return RET_ERROR;
  }
  if (out_tensors_[kHitsIdx]->data_type() != kNumberTypeUInt8) {
    MS_LOG(ERROR) << "hashtable_lookup hits must be uint8.";
    return RET_ERROR;
  }
  return RET_OK;
}

int HashtableLookupDSPKernel::CheckElementCounts() const {
  const auto input_elems = in_tensors_[kInputIdx]->ElementsNum();
  const auto hits_elems = out_tensors_[kHitsIdx]->ElementsNum();
  const auto max_entries = static_cast<int64_t>(MAX_MALLOC_SIZE / static_cast<int64_t>(kPtrBytes));
  if (input_elems <= 0 || input_elems > INT_MAX || input_elems > max_entries || hits_elems != input_elems) {
    MS_LOG(ERROR) << "hashtable_lookup input/hits element count invalid: in=" << input_elems << " hits=" << hits_elems;
    return RET_ERROR;
  }
  const auto *keys = in_tensors_[kKeysIdx];
  if (keys->ElementsNum() <= 0 || keys->ElementsNum() > INT_MAX || keys->ElementsNum() > max_entries) {
    MS_LOG(ERROR) << "hashtable_lookup keys element count invalid: " << keys->ElementsNum();
    return RET_ERROR;
  }
  const auto *values = in_tensors_[kValuesIdx];
  if (values->data() != nullptr && lite::GetStringCount(values->data()) != keys->ElementsNum()) {
    MS_LOG(ERROR) << "hashtable_lookup values string count does not match keys.";
    return RET_ERROR;
  }
  return RET_OK;
}

int HashtableLookupDSPKernel::CheckKeysSorted() const {
  const auto *keys = in_tensors_[kKeysIdx];
  const auto *key_data = reinterpret_cast<const int32_t *>(keys->data());
  const auto num_keys = static_cast<size_t>(keys->ElementsNum());
  for (size_t i = 1; i < num_keys; ++i) {
    if (key_data[i - 1] >= key_data[i]) {
      MS_LOG(ERROR) << "hashtable_lookup keys must be sorted strictly ascending at index " << i;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int HashtableLookupDSPKernel::EnsureBuffer(void **buffer, size_t *capacity, size_t required) {
  if (buffer == nullptr || capacity == nullptr) {
    return RET_ERROR;
  }
  if (required == 0 || (*buffer != nullptr && *capacity >= required)) {
    return RET_OK;
  }
  if (*buffer != nullptr) {
    allocator_->Free(*buffer);
    *buffer = nullptr;
    *capacity = 0;
  }
  if (required > static_cast<size_t>(MAX_MALLOC_SIZE)) {
    MS_LOG(ERROR) << "hashtable_lookup buffer too large: " << required;
    return RET_ERROR;
  }
  *buffer = allocator_->Malloc(required);
  if (*buffer == nullptr) {
    MS_LOG(ERROR) << "hashtable_lookup allocate device buffer failed, size=" << required;
    return RET_ERROR;
  }
  *capacity = required;
  return RET_OK;
}

int HashtableLookupDSPKernel::EnsureBuffers(size_t string_bytes, size_t num_keys, size_t input_len) {
  if (EnsureBuffer(&string_buffer_, &string_buffer_size_, string_bytes) != RET_OK ||
      EnsureBuffer(&value_table_buffer_, &value_table_size_, num_keys * kPtrBytes) != RET_OK ||
      EnsureBuffer(&out_table_buffer_, &out_table_size_, input_len * kPtrBytes) != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

int HashtableLookupDSPKernel::StageValues(const std::vector<StringPack> &sources, Staging *staging) const {
  staging->values = sources;
  staging->offsets.assign(sources.size(), 0);
  staging->by_pointer.clear();
  staging->bytes = 0;
  for (size_t i = 0; i < sources.size(); ++i) {
    if (sources[i].len <= 0) {
      continue;
    }
    const auto length = static_cast<size_t>(sources[i].len);
    if (length > static_cast<size_t>(MAX_MALLOC_SIZE) - staging->bytes) {
      MS_LOG(ERROR) << "hashtable_lookup staged strings too large.";
      return RET_ERROR;
    }
    staging->offsets[i] = staging->bytes;
    staging->bytes += length;
  }
  return RET_OK;
}

// Copies the value strings into device memory and builds the table of device pointers the device
// kernel indexes, plus the reverse pointer->key map CollectOutput uses to decode the results.
int HashtableLookupDSPKernel::PrepareStaging(Staging *staging) {
  auto *input = in_tensors_[kInputIdx];
  auto *keys = in_tensors_[kKeysIdx];
  auto *values = in_tensors_[kValuesIdx];
  const size_t input_len = static_cast<size_t>(input->ElementsNum());
  const size_t num_keys = static_cast<size_t>(keys->ElementsNum());
  const std::vector<StringPack> sources = lite::ParseTensorBuffer(values);
  if (sources.size() != num_keys) {
    MS_LOG(ERROR) << "hashtable_lookup values string count " << sources.size() << " does not match keys " << num_keys;
    return RET_ERROR;
  }
  if (StageValues(sources, staging) != RET_OK || EnsureBuffers(staging->bytes, num_keys, input_len) != RET_OK) {
    return RET_ERROR;
  }
  const uint64_t string_base = string_buffer_ == nullptr ? 0 : allocator_->GetDeviceMemPtr(string_buffer_);
  if (string_buffer_ != nullptr && string_base == 0) {
    MS_LOG(ERROR) << "HashtableLookupDSPKernel string buffer device ptr is null.";
    return RET_ERROR;
  }
  if (staging->bytes > 0) {
    auto *dst = static_cast<char *>(string_buffer_);
    for (size_t i = 0; i < num_keys; ++i) {
      if (sources[i].len > 0) {
        std::memcpy(dst + staging->offsets[i], sources[i].data, static_cast<size_t>(sources[i].len));
      }
    }
  }
  std::memset(value_table_buffer_, 0, num_keys * kPtrBytes);
  staging->by_pointer.reserve(num_keys);
  for (size_t i = 0; i < num_keys; ++i) {
    if (sources[i].len <= 0) {
      continue;
    }
    const uint64_t ptr = string_base + staging->offsets[i];
    if (string_base == 0 || ptr < string_base) {
      MS_LOG(ERROR) << "hashtable_lookup value pointer is invalid.";
      return RET_ERROR;
    }
    StoreDevicePtr(value_table_buffer_, i, ptr);
    staging->by_pointer[ptr] = i;
  }
  return RET_OK;
}

int HashtableLookupDSPKernel::InvokeDevice() {
  auto *input = in_tensors_[kInputIdx];
  auto *keys = in_tensors_[kKeysIdx];
  auto *hits = out_tensors_[kHitsIdx];
  const size_t input_len = static_cast<size_t>(input->ElementsNum());
  const size_t num_keys = static_cast<size_t>(keys->ElementsNum());
  std::memset(out_table_buffer_, 0, input_len * kPtrBytes);
  const uint64_t input_ptr = allocator_->GetDeviceMemPtr(input->data());
  const uint64_t keys_ptr = allocator_->GetDeviceMemPtr(keys->data());
  const uint64_t value_table_ptr = allocator_->GetDeviceMemPtr(value_table_buffer_);
  const uint64_t out_table_ptr = allocator_->GetDeviceMemPtr(out_table_buffer_);
  const uint64_t hits_ptr = allocator_->GetDeviceMemPtr(hits->data());
  if (input_ptr == 0 || keys_ptr == 0 || value_table_ptr == 0 || out_table_ptr == 0 || hits_ptr == 0) {
    MS_LOG(ERROR) << "HashtableLookupDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = hashtable_lookup_func(input_ptr, keys_ptr, value_table_ptr, static_cast<int>(num_keys), out_table_ptr,
                                  hits_ptr, static_cast<int>(input_len), core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

int HashtableLookupDSPKernel::CollectOutput(const Staging &staging) {
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto *hits = out_tensors_[kHitsIdx];
  const size_t input_len = static_cast<size_t>(input->ElementsNum());
  const auto *hit_data = reinterpret_cast<const uint8_t *>(hits->data());
  std::vector<StringPack> result(input_len, StringPack{0, kEmptyString});
  for (size_t i = 0; i < input_len; ++i) {
    const uint64_t out_ptr = LoadDevicePtr(out_table_buffer_, i);
    if (hit_data[i] != kHitFlag || out_ptr == 0) {
      continue;
    }
    const auto found = staging.by_pointer.find(out_ptr);
    if (found == staging.by_pointer.end()) {
      MS_LOG(ERROR) << "hashtable_lookup device returned an unknown string pointer: " << out_ptr;
      return RET_ERROR;
    }
    const size_t j = found->second;
    result[i] = StringPack{staging.values[j].len, static_cast<const char *>(string_buffer_) + staging.offsets[j]};
  }
  if (lite::WriteStringsToTensor(output, result) != RET_OK) {
    MS_LOG(ERROR) << "hashtable_lookup write output strings failed.";
    return RET_ERROR;
  }
  output->ResetRefCount();
  return RET_OK;
}

int HashtableLookupDSPKernel::Prepare() { return RET_OK; }

int HashtableLookupDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "HashtableLookupDSPKernel allocator is null.";
    return RET_ERROR;
  }
  Staging staging;
  if (PrepareStaging(&staging) != RET_OK || InvokeDevice() != RET_OK || CollectOutput(staging) != RET_OK) {
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_HashtableLookup, DSPKernelCreator<HashtableLookupDSPKernel>)
}  // namespace mindspore::kernel
