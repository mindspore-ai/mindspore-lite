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

#include "pipeline/lora_package.h"

#include <algorithm>
#include <cstdint>
#include <new>
#include <stdexcept>

#include "manifest/msl_format.h"
#include "manifest/msl_package_reader.h"
#include "manifest/strict_json.h"

namespace mslite_llm {

namespace {
constexpr size_t kLoraIdHexLen = 64;
}  // namespace

bool IsLoraId(const std::string &value) {
  return value.size() == kLoraIdHexLen && std::all_of(value.begin(), value.end(), [](char ch) {
           return (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
         });
}

namespace {

constexpr uint32_t kFloat16Bytes = 2;
constexpr uint64_t kDecimalBase = 10;
constexpr size_t kTensorFieldCount = 5;
constexpr size_t kShapeRank = 2;
constexpr size_t kMetaFieldCount = 6;

void SetError(std::string *error_message, const std::string &message) {
  if (error_message != nullptr) {
    *error_message = message;
  }
}

uint32_t DtypeWidth(const std::string &dtype, bool *ok) {
  *ok = true;
  if (dtype == "int8") {
    return 1;
  }
  if (dtype == "float16") {
    return kFloat16Bytes;
  }
  *ok = false;
  return 0;
}

bool MultiplySize(uint64_t *value, uint64_t factor) {
  if (factor != 0 && *value > (UINT64_MAX / factor)) {
    return false;
  }
  *value *= factor;
  return true;
}

bool ValidateEntries(const LoraPackage *package, std::string *error_message);

const json::JsonValue *Field(const json::JsonValue &object, const char *name) {
  if (!object.IsObject()) {
    return nullptr;
  }
  const auto it = object.object_value.find(name);
  return it == object.object_value.end() ? nullptr : &it->second;
}

bool StringField(const json::JsonValue &object, const char *name, std::string *out) {
  const auto *value = Field(object, name);
  if (value == nullptr || !value->IsString()) {
    return false;
  }
  *out = value->string_value;
  return true;
}

// Reads the verbatim digits of a number literal; the strict parser only
// produces tokens for unsigned integers.
bool UintValue(const json::JsonValue &value, uint64_t *out) {
  if (!value.IsNumber() || value.number_token.empty()) {
    return false;
  }
  uint64_t result = 0;
  for (char ch : value.number_token) {
    const uint64_t digit = static_cast<uint64_t>(ch - '0');
    if (ch < '0' || ch > '9' || result > (UINT64_MAX - digit) / kDecimalBase) {
      return false;
    }
    result = result * kDecimalBase + digit;
  }
  *out = result;
  return true;
}

bool UintField(const json::JsonValue &object, const char *name, uint64_t *out) {
  const auto *value = Field(object, name);
  return value != nullptr && UintValue(*value, out);
}

bool ParseTensor(const json::JsonValue &value, LoraTensorEntry *entry) {
  if (!value.IsObject() || value.object_value.size() != kTensorFieldCount ||
      !StringField(value, "name", &entry->name) || !StringField(value, "dtype", &entry->dtype) ||
      !UintField(value, "offset", &entry->offset) || !UintField(value, "size", &entry->size)) {
    return false;
  }
  const auto *shape = Field(value, "shape");
  if (shape == nullptr || !shape->IsArray() || shape->array_value.size() != kShapeRank) {
    return false;
  }
  for (const auto &dim : shape->array_value) {
    uint64_t n = 0;
    if (!UintValue(dim, &n) || n == 0 || n > static_cast<uint64_t>(INT32_MAX)) {
      return false;
    }
    entry->shape.push_back(static_cast<int32_t>(n));
  }
  return true;
}

bool ParseMeta(const std::string &content, LoraPackage *package, std::string *error_message) {
  json::JsonValue root;
  uint64_t rank = 0;
  uint64_t count = 0;
  if (!json::ParseStrictJson(content, &root, error_message) || !root.IsObject() ||
      root.object_value.size() != kMetaFieldCount || !StringField(root, "format_name", &package->format_name) ||
      !StringField(root, "format_version", &package->format_version) || !UintField(root, "rank", &rank) ||
      rank != static_cast<uint64_t>(kLoraEndToEndRank) || !UintField(root, "num_tensors", &count) ||
      !UintField(root, "total_bytes", &package->total_bytes) || package->total_bytes == 0) {
    SetError(error_message, "invalid LoRA metadata");
    return false;
  }
  const auto *tensors = Field(root, "tensors");
  if (tensors == nullptr || !tensors->IsArray() || tensors->array_value.empty() ||
      count != tensors->array_value.size()) {
    SetError(error_message, "invalid LoRA tensor count");
    return false;
  }
  package->rank = static_cast<int32_t>(rank);
  for (const auto &value : tensors->array_value) {
    LoraTensorEntry entry;
    if (!ParseTensor(value, &entry)) {
      SetError(error_message, "invalid LoRA tensor entry");
      return false;
    }
    package->tensors.push_back(std::move(entry));
  }
  return ValidateEntries(package, error_message);
}

bool ValidateEntries(const LoraPackage *package, std::string *error_message) {
  std::vector<std::string> names;
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (const auto &entry : package->tensors) {
    if (entry.name.empty() || entry.size == 0) {
      SetError(error_message, "LoRA tensor name or size is invalid");
      return false;
    }
    if (entry.offset % kLoraAlignment != 0) {
      SetError(error_message, "LoRA tensor " + entry.name + " is not 32-byte aligned");
      return false;
    }
    if (entry.offset > package->total_bytes || entry.size > package->total_bytes - entry.offset) {
      SetError(error_message, "LoRA tensor " + entry.name + " exceeds total_bytes");
      return false;
    }
    bool width_ok = false;
    const uint32_t width = DtypeWidth(entry.dtype, &width_ok);
    if (!width_ok) {
      SetError(error_message, "LoRA tensor " + entry.name + " has unsupported dtype " + entry.dtype);
      return false;
    }
    uint64_t expected = width;
    if (std::any_of(entry.shape.begin(), entry.shape.end(), [&expected](int32_t dim) {
          return dim <= 0 || !MultiplySize(&expected, static_cast<uint64_t>(dim));
        })) {
      SetError(error_message, "LoRA tensor " + entry.name + " has an invalid shape");
      return false;
    }
    if (expected != entry.size) {
      SetError(error_message, "LoRA tensor " + entry.name + " size does not match shape and dtype");
      return false;
    }
    names.push_back(entry.name);
    ranges.emplace_back(entry.offset, entry.offset + entry.size);
  }
  std::sort(names.begin(), names.end());
  if (std::adjacent_find(names.begin(), names.end()) != names.end()) {
    SetError(error_message, "LoRA meta contains duplicate tensor names");
    return false;
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t index = 1; index < ranges.size(); ++index) {
    if (ranges[index].first < ranges[index - 1].second) {
      SetError(error_message, "LoRA tensor ranges overlap");
      return false;
    }
  }
  return true;
}

// Reads the container-level identity every adapter must declare, plus the raw
// lora_meta.json bytes. The layout itself is validated separately so a caller
// that already validated identical bytes at Build can skip that work.
MSLlmStatus ReadLoraIdentity(const MslPackageReader &reader, LoraPackage &parsed, std::string *error_message) {
  if (!reader.GetKvString(msl_format::key::kPackageKind, &parsed.package_kind) ||
      parsed.package_kind != msl_format::package_kind::kLora) {
    SetError(error_message, "LoRA package.kind must be lora");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  std::string format_version;
  if (!reader.GetKvString(msl_format::key::kModelFormatVersion, &format_version) ||
      format_version != msl_format::kFormatVersionV10) {
    SetError(error_message, "LoRA package model.format_version must be 1.0");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (!reader.GetKvString(msl_format::key::kLoraId, &parsed.lora_id) || !IsLoraId(parsed.lora_id)) {
    SetError(error_message, "LoRA package lora_id is missing or invalid");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  const auto meta_status = reader.ReadEntry(kLoraMetaResourceName, &parsed.meta_bytes, error_message);
  if (meta_status != MSLLM_SUCCESS) {
    return meta_status;
  }
  if (parsed.meta_bytes.empty()) {
    SetError(error_message, "LoRA package is missing lora_meta.json");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  return MSLLM_SUCCESS;
}

// Parses lora_meta.json and checks the layout format. Populates `total_bytes`
// and the tensor table.
MSLlmStatus ValidateMetaLayout(LoraPackage &parsed, std::string *error_message) {
  const std::string content(parsed.meta_bytes.begin(), parsed.meta_bytes.end());
  if (!ParseMeta(content, &parsed, error_message)) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (parsed.format_name != kLoraPackageFormatName || parsed.format_version != kLoraLayoutFormatVersion) {
    SetError(error_message, "LoRA meta format_name/format_version is not mslite_lora/0.1");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus ValidateLoraWeights(const MslPackageReader &reader, const LoraPackage &parsed, std::string *error_message) {
  const auto *entry = reader.Lookup(kLoraWeightsResourceName);
  if (entry == nullptr) {
    SetError(error_message, "failed to read lora_weights.bin");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  uint64_t declared_bytes = 0;
  uint32_t declared_bytes32 = 0;
  bool has_declared_bytes = reader.GetKvUint64(msl_format::key::kLoraTotalBytes, &declared_bytes);
  if (!has_declared_bytes && reader.GetKvUint32(msl_format::key::kLoraTotalBytes, &declared_bytes32)) {
    declared_bytes = declared_bytes32;
    has_declared_bytes = true;
  }
  if (has_declared_bytes && declared_bytes != parsed.total_bytes) {
    SetError(error_message, "lora.total_bytes does not match embedded meta");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (entry->size != parsed.total_bytes) {
    SetError(error_message, "lora_weights.bin size does not match total_bytes");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  return MSLLM_SUCCESS;
}

// A LoRA package only binds to the base package it was exported for.
MSLlmStatus ValidateBaseBinding(const LoraPackage &parsed, const std::string &base_lora_id,
                                const std::vector<uint8_t> &base_meta, uint64_t base_total_bytes,
                                std::string *error_message) {
  if (base_lora_id.empty()) {
    SetError(error_message, "base package is missing lora_id");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (parsed.lora_id != base_lora_id) {
    SetError(error_message, "base and LoRA lora_id do not match");
    return MSLLM_ERROR_MISMATCHED_LORA;
  }
  if (base_meta.empty()) {
    SetError(error_message, "base package is missing lora_meta.json");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (base_total_bytes != 0 && parsed.total_bytes != base_total_bytes) {
    SetError(error_message, "LoRA weight length does not match the base omc input");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (parsed.meta_bytes != base_meta) {
    SetError(error_message, "base and LoRA metadata do not match");
    return MSLLM_ERROR_MODEL_LOAD;
  }
  return MSLLM_SUCCESS;
}

}  // namespace

bool ValidateLoraBaseMetadata(const std::vector<uint8_t> &meta, uint64_t expected_bytes, std::string *error_message) {
  LoraPackage parsed;
  const std::string content(meta.begin(), meta.end());
  if (!ParseMeta(content, &parsed, error_message)) {
    return false;
  }
  if (parsed.format_name != kLoraPackageFormatName || parsed.format_version != kLoraLayoutFormatVersion) {
    SetError(error_message, "invalid LoRA meta format/version");
    return false;
  }
  if (parsed.total_bytes != expected_bytes) {
    SetError(error_message, "lora.total_bytes does not match embedded meta");
    return false;
  }
  return true;
}

namespace {

MSLlmStatus LoadLoraPackageImpl(const std::string &package_path, const LoraBaseBinding &base, bool base_meta_validated,
                                LoraPackage *package, std::string *error_message) try {
  static const std::vector<uint8_t> kNoBaseMeta;
  const std::vector<uint8_t> &base_meta = base.meta != nullptr ? *base.meta : kNoBaseMeta;
  const uint64_t base_total_bytes = base.total_bytes;
  if (package == nullptr || package_path.empty()) {
    SetError(error_message, "LoRA package path is empty");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  MslPackageReader reader;
  std::string open_error;
  if (!reader.OpenForRead(package_path, &open_error)) {
    if (reader.OpenStatus() == MSLLM_ERROR_OOM) {
      return MSLLM_ERROR_OOM;
    }
    SetError(error_message, open_error.empty() ? "failed to open LoRA .msl" : open_error);
    return reader.OpenStatus();
  }
  if (reader.container_version() != msl_format::kVersion) {
    SetError(error_message, "LoRA package container version must be 1");
    return MSLLM_ERROR_MODEL_LOAD;
  }

  LoraPackage parsed;
  parsed.package_path = package_path;
  auto status = ReadLoraIdentity(reader, parsed, error_message);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  // A byte-identical meta means the adapter declares exactly the layout the
  // base package validated at Build; trust it and skip the JSON parse and the
  // range checks. Any other meta falls back to full validation.
  const bool reuse_base_layout =
    base_meta_validated && base_total_bytes != 0 && !base_meta.empty() && parsed.meta_bytes == base_meta;
  if (reuse_base_layout) {
    parsed.total_bytes = base_total_bytes;
  } else {
    status = ValidateMetaLayout(parsed, error_message);
    if (status != MSLLM_SUCCESS) {
      return status;
    }
  }
  status = ValidateLoraWeights(reader, parsed, error_message);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  status = ValidateBaseBinding(parsed, base.lora_id, base_meta, base_total_bytes, error_message);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  // Small adapters are staged whole so the write into every graph is atomic;
  // larger ones are streamed from the package by Pipeline::SetLora.
  if (parsed.total_bytes <= kLoraStreamThresholdBytes) {
    status = reader.ReadEntry(kLoraWeightsResourceName, &parsed.weights, error_message);
    if (status != MSLLM_SUCCESS) {
      return status;
    }
  }
  *package = std::move(parsed);
  return MSLLM_SUCCESS;
} catch (const std::bad_alloc &) {
  return MSLLM_ERROR_OOM;
} catch (const std::length_error &) {
  return MSLLM_ERROR_MODEL_LOAD;
}

}  // namespace

MSLlmStatus LoadLoraPackage(const std::string &package_path, const LoraBaseBinding &base, LoraPackage *package,
                            std::string *error_message) {
  return LoadLoraPackageImpl(package_path, base, false, package, error_message);
}

MSLlmStatus LoadLoraPackageTrustedBase(const std::string &package_path, const LoraBaseBinding &base,
                                       LoraPackage *package, std::string *error_message) {
  return LoadLoraPackageImpl(package_path, base, true, package, error_message);
}

}  // namespace mslite_llm
