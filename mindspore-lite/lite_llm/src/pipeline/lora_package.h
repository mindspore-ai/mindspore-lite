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
#ifndef MSLLM_PIPELINE_LORA_PACKAGE_H
#define MSLLM_PIPELINE_LORA_PACKAGE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../llm_types_internal.h"
#include "manifest/model_manifest.h"

namespace mslite_llm {

inline constexpr int32_t kLoraEndToEndRank = 16;
inline constexpr int32_t kLoraGroupSize = 32;
inline constexpr size_t kLoraAlignment = 32;
inline constexpr char kLoraWeightsInputName[] = "lora_weights";
inline constexpr char kLoraPackageFormatName[] = "mslite_lora";
inline constexpr char kLoraLayoutFormatVersion[] = "0.1";
inline constexpr char kPackageKindBase[] = "base_model";
inline constexpr char kPackageKindLora[] = "lora";
inline constexpr char kLoraMetaResourceName[] = "lora_meta.json";
inline constexpr char kLoraWeightsResourceName[] = "lora_weights.bin";

struct LoraTensorEntry {
  std::string name;
  std::vector<int32_t> shape;
  std::string dtype;
  uint64_t offset = 0;
  uint64_t size = 0;
};

struct LoraPackage {
  std::string package_path;
  std::string package_kind;
  std::string format_name;
  std::string format_version;
  std::string lora_id;
  uint64_t total_bytes = 0;
  int32_t rank = 0;
  std::vector<LoraTensorEntry> tensors;
  std::vector<uint8_t> meta_bytes;
  std::vector<uint8_t> weights;
};

/// Validate a single-file .msl against the base layout before copying its weights.
MSLlmStatus LoadLoraPackage(const std::string &package_path, const std::string &base_lora_id,
                            const std::vector<uint8_t> &base_meta, uint64_t base_total_bytes, LoraPackage *package,
                            std::string *error_message);

bool ValidateLoraBaseMetadata(const std::vector<uint8_t> &meta, uint64_t expected_bytes, std::string *error_message);

}  // namespace mslite_llm

#endif  // MSLLM_PIPELINE_LORA_PACKAGE_H
