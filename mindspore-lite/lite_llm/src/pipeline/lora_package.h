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
#ifndef LITE_LLM_SRC_PIPELINE_LORA_PACKAGE_H
#define LITE_LLM_SRC_PIPELINE_LORA_PACKAGE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../llm_types_internal.h"

namespace mslite_llm {

/// End-to-end LoRA rank the runtime layout is compiled for.
inline constexpr int32_t kLoraEndToEndRank = 16;
inline constexpr int32_t kLoraGroupSize = 32;
/// Every lora_weights.bin tensor starts at a multiple of this many bytes.
inline constexpr size_t kLoraAlignment = 32;
/// Adapters at or below this size are staged whole before writing (so the
/// write into every graph is atomic); larger ones are streamed in
/// kLoraStreamChunkBytes pieces to cap peak memory.
inline constexpr uint64_t kLoraStreamThresholdBytes = 64ULL * 1024 * 1024;
inline constexpr size_t kLoraStreamChunkBytes = 4ULL * 1024 * 1024;
/// Graph input slot the adapter weights are fed to.
inline constexpr char kLoraWeightsInputName[] = "lora_weights";
/// `format_name` / `format_version` of the lora_meta.json layout contract
/// (the LoRA protocol's own version, independent of the .msl format version).
inline constexpr char kLoraPackageFormatName[] = "mslite_lora";
inline constexpr char kLoraLayoutFormatVersion[] = "0.1";
inline constexpr char kLoraMetaResourceName[] = "lora_meta.json";
inline constexpr char kLoraWeightsResourceName[] = "lora_weights.bin";

struct LoraTensorEntry {
  std::string name;
  std::vector<int32_t> shape;
  std::string dtype;
  uint64_t offset = 0;
  uint64_t size = 0;
};

/// A validated LoRA adapter package: the layout meta plus the weight bytes.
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

/// The base package an adapter binds to: the LoRA identity the base declares,
/// its validated meta bytes (borrowed, must outlive the load call), and the
/// lora_weights input length the base graph expects (0 when unknown).
struct LoraBaseBinding {
  std::string lora_id;
  const std::vector<uint8_t> *meta = nullptr;
  uint64_t total_bytes = 0;
};

/// Whether \p value is a 64-character lowercase hexadecimal LoRA identity.
bool IsLoraId(const std::string &value);

/// Validate a single-file .msl LoRA adapter package against the base model
/// before its weights are bound.
MSLlmStatus LoadLoraPackage(const std::string &package_path, const LoraBaseBinding &base, LoraPackage *package,
                            std::string *error_message);

/// Same contract as LoadLoraPackage, for a caller that has already validated
/// `base.meta` verbatim at Build time (the engine validates it against
/// `base.total_bytes` when a model is built). When the adapter's meta bytes are
/// identical to `base.meta`, the layout is known to be valid, so its JSON is not
/// re-parsed and its tensor ranges are not re-checked: only the container
/// identity, the declared weight length, and the binding are verified. The
/// returned package then has no parsed tensors, but `total_bytes` is authoritative.
MSLlmStatus LoadLoraPackageTrustedBase(const std::string &package_path, const LoraBaseBinding &base,
                                       LoraPackage *package, std::string *error_message);

/// Validate the lora_meta.json embedded in a base package and check that its
/// `total_bytes` equals `expected_bytes`.
bool ValidateLoraBaseMetadata(const std::vector<uint8_t> &meta, uint64_t expected_bytes, std::string *error_message);

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_PIPELINE_LORA_PACKAGE_H
