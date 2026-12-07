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
#ifndef MSLLM_MODEL_MANIFEST_H
#define MSLLM_MODEL_MANIFEST_H

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../llm_types_internal.h"
#include "manifest/msl_package_reader.h"

namespace mslite_llm {
struct JsonValue {
  enum class Type { kNull, kBool, kNumber, kString, kArray, kObject };
  Type type = Type::kNull;
  bool bool_value = false;
  double number_value = 0.0;
  std::string number_token;
  std::string string_value;
  std::vector<JsonValue> array_value;
  std::map<std::string, JsonValue> object_value;
  bool IsObject() const { return type == Type::kObject; }
  bool IsArray() const { return type == Type::kArray; }
  bool IsString() const { return type == Type::kString; }
  bool IsNumber() const { return type == Type::kNumber; }
  bool IsBool() const { return type == Type::kBool; }
};

bool ParseStrictJson(const std::string &content, JsonValue *value, std::string *error);

inline constexpr char kQ4_0WeightLayout[] = "q4_0_nzf_compact_phase4";

struct LiteRtDecodeVariant {
  int32_t past_len = -1;
  std::string path;
};

struct LiteRtManifest {
  bool present = false;
  MSLlmDType precision = MSLLM_DTYPE_FLOAT32;

  bool has_prefill = false;
  std::string prefill_path;
  int32_t prefill_seq_len = -1;

  bool has_decode = false;
  std::string decode_path;
  bool decode_dynamic_past_len = false;
  int32_t decode_past_len = -1;
  int32_t decode_max_past_len = -1;
  std::vector<LiteRtDecodeVariant> decode_variants;
  // Dual-graph multimodal packages: the vision tower graph and its external
  // weight blob (present only when the package carries litert.vision.* keys).
  bool has_vision = false;
  std::string vision_path;
  std::string vision_weight_path;
};

struct ModelArchitecture {
  std::string name;
  int32_t num_layers = 0;
  int32_t hidden_size = 0;
  int32_t intermediate_size = 0;
  int32_t num_heads = 0;
  int32_t num_kv_heads = 0;
  int32_t head_dim = 0;
  int32_t vocab_size = 0;
  int32_t max_position_embeddings = 0;
  float rope_theta = 10000.0f;
  float norm_eps = 1e-6f;
  int32_t tie_word_embeddings = 0;
  // Deepstack inputs on the embedding-task text graph (0 for generation models).
  int32_t num_deepstack = 0;
  // Interleaved MRoPE section split [t, h, w] of the head half-dimension.
  // Qwen3-VL family default; the rotary layout itself is always interleaved.
  int32_t mrope_section[3] = {24, 20, 20};
  bool present = false;

  bool IsComplete() const;
};

/// Vision tower contract for multimodal embedding packages (all fields have
/// Qwen3-VL family defaults; ``present`` is set once any arch.vision.* key is
/// read from the package KV).
struct VisionConfig {
  bool present = false;
  int32_t image_size = 448;  // input height in pixels (square H when width=0)
  int32_t image_width = 0;   // input width in pixels (0 = square, = image_size)
  int32_t patch_size = 16;
  int32_t temporal_patch_size = 2;  // frames stacked per patch (tp)
  int32_t spatial_merge_size = 2;   // 2×2 patch merge before the LLM
  int32_t in_channels = 3;
  int32_t image_token_id = 151655;         // <|image_pad|>
  int32_t vision_start_token_id = 151652;  // <|vision_start|>
  int32_t vision_end_token_id = 151653;    // <|vision_end|>

  /// Effective input width (square fallback keeps legacy packages working).
  int32_t Width() const { return image_width > 0 ? image_width : image_size; }
  /// Merged-grid rows: image height / patch_size / spatial_merge_size.
  int32_t GridH() const { return image_size / patch_size / spatial_merge_size; }
  /// Merged-grid columns: image width / patch_size / spatial_merge_size.
  int32_t GridW() const { return Width() / patch_size / spatial_merge_size; }
  /// Merged-grid token count consumed by one image (grid_h × grid_w).
  int32_t ImageTokenCount() const {
    const int32_t gh = GridH();
    const int32_t gw = GridW();
    return (gh > 0 && gw > 0) ? gh * gw : 0;
  }
};

struct GenerationPolicy {
  bool present = false;
  std::vector<int32_t> stop_token_ids;
  std::vector<int32_t> suppress_token_ids;
};

struct ModelManifestAssets {
  bool present = false;
  std::string tokenizer;
  std::string embedding;
  std::string embedding_fp16;
  std::string rope_sin;
  std::string rope_cos;
  std::string attention_mask;
};

// S16S4 stores FP16 effective group scales.
enum class EmbeddingFormat { kUnknown, kW4A16, kS16S4, kFP16 };

inline bool IsS16S4Embedding(EmbeddingFormat format) { return format == EmbeddingFormat::kS16S4; }

/// LoRA graph configuration from the manifest's top-level ``lora`` section.
struct LoraConfig {
  bool present = false;
  std::string input_name;
  uint64_t total_bytes = 0;
  int32_t rank = 0;
  int32_t group_size = 0;
};

/// NNRT (Kirin NPU) runtime parameters carried by the manifest ``npu`` section.
/// These are fixed at export time (max_length/chunk_size are encoded in the
/// .omc gear shapes) and consumed by NNRTBackend::BuildNnrtConfig.
struct NpuConfig {
  bool present = false;
  int32_t max_length = 0;          // max sequence length (must be a multiple of chunk_size)
  int32_t chunk_size = 0;          // prefill chunk size (prefill gear seq length)
  bool embedding_quant = false;    // W4A8/W4A16 int4-packed embedding weight
  bool backend_sampling = false;   // fused in-graph MsSample emits token_id
  int32_t scale_gp_size = 32;      // embedding quant group size
  std::string q4_0_weight_layout;  // quantized models require kQ4_0WeightLayout
  EmbeddingFormat embedding_format = EmbeddingFormat::kFP16;
  bool skip_lmhead = false;  // graph carries the skip_lmhead scalar (input 7 for W4A16, 8 for S16S4);
                             // requires quantized embedding_format, see ValidateSkipLmheadSupport
  // Optional directory containing SubGraph_0.weight produced by omg
  // --save_weights_as_external_data. Empty means weights are embedded.
  std::string om_weight_dir;
};

struct ModelManifest {
  std::string model_name;
  std::string version;
  std::string format_version;
  std::string package_kind;
  std::string lora_id;
  MSLlmDType dtype = MSLLM_DTYPE_FLOAT32;
  // Task contract: "generation" (default when the key is absent) or "embedding".
  std::string task = "generation";

  // Default system instruction for embedding inputs.
  std::string embedding_instruction;
  ModelArchitecture architecture;
  VisionConfig vision;
  GenerationPolicy generation;
  LiteRtManifest litert;
  ModelManifestAssets assets;
  NpuConfig npu;
  LoraConfig lora;

  bool IsEmbeddingTask() const { return task == "embedding"; }
  bool RequiresLora() const { return lora.present; }
};

bool ParseDTypeName(const std::string &raw, MSLlmDType *out);
MSLlmStatus LoadModelManifest(const std::string &manifest_path, ModelManifest *manifest,
                              std::string *error_message = nullptr);

/// Parse a manifest from an in-memory JSON string (used by the single-file .msl
/// reader).
MSLlmStatus ParseManifest(const std::string &content, ModelManifest *manifest, std::string *error_message = nullptr);

/// Build a manifest from the KV metadata of a single-file .msl (v1).
/// Unknown KV keys are skipped; missing optional keys keep defaults.
MSLlmStatus BuildModelManifestFromKv(const MslPackageReader &reader, ModelManifest *manifest,
                                     std::string *error_message = nullptr);

// ─── Resource Descriptor and Loader ─────────────────────────────────────────

struct ModelResources {
  std::string package_root;
  // Single-file .msl reader (nullptr when loaded from a directory package).
  std::shared_ptr<MslPackageReader> package_reader;
  bool single_file = false;
  // LiteRT graph paths (relative to package_root)
  std::string prefill_path;
  std::string decode_path;
  std::vector<LiteRtDecodeVariant> decode_variants;
  // Assets (relative to package_root)
  std::string tokenizer_path;
  std::string embedding_path;
  std::string embedding_fp16_path;
  std::string rope_sin_path;
  std::string rope_cos_path;
  std::string attention_mask_path;
  // Resolved filesystem directory in directory mode, or the declared
  // extraction directory name in a single-file package.
  std::string om_weight_dir;
  // Dual-graph multimodal packages: vision tower .omc entry/path and external
  // weight entry (empty when the package has no vision graph).
  std::string vision_path;
  std::string vision_weight_path;
};

/// Validate that \p candidate is a relative path strictly inside \p
/// package_root (no absolute paths, no ".." traversal, no colon-based drive
/// escapes).
bool IsPackageRelativePath(const std::string &path);

/// Resolve \p candidate against \p package_root and verify it is a canonical
/// child of the package root.  Returns the resolved path on success.
bool ResolvePackagePath(const std::string &package_root, const std::string &candidate, std::string *resolved);

/// Load and validate all model resources from a directory .msl package.
/// Reads manifest.json and resolves every declared path against the package
/// root.  For NPU backends (require_npu_assets=true) the loader enforces that
/// prefill, decode, graph_io and tokenizer paths are present and valid.
MSLlmStatus LoadModelResources(const std::string &package_root, ModelResources *resources, MSLlmBackendType backend,
                               std::string *error_message = nullptr);

/// Load resources from a single-file .msl (mspacker) container.  Reads
/// manifest.json from the entry table and resolves every declared asset by
/// entry name; ``resources->package_reader`` is set for offset-based loading.
MSLlmStatus LoadModelResourcesFromSingleFile(const std::string &msl_path, ModelResources *resources,
                                             MSLlmBackendType backend, std::string *error_message = nullptr);

}  // namespace mslite_llm

#endif
