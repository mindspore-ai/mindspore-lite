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
#ifndef MSLLM_NNRT_CONFIG_H
#define MSLLM_NNRT_CONFIG_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "manifest/model_manifest.h"
#include "manifest/msl_package_reader.h"

namespace mslite {
namespace backend {
namespace nnrt {
using ::mslite_llm::EmbeddingFormat;
using ::mslite_llm::MslPackageReader;

/// @brief Configuration subset extracted from ModelManifest + BackendConfig
/// that the NNRT executor needs.  Mirrors the PR 1059 NnrtConfig fields
/// actually consumed by the NNRT graph/executor path.
struct NnrtConfig {
  // ── Model architecture (from manifest.architecture) ──────────────────
  std::string architecture_name;
  int32_t num_layers = 0;
  int32_t hidden_size = 0;
  int32_t num_key_value_heads = 0;
  int32_t head_dim = 0;
  int32_t vocab_size = 0;  // tokenizer vocab (<= model_vocab)
  int32_t max_position_embeddings = 0;
  int32_t max_length = 0;

  // ── Task contract (from manifest.task) ───────────────────────────────
  // "embedding": no in-graph lm_head, K num_deepstack dense inputs after
  // attention_mask, output 0 is the pooled hidden row; prefill gears only.
  std::string task = "generation";
  int32_t num_deepstack = 0;
  std::vector<std::string> auxiliary_input_names;
  // Interleaved MRoPE section split [t, h, w] of the head half-dimension.
  int32_t mrope_section[3] = {24, 20, 20};

  // ── Vision tower (dual-graph multimodal packages; optional) ───────────
  // Grid geometry (drives the position table and the pixel_values shape) and
  // the special token ids of the multimodal prompt format.
  bool has_vision = false;
  int32_t vision_image_size = 448;
  int32_t vision_image_width = 0;  // 0 = square (image_size both sides)
  int32_t vision_patch_size = 16;
  int32_t vision_temporal_patch_size = 2;
  int32_t vision_spatial_merge_size = 2;
  int32_t vision_in_channels = 3;

  // ── Graph paths (from ModelResources) ────────────────────────────────
  std::string prefill_path;        // .omc prefill graph
  std::string decode_path;         // .omc decode graph
  std::string vision_path;         // .omc vision tower graph (dual-graph packages)
  std::string vision_weight_path;  // vision external weight entry/path

  // ── Asset paths (from ModelResources) ────────────────────────────────
  std::string embedding_path;
  std::string embedding_fp16_path;
  std::string rope_sin_path;
  std::string rope_cos_path;
  std::string attention_mask_path;

  // ── NNRT-specific ────────────────────────────────────────────────────
  size_t device_id = 0;
  int32_t chunk_size = 0;          // prefill chunk size (0 = full prompt)
  bool embedding_quant = false;    // W4A16 int4-packed embedding
  int32_t scale_gp_size = 32;      // W4A16 quant group size
  std::string q4_0_weight_layout;  // quantized models require compact phase4 NZF
  EmbeddingFormat embedding_format = EmbeddingFormat::kFP16;
  bool skip_lmhead = false;  // graph carries the skip_lmhead scalar (input 8)
  int32_t eos_id = -1;
  bool backend_sampling = false;  // fused in-graph MsSample emits token_id

  // ── Single-file .msl container ───────────────────────────────────────
  // Owns the reader so its .msl mmap stays alive for the executor's lifetime
  // (the .omc is handed to NNRT via the offline-model buffer API, which may
  // reference the mapped region). When single_file is true every path field
  // above is an entry name resolved via package_reader rather than a
  // filesystem path.
  std::shared_ptr<MslPackageReader> package_reader;
  bool single_file = false;
  // .msl path in single-file mode, package directory otherwise. External
  // weights are extracted next to the .msl because HarmonyOS may mount /tmp
  // read-only.
  std::string package_root;

  // ── Optional external decoder weights ────────────────────────────────
  std::string om_weight_dir;
  std::string external_weight_entry = "SubGraph_0.weight";
  bool has_external_weights = false;

  // Packed LoRA byte count, validated against the compiled graph before allocation.
  bool has_lora = false;
  size_t lora_weight_bytes = 0;
};

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite

#endif  // MSLLM_NNRT_CONFIG_H
