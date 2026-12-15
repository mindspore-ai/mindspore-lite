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
#ifndef LITE_LLM_SRC_MANIFEST_MSL_FORMAT_H
#define LITE_LLM_SRC_MANIFEST_MSL_FORMAT_H

/// .msl format contract — the runtime-side single source of truth.
///
/// Mirrored by the Python packer ``export/utils/msl_pack.py`` and pinned
/// byte-for-byte by ``tests/data/golden.msl`` (C++ side:
/// ``tests/ut/test_msl_golden.cc``; Python side:
/// ``tests/py/test_msl_golden.py``).  Layout changes must land on all
/// four sides together or CI goes red.
///
/// Layout (little-endian):
///   MslHeader(24B):  magic[4] ".MSL" | version u32 | kv_count u32
///                    | resource_count u32 | alignment u32 | reserved u32
///   KV region:       key_len u32 | key | type u32 | value_len u32 | value
///   Resource table:  name[64] | offset u64 | size u64 | access u32 | reserved
///   u32 Data region:     payloads, each starting at an offset aligned to
///                    ``alignment``.
///
/// KV value types form a closed set: unknown types are rejected
/// (layout contract), unknown keys are skipped (forward-compatible
/// metadata extension).  Adding a value type or changing the layout
/// requires a new ``version``.

#include <cstddef>
#include <cstdint>
#include <string>

namespace mslite_llm {
namespace msl_format {

constexpr char kMagic[4] = {'.', 'M', 'S', 'L'};
constexpr uint32_t kVersion = 1;
inline constexpr const char kFormatVersionV10[] = "1.0";
inline bool IsSupportedContainerVersion(uint32_t version) { return version == kVersion; }
inline bool IsSupportedFormatVersion(const std::string &version) {
  return version.empty() || version == kFormatVersionV10;
}
constexpr size_t kHeaderSize = 24;
constexpr size_t kEntrySize = 88;
constexpr size_t kNameSize = 64;
constexpr uint32_t kDefaultAlignment = 4096;

// Fixed field widths (bytes).
constexpr size_t kU32Size = 4;
constexpr size_t kU64Size = 8;

// KV record trailer after the key: type u32 + value_len u32.
constexpr size_t kKvTypeAndValueLenSize = kU32Size * 2;

// KV value types (closed set).
enum KvType : uint32_t {
  kTypeBool = 0,
  kTypeUint32 = 1,
  kTypeUint64 = 2,
  kTypeFloat32 = 3,
  kTypeString = 4,
  kTypeStringArray = 5,
};

// Resource access modes.
constexpr uint32_t kAccessMmap = 0;  // consumer may mmap the payload
constexpr uint32_t kAccessRead = 1;  // consumer should read/pread the payload

// Layout reference structs — parsed with memcpy, never reinterpret_cast'ed.
#pragma pack(push, 1)
struct MslHeader {
  uint8_t magic[4];
  uint32_t version;
  uint32_t kv_count;
  uint32_t resource_count;
  uint32_t alignment;
  uint32_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(MslHeader) == kHeaderSize, "MslHeader must be 24 bytes");

// Field offsets within MslHeader (magic | version u32 | kv_count u32 | resource_count u32 | alignment u32).
constexpr size_t kHeaderVersionPos = sizeof(kMagic);
constexpr size_t kHeaderKvCountPos = sizeof(kMagic) + kU32Size;
constexpr size_t kHeaderResourceCountPos = sizeof(kMagic) + 2 * kU32Size;
constexpr size_t kHeaderAlignmentPos = sizeof(kMagic) + 3 * kU32Size;

#pragma pack(push, 1)
struct MslResourceEntry {
  uint8_t name[kNameSize];
  uint64_t offset;
  uint64_t size;
  uint32_t access;
  uint32_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(MslResourceEntry) == kEntrySize, "MslResourceEntry must be 88 bytes");

// Field offsets within MslResourceEntry (name | offset u64 | size u64 | access u32).
constexpr size_t kEntryOffsetPos = kNameSize;
constexpr size_t kEntrySizePos = kNameSize + kU64Size;
constexpr size_t kEntryAccessPos = kNameSize + 2 * kU64Size;

/// KV keys consumed by the runtime.  Adding a key does NOT bump the
/// version (readers skip unknown keys); only keys with runtime consumers
/// live here (audited against graph_manifest / pipeline).
namespace key {
inline constexpr const char kModelName[] = "model.name";
inline constexpr const char kModelVersion[] = "model.version";
inline constexpr const char kModelDtype[] = "model.dtype";
// Task contract: "generation" (default, lm_head + sampling loop) or
// "embedding" (pooled hidden-state output, no in-graph lm_head).
inline constexpr const char kModelTask[] = "model.task";
// Format generation a package was exported for (base model and LoRA adapter
// packages alike; the runtime only accepts kFormatVersionV10).
inline constexpr const char kModelFormatVersion[] = "model.format_version";

inline constexpr const char kArchName[] = "arch.name";
inline constexpr const char kArchNumLayers[] = "arch.num_layers";
inline constexpr const char kArchHiddenSize[] = "arch.hidden_size";
inline constexpr const char kArchIntermediateSize[] = "arch.intermediate_size";
inline constexpr const char kArchNumHeads[] = "arch.num_heads";
inline constexpr const char kArchNumKvHeads[] = "arch.num_kv_heads";
inline constexpr const char kArchHeadDim[] = "arch.head_dim";
inline constexpr const char kArchVocabSize[] = "arch.vocab_size";
inline constexpr const char kArchMaxPositionEmbeddings[] = "arch.max_position_embeddings";
inline constexpr const char kArchTieWordEmbeddings[] = "arch.tie_word_embeddings";
inline constexpr const char kArchRopeTheta[] = "arch.rope_theta";
inline constexpr const char kArchNormEps[] = "arch.norm_eps";
// Multimodal deepstack inputs on the embedding-task text graph.
inline constexpr const char kArchNumDeepstack[] = "arch.num_deepstack";
// Interleaved MRoPE section split "t,h,w" of the head half-dimension
// (Qwen3-VL default "24,20,20"; the rotary layout is always interleaved).
inline constexpr const char kArchMropeSection[] = "arch.mrope_section";
// Default system instruction for embedding inputs.
inline constexpr const char kArchEmbeddingInstruction[] = "arch.embedding_instruction";
// Vision tower contract for multimodal embedding packages (grid geometry for
// the runtime position table and the special token ids of the prompt format).
inline constexpr const char kArchVisionImageSize[] = "arch.vision.image_size";
// Rectangular-grid width in pixels (absent/0 = square, image_size both sides).
inline constexpr const char kArchVisionImageWidth[] = "arch.vision.image_width";
inline constexpr const char kArchVisionPatchSize[] = "arch.vision.patch_size";
inline constexpr const char kArchVisionTemporalPatchSize[] = "arch.vision.temporal_patch_size";
inline constexpr const char kArchVisionSpatialMergeSize[] = "arch.vision.spatial_merge_size";
inline constexpr const char kArchVisionInChannels[] = "arch.vision.in_channels";
inline constexpr const char kArchVisionImageTokenId[] = "arch.vision.image_token_id";
inline constexpr const char kArchVisionStartTokenId[] = "arch.vision.vision_start_token_id";
inline constexpr const char kArchVisionEndTokenId[] = "arch.vision.vision_end_token_id";

inline constexpr const char kLitertPrefillPath[] = "litert.prefill.path";
inline constexpr const char kLitertPrefillSeqLen[] = "litert.prefill.seq_len";
inline constexpr const char kLitertDecodePath[] = "litert.decode.path";
inline constexpr const char kLitertDecodeDynamicPastLen[] = "litert.decode.dynamic_past_len";
inline constexpr const char kLitertDecodePastLen[] = "litert.decode.past_len";
inline constexpr const char kLitertDecodeMaxPastLen[] = "litert.decode.max_past_len";
inline constexpr const char kLitertDecodeVariants[] = "litert.decode_variants";
// Dual-graph multimodal packages: the vision tower .omc and its external
// weight blob (consumed by the runtime vision executor).
inline constexpr const char kLitertVisionPath[] = "litert.vision.path";
inline constexpr const char kLitertVisionWeightPath[] = "litert.vision.weight.path";

inline constexpr const char kNpuMaxLength[] = "npu.max_length";
inline constexpr const char kNpuChunkSize[] = "npu.chunk_size";
inline constexpr const char kNpuEmbeddingQuant[] = "npu.embedding_quant";
inline constexpr const char kNpuBackendSampling[] = "npu.backend_sampling";
inline constexpr const char kNpuScaleGpSize[] = "npu.scale_gp_size";
inline constexpr const char kNpuQ4_0WeightLayout[] = "npu.q4_0_weight_layout";
inline constexpr const char kNpuOmWeightDir[] = "npu.om_weight_dir";

inline constexpr const char kAssetTokenizer[] = "asset.tokenizer";
inline constexpr const char kAssetEmbedding[] = "asset.embedding";
inline constexpr const char kAssetEmbeddingFp16[] = "asset.embedding_fp16";
inline constexpr const char kAssetRopeSin[] = "asset.rope_sin";
inline constexpr const char kAssetRopeCos[] = "asset.rope_cos";
inline constexpr const char kAssetAttentionMask[] = "asset.attention_mask";

inline constexpr const char kGenEosTokenId[] = "gen.eos_token_id";

inline constexpr const char kLoraPresent[] = "lora.present";
inline constexpr const char kLoraInputName[] = "lora.input_name";
inline constexpr const char kLoraRank[] = "lora.rank";
inline constexpr const char kLoraGroupSize[] = "lora.group_size";
// Declared byte length of lora_weights.bin in a LoRA adapter package.
inline constexpr const char kLoraTotalBytes[] = "lora.total_bytes";
inline constexpr const char kPackageKind[] = "package.kind";
inline constexpr const char kLoraId[] = "lora_id";
}  // namespace key

/// Values of the ``package.kind`` key. A base model package is built with
/// MSLLMBuildModel; a LoRA adapter package carries no graph and is bound to
/// an already built model with MSLLMSetLora.
namespace package_kind {
inline constexpr const char kBase[] = "base_model";
inline constexpr const char kLora[] = "lora";
}  // namespace package_kind
}  // namespace msl_format
}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_MANIFEST_MSL_FORMAT_H
