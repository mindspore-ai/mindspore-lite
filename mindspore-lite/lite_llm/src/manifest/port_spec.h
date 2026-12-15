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
#ifndef LITE_LLM_SRC_MANIFEST_PORT_SPEC_H
#define LITE_LLM_SRC_MANIFEST_PORT_SPEC_H

#include <string_view>

namespace mslite_llm {

/// How the pipeline (or the node itself) feeds an input tensor. Small and
/// stable on purpose: it only exists for runtime dispatch, never serialized
/// into the manifest. ``kNone`` is the sentinel of inplace slots (the KV
/// cache): nothing feeds them through the pipeline.
enum class Feed : uint8_t { kNone, kRequest, kTable, kScatter, kWhole, kConstant, kLora };

/// How an output tensor is consumed downstream (logits / embedding /
/// feature planes / the id picked by the in-graph sampler). Same stability
/// contract as ``Feed``.
enum class Consume : uint8_t { kNone, kLogits, kEmbedding, kFeature, kToken };

/// Stable identity tags of the closed role vocabulary. The literals are shared
/// with the JSON schema enum; role lookups (FindInput / FindOutput) and
/// identity branches use these constants instead of raw string literals.
inline constexpr const char *kRoleSeqLen = "seq_len";
inline constexpr const char *kRoleLmheadIndex = "lmhead_index";
inline constexpr const char *kRoleSkipLmhead = "skip_lmhead";
inline constexpr const char *kRoleRopeCos = "rope_cos";
inline constexpr const char *kRoleRopeSin = "rope_sin";
inline constexpr const char *kRoleAttentionMask = "attention_mask";
inline constexpr const char *kRoleTokenEmbeds = "token_embeds";
inline constexpr const char *kRoleZeroFill = "zero_fill";
inline constexpr const char *kRolePassthrough = "passthrough";
inline constexpr const char *kRoleEmbeddingWeight = "embedding_weight";
inline constexpr const char *kRoleEmbeddingScale = "embedding_scale";
inline constexpr const char *kRolePixels = "pixels";
inline constexpr const char *kRoleLora = "lora";
inline constexpr const char *kRoleKvCache = "kv_cache";
// Runtime knobs of the in-graph sampler (MsSample); a graph declaring them
// picks the token on-device and exports the ``token`` output instead of
// ``logits``. Order mirrors SAMPLE_KNOB_INPUTS (onnx_postprocess.py).
inline constexpr const char *kRoleSampleDoSample = "sample_do_sample";
inline constexpr const char *kRoleSampleTemperature = "sample_temperature";
inline constexpr const char *kRoleSampleTopK = "sample_top_k";
inline constexpr const char *kRoleSampleTopP = "sample_top_p";
inline constexpr const char *kRoleSampleRepetitionPenalty = "sample_repetition_penalty";
inline constexpr const char *kRoleSamplePresencePenalty = "sample_presence_penalty";
inline constexpr const char *kRoleSampleFrequencyPenalty = "sample_frequency_penalty";
inline constexpr const char *kRoleSampleGeneratedTokens = "sample_generated_tokens";
inline constexpr const char *kRoleSampleValidLen = "sample_valid_len";
inline constexpr const char *kRoleSampleBiasTokens = "sample_bias_tokens";
inline constexpr const char *kRoleSampleBiasValues = "sample_bias_values";
inline constexpr const char *kRoleSampleBiasLen = "sample_bias_len";
inline constexpr const char *kRoleSampleRandom = "sample_random";
inline constexpr const char *kRoleLogits = "logits";
inline constexpr const char *kRoleEmbedding = "embedding";
inline constexpr const char *kRoleFeature = "feature";
inline constexpr const char *kRoleToken = "token";
/// Legacy role rejected at parse time with a re-export hint.
inline constexpr const char *kRoleKvCacheOut = "kv_cache_out";

/// One input role of the manifest specification: the stable identity tag plus
/// its feeding mechanism and the per-tensor constraints. The static table
/// below is the single source of truth: manifest validation, the runtime
/// dispatch and the JSON schema all derive from it. The ``table`` and
/// ``inplace`` requirements are derived from ``feed`` (see NeedsTable and
/// IsInplace below) rather than stored per role. Cross-role semantics that
/// depend on the graph kind (rope pairing, embedding_scale needing
/// embedding_weight, logits vs embedding) live with the node, not here.
struct InputPortSpec {
  const char *tag;         // manifest role name ("pixels", "token_embeds", ...)
  Feed feed;               // feeding mechanism; kNone for inplace (kv_cache)
  bool table_is_optional;  // may declare ``table`` but does not require one (token_embeds)
  bool allows_image;       // the manifest may declare ``image`` instead of ``shape`` (pixels)
};

/// One output role. Outputs take no table / inplace / image; consume is mandatory.
struct OutputPortSpec {
  const char *tag;
  Consume consume;
};

/// The closed role vocabulary of the manifest specification (27 inputs, 4
/// outputs). New roles add a row here AND a schema enum value, in the same
/// change. No runtime registration on purpose: the schema fixes the enum, a
/// registry would contradict that contract.
inline constexpr InputPortSpec kInputPorts[] = {
  {kRoleSeqLen, Feed::kRequest, false, false},
  {kRoleLmheadIndex, Feed::kRequest, false, false},
  {kRoleSkipLmhead, Feed::kRequest, false, false},
  {kRoleRopeCos, Feed::kTable, false, false},
  {kRoleRopeSin, Feed::kTable, false, false},
  {kRoleAttentionMask, Feed::kTable, false, false},
  {kRoleTokenEmbeds, Feed::kScatter, true, false},
  {kRoleZeroFill, Feed::kScatter, false, false},
  {kRolePassthrough, Feed::kWhole, false, false},
  {kRoleEmbeddingWeight, Feed::kConstant, false, false},
  {kRoleEmbeddingScale, Feed::kConstant, false, false},
  {kRolePixels, Feed::kRequest, false, true},
  {kRoleLora, Feed::kLora, false, false},
  {kRoleKvCache, Feed::kNone, false, false},
  {kRoleSampleDoSample, Feed::kRequest, false, false},
  {kRoleSampleTemperature, Feed::kRequest, false, false},
  {kRoleSampleTopK, Feed::kRequest, false, false},
  {kRoleSampleTopP, Feed::kRequest, false, false},
  {kRoleSampleRepetitionPenalty, Feed::kRequest, false, false},
  {kRoleSamplePresencePenalty, Feed::kRequest, false, false},
  {kRoleSampleFrequencyPenalty, Feed::kRequest, false, false},
  {kRoleSampleGeneratedTokens, Feed::kRequest, false, false},
  {kRoleSampleValidLen, Feed::kRequest, false, false},
  {kRoleSampleBiasTokens, Feed::kRequest, false, false},
  {kRoleSampleBiasValues, Feed::kRequest, false, false},
  {kRoleSampleBiasLen, Feed::kRequest, false, false},
  {kRoleSampleRandom, Feed::kRequest, false, false},
};

inline constexpr OutputPortSpec kOutputPorts[] = {
  {kRoleLogits, Consume::kLogits},
  {kRoleEmbedding, Consume::kEmbedding},
  {kRoleFeature, Consume::kFeature},
  {kRoleToken, Consume::kToken},
};

/// Spec of \p tag, nullptr when the manifest uses an unknown input role.
const InputPortSpec *LookupInput(std::string_view tag);

/// Spec of \p tag, nullptr when the manifest uses an unknown output role.
const OutputPortSpec *LookupOutput(std::string_view tag);

/// Whether the role requires an ``inplace: true`` declaration. This is the KV
/// cache only: ``kNone`` is the sentinel of inplace slots.
inline bool IsInplace(const InputPortSpec &spec) { return spec.feed == Feed::kNone; }

/// Whether the role requires a ``table`` declaration. Table-fed roles
/// (``rope_cos`` / ``rope_sin`` / ``attention_mask``) and constants
/// (``embedding_weight`` / ``embedding_scale``) both read their data from a
/// package resource.
inline bool NeedsTable(const InputPortSpec &spec) { return spec.feed == Feed::kTable || spec.feed == Feed::kConstant; }

/// Inputs whose ``table`` declaration is optional rather than mandatory
/// (``token_embeds`` takes one only when the node looks tokens up on the host).
inline bool TableOptional(const InputPortSpec &spec) { return spec.table_is_optional; }

/// Whether the role may carry a ``table`` at all.
inline bool TableAllowed(const InputPortSpec &spec) { return NeedsTable(spec) || TableOptional(spec); }

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_MANIFEST_PORT_SPEC_H
