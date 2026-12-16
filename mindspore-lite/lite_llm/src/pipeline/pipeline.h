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
#ifndef LITE_LLM_SRC_PIPELINE_PIPELINE_H
#define LITE_LLM_SRC_PIPELINE_PIPELINE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "graph/graph_node_base.h"
#include "../llm_types_internal.h"
#include "manifest/graph_manifest.h"
#include "pipeline/feature_scatter.h"

namespace mslite_llm {
namespace pipeline {

/// Compile-time arguments of Pipeline::Compile. The pointers are only read
/// during Compile; the pipeline keeps its own copies afterwards.
struct PipelineConfig {
  const GraphManifest *manifest = nullptr;
  const ModelResources *resources = nullptr;
  int32_t npu_device_id = 0;
};

/// One binding instance after ``expand``: a plain edge whose ``{var}`` names
/// have been substituted. ``scatter_rows`` copies one block of the source
/// output into the feature buffer, one slot per binding; ``whole`` copies the
/// entire source output into the target input.
struct BindingPlan {
  size_t from_stage = 0;
  size_t from_output = 0;
  size_t to_stage = 0;
  size_t to_input = 0;
  BindingMode mode = BindingMode::kScatterRows;
  bool is_token_embeds = false;  // scatter target input has the token_embeds role
  // Row span of the scatter slot: the rows of its source output, fixed by
  // FinishBindings (the slot position inside the per-image block lives in the
  // FeatureScatter's slot offsets).
  size_t slot_rows = 0;
};

/// One runtime copy, fixed by FinishBindings and executed by the pipeline
/// after each launch of the source stage. All offsets are uint16 elements.
struct CopyPlan {
  size_t from_node = 0;
  size_t from_gear = 0;
  size_t from_output = 0;
  size_t to_node = 0;
  size_t to_gear = 0;
  size_t to_input = 0;
  size_t dst_offset = 0;  // scatter_rows: relative to the image base; whole: 0
  size_t count = 0;
  BindingMode mode = BindingMode::kScatterRows;
};

struct StagePlan {
  std::string id;
  // Node of the graph this stage runs; nodes_ holds one node per graph, so
  // stages of the same graph (prefill / decode) share one executor and its KV.
  size_t node_index = 0;
  IterationMode iterate = IterationMode::kOnce;
  StageCondition when = StageCondition::kNone;
  size_t gear = 0;
  std::vector<InputPlan> inputs;  // [input slot]
  std::vector<CopyPlan> copies;   // executed after each launch of this stage
};

/// Orchestrates the graphs of the entry pipeline of a manifest. The pipeline
/// plans only against the nodes' capability queries; the per-kind prefix /
/// suffix work (rope, mask, embedding lookup, feature scattering...) lives in
/// the node implementations, and the runtime state of the ``scatter_rows``
/// bindings (feature buffer, slot layout, token table) lives in the composed
/// FeatureScatter — the pipeline itself keeps only graph-generic state.
/// Everything that can be computed is fixed by Compile; Run* only walks the
/// stages and executes the copy plans.
class Pipeline {
 public:
  Pipeline() = default;
  ~Pipeline() = default;
  Pipeline(const Pipeline &) = delete;
  Pipeline &operator=(const Pipeline &) = delete;

  MSLlmStatus Compile(const PipelineConfig &config);

  // Prompt phase: every stage that is not per_step.
  MSLlmStatus RunPrompt(const PipelineRequest &request, PipelineOutput *output);
  // Decode phase: the per_step stages.
  MSLlmStatus RunStep(const PipelineRequest &request, PipelineOutput *output);
  // LoRA of the compiled graphs: SetLora copies one weight block into every
  // LoRA target, ResetLora zeroes them. Both act between generations only;
  // the state machine of the public API keeps them out of a running generate.
  MSLlmStatus SetLora(const uint8_t *data, size_t bytes);
  // Streams a large adapter (``total_bytes`` above kLoraStreamThresholdBytes)
  // from its package straight into every target, piece by piece, so it is
  // never staged whole in memory.
  MSLlmStatus SetLora(const std::string &package_path, uint64_t total_bytes);
  MSLlmStatus ResetLora();
  bool has_lora() const { return !lora_targets_.empty(); }

  MSLlmStatus Reset();

  bool compiled() const { return compiled_; }
  // Longest sequence the text graphs accept; 0 when there is none.
  int64_t context_limit() const { return context_limit_; }
  // Whether any graph of the pipeline is a feature source (e.g. a vision graph).
  bool has_vision() const { return has_vision_; }
  // Chunks the prompt is split into (largest gear of the text graphs).
  int64_t chunk_size() const { return chunk_size_; }
  // Hidden size of the text graphs (rows of one token); 0 when there is none.
  int64_t hidden_size() const { return hidden_size_; }
  // The text graphs sample on-device (token output); the engine then feeds
  // SamplingParams through the requests.
  bool on_device_sampling() const { return on_device_sampling_; }
  // Width the in-graph sampler reads; 0 unless on_device_sampling().
  int64_t sample_vocab() const { return sample_vocab_; }
  // Geometry of the ``image`` input of the first vision graph; nullptr without one.
  const ImageDecl *image_decl() const;
  // Token ids that delimit an image, from the entry pipeline declaration.
  const ImageTokens *image_tokens() const {
    return entry_ != nullptr && entry_->has_image_tokens ? &entry_->image_tokens : nullptr;
  }
  // The entry pipeline declaration (matches the task), pointing into the
  // owned manifest; nullptr until compiled.
  const PipelineDecl *entry() const { return entry_; }

 private:
  // One resolved sharing pair: the borrower's input slot aliases the donor's
  // buffer (fixed by PlanSharing, attached by AttachSharedInputs).
  struct SharedPair {
    size_t from_stage = 0;
    size_t from_input = 0;
    size_t to_stage = 0;
    size_t to_input = 0;
  };

  // A graph declaring a ``lora`` input, fixed by Compile. v1 requires every
  // target to carry the same byte size; one weight block is written into all
  // of them.
  struct LoraTarget {
    GraphNodeBase *node = nullptr;
    size_t bytes = 0;
  };

  MSLlmStatus CreateStages(int32_t device_id);
  // Validates the ``sharing`` declarations against the resolved gear shapes,
  // marks donor / borrower inputs on the nodes and records the pairs.
  MSLlmStatus PlanSharing();
  // Attaches the donor buffers to the borrower executors; after all nodes
  // are built, before FinishBuild and the first launch.
  MSLlmStatus AttachSharedInputs();
  // Whether this input of this stage is on either side of a sharing; no
  // binding may write into it.
  bool IsSharedInput(size_t stage, size_t input) const;
  // Whether this input of this stage is the borrowing (consumer) side of a
  // sharing; only a whole binding may not write into it — a whole-filled
  // passthrough is still a legal sharing donor.
  bool IsSharedConsumer(size_t stage, size_t input) const;
  MSLlmStatus PlanBindings(std::vector<BindingPlan> *bindings, int64_t *feature_hidden);
  MSLlmStatus FinishBindings(const std::vector<BindingPlan> &bindings, int64_t feature_hidden);
  MSLlmStatus PrepareRequest(const PipelineRequest &request);
  MSLlmStatus RunStages(const PipelineRequest &request, PipelineOutput *output, bool step_phase);
  MSLlmStatus LaunchChunk(StagePlan &stage, const PipelineRequest &request, size_t start, size_t valid, size_t image,
                          PipelineOutput *output);

  std::vector<StagePlan> stages_;
  std::vector<SharedPair> shared_pairs_;
  // Copies of the package the pipeline was compiled from: node resource
  // pointers point into them, so they must outlive nodes_.
  GraphManifest manifest_;
  ModelResources resources_;
  // One node per graph, in declaration order of their first stage.
  std::vector<std::unique_ptr<GraphNodeBase>> nodes_;
  // Runtime of the scatter_rows bindings: feature buffer, slot layout and
  // token table; null while the pipeline declares none.
  std::unique_ptr<FeatureScatter> scatter_;
  // Graphs with a ``lora`` input, filled by Compile (FinishBuild zeroes their
  // buffers); empty when the pipeline has no LoRA capability.
  std::vector<LoraTarget> lora_targets_;
  int64_t context_limit_ = 0;
  int64_t chunk_size_ = 0;
  int64_t hidden_size_ = 0;
  bool on_device_sampling_ = false;
  int64_t sample_vocab_ = 0;
  const PipelineDecl *entry_ = nullptr;
  bool compiled_ = false;
  bool has_vision_ = false;
  std::string id_;  // entry pipeline = model.task
};

}  // namespace pipeline
}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_PIPELINE_PIPELINE_H
