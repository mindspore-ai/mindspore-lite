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
#ifndef LITE_LLM_SRC_GRAPH_GRAPH_NODE_BASE_H
#define LITE_LLM_SRC_GRAPH_GRAPH_NODE_BASE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "backend/common/graph_executor.h"
#include "graph/mrope_table.h"
#include "graph/pipeline_image.h"
#include "../llm_types_internal.h"
#include "manifest/graph_manifest.h"
#include "sampler/sampling_params.h"

namespace mslite_llm {

struct PipelineRequest {
  const int32_t *input_ids = nullptr;
  size_t input_len = 0;
  int32_t position = 0;  // absolute position of input_ids[0]
  const PipelineImage *images = nullptr;
  size_t image_count = 0;
  // Borrowed sampling context for graph inputs or CPU output processing.
  const SamplingParams *sampling = nullptr;
};

/// Borrowed views, valid until the next Launch.
struct PipelineOutput {
  const float *logits = nullptr;
  size_t logits_size = 0;  // Vocabulary entries available to the sampler per row.
  size_t logits_rows = 1;  // Contiguous rows; only a single row can be sampled as an AR result.
  const float *embedding = nullptr;
  size_t embedding_size = 0;
  // Id picked by the in-graph sampler; -1 when the graph outputs logits
  // (or an embedding) instead.
  int32_t next_token_id = -1;
  // Sampled tokens, including stop tokens; storage lasts until the next step.
  const int32_t *generated_token_ids = nullptr;
  size_t generated_token_count = 0;
};

/// One input of a stage, fixed at Compile.
struct InputPlan {
  size_t index = 0;            // input slot of the graph
  Feed feed = Feed::kRequest;  // feeding mechanism of the slot (port spec table)
  // Fed by scatter bindings from the feature buffer. Feature rows are
  // addressed relative to the row of the ``token_embeds`` binding of the same
  // image. A ``passthrough`` input is filled by a whole binding instead and
  // is never marked bound.
  bool bound = false;
  int32_t slot_delta_rows = 0;
};

/// Everything one Launch needs. Filled by the Stage, read by the node.
struct PipelineContext {
  const PipelineRequest *request = nullptr;
  int32_t position = 0;  // absolute position of the first token of this launch
  size_t valid = 0;      // valid tokens of this launch
  size_t image_index = 0;
  // This launch produces the final logits / tail of the sequence (the last
  // prefill chunk and every decode step); earlier chunks may skip the head.
  bool tail_chunk = false;
  PipelineOutput *output = nullptr;
  // [absolute token position] -> feature row (uint16, relative to ``features``), -1 for text
  const int32_t *image_row = nullptr;
  uint16_t *features = nullptr;  // feature buffer of the image-major layout
  size_t feature_stride = 0;     // uint16 elements per image
  const InputPlan *inputs = nullptr;
  size_t input_count = 0;
  // The request sampling context, borrowed for this launch.
  const SamplingParams *sampling = nullptr;
};

/// GraphNodeBase: a graph of one kind (``llm``, ``vision``...) with the
/// hardware executor compiled from it. Model properties are only read from
/// the node's own GraphDecl and from the executor; nothing is assumed.
class GraphNodeBase {
 public:
  GraphNodeBase() = default;
  virtual ~GraphNodeBase() = default;

  // Keep the declaration of the graph this node runs and the package it is in.
  // Called once, before Build.
  MSLlmStatus Init(const GraphDecl &graph, const ModelResources *model_resources, int32_t device_id);

  // Declares pipeline-level input sharing; call after Init, before Build.
  // \p cross_gear: inputs this node keeps in ONE tensor across its gears
  // (donor side, appended to plan.shared_inputs). \p imported: inputs filled
  // from another node's buffer (borrower side, executor creates no tensor).
  void ShareInputs(const std::vector<size_t> &cross_gear, const std::vector<size_t> &imported);

  // Compile the graph: executor from the backend registry and Build(plan).
  // Imported inputs are still empty here: the pipeline attaches them between
  // Build and FinishBuild.
  MSLlmStatus Build();

  // Second half of the build, once shared inputs are attached: OnBuild loads
  // the node specific tables and caches the buffer pointers, aliased ones
  // included.
  MSLlmStatus FinishBuild();

  // Template method: OnPrepareInput, Run, OnCollectOutput. Not overridable.
  MSLlmStatus Launch(size_t gear, PipelineContext *ctx);

  virtual MSLlmStatus Reset();

  // Request level prepare: called once per RunPrompt / RunStep, before any
  // Launch. Nodes build their per-request tables here (e.g. MRoPE positions).
  MSLlmStatus PrepareRequest(const PipelineRequest &request);

  // ---- capability queries: the pipeline plans against these only, it never
  // casts to a concrete node type. ----
  // Outputs can feed a ``scatter_rows`` binding.
  virtual bool FeatureSource() const { return false; }
  // Feature rows one launch produces per image; 0 when not a feature source.
  virtual int64_t FeatureRows() const { return 0; }
  // Row width a ``scatter_rows`` binding feeds; 0 when the node takes no
  // scatter bindings.
  virtual int64_t HiddenSize() const { return 0; }
  // Longest sequence the node accepts (KV capacity); 0 when it has none.
  virtual int64_t SequenceLimit() const { return 0; }
  // Largest token count of one launch; 0 when the node is chunk-less.
  virtual int64_t ChunkSize() const { return 0; }
  // The node gathers rope rows per slot and needs the image grid.
  virtual bool NeedsMrope() const { return false; }
  // Merged image grid of the vision graphs, for mrope nodes.
  virtual void SetImageGrid(int64_t grid_h, int64_t grid_w) {
    (void)grid_h;
    (void)grid_w;
  }
  // Geometry of the node's pixel input; nullptr without one.
  virtual const ImageDecl *ImageInput() const { return nullptr; }
  virtual int64_t GridHeight() const { return 0; }
  virtual int64_t GridWidth() const { return 0; }
  // The graph picks the token on-device (sample_* inputs and a token output);
  // the caller then feeds SamplingParams through the request.
  virtual bool OnDeviceSampling() const { return false; }
  // Width the sampler reads (the narrower of the table and the logits
  // output); 0 when the node has no logits.
  virtual int64_t SampleVocab() const { return 0; }

  const GraphDecl &decl() const { return decl_; }
  const ModelResources *resources() const { return resources_; }
  const GraphBuildPlan &plan() const { return plan_; }
  size_t gear_count() const { return plan_.gears.size(); }
  int64_t gear_seq(size_t gear) const { return plan_.gears[gear].seq; }

  ExecutorBuffer InputBuffer(size_t gear, size_t index) const;
  ExecutorBuffer OutputBuffer(size_t gear, size_t index) const;
  // Buffer of the logical output \p index (the ``outputs`` declaration order).
  // Plain graphs are 1:1 with the executor outputs; a node whose om packs a
  // repeat group of feature outputs into one tensor hands out one plane view
  // per declared output. Pipeline copy plans read outputs through this.
  virtual ExecutorBuffer OutputView(size_t gear, size_t index) const;
  // Tensor of the first gear; constant inputs are shared by every gear.
  ExecutorBuffer ConstInput(size_t index) const { return InputBuffer(0, index); }

  // ---- LoRA: one optional static weight input, shared by every gear ----
  // False when the graph declares no ``lora`` input.
  bool HasLora() const { return lora_slot_ != kNoLoraSlot; }
  // Byte size of the lora input, as declared by the manifest.
  size_t LoraBytes() const { return lora_bytes_; }
  // Overwrite the lora input; \p bytes must equal LoraBytes().
  MSLlmStatus SetLoraData(const uint8_t *data, size_t bytes);
  // Write one chunk at \p offset of the lora input, for streaming an adapter
  // too large to stage whole. \p offset + \p bytes must fit in LoraBytes().
  MSLlmStatus WriteLoraChunk(size_t offset, const uint8_t *data, size_t bytes);
  // Zero the lora input (the state MSLLMResetLora restores).
  MSLlmStatus ClearLora();

  // Backend handle of an input slot, for pipeline-level buffer sharing;
  // nullptr when the executor does not expose handles.
  void *InputTensor(size_t gear, size_t index) const {
    return executor_ != nullptr ? executor_->InputTensor(gear, index) : nullptr;
  }

  // Attaches another node's buffer to an imported input slot (pipeline-level
  // sharing); call after Build, before the first launch.
  MSLlmStatus AttachInput(size_t index, void *tensor, const ExecutorBuffer &buffer) {
    return executor_ != nullptr ? executor_->AttachInput(index, tensor, buffer) : MSLLM_ERROR_INVALID_ARGS;
  }

  // First input slot carrying \p role tag ("token_embeds", ...); false when
  // the graph has none.
  bool FindInput(const char *role, size_t *index) const;
  bool FindOutput(const char *role, size_t *index) const;

  // Resources of the package. ReadResource copies, MapResource returns a
  // mapping owned by the package reader (single-file packages only).
  bool ReadResource(const std::string &entry, std::vector<uint8_t> *out) const;
  bool MapResource(const std::string &entry, const uint8_t **data, size_t *size) const;

 protected:
  // Validate the declaration and derive the node's fixed properties.
  virtual MSLlmStatus OnInit() { return MSLLM_SUCCESS; }
  // Called after the executor is built: load tables, upload constants, cache
  // tensor attributes.
  virtual MSLlmStatus OnBuild() { return MSLLM_SUCCESS; }
  // Build the node's per-request tables. Called before the first Launch of a
  // request, after the pipeline has prepared the shared feature layout.
  virtual MSLlmStatus OnPrepareRequest(const PipelineRequest &request) {
    (void)request;
    return MSLLM_SUCCESS;
  }
  virtual MSLlmStatus OnPrepareInput(PipelineContext *ctx, size_t gear) {
    (void)ctx;
    (void)gear;
    return MSLLM_SUCCESS;
  }
  virtual MSLlmStatus OnCollectOutput(PipelineContext *ctx, size_t gear) {
    (void)ctx;
    (void)gear;
    return MSLLM_SUCCESS;
  }

  GraphExecutor &executor() { return *executor_; }
  // Build options the node adds to its own plan (OnInit only).
  GraphBuildPlan &mutable_plan() { return plan_; }
  // Elements per row of a [1, seq, n] input of the first gear.
  bool InputLastDim(const char *role, int64_t *dim) const;

 private:
  static constexpr size_t kNoLoraSlot = static_cast<size_t>(-1);

  MSLlmStatus BuildPlan();
  // Records one declared input in the gear descriptor \p desc and updates the
  // plan-wide lora tracking.
  MSLlmStatus AppendGearInput(const TensorDecl &input, size_t index, const std::vector<int64_t> &shape, GearDesc *desc);

  GraphDecl decl_;
  const ModelResources *resources_ = nullptr;
  int32_t device_id_ = 0;
  GraphBuildPlan plan_;
  std::unique_ptr<GraphExecutor> executor_;
  // LoRA input slot, byte size and cached device address; all gears share the
  // same tensor, so one cached address serves every gear.
  size_t lora_slot_ = kNoLoraSlot;
  size_t lora_bytes_ = 0;
  uint8_t *lora_data_ = nullptr;
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_GRAPH_GRAPH_NODE_BASE_H
