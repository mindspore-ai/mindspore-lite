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
#include "pipeline/pipeline.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <vector>

#include "graph/graph_node_factory.h"
#include "graph/graph_node_log.h"
#include "include/securec.h"
#include "manifest/msl_package_reader.h"
#include "pipeline/lora_package.h"

namespace mslite_llm {
namespace pipeline {
namespace {

size_t StageIndex(const std::vector<StagePlan> &stages, const std::string &id) {
  for (size_t i = 0; i < stages.size(); ++i) {
    if (stages[i].id == id) {
      return i;
    }
  }
  return static_cast<size_t>(-1);
}

bool OutputIndex(const GraphDecl &graph, const std::string &name, size_t *index) {
  if (name.empty()) {
    return false;
  }
  for (size_t i = 0; i < graph.outputs.size(); ++i) {
    if (graph.outputs[i].name == name) {
      *index = i;
      return true;
    }
  }
  return false;
}

bool InputIndex(const GraphDecl &graph, const std::string &name, size_t *index) {
  if (name.empty()) {
    return false;
  }
  for (size_t i = 0; i < graph.inputs.size(); ++i) {
    if (graph.inputs[i].name == name) {
      *index = i;
      return true;
    }
  }
  return false;
}

std::string ExpandName(const std::string &templ, const std::string &var, int64_t value) {
  const std::string token = "{" + var + "}";
  std::string name = templ;
  size_t at = name.find(token);
  while (at != std::string::npos) {
    name.replace(at, token.size(), std::to_string(value));
    at = name.find(token, at);
  }
  return name;
}

// Feeding mechanism of an input, resolved from the port spec table at parse
// time.
Feed FeedOf(const GraphDecl &graph, size_t index) { return graph.inputs[index].feed; }

// Every gear of \p node must resolve the shared input to the same \p shape.
bool SameShapeEveryGear(const GraphNodeBase &node, size_t index, const std::vector<int64_t> &shape) {
  for (const GearDesc &gear : node.plan().gears) {
    if (gear.input_shapes[index] != shape) {
      return false;
    }
  }
  return true;
}

}  // namespace

MSLlmStatus Pipeline::CreateStages(int32_t device_id) {
  std::map<std::string, size_t> node_of_graph;
  for (const StageDecl &decl : entry_->stages) {
    StagePlan stage;
    stage.id = decl.id;
    stage.iterate = decl.iterate;
    stage.when = decl.when;
    const GraphDecl *graph = FindGraph(manifest_, decl.graph);
    if (graph == nullptr) {
      GraphLogError() << "stage '" << decl.id << "': unknown graph '" << decl.graph << "'";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    const GraphDecl &graph_decl = *graph;
    // One node per graph: stages of the same graph (prefill / decode) share
    // its executor, so its KV cache is written and read through one om.
    const auto existing = node_of_graph.find(decl.graph);
    if (existing != node_of_graph.end()) {
      stage.node_index = existing->second;
    } else {
      std::unique_ptr<GraphNodeBase> node = GraphNodeFactory::Instance().Create(graph_decl.kind);
      if (node == nullptr) {
        GraphLogError() << "graph '" << graph_decl.id << "': no node for kind '" << graph_decl.kind << "'";
        return MSLLM_ERROR_NOT_SUPPORTED;
      }
      const MSLlmStatus status = node->Init(graph_decl, &resources_, device_id);
      if (status != MSLLM_SUCCESS) {
        return status;
      }
      stage.node_index = nodes_.size();
      if (node->FeatureSource()) {
        has_vision_ = true;
      }
      // Text nodes expose their sequence / chunk / row geometry through the
      // capability queries; the pipeline only aggregates them.
      if (node->HiddenSize() > 0) {
        context_limit_ = std::max(context_limit_, node->SequenceLimit());
        chunk_size_ = std::max(chunk_size_, node->ChunkSize());
        if (hidden_size_ == 0) {
          hidden_size_ = node->HiddenSize();
        }
      }
      node_of_graph.emplace(decl.graph, stage.node_index);
      nodes_.push_back(std::move(node));
    }
    // Gear index: the declared one, or the single gear of a gear-less graph.
    if (graph_decl.has_gears) {
      size_t index = 0;
      for (const auto &gear : graph_decl.gears) {
        if (gear.first == decl.gear) {
          stage.gear = index;
          break;
        }
        ++index;
      }
      if (index == graph_decl.gears.size()) {
        GraphLogError() << "stage '" << decl.id << "': unknown gear '" << decl.gear << "'";
        return MSLLM_ERROR_INVALID_ARGS;
      }
    } else if (!decl.gear.empty()) {
      GraphLogError() << "stage '" << decl.id << "': graph '" << graph_decl.id << "' has no gears";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    const GraphBuildPlan &plan = nodes_[stage.node_index]->plan();
    stage.inputs.resize(graph_decl.inputs.size());
    for (size_t i = 0; i < stage.inputs.size(); ++i) {
      stage.inputs[i].index = i;
      stage.inputs[i].feed = plan.gears[stage.gear].input_feeds[i];
    }
    stages_.push_back(std::move(stage));
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::PlanSharing() {
  for (const SharingDecl &decl : entry_->sharing) {
    const size_t from_stage = StageIndex(stages_, decl.from_stage);
    const size_t to_stage = StageIndex(stages_, decl.to_stage);
    const size_t missing = static_cast<size_t>(-1);
    // The donor must launch before the borrower, so its providers have
    // filled the buffer when the borrower reads it.
    if (from_stage == missing || to_stage == missing || to_stage <= from_stage) {
      GraphLogError() << "sharing '" << decl.id << "': unknown stage or stages out of order";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    const size_t from_node = stages_[from_stage].node_index;
    const size_t to_node = stages_[to_stage].node_index;
    if (from_node == to_node) {
      GraphLogError() << "sharing '" << decl.id << "': stages of one graph already share their inputs";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    const GraphDecl &from = nodes_[from_node]->decl();
    const GraphDecl &to = nodes_[to_node]->decl();
    if (decl.from_inputs.size() != decl.to_inputs.size()) {
      GraphLogError() << "sharing '" << decl.id << "': input lists differ in length";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    for (size_t i = 0; i < decl.from_inputs.size(); ++i) {
      size_t from_input = 0;
      size_t to_input = 0;
      if (!InputIndex(from, decl.from_inputs[i], &from_input) || !InputIndex(to, decl.to_inputs[i], &to_input)) {
        GraphLogError() << "sharing '" << decl.id << "': unknown input name";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      // The alias must fit every gear of both sides without a copy.
      const std::vector<int64_t> &shape = nodes_[from_node]->plan().gears[0].input_shapes[from_input];
      if (!SameShapeEveryGear(*nodes_[from_node], from_input, shape) ||
          !SameShapeEveryGear(*nodes_[to_node], to_input, shape)) {
        GraphLogError() << "sharing '" << decl.id << "': gears disagree on the resolved shape of '"
                        << decl.from_inputs[i] << "'";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      // One writer per slot: a buffer may fan out to several graphs, but
      // nobody attaches a second buffer to the same slot.
      for (const SharedPair &other : shared_pairs_) {
        if (stages_[other.to_stage].node_index == to_node && other.to_input == to_input) {
          GraphLogError() << "sharing '" << decl.id << "': input '" << decl.to_inputs[i]
                          << "' is already shared into this stage";
          return MSLLM_ERROR_INVALID_ARGS;
        }
      }
      shared_pairs_.push_back({from_stage, from_input, to_stage, to_input});
    }
  }
  // Tell the nodes before Build: donors keep one tensor across gears,
  // borrowers expect their slots to be filled by AttachSharedInputs.
  std::map<size_t, std::vector<size_t>> donor_inputs;
  std::map<size_t, std::vector<size_t>> borrower_inputs;
  for (const SharedPair &pair : shared_pairs_) {
    donor_inputs[stages_[pair.from_stage].node_index].push_back(pair.from_input);
    borrower_inputs[stages_[pair.to_stage].node_index].push_back(pair.to_input);
  }
  for (size_t n = 0; n < nodes_.size(); ++n) {
    nodes_[n]->ShareInputs(donor_inputs[n], borrower_inputs[n]);
  }
  return MSLLM_SUCCESS;
}

bool Pipeline::IsSharedInput(size_t stage, size_t input) const {
  for (const SharedPair &pair : shared_pairs_) {
    if ((stages_[pair.to_stage].node_index == stages_[stage].node_index && pair.to_input == input) ||
        (stages_[pair.from_stage].node_index == stages_[stage].node_index && pair.from_input == input)) {
      return true;
    }
  }
  return false;
}

bool Pipeline::IsSharedConsumer(size_t stage, size_t input) const {
  for (const SharedPair &pair : shared_pairs_) {
    if (stages_[pair.to_stage].node_index == stages_[stage].node_index && pair.to_input == input) {
      return true;
    }
  }
  return false;
}

MSLlmStatus Pipeline::AttachSharedInputs() {
  // In consumer order: a graph that receives a buffer and forwards it must
  // be attached before it is asked for that tensor.
  std::vector<const SharedPair *> ordered;
  for (const SharedPair &pair : shared_pairs_) {
    ordered.push_back(&pair);
  }
  std::stable_sort(ordered.begin(), ordered.end(),
                   [](const SharedPair *a, const SharedPair *b) { return a->to_stage < b->to_stage; });
  for (const SharedPair *pair : ordered) {
    GraphNodeBase *donor = nodes_[stages_[pair->from_stage].node_index].get();
    GraphNodeBase *borrower = nodes_[stages_[pair->to_stage].node_index].get();
    // Donor inputs are cross-gear shared, so gear 0 holds the one tensor.
    const ExecutorBuffer buffer = donor->InputBuffer(0, pair->from_input);
    void *tensor = donor->InputTensor(0, pair->from_input);
    if (tensor == nullptr || buffer.data == nullptr) {
      GraphLogError() << "graph '" << donor->decl().id << "': shared input " << pair->from_input
                      << " has no backend tensor";
      return MSLLM_ERROR_NOT_SUPPORTED;
    }
    const MSLlmStatus status = borrower->AttachInput(pair->to_input, tensor, buffer);
    if (status != MSLLM_SUCCESS) {
      GraphLogError() << "graph '" << borrower->decl().id << "': cannot share input " << pair->to_input;
      return status;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::PlanBindings(std::vector<BindingPlan> *bindings, int64_t *feature_hidden) {
  for (const BindingDecl &decl : entry_->bindings) {
    BindingPlan plan;
    plan.mode = decl.mode;
    plan.from_stage = StageIndex(stages_, decl.from_stage);
    plan.to_stage = StageIndex(stages_, decl.to_stage);
    const size_t missing = static_cast<size_t>(-1);
    if (plan.from_stage == missing || plan.to_stage == missing) {
      GraphLogError() << "binding '" << decl.id << "': unknown stage";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    // The source must launch before the target, or the copy would run after
    // the target stage has already consumed its inputs.
    if (plan.to_stage <= plan.from_stage) {
      GraphLogError() << "binding '" << decl.id << "': target stage must run after the source stage";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    const size_t from_node = stages_[plan.from_stage].node_index;
    const size_t to_node = stages_[plan.to_stage].node_index;
    const GraphDecl &from = nodes_[from_node]->decl();
    const GraphDecl &to = nodes_[to_node]->decl();
    if (plan.mode == BindingMode::kWhole) {
      // Whole copy: the entire source output tensor lands in one passthrough
      // input of the target; the node itself never writes it.
      if (decl.has_expand) {
        GraphLogError() << "binding '" << decl.id << "': mode whole does not support expand";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      if (!OutputIndex(from, decl.from_output, &plan.from_output) || !InputIndex(to, decl.to_input, &plan.to_input)) {
        GraphLogError() << "binding '" << decl.id << "': unknown from.output / to.input";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      if (FeedOf(to, plan.to_input) != Feed::kWhole) {
        GraphLogError() << "binding '" << decl.id << "': a whole binding must fill a passthrough input";
        return MSLLM_ERROR_NOT_SUPPORTED;
      }
      // Only the borrowing side of a sharing is off limits: a whole-filled
      // passthrough may still be a legal sharing donor (protocol rule 1).
      if (IsSharedConsumer(plan.to_stage, plan.to_input)) {
        GraphLogError() << "binding '" << decl.id << "': the target input is shared; sharing owns its content";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      bindings->push_back(plan);
      continue;
    }
    // scatter_rows: the source produces feature rows, the target scatters
    // them per token into token_embeds / zero_fill inputs.
    const GraphNodeBase *source = nodes_[from_node].get();
    if (!source->FeatureSource() || source->FeatureRows() <= 0) {
      GraphLogError() << "binding '" << decl.id << "': source must be a feature output of a feature source " << "graph";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    const size_t slot_rows = static_cast<size_t>(source->FeatureRows());
    int64_t count = 1;
    if (decl.has_expand) {
      // Expand duplicates the edge: the {var} of from.output and to.input is
      // substituted with the same index, so the k-th copy is a plain edge
      // between the k-th declared output and the k-th expanded input.
      const std::string token = "{" + decl.expand_var + "}";
      if (decl.from_output.find(token) == std::string::npos || decl.to_input.find(token) == std::string::npos) {
        GraphLogError() << "binding '" << decl.id << "': expand requires '" << token
                        << "' in both from.output and to.input";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      count = decl.expand_count;
      if (count <= 0 && !decl.expand_dim.empty()) {
        const auto dim = to.dims.find(decl.expand_dim);
        if (dim != to.dims.end()) {
          count = dim->second;
        }
      }
      if (count <= 0) {
        GraphLogError() << "binding '" << decl.id << "': expand count is not a positive integer";
        return MSLLM_ERROR_INVALID_ARGS;
      }
    }
    for (int64_t k = 0; k < count; ++k) {
      BindingPlan edge;
      edge.mode = decl.mode;
      edge.from_stage = StageIndex(stages_, decl.from_stage);
      edge.to_stage = StageIndex(stages_, decl.to_stage);
      edge.slot_rows = slot_rows;
      const std::string from_name =
        decl.has_expand ? ExpandName(decl.from_output, decl.expand_var, k) : decl.from_output;
      const std::string input_name = decl.has_expand ? ExpandName(decl.to_input, decl.expand_var, k) : decl.to_input;
      if (!OutputIndex(from, from_name, &edge.from_output) || !InputIndex(to, input_name, &edge.to_input)) {
        GraphLogError() << "binding '" << decl.id << "': unknown from.output '" << from_name << "' or to.input '"
                        << input_name << "'";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      const Feed feed = FeedOf(to, edge.to_input);
      if (feed != Feed::kScatter) {
        GraphLogError() << "binding '" << decl.id << "': rows can only be scattered into token_embeds or zero_fill";
        return MSLLM_ERROR_NOT_SUPPORTED;
      }
      // Either side counts: the node rewrites token_embeds / zero_fill at
      // every launch, so a shared buffer would differ between the graphs.
      if (IsSharedInput(edge.to_stage, edge.to_input)) {
        GraphLogError() << "binding '" << decl.id << "': the target input is shared; sharing owns its content";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      const int64_t target_hidden = nodes_[to_node]->HiddenSize();
      if (target_hidden <= 0) {
        GraphLogError() << "binding '" << decl.id << "': target '" << to.id << "' takes no scatter bindings";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      if (*feature_hidden > 0 && *feature_hidden != target_hidden) {
        GraphLogError() << "binding '" << decl.id << "': scatter targets disagree on the row width (" << *feature_hidden
                        << " vs " << target_hidden << ")";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      *feature_hidden = target_hidden;
      edge.is_token_embeds = to.inputs[edge.to_input].role == kRoleTokenEmbeds;
      bindings->push_back(edge);
    }
  }
  // Slot 0 is the base the image_row table refers to: the token_embeds
  // binding, or the first scatter binding when none feeds token_embeds.
  size_t base = 0;
  for (size_t i = 0; i < bindings->size(); ++i) {
    if ((*bindings)[i].is_token_embeds) {
      base = i;
      break;
    }
  }
  if (!bindings->empty()) {
    std::swap(*bindings->begin(), (*bindings)[base]);
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::FinishBindings(const std::vector<BindingPlan> &bindings, int64_t feature_hidden) {
  if (bindings.empty()) {
    return MSLLM_SUCCESS;
  }
  // The scatter runtime owns the per-image feature block: one slot per
  // scatter binding, in order; slot 0 (the base) sets the token span of one
  // image.
  std::vector<size_t> slot_rows;
  for (const BindingPlan &binding : bindings) {
    if (binding.mode == BindingMode::kScatterRows) {
      slot_rows.push_back(binding.slot_rows);
    }
  }
  if (!slot_rows.empty()) {
    scatter_ = std::make_unique<FeatureScatter>();
    const MSLlmStatus status = scatter_->Plan(slot_rows, feature_hidden, context_limit_);
    if (status != MSLLM_SUCCESS) {
      return status;
    }
  }
  for (size_t b = 0; b < bindings.size(); ++b) {
    const BindingPlan &binding = bindings[b];
    StagePlan &from = stages_[binding.from_stage];
    StagePlan &to = stages_[binding.to_stage];
    const GraphNodeBase *from_node = nodes_[from.node_index].get();
    const GraphNodeBase *to_node = nodes_[to.node_index].get();
    const ExecutorBuffer out = from_node->OutputView(from.gear, binding.from_output);
    if (out.data == nullptr) {
      GraphLogError() << "binding source output has no buffer";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    CopyPlan copy;
    copy.from_node = from.node_index;
    copy.from_gear = from.gear;
    copy.from_output = binding.from_output;
    copy.to_node = to.node_index;
    copy.to_gear = to.gear;
    copy.to_input = binding.to_input;
    copy.mode = binding.mode;
    if (binding.mode == BindingMode::kWhole) {
      // The whole source output tensor must land in the target input as is.
      const ExecutorBuffer in = to_node->InputBuffer(to.gear, binding.to_input);
      if (out.attr.dtype != TensorDtype::kFp16 || in.data == nullptr || in.attr.dtype != TensorDtype::kFp16 ||
          in.attr.ElementCount() != out.attr.ElementCount()) {
        GraphLogError() << "whole binding needs a fp16 source output and a passthrough input of "
                        << out.attr.ElementCount() << " elements, target holds "
                        << (in.data == nullptr ? 0 : in.attr.ElementCount());
        return MSLLM_ERROR_INVALID_ARGS;
      }
      copy.count = out.attr.ElementCount();
      from.copies.push_back(copy);
      continue;
    }
    // scatter_rows: one block per image at the slot's offset. The slot of the
    // binding is the number of scatter bindings before it.
    size_t slot_index = 0;
    for (size_t p = 0; p < b; ++p) {
      if (bindings[p].mode == BindingMode::kScatterRows) {
        ++slot_index;
      }
    }
    const size_t block = binding.slot_rows * static_cast<size_t>(feature_hidden);
    if (out.attr.ElementCount() < block) {
      GraphLogError() << "binding from output " << binding.from_output << ": " << out.attr.ElementCount()
                      << " elements cannot hold a block of " << block;
      return MSLLM_ERROR_INVALID_ARGS;
    }
    copy.dst_offset = scatter_->slot_offset(slot_index) * static_cast<size_t>(feature_hidden);
    copy.count = block;
    from.copies.push_back(copy);
    InputPlan &input = to.inputs[binding.to_input];
    input.bound = true;
    // Rows of this slot relative to the base slot (0) of the same image.
    input.slot_delta_rows = static_cast<int32_t>(scatter_->slot_offset(slot_index));
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::Compile(const PipelineConfig &config) {
  stages_.clear();
  nodes_.clear();
  shared_pairs_.clear();
  scatter_.reset();
  context_limit_ = 0;
  chunk_size_ = 0;
  hidden_size_ = 0;
  on_device_sampling_ = false;
  sample_vocab_ = 0;
  entry_ = nullptr;
  compiled_ = false;
  has_vision_ = false;
  if (config.manifest == nullptr || config.resources == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  // Own copies: node resource pointers point into them, so the caller's
  // config may die once Compile returns.
  manifest_ = *config.manifest;
  resources_ = *config.resources;
  static std::once_flag register_once;
  std::call_once(register_once, RegisterBuiltinGraphNodes);
  entry_ = FindPipeline(manifest_, manifest_.task);
  if (entry_ == nullptr) {
    GraphLogError() << "no pipeline for task '" << manifest_.task << "'";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  id_ = manifest_.task;
  MSLlmStatus status = CreateStages(config.npu_device_id);
  if (status != MSLLM_SUCCESS) {
    GraphLogError() << "pipeline '" << id_ << "': create stages failed";
    return status;
  }
  int64_t feature_hidden = 0;
  std::vector<BindingPlan> bindings;
  status = PlanSharing();
  if (status != MSLLM_SUCCESS) {
    GraphLogError() << "pipeline '" << id_ << "': plan sharing failed";
    return status;
  }
  status = PlanBindings(&bindings, &feature_hidden);
  if (status != MSLLM_SUCCESS) {
    GraphLogError() << "pipeline '" << id_ << "': plan bindings failed";
    return status;
  }
  // The first vision graph carries the image geometry, for the mrope nodes;
  // the API layer reads the pixel input geometry through image_decl().
  const GraphNodeBase *vision = nullptr;
  for (const auto &node : nodes_) {
    if (node->FeatureSource()) {
      vision = node.get();
      break;
    }
  }
  int64_t grid_h = 0;
  int64_t grid_w = 0;
  if (vision != nullptr) {
    grid_h = vision->GridHeight();
    grid_w = vision->GridWidth();
  }
  for (std::unique_ptr<GraphNodeBase> &node : nodes_) {
    if (node->NeedsMrope()) {
      if (vision == nullptr) {
        GraphLogError() << "graph '" << node->decl().id << "': mrope needs a vision stage";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      node->SetImageGrid(grid_h, grid_w);
    }
  }
  for (std::unique_ptr<GraphNodeBase> &node : nodes_) {
    status = node->Build();
    if (status != MSLLM_SUCCESS) {
      GraphLogError() << "pipeline '" << id_ << "': node build failed";
      return status;
    }
  }
  status = AttachSharedInputs();
  if (status != MSLLM_SUCCESS) {
    GraphLogError() << "pipeline '" << id_ << "': attach shared inputs failed";
    return status;
  }
  // Node tables and cached pointers come last: a borrower's OnBuild must see
  // the attached buffer of an imported input.
  for (std::unique_ptr<GraphNodeBase> &node : nodes_) {
    status = node->FinishBuild();
    if (status != MSLLM_SUCCESS) {
      GraphLogError() << "pipeline '" << id_ << "': node build failed";
      return status;
    }
    // The output tensor metadata determines the sampling vocabulary width.
    if (node->OnDeviceSampling()) {
      on_device_sampling_ = true;
      sample_vocab_ = std::max(sample_vocab_, node->SampleVocab());
    }
  }
  status = FinishBindings(bindings, feature_hidden);
  if (status != MSLLM_SUCCESS) {
    GraphLogError() << "pipeline '" << id_ << "': finish bindings failed";
    return status;
  }
  // Collect the LoRA graphs after every node has finished building (their
  // buffers exist and are zeroed by FinishBuild). v1: one bin feeds all
  // targets, so every target must declare the same byte size.
  lora_targets_.clear();
  for (std::unique_ptr<GraphNodeBase> &node : nodes_) {
    if (node->HasLora()) {
      lora_targets_.push_back({node.get(), node->LoraBytes()});
    }
  }
  if (lora_targets_.size() > 1) {
    for (const LoraTarget &target : lora_targets_) {
      if (target.bytes != lora_targets_[0].bytes) {
        GraphLogError() << "pipeline '" << id_ << "': graph '" << target.node->decl().id << "' has a lora input of "
                        << target.bytes << " bytes, but another graph declares " << lora_targets_[0].bytes
                        << "; all LoRA graphs must declare the same lora byte size";
        lora_targets_.clear();
        return MSLLM_ERROR_INVALID_ARGS;
      }
    }
  }
  // The manifest declares the adapter size (lora.total_bytes); the graphs
  // declare what their lora input actually accepts. Reconciling the two here,
  // rather than at SetLora, keeps an inconsistent package from ever compiling
  // and lets the execution path trust the compiled byte size.
  if (manifest_.RequiresLora() && !lora_targets_.empty() && lora_targets_[0].bytes != manifest_.lora.total_bytes) {
    GraphLogError() << "pipeline '" << id_ << "': graph '" << lora_targets_[0].node->decl().id
                    << "' has a lora input of " << lora_targets_[0].bytes << " bytes, but manifest lora.total_bytes is "
                    << manifest_.lora.total_bytes;
    lora_targets_.clear();
    return MSLLM_ERROR_MODEL_LOAD;
  }
  compiled_ = true;
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::PrepareRequest(const PipelineRequest &request) {
  if (request.input_ids == nullptr || request.input_len == 0 || request.position < 0) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (context_limit_ > 0 && (request.position > context_limit_ ||
                             request.input_len > static_cast<size_t>(context_limit_ - request.position))) {
    GraphLogError() << "request exceeds logical context limit " << context_limit_;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (scatter_ != nullptr) {
    const MSLlmStatus status = scatter_->PrepareRequest(request);
    if (status != MSLLM_SUCCESS) {
      return status;
    }
  }
  // Per-kind prefix work (e.g. the mrope tables) is the nodes' own.
  for (std::unique_ptr<GraphNodeBase> &node : nodes_) {
    const MSLlmStatus status = node->PrepareRequest(request);
    if (status != MSLLM_SUCCESS) {
      return status;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::LaunchChunk(StagePlan &stage, const PipelineRequest &request, size_t start, size_t valid,
                                  size_t image, PipelineOutput *output) {
  PipelineRequest part = request;
  part.input_ids = request.input_ids + start;
  part.input_len = valid;
  PipelineContext ctx;
  ctx.request = &part;
  ctx.position = request.position + static_cast<int32_t>(start);
  ctx.valid = valid;
  ctx.tail_chunk = start + valid >= request.input_len;
  ctx.image_index = image;
  ctx.output = output;
  ctx.image_row = scatter_ != nullptr ? scatter_->row_of_token() : nullptr;
  ctx.features = scatter_ != nullptr ? scatter_->buf() : nullptr;
  ctx.feature_stride = scatter_ != nullptr ? scatter_->stride() : 0;
  ctx.inputs = stage.inputs.data();
  ctx.input_count = stage.inputs.size();
  ctx.sampling = part.sampling;
  const MSLlmStatus status = nodes_[stage.node_index]->Launch(stage.gear, &ctx);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  // Fixed copies of this stage, over every launched image.
  for (const CopyPlan &copy : stage.copies) {
    const ExecutorBuffer src = nodes_[copy.from_node]->OutputView(copy.from_gear, copy.from_output);
    uint16_t *dst = nullptr;
    if (copy.mode == BindingMode::kWhole) {
      dst = static_cast<uint16_t *>(nodes_[copy.to_node]->InputBuffer(copy.to_gear, copy.to_input).data);
    } else {
      dst = scatter_->buf() + image * scatter_->stride() + copy.dst_offset;
    }
    const size_t bytes = copy.count * sizeof(uint16_t);
    if (dst == nullptr || src.data == nullptr || memcpy_s(dst, bytes, src.data, bytes) != EOK) {
      return MSLLM_ERROR_INTERNAL;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::RunStages(const PipelineRequest &request, PipelineOutput *output, bool step_phase) {
  if (!compiled_) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  const MSLlmStatus prepared = PrepareRequest(request);
  if (prepared != MSLLM_SUCCESS) {
    return prepared;
  }
  int ran = 0;
  for (StagePlan &stage : stages_) {
    const bool is_step = stage.iterate == IterationMode::kPerStep;
    if (is_step != step_phase) {
      continue;
    }
    if (stage.when == StageCondition::kHasImages && request.image_count == 0) {
      continue;
    }
    ran++;
    MSLlmStatus status = MSLLM_SUCCESS;
    switch (stage.iterate) {
      case IterationMode::kOnce:
        status = LaunchChunk(stage, request, 0, request.input_len, 0, output);
        break;
      case IterationMode::kPerImage:
        for (size_t n = 0; n < request.image_count && status == MSLLM_SUCCESS; ++n) {
          status = LaunchChunk(stage, request, 0, request.input_len, n, output);
        }
        break;
      case IterationMode::kPerChunk: {
        const int64_t gear_seq = nodes_[stage.node_index]->gear_seq(stage.gear);
        const size_t chunk = gear_seq > 1 ? static_cast<size_t>(gear_seq) : 1;
        for (size_t start = 0; start < request.input_len && status == MSLLM_SUCCESS; start += chunk) {
          const size_t valid = std::min(chunk, request.input_len - start);
          status = LaunchChunk(stage, request, start, valid, 0, output);
        }
        break;
      }
      case IterationMode::kPerStep:
        if (request.input_len != 1) {
          GraphLogError() << "stage '" << stage.id << "' runs one token per step";
          return MSLLM_ERROR_INVALID_ARGS;
        }
        status = LaunchChunk(stage, request, 0, 1, 0, output);
        break;
      default:
        return MSLLM_ERROR_NOT_SUPPORTED;
    }
    if (status != MSLLM_SUCCESS) {
      GraphLogError() << "stage '" << stage.id << "' failed";
      return status;
    }
  }
  if (ran == 0) {
    GraphLogError() << "pipeline '" << id_ << "' has no stage for the " << (step_phase ? "per_step" : "prompt")
                    << " phase";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::RunPrompt(const PipelineRequest &request, PipelineOutput *output) {
  if (output == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  *output = PipelineOutput{};
  return RunStages(request, output, false);
}

MSLlmStatus Pipeline::RunStep(const PipelineRequest &request, PipelineOutput *output) {
  if (output == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  *output = PipelineOutput{};
  return RunStages(request, output, true);
}

MSLlmStatus Pipeline::Reset() {
  for (std::unique_ptr<GraphNodeBase> &node : nodes_) {
    const MSLlmStatus status = node->Reset();
    if (status != MSLLM_SUCCESS) {
      return status;
    }
  }
  if (scatter_ != nullptr) {
    scatter_->Reset();
  }
  return MSLLM_SUCCESS;
}

const ImageDecl *Pipeline::image_decl() const {
  for (const std::unique_ptr<GraphNodeBase> &node : nodes_) {
    const ImageDecl *decl = node->ImageInput();
    if (decl != nullptr) {
      return decl;
    }
  }
  return nullptr;
}

MSLlmStatus Pipeline::SetLora(const uint8_t *data, size_t bytes) {
  // has_lora() is checked by the public API first; keep a defensive check so
  // a non-LoRA pipeline never copies into a graph input.
  if (lora_targets_.empty()) {
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  if (data == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  // Every target is written from the same block; a target rejecting the size
  // stops the loop, the caller marks the engine failed and MSLLMResetLora
  // restores the all-zero state.
  for (LoraTarget &target : lora_targets_) {
    const MSLlmStatus status = target.node->SetLoraData(data, bytes);
    if (status != MSLLM_SUCCESS) {
      GraphLogError() << "lora input of graph '" << target.node->decl().id << "' rejected a block of " << bytes
                      << " bytes";
      return status;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::SetLora(const std::string &package_path, uint64_t total_bytes) {
  if (lora_targets_.empty()) {
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  if (package_path.empty() || total_bytes == 0) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  MslPackageReader reader;
  std::string error;
  if (!reader.OpenForRead(package_path, &error)) {
    GraphLogError() << "lora package '" << package_path << "': " << error;
    return reader.OpenStatus();
  }
  const auto *weights = reader.Lookup(kLoraWeightsResourceName);
  if (weights == nullptr || weights->size != total_bytes) {
    GraphLogError() << "lora package '" << package_path << "' holds no matching lora_weights.bin";
    return MSLLM_ERROR_MODEL_LOAD;
  }
  const size_t chunk_bytes = static_cast<size_t>(std::min<uint64_t>(kLoraStreamChunkBytes, total_bytes));
  std::vector<uint8_t> chunk(chunk_bytes);
  for (uint64_t offset = 0; offset < total_bytes; offset += chunk_bytes) {
    const size_t size = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, total_bytes - offset));
    MSLlmStatus status =
      reader.ReadEntryRange(kLoraWeightsResourceName, static_cast<size_t>(offset), size, chunk.data(), &error);
    if (status == MSLLM_SUCCESS) {
      for (LoraTarget &target : lora_targets_) {
        status = target.node->WriteLoraChunk(static_cast<size_t>(offset), chunk.data(), size);
        if (status != MSLLM_SUCCESS) {
          GraphLogError() << "lora input of graph '" << target.node->decl().id << "' rejected a " << size
                          << "-byte chunk at " << offset;
          break;
        }
      }
    }
    if (status != MSLLM_SUCCESS) {
      // A partial write leaves the inputs in an unknown mix; zero them so the
      // later Reset (the FAILED recovery path) stays consistent.
      ResetLora();
      return status;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus Pipeline::ResetLora() {
  if (lora_targets_.empty()) {
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  for (LoraTarget &target : lora_targets_) {
    const MSLlmStatus status = target.node->ClearLora();
    if (status != MSLLM_SUCCESS) {
      return status;
    }
  }
  return MSLLM_SUCCESS;
}

}  // namespace pipeline
}  // namespace mslite_llm
