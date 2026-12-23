/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "tools/converter/micro/coder/train/train_session.h"

#include <algorithm>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "include/errorcode.h"
#include "tools/converter/micro/coder/allocator/memory_manager.h"
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/generator/component/component.h"
#include "tools/converter/micro/coder/train/train_generator.h"
#include "tools/converter/micro/coder/train/train_weight_utils.h"
#include "tools/converter/micro/coder/train/training_backend_registry.h"
#include "tools/converter/micro/coder/train/training_graph_builder.h"
#include "tools/converter/micro/coder/train/training_graph_dumper.h"
#include "tools/converter/micro/coder/train/training_graph_scheduler.h"
#include "tools/converter/micro/coder/train/training_memory_analyzer.h"
#include "tools/converter/micro/coder/train/training_memory_dumper.h"
#include "tools/converter/micro/coder/utils/train_utils.h"

namespace mindspore::lite::micro {
int CoderTrainSession::Build() {
  MS_CHECK_RET_CODE(CoderSession::Build(), "code session build failed.");
  if (Configurator::GetInstance()->uses_legacy_train_graph()) {
    if (Configurator::GetInstance()->allocate_memory_type() == AllocateMemoryType::kStatic) {
      MS_LOG(ERROR) << "Legacy Micro training requires dynamic output handle allocation.";
      return RET_NOT_SUPPORT;
    }
    output_plumbing_coders_.clear();
    for (const auto &coder : op_coders_) {
      output_plumbing_coders_.push_back(coder.get());
    }
    if (std::none_of(output_plumbing_coders_.begin(), output_plumbing_coders_.end(), IsOptimizer)) {
      MS_LOG(ERROR) << "Legacy Micro training requires an embedded optimizer. Configure [train] for a forward model.";
      return RET_NOT_SUPPORT;
    }
    MS_CHECK_RET_CODE(coder_graph_->CompileLegacyTrainOutputs(output_plumbing_coders_), "compile legacy train outputs");
    MS_CHECK_RET_CODE(coder_graph_->CompileLegacyEvalOutputs(output_plumbing_coders_), "compile legacy eval outputs");
    return CompileEvalCoders(coder_graph_->GetEvalOutputsMap());
  }
  MS_CHECK_RET_CODE(BuildTrainingGraph(), "BuildTrainingGraph failed");
  MS_CHECK_RET_CODE(CompileOutputPlumbingCoders(), "CompileOutputPlumbingCoders failed");
  MS_CHECK_RET_CODE(CompileTrainNodeCoders(), "CompileTrainNodeCoders failed");
  MS_CHECK_RET_CODE(BuildTrainingMemoryPlan(), "BuildTrainingMemoryPlan failed");
  return RET_OK;
}

int CoderTrainSession::Run(const std::string &model_name) {
  if (Configurator::GetInstance()->uses_legacy_train_graph()) {
    return RunLegacy(model_name);
  }
  MS_LOG(INFO) << "start run op coders";
  int ret = RET_ERROR;
  try {
    ret = Preprocess();
  } catch (const std::exception &exception) {
    MS_LOG(ERROR) << "training preprocess threw an exception: " << exception.what();
    return RET_ERROR;
  }
  MS_CHECK_RET_CODE(ret, "preprocess failed");

  std::string run_stage;
  try {
    run_stage = "assign synthetic loss outputs";
    ret = AssignSyntheticLossOutputs();
    MS_CHECK_RET_CODE(ret, "assign synthetic loss outputs failed");

    run_stage = "compile train outputs";
    ret = coder_graph_->CompileTrainOutputs(output_plumbing_coders_);
    MS_CHECK_RET_CODE(ret, "CompileTrainOutputs failed!");

    run_stage = "compile eval outputs";
    ret = coder_graph_->CompileEvalOutputs(output_plumbing_coders_);
    MS_CHECK_RET_CODE(ret, "CompileEvalOutputs failed!");

    run_stage = "compile eval coders";
    ret = CompileEvalCoders(coder_graph_->GetEvalOutputsMap());
    MS_CHECK_RET_CODE(ret, "CompileEvalCoders failed.");

    run_stage = "forward code";
    ret = DoCode();
    MS_CHECK_RET_CODE(ret, "do code failed");

    run_stage = "training code";
    ret = EmitTrainingCode();
    MS_CHECK_RET_CODE(ret, "do training code failed");

    run_stage = "pass context arguments";
    MS_CHECK_RET_CODE(PassArgsToContext(model_name), "pass context arguments failed.");
  } catch (const std::exception &exception) {
    MS_LOG(ERROR) << "training run threw an exception at " << run_stage << ": " << exception.what();
    return RET_ERROR;
  }
  MS_LOG(INFO) << "run op coders success";
  return RET_OK;
}

int CoderTrainSession::RunLegacy(const std::string &model_name) {
  const char *run_stage = "preprocess";
  try {
    MS_CHECK_RET_CODE(Preprocess(), "legacy training preprocess failed");
    run_stage = "forward code";
    MS_CHECK_RET_CODE(DoCode(), "legacy training code generation failed");
    run_stage = "reserve weight buffer";
    MS_CHECK_RET_CODE(ReserveLegacyWeightBuffer(), "reserve legacy training weight buffer failed");
    run_stage = "pass context arguments";
    return PassArgsToContext(model_name);
  } catch (const std::exception &exception) {
    MS_LOG(ERROR) << "legacy training run threw an exception at " << run_stage << ": " << exception.what();
    return RET_ERROR;
  }
}

int CoderTrainSession::ReserveLegacyWeightBuffer() {
  const auto tensors_map = allocator_->tensors_map();
  auto legacy_weights = allocator_->saved_weights();
  for (auto iter = legacy_weights.begin(); iter != legacy_weights.end();) {
    if (!IsTrainWeightTensor(iter->first, iter->second, tensors_map)) {
      iter = legacy_weights.erase(iter);
    } else {
      ++iter;
    }
  }
  // The legacy graph supplies its own optimizer, so there is no training memory plan to mark writable weights.
  context_->set_updatable_train_weights(legacy_weights);
  const size_t weight_bytes = TrainWeightBufferSize(legacy_weights, tensors_map) + context_->weight_buffer_size();
  if (weight_bytes == 0) {
    return RET_OK;
  }
  const size_t buffer_size = allocator_->total_buffer_size();
  const size_t weight_offset = TrainWeightAlignedOffset(buffer_size);
  if (weight_offset < buffer_size || weight_bytes > SIZE_MAX - weight_offset) {
    return RET_ERROR;
  }
  allocator_->AppendPersistentTrainingMemory(weight_offset - buffer_size + weight_bytes);
  context_->set_train_weight_buffer_addr(kBufferPrefixNameAdd + std::to_string(weight_offset));
  context_->set_train_weight_buffer_size(weight_bytes);
  return RET_OK;
}

int CoderTrainSession::AssignSyntheticLossOutputs() {
  MS_CHECK_TRUE_MSG(loss_node_.coder != nullptr, RET_NULL_PTR, "loss coder is nullptr.");
  for (auto *output : loss_node_.coder->output_tensors()) {
    MS_CHECK_TRUE_MSG(output != nullptr, RET_NULL_PTR, "loss output tensor is nullptr.");
    // Synthetic loss is not part of the original forward op list, so the normal
    // allocator pass cannot see its output. Allocate it after original tensors
    // are planned to keep it as an extra stable workspace output.
    MS_CHECK_RET_CODE(allocator_->AssignWorkspaceTensor(output), "assign loss output workspace failed.");
  }
  return RET_OK;
}

int CoderTrainSession::GenerateCode() {
  MS_LOG(INFO) << "CoderSession::GenerateCode start";
  auto generator = std::make_shared<TrainGenerator>(std::move(context_), forward_code_blocks_, backward_code_blocks_);
  MS_CHECK_PTR(generator);

  int ret = generator->GenerateCode();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "generate code failed";
  }
  MS_LOG(INFO) << "CoderSession::GenerateCode done";
  return ret;
}
int CoderTrainSession::DoCode() {
  int ret = RET_OK;
  size_t last_idx = context_->code_blocks().size();
  for (const auto &op_coder : op_coders_) {
    MS_CHECK_PTR(op_coder);
    MS_LOG(DEBUG) << "code: " << op_coder->name();
    ret = op_coder->DoCode(this->context_.get());
    MS_CHECK_RET_CODE(ret, "do coder " << op_coder->name() << " failed");
    auto code_blocks = context_->code_blocks();
    auto cur_indx = code_blocks.size();
    MS_CHECK_TRUE_MSG(cur_indx > last_idx, RET_ERROR, "append code failed.");
    const bool train_only =
      Configurator::GetInstance()->uses_legacy_train_graph() &&
      std::find(eval_op_coders_.begin(), eval_op_coders_.end(), op_coder.get()) == eval_op_coders_.end();
    for (; last_idx < cur_indx; last_idx++) {
      forward_code_blocks_.emplace_back(code_blocks.at(last_idx), train_only);
    }
  }
  return ret;
}

int CoderTrainSession::AssignMemory() {
  if (Configurator::GetInstance()->uses_legacy_train_graph()) {
    return CoderSession::AssignMemory();
  }
  MS_CHECK_TRUE_MSG(training_memory_plan_ != nullptr, RET_NULL_PTR, "training graph memory plan is nullptr.");
  std::vector<lite::Tensor *> inputs = coder_graph_->input_tensors();
  const auto &labels = coder_graph_->label_tensors();
  inputs.insert(inputs.end(), labels.begin(), labels.end());
  return allocator_->AssignTraining(inputs, coder_graph_->all_tensors(), *training_memory_plan_,
                                    Configurator::GetInstance()->changeable_weights_name());
}

int CoderTrainSession::EmitTrainingCode() {
  MS_CHECK_TRUE_MSG(context_ != nullptr, RET_NULL_PTR, "context is nullptr.");
  MS_CHECK_RET_CODE(FinalizeTrainingMemoryPlan(), "finalize unified training memory plan failed.");
  MS_CHECK_TRUE_MSG(training_graph_ != nullptr && training_memory_plan_ != nullptr, RET_NULL_PTR,
                    "TrainingGraph codegen state is nullptr.");
  TrainingAddressResolver addresses(*training_graph_, *training_memory_plan_, allocator_);
  const auto mode_name = TrainModeName(Configurator::GetInstance()->train_param().train_mode);
  size_t last_idx = context_->code_blocks().size();
  for (const auto &step : training_memory_plan_->schedule.steps) {
    if (step.kind == TrainNodeKind::kForwardRef) {
      continue;
    }
    const auto *node = training_graph_->FindNode(step.node_id);
    if (!(node != nullptr)) {
      MS_LOG(ERROR) << "scheduled TrainingGraph node does not exist: " << step.node_id;
      return RET_ERROR;
    }
    auto coder_iter = train_node_coders_.find(step.node_id);
    if (!(coder_iter != train_node_coders_.end() && coder_iter->second != nullptr)) {
      MS_LOG(ERROR) << mode_name << " TrainNodeCoder is not registered: node=" << node->name
                    << ", kind=" << static_cast<int>(node->kind) << ", primitive_type=" << node->primitive_type;
      return RET_NOT_SUPPORT;
    }
    TrainNodeCodegenContext codegen_context{*node, *training_graph_, *training_memory_plan_, addresses,
                                            Configurator::GetInstance()->train_param()};
    MS_CHECK_RET_CODE(coder_iter->second->Prepare(codegen_context), "prepare TrainNodeCoder failed: " << node->name);
    MS_CHECK_RET_CODE(coder_iter->second->DoCode(codegen_context, context_.get()),
                      "emit TrainNodeCoder failed: " << node->name);
    const auto code_blocks = context_->code_blocks();
    if (!(code_blocks.size() == last_idx + 1)) {
      MS_LOG(ERROR) << "TrainNodeCoder must append exactly one code block: " << node->name;
      return RET_ERROR;
    }
    if (node->kind == TrainNodeKind::kLoss) {
      forward_code_blocks_.emplace_back(code_blocks.at(last_idx), true);
    } else {
      backward_code_blocks_.emplace_back(code_blocks.at(last_idx));
    }
    ++last_idx;
  }
  return RET_OK;
}

int CoderTrainSession::FinalizeTrainingMemoryPlan() {
  MS_CHECK_TRUE_MSG(training_memory_plan_ != nullptr, RET_NULL_PTR, "training graph memory plan is nullptr.");
  std::set<Tensor *> active_train_weights;
  std::set<Tensor *> updatable_train_weight_tensors;
  for (const auto &object : training_memory_plan_->objects) {
    if (object.kind != TrainingMemoryObjectKind::kTrainWeight) {
      continue;
    }
    if (!(object.forward_tensor != nullptr)) {
      MS_LOG(ERROR) << "train-weight object has no forward tensor: " << object.name;
      return RET_NULL_PTR;
    }
    if (!(active_train_weights.emplace(object.forward_tensor).second)) {
      MS_LOG(ERROR) << "duplicate active train-weight object: " << object.name;
      return RET_ERROR;
    }
    if (object.needs_weight_update_buffer) {
      updatable_train_weight_tensors.emplace(object.forward_tensor);
    }
  }

  std::map<std::string, Tensor *> updatable_train_weights;
  std::map<Tensor *, size_t> train_weight_offsets;
  std::set<Tensor *> canonical_updatable_train_weights;
  size_t train_weight_cursor = 0;
  const auto tensors_map = allocator_->tensors_map();
  for (const auto &item : allocator_->saved_weights()) {
    if (!IsTrainWeightTensor(item.first, item.second, tensors_map)) {
      continue;
    }
    if (updatable_train_weight_tensors.find(item.second) == updatable_train_weight_tensors.end()) {
      continue;
    }
    train_weight_cursor = TrainWeightAlignedOffset(train_weight_cursor);
    if (!(canonical_updatable_train_weights.emplace(item.second).second)) {
      MS_LOG(ERROR) << "duplicate updatable train-weight tensor: " << item.second->tensor_name();
      return RET_ERROR;
    }
    if (!(updatable_train_weights.emplace(item.first, item.second).second)) {
      MS_LOG(ERROR) << "duplicate updatable train-weight symbol: " << item.first;
      return RET_ERROR;
    }
    if (!(train_weight_offsets.emplace(item.second, train_weight_cursor).second)) {
      MS_LOG(ERROR) << "duplicate updatable train-weight offset: " << item.second->tensor_name();
      return RET_ERROR;
    }
    train_weight_cursor += item.second->Size();
  }
  if (!(canonical_updatable_train_weights.size() == updatable_train_weight_tensors.size())) {
    MS_LOG(ERROR) << "some updatable train weights have no generated default weight: expected="
                  << updatable_train_weight_tensors.size() << ", mapped=" << canonical_updatable_train_weights.size();
    return RET_ERROR;
  }
  context_->set_updatable_train_weights(updatable_train_weights);
  const size_t train_weight_bytes =
    TrainWeightBufferSize(updatable_train_weights, tensors_map) + context_->weight_buffer_size();
  MS_CHECK_RET_CODE(training_memory_plan_->FinalizeLayout(allocator_->workspace_size(), train_weight_bytes),
                    "finalize TrainingGraph memory layout failed.");
  MS_CHECK_RET_CODE(training_memory_plan_->BindTrainWeightOffsets(train_weight_offsets),
                    "bind canonical train-weight offsets failed.");
  MS_CHECK_RET_CODE(training_memory_plan_->Validate(), "validate TrainingGraph memory layout failed.");
  allocator_->AppendPersistentTrainingMemory(training_memory_plan_->persistent_bytes);
  if (training_memory_plan_->optimizer_state_bytes > 0) {
    context_->set_train_optimizer_state_addr(kBufferPrefixNameAdd +
                                             std::to_string(training_memory_plan_->optimizer_state_offset));
    context_->set_train_optimizer_state_size(training_memory_plan_->optimizer_state_bytes);
  }
  if (training_memory_plan_->train_weight_bytes > 0) {
    context_->set_train_weight_buffer_addr(kBufferPrefixNameAdd +
                                           std::to_string(training_memory_plan_->train_weight_offset));
    context_->set_train_weight_buffer_size(training_memory_plan_->train_weight_bytes);
  }
  if (Configurator::GetInstance()->train_param().dump_training_graph) {
    std::string json_path = Configurator::GetInstance()->code_path();
    if (!json_path.empty() && json_path.back() != '/' && json_path.back() != '\\') {
      json_path += "/";
    }
    json_path += "training_memory.json";
    TrainingMemoryDumper dumper;
    MS_CHECK_RET_CODE(dumper.DumpJson(*training_memory_plan_, json_path),
                      "dump finalized training memory plan failed.");
  }
  return RET_OK;
}

int CoderTrainSession::UpdateCodeBlocksWithFlag() {
  auto code_blocks = context_->code_blocks();
  size_t block_index = 0;
  for (auto &item : forward_code_blocks_) {
    MS_CHECK_TRUE_MSG(block_index < code_blocks.size(), RET_ERROR, "code blocks size is unmatched.");
    item.first = code_blocks.at(block_index++);
  }
  for (auto &block : backward_code_blocks_) {
    MS_CHECK_TRUE_MSG(block_index < code_blocks.size(), RET_ERROR, "code blocks size is unmatched.");
    block = code_blocks.at(block_index++);
  }
  MS_CHECK_TRUE_MSG(block_index == code_blocks.size(), RET_ERROR, "code blocks size is unmatched.");
  return RET_OK;
}

int CoderTrainSession::PassArgsToContext(const std::string &model_name) {
  int ret = CoderSession::PassArgsToContext(model_name);
  MS_CHECK_RET_CODE(ret, "PassArgsToContext failed");
  if (Configurator::GetInstance()->debug_mode()) {
    ret = UpdateCodeBlocksWithFlag();
    MS_CHECK_RET_CODE(ret, "update train code blocks failed.");
  }
  context_->set_graph_labels(coder_graph_->label_tensors());
  context_->set_graph_train_outputs(coder_graph_->train_output_tensors());
  context_->set_graph_eval_outputs(coder_graph_->eval_output_tensors());
  context_->set_model_name(model_name);
  return ret;
}

int CoderTrainSession::FindEvalCoders(OperatorCoder *coder, bool legacy) {
  if (coder == nullptr || std::find(eval_op_coders_.begin(), eval_op_coders_.end(), coder) != eval_op_coders_.end()) {
    return RET_OK;
  }
  // Check before filtering loss nodes, including those reached through intermediate operators.
  const bool is_loss = IsLossCoder(coder);
  if (legacy && (is_loss || IsMaskOutput(coder) || IsGradCoder(coder))) {
    MS_LOG(ERROR) << "Legacy eval depends on a training node: " << coder->name();
    return RET_NOT_SUPPORT;
  }
  for (auto *input : coder->input_ops()) {
    int ret = FindEvalCoders(input, legacy);
    if (ret != RET_OK) {
      return ret;
    }
  }
  if (!is_loss) {
    eval_op_coders_.emplace_back(coder);
  }
  return RET_OK;
}

int CoderTrainSession::BuildTrainingGraph() {
  MS_CHECK_TRUE_MSG(coder_graph_ != nullptr, RET_NULL_PTR, "coder graph is nullptr.");
  training_graph_ = std::make_unique<TrainingGraph>();
  MS_CHECK_PTR(training_graph_);

  TrainingGraphBuilder builder;
  int ret = builder.Build(*coder_graph_, op_coders_, training_graph_.get());
  MS_CHECK_RET_CODE(ret, "build training graph failed.");

  if (Configurator::GetInstance()->train_param().dump_training_graph) {
    std::string dot_path = Configurator::GetInstance()->code_path();
    if (!dot_path.empty() && dot_path.back() != '/' && dot_path.back() != '\\') {
      dot_path += "/";
    }
    dot_path += "forward_graph.dot";
    TrainingGraphDumper dumper;
    ret = dumper.DumpForwardDot(*training_graph_, dot_path);
    MS_CHECK_RET_CODE(ret, "dump forward training graph failed.");
    dot_path.erase(dot_path.size() - std::string("forward_graph.dot").size());
    dot_path += "training_graph.dot";
    ret = dumper.DumpTrainingDot(*training_graph_, dot_path);
    MS_CHECK_RET_CODE(ret, "dump training graph failed.");
  }
  return RET_OK;
}

int CoderTrainSession::BuildTrainingMemoryPlan() {
  MS_CHECK_TRUE_MSG(training_graph_ != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  MS_CHECK_TRUE_MSG(loss_node_.coder != nullptr, RET_NULL_PTR, "synthetic loss coder is nullptr.");
  training_memory_plan_ = std::make_unique<TrainingGraphMemoryPlan>();
  MS_CHECK_PTR(training_memory_plan_);

  TrainingGraphScheduler scheduler;
  TrainingExecutionSchedule schedule;
  int ret = RET_ERROR;
  try {
    ret = scheduler.Build(*training_graph_, &schedule);
  } catch (const std::exception &exception) {
    MS_LOG(ERROR) << "build training execution schedule threw an exception: " << exception.what();
    return RET_ERROR;
  }
  MS_CHECK_RET_CODE(ret, "build training execution schedule failed.");

  TrainingMemoryAnalyzer analyzer;
  try {
    ret = analyzer.Analyze(*training_graph_, schedule, loss_node_.coder->output_tensors(), training_memory_plan_.get());
  } catch (const std::exception &exception) {
    MS_LOG(ERROR) << "analyze training graph memory threw an exception: " << exception.what();
    return RET_ERROR;
  }
  MS_CHECK_RET_CODE(ret, "analyze training graph memory failed.");
  MS_CHECK_RET_CODE(AppendTrainNodeScratchObjects(), "append train-node scratch objects failed.");
  MemoryManager memory_manager;
  try {
    ret =
      memory_manager.AssignMemory(&training_memory_plan_->objects, &training_memory_plan_->reusable_graph_arena_bytes,
                                  &training_memory_plan_->persistent_bytes);
  } catch (const std::exception &exception) {
    MS_LOG(ERROR) << "assign TrainingGraph memory objects threw an exception: " << exception.what();
    return RET_ERROR;
  }
  MS_CHECK_RET_CODE(ret, "assign TrainingGraph memory objects failed.");
  training_memory_plan_->total_bytes =
    training_memory_plan_->reusable_graph_arena_bytes + training_memory_plan_->persistent_bytes;
  if (Configurator::GetInstance()->train_param().dump_training_graph) {
    std::string json_path = Configurator::GetInstance()->code_path();
    if (!json_path.empty() && json_path.back() != '/' && json_path.back() != '\\') {
      json_path += "/";
    }
    json_path += "training_memory.json";
    TrainingMemoryDumper dumper;
    MS_CHECK_RET_CODE(dumper.DumpJson(*training_memory_plan_, json_path), "dump training memory plan failed.");
  }
  return RET_OK;
}

int CoderTrainSession::AppendTrainNodeScratchObjects() {
  MS_CHECK_TRUE_MSG(training_graph_ != nullptr && training_memory_plan_ != nullptr, RET_NULL_PTR,
                    "training scratch planning state is nullptr.");
  const auto &train_param = Configurator::GetInstance()->train_param();
  for (const auto &step : training_memory_plan_->schedule.steps) {
    if (step.kind == TrainNodeKind::kForwardRef) {
      continue;
    }
    const auto *node = training_graph_->FindNode(step.node_id);
    if (!(node != nullptr)) {
      MS_LOG(ERROR) << "scratch query node does not exist: " << step.node_id;
      return RET_ERROR;
    }
    auto coder_iter = train_node_coders_.find(step.node_id);
    if (!(coder_iter != train_node_coders_.end() && coder_iter->second != nullptr)) {
      MS_LOG(ERROR) << "scratch query TrainNodeCoder is not registered: " << node->name;
      return RET_NOT_SUPPORT;
    }
    size_t bytes = 0;
    const TrainNodeScratchQueryContext query_context{*node, *training_graph_, train_param};
    MS_CHECK_RET_CODE(coder_iter->second->QueryScratchBytes(query_context, &bytes),
                      "query train-node scratch bytes failed: " << node->name);
    if (bytes == 0) {
      continue;
    }
    TrainingMemoryObject object;
    object.id = training_memory_plan_->objects.size();
    object.name = node->name + "_scratch";
    object.kind = TrainingMemoryObjectKind::kScratch;
    object.lifetime = TrainingMemoryLifetimeKind::kTemporary;
    object.data_type = kNumberTypeFloat32;
    object.bytes = bytes;
    object.alignment = kDefaultTrainingMemoryAlignment;
    object.first_use = step.index;
    object.last_use = step.index;
    object.producers.emplace_back(node->id);
    object.consumers.emplace_back(node->id);
    if (!(training_memory_plan_->scratch_object_ids.emplace(node->id, object.id).second)) {
      MS_LOG(ERROR) << "duplicate train-node scratch object: " << node->name;
      return RET_ERROR;
    }
    training_memory_plan_->objects.emplace_back(std::move(object));
  }
  return RET_OK;
}

int CoderTrainSession::CompileOutputPlumbingCoders() {
  MS_CHECK_TRUE_MSG(training_graph_ != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  output_plumbing_coders_.clear();
  MS_CHECK_TRUE_MSG(training_graph_->loss_nodes.size() == 1, RET_ERROR,
                    "training graph must contain exactly one loss node for the "
                    "compatibility codegen bridge.");
  auto &loss_train_node = training_graph_->loss_nodes.front();
  MS_CHECK_TRUE_MSG(loss_train_node.forward_node != nullptr, RET_NULL_PTR,
                    "loss input forward node is nullptr in training graph.");
  OperatorCoder *loss_input_coder = loss_train_node.forward_node->op_coder;
  MS_CHECK_TRUE_MSG(loss_input_coder != nullptr, RET_NULL_PTR, "loss input coder is nullptr in training graph.");
  MS_CHECK_RET_CODE(
    CreateSyntheticLossNode(coder_graph_.get(), loss_input_coder, Configurator::GetInstance()->target(), &loss_node_),
    "create synthetic loss node coder failed");
  loss_train_node.op_coder = loss_node_.coder.get();
  output_plumbing_coders_.emplace_back(loss_train_node.op_coder);
  for (const auto &forward_coder : op_coders_) {
    MS_CHECK_TRUE_MSG(forward_coder != nullptr, RET_NULL_PTR, "forward output-plumbing coder is nullptr.");
    output_plumbing_coders_.emplace_back(forward_coder.get());
  }
  return RET_OK;
}

int CoderTrainSession::CompileTrainNodeCoders() {
  MS_CHECK_TRUE_MSG(training_graph_ != nullptr, RET_NULL_PTR, "training graph is nullptr.");
  train_node_coders_.clear();
  const auto mode = Configurator::GetInstance()->train_param().train_mode;
  const auto mode_name = TrainModeName(mode);
  const std::vector<const std::vector<TrainNode> *> regions = {
    &training_graph_->loss_nodes, &training_graph_->backward_nodes, &training_graph_->grad_accum_nodes,
    &training_graph_->optimizer_nodes};
  for (const auto *region : regions) {
    for (const auto &node : *region) {
      auto coder = CreateTrainNodeCoderForMode(mode, node);
      if (!(coder != nullptr)) {
        MS_LOG(ERROR) << mode_name << " TrainNodeCoder is not registered: node=" << node.name
                      << ", kind=" << static_cast<int>(node.kind) << ", primitive_type=" << node.primitive_type;
        return RET_NOT_SUPPORT;
      }
      if (!(train_node_coders_.emplace(node.id, std::move(coder)).second)) {
        MS_LOG(ERROR) << "duplicate TrainNodeCoder node id: " << node.id;
        return RET_ERROR;
      }
    }
  }
  return RET_OK;
}

int CoderTrainSession::CompileEvalCoders(const std::map<std::string, std::vector<Tensor *>> &eval_outputs_map) {
  const bool legacy = Configurator::GetInstance()->uses_legacy_train_graph();
  eval_op_coders_.clear();
  for (const auto &item : eval_outputs_map) {
    std::string kernel_name = item.first;
    auto iter = std::find_if(output_plumbing_coders_.begin(), output_plumbing_coders_.end(),
                             [&kernel_name](const OperatorCoder *coder) { return (coder->name() == kernel_name); });
    MS_CHECK_TRUE_MSG(iter != output_plumbing_coders_.end(), RET_ERROR, "can't find output coder in Eval mode.");
    MS_CHECK_TRUE_MSG(*iter != nullptr, RET_ERROR, "find output coder in Eval mode.");
    int ret = FindEvalCoders(*iter, legacy);
    if (ret != RET_OK) {
      return ret;
    }
  }
  if (legacy) {
    if (eval_op_coders_.empty()) {
      MS_LOG(ERROR) << "No forward operators found for legacy eval.";
      return RET_NOT_SUPPORT;
    }
  } else if (eval_op_coders_.empty()) {
    eval_op_coders_ = output_plumbing_coders_;
  }
  return RET_OK;
}
}  // namespace mindspore::lite::micro
