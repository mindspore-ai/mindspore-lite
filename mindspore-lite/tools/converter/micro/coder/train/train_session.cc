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
#include <map>
#include <utility>
#include <string>
#include <vector>
#include <algorithm>
#include <memory>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/utils/train_utils.h"
#include "tools/converter/micro/coder/train/train_generator.h"

namespace mindspore::lite::micro {
namespace {
OperatorCoder *FindGraphOutputCoder(const std::vector<std::unique_ptr<OperatorCoder>> &op_coders,
                                    const std::vector<Tensor *> &graph_outputs) {
  if (graph_outputs.size() != 1 || graph_outputs.front() == nullptr) {
    return nullptr;
  }
  Tensor *graph_output = graph_outputs.front();
  auto iter = std::find_if(op_coders.begin(), op_coders.end(), [graph_output](const auto &op_coder) {
    if (op_coder == nullptr) {
      return false;
    }
    auto outputs = op_coder->output_tensors();
    return std::find(outputs.begin(), outputs.end(), graph_output) != outputs.end();
  });
  return iter == op_coders.end() ? nullptr : iter->get();
}
}  // namespace

int CoderTrainSession::Build() {
  int ret = CoderSession::Build();
  MS_CHECK_RET_CODE(ret, "code session build failed.");
  MS_CHECK_RET_CODE(CompileTrainCoders(), "CompileTrainCoders failed");
  MS_CHECK_RET_CODE(coder_graph_->CompileTrainOutputs(train_op_coders_), "CompileTrainOutputs failed!");
  MS_CHECK_RET_CODE(coder_graph_->CompileEvalOutputs(train_op_coders_), "CompileEvalOutputs failed!");
  MS_CHECK_RET_CODE(CompileEvalCoders(coder_graph_->GetEvalOutputsMap()), "CompileTrainCoders failed.");
  return RET_OK;
}

int CoderTrainSession::Run(const std::string &model_name) {
  MS_LOG(INFO) << "start run op coders";
  int ret = Preprocess();
  MS_CHECK_RET_CODE(ret, "preprocess failed");

  ret = AssignSyntheticLossOutputs();
  MS_CHECK_RET_CODE(ret, "assign synthetic loss outputs failed");

  ret = coder_graph_->CompileTrainOutputs(train_op_coders_);
  MS_CHECK_RET_CODE(ret, "CompileTrainOutputs failed!");

  ret = coder_graph_->CompileEvalOutputs(train_op_coders_);
  MS_CHECK_RET_CODE(ret, "CompileEvalOutputs failed!");

  ret = CompileEvalCoders(coder_graph_->GetEvalOutputsMap());
  MS_CHECK_RET_CODE(ret, "CompileEvalCoders failed.");

  ret = DoCode();
  MS_CHECK_RET_CODE(ret, "do code failed");

  ret = DoTrainingCode();
  MS_CHECK_RET_CODE(ret, "do training code failed");

  PassArgsToContext(model_name);
  MS_LOG(INFO) << "run op coders success";
  return RET_OK;
}

int CoderTrainSession::AssignSyntheticLossOutputs() {
  MS_CHECK_TRUE_MSG(loss_node_.coder != nullptr, RET_NULL_PTR, "loss coder is nullptr.");
  for (auto *output : loss_node_.coder->output_tensors()) {
    MS_CHECK_TRUE_MSG(output != nullptr, RET_NULL_PTR, "loss output tensor is nullptr.");
    // Synthetic loss is not part of the original forward op list, so the normal allocator pass cannot see its output.
    // Allocate it after original tensors are planned to keep it as an extra stable workspace output.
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
    for (; last_idx < cur_indx; last_idx++) {
      forward_code_blocks_.emplace_back(code_blocks.at(last_idx), false);
    }
  }
  return ret;
}

int CoderTrainSession::DoTrainingCode() {
  MS_CHECK_TRUE_MSG(context_ != nullptr, RET_NULL_PTR, "context is nullptr.");
  TrainingMemoryPlan training_memory_plan;
  for (auto *train_coder : train_op_coders_) {
    MS_CHECK_PTR(train_coder);
    MS_LOG(DEBUG) << "collect training memory info: " << train_coder->name();
    int ret = train_coder->CollectTrainingInfo(&training_memory_plan);
    MS_CHECK_RET_CODE(ret, "collect training info for " << train_coder->name() << " failed");
  }
  // Add a model-level block for the RAM copy of generated const weights.
  // The generated Init function uses this block as m*_weight.
  training_memory_plan.SetTrainWeightBufferBytes(
    TrainWeightBufferSize(allocator_->saved_weights(), allocator_->tensors_map()) + context_->weight_buffer_size());
  int ret = training_memory_plan.Finalize();
  MS_CHECK_RET_CODE(ret, "finalize training memory plan failed");
  void *training_buffer = nullptr;
  if (training_memory_plan.total_train_bytes() > 0) {
    training_buffer = allocator_->Malloc(kNumberTypeUInt8, training_memory_plan.total_train_bytes(), kWorkspace);
    MS_CHECK_TRUE_MSG(training_buffer != nullptr, RET_NULL_PTR, "malloc training buffer failed.");
  }
  training_memory_plan.SetBase(training_buffer);
  std::string training_buffer_addr;
  if (training_memory_plan.optimizer_state_bytes() > 0 || training_memory_plan.train_weight_buffer_bytes() > 0) {
    training_buffer_addr = allocator_->GetRuntimeAddr(training_buffer);
    MS_CHECK_TRUE_MSG(!training_buffer_addr.empty(), RET_ERROR, "training buffer runtime address is empty.");
  }
  if (training_memory_plan.optimizer_state_bytes() > 0) {
    context_->set_train_optimizer_state_addr("((uint8_t *)(" + training_buffer_addr + ") + " +
                                             std::to_string(training_memory_plan.optimizer_state_offset()) + ")");
    context_->set_train_optimizer_state_size(training_memory_plan.optimizer_state_bytes());
  }
  if (training_memory_plan.train_weight_buffer_bytes() > 0) {
    context_->set_train_weight_buffer_addr("((uint8_t *)(" + training_buffer_addr + ") + " +
                                           std::to_string(training_memory_plan.train_weight_buffer_offset()) + ")");
    context_->set_train_weight_buffer_size(training_memory_plan.train_weight_buffer_bytes());
  }

  size_t last_idx = context_->code_blocks().size();
  auto append_loss_code_blocks = [this, &last_idx]() {
    auto code_blocks = context_->code_blocks();
    for (; last_idx < code_blocks.size(); last_idx++) {
      forward_code_blocks_.emplace_back(code_blocks.at(last_idx), true);
    }
  };
  auto append_backward_code_blocks = [this, &last_idx]() {
    auto code_blocks = context_->code_blocks();
    for (; last_idx < code_blocks.size(); last_idx++) {
      backward_code_blocks_.emplace_back(code_blocks.at(last_idx));
    }
  };

  for (auto *train_coder : train_op_coders_) {
    MS_CHECK_PTR(train_coder);
    train_coder->SetTrainingMemory(training_memory_plan.GetMemory(train_coder->name()));
    MS_LOG(DEBUG) << "training code: " << train_coder->name();
    ret = train_coder->DoTrainingCode(context_.get());
    MS_CHECK_RET_CODE(ret, "do training coder " << train_coder->name() << " failed");
    if (train_coder == loss_node_.coder.get()) {
      append_loss_code_blocks();
    } else {
      append_backward_code_blocks();
    }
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

void CoderTrainSession::FindEvalCoders(OperatorCoder *coder) {
  if (coder == nullptr) {
    return;
  }
  if (std::find(eval_op_coders_.begin(), eval_op_coders_.end(), coder) ==
      eval_op_coders_.end()) {  // kernel is not already in vector
    for (auto in_coder : coder->input_ops()) {
      FindEvalCoders(in_coder);
    }
    if (!IsLossCoder(coder)) {
      eval_op_coders_.emplace_back(coder);
    }
  }
}

int CoderTrainSession::CompileTrainCoders() {
  train_op_coders_.clear();
  OperatorCoder *loss_input_coder = FindGraphOutputCoder(op_coders_, coder_graph_->output_tensors());
  MS_CHECK_TRUE_MSG(loss_input_coder != nullptr, RET_ERROR, "can't find graph output coder for synthetic loss input.");
  MS_CHECK_RET_CODE(
    CreateSyntheticLossNode(coder_graph_.get(), loss_input_coder, Configurator::GetInstance()->target(), &loss_node_),
    "create synthetic loss node coder failed");
  train_op_coders_.emplace_back(loss_node_.coder.get());
  for (auto iter = op_coders_.rbegin(); iter != op_coders_.rend(); ++iter) {
    MS_CHECK_PTR(*iter);
    train_op_coders_.emplace_back(iter->get());
  }
  return RET_OK;
}

int CoderTrainSession::CompileEvalCoders(const std::map<std::string, std::vector<Tensor *>> &eval_outputs_map) {
  eval_op_coders_.clear();
  for (const auto &item : eval_outputs_map) {
    std::string kernel_name = item.first;
    auto iter = std::find_if(train_op_coders_.begin(), train_op_coders_.end(),
                             [&kernel_name](const OperatorCoder *coder) { return (coder->name() == kernel_name); });
    MS_CHECK_TRUE_MSG(iter != train_op_coders_.end(), RET_ERROR, "can't find output coder in Eval mode.");
    MS_CHECK_TRUE_MSG(*iter != nullptr, RET_ERROR, "find output coder in Eval mode.");
    (void)FindEvalCoders(*iter);
  }
  if (eval_op_coders_.empty()) {
    eval_op_coders_ = train_op_coders_;
  }
  return RET_OK;
}
}  // namespace mindspore::lite::micro
