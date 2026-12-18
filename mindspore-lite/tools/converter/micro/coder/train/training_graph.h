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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_GRAPH_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_GRAPH_H_

#include <cstddef>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "include/model.h"
#include "src/tensor.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/train/training_graph_types.h"

namespace mindspore::lite::micro {

enum class GradTensorRole {
  kActivationGrad = 0,
  kParameterGrad = 1,
  kLossSeed = 2,
  kPendingGrad = 3,
  kAccumulatedGrad = 4,
  kAccumulatedActivationGrad = 5,
  kAccumulatedParameterGrad = 6,
  kUnknown = 99,
};

enum class WeightFrozenPolicy {
  kUnset = 0,
  kTrainable = 1,
  kFrozen = 2,
};

struct ForwardNode {
  TrainNodeId id{kInvalidTrainNodeId};
  std::string name;
  int primitive_type{0};
  const LiteGraph::Node *lite_node{nullptr};
  OperatorCoder *op_coder{nullptr};
  std::vector<TrainTensorId> inputs;
  std::vector<TrainTensorId> outputs;
};

struct ForwardTensor {
  TrainTensorId id{0};
  std::string name;
  Tensor *tensor{nullptr};
  bool is_graph_input{false};
  bool is_graph_output{false};
  bool is_const{false};
  // Set by GradRule-selected trainable_input_indices for the current backward graph.
  // This means the weight is active in optimizer/parameter-gradient planning,
  // not merely present in saved_weights/model_params[] or the RAM weight layout.
  bool is_active_train_weight{false};
  WeightFrozenPolicy weight_frozen_policy{WeightFrozenPolicy::kUnset};
  TrainNodeId producer{kInvalidTrainNodeId};
  std::vector<TrainNodeId> consumers;
};

struct GradTensor {
  GradTensorId id{kInvalidGradTensorId};
  TrainTensorId forward_tensor_id{0};
  GradTensorRole role{GradTensorRole::kUnknown};
  std::string name;
  TypeId data_type{kTypeUnknown};
  std::vector<int> shape;
  Tensor *forward_tensor{nullptr};
  std::vector<TrainNodeId> producers;
  std::vector<TrainNodeId> consumers;
};

struct TrainNode {
  TrainNodeId id{kInvalidTrainNodeId};
  TrainNodeKind kind{TrainNodeKind::kUnknown};
  TrainExecutionPhase phase{TrainExecutionPhase::kUnknown};
  std::string name;
  int primitive_type{0};

  TrainNodeId forward_node_id{kInvalidTrainNodeId};
  const ForwardNode *forward_node{nullptr};
  OperatorCoder *op_coder{nullptr};

  std::vector<TrainTensorId> input_tensor_ids;
  std::vector<TrainTensorId> output_tensor_ids;
  std::vector<GradTensorId> input_grad_ids;
  std::vector<GradTensorId> output_grad_ids;
  std::vector<TrainTensorId> required_forward_tensor_ids;
  std::vector<TrainNodeId> control_predecessors;
};

struct GradSlot {
  TrainTensorId forward_tensor_id{0};
  size_t expected_source_count{0};
  size_t received_source_count{0};
  std::vector<GradTensorId> contribution_grad_ids;
  GradTensorId resolved_grad_id{kInvalidGradTensorId};
  bool requires_accumulation{false};
  bool resolved{false};
};

class TrainingGraph {
 public:
  void Clear();
  const TrainNode *FindNode(TrainNodeId node_id) const;

  std::vector<ForwardNode> forward_nodes;
  std::vector<ForwardTensor> forward_tensors;

  std::vector<TrainNode> forward_refs;
  std::vector<TrainNode> loss_nodes;
  std::vector<TrainNode> backward_nodes;
  std::vector<TrainNode> grad_accum_nodes;
  std::vector<TrainNode> optimizer_nodes;
  std::vector<GradTensor> grad_tensors;

  std::map<TrainTensorId, GradTensorId> grad_map;
  std::map<TrainTensorId, std::vector<GradTensorId>> pending_grads;
  std::map<TrainTensorId, GradSlot> grad_slots;
  std::set<TrainTensorId> retain_forward_tensors;
  std::set<TrainNodeId> active_forward_nodes;
  std::set<TrainTensorId> active_forward_tensors;
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_GRAPH_H_
