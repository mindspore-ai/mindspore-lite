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

#include "tools/converter/micro/coder/train/training_graph_dumper.h"

#include <algorithm>
#include <ostream>
#include <sstream>

#include "include/errorcode.h"
#include "src/common/file_utils.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
std::string TrainingGraphDumper::EscapeDotLabel(const std::string &label) {
  std::string escaped;
  escaped.reserve(label.size());
  for (auto ch : label) {
    if (ch == '\\' || ch == '"') {
      escaped.push_back('\\');
    }
    escaped.push_back(ch);
  }
  return escaped;
}

std::string TrainingGraphDumper::TensorLabel(const ForwardTensor &tensor) {
  std::ostringstream oss;
  oss << "t" << tensor.id;
  if (!tensor.name.empty()) {
    oss << " " << tensor.name;
  }
  if (tensor.tensor != nullptr) {
    oss << " [";
    const auto &shape = tensor.tensor->shape();
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i != 0) {
        oss << ",";
      }
      oss << shape.at(i);
    }
    oss << "]";
  }
  return oss.str();
}

std::string TrainingGraphDumper::TrainNodeDotName(TrainNodeId node_id) {
  return "train_node_" + std::to_string(node_id);
}

namespace {
std::string GradRoleName(GradTensorRole role) {
  switch (role) {
    case GradTensorRole::kActivationGrad:
      return "ActivationGrad";
    case GradTensorRole::kParameterGrad:
      return "ParameterGrad";
    case GradTensorRole::kLossSeed:
      return "LossSeed";
    case GradTensorRole::kPendingGrad:
      return "PendingGrad";
    case GradTensorRole::kAccumulatedGrad:
      return "AccumulatedGrad";
    case GradTensorRole::kAccumulatedActivationGrad:
      return "AccumulatedActivationGrad";
    case GradTensorRole::kAccumulatedParameterGrad:
      return "AccumulatedParameterGrad";
    default:
      return "UnknownGrad";
  }
}

std::string GradRoleColor(GradTensorRole role) {
  switch (role) {
    case GradTensorRole::kParameterGrad:
    case GradTensorRole::kAccumulatedParameterGrad:
      return "orange";
    case GradTensorRole::kPendingGrad:
      return "red";
    case GradTensorRole::kLossSeed:
      return "purple";
    default:
      return "blue";
  }
}
}  // namespace

void TrainingGraphDumper::DumpTrainNode(std::ostream *ofs, const TrainNode &node) {
  if (ofs == nullptr) {
    return;
  }
  std::string kind;
  std::string shape;
  std::string color;
  switch (node.kind) {
    case TrainNodeKind::kForwardRef:
      kind = "ForwardRef";
      shape = "ellipse";
      break;
    case TrainNodeKind::kLoss:
      kind = "Loss";
      shape = "box";
      break;
    case TrainNodeKind::kBackward:
      kind = "Backward";
      shape = "diamond";
      break;
    case TrainNodeKind::kGradAccum:
      kind = "GradAccum";
      shape = "octagon";
      color = "red";
      break;
    case TrainNodeKind::kOptimizer:
      kind = "Optimizer";
      shape = "component";
      break;
    case TrainNodeKind::kWeightRepack:
      kind = "WeightRepack";
      shape = "component";
      color = "darkgreen";
      break;
    default:
      kind = "Unknown";
      shape = "ellipse";
      break;
  }
  *ofs << "    " << TrainNodeDotName(node.id) << " [shape=" << shape;
  if (!color.empty()) {
    *ofs << ", color=" << color;
  }
  *ofs << ", label=\"" << kind << "\\n" << EscapeDotLabel(node.name);
  if ((node.kind == TrainNodeKind::kForwardRef || node.kind == TrainNodeKind::kBackward) && node.primitive_type != 0) {
    *ofs << "\\nprim=" << node.primitive_type;
  }
  *ofs << "\"];\n";
}

int TrainingGraphDumper::DumpForwardDot(const TrainingGraph &training_graph, const std::string &dot_path) const {
  const std::string dump_dir = lite::GetDirectory(dot_path);
  const std::string dump_name = dot_path.substr(dump_dir.size());
  const std::string real_dir = lite::RealPath(dump_dir.c_str());
  if (real_dir.empty() || dump_name.empty() || dump_name == "." || dump_name == ".." ||
      dump_name.find("..") != std::string::npos || dump_name.find('/') != std::string::npos ||
      dump_name.find('\\') != std::string::npos) {
    MS_LOG(ERROR) << "invalid forward graph dot path: " << dot_path;
    return RET_ERROR;
  }
  std::ostringstream ofs;

  ofs << "digraph ForwardTrainingGraph {\n";
  ofs << "  rankdir=LR;\n";
  ofs << "  node [fontsize=10];\n";

  for (const auto &tensor : training_graph.forward_tensors) {
    if (tensor.is_graph_input) {
      ofs << "  graph_input_" << tensor.id << " [shape=box, label=\"input\\n"
          << EscapeDotLabel(TensorLabel(tensor)) << "\"];\n";
    } else if (tensor.is_const && !tensor.consumers.empty()) {
      ofs << "  const_tensor_" << tensor.id << " [shape=box, style=dashed, label=\"const\\n"
          << EscapeDotLabel(TensorLabel(tensor)) << "\"];\n";
    }
    if (tensor.is_graph_output) {
      ofs << "  graph_output_" << tensor.id << " [shape=box, label=\"output\\n"
          << EscapeDotLabel(TensorLabel(tensor)) << "\"];\n";
    }
  }

  for (const auto &node : training_graph.forward_nodes) {
    ofs << "  node_" << node.id << " [shape=ellipse, label=\"" << node.id << "\\n"
        << EscapeDotLabel(node.name) << "\\nprim=" << node.primitive_type << "\"];\n";
  }

  for (const auto &tensor : training_graph.forward_tensors) {
    std::string producer_name;
    if (tensor.producer != kInvalidTrainNodeId) {
      producer_name = "node_" + std::to_string(tensor.producer);
    } else if (tensor.is_graph_input) {
      producer_name = "graph_input_" + std::to_string(tensor.id);
    } else if (tensor.is_const) {
      producer_name = "const_tensor_" + std::to_string(tensor.id);
    }

    if (!producer_name.empty()) {
      for (auto consumer : tensor.consumers) {
        ofs << "  " << producer_name << " -> node_" << consumer << " [label=\"" << EscapeDotLabel(TensorLabel(tensor))
            << "\"];\n";
      }
      if (tensor.is_graph_output) {
        ofs << "  " << producer_name << " -> graph_output_" << tensor.id << " [label=\""
            << EscapeDotLabel(TensorLabel(tensor)) << "\"];\n";
      }
    }
  }

  ofs << "}\n";
  if (lite::WriteStrToFile(real_dir, dump_name, ofs.str()).empty()) {
    MS_LOG(ERROR) << "open training graph dot file failed: " << dot_path;
    return RET_ERROR;
  }
  MS_LOG(INFO) << "dump forward training graph dot to " << dot_path;
  return RET_OK;
}

int TrainingGraphDumper::DumpTrainingDot(const TrainingGraph &training_graph, const std::string &dot_path) const {
  const std::string dump_dir = lite::GetDirectory(dot_path);
  const std::string dump_name = dot_path.substr(dump_dir.size());
  const std::string real_dir = lite::RealPath(dump_dir.c_str());
  if (real_dir.empty() || dump_name.empty() || dump_name == "." || dump_name == ".." ||
      dump_name.find("..") != std::string::npos || dump_name.find('/') != std::string::npos ||
      dump_name.find('\\') != std::string::npos) {
    MS_LOG(ERROR) << "invalid training graph dot path: " << dot_path;
    return RET_ERROR;
  }
  std::ostringstream ofs;

  ofs << "digraph TrainingGraph {\n";
  ofs << "  rankdir=LR;\n";
  ofs << "  node [fontsize=10];\n";

  const auto dump_region = [&ofs](const std::string &name, const std::string &label,
                                  const std::vector<TrainNode> &nodes) {
    ofs << "  subgraph cluster_" << name << " {\n";
    ofs << "    label=\"" << label << "\";\n";
    ofs << "    color=gray;\n";
    for (const auto &node : nodes) {
      DumpTrainNode(&ofs, node);
    }
    ofs << "  }\n";
  };
  dump_region("forward", "ForwardRef", training_graph.forward_refs);
  dump_region("loss", "Loss", training_graph.loss_nodes);
  dump_region("backward", "Backward", training_graph.backward_nodes);
  dump_region("grad_accum", "GradAccum", training_graph.grad_accum_nodes);
  dump_region("optimizer", "Optimizer", training_graph.optimizer_nodes);

  for (const auto &node : training_graph.optimizer_nodes) {
    for (auto predecessor : node.control_predecessors) {
      ofs << "  " << TrainNodeDotName(predecessor) << " -> " << TrainNodeDotName(node.id)
          << " [style=dotted, color=darkgreen, label=\"control\"];\n";
    }
  }

  std::map<TrainNodeId, TrainNodeId> forward_ref_ids;
  for (const auto &node : training_graph.forward_refs) {
    forward_ref_ids.emplace(node.forward_node_id, node.id);
  }
  for (const auto &tensor : training_graph.forward_tensors) {
    if (tensor.producer == kInvalidTrainNodeId) {
      continue;
    }
    auto producer = forward_ref_ids.find(tensor.producer);
    if (producer == forward_ref_ids.end()) {
      continue;
    }
    for (auto consumer_id : tensor.consumers) {
      auto consumer = forward_ref_ids.find(consumer_id);
      if (consumer != forward_ref_ids.end()) {
        ofs << "  " << TrainNodeDotName(producer->second) << " -> " << TrainNodeDotName(consumer->second)
            << " [label=\"" << EscapeDotLabel(TensorLabel(tensor)) << "\"];\n";
      }
    }
    if (tensor.is_graph_output) {
      for (const auto &loss_node : training_graph.loss_nodes) {
        if (std::find(loss_node.input_tensor_ids.begin(), loss_node.input_tensor_ids.end(), tensor.id) !=
            loss_node.input_tensor_ids.end()) {
          ofs << "  " << TrainNodeDotName(producer->second) << " -> " << TrainNodeDotName(loss_node.id) << " [label=\""
              << EscapeDotLabel(TensorLabel(tensor)) << "\"];\n";
        }
      }
    }
  }

  for (const auto &grad_tensor : training_graph.grad_tensors) {
    const std::string grad_name = "grad_tensor_" + std::to_string(grad_tensor.id);
    const auto role_name = GradRoleName(grad_tensor.role);
    const auto color = GradRoleColor(grad_tensor.role);
    ofs << "  " << grad_name << " [shape=box, style=dashed, color=" << color << ", label=\"" << role_name << "\\n"
        << EscapeDotLabel(grad_tensor.name) << "\"];\n";
    for (auto producer : grad_tensor.producers) {
      ofs << "  " << TrainNodeDotName(producer) << " -> " << grad_name << " [style=dashed, color=" << color << "];\n";
    }
    for (auto consumer : grad_tensor.consumers) {
      ofs << "  " << grad_name << " -> " << TrainNodeDotName(consumer) << " [style=dashed, color=" << color << "];\n";
    }
  }

  for (const auto &item : training_graph.grad_slots) {
    const auto &slot = item.second;
    if (slot.expected_source_count == 0) {
      continue;
    }
    ofs << "  grad_slot_" << item.first << " [shape=note, color=gray, label=\"GradSlot t" << item.first
        << "\\nsources=" << slot.received_source_count << "/" << slot.expected_source_count << "\\nresolved=g";
    if (slot.resolved_grad_id == kInvalidGradTensorId) {
      ofs << "invalid";
    } else {
      ofs << slot.resolved_grad_id;
    }
    ofs << "\"];\n";
  }

  for (auto tensor_id : training_graph.retain_forward_tensors) {
    if (tensor_id < training_graph.forward_tensors.size()) {
      ofs << "  retained_tensor_" << tensor_id << " [shape=note, color=darkgreen, label=\"Retained\\n"
          << EscapeDotLabel(TensorLabel(training_graph.forward_tensors.at(tensor_id))) << "\"];\n";
    }
  }

  ofs << "}\n";
  if (lite::WriteStrToFile(real_dir, dump_name, ofs.str()).empty()) {
    MS_LOG(ERROR) << "open training graph dot file failed: " << dot_path;
    return RET_ERROR;
  }
  MS_LOG(INFO) << "dump training graph dot to " << dot_path;
  return RET_OK;
}
}  // namespace mindspore::lite::micro
