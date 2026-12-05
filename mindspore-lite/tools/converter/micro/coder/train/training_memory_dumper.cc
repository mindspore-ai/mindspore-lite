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

#include "tools/converter/micro/coder/train/training_memory_dumper.h"

#include <ostream>
#include <sstream>
#include <string>

#include "include/errorcode.h"
#include "src/common/file_utils.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
namespace {
std::string EscapeJson(const std::string &value) {
  std::string escaped;
  escaped.reserve(value.size());
  for (auto ch : value) {
    switch (ch) {
      case '\\':
        escaped += "\\\\";
        break;
      case '"':
        escaped += "\\\"";
        break;
      case '\n':
        escaped += "\\n";
        break;
      case '\r':
        escaped += "\\r";
        break;
      case '\t':
        escaped += "\\t";
        break;
      default:
        escaped.push_back(ch);
        break;
    }
  }
  return escaped;
}

std::string NodeKindName(TrainNodeKind kind) {
  switch (kind) {
    case TrainNodeKind::kForwardRef:
      return "forward_ref";
    case TrainNodeKind::kLoss:
      return "loss";
    case TrainNodeKind::kBackward:
      return "backward";
    case TrainNodeKind::kGradAccum:
      return "grad_accum";
    case TrainNodeKind::kOptimizer:
      return "optimizer";
    case TrainNodeKind::kWeightRepack:
      return "weight_repack";
    default:
      return "unknown";
  }
}

std::string PhaseName(TrainExecutionPhase phase) {
  switch (phase) {
    case TrainExecutionPhase::kForward:
      return "forward";
    case TrainExecutionPhase::kLoss:
      return "loss";
    case TrainExecutionPhase::kBackward:
      return "backward";
    case TrainExecutionPhase::kOptimizer:
      return "optimizer";
    default:
      return "unknown";
  }
}

std::string ObjectKindName(TrainingMemoryObjectKind kind) {
  switch (kind) {
    case TrainingMemoryObjectKind::kForwardActivation:
      return "forward_activation";
    case TrainingMemoryObjectKind::kLossOutput:
      return "loss_output";
    case TrainingMemoryObjectKind::kActivationGrad:
      return "activation_grad";
    case TrainingMemoryObjectKind::kPendingGrad:
      return "pending_grad";
    case TrainingMemoryObjectKind::kAccumulatedActivationGrad:
      return "accumulated_activation_grad";
    case TrainingMemoryObjectKind::kParameterGrad:
      return "parameter_grad";
    case TrainingMemoryObjectKind::kAccumulatedParameterGrad:
      return "accumulated_parameter_grad";
    case TrainingMemoryObjectKind::kScratch:
      return "scratch";
    case TrainingMemoryObjectKind::kOptimizerState:
      return "optimizer_state";
    case TrainingMemoryObjectKind::kTrainWeight:
      return "train_weight";
    default:
      return "unknown";
  }
}

std::string OptimizerStateRoleName(OptimizerStateRole role) {
  switch (role) {
    case OptimizerStateRole::kMomentum:
      return "momentum";
    case OptimizerStateRole::kAdamFirstMoment:
      return "adam_first_moment";
    case OptimizerStateRole::kAdamSecondMoment:
      return "adam_second_moment";
    case OptimizerStateRole::kAdamStep:
      return "adam_step";
    default:
      return "unknown";
  }
}

std::string LifetimeName(TrainingMemoryLifetimeKind lifetime) {
  switch (lifetime) {
    case TrainingMemoryLifetimeKind::kExternal:
      return "external";
    case TrainingMemoryLifetimeKind::kTemporary:
      return "temporary";
    case TrainingMemoryLifetimeKind::kStepPersistent:
      return "step_persistent";
    case TrainingMemoryLifetimeKind::kModelPersistent:
      return "model_persistent";
    default:
      return "unknown";
  }
}

void DumpNodeIds(std::ostream *ofs, const std::vector<TrainNodeId> &node_ids) {
  if (ofs == nullptr) {
    return;
  }
  *ofs << "[";
  for (size_t index = 0; index < node_ids.size(); ++index) {
    if (index != 0) {
      *ofs << ", ";
    }
    *ofs << node_ids.at(index);
  }
  *ofs << "]";
}
}  // namespace

int TrainingMemoryDumper::DumpJson(const TrainingGraphMemoryPlan &memory_plan, const std::string &json_path) const {
  const std::string dump_dir = lite::GetDirectory(json_path);
  const std::string dump_name = json_path.substr(dump_dir.size());
  const std::string real_dir = lite::RealPath(dump_dir.c_str());
  if (real_dir.empty() || dump_name.empty() || dump_name == "." || dump_name == ".." ||
      dump_name.find("..") != std::string::npos || dump_name.find('/') != std::string::npos ||
      dump_name.find('\\') != std::string::npos) {
    MS_LOG(ERROR) << "invalid training memory json path: " << json_path;
    return RET_ERROR;
  }
  std::ostringstream ofs;
  ofs << "{\n";
  ofs << "  \"reusable_graph_arena_bytes\": " << memory_plan.reusable_graph_arena_bytes << ",\n";
  ofs << "  \"workspace_peak_bytes\": " << memory_plan.workspace_peak_bytes << ",\n";
  ofs << "  \"persistent_bytes\": " << memory_plan.persistent_bytes << ",\n";
  ofs << "  \"optimizer_state_offset\": " << memory_plan.optimizer_state_offset << ",\n";
  ofs << "  \"optimizer_state_bytes\": " << memory_plan.optimizer_state_bytes << ",\n";
  ofs << "  \"train_weight_offset\": " << memory_plan.train_weight_offset << ",\n";
  ofs << "  \"train_weight_bytes\": " << memory_plan.train_weight_bytes << ",\n";
  ofs << "  \"total_bytes\": " << memory_plan.total_bytes << ",\n";
  ofs << "  \"schedule\": [\n";
  for (size_t index = 0; index < memory_plan.schedule.steps.size(); ++index) {
    const auto &step = memory_plan.schedule.steps.at(index);
    ofs << "    {\"index\": " << step.index << ", \"node_id\": " << step.node_id << ", \"kind\": \""
        << NodeKindName(step.kind) << "\", \"phase\": \"" << PhaseName(step.phase) << "\"}";
    ofs << (index + 1 == memory_plan.schedule.steps.size() ? "\n" : ",\n");
  }
  ofs << "  ],\n";
  ofs << "  \"objects\": [\n";
  for (size_t index = 0; index < memory_plan.objects.size(); ++index) {
    const auto &object = memory_plan.objects.at(index);
    ofs << "    {\n";
    ofs << "      \"id\": " << object.id << ",\n";
    ofs << "      \"name\": \"" << EscapeJson(object.name) << "\",\n";
    ofs << "      \"kind\": \"" << ObjectKindName(object.kind) << "\",\n";
    ofs << "      \"optimizer_state_role\": \"" << OptimizerStateRoleName(object.optimizer_state_role) << "\",\n";
    ofs << "      \"lifetime\": \"" << LifetimeName(object.lifetime) << "\",\n";
    ofs << "      \"data_type\": " << object.data_type << ",\n";
    ofs << "      \"bytes\": " << object.bytes << ",\n";
    ofs << "      \"alignment\": " << object.alignment << ",\n";
    ofs << "      \"first_use\": " << object.first_use << ",\n";
    ofs << "      \"last_use\": " << object.last_use << ",\n";
    ofs << "      \"offset\": ";
    if (object.lifetime == TrainingMemoryLifetimeKind::kExternal || object.offset == kInvalidTrainingMemoryOffset) {
      ofs << "null,\n";
    } else {
      ofs << object.offset << ",\n";
    }
    ofs << "      \"producer_nodes\": ";
    DumpNodeIds(&ofs, object.producers);
    ofs << ",\n";
    ofs << "      \"consumer_nodes\": ";
    DumpNodeIds(&ofs, object.consumers);
    ofs << "\n";
    ofs << "    }" << (index + 1 == memory_plan.objects.size() ? "\n" : ",\n");
  }
  ofs << "  ]\n";
  ofs << "}\n";
  if (lite::WriteStrToFile(real_dir, dump_name, ofs.str()).empty()) {
    MS_LOG(ERROR) << "open training memory json failed: " << json_path;
    return RET_ERROR;
  }
  MS_LOG(INFO) << "dump training memory json to " << json_path;
  return RET_OK;
}
}  // namespace mindspore::lite::micro
