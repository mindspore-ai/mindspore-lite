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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAIN_SESSION_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAIN_SESSION_H_

#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "tools/converter/micro/coder/opcoders/synthetic/synthetic_loss_base_coder.h"
#include "tools/converter/micro/coder/session.h"
#include "tools/converter/micro/coder/train/training_graph.h"
#include "tools/converter/micro/coder/train/training_graph_memory_plan.h"
#include "tools/converter/micro/coder/train/train_node_coder.h"

namespace mindspore::lite::micro {
class CoderTrainSession : public CoderSession {
 public:
  int Build() override;

  int Run(const std::string &model_name) override;

  int GenerateCode() override;

 private:
  int DoCode() override;
  int AssignMemory() override;
  int EmitTrainingCode();
  int RunLegacy(const std::string &model_name);
  int ReserveLegacyWeightBuffer();
  int AssignSyntheticLossOutputs();
  int UpdateCodeBlocksWithFlag();
  int PassArgsToContext(const std::string &model_name) override;
  int FindEvalCoders(OperatorCoder *coder, bool legacy);
  int BuildTrainingGraph();
  int BuildTrainingMemoryPlan();
  int AppendTrainNodeScratchObjects();
  int FinalizeTrainingMemoryPlan();
  int CompileOutputPlumbingCoders();
  int CompileTrainNodeCoders();
  int CompileEvalCoders(const std::map<std::string, std::vector<Tensor *>> &eval_outputs_map);

 private:
  // Execute blocks include normal forward code and compute-loss code.
  // Backward/update code is emitted into a separate Backward function.
  std::vector<std::pair<std::string, bool>> forward_code_blocks_;
  std::vector<std::string> backward_code_blocks_;
  // Forward/synthetic-loss coders used only to discover public train/eval outputs.
  // Backward lowering and order are exclusively owned by TrainingExecutionSchedule.
  std::vector<OperatorCoder *> output_plumbing_coders_;
  std::vector<OperatorCoder *> eval_op_coders_;
  SyntheticLossNode loss_node_;
  std::unique_ptr<TrainingGraph> training_graph_;
  std::unique_ptr<TrainingGraphMemoryPlan> training_memory_plan_;
  std::map<TrainNodeId, std::unique_ptr<TrainNodeCoder>> train_node_coders_;
};
}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAIN_SESSION_H_
