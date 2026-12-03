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

#include "tools/converter/micro/coder/train/training_graph.h"
#include <algorithm>

namespace mindspore::lite::micro {
void TrainingGraph::Clear() {
  forward_nodes.clear();
  forward_tensors.clear();
  forward_refs.clear();
  loss_nodes.clear();
  backward_nodes.clear();
  grad_accum_nodes.clear();
  optimizer_nodes.clear();
  grad_tensors.clear();
  grad_map.clear();
  pending_grads.clear();
  grad_slots.clear();
  retain_forward_tensors.clear();
  active_forward_nodes.clear();
  active_forward_tensors.clear();
}

const TrainNode *TrainingGraph::FindNode(TrainNodeId node_id) const {
  const std::vector<const std::vector<TrainNode> *> regions = {&forward_refs, &loss_nodes, &backward_nodes,
                                                               &grad_accum_nodes, &optimizer_nodes};
  for (const auto *region : regions) {
    auto iter =
      std::find_if(region->begin(), region->end(), [node_id](const TrainNode &node) { return node.id == node_id; });
    if (iter != region->end()) {
      return &(*iter);
    }
  }
  return nullptr;
}
}  // namespace mindspore::lite::micro
