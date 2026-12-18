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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_SYNTHETIC_SYNTHETIC_LOSS_BASE_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_SYNTHETIC_SYNTHETIC_LOSS_BASE_CODER_H_

#include <memory>
#include <vector>
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/graph.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"

namespace mindspore::lite::micro {
struct LossCodegenInfo {
  Tensor *loss_input{nullptr};
  Tensor *label{nullptr};
  Tensor *loss_output{nullptr};
  int n_dim{0};
  int axis{0};
  int class_num{0};
  int element_num{0};
  int batch_size{0};
  int input_shape[5] = {0};
};

struct SyntheticLossNode {
  std::unique_ptr<LiteGraph::Node> node;
  std::unique_ptr<OperatorCoder> coder;
};

class SyntheticLossBaseCoder : public OperatorCoder {
 public:
  SyntheticLossBaseCoder(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                         const LiteGraph::Node *node, size_t node_index, Target target)
      : OperatorCoder(in_tensors, out_tensors, node, node_index, target) {}
  ~SyntheticLossBaseCoder() override = default;

  int Prepare(CoderContext *const context) override;
  int DoCode(CoderContext *const context) override;
  virtual int DoCodeWithGradient(CoderContext *context, const std::string &loss_seed_addr) = 0;

 protected:
  static constexpr int kInputShapeSize = 5;

  int PrepareCommonLossCodegenInfo(const MicroTrainParam &train_param, LossCodegenInfo *info) const;
  int PrepareSoftmaxLossCodegenInfo(const MicroTrainParam &train_param, LossCodegenInfo *info) const;
  int PrepareMseLossCodegenInfo(const MicroTrainParam &train_param, LossCodegenInfo *info) const;
  int PrepareCrossEntropyLossCodegenInfo(const MicroTrainParam &train_param, LossCodegenInfo *info) const;
  int PrepareNllLossCodegenInfo(const MicroTrainParam &train_param, LossCodegenInfo *info) const;
  int PrepareBceWithLogitsCodegenInfo(const MicroTrainParam &train_param, LossCodegenInfo *info) const;
};

int CreateSyntheticLossNode(CoderGraph *coder_graph, OperatorCoder *loss_input_coder, Target target,
                            SyntheticLossNode *loss_node);
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_SYNTHETIC_SYNTHETIC_LOSS_BASE_CODER_H_
