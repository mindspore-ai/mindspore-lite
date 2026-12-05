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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_FP32_GRU_FP32_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_FP32_GRU_FP32_CODER_H_

#include <vector>
#include "coder/opcoders/op_coder.h"
#include "nnacl_c/gru_parameter.h"

namespace mindspore::lite::micro::nnacl {
class GruFP32Coder : public OperatorCoder {
 public:
  GruFP32Coder(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
               const LiteGraph::Node *node, size_t node_index, Target target)
      : OperatorCoder(in_tensors, out_tensors, node, node_index, target) {}

  ~GruFP32Coder() override = default;

  int Prepare(CoderContext *const context) override;
  int DoCode(CoderContext *const context) override;

 protected:
  int InitParam();
  int MallocRunBuffer(CoderContext *const context);

  GruParameter *gru_param_{nullptr};
  float *buffer_[4] = {nullptr};
  int row_tile_{C12NUM};
  int col_tile_{C8NUM};
  int weight_batch_{0};
  bool is_vec_{false};
  bool has_bias_{true};
  bool has_seq_lens_{true};
  bool has_initial_h_{true};
  int bias_tensor_index_{3};
  int seq_lens_tensor_index_{4};
  int hidden_state_tensor_index_{5};
};
}  // namespace mindspore::lite::micro::nnacl
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_FP32_GRU_FP32_CODER_H_
