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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_INT8_CUMSUM_INT8_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_INT8_CUMSUM_INT8_CODER_H_

#include <vector>
#include "coder/opcoders/op_coder.h"
#include "nnacl_c/cumsum_parameter.h"
#include "nnacl_c/int8/cumsum_int8.h"

namespace mindspore::lite::micro::nnacl {
class CumSumInt8Coder final : public OperatorCoder {
 public:
  CumSumInt8Coder(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                  const LiteGraph::Node *node, size_t node_index, Target target)
      : OperatorCoder(in_tensors, out_tensors, node, node_index, target) {}
  ~CumSumInt8Coder() override = default;

  int Prepare(CoderContext *const context) override;
  int DoCode(CoderContext *const context) override;

 private:
  int ReadAxis();
  int Resize();
  int InitQuantArgs();

  CumSumParameter *param_{nullptr};
  CumsumInt8QuantArg quant_arg_{};
  bool axis_is_runtime_{false};
  int rank_{0};
  std::vector<int> input_shape_;
  std::string axis_runtime_addr_;
  int outer_dim_{1};
  int axis_dim_{1};
  int inner_dim_{1};
};
}  // namespace mindspore::lite::micro::nnacl
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_INT8_CUMSUM_INT8_CODER_H_
