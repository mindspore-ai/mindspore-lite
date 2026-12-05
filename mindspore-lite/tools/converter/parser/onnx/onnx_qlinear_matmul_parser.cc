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

#include "tools/converter/parser/onnx/onnx_qlinear_matmul_parser.h"

#include <memory>

#include "src/common/ops/primitive/mat_mul_fusion.h"
#include "mindapi/helper.h"
#include "src/common/log_adapter.h"
#include "tools/converter/parser/onnx/onnx_node_parser_registry.h"

namespace mindspore::lite {
PrimitiveCPtr OnnxQLinearMatMulParser::Parse(const onnx::GraphProto &, const onnx::NodeProto &onnx_node) {
  constexpr size_t kQLinearMatmulInputSize = 8;
  constexpr size_t kQLinearMatmulOutputSize = 1;
  if (onnx_node.input_size() != kQLinearMatmulInputSize || onnx_node.output_size() != kQLinearMatmulOutputSize) {
    MS_LOG(ERROR) << "QLinearMatMul requires exactly 8 inputs and 1 output, but got " << onnx_node.input_size()
                  << " inputs and " << onnx_node.output_size() << " outputs.";
    return nullptr;
  }
  auto prim = std::make_unique<ops::MatMulFusion>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  prim->set_transpose_a(false);
  prim->set_transpose_b(false);
  prim->set_activation_type(mindspore::NO_ACTIVATION);
  prim->AddAttr(kOnnxQLinearMatMul, api::MakeValue(true));
  return prim->GetPrim();
}

OnnxNodeRegistrar g_onnxQLinearMatMulParser("QLinearMatMul", new OnnxQLinearMatMulParser());
}  // namespace mindspore::lite
