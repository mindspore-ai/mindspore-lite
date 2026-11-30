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

#include "tools/converter/parser/tflite/tflite_select_parser.h"
#include <memory>
#include "infer/where.h"

namespace mindspore {
namespace lite {
PrimitiveCPtr TfliteSelectParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                        const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                        const std::unique_ptr<tflite::ModelT> &tflite_model) {
  auto prim = std::make_unique<ops::Where>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);

  return prim->GetPrim();
}

TfliteNodeRegister g_tfliteSelectParser(tflite::BuiltinOperator_SELECT, new TfliteSelectParser());
TfliteNodeRegister g_tfliteSelectV2Parser(tflite::BuiltinOperator_SELECT_V2, new TfliteSelectParser());
}  // namespace lite
}  // namespace mindspore
