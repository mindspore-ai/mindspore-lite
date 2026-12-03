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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_BACKEND_REGISTRY_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_BACKEND_REGISTRY_H_

#include <memory>
#include <string>

#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/train/grad_rule.h"
#include "tools/converter/micro/coder/train/train_node_coder.h"
#include "tools/converter/micro/coder/train/training_graph.h"

namespace mindspore::lite::micro {
std::string TrainModeName(TrainMode mode);
int RegisterBuiltinGradRulesForMode(TrainMode mode);

// Type name of a built-in custom operator (e.g. "Conv3D"). It distinguishes operators whose
// node_type_ is always schema::PrimitiveType_Custom. Returns "" for non-custom nodes, missing
// pointers or an empty type name, in which case registration and lookup fall back to the
// original integer-key behavior. Extracted the same way as in the forward OpCoderBuilder:
//   reinterpret_cast<const schema::Primitive *>(lite_node->primitive_)
//       ->value_as_Custom()->type()->str()
std::string BuiltinCustomTypeOf(const ForwardNode &forward_node);

// Diagnostic identity of a forward node: "primitive_type=<n>", plus ", custom_type=<name>"
// only for built-in custom operators, so diagnostics for regular operators stay unchanged.
std::string NodeTypeIdentityOf(const ForwardNode &forward_node);

// Built-in custom operators cannot be keyed by primitive_type alone (they all share
// PrimitiveType_Custom), so these entry points take the whole node and derive the
// custom-type dimension through BuiltinCustomTypeOf.
std::unique_ptr<GradRule> CreateGradRuleForMode(TrainMode mode, const ForwardNode &forward_node);
std::unique_ptr<TrainNodeCoder> CreateTrainNodeCoderForMode(TrainMode mode, const TrainNode &node);
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_BACKEND_REGISTRY_H_
