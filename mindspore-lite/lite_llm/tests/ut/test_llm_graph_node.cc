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

// A token-only cascade stage has no embedding table on the host, so it cannot
// bound the id its in-graph sampler picks; OnInit must reject it at load
// instead of publishing a zero sample width that rejects every token later.

#include <gtest/gtest.h>

#include <utility>
#include <vector>

#include "graph/llm_graph_node.h"
#include "manifest/graph_manifest.h"
#include "manifest/port_spec.h"
#include "sampler/sampler_ingraph.h"

namespace {

using mslite_llm::Consume;
using mslite_llm::GraphDecl;
using mslite_llm::LlmGraphNode;
using mslite_llm::ShapeDim;
using mslite_llm::TensorDecl;
using mslite_llm::TensorDtype;

ShapeDim Literal(int64_t value) { return ShapeDim{true, value, {}}; }

void AddInput(GraphDecl *decl, const char *role, TensorDtype dtype, std::vector<ShapeDim> shape) {
  TensorDecl input;
  input.name = role;
  input.role = role;
  input.dtype = dtype;
  input.shape = std::move(shape);
  decl->inputs.push_back(std::move(input));
}

// The 13 sample_* inputs, shaped for max_length = 4 and hidden = 8.
void AddSampleInputs(GraphDecl *decl) {
  AddInput(decl, mslite_llm::kRoleSampleDoSample, TensorDtype::kInt32, {Literal(1)});
  AddInput(decl, mslite_llm::kRoleSampleTemperature, TensorDtype::kFp16, {Literal(1)});
  AddInput(decl, mslite_llm::kRoleSampleTopK, TensorDtype::kInt32, {Literal(1)});
  AddInput(decl, mslite_llm::kRoleSampleTopP, TensorDtype::kFp16, {Literal(1)});
  AddInput(decl, mslite_llm::kRoleSampleRepetitionPenalty, TensorDtype::kFp16, {Literal(1)});
  AddInput(decl, mslite_llm::kRoleSamplePresencePenalty, TensorDtype::kFp16, {Literal(1)});
  AddInput(decl, mslite_llm::kRoleSampleFrequencyPenalty, TensorDtype::kFp16, {Literal(1)});
  AddInput(decl, mslite_llm::kRoleSampleGeneratedTokens, TensorDtype::kInt32, {Literal(4)});
  AddInput(decl, mslite_llm::kRoleSampleValidLen, TensorDtype::kInt32, {Literal(1)});
  AddInput(decl, mslite_llm::kRoleSampleBiasTokens, TensorDtype::kInt32, {Literal(mslite_llm::kSampleBiasMax)});
  AddInput(decl, mslite_llm::kRoleSampleBiasValues, TensorDtype::kFp16, {Literal(mslite_llm::kSampleBiasMax)});
  AddInput(decl, mslite_llm::kRoleSampleBiasLen, TensorDtype::kInt32, {Literal(1)});
  AddInput(decl, mslite_llm::kRoleSampleRandom, TensorDtype::kFp16, {Literal(1)});
}

// A cascade text stage (passthrough embeds) that samples on-device. When it
// also exposes logits the sample width comes from the logits output; without
// logits the host has no width at all.
GraphDecl CascadeTextDecl(bool with_logits) {
  GraphDecl decl;
  decl.id = "cascade_text";
  decl.kind = "text";
  decl.backend = "nnrt";
  decl.has_gears = false;
  AddInput(&decl, mslite_llm::kRoleSeqLen, TensorDtype::kInt32, {Literal(1)});
  AddInput(&decl, mslite_llm::kRoleLmheadIndex, TensorDtype::kInt32, {Literal(1)});
  AddInput(&decl, mslite_llm::kRoleAttentionMask, TensorDtype::kFp16, {Literal(1), Literal(4)});
  AddInput(&decl, mslite_llm::kRolePassthrough, TensorDtype::kFp16, {Literal(1), Literal(1), Literal(8)});
  AddSampleInputs(&decl);

  TensorDecl token;
  token.consume = Consume::kToken;
  decl.outputs.push_back(token);
  if (with_logits) {
    TensorDecl logits;
    logits.consume = Consume::kLogits;
    decl.outputs.push_back(logits);
  }
  return decl;
}

TEST(LlmGraphNode, CascadeTokenOnlyStageIsRejected) {
  LlmGraphNode node;
  EXPECT_EQ(node.Init(CascadeTextDecl(false), nullptr, 0), MSLLM_ERROR_NOT_SUPPORTED);
}

TEST(LlmGraphNode, CascadeStageWithLogitsIsAccepted) {
  LlmGraphNode node;
  EXPECT_EQ(node.Init(CascadeTextDecl(true), nullptr, 0), MSLLM_SUCCESS);
}

}  // namespace
