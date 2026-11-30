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

#include "tools/converter/quantizer/quant_whitelist.h"
#include <map>
#include <set>
#include <vector>
#include "include/errorcode.h"
#include "mindspore/ops/op_def/lite_ops.h"
#include "nnacl_c/op_base.h"
#include "tools/converter/quantizer/quant_params.h"
#include "tools/optimizer/common/gllo_utils.h"

namespace mindspore::lite::quant {
namespace {

// Describes inputs that must stay fp32 during quantization for a specific primitive.
struct PreserveFp32InputRule {
  PrimitivePtr primitive;
  std::set<size_t> operand_indices;  // Operator operand indices, excluding the primitive slot in CNode inputs.
};

// Describes value-preserving outputs whose int8 codes follow an operator input without requantization.
struct InheritOutputQuantParamRule {
  PrimitivePtr primitive;
  std::map<size_t, size_t> output_to_operand;
};

// Inputs listed here are numeric operator parameters that should not be quantized as int8 weights.
static const std::vector<PreserveFp32InputRule> kPreserveFp32InputRules = {
  // PReLUFusion slope was listed here, but leaving it in fp32 breaks the micro PReluInt8Coder
  // contract: the coder requires the slope to be int8-quantized (its dequantization formula
  // (dat-zp)/scale only applies to quantized slopes), and the accuracy goldens for quantized
  // models were produced with the slope quantized. Keep the slope quantized like upstream.
};

// Both indices are operator indices: outputs start at 0 and operands exclude the primitive slot in CNode inputs.
static const std::vector<InheritOutputQuantParamRule> kInheritOutputQuantParamRules = {
  {prim::kPrimTopKFusion, {{0, FIRST_INPUT}}},
};
}  // namespace

bool ShouldPreserveFp32Input(const CNodePtr &cnode, size_t cnode_input_idx) {
  MSLITE_CHECK_PTR_RETURN(cnode, false);
  MS_CHECK_TRUE_RET(cnode_input_idx >= kPrimOffset && cnode_input_idx < cnode->size(), false);

  // Convert from CNode input index to operator operand index before matching whitelist rules.
  auto operand_idx = cnode_input_idx - kPrimOffset;
  for (const auto &rule : kPreserveFp32InputRules) {
    if (opt::CheckPrimitiveType(cnode, rule.primitive) &&
        rule.operand_indices.find(operand_idx) != rule.operand_indices.end()) {
      return true;
    }
  }
  return false;
}

bool GetInputIndexForOutputQuantParam(const CNodePtr &cnode, size_t output_idx, size_t *cnode_input_idx) {
  MSLITE_CHECK_PTR_RETURN(cnode, false);
  MSLITE_CHECK_PTR_RETURN(cnode_input_idx, false);
  for (const auto &rule : kInheritOutputQuantParamRules) {
    if (!opt::CheckPrimitiveType(cnode, rule.primitive)) {
      continue;
    }
    auto iter = rule.output_to_operand.find(output_idx);
    if (iter == rule.output_to_operand.end()) {
      return false;
    }
    *cnode_input_idx = iter->second + kPrimOffset;
    return *cnode_input_idx < cnode->size();
  }
  return false;
}
}  // namespace mindspore::lite::quant
