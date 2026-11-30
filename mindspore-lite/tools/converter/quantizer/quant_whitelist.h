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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_WHITELIST_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_WHITELIST_H_

#include <cstddef>
#include "ir/anf.h"

namespace mindspore::lite::quant {
// Checks whether an operator input is listed in the fp32-preserve whitelist.
bool ShouldPreserveFp32Input(const CNodePtr &cnode, size_t cnode_input_idx);

// Returns the CNode input index whose quantization parameters must be reused by the specified output. Rules are
// table-driven so operators with value-preserving outputs do not need dedicated branches in the quantizer.
bool GetInputIndexForOutputQuantParam(const CNodePtr &cnode, size_t output_idx, size_t *cnode_input_idx);
}  // namespace mindspore::lite::quant

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_QUANT_WHITELIST_H_
