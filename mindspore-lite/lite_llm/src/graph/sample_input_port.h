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
#ifndef LITE_LLM_SRC_GRAPH_SAMPLE_INPUT_PORT_H
#define LITE_LLM_SRC_GRAPH_SAMPLE_INPUT_PORT_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "graph/embedding_table.h"
#include "graph/llm_graph_node.h"
#include "include/securec.h"
#include "sampler/sampler_ingraph.h"

namespace mslite_llm {

/// Routes the sample_* writes of one launch to the input tensors of one gear.
class SampleInputPort : public SampleTensorPort {
 public:
  SampleInputPort(const std::vector<size_t> &slots, void *const *inputs) : slots_(slots), inputs_(inputs) {}

  uint16_t Fp16Bits(float value) const override { return Fp32ToFp16Bits(value); }

  bool WriteSlot(SampleSlot slot, const void *data, size_t bytes) override {
    const size_t ordinal = static_cast<size_t>(slot);
    const size_t index = ordinal < slots_.size() ? slots_[ordinal] : LlmGraphNode::kNoSlot;
    if (index == LlmGraphNode::kNoSlot || inputs_[index] == nullptr) {
      return false;
    }
    return memcpy_s(inputs_[index], bytes, data, bytes) == EOK;
  }

 private:
  const std::vector<size_t> &slots_;
  void *const *inputs_;
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_GRAPH_SAMPLE_INPUT_PORT_H
