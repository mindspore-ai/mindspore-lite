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
#include <gtest/gtest.h>

#include "backend/common/graph_executor.h"
#include "backend/nnrt/nnrt_wrapper.h"

struct NN_TensorDesc {
  std::vector<int32_t> shape{1, 1, 64, 1152};
  int32_t dtype = kOhNnFloat16;
  const char *name = "attention_mask";
};

namespace mslite_llm {
using mslite::backend::nnrt::NNRTFunctions;

// Exercise the production descriptor check without loading device libraries.
MSLlmStatus CheckInputDesc(const NNRTFunctions &api, NN_TensorDesc *tensor_desc, size_t index,
                           const std::vector<GearDesc> &gears);

namespace {
// Attention-mask descriptor axes: [batch, 1, seq, hidden].
constexpr size_t kSeqAxis = 2;
constexpr size_t kHiddenAxis = 3;

class NnrtInputDescTest : public testing::Test {
 protected:
  void SetUp() override {
    api_.TensorDesc_GetDataType = [](const NN_TensorDesc *desc, int32_t *dtype) {
      *dtype = desc->dtype;
      return 0;
    };
    api_.TensorDesc_GetName = [](const NN_TensorDesc *desc, const char **name) {
      *name = desc->name;
      return 0;
    };
    api_.TensorDesc_GetShape = [](const NN_TensorDesc *desc, int32_t **shape, size_t *rank) {
      *shape = const_cast<int32_t *>(desc->shape.data());
      *rank = desc->shape.size();
      return 0;
    };
    gear_.input_shapes = {{1, 1, 16, 1152}};
    gear_.input_names = {"attention_mask"};
    gear_.input_dtypes = {TensorDtype::kFp16};
    prefill_ = gear_;
    prefill_.input_shapes[0][kSeqAxis] = 64;
  }

  MSLlmStatus Check() { return CheckInputDesc(api_, &reported_, 0, {gear_, prefill_}); }

  NNRTFunctions api_{};
  NN_TensorDesc reported_;
  GearDesc gear_;
  GearDesc prefill_;
};

TEST_F(NnrtInputDescTest, AcceptsConcretePrefillDescriptorForVerificationGear) { EXPECT_EQ(Check(), MSLLM_SUCCESS); }

TEST_F(NnrtInputDescTest, AcceptsConcretePrefillDescriptorForAutoregressiveGear) {
  gear_.input_shapes[0][kSeqAxis] = 1;
  EXPECT_EQ(Check(), MSLLM_SUCCESS);
}

TEST_F(NnrtInputDescTest, AcceptsPaddedLmHeadDescriptor) {
  reported_.shape = {64, 1, 1, 1};
  reported_.name = "lmhead_idx";
  reported_.dtype = kOhNnInt32;
  gear_.input_shapes = {{16}};
  gear_.input_names = {"lmhead_idx"};
  gear_.input_dtypes = {TensorDtype::kInt32};
  prefill_ = gear_;
  prefill_.input_shapes = {{64}};
  EXPECT_EQ(Check(), MSLLM_SUCCESS);
}

TEST_F(NnrtInputDescTest, RejectsUndeclaredConcreteGear) {
  reported_.shape[kSeqAxis] = 32;
  EXPECT_EQ(Check(), MSLLM_ERROR_INVALID_ARGS);
}

TEST_F(NnrtInputDescTest, RejectsShapeMixingTwoDeclaredGears) {
  prefill_.input_shapes[0][kHiddenAxis] = 2048;
  EXPECT_EQ(Check(), MSLLM_ERROR_INVALID_ARGS);
}

TEST_F(NnrtInputDescTest, RejectsWrongName) {
  reported_.name = "other_input";
  EXPECT_EQ(Check(), MSLLM_ERROR_INVALID_ARGS);
}

TEST_F(NnrtInputDescTest, RejectsWrongDtype) {
  reported_.dtype = kOhNnInt32;
  EXPECT_EQ(Check(), MSLLM_ERROR_INVALID_ARGS);
}
}  // namespace
}  // namespace mslite_llm
