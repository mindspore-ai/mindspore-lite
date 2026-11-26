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
#include <cstdint>
#include <vector>
#include "common/common_test.h"
#include "src/common/ops/primitive/arg_max_fusion.h"
#include "src/common/ops/primitive/arg_min_fusion.h"
#include "src/common/ops/primitive/avg_pool_fusion.h"
#include "src/common/ops/primitive/l2_normalize_fusion.h"
#include "src/common/ops/primitive/max_pool_fusion.h"

namespace mindspore {
namespace {
// Attribute contracts added for the !1505 operator set: the new attributes must be append-only and every getter
// must keep the old behavior when the attribute is absent, so that models converted before the attribute existed
// keep working.
class PrimitiveAttrCompatTest : public mindspore::CommonTest {
 public:
  PrimitiveAttrCompatTest() = default;
};

TEST_F(PrimitiveAttrCompatTest, ArgMaxSelectLastIndexDefaultsToFirstIndex) {
  ops::ArgMaxFusion prim;
  // Without the attribute, the getter must not throw and must report the first-index behavior.
  ASSERT_FALSE(prim.get_select_last_index());
  prim.set_select_last_index(true);
  ASSERT_TRUE(prim.get_select_last_index());
}

TEST_F(PrimitiveAttrCompatTest, ArgMaxInitKeepsMinusOneAxisAndAppendsSelectLastIndex) {
  ops::ArgMaxFusion prim;
  prim.Init(true, false, 1);
  ASSERT_EQ(prim.get_axis(), -1);
  ASSERT_FALSE(prim.get_select_last_index());
  ops::ArgMaxFusion last;
  last.Init(true, false, 1, -1, true);
  ASSERT_EQ(last.get_axis(), -1);
  ASSERT_TRUE(last.get_select_last_index());
}

TEST_F(PrimitiveAttrCompatTest, ArgMinSelectLastIndexDefaultsToFirstIndex) {
  ops::ArgMinFusion prim;
  ASSERT_FALSE(prim.get_select_last_index());
  prim.set_select_last_index(true);
  ASSERT_TRUE(prim.get_select_last_index());
}

TEST_F(PrimitiveAttrCompatTest, ArgMinInitKeepsMinusOneAxisAndAppendsSelectLastIndex) {
  ops::ArgMinFusion prim;
  prim.Init(true, false, 1);
  ASSERT_EQ(prim.get_axis(), -1);
  ASSERT_FALSE(prim.get_select_last_index());
  ops::ArgMinFusion last;
  last.Init(true, false, 1, -1, true);
  ASSERT_EQ(last.get_axis(), -1);
  ASSERT_TRUE(last.get_select_last_index());
}

TEST_F(PrimitiveAttrCompatTest, AvgPoolIsSameLowerFalseWhenAbsent) {
  ops::AvgPoolFusion prim;
  // A freshly constructed primitive carries no "is_same_lower" key until Init or a setter writes it.
  ASSERT_FALSE(prim.HasAttr("is_same_lower"));
  ASSERT_FALSE(prim.get_is_same_lower());
  prim.set_is_same_lower(true);
  ASSERT_TRUE(prim.get_is_same_lower());
  prim.EraseAttr("is_same_lower");
  ASSERT_FALSE(prim.HasAttr("is_same_lower"));
  ASSERT_FALSE(prim.get_is_same_lower());
}

TEST_F(PrimitiveAttrCompatTest, AvgPoolInitAllowsTrailingIsSameLower) {
  ops::AvgPoolFusion prim;
  prim.Init({2, 2}, {2, 2}, SAME, NCHW, {0, 0, 0, 0}, RoundMode::FLOOR, false, NO_ACTIVATION, true);
  ASSERT_TRUE(prim.get_is_same_lower());
  ASSERT_FALSE(prim.get_count_include_pad());
  // The pooling arguments must actually be persisted, matching MaxPoolFusion::Init.
  ASSERT_EQ(prim.get_kernel_size(), std::vector<int64_t>({2, 2}));
  ASSERT_EQ(prim.get_strides(), std::vector<int64_t>({2, 2}));
  ASSERT_EQ(prim.get_pad(), std::vector<int64_t>({0, 0, 0, 0}));
  ASSERT_EQ(prim.get_pad_mode(), static_cast<int64_t>(SAME));
  ASSERT_EQ(prim.get_data_format(), static_cast<int64_t>(NCHW));
  ASSERT_EQ(prim.get_round_mode(), static_cast<int64_t>(RoundMode::FLOOR));
}

TEST_F(PrimitiveAttrCompatTest, AvgPoolCountIncludePadFalseWhenAbsent) {
  ops::AvgPoolFusion prim;
  prim.Init();
  // A primitive that carries the other pooling keys but no "count_include_pad" keeps padded elements
  // excluded, matching the ONNX default.
  ASSERT_TRUE(prim.HasAttr("is_same_lower"));
  ASSERT_FALSE(prim.HasAttr("count_include_pad"));
  ASSERT_FALSE(prim.get_count_include_pad());
  prim.set_count_include_pad(true);
  ASSERT_TRUE(prim.get_count_include_pad());
  prim.EraseAttr("count_include_pad");
  ASSERT_FALSE(prim.get_count_include_pad());
}

TEST_F(PrimitiveAttrCompatTest, MaxPoolIsSameLowerFalseWhenAbsent) {
  ops::MaxPoolFusion prim;
  ASSERT_FALSE(prim.HasAttr("is_same_lower"));
  ASSERT_FALSE(prim.get_is_same_lower());
  prim.set_is_same_lower(true);
  ASSERT_TRUE(prim.get_is_same_lower());
  prim.EraseAttr("is_same_lower");
  ASSERT_FALSE(prim.HasAttr("is_same_lower"));
  ASSERT_FALSE(prim.get_is_same_lower());
  ops::MaxPoolFusion last;
  last.Init({2, 2}, {2, 2}, SAME, NCHW, {0, 0, 0, 0}, RoundMode::FLOOR, false, NO_ACTIVATION, true);
  ASSERT_TRUE(last.get_is_same_lower());
}

TEST_F(PrimitiveAttrCompatTest, L2NormalizePFallsBackToTwo) {
  ops::L2NormalizeFusion prim;
  ASSERT_EQ(prim.get_p(), 2);
  prim.set_p(1);
  ASSERT_EQ(prim.get_p(), 1);
}

TEST_F(PrimitiveAttrCompatTest, L2NormalizeInitAppendsP) {
  ops::L2NormalizeFusion prim;
  prim.Init({1}, 1e-4f, NO_ACTIVATION);
  ASSERT_EQ(prim.get_p(), 2);
  ops::L2NormalizeFusion lp1;
  lp1.Init({1}, 1e-4f, NO_ACTIVATION, 1);
  ASSERT_EQ(lp1.get_p(), 1);
}
}  // namespace
}  // namespace mindspore
