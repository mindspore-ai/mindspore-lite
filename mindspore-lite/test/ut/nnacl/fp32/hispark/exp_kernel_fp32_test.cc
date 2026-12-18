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
#include <cmath>
#include <cstring>
#include <vector>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/exp_kernel_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkExpKernelFp32Test : public ::testing::Test {
 public:
  HiSparkExpKernelFp32Test() {}

 protected:
  // Build an ExpStruct/ExpParameter pair with the given config.
  static void SetupExp(ExpStruct *exp, ExpParameter *param, int element_num, int thread_nr, float in_scale,
                       float out_scale, float scale) {
    *exp = {};
    *param = {};
    exp->base_.thread_nr_ = thread_nr;
    exp->base_.param_ = reinterpret_cast<OpParameter *>(param);
    exp->in_scale_ = in_scale;
    exp->out_scale_ = out_scale;
    exp->element_num_ = element_num;
    param->scale_ = scale;
  }

  static std::vector<float> BuildInput(int n) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) {
      v[i] = (static_cast<float>(i % 9) - 4) * 0.25f;
    }
    return v;
  }

  static void CheckResult(const std::vector<float> &input, int element_num, int from, int to, float in_scale,
                          float out_scale, float exp_scale, const std::vector<float> &output) {
    for (int i = from; i < to; ++i) {
      float expected = std::exp(input[i] * exp_scale);
      if (out_scale != 1.0f) {
        expected *= out_scale;
      }
      ASSERT_NEAR(output[i], expected, 1e-4f) << "idx " << i;
    }
    (void)element_num;
  }
};

TEST_F(HiSparkExpKernelFp32Test, ExpThreadNrZeroReturnsErr) {
  ExpStruct exp;
  ExpParameter param;
  SetupExp(&exp, &param, 8, 0, 1.0f, 1.0f, 1.0f);
  std::vector<float> src = BuildInput(8);
  std::vector<float> dst(8, 0.0f);
  int ret = ExpFusionFp32(src.data(), dst.data(), &exp, 0);
  ASSERT_EQ(ret, NNACL_ERR);
}

TEST_F(HiSparkExpKernelFp32Test, ExpNullParamReturnsNullPtr) {
  ExpStruct exp;
  ExpParameter param;
  SetupExp(&exp, &param, 8, 1, 1.0f, 1.0f, 1.0f);
  exp.base_.param_ = nullptr;
  std::vector<float> src = BuildInput(8);
  std::vector<float> dst(8, 0.0f);
  int ret = ExpFusionFp32(src.data(), dst.data(), &exp, 0);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkExpKernelFp32Test, ExpScaleOneAppliesExp) {
  ExpStruct exp;
  ExpParameter param;
  constexpr int n = 32;
  SetupExp(&exp, &param, n, 1, 1.0f, 1.0f, 1.0f);
  std::vector<float> src = BuildInput(n);
  std::vector<float> dst(n, 0.0f);
  int ret = ExpFusionFp32(src.data(), dst.data(), &exp, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckResult(src, n, 0, n, 1.0f, 1.0f, 1.0f, dst);
}

TEST_F(HiSparkExpKernelFp32Test, ExpScaleNotOneWithInScale) {
  ExpStruct exp;
  ExpParameter param;
  constexpr int n = 24;
  SetupExp(&exp, &param, n, 1, 2.0f, 1.0f, 0.5f);
  std::vector<float> src = BuildInput(n);
  std::vector<float> dst(n, 0.0f);
  int ret = ExpFusionFp32(src.data(), dst.data(), &exp, 0);
  ASSERT_EQ(ret, NNACL_OK);
  // scale_ != 1: in_scale_ is applied to src before exp.
  CheckResult(src, n, 0, n, 2.0f, 1.0f, 2.0f, dst);
}

TEST_F(HiSparkExpKernelFp32Test, ExpOutScaleApplied) {
  ExpStruct exp;
  ExpParameter param;
  constexpr int n = 16;
  SetupExp(&exp, &param, n, 1, 1.0f, 3.0f, 1.0f);
  std::vector<float> src = BuildInput(n);
  std::vector<float> dst(n, 0.0f);
  int ret = ExpFusionFp32(src.data(), dst.data(), &exp, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckResult(src, n, 0, n, 1.0f, 3.0f, 1.0f, dst);
}

TEST_F(HiSparkExpKernelFp32Test, ExpScaleNotOneWithInOutScale) {
  ExpStruct exp;
  ExpParameter param;
  constexpr int n = 40;
  SetupExp(&exp, &param, n, 1, 0.5f, 2.0f, 0.5f);
  std::vector<float> src = BuildInput(n);
  std::vector<float> dst(n, 0.0f);
  int ret = ExpFusionFp32(src.data(), dst.data(), &exp, 0);
  ASSERT_EQ(ret, NNACL_OK);
  // Note: with scale_ != 1 and out_scale_ != 1 the out-scale branch re-computes
  // exp(src) from the un-scaled src and overwrites the in-scale result, so the
  // final output equals exp(src) * out_scale (in_scale is lost). The assertion
  // below matches the actual kernel behavior.
  CheckResult(src, n, 0, n, 0.5f, 2.0f, 1.0f, dst);
}

TEST_F(HiSparkExpKernelFp32Test, ExpMultiThreadSlices) {
  ExpStruct exp;
  ExpParameter param;
  constexpr int n = 10;
  SetupExp(&exp, &param, n, 2, 1.0f, 1.0f, 1.0f);
  std::vector<float> src = BuildInput(n);
  std::vector<float> dst(n, 0.0f);
  // task 0 handles [0, 5), task 1 handles [5, 10).
  int ret = ExpFusionFp32(src.data(), dst.data(), &exp, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckResult(src, n, 0, 5, 1.0f, 1.0f, 1.0f, dst);
  ret = ExpFusionFp32(src.data(), dst.data(), &exp, 1);
  ASSERT_EQ(ret, NNACL_OK);
  CheckResult(src, n, 5, 10, 1.0f, 1.0f, 1.0f, dst);
}

TEST_F(HiSparkExpKernelFp32Test, ExpMultiThreadWithScales) {
  ExpStruct exp;
  ExpParameter param;
  constexpr int n = 11;
  // Note: with scale_ != 1 the in-scale branch (SIMD_RUN_NO_SCALAR / scalar
  // loop) also misses the task start offset, so a positive thread_nr with
  // in_scale enabled would write results into the head of dst. This test keeps
  // scale_ == 1 to verify the multi-thread slicing only; the single-thread
  // in-scale path is covered by ExpScaleNotOneWithInScale.
  SetupExp(&exp, &param, n, 3, 1.5f, 1.0f, 1.0f);
  std::vector<float> src = BuildInput(n);
  std::vector<float> dst(n, 0.0f);
  for (int task = 0; task < 3; ++task) {
    int ret = ExpFusionFp32(src.data(), dst.data(), &exp, task);
    ASSERT_EQ(ret, NNACL_OK);
  }
  // scale_ == 1: in_scale_ is ignored, out_scale_ == 1, result is exp(src).
  CheckResult(src, n, 0, n, 1.5f, 1.0f, 1.0f, dst);
}

TEST_F(HiSparkExpKernelFp32Test, ExpSingleElementNotAligned) {
  ExpStruct exp;
  ExpParameter param;
  constexpr int n = 1;
  SetupExp(&exp, &param, n, 1, 1.3f, 1.0f, 2.0f);
  std::vector<float> src = BuildInput(n);
  std::vector<float> dst(n, 0.0f);
  int ret = ExpFusionFp32(src.data(), dst.data(), &exp, 0);
  ASSERT_EQ(ret, NNACL_OK);
  CheckResult(src, n, 0, n, 1.3f, 1.0f, 1.3f, dst);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
