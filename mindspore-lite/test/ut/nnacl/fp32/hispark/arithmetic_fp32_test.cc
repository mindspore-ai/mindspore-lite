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
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "nnacl_c/arithmetic_parameter.h"
#include "nnacl_c/base/arithmetic_base.h"
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/arithmetic_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkArithmeticFp32Test : public ::testing::Test {
 public:
  HiSparkArithmeticFp32Test() {}
};

TEST_F(HiSparkArithmeticFp32Test, ModFloat) {
  int n = 16;
  std::vector<float> in0(n);
  std::vector<float> in1(n);
  std::vector<float> out(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    in0[i] = static_cast<float>(i) * 1.5f;
    in1[i] = 2.0f + static_cast<float>(i % 3);
  }
  int ret = ElementMod(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], std::fmod(in0[i], in1[i]), 1e-5f) << "idx " << i;
  }

  ret = ElementOptMod(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], std::fmod(in0[0], in1[i]), 1e-5f) << "opt0 idx " << i;
  }

  ret = ElementOptMod(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], std::fmod(in0[i], in1[0]), 1e-5f) << "opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, ModInt) {
  int n = 16;
  std::vector<int32_t> in0(n);
  std::vector<int32_t> in1(n);
  std::vector<int32_t> out(n, 0);
  for (int i = 0; i < n; ++i) {
    in0[i] = (i % 2 == 0 ? 1 : -1) * (3 * i + 5);
    in1[i] = 2 + i % 3;
  }
  int ret = ElementModInt(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], in0[i] % in1[i]) << "idx " << i;
  }

  ret = ElementOptModInt(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], in0[0] % in1[i]) << "opt0 idx " << i;
  }

  ret = ElementOptModInt(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], in0[i] % in1[0]) << "opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, ModIntPythonStyle) {
  int n = 16;
  std::vector<int32_t> in0(n);
  std::vector<int32_t> in1(n);
  std::vector<int32_t> out(n, 0);
  for (int i = 0; i < n; ++i) {
    in0[i] = (i % 2 == 0 ? 1 : -1) * (3 * i + 5);
    in1[i] = (i % 3 == 0 ? -1 : 1) * (2 + i % 3);
  }
  auto ref_mod0 = [](int32_t a, int32_t b) {
    int32_t r = a % b;
    if ((r < 0 && b > 0) || (r > 0 && b < 0)) {
      r += b;
    }
    return r;
  };
  int ret = ElementModInt0(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], ref_mod0(in0[i], in1[i])) << "idx " << i;
  }

  ret = ElementOptModInt0(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], ref_mod0(in0[0], in1[i])) << "opt0 idx " << i;
  }

  ret = ElementOptModInt0(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], ref_mod0(in0[i], in1[0])) << "opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, FloorModFloat) {
  int n = 16;
  std::vector<float> in0(n);
  std::vector<float> in1(n);
  std::vector<float> out(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    in0[i] = (i % 2 == 0 ? 1.0f : -1.0f) * (static_cast<float>(i) * 1.5f + 0.5f);
    in1[i] = 2.0f + static_cast<float>(i % 3);
  }
  int ret = ElementFloorMod(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    float ref = in0[i] - std::floor(in0[i] / in1[i]) * in1[i];
    ASSERT_NEAR(out[i], ref, 1e-5f) << "idx " << i;
  }

  ret = ElementOptFloorMod(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    float ref = in0[0] - std::floor(in0[0] / in1[i]) * in1[i];
    ASSERT_NEAR(out[i], ref, 1e-5f) << "opt0 idx " << i;
  }

  ret = ElementOptFloorMod(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    float ref = in0[i] - std::floor(in0[i] / in1[0]) * in1[0];
    ASSERT_NEAR(out[i], ref, 1e-5f) << "opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, FloorModInt) {
  int n = 16;
  std::vector<int32_t> in0(n);
  std::vector<int32_t> in1(n);
  std::vector<int32_t> out(n, 0);
  for (int i = 0; i < n; ++i) {
    in0[i] = (i % 2 == 0 ? 1 : -1) * (3 * i + 5);
    in1[i] = (i % 3 == 0 ? -1 : 1) * (2 + i % 4);
  }
  auto ref_floor_mod = [](int32_t a, int32_t b) {
    int32_t r = a - (a / b) * b;
    if (r != 0 && (a > 0) != (b > 0)) {
      r += b;
    }
    return r;
  };
  int ret = ElementFloorModInt(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], ref_floor_mod(in0[i], in1[i])) << "idx " << i;
  }

  ret = ElementOptFloorModInt(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], ref_floor_mod(in0[0], in1[i])) << "opt0 idx " << i;
  }

  ret = ElementOptFloorModInt(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], ref_floor_mod(in0[i], in1[0])) << "opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, FloorDivFloat) {
  int n = 16;
  std::vector<float> in0(n);
  std::vector<float> in1(n);
  std::vector<float> out(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    in0[i] = (i % 2 == 0 ? 1.0f : -1.0f) * (static_cast<float>(i) * 1.3f + 0.4f);
    in1[i] = 1.5f + static_cast<float>(i % 4);
  }
  int ret = ElementFloorDiv(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], std::floor(in0[i] / in1[i]), 1e-5f) << "idx " << i;
  }

  ret = ElementOptFloorDiv(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], std::floor(in0[0] / in1[i]), 1e-5f) << "opt0 idx " << i;
  }

  ret = ElementOptFloorDiv(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], std::floor(in0[i] / in1[0]), 1e-5f) << "opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, FloorDivInt) {
  int n = 16;
  std::vector<int32_t> in0(n);
  std::vector<int32_t> in1(n);
  std::vector<int32_t> out(n, 0);
  for (int i = 0; i < n; ++i) {
    in0[i] = (i % 2 == 0 ? 1 : -1) * (4 * i + 6);
    in1[i] = 2 + i % 3;
  }
  int ret = ElementFloorDivInt(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], in0[i] / in1[i]) << "idx " << i;
  }

  ret = ElementOptFloorDivInt(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], in0[0] / in1[i]) << "opt0 idx " << i;
  }

  ret = ElementOptFloorDivInt(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], in0[i] / in1[0]) << "opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, LogicalAndFloat) {
  int n = 16;
  std::vector<float> in0(n);
  std::vector<float> in1(n);
  std::vector<float> out(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    in0[i] = (i % 2 == 0 ? 1.0f : 0.0f);
    in1[i] = (i % 3 == 0 ? 1.0f : 0.0f);
  }
  int ret = ElementLogicalAnd(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], (in0[i] != 0.0f && in1[i] != 0.0f) ? 1.0f : 0.0f) << "idx " << i;
  }

  ret = ElementOptLogicalAnd(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], (in0[0] != 0.0f && in1[i] != 0.0f) ? 1.0f : 0.0f) << "opt0 idx " << i;
  }

  ret = ElementOptLogicalAnd(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], (in0[i] != 0.0f && in1[0] != 0.0f) ? 1.0f : 0.0f) << "opt1 idx " << i;
  }
  const float tiny = std::numeric_limits<float>::denorm_min();
  in0 = {-2.0f, 0.0f, -0.0f, tiny, -tiny, 3.0f, 2.0f, -1.0f, 0.0f, -1.0f, -2.0f, 3.0f, -0.0f, tiny, -tiny, 0.0f, 1.0f};
  in1 = {-3.0f, -1.0f, 1.0f, -1.0f, 2.0f, 0.0f, -0.0f, 1.0f, 0.0f, -0.0f, tiny, -tiny, 0.0f, 1.0f, -1.0f, 0.0f, -2.0f};
  n = static_cast<int>(in0.size());
  out.assign(n, -1.0f);
  ASSERT_EQ(ElementLogicalAnd(in0.data(), in1.data(), out.data(), n), NNACL_OK);
  const std::vector<float> expected = {1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1};
  ASSERT_EQ(out, expected);
  const float zero = -0.0f;
  ASSERT_EQ(ElementOptLogicalAnd(&zero, in1.data(), out.data(), n, true), NNACL_OK);
  ASSERT_EQ(out, std::vector<float>(n, 0.f));
  ASSERT_EQ(ElementOptLogicalAnd(in0.data(), &tiny, out.data(), n, false), NNACL_OK);
  const std::vector<float> nonzero = {1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1};
  ASSERT_EQ(out, nonzero);
}

TEST_F(HiSparkArithmeticFp32Test, LogicalAndIntAndBool) {
  int n = 16;
  std::vector<int32_t> in0(n);
  std::vector<int32_t> in1(n);
  std::vector<int32_t> out(n, 0);
  for (int i = 0; i < n; ++i) {
    in0[i] = (i % 2 == 0 ? 7 : 0);
    in1[i] = (i % 3 == 0 ? 5 : 0);
  }
  int ret = ElementLogicalAndInt(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    int expect = static_cast<int>(static_cast<unsigned int>(in0[i]) & static_cast<unsigned int>(in1[i]));
    ASSERT_EQ(out[i], expect) << "idx " << i;
  }

  ret = ElementOptLogicalAndInt(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    int expect = static_cast<int>(static_cast<unsigned int>(in0[0]) & static_cast<unsigned int>(in1[i]));
    ASSERT_EQ(out[i], expect) << "opt0 idx " << i;
  }

  bool ba[16];
  bool bb[16];
  bool bout[16];
  for (int i = 0; i < n; ++i) {
    ba[i] = (i % 2 == 0);
    bb[i] = (i % 3 == 0);
  }
  ret = ElementLogicalAndBool(ba, bb, bout, n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(bout[i], ba[i] && bb[i]) << "bool idx " << i;
  }

  ret = ElementOptLogicalAndBool(ba, bb, bout, n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(bout[i], ba[i] && bb[0]) << "optb1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, LogicalOrFloatAndBool) {
  int n = 16;
  std::vector<float> in0(n);
  std::vector<float> in1(n);
  std::vector<float> out(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    in0[i] = (i % 2 == 0 ? 1.0f : 0.0f);
    in1[i] = (i % 3 == 0 ? 1.0f : 0.0f);
  }
  int ret = ElementLogicalOr(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], (in0[i] != 0.0f || in1[i] != 0.0f) ? 1.0f : 0.0f) << "idx " << i;
  }

  ret = ElementOptLogicalOr(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], (in0[0] != 0.0f || in1[i] != 0.0f) ? 1.0f : 0.0f) << "opt0 idx " << i;
  }

  ret = ElementOptLogicalOr(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], (in0[i] != 0.0f || in1[0] != 0.0f) ? 1.0f : 0.0f) << "opt1 idx " << i;
  }

  bool ba[16];
  bool bb[16];
  bool bout[16];
  for (int i = 0; i < n; ++i) {
    ba[i] = (i % 2 == 0);
    bb[i] = (i % 3 == 0);
  }
  ret = ElementLogicalOrBool(ba, bb, bout, n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(bout[i], ba[i] || bb[i]) << "ob idx " << i;
  }

  ret = ElementOptLogicalOrBool(ba, bb, bout, n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(bout[i], ba[0] || bb[i]) << "optb0 idx " << i;
  }

  ret = ElementOptLogicalOrBool(ba, bb, bout, n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(bout[i], ba[i] || bb[0]) << "optb1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, LogicalXorBool) {
  int n = 16;
  bool ba[16];
  bool bb[16];
  bool bout[16];
  for (int i = 0; i < n; ++i) {
    ba[i] = (i % 2 == 0);
    bb[i] = (i % 4 < 2);
  }
  int ret = ElementLogicalXorBool(ba, bb, bout, n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(bout[i], ba[i] != bb[i]) << "idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, MaximumFloat) {
  int n = 16;
  std::vector<float> in0(n);
  std::vector<float> in1(n);
  std::vector<float> out(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    in0[i] = static_cast<float>(i) - 5.0f;
    in1[i] = 3.0f - static_cast<float>(i) * 0.3f;
  }
  int ret = ElementMaximum(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], in0[i] > in1[i] ? in0[i] : in1[i], 1e-5f) << "idx " << i;
  }

  ret = ElementOptMaximum(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], in0[0] > in1[i] ? in0[0] : in1[i], 1e-5f) << "opt0 idx " << i;
  }

  ret = ElementOptMaximum(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], in0[i] > in1[0] ? in0[i] : in1[0], 1e-5f) << "opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, MaximumInt) {
  int n = 16;
  std::vector<int32_t> in0(n);
  std::vector<int32_t> in1(n);
  std::vector<int32_t> out(n, 0);
  for (int i = 0; i < n; ++i) {
    in0[i] = static_cast<int32_t>(i) - 5;
    in1[i] = 3 - static_cast<int32_t>(i / 2);
  }
  int ret = ElementMaximumInt(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], in0[i] > in1[i] ? in0[i] : in1[i]) << "idx " << i;
  }

  ret = ElementOptMaximumInt(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], in0[0] > in1[i] ? in0[0] : in1[i]) << "opt0 idx " << i;
  }

  ret = ElementOptMaximumInt(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(out[i], in0[i] > in1[0] ? in0[i] : in1[0]) << "opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, MinimumFloatAndInt) {
  int n = 16;
  std::vector<float> in0(n);
  std::vector<float> in1(n);
  std::vector<float> out(n, 0.0f);
  for (int i = 0; i < n; ++i) {
    in0[i] = static_cast<float>(i) - 5.0f;
    in1[i] = 3.0f - static_cast<float>(i) * 0.3f;
  }
  int ret = ElementMinimum(in0.data(), in1.data(), out.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], in0[i] > in1[i] ? in1[i] : in0[i], 1e-5f) << "idx " << i;
  }

  ret = ElementOptMinimum(in0.data(), in1.data(), out.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], in0[0] > in1[i] ? in1[i] : in0[0], 1e-5f) << "opt0 idx " << i;
  }

  ret = ElementOptMinimum(in0.data(), in1.data(), out.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(out[i], in0[i] > in1[0] ? in1[0] : in0[i], 1e-5f) << "opt1 idx " << i;
  }

  std::vector<int32_t> ia(n);
  std::vector<int32_t> ib(n);
  std::vector<int32_t> iout(n, 0);
  for (int i = 0; i < n; ++i) {
    ia[i] = static_cast<int32_t>(i) - 5;
    ib[i] = 3 - static_cast<int32_t>(i / 2);
  }
  ret = ElementMinimumInt(ia.data(), ib.data(), iout.data(), n);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(iout[i], ia[i] > ib[i] ? ib[i] : ia[i]) << "int idx " << i;
  }

  ret = ElementOptMinimumInt(ia.data(), ib.data(), iout.data(), n, true);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(iout[i], ia[0] > ib[i] ? ib[i] : ia[0]) << "int opt0 idx " << i;
  }

  ret = ElementOptMinimumInt(ia.data(), ib.data(), iout.data(), n, false);
  ASSERT_EQ(ret, NNACL_OK);
  for (int i = 0; i < n; ++i) {
    ASSERT_EQ(iout[i], ia[i] > ib[0] ? ib[0] : ia[i]) << "int opt1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, AssignSubOpt) {
  int n = 12;
  std::vector<float> in0(n);
  std::vector<float> in1(n);
  for (int i = 0; i < n; ++i) {
    in0[i] = static_cast<float>(10 + i);
    in1[i] = static_cast<float>(i);
  }
  std::vector<float> src = in0;
  AssignSubOpt(in0.data(), in1.data(), in0.size());
  for (int i = 0; i < n; ++i) {
    ASSERT_NEAR(in0[i], src[i] - in1[i], 1e-5f) << "idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, TileDimensions) {
  ArithmeticParameter param;
  memset(&param, 0, sizeof(param));
  param.ndim_ = 2;
  param.in_shape0_[0] = 2;
  param.in_shape0_[1] = 3;
  param.in_shape1_[0] = 2;
  param.in_shape1_[1] = 3;
  param.out_shape_[0] = 4;
  param.out_shape_[1] = 3;
  param.broadcasting_ = true;
  CalcMultiplesAndStrides(&param);
  std::vector<float> data0 = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> data1 = {7.0f, 8.0f, 9.0f, 10.0f, 11.0f, 12.0f};
  std::vector<float> tile0(12, 0.0f);
  std::vector<float> tile1(12, 0.0f);
  TileDimensionsFp32(data0.data(), data1.data(), tile0.data(), tile1.data(), &param);
  for (int i = 0; i < 12; ++i) {
    ASSERT_EQ(tile0[i], data0[i % 6]) << "tile0 idx " << i;
    ASSERT_EQ(tile1[i], data1[i % 6]) << "tile1 idx " << i;
  }
}

TEST_F(HiSparkArithmeticFp32Test, ModDivisorZero) {
  int n = 4;
  std::vector<int32_t> in0(n, 5);
  std::vector<int32_t> in1 = {3, 0, 7, 0};
  std::vector<int32_t> out(n, 0);
  ASSERT_EQ(ElementModInt(in0.data(), in1.data(), out.data(), n), NNACL_ERR);
  ASSERT_EQ(ElementFloorModInt(in0.data(), in1.data(), out.data(), n), NNACL_ERR);
  ASSERT_EQ(ElementFloorDivInt(in0.data(), in1.data(), out.data(), n), NNACL_ERR);
  ASSERT_EQ(ElementOptModInt(in0.data(), in1.data(), out.data(), n, true), NNACL_ERR);
  // With a scalar divisor, only the first element of the second operand is used.
  ASSERT_EQ(ElementOptModInt(in0.data(), in1.data() + 1, out.data(), n, false), NNACL_ERR);
  ASSERT_EQ(ElementOptModInt(in0.data(), in1.data(), out.data(), n, false), NNACL_OK);
  ASSERT_EQ(out, std::vector<int32_t>(n, 2));
  // Exercise a zero in the first vector, a later vector and the scalar tail.
  constexpr int kSize = 33;
  std::vector<int32_t> dividend(kSize, 12);
  std::vector<int32_t> divisor(kSize, 3);
  std::vector<int32_t> quotient(kSize);
  for (int i : {0, 3, 7, 15, 16, 31, 32}) {
    divisor[i] = 0;
    ASSERT_EQ(ElementFloorDivInt(dividend.data(), divisor.data(), quotient.data(), kSize), NNACL_ERR) << "index " << i;
    ASSERT_EQ(ElementOptFloorDivInt(dividend.data(), divisor.data(), quotient.data(), kSize, true), NNACL_ERR)
      << "index " << i;
    divisor[i] = 3;
  }
  ASSERT_EQ(ElementOptFloorDivInt(dividend.data(), in1.data() + 1, quotient.data(), kSize, false), NNACL_ERR);
  ASSERT_EQ(ElementFloorDivInt(dividend.data(), divisor.data(), quotient.data(), kSize), NNACL_OK);
  ASSERT_EQ(quotient, std::vector<int32_t>(kSize, 4));
}

TEST_F(HiSparkArithmeticFp32Test, TileOneDimension) {
  const int32_t in_shape[2] = {2, 3};
  const int32_t in_strides[2] = {3, 1};
  const int32_t out_strides[2] = {3, 1};
  const int32_t multiple[2] = {2, 1};
  std::vector<float> in_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> tile_data(12, 0.0f);
  TileOneDimensionFp32(in_data.data(), tile_data.data(), 0, 2, in_shape, in_strides, out_strides, multiple);
  for (int i = 0; i < 12; ++i) {
    ASSERT_EQ(tile_data[i], in_data[i % 6]) << "idx " << i;
  }

  // Tiling the last dimension changes the row stride from 3 to 9.
  const int32_t multiple1[2] = {1, 3};
  const int32_t out_strides1[2] = {9, 1};
  std::vector<float> tile_data2(18, 0.0f);
  TileOneDimensionFp32(in_data.data(), tile_data2.data(), 0, 2, in_shape, in_strides, out_strides1, multiple1);
  const std::vector<float> expect2 = {1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6, 4, 5, 6};
  ASSERT_EQ(tile_data2, expect2);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
