/**
 * Copyright 2025-2026 Huawei Technologies Co., Ltd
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
#include <iostream>
#include <cmath>
#include "nnacl_c/fp32/l2_norm_fp32.h"
#include "nnacl_c/l2_norm_parameter.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkL2NormFp32Test : public ::testing::Test {
 public:
  HiSparkL2NormFp32Test() {}
};

TEST_F(HiSparkL2NormFp32Test, L2Norm_01) {
  std::vector<float> input = {0.49671414, -0.1382643, 0.64768857, 1.5230298, -0.23415338, -0.23413695};
  std::vector<float> benchmark = {0.60000205, -0.1670153, 0.78237045, 0.97717136, -0.1502321, -0.15022157};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {1}, 1, 6, in_shape, 2, (ActType)(0), 2};
    ThreadTrailingAxis(input.data(), output.data(), &l2_norm_parm, 0, 2);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_02) {
  std::vector<float> input = {-0.27071232, 0.10484805, 0.25052783, -0.9252, 0.5671437, -1.0401802};
  std::vector<float> benchmark = {-0.2808243, 0.18178992, 0.23415461, -0.95975924, 0.98333734, -0.9721993};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {}, 1, 6, in_shape, 2, (ActType)(0), 2};
    ThreadSpecifiedAxis(input.data(), output.data(), &l2_norm_parm, 0, 2, 3, 1, 0, 3);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_03) {
  std::vector<float> input = {-0.27071232, 0.10484805, 0.25052783, -0.9252, 0.5671437, -1.0401802};
  std::vector<float> benchmark = {-0.22636467, 0.15602581, 0.19410108, -0.77363527, 0.84397423, -0.8058989};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {}, 1, 6, in_shape, 2, (ActType)(0), 1};
    ThreadSpecifiedAxis(input.data(), output.data(), &l2_norm_parm, 0, 2, 3, 1, 0, 3);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_04) {
  std::vector<float> input = {-0.27071232, 0.10484805, 0.25052783, -0.9252, 0.5671437, -1.0401802};
  std::vector<float> benchmark = {-0.43238688, 0.1674653, 0.40014783, -0.36532724, 0.22394405, -0.4107287};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {1}, 1, 6, in_shape, 2, (ActType)(0), 1};
    ThreadTrailingAxis(input.data(), output.data(), &l2_norm_parm, 0, 2);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_05) {
  std::vector<float> input = {0.49671414, -0.1382643, 0.64768857,  1.5230298,  -0.23415338, -0.23413695,
                              1.5792128,  0.7674347,  -0.46947438, 0.54256004, -0.46341768, -0.46572974,
                              0.24196227, -1.9132802, -1.7249179,  -0.5622875, -1.0128311,  0.31424734,
                              -0.9080241, -1.4123037, 1.4656488,   -0.2257763, 0.0675282,   -1.4247482};
  std::vector<float> benchmark = {0.28654116,  -0.07976099, 0.37363428,  0.8785953,    -0.13104902, -0.13103984,
                                  0.8838408,   0.42951152,  -0.48257616, 0.55770147,   -0.47635043, -0.478727,
                                  0.09138335,  -0.7226001,  -0.6514602,  -0.21236253,  -0.5100183,  0.15824148,
                                  -0.45724198, -0.71117556, 0.7123224,   -0.109729916, 0.032819495, -0.69244426};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[3] = {
      2,
      3,
      4,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {2}, 1, 24, in_shape, 3, (ActType)(0), 2};
    ThreadTrailingAxis(input.data(), output.data(), &l2_norm_parm, 0, 6);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_06) {
  std::vector<float> input = {-0.27071232, 0.10484805,  0.25052783, -0.9252,    0.5671437,   -1.0401802,
                              -0.15367596, 0.7898518,   -1.2262158, -0.948007,  -0.5696539,  -0.9771502,
                              -0.77063173, -0.03371129, -1.0328592, 1.1424273,  -0.609778,   1.4694164,
                              1.4926789,   0.70712525,  -1.8584902, -1.3706238, -0.33010638, -1.5152899};
  std::vector<float> benchmark = {-0.19647074, 0.07429336,   0.39083663,  -0.5929449, 0.41160718,  -0.7370522,
                                  -0.2397426,  0.5062026,    -0.8899319,  -0.67174,   -0.8886902,  -0.62623894,
                                  -0.36656508, -0.016774215, -0.55982894, 0.5641173,  -0.29005206, 0.73115873,
                                  0.8090598,   0.3491702,    -0.88402486, -0.6820011, -0.17892382, -0.74823254};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[3] = {
      2,
      3,
      4,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {1}, 1, 24, in_shape, 3, (ActType)(0), 2};
    ThreadSpecifiedAxis(input.data(), output.data(), &l2_norm_parm, 1, 3, 4, 2, 0, 8);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_07) {
  std::vector<float> input = {-0.27071232, 0.10484805,  0.25052783, -0.9252,    0.5671437,   -1.0401802,
                              -0.15367596, 0.7898518,   -1.2262158, -0.948007,  -0.5696539,  -0.9771502,
                              -0.77063173, -0.03371129, -1.0328592, 1.1424273,  -0.609778,   1.4694164,
                              1.4926789,   0.70712525,  -1.8584902, -1.3706238, -0.33010638, -1.5152899};
  std::vector<float> benchmark = {-0.13115449, 0.05009378,  0.25725302,  -0.3436592,  0.27476934,  -0.49697214,
                                  -0.15780124, 0.29338503,  -0.59407616, -0.4529341,  -0.58494574, -0.36295575,
                                  -0.23793009, -0.01173076, -0.36169043, 0.33951882,  -0.18826701, 0.5113234,
                                  0.52271175,  0.21015108,  -0.5738029,  -0.47694582, -0.11559787, -0.45033014};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[3] = {
      2,
      3,
      4,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {1}, 1, 24, in_shape, 3, (ActType)(0), 1};
    ThreadSpecifiedAxis(input.data(), output.data(), &l2_norm_parm, 1, 3, 4, 2, 0, 8);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_08) {
  std::vector<float> input = {-0.27071232, 0.10484805, 0.25052783, -0.9252, 0.5671437, -1.0401802};
  std::vector<float> benchmark = {-0.1745019, 0.0675854, 0.1614910, -0.5963866, 0.3655825, -0.6705031};
  std::vector<float> tmp_sum(benchmark.size());
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {}, 0, 6, in_shape, 2, (ActType)(0), 2};
    CalcThreadSquareSum(input.data(), tmp_sum.data(), 0, l2_norm_parm.data_num_);
    float total_sum = 0;
    for (int i = 0; i < l2_norm_parm.data_num_; i++) {
      total_sum += tmp_sum.data()[i];
    }
    float sqrt_sum_ = sqrt(total_sum > l2_norm_parm.epsilon_ ? total_sum : l2_norm_parm.epsilon_);
    ThreadDivSqrtSum(input.data(), output.data(), &l2_norm_parm, sqrt_sum_, 0, l2_norm_parm.data_num_);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_09) {
  std::vector<float> input = {-0.27071232, 0.10484805, 0.25052783, -0.9252, 0.5671437, -1.0401802};
  std::vector<float> benchmark = {0, 0.0675854, 0.1614910, 0, 0.3655825, 0};
  std::vector<float> tmp_sum(benchmark.size());
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {}, 0, 6, in_shape, 2, (ActType)(1), 2};
    CalcThreadSquareSum(input.data(), tmp_sum.data(), 0, l2_norm_parm.data_num_);
    float total_sum = 0;
    for (int i = 0; i < l2_norm_parm.data_num_; i++) {
      total_sum += tmp_sum.data()[i];
    }
    float sqrt_sum_ = sqrt(total_sum > l2_norm_parm.epsilon_ ? total_sum : l2_norm_parm.epsilon_);
    ThreadDivSqrtSum(input.data(), output.data(), &l2_norm_parm, sqrt_sum_, 0, l2_norm_parm.data_num_);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_10) {
  std::vector<float> input = {-0.27071232, 0.10484805, 0.25052783, -0.9252, 0.5671437, -1.0401802};
  std::vector<float> benchmark = {0, 0.0675854, 0.1614910, 0, 0.3655825, 0};
  std::vector<float> tmp_sum(benchmark.size());
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {}, 0, 6, in_shape, 2, (ActType)(3), 2};
    CalcThreadSquareSum(input.data(), tmp_sum.data(), 0, l2_norm_parm.data_num_);
    float total_sum = 0;
    for (int i = 0; i < l2_norm_parm.data_num_; i++) {
      total_sum += tmp_sum.data()[i];
    }
    float sqrt_sum_ = sqrt(total_sum > l2_norm_parm.epsilon_ ? total_sum : l2_norm_parm.epsilon_);
    ThreadDivSqrtSum(input.data(), output.data(), &l2_norm_parm, sqrt_sum_, 0, l2_norm_parm.data_num_);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_11) {
  std::vector<float> input = {0.49671414, -0.1382643, 0.64768857, 1.5230298, -0.23415338, -0.23413695};
  std::vector<float> benchmark = {0.60000205, 0, 0.78237045, 0.97717136, 0, 0};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {1}, 1, 6, in_shape, 2, (ActType)(1), 2};
    ThreadTrailingAxis(input.data(), output.data(), &l2_norm_parm, 0, 2);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_12) {
  std::vector<float> input = {-0.27071232, 0.10484805, 0.25052783, -0.9252, 0.5671437, -1.0401802};
  std::vector<float> benchmark = {0, 0.18178992, 0.23415461, 0, 0.98333734, 0};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {}, 1, 6, in_shape, 2, (ActType)(1), 2};
    ThreadSpecifiedAxis(input.data(), output.data(), &l2_norm_parm, 0, 2, 3, 1, 0, 3);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_13) {
  std::vector<float> input = {0.49671414, -0.1382643, 0.64768857, 1.5230298, -0.23415338, -0.23413695};
  std::vector<float> benchmark = {0.60000205, 0, 0.78237045, 0.97717136, 0, 0};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {1}, 1, 6, in_shape, 2, (ActType)(3), 2};
    ThreadTrailingAxis(input.data(), output.data(), &l2_norm_parm, 0, 2);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkL2NormFp32Test, L2Norm_14) {
  std::vector<float> input = {-0.27071232, 0.10484805, 0.25052783, -0.9252, 0.5671437, -1.0401802};
  std::vector<float> benchmark = {0, 0.18178992, 0.23415461, 0, 0.98333734, 0};
  std::vector<float> output(benchmark.size());
  {
    int in_shape[2] = {
      2,
      3,
    };
    const L2NormParameter l2_norm_parm = {{"", 88, 1, 0}, 1e-06, {}, 1, 6, in_shape, 2, (ActType)(3), 2};
    ThreadSpecifiedAxis(input.data(), output.data(), &l2_norm_parm, 0, 2, 3, 1, 0, 3);
  }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
