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
#include "nnacl_c/fp32/batchnorm_fp32.h"
#include "nnacl_c/fp32/pack_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkBatchNormFp32Test : public ::testing::Test {
 public:
  HiSparkBatchNormFp32Test() {}
};

TEST_F(HiSparkBatchNormFp32Test, BatchNorm_01) {
  std::vector<float> input_x = {0.496714,  -0.138264, 0.647689,  1.523030,  -0.234153, -0.234137, 1.579213,  0.767435,
                                -0.469474, 0.542560,  -0.463418, -0.465730, 0.241962,  -1.913280, -1.724918, -0.562288,
                                -1.012831, 0.314247,  -0.908024, -1.412304, 1.465649,  -0.225776, 0.067528,  -1.424748,
                                -0.544383, 0.110923,  -1.150994, 0.375698,  -0.600639, -0.291694, -0.601707, 1.852278,
                                -0.013497, -1.057711, 0.822545,  -1.220844, 0.208864,  -1.959670, -1.328186, 0.196861,
                                0.738467,  0.171368,  -0.115648, -0.301104, -1.478522, -0.719844, -0.460639, 1.057122};
  std::vector<float> input_scale = {1.171809, 0.118480, 1.162042};
  std::vector<float> input_b = {-0.038508, -0.067692, 0.061168};
  std::vector<float> input_mean = {0.10905347019433975, -0.04595368355512619, 0.15961429476737976};
  std::vector<float> input_var = {0.009999999776482582, 0.009999999776482582, 0.009999999776482582};
  std::vector<float> benchmark = {
    4.501865,  -2.935153, 6.270113,  16.522320,  -4.058228,  -4.058036,  17.180347, 7.672609,   -6.814364,  5.038824,
    -6.743426, -6.770506, 1.518151,  -23.724558, -21.518415, -7.901413,  -1.212675, 0.358860,   -1.088562,  -1.685734,
    1.722358,  -0.280639, 0.066694,  -1.700470,  -0.657936,  0.118082,   -1.376288, 0.431631,   -0.724554,  -0.358699,
    -0.725819, 2.180207,  -1.949456, -14.077596, 7.760851,   -15.972320, 0.633179,  -24.553503, -17.219061, 0.493777,
    6.784314,  0.197686,  -3.135901, -5.289894,  -18.965155, -10.153404, -7.142833, 10.485376};
  std::vector<float> input_x_nhwc(input_x.size());
  std::vector<float> output_nhwc(benchmark.size());
  std::vector<float> output(benchmark.size());
  { PackNCHWToNHWCFp32(input_x.data(), input_x_nhwc.data(), 1, 16, 3, 0, 1); }
  {
    BatchNormStruct bn_struct = {{}, 0, NULL, NULL, 0.9, 16, 3, 1e-05};
    FusedBatchNormFp32(input_x_nhwc.data(), input_scale.data(), input_b.data(), input_mean.data(), input_var.data(),
                       &bn_struct, 0, 1, output_nhwc.data());
  }
  { PackNHWCToNCHWFp32(output_nhwc.data(), output.data(), 1, 16, 3, 0, 1); }
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
