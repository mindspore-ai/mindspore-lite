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
#include "nnacl_c/int8/layer_norm_int8.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"
#include "nnacl_c/errorcode.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkLayerNormInt8Test : public ::testing::Test {
 public:
  HiSparkLayerNormInt8Test() {}
};

TEST_F(HiSparkLayerNormInt8Test, Testcase01) {
  std::vector<float> input_x = {0.496714,  -0.138264, 0.647689,  1.523030,  -0.234153, -0.234137, 1.579213,  0.767435,
                                -0.469474, 0.542560,  -0.463418, -0.465730, 0.241962,  -1.913280, -1.724918, -0.562288,
                                -1.012831, 0.314247,  -0.908024, -1.412304, 1.465649,  -0.225776, 0.067528,  -1.424748,
                                -0.544383, 0.110923,  -1.150994, 0.375698,  -0.600639, -0.291694, -0.601707, 1.852278,
                                -0.013497, -1.057711, 0.822545,  -1.220844, 0.208864,  -1.959670, -1.328186, 0.196861,
                                0.738467,  0.171368,  -0.115648, -0.301104, -1.478522, -0.719844, -0.460639, 1.057122,
                                0.343618,  -1.763040, 0.324084,  -0.385082, -0.676922, 0.611676};
  std::vector<float> input_scale = {1.031000,  0.931280,  -0.839218, -0.309212, 0.331263,  0.975545,  -0.479174,
                                    -0.185659, -1.106335, -1.196207, 0.812526,  1.356240,  -0.072010, 1.003533,
                                    0.361636,  -0.645120, 0.361396,  1.538037,  -0.035826, 1.564644,  -2.619745,
                                    0.821903,  0.087047,  -0.299007, 0.091761,  -1.987569, -0.219672};
  std::vector<float> input_b = {0.357113,  1.477894,  -0.518270, -0.808494, -0.501757, 0.915402,  0.328751,
                                -0.529760, 0.513267,  0.097078,  0.968645,  -0.702053, -0.327662, -0.392108,
                                -1.463515, 0.296120,  0.261055,  0.005113,  -0.234587, -1.415371, -0.420645,
                                -0.342715, -0.802277, -0.161286, 0.404051,  1.886186,  0.174578};
  std::vector<float> benchmark = {
    1.099522,  1.539331,  -1.288012, -1.413671, -0.502639, 0.879618,  -0.565469, -0.722543, 0.848203,
    -0.848203, 0.722543,  -1.099522, -0.376979, -2.261874, -2.041970, 0.565469,  -0.062830, 0.848203,
    -0.188490, -3.487056, -5.120632, -0.376979, -0.753958, 0.251319,  0.376979,  1.256597,  0.408394,
    1.068107,  1.099522,  -0.439809, -0.691128, 0.314149,  1.162352,  0.785373,  -0.753958, 1.759236,
    -0.502639, -0.628298, -2.387534, -0.376979, 0.722543,  -1.288012, 0.219904,  0.251319,  -2.167630,
    -0.219904, -1.822065, -4.241014, 0.188490,  -0.942448, -0.345564, 0.376979,  2.890173,  -0.031415,
  };
  std::vector<float> output(benchmark.size());
  std::vector<int8_t> quant_input_x(input_x.size());
  std::vector<int8_t> quant_input_scale(input_scale.size());
  std::vector<int8_t> quant_input_b(input_b.size());
  std::vector<int8_t> quant_output(output.size());
  { DoQuantizeFp32ToInt8(input_b.data(), quant_input_b.data(), 0.01764727011322975159, 20, 27, -128, 127); }
  { DoQuantizeFp32ToInt8(input_scale.data(), quant_input_scale.data(), 0.01764727011322975159, 20, 27, -128, 127); }
  { DoQuantizeFp32ToInt8(input_x.data(), quant_input_x.data(), 0.01764727011322975159, 20, 54, -128, 127); }
  {
    const LayerNormQuantArg quant_param = {20, 35, 0.0176473, 0.0314149, 20, 20, 0.0176473, 0.0176473};
    const LayerNormComputeParam compute_param = {1e-05, false, 1, 1, 27, 2, 27, 2};
    LayerNormDynamicInt8(quant_input_x.data(), quant_input_scale.data(), quant_input_b.data(), quant_output.data(),
                         &compute_param, &quant_param, 0, 1);
  }
  { DoDequantizeInt8ToFp32(quant_output.data(), output.data(), 0.0314149223268032074, 35, 54); }
  float sim = get_cosine_similarity(output.data(), benchmark.data(), output.size());
  ASSERT_GT(sim, 0.9999);
}

TEST_F(HiSparkLayerNormInt8Test, Testcase02) {
  std::vector<float> input_x = {0.496714,  -0.138264, 0.647689,  1.523030,  -0.234153, -0.234137, 1.579213,  0.767435,
                                -0.469474, 0.542560,  -0.463418, -0.465730, 0.241962,  -1.913280, -1.724918, -0.562288,
                                -1.012831, 0.314247,  -0.908024, -1.412304, 1.465649,  -0.225776, 0.067528,  -1.424748,
                                -0.544383, 0.110923,  -1.150994, 0.375698,  -0.600639, -0.291694, -0.601707, 1.852278,
                                -0.013497, -1.057711, 0.822545,  -1.220844, 0.208864,  -1.959670, -1.328186, 0.196861,
                                0.738467,  0.171368,  -0.115648, -0.301104, -1.478522, -0.719844, -0.460639, 1.057122,
                                0.343618,  -1.763040, 0.324084,  -0.385082, -0.676922, 0.611676};
  std::vector<float> input_scale = {0.497390,  -0.136782, 0.646607, 1.517039, -0.236260,
                                    -0.236260, 1.579213,  0.770954, -0.472520};
  std::vector<float> input_b = {0.542598,  -0.463411, -0.465641, 0.242022, -1.913312,
                                -1.725010, -0.562301, -1.012886, 0.314331};
  std::vector<float> benchmark = {
    0.571366, -0.405970, -0.360862, 1.578773,  -1.789276, -1.593809, 0.917192,  -0.811941, 0.661581,
    0.962300, -0.481150, -0.421006, 1.187839,  -1.668989, -1.518630, -0.571366, -1.278055, 0.000000,
    0.360862, -0.360862, 0.466114,  0.496186,  -1.999780, -1.548702, -0.676617, -0.691653, 0.571366,
    0.706689, -0.405970, -0.571366, -0.330791, -2.240355, -1.744169, -1.699061, -0.496186, 0.706689,
    0.781869, -0.300719, -0.902156, 0.962300,  -2.120067, -1.834384, -0.195467, -0.932228, 0.691653,
    0.330791, -0.436042, 0.165395,  0.872084,  -1.623881, -1.819348, -0.811941, -1.308126, 0.015036,
  };
  std::vector<float> output(benchmark.size());
  std::vector<int8_t> quant_input_x(input_x.size());
  std::vector<int8_t> quant_output(output.size());
  { DoQuantizeFp32ToInt8(input_x.data(), quant_input_x.data(), 0.01494881696999073029, 3, 54, -128, 127); }
  {
    const LayerNormQuantArg quant_param = {3, 21, 0.0149488, 0.0150359, 0, 0, 0.0124347, 0.000185885};
    const LayerNormComputeParam compute_param = {0.99, false, 2, 2, 9, 6, 9, 6};
    LayerNormInt8(quant_input_x.data(), input_scale.data(), input_b.data(), quant_output.data(), &compute_param,
                  &quant_param, 0, 1);
  }
  { DoDequantizeInt8ToFp32(quant_output.data(), output.data(), 0.01503593660891056061, 21, 54); }
  float sim = get_cosine_similarity(output.data(), benchmark.data(), output.size());
  ASSERT_GT(sim, 0.9999);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
