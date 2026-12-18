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
#include <cmath>
#include <vector>
#include "nnacl_c/fp32/softmax_fp32.h"
#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkSoftmaxFp32Test : public ::testing::Test {
 public:
  HiSparkSoftmaxFp32Test() {}
};

// benchmark torch
/* import torch
input_data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=torch.float32)
output = torch.softmax(input_data, dim=-1)
print("Softmax output:\n", output) */

TEST_F(HiSparkSoftmaxFp32Test, Softmax_Scalar) {
  std::vector<float> input = {1.0f};
  std::vector<float> benchmark = {1.0f};
  std::vector<int32_t> shape = {1, 1};
  int axis = 1;
  std::vector<float> output(input.size());
  std::vector<float> sum_data(shape[0]);
  Softmax(input.data(), output.data(), sum_data.data(), axis, shape.size(), shape.data());
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_1DVector) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> benchmark = {0.00426978f, 0.01160646f, 0.03154963f, 0.08576079f, 0.23312199f, 0.6336913f};
  std::vector<int32_t> shape = {1, 6};
  int axis = 1;
  std::vector<float> output(input.size());
  std::vector<float> sum_data(shape[0]);
  Softmax(input.data(), output.data(), sum_data.data(), axis, shape.size(), shape.data());
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_2DVector) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> benchmark = {0.09003057f, 0.24472846f, 0.66524094f, 0.09003057f, 0.24472846f, 0.66524094f};
  std::vector<int32_t> shape = {2, 3};
  int axis = 1;
  std::vector<float> output(input.size());
  std::vector<float> sum_data(shape[0]);
  Softmax(input.data(), output.data(), sum_data.data(), axis, shape.size(), shape.data());
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_3DVerctor) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> benchmark = {0.04742587f, 0.04742587f, 0.04742587f, 0.95257413f, 0.95257413f, 0.95257413f,
                                  0.04742587f, 0.04742587f, 0.04742587f, 0.95257413f, 0.95257413,  0.95257413};
  std::vector<int32_t> shape = {2, 2, 3};
  int axis = 1;
  std::vector<float> output(input.size());
  std::vector<float> sum_data(shape[0] * shape[2]);
  Softmax(input.data(), output.data(), sum_data.data(), axis, shape.size(), shape.data());
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, minus_input) {
  std::vector<float> input = {-1.0f, 2.0f, -3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> benchmark = {5.9891143e-04, 1.2029458e-02, 8.1053848e-05,
                                  8.8886335e-02, 2.4161811e-01, 6.5678614e-01};
  std::vector<int32_t> shape = {1, 6};
  int axis = 1;
  std::vector<float> output(input.size());
  std::vector<float> sum_data(shape[0]);
  Softmax(input.data(), output.data(), sum_data.data(), axis, shape.size(), shape.data());
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_inf) {
  std::vector<float> input = {INFINITY, INFINITY, INFINITY, INFINITY, INFINITY, INFINITY};
  // if inf input, resule=[-nan, -nan, -nan]
  std::vector<float> benchmark = {std::nanf("-1"), std::nanf("-1"), std::nanf("-1"),
                                  std::nanf("-1"), std::nanf("-1"), std::nanf("-1")};
  std::vector<int32_t> shape = {1, 6};
  int axis = 1;
  std::vector<float> output(input.size());
  std::vector<float> sum_data(shape[0]);
  Softmax(input.data(), output.data(), sum_data.data(), axis, shape.size(), shape.data());
  bool equality = vectors_are_all_nan(output, benchmark);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_minus_inf) {
  std::vector<float> input = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  // if inf input, resule=[-nan, -nan, -nan]
  std::vector<float> benchmark = {std::nanf("-1"), std::nanf("-1"), std::nanf("-1"),
                                  std::nanf("-1"), std::nanf("-1"), std::nanf("-1")};
  std::vector<int32_t> shape = {1, 6};
  int axis = 1;
  std::vector<float> output(input.size());
  std::vector<float> sum_data(shape[0]);
  Softmax(input.data(), output.data(), sum_data.data(), axis, shape.size(), shape.data());
  bool equality = vectors_are_all_nan(output, benchmark);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_nan) {
  std::vector<float> input = {std::nanf(""), std::nanf(""), std::nanf(""), std::nanf(""), std::nanf(""), std::nanf("")};
  std::vector<float> benchmark = {std::nanf(""), std::nanf(""), std::nanf(""),
                                  std::nanf(""), std::nanf(""), std::nanf("")};
  std::vector<int32_t> shape = {1, 6};
  int axis = 1;
  std::vector<float> output(input.size());
  std::vector<float> sum_data(shape[0]);
  Softmax(input.data(), output.data(), sum_data.data(), axis, shape.size(), shape.data());
  bool equality = vectors_are_all_nan(output, benchmark);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_axis0) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  std::vector<float> benchmark = {0.04742587, 0.04742587, 0.04742587, 0.95257413, 0.95257413, 0.95257413};
  std::vector<int32_t> shape = {2, 3};
  int axis = 0;
  std::vector<float> output(input.size());
  std::vector<float> sum_data(shape[1]);
  Softmax(input.data(), output.data(), sum_data.data(), axis, shape.size(), shape.data());
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_norm) {
  std::vector<float> input = {1.0f, 2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};
  std::vector<float> benchmark = {-3.0f, -2.0f, -1.0f, 0.0f, -3.0f, -2.0f, -1.0f, 0.0f,
                                  -3.0f, -2.0f, -1.0f, 0.0f, -3.0f, -2.0f, -1.0f, 0.0f};
  std::vector<int32_t> shape = {4, 4};
  std::vector<float> output(input.size());
  SoftmaxNorm(input.data(), output.data(), shape[0], shape[1]);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_lastAxis) {
  std::vector<float> input = {1.0f, 2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,  8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f};
  std::vector<float> benchmark = {
    0.03205860, 0.08714432, 0.23688282, 0.64391426, 0.03205860, 0.08714432, 0.23688282, 0.64391426,
    0.03205860, 0.08714432, 0.23688282, 0.64391426, 0.03205860, 0.08714432, 0.23688282, 0.64391426,
  };
  std::vector<int32_t> shape = {4, 4};
  std::vector<float> output(input.size());
  SoftmaxLastAxis(input.data(), output.data(), shape[0], shape[1]);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

TEST_F(HiSparkSoftmaxFp32Test, Softmax_axisf3Fp32) {
  std::vector<float> input = {0.367034674,  -1.13139951,
                              1.61804664,   0.477563649,
                              0.860603571,  -0.814349592,
                              0.143947169,  0.286539197,
                              -0.49142012,  -1.44090939,
                              0.678807318,  1.11299539,
                              -0.307404608, -1.65640652,
                              -0.244057998, 0.227617934,
                              0.460065782,  0.0843973011,
                              -0.139702395, 0.0229363777,
                              1.2472738,    0.285907686,
                              -1.820346,    -0.767743707,
                              0.307501376,  -1.2166481,
                              0.562857151,  -0.714849055,
                              -1.09753215,  0.681780219,
                              1.48473465,   0.482043058,
                              1.31784034,   -0.184539795,
                              0.80772531,   0.899570525,
                              0.436903924,  -1.45061052,
                              0.261856526,  0.82898587,
                              0.0856930092, 0.00142494868,
                              -0.140965015, -0.294265181,
                              -1.15247917,  -0x1.32ba280000000p+0f,
                              -1.68078017,  -0.308041871,
                              2.83263469,   -0.0688870475,
                              0.53915441,   -0.020796733,
                              -0.165289149, 0.316599756,
                              1.00934339,   0.756260037,
                              1.00907278,   -0.314378738,
                              0.315044105,  0.213901281,
                              2.19508219,   -0.0508532822,
                              -1.19214749,  0.220725283,
                              -0.397610426, 0.453755409,
                              0.393716544,  -1.25654233,
                              2.69896793,   0.0318639874,
                              -0.620214283, -0.745887399,
                              0.0316543728, -0.808633864,
                              0.797475696,  0.176244184,
                              -0.564869463, -2.13319445,
                              -0.804874599, -0.726703346,
                              -0.111752994, 2.41055083,
                              -0.467843115, -0.76285255,
                              -0.939165354, 2.66549516,
                              -0.750120401, -1.10764337,
                              -0.90849334,  -0.415401936,
                              -0.131733209, -1.24250603,
                              -0.895593703, -0.0182347577,
                              -1.34949696,  0.244058356,
                              -0.299967706, -1.30317962,
                              0.929451287,  0.586966515};
  std::vector<float> benchmark = {
    0.45707595348358154, 0.24775855243206024, 0.8561083078384399,    0.5401542782783508,  0.46288350224494934,
    0.17212951183319092, 0.29626956582069397, 0.6458662748336792,    0.30864447355270386, 0.16045983135700226,
    0.18001072108745575, 0.7620313763618469,  0.7078040838241577,    0.13271866738796234, 0.5383128523826599,
    0.44370532035827637, 0.5165812373161316,  0.7926443815231323,    0.05526993051171303, 0.4977681040763855,
    0.8661673069000244,  0.7372637987136841,  0.13563820719718933,   0.5102211236953735,  0.37989965081214905,
    0.19894643127918243, 0.7554190754890442,  0.8050788640975952,    0.4273533821105957,  0.8035266995429993,
    0.8315268754959106,  0.126915842294693,   0.856397271156311,     0.6406790614128113,  0.8515601754188538,
    0.1460498571395874,  0.7662084698677063,  0.4150889217853546,    0.763208270072937,   0.7763268947601318,
    0.5541434288024902,  0.776247501373291,   0.6801864504814148,    0.4314272403717041,  0.5490957498550415,
    0.19120313227176666, 0.2008785456418991,  0.7301015257835388,    0.8702513575553894,  0.3416716754436493,
    0.5429239869117737,  0.7522414922714233,  0.14389172196388245,   0.4598456621170044,  0.5371165871620178,
    0.8278704881668091,  0.7037304043769836,  0.3541336953639984,    0.6913555264472961,  0.8395401835441589,
    0.8199893236160278,  0.23796868324279785, 0.2921958863735199,    0.8672813773155212,  0.4616871476173401,
    0.5562946796417236,  0.4834187924861908,  0.2073555737733841,    0.9447301030158997,  0.5022318959236145,
    0.1338326334953308,  0.2627362608909607,  0.8643618226051331,    0.48977890610694885, 0.6201004385948181,
    0.8010535836219788,  0.24458089470863342, 0.1949210911989212,    0.5726466178894043,  0.1964733749628067,
    0.16847307980060577, 0.8730841279029846,  0.14360277354717255,   0.35932090878486633, 0.14843980967998505,
    0.8539500832557678,  0.2337915450334549,  0.5849111080169678,    0.23679177463054657, 0.22367314994335175,
    0.44585657119750977, 0.2237524837255478,  0x1.477d380000000p-2f, 0.5685727596282959,  0.4509042799472809,
    0.8087968230247498,  0.7991214394569397,  0.2698984742164612,    0.12974858283996582, 0.6583283543586731,
  };
  std::vector<int32_t> input_shape = {2, 10, 5, 0, -1522105000};
  const int out_shape = 2 * 10 * 5;
  std::vector<float> output(out_shape);
  std::vector<float> sum_data(out_shape);
  SoftmaxParameter softmax_parameter = {{"", 138, 1, 0}, 0};
  const int n_dim = 3;
  Softmax(input.data(), output.data(), sum_data.data(), softmax_parameter.axis_, n_dim, input_shape.data());
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
