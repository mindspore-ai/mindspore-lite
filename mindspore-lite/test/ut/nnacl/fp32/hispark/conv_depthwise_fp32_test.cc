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
#include <numeric>
#include <cmath>
#include <vector>
#include "nnacl_c/fp32/conv_depthwise_fp32.h"
#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
// Hexadecimal literals preserve the exact reference values across toolchains.
constexpr double kValue01 = 0x1.db189ff8c8172p-3;

class HiSparkConvDepthwiseFp32Test : public ::testing::Test {
 public:
  HiSparkConvDepthwiseFp32Test() {}
};

// compare precision

constexpr int task_id = 0;
constexpr int thread_num = 1;

// each TEST_F represents a testcase; secode parameter is testcase name, which needs to be unique
// ConvDwSWFp32 Function:groups=ic=oc=2
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_01) {
  std::vector<float> input = {
    -0.0359280743, 1.75393152,   0, 0, 0.0191309676, 0.367946625, 0, 0, 1.86049688,   0.320862383,  0, 0,
    2.06840205,    -2.32459259,  0, 0, -0.238134459, 1.28903222,  0, 0, -0.414404869, 0.309092462,  0, 0,
    1.09610248,    0.725290895,  0, 0, -0.535755515, 2.08243108,  0, 0, -0.317597032, 2.24538732,   0, 0,
    0.157373384,   0.737466216,  0, 0, 0.25765416,   0.732485294, 0, 0, -1.15059042,  -1.77276742,  0, 0,
    -0.209513098,  1.21849549,   0, 0, 0.301313221,  -1.27650511, 0, 0, -0.286580175, -0.485276908, 0, 0,
    -1.59791017,   -0.412211895, 0, 0};
  std::vector<float> weight_data = {0.031590879, -0.19704479,  0, 0, -0.469336808, -0.217585504, 0, 0,
                                    0.327695608, -0.138997853, 0, 0, 0.227606416,  0.109130025,  0, 0};
  std::vector<float> bias_data = {0.419273973, -0.26003623, 0, 0};
  std::vector<float> benchmark = {
    0.4110965,    -0.06862964,  0, 0, 0.41185483,  -0.4636749,  0, 0, 0.84900415,  -0.2761643, 0, 0,
    1.4997321,    -0.55831826,  0, 0, 1.0970802,   0.06307715,  0, 0, 0.38193542,  -0.5009942, 0, 0,
    0.2368033,    -0.8311406,   0, 0, -0.33963996, -0.36616537, 0, 0, -0.25548196, 0.30897903, 0, 0,
    0.30905187,   -0.09144083,  0, 0, 0.45875213,  -0.2954718,  0, 0, 0.53799057,  -0.8129117, 0, 0,
    0.0019556284, -0.5013242,   0, 0, 0.527901,    -1.1513338,  0, 0, 0.02530557,  -0.4239576, 0, 0,
    0.5206474,    -0.6156255,   0, 0, 0.33530396,  -1.1716135,  0, 0, 0.3368305,   -0.4402551, 0, 0,
    0.5098223,    0.0038276315, 0, 0, -0.1407023,  0.14657491,  0, 0, 0.5176062,   -0.5251632, 0, 0,
    0.27123788,   -0.22238542,  0, 0, 0.56329536,  0.09708166,  0, 0, 1.1601787,   -0.0747236, 0, 0,
    0.3687946,    -0.17881203,  0, 0};
  std::vector<float> output;
  const int out_shape = 1 * 2 * 5 * 5 * 2;
  output.resize(out_shape, 0.0f);
  ConvParameter conv_parameter = {{"", 35, thread_num, 0},
                                  {Rounding_No},
                                  2,
                                  2,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  2,
                                  0,
                                  1,
                                  4,
                                  4,
                                  2,
                                  1,
                                  5,
                                  5,
                                  2,
                                  1,
                                  0,
                                  0,
                                  (PadType)(0),
                                  (ActType)(0),
                                  0,
                                  0,
                                  0};
  SlidingWindowParam sliding = {1, 4, 1, 4, 1, 4, 0, 100, 20, 4, 4, 4, 64, 16, 16, 4, 16, 4, 16};
  ConvDwSWFp32(output.data(), input.data(), weight_data.data(), bias_data.data(), &conv_parameter, &sliding, task_id);
  std::cout << "ConvDepthwiseFp32_01 output:\n";
  std::for_each(output.begin(), output.end(), [](float value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.99999);
}

// ConvDw Function:groups=ic=oc=32
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_02) {
  std::vector<float> input = {
    -0.0393183231, -0.0593084805, 0.413515061,  -0.540465176,    -0.00930173881, -1.89222801,  1.62432432,
    0.166798428,   0.484038889,   -0.248567194, -0.764596999,    -1.10731506,    -0.410229355, 0.223117366,
    0.0698814243,  -2.08497047,   -0.6045205,   0.313817739,     -1.73402941,    -2.40398455,  -1.23366499,
    -0.209313586,  0.027867103,   0.291950971,  -1.19595003,     -0.236524805,   -0.87481755,  0.421193928,
    0.335145593,   0.814875901,   -0.347999901, -0.61998117,     -1.48473167,    1.70875621,   0.273103923,
    -0.250824988,  0.320952713,   2.11437249,   -0.000740586431, 0.0412540361,   -0.996700406, -0.347587615,
    1.50946033,    -0.716825068,  0.0437615477, -0.162472516,    0.570243001,    -1.32941151,  -1.04700673,
    0.373129755,   -0.187365532,  -0.410046488, 1.00925922,      -0.432540655,   -0.356318504, 1.20334077,
    0.350060225,   0.981389165,   -0.94004637,  -0.852023005,    -1.95176888,    1.16144705,   0.316896975,
    0.75511086,    0.0586894415,  -2.78044081,  -0.0468253009,   1.08732736,     0.466510415,  -0.504856646,
    -1.14553392,   0.862606049,   0.376203895,  -0.0173671711,   -0.174949765,   -0.667022765, -0.0853191465,
    -1.66998267,   1.50816405,    -0.38684684,  1.58643734,      -0.685665548,   1.07535279,   -1.39865148,
    0.755794704,   -1.50300658,   -0.783316612, -0.35428527,     0.0605339594,   0.208039686,  0.769388556,
    0.43350029,    -0.590971231,  -0.305130243, -2.61166549,     -1.86385703,    -0.442271322, -0.563524187,
    0.0297056604,  -1.09992504,   -0.350054204, -0.316683531,    0.561273277,    0.855733395,  -0.0516756698,
    0.10456188,    -0.394804001,  -0.143837348, -2.53471971,     -0.765978813,   -1.49269199,  0.40163219,
    0.771534503,   -0.178545862,  -0.637735844, 0.184710503,     0.495082557,    -1.00676155,  -1.13281012,
    0.304490715,   0.11256247,    -1.79713392,  -0.0244918298,   -0.400658369,   2.06247425,   -1.58472943,
    -1.09584153,   -1.07442605};
  std::vector<float> weight_data = {
    0.262206435,   0.0886772275,  -0.0397188067, -0.0543422699,  0.146374643,   0.186792195,   0.370565176,
    0.358108282,   -0.441370189,  -0.0291877389, 0.41915679,     0.165676892,   -0.466587245,  -0.0360612869,
    -0.396125555,  0.400759399,   0.466987908,   -0.226292849,   0.325887263,   0.351267219,   0.356384337,
    -0.306638837,  -0.139014542,  0.45073837,    0.0404239893,   -0.386720538,  -0.228460014,  0.237669051,
    -0.445224106,  -0.267713428,  0.278734744,   0.0608506203,   -0.414058387,  -0.0868331194, -0.378307521,
    -0.256060779,  0.246994436,   0.322429895,   0.148269534,    0.281661868,   -0.300220966,  0.409253836,
    -0.394493163,  0.38710928,    -0.135778666,  0.337638915,    0.19446969,    -0.479008794,  0.216769457,
    kValue01,      -0.0851353407, 0.0532165766,  -0.00273400545, -0.450683355,  0.260259688,   0.469913006,
    0.370952725,   0.401998401,   -0.284432352,  -0.316526294,   -0.0616041422, 0.151175439,   0.388299584,
    0.253352582,   -0.235639036,  0.0486798882,  -0.47043699,    0.207998157,   0.412344635,   0.426472068,
    -0.392396927,  -0.242304385,  0.355888605,   -0.182486355,   -0.48536396,   -0.473725677,  0.0227862597,
    -0.171311557,  -0.466371059,  0.306440115,   0.335695624,    0.445270538,   -0.196039796,  -0.0415707231,
    -0.0861006379, 0.127390325,   -0.0678130388, 0.323018372,    -0.160773158,  0.176245093,   -0.365837514,
    0.0373160839,  0.306944251,   -0.415158927,  0.198557436,    0.395661652,   -0.191268861,  0.248519659,
    -0.195078373,  0.27376765,    -0.158677757,  0.131004214,    0.183964252,   0.396154344,   -0.399186015,
    0.247639418,   0.407855868,   -0.261358678,  0.494001269,    -0.0185089111, -0.18646872,   -0.0370073915,
    -0.163479209,  -0.410005987,  -0.480466545,  -0.166553199,   -0.222284913,  0.0292571187,  0.184105933,
    -0.400294065,  -0.439422846,  0.372694671,   -0.294034481,   0.161165118,   -0.467785418,  0.166019082,
    -0.378058672,  -0.318918943};
  std::vector<float> bias_data = {
    0.348128855,  0.365255117,   -0.322073877, 0.0432502031,  -0.00614273548, -0.120148122, 0.424458921,
    -0.152513623, 0.485251606,   -0.370894372, 0.398353159,   -0.0307106376,  0.436127901,  -0.0342230201,
    0.0177285671, -0.224750996,  0.147439718,  0.361350954,   0.41499877,     0.29804945,   0.228297532,
    -0.37345916,  -0.0524227023, 0.245125055,  0.00463569164, -0.376112103,   0.360785961,  0.116780877,
    0.221932411,  0.462402523,   0.402473927,  0.244729638};
  std::vector<float> benchmark = {
    0.35564923,   0.35051578,   -0.40274173,  -0.10471168,  -0.0046667564, -0.36803797,  0.7232765,    -0.0864357,
    0.29203004,   -0.4324494,   0.0865078,    0.25869575,   0.23347408,    -0.03835268,  0.0046978677, -0.14759168,
    0.24626625,   0.23268381,   1.2481419,    0.6984408,    0.50252265,    -0.37958306,  -0.047292203, 0.12825882,
    0.53016347,   -0.46426365,  0.6180125,    0.18466264,   0.06515619,    0.5976875,    0.5340383,    0.44245338,
    0.64137673,   0.7870275,    -0.56988335,  -0.13783333,  -0.060906313,  -0.6501388,   -0.21305722,  -0.17658664,
    1.0553844,    -0.41161063,  1.3851032,    0.68120134,   0.44839856,    -0.06943841,  -0.121194586, -0.81447154,
    0.115668654,  0.34809932,   0.8449604,    0.4662794,    0.11017378,    -0.4127786,   -0.1199128,   -0.1422596,
    0.04308789,   -0.05203992,  0.9572331,    -0.004818201, 1.2378124,     0.3169219,    0.21357031,   -0.24139228,
    0.6979896,    0.44843718,   -0.45055205,  -0.00892093,  0.1262004,     0.7815727,    0.42474952,   -0.16250965,
    0.1305373,    -0.30746436,  -0.33428448,  0.3088678,    0.43712506,    -0.006389601, -0.24821627,  -0.632136,
    -0.20403585,  0.52749467,   0.45172986,   0.31509537,   0.14139967,    -0.42856064,  -0.028259661, 0.63382626,
    -0.051644597, -0.20314708,  0.7046902,    0.08498672,   -0.37715185,   -0.019782603, 0.46539617,   0.54349804,
    0.35318348,   -0.32058913,  -0.46937513,  0.4793172,    -0.08246504,   -0.7963973,   0.45455945,   0.23619226,
    0.18975765,   -0.47692224,  0.6286272,    -0.28503036,  0.44968054,    0.072019644,  -0.24990705,  0.7882844,
    -0.2429514,   0.71527755,   0.045954913,  0.4030675,    0.06366862,    -0.32309866,  -0.18938325,  0.5241349,
    -0.46560523,  -0.3936594,   0.3833856,    0.053327054,  0.4777338,     0.5349343,    1.2547085,    0.68207514,
    1.0233481,    -0.063779205, -0.42558205,  0.061884932,  0.31967813,    -0.048658796, 1.5790253,    0.048827246,
    0.7253565,    -0.47682792,  -0.59371346,  -0.13807786,  -0.63250506,   0.2031388,    -0.324082,    -0.5569315,
    0.04460714,   0.1447933,    -0.038549066, -0.5408339,   -0.38924444,   -0.33526006,  -0.30446997,  0.7058575,
    0.026951654,  -0.5232425,   0.55375665,   0.4381777,    -0.953236,     0.28341377,   0.324252,     0.0035107732,
    0.063039064,  0.4893506,    -0.34689587,  -0.17190178,  -0.10350637,   0.13974348,   0.20394258,   -0.34508818,
    0.90677464,   -0.37983018,  1.2226774,    -0.081332535, 0.35795254,    0.102856964,  0.4879891,    -0.63444895,
    -0.08249901,  0.19741315,   0.47896034,   0.146335,     0.5453548,     -0.3690771,   0.07393004,   0.88587296,
    0.0006894986, -1.0723715,   0.584509,     -0.10066962,  1.7239716,     0.80938214,   0.27321663,   -0.13443059,
    0.323828,     0.60668945,   -0.30435953,  -0.23517168,  0.10908274,    -0.282929,    0.25461113,   0.0904496,
    0.3723073,    -0.37800196,  0.46736965,   -0.28892133,  0.44771242,    -0.59807414,  0.31102076,   -0.039447963,
    0.4913309,    0.20228988,   0.32344824,   0.223618,     0.22623119,    0.30392087,   -0.25628844,  0.0786418,
    0.02709093,   -0.29248047,  0.14194697,   -0.020433366, 0.2583387,     0.4162743,    -0.61163473,  -0.22748336,
    0.54664373,   0.1676259,    -0.3314519,   0.26581,      -0.024318883,  -0.31655964,  0.083183676,  0.39742023,
    0.33472055,   -0.3275951,   0.48076928,   -0.19690166,  0.82009757,    -0.23262554,  -0.86997706,  -0.5721688,
    1.0555319,    0.475093,     0.8197364,    -0.18342128,  0.49629736,    0.5411517,    -0.2383551,   0.22851925,
    0.04883807,   -1.1790103,   0.19197771,   0.34662938,   0.3579901,     0.3045178,    -0.7510028,   -0.14089584,
    0.23216248,   0.31528336,   -0.32325375,  0.10302263,   -0.057381794,  -0.17930213,  0.63244724,   0.15393159,
    0.5080597,    -0.3739463,   0.23286839,   -0.054541163, 1.6187958,     -0.006600838, 0.609022,     -0.06379312,
    0.50773704,   0.40175462,   0.20716879,   0.3629322,    0.4047372,     -0.064746976, 0.10505438,   0.3823707,
    0.009185916,  0.3188765,    0.36638138,   0.02155678,   -0.69633085,   0.88665587,   0.09702483,   0.17935014};
  std::vector<float> output;
  const int out_shape = 1 * 32 * 3 * 3;
  output.resize(out_shape, 0.0f);
  ConvParameter conv_parameter = {{"", 35, thread_num, 0},
                                  {Rounding_No},
                                  2,
                                  2,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  1,
                                  32,
                                  0,
                                  1,
                                  2,
                                  2,
                                  32,
                                  1,
                                  3,
                                  3,
                                  32,
                                  1,
                                  0,
                                  0,
                                  (PadType)(0),
                                  (ActType)(0),
                                  0,
                                  0,
                                  0};
  ConvDw(output.data(), input.data(), weight_data.data(), bias_data.data(), &conv_parameter, task_id);
  std::cout << "ConvDepthwiseFp32_02 output:\n";
  std::for_each(output.begin(), output.end(), [](float value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.99999);
}

// DeconvDwSWFp32 Function:groups=ic=oc=1_convtransposefusion
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_03) {
  std::vector<float> input = {
    -1.46685982,  0, 0, 0, -0.279319704, 0, 0, 0, -1.04207599,  0, 0, 0, 0.621060789,  0, 0, 0,
    -0.26511085,  0, 0, 0, 1.91216159,   0, 0, 0, 0.297707349,  0, 0, 0, 0.334060371,  0, 0, 0,
    0.389538914,  0, 0, 0, 0.387203306,  0, 0, 0, 0.0436142683, 0, 0, 0, 0.17886205,   0, 0, 0,
    -0.113458648, 0, 0, 0, -1.06372654,  0, 0, 0, 0.500323176,  0, 0, 0, -0.442874461, 0, 0, 0};
  std::vector<float> weight_data = {0.267582029,    0, 0, 0, 0.157562658,  0, 0, 0, -0.0270483494, 0, 0, 0,
                                    0.262338459,    0, 0, 0, 0.105966568,  0, 0, 0, 0.23179543,    0, 0, 0,
                                    -0.00950237177, 0, 0, 0, -0.065256238, 0, 0, 0, -0.269922227,  0, 0, 0};
  std::vector<float> bias_data = {-0.300953031, 0, 0, 0};
  std::vector<float> benchmark = {
    -0.4563911259174347,  0, 0, 0, -0.7142407298088074,  0, 0, 0, -0.3305515944957733,   0, 0, 0,
    -0.6390746831893921,  0, 0, 0, -0.41137826442718506, 0, 0, 0, -0.37957334518432617,  0, 0, 0,
    -0.2351413518190384,  0, 0, 0, -0.15699398517608643, 0, 0, 0, -0.24700285494327545,  0, 0, 0,
    0.6164700984954834,   0, 0, 0, 0.018559575080871582, 0, 0, 0, -0.18771591782569885,  0, 0, 0,
    -0.18604351580142975, 0, 0, 0, 0.0557609498500824,   0, 0, 0, -0.2888456881046295,   0, 0, 0,
    -0.4776269197463989,  0, 0, 0, -0.3290459215641022,  0, 0, 0, 0.13922899961471558,   0, 0, 0,
    -0.09832783043384552, 0, 0, 0, 0.2203773856163025,   0, 0, 0, -0.2694060206413269,   0, 0, 0,
    -0.14430895447731018, 0, 0, 0, -0.2655538022518158,  0, 0, 0, -0.22351935505867004,  0, 0, 0,
    -0.22227610647678375, 0, 0, 0, -0.15449152886867523, 0, 0, 0, -0.364724725484848,    0, 0, 0,
    -0.8187196850776672,  0, 0, 0, -0.3135083019733429,  0, 0, 0, -0.3378046452999115,   0, 0, 0,
    -0.29457056522369385, 0, 0, 0, -0.39596128463745117, 0, 0, 0, -0.25967493653297424,  0, 0, 0,
    -0.10908137261867523, 0, 0, 0, -0.25992241501808167, 0, 0, 0, -0.1997593641281128,   0, 0, 0,
    -0.29633137583732605, 0, 0, 0, -0.24392104148864746, 0, 0, 0, -0.2819996476173401,   0, 0, 0,
    -0.2594936192035675,  0, 0, 0, -0.3442497253417969,  0, 0, 0, -0.691342830657959,    0, 0, 0,
    -0.4938240647315979,  0, 0, 0, -0.24323272705078125, 0, 0, 0, -0.2249668836593628,   0, 0, 0,
    -0.4464632570743561,  0, 0, 0, -0.3824053704738617,  0, 0, 0, -0.3372528553009033,   0, 0, 0,
    -0.31297585368156433, 0, 0, 0, -0.6063085794448853,  0, 0, 0, -0.41367247700691223,  0, 0, 0,
    -0.41626596450805664, 0, 0, 0, -0.24793550372123718, 0, 0, 0, -0.3011634051799774,   0, 0, 0,
    -0.3478829264640808,  0, 0, 0, -0.4036093056201935,  0, 0, 0, -0.29354915022850037,  0, 0, 0,
    -0.26022011041641235, 0, 0, 0, -0.23153823614120483, 0, 0, 0, -0.018583834171295166, 0, 0, 0,
    -0.33360224962234497, 0, 0, 0, -0.4317930340766907,  0, 0, 0, -0.27205270528793335,  0, 0, 0,
    -0.18141137063503265, 0, 0, 0};
  std::vector<float> output;
  const int out_shape = 1 * 1 * 8 * 8 * 4;
  output.resize(out_shape, 0.0f);
  ConvParameter conv_parameter = {
    {"", 35, 1, 0}, {Rounding_No}, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 1, 4, 4, 1, 1, 8, 8, 1, 1, 0, 0,
    (PadType)(0),   (ActType)(0),  0, 0, 0};
  SlidingWindowParam sliding = {1, 4, 1, 4, 1, 4, 0, 64, 16, 4, 4, 4, 256, 32, 64, 8, 32, 4, 36};
  DeconvDwSWFp32(output.data(), input.data(), weight_data.data(), bias_data.data(), &conv_parameter, &sliding, task_id);
  std::cout << "ConvDepthwiseFp32_03 output:\n";
  std::for_each(output.begin(), output.end(), [](float value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.99999);
}

// DeconvDwSWFp32 Function:groups=ic=oc=1_convtransposefusion
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_04) {
  std::vector<float> input = {
    -1.46685982,  0, 0, 0, -0.279319704, 0, 0, 0, -1.04207599,  0, 0, 0, 0.621060789,  0, 0, 0,
    -0.26511085,  0, 0, 0, 1.91216159,   0, 0, 0, 0.297707349,  0, 0, 0, 0.334060371,  0, 0, 0,
    0.389538914,  0, 0, 0, 0.387203306,  0, 0, 0, 0.0436142683, 0, 0, 0, 0.17886205,   0, 0, 0,
    -0.113458648, 0, 0, 0, -1.06372654,  0, 0, 0, 0.500323176,  0, 0, 0, -0.442874461, 0, 0, 0};
  std::vector<float> weight_data = {0.267582029,    0, 0, 0, 0.157562658,  0, 0, 0, -0.0270483494, 0, 0, 0,
                                    0.262338459,    0, 0, 0, 0.105966568,  0, 0, 0, 0.23179543,    0, 0, 0,
                                    -0.00950237177, 0, 0, 0, -0.065256238, 0, 0, 0, -0.269922227,  0, 0, 0};
  std::vector<float> bias_data = {-0.300953031, 0, 0, 0};
  std::vector<float> benchmark = {
    -0.4563911259174347,  0, 0, 0, -0.7142407298088074,  0, 0, 0, -0.3305515944957733,   0, 0, 0,
    -0.6390746831893921,  0, 0, 0, -0.41137826442718506, 0, 0, 0, -0.37957334518432617,  0, 0, 0,
    -0.2351413518190384,  0, 0, 0, -0.15699398517608643, 0, 0, 0, -0.24700285494327545,  0, 0, 0,
    0.6164700984954834,   0, 0, 0, 0.018559575080871582, 0, 0, 0, -0.18771591782569885,  0, 0, 0,
    -0.18604351580142975, 0, 0, 0, 0.0557609498500824,   0, 0, 0, -0.2888456881046295,   0, 0, 0,
    -0.4776269197463989,  0, 0, 0, -0.3290459215641022,  0, 0, 0, 0.13922899961471558,   0, 0, 0,
    -0.09832783043384552, 0, 0, 0, 0.2203773856163025,   0, 0, 0, -0.2694060206413269,   0, 0, 0,
    -0.14430895447731018, 0, 0, 0, -0.2655538022518158,  0, 0, 0, -0.22351935505867004,  0, 0, 0,
    -0.22227610647678375, 0, 0, 0, -0.15449152886867523, 0, 0, 0, -0.364724725484848,    0, 0, 0,
    -0.8187196850776672,  0, 0, 0, -0.3135083019733429,  0, 0, 0, -0.3378046452999115,   0, 0, 0,
    -0.29457056522369385, 0, 0, 0, -0.39596128463745117, 0, 0, 0, -0.25967493653297424,  0, 0, 0,
    -0.10908137261867523, 0, 0, 0, -0.25992241501808167, 0, 0, 0, -0.1997593641281128,   0, 0, 0,
    -0.29633137583732605, 0, 0, 0, -0.24392104148864746, 0, 0, 0, -0.2819996476173401,   0, 0, 0,
    -0.2594936192035675,  0, 0, 0, -0.3442497253417969,  0, 0, 0, -0.691342830657959,    0, 0, 0,
    -0.4938240647315979,  0, 0, 0, -0.24323272705078125, 0, 0, 0, -0.2249668836593628,   0, 0, 0,
    -0.4464632570743561,  0, 0, 0, -0.3824053704738617,  0, 0, 0, -0.3372528553009033,   0, 0, 0,
    -0.31297585368156433, 0, 0, 0, -0.6063085794448853,  0, 0, 0, -0.41367247700691223,  0, 0, 0,
    -0.41626596450805664, 0, 0, 0, -0.24793550372123718, 0, 0, 0, -0.3011634051799774,   0, 0, 0,
    -0.3478829264640808,  0, 0, 0, -0.4036093056201935,  0, 0, 0, -0.29354915022850037,  0, 0, 0,
    -0.26022011041641235, 0, 0, 0, -0.23153823614120483, 0, 0, 0, -0.018583834171295166, 0, 0, 0,
    -0.33360224962234497, 0, 0, 0, -0.4317930340766907,  0, 0, 0, -0.27205270528793335,  0, 0, 0,
    -0.18141137063503265, 0, 0, 0};
  std::vector<float> output;
  const int out_shape = 1 * 1 * 8 * 8 * 4;
  output.resize(out_shape, 0.0f);
  ConvParameter conv_parameter = {
    {"", 35, 1, 0}, {Rounding_No}, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 1, 4, 4, 1, 1, 8, 8, 1, 1, 0, 0,
    (PadType)(0),   (ActType)(0),  0, 0, 0};
  SlidingWindowParam sliding = {1, 4, 1, 4, 1, 4, 0, 64, 16, 4, 4, 4, 256, 32, 64, 8, 32, 4, 36};
  DeconvDwSWFp32(output.data(), input.data(), weight_data.data(), bias_data.data(), &conv_parameter, &sliding, task_id);
  std::cout << "ConvDepthwiseFp32_03 output:\n";
  std::for_each(output.begin(), output.end(), [](float value) { std::cout << value << " "; });
  std::cout << std::endl;
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  printf("\nSimilarity: %f\n", sim);
  ASSERT_GT(sim, 0.99999);
}

// CheckConvDwUse3X3-condition1
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_05) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  conv_param->kernel_h_ = conv_param->kernel_w_ = 3;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->input_h_ = conv_param->input_w_ = 1;
  conv_param->input_channel_ = 3;
  conv_param->output_channel_ = 6;
  conv_param->output_h_ = conv_param->output_w_ = 8;
  conv_param->op_parameter_.thread_num_ = 1;
  bool result = CheckConvDwUse3X3(const_cast<const ConvParameter *>(conv_param));
  ASSERT_EQ(result, false);
  delete conv_param;
}

// CheckConvDwUse3X3-condition2
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_06) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  conv_param->kernel_h_ = conv_param->kernel_w_ = 2;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->input_h_ = conv_param->input_w_ = 2;
  conv_param->input_channel_ = 3;
  conv_param->output_channel_ = 6;
  conv_param->output_h_ = conv_param->output_w_ = 8;
  conv_param->op_parameter_.thread_num_ = 1;
  bool result = CheckConvDwUse3X3(const_cast<const ConvParameter *>(conv_param));
  ASSERT_EQ(result, false);
  delete conv_param;
}

// CheckConvDwUseIndirectBuffer
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_07) {
  ConvParameter *conv_param = new (std::nothrow) ConvParameter();
  conv_param->kernel_h_ = conv_param->kernel_w_ = 3;
  conv_param->dilation_h_ = conv_param->dilation_w_ = 1;
  conv_param->stride_h_ = conv_param->stride_w_ = 1;
  conv_param->input_h_ = conv_param->input_w_ = 2;
  conv_param->input_channel_ = 3;
  conv_param->output_channel_ = 6;
  conv_param->output_h_ = conv_param->output_w_ = 8;
  conv_param->op_parameter_.thread_num_ = 1;
  bool result = CheckConvDwUseIndirectBuffer(const_cast<const ConvParameter *>(conv_param));
  ASSERT_EQ(result, true);
  delete conv_param;
}

// InitSlidingParamConv-condition1
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_08) {
  ConvParameter conv_parameter = {
    {"", 35, 1, 0}, {Rounding_No}, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 1, 4, 4, 1, 1, 8, 8, 1, 1, 0, 0,
    (PadType)(0),   (ActType)(0),  0, 0, 0};
  SlidingWindowParam sliding = {1, 4, 1, 4, 1, 4, 0, 64, 16, 4, 4, 4, 256, 32, 64, 8, 32, 4, 36};
  const int input_block = 2;
  const int weight_block = 2;
  InitSlidingParamConv(&sliding, &conv_parameter, input_block, weight_block);
  EXPECT_EQ(sliding.right_, 2);
}

// InitSlidingParamConv-condition2
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_09) {
  ConvParameter conv_parameter = {
    {"", 35, 1, 0}, {Rounding_No}, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 1, 4, 4, 1, 1, 8, 8, 1, 1, 0, 0,
    (PadType)(0),   (ActType)(0),  0, 0, 0};
  SlidingWindowParam sliding = {1, 4, 1, 4, 1, 4, 0, 64, 16, 4, 4, 4, 256, 32, 64, 8, 32, 4, 36};
  const int input_block = 0;
  const int weight_block = 2;
  InitSlidingParamConv(&sliding, &conv_parameter, input_block, weight_block);
  EXPECT_EQ(sliding.kernel_step_, 18);
}

// InitSlidingParamConvDw-condition1
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_10) {
  ConvParameter conv_parameter = {
    {"", 35, 1, 0}, {Rounding_No}, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 1, 4, 4, 1, 1, 8, 8, 1, 1, 0, 0,
    (PadType)(0),   (ActType)(0),  0, 0, 0};
  SlidingWindowParam sliding = {1, 4, 1, 4, 1, 4, 0, 64, 16, 4, 4, 4, 256, 32, 64, 8, 32, 4, 36};
  const int block = 0;
  InitSlidingParamConvDw(&sliding, &conv_parameter, block);
  EXPECT_EQ(sliding.right_, 4);
}

// InitSlidingParamConvDw-condition2
TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_11) {
  ConvParameter conv_parameter = {
    {"", 35, 1, 0}, {Rounding_No}, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 1, 4, 4, 1, 1, 8, 8, 1, 1, 0, 0,
    (PadType)(0),   (ActType)(0),  0, 0, 0};
  SlidingWindowParam sliding = {1, 4, 1, 4, 1, 4, 0, 64, 16, 4, 4, 4, 256, 32, 64, 8, 32, 4, 36};
  const int block = 2;
  InitSlidingParamConvDw(&sliding, &conv_parameter, block);
  EXPECT_EQ(sliding.right_, 2);
}

TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_12) {
  constexpr int kChannels = 8;
  constexpr int kStepW = 3;
  constexpr int kStepH = 18;
  ConvParameter param{};
  param.input_batch_ = 1;
  param.input_h_ = 4;
  param.input_w_ = 4;
  param.input_channel_ = kChannels;
  param.output_batch_ = 1;
  param.output_h_ = 2;
  param.output_w_ = 2;
  param.output_channel_ = kChannels;
  param.kernel_h_ = 3;
  param.kernel_w_ = 3;
  param.stride_h_ = 3;
  param.stride_w_ = 3;
  param.dilation_h_ = 1;
  param.dilation_w_ = 1;
  param.pad_u_ = 1;
  param.pad_d_ = 1;
  param.pad_l_ = 1;
  param.pad_r_ = 1;
  std::vector<float> src(4 * 4 * kChannels);
  std::iota(src.begin(), src.end(), 0.0f);
  std::vector<float> zero(kChannels, 0.0f);
  std::vector<float *> indirect(2 * kStepH);
  ConvDwInitIndirection(indirect.data(), src.data(), zero.data(), &param, kStepH, kStepW);
  // Each 3x3 window is stored column by column. Padding uses the shared zero pixel.
  const int pixels[] = {-1, -1, -1, -1, 0,  4,  -1, 1,  5,  -1, 2,  6,  -1, 3,  7,  -1, -1, -1,
                        -1, -1, -1, 8,  12, -1, 9,  13, -1, 10, 14, -1, 11, 15, -1, -1, -1, -1};
  for (size_t i = 0; i < indirect.size(); ++i) {
    ASSERT_EQ(indirect[i], pixels[i] < 0 ? zero.data() : src.data() + pixels[i] * kChannels) << "index " << i;
    for (int c = 0; c < kChannels; ++c) {
      ASSERT_FLOAT_EQ(indirect[i][c], pixels[i] < 0 ? 0.0f : static_cast<float>(pixels[i] * kChannels + c));
    }
  }
}

TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_13) {
  constexpr int kChannels = 8;
  constexpr int kKernel = 9;
  std::vector<float> bias(kChannels, 1.0f);
  std::vector<float> weights(kChannels * kKernel, 1.0f);
  std::vector<float> src = {1, 2,  3,  4,  1, 2,  3,  4,  5,  6,  7,  8,  5,  6,  7,  8,
                            9, 10, 11, 12, 9, 10, 11, 12, 13, 14, 15, 16, 13, 14, 15, 16};
  std::vector<float> zero(kChannels, 0.0f);
  // Pad the two input rows on the right and bottom to form a 3x3 window.
  std::vector<float *> input = {src.data(),
                                src.data() + 2 * kChannels,
                                zero.data(),
                                src.data() + kChannels,
                                src.data() + 3 * kChannels,
                                zero.data(),
                                zero.data(),
                                zero.data(),
                                zero.data()};
  std::vector<float> output(kChannels, 0.0f);
  ConvDwFp32IndirectRow(output.data(), input.data(), weights.data(), bias.data(), kChannels, 1, 3, true, true, kKernel);
  const std::vector<float> benchmark(kChannels, 6.0f);
  ASSERT_EQ(output, benchmark);
}

TEST_F(HiSparkConvDepthwiseFp32Test, ConvDepthwiseFp32_14) {
  const int channels = 8;
  const int kernel_h = 3;
  const int kernel_w = 3;
  const int input_h = 3;
  const int input_w = 3;
  const int stride_h = 1;
  const int stride_w = 1;
  const int pad_u = 0;
  const int pad_d = 0;
  const int pad_l = 0;
  const int pad_r = 0;
  const int output_h = (input_h - kernel_h + pad_u + pad_d) / stride_h + 1;
  const int output_w = (input_w - kernel_w + pad_l + pad_r) / stride_w + 1;
  const int output_size = output_h * output_w * channels;

  std::vector<float> input_data(input_h * input_w * channels, 1.0f);
  std::vector<float> weights(channels * kernel_h * kernel_w, 1.0f);
  std::vector<float> bias(channels, 1.0f);
  std::vector<float *> indirect_buffer;
  for (int kh = 0; kh < kernel_h; ++kh) {
    for (int kw = 0; kw < kernel_w; ++kw) {
      int index = (kw * input_w + kh) * channels;
      indirect_buffer.push_back(&input_data[index]);
    }
  }
  std::vector<float> output(output_size, 0.0f);

  ConvParameter conv_param{};
  conv_param.kernel_h_ = kernel_h;
  conv_param.kernel_w_ = kernel_w;
  conv_param.stride_h_ = stride_h;
  conv_param.stride_w_ = stride_w;
  conv_param.dilation_h_ = 1;
  conv_param.dilation_w_ = 1;
  conv_param.pad_u_ = pad_u;
  conv_param.pad_d_ = pad_d;
  conv_param.pad_l_ = pad_l;
  conv_param.pad_r_ = pad_r;
  conv_param.group_ = channels;
  conv_param.input_batch_ = 1;
  conv_param.input_h_ = input_h;
  conv_param.input_w_ = input_w;
  conv_param.input_channel_ = channels;
  conv_param.output_batch_ = 1;
  conv_param.output_h_ = output_h;
  conv_param.output_w_ = output_w;
  conv_param.output_channel_ = channels;
  conv_param.thread_num_ = 1;
  conv_param.act_type_ = ActType_No;
  conv_param.dynamic_shape_ = false;

  ConvDwIndirection(output.data(), indirect_buffer.data(), weights.data(), bias.data(), nullptr, &conv_param, 0);
  std::vector<float> benchmark(channels, 10.0f);
  ASSERT_EQ(output, benchmark);
}

}  // namespace
}  // namespace hispark
}  // namespace mindspore
