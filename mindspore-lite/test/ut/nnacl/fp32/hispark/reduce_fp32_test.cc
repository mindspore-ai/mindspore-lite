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
#include <vector>
#include "nnacl_c/fp32/reduce_fp32.h"
#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkReduceFp32Test : public ::testing::Test {
 public:
  HiSparkReduceFp32Test() {}
};

// 1.ReduceSum: input2x3_axis0
TEST_F(HiSparkReduceFp32Test, ReduceSum_2D_axis0) {
  std::vector<float> input = {4.82417536, 2.53431582, 2.14821053, -2.78197265, -1.50823438, 0.206001028};
  std::vector<float> benchmark = {2.04220271, 1.02608144, 2.35421157};
  const int out_shape = 1 * 3;
  int outer_size = 1;
  int inner_size = 3;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceSum(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 2.ReduceSum: input4x2x3x4_axis-1
TEST_F(HiSparkReduceFp32Test, ReduceSum_4D_axisf1) {
  std::vector<float> input = {
    -4.752411365509033,   -1.017972469329834,  -0.6957038044929504,  -1.972316026687622,   2.8458058834075928,
    2.5510995388031006,   -2.621727466583252,  -0.1680237352848053,  -1.4226622581481934,  -2.9165618419647217,
    4.795372486114502,    3.723363161087036,   -1.155680775642395,   -3.048827648162842,   -2.3510117530822754,
    -0.48526838421821594, -0.3968889117240906, 1.9966236352920532,   2.343195915222168,    -4.487029552459717,
    0.6325588226318359,   2.74393892288208,    -2.546661853790283,   -2.6590707302093506,  1.3171800374984741,
    2.9563660621643066,   -4.451525688171387,  -3.130493402481079,   3.799955129623413,    -4.406982898712158,
    2.3070573806762695,   2.74450945854187,    -1.2862062454223633,  3.2768263816833496,   -2.309507131576538,
    -0.2724061608314514,  -4.16419792175293,   -2.7337307929992676,  4.951859951019287,    4.777156352996826,
    3.125145435333252,    -1.0090516805648804, -0.29244011640548706, -4.309001445770264,   -2.1964385509490967,
    0.9248559474945068,   -4.2304487228393555, 4.112737655639648,    -4.947425842285156,   -1.450435757637024,
    0.8558907508850098,   -3.8020482063293457, 0.6099787354469299,   4.917321681976318,    4.655709266662598,
    3.334127426147461,    0.34161049127578735, -3.8598814010620117,  -0.3157893717288971,  0.25619110465049744,
    -4.303574562072754,   1.3896691799163818,  1.7704259157180786,   -3.4710822105407715,  -4.271298408508301,
    -0.8300104141235352,  -3.9914603233337402, 0.8718710541725159,   -3.3900160789489746,  -2.502568483352661,
    0.300487220287323,    3.4372432231903076,  -2.6980509757995605,  -2.6914291381835938,  -0.5147956013679504,
    1.6897003650665283,   1.0118516683578491,  0.626197099685669,    -0.25115999579429626, -2.6790292263031006,
    -4.363551139831543,   1.937954068183899,   -1.443711757659912,   -4.838315486907959,   -4.472952842712402,
    2.5404205322265625,   -3.2141849994659424, 3.2311503887176514,   -4.795168399810791,   2.6822547912597656,
    0.9343100786209106,   1.1037663221359253,  -2.9853382110595703,  4.213561534881592,    1.328355073928833,
    2.3333797454833984,
  };
  std::vector<float> benchmark = {
    -8.438404083251953,  2.607154130935669,   4.179512023925781,    -7.040788650512695,  -0.5440988540649414,
    -1.8292348384857178, -3.3084728717803955, 4.4445390701293945,   -0.5912931561470032, 2.831087589263916,
    -2.4853479862213135, -1.3892936706542969, -9.344018936157227,   13.51713752746582,   -3.577869415283203,
    -4.614561557769775,  -8.220898628234863,  -2.1548545360565186,  -4.21457576751709,   -1.2921404838562012,
    -8.707624435424805,  -1.9155666828155518, -0.07483720779418945, 4.889958381652832,
  };
  const int out_shape = 4 * 2 * 3 * 1;
  int outer_size = 24;
  int inner_size = 1;
  int axis_size = 4;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceSum(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 3.ReduceSumByLastAxis: input2x3x4_axis2
TEST_F(HiSparkReduceFp32Test, ReduceSumByLastAxis_3D_axis2) {
  std::vector<float> input = {
    -2.2862913608551025,    -3.036844253540039,  2.7737231254577637,  -4.351025104522705,   -4.503449440002441,
    -2.3335206508636475,    1.5147044658660889,  -3.3985888957977295, -0.47927331924438477, 2.520512580871582,
    4.291145324707031,      -0.9980717301368713, -4.887619495391846,  -3.2224855422973633,  4.620049953460693,
    -0.0014302731724455953, 2.9422473907470703,  3.5376336574554443,  -4.963805198669434,   1.3058643341064453,
    4.860068321228027,      -4.0066022872924805, -2.1404523849487305, -2.1157989501953125,
  };
  std::vector<float> benchmark = {
    -6.900437355041504, -8.720854759216309, 5.334312915802002,
    -3.491485834121704, 2.8219404220581055, -3.402785301208496,
  };
  const int out_shape = 2 * 3 * 1;
  int outer_size = 6;
  int inner_size = 1;
  int axis_size = 4;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceSumByLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 4.ReduceSumDim2Axis0: input2x3_axis0
TEST_F(HiSparkReduceFp32Test, ReduceSumDim2Axis0_2D_axis0) {
  std::vector<float> input = {
    4.8241753578186035, 2.534315824508667,   2.1482105255126953,
    -2.781972646713257, -1.5082343816757202, 0.20600102841854095,
  };
  std::vector<float> benchmark = {
    2.0422027111053467,
    1.0260814428329468,
    2.3542115688323975,
  };
  const int out_shape = 1 * 3;
  size_t col_size = 3;
  size_t col_len = 3;
  size_t row_len = 2;
  std::vector<float> output(out_shape, 0.0f);
  ReduceSumDim2Axis0(col_size, col_len, row_len, input.data(), output.data());
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 5.ReduceSumDim2Axis1: input1x4_axis1
TEST_F(HiSparkReduceFp32Test, ReduceSumDim2Axis1_2D_axis1) {
  std::vector<float> input = {
    3.358024835586548,
    -4.03873348236084,
    4.387191295623779,
    1.9745874404907227,
  };
  std::vector<float> benchmark = {
    5.681070327758789,
  };
  const int out_shape = 1 * 1;
  size_t col_len = 4;
  std::vector<float> output(out_shape, 0.0f);
  ReduceSumDim2Axis1(col_len, input.data(), output.data());
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 6.IntReduceSum: input2x3_axis1
TEST_F(HiSparkReduceFp32Test, IntReduceSum_2D_axis1) {
  std::vector<int32_t> input = {10, 20, 30, 40, 50, 60};
  std::vector<int32_t> benchmark = {60, 150};
  const int out_shape = 2 * 1;
  int outer_size = 2;
  int inner_size = 1;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  std::vector<int32_t> output(out_shape, 0.0f);
  IntReduceSum(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// 7.ReduceMean: input2x3_axis0
TEST_F(HiSparkReduceFp32Test, ReduceMean_2D_axis0) {
  std::vector<float> input = {
    1.8949365615844727,  -4.195303440093994, -4.131377696990967,
    -3.3536479473114014, 0.6579845547676086, -1.8842087984085083,
  };
  std::vector<float> benchmark = {
    -0.7293556928634644,
    -1.7686594724655151,
    -3.0077931880950928,
  };
  const int out_shape = 1 * 3;
  int outer_size = 1;
  int inner_size = 3;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMean(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 8.ReduceMean: input3x5x6_axis1
TEST_F(HiSparkReduceFp32Test, ReduceMean_3D_axis1) {
  std::vector<float> input = {
    1.4612852334976196,  2.4566142559051514,  1.9988877773284912,   -3.4985649585723877,  -2.4943654537200928,
    2.2422866821289062,  -0.6644967794418335, -2.1509156227111816,  1.2558236122131348,   -0.6853817105293274,
    -4.96857213973999,   4.327896595001221,   0.713518500328064,    1.6286773681640625,   3.3614089488983154,
    -1.5068801641464233, -1.4859533309936523, -0.8670676946640015,  1.879029631614685,    -2.8200814723968506,
    4.310932159423828,   -2.932419538497925,  -1.3759618997573853,  -1.2152867317199707,  -1.8706331253051758,
    1.8915274143218994,  -2.284165143966675,  3.353285312652588,    -1.3674299716949463,  -0.8548423051834106,
    1.1817129850387573,  -3.0728588104248047, 3.921017646789551,    -4.654062271118164,   -0.6426945924758911,
    -3.7523868083953857, -3.552178382873535,  -4.1809468269348145,  -4.23370361328125,    -1.2921490669250488,
    1.7700810432434082,  -4.301454067230225,  -3.0616931915283203,  -2.01297664642334,    -0.5970655083656311,
    4.970627307891846,   -4.784103870391846,  -2.737006187438965,   -1.4147059917449951,  -3.5352044105529785,
    2.416715383529663,   0.7038978934288025,  -4.547762393951416,   4.237016201019287,    2.3149924278259277,
    0.17181560397148132, 2.544631242752075,   -4.737120628356934,   -1.9777737855911255,  3.2884628772735596,
    -1.880845069885254,  3.922029495239258,   -2.9962785243988037,  1.6019953489303589,   -2.927635669708252,
    0.2146318405866623,  -4.541110992431641,  1.745093584060669,    1.1245054006576538,   -4.6843390464782715,
    2.959540843963623,   -0.791032075881958,  0.4813682734966278,   3.837303638458252,    -0.05400689318776131,
    -2.222094774246216,  3.535309314727783,   3.0721607208251953,   -0.18362383544445038, -1.2359861135482788,
    -2.9134414196014404, 2.912721633911133,   2.0953009128570557,   2.6122519969940186,   4.6362223625183105,
    -3.187966823577881,  -4.683104991912842,  0.020648546516895294, -0.40396949648857117, -1.824306607246399,
  };
  std::vector<float> benchmark = {
    0.3037406802177429,   0.2011643946170807,  1.7285773754119873,   -1.0539921522140503, -2.338456630706787,
    0.7265973091125488,   -0.906374454498291,  -2.526034116744995,   0.8103190660476685,  -1.0017613172531128,
    -2.0364506244659424,  -0.6530735492706299, -0.29759788513183594, 1.0160949230194092,  -1.9044653177261353,
    -0.47421368956565857, 1.0517092943191528,  0.6567411422729492,
  };
  const int out_shape = 3 * 1 * 6;
  int outer_size = 3;
  int inner_size = 6;
  int axis_size = 5;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMean(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 9.ReduceMeanWithAxis: input1x15_axis1
TEST_F(HiSparkReduceFp32Test, ReduceMeanWithAxis_2D_axis1) {
  std::vector<float> input = {
    -1.9657694101333618, 0.6500495672225952, 4.8462700843811035, -1.8543285131454468, -0.5059639811515808,
    1.6003854274749756,  -4.667708396911621, 0.82647705078125,   3.972541570663452,   2.4565937519073486,
    1.611391305923462,   0.6063506603240967, 3.177844762802124,  0.1349928379058838,  -1.4918662309646606,
  };
  std::vector<float> benchmark = {
    0.6264840364456177,
  };
  const int out_shape = 1 * 1;
  int64_t out_size = 1 * 15;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMeanWithAxis(input.data(), output.data(), out_size);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 10.IntReduceMean: input2x3_axis1
TEST_F(HiSparkReduceFp32Test, IntReduceMean_2D_axis1) {
  std::vector<int32_t> input = {10, 20, 30, 40, 50, 60};
  std::vector<int32_t> benchmark = {20, 50};
  const int out_shape = 2 * 1;
  int outer_size = 2;
  int inner_size = 1;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  std::vector<int32_t> output(out_shape, 0.0f);
  IntReduceMean(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  bool equality = compare_arrays(output.data(), benchmark.data(), output.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// 11.ReduceMax: input2x3_axis_0
TEST_F(HiSparkReduceFp32Test, ReduceMax_2D_axis0) {
  std::vector<float> input = {0.709276556968689,    0.617538571357727,  0.16737014055252075,
                              0.006563995499163866, 0.8954722285270691, 0.1160547062754631};
  std::vector<float> benchmark = {0.709276556968689, 0.8954722285270691, 0.16737014055252075};
  const int out_shape = 1 * 3;
  int outer_size = 1;
  int inner_size = 3;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMax(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 12.ReduceMax: input2x3_axis_01
TEST_F(HiSparkReduceFp32Test, ReduceMax_2D_axis01) {
  std::vector<float> input = {0.6926133632659912, 0.6855383515357971, 0.814468264579773,
                              0.3839009404182434, 0.9139148592948914, 0.352068156003952};
  std::vector<float> benchmark = {0.9139148592948914};
  const int out_shape = 1 * 1;
  int outer_size = 1;
  int inner_size = 1;
  int axis_size = 6;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMax(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
  ASSERT_FLOAT_EQ(output[0], benchmark[0]);
}

// 13.ReduceMax: input2x3x4_axis_0:
TEST_F(HiSparkReduceFp32Test, ReduceMax_3D_axis0) {
  std::vector<float> input = {0.23427551984786987, 0.6985170245170593,  0.737025260925293,   0.8083919286727905,
                              0.9273921847343445,  0.7455494999885559,  0.18466147780418396, 0.22359438240528107,
                              0.7710991501808167,  0.08653508871793747, 0.9427370429039001,  0.7753362059593201,
                              0.8817949891090393,  0.14173199236392975, 0.643034040927887,   0.39590930938720703,
                              0.40094316005706787, 0.5622307658195496,  0.8364381194114685,  0.5983175039291382,
                              0.9398547410964966,  0.9090749025344849,  0.3140518367290497,  0.813156008720398};
  std::vector<float> benchmark = {0.8817949891090393, 0.6985170245170593, 0.737025260925293,  0.8083919286727905,
                                  0.9273921847343445, 0.7455494999885559, 0.8364381194114685, 0.5983175039291382,
                                  0.9398547410964966, 0.9090749025344849, 0.9427370429039001, 0.813156008720398};
  const int out_shape = 3 * 4;
  int outer_size = 1;
  int inner_size = 3 * 4;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMax(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 14.ReduceMax: input2x3x4x5_axis_01:
TEST_F(HiSparkReduceFp32Test, ReduceMax_4D_axis01) {
  std::vector<float> input = {
    0.7878886461257935,  0.24990539252758026, 0.04765986651182175,  0.2871418595314026,   0.4541727304458618,
    0.5150467157363892,  0.2401808649301529,  0.7540396451950073,   0.5141874551773071,   0.4585780203342438,
    0.4408467710018158,  0.20186612010002136, 0.0763402208685875,   0.3327697813510895,   0.5321868062019348,
    0.599952220916748,   0.15723653137683868, 0.9149832725524902,   0.4151810109615326,   0.8777497410774231,
    0.6893582940101624,  0.5468389987945557,  0.4973369538784027,   0.4831531345844269,   0.6211002469062805,
    0.7626729607582092,  0.7251676917076111,  0.9324835538864136,   0.7397999167442322,   0.2600093185901642,
    0.3795322775840759,  0.28788861632347107, 0.015891090035438538, 0.015111259184777737, 0.16180403530597687,
    0.12442973256111145, 0.7713944911956787,  0.7070800065994263,   0.49873244762420654,  0.3505302369594574,
    0.3855535387992859,  0.6946579813957214,  0.12731707096099854,  0.38894954323768616,  0.823858380317688,
    0.5866121053695679,  0.5411719083786011,  0.6751748919487,      0.9846529364585876,   0.38012146949768066,
    0.3260861039161682,  0.7160342335700989,  0.2835986018180847,   0.40362781286239624,  0.201796755194664,
    0.20536212623119354, 0.7247474789619446,  0.15260566771030426,  0.3409898579120636,   0.9342374801635742,
    0.6135132312774658,  0.38569512963294983, 0.6348457932472229,   0.3373775780200958,   0.4806186556816101,
    0.6370571255683899,  0.955173909664154,   0.11812246590852737,  0.9896252751350403,   0.7037479281425476,
    0.45783504843711853, 0.41871243715286255, 0.1690589040517807,   0.4375832676887512,   0.25676196813583374,
    0.7712940573692322,  0.10163728892803192, 0.398892343044281,    0.1521204262971878,   0.790787935256958,
    0.5232800841331482,  0.1661868542432785,  0.181989848613739,    0.5112472772598267,   0.6206754446029663,
    0.7657650113105774,  0.10228707641363144, 0.5514642596244812,   0.2554857134819031,   0.9649195075035095,
    0.3217065632343292,  0.2539020776748657,  0.9674134254455566,   0.023460008203983307, 0.8527958989143372,
    0.8456248641014099,  0.9207136034965515,  0.12236025184392929,  0.22595874965190887,  0.41289979219436646,
    0.7514895796775818,  0.3845433294773102,  0.3630123734474182,   0.8571217656135559,   0.18797697126865387,
    0.5521945953369141,  0.6138538122177124,  0.6433031558990479,   0.7179901599884033,   0.4949914813041687,
    0.9400559663772583,  0.7335995435714722,  0.5023320317268372,   0.4632737934589386,   0.5053009986877441,
    0.07106296718120575, 0.5914442539215088,  0.3385009765625,      0.3728548586368561,   0.3272448182106018};
  std::vector<float> benchmark = {0.7878886461257935, 0.6946579813957214, 0.6348457932472229,  0.8571217656135559,
                                  0.823858380317688,  0.7657650113105774, 0.955173909664154,   0.9324835538864136,
                                  0.9896252751350403, 0.9649195075035095, 0.9400559663772583,  0.7335995435714722,
                                  0.9674134254455566, 0.4632737934589386, 0.8527958989143372,  0.8456248641014099,
                                  0.9207136034965515, 0.9149832725524902, 0.49873244762420654, 0.9342374801635742};
  const int out_shape = 4 * 5;
  int outer_size = 1;
  int inner_size = 4 * 5;
  int axis_size = 6;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMax(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 15.ReduceMaxByLastAxis: input2x3:
TEST_F(HiSparkReduceFp32Test, ReduceMaxByLastAxis_2D) {
  std::vector<float> input = {10, 20, 30, 40, 50, 60};
  std::vector<float> benchmark = {30, 60};
  const int out_shape = 2 * 1;
  int outer_size = 2;
  int inner_size = 1;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMaxByLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 16.ReduceMaxByLastAxis: input2x2x3
TEST_F(HiSparkReduceFp32Test, ReduceMaxByLastAxis_3D) {
  std::vector<float> input = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  std::vector<float> benchmark = {30, 60, 90, 120};
  const int out_shape = 4 * 1;
  int outer_size = 4;
  int inner_size = 1;
  int axis_size = 3;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMaxByLastAxis(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 17.IntReduceMax: input2x3_axis_0:
TEST_F(HiSparkReduceFp32Test, IntReduceMax_2D_axis0) {
  std::vector<int> input = {10, 20, 30, 40, 50, 60};
  std::vector<int> benchmark = {40, 50, 60};
  const int out_shape = 1 * 3;
  int outer_size = 1;
  int inner_size = 3;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<int> output(out_shape, 0);
  IntReduceMax(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 18.IntReduceMax: input2x2x3_axis_0:
TEST_F(HiSparkReduceFp32Test, IntReduceMax_3D_axis0) {
  std::vector<int> input = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  std::vector<int> benchmark = {70, 80, 90, 100, 110, 120};
  const int out_shape = 2 * 3;
  int outer_size = 1;
  int inner_size = 6;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<int> output(out_shape, 0);
  IntReduceMax(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 19.ReduceMin: input2x3_axis_0
TEST_F(HiSparkReduceFp32Test, ReduceMin_2D_axis0) {
  std::vector<float> input = {0.6588972806930542, 0.14804607629776,   0.8633394837379456,
                              0.7194339632987976, 0.6152768731117249, 0.776118814945221};
  std::vector<float> benchmark = {0.6588972806930542, 0.14804607629776, 0.776118814945221};
  const int out_shape = 1 * 3;
  int outer_size = 1;
  int inner_size = 3;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMin(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 20.ReduceMin: input2x3x4_axis_0
TEST_F(HiSparkReduceFp32Test, ReduceMin_3D_axis0) {
  std::vector<float> input = {0.1889730840921402,   0.14386287331581116, 0.9061028957366943,  0.43251052498817444,
                              0.25062382221221924,  0.4568225145339966,  0.7888805866241455,  0.6468743681907654,
                              0.011652166955173016, 0.09494973719120026, 0.3325609862804413,  0.5977980494499207,
                              0.01901390589773655,  0.42309990525245667, 0.806520938873291,   0.44383296370506287,
                              0.9853438138961792,   0.17968103289604187, 0.7576253414154053,  0.7428289651870728,
                              0.19079118967056274,  0.9957221150398254,  0.20220355689525604, 0.67388516664505};
  std::vector<float> benchmark = {0.01901390589773655,  0.14386287331581116, 0.806520938873291,   0.43251052498817444,
                                  0.25062382221221924,  0.17968103289604187, 0.7576253414154053,  0.6468743681907654,
                                  0.011652166955173016, 0.09494973719120026, 0.20220355689525604, 0.5977980494499207};
  const int out_shape = 1 * 3 * 4;
  int outer_size = 1;
  int inner_size = 3 * 4;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<float> output(out_shape, 0.0f);
  ReduceMin(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 21.IntReduceMin: input2x3_axis_0:
TEST_F(HiSparkReduceFp32Test, IntReduceMin_2D_axis0) {
  std::vector<int> input = {10, 20, 30, 40, 50, 60};
  std::vector<int> benchmark = {10, 20, 30};
  const int out_shape = 1 * 3;
  int outer_size = 1;
  int inner_size = 3;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<int> output(out_shape, 0);
  IntReduceMin(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 22.IntReduceMin: input2x2x3_axis_0:
TEST_F(HiSparkReduceFp32Test, IntReduceMin_3D_axis0) {
  std::vector<int> input = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  std::vector<int> benchmark = {10, 20, 30, 40, 50, 60};
  const int out_shape = 2 * 3;
  int outer_size = 1;
  int inner_size = 6;
  int axis_size = 2;
  int task_id = 0;
  int thread_num = 1;
  std::vector<int> output(out_shape, 0);
  IntReduceMin(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 23.ReduceMean: input3x5_axis_011
TEST_F(HiSparkReduceFp32Test, ReduceMean_2D_axis011) {
  std::vector<float> input = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  std::vector<float> benchmark = {8};
  const int in_shape = 3 * 5;
  const int out_shape = 1;
  std::vector<float> tmp_output1(in_shape, 0);
  std::vector<float> tmp_output2(in_shape, 0);
  std::vector<float> output(out_shape, 0);
  int task_id = 0;
  int thread_num = 1;
  ReduceMean(1, 5, 3, input.data(), tmp_output1.data(), task_id, thread_num);
  ReduceMean(1, 1, 5, tmp_output1.data(), tmp_output2.data(), task_id, thread_num);
  ReduceMean(1, 1, 1, tmp_output2.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), out_shape);
  ASSERT_GT(sim, 0.99999);
}

// 24.ReduceAll: input1x1x1
TEST_F(HiSparkReduceFp32Test, ReduceAll_3D) {
  int outer_size = 1;
  int inner_size = 1;
  int axis_size = 1;
  const bool src_data = true;
  bool dst_data = false;
  int tid = 0;
  int thread_num = 1;
  int ret = ReduceAll(outer_size, inner_size, axis_size, &src_data, &dst_data, tid, thread_num);
  ASSERT_EQ(ret, 0);
}

// 25.ReduceDeviation:input1x2
TEST_F(HiSparkReduceFp32Test, ReduceDeviation_2D) {
  std::vector<float> input = {2, 4};
  std::vector<float> benchmark = {2};
  float mean = 3.0f;
  float deviation = 0.0f;
  ReduceDeviation(input.data(), input.size(), mean, &deviation);
  float sim = get_cosine_similarity(&deviation, benchmark.data(), benchmark.size());
  ASSERT_GT(sim, 0.99999);
}

// 26.IntReduceProd:input1x2
TEST_F(HiSparkReduceFp32Test, IntReduceProd_2D) {
  int outer_size = 1;
  int inner_size = 1;
  int axis_size = 2;
  int out_shape = 1 * 2;
  std::vector<int32_t> input = {3, 4};
  std::vector<int32_t> output(out_shape, 0);
  std::vector<int32_t> benchmark = {12};
  int task_id = 0;
  int thread_num = 1;
  IntReduceProd(outer_size, inner_size, axis_size, input.data(), output.data(), task_id, thread_num);
  float sim = get_cosine_similarity(output.data(), benchmark.data(), benchmark.size());
  ASSERT_GT(sim, 0.99999);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
