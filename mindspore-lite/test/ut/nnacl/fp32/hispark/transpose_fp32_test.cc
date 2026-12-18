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
#include "nnacl_c/fp32/transpose_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkTransposeFp32Test : public ::testing::Test {
 public:
  HiSparkTransposeFp32Test() {}
};

constexpr size_t task_id = 0;
constexpr int thread_num = 1;
// bool compare_arrays(const float* arr1, const float* arr2, size_t cmp_size, float max_abs_error, float
// min_cosine_similarity); bool are_all_nan(const std::vector<float>& vec); bool vectors_are_all_nan(const
// std::vector<float>& a, const std::vector<float>& b);

// input shape: [2, 5]
TEST_F(HiSparkTransposeFp32Test, transpose_dim2) {
  std::vector<float> input = {0.481644571, 0.595811725, 0.734140277, 0.442586362, 0.981167614,
                              0.116652131, 0.288694412, 0.837370038, 0.242776722, 0.918291688};
  std::vector<float> benchmark = {0.481644571, 0.116652131, 0.595811725, 0.288694412, 0.734140277,
                                  0.837370038, 0.442586362, 0.242776722, 0.981167614, 0.918291688};
  const int length = input.size();
  std::vector<float> output(length);
  std::vector<int32_t> output_shape = {5, 2};
  std::vector<int32_t> perm = {1, 0};
  std::vector<int32_t> strides = {5, 1};
  std::vector<int32_t> out_strides = {2, 1};
  int relu_ok = DoTransposeFp32(input.data(), output.data(), output_shape.data(), perm.data(), strides.data(),
                                out_strides.data(), length, output_shape.size());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [2, 3, 4]
TEST_F(HiSparkTransposeFp32Test, transpose_dim3) {
  std::vector<float> input = {0.450910389,  0.643823206, 0.486532688, 0.28017509,  0.20091626,  0.601914704,
                              0.423474908,  0.525275052, 0.794807434, 0.471403301, 0.452717811, 0.457754731,
                              0.0196504183, 0.31602481,  0.235247955, 0.786143124, 0.315596282, 0.739916086,
                              0.152377412,  0.103900954, 0.066214703, 0.82953006,  0.426540494, 0.0469277725};
  std::vector<float> benchmark = {0.450910389,  0.20091626,  0.794807434, 0.643823206, 0.601914704, 0.471403301,
                                  0.486532688,  0.423474908, 0.452717811, 0.28017509,  0.525275052, 0.457754731,
                                  0.0196504183, 0.315596282, 0.066214703, 0.31602481,  0.739916086, 0.82953006,
                                  0.235247955,  0.152377412, 0.426540494, 0.786143124, 0.103900954, 0.0469277725};
  const int length = input.size();
  std::vector<float> output(length);
  std::vector<int32_t> output_shape = {2, 4, 3};
  std::vector<int32_t> perm = {0, 2, 1};
  std::vector<int32_t> strides = {12, 4, 1};
  std::vector<int32_t> out_strides = {12, 3, 1};
  int relu_ok = DoTransposeFp32(input.data(), output.data(), output_shape.data(), perm.data(), strides.data(),
                                out_strides.data(), length, output_shape.size());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [1, 3, 3, 2]
TEST_F(HiSparkTransposeFp32Test, transpose_dim4) {
  std::vector<float> input = {0.510880351, 0.474743456, 0.0875020996, 0.49908182,  0.23132056,  0.95240581,
                              0.687803149, 0.455332369, 0.693536341,  0.934547782, 0.920333803, 0.771463215,
                              0.529166162, 0.829927444, 0.0501185879, 0.880122304, 0.167261064, 0.916513979};
  std::vector<float> benchmark = {0.510880351, 0.687803149, 0.529166162, 0.0875020996, 0.693536341, 0.0501185879,
                                  0.23132056,  0.920333803, 0.167261064, 0.474743456,  0.455332369, 0.829927444,
                                  0.49908182,  0.934547782, 0.880122304, 0.95240581,   0.771463215, 0.916513979};
  const int length = input.size();
  std::vector<float> output(length);
  std::vector<int32_t> output_shape = {1, 2, 3, 3};
  std::vector<int32_t> perm = {0, 3, 2, 1};
  std::vector<int32_t> strides = {18, 6, 2, 1};
  std::vector<int32_t> out_strides = {18, 9, 3, 1};
  int relu_ok = DoTransposeFp32(input.data(), output.data(), output_shape.data(), perm.data(), strides.data(),
                                out_strides.data(), length, output_shape.size());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [1, 2, 3, 4, 2]
TEST_F(HiSparkTransposeFp32Test, transpose_dim5) {
  std::vector<float> input = {
    0.399064094, 0.723201632, 0.515337467, 0.843977749, 0.984522462,  0.78698051,   0.302718252, 0.0590065867,
    0.71266371,  0.90357244,  0.422932565, 0.224629954, 0.511529148,  0.417529672,  0.84033829,  0.242341012,
    0.590888619, 0.367192179, 0.228637949, 0.11186251,  0.0883571357, 0.307728678,  0.316226184, 0.182609022,
    0.533372164, 0.985370398, 0.153567418, 0.509443402, 0.639354587,  0.882883668,  0.083871536, 0.689015925,
    0.797317564, 0.704263151, 0.998417735, 0.210362017, 0.90869832,   0.785312057,  0.919864178, 0.411664993,
    0.491467983, 0.63523978,  0.794189334, 0.524047434, 0.887063622,  0.0133838132, 0.127586678, 0.992102861};
  std::vector<float> benchmark = {
    0.399064094,  0.723201632, 0.533372164, 0.985370398,  0.71266371,  0.90357244,   0.797317564, 0.704263151,
    0.590888619,  0.367192179, 0.491467983, 0.63523978,   0.515337467, 0.843977749,  0.153567418, 0.509443402,
    0.422932565,  0.224629954, 0.998417735, 0.210362017,  0.228637949, 0.11186251,   0.794189334, 0.524047434,
    0.984522462,  0.78698051,  0.639354587, 0.882883668,  0.511529148, 0.417529672,  0.90869832,  0.785312057,
    0.0883571357, 0.307728678, 0.887063622, 0.0133838132, 0.302718252, 0.0590065867, 0.083871536, 0.689015925,
    0.84033829,   0.242341012, 0.919864178, 0.411664993,  0.316226184, 0.182609022,  0.127586678, 0.992102861};
  const int length = input.size();
  std::vector<float> output(length);
  std::vector<int32_t> output_shape = {1, 4, 3, 2, 2};
  std::vector<int32_t> perm = {0, 3, 2, 1, 4};
  std::vector<int32_t> strides = {48, 24, 8, 2, 1};
  std::vector<int32_t> out_strides = {48, 12, 4, 2, 1};
  int relu_ok = DoTransposeFp32(input.data(), output.data(), output_shape.data(), perm.data(), strides.data(),
                                out_strides.data(), length, output_shape.size());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [2, 1, 3, 2, 3, 4]
TEST_F(HiSparkTransposeFp32Test, transpose_dim6) {
  std::vector<float> input = {
    0.946846068,  0.761499166,  0.369670957,  0.822416782,  0.0660385191, 0.367567092,   0.717335343,  0.969739199,
    0.281253904,  0.303660631,  0.277694345,  0.016601827,  0.857994676,  0.276034206,   0.983033478,  0.532762229,
    0.553233504,  0.122395687,  0.567854285,  0.398854285,  0.265325755,  0.108861595,   0.89276135,   0.815565109,
    0.59946245,   0.787101984,  0.282522708,  0.432849973,  0.182855263,  0.118392326,   0.828181386,  0.379873514,
    0.0716543794, 0.384237468,  0.354581237,  0.932208598,  0.123051323,  0.116043635,   0.0370268077, 0.193061098,
    0.486729652,  0.0889756382, 0.637941122,  0.467395514,  0.861271262,  0.798347712,   0.495417655,  0.684259593,
    0.549261093,  0.693821669,  0.150699824,  0.48393032,   0.692791998,  0.878544509,   0.0596973561, 0.695482433,
    0.861648142,  0.51193136,   0.302039832,  0.0586439706, 0.698030293,  0.19777517,    0.65880394,   0.452239782,
    0.729237318,  0.596982718,  0.0945515931, 0.132510543,  0.707490146,  0.0630095154,  0.491128683,  0.794063091,
    0.327511579,  0.333352923,  0.229934961,  0.733494461,  0.913126469,  0.00265277759, 0.791014731,  0.651398778,
    0.154531866,  0.620164931,  0.456818789,  0.263377368,  0.764216661,  0.673314214,   0.811324894,  0.424333811,
    0.153891489,  0.177512199,  0.252275258,  0.291236758,  0.544055045,  0.0350975655,  0.563694477,  0.074416101,
    0.809307992,  0.622421145,  0.219946459,  0.85024488,   0.58182478,   0.882854939,   0.302148551,  0.225211203,
    0.574307859,  0.950833201,  0.403637081,  0.686589301,  0.113453321,  0.264585376,   0.736033261,  0.346540958,
    0.728296459,  0.523905993,  0.992630482,  0.681595385,  0.712964058,  0.928712487,   0.386966616,  0.554900289,
    0.240771547,  0.37592268,   0.0121053681, 0.442084402,  0.445928395,  0.744467676,   0.796296716,  0.657939672,
    0.611527979,  0.334831953,  0.749553263,  0.668240547,  0.671077311,  0.821587861,   0.393791497,  0.932047367,
    0.932196617,  0.647177041,  0.205077142,  0.447101504,  0.853340566,  0.0283673722,  0.874638021,  0.644480944};
  std::vector<float> benchmark = {
    0.946846068,  0.0660385191, 0.281253904, 0.857994676,   0.553233504,  0.265325755,  0.59946245,  0.182855263,
    0.0716543794, 0.123051323,  0.486729652, 0.861271262,   0.549261093,  0.692791998,  0.861648142, 0.698030293,
    0.729237318,  0.707490146,  0.761499166, 0.367567092,   0.303660631,  0.276034206,  0.122395687, 0.108861595,
    0.787101984,  0.118392326,  0.384237468, 0.116043635,   0.0889756382, 0.798347712,  0.693821669, 0.878544509,
    0.51193136,   0.19777517,   0.596982718, 0.0630095154,  0.369670957,  0.717335343,  0.277694345, 0.983033478,
    0.567854285,  0.89276135,   0.282522708, 0.828181386,   0.354581237,  0.0370268077, 0.637941122, 0.495417655,
    0.150699824,  0.0596973561, 0.302039832, 0.65880394,    0.0945515931, 0.491128683,  0.822416782, 0.969739199,
    0.016601827,  0.532762229,  0.398854285, 0.815565109,   0.432849973,  0.379873514,  0.932208598, 0.193061098,
    0.467395514,  0.684259593,  0.48393032,  0.695482433,   0.0586439706, 0.452239782,  0.132510543, 0.794063091,
    0.327511579,  0.913126469,  0.154531866, 0.764216661,   0.153891489,  0.544055045,  0.809307992, 0.58182478,
    0.574307859,  0.113453321,  0.728296459, 0.712964058,   0.240771547,  0.445928395,  0.611527979, 0.671077311,
    0.932196617,  0.853340566,  0.333352923, 0.00265277759, 0.620164931,  0.673314214,  0.177512199, 0.0350975655,
    0.622421145,  0.882854939,  0.950833201, 0.264585376,   0.523905993,  0.928712487,  0.37592268,  0.744467676,
    0.334831953,  0.821587861,  0.647177041, 0.0283673722,  0.229934961,  0.791014731,  0.456818789, 0.811324894,
    0.252275258,  0.563694477,  0.219946459, 0.302148551,   0.403637081,  0.736033261,  0.992630482, 0.386966616,
    0.0121053681, 0.796296716,  0.749553263, 0.393791497,   0.205077142,  0.874638021,  0.733494461, 0.651398778,
    0.263377368,  0.424333811,  0.291236758, 0.074416101,   0.85024488,   0.225211203,  0.686589301, 0.346540958,
    0.681595385,  0.554900289,  0.442084402, 0.657939672,   0.668240547,  0.932047367,  0.447101504, 0.644480944};
  const int length = input.size();
  std::vector<float> output(length);
  std::vector<int32_t> output_shape = {2, 4, 3, 1, 2, 3};
  std::vector<int32_t> perm = {0, 5, 2, 1, 3, 4};
  std::vector<int32_t> strides = {72, 72, 24, 12, 4, 1};
  std::vector<int32_t> out_strides = {72, 18, 6, 6, 3, 1};
  int relu_ok = DoTransposeFp32(input.data(), output.data(), output_shape.data(), perm.data(), strides.data(),
                                out_strides.data(), length, output_shape.size());
  ASSERT_EQ(relu_ok, 0);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}

// input shape: [2, 5]
TEST_F(HiSparkTransposeFp32Test, transpose_dims) {
  std::vector<float> input = {0.481644571, 0.595811725, 0.734140277, 0.442586362, 0.981167614,
                              0.116652131, 0.288694412, 0.837370038, 0.242776722, 0.918291688};
  std::vector<float> benchmark = {0.481644571, 0.116652131, 0.595811725, 0.288694412, 0.734140277,
                                  0.837370038, 0.442586362, 0.242776722, 0.981167614, 0.918291688};
  const int length = input.size();
  std::vector<float> output(length);
  std::vector<int32_t> output_shape = {5, 2};
  std::vector<int32_t> perm = {1, 0};
  std::vector<int32_t> strides = {5, 1};
  std::vector<int32_t> out_strides = {2, 1};
  TransposeDimsFp32(input.data(), output.data(), output_shape.data(), perm.data(), strides.data(), out_strides.data(),
                    output_shape.size(), task_id, thread_num);
  bool equality = compare_arrays(output.data(), benchmark.data(), input.size(), 0.001, 0.99999);
  ASSERT_EQ(equality, true);
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
