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
#ifndef MINDSPORE_LITE_TEST_UT_NNACL_HISPARK_COMPARE_H_
#define MINDSPORE_LITE_TEST_UT_NNACL_HISPARK_COMPARE_H_
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace mindspore {
namespace hispark {
template <typename T>
inline float get_cosine_similarity(const T *lhs, const T *rhs, size_t size) {
  if (lhs == nullptr || rhs == nullptr || size == 0) {
    return 0.0f;
  }
  float dot = 0;
  float norm_l = 0;
  float norm_r = 0;
  for (size_t i = 0; i < size; ++i) {
    const float x = static_cast<float>(lhs[i]);
    const float y = static_cast<float>(rhs[i]);
    dot += x * y;
    norm_l += x * x;
    norm_r += y * y;
  }
  if (norm_l == 0 || norm_r == 0) {
    return norm_l == norm_r ? 1.0f : 0.0f;
  }
  return dot / (std::sqrt(norm_l) * std::sqrt(norm_r));
}

template <typename T>
inline bool compare_arrays(const T *lhs, const T *rhs, size_t size, float tolerance, float similarity) {
  if (lhs == nullptr || rhs == nullptr || size == 0) {
    return false;
  }
  float error = 0;
  for (size_t i = 0; i < size; ++i) {
    error += std::fabs(static_cast<float>(lhs[i]) - static_cast<float>(rhs[i]));
  }
  return error <= tolerance && get_cosine_similarity(lhs, rhs, size) >= similarity;
}
inline bool are_all_inf(const std::vector<float> &vec) {
  return std::all_of(vec.begin(), vec.end(), [](float x) { return std::isinf(x); });
}

// if all element of vector is inf
inline bool vectors_are_all_inf(const std::vector<float> &a, const std::vector<float> &b) {
  return a.size() == b.size() && are_all_inf(a) && are_all_inf(b);
}

inline bool are_all_nan(const std::vector<float> &vec) {
  return std::all_of(vec.begin(), vec.end(), [](float x) { return std::isnan(x); });
}

// if all element of vector is nan
inline bool vectors_are_all_nan(const std::vector<float> &a, const std::vector<float> &b) {
  return a.size() == b.size() && are_all_nan(a) && are_all_nan(b);
}

}  // namespace hispark
}  // namespace mindspore
#endif  // MINDSPORE_LITE_TEST_UT_NNACL_HISPARK_COMPARE_H_
