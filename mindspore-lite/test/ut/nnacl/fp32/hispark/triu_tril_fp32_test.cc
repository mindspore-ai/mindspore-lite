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
#include <cstdint>
#include <vector>
#include "nnacl_c/fp32/triu_tril_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkTriuTrilFp32Test : public ::testing::Test {
 public:
  HiSparkTriuTrilFp32Test() {}
};

namespace {
// Triu: keep element when h + k <= w, else zero.
// Tril: keep element when h + k >= w, else zero.
template <typename T>
void RefTriu(std::vector<T> *data, int64_t k, int64_t height, int64_t width, int64_t out_elems) {
  for (int64_t m = 0; m < out_elems; ++m) {
    int64_t base = m * height * width;
    for (int64_t h = 0; h < height; ++h) {
      for (int64_t w = 0; w < width; ++w) {
        if (h + k > w) {
          (*data)[base + h * width + w] = 0;
        }
      }
    }
  }
}

template <typename T>
void RefTril(std::vector<T> *data, int64_t k, int64_t height, int64_t width, int64_t out_elems) {
  for (int64_t m = 0; m < out_elems; ++m) {
    int64_t base = m * height * width;
    for (int64_t h = 0; h < height; ++h) {
      for (int64_t w = 0; w < width; ++w) {
        if (h + k < w) {
          (*data)[base + h * width + w] = 0;
        }
      }
    }
  }
}
}  // namespace

TEST_F(HiSparkTriuTrilFp32Test, TriuByte4Basic) {
  int64_t h = 3, w = 3, elems = 2;
  int64_t n = h * w * elems;
  std::vector<int32_t> src(n);
  std::vector<int32_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int32_t>(i + 1);
  }
  TriuByte4(src.data(), dst.data(), 0, h, w, elems);
  std::vector<int32_t> ref = src;
  RefTriu(&ref, 0, h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TriuByte4PosK) {
  int64_t h = 3, w = 4, elems = 1;
  int64_t n = h * w;
  std::vector<int32_t> src(n);
  std::vector<int32_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int32_t>(i);
  }
  TriuByte4(src.data(), dst.data(), 1, h, w, elems);
  std::vector<int32_t> ref = src;
  RefTriu(&ref, 1, h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TriuByte4NegK) {
  int64_t h = 4, w = 3, elems = 1;
  int64_t n = h * w;
  std::vector<int32_t> src(n);
  std::vector<int32_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int32_t>(i + 1);
  }
  TriuByte4(src.data(), dst.data(), -1, h, w, elems);
  std::vector<int32_t> ref = src;
  RefTriu(&ref, -1, h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TrilByte4Basic) {
  int64_t h = 3, w = 3, elems = 2;
  int64_t n = h * w * elems;
  std::vector<int32_t> src(n);
  std::vector<int32_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int32_t>(i + 1);
  }
  TrilByte4(src.data(), dst.data(), 0, h, w, elems);
  std::vector<int32_t> ref = src;
  RefTril(&ref, 0, h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TrilByte4PosK) {
  int64_t h = 3, w = 4, elems = 1;
  int64_t n = h * w;
  std::vector<int32_t> src(n);
  std::vector<int32_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int32_t>(i);
  }
  TrilByte4(src.data(), dst.data(), 1, h, w, elems);
  std::vector<int32_t> ref = src;
  RefTril(&ref, 1, h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TrilByte4NegK) {
  int64_t h = 4, w = 3, elems = 1;
  int64_t n = h * w;
  std::vector<int32_t> src(n);
  std::vector<int32_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int32_t>(i + 1);
  }
  TrilByte4(src.data(), dst.data(), -1, h, w, elems);
  std::vector<int32_t> ref = src;
  RefTril(&ref, -1, h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TriuByte8) {
  int64_t h = 2, w = 3, elems = 1;
  int64_t n = h * w;
  std::vector<int64_t> src(n);
  std::vector<int64_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = i * 10;
  }
  TriuByte8(src.data(), dst.data(), 0, h, w, elems);
  std::vector<int64_t> ref = src;
  RefTriu(&ref, static_cast<int64_t>(0), h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TrilByte8) {
  int64_t h = 2, w = 3, elems = 1;
  int64_t n = h * w;
  std::vector<int64_t> src(n);
  std::vector<int64_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = i * 10;
  }
  TrilByte8(src.data(), dst.data(), 0, h, w, elems);
  std::vector<int64_t> ref = src;
  RefTril(&ref, static_cast<int64_t>(0), h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TriuByte2) {
  int64_t h = 3, w = 3, elems = 1;
  int64_t n = h * w;
  std::vector<int16_t> src(n);
  std::vector<int16_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int16_t>(i + 1);
  }
  TriuByte2(src.data(), dst.data(), 0, h, w, elems);
  std::vector<int16_t> ref = src;
  RefTriu(&ref, static_cast<int64_t>(0), h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TrilByte2) {
  int64_t h = 3, w = 3, elems = 1;
  int64_t n = h * w;
  std::vector<int16_t> src(n);
  std::vector<int16_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int16_t>(i + 1);
  }
  TrilByte2(src.data(), dst.data(), 0, h, w, elems);
  std::vector<int16_t> ref = src;
  RefTril(&ref, static_cast<int64_t>(0), h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TriuByte1) {
  int64_t h = 2, w = 4, elems = 1;
  int64_t n = h * w;
  std::vector<int8_t> src(n);
  std::vector<int8_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int8_t>(i + 1);
  }
  TriuByte1(src.data(), dst.data(), 0, h, w, elems);
  std::vector<int8_t> ref = src;
  RefTriu(&ref, static_cast<int64_t>(0), h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}

TEST_F(HiSparkTriuTrilFp32Test, TrilByte1) {
  int64_t h = 2, w = 4, elems = 1;
  int64_t n = h * w;
  std::vector<int8_t> src(n);
  std::vector<int8_t> dst(n, 0);
  for (int64_t i = 0; i < n; ++i) {
    src[i] = static_cast<int8_t>(i + 1);
  }
  TrilByte1(src.data(), dst.data(), 0, h, w, elems);
  std::vector<int8_t> ref = src;
  RefTril(&ref, static_cast<int64_t>(0), h, w, elems);
  for (int64_t i = 0; i < n; ++i) {
    ASSERT_EQ(dst[i], ref[i]) << "idx " << i;
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
