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
#include <cstring>
#include <vector>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/strided_slice_fp32.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkStridedSliceFp32Test : public ::testing::Test {
 public:
  HiSparkStridedSliceFp32Test() {}

  void Init3DParam(StridedSliceStruct *slice, const std::vector<int32_t> &begins, const std::vector<int32_t> &ends,
                   const std::vector<int32_t> &strides, const std::vector<int32_t> &shape) {
    memset(slice, 0, sizeof(*slice));
    slice->data_type_ = kNumberTypeFloat32;
    slice->in_shape_size_ = static_cast<int>(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
      slice->begins_[i] = begins[i];
      slice->ends_[i] = ends[i];
      slice->strides_[i] = strides[i];
      slice->in_shape_[i] = shape[i];
    }
  }
};

TEST_F(HiSparkStridedSliceFp32Test, PadTo8DTypical3D) {
  StridedSliceStruct slice;
  Init3DParam(&slice, {0, 1, 0}, {2, 3, 4}, {1, 1, 1}, {2, 3, 4});
  int ret = PadStridedSliceParameterTo8D(&slice);
  ASSERT_EQ(ret, NNACL_OK);
  ASSERT_EQ(slice.in_shape_size_, DIMENSION_8D);

  std::vector<int32_t> expect_begins = {0, 0, 0, 0, 0, 0, 1, 0};
  std::vector<int32_t> expect_ends = {1, 1, 1, 1, 1, 2, 3, 4};
  std::vector<int32_t> expect_strides = {1, 1, 1, 1, 1, 1, 1, 1};
  std::vector<int32_t> expect_shape = {1, 1, 1, 1, 1, 2, 3, 4};
  for (int i = 0; i < DIMENSION_8D; ++i) {
    ASSERT_EQ(slice.begins_[i], expect_begins[i]);
    ASSERT_EQ(slice.ends_[i], expect_ends[i]);
    ASSERT_EQ(slice.strides_[i], expect_strides[i]);
    ASSERT_EQ(slice.in_shape_[i], expect_shape[i]);
  }
}

TEST_F(HiSparkStridedSliceFp32Test, PadTo8DExceedsMaxDims) {
  StridedSliceStruct slice;
  Init3DParam(&slice, {0, 0, 0}, {2, 2, 2}, {1, 1, 1}, {2, 2, 2});
  slice.in_shape_size_ = DIMENSION_8D + 1;
  int ret = PadStridedSliceParameterTo8D(&slice);
  ASSERT_EQ(ret, NNACL_STRIDED_SLICE_UNSUPPORTED_MAX_8D);
}

TEST_F(HiSparkStridedSliceFp32Test, PadEndsClampedToShape) {
  StridedSliceStruct slice;
  Init3DParam(&slice, {0, 0, 0}, {5, 9, 10}, {1, 1, 1}, {2, 3, 4});
  int ret = PadStridedSliceParameterTo8D(&slice);
  ASSERT_EQ(ret, NNACL_OK);

  // ends are clamped to the input shape before padding: [2, 3, 4] at dims 5..7
  std::vector<int32_t> expect_ends = {1, 1, 1, 1, 1, 2, 3, 4};
  for (int i = 0; i < DIMENSION_8D; ++i) {
    ASSERT_EQ(slice.ends_[i], expect_ends[i]);
  }
}

TEST_F(HiSparkStridedSliceFp32Test, DoStridedSlice1DBasic) {
  StridedSliceStruct slice;
  memset(&slice, 0, sizeof(slice));
  slice.data_type_ = kNumberTypeFloat32;
  slice.in_shape_size_ = DIMENSION_8D;
  for (int i = 0; i < DIMENSION_8D; ++i) {
    slice.in_shape_[i] = 1;
    slice.strides_[i] = 1;
    slice.begins_[i] = 0;
    slice.ends_[i] = 1;
  }
  slice.in_shape_[7] = 5;
  slice.begins_[7] = 1;
  slice.ends_[7] = 4;

  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  std::vector<float> output(3, 0.0f);
  int ret = DoStridedSliceIn8D(input.data(), output.data(), &slice);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {2.0f, 3.0f, 4.0f};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkStridedSliceFp32Test, DoStridedSlice1DStride2) {
  StridedSliceStruct slice;
  memset(&slice, 0, sizeof(slice));
  slice.data_type_ = kNumberTypeFloat32;
  slice.in_shape_size_ = DIMENSION_8D;
  for (int i = 0; i < DIMENSION_8D; ++i) {
    slice.in_shape_[i] = 1;
    slice.strides_[i] = 1;
    slice.begins_[i] = 0;
    slice.ends_[i] = 1;
  }
  slice.in_shape_[7] = 5;
  slice.begins_[7] = 0;
  slice.ends_[7] = 5;
  slice.strides_[7] = 2;

  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  std::vector<float> output(3, 0.0f);
  int ret = DoStridedSliceIn8D(input.data(), output.data(), &slice);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {1.0f, 3.0f, 5.0f};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkStridedSliceFp32Test, DoStridedSlice1DNegativeStride) {
  StridedSliceStruct slice;
  memset(&slice, 0, sizeof(slice));
  slice.data_type_ = kNumberTypeFloat32;
  slice.in_shape_size_ = DIMENSION_8D;
  for (int i = 0; i < DIMENSION_8D; ++i) {
    slice.in_shape_[i] = 1;
    slice.strides_[i] = 1;
    slice.begins_[i] = 0;
    slice.ends_[i] = 1;
  }
  slice.in_shape_[7] = 5;
  slice.begins_[7] = 3;
  slice.ends_[7] = 0;
  slice.strides_[7] = -1;

  std::vector<float> input = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  std::vector<float> output(3, 0.0f);
  int ret = DoStridedSliceIn8D(input.data(), output.data(), &slice);
  ASSERT_EQ(ret, NNACL_OK);
  std::vector<float> expect = {4.0f, 3.0f, 2.0f};
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkStridedSliceFp32Test, DoStridedSlice3DAfterPad) {
  StridedSliceStruct slice;
  Init3DParam(&slice, {0, 1, 0}, {1, 2, 4}, {1, 1, 1}, {2, 3, 4});
  int ret = PadStridedSliceParameterTo8D(&slice);
  ASSERT_EQ(ret, NNACL_OK);

  std::vector<float> input(2 * 3 * 4);
  for (int i = 0; i < 2 * 3 * 4; ++i) {
    input[i] = static_cast<float>(i);
  }
  std::vector<float> output(4, 0.0f);
  ret = DoStridedSliceIn8D(input.data(), output.data(), &slice);
  ASSERT_EQ(ret, NNACL_OK);
  // Slice input[0][1][0..3] = elements 4..7
  std::vector<float> expect = {4.0f, 5.0f, 6.0f, 7.0f};
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}

TEST_F(HiSparkStridedSliceFp32Test, DoStridedSliceNullParams) {
  std::vector<float> input = {1.0f, 2.0f, 3.0f};
  std::vector<float> output(3, 0.0f);
  int ret = DoStridedSliceIn8D(nullptr, output.data(), nullptr);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
  ret = DoStridedSliceIn8D(input.data(), nullptr, nullptr);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
  ret = DoStridedSliceIn8D(input.data(), output.data(), nullptr);
  ASSERT_EQ(ret, NNACL_NULL_PTR);
}

TEST_F(HiSparkStridedSliceFp32Test, FastStrideStrideOne) {
  std::vector<uint8_t> input;
  for (int i = 0; i < 12; ++i) {
    input.push_back(static_cast<uint8_t>(i));
  }
  std::vector<uint8_t> output(12, 0);
  FastStride(input.data(), output.data(), 2, 1, 2, 3, 6);
  for (int i = 0; i < 12; ++i) {
    ASSERT_EQ(output[i], input[i]);
  }
}

TEST_F(HiSparkStridedSliceFp32Test, FastStrideStrideTwo) {
  std::vector<uint8_t> input;
  for (int i = 0; i < 16; ++i) {
    input.push_back(static_cast<uint8_t>(i));
  }
  std::vector<uint8_t> output(8, 0);
  // split_len=2, stride=2, outer=2, inner_size=2, in_offset=8
  FastStride(input.data(), output.data(), 2, 2, 2, 2, 8);
  std::vector<uint8_t> expect = {0, 1, 4, 5, 8, 9, 12, 13};
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(output[i], expect[i]);
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
