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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <vector>
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16RelativeErrBound = 1e-2f;
constexpr float kMinFp16AbsoluteErrBound = 1e-2f;
constexpr float kDySlope = 0.5f;
constexpr float kDyOffset = -3.0f;
constexpr float kOutputSentinel = 1000.0f;

struct GradShapes {
  std::vector<int> dy;
  std::vector<int> x1;
  std::vector<int> x2;
  std::vector<int> dx1;
  std::vector<int> dx2;
};

GradShapes Grad(const std::vector<int> &dy, const std::vector<int> &x1, const std::vector<int> &x2) {
  return {dy, x1, x2, x1, x2};
}

size_t ElementCount(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

std::vector<size_t> ComputeStrides(const std::vector<int> &shape) {
  std::vector<size_t> strides(shape.size(), 1);
  for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
    strides[i] = strides[i + 1] * static_cast<size_t>(shape[i + 1]);
  }
  return strides;
}

OpParameter *CreateParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) return nullptr;
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = static_cast<int>(schema::PrimitiveType_SubGrad);
  return param;
}

float InputValue(size_t index) { return kDySlope * static_cast<float>(index) + kDyOffset; }

void AccumulateExpected(const std::vector<float> &dy_values, const std::vector<int> &dy_shape,
                        const std::vector<int> &out_shape, float scale, std::vector<float> *expected) {
  const auto dy_strides = ComputeStrides(dy_shape);
  const auto out_strides = ComputeStrides(out_shape);
  const size_t rank_offset = dy_shape.size() - out_shape.size();
  expected->assign(ElementCount(out_shape), 0.0f);
  for (size_t i = 0; i < dy_values.size(); ++i) {
    size_t remaining = i;
    size_t out_index = 0;
    for (size_t axis = 0; axis < dy_shape.size(); ++axis) {
      const size_t coord = remaining / dy_strides[axis];
      remaining %= dy_strides[axis];
      if (axis < rank_offset) {
        continue;
      }
      const size_t out_axis = axis - rank_offset;
      const size_t out_coord = out_shape[out_axis] == 1 ? 0 : coord;
      out_index += out_coord * out_strides[out_axis];
    }
    (*expected)[out_index] += scale * dy_values[i];
  }
}

std::vector<float> FillDy(lite::Tensor *dy) {
  const size_t count = ElementCount(dy->shape());
  std::vector<float> values(count);
  const bool is_fp16 = dy->data_type() == kNumberTypeFloat16;
  auto *data = dy->MutableData();
  for (size_t i = 0; i < count; ++i) {
    values[i] = InputValue(i);
    if (is_fp16) {
      auto *fp16 = reinterpret_cast<uint16_t *>(data);
      fp16[i] = Fp32ToFp16(values[i]);
      values[i] = Fp16ToFp32(fp16[i]);
    } else {
      reinterpret_cast<float *>(data)[i] = values[i];
    }
  }
  return values;
}

void FillOutput(lite::Tensor *output) {
  const size_t count = ElementCount(output->shape());
  if (output->data_type() == kNumberTypeFloat16) {
    std::fill_n(reinterpret_cast<uint16_t *>(output->MutableData()), count, Fp32ToFp16(kOutputSentinel));
  } else {
    std::fill_n(reinterpret_cast<float *>(output->MutableData()), count, kOutputSentinel);
  }
}

void CheckOutput(lite::Tensor *output, const std::vector<float> &expected) {
  const bool is_fp16 = output->data_type() == kNumberTypeFloat16;
  const auto *fp16_data = reinterpret_cast<const uint16_t *>(output->MutableData());
  const auto *fp32_data = reinterpret_cast<const float *>(output->MutableData());
  for (size_t i = 0; i < expected.size(); ++i) {
    const float actual = is_fp16 ? Fp16ToFp32(fp16_data[i]) : fp32_data[i];
    const float tolerance =
      is_fp16 ? std::max(kMinFp16AbsoluteErrBound, kFp16RelativeErrBound * std::fabs(expected[i])) : kFp32ErrBound;
    EXPECT_NEAR(actual, expected[i], tolerance) << "index " << i;
  }
}

void ReleaseKernel(mindspore::kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors,
                   lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}
}  // namespace

class TestDSP_SubGrad : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, const GradShapes &shapes, bool expect_success = true) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    const TypeId kernel_dtype = expect_success ? dtype : kNumberTypeFloat32;
    auto *dy = new lite::Tensor(kernel_dtype, shapes.dy, NHWC, lite::Category::CONST_TENSOR);
    auto *x1 = new lite::Tensor(kernel_dtype, shapes.x1, NHWC, lite::Category::CONST_TENSOR);
    auto *x2 = new lite::Tensor(kernel_dtype, shapes.x2, NHWC, lite::Category::CONST_TENSOR);
    auto *dx1 = new lite::Tensor(kernel_dtype, shapes.dx1, NHWC, lite::Category::CONST_TENSOR);
    auto *dx2 = new lite::Tensor(kernel_dtype, shapes.dx2, NHWC, lite::Category::CONST_TENSOR);
    std::vector<float> expected_dx1;
    std::vector<float> expected_dx2;
    if (expect_success) {
      ASSERT_EQ(dy->MallocData(allocator_), lite::RET_OK);
      ASSERT_EQ(x1->MallocData(allocator_), lite::RET_OK);
      ASSERT_EQ(x2->MallocData(allocator_), lite::RET_OK);
      ASSERT_EQ(dx1->MallocData(allocator_), lite::RET_OK);
      ASSERT_EQ(dx2->MallocData(allocator_), lite::RET_OK);
      const auto dy_values = FillDy(dy);
      AccumulateExpected(dy_values, shapes.dy, shapes.dx1, 1.0f, &expected_dx1);
      AccumulateExpected(dy_values, shapes.dy, shapes.dx2, -1.0f, &expected_dx2);
      FillOutput(dx1);
      FillOutput(dx2);
    }
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kernel_dtype, NHWC, schema::PrimitiveType_SubGrad};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({dy, x1, x2}, {dx1, dx2}, param, ctx, key);
    if (expect_success) {
      ASSERT_NE(kernel, nullptr);
      ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
      ASSERT_EQ(kernel->Run(), lite::RET_OK);
      CheckOutput(dx1, expected_dx1);
      CheckOutput(dx2, expected_dx2);
    } else {
      EXPECT_EQ(kernel, nullptr);
    }
    ReleaseKernel(kernel, {dy, x1, x2, dx1, dx2}, ctx);
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_SubGrad, Fp32_SameShape) { RunCase(kNumberTypeFloat32, Grad({2, 4}, {2, 4}, {2, 4})); }
TEST_F(TestDSP_SubGrad, Fp32_ScalarBroadcast) { RunCase(kNumberTypeFloat32, Grad({100}, {1}, {100})); }
TEST_F(TestDSP_SubGrad, Fp32_DifferentBroadcastAxes) { RunCase(kNumberTypeFloat32, Grad({2, 3}, {1, 3}, {2, 1})); }
TEST_F(TestDSP_SubGrad, Fp16_MultidimBroadcast) {
  RunCase(kNumberTypeFloat16, Grad({4, 8, 32}, {1, 8, 32}, {4, 1, 32}));
}
TEST_F(TestDSP_SubGrad, Fp32_Rank8) {
  RunCase(kNumberTypeFloat32, Grad({2, 1, 2, 1, 2, 1, 2, 2}, {1, 1, 2, 1, 2, 1, 1, 2}, {2, 1, 1, 1, 1, 1, 2, 2}));
}
TEST_F(TestDSP_SubGrad, IncompatibleBroadcastRejected) {
  RunCase(kNumberTypeFloat32, Grad({2, 3}, {2, 2}, {2, 3}), false);
}
TEST_F(TestDSP_SubGrad, DyLargerThanInputBroadcastRejected) {
  RunCase(kNumberTypeFloat32, {{2, 3}, {1, 3}, {1, 3}, {1, 3}, {1, 3}}, false);
}
TEST_F(TestDSP_SubGrad, OutputShapeMismatchRejected) {
  RunCase(kNumberTypeFloat32, {{2, 3}, {1, 3}, {2, 1}, {2, 3}, {2, 1}}, false);
}
TEST_F(TestDSP_SubGrad, RankOverflowRejected) {
  RunCase(kNumberTypeFloat32,
          Grad({1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 2}), false);
}
TEST_F(TestDSP_SubGrad, UnsupportedDtypeNotRegistered) {
  InitDSPRuntime();
  const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC, schema::PrimitiveType_SubGrad};
  EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
  UninitDSPRuntime();
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
