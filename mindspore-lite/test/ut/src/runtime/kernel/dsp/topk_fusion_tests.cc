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
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <utility>
#include <vector>
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "nnacl_c/fp32/topk_fp32.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#ifdef SUPPORT_FT04
namespace mindspore::lite::dsp::test {
namespace {
constexpr int kValueMultiplier = 37;
constexpr int kValueModulus = 1009;
constexpr int kValueCenter = 504;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 1e-2f;
constexpr uint8_t kOutputSentinel = 0xAB;
struct TopKCase {
  TypeId dtype;
  std::vector<int> shape;
  int axis;
  int k;
  bool largest = true;
  TypeId k_dtype = kNumberTypeInt32;
  bool sorted = true;
  std::vector<int> output_shape;
  bool expect_success = true;
};
struct ReferenceOutput {
  std::vector<float> values;
  std::vector<int32_t> indices;
};
int ResolveAxis(int axis, int rank) { return axis >= 0 ? axis : rank + axis; }

size_t ElementCount(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

std::vector<int> ExpectedShape(std::vector<int> shape, int axis, int k) {
  shape[ResolveAxis(axis, static_cast<int>(shape.size()))] = k;
  return shape;
}

TopkParameter *CreateParam(int axis, int k, bool sorted, bool largest) {
  auto *param = static_cast<TopkParameter *>(malloc(sizeof(TopkParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(TopkParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_TopKFusion;
  param->axis_ = axis;
  param->k_ = k;
  param->largest_ = largest;
  param->sorted_ = sorted;
  return param;
}

void FillInput(lite::Tensor *tensor, TypeId dtype, const std::vector<float> &values) {
  auto *data = tensor->MutableData();
  for (size_t i = 0; i < values.size(); ++i) {
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(data)[i] = values[i];
    } else if (dtype == kNumberTypeFloat16) {
      reinterpret_cast<uint16_t *>(data)[i] = Fp32ToFp16(values[i]);
    } else if (dtype == kNumberTypeInt16) {
      reinterpret_cast<int16_t *>(data)[i] = static_cast<int16_t>(values[i]);
    } else {
      reinterpret_cast<int32_t *>(data)[i] = static_cast<int32_t>(values[i]);
    }
  }
}

void FillK(lite::Tensor *tensor, TypeId dtype, int k) {
  if (dtype == kNumberTypeInt32) {
    *reinterpret_cast<int32_t *>(tensor->MutableData()) = k;
  } else {
    *reinterpret_cast<int64_t *>(tensor->MutableData()) = static_cast<int64_t>(k);
  }
}

ReferenceOutput BuildReference(const std::vector<float> &input, const TopKCase &test_case) {
  const int resolved_axis = ResolveAxis(test_case.axis, static_cast<int>(test_case.shape.size()));
  const int axis_dim = test_case.shape[resolved_axis];
  const int outer =
    std::accumulate(test_case.shape.begin(), test_case.shape.begin() + resolved_axis, 1, std::multiplies<int>());
  const int inner =
    std::accumulate(test_case.shape.begin() + resolved_axis + 1, test_case.shape.end(), 1, std::multiplies<int>());
  const auto output_shape = ExpectedShape(test_case.shape, test_case.axis, test_case.k);
  ReferenceOutput reference;
  reference.values.assign(ElementCount(output_shape), 0.0f);
  reference.indices.assign(ElementCount(output_shape), 0);
  for (int o = 0; o < outer; ++o) {
    for (int in = 0; in < inner; ++in) {
      std::vector<std::pair<float, int>> candidates(axis_dim);
      for (int a = 0; a < axis_dim; ++a) {
        candidates[a] = {input[static_cast<size_t>((o * axis_dim + a) * inner + in)], a};
      }
      std::sort(candidates.begin(), candidates.end(), [&test_case](const auto &lhs, const auto &rhs) {
        return lhs.first == rhs.first ? lhs.second < rhs.second
                                      : (test_case.largest ? lhs.first > rhs.first : lhs.first < rhs.first);
      });
      for (int m = 0; m < test_case.k; ++m) {
        const size_t out_pos = static_cast<size_t>((o * test_case.k + m) * inner + in);
        reference.values[out_pos] = candidates[m].first;
        reference.indices[out_pos] = candidates[m].second;
      }
    }
  }
  return reference;
}

void VerifyValues(lite::Tensor *tensor, TypeId dtype, const std::vector<float> &expected) {
  auto *data = tensor->MutableData();
  for (size_t i = 0; i < expected.size(); ++i) {
    if (dtype == kNumberTypeFloat32) {
      EXPECT_NEAR(expected[i], reinterpret_cast<float *>(data)[i], kFp32ErrBound) << "value[" << i << "]";
    } else if (dtype == kNumberTypeFloat16) {
      EXPECT_NEAR(expected[i], Fp16ToFp32(reinterpret_cast<uint16_t *>(data)[i]), kFp16ErrBound)
        << "value[" << i << "]";
    } else if (dtype == kNumberTypeInt16) {
      EXPECT_EQ(static_cast<int16_t>(expected[i]), reinterpret_cast<int16_t *>(data)[i]) << "value[" << i << "]";
    } else {
      EXPECT_EQ(static_cast<int32_t>(expected[i]), reinterpret_cast<int32_t *>(data)[i]) << "value[" << i << "]";
    }
  }
}

void VerifyIndices(lite::Tensor *tensor, const std::vector<int32_t> &expected) {
  const auto *actual = reinterpret_cast<const int32_t *>(tensor->MutableData());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(expected[i], actual[i]) << "index[" << i << "]";
  }
}

void ReleaseKernel(kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors, lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}

}  // namespace

class TestDSP_TopKFusion : public DSPCommonTest {
 public:
  void RunCase(const TopKCase &test_case) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    const auto output_shape = test_case.output_shape.empty()
                                ? ExpectedShape(test_case.shape, test_case.axis, test_case.k)
                                : test_case.output_shape;
    auto *input = new lite::Tensor(test_case.dtype, test_case.shape, NHWC, lite::Category::CONST_TENSOR);
    auto *k_tensor = new lite::Tensor(test_case.k_dtype, {}, NHWC, lite::Category::CONST_TENSOR);
    auto *values = new lite::Tensor(test_case.dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    auto *indices = new lite::Tensor(kNumberTypeInt32, output_shape, NHWC, lite::Category::CONST_TENSOR);
    std::vector<lite::Tensor *> tensors = {input, k_tensor, values, indices};
    for (auto *tensor : tensors) {
      ASSERT_EQ(lite::RET_OK, tensor->MallocData(allocator_));
    }
    FillK(k_tensor, test_case.k_dtype, test_case.k);
    ReferenceOutput reference;
    if (test_case.expect_success) {
      std::vector<float> input_values(ElementCount(test_case.shape));
      for (size_t i = 0; i < input_values.size(); ++i) {
        input_values[i] = static_cast<float>(static_cast<int>(i * kValueMultiplier % kValueModulus) - kValueCenter);
      }
      reference = BuildReference(input_values, test_case);
      FillInput(input, test_case.dtype, input_values);
      std::memset(values->MutableData(), kOutputSentinel,
                  reference.values.size() * lite::DataTypeSize(test_case.dtype));
      std::memset(indices->MutableData(), kOutputSentinel, reference.indices.size() * sizeof(int32_t));
    }
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(test_case.axis, test_case.k, test_case.sorted, test_case.largest);
    ASSERT_NE(param, nullptr);
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, test_case.dtype, NHWC, schema::PrimitiveType_TopKFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, k_tensor}, {values, indices}, reinterpret_cast<OpParameter *>(param), ctx, key);
    if (test_case.expect_success) {
      ASSERT_NE(kernel, nullptr);
      ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
      ASSERT_EQ(kernel->Run(), lite::RET_OK);
      VerifyValues(values, test_case.dtype, reference.values);
      VerifyIndices(indices, reference.indices);
    } else {
      EXPECT_EQ(kernel, nullptr);
    }
    ReleaseKernel(kernel, tensors, ctx);
    UninitDSPRuntime();
  }
  void Reject(TypeId dtype, std::vector<int> shape, int axis, int k, bool sorted = true,
              TypeId k_dtype = kNumberTypeInt32, std::vector<int> output_shape = {}) {
    RunCase({dtype, std::move(shape), axis, k, true, k_dtype, sorted, std::move(output_shape), false});
  }
};
TEST_F(TestDSP_TopKFusion, Fp32_Axis1) { RunCase({kNumberTypeFloat32, {2, 3, 4}, 1, 2, true}); }
TEST_F(TestDSP_TopKFusion, Fp16_NegativeAxis) { RunCase({kNumberTypeFloat16, {2, 4, 3}, -1, 2, true}); }
TEST_F(TestDSP_TopKFusion, I16_Axis0) { RunCase({kNumberTypeInt16, {3, 5}, 0, 2, true}); }
TEST_F(TestDSP_TopKFusion, I32_Rank4) { RunCase({kNumberTypeInt32, {2, 3, 4, 2}, 2, 3, true}); }
TEST_F(TestDSP_TopKFusion, Fp32_KEqualsAxisDim) { RunCase({kNumberTypeFloat32, {2, 3, 4}, 2, 4, true}); }
TEST_F(TestDSP_TopKFusion, Fp32_LargestFalse) { RunCase({kNumberTypeFloat32, {2, 3, 4}, 1, 2, false}); }
TEST_F(TestDSP_TopKFusion, SortedFalseRejected) { Reject(kNumberTypeFloat32, {2, 3, 4}, 1, 2, false); }
TEST_F(TestDSP_TopKFusion, KOutOfRangeRejected) { Reject(kNumberTypeFloat32, {2, 3, 4}, 1, 4); }
TEST_F(TestDSP_TopKFusion, KInt64Rejected) { Reject(kNumberTypeFloat32, {2, 3, 4}, 1, 2, true, kNumberTypeInt64); }
TEST_F(TestDSP_TopKFusion, Rank5Rejected) { Reject(kNumberTypeFloat32, {1, 2, 2, 1, 2}, 0, 1); }
TEST_F(TestDSP_TopKFusion, NonPositiveDimRejected) {
  InitDSPRuntime();
  auto *input = new lite::Tensor(kNumberTypeFloat32, {2, 0, 4}, NHWC, lite::Category::CONST_TENSOR);
  auto *k_tensor = new lite::Tensor(kNumberTypeInt32, {}, NHWC, lite::Category::CONST_TENSOR);
  auto *values = new lite::Tensor(kNumberTypeFloat32, {2, 2, 4}, NHWC, lite::Category::CONST_TENSOR);
  auto *indices = new lite::Tensor(kNumberTypeInt32, {2, 2, 4}, NHWC, lite::Category::CONST_TENSOR);
  auto *ctx = new lite::InnerContext;
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *param = CreateParam(1, 2, true, true);
  ASSERT_NE(param, nullptr);
  const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_TopKFusion};
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  ASSERT_NE(creator, nullptr);
  auto *kernel = creator({input, k_tensor}, {values, indices}, reinterpret_cast<OpParameter *>(param), ctx, key);
  EXPECT_EQ(kernel, nullptr);
  ReleaseKernel(kernel, {input, k_tensor, values, indices}, ctx);
  UninitDSPRuntime();
}
TEST_F(TestDSP_TopKFusion, OutputShapeMismatchRejected) {
  Reject(kNumberTypeFloat32, {2, 3, 4}, 1, 2, true, kNumberTypeInt32, {2, 3, 4});
}
TEST_F(TestDSP_TopKFusion, AxisOutOfRangeRejected) {
  Reject(kNumberTypeFloat32, {2, 3, 4}, 3, 2, true, kNumberTypeInt32, {2, 3, 4});
}
TEST_F(TestDSP_TopKFusion, NonPositiveKRejected) {
  Reject(kNumberTypeFloat32, {2, 3, 4}, 1, 0, true, kNumberTypeInt32, {2, 3, 4});
}
}  // namespace mindspore::lite::dsp::test
#endif  // SUPPORT_FT04
