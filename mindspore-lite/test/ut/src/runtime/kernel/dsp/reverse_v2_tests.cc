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

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// Two planes of three rows of four units: turning one axis at a time, and two of them at once, both have to be
// distinguishable from copying.
constexpr int kDim0 = 2;
constexpr int kDim1 = 3;
constexpr int kDim2 = 4;
constexpr int kLength = kDim0 * kDim1 * kDim2;
// The values change along every axis, so an element taken from the wrong position shows up as a value mismatch.
constexpr int kValueCycle = 17;
constexpr int kValueMiddle = 8;
constexpr float kValueStep = 0.25f;
constexpr int kValueStride = 5;
constexpr float kFp32ErrBound = 1e-6f;
constexpr float kFp16ErrBound = 1e-3f;

float ActivationValue(int64_t index) {
  return static_cast<float>((index * kValueStride) % kValueCycle - kValueMiddle) * kValueStep;
}
}  // namespace

class TestDSP_ReverseV2 : public DSPCommonTest {
 public:
  // One reversal: every element is read against the position mirrored inside each of the given axes.
  void RunCase(TypeId dtype, const std::vector<int> &shape, const std::vector<int32_t> &axes, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_ReverseV2;

    const int64_t length = Elements(shape);
    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int64_t i = 0; i < length; ++i) {
      StoreValue(input, i, dtype, ActivationValue(i));
    }
    inputs.push_back(input);

    auto *axis =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(axes.size())}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, axis->MallocData(allocator_));
    for (size_t i = 0; i < axes.size(); ++i) {
      reinterpret_cast<int32_t *>(axis->MutableData())[i] = axes[i];
    }
    inputs.push_back(axis);

    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ReverseV2};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int64_t index = 0; index < length; ++index) {
      const int64_t source = Mirrored(index, shape, axes);
      const float expected = LoadValue(input, source, dtype);
      const float got = LoadValue(output, index, dtype);
      ASSERT_LE(std::fabs(got - expected), tolerance) << "reverse_v2 differs at element " << index;
    }

    delete kernel;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  // A description the kernel turns down. The tensors are built as the case names them and never filled: the kernel has
  // to refuse them before it reads them.
  void ExpectRejected(TypeId dtype, const std::vector<int> &shape, const std::vector<int32_t> &axes, TypeId axis_dtype,
                      const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_ReverseV2;

    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    inputs.push_back(input);
    auto *axis = new lite::Tensor(axis_dtype, {static_cast<int>(axes.size())}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, axis->MallocData(allocator_));
    if (axis_dtype == kNumberTypeInt32) {
      for (size_t i = 0; i < axes.size(); ++i) {
        reinterpret_cast<int32_t *>(axis->MutableData())[i] = axes[i];
      }
    }
    inputs.push_back(axis);
    outputs.push_back(new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ReverseV2};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

 private:
  static int64_t Elements(const std::vector<int> &shape) {
    int64_t elements = 1;
    for (int dim : shape) {
      elements *= dim;
    }
    return elements;
  }

  // The flat index an element is read from, with every named axis mirrored.
  static int64_t Mirrored(int64_t index, const std::vector<int> &shape, const std::vector<int32_t> &axes) {
    const auto rank = static_cast<int>(shape.size());
    std::vector<int64_t> coord(static_cast<size_t>(rank), 0);
    int64_t rest = index;
    for (int dim = rank - 1; dim >= 0; --dim) {
      coord[static_cast<size_t>(dim)] = rest % shape[static_cast<size_t>(dim)];
      rest /= shape[static_cast<size_t>(dim)];
    }
    for (int32_t axis : axes) {
      const int32_t resolved = axis < 0 ? axis + rank : axis;
      coord[static_cast<size_t>(resolved)] =
        shape[static_cast<size_t>(resolved)] - 1 - coord[static_cast<size_t>(resolved)];
    }
    int64_t source = 0;
    for (int dim = 0; dim < rank; ++dim) {
      source = source * shape[static_cast<size_t>(dim)] + coord[static_cast<size_t>(dim)];
    }
    return source;
  }

  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    switch (dtype) {
      case kNumberTypeFloat32:
        return reinterpret_cast<const float *>(tensor->data())[index];
      case kNumberTypeFloat16:
        return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
      case kNumberTypeInt32:
        return static_cast<float>(reinterpret_cast<const int32_t *>(tensor->data())[index]);
      default:
        return static_cast<float>(reinterpret_cast<const int16_t *>(tensor->data())[index]);
    }
  }

  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, float value) {
    switch (dtype) {
      case kNumberTypeFloat32:
        reinterpret_cast<float *>(tensor->MutableData())[index] = value;
        return;
      case kNumberTypeFloat16:
        reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
        return;
      case kNumberTypeInt32:
        reinterpret_cast<int32_t *>(tensor->MutableData())[index] = static_cast<int32_t>(value);
        return;
      default:
        reinterpret_cast<int16_t *>(tensor->MutableData())[index] = static_cast<int16_t>(value);
        return;
    }
  }
};

TEST_F(TestDSP_ReverseV2, Fp32) { RunCase(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, {1}, kFp32ErrBound); }
TEST_F(TestDSP_ReverseV2, Fp16) { RunCase(kNumberTypeFloat16, {kDim0, kDim1, kDim2}, {1}, kFp16ErrBound); }
TEST_F(TestDSP_ReverseV2, Int32) { RunCase(kNumberTypeInt32, {kDim0, kDim1, kDim2}, {1}, 0.0f); }
// Two axes at once: the element is mirrored in both, which a kernel that only turns the first axis cannot give.
TEST_F(TestDSP_ReverseV2, Fp32TwoAxes) { RunCase(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, {0, 2}, kFp32ErrBound); }
// An axis counted from the back names the same axis as its positive form.
TEST_F(TestDSP_ReverseV2, Fp32NegativeAxis) { RunCase(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, {-1}, kFp32ErrBound); }
// The axes are read as 32 bit values on the host.
TEST_F(TestDSP_ReverseV2, AxisIsNotInt32IsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, {1}, kNumberTypeFloat16, {kDim0, kDim1, kDim2});
}
// An axis outside the rank names nothing to turn.
TEST_F(TestDSP_ReverseV2, AxisBeyondRankIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, {3}, kNumberTypeInt32, {kDim0, kDim1, kDim2});
}
// Reversal keeps the shape.
TEST_F(TestDSP_ReverseV2, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, {1}, kNumberTypeInt32, {kDim1, kDim0, kDim2});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
