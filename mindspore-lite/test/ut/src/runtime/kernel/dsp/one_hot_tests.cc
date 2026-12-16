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

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/cpu/nnacl_c/one_hot_parameter.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// Two rows of three indices, of which one repeats and one is the last class: a block grown at the wrong axis or with
// the two answers swapped would show somewhere.
constexpr std::array<int32_t, 6> kIndices = {0, 2, 3, 1, 2, 0};
constexpr std::array<int, 2> kIndicesShape = {2, 3};
constexpr int32_t kDepth = 4;
// The two answers are wide apart so that a kernel mixing them up cannot pass.
constexpr float kOnValue = 3.0f;
constexpr float kOffValue = -2.0f;
constexpr int32_t kZeroDepth = 0;
constexpr int64_t kAxisFromTheBack = -1;
constexpr int64_t kAxisFront = 0;
constexpr int64_t kAxisBeyond = 4;
// A negative index is out of range for the four-input form, so its block is written with the off value.
constexpr int32_t kNegativeIndex = -1;
constexpr size_t kNegativeIndices = 3;
// The smallest positive half and a larger subnormal: both are non-zero values a fp16 on/off can carry.
constexpr uint16_t kSubnormalOnBits = 0x0001;
constexpr uint16_t kSubnormalOffBits = 0x0200;
// 2^24 + 1 is the first int32 a float cannot hold, so the device's float on/off would round it.
constexpr int32_t kValueBeyondFloat = 16777217;
constexpr int32_t kOffInt32 = -2;
}  // namespace

class TestDSP_OneHot : public DSPCommonTest {
 public:
  // One widening: every element of the result is read against the index that stands at its coordinates outside the
  // block axis.
  void RunOneHotCase(TypeId dtype, int64_t axis) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OneHotParameter *>(malloc(sizeof(OneHotParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OneHotParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_OneHot;
    param->axis_ = static_cast<int>(axis);

    auto *indices =
      new lite::Tensor(kNumberTypeInt32, {kIndicesShape[0], kIndicesShape[1]}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    for (size_t i = 0; i < kIndices.size(); ++i) {
      reinterpret_cast<int32_t *>(indices->MutableData())[i] = kIndices[i];
    }
    inputs.push_back(indices);
    inputs.push_back(MakeScalar(kNumberTypeInt32, static_cast<float>(kDepth)));
    inputs.push_back(MakeScalar(dtype, kOnValue));
    inputs.push_back(MakeScalar(dtype, kOffValue));

    // A negative axis counts back from the end of the output, whose rank is one more than the indices.
    const int64_t position = (axis < 0) ? static_cast<int64_t>(kIndicesShape.size()) + axis + 1 : axis;
    std::vector<int> out_shape(kIndicesShape.begin(), kIndicesShape.end());
    out_shape.insert(out_shape.begin() + position, static_cast<int>(kDepth));
    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_OneHot};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int64_t i = 0; i < output->ElementsNum(); ++i) {
      // Walk the coordinates of the result, take the block coordinate out, and read the index the rest names.
      std::vector<int64_t> coordinates(out_shape.size(), 0);
      int64_t remainder = i;
      for (size_t dim = out_shape.size(); dim-- > 0;) {
        coordinates[dim] = remainder % out_shape[dim];
        remainder /= out_shape[dim];
      }
      const int64_t block = coordinates[static_cast<size_t>(position)];
      int64_t instance = 0;
      for (size_t dim = 0; dim < out_shape.size(); ++dim) {
        if (dim == static_cast<size_t>(position)) {
          continue;
        }
        instance = instance * kIndicesShape[dim - (dim > static_cast<size_t>(position) ? 1 : 0)] + coordinates[dim];
      }
      const int32_t index = kIndices[static_cast<size_t>(instance)];
      const float expected = (index == block) ? kOnValue : kOffValue;
      const float got = LoadValue(output, i, dtype);
      ASSERT_EQ(got, expected) << "one_hot differs at element " << i << " (index " << index << ", block " << block
                               << ")";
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

  // A description the kernel turns down. The tensors are built as the case names them and never filled.
  void ExpectRejected(TypeId dtype, TypeId indices_dtype, TypeId depth_dtype, int64_t axis, int32_t depth,
                      const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OneHotParameter *>(malloc(sizeof(OneHotParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OneHotParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_OneHot;
    param->axis_ = static_cast<int>(axis);

    inputs.push_back(
      new lite::Tensor(indices_dtype, {kIndicesShape[0], kIndicesShape[1]}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(MakeScalar(depth_dtype, static_cast<float>(depth)));
    inputs.push_back(MakeScalar(dtype, kOnValue));
    inputs.push_back(MakeScalar(dtype, kOffValue));
    outputs.push_back(new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_OneHot};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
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

  // A negative index has no block of its own in the four-input form: the whole block is written with the off value,
  // which is what the CPU and OpenCL kernels do.
  void RunNegativeIndexCase() {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OneHotParameter *>(malloc(sizeof(OneHotParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OneHotParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_OneHot;
    param->axis_ = static_cast<int>(kAxisFromTheBack);

    auto *indices =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(kNegativeIndices)}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    const std::array<int32_t, kNegativeIndices> values = {0, kNegativeIndex, 2};
    for (size_t i = 0; i < values.size(); ++i) {
      reinterpret_cast<int32_t *>(indices->MutableData())[i] = values[i];
    }
    inputs.push_back(indices);
    inputs.push_back(MakeScalar(kNumberTypeInt32, static_cast<float>(kDepth)));
    inputs.push_back(MakeScalar(kNumberTypeFloat32, kOnValue));
    inputs.push_back(MakeScalar(kNumberTypeFloat32, kOffValue));

    auto *output = new lite::Tensor(kNumberTypeFloat32, {static_cast<int>(kNegativeIndices), kDepth}, NHWC,
                                    lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    (void)memset(output->MutableData(), 0, kNegativeIndices * static_cast<size_t>(kDepth) * sizeof(float));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_OneHot};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (size_t i = 0; i < kNegativeIndices * static_cast<size_t>(kDepth); ++i) {
      const int32_t block = static_cast<int32_t>(i % static_cast<size_t>(kDepth));
      const int32_t index = values[i / static_cast<size_t>(kDepth)];
      const float expected = (index >= 0 && index < kDepth && index == block) ? kOnValue : kOffValue;
      ASSERT_EQ(reinterpret_cast<const float *>(output->data())[i], expected)
        << "one_hot differs at element " << i << " (index " << index << ", block " << block << ")";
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

  // A fp16 answer may be a subnormal; the host hands the device a float, so the widening has to keep it rather than
  // read the value as zero.
  void RunSubnormalHalfCase() {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    constexpr int32_t kHalfDepth = 2;
    auto *param = reinterpret_cast<OneHotParameter *>(malloc(sizeof(OneHotParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OneHotParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_OneHot;
    param->axis_ = static_cast<int>(kAxisFromTheBack);

    auto *indices = new lite::Tensor(kNumberTypeInt32, {kHalfDepth}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    reinterpret_cast<int32_t *>(indices->MutableData())[0] = 0;
    reinterpret_cast<int32_t *>(indices->MutableData())[1] = 1;
    inputs.push_back(indices);
    inputs.push_back(MakeScalar(kNumberTypeInt32, static_cast<float>(kHalfDepth)));
    inputs.push_back(MakeHalfScalar(kSubnormalOnBits));
    inputs.push_back(MakeHalfScalar(kSubnormalOffBits));

    auto *output = new lite::Tensor(kNumberTypeFloat16, {kHalfDepth, kHalfDepth}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    (void)memset(output->MutableData(), 0, 4 * sizeof(uint16_t));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat16, NHWC, schema::PrimitiveType_OneHot};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto on_value = Fp16ToFp32(kSubnormalOnBits);
    const auto off_value = Fp16ToFp32(kSubnormalOffBits);
    const auto *bits = reinterpret_cast<const uint16_t *>(output->data());
    for (size_t i = 0; i < 4; ++i) {
      const auto block = static_cast<int32_t>(i % static_cast<size_t>(kHalfDepth));
      const auto index = static_cast<int32_t>(i / static_cast<size_t>(kHalfDepth));
      const float expected = (index == block) ? on_value : off_value;
      ASSERT_EQ(Fp16ToFp32(bits[i]), expected) << "one_hot subnormal differs at element " << i;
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

  // An int32 answer the device's float cannot hold would be written back rounded, so it is turned down instead.
  void ExpectBigInt32ValueRejected() {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OneHotParameter *>(malloc(sizeof(OneHotParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OneHotParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_OneHot;
    param->axis_ = static_cast<int>(kAxisFromTheBack);

    inputs.push_back(
      new lite::Tensor(kNumberTypeInt32, {kIndicesShape[0], kIndicesShape[1]}, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(MakeScalar(kNumberTypeInt32, static_cast<float>(kDepth)));
    inputs.push_back(MakeInt32Scalar(kValueBeyondFloat));
    inputs.push_back(MakeInt32Scalar(kOffInt32));
    outputs.push_back(new lite::Tensor(kNumberTypeInt32, {2, 3, kDepth}, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC, schema::PrimitiveType_OneHot};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    EXPECT_EQ(creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key), nullptr);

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
  lite::Tensor *MakeInt32Scalar(int32_t value) {
    auto *tensor = new lite::Tensor(kNumberTypeInt32, {1}, NHWC, lite::Category::CONST_TENSOR);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    reinterpret_cast<int32_t *>(tensor->MutableData())[0] = value;
    return tensor;
  }

  lite::Tensor *MakeHalfScalar(uint16_t bits) {
    auto *tensor = new lite::Tensor(kNumberTypeFloat16, {1}, NHWC, lite::Category::CONST_TENSOR);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    reinterpret_cast<uint16_t *>(tensor->MutableData())[0] = bits;
    return tensor;
  }
  lite::Tensor *MakeScalar(TypeId dtype, float value) {
    auto *tensor = new lite::Tensor(dtype, {1}, NHWC, lite::Category::CONST_TENSOR);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[0] = value;
    } else if (dtype == kNumberTypeFloat16) {
      reinterpret_cast<uint16_t *>(tensor->MutableData())[0] = Fp32ToFp16(value);
    } else if (dtype == kNumberTypeInt32) {
      reinterpret_cast<int32_t *>(tensor->MutableData())[0] = static_cast<int32_t>(value);
    } else {
      reinterpret_cast<int16_t *>(tensor->MutableData())[0] = static_cast<int16_t>(value);
    }
    return tensor;
  }

  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    if (dtype == kNumberTypeFloat32) {
      return reinterpret_cast<const float *>(tensor->data())[index];
    }
    if (dtype == kNumberTypeFloat16) {
      return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
    }
    if (dtype == kNumberTypeInt32) {
      return static_cast<float>(reinterpret_cast<const int32_t *>(tensor->data())[index]);
    }
    return static_cast<float>(reinterpret_cast<const int16_t *>(tensor->data())[index]);
  }
};

TEST_F(TestDSP_OneHot, Fp32) { RunOneHotCase(kNumberTypeFloat32, kAxisFromTheBack); }
TEST_F(TestDSP_OneHot, Fp16) { RunOneHotCase(kNumberTypeFloat16, kAxisFromTheBack); }
// The block grown at the front moves every other axis one place to the right.
TEST_F(TestDSP_OneHot, Fp32AxisFront) { RunOneHotCase(kNumberTypeFloat32, kAxisFront); }
TEST_F(TestDSP_OneHot, Int32) { RunOneHotCase(kNumberTypeInt32, kAxisFromTheBack); }
// A negative index is out of range for the four-input form: its block is all off, as the CPU kernel writes it.
TEST_F(TestDSP_OneHot, NegativeIndexIsOff) { RunNegativeIndexCase(); }
// A fp16 answer may be subnormal; the widening keeps the value instead of reading it as zero.
TEST_F(TestDSP_OneHot, SubnormalHalfValues) { RunSubnormalHalfCase(); }
// An int32 answer the device's float cannot hold exactly is turned down rather than written back rounded.
TEST_F(TestDSP_OneHot, Int32ValueBeyondFloatIsRejected) { ExpectBigInt32ValueRejected(); }
// The depth is one int32, and it has to be the count of classes.
TEST_F(TestDSP_OneHot, DepthIsNotInt32) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeInt16, kAxisFromTheBack, kDepth, {2, 3, kDepth});
}
// An axis past the output is not an axis the block can be grown along.
TEST_F(TestDSP_OneHot, AxisBeyondOutputIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeInt32, kAxisBeyond, kDepth, {2, 3, kDepth});
}
// A depth of zero leaves nothing to hold the answer.
TEST_F(TestDSP_OneHot, DepthIsZeroIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32, kNumberTypeInt32, kAxisFromTheBack, kZeroDepth, {2, 3, kDepth});
}
// The indices are whole numbers; another width is not an index vector the device reads.
TEST_F(TestDSP_OneHot, IndicesAreNotInt32) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, kNumberTypeInt32, kAxisFromTheBack, kDepth, {2, 3, kDepth});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
