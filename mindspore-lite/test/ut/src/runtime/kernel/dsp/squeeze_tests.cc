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

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "nnacl_c/squeeze_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kRows = 2;
constexpr int kCols = 3;
constexpr int kUnit = 1;
constexpr int kAxisA = 1;
constexpr int kAxisB = 3;
constexpr int kNegativeAxis = -2;
constexpr int kInvalidAxis = 3;
constexpr uint8_t kByteMask = 0xff;

void FillBytes(lite::Tensor *tensor) {
  const size_t bytes = static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(tensor->data_type());
  auto *data = reinterpret_cast<uint8_t *>(tensor->MutableData());
  for (size_t i = 0; i < bytes; ++i) {
    data[i] = static_cast<uint8_t>(i & kByteMask);
  }
}
}  // namespace

class TestDSP_Squeeze : public DSPCommonTest {
 public:
  // One pass: squeeze only changes the shape, so the bytes of the input have to arrive untouched.
  void RunCase(TypeId dtype, const std::vector<int> &in_shape, const std::vector<int> &out_shape,
               const std::vector<int> &axes, bool with_axis_operand = false) {
    InitDSPRuntime();
    auto *param = static_cast<SqueezeParameter *>(malloc(sizeof(SqueezeParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SqueezeParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Squeeze;
    param->axis_size_ = axes.size();
    for (size_t i = 0; i < axes.size(); ++i) {
      param->axis_[i] = axes[i];
    }

    std::vector<lite::Tensor *> inputs;
    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    FillBytes(input);
    inputs.push_back(input);
    if (with_axis_operand) {
      auto *axis_tensor =
        new lite::Tensor(kNumberTypeInt32, {static_cast<int>(axes.size())}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, axis_tensor->MallocData(allocator_));
      for (size_t i = 0; i < axes.size(); ++i) {
        reinterpret_cast<int32_t *>(axis_tensor->MutableData())[i] = axes[i];
      }
      inputs.push_back(axis_tensor);
    }
    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    (void)memset(output->MutableData(), 0, static_cast<size_t>(output->ElementsNum()) * lite::DataTypeSize(dtype));
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Squeeze};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const size_t bytes = static_cast<size_t>(input->ElementsNum()) * lite::DataTypeSize(dtype);
    EXPECT_EQ(std::memcmp(input->data(), output->data(), bytes), 0) << "squeeze copy mismatch";

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }

  // A description the kernel turns down: the axes and the squeezed shape are settled in CheckSpecs.
  void ExpectRejected(TypeId in_dtype, TypeId out_dtype, const std::vector<int> &in_shape,
                      const std::vector<int> &out_shape, const std::vector<int> &axes) {
    InitDSPRuntime();
    auto *param = static_cast<SqueezeParameter *>(malloc(sizeof(SqueezeParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SqueezeParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Squeeze;
    param->axis_size_ = axes.size();
    for (size_t i = 0; i < axes.size(); ++i) {
      param->axis_[i] = axes[i];
    }

    auto *input = new lite::Tensor(in_dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    auto *output = new lite::Tensor(out_dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_Squeeze};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    delete input;
    delete output;
    UninitDSPRuntime();
  }

  // The optional axis operand has to carry int32 axes; another width or a missing tensor leaves the shape copy
  // to the CPU.
  void ExpectAxisOperandRejected(TypeId axis_dtype, bool null_operand) {
    InitDSPRuntime();
    const std::vector<int> axes = {kAxisA, kAxisB};
    auto *param = static_cast<SqueezeParameter *>(malloc(sizeof(SqueezeParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(SqueezeParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_Squeeze;
    param->axis_size_ = axes.size();
    for (size_t i = 0; i < axes.size(); ++i) {
      param->axis_[i] = axes[i];
    }

    auto *input =
      new lite::Tensor(kNumberTypeFloat32, {kRows, kUnit, kCols, kUnit}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    lite::Tensor *axis_tensor = nullptr;
    if (!null_operand) {
      axis_tensor = new lite::Tensor(axis_dtype, {static_cast<int>(axes.size())}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, axis_tensor->MallocData(allocator_));
    }
    auto *output = new lite::Tensor(kNumberTypeFloat32, {kRows, kCols}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    std::vector<lite::Tensor *> inputs = {input, axis_tensor};
    std::vector<lite::Tensor *> outputs = {output};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Squeeze};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Squeeze, Fp32) {
  RunCase(kNumberTypeFloat32, {kRows, kUnit, kCols, kUnit}, {kRows, kCols}, {kAxisA, kAxisB});
}
TEST_F(TestDSP_Squeeze, Fp16) {
  RunCase(kNumberTypeFloat16, {kRows, kUnit, kCols, kUnit}, {kRows, kCols}, {kAxisA, kAxisB});
}
TEST_F(TestDSP_Squeeze, Int16) {
  RunCase(kNumberTypeInt16, {kRows, kUnit, kCols, kUnit}, {kRows, kCols}, {kAxisA, kAxisB});
}
TEST_F(TestDSP_Squeeze, Int32) {
  RunCase(kNumberTypeInt32, {kRows, kUnit, kCols, kUnit}, {kRows, kCols}, {kAxisA, kAxisB});
}
TEST_F(TestDSP_Squeeze, Complex64) {
  RunCase(kNumberTypeComplex64, {kRows, kUnit, kCols, kUnit}, {kRows, kCols}, {kAxisA, kAxisB});
}
// No axis attribute squeezes every unit extent.
TEST_F(TestDSP_Squeeze, AllUnitAxes) { RunCase(kNumberTypeFloat32, {kUnit, kRows, kUnit, kCols}, {kRows, kCols}, {}); }
// A negative axis counts from the tail of the input shape.
TEST_F(TestDSP_Squeeze, NegativeAxis) {
  RunCase(kNumberTypeFloat32, {kRows, kUnit, kCols}, {kRows, kCols}, {kNegativeAxis});
}
// A graph may carry the axes as a second int32 input instead of the attribute.
TEST_F(TestDSP_Squeeze, AxisOperand) {
  RunCase(kNumberTypeFloat32, {kRows, kUnit, kCols, kUnit}, {kRows, kCols}, {kAxisA, kAxisB}, true);
}
// The squeeze axes name a set: their order does not change which axes are removed.
TEST_F(TestDSP_Squeeze, AxesOrderIsIgnored) {
  RunCase(kNumberTypeFloat32, {kRows, kUnit, kCols, kUnit}, {kRows, kCols}, {kAxisB, kAxisA});
}
// A squeezed axis has to be a unit extent.
TEST_F(TestDSP_Squeeze, UnitAxisIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kRows, kCols, kUnit}, {kRows, kUnit}, {kAxisA});
}
// The remaining axes keep their extents and order.
TEST_F(TestDSP_Squeeze, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kRows, kUnit, kCols, kUnit}, {kUnit, kRows, kCols},
                 {kAxisA, kAxisB});
}
// An axis outside the input rank names nothing.
TEST_F(TestDSP_Squeeze, AxisRangeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat32, {kRows, kUnit, kCols}, {kRows, kCols}, {kInvalidAxis});
}
// The copy keeps the input width.
TEST_F(TestDSP_Squeeze, OutputDtypeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, kNumberTypeFloat16, {kRows, kUnit, kCols, kUnit}, {kRows, kCols},
                 {kAxisA, kAxisB});
}
// The optional axis operand has to carry int32 axis values.
TEST_F(TestDSP_Squeeze, AxisOperandDtypeIsRejected) { ExpectAxisOperandRejected(kNumberTypeInt16, false); }
// A missing axis operand tensor is refused as well.
TEST_F(TestDSP_Squeeze, AxisOperandNullIsRejected) { ExpectAxisOperandRejected(kNumberTypeInt32, true); }
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
