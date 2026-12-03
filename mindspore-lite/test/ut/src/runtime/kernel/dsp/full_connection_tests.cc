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
#include "src/litert/kernel/cpu/nnacl_c/matmul_parameter.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// The layer every case builds: four rows of sixteen inputs, eight outputs each.
constexpr int kRows = 4;
constexpr int kDepth = 16;
constexpr int kColumns = 8;
// The activation values are spread over this interval, which keeps a sum of
// sixteen products well inside the width a half carries.
constexpr int kValueModulus = 17;
constexpr int kValueCentre = 8;
constexpr float kValueScale = 0.25f;
constexpr int kRowStride = 7;
constexpr int kColumnStride = 3;
constexpr int kBiasModulus = 9;
constexpr int kBiasCentre = 4;
constexpr float kBiasScale = 0.5f;
// What the device applies on the way out, in the code the kernel passes over.
constexpr int kActNone = 0;
constexpr int kActRelu = 1;
constexpr int kActRelu6 = 2;
// The ceiling ReLU6 holds a sum to, which is not the code that names it.
constexpr float kRelu6Ceil = 6.0f;
// The bounds the device library holds itself to for a dense layer: the full
// width, and a tenth for a half, which is what the accumulation costs.
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 1e-1f;
// The bias is a vector of one value per output column.
constexpr size_t kBiasElements = kColumns;

float ValueAt(int64_t index, int modulus, int centre, int stride, float scale) {
  return static_cast<float>((index * stride) % modulus - centre) * scale;
}

float ActivationOf(float sum, int act) {
  if (act == kActRelu) {
    return std::fmax(sum, 0.0f);
  }
  if (act == kActRelu6) {
    return std::fmin(std::fmax(sum, 0.0f), kRelu6Ceil);
  }
  return sum;
}
}  // namespace

class TestDSP_FullConnection : public DSPCommonTest {
 public:
  // One dense layer. The weight is held as the parameter says it is laid out, and
  // the result is read back against the sum of products that stands for.
  void RunLayer(TypeId dtype, const std::vector<int> &in_shape, const std::vector<int> &out_shape, bool has_bias,
                int act, int depth, bool weight_is_columns, float tolerance, bool use_axis = false, int axis = 0) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<MatMulParameter *>(malloc(sizeof(MatMulParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(MatMulParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_FullConnection;
    param->has_bias_ = has_bias ? 1 : 0;
    param->a_transpose_ = 0;
    param->b_transpose_ = weight_is_columns ? 1 : 0;
    param->act_type_ = static_cast<ActType>(ActTypeOf(act));
    param->use_axis_ = use_axis ? 1 : 0;
    param->axis_ = axis;

    const int64_t count = static_cast<int64_t>(kRows) * depth;
    auto *input = new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int64_t i = 0; i < count; ++i) {
      StoreValue(input, i, dtype, ValueAt(i, kValueModulus, kValueCentre, kRowStride, kValueScale));
    }
    inputs.push_back(input);

    const int64_t weight_count = static_cast<int64_t>(kColumns) * depth;
    auto *weight =
      new lite::Tensor(dtype, weight_is_columns ? std::vector<int>{kColumns, depth} : std::vector<int>{depth, kColumns},
                       NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, weight->MallocData(allocator_));
    for (int64_t i = 0; i < weight_count; ++i) {
      StoreValue(weight, i, dtype, ValueAt(i + 1, kValueModulus, kValueCentre, kColumnStride, kValueScale));
    }
    inputs.push_back(weight);

    if (has_bias) {
      auto *bias = new lite::Tensor(dtype, {static_cast<int>(kBiasElements)}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, bias->MallocData(allocator_));
      for (int64_t j = 0; j < kColumns; ++j) {
        StoreValue(bias, j, dtype, ValueAt(j + 2, kBiasModulus, kBiasCentre, 1, kBiasScale));
      }
      inputs.push_back(bias);
    }

    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FullConnection};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int64_t row = 0; row < kRows; ++row) {
      for (int64_t column = 0; column < kColumns; ++column) {
        float sum = 0.0f;
        for (int64_t axis = 0; axis < depth; ++axis) {
          const float left = LoadValue(input, row * depth + axis, dtype);
          const float right =
            LoadValue(weight, weight_is_columns ? (column * depth + axis) : (axis * kColumns + column), dtype);
          sum += left * right;
        }
        if (has_bias) {
          sum += LoadValue(inputs[2], column, dtype);
        }
        const float expected = ActivationOf(sum, act);
        const float got = LoadValue(output, row * kColumns + column, dtype);
        ASSERT_LE(std::fabs(got - expected), tolerance)
          << "full_connection differs at row " << row << ", output " << column;
      }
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

  // A key the registry holds nothing for: the operator is left to the CPU rather
  // than run wrong on the device.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FullConnection};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A description the kernel turns down. The tensors are built as the case names
  // them and are never filled: the kernel has to refuse them before it reads
  // anything out of them.
  void ExpectRejected(TypeId dtype, bool has_bias, int act, const std::vector<int> &in_shape,
                      const std::vector<int> &weight_shape, const std::vector<int> &out_shape, bool bias_operand = true,
                      int bias_elements = static_cast<int>(kBiasElements)) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<MatMulParameter *>(malloc(sizeof(MatMulParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(MatMulParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_FullConnection;
    param->has_bias_ = has_bias ? 1 : 0;
    param->b_transpose_ = 1;
    param->act_type_ = static_cast<ActType>(act);
    inputs.push_back(new lite::Tensor(dtype, in_shape, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(dtype, weight_shape, NHWC, lite::Category::CONST_TENSOR));
    if (has_bias && bias_operand) {
      inputs.push_back(new lite::Tensor(dtype, {bias_elements}, NHWC, lite::Category::CONST_TENSOR));
    }
    outputs.push_back(new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_FullConnection};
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

 private:
  static int ActTypeOf(int act) {
    if (act == kActRelu) {
      return ActType_Relu;
    }
    if (act == kActRelu6) {
      return ActType_Relu6;
    }
    return ActType_No;
  }

  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    if (dtype == kNumberTypeFloat32) {
      return reinterpret_cast<const float *>(tensor->data())[index];
    }
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
  }

  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, float value) {
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(tensor->MutableData())[index] = value;
      return;
    }
    reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
  }
};

TEST_F(TestDSP_FullConnection, Fp32) {
  RunLayer(kNumberTypeFloat32, {kRows, kDepth}, {kRows, kColumns}, false, kActNone, kDepth, true, kFp32ErrBound);
}
TEST_F(TestDSP_FullConnection, Fp32WithBias) {
  RunLayer(kNumberTypeFloat32, {kRows, kDepth}, {kRows, kColumns}, true, kActNone, kDepth, true, kFp32ErrBound);
}
TEST_F(TestDSP_FullConnection, Fp32Relu) {
  RunLayer(kNumberTypeFloat32, {kRows, kDepth}, {kRows, kColumns}, true, kActRelu, kDepth, true, kFp32ErrBound);
}
TEST_F(TestDSP_FullConnection, Fp32Relu6) {
  RunLayer(kNumberTypeFloat32, {kRows, kDepth}, {kRows, kColumns}, false, kActRelu6, kDepth, true, kFp32ErrBound);
}
// The weight given the other way round, which the layer turns as the parameter
// says it is laid out.
TEST_F(TestDSP_FullConnection, Fp32WeightTransposed) {
  RunLayer(kNumberTypeFloat32, {kRows, kDepth}, {kRows, kColumns}, false, kActNone, kDepth, false, kFp32ErrBound);
}
// The rows of the layer spread over more than one axis of the activations, which
// fold into the same matrix the device multiplies.
TEST_F(TestDSP_FullConnection, Fp32RowsFolded) {
  RunLayer(kNumberTypeFloat32, {kRows / 2, 2, kDepth}, {kRows, kColumns}, false, kActNone, kDepth, true, kFp32ErrBound);
}
TEST_F(TestDSP_FullConnection, Fp16WithBias) {
  RunLayer(kNumberTypeFloat16, {kRows, kDepth}, {kRows, kColumns}, true, kActNone, kDepth, true, kFp16ErrBound);
}

// The widths the FT78 image alone carries (int8) are registered under SUPPORT_FT78 and left
// untested here: an FT04 build holds no kernel for them, and the coverage belongs to that board.
// The layer folds its input from the axis the parameter names, which is a path the plain cases never take:
// the axes from that one on make up one input vector, and everything before it is a row.
TEST_F(TestDSP_FullConnection, Fp32WithFoldedAxis) {
  RunLayer(kNumberTypeFloat32, {1, kRows, kDepth}, {1, kRows, kColumns}, true, kActNone, kDepth, true, kFp32ErrBound,
           true, 2);
}
// A bias of a length neither a column vector nor a whole matrix covers would be walked past its end.
TEST_F(TestDSP_FullConnection, BiasWidthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, true, kActNone, {kRows, kDepth}, {kColumns, kDepth}, {kRows, kColumns}, true,
                 static_cast<int>(kBiasElements) + 1);
}
TEST_F(TestDSP_FullConnection, Fp64IsRejected) { ExpectNoKernel(kNumberTypeFloat64); }
// A weight that is not a matrix has no two counts to multiply by.
TEST_F(TestDSP_FullConnection, WeightIsNotAMatrix) {
  ExpectRejected(kNumberTypeFloat32, false, kActNone, {kRows, kDepth}, {kColumns, kDepth, 2}, {kRows, kColumns});
}
// A layer built with a bias, met by the operands of one built without.
TEST_F(TestDSP_FullConnection, MissingBiasIsRejected) {
  // The parameter says the layer has a bias, the operands carry none.
  ExpectRejected(kNumberTypeFloat32, true, kActNone, {kRows, kDepth}, {kColumns, kDepth}, {kRows, kColumns}, false);
}
// The activations offer a different number of values per row than the weight
// takes.
TEST_F(TestDSP_FullConnection, DepthDisagreesIsRejected) {
  ExpectRejected(kNumberTypeFloat32, false, kActNone, {kRows, kDepth / 2}, {kColumns, kDepth}, {kRows, kColumns});
}
// An output that is not the rectangle the two operands give.
TEST_F(TestDSP_FullConnection, OutputLengthIsRejected) {
  ExpectRejected(kNumberTypeFloat32, false, kActNone, {kRows, kDepth}, {kColumns, kDepth}, {kRows, kColumns / 2});
}
// A function the device does not apply to a dense layer.
TEST_F(TestDSP_FullConnection, UnsupportedActivationIsRejected) {
  ExpectRejected(kNumberTypeFloat32, false, ActType_Sigmoid, {kRows, kDepth}, {kColumns, kDepth}, {kRows, kColumns});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
