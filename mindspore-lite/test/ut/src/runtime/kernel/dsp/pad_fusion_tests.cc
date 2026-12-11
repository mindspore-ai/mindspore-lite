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
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "nnacl_c/pad_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr uint8_t kOutputSentinel = 0xAB;
constexpr int kModeConstant = 0;
constexpr int kModeReflect = 1;
constexpr int kModeSymmetric = 2;
constexpr int kComplexComponents = 2;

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

std::vector<int> ExpectedShape(const std::vector<int> &input_shape, const std::vector<int> &paddings) {
  auto output_shape = input_shape;
  for (size_t i = 0; i < input_shape.size(); ++i) {
    output_shape[i] += paddings[2 * i] + paddings[2 * i + 1];
  }
  return output_shape;
}

void FillInput(void *buffer, size_t elem_size, size_t count) {
  auto *bytes = reinterpret_cast<uint8_t *>(buffer);
  for (size_t i = 0; i < count; ++i) {
    const uint64_t element_id = static_cast<uint64_t>(i) + 1;
    for (size_t byte = 0; byte < elem_size; ++byte) {
      bytes[i * elem_size + byte] = static_cast<uint8_t>(element_id >> (byte * 8));
    }
  }
}

std::vector<uint8_t> ConstantBytes(TypeId dtype, float value) {
  std::vector<uint8_t> bytes(lite::DataTypeSize(dtype), 0);
  if (dtype == kNumberTypeFloat32) {
    std::memcpy(bytes.data(), &value, sizeof(value));
  } else if (dtype == kNumberTypeFloat16) {
    const uint16_t half = Fp32ToFp16(value);
    std::memcpy(bytes.data(), &half, sizeof(half));
  } else if (dtype == kNumberTypeInt16) {
    const int16_t data = static_cast<int16_t>(value);
    std::memcpy(bytes.data(), &data, sizeof(data));
  } else if (dtype == kNumberTypeInt32) {
    const int32_t data = static_cast<int32_t>(value);
    std::memcpy(bytes.data(), &data, sizeof(data));
  } else if (dtype == kNumberTypeComplex64) {
    const float data[kComplexComponents] = {value, value};
    std::memcpy(bytes.data(), data, sizeof(data));
  }
  return bytes;
}

int MapMirrorCoordinate(int coordinate, int dim, int mode) {
  if (coordinate < 0) {
    return mode == kModeReflect ? -coordinate : -coordinate - 1;
  }
  return mode == kModeReflect ? 2 * dim - 2 - coordinate : 2 * dim - 1 - coordinate;
}

std::vector<uint8_t> BuildExpected(const void *input, const std::vector<int> &input_shape,
                                   const std::vector<int> &output_shape, const std::vector<int> &paddings, int mode,
                                   const std::vector<uint8_t> &constant_bytes, size_t elem_size) {
  const auto input_strides = ComputeStrides(input_shape);
  const auto output_strides = ComputeStrides(output_shape);
  const auto *src = reinterpret_cast<const uint8_t *>(input);
  std::vector<uint8_t> expected(ElementCount(output_shape) * elem_size);
  for (size_t i = 0; i < ElementCount(output_shape); ++i) {
    size_t remaining = i;
    size_t input_index = 0;
    bool use_constant = false;
    for (size_t axis = 0; axis < output_shape.size(); ++axis) {
      const int coordinate = static_cast<int>(remaining / output_strides[axis]);
      remaining %= output_strides[axis];
      const int t = coordinate - paddings[2 * axis];
      const int dim = input_shape[axis];
      if (t < 0 || t >= dim) {
        if (mode == kModeConstant) {
          use_constant = true;
          break;
        }
        input_index += static_cast<size_t>(MapMirrorCoordinate(t, dim, mode)) * input_strides[axis];
      } else {
        input_index += static_cast<size_t>(t) * input_strides[axis];
      }
    }
    const auto *source = use_constant ? constant_bytes.data() : src + input_index * elem_size;
    std::memcpy(expected.data() + i * elem_size, source, elem_size);
  }
  return expected;
}

PadParameter *CreateParam(int mode, float constant_value) {
  auto *param = static_cast<PadParameter *>(malloc(sizeof(PadParameter)));
  if (param == nullptr) return nullptr;
  std::memset(param, 0, sizeof(PadParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_PadFusion;
  param->pad_mode_ = mode;
  param->constant_value_ = constant_value;
  return param;
}

void ReleaseKernel(kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors, lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}

void FillPaddings(lite::Tensor *tensor, const std::vector<int> &paddings, TypeId dtype) {
  std::memset(tensor->MutableData(), 0, tensor->Size());
  if (dtype == kNumberTypeInt64) {
    auto *data = reinterpret_cast<int64_t *>(tensor->MutableData());
    for (size_t i = 0; i < paddings.size(); ++i) {
      data[i] = paddings[i];
    }
  } else {
    auto *data = reinterpret_cast<int32_t *>(tensor->MutableData());
    for (size_t i = 0; i < paddings.size(); ++i) {
      data[i] = paddings[i];
    }
  }
}

struct PadCase {
  TypeId dtype{kNumberTypeFloat32};
  std::vector<int> input_shape;
  std::vector<int> paddings;
  int mode{kModeConstant};
  float constant{0.0f};
  bool defer_paddings{false};
  mindspore::Format format{NHWC};
};

struct PadRejectCase {
  TypeId dtype{kNumberTypeFloat32};
  std::vector<int> input_shape;
  std::vector<int> paddings;
  std::vector<int> output_shape;
  int mode{kModeConstant};
  float constant{0.0f};
  TypeId output_dtype{kTypeUnknown};
  TypeId paddings_dtype{kNumberTypeInt32};
  mindspore::Format format{NHWC};
  bool defer_paddings{false};
};
}  // namespace

class TestDSP_PadFusion : public DSPCommonTest {
 public:
  void RunCase(const PadCase &test_case) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    const auto output_shape = ExpectedShape(test_case.input_shape, test_case.paddings);
    const size_t elem_size = lite::DataTypeSize(test_case.dtype);
    auto *input =
      new lite::Tensor(test_case.dtype, test_case.input_shape, test_case.format, lite::Category::CONST_TENSOR);
    auto *padding_tensor = new lite::Tensor(kNumberTypeInt32, {static_cast<int>(test_case.paddings.size())}, NHWC,
                                            lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(test_case.dtype, output_shape, test_case.format, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    const auto fill_paddings = [&padding_tensor, &test_case]() {
      FillPaddings(padding_tensor, test_case.paddings, kNumberTypeInt32);
    };
    if (!test_case.defer_paddings) {
      ASSERT_EQ(lite::RET_OK, padding_tensor->MallocData(allocator_));
      fill_paddings();
    }
    FillInput(input->MutableData(), elem_size, ElementCount(test_case.input_shape));
    const auto expected = BuildExpected(input->MutableData(), test_case.input_shape, output_shape, test_case.paddings,
                                        test_case.mode, ConstantBytes(test_case.dtype, test_case.constant), elem_size);
    std::memset(output->MutableData(), kOutputSentinel, expected.size());

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(test_case.mode, test_case.constant);
    ASSERT_NE(param, nullptr);
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, test_case.dtype, NHWC, schema::PrimitiveType_PadFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, padding_tensor}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    if (test_case.defer_paddings) {
      ASSERT_EQ(lite::RET_OK, padding_tensor->MallocData(allocator_));
      fill_paddings();
    }
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    EXPECT_EQ(0, std::memcmp(output->MutableData(), expected.data(), expected.size()));
    ReleaseKernel(kernel, {input, padding_tensor, output}, ctx);
    UninitDSPRuntime();
  }

  void ExpectRejected(const PadRejectCase &test_case) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    const TypeId output_dtype = test_case.output_dtype == kTypeUnknown ? test_case.dtype : test_case.output_dtype;
    auto *input =
      new lite::Tensor(test_case.dtype, test_case.input_shape, test_case.format, lite::Category::CONST_TENSOR);
    auto *padding_tensor = new lite::Tensor(test_case.paddings_dtype, {static_cast<int>(test_case.paddings.size())},
                                            NHWC, lite::Category::CONST_TENSOR);
    auto *output =
      new lite::Tensor(output_dtype, test_case.output_shape, test_case.format, lite::Category::CONST_TENSOR);
    if (!test_case.defer_paddings) {
      ASSERT_EQ(lite::RET_OK, padding_tensor->MallocData(allocator_));
      FillPaddings(padding_tensor, test_case.paddings, test_case.paddings_dtype);
    }
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(test_case.mode, test_case.constant);
    ASSERT_NE(param, nullptr);
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, test_case.dtype, NHWC, schema::PrimitiveType_PadFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    if (creator == nullptr) {
      free(param);
      ReleaseKernel(nullptr, {input, padding_tensor, output}, ctx);
      UninitDSPRuntime();
      FAIL() << "PadFusion DSP kernel is not registered.";
      return;
    }
    auto *kernel = creator({input, padding_tensor}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    ReleaseKernel(kernel, {input, padding_tensor, output}, ctx);
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_PadFusion, Fp32_Constant4DNchw) {
  RunCase(
    {kNumberTypeFloat32, {1, 2, 4, 4}, {0, 0, 0, 0, 1, 1, 1, 1}, kModeConstant, 0.5f, false, mindspore::Format::NCHW});
}
TEST_F(TestDSP_PadFusion, Fp32_Reflect4DNchw) {
  RunCase(
    {kNumberTypeFloat32, {1, 2, 4, 4}, {0, 0, 0, 0, 1, 1, 1, 1}, kModeReflect, 0.0f, false, mindspore::Format::NCHW});
}
TEST_F(TestDSP_PadFusion, Fp32_Symmetric4DNchw) {
  RunCase(
    {kNumberTypeFloat32, {1, 2, 4, 4}, {0, 0, 0, 0, 1, 1, 1, 1}, kModeSymmetric, 0.0f, false, mindspore::Format::NCHW});
}
TEST_F(TestDSP_PadFusion, Fp32_Constant4DNhwc) {
  RunCase({kNumberTypeFloat32, {1, 4, 4, 3}, {0, 0, 1, 1, 1, 1, 0, 0}, kModeConstant, 7.0f});
}
TEST_F(TestDSP_PadFusion, Fp32_Constant4DNhwcAsymmetric) {
  RunCase({kNumberTypeFloat32, {1, 3, 4, 2}, {0, 0, 1, 0, 0, 1, 0, 0}, kModeConstant, 7.0f});
}
TEST_F(TestDSP_PadFusion, Fp32_Reflect4DNhwc) {
  RunCase({kNumberTypeFloat32, {1, 4, 4, 3}, {0, 0, 1, 1, 1, 1, 0, 0}, kModeReflect});
}
TEST_F(TestDSP_PadFusion, Fp32_Constant2D) {
  RunCase({kNumberTypeFloat32, {2, 3}, {1, 2, 1, 1}, kModeConstant, -2.5f});
}
TEST_F(TestDSP_PadFusion, Fp32_Constant3DDistinct) {
  RunCase({kNumberTypeFloat32, {2, 3, 4}, {1, 2, 3, 1, 2, 1}, kModeConstant, 7.0f});
}
TEST_F(TestDSP_PadFusion, Fp16_Constant2D) { RunCase({kNumberTypeFloat16, {2, 3}, {1, 2, 1, 1}, kModeConstant, 1.5f}); }
TEST_F(TestDSP_PadFusion, I16_Constant2D) { RunCase({kNumberTypeInt16, {2, 3}, {1, 2, 1, 1}, kModeConstant, 3.0f}); }
TEST_F(TestDSP_PadFusion, I32_Constant2D) { RunCase({kNumberTypeInt32, {2, 3}, {1, 0, 2, 1}, kModeConstant, -4.0f}); }
TEST_F(TestDSP_PadFusion, C64_Constant2D) {
  RunCase({kNumberTypeComplex64, {2, 2}, {1, 1, 1, 1}, kModeConstant, 0.0f});
}
TEST_F(TestDSP_PadFusion, Fp32_Reflect1D) { RunCase({kNumberTypeFloat32, {4}, {2, 2}, kModeReflect}); }
TEST_F(TestDSP_PadFusion, Fp32_Symmetric1D) { RunCase({kNumberTypeFloat32, {4}, {2, 2}, kModeSymmetric}); }
TEST_F(TestDSP_PadFusion, Fp32_Reflect2D) { RunCase({kNumberTypeFloat32, {2, 3}, {1, 1, 1, 1}, kModeReflect}); }
TEST_F(TestDSP_PadFusion, Fp32_Symmetric2D) { RunCase({kNumberTypeFloat32, {2, 3}, {1, 1, 1, 1}, kModeSymmetric}); }
TEST_F(TestDSP_PadFusion, Fp32_RuntimePaddings) {
  RunCase({kNumberTypeFloat32, {2, 3}, {1, 1, 1, 1}, kModeConstant, 0.0f, true});
}
TEST_F(TestDSP_PadFusion, NegativePaddingRejected) {
  ExpectRejected({kNumberTypeFloat32, {2, 3}, {1, -1, 0, 0}, {2, 3}});
}
TEST_F(TestDSP_PadFusion, PaddingCountMismatchRejected) {
  ExpectRejected({kNumberTypeFloat32, {2, 3}, {1, 1, 1}, {3, 4}});
}
TEST_F(TestDSP_PadFusion, Int64PaddingsRejected) {
  ExpectRejected(
    {kNumberTypeFloat32, {2, 3}, {1, 1, 1, 1}, {4, 5}, kModeConstant, 0.0f, kTypeUnknown, kNumberTypeInt64});
}
TEST_F(TestDSP_PadFusion, Default4DRejected) {
  ExpectRejected({kNumberTypeFloat32,
                  {1, 3, 4, 2},
                  {0, 0, 1, 0, 0, 1, 0, 0},
                  {1, 4, 5, 2},
                  kModeConstant,
                  0.0f,
                  kTypeUnknown,
                  kNumberTypeInt32,
                  mindspore::Format::DEFAULT_FORMAT});
}
TEST_F(TestDSP_PadFusion, RuntimeMirrorPaddingsRejected) {
  ExpectRejected(
    {kNumberTypeFloat32, {2, 3}, {1, 1, 1, 1}, {4, 5}, kModeReflect, 0.0f, kTypeUnknown, kNumberTypeInt32, NHWC, true});
}
TEST_F(TestDSP_PadFusion, UnsupportedModeRejected) {
  ExpectRejected({kNumberTypeFloat32, {2, 3}, {1, 1, 1, 1}, {4, 5}, 3});
}
TEST_F(TestDSP_PadFusion, OutputShapeMismatchRejected) {
  ExpectRejected({kNumberTypeFloat32, {2, 3}, {1, 1, 1, 1}, {4, 4}});
}
TEST_F(TestDSP_PadFusion, OutputDtypeMismatchRejected) {
  ExpectRejected({kNumberTypeFloat32, {2, 3}, {1, 1, 1, 1}, {4, 5}, kModeConstant, 0.0f, kNumberTypeFloat16});
}
TEST_F(TestDSP_PadFusion, Rank5Rejected) {
  ExpectRejected({kNumberTypeFloat32, {1, 1, 1, 2, 3}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 2, 3}});
}
TEST_F(TestDSP_PadFusion, ReflectTooLargeRejected) {
  ExpectRejected({kNumberTypeFloat32, {2, 3}, {2, 0, 0, 0}, {4, 3}, kModeReflect});
}
TEST_F(TestDSP_PadFusion, SymmetricTooLargeRejected) {
  ExpectRejected({kNumberTypeFloat32, {2, 3}, {3, 0, 0, 0}, {5, 3}, kModeSymmetric});
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
