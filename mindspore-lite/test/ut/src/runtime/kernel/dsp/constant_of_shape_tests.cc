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
#include <memory>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/constant_of_shape_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kHeight = 2;
constexpr int kWidth = 3;
constexpr int kChannels = 4;
// The armc case fills buffers of a thousand, ten thousand and fifty thousand elements; the middle size
// is repeated here, over the range the four DSP cores share out.
constexpr int kWideLength = 10000;
// Bytes the result buffer starts with, taken from the armc case. An element the DSP never reaches keeps
// them, which is what tells a short fill apart from a complete one.
constexpr uint8_t kSentinelByte = 0xAB;
constexpr float kRealValue = 1.5f;
constexpr float kIntegerValue = -7;
constexpr float kPositiveInteger = 5;
constexpr float kComplexReal = 2.0f;
// A complex constant comes from one real number, so its imaginary part is zero.
constexpr float kNoImaginaryPart = 0.0f;
constexpr int kComplexComponents = 2;
constexpr int kImagOffset = 1;
// A type the parameter may name while the DSP has no kernel for it.
constexpr int kForeignDataType = kNumberTypeInt64;
// One past the last integer a float carries exactly, which the device entry point cannot take.
constexpr int32_t kBeyondFloatInteger = (int32_t{1} << 24) + 1;

int64_t ElementsOf(const std::vector<int> &shape) {
  int64_t elements = 1;
  for (int dim : shape) {
    elements *= dim;
  }
  return elements;
}

OpParameter *MakeConstantOfShapeParameter(TypeId dtype, const std::vector<int> &shape, double value,
                                          int value_data_type) {
  // LiteKernel::~LiteKernel() releases op_parameter_ with free(), so it has to come from malloc.
  auto *param = reinterpret_cast<ConstantOfShapeParameter *>(malloc(sizeof(ConstantOfShapeParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(ConstantOfShapeParameter));
  param->op_parameter_.type_ = static_cast<int>(schema::PrimitiveType_ConstantOfShape);
  param->data_type_ = static_cast<int>(dtype);
  // The framework counts elements here, not bytes: the CPU kernel walks this many values.
  param->element_size_ = static_cast<int>(ElementsOf(shape));
  param->shape_size_ = static_cast<int>(std::min(shape.size(), static_cast<size_t>(MAX_SHAPE_SIZE)));
  (void)std::copy(shape.begin(), shape.begin() + param->shape_size_, param->shape_);
  if (dtype == kNumberTypeInt32) {
    param->value_.int32_value_ = static_cast<int32_t>(value);
  } else {
    param->value_.f32_value_ = static_cast<float>(value);
  }
  param->data_type_ = value_data_type;
  return reinterpret_cast<OpParameter *>(param);
}

void WriteElement(void *buffer, size_t index, TypeId dtype, double value) {
  const auto scalar = static_cast<float>(value);
  switch (dtype) {
    case kNumberTypeInt16: {
      auto *data = reinterpret_cast<int16_t *>(buffer);
      data[index] = static_cast<int16_t>(value);
      return;
    }
    case kNumberTypeInt32: {
      auto *data = reinterpret_cast<int32_t *>(buffer);
      data[index] = static_cast<int32_t>(value);
      return;
    }
    case kNumberTypeFloat16: {
      auto *data = reinterpret_cast<uint16_t *>(buffer);
      data[index] = Fp32ToFp16(scalar);
      return;
    }
    case kNumberTypeComplex64: {
      auto *data = reinterpret_cast<float *>(buffer);
      data[index * kComplexComponents] = scalar;
      data[index * kComplexComponents + kImagOffset] = kNoImaginaryPart;
      return;
    }
    default: {
      auto *data = reinterpret_cast<float *>(buffer);
      data[index] = scalar;
      return;
    }
  }
}

// The tensor that names the shape. The kernel reads the length off the output, but a graph hands the
// shape over as a tensor of integers, and that is what is built here.
lite::Tensor *MakeShapeTensor(const std::vector<int> &shape, TypeId shape_type,
                              const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new lite::Tensor(shape_type, {static_cast<int>(shape.size())}, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  (void)memset(tensor->MutableData(), 0, static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(shape_type));
  if (shape_type == kNumberTypeInt32) {
    auto *data = reinterpret_cast<int32_t *>(tensor->MutableData());
    (void)std::copy(shape.begin(), shape.end(), data);
  }
  return tensor;
}

lite::Tensor *MakeSentinelTensor(TypeId dtype, const std::vector<int> &shape,
                                 const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  (void)memset(tensor->MutableData(), kSentinelByte,
               static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(dtype));
  return tensor;
}

size_t FirstWrongElement(const lite::Tensor *tensor, TypeId dtype, double value) {
  const auto elem_size = lite::DataTypeSize(dtype);
  const auto count = static_cast<size_t>(tensor->ElementsNum());
  auto expected = std::vector<uint8_t>(count * elem_size, kSentinelByte);
  for (size_t i = 0; i < count; ++i) {
    WriteElement(expected.data(), i, dtype, value);
  }
  auto *actual = reinterpret_cast<const uint8_t *>(tensor->data());
  const auto first_difference = std::mismatch(actual, actual + expected.size(), expected.begin());
  return static_cast<size_t>(std::distance(actual, first_difference.first)) / elem_size;
}
}  // namespace

class TestDSP_ConstantOfShape : public DSPCommonTest {
 public:
  void RunConstantOfShape(TypeId dtype, TypeId shape_type, const std::vector<int> &shape, double value) {
    RunConstantOfShape(dtype, shape_type, shape, value, static_cast<int>(dtype));
  }

  // The attribute may name a type of its own: what matters is that it lands in the member the output reads.
  void RunConstantOfShape(TypeId dtype, TypeId shape_type, const std::vector<int> &shape, double value,
                          int value_data_type) {
    ExpectLaunchable(dtype, shape_type, shape, value_data_type, value);
    CheckFilled(dtype, shape, value);
  }

  void ExpectDeclined(TypeId dtype, TypeId shape_type, const std::vector<int> &shape, int value_data_type,
                      double value = 0.0) {
    ExpectLaunchable(dtype, shape_type, shape, value_data_type, value);
    ASSERT_TRUE(launched_ == nullptr) << "the kernel took a case it should have left to the CPU";
    CleanUp();
  }

 private:
  void ExpectLaunchable(TypeId dtype, TypeId shape_type, const std::vector<int> &shape, int value_data_type,
                        double value) {
    InitDSPRuntime();
    shape_tensor_ = MakeShapeTensor(shape, shape_type, allocator_);
    output_ = MakeSentinelTensor(dtype, shape, allocator_);
    ASSERT_NE(shape_tensor_, nullptr);
    ASSERT_NE(output_, nullptr);
    auto *param = MakeConstantOfShapeParameter(dtype, shape, value, value_data_type);
    ASSERT_NE(param, nullptr);
    ctx_ = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx_->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ConstantOfShape};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    // A type with no DSP registration at all never reaches the kernel, which is the same outcome.
    if (creator == nullptr) {
      free(param);
      launched_ = nullptr;
      return;
    }
    launched_ = creator({shape_tensor_}, {output_}, param, ctx_, key);
  }

  void CheckFilled(TypeId dtype, const std::vector<int> &shape, double value) {
    ASSERT_NE(launched_, nullptr);
    ASSERT_EQ(launched_->Prepare(), lite::RET_OK);
    ASSERT_EQ(launched_->Run(), lite::RET_OK);
    const auto bad_element = FirstWrongElement(output_, dtype, value);
    ASSERT_EQ(bad_element, static_cast<size_t>(output_->ElementsNum())) << "output element " << bad_element;
    CleanUp();
  }

  void CleanUp() {
    delete launched_;
    delete ctx_;
    delete shape_tensor_;
    delete output_;
    launched_ = nullptr;
    ctx_ = nullptr;
    shape_tensor_ = nullptr;
    output_ = nullptr;
    UninitDSPRuntime();
  }

  kernel::LiteKernel *launched_{nullptr};
  lite::InnerContext *ctx_{nullptr};
  lite::Tensor *shape_tensor_{nullptr};
  lite::Tensor *output_{nullptr};
};

TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_Fp32) {
  RunConstantOfShape(kNumberTypeFloat32, kNumberTypeInt32, {kHeight, kWidth, kChannels}, kRealValue);
}
TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_Fp16) {
  RunConstantOfShape(kNumberTypeFloat16, kNumberTypeInt32, {kHeight, kWidth, kChannels}, kRealValue);
}
TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_Int16) {
  RunConstantOfShape(kNumberTypeInt16, kNumberTypeInt32, {kHeight, kWidth, kChannels}, kPositiveInteger);
}
TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_Int32) {
  RunConstantOfShape(kNumberTypeInt32, kNumberTypeInt32, {kHeight, kWidth, kChannels}, kIntegerValue);
}
TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_Complex64) {
  // The parameter carries one real number, so the imaginary part of every element is zero.
  RunConstantOfShape(kNumberTypeComplex64, kNumberTypeInt32, {kHeight, kWidth, kChannels}, kComplexReal);
}
TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_Fp32_LongRun) {
  RunConstantOfShape(kNumberTypeFloat32, kNumberTypeInt32, {kWideLength}, kRealValue);
}

TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_ValueOfAnotherTypeIsDeclined) {
  ExpectDeclined(kNumberTypeFloat32, kNumberTypeInt32, {kHeight, kWidth, kChannels}, kForeignDataType);
}
TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_FloatShapeIsDeclined) {
  ExpectDeclined(kNumberTypeFloat32, kNumberTypeFloat32, {kHeight, kWidth, kChannels}, kNumberTypeFloat32);
}
TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_OutputTypeWithoutKernelIsDeclined) {
  ExpectDeclined(kNumberTypeInt64, kNumberTypeInt32, {kHeight, kWidth, kChannels}, kNumberTypeInt64);
}
// The attribute names float32 while the tensor is a half. Both carry the value in the fp32 member, so the
// case is taken rather than leaving a half-precision graph to the CPU.
TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_Fp16WithFloat32Value) {
  RunConstantOfShape(kNumberTypeFloat16, kNumberTypeInt32, {kHeight, kWidth, kChannels}, kRealValue,
                     kNumberTypeFloat32);
}
// The device takes the fill value as a float, so an int32 constant past 2^24 cannot be carried exactly and
// the case stays with the CPU instead of being filled with a rounded value.
TEST_F(TestDSP_ConstantOfShape, ConstantOfShape_Int32BeyondFloatPrecisionIsDeclined) {
  ExpectDeclined(kNumberTypeInt32, kNumberTypeInt32, {kHeight, kWidth, kChannels}, kNumberTypeInt32,
                 static_cast<double>(kBeyondFloatInteger));
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
