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
// Two tuples of two axes into a 2 x 3 output; the four positions nobody names have to carry the default.
constexpr int kDim0 = 2;
constexpr int kDim1 = 3;
constexpr int kTupleCount = 2;
constexpr int kTupleWidth = 2;
constexpr int32_t kIndices[] = {0, 1, 1, 2};
constexpr float kValues[] = {7.0f, -9.0f};
constexpr float kValueImag[] = {-1.5f, 2.5f};
constexpr float kDefaultFloat = 0.5f;
constexpr float kDefaultInt = 1.0f;
constexpr float kDefaultImag = 0.25f;
constexpr float kFp32ErrBound = 1e-5f;
constexpr float kFp16ErrBound = 1e-2f;
constexpr int kOutputCount = kDim0 * kDim1;
// A complex64 element carries a real and an imaginary part.
constexpr int kComplexComponents = 2;
// The device receives the default as a float, which holds integers up to 2^24 exactly.
constexpr int32_t kInexactIntDefault = (1 << 24) + 1;

void StoreValue(lite::Tensor *tensor, int index, TypeId dtype, float value) {
  switch (dtype) {
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(tensor->MutableData())[index] = value;
      return;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(tensor->MutableData())[index] = static_cast<int32_t>(value);
      return;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(tensor->MutableData())[index] = static_cast<int16_t>(value);
      return;
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
      return;
    default:
      ADD_FAILURE() << "SparseToDense test does not carry dtype " << static_cast<int>(dtype) << ".";
      return;
  }
}

float LoadValue(const lite::Tensor *tensor, int index, TypeId dtype) {
  switch (dtype) {
    case kNumberTypeFloat32:
      return reinterpret_cast<const float *>(tensor->data())[index];
    case kNumberTypeInt32:
      return static_cast<float>(reinterpret_cast<const int32_t *>(tensor->data())[index]);
    case kNumberTypeInt16:
      return static_cast<float>(reinterpret_cast<const int16_t *>(tensor->data())[index]);
    case kNumberTypeFloat16:
      return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
    default:
      ADD_FAILURE() << "SparseToDense test does not carry dtype " << static_cast<int>(dtype) << ".";
      return 0.0f;
  }
}

float DefaultFor(TypeId dtype) {
  return dtype == kNumberTypeInt32 || dtype == kNumberTypeInt16 ? kDefaultInt : kDefaultFloat;
}

// Builds one dense output: the default everywhere, then the two named positions carry the values.
std::vector<float> Reference(TypeId dtype) {
  std::vector<float> output(static_cast<size_t>(kOutputCount), DefaultFor(dtype));
  output[static_cast<size_t>(kIndices[0] * kDim1 + kIndices[1])] = kValues[0];
  output[static_cast<size_t>(kIndices[2] * kDim1 + kIndices[3])] = kValues[1];
  return output;
}
}  // namespace

class TestDSP_SparseToDense : public DSPCommonTest {
 public:
  // One pass: the named positions carry the values and every other position carries the default.
  void RunCase(TypeId dtype, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SparseToDense;

    auto *indices = new lite::Tensor(kNumberTypeInt32, {kTupleCount, kTupleWidth}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    std::memcpy(indices->MutableData(), kIndices, sizeof(kIndices));
    inputs.push_back(indices);

    auto *shape = new lite::Tensor(kNumberTypeInt32, {2}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape->MutableData())[0] = kDim0;
    reinterpret_cast<int32_t *>(shape->MutableData())[1] = kDim1;
    inputs.push_back(shape);

    auto *values = new lite::Tensor(dtype, {kTupleCount}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, values->MallocData(allocator_));
    for (int i = 0; i < kTupleCount; ++i) {
      StoreValue(values, i, dtype, kValues[i]);
    }
    inputs.push_back(values);

    auto *default_value = new lite::Tensor(dtype, {1}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, default_value->MallocData(allocator_));
    StoreValue(default_value, 0, dtype, DefaultFor(dtype));
    inputs.push_back(default_value);

    auto *output = new lite::Tensor(dtype, {kDim0, kDim1}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SparseToDense};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    auto expected = Reference(dtype);
    for (int i = 0; i < kOutputCount; ++i) {
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected[static_cast<size_t>(i)]), tolerance)
        << "sparse_to_dense differs at element " << i;
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }

  // One pass with complex values and a complex default, so both parts of every element are compared.
  void RunComplexCase() {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SparseToDense;

    auto *indices = new lite::Tensor(kNumberTypeInt32, {kTupleCount, kTupleWidth}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    std::memcpy(indices->MutableData(), kIndices, sizeof(kIndices));
    inputs.push_back(indices);

    auto *shape = new lite::Tensor(kNumberTypeInt32, {2}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape->MutableData())[0] = kDim0;
    reinterpret_cast<int32_t *>(shape->MutableData())[1] = kDim1;
    inputs.push_back(shape);

    auto *values = new lite::Tensor(kNumberTypeComplex64, {kTupleCount}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, values->MallocData(allocator_));
    auto *value_data = reinterpret_cast<float *>(values->MutableData());
    for (int i = 0; i < kTupleCount; ++i) {
      value_data[i * kComplexComponents] = kValues[i];
      value_data[i * kComplexComponents + 1] = kValueImag[i];
    }
    inputs.push_back(values);

    auto *default_value = new lite::Tensor(kNumberTypeComplex64, {1}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, default_value->MallocData(allocator_));
    auto *default_data = reinterpret_cast<float *>(default_value->MutableData());
    default_data[0] = kDefaultFloat;
    default_data[1] = kDefaultImag;
    inputs.push_back(default_value);

    auto *output = new lite::Tensor(kNumberTypeComplex64, {kDim0, kDim1}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeComplex64, NHWC,
                             schema::PrimitiveType_SparseToDense};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *got = reinterpret_cast<const float *>(output->data());
    for (int i = 0; i < kOutputCount; ++i) {
      float expected_real = kDefaultFloat;
      float expected_imag = kDefaultImag;
      for (int tuple = 0; tuple < kTupleCount; ++tuple) {
        const int position = kIndices[tuple * kTupleWidth] * kDim1 + kIndices[tuple * kTupleWidth + 1];
        if (i == position) {
          expected_real = kValues[tuple];
          expected_imag = kValueImag[tuple];
        }
      }
      ASSERT_LE(std::fabs(got[i * kComplexComponents] - expected_real), kFp32ErrBound)
        << "sparse_to_dense complex real part differs at element " << i;
      ASSERT_LE(std::fabs(got[i * kComplexComponents + 1] - expected_imag), kFp32ErrBound)
        << "sparse_to_dense complex imaginary part differs at element " << i;
    }

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete output;
    UninitDSPRuntime();
  }

  // The shape and dtype are fine, so the kernel is created; the operand contents are only read at run time.
  void ExpectRunRejected(TypeId dtype, const std::vector<int32_t> &index_values, bool large_default) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SparseToDense;

    auto *indices = new lite::Tensor(kNumberTypeInt32, {kTupleCount, kTupleWidth}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    std::memcpy(indices->MutableData(), index_values.data(), sizeof(int32_t) * index_values.size());
    inputs.push_back(indices);

    auto *shape = new lite::Tensor(kNumberTypeInt32, {2}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape->MutableData())[0] = kDim0;
    reinterpret_cast<int32_t *>(shape->MutableData())[1] = kDim1;
    inputs.push_back(shape);

    auto *values = new lite::Tensor(dtype, {kTupleCount}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, values->MallocData(allocator_));
    for (int i = 0; i < kTupleCount; ++i) {
      StoreValue(values, i, dtype, kValues[i]);
    }
    inputs.push_back(values);

    auto *default_value = new lite::Tensor(dtype, {1}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, default_value->MallocData(allocator_));
    if (large_default) {
      ASSERT_EQ(dtype, kNumberTypeInt32);
      reinterpret_cast<int32_t *>(default_value->MutableData())[0] = kInexactIntDefault;
    } else {
      StoreValue(default_value, 0, dtype, DefaultFor(dtype));
    }
    inputs.push_back(default_value);

    outputs.push_back(new lite::Tensor(dtype, {kDim0, kDim1}, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SparseToDense};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete outputs[0];
    UninitDSPRuntime();
  }

  // A description the kernel turns down, with every operand filled so the shape checks are the ones that refuse.
  void ExpectRejected(const std::vector<int> &values_shape, const std::vector<int32_t> &index_values) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_SparseToDense;

    auto *indices = new lite::Tensor(kNumberTypeInt32, {kTupleCount, kTupleWidth}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    std::memcpy(indices->MutableData(), index_values.data(), sizeof(int32_t) * index_values.size());
    inputs.push_back(indices);

    auto *shape = new lite::Tensor(kNumberTypeInt32, {2}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, shape->MallocData(allocator_));
    reinterpret_cast<int32_t *>(shape->MutableData())[0] = kDim0;
    reinterpret_cast<int32_t *>(shape->MutableData())[1] = kDim1;
    inputs.push_back(shape);

    auto *values = new lite::Tensor(kNumberTypeFloat32, values_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, values->MallocData(allocator_));
    inputs.push_back(values);

    auto *default_value = new lite::Tensor(kNumberTypeFloat32, {1}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, default_value->MallocData(allocator_));
    inputs.push_back(default_value);

    outputs.push_back(new lite::Tensor(kNumberTypeFloat32, {kDim0, kDim1}, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_SparseToDense};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    delete outputs[0];
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_SparseToDense, Fp32) { RunCase(kNumberTypeFloat32, kFp32ErrBound); }
TEST_F(TestDSP_SparseToDense, Fp16) { RunCase(kNumberTypeFloat16, kFp16ErrBound); }
TEST_F(TestDSP_SparseToDense, Int32) { RunCase(kNumberTypeInt32, 0.0f); }
TEST_F(TestDSP_SparseToDense, Int16) { RunCase(kNumberTypeInt16, 0.0f); }
TEST_F(TestDSP_SparseToDense, Complex64) { RunComplexCase(); }
// The device reads one value per tuple or one value in total, so a stray count names nothing.
TEST_F(TestDSP_SparseToDense, ValuesCountIsRejected) {
  ExpectRejected({kTupleCount + 1}, {kIndices[0], kIndices[1], kIndices[2], kIndices[3]});
}
// A position past the extent would make the device write outside the output; the indices only exist at run time.
TEST_F(TestDSP_SparseToDense, IndexBeyondExtentIsRejected) {
  ExpectRunRejected(kNumberTypeFloat32, {kDim0, kIndices[1], kIndices[2], kIndices[3]}, false);
}
// The default travels to the device as a float, which cannot hold an int32 above 2^24 without losing a unit.
TEST_F(TestDSP_SparseToDense, InexactIntDefaultIsRejected) {
  ExpectRunRejected(kNumberTypeInt32, {kIndices[0], kIndices[1], kIndices[2], kIndices[3]}, true);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
