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
#include <functional>
#include <numeric>
#include <vector>
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "nnacl_c/transpose_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
const std::vector<int> kInputShape = {2, 3, 4, 5};
const std::vector<int> kPerm = {0, 2, 3, 1};
const std::vector<int> kOutputShape = {2, 4, 5, 3};
constexpr uint8_t kOutputSentinel = 0xAB;
constexpr size_t kBitsPerByte = 8;

TransposeParameter *CreateParam() {
  auto *param = static_cast<TransposeParameter *>(malloc(sizeof(TransposeParameter)));
  if (param == nullptr) return nullptr;
  std::memset(param, 0, sizeof(TransposeParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_Transpose;
  return param;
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

void FillInput(void *buffer, size_t elem_size, size_t count) {
  auto *bytes = reinterpret_cast<uint8_t *>(buffer);
  for (size_t i = 0; i < count; ++i) {
    const uint64_t element_id = static_cast<uint64_t>(i) + 1;
    for (size_t byte = 0; byte < elem_size; ++byte) {
      bytes[i * elem_size + byte] = static_cast<uint8_t>(element_id >> (byte * kBitsPerByte));
    }
  }
}

std::vector<uint8_t> BuildReference(const void *input, size_t elem_size, const std::vector<int> &input_shape,
                                    const std::vector<int> &perm, const std::vector<int> &output_shape) {
  const auto input_strides = ComputeStrides(input_shape);
  const auto output_strides = ComputeStrides(output_shape);
  const auto *src = reinterpret_cast<const uint8_t *>(input);
  const size_t count = ElementCount(output_shape);
  std::vector<uint8_t> reference(count * elem_size);
  for (size_t i = 0; i < count; ++i) {
    size_t remaining = i;
    size_t input_index = 0;
    for (size_t axis = 0; axis < perm.size(); ++axis) {
      const size_t coord = remaining / output_strides[axis];
      remaining %= output_strides[axis];
      input_index += coord * input_strides[perm[axis]];
    }
    std::memcpy(reference.data() + i * elem_size, src + input_index * elem_size, elem_size);
  }
  return reference;
}

void CheckOutput(const void *actual_buffer, const std::vector<uint8_t> &expected) {
  EXPECT_EQ(0, std::memcmp(actual_buffer, expected.data(), expected.size()));
}
}  // namespace

struct TransposeCase {
  std::vector<int> input_shape;
  std::vector<int> perm_values;
  std::vector<int> output_shape;
  std::vector<int> effective_perm;
};

const TransposeCase kMainCase = {kInputShape, kPerm, kOutputShape, kPerm};

class TestDSP_Transpose : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, const TransposeCase &test_case, bool expect_success = true,
               TypeId perm_dtype = kNumberTypeInt32, TypeId output_dtype = kNumberTypeFloat32) {
    InitDSPRuntime();
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    const size_t elem_size = lite::DataTypeSize(dtype);
    ASSERT_GT(elem_size, 0UL);
    const TypeId kernel_dtype = expect_success ? dtype : kNumberTypeFloat32;
    auto *input = new lite::Tensor(dtype, test_case.input_shape, mindspore::NCHW, lite::Category::CONST_TENSOR);
    auto *perm_tensor = new lite::Tensor(perm_dtype, {static_cast<int>(test_case.perm_values.size())}, mindspore::NHWC,
                                         lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(expect_success ? kernel_dtype : output_dtype, test_case.output_shape,
                                    mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    const int malloc_ret = MallocPerm(perm_tensor, perm_dtype, test_case.perm_values);
    ASSERT_EQ(lite::RET_OK, malloc_ret);

    std::vector<uint8_t> reference;
    if (expect_success) {
      const size_t count = ElementCount(test_case.input_shape);
      FillInput(input->MutableData(), elem_size, count);
      std::memset(output->MutableData(), kOutputSentinel, count * elem_size);
      reference = BuildReference(input->MutableData(), elem_size, test_case.input_shape, test_case.effective_perm,
                                 test_case.output_shape);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kernel_dtype, mindspore::NHWC, schema::PrimitiveType_Transpose};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, perm_tensor}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    if (expect_success) {
      ASSERT_NE(kernel, nullptr);
      ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
      ASSERT_EQ(kernel->Run(), lite::RET_OK);
      CheckOutput(output->MutableData(), reference);
    } else {
      EXPECT_EQ(kernel, nullptr);
    }

    delete kernel;
    delete input;
    delete perm_tensor;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  int MallocPerm(lite::Tensor *perm_tensor, TypeId perm_dtype, const std::vector<int> &perm_values) {
    const size_t perm_count = perm_values.size();
    if (perm_count == 0) return lite::RET_OK;
    if (perm_tensor->MallocData(allocator_) != lite::RET_OK) return lite::RET_ERROR;
    if (perm_dtype == kNumberTypeInt32) {
      std::memcpy(perm_tensor->MutableData(), perm_values.data(), perm_count * sizeof(int32_t));
      return lite::RET_OK;
    }
    auto *dst = reinterpret_cast<int64_t *>(perm_tensor->MutableData());
    for (size_t i = 0; i < perm_count; ++i) {
      dst[i] = static_cast<int64_t>(perm_values[i]);
    }
    return lite::RET_OK;
  }

  void Reject(const std::vector<int> &perm_values, const std::vector<int> &output_shape,
              TypeId perm_dtype = kNumberTypeInt32, TypeId output_dtype = kNumberTypeFloat32) {
    RunCase(kNumberTypeFloat32, {kInputShape, perm_values, output_shape, {}}, false, perm_dtype, output_dtype);
  }
};

TEST_F(TestDSP_Transpose, Fp32_NchwToNhwc) { RunCase(kNumberTypeFloat32, kMainCase); }
TEST_F(TestDSP_Transpose, Fp16_NchwToNhwc) { RunCase(kNumberTypeFloat16, kMainCase); }
TEST_F(TestDSP_Transpose, I16_NchwToNhwc) { RunCase(kNumberTypeInt16, kMainCase); }
TEST_F(TestDSP_Transpose, I32_NchwToNhwc) { RunCase(kNumberTypeInt32, kMainCase); }
TEST_F(TestDSP_Transpose, C64_NchwToNhwc) { RunCase(kNumberTypeComplex64, kMainCase); }
TEST_F(TestDSP_Transpose, Fp32_ReversePerm) {
  RunCase(kNumberTypeFloat32, {kInputShape, {}, {5, 4, 3, 2}, {3, 2, 1, 0}});
}
TEST_F(TestDSP_Transpose, Fp32_Rank3FormatChange) {
  RunCase(kNumberTypeFloat32, {{2, 3, 4}, {0, 2, 1}, {2, 4, 3}, {0, 2, 1}});
}
TEST_F(TestDSP_Transpose, Fp32_Rank2) { RunCase(kNumberTypeFloat32, {{3, 4}, {1, 0}, {4, 3}, {1, 0}}); }
TEST_F(TestDSP_Transpose, Fp32_Rank3WithDefault4dPerm) {
  RunCase(kNumberTypeFloat32, {{2, 3, 4}, {0, 2, 3, 1}, {2, 4, 3}, {0, 2, 1}});
}
TEST_F(TestDSP_Transpose, Fp32_IdentityPerm) {
  RunCase(kNumberTypeFloat32, {kInputShape, {0, 1, 2, 3}, kInputShape, {0, 1, 2, 3}});
}
TEST_F(TestDSP_Transpose, PermLengthMismatchRejected) { Reject({0, 2, 1}, kInputShape); }
TEST_F(TestDSP_Transpose, Int64PermRejected) { Reject(kPerm, kOutputShape, kNumberTypeInt64); }
TEST_F(TestDSP_Transpose, DuplicatePermRejected) { Reject({0, 2, 2, 1}, {2, 4, 4, 3}); }
TEST_F(TestDSP_Transpose, OutOfRangePermRejected) { Reject({0, 2, 4, 1}, kOutputShape); }
TEST_F(TestDSP_Transpose, NegativePermRejected) { Reject({0, 2, -1, 1}, kOutputShape); }
TEST_F(TestDSP_Transpose, OutputShapeMismatchRejected) { Reject(kPerm, kInputShape); }
TEST_F(TestDSP_Transpose, OutputDtypeMismatchRejected) {
  Reject(kPerm, kOutputShape, kNumberTypeInt32, kNumberTypeFloat16);
}

TEST_F(TestDSP_Transpose, RankBeyondDeviceParameterRejected) {
  const std::vector<int> shape(9, 2);
  RunCase(kNumberTypeFloat32, {shape, {0, 1, 2, 3, 4, 5, 6, 7, 8}, shape, {}}, false);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
