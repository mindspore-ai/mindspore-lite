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

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kLogicalNotLength = 1024;

// Load input element i as double, for any supported input dtype.
double LoadAsDouble(const void *buf, size_t i, TypeId t) {
  switch (t) {
    case kNumberTypeFloat16:
      return static_cast<double>(Fp16ToFp32(reinterpret_cast<const uint16_t *>(buf)[i]));
    case kNumberTypeFloat32:
      return static_cast<double>(reinterpret_cast<const float *>(buf)[i]);
    case kNumberTypeInt16:
      return static_cast<double>(reinterpret_cast<const int16_t *>(buf)[i]);
    case kNumberTypeInt32:
      return static_cast<double>(reinterpret_cast<const int32_t *>(buf)[i]);
    default:
      assert(false && "logical_not test: unsupported input dtype");
      return 0.0;
  }
}

void StoreInput(void *buf, size_t i, TypeId t, double v) {
  switch (t) {
    case kNumberTypeFloat16:
      reinterpret_cast<uint16_t *>(buf)[i] = Fp32ToFp16(static_cast<float>(v));
      break;
    case kNumberTypeFloat32:
      reinterpret_cast<float *>(buf)[i] = static_cast<float>(v);
      break;
    case kNumberTypeInt16:
      reinterpret_cast<int16_t *>(buf)[i] = static_cast<int16_t>(v);
      break;
    case kNumberTypeInt32:
      reinterpret_cast<int32_t *>(buf)[i] = static_cast<int32_t>(v);
      break;
    default:
      assert(false && "logical_not test: unsupported input dtype");
      break;
  }
}

// Reference: the operand negated. Truth is what flips, so anything non-zero becomes 0 and zero becomes 1,
// and the answer is stored in the width the operand had.
void RefLogicalNot(const void *in, void *out, size_t n, TypeId in_dtype, TypeId out_dtype) {
  for (size_t i = 0; i < n; ++i) {
    const double expected = LoadAsDouble(in, i, in_dtype) == 0.0 ? 1.0 : 0.0;
    StoreInput(out, i, out_dtype, expected);
  }
}
}  // namespace

class TestDSP_LogicalNot : public DSPCommonTest {
 public:
  void RunLogicalNotCase(TypeId in_dtype, TypeId out_dtype) {
    ASSERT_TRUE(out_dtype == in_dtype) << "logical_not test: the verdict comes back in the operand width";
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    std::vector<int> shape = {kLogicalNotLength};
    const size_t n = kLogicalNotLength;

    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_LogicalNot;

    auto *input = new lite::Tensor(in_dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_NE(input->MutableData(), nullptr);
    inputs.push_back(input);
    // A third of the elements are zero, so the verdict has both answers to produce.
    for (size_t i = 0; i < n; ++i) {
      StoreInput(input->MutableData(), i, in_dtype, static_cast<double>((i % 3 == 0) ? 0.0 : 1.0 + i % 7));
    }

    auto *output = new lite::Tensor(out_dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    outputs.push_back(output);
    std::memset(output->MutableData(), 0, n * lite::DataTypeSize(out_dtype));

    std::vector<uint8_t> ref(n * lite::DataTypeSize(out_dtype));
    RefLogicalNot(input->MutableData(), ref.data(), n, in_dtype, out_dtype);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_LogicalNot};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    // A verdict is a 0 or a 1, so it is compared exactly rather than within a tolerance.
    for (size_t i = 0; i < n; ++i) {
      ASSERT_EQ(LoadAsDouble(output->MutableData(), i, out_dtype), LoadAsDouble(ref.data(), i, out_dtype))
        << "logical_not mismatch at " << i;
    }

    delete kernel;
    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  // Negative: output dtype must match the primitive's contract; mismatch falls back to CPU.
  void ExpectRejected(TypeId in_dtype, TypeId out_dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    std::vector<int> shape = {kLogicalNotLength};
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_LogicalNot;
    auto *input = new lite::Tensor(in_dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(out_dtype, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    inputs.push_back(input);
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, in_dtype, NHWC, schema::PrimitiveType_LogicalNot};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_LogicalNot, Fp32) { RunLogicalNotCase(kNumberTypeFloat32, kNumberTypeFloat32); }
TEST_F(TestDSP_LogicalNot, Fp16) { RunLogicalNotCase(kNumberTypeFloat16, kNumberTypeFloat16); }
TEST_F(TestDSP_LogicalNot, Int16) { RunLogicalNotCase(kNumberTypeInt16, kNumberTypeInt16); }
TEST_F(TestDSP_LogicalNot, Int32) { RunLogicalNotCase(kNumberTypeInt32, kNumberTypeInt32); }

TEST_F(TestDSP_LogicalNot, Int16_WrongOutDtype_FallsBackToCpu) { ExpectRejected(kNumberTypeInt16, kNumberTypeFloat32); }
TEST_F(TestDSP_LogicalNot, Fp32_WrongOutDtype_FallsBackToCpu) { ExpectRejected(kNumberTypeFloat32, kNumberTypeInt32); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
