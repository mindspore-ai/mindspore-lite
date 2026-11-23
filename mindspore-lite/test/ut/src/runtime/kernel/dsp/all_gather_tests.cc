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
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/all_gather_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kInputRank = 2;
constexpr int kOutputRank = 3;
constexpr int kDataSize = 64;
constexpr int kDataSizeC64 = 32;
constexpr int kInvalidRank = 0;
constexpr int kBadOutputDim = 5;
constexpr uint8_t kDataSeed = 17;

OpParameter *CreateAllGatherParam(int rank_size) {
  auto *param = reinterpret_cast<AllGatherParameter *>(malloc(sizeof(AllGatherParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(AllGatherParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_AllGather;
  param->rank_size_ = rank_size;
  return reinterpret_cast<OpParameter *>(param);
}

int DataSizeFor(TypeId dtype) { return dtype == kNumberTypeComplex64 ? kDataSizeC64 : kDataSize; }

void FillPattern(void *buf, size_t bytes) {
  auto *p = reinterpret_cast<uint8_t *>(buf);
  for (size_t i = 0; i < bytes; ++i) {
    p[i] = static_cast<uint8_t>(i + kDataSeed);
  }
}
}  // namespace

class TestDSP_AllGather : public DSPCommonTest {
 public:
  void RunAllGatherCase(TypeId dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *param = CreateAllGatherParam(kOutputRank);
    ASSERT_NE(param, nullptr);

    const int data_size = DataSizeFor(dtype);
    const size_t elem_size = lite::DataTypeSize(dtype);
    const std::vector<int> in_shape = {kInputRank, data_size};
    const std::vector<int> out_shape = {kInputRank * kOutputRank, data_size};

    auto *input = new lite::Tensor(dtype, in_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_NE(input->MutableData(), nullptr);
    const size_t in_bytes = static_cast<size_t>(kInputRank) * data_size * elem_size;
    FillPattern(input->MutableData(), in_bytes);
    inputs.push_back(input);

    auto *output = new lite::Tensor(dtype, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    ASSERT_NE(output->MutableData(), nullptr);
    const size_t out_bytes = static_cast<size_t>(kOutputRank) * in_bytes;
    std::memset(output->MutableData(), 0, out_bytes);
    outputs.push_back(output);

    std::vector<uint8_t> ref(out_bytes);
    std::memcpy(ref.data(), input->MutableData(), in_bytes);
    for (int k = 1; k < kOutputRank; ++k) {
      std::memcpy(ref.data() + static_cast<size_t>(k) * in_bytes, ref.data(), in_bytes);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_AllGather};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);

    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    EXPECT_EQ(0, std::memcmp(output->MutableData(), ref.data(), out_bytes))
      << "all_gather output mismatch, dtype=" << static_cast<int>(dtype);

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

  void ExpectRejected(int rank_size, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *param = CreateAllGatherParam(rank_size);
    ASSERT_NE(param, nullptr);

    const std::vector<int> shape = {kInputRank, kDataSize};
    auto *input = new lite::Tensor(kNumberTypeFloat32, shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(kNumberTypeFloat32, out_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    inputs.push_back(input);
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_AllGather};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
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

TEST_F(TestDSP_AllGather, AllGather_Int16) { RunAllGatherCase(kNumberTypeInt16); }
TEST_F(TestDSP_AllGather, AllGather_Int32) { RunAllGatherCase(kNumberTypeInt32); }
TEST_F(TestDSP_AllGather, AllGather_Fp32) { RunAllGatherCase(kNumberTypeFloat32); }
TEST_F(TestDSP_AllGather, AllGather_Fp16) { RunAllGatherCase(kNumberTypeFloat16); }
TEST_F(TestDSP_AllGather, AllGather_C64) { RunAllGatherCase(kNumberTypeComplex64); }

TEST_F(TestDSP_AllGather, AllGather_InvalidRank_FallsBackToCpu) {
  ExpectRejected(kInvalidRank, {kInputRank, kDataSize});
}

// Valid rank but output element count != input elements * rank_size; the CheckSpecs
// element-count guard must reject it to avoid out-of-bounds device access.
TEST_F(TestDSP_AllGather, AllGather_ElementCountMismatch_FallsBackToCpu) {
  ExpectRejected(kOutputRank, {kBadOutputDim, kDataSize});
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
