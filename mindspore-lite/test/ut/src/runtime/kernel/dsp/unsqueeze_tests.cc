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
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/unsqueeze_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kDim0 = 2;
constexpr int kDim1 = 3;
constexpr int kDim2 = 4;
constexpr size_t kCells = kDim0 * kDim1 * kDim2;
constexpr int kInsertAxis = 1;
constexpr int kNegativeAxis = -1;
constexpr int kInvalidAxis = 4;
constexpr uint8_t kByteFillMask = 0xff;

OpParameter *CreateParam(const std::vector<int> &axes) {
  auto *param = static_cast<UnSqueezeParameter *>(malloc(sizeof(UnSqueezeParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(UnSqueezeParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_Unsqueeze;
  param->num_dim_ = static_cast<int>(axes.size());
  for (size_t i = 0; i < axes.size(); ++i) {
    param->dims_[i] = axes[i];
  }
  return reinterpret_cast<OpParameter *>(param);
}

lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape, const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  return tensor;
}

void FillData(lite::Tensor *tensor) {
  const size_t count = static_cast<size_t>(tensor->ElementsNum());
  auto *data = reinterpret_cast<uint8_t *>(tensor->MutableData());
  for (size_t i = 0; i < count * lite::DataTypeSize(tensor->data_type()); ++i) {
    data[i] = static_cast<uint8_t>(i & kByteFillMask);
  }
}
}  // namespace

class TestDSP_Unsqueeze : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, const std::vector<int> &axes = {kInsertAxis},
               const std::vector<int> &out_shape = {kDim0, 1, kDim1, kDim2}) {
    InitDSPRuntime();
    auto *input = MakeTensor(dtype, {kDim0, kDim1, kDim2}, allocator_);
    auto *output = MakeTensor(dtype, out_shape, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    FillData(input);
    (void)memset(output->MutableData(), 0, kCells * lite::DataTypeSize(dtype));
    auto *param = CreateParam(axes);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_Unsqueeze};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    const size_t bytes = kCells * lite::DataTypeSize(dtype);
    EXPECT_EQ(std::memcmp(input->data(), output->data(), bytes), 0) << "unsqueeze copy mismatch";
    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void ExpectRejected(TypeId output_dtype, const std::vector<int> &axes, bool dynamic_shape, bool expect_null) {
    InitDSPRuntime();
    auto *input = MakeTensor(kNumberTypeFloat32, {kDim0, kDim1, kDim2}, allocator_);
    auto *output = MakeTensor(output_dtype, {kDim0, 1, kDim1, kDim2}, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(output, nullptr);
    if (dynamic_shape) {
      output->set_shape({-1, 1, kDim1, kDim2});
    }
    auto *param = CreateParam(axes);
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_Unsqueeze};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input}, {output}, param, ctx, key);
    if (expect_null) {
      EXPECT_EQ(kernel, nullptr);
    } else {
      ASSERT_NE(kernel, nullptr);
      EXPECT_EQ(kernel->Run(), lite::RET_ERROR);
    }
    delete kernel;
    delete input;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_Unsqueeze, Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_Unsqueeze, Fp16) { RunCase(kNumberTypeFloat16); }
TEST_F(TestDSP_Unsqueeze, Int16) { RunCase(kNumberTypeInt16); }
TEST_F(TestDSP_Unsqueeze, Int32) { RunCase(kNumberTypeInt32); }
TEST_F(TestDSP_Unsqueeze, C64) { RunCase(kNumberTypeComplex64); }
TEST_F(TestDSP_Unsqueeze, NegativeAxis) { RunCase(kNumberTypeFloat32, {kNegativeAxis}, {kDim0, kDim1, kDim2, 1}); }
TEST_F(TestDSP_Unsqueeze, DtypeMismatchFallsBackToCpu) {
  ExpectRejected(kNumberTypeFloat16, {kInsertAxis}, false, true);
}
TEST_F(TestDSP_Unsqueeze, InvalidAxisFallsBackToCpu) {
  ExpectRejected(kNumberTypeFloat32, {kInvalidAxis}, false, true);
}
TEST_F(TestDSP_Unsqueeze, DynamicShapeMismatchRejected) {
  ExpectRejected(kNumberTypeFloat32, {kInsertAxis}, true, false);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
