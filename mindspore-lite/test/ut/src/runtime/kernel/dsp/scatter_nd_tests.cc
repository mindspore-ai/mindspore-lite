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
constexpr int kDim0 = 2;
constexpr int kDim1 = 3;
// Two tuples of two axes, each naming one of the six positions: the four positions nobody writes have to stay zero.
constexpr int32_t kIndices[] = {0, 1, 1, 2};
constexpr int kTupleCount = 2;
constexpr int kTupleLength = 2;
constexpr float kUpdates[] = {7.0f, -9.0f};
// One complex64 element is a real/imaginary pair of floats.
constexpr int kComplexComponents = 2;
constexpr int kRealOffset = 0;
constexpr int kImagOffset = 1;
}  // namespace

class TestDSP_ScatterNd : public DSPCommonTest {
 public:
  // One scatter: the named positions carry the updates and every other position is zero.
  void RunCase(TypeId dtype, bool with_shape_input) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_ScatterNd;

    auto *indices = new lite::Tensor(kNumberTypeInt32, {kTupleCount, kTupleLength}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    (void)memcpy(indices->MutableData(), kIndices, sizeof(kIndices));
    inputs.push_back(indices);

    auto *updates = new lite::Tensor(dtype, {kTupleCount}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, updates->MallocData(allocator_));
    for (int i = 0; i < kTupleCount; ++i) {
      StoreValue(updates, i, dtype, kUpdates[i]);
    }
    inputs.push_back(updates);

    if (with_shape_input) {
      auto *shape = new lite::Tensor(kNumberTypeInt32, {2}, NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, shape->MallocData(allocator_));
      reinterpret_cast<int32_t *>(shape->MutableData())[0] = kDim0;
      reinterpret_cast<int32_t *>(shape->MutableData())[1] = kDim1;
      inputs.push_back(shape);
    }

    const std::vector<int> out_shape = {kDim0, kDim1};
    auto *output = new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ScatterNd};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const int64_t length = kDim0 * kDim1;
    for (int64_t i = 0; i < length; ++i) {
      float expected = 0.0f;
      if (i == kIndices[0] * kDim1 + kIndices[1]) {
        expected = kUpdates[0];
      } else if (i == kIndices[2] * kDim1 + kIndices[3]) {
        expected = kUpdates[1];
      }
      const float got = LoadValue(output, i, dtype);
      ASSERT_LE(std::fabs(got - expected), 1e-3f) << "scatter_nd differs at element " << i;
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
  void ExpectRejected(TypeId index_dtype, const std::vector<int> &index_shape, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_ScatterNd;

    inputs.push_back(new lite::Tensor(index_dtype, index_shape, NHWC, lite::Category::CONST_TENSOR));
    inputs.push_back(new lite::Tensor(kNumberTypeFloat32, {1}, NHWC, lite::Category::CONST_TENSOR));
    outputs.push_back(new lite::Tensor(kNumberTypeFloat32, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_ScatterNd};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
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

  // A description whose shapes agree but whose values are out of range: only the run can see this.
  void ExpectRunRejected(const std::vector<int32_t> &index_values, const std::vector<int> &index_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_ScatterNd;

    auto *indices = new lite::Tensor(kNumberTypeInt32, index_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    std::copy(index_values.begin(), index_values.end(), reinterpret_cast<int32_t *>(indices->MutableData()));
    inputs.push_back(indices);

    auto *updates = new lite::Tensor(kNumberTypeFloat32, {kTupleCount}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, updates->MallocData(allocator_));
    inputs.push_back(updates);

    const std::vector<int> out_shape = {kDim0, kDim1};
    auto *output = new lite::Tensor(kNumberTypeFloat32, out_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_ScatterNd};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    EXPECT_EQ(kernel->Run(), RET_ERROR);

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
  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    switch (dtype) {
      case kNumberTypeFloat32:
        return reinterpret_cast<const float *>(tensor->data())[index];
      case kNumberTypeFloat16:
        return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
      case kNumberTypeInt32:
        return static_cast<float>(reinterpret_cast<const int32_t *>(tensor->data())[index]);
      case kNumberTypeInt16:
        return static_cast<float>(reinterpret_cast<const int16_t *>(tensor->data())[index]);
      case kNumberTypeComplex64:
        return reinterpret_cast<const float *>(tensor->data())[index * kComplexComponents + kRealOffset];
      default:
        ADD_FAILURE() << "unsupported dtype " << static_cast<int>(dtype);
        return 0.0f;
    }
  }

  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, float value) {
    switch (dtype) {
      case kNumberTypeFloat32:
        reinterpret_cast<float *>(tensor->MutableData())[index] = value;
        return;
      case kNumberTypeFloat16:
        reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
        return;
      case kNumberTypeInt32:
        reinterpret_cast<int32_t *>(tensor->MutableData())[index] = static_cast<int32_t>(value);
        return;
      case kNumberTypeInt16:
        reinterpret_cast<int16_t *>(tensor->MutableData())[index] = static_cast<int16_t>(value);
        return;
      case kNumberTypeComplex64: {
        auto *element = reinterpret_cast<float *>(tensor->MutableData()) + index * kComplexComponents;
        element[kRealOffset] = value;
        element[kImagOffset] = 0.0f;
        return;
      }
      default:
        ADD_FAILURE() << "unsupported dtype " << static_cast<int>(dtype);
        return;
    }
  }
};

TEST_F(TestDSP_ScatterNd, Fp32) { RunCase(kNumberTypeFloat32, false); }
TEST_F(TestDSP_ScatterNd, Fp16) { RunCase(kNumberTypeFloat16, false); }
TEST_F(TestDSP_ScatterNd, Int32) { RunCase(kNumberTypeInt32, false); }
TEST_F(TestDSP_ScatterNd, Int16) { RunCase(kNumberTypeInt16, false); }
// Registered as well, so the complex width has to be exercised: the real part carries the updates and the
// imaginary part stays zero.
TEST_F(TestDSP_ScatterNd, Complex64) { RunCase(kNumberTypeComplex64, false); }
// The same scatter with the shape the output was built from passed in as a third operand.
TEST_F(TestDSP_ScatterNd, Fp32WithShapeInput) { RunCase(kNumberTypeFloat32, true); }
// The index tuples are read as int32 values on the host and on the device.
TEST_F(TestDSP_ScatterNd, IndicesNotInt32IsRejected) {
  ExpectRejected(kNumberTypeFloat16, {kTupleCount, kTupleLength}, {kDim0, kDim1});
}
// A tuple longer than the rank of the output names no position.
TEST_F(TestDSP_ScatterNd, TupleBeyondRankIsRejected) {
  ExpectRejected(kNumberTypeInt32, {kTupleCount, 3}, {kDim0, kDim1});
}
// The device reads one value per tuple here, so a single value cannot serve two tuples.
TEST_F(TestDSP_ScatterNd, UpdatesCountIsRejected) {
  ExpectRejected(kNumberTypeInt32, {kTupleCount, kTupleLength}, {kDim0, kDim1});
}
// A position past the extent would make the device write outside the output.
TEST_F(TestDSP_ScatterNd, IndexBeyondOutputIsRejected) {
  ExpectRunRejected({kDim0, 1, kIndices[2], kIndices[3]}, {kTupleCount, kTupleLength});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
