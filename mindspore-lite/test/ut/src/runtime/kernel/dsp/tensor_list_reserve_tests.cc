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

#ifdef SUPPORT_FT04

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <vector>
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "nnacl_c/tensorlist_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/tensorlist.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kShapeSize = 3;
constexpr int kNumElementsCount = 1;
constexpr int kMaxReserveCount = 4;
constexpr int kGrownReserveCount = 6;
constexpr int kHugeNumElements = 0x7fffffff;
const std::vector<int> kElementShape = {2, 3, 4};

struct ReserveCase {
  std::vector<int> shape_dims{kElementShape};
  int num_elements{kMaxReserveCount};
  TypeId element_dtype{kNumberTypeFloat32};
  TypeId shape_dtype{kNumberTypeInt32};
  TypeId num_elements_dtype{kNumberTypeInt32};
  int num_elements_tensor_size{kNumElementsCount};
  int shape_tensor_size{kShapeSize};
  std::vector<int> output_shape{kMaxReserveCount};
  bool output_is_tensor_list{true};
};

TensorListParameter *CreateReserveParam(TypeId element_dtype) {
  auto *param = static_cast<TensorListParameter *>(malloc(sizeof(TensorListParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(TensorListParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_TensorListReserve;
  param->element_dtype_ = static_cast<int>(element_dtype);
  return param;
}

lite::Tensor *CreateDspTensor(TypeId dtype, const std::vector<int> &shape, int64_t elements,
                              const std::shared_ptr<DSPAllocator> &allocator) {
  auto *tensor = new (std::nothrow) lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor == nullptr) {
    return nullptr;
  }
  tensor->set_allocator(allocator);
  if (elements > 0 && (tensor->MallocData(allocator) != lite::RET_OK || tensor->MutableData() == nullptr)) {
    delete tensor;
    return nullptr;
  }
  return tensor;
}

void FillInt32(lite::Tensor *tensor, const std::vector<int> &values) {
  auto *data = reinterpret_cast<int32_t *>(tensor->MutableData());
  for (size_t i = 0; i < values.size(); ++i) {
    data[i] = values[i];
  }
}

kernel::KernelKey ReserveKernelKey(TypeId dtype) {
  return {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_TensorListReserve};
}

int TotalElements(const std::vector<int> &shape) {
  int count = 1;
  for (const int dim : shape) {
    count *= dim;
  }
  return count;
}

void ReleaseRun(kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors, lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}
}  // namespace

class TestDSP_TensorListReserve : public DSPCommonTest {
 public:
  void RunCase(const ReserveCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateReserveParam(tc.element_dtype);
    ASSERT_NE(param, nullptr);
    auto *shape = CreateDspTensor(tc.shape_dtype, {tc.shape_tensor_size}, tc.shape_tensor_size, allocator_);
    auto *num_elements =
      CreateDspTensor(tc.num_elements_dtype, {tc.num_elements_tensor_size}, tc.num_elements_tensor_size, allocator_);
    ASSERT_NE(shape, nullptr);
    ASSERT_NE(num_elements, nullptr);
    FillInputs(tc, shape, num_elements);
    lite::Tensor *output = CreateOutput(tc);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = ReserveKernelKey(kNumberTypeInt32);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({shape, num_elements}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    VerifyOutput(tc, reinterpret_cast<lite::TensorList *>(output));
    ReleaseRun(kernel, {shape, num_elements, output}, ctx);
    UninitDSPRuntime();
  }

  // Output shape unknown at creation skips CheckSpecs, leaving the check to Run().
  void ExpectRunRejected(const ReserveCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateReserveParam(tc.element_dtype);
    ASSERT_NE(param, nullptr);
    auto *shape = CreateDspTensor(tc.shape_dtype, {tc.shape_tensor_size}, tc.shape_tensor_size, allocator_);
    auto *num_elements =
      CreateDspTensor(tc.num_elements_dtype, {tc.num_elements_tensor_size}, tc.num_elements_tensor_size, allocator_);
    ASSERT_NE(shape, nullptr);
    ASSERT_NE(num_elements, nullptr);
    FillInputs(tc, shape, num_elements);
    lite::Tensor *output = CreateOutput(tc);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = ReserveKernelKey(kNumberTypeInt32);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({shape, num_elements}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);
    ReleaseRun(kernel, {shape, num_elements, output}, ctx);
    UninitDSPRuntime();
  }

  // A second Run on the same kernel/output with a different count (Loop iterations).
  void RunRepeatedCase() {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateReserveParam(kNumberTypeFloat32);
    ASSERT_NE(param, nullptr);
    ReserveCase tc;
    auto *shape = CreateDspTensor(tc.shape_dtype, {tc.shape_tensor_size}, tc.shape_tensor_size, allocator_);
    auto *num_elements =
      CreateDspTensor(tc.num_elements_dtype, {tc.num_elements_tensor_size}, tc.num_elements_tensor_size, allocator_);
    ASSERT_NE(shape, nullptr);
    ASSERT_NE(num_elements, nullptr);
    FillInputs(tc, shape, num_elements);
    lite::Tensor *output = CreateOutput(tc);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = ReserveKernelKey(kNumberTypeInt32);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({shape, num_elements}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    VerifyOutput(tc, reinterpret_cast<lite::TensorList *>(output));

    ReserveCase grown = tc;
    grown.num_elements = kGrownReserveCount;
    *reinterpret_cast<int32_t *>(num_elements->MutableData()) = grown.num_elements;
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    VerifyOutput(grown, reinterpret_cast<lite::TensorList *>(output));
    ReleaseRun(kernel, {shape, num_elements, output}, ctx);
    UninitDSPRuntime();
  }

  void ExpectCreateRejected(const ReserveCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateReserveParam(tc.element_dtype);
    ASSERT_NE(param, nullptr);
    auto *shape = CreateDspTensor(tc.shape_dtype, {tc.shape_tensor_size}, tc.shape_tensor_size, allocator_);
    auto *num_elements =
      CreateDspTensor(tc.num_elements_dtype, {tc.num_elements_tensor_size}, tc.num_elements_tensor_size, allocator_);
    ASSERT_NE(shape, nullptr);
    ASSERT_NE(num_elements, nullptr);
    FillInputs(tc, shape, num_elements);
    lite::Tensor *output = CreateOutput(tc);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = ReserveKernelKey(kNumberTypeInt32);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({shape, num_elements}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    ReleaseRun(kernel, {shape, num_elements, output}, ctx);
    UninitDSPRuntime();
  }

 private:
  void FillInputs(const ReserveCase &tc, lite::Tensor *shape, lite::Tensor *num_elements) const {
    ASSERT_EQ(shape->Size(), static_cast<size_t>(tc.shape_tensor_size) * lite::DataTypeSize(tc.shape_dtype));
    ASSERT_EQ(num_elements->Size(),
              static_cast<size_t>(tc.num_elements_tensor_size) * lite::DataTypeSize(tc.num_elements_dtype));
    std::memset(shape->MutableData(), 0, shape->Size());
    std::memset(num_elements->MutableData(), 0, num_elements->Size());
    if (tc.shape_dtype == kNumberTypeInt32) {
      FillInt32(shape, tc.shape_dims);
    } else {
      auto *data = reinterpret_cast<float *>(shape->MutableData());
      for (size_t i = 0; i < tc.shape_dims.size(); ++i) {
        data[i] = static_cast<float>(tc.shape_dims[i]);
      }
    }
    if (tc.num_elements_dtype == kNumberTypeInt32) {
      *reinterpret_cast<int32_t *>(num_elements->MutableData()) = tc.num_elements;
    } else {
      *reinterpret_cast<float *>(num_elements->MutableData()) = static_cast<float>(tc.num_elements);
    }
  }

  lite::Tensor *CreateOutput(const ReserveCase &tc) const {
    if (!tc.output_is_tensor_list) {
      return CreateDspTensor(tc.element_dtype, tc.output_shape, TotalElements(tc.output_shape), allocator_);
    }
    auto *list = new (std::nothrow) lite::TensorList(tc.output_shape, std::vector<int>(), lite::Category::VAR);
    if (list != nullptr) {
      list->set_allocator(allocator_);
    }
    return list;
  }

  void VerifyOutput(const ReserveCase &tc, lite::TensorList *tensor_list) const {
    EXPECT_EQ(tensor_list->element_shape(), tc.shape_dims);
    EXPECT_EQ(tensor_list->shape(), std::vector<int>{tc.num_elements});
    EXPECT_EQ(tensor_list->tensors_data_type(), tc.element_dtype);
    ASSERT_EQ(tensor_list->tensors().size(), static_cast<size_t>(tc.num_elements));
    for (int i = 0; i < tc.num_elements; ++i) {
      EXPECT_NE(tensor_list->GetTensor(i), nullptr);
    }
  }
};

TEST_F(TestDSP_TensorListReserve, Fp32) { RunCase(ReserveCase()); }

TEST_F(TestDSP_TensorListReserve, Fp16) {
  ReserveCase tc;
  tc.element_dtype = kNumberTypeFloat16;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListReserve, I16) {
  ReserveCase tc;
  tc.element_dtype = kNumberTypeInt16;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListReserve, I32) {
  ReserveCase tc;
  tc.element_dtype = kNumberTypeInt32;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListReserve, C64) {
  ReserveCase tc;
  tc.element_dtype = kNumberTypeComplex64;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListReserve, ZeroElements) {
  ReserveCase tc;
  tc.num_elements = 0;
  tc.output_shape = {-1};
  RunCase(tc);
}

TEST_F(TestDSP_TensorListReserve, ShapeDtypeRejected) {
  ReserveCase tc;
  tc.shape_dtype = kNumberTypeFloat32;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListReserve, NumElementsShapeRejected) {
  ReserveCase tc;
  tc.num_elements_tensor_size = 2;
  tc.num_elements_dtype = kNumberTypeInt32;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListReserve, ShapeRankTooLargeRejected) {
  ReserveCase tc;
  tc.shape_dims.assign(MAX_SHAPE_SIZE + 1, 1);
  tc.shape_tensor_size = MAX_SHAPE_SIZE + 1;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListReserve, NegativeNumElementsRejected) {
  ReserveCase tc;
  tc.num_elements = -1;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListReserve, OutputShapeMismatchRejected) {
  ReserveCase tc;
  tc.output_shape = {kMaxReserveCount + 1};
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListReserve, OutputNotTensorListRejected) {
  ReserveCase tc;
  tc.output_is_tensor_list = false;
  tc.output_shape = {kMaxReserveCount};
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListReserve, UnsupportedElementDtypeRejected) {
  ReserveCase tc;
  tc.element_dtype = kNumberTypeBool;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListReserve, DynamicOutputNegativeNumElementsRejected) {
  ReserveCase tc;
  tc.output_shape = {-1};
  tc.num_elements = -1;
  ExpectRunRejected(tc);
}

TEST_F(TestDSP_TensorListReserve, DynamicOutputHugeNumElementsRejected) {
  ReserveCase tc;
  tc.output_shape = {-1};
  tc.num_elements = kHugeNumElements;
  ExpectRunRejected(tc);
}

TEST_F(TestDSP_TensorListReserve, RepeatedRunsWithDifferentCount) { RunRepeatedCase(); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
