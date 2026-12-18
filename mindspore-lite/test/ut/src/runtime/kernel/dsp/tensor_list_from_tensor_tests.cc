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
constexpr int kSliceCount = 4;
constexpr int kValueModulus = 17;
constexpr int kShapeDimCount = 2;
const std::vector<int> kElementShape = {2, 3};

struct FromTensorCase {
  std::vector<int> input_shape{kSliceCount, 2, 3};
  TypeId dtype{kNumberTypeFloat32};
  TypeId shape_dtype{kNumberTypeInt32};
  TypeId param_dtype{kNumberTypeFloat32};
  std::vector<int> shape_values{kElementShape};
  int shape_tensor_size{kShapeDimCount};
  std::vector<int> output_shape{kSliceCount};
  bool output_is_tensor_list{true};
};

TensorListParameter *CreateFromTensorParam(TypeId element_dtype) {
  auto *param = static_cast<TensorListParameter *>(malloc(sizeof(TensorListParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(TensorListParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_TensorListFromTensor;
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

kernel::KernelKey FromTensorKernelKey(TypeId dtype) {
  return {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_TensorListFromTensor};
}

int TotalElements(const std::vector<int> &shape) {
  int count = 1;
  for (const int dim : shape) {
    count *= dim;
  }
  return count;
}

void FillInput(lite::Tensor *input) {
  const int64_t total = input->ElementsNum();
  if (total <= 0) {
    return;
  }
  const auto dtype = input->data_type();
  if (dtype == kNumberTypeFloat32) {
    auto *data = reinterpret_cast<float *>(input->MutableData());
    for (int64_t i = 0; i < total; ++i) {
      data[i] = static_cast<float>(i % kValueModulus) * 0.5f;
    }
    return;
  }
  if (dtype == kNumberTypeFloat16) {
    auto *data = reinterpret_cast<uint16_t *>(input->MutableData());
    for (int64_t i = 0; i < total; ++i) {
      data[i] = Fp32ToFp16(static_cast<float>(i % kValueModulus) * 0.5f);
    }
    return;
  }
  if (dtype == kNumberTypeInt16) {
    auto *data = reinterpret_cast<int16_t *>(input->MutableData());
    for (int64_t i = 0; i < total; ++i) {
      data[i] = static_cast<int16_t>(i % kValueModulus);
    }
    return;
  }
  if (dtype == kNumberTypeInt32) {
    auto *data = reinterpret_cast<int32_t *>(input->MutableData());
    for (int64_t i = 0; i < total; ++i) {
      data[i] = static_cast<int32_t>(i % kValueModulus);
    }
    return;
  }
  auto *data = reinterpret_cast<float *>(input->MutableData());
  for (int64_t i = 0; i < total; ++i) {
    data[i * 2] = static_cast<float>(i % kValueModulus);
    data[i * 2 + 1] = static_cast<float>((i + 1) % kValueModulus) * 0.25f;
  }
}

void FillShapeTensor(lite::Tensor *shape, const std::vector<int> &dims) {
  if (shape->data_type() != kNumberTypeInt32 || shape->ElementsNum() <= 0) {
    return;
  }
  if (shape->MutableData() == nullptr) {
    return;
  }
  std::memset(shape->MutableData(), 0, shape->Size());
  auto *data = reinterpret_cast<int32_t *>(shape->MutableData());
  for (size_t i = 0; i < dims.size() && i < static_cast<size_t>(shape->ElementsNum()); ++i) {
    data[i] = dims[i];
  }
}

void ReleaseRun(kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors, lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}
}  // namespace

class TestDSP_TensorListFromTensor : public DSPCommonTest {
 public:
  void RunCase(const FromTensorCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateFromTensorParam(tc.param_dtype);
    ASSERT_NE(param, nullptr);
    auto *input = CreateDspTensor(tc.dtype, tc.input_shape, TotalElements(tc.input_shape), allocator_);
    auto *shape = CreateDspTensor(tc.shape_dtype, {tc.shape_tensor_size}, tc.shape_tensor_size, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(shape, nullptr);
    FillInput(input);
    FillShapeTensor(shape, tc.shape_values);
    lite::Tensor *output = CreateOutput(tc);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = FromTensorKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, shape}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    VerifySlices(tc, input, reinterpret_cast<lite::TensorList *>(output));
    ReleaseRun(kernel, {input, shape, output}, ctx);
    UninitDSPRuntime();
  }

  // Output shape unknown at creation skips CheckSpecs, leaving the contract to Run().
  void ExpectRunRejected(const FromTensorCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateFromTensorParam(tc.param_dtype);
    ASSERT_NE(param, nullptr);
    auto *input = CreateDspTensor(tc.dtype, tc.input_shape, TotalElements(tc.input_shape), allocator_);
    auto *shape = CreateDspTensor(tc.shape_dtype, {tc.shape_tensor_size}, tc.shape_tensor_size, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(shape, nullptr);
    FillInput(input);
    FillShapeTensor(shape, tc.shape_values);
    lite::Tensor *output = CreateOutput(tc);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = FromTensorKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, shape}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);
    ReleaseRun(kernel, {input, shape, output}, ctx);
    UninitDSPRuntime();
  }

  void ReplannedOutputCase() {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateFromTensorParam(kNumberTypeFloat32);
    ASSERT_NE(param, nullptr);
    FromTensorCase tc;
    auto *input = CreateDspTensor(tc.dtype, tc.input_shape, TotalElements(tc.input_shape), allocator_);
    auto *shape = CreateDspTensor(tc.shape_dtype, {tc.shape_tensor_size}, tc.shape_tensor_size, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(shape, nullptr);
    FillInput(input);
    FillShapeTensor(shape, tc.shape_values);
    // Output arrives from an earlier run with a matching count but sub-tensors that are stale: their shape
    // comes from an older input, so the kernel has to re-plan the list rather than reuse them.
    auto *output = new (std::nothrow) lite::TensorList({kSliceCount}, std::vector<int>(), lite::Category::VAR);
    ASSERT_NE(output, nullptr);
    output->set_allocator(allocator_);
    const std::vector<int> stale_shape = {3, 2};
    ASSERT_EQ(output->MallocTensorListData(tc.dtype, std::vector<std::vector<int>>(kSliceCount, stale_shape)),
              lite::RET_OK);
    ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
    for (int i = 0; i < kSliceCount; ++i) {
      ASSERT_EQ(output->GetTensor(i)->shape(), stale_shape);
    }

    const kernel::KernelKey key = FromTensorKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, shape}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    VerifySlices(tc, input, output);
    for (int i = 0; i < kSliceCount; ++i) {
      EXPECT_EQ(output->GetTensor(i)->shape(), std::vector<int>({2, 3}));
    }
    ReleaseRun(kernel, {input, shape, output}, ctx);
    UninitDSPRuntime();
  }

  // The output already holds sub-tensors that match the input's trailing shape: Run() reuses them instead of
  // re-planning the list, so their buffers keep their addresses and the device still fills them.
  void ReuseAllocatedCase() {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateFromTensorParam(kNumberTypeFloat32);
    ASSERT_NE(param, nullptr);
    FromTensorCase tc;
    auto *input = CreateDspTensor(tc.dtype, tc.input_shape, TotalElements(tc.input_shape), allocator_);
    auto *shape = CreateDspTensor(tc.shape_dtype, {tc.shape_tensor_size}, tc.shape_tensor_size, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(shape, nullptr);
    FillInput(input);
    FillShapeTensor(shape, tc.shape_values);

    auto *output = new (std::nothrow) lite::TensorList({kSliceCount}, std::vector<int>(), lite::Category::VAR);
    ASSERT_NE(output, nullptr);
    output->set_allocator(allocator_);
    ASSERT_EQ(output->MallocTensorListData(tc.dtype, std::vector<std::vector<int>>(kSliceCount, kElementShape)),
              lite::RET_OK);
    ASSERT_EQ(output->MallocData(allocator_), lite::RET_OK);
    std::vector<void *> before;
    for (int i = 0; i < kSliceCount; ++i) {
      auto *tensor = output->GetTensor(i);
      ASSERT_NE(tensor, nullptr);
      ASSERT_NE(tensor->data(), nullptr);
      ASSERT_TRUE(allocator_->HasDeviceMemPtr(tensor->data()));
      before.push_back(tensor->data());
    }

    const kernel::KernelKey key = FromTensorKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, shape}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    VerifySlices(tc, input, output);
    ASSERT_EQ(output->tensors().size(), before.size());
    for (size_t i = 0; i < before.size(); ++i) {
      EXPECT_EQ(output->GetTensor(static_cast<int>(i))->data(), before[i]) << "sub-tensor " << i << " was rebuilt";
    }
    ReleaseRun(kernel, {input, shape, output}, ctx);
    UninitDSPRuntime();
  }

  void ExpectCreateRejected(const FromTensorCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateFromTensorParam(tc.param_dtype);
    ASSERT_NE(param, nullptr);
    auto *input = CreateDspTensor(tc.dtype, tc.input_shape, TotalElements(tc.input_shape), allocator_);
    auto *shape = CreateDspTensor(tc.shape_dtype, {tc.shape_tensor_size}, tc.shape_tensor_size, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(shape, nullptr);
    FillInput(input);
    FillShapeTensor(shape, tc.shape_values);
    lite::Tensor *output = CreateOutput(tc);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = FromTensorKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, shape}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    ReleaseRun(kernel, {input, shape, output}, ctx);
    UninitDSPRuntime();
  }

 private:
  lite::Tensor *CreateOutput(const FromTensorCase &tc) const {
    if (!tc.output_is_tensor_list) {
      return CreateDspTensor(tc.dtype, tc.input_shape, TotalElements(tc.input_shape), allocator_);
    }
    auto *list = new (std::nothrow) lite::TensorList(tc.output_shape, std::vector<int>(), lite::Category::VAR);
    if (list != nullptr) {
      list->set_allocator(allocator_);
    }
    return list;
  }

  void VerifySlices(const FromTensorCase &tc, const lite::Tensor *input, lite::TensorList *tensor_list) const {
    EXPECT_EQ(tensor_list->element_shape(), tc.shape_values);
    EXPECT_EQ(tensor_list->tensors_data_type(), tc.dtype);
    ASSERT_EQ(tensor_list->tensors().size(), static_cast<size_t>(tc.input_shape[0]));
    const size_t slice_bytes = static_cast<size_t>(TotalElements(tc.shape_values)) * lite::DataTypeSize(tc.dtype);
    const auto *src = reinterpret_cast<const uint8_t *>(input->data());
    const std::vector<int> tensor_shape(tc.input_shape.begin() + 1, tc.input_shape.end());
    for (size_t i = 0; i < tensor_list->tensors().size(); ++i) {
      const auto *tensor = tensor_list->GetTensor(static_cast<int>(i));
      ASSERT_NE(tensor, nullptr);
      ASSERT_NE(tensor->data(), nullptr);
      EXPECT_EQ(tensor->shape(), tensor_shape);
      ASSERT_EQ(tensor->ElementsNum(), static_cast<int64_t>(TotalElements(tc.shape_values)));
      EXPECT_EQ(0, std::memcmp(tensor->data(), src + i * slice_bytes, slice_bytes)) << "slice " << i;
    }
  }
};

TEST_F(TestDSP_TensorListFromTensor, Fp32) { RunCase(FromTensorCase()); }

TEST_F(TestDSP_TensorListFromTensor, Fp16) {
  FromTensorCase tc;
  tc.dtype = kNumberTypeFloat16;
  tc.param_dtype = kNumberTypeFloat16;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListFromTensor, I16) {
  FromTensorCase tc;
  tc.dtype = kNumberTypeInt16;
  tc.param_dtype = kNumberTypeInt16;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListFromTensor, I32) {
  FromTensorCase tc;
  tc.dtype = kNumberTypeInt32;
  tc.param_dtype = kNumberTypeInt32;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListFromTensor, C64) {
  FromTensorCase tc;
  tc.dtype = kNumberTypeComplex64;
  tc.param_dtype = kNumberTypeComplex64;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListFromTensor, DynamicOutputRun) {
  // Output shape is unknown at creation; Run() settles the shape and slices the input.
  FromTensorCase tc;
  tc.output_shape = {-1};
  RunCase(tc);
}

TEST_F(TestDSP_TensorListFromTensor, ShapeDtypeRejected) {
  FromTensorCase tc;
  tc.shape_dtype = kNumberTypeFloat32;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListFromTensor, ElementDimsMismatchRejected) {
  FromTensorCase tc;
  tc.shape_tensor_size = 3;
  tc.shape_values = {2, 3, 1};
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListFromTensor, DimValueMismatchRejected) {
  FromTensorCase tc;
  tc.shape_values = {2, 4};
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListFromTensor, ShapeRankTooLargeRejected) {
  FromTensorCase tc;
  tc.shape_tensor_size = MAX_SHAPE_SIZE + 1;
  tc.shape_values.assign(MAX_SHAPE_SIZE + 1, 1);
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListFromTensor, OutputShapeMismatchRejected) {
  FromTensorCase tc;
  tc.output_shape = {kSliceCount + 1};
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListFromTensor, OutputNotTensorListRejected) {
  FromTensorCase tc;
  tc.output_is_tensor_list = false;
  tc.output_shape = tc.input_shape;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListFromTensor, UnsupportedElementDtypeRejected) {
  FromTensorCase tc;
  tc.param_dtype = kNumberTypeBool;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListFromTensor, NonPositiveDim0Rejected) {
  FromTensorCase tc;
  tc.input_shape = {0, 2, 3};
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListFromTensor, DynamicOutputDimValueMismatchRejected) {
  FromTensorCase tc;
  tc.output_shape = {-1};
  tc.shape_values = {2, 4};
  ExpectRunRejected(tc);
}

TEST_F(TestDSP_TensorListFromTensor, OutputReplannedWhenStale) { ReplannedOutputCase(); }

TEST_F(TestDSP_TensorListFromTensor, ReusesAllocatedSubTensors) { ReuseAllocatedCase(); }

TEST_F(TestDSP_TensorListFromTensor, ZeroElementShapeRejected) {
  FromTensorCase tc;
  tc.shape_tensor_size = 0;
  tc.shape_values.clear();
  ExpectCreateRejected(tc);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
