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
constexpr int kListSize = 4;
constexpr int kIndex = 2;
constexpr int kValueModulus = 17;
const std::vector<int> kElementShape = {2, 3};

struct SetItemCase {
  int list_size{kListSize};
  int index{kIndex};
  TypeId dtype{kNumberTypeFloat32};
  TypeId param_dtype{kNumberTypeFloat32};
  TypeId value_dtype{kTypeUnknown};
  TypeId list_dtype{kTypeUnknown};
  TypeId index_dtype{kNumberTypeInt32};
  int index_tensor_size{1};
  bool share_output_with_input{false};
  std::vector<int> value_shape{kElementShape};
};

TensorListParameter *CreateSetItemParam(TypeId element_dtype) {
  auto *param = static_cast<TensorListParameter *>(malloc(sizeof(TensorListParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(TensorListParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_TensorListSetItem;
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

TypeId ValueDtype(const SetItemCase &tc) { return tc.value_dtype == kTypeUnknown ? tc.dtype : tc.value_dtype; }

TypeId ListDtype(const SetItemCase &tc) { return tc.list_dtype == kTypeUnknown ? tc.dtype : tc.list_dtype; }

int TotalElements(const std::vector<int> &shape) {
  int count = 1;
  for (const int dim : shape) {
    count *= dim;
  }
  return count;
}

kernel::KernelKey SetItemKernelKey(TypeId dtype) {
  return {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_TensorListSetItem};
}

void FillValues(TypeId dtype, void *data, int64_t count, int seed) {
  if (dtype == kNumberTypeFloat32) {
    auto *out = reinterpret_cast<float *>(data);
    for (int64_t i = 0; i < count; ++i) {
      out[i] = static_cast<float>((i + seed) % kValueModulus) * 0.5f;
    }
    return;
  }
  if (dtype == kNumberTypeFloat16) {
    auto *out = reinterpret_cast<uint16_t *>(data);
    for (int64_t i = 0; i < count; ++i) {
      out[i] = Fp32ToFp16(static_cast<float>((i + seed) % kValueModulus) * 0.5f);
    }
    return;
  }
  if (dtype == kNumberTypeInt16) {
    auto *out = reinterpret_cast<int16_t *>(data);
    for (int64_t i = 0; i < count; ++i) {
      out[i] = static_cast<int16_t>((i + seed) % kValueModulus);
    }
    return;
  }
  if (dtype == kNumberTypeInt32) {
    auto *out = reinterpret_cast<int32_t *>(data);
    for (int64_t i = 0; i < count; ++i) {
      out[i] = static_cast<int32_t>((i + seed) % kValueModulus);
    }
    return;
  }
  auto *out = reinterpret_cast<float *>(data);
  for (int64_t i = 0; i < count; ++i) {
    out[i * 2] = static_cast<float>((i + seed) % kValueModulus);
    out[i * 2 + 1] = static_cast<float>((i + seed + 1) % kValueModulus) * 0.25f;
  }
}

lite::TensorList *CreateList(int list_size, const std::vector<int> &element_shape, TypeId dtype,
                             const std::shared_ptr<DSPAllocator> &allocator, bool fill) {
  auto *list = new (std::nothrow) lite::TensorList({list_size}, element_shape, lite::Category::VAR);
  if (list == nullptr) {
    return nullptr;
  }
  std::vector<std::vector<int>> shapes(static_cast<size_t>(list_size), element_shape);
  if (list->MallocTensorListData(dtype, shapes) != lite::RET_OK) {
    delete list;
    return nullptr;
  }
  for (int i = 0; i < list_size; ++i) {
    auto *tensor = list->GetTensor(i);
    if (tensor == nullptr) {
      delete list;
      return nullptr;
    }
    // MallocTensorListData leaves a fresh element's allocator unset, so the list's allocator has to be
    // handed to each entry before its buffer is taken from the DSP allocator.
    if (tensor->MallocData(allocator) != lite::RET_OK || tensor->MutableData() == nullptr) {
      delete list;
      return nullptr;
    }
    if (fill) {
      FillValues(dtype, tensor->MutableData(), tensor->ElementsNum(), 3 + i * 5);
    }
  }
  list->set_allocator(allocator);
  list->set_tensors_data_type(dtype);
  list->set_shape({list_size});
  return list;
}

void ReleaseRun(kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors, lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}
}  // namespace

class TestDSP_TensorListSetItem : public DSPCommonTest {
 public:
  void RunCase(const SetItemCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateSetItemParam(tc.param_dtype);
    ASSERT_NE(param, nullptr);

    auto *input = CreateList(tc.list_size, kElementShape, ListDtype(tc), allocator_, true);
    ASSERT_NE(input, nullptr);
    auto *value = CreateDspTensor(ValueDtype(tc), tc.value_shape, TotalElements(tc.value_shape), allocator_);
    auto *index = CreateDspTensor(tc.index_dtype, {tc.index_tensor_size}, tc.index_tensor_size, allocator_);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(index, nullptr);
    FillValues(tc.dtype, value->MutableData(), value->ElementsNum(), 7);
    if (tc.index_dtype == kNumberTypeInt32) {
      *reinterpret_cast<int32_t *>(index->MutableData()) = tc.index;
    } else if (tc.index_dtype == kNumberTypeInt16) {
      *reinterpret_cast<int16_t *>(index->MutableData()) = static_cast<int16_t>(tc.index);
    }
    lite::TensorList *output = CreateList(tc.list_size, kElementShape, tc.dtype, allocator_, false);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = SetItemKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, index, value}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    VerifyCopiedList(tc, input, value, output);
    ReleaseRun(kernel, {input, index, value, output}, ctx);
    UninitDSPRuntime();
  }

  // An uninitialised list (no entries, empty element shape) grows to one entry holding the value, the
  // way TensorListSetItemCPUKernel / TensorListSetItemInferShape handle it.
  void UninitialisedListCase() {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateSetItemParam(kNumberTypeFloat32);
    ASSERT_NE(param, nullptr);
    auto *input = new (std::nothrow) lite::TensorList({0}, std::vector<int>(), lite::Category::VAR);
    ASSERT_NE(input, nullptr);
    input->set_allocator(allocator_);
    auto *value = CreateDspTensor(kNumberTypeFloat32, kElementShape, TotalElements(kElementShape), allocator_);
    auto *index = CreateDspTensor(kNumberTypeInt32, {1}, 1, allocator_);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(index, nullptr);
    FillValues(kNumberTypeFloat32, value->MutableData(), value->ElementsNum(), 7);
    *reinterpret_cast<int32_t *>(index->MutableData()) = 0;
    // The output carries an open shape: DSPKernelCreator rejects a literal zero in an output shape.
    auto *output = new (std::nothrow) lite::TensorList({-1}, std::vector<int>(), lite::Category::VAR);
    ASSERT_NE(output, nullptr);
    output->set_allocator(allocator_);

    const kernel::KernelKey key = SetItemKernelKey(kNumberTypeFloat32);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, index, value}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    EXPECT_EQ(output->shape(), std::vector<int>{1});
    EXPECT_EQ(output->element_shape(), kElementShape);
    EXPECT_EQ(output->tensors_data_type(), kNumberTypeFloat32);
    ASSERT_EQ(output->tensors().size(), 1U);
    const auto *dst = output->GetTensor(0);
    ASSERT_NE(dst, nullptr);
    ASSERT_NE(dst->data(), nullptr);
    const size_t bytes = static_cast<size_t>(value->ElementsNum()) * lite::DataTypeSize(kNumberTypeFloat32);
    EXPECT_EQ(0, std::memcmp(dst->data(), value->data(), bytes));
    ReleaseRun(kernel, {input, index, value, output}, ctx);
    UninitDSPRuntime();
  }

  // The index value is only read once the runtime has filled the tensor, so an out-of-range index
  // is rejected by Run() while the kernel is still created.
  void ExpectRunRejected(const SetItemCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateSetItemParam(tc.param_dtype);
    ASSERT_NE(param, nullptr);
    auto *input = CreateList(tc.list_size, kElementShape, ListDtype(tc), allocator_, true);
    ASSERT_NE(input, nullptr);
    auto *value = CreateDspTensor(ValueDtype(tc), tc.value_shape, TotalElements(tc.value_shape), allocator_);
    auto *index = CreateDspTensor(tc.index_dtype, {tc.index_tensor_size}, tc.index_tensor_size, allocator_);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(index, nullptr);
    FillValues(ValueDtype(tc), value->MutableData(), value->ElementsNum(), 7);
    if (tc.index_dtype == kNumberTypeInt32) {
      *reinterpret_cast<int32_t *>(index->MutableData()) = tc.index;
    } else if (tc.index_dtype == kNumberTypeInt16) {
      *reinterpret_cast<int16_t *>(index->MutableData()) = static_cast<int16_t>(tc.index);
    }
    lite::Tensor *output = CreateList(tc.list_size, kElementShape, ListDtype(tc), allocator_, false);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = SetItemKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, index, value}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);
    ReleaseRun(kernel, {input, index, value, output}, ctx);
    UninitDSPRuntime();
  }

  // Rejected at creation for constraints the kernel can check without data.
  void ExpectCreateRejected(const SetItemCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateSetItemParam(tc.param_dtype);
    ASSERT_NE(param, nullptr);
    auto *input = CreateList(tc.list_size, kElementShape, ListDtype(tc), allocator_, true);
    ASSERT_NE(input, nullptr);
    auto *value = CreateDspTensor(ValueDtype(tc), tc.value_shape, TotalElements(tc.value_shape), allocator_);
    auto *index = CreateDspTensor(tc.index_dtype, {tc.index_tensor_size}, tc.index_tensor_size, allocator_);
    ASSERT_NE(value, nullptr);
    ASSERT_NE(index, nullptr);
    FillValues(ValueDtype(tc), value->MutableData(), value->ElementsNum(), 7);
    if (tc.index_dtype == kNumberTypeInt32) {
      *reinterpret_cast<int32_t *>(index->MutableData()) = tc.index;
    } else if (tc.index_dtype == kNumberTypeInt16) {
      *reinterpret_cast<int16_t *>(index->MutableData()) = static_cast<int16_t>(tc.index);
    }
    lite::Tensor *output =
      tc.share_output_with_input ? input : CreateList(tc.list_size, kElementShape, ListDtype(tc), allocator_, false);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = SetItemKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({input, index, value}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    ReleaseRun(kernel, {input, index, value}, ctx);
    if (!tc.share_output_with_input) {
      delete output;
    }
    UninitDSPRuntime();
  }

 private:
  void VerifyCopiedList(const SetItemCase &tc, lite::TensorList *input, const lite::Tensor *value,
                        lite::TensorList *output) const {
    EXPECT_EQ(output->tensors_data_type(), tc.dtype);
    EXPECT_EQ(output->shape(), std::vector<int>{tc.list_size});
    EXPECT_EQ(output->element_shape(), input->element_shape());
    ASSERT_EQ(output->tensors().size(), static_cast<size_t>(tc.list_size));
    for (int i = 0; i < tc.list_size; ++i) {
      const auto *dst = output->GetTensor(i);
      const auto *src = i == tc.index ? value : input->GetTensor(i);
      ASSERT_NE(dst, nullptr);
      ASSERT_NE(dst->data(), nullptr);
      ASSERT_EQ(dst->ElementsNum(), src->ElementsNum());
      const size_t bytes = static_cast<size_t>(src->ElementsNum()) * lite::DataTypeSize(tc.dtype);
      EXPECT_EQ(0, std::memcmp(dst->data(), src->data(), bytes)) << "list entry " << i;
    }
  }
};

TEST_F(TestDSP_TensorListSetItem, Fp32) { RunCase(SetItemCase()); }

TEST_F(TestDSP_TensorListSetItem, Fp16) {
  SetItemCase tc;
  tc.dtype = kNumberTypeFloat16;
  tc.param_dtype = kNumberTypeFloat16;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListSetItem, I16) {
  SetItemCase tc;
  tc.dtype = kNumberTypeInt16;
  tc.param_dtype = kNumberTypeInt16;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListSetItem, I32) {
  SetItemCase tc;
  tc.dtype = kNumberTypeInt32;
  tc.param_dtype = kNumberTypeInt32;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListSetItem, C64) {
  SetItemCase tc;
  tc.dtype = kNumberTypeComplex64;
  tc.param_dtype = kNumberTypeComplex64;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListSetItem, IndexZero) {
  SetItemCase tc;
  tc.index = 0;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListSetItem, IndexLast) {
  SetItemCase tc;
  tc.index = kListSize - 1;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListSetItem, IndexOutOfRangeRejected) {
  SetItemCase tc;
  tc.index = kListSize;
  ExpectRunRejected(tc);
}

TEST_F(TestDSP_TensorListSetItem, NegativeIndexRejected) {
  SetItemCase tc;
  tc.index = -1;
  ExpectRunRejected(tc);
}

TEST_F(TestDSP_TensorListSetItem, IndexTensorShapeRejected) {
  SetItemCase tc;
  tc.index_tensor_size = 2;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListSetItem, IndexDtypeRejected) {
  SetItemCase tc;
  tc.index_dtype = kNumberTypeFloat32;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListSetItem, UnsupportedElementDtypeRejected) {
  SetItemCase tc;
  tc.param_dtype = kNumberTypeBool;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListSetItem, ShareOutputWithInputRejected) {
  SetItemCase tc;
  tc.share_output_with_input = true;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListSetItem, UninitialisedListGrowsByOne) { UninitialisedListCase(); }

TEST_F(TestDSP_TensorListSetItem, ValueDtypeMismatchRejected) {
  SetItemCase tc;
  tc.value_dtype = kNumberTypeFloat16;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListSetItem, ListDtypeMismatchRejected) {
  SetItemCase tc;
  tc.list_dtype = kNumberTypeFloat16;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListSetItem, ValueShapeIncompatibleRejected) {
  SetItemCase tc;
  tc.value_shape = {3, 2};
  ExpectCreateRejected(tc);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
