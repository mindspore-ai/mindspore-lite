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

struct GetItemCase {
  int list_size{kListSize};
  int index{kIndex};
  TypeId dtype{kNumberTypeFloat32};
  TypeId param_dtype{kNumberTypeFloat32};
  TypeId index_dtype{kNumberTypeInt32};
  int index_tensor_size{1};
  std::vector<int> output_shape{kElementShape};
  TypeId list_dtype{kTypeUnknown};
  TypeId output_dtype{kTypeUnknown};
  bool unknown_entry{false};
  bool mixed_entry{false};
};

TensorListParameter *CreateGetItemParam(TypeId element_dtype) {
  auto *param = static_cast<TensorListParameter *>(malloc(sizeof(TensorListParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(TensorListParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_TensorListGetItem;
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

TypeId ListDtype(const GetItemCase &tc) { return tc.list_dtype == kTypeUnknown ? tc.dtype : tc.list_dtype; }

TypeId OutputDtype(const GetItemCase &tc) { return tc.output_dtype == kTypeUnknown ? tc.dtype : tc.output_dtype; }

int TotalElements(const std::vector<int> &shape) {
  int count = 1;
  for (const int dim : shape) {
    count *= dim;
  }
  return count;
}

kernel::KernelKey GetItemKernelKey(TypeId dtype) {
  return {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_TensorListGetItem};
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

void ReleaseRun(kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors, lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}
}  // namespace

class TestDSP_TensorListGetItem : public DSPCommonTest {
 public:
  void RunCase(const GetItemCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateGetItemParam(tc.param_dtype);
    ASSERT_NE(param, nullptr);
    auto *list = CreateList(tc, allocator_);
    ASSERT_NE(list, nullptr);
    auto *index = CreateDspTensor(tc.index_dtype, {tc.index_tensor_size}, tc.index_tensor_size, allocator_);
    ASSERT_NE(index, nullptr);
    if (tc.index_dtype == kNumberTypeInt32) {
      *reinterpret_cast<int32_t *>(index->MutableData()) = tc.index;
    } else {
      *reinterpret_cast<int16_t *>(index->MutableData()) = static_cast<int16_t>(tc.index);
    }
    auto *output = CreateDspTensor(OutputDtype(tc), tc.output_shape, TotalElements(tc.output_shape), allocator_);
    ASSERT_NE(output, nullptr);
    std::memset(output->MutableData(), 0xAB, output->Size());

    const kernel::KernelKey key = GetItemKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({list, index}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    VerifyOutput(tc, list, output);
    ReleaseRun(kernel, {list, index, output}, ctx);
    UninitDSPRuntime();
  }

  void ExpectCreateRejected(const GetItemCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateGetItemParam(tc.param_dtype);
    ASSERT_NE(param, nullptr);
    auto *list = CreateList(tc, allocator_);
    ASSERT_NE(list, nullptr);
    auto *index = CreateDspTensor(tc.index_dtype, {tc.index_tensor_size}, tc.index_tensor_size, allocator_);
    ASSERT_NE(index, nullptr);
    if (tc.index_dtype == kNumberTypeInt32) {
      *reinterpret_cast<int32_t *>(index->MutableData()) = tc.index;
    } else if (tc.index_dtype == kNumberTypeInt16) {
      *reinterpret_cast<int16_t *>(index->MutableData()) = static_cast<int16_t>(tc.index);
    }
    auto *output = CreateDspTensor(OutputDtype(tc), tc.output_shape, TotalElements(tc.output_shape), allocator_);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = GetItemKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({list, index}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    ReleaseRun(kernel, {list, index, output}, ctx);
    UninitDSPRuntime();
  }

  // Index out of range is only known once the index tensor holds its value; Run() rejects it.
  void ExpectRunRejected(const GetItemCase &tc) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *param = CreateGetItemParam(tc.param_dtype);
    ASSERT_NE(param, nullptr);
    auto *list = CreateList(tc, allocator_);
    ASSERT_NE(list, nullptr);
    auto *index = CreateDspTensor(tc.index_dtype, {tc.index_tensor_size}, tc.index_tensor_size, allocator_);
    ASSERT_NE(index, nullptr);
    *reinterpret_cast<int32_t *>(index->MutableData()) = tc.index;
    auto *output = CreateDspTensor(tc.dtype, tc.output_shape, TotalElements(tc.output_shape), allocator_);
    ASSERT_NE(output, nullptr);

    const kernel::KernelKey key = GetItemKernelKey(tc.dtype);
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({list, index}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);
    ReleaseRun(kernel, {list, index, output}, ctx);
    UninitDSPRuntime();
  }

 private:
  lite::TensorList *CreateList(const GetItemCase &tc, const std::shared_ptr<DSPAllocator> &allocator) const {
    auto *list = new (std::nothrow) lite::TensorList({tc.list_size}, kElementShape, lite::Category::VAR);
    if (list == nullptr) {
      return nullptr;
    }
    std::vector<std::vector<int>> shapes(static_cast<size_t>(tc.list_size), kElementShape);
    if (list->MallocTensorListData(ListDtype(tc), shapes) != lite::RET_OK) {
      delete list;
      return nullptr;
    }
    for (int i = 0; i < tc.list_size; ++i) {
      auto *tensor = list->GetTensor(i);
      if (tensor == nullptr) {
        delete list;
        return nullptr;
      }
      if (tensor->MallocData(allocator) != lite::RET_OK || tensor->MutableData() == nullptr) {
        delete list;
        return nullptr;
      }
      FillValues(ListDtype(tc), tensor->MutableData(), tensor->ElementsNum(), 3 + i * 5);
    }
    if (tc.unknown_entry) {
      list->GetTensor(tc.index)->set_data_type(kTypeUnknown);
    }
    if (tc.mixed_entry) {
      // An entry of another dtype on a list whose element dtype was never set: the list-level check
      // lets it through, so Run() has to reject the selected entry.
      list->GetTensor(tc.index)->set_data_type(kNumberTypeInt16);
    }
    list->set_allocator(allocator);
    list->set_tensors_data_type(tc.mixed_entry ? kTypeUnknown : ListDtype(tc));
    list->set_shape({tc.list_size});
    list->set_element_shape(kElementShape);
    return list;
  }

  void VerifyOutput(const GetItemCase &tc, lite::TensorList *list, const lite::Tensor *output) const {
    const auto *entry = list->GetTensor(tc.index);
    ASSERT_NE(entry, nullptr);
    ASSERT_NE(output->data(), nullptr);
    if (tc.unknown_entry) {
      const auto *data = reinterpret_cast<const uint8_t *>(output->data());
      for (int64_t i = 0; i < output->Size(); ++i) {
        EXPECT_EQ(data[i], 0) << "byte " << i << " should be zeroed";
      }
      return;
    }
    ASSERT_EQ(output->ElementsNum(), entry->ElementsNum());
    const size_t bytes = static_cast<size_t>(entry->ElementsNum()) * lite::DataTypeSize(entry->data_type());
    EXPECT_EQ(0, std::memcmp(output->data(), entry->data(), bytes));
  }
};

TEST_F(TestDSP_TensorListGetItem, Fp32) { RunCase(GetItemCase()); }

TEST_F(TestDSP_TensorListGetItem, Fp16) {
  GetItemCase tc;
  tc.dtype = kNumberTypeFloat16;
  tc.param_dtype = kNumberTypeFloat16;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListGetItem, I16) {
  GetItemCase tc;
  tc.dtype = kNumberTypeInt16;
  tc.param_dtype = kNumberTypeInt16;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListGetItem, I32) {
  GetItemCase tc;
  tc.dtype = kNumberTypeInt32;
  tc.param_dtype = kNumberTypeInt32;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListGetItem, C64) {
  GetItemCase tc;
  tc.dtype = kNumberTypeComplex64;
  tc.param_dtype = kNumberTypeComplex64;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListGetItem, IndexZero) {
  GetItemCase tc;
  tc.index = 0;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListGetItem, IndexLast) {
  GetItemCase tc;
  tc.index = kListSize - 1;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListGetItem, UnknownEntryZeroesOutput) {
  GetItemCase tc;
  tc.unknown_entry = true;
  RunCase(tc);
}

TEST_F(TestDSP_TensorListGetItem, IndexOutOfRangeRejected) {
  GetItemCase tc;
  tc.index = kListSize;
  ExpectRunRejected(tc);
}

TEST_F(TestDSP_TensorListGetItem, NegativeIndexRejected) {
  GetItemCase tc;
  tc.index = -1;
  ExpectRunRejected(tc);
}

TEST_F(TestDSP_TensorListGetItem, IndexTensorShapeRejected) {
  GetItemCase tc;
  tc.index_tensor_size = 2;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListGetItem, IndexDtypeRejected) {
  GetItemCase tc;
  tc.index_dtype = kNumberTypeFloat32;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListGetItem, UnsupportedElementDtypeRejected) {
  GetItemCase tc;
  tc.param_dtype = kNumberTypeBool;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListGetItem, OutputDtypeMismatchRejected) {
  GetItemCase tc;
  tc.output_dtype = kNumberTypeFloat16;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListGetItem, ListDtypeMismatchRejected) {
  GetItemCase tc;
  tc.list_dtype = kNumberTypeFloat16;
  ExpectCreateRejected(tc);
}

TEST_F(TestDSP_TensorListGetItem, OutputShapeMismatchRejected) {
  GetItemCase tc;
  tc.output_shape = {3, 2};
  ExpectRunRejected(tc);
}

TEST_F(TestDSP_TensorListGetItem, EntryDtypeMismatchRejected) {
  GetItemCase tc;
  tc.mixed_entry = true;
  ExpectRunRejected(tc);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
