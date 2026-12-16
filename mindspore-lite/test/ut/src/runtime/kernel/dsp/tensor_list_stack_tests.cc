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
#include "nnacl_c/tensorlist_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "src/tensorlist.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#ifdef SUPPORT_FT04
namespace mindspore::lite::dsp::test {
namespace {
constexpr int kTensorNum = 4;
constexpr size_t kPatternStride = 29;
constexpr uint8_t kOutputSentinel = 0xAB;
const std::vector<int> kElementShape = {2, 3};
const std::vector<int> kOutputShape = {4, 2, 3};
size_t ElementCount(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<size_t>());
}

TensorListParameter *CreateParam(TypeId dtype, int num_elements = kTensorNum) {
  auto *param = static_cast<TensorListParameter *>(malloc(sizeof(TensorListParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(TensorListParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_TensorListStack;
  param->num_element_ = num_elements;
  param->element_dtype_ = static_cast<int>(dtype);
  return param;
}

void FillPattern(lite::Tensor *tensor, size_t seed) {
  const size_t size = tensor->ElementsNum() * lite::DataTypeSize(tensor->data_type());
  auto *data = reinterpret_cast<uint8_t *>(tensor->MutableData());
  for (size_t i = 0; i < size; ++i) {
    data[i] = static_cast<uint8_t>(seed * kPatternStride + i);
  }
}

std::vector<uint8_t> BuildExpected(lite::TensorList *tensor_list, TypeId dtype, int unknown_index) {
  const size_t slot_size = ElementCount(kElementShape) * lite::DataTypeSize(dtype);
  std::vector<uint8_t> expected(kTensorNum * slot_size, 0);
  for (int i = 0; i < kTensorNum; ++i) {
    if (i == unknown_index) {
      continue;
    }
    std::memcpy(expected.data() + i * slot_size, tensor_list->GetTensor(i)->data(), slot_size);
  }
  return expected;
}

void ReleaseKernel(kernel::LiteKernel *kernel, const std::vector<lite::Tensor *> &tensors, lite::InnerContext *ctx) {
  delete kernel;
  for (auto *tensor : tensors) {
    delete tensor;
  }
  delete ctx;
}
}  // namespace

class TestDSP_TensorListStack : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype, int unknown_index = -1, bool host_elements = false) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *tensor_list = new lite::TensorList(std::vector<int>{kTensorNum}, kElementShape, lite::Category::CONST_TENSOR);
    std::vector<std::vector<int>> tensor_shapes(kTensorNum, kElementShape);
    ASSERT_EQ(lite::RET_OK, tensor_list->MallocTensorListData(dtype, tensor_shapes));
    if (unknown_index >= 0) {
      tensor_list->GetTensor(unknown_index)->set_data_type(kTypeUnknown);
    }
    if (host_elements) {
      for (int i = 0; i < kTensorNum; ++i) {
        if (i != unknown_index) {
          ASSERT_EQ(lite::RET_OK, tensor_list->GetTensor(i)->MallocData());
        }
      }
    } else {
      ASSERT_EQ(lite::RET_OK, tensor_list->MallocData(allocator_));
    }
    for (int i = 0; i < kTensorNum; ++i) {
      if (i != unknown_index) {
        FillPattern(tensor_list->GetTensor(i), static_cast<size_t>(i) + 1);
      }
    }
    const auto reference = BuildExpected(tensor_list, dtype, unknown_index);

    auto *element_shape =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(kElementShape.size())}, NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, kOutputShape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, element_shape->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    auto *shape_data = reinterpret_cast<int32_t *>(element_shape->MutableData());
    for (size_t i = 0; i < kElementShape.size(); ++i) {
      shape_data[i] = kElementShape[i];
    }
    std::memset(output->MutableData(), kOutputSentinel, reference.size());

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(dtype);
    ASSERT_NE(param, nullptr);
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_TensorListStack};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({tensor_list, element_shape}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    EXPECT_EQ(0, std::memcmp(output->MutableData(), reference.data(), reference.size()));
    ReleaseKernel(kernel, {element_shape, output, tensor_list}, ctx);
    UninitDSPRuntime();
  }

  void Reject(TypeId dtype, int num_elements = kTensorNum, TypeId inner_dtype = kTypeUnknown,
              TypeId shape_dtype = kNumberTypeInt32, const std::vector<int> &shape_values = kElementShape,
              const std::vector<int> &output_shape = kOutputShape) {
    InitDSPRuntime();
    ASSERT_NE(allocator_, nullptr);
    auto *tensor_list = new lite::TensorList(std::vector<int>{kTensorNum}, kElementShape, lite::Category::CONST_TENSOR);
    std::vector<std::vector<int>> tensor_shapes(kTensorNum, kElementShape);
    ASSERT_EQ(lite::RET_OK, tensor_list->MallocTensorListData(dtype, tensor_shapes));
    if (inner_dtype != kTypeUnknown) {
      tensor_list->GetTensor(1)->set_data_type(inner_dtype);
    }
    ASSERT_EQ(lite::RET_OK, tensor_list->MallocData(allocator_));
    auto *element_shape =
      new lite::Tensor(shape_dtype, {static_cast<int>(shape_values.size())}, NHWC, lite::Category::CONST_TENSOR);
    auto *output = new lite::Tensor(dtype, output_shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, element_shape->MallocData(allocator_));
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    if (shape_dtype == kNumberTypeInt32) {
      auto *shape_data = reinterpret_cast<int32_t *>(element_shape->MutableData());
      for (size_t i = 0; i < shape_values.size(); ++i) {
        shape_data[i] = shape_values[i];
      }
    }
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(dtype, num_elements);
    ASSERT_NE(param, nullptr);
    const kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_TensorListStack};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    if (creator == nullptr) {
      free(param);
      ReleaseKernel(nullptr, {element_shape, output, tensor_list}, ctx);
      UninitDSPRuntime();
      return;
    }
    auto *kernel = creator({tensor_list, element_shape}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    ReleaseKernel(kernel, {element_shape, output, tensor_list}, ctx);
    UninitDSPRuntime();
  }
};
TEST_F(TestDSP_TensorListStack, Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_TensorListStack, Fp16) { RunCase(kNumberTypeFloat16); }
TEST_F(TestDSP_TensorListStack, I16) { RunCase(kNumberTypeInt16); }
TEST_F(TestDSP_TensorListStack, I32) { RunCase(kNumberTypeInt32); }
TEST_F(TestDSP_TensorListStack, C64) { RunCase(kNumberTypeComplex64); }
TEST_F(TestDSP_TensorListStack, Fp32UnknownElement) { RunCase(kNumberTypeFloat32, 2); }
TEST_F(TestDSP_TensorListStack, Fp32HostElementData) { RunCase(kNumberTypeFloat32, -1, true); }
TEST_F(TestDSP_TensorListStack, NumElementsMismatchRejected) { Reject(kNumberTypeFloat32, kTensorNum - 1); }
TEST_F(TestDSP_TensorListStack, InnerDtypeMismatchRejected) {
  Reject(kNumberTypeFloat32, kTensorNum, kNumberTypeInt32);
}
TEST_F(TestDSP_TensorListStack, ShapeDtypeRejected) {
  Reject(kNumberTypeFloat32, kTensorNum, kTypeUnknown, kNumberTypeFloat32);
}
TEST_F(TestDSP_TensorListStack, ShapeValueMismatchRejected) {
  Reject(kNumberTypeFloat32, kTensorNum, kTypeUnknown, kNumberTypeInt32, {2, 4});
}
TEST_F(TestDSP_TensorListStack, OutputShapeMismatchRejected) {
  Reject(kNumberTypeFloat32, kTensorNum, kTypeUnknown, kNumberTypeInt32, kElementShape, {3, 2, 3});
}
TEST_F(TestDSP_TensorListStack, Int8NotRegistered) { Reject(kNumberTypeInt8); }
}  // namespace mindspore::lite::dsp::test
#endif  // SUPPORT_FT04
