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
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kDim0 = 16;
constexpr int kDim1 = 8;
constexpr int kNumSegments = 4;
constexpr int kIdsSubDim = 4;
constexpr size_t kComplexComponents = 2;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 5e-2f;
constexpr int kValueModulus = 7;
constexpr int kValueCenter = 3;
constexpr float kDirtyOutputValue = 1000.0f;
constexpr int kInvalidId = kNumSegments;

struct UssCase {
  TypeId dtype;
  std::vector<int> x_shape;
  std::vector<int> ids_shape;
};

OpParameter *CreateParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_UnsortedSegmentSum;
  return param;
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
  const TypeId dtype = tensor->data_type();
  for (size_t i = 0; i < count; ++i) {
    const int value = static_cast<int>(i % kValueModulus) - kValueCenter;
    if (dtype == kNumberTypeFloat32) {
      reinterpret_cast<float *>(data)[i] = static_cast<float>(value);
    } else if (dtype == kNumberTypeFloat16) {
      reinterpret_cast<uint16_t *>(data)[i] = Fp32ToFp16(static_cast<float>(value));
    } else if (dtype == kNumberTypeInt16) {
      reinterpret_cast<int16_t *>(data)[i] = static_cast<int16_t>(value);
    } else if (dtype == kNumberTypeInt32) {
      reinterpret_cast<int32_t *>(data)[i] = value;
    } else {
      reinterpret_cast<float *>(data)[i * kComplexComponents] = static_cast<float>(value);
      reinterpret_cast<float *>(data)[i * kComplexComponents + 1] = -static_cast<float>(value);
    }
  }
}

float ComponentAsFloat(const void *data, TypeId dtype, size_t index, size_t component) {
  switch (dtype) {
    case kNumberTypeFloat32:
      return reinterpret_cast<const float *>(data)[index];
    case kNumberTypeFloat16:
      return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index]);
    case kNumberTypeInt16:
      return static_cast<float>(reinterpret_cast<const int16_t *>(data)[index]);
    case kNumberTypeInt32:
      return static_cast<float>(reinterpret_cast<const int32_t *>(data)[index]);
    case kNumberTypeComplex64:
      return reinterpret_cast<const float *>(data)[index * kComplexComponents + component];
    default:
      ADD_FAILURE() << "unsupported dtype in ComponentAsFloat: " << static_cast<int>(dtype);
      return 0.0f;
  }
}

int FirstMismatch(const lite::Tensor *output, const std::vector<float> &expected, float tolerance) {
  const size_t components = output->data_type() == kNumberTypeComplex64 ? kComplexComponents : 1;
  const void *data = output->data();
  for (size_t i = 0; i < expected.size(); ++i) {
    const float got = ComponentAsFloat(data, output->data_type(), i / components, i % components);
    if (!(std::fabs(got - expected[i]) <= tolerance)) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

std::vector<float> BuildExpected(TypeId dtype, const lite::Tensor *x, const int32_t *ids_data) {
  const size_t components = dtype == kNumberTypeComplex64 ? kComplexComponents : 1;
  std::vector<float> expected(kNumSegments * kDim1 * components, 0.0f);
  const void *x_data = x->data();
  for (int i = 0; i < kDim0; ++i) {
    for (int j = 0; j < kDim1; ++j) {
      for (size_t c = 0; c < components; ++c) {
        const size_t in_cell = static_cast<size_t>(i * kDim1 + j);
        const size_t out_cell = static_cast<size_t>(ids_data[i] * kDim1 + j);
        expected[out_cell * components + c] += ComponentAsFloat(x_data, dtype, in_cell, c);
      }
    }
  }
  return expected;
}

void FillIds(lite::Tensor *ids, int invalid_index) {
  auto *ids_data = reinterpret_cast<int32_t *>(ids->MutableData());
  for (int i = 0; i < kDim0; ++i) {
    ids_data[i] = i % kNumSegments;
  }
  if (invalid_index >= 0) {
    ids_data[invalid_index] = kInvalidId;
  }
}

void InitOutput(lite::Tensor *output, TypeId dtype, bool dirty_output) {
  const size_t count = static_cast<size_t>(kNumSegments * kDim1);
  void *data = output->MutableData();
  if (!dirty_output) {
    std::memset(data, 0, count * lite::DataTypeSize(dtype));
    return;
  }
  for (size_t i = 0; i < count; ++i) {
    switch (dtype) {
      case kNumberTypeFloat32:
        reinterpret_cast<float *>(data)[i] = kDirtyOutputValue;
        break;
      case kNumberTypeFloat16:
        reinterpret_cast<uint16_t *>(data)[i] = Fp32ToFp16(kDirtyOutputValue);
        break;
      case kNumberTypeInt16:
        reinterpret_cast<int16_t *>(data)[i] = static_cast<int16_t>(kDirtyOutputValue);
        break;
      case kNumberTypeInt32:
        reinterpret_cast<int32_t *>(data)[i] = static_cast<int32_t>(kDirtyOutputValue);
        break;
      case kNumberTypeComplex64:
        reinterpret_cast<float *>(data)[i * kComplexComponents] = kDirtyOutputValue;
        reinterpret_cast<float *>(data)[i * kComplexComponents + 1] = kDirtyOutputValue;
        break;
      default:
        break;
    }
  }
}
}  // namespace

class TestDSP_UnsortedSegmentSum : public DSPCommonTest {
 public:
  void RunCase(const UssCase &item, int invalid_index = -1, bool dirty_output = false) {
    InitDSPRuntime();
    auto *x = MakeTensor(item.dtype, item.x_shape, allocator_);
    auto *ids = MakeTensor(kNumberTypeInt32, item.ids_shape, allocator_);
    auto *num_segments = MakeTensor(kNumberTypeInt32, {1}, allocator_);
    auto *output = MakeTensor(item.dtype, {kNumSegments, kDim1}, allocator_);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(ids, nullptr);
    ASSERT_NE(num_segments, nullptr);
    ASSERT_NE(output, nullptr);
    FillData(x);
    FillIds(ids, invalid_index);
    reinterpret_cast<int32_t *>(num_segments->MutableData())[0] = kNumSegments;
    InitOutput(output, item.dtype, dirty_output);
    std::vector<float> expected;
    if (invalid_index < 0) {
      expected = BuildExpected(item.dtype, x, reinterpret_cast<int32_t *>(ids->MutableData()));
    }
    auto *kernel = MakeKernel({x, ids, num_segments}, {output}, item.dtype);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    if (invalid_index >= 0) {
      EXPECT_NE(kernel->Run(), lite::RET_OK);
    } else {
      ASSERT_EQ(kernel->Run(), lite::RET_OK);
      const float tolerance = item.dtype == kNumberTypeFloat16 ? kFp16ErrBound : kFp32ErrBound;
      const int bad = FirstMismatch(output, expected, tolerance);
      ASSERT_EQ(bad, -1) << "mismatch at " << bad;
    }
    delete kernel;
    delete x;
    delete ids;
    delete num_segments;
    delete output;
    delete ctx_;
    UninitDSPRuntime();
  }

  void RunRejectedCase(TypeId ids_dtype, TypeId output_dtype, bool dynamic_shape, bool expect_null) {
    InitDSPRuntime();
    auto *x = MakeTensor(kNumberTypeFloat32, {kDim0, kDim1}, allocator_);
    auto *ids = MakeTensor(ids_dtype, {kDim0}, allocator_);
    auto *num_segments = MakeTensor(kNumberTypeInt32, {1}, allocator_);
    auto *output = MakeTensor(output_dtype, {kNumSegments, kDim1}, allocator_);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(ids, nullptr);
    ASSERT_NE(num_segments, nullptr);
    ASSERT_NE(output, nullptr);
    if (ids_dtype == kNumberTypeInt32) {
      FillIds(ids, -1);
      reinterpret_cast<int32_t *>(num_segments->MutableData())[0] = kNumSegments;
    }
    if (dynamic_shape) {
      output->set_shape({-1, kDim1});
    }
    auto *kernel = MakeKernel({x, ids, num_segments}, {output}, kNumberTypeFloat32);
    if (expect_null) {
      EXPECT_EQ(kernel, nullptr);
    } else {
      ASSERT_NE(kernel, nullptr);
      EXPECT_EQ(kernel->Run(), lite::RET_ERROR);
    }
    delete kernel;
    delete x;
    delete ids;
    delete num_segments;
    delete output;
    delete ctx_;
    UninitDSPRuntime();
  }

 private:
  kernel::LiteKernel *MakeKernel(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                 TypeId dtype) {
    auto *param = CreateParam();
    ctx_ = new lite::InnerContext;
    EXPECT_EQ(lite::RET_OK, ctx_->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_UnsortedSegmentSum};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    EXPECT_NE(creator, nullptr);
    return creator(inputs, outputs, param, ctx_, key);
  }

  lite::InnerContext *ctx_{nullptr};
};

TEST_F(TestDSP_UnsortedSegmentSum, Fp32) { RunCase({kNumberTypeFloat32, {kDim0, kDim1}, {kDim0}}); }
TEST_F(TestDSP_UnsortedSegmentSum, Fp16) { RunCase({kNumberTypeFloat16, {kDim0, kDim1}, {kDim0}}); }
TEST_F(TestDSP_UnsortedSegmentSum, Int16) { RunCase({kNumberTypeInt16, {kDim0, kDim1}, {kDim0}}); }
TEST_F(TestDSP_UnsortedSegmentSum, Int32) { RunCase({kNumberTypeInt32, {kDim0, kDim1}, {kDim0}}); }
TEST_F(TestDSP_UnsortedSegmentSum, C64) { RunCase({kNumberTypeComplex64, {kDim0, kDim1}, {kDim0}}); }
TEST_F(TestDSP_UnsortedSegmentSum, MultiDimIds) {
  RunCase({kNumberTypeFloat32, {kDim0 / kIdsSubDim, kIdsSubDim, kDim1}, {kDim0 / kIdsSubDim, kIdsSubDim}});
}
TEST_F(TestDSP_UnsortedSegmentSum, DirtyOutputIsZeroed) {
  RunCase({kNumberTypeFloat32, {kDim0, kDim1}, {kDim0}}, -1, true);
}
TEST_F(TestDSP_UnsortedSegmentSum, InvalidIdRejected) {
  RunCase({kNumberTypeFloat32, {kDim0, kDim1}, {kDim0}}, 0, true);
}
TEST_F(TestDSP_UnsortedSegmentSum, IdsDtypeMismatchFallsBackToCpu) {
  RunRejectedCase(kNumberTypeFloat32, kNumberTypeFloat32, false, true);
}
TEST_F(TestDSP_UnsortedSegmentSum, DynamicShapeDtypeMismatchRejected) {
  RunRejectedCase(kNumberTypeInt32, kNumberTypeFloat16, true, false);
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
