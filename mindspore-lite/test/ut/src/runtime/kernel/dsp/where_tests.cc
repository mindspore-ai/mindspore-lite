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
#include "nnacl_c/where_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr size_t kComplexComponents = 2;
constexpr int kOutDim0 = 2;
constexpr int kOutDim1 = 3;
constexpr int kOutDim2 = 4;
constexpr size_t kOutCells = kOutDim0 * kOutDim1 * kOutDim2;
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 5e-2f;
constexpr int kNoMismatch = -1;

struct WhereCase {
  TypeId dtype;
  std::vector<int> cond_shape;
  std::vector<int> x_shape;
  std::vector<int> y_shape;
};

OpParameter *CreateParam() {
  auto *param = static_cast<WhereParameter *>(malloc(sizeof(WhereParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(WhereParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_Where;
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

std::vector<int> PadShape(const std::vector<int> &shape, size_t rank) {
  std::vector<int> padded(rank, 1);
  const size_t offset = rank - shape.size();
  for (size_t i = 0; i < shape.size(); ++i) {
    padded[i + offset] = shape[i];
  }
  return padded;
}

void FillStrides(const std::vector<int> &shape, std::vector<size_t> *strides) {
  strides->assign(shape.size(), 1);
  for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
    (*strides)[i] = (*strides)[i + 1] * static_cast<size_t>(shape[static_cast<size_t>(i) + 1]);
  }
}

// Decompose the output linear index in the output shape, then fold each coordinate into the source with a
// broadcast source dimension skipped. This mirrors the armc where test's map_bcast.
size_t MapFlatIndex(const std::vector<int> &src_shape, const std::vector<int> &out_shape,
                    const std::vector<size_t> &src_strides, size_t flat_out) {
  size_t index = 0;
  size_t rest = flat_out;
  for (int dim = static_cast<int>(out_shape.size()) - 1; dim >= 0; --dim) {
    const size_t coord = rest % static_cast<size_t>(out_shape[static_cast<size_t>(dim)]);
    rest /= static_cast<size_t>(out_shape[static_cast<size_t>(dim)]);
    if (src_shape[static_cast<size_t>(dim)] != 1) {
      index += coord * src_strides[static_cast<size_t>(dim)];
    }
  }
  return index;
}

size_t ComponentCount(TypeId dtype) { return dtype == kNumberTypeComplex64 ? kComplexComponents : 1; }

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

void FillData(lite::Tensor *tensor, int seed) {
  const size_t count = static_cast<size_t>(tensor->ElementsNum());
  auto *data = tensor->MutableData();
  for (size_t i = 0; i < count; ++i) {
    const float value = static_cast<float>((static_cast<int>(i) + seed) % 13 - 6);
    switch (tensor->data_type()) {
      case kNumberTypeFloat32:
        reinterpret_cast<float *>(data)[i] = value;
        break;
      case kNumberTypeFloat16:
        reinterpret_cast<uint16_t *>(data)[i] = Fp32ToFp16(value);
        break;
      case kNumberTypeInt16:
        reinterpret_cast<int16_t *>(data)[i] = static_cast<int16_t>(value);
        break;
      case kNumberTypeInt32:
        reinterpret_cast<int32_t *>(data)[i] = static_cast<int32_t>(value);
        break;
      case kNumberTypeComplex64:
        reinterpret_cast<float *>(data)[i * kComplexComponents] = value;
        reinterpret_cast<float *>(data)[i * kComplexComponents + 1] = -value;
        break;
      default:
        ADD_FAILURE() << "unsupported dtype in FillData: " << static_cast<int>(tensor->data_type());
        break;
    }
  }
}

void FillCondition(lite::Tensor *tensor) {
  auto *data = reinterpret_cast<bool *>(tensor->MutableData());
  const size_t count = static_cast<size_t>(tensor->ElementsNum());
  for (size_t i = 0; i < count; ++i) {
    data[i] = (i % 3) == 0;
  }
}

std::vector<float> BuildExpected(const WhereCase &item, const lite::Tensor *condition, const lite::Tensor *x,
                                 const lite::Tensor *y, const std::vector<int> &out_shape) {
  const auto cond_padded = PadShape(item.cond_shape, out_shape.size());
  const auto x_padded = PadShape(item.x_shape, out_shape.size());
  const auto y_padded = PadShape(item.y_shape, out_shape.size());
  std::vector<size_t> cond_strides;
  std::vector<size_t> x_strides;
  std::vector<size_t> y_strides;
  FillStrides(cond_padded, &cond_strides);
  FillStrides(x_padded, &x_strides);
  FillStrides(y_padded, &y_strides);
  const size_t components = ComponentCount(item.dtype);
  std::vector<float> expected(kOutCells * components);
  const bool *cond_data = reinterpret_cast<const bool *>(condition->data());
  const void *x_data = x->data();
  const void *y_data = y->data();
  for (size_t i = 0; i < kOutCells; ++i) {
    const size_t ci = MapFlatIndex(cond_padded, out_shape, cond_strides, i);
    const size_t xi = MapFlatIndex(x_padded, out_shape, x_strides, i);
    const size_t yi = MapFlatIndex(y_padded, out_shape, y_strides, i);
    for (size_t c = 0; c < components; ++c) {
      if (cond_data[ci]) {
        expected[i * components + c] = ComponentAsFloat(x_data, item.dtype, xi, c);
      } else {
        expected[i * components + c] = ComponentAsFloat(y_data, item.dtype, yi, c);
      }
    }
  }
  return expected;
}

int FirstMismatch(const lite::Tensor *output, const std::vector<float> &expected, float tolerance) {
  const size_t components = ComponentCount(output->data_type());
  const void *data = output->data();
  for (size_t i = 0; i < expected.size(); ++i) {
    const size_t cell = i / components;
    const float got = ComponentAsFloat(data, output->data_type(), cell, i % components);
    if (!(std::fabs(got - expected[i]) <= tolerance)) {
      return static_cast<int>(i);
    }
  }
  return kNoMismatch;
}
}  // namespace

class TestDSP_Where : public DSPCommonTest {
 public:
  void RunCase(const WhereCase &item) {
    InitDSPRuntime();
    const std::vector<int> out_shape = {kOutDim0, kOutDim1, kOutDim2};
    auto *condition = MakeTensor(kNumberTypeBool, item.cond_shape, allocator_);
    auto *x = MakeTensor(item.dtype, item.x_shape, allocator_);
    auto *y = MakeTensor(item.dtype, item.y_shape, allocator_);
    auto *output = MakeTensor(item.dtype, out_shape, allocator_);
    ASSERT_NE(condition, nullptr);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(output, nullptr);
    FillCondition(condition);
    FillData(x, 0);
    FillData(y, 7);
    (void)memset(output->MutableData(), 0x3c, static_cast<size_t>(kOutCells) * lite::DataTypeSize(item.dtype));
    const auto expected = BuildExpected(item, condition, x, y, out_shape);

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeBool, NHWC, schema::PrimitiveType_Where};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({condition, x, y}, {output}, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const float tolerance = item.dtype == kNumberTypeFloat16 ? kFp16ErrBound : kFp32ErrBound;
    const int bad = FirstMismatch(output, expected, tolerance);
    ASSERT_EQ(bad, kNoMismatch) << "where mismatch at component " << bad << " dtype=" << static_cast<int>(item.dtype);

    delete kernel;
    delete condition;
    delete x;
    delete y;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }

  void ExpectRejected(const WhereCase &item) {
    InitDSPRuntime();
    const std::vector<int> out_shape = {kOutDim0, kOutDim1, kOutDim2};
    auto *condition = MakeTensor(kNumberTypeBool, item.cond_shape, allocator_);
    auto *x = MakeTensor(item.dtype, item.x_shape, allocator_);
    auto *y = MakeTensor(item.dtype, item.y_shape, allocator_);
    auto *output = MakeTensor(item.dtype, out_shape, allocator_);
    ASSERT_NE(condition, nullptr);
    ASSERT_NE(x, nullptr);
    ASSERT_NE(y, nullptr);
    ASSERT_NE(output, nullptr);

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeBool, NHWC, schema::PrimitiveType_Where};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({condition, x, y}, {output}, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete condition;
    delete x;
    delete y;
    delete output;
    delete ctx;
    UninitDSPRuntime();
  }
};

const std::vector<int> kSameShape = {kOutDim0, kOutDim1, kOutDim2};
const std::vector<int> kCondBroadcast = {kOutDim0, 1, kOutDim2};
const std::vector<int> kInputBroadcast = {1, kOutDim1, kOutDim2};
// Lower-rank shapes that PadShape must left-pad with leading ones: x {3,4} and condition {4} against output
// {2,3,4}. These exercise the offset > 0 branch that same-rank broadcasts never reach.
const std::vector<int> kLowRankInput = {kOutDim1, kOutDim2};
const std::vector<int> kLowRankCond = {kOutDim2};

TEST_F(TestDSP_Where, Fp32_SameShape) { RunCase({kNumberTypeFloat32, kSameShape, kSameShape, kSameShape}); }
TEST_F(TestDSP_Where, Fp16_SameShape) { RunCase({kNumberTypeFloat16, kSameShape, kSameShape, kSameShape}); }
TEST_F(TestDSP_Where, Int16_SameShape) { RunCase({kNumberTypeInt16, kSameShape, kSameShape, kSameShape}); }
TEST_F(TestDSP_Where, Int32_SameShape) { RunCase({kNumberTypeInt32, kSameShape, kSameShape, kSameShape}); }
TEST_F(TestDSP_Where, C64_SameShape) { RunCase({kNumberTypeComplex64, kSameShape, kSameShape, kSameShape}); }
TEST_F(TestDSP_Where, Fp32_InputBroadcast) { RunCase({kNumberTypeFloat32, kSameShape, kInputBroadcast, kSameShape}); }
TEST_F(TestDSP_Where, Fp32_CondBroadcast) { RunCase({kNumberTypeFloat32, kCondBroadcast, kSameShape, kSameShape}); }
TEST_F(TestDSP_Where, Fp32_LowerRankBroadcast) {
  RunCase({kNumberTypeFloat32, kLowRankCond, kLowRankInput, kSameShape});
}
TEST_F(TestDSP_Where, Fp32_InvalidBroadcastFallsBackToCpu) {
  ExpectRejected({kNumberTypeFloat32, {kOutDim0, kOutDim1, 5}, kSameShape, kSameShape});
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
