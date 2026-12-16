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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <numeric>
#include <string>
#include <vector>
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

namespace mindspore::lite::dsp::test {

namespace {
constexpr float kFp32ErrBound = 1e-4f;
constexpr float kFp16ErrBound = 5e-2f;

struct MulGradCase {
  std::vector<int> x1_shape;
  std::vector<int> x2_shape;
};

struct MulGradRun {
  lite::Tensor *dy{nullptr};
  lite::Tensor *x1{nullptr};
  lite::Tensor *x2{nullptr};
  lite::Tensor *dx1{nullptr};
  lite::Tensor *dx2{nullptr};
  kernel::LiteKernel *kernel{nullptr};
  lite::InnerContext *ctx{nullptr};
  std::vector<float> expected_dx1;
  std::vector<float> expected_dx2;

  void Release() {
    delete kernel;
    delete dy;
    delete x1;
    delete x2;
    delete dx1;
    delete dx2;
    delete ctx;
  }
};

// MulGrad carries no attributes, so the kernel needs nothing beyond the bare OpParameter.
OpParameter *CreateMulGradParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_MulGrad;
  return param;
}

int TotalElements(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), 1, std::multiplies<int>());
}

std::vector<float> MakeValues(size_t count, int modulus, int center, float scale) {
  std::vector<float> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = (static_cast<float>(static_cast<int>(i % modulus)) - static_cast<float>(center)) * scale;
  }
  return values;
}

// Index of a flat output position in a row-major tensor of `shape`, broadcasting a tensor of
// `src_shape` over the leading-1-padded output axes.
size_t BroadcastIndex(size_t flat, const std::vector<int> &shape, const std::vector<int> &src_shape) {
  const size_t rank = shape.size();
  const size_t src_rank = src_shape.size();
  size_t index = 0;
  size_t stride = 1;
  size_t remainder = flat;
  for (size_t k = rank; k > 0; --k) {
    const size_t axis = k - 1;
    const int extent = shape[axis];
    const size_t coord = remainder % static_cast<size_t>(extent);
    remainder /= static_cast<size_t>(extent);
    if (axis + src_rank >= rank) {
      const int src_extent = src_shape[axis + src_rank - rank];
      if (src_extent != 1) {
        index += coord * stride;
      }
      stride *= static_cast<size_t>(src_extent);
    }
  }
  return index;
}

// Broadcast shape of two inputs, aligned on the trailing axis.
std::vector<int> BroadcastShape(const std::vector<int> &lhs, const std::vector<int> &rhs) {
  const size_t rank = std::max(lhs.size(), rhs.size());
  std::vector<int> out(rank, 1);
  for (size_t k = 0; k < rank; ++k) {
    const int a = k + lhs.size() >= rank ? lhs[k + lhs.size() - rank] : 1;
    const int b = k + rhs.size() >= rank ? rhs[k + rhs.size() - rank] : 1;
    out[k] = a == 1 ? b : a;
  }
  return out;
}

// One operand of the reference computation: its flat values and shape.
struct Operand {
  std::vector<float> values;
  std::vector<int> shape;
};

// dx1 = dy * x2 (broadcast x2); dx2 = dy * x1 reduced back to x2's shape, i.e. the axis where x2 is
// broadcast (x2 extent 1, output extent > 1) is summed. This is the shape the CPU kernel reduces
// over (ArithmeticGradMul1L / Mul2L).
void ComputeReference(const Operand &dy, const Operand &x1, const Operand &x2, Operand *dx1, Operand *dx2) {
  const size_t total = dy.values.size();
  dx1->shape = x1.shape;
  dx2->shape = x2.shape;
  dx1->values.assign(x1.values.size(), 0.0f);
  dx2->values.assign(x2.values.size(), 0.0f);
  for (size_t i = 0; i < total; ++i) {
    const size_t i1 = BroadcastIndex(i, dy.shape, x1.shape);
    const size_t i2 = BroadcastIndex(i, dy.shape, x2.shape);
    dx1->values[i1] += dy.values[i] * x2.values[i2];
    dx2->values[i2] += dy.values[i] * x1.values[i1];
  }
}

lite::Tensor *CreateDspTensor(TypeId dtype, const std::vector<int> &shape,
                              const std::shared_ptr<lite::dsp::DSPAllocator> &allocator) {
  auto *tensor = new (std::nothrow) lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
  if (tensor == nullptr) {
    return nullptr;
  }
  tensor->set_allocator(allocator);
  // A successful MallocData can still hand back no address when the device runs out of memory,
  // and the callers write straight through the returned tensor.
  if (tensor->MallocData(allocator) != lite::RET_OK || tensor->MutableData() == nullptr) {
    delete tensor;
    return nullptr;
  }
  return tensor;
}

void StoreFloats(TypeId dtype, void *data, const std::vector<float> &values) {
  if (dtype == kNumberTypeFloat16) {
    auto *out = reinterpret_cast<uint16_t *>(data);
    for (size_t i = 0; i < values.size(); ++i) {
      out[i] = Fp32ToFp16(values[i]);
    }
    return;
  }
  auto *out = reinterpret_cast<float *>(data);
  for (size_t i = 0; i < values.size(); ++i) {
    out[i] = values[i];
  }
}

float LoadFloat(TypeId dtype, const void *data, size_t index) {
  if (dtype == kNumberTypeFloat16) {
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index]);
  }
  return reinterpret_cast<const float *>(data)[index];
}

void CheckOutput(TypeId dtype, const void *data, const std::vector<float> &expected) {
  const float err = dtype == kNumberTypeFloat16 ? kFp16ErrBound : kFp32ErrBound;
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(LoadFloat(dtype, data, i), expected[i], err) << "output[" << i << "]";
  }
}

kernel::KernelKey MulGradKernelKey(TypeId dtype) {
  return {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_MulGrad};
}

lite::Tensor *CreateFilledTensor(TypeId dtype, const std::vector<int> &shape, const std::vector<float> &values,
                                 const std::shared_ptr<lite::dsp::DSPAllocator> &allocator) {
  auto *tensor = CreateDspTensor(dtype, shape, allocator);
  if (tensor == nullptr) {
    return nullptr;
  }
  StoreFloats(dtype, tensor->MutableData(), values);
  return tensor;
}
}  // namespace

class TestDSP_MulGrad : public DSPCommonTest {
 public:
  void RunCase(const MulGradCase &tc, TypeId dtype) {
    InitDSPRuntime();
    MulGradRun run;
    const bool built = BuildRun(tc, dtype, &run);
    ASSERT_TRUE(built);
    CheckOutput(dtype, run.dx1->data(), run.expected_dx1);
    CheckOutput(dtype, run.dx2->data(), run.expected_dx2);
    run.Release();
    UninitDSPRuntime();
  }

  // A contract the scheduler must reject when the kernel is created.
  void ExpectCreateRejected(const MulGradCase &tc, TypeId x2_dtype, const std::vector<int> &dy_shape_override = {},
                            const std::vector<int> &dx1_shape_override = {}) {
    InitDSPRuntime();
    auto *param = CreateMulGradParam();
    ASSERT_NE(param, nullptr);
    const std::vector<int> dy_shape_used =
      dy_shape_override.empty() ? BroadcastShape(tc.x1_shape, tc.x2_shape) : dy_shape_override;
    const std::vector<int> dx1_shape_used = dx1_shape_override.empty() ? tc.x1_shape : dx1_shape_override;
    auto *dy = CreateDspTensor(kNumberTypeFloat32, dy_shape_used, allocator_);
    auto *x1 = CreateDspTensor(kNumberTypeFloat32, tc.x1_shape, allocator_);
    auto *x2 = CreateDspTensor(x2_dtype, tc.x2_shape, allocator_);
    auto *dx1 = CreateDspTensor(kNumberTypeFloat32, dx1_shape_used, allocator_);
    auto *dx2 = CreateDspTensor(kNumberTypeFloat32, tc.x2_shape, allocator_);
    ASSERT_NE(dy, nullptr);
    ASSERT_NE(x1, nullptr);
    ASSERT_NE(x2, nullptr);
    ASSERT_NE(dx1, nullptr);
    ASSERT_NE(dx2, nullptr);

    std::vector<lite::Tensor *> inputs = {dy, x1, x2};
    std::vector<lite::Tensor *> outputs = {dx1, dx2};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto creator = KernelRegistry::GetInstance()->GetCreator(MulGradKernelKey(kNumberTypeFloat32));
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, MulGradKernelKey(kNumberTypeFloat32));
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete dy;
    delete x1;
    delete x2;
    delete dx1;
    delete dx2;
    delete ctx;
    UninitDSPRuntime();
  }

 private:
  bool BuildRun(const MulGradCase &tc, TypeId dtype, MulGradRun *run) {
    const std::vector<int> dy_shape = BroadcastShape(tc.x1_shape, tc.x2_shape);
    const std::vector<float> dy_v = MakeValues(static_cast<size_t>(TotalElements(dy_shape)), 17, 8, 0.25f);
    const std::vector<float> x1_v = MakeValues(static_cast<size_t>(TotalElements(tc.x1_shape)), 11, 5, 0.25f);
    const std::vector<float> x2_v = MakeValues(static_cast<size_t>(TotalElements(tc.x2_shape)), 7, 3, 0.25f);
    run->dy = CreateFilledTensor(dtype, dy_shape, dy_v, allocator_);
    run->x1 = CreateFilledTensor(dtype, tc.x1_shape, x1_v, allocator_);
    run->x2 = CreateFilledTensor(dtype, tc.x2_shape, x2_v, allocator_);
    run->dx1 = CreateDspTensor(dtype, tc.x1_shape, allocator_);
    run->dx2 = CreateDspTensor(dtype, tc.x2_shape, allocator_);
    auto *param = CreateMulGradParam();
    if (param == nullptr || run->dy == nullptr || run->x1 == nullptr || run->x2 == nullptr || run->dx1 == nullptr ||
        run->dx2 == nullptr) {
      delete param;
      run->Release();
      return false;
    }
    std::memset(run->dx1->MutableData(), 0, run->dx1->Size());
    std::memset(run->dx2->MutableData(), 0, run->dx2->Size());
    Operand expected_dx1;
    Operand expected_dx2;
    ComputeReference(Operand{dy_v, dy_shape}, Operand{x1_v, tc.x1_shape}, Operand{x2_v, tc.x2_shape}, &expected_dx1,
                     &expected_dx2);
    run->expected_dx1 = expected_dx1.values;
    run->expected_dx2 = expected_dx2.values;
    run->ctx = new lite::InnerContext;
    if (run->ctx->Init() != lite::RET_OK) {
      delete param;
      run->Release();
      return false;
    }
    auto creator = KernelRegistry::GetInstance()->GetCreator(MulGradKernelKey(dtype));
    if (creator == nullptr) {
      delete param;
      run->Release();
      return false;
    }
    run->kernel = creator({run->dy, run->x1, run->x2}, {run->dx1, run->dx2}, param, run->ctx, MulGradKernelKey(dtype));
    if (run->kernel == nullptr || run->kernel->Prepare() != lite::RET_OK || run->kernel->Run() != lite::RET_OK) {
      run->Release();
      return false;
    }
    return true;
  }
};

TEST_F(TestDSP_MulGrad, Fp32_1D) {
  MulGradCase tc;
  tc.x1_shape = {16};
  tc.x2_shape = {16};
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_MulGrad, Fp16_1D) {
  MulGradCase tc;
  tc.x1_shape = {16};
  tc.x2_shape = {16};
  RunCase(tc, kNumberTypeFloat16);
}

TEST_F(TestDSP_MulGrad, Fp32_2D) {
  MulGradCase tc;
  tc.x1_shape = {4, 8};
  tc.x2_shape = {4, 8};
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_MulGrad, Fp32_BroadcastX2) {
  MulGradCase tc;
  tc.x1_shape = {4, 8};
  tc.x2_shape = {4, 1};
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_MulGrad, Fp32_BroadcastX1) {
  MulGradCase tc;
  tc.x1_shape = {4, 1};
  tc.x2_shape = {4, 8};
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_MulGrad, Fp32_BroadcastRank) {
  MulGradCase tc;
  tc.x1_shape = {8};
  tc.x2_shape = {3, 8};
  RunCase(tc, kNumberTypeFloat32);
}

TEST_F(TestDSP_MulGrad, Fp32_ShapeMismatchRejected) {
  MulGradCase tc;
  tc.x1_shape = {4, 8};
  tc.x2_shape = {4, 8};
  ExpectCreateRejected(tc, kNumberTypeFloat32, {4, 4});
}

TEST_F(TestDSP_MulGrad, DtypeMismatchRejected) {
  MulGradCase tc;
  tc.x1_shape = {4, 8};
  tc.x2_shape = {4, 8};
  ExpectCreateRejected(tc, kNumberTypeFloat16);
}

TEST_F(TestDSP_MulGrad, BroadcastMismatchRejected) {
  MulGradCase tc;
  tc.x1_shape = {4, 8};
  tc.x2_shape = {2, 8};
  // dy takes the larger shape; x1/x2 cannot be broadcast together so the kernel must refuse.
  ExpectCreateRejected(tc, kNumberTypeFloat32, {4, 8});
}

TEST_F(TestDSP_MulGrad, RankTooLargeRejected) {
  MulGradCase tc;
  tc.x1_shape = {2, 1, 1, 1, 1, 1, 1, 1, 2};
  tc.x2_shape = tc.x1_shape;
  // The host wrapper packs at most 8 axes into its dims arrays.
  ExpectCreateRejected(tc, kNumberTypeFloat32, tc.x1_shape);
}

TEST_F(TestDSP_MulGrad, OutputShapeMismatchRejected) {
  MulGradCase tc;
  tc.x1_shape = {4, 8};
  tc.x2_shape = {4, 8};
  // dx1 holds the same element count as x1 but a different shape: the check has to compare shapes,
  // not element counts.
  ExpectCreateRejected(tc, kNumberTypeFloat32, {}, {8, 4});
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
