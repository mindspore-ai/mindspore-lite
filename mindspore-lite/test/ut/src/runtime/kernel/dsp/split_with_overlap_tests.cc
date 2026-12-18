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
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/split_parameter.h"

#ifdef SUPPORT_FT04
#include "src/litert/kernel/dsp/kernel/split_with_overlap.h"

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kRows = 4;
constexpr int kAxisDim = 12;
constexpr int kNumSplit = 3;
constexpr int kSplitDim = 1;
// Non-uniform weights so a ratio-ignoring (equal-split) implementation would fail.
constexpr int kRatio[kNumSplit] = {1, 2, 1};
// Overlapping: slice 1 extends into slice 0 and slice 2.
constexpr int kExtendTop[kNumSplit] = {0, 2, 1};
constexpr int kExtendBottom[kNumSplit] = {1, 1, 0};

OpParameter *CreateParam(int num_split, int split_dim) {
  auto *param = reinterpret_cast<SplitWithOverlapParameter *>(malloc(sizeof(SplitWithOverlapParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(SplitWithOverlapParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_SplitWithOverlap;
  param->num_split_ = num_split;
  param->split_dim_ = split_dim;
  for (int i = 0; i < num_split && i < kNumSplit && i < SPLIT_MAX_SLICE_NUM; ++i) {
    param->ratio_[i] = kRatio[i];
    param->extend_top_[i] = kExtendTop[i];
    param->extend_bottom_[i] = kExtendBottom[i];
  }
  return reinterpret_cast<OpParameter *>(param);
}

void ComputeIndices(int axis_dim, int num_split, const int *ratio, const int *top, const int *bottom,
                    std::vector<int> *starts, std::vector<int> *ends) {
  int total = 0;
  for (int i = 0; i < num_split; ++i) {
    total += ratio[i];
  }
  std::vector<int> borders;
  borders.push_back(0);
  int visited = 0;
  for (int i = 0; i < num_split - 1; ++i) {
    visited += ratio[i];
    borders.push_back((axis_dim * visited + total - 1) / total);
  }
  borders.push_back(axis_dim);
  for (int i = 0; i < num_split; ++i) {
    starts->push_back(borders[i] - top[i]);
    ends->push_back(borders[i + 1] + bottom[i]);
  }
}

void FillInput(void *data, int bytes) {
  auto *p = reinterpret_cast<uint8_t *>(data);
  for (int i = 0; i < bytes; ++i) {
    p[i] = static_cast<uint8_t>((i * 31 + 7) & 0xff);
  }
}
}  // namespace

class TestDSP_SplitWithOverlap : public DSPCommonTest {
 public:
  void RunCase(TypeId dtype) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = CreateParam(kNumSplit, kSplitDim);
    ASSERT_NE(param, nullptr);

    std::vector<int> starts;
    std::vector<int> ends;
    ComputeIndices(kAxisDim, kNumSplit, kRatio, kExtendTop, kExtendBottom, &starts, &ends);

    const size_t elem_size = lite::DataTypeSize(dtype);
    auto *input = new lite::Tensor(dtype, {kRows, kAxisDim}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    FillInput(input->MutableData(), static_cast<int>(kRows * kAxisDim * elem_size));
    inputs.push_back(input);

    for (int i = 0; i < kNumSplit; ++i) {
      const int out_cols = ends[i] - starts[i];
      auto *output = new lite::Tensor(dtype, {kRows, out_cols}, mindspore::NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
      outputs.push_back(output);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SplitWithOverlap};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    for (int i = 0; i < kNumSplit; ++i) {
      const int out_cols = ends[i] - starts[i];
      for (int row = 0; row < kRows; ++row) {
        for (int col = 0; col < out_cols; ++col) {
          const int in_index = row * kAxisDim + starts[i] + col;
          const auto *expected = reinterpret_cast<const uint8_t *>(input->MutableData()) + in_index * elem_size;
          const auto *actual =
            reinterpret_cast<const uint8_t *>(outputs[i]->MutableData()) + (row * out_cols + col) * elem_size;
          EXPECT_EQ(0, std::memcmp(actual, expected, elem_size)) << "split=" << i << " row=" << row << " col=" << col;
        }
      }
    }

    delete kernel;
    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  // Static shape: CheckSpecs rejects at creator. Dynamic shape (-1): creator skips CheckSpecs, Run must reject.
  void ExpectRejected(int num_split, int out_count, bool dynamic_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = CreateParam(num_split, kSplitDim);
    ASSERT_NE(param, nullptr);

    auto *input =
      new lite::Tensor(kNumberTypeFloat32, {kRows, kAxisDim}, mindspore::NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    inputs.push_back(input);
    for (int i = 0; i < out_count; ++i) {
      auto *output =
        new lite::Tensor(kNumberTypeFloat32, {kRows, kAxisDim}, mindspore::NHWC, lite::Category::CONST_TENSOR);
      ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
      if (dynamic_shape) {
        output->set_shape({kRows, -1});
      }
      outputs.push_back(output);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC,
                             schema::PrimitiveType_SplitWithOverlap};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    if (dynamic_shape) {
      ASSERT_NE(kernel, nullptr);
      EXPECT_NE(kernel->Run(), lite::RET_OK);
    } else {
      EXPECT_EQ(kernel, nullptr);
    }

    delete kernel;
    for (auto *t : inputs) {
      delete t;
    }
    for (auto *t : outputs) {
      delete t;
    }
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_SplitWithOverlap, SplitWithOverlap_DynamicShapeOutputCountRejected) {
  ExpectRejected(kNumSplit, 2, true);
}
TEST_F(TestDSP_SplitWithOverlap, SplitWithOverlap_Fp32) { RunCase(kNumberTypeFloat32); }
TEST_F(TestDSP_SplitWithOverlap, SplitWithOverlap_Fp16) { RunCase(kNumberTypeFloat16); }
TEST_F(TestDSP_SplitWithOverlap, SplitWithOverlap_Int16) { RunCase(kNumberTypeInt16); }
TEST_F(TestDSP_SplitWithOverlap, SplitWithOverlap_Int32) { RunCase(kNumberTypeInt32); }
TEST_F(TestDSP_SplitWithOverlap, SplitWithOverlap_C64) { RunCase(kNumberTypeComplex64); }
TEST_F(TestDSP_SplitWithOverlap, SplitWithOverlap_InvalidNumSplit_CreatorRejected) { ExpectRejected(1, 1, false); }

namespace {
Tensor *Issue43807MakeTensor(TypeId dtype, const std::vector<int> &shape) {
  return new Tensor(dtype, shape, NHWC, lite::Category::VAR);
}

template <class T>
T *Issue43807MakeParam(schema::PrimitiveType type) {
  auto *param = reinterpret_cast<T *>(calloc(1, sizeof(T)));
  if (param != nullptr) {
    param->op_parameter_.type_ = type;
  }
  return param;
}

}  // namespace

TEST_F(TestDSP_SplitWithOverlap, ZJ7602_SplitWithOverlapRejectsNegativeExtend) {
  InitDSPRuntime();
  auto *input = Issue43807MakeTensor(kNumberTypeFloat32, {1, 8});
  auto *o1 = Issue43807MakeTensor(kNumberTypeFloat32, {1, 4});
  auto *o2 = Issue43807MakeTensor(kNumberTypeFloat32, {1, 4});
  ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
  ASSERT_EQ(lite::RET_OK, o1->MallocData(allocator_));
  ASSERT_EQ(lite::RET_OK, o2->MallocData(allocator_));
  auto *param = Issue43807MakeParam<SplitWithOverlapParameter>(schema::PrimitiveType_SplitWithOverlap);
  ASSERT_NE(param, nullptr);
  param->num_split_ = 2;
  param->split_dim_ = 1;
  param->ratio_[0] = 1;
  param->ratio_[1] = 1;
  param->extend_top_[0] = -1;
  auto *ctx = new lite::InnerContext;
  auto *kernel = new kernel::SplitWithOverlapDSPKernel(reinterpret_cast<OpParameter *>(param), {input}, {o1, o2}, ctx);
  EXPECT_EQ(lite::RET_ERROR, kernel->Run());
  delete kernel;
  delete input;
  delete o1;
  delete o2;
  delete ctx;
  UninitDSPRuntime();
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
