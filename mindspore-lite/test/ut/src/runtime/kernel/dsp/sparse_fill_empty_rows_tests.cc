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
#include <complex>
#include <cstdint>
#include <cstring>
#include <vector>
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/dsp/dsp_subgraph.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int32_t kDenseRows = 8;
constexpr int32_t kRank = 2;
// Two values per row on average; some rows left empty so the fill path is exercised.
constexpr int32_t kInputRows[] = {0, 0, 1, 3, 3, 5};
constexpr int32_t kDefaultValueInt = -7;
constexpr float kDefaultValueFloat = -3.5f;
constexpr int32_t kSecondDim = 4;

// Reference: fill empty rows like the CPU kernel. Coordinates are copied from the actual
// input indices (not a regenerated formula), so a kernel that writes the wrong column is
// caught. Empty rows keep zero coordinates except column 0 = row (memset semantics).
template <typename T>
void RefFillEmptyRows(const std::vector<int32_t> &in_indices, int32_t n, const std::vector<T> &in_values, int32_t rank,
                      int32_t dense_rows, T default_value, std::vector<int32_t> *y_indices, std::vector<T> *y_values,
                      std::vector<uint8_t> *empty_row_indicator, std::vector<int32_t> *reverse_map) {
  std::vector<int32_t> counts(static_cast<size_t>(dense_rows), 0);
  for (int32_t i = 0; i < n; ++i) {
    ++counts[static_cast<size_t>(in_indices[static_cast<size_t>(i) * rank])];
  }
  std::vector<int32_t> prefix(static_cast<size_t>(dense_rows), 0);
  for (int32_t r = 0; r < dense_rows; ++r) {
    int32_t acc = counts[static_cast<size_t>(r)] > 1 ? counts[static_cast<size_t>(r)] : 1;
    if (r > 0) {
      acc += prefix[static_cast<size_t>(r - 1)];
    }
    prefix[static_cast<size_t>(r)] = acc;
  }
  const int32_t out_n = dense_rows > 0 ? prefix[static_cast<size_t>(dense_rows - 1)] : 0;
  y_indices->assign(static_cast<size_t>(out_n) * rank, 0);
  y_values->assign(static_cast<size_t>(out_n), default_value);
  empty_row_indicator->assign(static_cast<size_t>(dense_rows), 0);
  reverse_map->assign(static_cast<size_t>(n), 0);

  std::vector<int32_t> filled(static_cast<size_t>(dense_rows), 0);
  for (int32_t i = 0; i < n; ++i) {
    const int32_t row = in_indices[static_cast<size_t>(i) * rank];
    const int32_t start = row == 0 ? 0 : prefix[static_cast<size_t>(row - 1)];
    const int32_t out_i = start + filled[static_cast<size_t>(row)];
    ++filled[static_cast<size_t>(row)];
    for (int32_t d = 0; d < rank; ++d) {
      (*y_indices)[static_cast<size_t>(out_i) * rank + d] = in_indices[static_cast<size_t>(i) * rank + d];
    }
    (*y_values)[static_cast<size_t>(out_i)] = in_values[i];
    (*reverse_map)[i] = out_i;
  }
  for (int32_t r = 0; r < dense_rows; ++r) {
    (*empty_row_indicator)[static_cast<size_t>(r)] = counts[static_cast<size_t>(r)] == 0 ? 1 : 0;
    if (filled[static_cast<size_t>(r)] == 0) {
      const int32_t start = r == 0 ? 0 : prefix[static_cast<size_t>(r - 1)];
      (*y_indices)[static_cast<size_t>(start) * rank + 0] = r;
    }
  }
}
}  // namespace

class TestDSP_SparseFillEmptyRows : public DSPCommonTest {
 public:
  template <typename T>
  void VerifyOutputs(const std::vector<int32_t> &in_indices, const std::vector<T> &in_values, T fill_value,
                     lite::Tensor *y_indices, lite::Tensor *y_values, lite::Tensor *empty_row,
                     lite::Tensor *reverse_map) {
    const int32_t n = static_cast<int32_t>(in_indices.size() / kRank);
    std::vector<int32_t> ref_idx;
    std::vector<T> ref_val;
    std::vector<uint8_t> ref_empty;
    std::vector<int32_t> ref_rev;
    RefFillEmptyRows(in_indices, n, in_values, kRank, kDenseRows, fill_value, &ref_idx, &ref_val, &ref_empty, &ref_rev);

    const auto &ydim = y_indices->shape();
    ASSERT_EQ(static_cast<size_t>(ydim[0]) * kRank, ref_idx.size());
    const auto *out_idx = reinterpret_cast<const int32_t *>(y_indices->MutableData());
    for (size_t i = 0; i < ref_idx.size(); ++i) {
      EXPECT_EQ(ref_idx[i], out_idx[i]) << "y_indices[" << i << "]";
    }
    const auto *out_val = reinterpret_cast<const T *>(y_values->MutableData());
    for (size_t i = 0; i < ref_val.size(); ++i) {
      EXPECT_EQ(ref_val[i], out_val[i]) << "y_values[" << i << "]";
    }
    const auto *out_empty = reinterpret_cast<const uint8_t *>(empty_row->MutableData());
    for (size_t i = 0; i < ref_empty.size(); ++i) {
      EXPECT_EQ(static_cast<int>(ref_empty[i]), static_cast<int>(out_empty[i])) << "empty_row_indicator[" << i << "]";
    }
    if (reverse_map != nullptr) {
      const auto *out_rev = reinterpret_cast<const int32_t *>(reverse_map->MutableData());
      for (size_t i = 0; i < ref_rev.size(); ++i) {
        EXPECT_EQ(ref_rev[i], out_rev[i]) << "reverse_index_map[" << i << "]";
      }
    }
  }

  // Build a rank-2 sparse tensor with the fixed row pattern and run the DSP kernel.
  // with_reverse_map=false exercises the 3-output (reverse_index_map omitted) branch.
  template <typename T>
  void RunCase(TypeId dtype, T fill_value, bool with_reverse_map = true) {
    InitDSPRuntime();
    const std::vector<int32_t> in_rows(kInputRows, kInputRows + sizeof(kInputRows) / sizeof(kInputRows[0]));
    const int32_t n = static_cast<int32_t>(in_rows.size());

    // Flat [n, kRank] indices. Column 1 varies with the element index so a kernel that
    // copies the wrong column cannot pass; the reference reads these exact values back.
    std::vector<int32_t> idx_data_flat(static_cast<size_t>(n) * kRank, 0);
    for (int32_t i = 0; i < n; ++i) {
      idx_data_flat[static_cast<size_t>(i) * kRank + 0] = in_rows[i];
      idx_data_flat[static_cast<size_t>(i) * kRank + 1] = i % kSecondDim;
    }

    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;

    auto *indices = new lite::Tensor(kNumberTypeInt32, {n, kRank}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, indices->MallocData(allocator_));
    std::copy(idx_data_flat.begin(), idx_data_flat.end(), reinterpret_cast<int32_t *>(indices->MutableData()));
    inputs.push_back(indices);

    auto *values = new lite::Tensor(dtype, {n}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, values->MallocData(allocator_));
    auto *val_data = reinterpret_cast<T *>(values->MutableData());
    for (int32_t i = 0; i < n; ++i) {
      val_data[i] = static_cast<T>(i + 1);
    }
    inputs.push_back(values);

    auto *dense_shape = new lite::Tensor(kNumberTypeInt32, {kRank}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, dense_shape->MallocData(allocator_));
    reinterpret_cast<int32_t *>(dense_shape->MutableData())[0] = kDenseRows;
    reinterpret_cast<int32_t *>(dense_shape->MutableData())[1] = kSecondDim;
    inputs.push_back(dense_shape);

    auto *default_value = new lite::Tensor(dtype, {1}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, default_value->MallocData(allocator_));
    *reinterpret_cast<T *>(default_value->MutableData()) = fill_value;
    inputs.push_back(default_value);

    // Outputs start with placeholder shapes; the kernel derives the real shapes at ReSize.
    auto *y_indices = new lite::Tensor(kNumberTypeInt32, {-1, -1}, NHWC, lite::Category::CONST_TENSOR);
    y_indices->set_allocator(allocator_);
    auto *y_values = new lite::Tensor(dtype, {-1}, NHWC, lite::Category::CONST_TENSOR);
    y_values->set_allocator(allocator_);
    auto *empty_row = new lite::Tensor(kNumberTypeBool, {-1}, NHWC, lite::Category::CONST_TENSOR);
    empty_row->set_allocator(allocator_);
    lite::Tensor *reverse_map = nullptr;
    if (with_reverse_map) {
      reverse_map = new lite::Tensor(kNumberTypeInt32, {-1}, NHWC, lite::Category::CONST_TENSOR);
      reverse_map->set_allocator(allocator_);
    }
    outputs.push_back(y_indices);
    outputs.push_back(y_values);
    outputs.push_back(empty_row);
    if (with_reverse_map) {
      outputs.push_back(reverse_map);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    std::memset(param, 0, sizeof(OpParameter));
    param->type_ = static_cast<int>(schema::PrimitiveType_SparseFillEmptyRows);
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_SparseFillEmptyRows};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel_handle = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel_handle, nullptr);

    ASSERT_EQ(kernel_handle->ReSize(), lite::RET_OK);
    ASSERT_EQ(kernel_handle->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel_handle->PreProcess(), lite::RET_OK);
    ASSERT_EQ(kernel_handle->Run(), lite::RET_OK);

    std::vector<T> in_values(val_data, val_data + n);
    VerifyOutputs<T>(idx_data_flat, in_values, fill_value, y_indices, y_values, empty_row, reverse_map);

    delete kernel_handle;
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

TEST_F(TestDSP_SparseFillEmptyRows, Fp32) { RunCase<float>(kNumberTypeFloat32, kDefaultValueFloat); }
TEST_F(TestDSP_SparseFillEmptyRows, Int32) { RunCase<int32_t>(kNumberTypeInt32, kDefaultValueInt); }
TEST_F(TestDSP_SparseFillEmptyRows, Int16) {
  RunCase<int16_t>(kNumberTypeInt16, static_cast<int16_t>(kDefaultValueInt));
}
TEST_F(TestDSP_SparseFillEmptyRows, Complex64) {
  RunCase<std::complex<float>>(kNumberTypeComplex64, std::complex<float>(kDefaultValueFloat, -kDefaultValueFloat));
}
TEST_F(TestDSP_SparseFillEmptyRows, Fp32ThreeOutputs) {
  // Exercises the 3-output branch (reverse_index_map omitted) in InferShape/Run.
  RunCase<float>(kNumberTypeFloat32, kDefaultValueFloat, false);
}
TEST_F(TestDSP_SparseFillEmptyRows, Fp16) {
  // The op only moves/fills values, so a raw fp16 bit pattern round-trips exactly.
  RunCase<uint16_t>(kNumberTypeFloat16, Fp32ToFp16(kDefaultValueFloat));
}

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
