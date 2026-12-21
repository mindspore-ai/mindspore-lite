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
#include <utility>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/cpu/nnacl_c/arg_min_max_parameter.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kDim0 = 2;
constexpr int kDim1 = 3;
constexpr int kDim2 = 4;
constexpr int kAxis = 1;
constexpr int kAxisLast = 2;
constexpr int kNegativeAxis = -1;
constexpr int kInvalidAxis = 3;
constexpr int kTopKOne = 1;
constexpr int kTopKTwo = 2;
constexpr int kAxisOneExtent = 1;
constexpr int kTooLargeTopK = 4;
constexpr int kValueBase = 1;
constexpr int kParityDivisor = 2;
constexpr int kRankLimitPlusOne = 5;
constexpr int kDynamicDim = -1;
constexpr int kRejectedOutputCount = 3;
constexpr int kTwoOutputs = 2;
constexpr size_t kFirstOutput = 0;
constexpr size_t kSecondOutput = 1;
constexpr float kValueTolerance = 1e-5f;
constexpr int kMinimumValue = 0;
constexpr int32_t kUnwrittenIndex = -1;

enum class OutputMode { kIndices = 0, kValues = 1, kIndicesAndValues = 2 };

int ValueAt(int outer_index, int axis_size, int axis_index, int inner_index) {
  const int spread = ((outer_index + inner_index) % kParityDivisor == 0) ? axis_index : (axis_size - axis_index - 1);
  return kValueBase + spread;
}

int NormalizeAxis(int axis, int rank) { return axis < 0 ? axis + rank : axis; }

void FillInput(lite::Tensor *input, int axis) {
  const auto shape = input->shape();
  const int rank = static_cast<int>(shape.size());
  const int norm_axis = NormalizeAxis(axis, rank);
  const int axis_size = shape[static_cast<size_t>(norm_axis)];
  int inner = 1;
  for (int d = norm_axis + 1; d < rank; ++d) {
    inner *= shape[static_cast<size_t>(d)];
  }
  const int count = static_cast<int>(input->ElementsNum());
  for (int flat = 0; flat < count; ++flat) {
    const int outer_index = flat / (axis_size * inner);
    const int remainder = flat % (axis_size * inner);
    const int axis_index = remainder / inner;
    const int inner_index = remainder % inner;
    const int value = ValueAt(outer_index, axis_size, axis_index, inner_index);
    switch (input->data_type()) {
      case kNumberTypeFloat16:
        reinterpret_cast<uint16_t *>(input->MutableData())[flat] = Fp32ToFp16(static_cast<float>(value));
        break;
      case kNumberTypeInt16:
        reinterpret_cast<int16_t *>(input->MutableData())[flat] = static_cast<int16_t>(value);
        break;
      case kNumberTypeInt32:
        reinterpret_cast<int32_t *>(input->MutableData())[flat] = static_cast<int32_t>(value);
        break;
      default:
        reinterpret_cast<float *>(input->MutableData())[flat] = static_cast<float>(value);
        break;
    }
  }
}

int32_t LoadIndex(const lite::Tensor *output, size_t index) {
  return reinterpret_cast<const int32_t *>(output->data())[index];
}

float LoadValue(const lite::Tensor *output, size_t index) {
  const void *data = output->data();
  switch (output->data_type()) {
    case kNumberTypeFloat16:
      return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index]);
    case kNumberTypeInt16:
      return static_cast<float>(reinterpret_cast<const int16_t *>(data)[index]);
    case kNumberTypeInt32:
      return static_cast<float>(reinterpret_cast<const int32_t *>(data)[index]);
    default:
      return reinterpret_cast<const float *>(data)[index];
  }
}

void BuildReference(const std::vector<int> &shape, int axis, int topk, std::vector<int32_t> *indices,
                    std::vector<float> *values) {
  const int rank = static_cast<int>(shape.size());
  const int norm_axis = NormalizeAxis(axis, rank);
  const int axis_size = shape[static_cast<size_t>(norm_axis)];
  int outer = 1;
  int inner = 1;
  for (int d = 0; d < norm_axis; ++d) {
    outer *= shape[static_cast<size_t>(d)];
  }
  for (int d = norm_axis + 1; d < rank; ++d) {
    inner *= shape[static_cast<size_t>(d)];
  }
  const size_t output_count = static_cast<size_t>(outer) * static_cast<size_t>(topk) * static_cast<size_t>(inner);
  indices->assign(output_count, 0);
  values->assign(output_count, 0.0f);
  for (int i = 0; i < outer; ++i) {
    for (int j = 0; j < inner; ++j) {
      std::vector<std::pair<int, int>> candidates;
      for (int k = 0; k < axis_size; ++k) {
        candidates.emplace_back(ValueAt(i, axis_size, k, j), k);
      }
      std::stable_sort(
        candidates.begin(), candidates.end(),
        [](const std::pair<int, int> &lhs, const std::pair<int, int> &rhs) { return lhs.first > rhs.first; });
      for (int t = 0; t < topk; ++t) {
        const size_t out_index = static_cast<size_t>((i * topk + t) * inner + j);
        (*indices)[out_index] = candidates[static_cast<size_t>(t)].second;
        (*values)[out_index] = static_cast<float>(candidates[static_cast<size_t>(t)].first);
      }
    }
  }
}
}  // namespace

class TestDSP_ArgMaxFusion : public DSPCommonTest {
 public:
  lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape) {
    auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    return tensor;
  }

  ArgMinMaxParameter *CreateParam(int axis, int topk, bool keep_dims, bool out_value, bool select_last_index) {
    auto *param = static_cast<ArgMinMaxParameter *>(malloc(sizeof(ArgMinMaxParameter)));
    if (param == nullptr) {
      return nullptr;
    }
    (void)memset(param, 0, sizeof(ArgMinMaxParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_ArgMaxFusion;
    param->op_parameter_.thread_num_ = 1;
    param->axis_ = axis;
    param->topk_ = topk;
    param->keep_dims_ = keep_dims;
    param->out_value_ = out_value;
    param->select_last_index_ = select_last_index;
    return param;
  }

  std::vector<int> ExpectedShape(const std::vector<int> &input_shape, int axis, int topk, bool keep_dims) {
    const int rank = static_cast<int>(input_shape.size());
    const int norm_axis = NormalizeAxis(axis, rank);
    auto shape = input_shape;
    if (norm_axis < 0 || norm_axis >= rank) {
      return shape;
    }
    if (topk == kTopKOne && !keep_dims) {
      shape.erase(shape.begin() + norm_axis);
    } else {
      shape[static_cast<size_t>(norm_axis)] = topk;
    }
    return shape;
  }

  void CompareIndices(const lite::Tensor *output, const std::vector<int32_t> &expected) {
    ASSERT_EQ(static_cast<size_t>(output->ElementsNum()), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_EQ(LoadIndex(output, i), expected[i]) << "ArgMaxFusion index differs at element " << i;
    }
  }

  void CompareValues(const lite::Tensor *output, const std::vector<float> &expected) {
    ASSERT_EQ(static_cast<size_t>(output->ElementsNum()), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_LE(std::fabs(LoadValue(output, i) - expected[i]), kValueTolerance)
        << "ArgMaxFusion value differs at element " << i;
    }
  }

  void RunCase(TypeId dtype, int axis, int topk, bool keep_dims, OutputMode mode, bool dynamic_first = false,
               const std::vector<int> &input_shape = std::vector<int>{kDim0, kDim1, kDim2}) {
    InitDSPRuntime();
    const auto expected_shape = ExpectedShape(input_shape, axis, topk, keep_dims);
    auto *input = MakeTensor(dtype, input_shape);
    ASSERT_NE(input, nullptr);
    FillInput(input, axis);
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs;
    if (mode == OutputMode::kIndices || mode == OutputMode::kIndicesAndValues) {
      auto *index_output = MakeTensor(kNumberTypeInt32, expected_shape);
      ASSERT_NE(index_output, nullptr);
      outputs.push_back(index_output);
      auto *indices = reinterpret_cast<int32_t *>(outputs[0]->MutableData());
      std::fill_n(indices, static_cast<size_t>(outputs[0]->ElementsNum()), kUnwrittenIndex);
    }
    if (mode == OutputMode::kValues || mode == OutputMode::kIndicesAndValues) {
      auto *value_output = MakeTensor(dtype, expected_shape);
      ASSERT_NE(value_output, nullptr);
      outputs.push_back(value_output);
    }
    if (dynamic_first) {
      auto dynamic_shape = expected_shape;
      dynamic_shape[0] = kDynamicDim;
      outputs[0]->set_shape(dynamic_shape);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam(axis, topk, keep_dims, mode != OutputMode::kIndices, false);
    ASSERT_NE(param, nullptr);
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ArgMaxFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    if (dynamic_first) {
      outputs[0]->set_shape(expected_shape);
    }
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    std::vector<int32_t> expected_indices;
    std::vector<float> expected_values;
    BuildReference(input_shape, axis, topk, &expected_indices, &expected_values);
    if (mode != OutputMode::kValues) {
      CompareIndices(outputs[kFirstOutput], expected_indices);
    }
    if (mode == OutputMode::kValues) {
      CompareValues(outputs[kFirstOutput], expected_values);
    } else if (mode == OutputMode::kIndicesAndValues) {
      CompareValues(outputs[kSecondOutput], expected_values);
    }

    delete kernel;
    delete ctx;
    delete input;
    for (auto *output : outputs) {
      delete output;
    }
    UninitDSPRuntime();
  }

  struct RejectSpec {
    std::vector<int> input_shape = {kDim0, kDim1, kDim2};
    int axis = kAxis;
    int topk = kTopKOne;
    bool keep_dims = false;
    bool out_value = false;
    bool select_last_index = false;
    int output_count = 1;
    TypeId first_dtype = kNumberTypeInt32;
    TypeId second_dtype = kNumberTypeFloat32;
    bool override_shape = false;
    std::vector<int> rejected_shape;
  };

  void ExpectRejected(const RejectSpec &spec) {
    InitDSPRuntime();
    auto *input = MakeTensor(kNumberTypeFloat32, spec.input_shape);
    ASSERT_NE(input, nullptr);
    auto *param = CreateParam(spec.axis, spec.topk, spec.keep_dims, spec.out_value, spec.select_last_index);
    ASSERT_NE(param, nullptr);
    std::vector<int> out_shape =
      spec.override_shape ? spec.rejected_shape : ExpectedShape(spec.input_shape, spec.axis, spec.topk, spec.keep_dims);
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs;
    for (int i = kMinimumValue; i < spec.output_count; ++i) {
      const TypeId dtype = (i == kMinimumValue) ? spec.first_dtype : spec.second_dtype;
      auto *output = MakeTensor(dtype, out_shape);
      ASSERT_NE(output, nullptr);
      outputs.push_back(output);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_ArgMaxFusion};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    delete kernel;
    delete ctx;
    delete input;
    for (auto *output : outputs) {
      delete output;
    }
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_ArgMaxFusion, Fp32) { RunCase(kNumberTypeFloat32, kAxis, kTopKOne, false, OutputMode::kIndices); }
TEST_F(TestDSP_ArgMaxFusion, Fp16) { RunCase(kNumberTypeFloat16, kAxis, kTopKOne, false, OutputMode::kIndices); }
TEST_F(TestDSP_ArgMaxFusion, Int16) { RunCase(kNumberTypeInt16, kAxis, kTopKOne, false, OutputMode::kIndices); }
TEST_F(TestDSP_ArgMaxFusion, Int32) { RunCase(kNumberTypeInt32, kAxis, kTopKOne, false, OutputMode::kIndices); }
TEST_F(TestDSP_ArgMaxFusion, KeepDims) { RunCase(kNumberTypeFloat32, kAxis, kTopKOne, true, OutputMode::kIndices); }
TEST_F(TestDSP_ArgMaxFusion, NegativeAxis) {
  RunCase(kNumberTypeFloat32, kNegativeAxis, kTopKOne, false, OutputMode::kIndices);
}
TEST_F(TestDSP_ArgMaxFusion, TopK) { RunCase(kNumberTypeFloat32, kAxis, kTopKTwo, true, OutputMode::kIndices); }
TEST_F(TestDSP_ArgMaxFusion, SingleValueOutput) {
  RunCase(kNumberTypeFloat32, kAxis, kTopKOne, false, OutputMode::kValues);
}
TEST_F(TestDSP_ArgMaxFusion, Fp16Values) { RunCase(kNumberTypeFloat16, kAxis, kTopKOne, false, OutputMode::kValues); }
TEST_F(TestDSP_ArgMaxFusion, Int16Values) { RunCase(kNumberTypeInt16, kAxis, kTopKOne, false, OutputMode::kValues); }
TEST_F(TestDSP_ArgMaxFusion, Fp16IndicesAndValues) {
  RunCase(kNumberTypeFloat16, kAxis, kTopKOne, false, OutputMode::kIndicesAndValues);
}
TEST_F(TestDSP_ArgMaxFusion, Int16IndicesAndValues) {
  RunCase(kNumberTypeInt16, kAxis, kTopKOne, false, OutputMode::kIndicesAndValues);
}
// An axis of length one makes the two-byte top-k workaround fill the best slice directly.
TEST_F(TestDSP_ArgMaxFusion, Fp16AxisExtentOneIndices) {
  RunCase(kNumberTypeFloat16, kAxis, kTopKOne, false, OutputMode::kIndices, false, {kDim0, kAxisOneExtent, kDim2});
}
TEST_F(TestDSP_ArgMaxFusion, Int16AxisExtentOneIndicesAndValues) {
  RunCase(kNumberTypeInt16, kAxis, kTopKOne, false, OutputMode::kIndicesAndValues, false,
          {kDim0, kAxisOneExtent, kDim2});
}
// Output indices and values: indices int32 with the input dtype values.
TEST_F(TestDSP_ArgMaxFusion, IndicesAndValues) {
  RunCase(kNumberTypeFloat32, kAxisLast, kTopKOne, true, OutputMode::kIndicesAndValues);
}
TEST_F(TestDSP_ArgMaxFusion, TopKIndicesAndValues) {
  RunCase(kNumberTypeFloat32, kAxis, kTopKTwo, true, OutputMode::kIndicesAndValues);
}
// The creator skips CheckSpecs while an output shape still carries -1; Prepare waits for the settled shapes
// and Run re-checks them before the launch.
TEST_F(TestDSP_ArgMaxFusion, DynamicShapeSettlesBeforeRun) {
  RunCase(kNumberTypeFloat32, kAxis, kTopKOne, false, OutputMode::kIndices, true);
}
// The device ABI has no last-index tie break.
TEST_F(TestDSP_ArgMaxFusion, SelectLastIndexIsRejected) {
  RejectSpec spec;
  spec.select_last_index = true;
  ExpectRejected(spec);
}
TEST_F(TestDSP_ArgMaxFusion, AxisOutOfRangeIsRejected) {
  RejectSpec spec;
  spec.axis = kInvalidAxis;
  ExpectRejected(spec);
}
TEST_F(TestDSP_ArgMaxFusion, TopKBeyondAxisIsRejected) {
  RejectSpec spec;
  spec.topk = kTooLargeTopK;
  ExpectRejected(spec);
}
// The device kernels take at most four dimensions.
TEST_F(TestDSP_ArgMaxFusion, RankBeyondDeviceLimitIsRejected) {
  RejectSpec spec;
  spec.input_shape = {kDim0, kDim0, kDim0, kDim0, kRankLimitPlusOne};
  ExpectRejected(spec);
}
TEST_F(TestDSP_ArgMaxFusion, OutputShapeIsRejected) {
  RejectSpec spec;
  spec.override_shape = true;
  spec.rejected_shape = {kDim0, kDim1};
  ExpectRejected(spec);
}
TEST_F(TestDSP_ArgMaxFusion, OutputDtypeIsRejected) {
  RejectSpec spec;
  spec.first_dtype = kNumberTypeFloat32;
  ExpectRejected(spec);
}
TEST_F(TestDSP_ArgMaxFusion, TwoOutputDtypeIsRejected) {
  RejectSpec spec;
  spec.output_count = kTwoOutputs;
  spec.out_value = true;
  spec.second_dtype = kNumberTypeFloat16;
  ExpectRejected(spec);
}
TEST_F(TestDSP_ArgMaxFusion, OutputCountIsRejected) {
  RejectSpec spec;
  spec.output_count = kRejectedOutputCount;
  ExpectRejected(spec);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
