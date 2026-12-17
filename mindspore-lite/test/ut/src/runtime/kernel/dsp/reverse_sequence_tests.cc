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

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/cpu/nnacl_c/reverse_sequence_parameter.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "ut/src/runtime/kernel/dsp/fp16_utils.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// Two batches of four sequence slices of three units: the first batch turns all four slices, the second only two, so a
// kernel that ignores the lengths or the batch stride cannot come out right.
constexpr int kBatch = 2;
constexpr int kSeq = 4;
constexpr int kInner = 3;
// The values change along every axis, so a slice taken from the wrong position shows up as a value mismatch.
constexpr int kValueCycle = 13;
constexpr int kValueMiddle = 6;
constexpr float kValueStep = 0.5f;
constexpr int kValueStride = 7;
constexpr int kBatchAxis = 0;
constexpr int kSeqAxis = 1;
constexpr std::array<int32_t, kBatch> kLengths = {kSeq, 2};
constexpr float kFp32ErrBound = 1e-6f;
constexpr float kFp16ErrBound = 1e-3f;

float ActivationValue(int64_t index) {
  return static_cast<float>((index * kValueStride) % kValueCycle - kValueMiddle) * kValueStep;
}
}  // namespace

class TestDSP_ReverseSequence : public DSPCommonTest {
 public:
  // One reversal: every element is read against the source the lengths point at — the slice mirrored inside the batch's
  // first `length` slices, or the element itself when it stands behind them.
  void RunCase(TypeId dtype, const std::vector<int> &shape, int batch_axis, int seq_axis,
               const std::vector<int32_t> &lengths, float tolerance) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<ReverseSequenceParameter *>(malloc(sizeof(ReverseSequenceParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(ReverseSequenceParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_ReverseSequence;
    param->batch_axis_ = batch_axis;
    param->seq_axis_ = seq_axis;

    const int64_t length = Elements(shape);
    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    for (int64_t i = 0; i < length; ++i) {
      StoreValue(input, i, dtype, ActivationValue(i));
    }
    inputs.push_back(input);

    auto *seq =
      new lite::Tensor(kNumberTypeInt32, {static_cast<int>(lengths.size())}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, seq->MallocData(allocator_));
    for (size_t i = 0; i < lengths.size(); ++i) {
      reinterpret_cast<int32_t *>(seq->MutableData())[i] = lengths[i];
    }
    inputs.push_back(seq);

    auto *output = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, output->MallocData(allocator_));
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ReverseSequence};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const int64_t batches = shape[batch_axis];
    const int64_t seq_extent = shape[seq_axis];
    int64_t inner = 1;
    for (size_t dim = 0; dim < shape.size(); ++dim) {
      if (dim != static_cast<size_t>(batch_axis) && dim != static_cast<size_t>(seq_axis)) {
        inner *= shape[dim];
      }
    }
    for (int64_t batch = 0; batch < batches; ++batch) {
      const int64_t reversed = lengths[static_cast<size_t>(batch)];
      for (int64_t slice = 0; slice < seq_extent; ++slice) {
        const int64_t mapped = slice < reversed ? reversed - 1 - slice : slice;
        for (int64_t unit = 0; unit < inner; ++unit) {
          const int64_t index = Offset(batch, slice, unit, shape, batch_axis, seq_axis, inner);
          const int64_t source = Offset(batch, mapped, unit, shape, batch_axis, seq_axis, inner);
          const float expected = LoadValue(input, source, dtype);
          const float got = LoadValue(output, index, dtype);
          ASSERT_LE(std::fabs(got - expected), tolerance)
            << "reverse_sequence differs at batch " << batch << ", slice " << slice << ", unit " << unit;
        }
      }
    }

    delete kernel;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  // A description the kernel turns down. The tensors are built as the case names them and never filled beyond the
  // lengths the case asks for: the kernel has to refuse them before it reads them.
  void ExpectRejected(TypeId dtype, const std::vector<int> &shape, int batch_axis, int seq_axis,
                      const std::vector<int32_t> &lengths, TypeId seq_dtype, const std::vector<int> &out_shape) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<ReverseSequenceParameter *>(malloc(sizeof(ReverseSequenceParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(ReverseSequenceParameter));
    param->op_parameter_.type_ = schema::PrimitiveType_ReverseSequence;
    param->batch_axis_ = batch_axis;
    param->seq_axis_ = seq_axis;

    auto *input = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, input->MallocData(allocator_));
    inputs.push_back(input);
    auto *seq = new lite::Tensor(seq_dtype, {static_cast<int>(lengths.size())}, NHWC, lite::Category::CONST_TENSOR);
    ASSERT_EQ(lite::RET_OK, seq->MallocData(allocator_));
    if (seq_dtype == kNumberTypeInt32) {
      for (size_t i = 0; i < lengths.size(); ++i) {
        reinterpret_cast<int32_t *>(seq->MutableData())[i] = lengths[i];
      }
    }
    inputs.push_back(seq);
    outputs.push_back(new lite::Tensor(dtype, out_shape, NHWC, lite::Category::CONST_TENSOR));

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_ReverseSequence};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete ctx;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

 private:
  static int64_t Elements(const std::vector<int> &shape) {
    int64_t elements = 1;
    for (int dim : shape) {
      elements *= dim;
    }
    return elements;
  }

  // The flat index of one element, given the two axes the operator turns on.
  static int64_t Offset(int64_t batch, int64_t slice, int64_t unit, const std::vector<int> &shape, int batch_axis,
                        int seq_axis, int64_t inner) {
    int64_t index = (batch * (shape[seq_axis] * inner)) + (slice * inner) + unit;
    if (batch_axis > seq_axis) {
      // The sequence axis stands in front of the batch one, so the flat order is the other way round.
      index = (slice * (shape[batch_axis] * inner)) + (batch * inner) + unit;
    }
    return index;
  }

  static float LoadValue(const lite::Tensor *tensor, int64_t index, TypeId dtype) {
    switch (dtype) {
      case kNumberTypeFloat32:
        return reinterpret_cast<const float *>(tensor->data())[index];
      case kNumberTypeFloat16:
        return Fp16ToFp32(reinterpret_cast<const uint16_t *>(tensor->data())[index]);
      case kNumberTypeInt32:
        return static_cast<float>(reinterpret_cast<const int32_t *>(tensor->data())[index]);
      default:
        return static_cast<float>(reinterpret_cast<const int16_t *>(tensor->data())[index]);
    }
  }

  static void StoreValue(lite::Tensor *tensor, int64_t index, TypeId dtype, float value) {
    switch (dtype) {
      case kNumberTypeFloat32:
        reinterpret_cast<float *>(tensor->MutableData())[index] = value;
        return;
      case kNumberTypeFloat16:
        reinterpret_cast<uint16_t *>(tensor->MutableData())[index] = Fp32ToFp16(value);
        return;
      case kNumberTypeInt32:
        reinterpret_cast<int32_t *>(tensor->MutableData())[index] = static_cast<int32_t>(value);
        return;
      default:
        reinterpret_cast<int16_t *>(tensor->MutableData())[index] = static_cast<int16_t>(value);
        return;
    }
  }
};

TEST_F(TestDSP_ReverseSequence, Fp32) {
  RunCase(kNumberTypeFloat32, {kBatch, kSeq, kInner}, kBatchAxis, kSeqAxis, {kLengths.begin(), kLengths.end()},
          kFp32ErrBound);
}
TEST_F(TestDSP_ReverseSequence, Fp16) {
  RunCase(kNumberTypeFloat16, {kBatch, kSeq, kInner}, kBatchAxis, kSeqAxis, {kLengths.begin(), kLengths.end()},
          kFp16ErrBound);
}
TEST_F(TestDSP_ReverseSequence, Int32) {
  RunCase(kNumberTypeInt32, {kBatch, kSeq, kInner}, kBatchAxis, kSeqAxis, {kLengths.begin(), kLengths.end()}, 0.0f);
}
// The sequence axis standing in front of the batch one is the other order of the same reversal.
TEST_F(TestDSP_ReverseSequence, Fp32SeqAxisFront) {
  RunCase(kNumberTypeFloat32, {kSeq, kBatch, kInner}, 1, 0, {kLengths.begin(), kLengths.end()}, kFp32ErrBound);
}
// The lengths are read as 32 bit values on the host and copied into the parameter block.
TEST_F(TestDSP_ReverseSequence, SeqLengthsNotInt32IsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kSeq, kInner}, kBatchAxis, kSeqAxis, {kLengths.begin(), kLengths.end()},
                 kNumberTypeFloat16, {kBatch, kSeq, kInner});
}
// One length per batch: a vector of another length would leave batches unturned.
TEST_F(TestDSP_ReverseSequence, SeqCountMismatchIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kSeq, kInner}, kBatchAxis, kSeqAxis, {kSeq}, kNumberTypeInt32,
                 {kBatch, kSeq, kInner});
}
// The two axes have to differ, otherwise the operator is not a reversal of anything.
TEST_F(TestDSP_ReverseSequence, SameAxisIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kSeq, kInner}, kBatchAxis, kBatchAxis, {kLengths.begin(), kLengths.end()},
                 kNumberTypeInt32, {kBatch, kSeq, kInner});
}
// A length past the sequence axis would read past the batch.
TEST_F(TestDSP_ReverseSequence, LengthBeyondSequenceIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kSeq, kInner}, kBatchAxis, kSeqAxis, {kSeq, kSeq + 1}, kNumberTypeInt32,
                 {kBatch, kSeq, kInner});
}
// Reversal keeps the shape.
TEST_F(TestDSP_ReverseSequence, OutputShapeIsRejected) {
  ExpectRejected(kNumberTypeFloat32, {kBatch, kSeq, kInner}, kBatchAxis, kSeqAxis, {kLengths.begin(), kLengths.end()},
                 kNumberTypeInt32, {kBatch, kInner, kSeq});
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
