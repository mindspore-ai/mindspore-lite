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

#include "coder/opcoders/nnacl/fp32/reverse_sequence_fp32_coder.h"
#include <vector>
#include <string>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"

static void ConvertAxisToPositive(const std::vector<int> shape, int *axis) {
  if (axis != nullptr && *axis < 0) {
    *axis += static_cast<int>(shape.size());
  }
}

static int CalcCountPreAxis(const std::vector<int> shape, int axis) {
  int count = 1;
  for (int i = 0; i < axis; ++i) {
    count *= shape.at(i);
  }
  return count;
}

static int CalcCountAfterAxis(const std::vector<int> shape, int axis) {
  int count = 1;
  for (int i = axis + 1; i < static_cast<int>(shape.size()); ++i) {
    count *= static_cast<int>(shape.at(i));
  }
  return count;
}

using mindspore::schema::PrimitiveType_ReverseSequence;
namespace mindspore::lite::micro::nnacl {
int ReverseSequenceFP32Coder::Prepare(CoderContext *const context) {
  this->reverse_sequence_param_ = reinterpret_cast<ReverseSequenceParameter *>(parameter_);
  MS_CHECK_PTR(reverse_sequence_param_);
  Tensor *input0 = input_tensors_.at(0);
  Tensor *output = output_tensors_.at(0);
  ConvertAxisToPositive(input0->shape(), &(this->reverse_sequence_param_->batch_axis_));
  ConvertAxisToPositive(input0->shape(), &(this->reverse_sequence_param_->seq_axis_));
  this->reverse_sequence_param_->ndim_ = static_cast<int>(input0->shape().size());
  MS_CHECK_TRUE_RET(this->reverse_sequence_param_->ndim_ > 0 && this->reverse_sequence_param_->ndim_ <= DIMENSION_5D,
                    RET_ERROR);
  MS_CHECK_TRUE_RET(this->reverse_sequence_param_->batch_axis_ >= 0 &&
                      this->reverse_sequence_param_->batch_axis_ < this->reverse_sequence_param_->ndim_ &&
                      this->reverse_sequence_param_->seq_axis_ >= 0 &&
                      this->reverse_sequence_param_->seq_axis_ < this->reverse_sequence_param_->ndim_,
                    RET_ERROR);
  for (int i = 0; i < this->reverse_sequence_param_->ndim_; i++) {
    this->reverse_sequence_param_->input_shape0_[i] = input0->DimensionSize(i);
    this->reverse_sequence_param_->output_shape_[i] = output->DimensionSize(i);
  }
  ComputeStrides(this->reverse_sequence_param_->input_shape0_, this->reverse_sequence_param_->input_stride_,
                 this->reverse_sequence_param_->ndim_);
  ComputeStrides(this->reverse_sequence_param_->output_shape_, this->reverse_sequence_param_->output_stride_,
                 this->reverse_sequence_param_->ndim_);
  int less_axis = MSMIN(this->reverse_sequence_param_->batch_axis_, this->reverse_sequence_param_->seq_axis_);
  int greater_axis = MSMAX(this->reverse_sequence_param_->batch_axis_, this->reverse_sequence_param_->seq_axis_);
  this->reverse_sequence_param_->outer_count_ = CalcCountPreAxis(input0->shape(), less_axis);
  this->reverse_sequence_param_->outer_stride_ =
    input0->DimensionSize(less_axis) * CalcCountAfterAxis(input0->shape(), less_axis);
  this->reverse_sequence_param_->inner_count_ = 1;
  this->reverse_sequence_param_->is_seq_length_int32_ = true;
  for (int i = less_axis + 1; i < greater_axis; ++i) {
    this->reverse_sequence_param_->inner_count_ *= input0->DimensionSize(i);
  }
  this->reverse_sequence_param_->inner_stride_ =
    input0->DimensionSize(greater_axis) * CalcCountPreAxis(input0->shape(), greater_axis);
  this->reverse_sequence_param_->copy_byte_size_ = sizeof(float) * CalcCountAfterAxis(input0->shape(), greater_axis);
  this->reverse_sequence_param_->total_data_size_ = static_cast<size_t>(input0->Size());
  return RET_OK;
}

int ReverseSequenceFP32Coder::DoCode(CoderContext *const context) {
  Tensor *input_data = input_tensors_.at(0);
  Tensor *input_seq_len = input_tensors_.at(1);
  Collect(context,
          {
            "nnacl_c/fp32/reverse_sequence_fp32.h",
          },
          {
            "reverse_sequence_fp32.c",
          });
  NNaclFp32Serializer code;
  std::string param_name = "reverse_sequence_parameter";
  code.CodeStruct(param_name, *this->reverse_sequence_param_);
  std::string input0_data = MemoryAllocator::GetInstance()->GetRuntimeAddr(input_data, true);
  std::string input1_data = MemoryAllocator::GetInstance()->GetRuntimeAddr(input_seq_len, true);
  code.CodeFunction("ReverseSequence", input0_data, input1_data, output_tensor_, "&reverse_sequence_parameter");
  context->AppendCode(code.str());
  return RET_OK;
}
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_ReverseSequence,
                   CPUOpCoderCreator<ReverseSequenceFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
