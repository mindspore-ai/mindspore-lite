/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "coder/opcoders/nnacl/fp32/reduce_fp32_coder.h"
#include <string>
#include "mindapi/base/types.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"

using mindspore::schema::PrimitiveType_ReduceFusion;
namespace mindspore::lite::micro::nnacl {
int ReduceFP32Coder::Prepare(CoderContext *const context) {
  MS_CHECK_RET_CODE(ReduceBaseCoder::Init(), "init failed");
  MS_CHECK_RET_CODE(ReSize(), "resize failed");
  MS_CHECK_RET_CODE(MallocTmpBuffer(kNumberTypeFloat), "malloc buffer failed");
  return RET_OK;
}

int ReduceFP32Coder::MallocTmpBuffer(mindspore::TypeId type_id) {
  data_buffers_.clear();
  for (auto size : buffer_sizes_) {
    auto *buffer = static_cast<float *>(allocator_->Malloc(type_id, size * lite::DataTypeSize(type_id), kWorkspace));
    MS_CHECK_PTR(buffer);
    data_buffers_.emplace_back(buffer);
  }
  return RET_OK;
}

int ReduceFP32Coder::ReSize() {
  if (input_tensors_.at(0)->data_type() == kNumberTypeFloat32) {
    data_type_ = ::kNumberTypeFloat32;
  } else {
    data_type_ = ::kNumberTypeInt32;
  }
  return ReduceBaseCoder::ReSize();
}

int ReduceFP32Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/reduce_fp32.h",
            "nnacl_c/fp32/arithmetic_fp32.h",
            "nnacl_c/fp32/arithmetic_self_fp32.h",
            "nnacl_c/fp32/exp_fp32.h",
          },
          {
            "reduce_fp32.c",
            "arithmetic_fp32.c",
            "arithmetic_self_fp32.c",
            "exp_fp32.c",
          });

  switch (mode_) {
    case static_cast<int>(schema::ReduceMode_ReduceSum):
      reduce_ = "ReduceSum";
      break;
    case static_cast<int>(schema::ReduceMode_ReduceMean):
      reduce_ = "ReduceMean";
      break;
    case static_cast<int>(schema::ReduceMode_ReduceMax):
      reduce_ = "ReduceMax";
      break;
    case static_cast<int>(schema::ReduceMode_ReduceMin):
      reduce_ = "ReduceMin";
      break;
    case static_cast<int>(schema::ReduceMode_ReduceProd):
      reduce_ = "ReduceProd";
      int_reduce_ = "IntReduceProd";
      break;
    case static_cast<int>(schema::ReduceMode_ReduceSumSquare):
      reduce_ = "ReduceSumSquare";
      break;
    case static_cast<int>(schema::ReduceMode_ReduceL2):
      reduce_ = "ReduceL2Norm";
      break;
    case static_cast<int>(schema::ReduceMode_ReduceL1):
      reduce_ = "ReduceL1";
      break;
    case static_cast<int>(mindspore::ReduceMode::Reduce_Log_Sum):
    case static_cast<int>(mindspore::ReduceMode::Reduce_Log_Sum_Exp):
      reduce_ = "ReduceSum";
      is_log_mode_ = true;
      if (mode_ == static_cast<int>(mindspore::ReduceMode::Reduce_Log_Sum_Exp)) {
        is_exp_log_mode_ = true;
      }
      break;
    default:
      MS_LOG(ERROR) << "Reduce unsupported reduce_ mode: " << mode_;
      return RET_ERROR;
  }
  GenerateCode(context);
  return RET_OK;
}

void ReduceFP32Coder::GenerateCode(CoderContext *const context) {
  NNaclFp32Serializer code;
  int output_count = output_tensor_->ElementsNum();
  std::string src_addr = allocator_->GetRuntimeAddr(input_tensor_);
  std::string dst_addr;
  // For LogSumExp: exp(input) → reduce → log
  // For LogSum: reduce → log
  if (is_exp_log_mode_) {
    // Allocate a temp buffer for exp(input)
    auto *exp_buf = static_cast<float *>(
      allocator_->Malloc(kNumberTypeFloat32, input_tensor_->ElementsNum() * sizeof(float), kWorkspace));
    std::string exp_buf_addr = allocator_->GetRuntimeAddr(exp_buf);
    code << "#define LOGSUMEXP_INPUT_SIZE " << input_tensor_->ElementsNum() << "\n";
    code.CodeFunction("ExpFp32", src_addr, exp_buf_addr, "LOGSUMEXP_INPUT_SIZE");
    src_addr = exp_buf_addr;
  }

  for (int i = 0; i < num_axes_; ++i) {
    if (i != num_axes_ - 1) {
      dst_addr = allocator_->GetRuntimeAddr(data_buffers_.at(i));
    } else {
      dst_addr = allocator_->GetRuntimeAddr(output_tensor_);
    }
    outer_size_ = outer_sizes_.at(i);
    inner_size_ = inner_sizes_.at(i);
    axis_size_ = axis_sizes_.at(i);
    // Only the first reduction consumes the original values. Later axes sum partial squares.
    const std::string &reducer = (i > 0 && reduce_ == "ReduceSumSquare") ? "ReduceSum" : reduce_;
    code.CodeFunction(reducer, outer_size_, inner_size_, axis_size_, src_addr, dst_addr, 0, thread_num_);
    src_addr = dst_addr;
  }

  // Post-reduce ElementLog for LogSum / LogSumExp
  if (is_log_mode_) {
    code << "#define LOG_OUTPUT_SIZE " << output_count << "\n";
    code.CodeFunction("ElementLog", dst_addr, dst_addr, "LOG_OUTPUT_SIZE");
  }
  context->AppendCode(code.str());
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_ReduceFusion, CPUOpCoderCreator<ReduceFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_ReduceFusion, CPUOpCoderCreator<ReduceFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
