/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "coder/opcoders/nnacl/fp32/fill_fp32_coder.h"
#include <cmath>
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/parallel.h"

using mindspore::schema::PrimitiveType_Fill;

namespace mindspore::lite::micro::nnacl {
int FillFP32Coder::Prepare(CoderContext *context) {
  fill_struct_.base_.param_ = parameter_;
  // For Fill, the output size depends on the dims input (second input).
  // When dims is a model input (dynamic), output_tensor_->ElementsNum() may
  // not be resolved at codegen time. In that case, we generate code that
  // computes the output size at runtime from the output tensor descriptor.
  int64_t elem_num = output_tensor_->ElementsNum();
  // Fallback to shape product
  if (elem_num <= 0) {
    auto out_shape = output_tensor_->shape();
    elem_num = 1;
    for (size_t i = 0; i < out_shape.size(); ++i) {
      elem_num *= out_shape[i];
    }
  }
  // Second fallback: use first input (value) element count = 1, meaning
  // we fill at least 1 element (the scalar). The actual count is determined
  // at runtime from the resolved output shape.
  if (elem_num <= 0) {
    elem_num = 1;
  }
  fill_struct_.data_size_ = static_cast<int>(elem_num);
  fill_struct_.thread_sz_count_ = MSMIN(thread_num_, fill_struct_.data_size_);
  if (fill_struct_.thread_sz_count_ != 0) {
    fill_struct_.thread_sz_stride_ = UP_DIV(fill_struct_.data_size_, fill_struct_.thread_sz_count_);
  }
  return RET_OK;
}

int FillFP32Coder::DoCode(CoderContext *ctx) {
  Collect(ctx,
          {
            "nnacl_c/base/fill_base.h",
          },
          {
            "fill_base.c",
          });
  nnacl::NNaclFp32Serializer code;
  fill_struct_.src_data_ = static_cast<void *>(input_tensor_);
  fill_struct_.out_ptr_ = static_cast<void *>(output_tensor_);
  int size =
    MSMIN(fill_struct_.thread_sz_stride_, fill_struct_.data_size_ - kDefaultTaskId * fill_struct_.thread_sz_stride_);
  MS_CHECK_FALSE(size <= 0, RET_OK);
  int offset = kDefaultTaskId * fill_struct_.thread_sz_stride_;
  auto input_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(input_tensor_, input_tensor_->IsConst());
  auto output_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(output_tensor_) + "+" + std::to_string(offset);
  switch (input_tensor_->data_type()) {
    case kNumberTypeFloat32:
    case kNumberTypeFloat: {
      std::string val_expr = "*(float *)" + input_str;
      if (!support_parallel_) {
        code.CodeFunction("FillFp32", output_str, size, val_expr);
      } else {
        Collect(ctx, {"wrapper/fp32/fill_fp32_wrapper.h"}, {"fill_fp32_wrapper.c"});
        code.CodeBaseStruct("FillFp32Args", kRunArgs, output_str, size, val_expr);
        code.CodeFunction(kParallelLaunch, "DoFillFp32", kRunArgsAddr, gThreadNum);
      }
      break;
    }
    case kNumberTypeInt32: {
      std::string val_expr = "*(int *)" + input_str;
      if (!support_parallel_) {
        code.CodeFunction("FillInt32", output_str, size, val_expr);
      } else {
        Collect(ctx, {"wrapper/fp32/fill_fp32_wrapper.h"}, {"fill_fp32_wrapper.c"});
        code.CodeBaseStruct("FillInt32Args", kRunArgs, output_str, size, val_expr);
        code.CodeFunction(kParallelLaunch, "DoFillInt32", kRunArgsAddr, gThreadNum);
      }
      break;
    }
    case kNumberTypeBool: {
      std::string val_expr = "*(bool *)" + input_str;
      if (!support_parallel_) {
        code.CodeFunction("FillBool", output_str, size, val_expr);
      } else {
        Collect(ctx, {"wrapper/fp32/fill_fp32_wrapper.h"}, {"fill_fp32_wrapper.c"});
        code.CodeBaseStruct("FillBoolArgs", kRunArgs, output_str, size, val_expr);
        code.CodeFunction(kParallelLaunch, "DoFillBool", kRunArgsAddr, gThreadNum);
      }
      break;
    }
    default:
      MS_LOG(ERROR) << "input_tensor_ data type is invalid";
      return RET_PARAM_INVALID;
  }

  ctx->AppendCode(code.str());
  return RET_OK;
}
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Fill, CPUOpCoderCreator<FillFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Fill, CPUOpCoderCreator<FillFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeBool, PrimitiveType_Fill, CPUOpCoderCreator<FillFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
