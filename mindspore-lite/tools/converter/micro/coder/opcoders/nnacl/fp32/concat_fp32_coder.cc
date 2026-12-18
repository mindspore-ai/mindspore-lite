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
#include "coder/opcoders/nnacl/fp32/concat_fp32_coder.h"
#include <algorithm>
#include <string>
#include <vector>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"
#include "coder/config.h"

using mindspore::schema::PrimitiveType_Concat;

namespace mindspore::lite::micro::nnacl {
int ConcatFP32Coder::Prepare(CoderContext *const context) {
  concat_param_ = reinterpret_cast<ConcatParameter *>(parameter_);
  return ReSize();
}

int ConcatFP32Coder::ReSize() {
  axis_ = concat_param_->axis_ >= 0 ? concat_param_->axis_
                                    : static_cast<int>(input_tensor_->shape().size()) + concat_param_->axis_;
  return RET_OK;
}

bool ConcatFP32Coder::judgeMemcpyMode() {
  // A contiguous copy is correct only if there is a single outer block.
  const auto &shape = input_tensors_.front()->shape();
  return axis_ >= 0 && static_cast<size_t>(axis_) < shape.size() &&
         std::all_of(shape.begin(), shape.begin() + axis_, [](int dim) { return dim == 1; });
}

int ConcatFP32Coder::CodeMemcpyMode(CoderContext *const context) {
  NNaclFp32Serializer code;
  size_t input_num = input_tensors_.size();
  std::string output_data = MemoryAllocator::GetInstance()->GetRuntimeAddr(output_tensor_, true);
  size_t output_offset = 0;
  for (size_t i = 0; i < input_num; ++i) {
    std::string in_data = MemoryAllocator::GetInstance()->GetRuntimeAddr(input_tensors_.at(i), true);
    const size_t bytes = input_tensors_.at(i)->Size();
    MS_CHECK_TRUE_MSG(output_offset <= output_tensor_->Size() && bytes <= output_tensor_->Size() - output_offset,
                      RET_ERROR, "Concat shape exceeds output size.");
    code << "    memcpy((unsigned char *)(" << output_data << ") + " << output_offset << ", " << in_data << ", "
         << bytes << ");\n";
    output_offset += bytes;
  }
  context->AppendCode(code.str());
  return RET_OK;
}

int ConcatFP32Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/base/concat_base.h",
          },
          {
            "concat_base.c",
          });

  size_t input_num = input_tensors_.size();
  if (Configurator::GetInstance()->micro_minimal() && judgeMemcpyMode()) {
    CodeMemcpyMode(context);
    return RET_OK;
  }

  NNaclFp32Serializer code;
  code << "\t\tvoid *inputs_addr[] = {";
  for (size_t i = 0; i < input_num; ++i) {
    if (input_tensors_.at(i)->IsConst()) {
      code << allocator_->GetRuntimeAddr(input_tensors_.at(i), true) << ", ";
    } else {
      code << allocator_->GetRuntimeAddr(input_tensors_.at(i)) << ", ";
    }
  }
  code << "};\n";

  size_t i;
  for (i = 0; i < input_num; ++i) {
    code << "\t\tint shape_" << i << "[] = {";
    for (const auto &shape : input_tensors_.at(i)->shape()) {
      code << shape << ", ";
    }
    code << "};\n";
  }

  code << "\t\tint shape_" << i << "[] = {";
  for (const auto &shape : output_tensor_->shape()) {
    code << shape << ", ";
  }
  code << "};\n";

  code << "\t\tint *inputs_output_shape[] = {";
  for (i = 0; i <= input_num; ++i) {
    code << "shape_" << i << ", ";
  }
  code << "};\n";
  if (!support_parallel_) {
    if (Configurator::GetInstance()->micro_minimal()) {
      int before_axis_size = 1;
      for (int dim = 0; dim < axis_; ++dim) {
        before_axis_size *= input_tensors_.at(0)->shape()[dim];
      }
      int after_axis_size = sizeof(float);
      for (size_t dim = axis_ + 1; dim < input_tensors_.at(0)->shape().size(); ++dim) {
        after_axis_size *= input_tensors_.at(0)->shape()[dim];
      }
      code.CodeFunction("ConcatLowMemory", "inputs_addr", input_num, axis_, "inputs_output_shape", output_tensor_,
                        before_axis_size, after_axis_size);
    } else {
      code.CodeFunction("Concat", "inputs_addr", input_num, axis_, "inputs_output_shape",
                        output_tensor_->shape().size(), output_tensor_, 0, 1, sizeof(float));
    }
  } else {
    Collect(context, {"wrapper/fp32/concat_fp32_wrapper.h"}, {"concat_fp32_wrapper.c"});
    code.CodeBaseStruct("ConcatFp32Args", kRunArgs, "inputs_addr", input_num, axis_, "inputs_output_shape",
                        output_tensor_->shape().size(), output_tensor_, gThreadNum, sizeof(float));
    code.CodeFunction(kParallelLaunch, "DoConcatRun", kRunArgsAddr, gThreadNum);
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Concat, CPUOpCoderCreator<ConcatFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Concat, CPUOpCoderCreator<ConcatFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
