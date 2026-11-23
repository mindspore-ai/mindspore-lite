/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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
#include "coder/opcoders/nnacl/fp32/shape_fp32_coder.h"
#include <string>
#include <vector>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "nnacl_c/shape_parameter.h"

using mindspore::schema::PrimitiveType_Shape;

namespace mindspore::lite::micro::nnacl {
int ShapeFP32Coder::DoCode(CoderContext *const context) {
  std::string output_str = allocator_->GetRuntimeAddr(output_tensor_);
  NNaclFp32Serializer code;
  MS_LOG(WARNING)
    << "The shape op can be fused and optimized by configuring the 'inputShape' parameter of the converter tool.";

  // Read optional ONNX start/end attrs; default to full shape (backward compatible).
  int64_t start_attr = 0;
  int64_t end_attr = 0;
  bool has_end = false;
  if (parameter_ != nullptr) {
    ShapeParameter *shape_param = reinterpret_cast<ShapeParameter *>(parameter_);
    start_attr = shape_param->start_;
    end_attr = shape_param->end_;
    has_end = shape_param->has_end_;
  }

  const auto &in_shape = input_tensors_.at(0)->shape();
  int rank = static_cast<int>(in_shape.size());
  int start = static_cast<int>(start_attr);
  int end = static_cast<int>(end_attr);
  if (start < 0) {
    start += rank;
    if (start < 0) {
      start = 0;
    }
  }
  if (start > rank) {
    start = rank;
  }
  int effective_end;
  if (has_end) {
    effective_end = end;
    if (effective_end < 0) {
      effective_end += rank;
      if (effective_end < 0) {
        effective_end = 0;
      }
    }
    if (effective_end > rank) {
      effective_end = rank;
    }
  } else {
    effective_end = rank;
  }
  int len = (effective_end > start) ? (effective_end - start) : 0;

  code << "  {\n";
  for (int i = 0; i < len; ++i) {
    code << "    (" << output_str << ")[" << i << "] = " << in_shape[start + i] << ";\n";
  }
  code << "  }\n";

  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Shape, CPUOpCoderCreator<ShapeFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Shape, CPUOpCoderCreator<ShapeFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeBool, PrimitiveType_Shape, CPUOpCoderCreator<ShapeFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Shape, CPUOpCoderCreator<ShapeFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeUInt8, PrimitiveType_Shape, CPUOpCoderCreator<ShapeFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt64, PrimitiveType_Shape, CPUOpCoderCreator<ShapeFP32Coder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat16, PrimitiveType_Shape, CPUOpCoderCreator<ShapeFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
