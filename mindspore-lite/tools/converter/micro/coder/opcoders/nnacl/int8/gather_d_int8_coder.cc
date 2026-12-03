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

#include "coder/opcoders/nnacl/int8/gather_d_int8_coder.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "nnacl_c/op_base.h"

using mindspore::schema::PrimitiveType_GatherD;

namespace mindspore::lite::micro::nnacl {

int GatherDInt8Coder::DoCode(CoderContext *context) {
  Tensor *data_tensor = input_tensors_.at(0);
  Tensor *axis_tensor = input_tensors_.at(1);
  Tensor *index_tensor = input_tensors_.at(2);
  Tensor *output_tensor = output_tensors_.at(0);

  auto in_shape = data_tensor->shape();
  auto out_shape = output_tensor->shape();
  int ndim = static_cast<int>(in_shape.size());

  int axis = 0;
  if (axis_tensor != nullptr && axis_tensor->data() != nullptr) {
    axis = *static_cast<const int32_t *>(axis_tensor->data());
  }
  if (axis < 0) axis += ndim;

  std::string in_str = allocator_->GetRuntimeAddr(data_tensor, true);
  std::string out_str = allocator_->GetRuntimeAddr(output_tensor, true);

  Collect(context, {"nnacl_c/base/gather_d_base.h"}, {"gather_d_base.c"});

  // GATHER_D normalizes negative indices in place; indices live in a const weight section,
  // so emit a writable literal copy instead of passing the const tensor directly.
  const size_t index_count = index_tensor->ElementsNum();
  const bool index_is_int64 = index_tensor->data_type() == kNumberTypeInt64;
  const std::string index_type = index_is_int64 ? "int64_t" : "int32_t";

  NNaclInt8Serializer code;
  code << "  {\n"
       << "    " << index_type << " indices_copy[" << index_count << "] = {";
  for (size_t i = 0; i < index_count; i++) {
    if (i > 0) code << ", ";
    if (index_is_int64) {
      code << static_cast<const int64_t *>(index_tensor->data())[i];
    } else {
      code << static_cast<const int32_t *>(index_tensor->data())[i];
    }
  }
  code << "};\n"
       << "    size_t in_shape[] = {";
  for (size_t i = 0; i < in_shape.size(); i++) {
    if (i > 0) code << ", ";
    code << "(size_t)" << in_shape[i];
  }
  code << "};\n"
       << "    size_t out_shape[] = {";
  for (size_t i = 0; i < out_shape.size(); i++) {
    if (i > 0) code << ", ";
    code << "(size_t)" << out_shape[i];
  }
  code << "};\n"
       << "    GATHER_D(int8_t, " << index_type << ", (int8_t *)" << out_str << ", (const int8_t *)" << in_str
       << ", indices_copy, in_shape, " << ndim << ", out_shape, " << out_shape.size() << ", " << (size_t)axis << ");\n"
       << "  }\n";
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_GatherD, CPUOpCoderCreator<GatherDInt8Coder>)

}  // namespace mindspore::lite::micro::nnacl
