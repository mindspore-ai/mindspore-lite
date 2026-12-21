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

#include "coder/opcoders/nnacl/fp32/gather_d_fp32_coder.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/nnacl/gather_d_utils.h"
#include "nnacl_c/op_base.h"

using mindspore::schema::PrimitiveType_GatherD;

namespace mindspore::lite::micro::nnacl {

int GatherDFp32Coder::Prepare(CoderContext *const context) {
  static_cast<void>(context);
  MS_CHECK_TRUE_RET(input_tensors_.size() >= C3NUM, RET_ERROR);
  MS_CHECK_TRUE_RET(!output_tensors_.empty(), RET_ERROR);
  Tensor *data_tensor = input_tensors_.at(0);
  Tensor *axis_tensor = input_tensors_.at(1);
  Tensor *index_tensor = input_tensors_.at(2);
  Tensor *output_tensor = output_tensors_.at(0);
  MS_CHECK_PTR(data_tensor);
  MS_CHECK_PTR(axis_tensor);
  MS_CHECK_PTR(index_tensor);
  MS_CHECK_PTR(output_tensor);
  MS_CHECK_TRUE_MSG(data_tensor->data_type() == kNumberTypeFloat32 && output_tensor->data_type() == kNumberTypeFloat32,
                    RET_ERROR, "GatherDFp32Coder requires float32 data and output tensors");
  MS_CHECK_TRUE_MSG(index_tensor->data_type() == kNumberTypeInt32 || index_tensor->data_type() == kNumberTypeInt64,
                    RET_ERROR, "GatherD index tensor must be int32 or int64");
  const auto &in_shape = data_tensor->shape();
  const auto &out_shape = output_tensor->shape();
  MS_CHECK_TRUE_MSG(!in_shape.empty() && in_shape.size() == out_shape.size() && in_shape.size() <= MAX_SHAPE_SIZE,
                    RET_ERROR, "GatherD invalid input/output rank");
  for (int dim : in_shape) {
    MS_CHECK_TRUE_MSG(dim > 0, RET_ERROR, "GatherD input shape dim must be positive");
  }
  for (int dim : out_shape) {
    MS_CHECK_TRUE_MSG(dim > 0, RET_ERROR, "GatherD output shape dim must be positive");
  }
  const int64_t index_count = index_tensor->ElementsNum();
  MS_CHECK_TRUE_MSG(index_count > 0 && index_count == output_tensor->ElementsNum(), RET_ERROR,
                    "GatherD index tensor element count must match output");
  const size_t elem_size = index_tensor->data_type() == kNumberTypeInt64 ? sizeof(int64_t) : sizeof(int32_t);
  MS_CHECK_TRUE_MSG(static_cast<size_t>(index_count) <= kMaxWorkspaceBytes / elem_size, RET_ERROR,
                    "GatherD index buffer size overflow");
  indices_buf_size_ = static_cast<size_t>(index_count) * elem_size;
  indices_buf_ = allocator_->Malloc(index_tensor->data_type(), indices_buf_size_, kWorkspace);
  MS_CHECK_PTR(indices_buf_);
  return RET_OK;
}

int GatherDFp32Coder::DoCode(CoderContext *context) {
  MS_CHECK_TRUE_RET(input_tensors_.size() >= C3NUM, RET_ERROR);
  MS_CHECK_TRUE_RET(!output_tensors_.empty(), RET_ERROR);
  Tensor *data_tensor = input_tensors_.at(0);
  Tensor *axis_tensor = input_tensors_.at(1);
  Tensor *index_tensor = input_tensors_.at(2);
  Tensor *output_tensor = output_tensors_.at(0);
  MS_CHECK_PTR(data_tensor);
  MS_CHECK_PTR(axis_tensor);
  MS_CHECK_PTR(index_tensor);
  MS_CHECK_PTR(output_tensor);
  MS_CHECK_PTR(indices_buf_);

  auto in_shape = data_tensor->shape();
  auto out_shape = output_tensor->shape();
  int ndim = static_cast<int>(in_shape.size());

  int axis = 0;
  if (ValidateGatherD(axis_tensor, index_tensor, in_shape, out_shape, &axis) != RET_OK) {
    return RET_ERROR;
  }

  std::string in_str = allocator_->GetRuntimeAddr(data_tensor, true);
  std::string index_str = allocator_->GetRuntimeAddr(index_tensor, true);
  std::string out_str = allocator_->GetRuntimeAddr(output_tensor, true);
  std::string indices_buf_str = allocator_->GetRuntimeAddr(indices_buf_, true);
  MS_CHECK_TRUE_MSG(!in_str.empty() && !index_str.empty() && !out_str.empty() && !indices_buf_str.empty(), RET_ERROR,
                    "GatherD runtime address is empty");

  Collect(context, {"nnacl_c/base/gather_d_base.h"}, {"gather_d_base.c"});

  // GATHER_D normalizes negative indices in place; copy indices into a writable workspace
  // buffer before each call so constant weights are not mutated and no
  // unbounded stack array is allocated.
  const bool index_is_int64 = index_tensor->data_type() == kNumberTypeInt64;
  const std::string index_type = index_is_int64 ? "int64_t" : "int32_t";

  NNaclFp32Serializer code;
  code << "  {\n"
       << "    " << index_type << " *indices_copy = (" << index_type << " *)" << indices_buf_str << ";\n"
       << "    memcpy(indices_copy, " << index_str << ", " << indices_buf_size_ << ");\n"
       << "    size_t in_shape[] = {";
  for (size_t i = 0; i < in_shape.size(); i++) {
    if (i > 0) {
      code << ", ";
    }
    code << "(size_t)" << in_shape[i];
  }
  code << "};\n"
       << "    size_t out_shape[] = {";
  for (size_t i = 0; i < out_shape.size(); i++) {
    if (i > 0) {
      code << ", ";
    }
    code << "(size_t)" << out_shape[i];
  }
  code << "};\n"
       << "    GATHER_D(float, " << index_type << ", (float *)" << out_str << ", (const float *)" << in_str
       << ", indices_copy, in_shape, " << ndim << ", out_shape, " << out_shape.size() << ", " << (size_t)axis << ");\n"
       << "  }\n";
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_GatherD, CPUOpCoderCreator<GatherDFp32Coder>)

}  // namespace mindspore::lite::micro::nnacl
