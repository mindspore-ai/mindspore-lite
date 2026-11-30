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
#include "nnacl_c/op_base.h"

using mindspore::schema::PrimitiveType_GatherD;

namespace mindspore::lite::micro::nnacl {

int GatherDFp32Coder::DoCode(CoderContext *context) {
  Tensor *input_tensor = input_tensors_.at(0);  // data
  Tensor *axis_tensor = input_tensors_.at(1);   // axis scalar (from converter "dims" attr)
  Tensor *index_tensor = input_tensors_.at(2);  // actual indices
  Tensor *output_tensor = output_tensors_.at(0);

  auto in_shape = input_tensor->shape();
  auto out_shape = output_tensor->shape();
  int ndim = static_cast<int>(in_shape.size());

  // axis from the scalar input tensor
  int axis = 0;
  if (axis_tensor != nullptr && axis_tensor->data() != nullptr) {
    axis = *static_cast<const int32_t *>(axis_tensor->data());
  }
  if (axis < 0) axis += ndim;

  // Compute outer/inner sizes
  int outer = 1;
  for (int i = 0; i < axis; i++) outer *= in_shape[i];
  int input_axis_size = in_shape[axis];
  int indices_size = out_shape[axis];
  int inner = 1;
  for (int i = axis + 1; i < ndim; i++) inner *= in_shape[i];

  std::string input_str = allocator_->GetRuntimeAddr(input_tensor, true);
  std::string output_str = allocator_->GetRuntimeAddr(output_tensor, true);

  NNaclFp32Serializer code;
  code << "#define GATHERD_AXIS " << axis << "\n"
       << "#define GATHERD_OUTER " << outer << "\n"
       << "#define GATHERD_INNER " << inner << "\n"
       << "#define GATHERD_AXIS_SIZE " << input_axis_size << "\n"
       << "#define GATHERD_INDICES_SIZE " << indices_size << "\n";

  // GatherD index: read from runtime addr (weight or input).
  // If data looks corrupt (GatherD empty schema leaks axis into weight),
  // we rely on shape inference for axis (already done above).
  std::string index_str = allocator_->GetRuntimeAddr(index_tensor, true);

  // Self-contained triple loop — no nnacl dependency
  code << "  {\n"
       << "    const float *in = (const float *)" << input_str << ";\n"
       << "    const int *idx = (const int *)" << index_str << ";\n"
       << "    float *out = (float *)" << output_str << ";\n"
       << "    for (int o = 0; o < GATHERD_OUTER; o++) {\n"
       << "      for (int j = 0; j < GATHERD_INDICES_SIZE; j++) {\n"
       << "        int src_idx = idx[o * GATHERD_INDICES_SIZE + j];\n"
       << "        const float *src = in + (o * GATHERD_AXIS_SIZE + src_idx) * GATHERD_INNER;\n"
       << "        float *dst = out + (o * GATHERD_INDICES_SIZE + j) * GATHERD_INNER;\n"
       << "        for (int k = 0; k < GATHERD_INNER; k++) {\n"
       << "          dst[k] = src[k];\n"
       << "        }\n"
       << "      }\n"
       << "    }\n"
       << "  }\n";
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_GatherD, CPUOpCoderCreator<GatherDFp32Coder>)

}  // namespace mindspore::lite::micro::nnacl
