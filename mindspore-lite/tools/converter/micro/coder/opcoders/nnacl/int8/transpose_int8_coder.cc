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

#include "coder/opcoders/nnacl/int8/transpose_int8_coder.h"
#include "include/errorcode.h"
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/utils/common.h"
#include "coder/utils/coder_utils.h"
#include "tools/converter/micro/coder/config.h"

using mindspore::schema::PrimitiveType_Transpose;

namespace mindspore::lite::micro::nnacl {
int TransposeInt8Coder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(input_tensors_.size() == DIMENSION_2D && output_tensors_.size() == 1, RET_ERROR,
                    "TransposeInt8Coder requires data, perm and one output.");
  const auto *in_tensor = input_tensors_.front();
  const auto *out_tensor = output_tensors_.front();
  MS_CHECK_TRUE_MSG(in_tensor != nullptr && out_tensor != nullptr && in_tensor->data_type() == kNumberTypeInt8 &&
                      out_tensor->data_type() == kNumberTypeInt8,
                    RET_NOT_SUPPORT, "TransposeInt8Coder requires INT8 input and output.");
  // Transpose only reorders INT8 bytes and does not apply a quantization transform.
  // Format-adapter nodes may not carry finalized quantization metadata yet; the
  // quantization contract is validated by the producer/consumer quantized ops.
  auto in_shape = in_tensor->shape();
  auto out_shape = out_tensor->shape();
  MS_CHECK_TRUE_MSG(!in_shape.empty() && in_shape.size() <= MAX_SHAPE_SIZE && in_shape.size() == out_shape.size(),
                    RET_NOT_SUPPORT, "TransposeInt8Coder requires equal ranks within MAX_SHAPE_SIZE.");
  param_ = reinterpret_cast<TransposeParameter *>(parameter_);
  MS_CHECK_TRUE_MSG(param_ != nullptr, RET_NULL_PTR, "TransposeInt8Coder parameter is nullptr.");
  param_->data_num_ = in_tensor->ElementsNum();

  auto perm_tensor = input_tensors_.at(1);
  MS_CHECK_TRUE_MSG(perm_tensor != nullptr && perm_tensor->data_type() == kNumberTypeInt32 &&
                      perm_tensor->data() != nullptr && perm_tensor->ElementsNum() == static_cast<int>(in_shape.size()),
                    RET_NOT_SUPPORT, "TransposeInt8Coder requires a constant full-rank INT32 permutation.");
  const int *perm_data = reinterpret_cast<const int *>(perm_tensor->data());
  param_->num_axes_ = perm_tensor->ElementsNum();
  MS_CHECK_TRUE_MSG(param_->num_axes_ > 0 && param_->num_axes_ <= MAX_TRANSPOSE_DIM_SIZE, RET_ERROR,
                    "perm elements num is invalid.");
  std::vector<bool> visited(static_cast<size_t>(param_->num_axes_), false);
  for (int i = 0; i < param_->num_axes_; ++i) {
    const int axis = perm_data[i];
    MS_CHECK_TRUE_MSG(axis >= 0 && axis < param_->num_axes_ && !visited.at(static_cast<size_t>(axis)), RET_ERROR,
                      "TransposeInt8Coder permutation is invalid.");
    visited.at(static_cast<size_t>(axis)) = true;
    MS_CHECK_TRUE_MSG(out_shape.at(static_cast<size_t>(i)) == in_shape.at(static_cast<size_t>(axis)), RET_ERROR,
                      "TransposeInt8Coder output shape does not match permutation.");
    param_->perm_[i] = axis;
  }
  param_->strides_[param_->num_axes_ - 1] = 1;
  param_->out_strides_[param_->num_axes_ - 1] = 1;
  for (int i = param_->num_axes_ - kTwo; i >= 0; i--) {
    param_->strides_[i] = in_shape.at(i + 1) * param_->strides_[i + 1];
    param_->out_strides_[i] = out_shape.at(i + 1) * param_->out_strides_[i + 1];
  }
  return RET_OK;
}

int TransposeInt8Coder::DoCode(CoderContext *const context) {
  // A training plan or another consumer may require a separate output buffer.
  if (!Configurator::GetInstance()->dynamic_shape() && CanSkipTranspose(input_tensors_, output_tensors_.front())) {
    const auto src = allocator_->GetRuntimeAddr(input_tensors_.front());
    const auto dst = allocator_->GetRuntimeAddr(output_tensors_.front());
    MS_CHECK_TRUE_MSG(!src.empty() && !dst.empty(), RET_ERROR, "Missing transpose address.");
    if (src == dst) {
      context->AppendCode("");
    } else {
      context->AppendCode("memmove(" + dst + ", " + src + ", " + std::to_string(input_tensors_.front()->Size()) +
                          ");\n");
    }
    return RET_OK;
  }
  Collect(context, {"nnacl_c/int8/pack_int8.h", "nnacl_c/int8/transpose_int8.h"}, {"pack_int8.c", "transpose_int8.c"});

  NNaclInt8Serializer code;
  auto out_shape = output_tensors_[0]->shape();
  if (param_->num_axes_ == DIMENSION_4D && param_->perm_[0] == 0 && param_->perm_[1] == kTwo &&
      param_->perm_[kTwo] == kThree && param_->perm_[kThree] == 1) {
    code.CodeFunction("PackNCHWToNHWCInt8", input_tensors_[0], output_tensors_[0], out_shape[0],
                      out_shape[1] * out_shape[kTwo], out_shape[kThree]);
  } else if (param_->num_axes_ == DIMENSION_4D && param_->perm_[0] == 0 && param_->perm_[1] == kThree &&
             param_->perm_[kTwo] == 1 && param_->perm_[kThree] == kTwo) {
    code.CodeFunction("PackNHWCToNCHWInt8", input_tensors_[0], output_tensors_[0], out_shape[0],
                      out_shape[kTwo] * out_shape[kThree], out_shape[1]);
  } else {
    code << "int out_shape[" << param_->num_axes_ << "] = {";
    for (int i = 0; i < param_->num_axes_; i++) {
      code << out_shape[i] << ",";
    }
    code << "};\n";

    code.CodeStruct("transpore_param", *param_);
    code.CodeFunction("DoTransposeInt8", input_tensors_[0], output_tensors_[0], "out_shape", "&transpore_param");
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Transpose, CPUOpCoderCreator<TransposeInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
