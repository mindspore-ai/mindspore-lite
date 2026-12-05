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

#include "coder/opcoders/nnacl/fp32/pad_fp32_coder.h"
#include <string>
#include <vector>
#include "coder/log.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/parallel.h"

using mindspore::schema::PrimitiveType_PadFusion;

namespace mindspore::lite::micro::nnacl {
int PadFP32Coder::Prepare(CoderContext *const context) {
  pad_param_ = reinterpret_cast<PadParameter *>(parameter_);
  return ReSize();
}

int PadFP32Coder::ReSize() {
  size_t rank = input_tensor_->shape().size();
  if (rank > DEFAULT_PAD_NDIMS) {
    MS_LOG(ERROR) << "Pad input rank should <= " << DEFAULT_PAD_NDIMS << ", got " << rank;
    return RET_ERROR;
  }
  if (pad_param_->pad_mode_ == static_cast<int>(schema::PaddingMode_CONSTANT)) {
    MS_CHECK_RET_CODE(ExtendShape(in_, DEFAULT_PAD_NDIMS, input_tensor_->shape().data(), rank),
                      "ExtendShape input error");
    MS_CHECK_RET_CODE(ExtendShape(out_, DEFAULT_PAD_NDIMS, output_tensor_->shape().data(), rank),
                      "ExtendShape output error");
    if (pad_param_->padding_length < MAX_PAD_SIZE) {
      int ori_paddings[MAX_PAD_SIZE];
      for (int i = 0; i < pad_param_->padding_length; ++i) {
        ori_paddings[i] = pad_param_->paddings_[i];
      }
      MS_CHECK_RET_CODE(ExtendPaddings(pad_param_->paddings_, MAX_PAD_SIZE, ori_paddings, pad_param_->padding_length),
                        "Extendpadding error");
      pad_param_->padding_length = MAX_PAD_SIZE;
    }
  } else {
    int ori_paddings[MAX_PAD_SIZE];
    for (int i = 0; i < pad_param_->padding_length; ++i) {
      ori_paddings[i] = pad_param_->paddings_[i];
    }
    MS_CHECK_RET_CODE(ExtendShape(in_, DEFAULT_PAD_NDIMS, input_tensor_->shape().data(), rank),
                      "ExtendShape input error");
    MS_CHECK_RET_CODE(ExtendShape(out_, DEFAULT_PAD_NDIMS, output_tensor_->shape().data(), rank),
                      "ExtendShape output error");
    MS_CHECK_RET_CODE(ExtendPaddings(pad_param_->paddings_, MAX_PAD_SIZE, ori_paddings, pad_param_->padding_length),
                      "Extendpadding error");
    MS_CHECK_RET_CODE(CheckPaddings(pad_param_->paddings_, DEFAULT_PAD_NDIMS, in_, pad_param_->pad_mode_),
                      "Check mirror padding error");
    MS_CHECK_RET_CODE(PadCalculateStrides(in_, out_, in_strides_, out_strides_), "PadCalculateStrides error");
    pad_param_->padding_length = MAX_PAD_SIZE;
  }
  return RET_OK;
}

int PadFP32Coder::PadCalculateStrides(int *in_shape, int *out_shape, int *in_strides, int *out_strides) {
  MS_CHECK_PTR(in_shape);
  MS_CHECK_PTR(out_shape);
  MS_CHECK_PTR(in_strides);
  MS_CHECK_PTR(out_strides);
  in_strides[DEFAULT_PAD_NDIMS - 1] = 1;
  auto paddings = pad_param_->paddings_;
  for (int i = DEFAULT_PAD_NDIMS - Num2; i >= 0; --i) {
    in_strides[i] = in_shape[i + 1] * in_strides[i + 1];
  }
  for (int i = 0; i < DEFAULT_PAD_NDIMS; ++i) {
    out_[i] = in_shape[i] + paddings[i * Num2] + paddings[i * Num2 + 1];
  }
  out_strides[DEFAULT_PAD_NDIMS - 1] = 1;
  for (int i = DEFAULT_PAD_NDIMS - Num2; i >= 0; --i) {
    out_strides[i] = out_[i + 1] * out_strides[i + 1];
  }
  return RET_OK;
}

int PadFP32Coder::ExtendShape(int *shape, int length, const int *ori_shape, int rank) {
  MS_CHECK_PTR(shape);
  MS_CHECK_PTR(ori_shape);
  for (int i = 0; i < length - rank; ++i) {
    shape[i] = 1;
  }
  for (int i = length - rank; i < length; ++i) {
    shape[i] = ori_shape[i - (length - rank)];
  }
  return RET_OK;
}

int PadFP32Coder::ExtendPaddings(int *paddings, int length, const int *ori_paddings, int ori_length) {
  MS_CHECK_PTR(paddings);
  MS_CHECK_PTR(ori_paddings);
  for (int i = 0; i < length - ori_length; ++i) {
    paddings[i] = 0;
  }
  for (int i = length - ori_length; i < length; ++i) {
    paddings[i] = ori_paddings[i - (length - ori_length)];
  }
  return RET_OK;
}

int PadFP32Coder::CheckPaddings(const int *paddings, int length, const int *input_shape, int mode) {
  MS_CHECK_PTR(paddings);
  MS_CHECK_PTR(input_shape);
  if (mode != static_cast<int>(schema::PaddingMode_REFLECT) &&
      mode != static_cast<int>(schema::PaddingMode_SYMMETRIC)) {
    return RET_OK;
  }
  for (int i = 0; i < length; ++i) {
    // padding width is unbounded: mirror indexing folds out-of-range positions by repeated
    // reflection (np.pad semantics, exact for any width, incl. pad >= dim and size-1 dims);
    // negative widths and empty input dims cannot be mirrored
    if (paddings[i * Num2] < 0 || paddings[i * Num2 + 1] < 0 || input_shape[i] < 1) {
      MS_LOG(ERROR) << "Mirror padding is invalid at dimension " << i << ": input shape " << input_shape[i]
                    << ", paddings " << paddings[i * Num2] << ", " << paddings[i * Num2 + 1];
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int PadFP32Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/pad_fp32.h",
            "nnacl_c/pad_parameter.h",
          },
          {
            "pad_fp32.c",
            "common_func.c",
          });

  NNaclFp32Serializer code;
  code.CodeArray("in_", in_, DEFAULT_PAD_NDIMS);
  code.CodeArray("padding_", pad_param_->paddings_, MAX_PAD_SIZE);

  int output_size = output_tensor_->ElementsNum();
  if (output_size <= 0) {
    MS_LOG(ERROR) << "invalid output tensor elements number: " << output_size;
    return RET_ERROR;
  }
  if (pad_param_->pad_mode_ == static_cast<int>(schema::PaddingMode_CONSTANT)) {
    code.CodeArray("out_", out_, DEFAULT_PAD_NDIMS);
    if (input_tensors().size() == DIMENSION_3D) {
      pad_param_->constant_value_ = *(float *)input_tensors()[THIRD_INPUT]->data();
    }
    if (std::fabs(pad_param_->constant_value_ - 0.0f) < 1e-5) {
      code.CodeFunction("memset", output_tensor_, "0", output_size * sizeof(float));
    } else {
      std::vector<float> constant_values(output_size, pad_param_->constant_value_);
      code.CodeArray("output_tmp_tensor", constant_values.data(), output_size);
      code.CodeFunction("memcpy", output_tensor_, "output_tmp_tensor", output_size * sizeof(float));
    }
    code.CodeFunction("Pad", input_tensor_, output_tensor_, "in_", "out_", "padding_", kDefaultTaskId, thread_num_);
  } else {
    code.CodeArray("in_strides", in_strides_, DEFAULT_PAD_NDIMS);
    code.CodeArray("out_strides", out_strides_, DEFAULT_PAD_NDIMS);
    int unit = UP_DIV(output_size, thread_num_);
    int begin = unit * kDefaultTaskId;
    int end = MSMIN(begin + unit, output_size);
    int mirror_offset = -1;
    if (pad_param_->pad_mode_ == static_cast<int>(schema::PaddingMode_REFLECT)) {
      mirror_offset = 1;
    } else if (pad_param_->pad_mode_ == static_cast<int>(schema::PaddingMode_SYMMETRIC)) {
      mirror_offset = 0;
    }
    code.CodeFunction("MirrorPad", input_tensor_, output_tensor_, "in_", "in_strides", "out_strides", "padding_",
                      mirror_offset, begin, end);
  }
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_PadFusion, CPUOpCoderCreator<PadFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
