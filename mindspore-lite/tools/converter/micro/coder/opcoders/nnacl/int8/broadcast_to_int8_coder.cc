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

#include "coder/opcoders/nnacl/int8/broadcast_to_int8_coder.h"
#include "coder/log.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"

using mindspore::schema::PrimitiveType_BroadcastTo;

namespace mindspore::lite::micro::nnacl {
namespace {
int CheckBroadcastToShape(const std::vector<int> &input_shape, const std::vector<int> &output_shape) {
  for (auto dim : input_shape) {
    if (dim <= 0) {
      MS_LOG(ERROR) << "BroadcastTo input shape must be positive, got " << dim;
      return RET_INPUT_PARAM_INVALID;
    }
  }
  for (auto dim : output_shape) {
    if (dim <= 0) {
      MS_LOG(ERROR) << "BroadcastTo output shape must be positive, got " << dim;
      return RET_INPUT_PARAM_INVALID;
    }
  }
  if (input_shape.size() > output_shape.size()) {
    MS_LOG(ERROR) << "BroadcastTo output rank " << output_shape.size() << " is smaller than input rank "
                  << input_shape.size();
    return RET_INPUT_PARAM_INVALID;
  }

  // BroadcastTo is a byte-copy memory op after quantization. The input and output quant params are propagated
  // by the quantizer, so the coder only needs to validate shape legality and emit the 8-bit copy entry.
  const size_t shape_gap = output_shape.size() - input_shape.size();
  for (size_t i = 0; i < output_shape.size(); ++i) {
    const int input_dim = i < shape_gap ? 1 : input_shape[i - shape_gap];
    const int output_dim = output_shape[i];
    if (input_dim != output_dim && input_dim != 1) {
      MS_LOG(ERROR) << "BroadcastTo shape is invalid, input dimension " << input_dim
                    << " cannot broadcast to output dimension " << output_dim << " at axis " << i;
      return RET_INPUT_PARAM_INVALID;
    }
  }
  return RET_OK;
}
}  // namespace

int BroadcastToInt8Coder::Resize() {
  if (input_tensors_.empty() || output_tensors_.size() != 1) {
    MS_LOG(ERROR) << "BroadcastTo input or output size is invalid.";
    return RET_ERROR;
  }
  if (input_tensor_->data_type() != kNumberTypeInt8 || output_tensor_->data_type() != kNumberTypeInt8) {
    MS_LOG(ERROR) << "BroadcastToInt8Coder only supports int8 input and output.";
    return RET_INPUT_PARAM_INVALID;
  }
  const auto &input_quant = input_tensor_->quant_params();
  const auto &output_quant = output_tensor_->quant_params();
  if (input_quant.size() != 1 || output_quant.size() != 1 || input_quant.front().scale <= 0.0 ||
      output_quant.front().scale <= 0.0 || input_quant.front().scale != output_quant.front().scale ||
      input_quant.front().zeroPoint != output_quant.front().zeroPoint) {
    MS_LOG(ERROR) << "BroadcastToInt8Coder requires identical positive per-tensor input/output quantization.";
    return RET_NOT_SUPPORT;
  }

  const auto &input_shape = input_tensor_->shape();
  const auto &output_shape = output_tensor_->shape();
  if (output_shape.empty()) {
    MS_LOG(ERROR) << "BroadcastToInt8Coder does not support scalar output.";
    return RET_NOT_SUPPORT;
  }
  if (input_shape.size() > MAX_SHAPE_SIZE || output_shape.size() > MAX_SHAPE_SIZE) {
    MS_LOG(ERROR) << "BroadcastTo shape size exceeds max shape size.";
    return RET_INPUT_PARAM_INVALID;
  }
  auto ret = CheckBroadcastToShape(input_shape, output_shape);
  if (ret != RET_OK) {
    return ret;
  }

  ret = memset_s(&shape_info_, sizeof(BroadcastShapeInfo), 0, sizeof(BroadcastShapeInfo));
  MS_CHECK_TRUE_MSG(ret == EOK, RET_ERROR, "memset BroadcastShapeInfo failed.");
  for (size_t i = 0; i < input_shape.size(); ++i) {
    shape_info_.input_shape_[i] = input_shape[i];
  }
  shape_info_.input_shape_size_ = static_cast<int>(input_shape.size());
  for (size_t i = 0; i < output_shape.size(); ++i) {
    shape_info_.output_shape_[i] = output_shape[i];
  }
  shape_info_.output_shape_size_ = static_cast<int>(output_shape.size());
  return RET_OK;
}

int BroadcastToInt8Coder::Prepare(CoderContext *const context) { return Resize(); }

int BroadcastToInt8Coder::DoCode(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/base/broadcast_to.h",
          },
          {
            "broadcast_to.c",
          });

  // BroadcastShapeInfo is dtype-agnostic. Reuse the existing serializer that already knows this struct,
  // while the generated call itself uses the int8 entry BroadcastToSize8.
  NNaclFp32Serializer code;
  code.CodeStruct("broadcast_shape_info", shape_info_);
  code.CodeFunction("BroadcastToSize8", input_tensor_, "&broadcast_shape_info", output_tensor_);
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_BroadcastTo, CPUOpCoderCreator<BroadcastToInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
