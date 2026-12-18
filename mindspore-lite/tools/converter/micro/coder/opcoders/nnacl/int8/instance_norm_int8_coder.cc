/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "coder/opcoders/nnacl/int8/instance_norm_int8_coder.h"

#include "coder/log.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/serializers/serializer.h"
#include "nnacl_c/op_base.h"

using mindspore::schema::PrimitiveType_InstanceNorm;

namespace mindspore::lite::micro::nnacl {
int InstanceNormInt8Coder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(input_tensors_.size() == C3NUM && output_tensors_.size() == 1, RET_NOT_SUPPORT,
                    "InstanceNormInt8Coder requires x, gamma, beta and one output.");
  const auto *x = input_tensors_.front();
  const auto *gamma = input_tensors_.at(SECOND_INPUT);
  const auto *beta = input_tensors_.at(THIRD_INPUT);
  const auto *y = output_tensors_.front();
  for (const auto *tensor : {x, gamma, beta, y}) {
    MS_CHECK_TRUE_MSG(tensor != nullptr && tensor->data_type() == kNumberTypeInt8, RET_NOT_SUPPORT,
                      "InstanceNorm requires INT8 tensors.");
    MS_CHECK_TRUE_MSG(tensor->quant_params().size() == 1 && tensor->quant_params().front().scale > 0.0, RET_NOT_SUPPORT,
                      "InstanceNorm requires per-tensor quantization.");
  }
  const auto &shape = x->shape();
  MS_CHECK_TRUE_MSG((shape.size() == DIMENSION_3D || shape.size() == DIMENSION_4D) && y->shape() == shape,
                    RET_NOT_SUPPORT, "InstanceNormInt8Coder supports static rank-3/rank-4 matching shapes.");
  for (int dimension : shape) {
    MS_CHECK_TRUE_MSG(dimension > 0, RET_NOT_SUPPORT, "InstanceNormInt8Coder requires positive dimensions.");
  }
  nhwc_ = x->format() == NHWC ? 1 : 0;
  MS_CHECK_TRUE_MSG(nhwc_ != 0 || x->format() == NCHW, RET_NOT_SUPPORT,
                    "InstanceNormInt8Coder supports NCHW or NHWC layouts.");
  param_ = reinterpret_cast<InstanceNormParameter *>(parameter_);
  MS_CHECK_TRUE_MSG(param_ != nullptr && param_->epsilon_ > 0.0f, RET_NOT_SUPPORT,
                    "InstanceNormInt8Coder parameter or epsilon is invalid.");
  param_->batch_ = shape.front();
  param_->channel_ = nhwc_ != 0 ? shape.back() : shape.at(1);
  param_->inner_size_ = 1;
  for (size_t axis = nhwc_ ? 1 : 2; axis < shape.size() - (nhwc_ ? 1 : 0); ++axis) {
    MS_CHECK_TRUE_MSG(!INT_MUL_OVERFLOW(param_->inner_size_, shape.at(axis)), RET_NOT_SUPPORT,
                      "InstanceNormInt8Coder inner size overflows.");
    param_->inner_size_ *= shape.at(axis);
  }
  MS_CHECK_TRUE_MSG(gamma->ElementsNum() == param_->channel_ && beta->ElementsNum() == param_->channel_,
                    RET_NOT_SUPPORT, "InstanceNormInt8Coder gamma/beta size must equal channel count.");
  return RET_OK;
}

int InstanceNormInt8Coder::DoCode(CoderContext *const context) {
  auto *x = input_tensors_.at(0);
  auto *gamma = input_tensors_.at(SECOND_INPUT);
  auto *beta = input_tensors_.at(THIRD_INPUT);
  auto *y = output_tensors_.front();
  const auto x_quant = x->quant_params().front();
  const auto gamma_quant = gamma->quant_params().front();
  const auto beta_quant = beta->quant_params().front();
  const auto y_quant = y->quant_params().front();
  Collect(context, {"nnacl_c/int8/instance_norm_int8.h"}, {"instance_norm_int8.c", "common_func.c"});
  Serializer code;
  code.CodeFunction("InstanceNormInt8", x, gamma, beta, y, param_->batch_, param_->channel_, param_->inner_size_,
                    param_->epsilon_, nhwc_, static_cast<float>(x_quant.scale), x_quant.zeroPoint,
                    static_cast<float>(gamma_quant.scale), gamma_quant.zeroPoint, static_cast<float>(beta_quant.scale),
                    beta_quant.zeroPoint, static_cast<float>(y_quant.scale), y_quant.zeroPoint);
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_InstanceNorm, CPUOpCoderCreator<InstanceNormInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
