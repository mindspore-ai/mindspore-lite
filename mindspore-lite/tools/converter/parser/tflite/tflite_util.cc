/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/tflite/tflite_util.h"
#include <algorithm>
#include <string>
#include <vector>
#include <cmath>
#include <memory>
#include "src/common/log_adapter.h"
#include "include/errorcode.h"
#include "nnacl_c/op_base.h"
#include "src/common/log_util.h"

namespace mindspore {
namespace lite {
namespace {
constexpr int kPadSplitDivisor = 2;
}  // namespace
std::map<tflite::ActivationFunctionType, mindspore::ActivationType> tfMsActivationFunctionMap{
  {tflite::ActivationFunctionType_NONE, mindspore::ActivationType::NO_ACTIVATION},
  {tflite::ActivationFunctionType_RELU, mindspore::ActivationType::RELU},
  {tflite::ActivationFunctionType_RELU6, mindspore::ActivationType::RELU6},
  {tflite::ActivationFunctionType_TANH, mindspore::ActivationType::TANH},
};

std::map<int, TypeId> type_map = {
  {tflite::TensorType_FLOAT64, TypeId::kNumberTypeFloat64},    {tflite::TensorType_FLOAT32, TypeId::kNumberTypeFloat32},
  {tflite::TensorType_FLOAT16, TypeId::kNumberTypeFloat16},    {tflite::TensorType_INT32, TypeId::kNumberTypeInt32},
  {tflite::TensorType_INT16, TypeId::kNumberTypeInt16},        {tflite::TensorType_INT8, TypeId::kNumberTypeInt8},
  {tflite::TensorType_INT64, TypeId::kNumberTypeInt64},        {tflite::TensorType_UINT8, TypeId::kNumberTypeUInt8},
  {tflite::TensorType_BOOL, TypeId::kNumberTypeBool},          {tflite::TensorType_STRING, TypeId::kObjectTypeString},
  {tflite::TensorType_COMPLEX64, TypeId::kNumberTypeComplex64}};

mindspore::ActivationType GetActivationFunctionType(tflite::ActivationFunctionType tfliteAFType) {
  return tfMsActivationFunctionMap.at(tfliteAFType);
}

TypeId GetTfliteDataType(const tflite::TensorType &tflite_data_type) {
  auto iter = type_map.find(tflite_data_type);
  if (iter == type_map.end()) {
    return kTypeUnknown;
  }
  return iter->second;
}

tflite::BuiltinOperator GetBuiltinCode(const tflite::OperatorCode *op_code) {
  MS_CHECK_TRUE_RET(op_code != nullptr, tflite::BuiltinOperator_ADD);
  return std::max(op_code->builtin_code(), static_cast<tflite::BuiltinOperator>(op_code->deprecated_builtin_code()));
}

tflite::BuiltinOperator GetBuiltinCode(const tflite::OperatorCodeT *op_code) {
  MS_CHECK_TRUE_RET(op_code != nullptr, tflite::BuiltinOperator_ADD);
  return std::max(op_code->builtin_code, static_cast<tflite::BuiltinOperator>(op_code->deprecated_builtin_code));
}

std::string GetPadModeStr(tflite::Padding tflite_padmode) {
  if (tflite_padmode == tflite::Padding_SAME) {
    return "same";
  } else if (tflite_padmode == tflite::Padding_VALID) {
    return "valid";
  } else {
    return "pad";
  }
}

mindspore::PadMode GetPadMode(tflite::Padding tflite_padmode) {
  if (tflite_padmode == tflite::Padding_SAME) {
    return mindspore::PadMode::SAME;
  } else if (tflite_padmode == tflite::Padding_VALID) {
    return mindspore::PadMode::VALID;
  } else {
    return mindspore::PadMode::PAD;
  }
}

size_t GetDataTypeSize(const TypeId &data_type) {
  switch (data_type) {
    case TypeId::kNumberTypeFloat32:
      return sizeof(float);
    case TypeId::kNumberTypeFloat16:
      return sizeof(float) / 2;
    case TypeId::kNumberTypeInt8:
      return sizeof(int8_t);
    case TypeId::kNumberTypeInt32:
      return sizeof(int);
    case TypeId::kNumberTypeUInt8:
      return sizeof(uint8_t);
    case TypeId::kNumberTypeUInt32:
      return sizeof(uint32_t);
    case TypeId::kNumberTypeInt64:
      return sizeof(int64_t);
    default:
      MS_LOG(ERROR) << data_type << " is Unsupported datatype";
      return TypeId::kTypeUnknown;
  }
}

STATUS getPaddingParam(const std::unique_ptr<tflite::TensorT> &tensor, mindspore::PadMode pad_mode, int strideH,
                       int strideW, int windowH, int windowW, std::vector<int64_t> *params) {
  MSLITE_CHECK_PTR(tensor);
  MSLITE_CHECK_PTR(params);
  if (tensor->shape.empty()) {
    MS_LOG(DEBUG) << "the tensor's shape is dynamic, which obtain only when running.";
    return RET_NO_CHANGE;
  }
  int padUp = 0;
  int padDown = 0;
  int padLeft = 0;
  int padRight = 0;
  if (pad_mode == mindspore::PadMode::SAME) {
    auto shape = tensor->shape;
    MS_CHECK_TRUE_RET(shape.size() == DIMENSION_4D, RET_ERROR);
    int H_input = shape.at(kNHWC_H);
    int W_input = shape.at(kNHWC_W);
    if (strideH == 0) {
      MS_LOG(ERROR) << "strideH is zero";
      return RET_ERROR;
    }
    int H_output = ceil(H_input * 1.0 / strideH);
    if (INT_MUL_OVERFLOW(H_output - 1, strideH)) {
      MS_LOG(ERROR) << "data_size overflow";
      return RET_ERROR;
    }
    int pad_needed_H = (H_output - 1) * strideH + windowH - H_input;
    padUp = floor(pad_needed_H / 2.0);
    padDown = pad_needed_H - padUp;
    if (strideW == 0) {
      MS_LOG(ERROR) << "strideW is zero";
      return RET_ERROR;
    }
    int W_output = ceil(W_input * 1.0 / strideW);
    if (INT_MUL_OVERFLOW(W_output - 1, strideW)) {
      MS_LOG(ERROR) << "data_size overflow";
      return RET_ERROR;
    }
    int pad_needed_W = (W_output - 1) * strideW + windowW - W_input;
    padLeft = floor(pad_needed_W / 2.0);
    padRight = pad_needed_W - padLeft;
  }

  params->emplace_back(padUp);
  params->emplace_back(padDown);
  params->emplace_back(padLeft);
  params->emplace_back(padRight);
  return RET_OK;
}

STATUS getDeconvPaddingParam(const std::vector<int32_t> &in_shape, const std::vector<int32_t> &out_shape, int strideH,
                             int strideW, int windowH, int windowW, std::vector<int64_t> *pads,
                             std::vector<int64_t> *holes) {
  MSLITE_CHECK_PTR(pads);
  MSLITE_CHECK_PTR(holes);
  if (in_shape.size() != DIMENSION_4D || out_shape.size() != DIMENSION_4D) {
    MS_LOG(ERROR) << "deconv pad param requires 4D NHWC shapes, in: " << in_shape.size()
                  << " out: " << out_shape.size();
    return RET_ERROR;
  }
  if (strideH <= 0 || strideW <= 0 || windowH <= 0 || windowW <= 0) {
    MS_LOG(ERROR) << "invalid deconv params, strideH: " << strideH << " strideW: " << strideW << " windowH: " << windowH
                  << " windowW: " << windowW;
    return RET_ERROR;
  }
  const int inH = in_shape.at(kNHWC_H);
  const int inW = in_shape.at(kNHWC_W);
  const int outH = out_shape.at(kNHWC_H);
  const int outW = out_shape.at(kNHWC_W);
  if (inH <= 0 || inW <= 0 || outH <= 0 || outW <= 0) {
    MS_LOG(DEBUG) << "deconv shape is dynamic, skip pad solving.";
    return RET_NO_CHANGE;
  }

  int padUp = 0;
  int padDown = 0;
  int holeH = 0;
  int padNeededH = (inH - 1) * strideH + windowH - outH;
  if (padNeededH < 0) {
    holeH = -padNeededH;
  } else {
    padUp = padNeededH / kPadSplitDivisor;
    padDown = padNeededH - padUp;
  }

  int padLeft = 0;
  int padRight = 0;
  int holeW = 0;
  int padNeededW = (inW - 1) * strideW + windowW - outW;
  if (padNeededW < 0) {
    holeW = -padNeededW;
  } else {
    padLeft = padNeededW / kPadSplitDivisor;
    padRight = padNeededW - padLeft;
  }

  pads->clear();
  pads->emplace_back(padUp);
  pads->emplace_back(padDown);
  pads->emplace_back(padLeft);
  pads->emplace_back(padRight);
  holes->clear();
  holes->emplace_back(holeH);
  holes->emplace_back(holeW);
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
