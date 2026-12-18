/**
 * Copyright 2021-2026 Huawei Technologies Co., Ltd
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

#include "coder/opcoders/op_coder.h"
#include "coder/opcoders/file_collector.h"
#include "coder/opcoders/base/quant_dtype_cast_coder.h"
#include "coder/opcoders/serializers/serializer.h"
#include "coder/utils/type_cast.h"

using mindspore::schema::PrimitiveType_QuantDTypeCast;

namespace mindspore::lite::micro {
namespace {
bool IsInt8ToFp32Dequant(TypeId src_dtype, TypeId dst_dtype) {
  return src_dtype == TypeId::kNumberTypeInt8 && dst_dtype == TypeId::kNumberTypeFloat32;
}

lite::LiteQuantParam QuantArgForCast(const Tensor *input_tensor, const Tensor *output_tensor) {
  return output_tensor->quant_params().empty() ? input_tensor->quant_params().at(0)
                                               : output_tensor->quant_params().at(0);
}
}  // namespace

int QuantDTypeCastCoder::Prepare(CoderContext *const context) {
  auto *param = reinterpret_cast<QuantDTypeCastParameter *>(parameter_);
  // tensor dtypes are authoritative for codegen: some graph passes rewrite tensor types
  // (e.g. uint8->int8 normalization) without syncing every producer/consumer primitive
  // attr, so a stale src_t/dst_t must not fail codegen
  src_dtype = input_tensor_->data_type();
  dst_dtype = output_tensor_->data_type();
  if (src_dtype != static_cast<TypeId>(param->srcT) || dst_dtype != static_cast<TypeId>(param->dstT)) {
    MS_LOG(WARNING) << "QuantDTypeCast param src/dst (" << param->srcT << "/" << param->dstT
                    << ") differ from tensor dtypes (" << src_dtype << "/" << dst_dtype << "), using tensor dtypes";
  }
  return RET_OK;
}

int QuantDTypeCastCoder::DoCode(CoderContext *const context) {
  if (input_tensor_->quant_params().empty() && output_tensor_->quant_params().empty()) {
    MS_LOG(ERROR) << "QuantDTypeCast need quantization parameters which is not found.";
    return RET_ERROR;
  }
  auto quant_arg = QuantArgForCast(input_tensor_, output_tensor_);
  int num_unit_thread = input_tensor_->ElementsNum();

  Collect(context,
          {
            "nnacl_c/int8/quant_dtype_cast_int8.h",
          },
          {
            "quant_dtype_cast_int8.c",
            "quant_low_memory.c",
          });
  Serializer code;
  code.precision(kPrecision);
  constexpr int kMinSymmetricDequantElements = 256;
  if (target_ == kRiscV && IsInt8ToFp32Dequant(src_dtype, dst_dtype) && quant_arg.zeroPoint == 0 &&
      num_unit_thread >= kMinSymmetricDequantElements) {
    code.CodeFunction("DoDequantizeInt8ToFp32ZeroPoint0", input_tensor_, output_tensor_, quant_arg.scale,
                      num_unit_thread);
    context->AppendCode(code.str());
    return RET_OK;
  }
  if (src_dtype == TypeId::kNumberTypeInt8 && dst_dtype == TypeId::kNumberTypeFloat32) {
    code.CodeFunction(
      Configurator::GetInstance()->target() == kRiscV ? "DoDequantizeInt8ToFp32LowMemory" : "DoDequantizeInt8ToFp32",
      input_tensor_, output_tensor_, quant_arg.scale, quant_arg.zeroPoint, num_unit_thread);
  } else if (src_dtype == TypeId::kNumberTypeFloat32 && dst_dtype == TypeId::kNumberTypeInt8) {
    if (Configurator::GetInstance()->micro_minimal()) {
      code.CodeFunction("DoQuantizeFp32ToInt8LowMemory", input_tensor_, output_tensor_, quant_arg.scale,
                        quant_arg.zeroPoint, num_unit_thread);
    } else {
      code.CodeFunction("DoQuantizeFp32ToInt8", input_tensor_, output_tensor_, quant_arg.scale, quant_arg.zeroPoint,
                        num_unit_thread, static_cast<int32_t>(INT8_MIN), static_cast<int32_t>(INT8_MAX));
    }
  } else if (src_dtype == TypeId::kNumberTypeInt8 && dst_dtype == TypeId::kNumberTypeUInt8) {
    code.CodeFunction("Int8ToUInt8", input_tensor_, output_tensor_, num_unit_thread);
  } else if (src_dtype == TypeId::kNumberTypeUInt8 && dst_dtype == TypeId::kNumberTypeFloat32) {
    code.CodeFunction("DoDequantizeUInt8ToFp32", input_tensor_, output_tensor_, quant_arg.scale, quant_arg.zeroPoint,
                      num_unit_thread);
  } else if (src_dtype == TypeId::kNumberTypeFloat32 && dst_dtype == TypeId::kNumberTypeUInt8) {
    code.CodeFunction("DoQuantizeFp32ToUInt8", input_tensor_, output_tensor_, quant_arg.scale, quant_arg.zeroPoint,
                      num_unit_thread);
  } else if (src_dtype == TypeId::kNumberTypeUInt8 && dst_dtype == TypeId::kNumberTypeInt8) {
    code.CodeFunction("UInt8ToInt8", input_tensor_, output_tensor_, num_unit_thread);
  } else {
    MS_LOG(INFO) << "unsupported type cast, src: " << EnumNameDataType(src_dtype)
                 << ", dst: " << EnumNameDataType(dst_dtype);
    return RET_ERROR;
  }
  context->AppendCode(code.str());
  return RET_OK;
}

int QuantDTypeCastCoder::CollectTrainingInfo(TrainingMemoryPlan *plan) {
  MS_CHECK_TRUE_MSG(plan != nullptr, RET_NULL_PTR, "training memory plan is nullptr.");
  if (!IsInt8ToFp32Dequant(src_dtype, dst_dtype)) {
    return RET_OK;
  }
  MS_CHECK_TRUE_MSG(input_tensor_->ElementsNum() == output_tensor_->ElementsNum(), RET_ERROR,
                    "QuantDTypeCast training expects input/output elements to match.");
  // Forward dequant is fp32 = scale * (int8 - zp). Its backward only multiplies the incoming fp32 gradient by scale,
  // so dy and dx have the same float shape and can share the same training chain buffer slot.
  const size_t grad_bytes = output_tensor_->ElementsNum() * sizeof(float);
  TrainingTensorMemory tensor_memory(grad_bytes, grad_bytes, true);
  TrainingMemoryInfo memory_info(name(), tensor_memory);
  plan->RegisterMemory(memory_info);
  return RET_OK;
}

int QuantDTypeCastCoder::DoTrainingCode(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(context != nullptr, RET_NULL_PTR, "context is nullptr.");
  if (training_memory_ == nullptr) {
    return RET_OK;
  }
  MS_CHECK_TRUE_MSG(IsInt8ToFp32Dequant(src_dtype, dst_dtype), RET_NOT_SUPPORT,
                    "QuantDTypeCast training only supports int8 to fp32 dequant now.");
  MS_CHECK_TRUE_MSG(input_tensor_->ElementsNum() == output_tensor_->ElementsNum(), RET_ERROR,
                    "QuantDTypeCast training expects input/output elements to match.");
  MS_CHECK_TRUE_MSG(!input_tensor_->quant_params().empty() || !output_tensor_->quant_params().empty(), RET_ERROR,
                    "QuantDTypeCast training quant params is empty.");
  const auto quant_arg = QuantArgForCast(input_tensor_, output_tensor_);
  MS_CHECK_TRUE_MSG(quant_arg.scale > 0.0f, RET_ERROR, "QuantDTypeCast training scale is invalid.");

  const auto dy_addr = TrainingDyAddr("float");
  const auto dx_addr = TrainingDxAddr("float");
  MS_CHECK_TRUE_MSG(!dy_addr.empty() && !dx_addr.empty(), RET_ERROR, "QuantDTypeCast training address is empty.");

  Serializer code;
  code.precision(kPrecision);
  code << "    /* QuantDTypeCast backward: d(fp32)/d(int8) is the forward dequant scale. */\n";
  code << "    for (int i = 0; i < " << output_tensor_->ElementsNum() << "; ++i) {\n";
  code << "      " << dx_addr << "[i] *= " << quant_arg.scale << ";\n";
  code << "    }\n";
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_QuantDTypeCast,
                   CPUOpCoderCreator<QuantDTypeCastCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_QuantDTypeCast, CPUOpCoderCreator<QuantDTypeCastCoder>)
REG_OPERATOR_CODER(kAllTargets, kNumberTypeUInt8, PrimitiveType_QuantDTypeCast, CPUOpCoderCreator<QuantDTypeCastCoder>)
}  // namespace mindspore::lite::micro
