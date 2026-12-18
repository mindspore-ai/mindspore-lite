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
#include "coder/opcoders/nnacl/fp32/arithmetic_fp32_coder.h"
#include <string>
#include "coder/opcoders/file_collector.h"
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/arithmetic_fp32.h"
#include "coder/opcoders/parallel.h"
#include "coder/log.h"
#include "nnacl_c/fp32/arithmetic_compare_fp32.h"
#include "coder/config.h"

namespace mindspore::lite::micro::nnacl {
namespace {
std::string wrap_void(const std::string &a) { return "(void *)(" + a + ")"; }
std::string wrap_uint8(const std::string &a) { return "(uint8_t *)(" + a + ")"; }
std::string wrap_offset(const std::string &a, int offset) { return "(" + a + "+" + std::to_string(offset) + ")"; }
}  // namespace

void ArithmeticFP32Coder::InitFunTable() {
  fun_table_ = {
    {PrimitiveType_MulFusion, schema::ActivationType_RELU, "ElementMulRelu", "ElementMulReluInt", "",
     "ElementOptMulRelu", "ElementOptMulReluInt"},
    {PrimitiveType_MulFusion, schema::ActivationType_RELU6, "ElementMulRelu6", "ElementMulRelu6Int", "",
     "ElementOptMulRelu6", "ElementOptMulRelu6Int"},
    {PrimitiveType_MulFusion, schema::ActivationType_NO_ACTIVATION, "ElementMul", "ElementMulInt", "", "ElementOptMul",
     "ElementOptMulInt"},
    {PrimitiveType_AddFusion, schema::ActivationType_RELU, "ElementAddRelu", "", "", "ElementOptAddRelu", ""},
    {PrimitiveType_AddFusion, schema::ActivationType_RELU6, "ElementAddRelu6", "", "", "ElementOptAddRelu6", ""},
    {PrimitiveType_AddFusion, schema::ActivationType_NO_ACTIVATION, "ElementAdd", "ElementAddInt", "", "ElementOptAdd",
     "ElementOptAddInt"},
    {PrimitiveType_SubFusion, schema::ActivationType_RELU, "ElementSubRelu", "", "", "ElementOptSubRelu", ""},
    {PrimitiveType_SubFusion, schema::ActivationType_RELU6, "ElementSubRelu6", "", "", "ElementOptSubRelu6", ""},
    {PrimitiveType_SubFusion, schema::ActivationType_NO_ACTIVATION, "ElementSub", "ElementSubInt", "", "ElementOptSub",
     "ElementOptSubInt"},
    {PrimitiveType_DivFusion, schema::ActivationType_RELU, "ElementDivRelu", "", "", "ElementOptDivRelu", ""},
    {PrimitiveType_DivFusion, schema::ActivationType_RELU6, "ElementDivRelu6", "", "", "ElementOptDivRelu6", ""},
    {PrimitiveType_DivFusion, schema::ActivationType_NO_ACTIVATION, "ElementDiv", "", "", "ElementOptDiv",
     "ElementOptDivInt"},
    {PrimitiveType_RealDiv, schema::ActivationType_RELU, "ElementDivRelu", "", "", "ElementOptDivRelu", ""},
    {PrimitiveType_RealDiv, schema::ActivationType_RELU6, "ElementDivRelu6", "", "", "ElementOptDivRelu6", ""},
    {PrimitiveType_RealDiv, schema::ActivationType_NO_ACTIVATION, "ElementDiv", "", "", "ElementOptDiv",
     "ElementOptDivInt"},
    {PrimitiveType_LogicalAnd, schema::ActivationType_NO_ACTIVATION, "", "", "ElementLogicalAndBool", "", ""},
    {PrimitiveType_LogicalOr, schema::ActivationType_NO_ACTIVATION, "", "", "ElementLogicalOrBool", "", ""},
    {PrimitiveType_LogicalXor, schema::ActivationType_NO_ACTIVATION, "", "", "ElementLogicalXorBool", "", ""},
    {PrimitiveType_Maximum, schema::ActivationType_NO_ACTIVATION, "ElementMaximum", "ElementMaximumInt", "",
     "ElementOptMaximum", "ElementOptMaximumInt"},
    {PrimitiveType_Minimum, schema::ActivationType_NO_ACTIVATION, "ElementMinimum", "ElementMinimumInt", "",
     "ElementOptMinimum", "ElementOptMinimumInt"},
    {PrimitiveType_FloorMod, schema::ActivationType_NO_ACTIVATION, "ElementFloorMod", "ElementFloorModInt", "",
     "ElementOptFloorMod", "ElementOptFloorModInt"},
    {PrimitiveType_FloorDiv, schema::ActivationType_NO_ACTIVATION, "ElementFloorDiv", "ElementFloorDivInt", "",
     "ElementOptFloorDiv", "ElementOptFloorDivInt"},
    {PrimitiveType_Mod, schema::ActivationType_NO_ACTIVATION, "ElementMod", "ElementModInt", "", "ElementOptMod",
     "ElementOptModInt"},
    {PrimitiveType_SquaredDifference, schema::ActivationType_NO_ACTIVATION, "ElementSquaredDifference", "", "",
     "ElementOptSquaredDifference", ""},
    {PrimitiveType_Greater, schema::ActivationType_NO_ACTIVATION, "ElementGreaterFp32", "", "", "ElementOptGreaterFp32",
     "ElementOptGreaterInt32"},
    {PrimitiveType_Equal, schema::ActivationType_NO_ACTIVATION, "ElementEqualFp32", "", "ElementEqualBool",
     "ElementOptEqualFp32", "ElementOptEqualInt32"},
    {PrimitiveType_GreaterEqual, schema::ActivationType_NO_ACTIVATION, "ElementGreaterEqualFp32", "", "",
     "ElementOptGreaterEqualFp32", "ElementOptGreaterEqualInt32"},
    {PrimitiveType_Less, schema::ActivationType_NO_ACTIVATION, "ElementLessFp32", "", "", "ElementOptLessFp32",
     "ElementOptLessInt32"},
    {PrimitiveType_LessEqual, schema::ActivationType_NO_ACTIVATION, "ElementLessEqualFp32", "", "",
     "ElementOptLessEqualFp32", "ElementOptLessEqualInt32"},
    {PrimitiveType_NotEqual, schema::ActivationType_NO_ACTIVATION, "ElementNotEqualFp32", "", "ElementNotEqualBool",
     "ElementOptNotEqualFp32", "ElementOptNotEqualInt32"}};
}

void ArithmeticFP32Coder::InitRunFunction(int primitive_type) {
  InitFunTable();
  for (size_t i = 0; i < fun_table_.size(); i++) {
    if (fun_table_[i].primitive_type_ == primitive_type &&
        fun_table_[i].activation_type_ == arithmetic_parameter_->activation_type_) {
      arithmetic_run_ = fun_table_[i].func_;
      arithmetic_run_int_ = fun_table_[i].int_func_;
      arithmetic_run_bool_ = fun_table_[i].bool_func_;
      arithmetic_opt_run_ = fun_table_[i].opt_func_;
      arithmetic_opt_run_int_ = fun_table_[i].opt_int_func_;
    }
  }
  TypeId input_type_id = input_tensor_->data_type();
  input_data_type_len_ = lite::DataTypeSize(input_tensor_->data_type());
  output_data_type_len_ = lite::DataTypeSize(output_tensor_->data_type());
  if (input_type_id == kNumberTypeFloat32 || input_type_id == kNumberTypeFloat || input_type_id == kNumberTypeFloat16) {
    arithmetic_func_type_ = kArithmeticFuncFloat;
  } else if (input_type_id == kNumberTypeBool) {
    arithmetic_func_type_ = kArithmeticFuncBool;
  } else if (input_type_id == kNumberTypeInt || input_type_id == kNumberTypeInt32) {
    arithmetic_func_type_ = kArithmeticFuncInt;
  } else {
    arithmetic_func_type_ = kArithmeticFuncUnknow;
  }
}

int ArithmeticFP32Coder::ReSize(CoderContext *const context) {
  int stride_ret = CalcMultiplesAndStrides(arithmetic_parameter_);
  if (stride_ret != NNACL_OK) {
    return RET_ERROR;
  }
  if (arithmetic_parameter_->broadcasting_) {
    outside_ = 1;
    int resize_n_index = static_cast<int>(arithmetic_parameter_->ndim_) - 1;
    if (resize_n_index < 0 || resize_n_index >= static_cast<int>(max_dims_)) {
      return RET_ERROR;
    }
    for (auto i = resize_n_index; i >= 0; --i) {
      if (arithmetic_parameter_->in_shape0_[i] != arithmetic_parameter_->in_shape1_[i]) {
        break_pos_ = i;
        break;
      }
      outside_ *= arithmetic_parameter_->out_shape_[i];
    }
  }
  int ret = RET_OK;
  if (!IsScalarClac() && !IsBatchScalarCalc() && !IsBiasCalc()) {
    ret = ConstTensorBroadCast(context);
  }
  return ret;
}

int ArithmeticFP32Coder::CheckDataType() {
  auto in0_dataType = input_tensor_->data_type();
  auto in1_dataType = filter_tensor_->data_type();
  if (in0_dataType != in1_dataType) {
    MS_LOG(ERROR) << "The dataTypes of input tensor0 and input tensor1 should be the same.";
    return RET_ERROR;
  }
  return RET_OK;
}

void ArithmeticFP32Coder::ChooseArithmeticFunc(bool is_opt) {
  if (input_tensor_->data_type() == kNumberTypeFloat32 || input_tensor_->data_type() == kNumberTypeFloat ||
      input_tensor_->data_type() == kNumberTypeFloat16) {
    if (is_opt) {
      arithmetic_func_str_ = wrap_void(arithmetic_opt_run_);
    } else {
      arithmetic_func_str_ = wrap_void(arithmetic_run_);
    }
  } else if (input_tensor_->data_type() == kNumberTypeBool) {
    arithmetic_func_str_ = wrap_void(arithmetic_run_bool_);
  } else {
    if (is_opt) {
      arithmetic_func_str_ = wrap_void(arithmetic_opt_run_int_);
    } else {
      arithmetic_func_str_ = wrap_void(arithmetic_run_int_);
    }
  }
}

bool ArithmeticFP32Coder::IsScalarClac() {
  return (arithmetic_parameter_->in_elements_num0_ == 1 || arithmetic_parameter_->in_elements_num1_ == 1) &&
         (!arithmetic_opt_run_.empty());
}

bool ArithmeticFP32Coder::IsBatchScalarCalc() {
  if (arithmetic_opt_run_.empty()) {
    return false;
  }
  size_t break_axis = 0;
  MS_CHECK_TRUE_RET(arithmetic_parameter_->ndim_ <= max_dims_, false);
  for (size_t i = 0; i < arithmetic_parameter_->ndim_; i++) {
    if (arithmetic_parameter_->in_shape0_[i] != arithmetic_parameter_->in_shape1_[i]) {
      break_axis = i;
      break;
    }
  }
  if (break_axis < arithmetic_parameter_->ndim_) {
    for (size_t i = break_axis; i < arithmetic_parameter_->ndim_; i++) {
      if (arithmetic_parameter_->in_shape1_[i] != 1) {
        return false;
      }
    }
  }
  break_pos_ = break_axis;
  return true;
}

bool ArithmeticFP32Coder::IsBiasCalc() {
  int last_shape0 = arithmetic_parameter_->in_shape0_[arithmetic_parameter_->ndim_ - 1];
  int last_shape1 = arithmetic_parameter_->in_shape1_[arithmetic_parameter_->ndim_ - 1];
  if (arithmetic_parameter_->in_elements_num0_ > arithmetic_parameter_->in_elements_num1_) {
    return arithmetic_parameter_->in_elements_num1_ == last_shape1 && last_shape0 == last_shape1;
  } else if (arithmetic_parameter_->in_elements_num0_ < arithmetic_parameter_->in_elements_num1_) {
    return arithmetic_parameter_->in_elements_num0_ == last_shape0 && last_shape0 == last_shape1;
  }
  return false;
}

void ArithmeticFP32Coder::FreeConstTileBuff() {
  if (input0_broadcast_ && input0_ptr_ != nullptr) {
    input0_ptr_ = nullptr;
    input0_broadcast_ = false;
  }
  if (input1_broadcast_ && input1_ptr_ != nullptr) {
    input1_ptr_ = nullptr;
    input0_broadcast_ = false;
  }
}

int ArithmeticFP32Coder::ConstTensorBroadCast(CoderContext *const context) {
  // if const node need broadcast and all need-broadcast-node are const, broadcast in resize
  if (!arithmetic_parameter_->broadcasting_) {
    return RET_OK;
  }
  if (output_tensor_->Size() == 0) {
    return RET_OK;
  }
  // need broadcast both input
  if (arithmetic_parameter_->in_elements_num0_ != arithmetic_parameter_->out_elements_num_ &&
      arithmetic_parameter_->in_elements_num1_ != arithmetic_parameter_->out_elements_num_) {
    return RET_OK;
  }
  FreeConstTileBuff();
  NNaclFp32Serializer init_code;
  size_t w_buf_size = 0;
  Collect(context, {"wrapper/fp32/arithmetic_fp32_wrapper.h", "nnacl_c/fp32/arithmetic_fp32.h"},
          {"arithmetic_fp32_wrapper.c", "arithmetic_fp32.c"});
  if (input_tensor_->IsConst() &&
      arithmetic_parameter_->in_elements_num0_ != arithmetic_parameter_->out_elements_num_) {
    const size_t input0_tile_size =
      static_cast<size_t>(arithmetic_parameter_->out_elements_num_) * input_data_type_len_;
    input0_ptr_ = reinterpret_cast<float *>(
      allocator_->Malloc(kNumberTypeFloat32, kOnlineSize, kOnlinePackWeight, node_->name_ + "_input0_const_broadcast"));
    MS_CHECK_PTR(input0_ptr_);
    init_code.CodeBufferOffsetExpression(input0_ptr_, context->weight_name(), context->weight_offset_name(),
                                         context->weight_size_name(), input0_tile_size);
    w_buf_size += input0_tile_size;
    init_code.CodeArray("in_shape", arithmetic_parameter_->in_shape0_, arithmetic_parameter_->ndim_, true);
    init_code.CodeArray("in_stride", arithmetic_parameter_->in_strides0_, arithmetic_parameter_->ndim_, true);
    init_code.CodeArray("out_stride", arithmetic_parameter_->out_strides_, arithmetic_parameter_->ndim_, true);
    init_code.CodeArray("multiple", arithmetic_parameter_->multiples0_, arithmetic_parameter_->ndim_, true);
    init_code.CodeFunction("TileConstTensor", input_tensor_, input0_ptr_, arithmetic_parameter_->ndim_, "in_shape",
                           "in_stride", "out_stride", "multiple");
    input0_broadcast_ = true;
    arithmetic_parameter_->in_elements_num0_ = arithmetic_parameter_->out_elements_num_;
    arithmetic_parameter_->broadcasting_ = false;
  }
  if (filter_tensor_->IsConst() &&
      arithmetic_parameter_->in_elements_num1_ != arithmetic_parameter_->out_elements_num_) {
    const size_t input1_tile_size =
      static_cast<size_t>(arithmetic_parameter_->out_elements_num_) * input_data_type_len_;
    input1_ptr_ = reinterpret_cast<float *>(
      allocator_->Malloc(kNumberTypeFloat32, kOnlineSize, kOnlinePackWeight, node_->name_ + "_input1_const_broadcast"));
    MS_CHECK_PTR(input1_ptr_);
    init_code.CodeBufferOffsetExpression(input1_ptr_, context->weight_name(), context->weight_offset_name(),
                                         context->weight_size_name(), input1_tile_size);
    w_buf_size += input1_tile_size;
    init_code.CodeArray("in_shape", arithmetic_parameter_->in_shape1_, arithmetic_parameter_->ndim_, true);
    init_code.CodeArray("in_stride", arithmetic_parameter_->in_strides1_, arithmetic_parameter_->ndim_, true);
    init_code.CodeArray("out_stride", arithmetic_parameter_->out_strides_, arithmetic_parameter_->ndim_, true);
    init_code.CodeArray("multiple", arithmetic_parameter_->multiples1_, arithmetic_parameter_->ndim_, true);
    init_code.CodeFunction("TileConstTensor", filter_tensor_, input1_ptr_, arithmetic_parameter_->ndim_, "in_shape",
                           "in_stride", "out_stride", "multiple");
    input1_broadcast_ = true;
    arithmetic_parameter_->in_elements_num1_ = arithmetic_parameter_->out_elements_num_;
    arithmetic_parameter_->broadcasting_ = false;
  }
  context->AppendInitWeightSizeCode(w_buf_size);
  context->AppendInitCode(init_code.str());
  return RET_OK;
}

int ArithmeticFP32Coder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_MSG(input_tensors_.size() >= Num2, RET_ERROR, "ArithmeticFP32Coder input tensors size should >= 2");
  filter_tensor_ = input_tensors_.at(kWeightIndex);
  MS_CHECK_PTR(filter_tensor_);
  MS_CHECK_RET_CODE(CheckDataType(), "ArithmeticFP32Coder check datatype fail");
  MS_CHECK_PTR(parameter_);
  arithmetic_parameter_ = reinterpret_cast<ArithmeticParameter *>(parameter_);
  max_dims_ = sizeof(arithmetic_parameter_->in_shape0_) / sizeof(int);
  auto primitive_type = arithmetic_parameter_->op_parameter_.type_;
  if (primitive_type == schema::PrimitiveType_Eltwise) {
    switch (arithmetic_parameter_->eltwise_mode_) {
      case schema::EltwiseMode_PROD:
        primitive_type = schema::PrimitiveType_MulFusion;
        break;
      case schema::EltwiseMode_SUM:
        primitive_type = schema::PrimitiveType_AddFusion;
        break;
      case schema::EltwiseMode_MAXIMUM:
        primitive_type = schema::PrimitiveType_Maximum;
        break;
      default:
        MS_LOG(ERROR) << "Eltwise mode not support, mode:" << arithmetic_parameter_->eltwise_mode_;
        return RET_ERROR;
    }
  }
  InitRunFunction(primitive_type);
  MS_CHECK_RET_CODE(ReSize(context), "do arithmetic ReSize fail!");
  return RET_OK;
}

void ArithmeticFP32Coder::CollectFilesForFunc(CoderContext *const context) {
  CollectCommonWrapperFiles(context);
  if (IsSubOperation()) {
    CollectSubFiles(context);
  } else if (IsAddOperation()) {
    CollectAddFiles(context);
  } else if (IsMulOperation()) {
    CollectMulFiles(context);
  } else if (IsAddReluOperation()) {
    CollectAddReluFiles(context);
  } else if (IsDivOperation()) {
    CollectDivFiles(context);
  } else if (IsCompareOperation()) {
    CollectCompareFiles(context);
  } else if (IsSquaredDifferenceOperation()) {
    CollectSquaredDifferenceFiles(context);
  } else {
    CollectDefaultArithmeticFiles(context);
  }
}

void ArithmeticFP32Coder::CollectCommonWrapperFiles(CoderContext *const context) {
  Collect(context,
          {
            "wrapper/fp32/arithmetic_fp32_wrapper.h",
            "nnacl_c/fp32/arithmetic_fp32.h",
          },
          {
            "arithmetic_base.c",
            "arithmetic_fp32.c",
            "arithmetic_fp32_wrapper.c",
            "arithmetic_fp32.c",
            "arithmetic_base.c",
          });
}

bool ArithmeticFP32Coder::IsSubOperation() {
  return arithmetic_opt_run_ == "ElementOptSub" || arithmetic_run_ == "ElementSub";
}

void ArithmeticFP32Coder::CollectSubFiles(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/sub_fp32.h",
          },
          {
            "sub_fp32.c",
          });
}

bool ArithmeticFP32Coder::IsAddOperation() {
  return arithmetic_opt_run_ == "ElementOptAdd" || arithmetic_run_ == "ElementAdd";
}

void ArithmeticFP32Coder::CollectAddFiles(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/add_fp32.h",
          },
          {
            "add_fp32.c",
            "arithmetic_fp32.c",
            "arithmetic_base.c",
          });
}

bool ArithmeticFP32Coder::IsMulOperation() {
  return arithmetic_opt_run_ == "ElementOptMul" || arithmetic_run_ == "ElementMul" ||
         arithmetic_run_ == "ElementMulRelu" || arithmetic_run_ == "ElementMulRelu6";
}

void ArithmeticFP32Coder::CollectMulFiles(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/mul_fp32.h",
          },
          {
            "mul_fp32.c",
          });
}

bool ArithmeticFP32Coder::IsAddReluOperation() { return arithmetic_run_ == "ElementAddRelu"; }

void ArithmeticFP32Coder::CollectAddReluFiles(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/add_fp32.h",
          },
          {
            "add_fp32.c",
          });
}

bool ArithmeticFP32Coder::IsDivOperation() {
  return arithmetic_run_ == "ElementDivRelu6" || arithmetic_run_ == "ElementDivRelu" || arithmetic_run_ == "ElementDiv";
}

void ArithmeticFP32Coder::CollectDivFiles(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/div_fp32.h",
          },
          {
            "div_fp32.c",
          });
}

bool ArithmeticFP32Coder::IsCompareOperation() {
  return arithmetic_run_ == "ElementEqualFp32" || arithmetic_run_bool_ == "ElementEqualBool" ||
         arithmetic_run_ == "ElementNotEqualFp32" || arithmetic_run_bool_ == "ElementNotEqualBool" ||
         arithmetic_run_ == "ElementLessFp32" || arithmetic_run_ == "ElementLessEqualFp32" ||
         arithmetic_run_ == "ElementGreaterFp32" || arithmetic_run_ == "ElementGreaterEqualFp32";
}

bool ArithmeticFP32Coder::IsSquaredDifferenceOperation() { return arithmetic_run_ == "ElementSquaredDifference"; }

void ArithmeticFP32Coder::CollectCompareFiles(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/arithmetic_compare_fp32.h",
          },
          {
            "arithmetic_compare_fp32.c",
          });
}

void ArithmeticFP32Coder::CollectSquaredDifferenceFiles(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/squared_difference.h",
            "nnacl_c/fp32/sub_fp32.h",
            "nnacl_c/fp32/mul_fp32.h",
          },
          {
            "squared_difference.c",
            "sub_fp32.c",
            "mul_fp32.c",
          });
}

void ArithmeticFP32Coder::CollectDefaultArithmeticFiles(CoderContext *const context) {
  Collect(context,
          {
            "nnacl_c/fp32/arithmetic_fp32.h",
          },
          {
            "arithmetic_fp32.c",
          });
}

int ArithmeticFP32Coder::ExecuteCode(const std::string &input0, const std::string &input1, const std::string &output,
                                     int size, bool is_opt, CoderContext *const context,
                                     NNaclFp32Serializer *const code) {
  if (arithmetic_func_str_.empty() || arithmetic_func_str_ == "()" || arithmetic_func_str_ == "(void *)()" ||
      arithmetic_func_str_ == "(uint8_t *)()") {
    MS_LOG(ERROR) << "" << arithmetic_func_str_;
    return RET_ERROR;
  }
  code->CodeStruct("arithmetic_parameter", *arithmetic_parameter_);
  if (support_parallel_) {
    code->CodeBaseStruct("ArithmeticFp32Args", kRunArgs, input0, input1, output, size, is_opt, arithmetic_func_type_,
                         arithmetic_func_str_, "&arithmetic_parameter", gThreadNum);
    code->CodeFunction(kParallelLaunch, "ArithmeticFp32Run", kRunArgsAddr, gThreadNum);
  } else {
    code->CodeFunction("ArithmeticExecute", input0, input1, output, size, is_opt, arithmetic_func_type_,
                       arithmetic_func_str_, "&arithmetic_parameter");
  }
  context->AppendCode(code->str());
  return RET_OK;
}

int ArithmeticFP32Coder::BatchScalarCalc(int task_id, CoderContext *const context, NNaclFp32Serializer *const code) {
  if (break_pos_ < 1) {
    return RET_ERROR;
  }
  if (support_parallel_) {
    thread_num_ = 1;
  }
  int batch = arithmetic_parameter_->out_elements_num_ / arithmetic_parameter_->out_strides_[break_pos_ - 1];
  int batch_per_thread = UP_DIV(batch, thread_num_);

  int start_batch = batch_per_thread * task_id;
  int end_batch = MSMIN(start_batch + batch_per_thread, batch);
  int batch_size = end_batch - start_batch;

  int stride0 = arithmetic_parameter_->in_strides0_[break_pos_ - 1] * input_data_type_len_;
  int stride1 = arithmetic_parameter_->in_strides1_[break_pos_ - 1] * input_data_type_len_;
  int out_stride = arithmetic_parameter_->out_strides_[break_pos_ - 1] * output_data_type_len_;

  int offset0 = stride0 * start_batch;
  int offset1 = stride1 * start_batch;
  int out_offset = out_stride * start_batch;

  arithmetic_wrapper_info_ = {offset0, stride0, offset1, stride1, out_offset, out_stride, arithmetic_func_type_};
  code->CodeStruct("arithmetic_wrapper_info", arithmetic_wrapper_info_);
  std::string param_name = "arithmetic_parameter";
  code->CodeStruct(param_name, *arithmetic_parameter_);
  if (support_parallel_) {
    *code << "    " << param_name << ".op_parameter_.thread_num_ = 1;\n";
  }
  code->CodeFunction("BatchScalarCalc", wrap_uint8(input0_ptr_str_), wrap_uint8(input1_ptr_str_),
                     wrap_uint8(output_ptr_str_), batch_size, arithmetic_parameter_->out_strides_[break_pos_ - 1], true,
                     arithmetic_func_str_, "&arithmetic_wrapper_info", "&arithmetic_parameter");
  context->AppendCode(code->str());
  return RET_OK;
}

int ArithmeticFP32Coder::BiasCalc(int task_id, CoderContext *const context, NNaclFp32Serializer *const code) {
  MS_CHECK_TRUE_RET(arithmetic_parameter_->ndim_ > 0 && arithmetic_parameter_->ndim_ <= ARITHMETIC_SUPPORT_DIMS_NUM,
                    RET_ERROR);
  if (support_parallel_) {
    thread_num_ = 1;
  }
  int last_shape = arithmetic_parameter_->out_shape_[arithmetic_parameter_->ndim_ - 1];
  int batch = arithmetic_parameter_->out_elements_num_ / last_shape;
  int batch_per_thread = UP_DIV(batch, thread_num_);

  int start_batch = batch_per_thread * task_id;
  int end_batch = MSMIN(start_batch + batch_per_thread, batch);
  int batch_size = end_batch - start_batch;

  int in_stride = last_shape * input_data_type_len_;
  int out_stride = last_shape * output_data_type_len_;
  int in_offset = start_batch * in_stride;
  int out_offset = start_batch * out_stride;
  std::string param_name = "arithmetic_parameter";
  code->CodeStruct(param_name, *arithmetic_parameter_);
  if (support_parallel_) {
    *code << "    " << param_name << ".op_parameter_.thread_num_ = 1;\n";
  }
  if (arithmetic_parameter_->in_elements_num0_ > arithmetic_parameter_->in_elements_num1_) {
    arithmetic_wrapper_info_ = {in_offset, in_stride, 0, 0, out_offset, out_stride, arithmetic_func_type_};
    code->CodeStruct("arithmetic_wrapper_info", arithmetic_wrapper_info_);
    code->CodeFunction("BatchScalarCalc", wrap_uint8(input0_ptr_str_), wrap_uint8(input1_ptr_str_),
                       wrap_uint8(output_ptr_str_), batch_size, last_shape, false, arithmetic_func_str_,
                       "&arithmetic_wrapper_info", "&arithmetic_parameter");
  } else {
    arithmetic_wrapper_info_ = {0, 0, in_offset, in_stride, out_offset, out_stride, arithmetic_func_type_};
    code->CodeStruct("arithmetic_wrapper_info", arithmetic_wrapper_info_);
    code->CodeFunction("BatchScalarCalc", wrap_uint8(input0_ptr_str_), wrap_uint8(input1_ptr_str_),
                       wrap_uint8(output_ptr_str_), batch_size, last_shape, false, arithmetic_func_str_,
                       "&arithmetic_wrapper_info", "&arithmetic_parameter");
  }
  context->AppendCode(code->str());
  return RET_OK;
}

int ArithmeticFP32Coder::BroadcastRun(const std::string &input0, const std::string &input1, const std::string &output,
                                      int dim, int out_count, int out_thread_stride, CoderContext *const context,
                                      NNaclFp32Serializer *const code) {
  code->CodeStruct("arithmetic_parameter", *arithmetic_parameter_);
  code->CodeFunction("BroadcastRun", wrap_uint8(input0_ptr_str_), wrap_uint8(input1_ptr_str_),
                     wrap_uint8(output_ptr_str_), dim, out_count, out_thread_stride, break_pos_, input_data_type_len_,
                     output_data_type_len_, arithmetic_func_type_, arithmetic_func_str_, "&arithmetic_parameter");
  context->AppendCode(code->str());
  return RET_OK;
}

static bool judgeSingleBroadcast(ArithmeticParameter *arithmetic_parameter, int &repeat_num, bool &broadcastIn0,
                                 int &out_num, int &inner_num) {
  int broadcast_count = 0;
  int broadcast_axis = -1;
  for (size_t i = 0; i < arithmetic_parameter->ndim_; i++) {
    if (arithmetic_parameter->in_shape0_[i] == arithmetic_parameter->in_shape1_[i]) {
      continue;
    }
    broadcast_count++;
    broadcast_axis = i;
  }
  if (broadcast_count != 1) {
    return false;
  }
  out_num = 1;
  inner_num = 1;
  for (int i = 0; i < broadcast_axis; i++) {
    out_num *= arithmetic_parameter->in_shape0_[i];
  }
  if (arithmetic_parameter->in_shape0_[broadcast_axis] > arithmetic_parameter->in_shape1_[broadcast_axis]) {
    broadcastIn0 = false;
    repeat_num = arithmetic_parameter->in_shape0_[broadcast_axis] / arithmetic_parameter->in_shape1_[broadcast_axis];
    inner_num *= arithmetic_parameter->in_shape1_[broadcast_axis];
  } else {
    broadcastIn0 = true;
    repeat_num = arithmetic_parameter->in_shape1_[broadcast_axis] / arithmetic_parameter->in_shape0_[broadcast_axis];
    inner_num *= arithmetic_parameter->in_shape0_[broadcast_axis];
  }
  for (size_t i = broadcast_axis + 1; i < arithmetic_parameter->ndim_; i++) {
    inner_num *= arithmetic_parameter->in_shape0_[i];
  }
  return true;
}

bool ArithmeticFP32Coder::CodeMinimalMode(NNaclFp32Serializer &code, CoderContext *const context) {
  int repeat_num = 1;
  bool broadcastIn0 = false;
  int out_num = 1;
  int inner_num = 1;
  // no broadcast: identical element counts - call the elementwise op directly,
  // no ArithmeticParameter struct and no ArithmeticExecute dispatch
  if (!arithmetic_parameter_->broadcasting_ && !arithmetic_run_.empty() &&
      arithmetic_parameter_->in_elements_num0_ == arithmetic_parameter_->out_elements_num_ &&
      arithmetic_parameter_->in_elements_num1_ == arithmetic_parameter_->out_elements_num_) {
    code.CodeFunction(arithmetic_run_, input0_ptr_str_, input1_ptr_str_, output_ptr_str_,
                      arithmetic_parameter_->out_elements_num_);
    context->AppendCode(code.str());
    return true;
  }
  if (judgeSingleBroadcast(arithmetic_parameter_, repeat_num, broadcastIn0, out_num, inner_num)) {
    if (broadcastIn0) {
      code.CodeFunction("BroadcastRunSingleRepeatIn0", input0_ptr_str_, input1_ptr_str_, output_ptr_str_,
                        arithmetic_func_str_, repeat_num, out_num, inner_num);
    } else {
      code.CodeFunction("BroadcastRunSingleRepeatIn1", input0_ptr_str_, input1_ptr_str_, output_ptr_str_,
                        arithmetic_func_str_, repeat_num, out_num, inner_num);
    }
    context->AppendCode(code.str());
    return true;
  }
  return false;
}

int ArithmeticFP32Coder::DoCode(CoderContext *const context) {
  int element_num = output_tensor_->ElementsNum();
  int stride = UP_DIV(element_num, thread_num_);
  int count = element_num;
  if (count <= 0) {
    return RET_OK;
  }
  int offset = stride * kDefaultTaskId * input_data_type_len_;
  if (input0_broadcast_) {
    input0_ptr_str_ = allocator_->GetRuntimeAddr(input0_ptr_);
  } else {
    input0_ptr_str_ = allocator_->GetRuntimeAddr(input_tensor_, input_tensor_->IsConst());
  }
  if (input1_broadcast_) {
    input1_ptr_str_ = allocator_->GetRuntimeAddr(input1_ptr_);
  } else {
    input1_ptr_str_ = allocator_->GetRuntimeAddr(filter_tensor_, filter_tensor_->IsConst());
  }
  output_ptr_str_ = allocator_->GetRuntimeAddr(output_tensor_);
  NNaclFp32Serializer code;
  CollectFilesForFunc(context);
  if (IsScalarClac()) {
    ChooseArithmeticFunc(true);
    if (arithmetic_parameter_->in_elements_num0_ == 1) {
      return ExecuteCode(wrap_uint8(input0_ptr_str_), wrap_offset(wrap_uint8(input1_ptr_str_), offset),
                         wrap_offset(wrap_uint8(output_ptr_str_), offset), count, true, context, &code);
    } else if (arithmetic_parameter_->in_elements_num1_ == 1) {
      return ExecuteCode(wrap_offset(wrap_uint8(input0_ptr_str_), offset), wrap_void(input1_ptr_str_),
                         wrap_offset(wrap_uint8(output_ptr_str_), offset), count, true, context, &code);
    }
  }

  // run opt function, every batch one of input is scalar
  if (IsBatchScalarCalc()) {
    // a per-batch scalar input is a single-broadcast-axis shape: the minimal
    // repeat walker replaces the opt-fn + wrapper-info dispatch. Needs the plain
    // elementwise fn (4 args), so choose with opt=false here.
    if (Configurator::GetInstance()->micro_minimal()) {
      ChooseArithmeticFunc(false);
      if (CodeMinimalMode(code, context)) {
        return RET_OK;
      }
    }
    ChooseArithmeticFunc(true);
    return BatchScalarCalc(kDefaultTaskId, context, &code);
  }

  // each batch is eltwise calculation
  if (IsBiasCalc()) {
    ChooseArithmeticFunc(false);
    return BiasCalc(kDefaultTaskId, context, &code);
  }

  // need broadcast in runtime
  if (arithmetic_parameter_->broadcasting_) {
    ChooseArithmeticFunc(false);
    stride = UP_DIV(outside_, thread_num_);
    int out_count = MSMIN(stride, outside_ - stride * kDefaultTaskId);
    if (out_count <= 0) {
      return RET_OK;
    }
    if (Configurator::GetInstance()->micro_minimal() && CodeMinimalMode(code, context)) {
      return RET_OK;
    }
    return BroadcastRun(input0_ptr_str_, input1_ptr_str_, output_ptr_str_, 0, out_count, stride * kDefaultTaskId,
                        context, &code);
  }
  // all elements eltwise calculation
  ChooseArithmeticFunc(false);
  if (Configurator::GetInstance()->micro_minimal() && CodeMinimalMode(code, context)) {
    return RET_OK;
  }
  return ExecuteCode(wrap_offset(wrap_uint8(input0_ptr_str_), offset), wrap_offset(wrap_uint8(input1_ptr_str_), offset),
                     wrap_offset(wrap_uint8(output_ptr_str_), offset), count, false, context, &code);
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_AddFusion, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_MulFusion, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_AddFusion, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_SubFusion, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_DivFusion, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_RealDiv, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeBool, PrimitiveType_LogicalAnd, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeBool, PrimitiveType_LogicalOr, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeBool, PrimitiveType_LogicalXor, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Maximum, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Minimum, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_FloorDiv, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_FloorMod, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Mod, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt32, PrimitiveType_Mod, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_SquaredDifference,
                   CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Equal, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeBool, PrimitiveType_Equal, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_NotEqual, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeBool, PrimitiveType_NotEqual, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Less, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_LessEqual, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Greater, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_GreaterEqual, CPUOpCoderCreator<ArithmeticFP32Coder>)

REG_OPERATOR_CODER(kAllTargets, kNumberTypeFloat32, PrimitiveType_Eltwise, CPUOpCoderCreator<ArithmeticFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
