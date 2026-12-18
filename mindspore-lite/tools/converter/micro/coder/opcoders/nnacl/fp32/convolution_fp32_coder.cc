/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "coder/opcoders/nnacl/fp32/convolution_fp32_coder.h"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "coder/config.h"
#include "coder/opcoders/nnacl/fp32/convolution_winograd_fp32_coder.h"
#include "nnacl_c/fp32/winograd_utils.h"
#include "coder/opcoders/file_collector.h"
#include "coder/log.h"
#include "coder/opcoders/parallel.h"
#include "src/common/version_manager.h"
#include "coder/opcoders/nnacl/dequant/de_quant.h"

using mindspore::schema::PrimitiveType_Conv2DFusion;
namespace mindspore::lite::micro::nnacl {
namespace {
void CodeStaticArray(NNaclFp32Serializer *code, const std::string &type, const std::string &name,
                     const std::vector<int> &values) {
  *code << "    static const " << type << " " << name << "[" << values.size() << "] = {";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      *code << ", ";
    }
    *code << values[i];
  }
  *code << "};\n";
}
}  // namespace

bool ConvolutionFP32Coder::UseLowMemoryConv() const {
  // A weight-quantized model needs the init-time dequantization, which is tied to the packed kernels.
  return (target_ == kRiscV || target_ == kARM32 || Configurator::GetInstance()->micro_minimal()) && !de_quant_flag_;
}

bool ConvolutionFP32Coder::IsConv1dGeom() const {
  const auto &in_shape = input_tensors_.at(kInputIndex)->shape();
  const auto &out_shape = output_tensors_.at(kOutputIndex)->shape();
  return in_shape.size() == DIMENSION_4D && out_shape.size() == DIMENSION_4D && in_shape[kNHWC_N] == 1 &&
         in_shape[kNHWC_H] == 1 && out_shape[kNHWC_N] == 1 && out_shape[kNHWC_H] == 1;
}

int ConvolutionFP32Coder::InitTmpBuffer() {
  int in_channel = conv_param_->input_channel_;
  if (UseLowMemoryConv()) {
    // The 1D short cut reads the input in place. Otherwise only one row2col tile is needed,
    // the low-memory kernel is single-threaded and needs no col-major buffer.
    if (IsConv1dGeom()) {
      return RET_OK;
    }
    packed_input_size_ = static_cast<size_t>(conv_param_->kernel_h_) * conv_param_->kernel_w_ * in_channel * C12NUM *
                         DataTypeSize(data_type_);
    packed_input_ = allocator_->Malloc(data_type_, packed_input_size_, kWorkspace);
    MS_CHECK_PTR(packed_input_);
    return RET_OK;
  }
  int uint_size = conv_param_->kernel_h_ * conv_param_->kernel_w_ * in_channel * C12NUM * thread_num_;
  packed_input_size_ = uint_size * DataTypeSize(data_type_);
  packed_input_ = allocator_->Malloc(data_type_, packed_input_size_, kWorkspace);
  MS_CHECK_PTR(packed_input_);
  col_major_input_size_ = uint_size * DataTypeSize(data_type_);
  col_major_input_ = allocator_->Malloc(data_type_, col_major_input_size_, kWorkspace);
  MS_CHECK_PTR(col_major_input_);
  return RET_OK;
}

int ConvolutionFP32Coder::Prepare(CoderContext *const context) {
  MS_CHECK_RET_CODE(Conv2DBaseCoder::Init(), "Conv2DBaseCoder::Init() failed.");
  if (input_tensor_->data_type() == kNumberTypeFloat32) {
    de_quant_flag_ = Dequant::GetInstance()->CheckDequantFlag(filter_tensor_);
  }
  MS_CHECK_RET_CODE(InitWeightBias(context), "Init weight bias failed.");
  return Resize();
}

int ConvolutionFP32Coder::Resize() {
  MS_CHECK_RET_CODE(Conv2DBaseCoder::CheckResizeValid(), "Resize is invalid.");
  MS_CHECK_RET_CODE(Conv2DBaseCoder::Init(), "init failed.");
  MS_CHECK_RET_CODE(InitTmpBuffer(), "init tmp buffer failed.");
  return RET_OK;
}

int ConvolutionFP32Coder::InitWeightBias(CoderContext *const context) {
  int kernel_h = filter_tensor_->Height();
  int kernel_w = filter_tensor_->Width();
  int in_channel = filter_tensor_->Channel();
  int out_channel = filter_tensor_->Batch();
  conv_param_->input_channel_ = in_channel;
  conv_param_->output_channel_ = out_channel;
  if (UseLowMemoryConv()) {
    // The low-memory kernels read the original row-major weight and the bias tensor directly.
    return RET_OK;
  }
  int kernel_plane = kernel_h * kernel_w;
  int oc_block = C8NUM;
  if (target_ == kARM32) {
    oc_block = C4NUM;
  }
  int oc_block_num = UP_ROUND(out_channel, oc_block);
  int pack_weight_size = oc_block_num * in_channel * kernel_plane;
  pack_weight_size_ = pack_weight_size * DataTypeSize(data_type_);
  packed_weight_ = allocator_->Malloc(data_type_, kOnlineSize, kOnlinePackWeight);
  MS_CHECK_PTR(packed_weight_);
  auto out_channel_size = static_cast<size_t>(out_channel);

  NNaclFp32Serializer init_code;

  std::string ori_weight_addr = allocator_->GetRuntimeAddr(filter_tensor_);
  std::string init_weight_str = ori_weight_addr;
  if (de_quant_flag_) {
    init_weight_str = Dequant::GetInstance()->de_quant_buffer_str();
    std::string de_quant_function = Dequant::GetInstance()->GetMicroDeQuantFunction(filter_tensor_, ori_weight_addr);
    init_code << de_quant_function;
  }
  size_t w_buf_size = 0;
  w_buf_size += pack_weight_size_;

  init_code.CodeBufferOffsetExpression(packed_weight_, context->weight_name(), context->weight_offset_name(),
                                       context->weight_size_name(), pack_weight_size_);
  if (target_ == kARM32) {
    init_code.CodeFunction("RowMajor2Col4Major", init_weight_str, packed_weight_, out_channel_size,
                           in_channel * kernel_plane);
  } else {
    init_code.CodeFunction("RowMajor2Col8Major", init_weight_str, packed_weight_, out_channel_size,
                           in_channel * kernel_plane);
  }

  if (input_tensors_.size() == kInputSize2) {
    auto bias_data_size = static_cast<size_t>(oc_block_num * DataTypeSize(data_type_));
    bias_data_ = allocator_->Malloc(data_type_, kOnlineSize, kOnlinePackWeight);
    MS_CHECK_PTR(bias_data_);
    init_code.CodeBufferOffsetExpression(bias_data_, context->weight_name(), context->weight_offset_name(),
                                         context->weight_size_name(), bias_data_size);
    w_buf_size += bias_data_size;
    std::string bias_tensor_str = allocator_->GetRuntimeAddr(bias_tensor_);
    init_code.CodeFunction("memcpy", bias_data_, bias_tensor_str, out_channel_size * DataTypeSize(data_type_));
  }

  context->AppendInitWeightSizeCode(w_buf_size);
  context->AppendInitCode(init_code.str());
  return RET_OK;
}

void ConvolutionFP32Coder::CollectFilesForFunc(CoderContext *const context) {
  if (UseLowMemoryConv()) {
    Collect(context, {"nnacl_c/fp32/conv_common_fp32_low_memory.h"},
            {"conv_common_fp32_low_memory.c", "conv_1d_low_memory.c", "matmul_fp32.c"});
    return;
  }
  if (target_ == kARM32) {
    Collect(context, {}, {},
            {
              "MatmulFp32.S",
              "MatmulFp32Opt.S",
              "PreSum4x16Int8Peroc.S",
              "MatVecMulFp32.S",
              "PreSum4x16Int8Pert.S",
              "IndirectGemmInt16to32_8x4.S",
              "MatmulInt8.S",
              "MatmulFp32Opt12x4.S",
            });
  } else if (target_ == kARM64) {
    Collect(context, {}, {},
            {
              "BigMatmulFp32Opt.S",
              "MatmulFp32.S",
              "MatmulFp32Opt.S",
              "MatmulFp32OptRow4.S",
              "MatmulFp32OptRow8.S",
              "MatmulFp32OptRow12.S",
              "PreSum4x16Int8Peroc.S",
              "MatVecMulFp32.S",
              "PreSum4x16Int8Peroc.S",
              "PreSum4x16Int8Pert.S",
              "IndirectGemmInt16to32_8x4.S",
              "MatmulInt8.S",
            });
  }
  Collect(context,
          {
            "nnacl_c/fp32/conv_common_fp32.h",
            "nnacl_c/fp32/matmul_fp32.h",
            "nnacl_c/conv_parameter.h",
            "nnacl_c/op_base.h",
          },
          {
            "common_func.c",
            "conv_common_fp32.c",
            "matmul_fp32.c",
            "pack_fp32.c",
          });
  if (de_quant_flag_) {
    Collect(context,
            {
              "wrapper/fp32/dequant_int8_to_fp32_wrapper.h",
            },
            {
              "dequant_int8_to_fp32_wrapper.c",
            });
  }
  if (support_parallel_) {
    Collect(context, {"wrapper/fp32/conv_fp32_wrapper.h"}, {"conv_fp32_wrapper.c"});
  }
}

int ConvolutionFP32Coder::DoCode(CoderContext *const context) {
  CollectFilesForFunc(context);
  if (UseLowMemoryConv()) {
    return CodeLowMemoryConv(context);
  }

  NNaclFp32Serializer code;
  // call the op function
  auto packed_input_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float *>(packed_input_));
  auto col_major_input_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float *>(col_major_input_));
  auto packed_weight_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float *>(packed_weight_));
  code.CodeFunction("memset", packed_input_str, "0", packed_input_size_);
  code.CodeFunction("memset", col_major_input_str, "0", col_major_input_size_);
  code.CodeStruct("conv_parameter", *conv_param_);
  if (support_parallel_) {
    code.CodeBaseStruct("ConvFp32Args", kRunArgs, input_tensor_, packed_input_str, packed_weight_str, bias_data_,
                        col_major_input_str, output_tensor_, "&conv_parameter");
    code.CodeFunction(kParallelLaunch, "ConvFp32Run", kRunArgsAddr, "conv_parameter.thread_num_");
  } else {
    code.CodeFunction("ConvFp32", input_tensor_, packed_input_str, packed_weight_str, bias_data_, col_major_input_str,
                      output_tensor_, kDefaultTaskId, "&conv_parameter");
  }
  context->AppendCode(code.str());
  return RET_OK;
}

int ConvolutionFP32Coder::CodeLowMemoryConv(CoderContext *const context) {
  NNaclFp32Serializer code;
  if (!IsConv1dGeom()) {
    // ConvFp32LowMemory clears every im2col tile by itself, so the workspace needs no memset here.
    auto row2col_str = MemoryAllocator::GetInstance()->GetRuntimeAddr(static_cast<float *>(packed_input_));
    code.CodeStruct("conv_parameter", *conv_param_);
    code.CodeFunction("ConvFp32LowMemory", input_tensor_, row2col_str, filter_tensor_, bias_tensor_, output_tensor_,
                      "&conv_parameter");
    context->AppendCode(code.str());
    return RET_OK;
  }

  const auto &in_shape = input_tensors_.at(kInputIndex)->shape();
  const auto &out_shape = output_tensors_.at(kOutputIndex)->shape();
  std::vector<int> dims = {conv_param_->kernel_w_, conv_param_->stride_w_, conv_param_->dilation_w_,
                           conv_param_->pad_l_};
  dims.insert(dims.end(), in_shape.begin(), in_shape.end());
  dims.insert(dims.end(), out_shape.begin(), out_shape.end());
  bool fits_u8 = std::all_of(dims.begin(), dims.end(), [](int v) { return v >= 0 && v <= UINT8_MAX; });
  if (fits_u8) {
    Conv1DInferParameter infer_param = {static_cast<uint8_t>(conv_param_->kernel_w_),
                                        static_cast<uint8_t>(conv_param_->stride_w_),
                                        static_cast<uint8_t>(conv_param_->dilation_w_),
                                        static_cast<uint8_t>(conv_param_->pad_l_),
                                        conv_param_->act_type_,
                                        conv_param_->leaky_alpha_};
    code.CodeStruct("conv_parameter", infer_param);
    CodeStaticArray(&code, "uint8_t", "input_shape", in_shape);
    CodeStaticArray(&code, "uint8_t", "output_shape", out_shape);
    code.CodeFunction("Conv1DFp32LowMemory", input_tensor_, filter_tensor_, bias_tensor_, output_tensor_, "input_shape",
                      "output_shape", "conv_parameter");
  } else {
    Conv1DInferParameter32 infer_param = {conv_param_->kernel_w_, conv_param_->stride_w_, conv_param_->dilation_w_,
                                          conv_param_->pad_l_,    conv_param_->act_type_, conv_param_->leaky_alpha_};
    code.CodeStruct("conv_parameter", infer_param);
    CodeStaticArray(&code, "int32_t", "input_shape", in_shape);
    CodeStaticArray(&code, "int32_t", "output_shape", out_shape);
    code.CodeFunction("Conv1DFp32LowMemory32", input_tensor_, filter_tensor_, bias_tensor_, output_tensor_,
                      "input_shape", "output_shape", "conv_parameter");
  }
  context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro::nnacl
