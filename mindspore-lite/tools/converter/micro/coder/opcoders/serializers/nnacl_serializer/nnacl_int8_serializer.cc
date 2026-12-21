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
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"

#include <stdio.h>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>    // lrint
#include <cstdint>  // int32_t
#include <limits>   // numeric_limits

#include "src/common/log_adapter.h"
#include "coder/opcoders/parallel.h"
#include "coder/log.h"

namespace mindspore::lite::micro::nnacl {

void FloatToInt32(const float *input, int32_t *output, size_t size) {
  if (output == nullptr) {
    MS_LOG(ERROR) << "output is nullptr";
    return;
  }
  for (size_t i = 0; i < size; ++i) {
    output[i] = static_cast<int32_t>(round(input[i]));
  }
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ::ConvQuantArg &conv_quant_arg) {
  size_t filter_arg_num = conv_quant_arg.filter_arg_num_;
  QuantArg *filter_quant_args = conv_quant_arg.filter_quant_args_;
  std::vector<float> scale_ratio_fp(filter_arg_num);
  float input_scale[1];
  input_scale[0] = conv_quant_arg.input_quant_args_[0].scale_;
  float output_scale[1];
  output_scale[0] = conv_quant_arg.output_quant_args_[0].scale_;
  for (size_t i = 0; i < filter_arg_num; i++) {
    scale_ratio_fp[i] = output_scale[0] / (input_scale[0] * filter_quant_args[i].scale_);
  }
  std::vector<int32_t> scale_ratio_int32(filter_arg_num);
  FloatToInt32(scale_ratio_fp.data(), scale_ratio_int32.data(), filter_arg_num);
  CodeArray(name, scale_ratio_int32.data(), filter_arg_num, true);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ConvParameter &conv_parameter) {
  const ConvQuantArg &quant_arg = conv_parameter.conv_quant_arg_;
  std::string quant_arg_in = name + "_quant_arg_in";
  std::string quant_arg_w = name + "_quant_arg_w";
  std::string quant_arg_out = name + "_quant_arg_out";
  CodeArray(quant_arg_in, quant_arg.input_quant_args_, quant_arg.input_arg_num_, false);
  CodeArray(quant_arg_w, quant_arg.filter_quant_args_, quant_arg.filter_arg_num_, false);
  CodeArray(quant_arg_out, quant_arg.output_quant_args_, quant_arg.output_arg_num_, false);

  std::string real_multiplier = name + "_real_multiplier";
  std::string left_shift = name + "_left_shift";
  std::string right_shift = name + "_right_shift";
  std::string quant_multiplier = name + "_quant_multiplier";
  CodeArray(real_multiplier, quant_arg.real_multiplier_, quant_arg.filter_arg_num_, false);
  CodeArray(left_shift, quant_arg.left_shift_, quant_arg.filter_arg_num_, false);
  CodeArray(right_shift, quant_arg.right_shift_, quant_arg.filter_arg_num_, false);
  CodeArray(quant_multiplier, quant_arg.quant_multiplier_, quant_arg.filter_arg_num_, false);

  std::string out_act_min = name + "_out_act_min";
  std::string out_act_max = name + "_out_act_max";
  CodeArray(out_act_min, quant_arg.out_act_min_, 1, false);
  CodeArray(out_act_max, quant_arg.out_act_max_, 1, false);

  std::string conv_quant_arg = name + "_conv_quant_arg";

  CodeBaseStruct<false>("ConvQuantArg", conv_quant_arg, quant_arg.round_mode_, quant_arg.quant_multiplier_mode_,
                        quant_arg_in, quant_arg_w, quant_arg_out, real_multiplier, left_shift, right_shift,
                        quant_multiplier, out_act_min, out_act_max, quant_arg.input_arg_num_, quant_arg.filter_arg_num_,
                        quant_arg.output_arg_num_, quant_arg.per_channel_);
  code << "    int thread_num = MSMIN(" << gThreadNum << ", " << conv_parameter.output_h_ << ");\n";
  CodeBaseStruct<false>("ConvParameter", name, conv_parameter.op_parameter_, conv_quant_arg, conv_parameter.kernel_h_,
                        conv_parameter.kernel_w_, conv_parameter.stride_h_, conv_parameter.stride_w_,
                        conv_parameter.dilation_h_, conv_parameter.dilation_w_, conv_parameter.pad_u_,
                        conv_parameter.pad_d_, conv_parameter.pad_l_, conv_parameter.pad_r_, conv_parameter.group_,
                        conv_parameter.tile_num_, conv_parameter.input_batch_, conv_parameter.input_h_,
                        conv_parameter.input_w_, conv_parameter.input_channel_, conv_parameter.output_batch_,
                        conv_parameter.output_h_, conv_parameter.output_w_, conv_parameter.output_channel_,
                        "thread_num", conv_parameter.input_unit_, conv_parameter.output_unit_, conv_parameter.pad_mode_,
                        conv_parameter.act_type_, conv_parameter.leaky_alpha_, conv_parameter.channel_multiplie_,
                        conv_parameter.output_padding_w_, conv_parameter.output_padding_h_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const MicroMatmulParameter &micro_matmul_parameter) {
  CodeBaseStruct<false>("MicroMatmulParameter", name, micro_matmul_parameter.act_type_,
                        micro_matmul_parameter.thread_num_, micro_matmul_parameter.row_, micro_matmul_parameter.col_,
                        micro_matmul_parameter.row_4_, micro_matmul_parameter.row_6_, micro_matmul_parameter.row_12_,
                        micro_matmul_parameter.row_16_, micro_matmul_parameter.row_align_,
                        micro_matmul_parameter.col_4_, micro_matmul_parameter.col_8_, micro_matmul_parameter.col_align_,
                        micro_matmul_parameter.deep_, micro_matmul_parameter.deep_4_, micro_matmul_parameter.deep_16_,
                        micro_matmul_parameter.deep_align_, micro_matmul_parameter.batch,
                        micro_matmul_parameter.a_transpose_, micro_matmul_parameter.b_transpose_,
                        micro_matmul_parameter.a_const_, micro_matmul_parameter.b_const_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const TileStruct &tile_struct) {
  CodeBaseStruct<false>("TileStruct", name, "{}", tile_struct.one_dim_tile_, tile_struct.resize_done_,
                        ToString(tile_struct.dims_), tile_struct.dims_size_, tile_struct.input_addr_,
                        tile_struct.output_addr_, ToString(tile_struct.multiples_), ToString(tile_struct.in_shape_),
                        ToString(tile_struct.out_shape_), ToString(tile_struct.in_strides_),
                        ToString(tile_struct.out_strides_), tile_struct.in_dim_, tile_struct.data_size_,
                        tile_struct.fast_outer_size_, tile_struct.fast_stride_, tile_struct.fast_multiple_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const TransposeParameter &transpose_parameter) {
  CodeBaseStruct("TransposeParameter", name, transpose_parameter.op_parameter_, ToString(transpose_parameter.perm_),
                 transpose_parameter.perm_size_, transpose_parameter.conjugate_, ToString(transpose_parameter.strides_),
                 ToString(transpose_parameter.out_strides_), transpose_parameter.num_axes_,
                 transpose_parameter.data_num_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const AddQuantParameter &add_quant_parameter) {
  CodeBaseStruct<false>("AddQuantParameter", name, add_quant_parameter.left_shift_, add_quant_parameter.min_,
                        add_quant_parameter.max_, add_quant_parameter.in0_args_, add_quant_parameter.in1_args_,
                        add_quant_parameter.out_zp_, add_quant_parameter.out_left_shift_,
                        add_quant_parameter.out_right_shift_, add_quant_parameter.out_multiplier_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ArithmeticParameter &arithmetic_parameter) {
  CodeBaseStruct<false>("ArithmeticParameter", name, arithmetic_parameter.op_parameter_,
                        arithmetic_parameter.broadcasting_, arithmetic_parameter.ndim_,
                        arithmetic_parameter.activation_type_, ToString(arithmetic_parameter.in_shape0_),
                        arithmetic_parameter.in_elements_num0_, ToString(arithmetic_parameter.in_shape1_),
                        arithmetic_parameter.in_elements_num1_, ToString(arithmetic_parameter.out_shape_),
                        arithmetic_parameter.out_elements_num_, ToString(arithmetic_parameter.in_strides0_),
                        ToString(arithmetic_parameter.in_strides1_), ToString(arithmetic_parameter.out_strides_),
                        ToString(arithmetic_parameter.multiples0_), ToString(arithmetic_parameter.multiples1_));
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const PoolingParameter &pooling_parameter) {
  CodeBaseStruct("PoolingParameter", name, pooling_parameter.op_parameter_, pooling_parameter.pool_mode_,
                 pooling_parameter.round_type_, pooling_parameter.pad_mode_, pooling_parameter.act_type_,
                 pooling_parameter.avg_mode_, pooling_parameter.global_, pooling_parameter.count_include_pad,
                 pooling_parameter.window_w_, pooling_parameter.window_h_, pooling_parameter.stride_w_,
                 pooling_parameter.stride_h_, pooling_parameter.pad_u_, pooling_parameter.pad_d_,
                 pooling_parameter.pad_l_, pooling_parameter.pad_r_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const PoolingComputeParam &pooling_args) {
  CodeBaseStruct<false>("PoolingComputeParam", name, pooling_args.input_w_, pooling_args.input_h_,
                        pooling_args.input_batch_, pooling_args.input_channel_, pooling_args.output_w_,
                        pooling_args.output_h_, pooling_args.output_batch_, pooling_args.output_channel_,
                        pooling_args.window_w_, pooling_args.window_h_, pooling_args.minf, pooling_args.maxf);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const QuantArg &in_quant, const QuantArg &out_quant) {
  std::string in_quant_name = name + "_in";
  std::string out_quant_name = name + "_out";

  code << "    static QuantArg " << in_quant_name << " = " << in_quant << ";\n";
  code << "    static QuantArg " << out_quant_name << " = " << out_quant << ";\n";

  code << "    static QuantArg *" << name << "[2] = {" << " &" << in_quant_name << ", " << " &" << out_quant_name
       << "};\n";
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const SoftmaxParameter &softmax_parameter) {
  CodeBaseStruct("SoftmaxParameter", name, softmax_parameter.op_parameter_, softmax_parameter.axis_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ArgMinMaxComputeParam &param) {
  CodeBaseStruct("ArgMinMaxComputeParam", name, param.axis_, param.dims_size_, param.topk_, param.get_max_,
                 param.keep_dims_, param.out_value_, param.select_last_index_, ToString(param.in_strides_),
                 ToString(param.out_strides_), nullptr);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const int *list, int size) {
  code << "int " << name << "[] = {";
  for (int i = 0; i < size - 1; i++) {
    code << list[i] << ",";
  }
  code << list[size - 1] << "};\n";
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const BatchNormStruct &bn_struct) {
  CodeBaseStruct<false>("BatchNormStruct", name, "{}", "{}", "{}", "{}", bn_struct.momentum_, bn_struct.unit_,
                        bn_struct.channel_, bn_struct.epsilon_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const LayerNormComputeParam &compute) {
  CodeBaseStruct("LayerNormComputeParam", name, compute.epsilon_, compute.elementwise_affine_, compute.begin_norm_axis_,
                 compute.begin_params_axis_, compute.norm_inner_size_, compute.norm_outer_size_,
                 compute.params_inner_size_, compute.params_outer_size_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const LayerNormQuantArg &quant_arg) {
  CodeBaseStruct("LayerNormQuantArg", name, quant_arg.in_zp_, quant_arg.out_zp_, quant_arg.in_scale_,
                 quant_arg.out_scale_, quant_arg.gamma_zp_, quant_arg.beta_zp_, quant_arg.gamma_scale_,
                 quant_arg.beta_scale_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const SoftmaxQuantArg &softmax_quant_parameter) {
  CodeBaseStruct<false>("SoftmaxQuantArg", name, softmax_quant_parameter.in_quant_args_,
                        softmax_quant_parameter.out_quant_arg_, softmax_quant_parameter.output_activation_min_,
                        softmax_quant_parameter.output_activation_max_, softmax_quant_parameter.output_multiplier_,
                        softmax_quant_parameter.shift_left_, softmax_quant_parameter.shift_right_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ConcatInt8Args &micro_concat, int in_tensor_count,
                                     int in_shape, int out_shape) {
  ConcatParameter *concat_para = micro_concat.para_;

  std::string quant_arg_name = name + "_quant_arg";
  std::string in_args_name = quant_arg_name + "_in_args";
  std::string input_shapes_name = name + "_input_shapes";
  std::string output_shapes_name = name + "_output_shapes";

  CodeArray(in_args_name, concat_para->quant_arg_.in_args_, in_tensor_count, false);
  CodeBaseStruct("ConcatQuantArg", quant_arg_name, in_args_name, concat_para->quant_arg_.out_args_,
                 concat_para->quant_arg_.output_activation_min_, concat_para->quant_arg_.output_activation_max_);

  auto get_shape_name = [&input_shapes_name](int i) { return input_shapes_name + "_" + std::to_string(i); };

  // input_shape
  for (int i = 0; i < in_tensor_count; ++i) {
    CodeArray(get_shape_name(i), micro_concat.input_shapes_[i], in_shape, false);
  }
  code << "int *" << input_shapes_name << "[] = {";
  for (int i = 0; i < in_tensor_count; ++i) {
    code << get_shape_name(i) << " ,";
  }
  code << "};\n";

  // output_shape
  CodeArray(output_shapes_name, micro_concat.output_shapes_, out_shape, false);

  CodeBaseStruct<false>("ConcatParameter", "concat_param", concat_para->op_parameter_, quant_arg_name,
                        concat_para->axis_);

  CodeBaseStruct<false>("ConcatInt8Args", kRunArgs, "input_data", "output_data", "&concat_param", micro_concat.axis_,
                        micro_concat.before_axis_size_, micro_concat.count_unit_, micro_concat.thread_count_,
                        micro_concat.input_num_, input_shapes_name, output_shapes_name, micro_concat.after_axis_size);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ::QuantArg &quant_arg) {
  CodeBaseStruct("QuantArg", name, quant_arg.scale_, quant_arg.zp_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ::QuantMulArg &quant_mul_arg) {
  CodeBaseStruct("QuantMulArg", name, quant_mul_arg.multiplier_, quant_mul_arg.left_shift_, quant_mul_arg.right_shift_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ReduceQuantArg &reduce_quant_arg) {
  CodeBaseStruct(
    "ReduceQuantArg", name, reduce_quant_arg.in_scale_, reduce_quant_arg.in_zp_, reduce_quant_arg.out_scale_,
    reduce_quant_arg.out_zp_, reduce_quant_arg.in_out_multiplier_, reduce_quant_arg.in_out_left_shift_,
    reduce_quant_arg.in_out_right_shift_, reduce_quant_arg.mean_multiplier_, reduce_quant_arg.mean_left_shift_,
    reduce_quant_arg.mean_right_shift_, reduce_quant_arg.prod_multiplier_, reduce_quant_arg.prod_left_shift_,
    reduce_quant_arg.prod_right_shift_, reduce_quant_arg.sum_square_multiplier_,
    reduce_quant_arg.sum_square_left_shift_, reduce_quant_arg.sum_square_right_shift_);
}
void NNaclInt8Serializer::CodeStruct(const std::string &name, const ReshapeQuantArg &reshape_quant_arg) {
  CodeBaseStruct("ReshapeQuantArg", name, reshape_quant_arg.in_args_, reshape_quant_arg.out_args_,
                 reshape_quant_arg.output_activation_min_, reshape_quant_arg.output_activation_max_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const MatmulQuantParameter &matmul_quant_arg,
                                     int weight_quant_num) {
  CodeArray("filter_scale", matmul_quant_arg.filter_scale_, weight_quant_num, false);
  CodeArray("filter_zp", matmul_quant_arg.filter_zp_, weight_quant_num, false);
  CodeArray("left_shift", matmul_quant_arg.left_shift_, weight_quant_num, false);
  CodeArray("right_shift", matmul_quant_arg.right_shift_, weight_quant_num, false);
  CodeArray("multiplier", matmul_quant_arg.quant_multiplier_, weight_quant_num, false);
  CodeBaseStruct("MatmulQuantParameter", name, matmul_quant_arg.input_, matmul_quant_arg.weight_,
                 matmul_quant_arg.output_, matmul_quant_arg.out_act_min_, matmul_quant_arg.out_act_max_, "filter_scale",
                 "filter_zp", "left_shift", "right_shift", "multiplier");
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const MulQuantArg &mul_quant_arg) {
  CodeBaseStruct("MulQuantArg", name, mul_quant_arg.in0_quant_args_, mul_quant_arg.in1_quant_args_,
                 mul_quant_arg.out_quant_arg_, mul_quant_arg.output_multiplier_, mul_quant_arg.output_activation_min_,
                 mul_quant_arg.output_activation_max_, mul_quant_arg.shift_left_, mul_quant_arg.shift_right_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const SubQuantArg &sub_quant_arg) {
  CodeBaseStruct("SubQuantArg", name, sub_quant_arg.in0_args_, sub_quant_arg.in1_args_, sub_quant_arg.out_args_,
                 sub_quant_arg.output_activation_min_, sub_quant_arg.output_activation_max_,
                 sub_quant_arg.input0_multiplier_, sub_quant_arg.input1_multiplier_, sub_quant_arg.output_multiplier_,
                 sub_quant_arg.input0_shift_, sub_quant_arg.input1_shift_, sub_quant_arg.output_shift_,
                 sub_quant_arg.left_shift_result0_, sub_quant_arg.left_shift_result1_, sub_quant_arg.right_shift0_,
                 sub_quant_arg.right_shift1_, sub_quant_arg.left_shift_out_, sub_quant_arg.right_shift_out_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const DivQuantArg &div_quant_arg) {
  CodeBaseStruct("DivQuantArg", name, div_quant_arg.in0_args_, div_quant_arg.in1_args_, div_quant_arg.out_args_,
                 div_quant_arg.output_activation_min_, div_quant_arg.output_activation_max_,
                 div_quant_arg.output_multiplier_, div_quant_arg.output_shift_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ReluXQuantArg &relu_quant_arg) {
  CodeBaseStruct("ReluXQuantArg", name, relu_quant_arg.input_arg, relu_quant_arg.output_arg,
                 relu_quant_arg.input_multiplier_, relu_quant_arg.left_shift_, relu_quant_arg.right_shift_,
                 relu_quant_arg.quantized_output_min, relu_quant_arg.quantized_output_max);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ArithSelfQuantArg &relu_quant_arg) {
  CodeBaseStruct("ArithSelfQuantArg", name, relu_quant_arg.in_args_, relu_quant_arg.out_args_,
                 relu_quant_arg.output_activation_min_, relu_quant_arg.output_activation_max_,
                 relu_quant_arg.output_multiplier_, relu_quant_arg.shift_left_, relu_quant_arg.shift_right_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const LeakyReluQuantArg &relu_quant_arg) {
  CodeBaseStruct("LeakyReluQuantArg", name, relu_quant_arg.in_args_, relu_quant_arg.out_args_, relu_quant_arg.slope_,
                 relu_quant_arg.input_dim_, relu_quant_arg.element_num, relu_quant_arg.thread_num_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const PadParameter &pad_parameter) {
  CodeBaseStruct("PadParameter", name, pad_parameter.op_parameter_, ToString(pad_parameter.paddings_),
                 pad_parameter.pad_mode_, pad_parameter.constant_value_, pad_parameter.padding_length);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const GatherQuantArg &batchnorm_parameter) {
  CodeBaseStruct("GatherQuantArg", name, batchnorm_parameter.alpha_, batchnorm_parameter.zp_in_,
                 batchnorm_parameter.zp_out_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const SpliceWrapperParam &splice_param) {
  CodeBaseStruct("SpliceWrapperParam", name, splice_param.src_row, splice_param.src_col, splice_param.dst_row,
                 splice_param.dst_col, splice_param.context_size, ToString(splice_param.context),
                 splice_param.src_to_dst_row_offset);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const SplitParameter &split_parameter) {
  const auto &quant = split_parameter.quant_arg_;
  std::ostringstream args;
  args.precision(std::numeric_limits<float>::max_digits10);
  args << "{" << quant.in_args_ << ", {";
  for (int i = 0; i < split_parameter.num_split_; ++i) {
    args << (i == 0 ? "" : ", ") << quant.out_args_[i];
  }
  args << "}, " << quant.output_activation_min_ << ", " << quant.output_activation_max_ << "}";
  CodeBaseStruct("SplitParameter", name, split_parameter.op_parameter_, split_parameter.num_split_, "split_sizes",
                 split_parameter.split_dim_, ToString(split_parameter.strides_), args.str(), split_parameter.n_dims_,
                 split_parameter.split_count_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const DepthToSpaceArgs &args) {
  code << "    DepthToSpaceArgs " << name << " = {" << args.in_stride_dim0_ << ", " << args.in_stride_dim1_ << ", "
       << args.in_stride_dim2_ << ", " << args.out_stride_dim0_ << ", " << args.out_stride_dim1_ << ", "
       << args.out_stride_dim2_ << ", " << static_cast<int>(args.data_type_size_) << ", " << args.block_size_ << "};\n";
}
void NNaclInt8Serializer::CodeStruct(const std::string &name, const HswishQuantArg &hswish_quant_arg) {
  CodeBaseStruct("HswishQuantArg", name, hswish_quant_arg.input_scale, hswish_quant_arg.input_zp,
                 hswish_quant_arg.output_scale, hswish_quant_arg.output_zp,
                 hswish_quant_arg.relu6_multiplier_fixedpoint_int16, hswish_quant_arg.relu6_multiplier_exponent,
                 hswish_quant_arg.output_multiplier_fixedpoint_int16, hswish_quant_arg.output_multiplier_exponent);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const BatchNormQuantArg &bn_quant_arg) {
  CodeBaseStruct("BatchNormQuantArg", name, bn_quant_arg.in_, bn_quant_arg.scale_, bn_quant_arg.bias_,
                 bn_quant_arg.mean_, bn_quant_arg.var_, bn_quant_arg.out_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const L2NormParameter &param) {
  CodeBaseStruct("L2NormParameter", name, param.op_parameter_, param.epsilon_, ToString(param.axis_), param.axis_num_,
                 param.data_num_, "in_shape", param.shape_num_, param.act_type_, param.p_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const L2NormQuantArg &l2norm_quant_arg) {
  CodeBaseStruct("L2NormQuantArg", name, l2norm_quant_arg.in_, l2norm_quant_arg.out_, l2norm_quant_arg.out_multiplier_,
                 l2norm_quant_arg.out_shift_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ReverseSequenceParameter &op_param) {
  CodeBaseStruct<false>("ReverseSequenceParameter", name, op_param.op_parameter_, op_param.seq_axis_,
                        op_param.batch_axis_, ToString(op_param.input_shape0_), ToString(op_param.output_shape_),
                        ToString(op_param.input_stride_), ToString(op_param.output_stride_), op_param.ndim_,
                        op_param.outer_count_, op_param.outer_stride_, op_param.inner_count_, op_param.inner_stride_,
                        op_param.copy_byte_size_, op_param.total_data_size_, op_param.is_seq_length_int32_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const SliceStruct &param) {
  CodeBaseStruct("SliceStruct", name, "{}", param.data_type_size_, ToString(param.begin_), ToString(param.size_),
                 ToString(param.shape_), ToString(param.end_), param.param_length_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const SliceQuantArg &slice_quant_arg) {
  CodeBaseStruct("SliceQuantArg", name, slice_quant_arg.in_args_, slice_quant_arg.out_args_,
                 slice_quant_arg.output_activation_min_, slice_quant_arg.output_activation_max_,
                 slice_quant_arg.multiplier_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const LstmParameter &lstm_parameter) {
  CodeBaseStruct("LstmParameter", name, lstm_parameter.op_parameter_, lstm_parameter.input_size_,
                 lstm_parameter.hidden_size_, lstm_parameter.project_size_, lstm_parameter.output_size_,
                 lstm_parameter.seq_len_, lstm_parameter.batch_, lstm_parameter.output_step_,
                 lstm_parameter.bidirectional_, lstm_parameter.zoneout_cell_, lstm_parameter.zoneout_hidden_,
                 lstm_parameter.input_row_align_, lstm_parameter.input_col_align_, lstm_parameter.state_row_align_,
                 lstm_parameter.state_col_align_, lstm_parameter.proj_col_align_, lstm_parameter.has_bias_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const LstmInferParameter &lstm_parameter) {
  CodeBaseStruct("LstmInferParameter", name, lstm_parameter.input_size_, lstm_parameter.hidden_size_,
                 lstm_parameter.seq_len_, lstm_parameter.input_act_zp, lstm_parameter.input_filter_zp,
                 lstm_parameter.input_acc_scale, lstm_parameter.hidden_act_zp, lstm_parameter.hidden_filter_zp,
                 lstm_parameter.hidden_acc_scale, lstm_parameter.hidden_out_scale, lstm_parameter.hidden_out_zp,
                 lstm_parameter.out_scale, lstm_parameter.out_zp);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const PowQuantArg &pow_quant_arg) {
  CodeBaseStruct<false>("PowQuantArg", name, pow_quant_arg.in_args_, pow_quant_arg.exp_args_, pow_quant_arg.out_args_,
                        pow_quant_arg.output_activation_min_, pow_quant_arg.output_activation_max_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const PowParameter &pow_parameter) {
  CodeBaseStruct<false>("PowParameter", name, pow_parameter.op_parameter_, pow_parameter.power_, pow_parameter.scale_,
                        pow_parameter.shift_, pow_parameter.broadcasting_, pow_parameter.ndim_,
                        ToString(pow_parameter.in_shape0_), ToString(pow_parameter.in_shape1_),
                        ToString(pow_parameter.out_shape_), ToString(pow_parameter.in_strides0_),
                        ToString(pow_parameter.in_strides1_), ToString(pow_parameter.out_strides_));
}

void NNaclInt8Serializer::CodeStruct(const std::string &name,
                                     const ReverseSequenceQuantArg &reverse_sequence_quant_parameter) {
  CodeBaseStruct("ReverseSequenceQuantArg", name, reverse_sequence_quant_parameter.alpha_,
                 reverse_sequence_quant_parameter.zp_in_, reverse_sequence_quant_parameter.zp_out_);
}

void NNaclInt8Serializer::CodeStruct(const std::string &name, const ModQuantArg &mod_quant_arg) {
  CodeBaseStruct<false>("ModQuantArg", name, mod_quant_arg.in0_args_, mod_quant_arg.in1_args_, mod_quant_arg.out_args_,
                        mod_quant_arg.output_activation_min_, mod_quant_arg.output_activation_max_,
                        mod_quant_arg.output_multiplier_, mod_quant_arg.output_shift_, mod_quant_arg.fmod_);
}
}  // namespace mindspore::lite::micro::nnacl
