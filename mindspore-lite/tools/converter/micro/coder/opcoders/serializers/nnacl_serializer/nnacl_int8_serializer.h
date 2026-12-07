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
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_SERIALIZERS_NNACL_SERIALIZER_NNACL_INT8_SERIALIZER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_SERIALIZERS_NNACL_SERIALIZER_NNACL_INT8_SERIALIZER_H_
#include <ostream>
#include <string>
#include "wrapper/base/affine_wrapper.h"
#include "nnacl_c/pooling_parameter.h"
#include "nnacl_c/softmax_parameter.h"
#include "coder/opcoders/serializers/serializer.h"
#include "nnacl_c/batchnorm_parameter.h"
#include "nnacl_c/conv_parameter.h"
#include "nnacl_c/int8/add_int8.h"
#include "nnacl_c/int8/arithmetic_int8.h"
#include "nnacl_c/reverse_sequence_parameter.h"
#include "nnacl_c/int8/concat_int8.h"
#include "nnacl_c/int8/hswish_int8.h"
#include "nnacl_c/int8/quantize.h"
#include "nnacl_c/int8/relux_int8.h"
#include "nnacl_c/kernel/arg_min_max.h"
#include "nnacl_c/kernel/batch_norm.h"
#include "nnacl_c/kernel/depth_to_space.h"
#include "nnacl_c/kernel/layer_norm.h"
#include "nnacl_c/kernel/pooling.h"
#include "nnacl_c/kernel/slice.h"
#include "nnacl_c/kernel/tile.h"
#include "nnacl_c/l2_norm_parameter.h"
#include "nnacl_c/layer_norm_parameter.h"
#include "nnacl_c/matmul_parameter.h"
#include "nnacl_c/mul_parameter.h"
#include "nnacl_c/split_parameter.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/pow_parameter.h"
#include "nnacl_c/pad_parameter.h"
#include "nnacl_c/reshape_parameter.h"
#include "nnacl_c/slice_parameter.h"
#include "nnacl_c/transpose_parameter.h"
#include "wrapper/base/micro_parameter.h"
#include "wrapper/int8/concat_int8_wrapper.h"
#include "nnacl_c/lstm_parameter.h"
#include "nnacl_c/int8/mod_int8.h"

namespace mindspore::lite::micro::nnacl {
class NNaclInt8Serializer : public Serializer {
 public:
  NNaclInt8Serializer() = default;
  ~NNaclInt8Serializer() override = default;
  void CodeStruct(const std::string &name, const ConvParameter &conv_parameter);
  void CodeStruct(const std::string &name, const MicroMatmulParameter &micro_matmul_parameter);
  void CodeStruct(const std::string &name, const TileStruct &tile_parameter);
  void CodeStruct(const std::string &name, const TransposeParameter &transpose_parameter);
  void CodeStruct(const std::string &name, const AddQuantParameter &add_quant_parameter);
  void CodeStruct(const std::string &name, const ArithmeticParameter &arithmetic_parameter);
  void CodeStruct(const std::string &name, const PoolingParameter &pooling_parameter);
  void CodeStruct(const std::string &name, const PoolingComputeParam &pooling_parameter);
  void CodeStruct(const std::string &name, const QuantArg &in_quant, const QuantArg &out_quant);
  void CodeStruct(const std::string &name, const SoftmaxParameter &softmax_parameter);
  void CodeStruct(const std::string &name, const BatchNormStruct &bn_struct);
  void CodeStruct(const std::string &name, const LayerNormComputeParam &compute);
  void CodeStruct(const std::string &name, const LayerNormQuantArg &quant_arg);
  void CodeStruct(const std::string &name, const SoftmaxQuantArg &softmax_quant_parameter);
  void CodeStruct(const std::string &name, const ConcatInt8Args &ConcatInt8Args, int input_tensors, int in_shape,
                  int out_shape);
  void CodeStruct(const std::string &name, const ::ConvQuantArg &conv_quant_arg);
  void CodeStruct(const std::string &name, const ::QuantArg &quant_arg);
  void CodeStruct(const std::string &name, const ::QuantMulArg &quant_mul_arg);
  void CodeStruct(const std::string &name, const ReduceQuantArg &reduce_quant_arg);
  void CodeStruct(const std::string &name, const ReshapeQuantArg &reshape_quant_arg);
  void CodeStruct(const std::string &name, const MatmulQuantParameter &matmul_quant_arg, int weight_quant_num);
  void CodeStruct(const std::string &name, const MulQuantArg &mul_quant_arg);
  void CodeStruct(const std::string &name, const SubQuantArg &sub_quant_arg);
  void CodeStruct(const std::string &name, const DivQuantArg &div_quant_arg);
  void CodeStruct(const std::string &name, const ReluXQuantArg &relu_quant_arg);
  void CodeStruct(const std::string &name, const ArithSelfQuantArg &relu_quant_arg);
  void CodeStruct(const std::string &name, const LeakyReluQuantArg &relu_quant_arg);
  void CodeStruct(const std::string &name, const PadParameter &batchnorm_parameter);
  void CodeStruct(const std::string &name, const GatherQuantArg &batchnorm_parameter);
  void CodeStruct(const std::string &name, const SpliceWrapperParam &splice_param);
  void CodeStruct(const std::string &name, const SplitParameter &split_parameter);
  void CodeStruct(const std::string &name, const DepthToSpaceArgs &args);
  void CodeStruct(const std::string &name, const int *list, int size);
  void CodeStruct(const std::string &name, const L2NormParameter &param);
  void CodeStruct(const std::string &name, const ReverseSequenceParameter &op_param);
  void CodeStruct(const std::string &name, const ReverseSequenceQuantArg &reverse_sequence_parameter);
  void CodeStruct(const std::string &name, const SliceStruct &param);
  void CodeStruct(const std::string &name, const LstmParameter &lstm_parameter);
  void CodeStruct(const std::string &name, const LstmInferParameter &lstm_parameter);
  void CodeStruct(const std::string &name, const PowQuantArg &pow_quant_arg);
  void CodeStruct(const std::string &name, const PowParameter &pow_parameter);
  void CodeStruct(const std::string &name, const ArgMinMaxComputeParam &param);
  void CodeStruct(const std::string &name, const HswishQuantArg &hswish_quant_arg);
  void CodeStruct(const std::string &name, const BatchNormQuantArg &bn_quant_arg);
  void CodeStruct(const std::string &name, const L2NormQuantArg &l2norm_quant_arg);
  void CodeStruct(const std::string &name, const SliceQuantArg &slice_quant_arg);
  void CodeStruct(const std::string &name, const ModQuantArg &mod_quant_arg);
};
}  // namespace mindspore::lite::micro::nnacl
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_SERIALIZERS_NNACL_SERIALIZER_NNACL_INT8_SERIALIZER_H_
