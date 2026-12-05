/**
 * Copyright 2020~2026 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/tflite/tflite_conv_transpose_parser.h"
#include <vector>
#include <memory>
#include "src/common/ops/primitive/conv2d_transpose_fusion.h"
#include "nnacl_c/op_base.h"

namespace mindspore {
namespace lite {
namespace {
constexpr int kChannelIn = 3;
constexpr int kChannelOut = 0;
constexpr int kKernelH = 1;
constexpr int kKernelW = 2;
}  // namespace

PrimitiveCPtr TfliteDeConvParser::Parse(const std::unique_ptr<tflite::OperatorT> &tflite_op,
                                        const std::unique_ptr<tflite::SubGraphT> &tflite_subgraph,
                                        const std::unique_ptr<tflite::ModelT> &tflite_model) {
  if (tflite_op->inputs.size() < kInputSize2) {
    MS_LOG(ERROR) << "the inputs number of tflite_op deconv parser is illegal";
    return nullptr;
  }
  if (tflite_op->outputs.size() != 1) {
    MS_LOG(ERROR) << "the outputs number of tflite_op deconv parser is illegal";
    return nullptr;
  }
  auto prim = std::make_unique<ops::Conv2dTransposeFusion>();
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);

  prim->set_pad({0, 0, 0, 0});
  prim->set_group(1);
  prim->set_format(mindspore::Format::NHWC);
  prim->set_activation_type(mindspore::ActivationType::NO_ACTIVATION);
  prim->set_dilation({1, 1});
  prim->set_output_paddings({0, 0});

  const auto &tflite_attr = tflite_op->builtin_options.AsTransposeConvOptions();
  if (tflite_attr == nullptr) {
    MS_LOG(ERROR) << "get deconv attr failed";
    return nullptr;
  }
  prim->set_stride({tflite_attr->stride_h, tflite_attr->stride_w});
  auto padMode = GetPadMode(tflite_attr->padding);
  prim->set_pad_mode(padMode);

  // get weight tensor
  if (tflite_op->inputs.size() == kInputSize2) {
    (void)prim->AddAttr(ops::kHasBias, api::MakeValue<bool>(true));
  }
  const auto &weight_tensor = tflite_subgraph->tensors.at(tflite_op->inputs.at(SECOND_INPUT));
  if (weight_tensor == nullptr) {
    MS_LOG(ERROR) << "the weight tensor is null";
    return nullptr;
  }
  auto weight_shape = weight_tensor->shape;
  if (weight_shape.empty() || weight_shape.size() < DIMENSION_4D) {
    MS_LOG(ERROR) << "the weight shape is illegal";
    return nullptr;
  }
  prim->set_in_channel(weight_shape[kChannelIn]);
  prim->set_out_channel(weight_shape[kChannelOut]);
  prim->set_kernel_size({weight_shape[kKernelH], weight_shape[kKernelW]});

  // calculate pad params: 用 deconv 真实公式按声明输出尺寸反解 pad(前向 conv 的 ceil 公式
  // 不适用于反卷积, 且对 kernel<stride 的 SAME 语义会算出负 pad)。
  const auto &data_tensor = tflite_subgraph->tensors.at(tflite_op->inputs.at(THIRD_INPUT));
  if (data_tensor == nullptr) {
    MS_LOG(ERROR) << "data_tensor is nullptr";
    return nullptr;
  }
  const auto &out_tensor = tflite_subgraph->tensors.at(tflite_op->outputs.at(0));
  if (out_tensor == nullptr) {
    MS_LOG(ERROR) << "output tensor is nullptr";
    return nullptr;
  }
  std::vector<int64_t> pads;
  std::vector<int64_t> holes;
  int status =
    getDeconvPaddingParam(data_tensor->shape, out_tensor->shape, tflite_attr->stride_h, tflite_attr->stride_w,
                          weight_shape[kKernelH], weight_shape[kKernelW], &pads, &holes);
  if (status != RET_OK && status != RET_NO_CHANGE) {
    MS_LOG(ERROR) << "get deconv padding params failed";
    return nullptr;
  }
  if (status == RET_OK) {
    // 统一落成显式 PAD 模式, 避免下游对 SAME/UNKNOWN 的二次推导
    prim->set_pad_mode(mindspore::PadMode::PAD);
    prim->set_pad_list(pads);
    if (holes[0] > 0 || holes[1] > 0) {
      // 声明输出超出反卷积可达范围: 记录空洞, 由 DeconvHoleSplitPass 改写为 deconv + Pad
      (void)prim->AddAttr("deconv_holes", api::MakeValue<std::vector<int64_t>>(holes));
    }
  }

  return prim->GetPrim();
}

TfliteNodeRegister g_tfliteDeConv2DParser(tflite::BuiltinOperator_TRANSPOSE_CONV, new TfliteDeConvParser());
}  // namespace lite
}  // namespace mindspore
