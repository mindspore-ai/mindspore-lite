/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_PARSER_DECONV_HOLE_SPLIT_PASS_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_PARSER_DECONV_HOLE_SPLIT_PASS_H_
#include <string>
#include <vector>
#include "tools/converter/ms_depend/pass.h"
#include "tools/converter/ms_depend/optimizer.h"

namespace mindspore::lite {
// TFLite TRANSPOSE_CONV 的"空洞"语义改写:
// 声明输出超出反卷积可达范围(kernel < stride 的 SAME 上采样等场景, parser 在
// tflite_conv_transpose_parser.cc 里记下 deconv_holes 属性)时, 把该节点改写为
//   Conv2dTransposeFusion(显式 pad, 输出 = (in-1)*s + k - pad) + Pad(右下补零)
// 使 pad 全程非负, 且空洞区域由 Pad 显式补 0, 与 TFLite 参考实现语义一致。
class DeconvHoleSplitPass {
 public:
  DeconvHoleSplitPass() {}
  ~DeconvHoleSplitPass() = default;

  bool Run(const FuncGraphPtr &func_graph);
};
}  // namespace mindspore::lite
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_PARSER_DECONV_HOLE_SPLIT_PASS_H_
