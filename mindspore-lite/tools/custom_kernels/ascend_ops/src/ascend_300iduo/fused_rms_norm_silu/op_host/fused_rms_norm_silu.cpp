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

#include "register/op_def_registry.h"

namespace ops {
// FusedRmsNormSilu (Atlas 300I Duo / dav_m200):
//   y = silu(rmsnorm(x)) with the exact fp16 rounding chain of the GE graph:
//     denom16 = fp16(sqrt(sum_c x^2))
//     div16   = fp16(x / denom16)
//     mul16   = fp16(div16 * gamma16)      (gamma16 pre-folded scale*gamma)
//     sig16   = fp16(sigmoid_fp32(mul16))
//     y16     = fp16(mul16 * sig16)
// Input x / output y are NC1HWC0 fp16 [N, C1, H, W, 16]; gamma is ND fp16 [C].
class FusedRmsNormSilu : public OpDef {
 public:
  explicit FusedRmsNormSilu(const char *name) : OpDef(name) {
    this->Input("x")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_NC1HWC0})
      .UnknownShapeFormat({ge::FORMAT_NC1HWC0})
      .AutoContiguous();
    this->Input("gamma")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND})
      .AutoContiguous();
    this->Output("y")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_NC1HWC0})
      .UnknownShapeFormat({ge::FORMAT_NC1HWC0})
      .AutoContiguous();

    OpAICoreConfig aicConfig;
    aicConfig.DynamicCompileStaticFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .ExtendCfgInfo("softsync.flag", "true");
    this->AICore().AddConfig("ascend310p", aicConfig);
  }
};
// cppcheck-suppress constParameterCallback
OP_ADD(FusedRmsNormSilu);
}  // namespace ops
