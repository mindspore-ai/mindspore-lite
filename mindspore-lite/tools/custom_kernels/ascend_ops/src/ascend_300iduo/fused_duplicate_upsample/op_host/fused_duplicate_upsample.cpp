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
// FusedDuplicateUpsample (Atlas 300I Duo / dav_m200): unified 2x nearest-neighbor
// duplication / channel-folding op on NC1HWC0 fp16 [N, C1, H, W, 16].
//   mode 0 (plain): 2x2 nearest-neighbor spatial duplication, C -> C.
//   mode 1 (sel):   select odd channels (C -> C/2) then 2x2 spatial
//                   duplication; output channel c uses input channel 2c+1.
//   mode 2 (half):  channel-pair row interleave + width duplication;
//                   output channel c rows 2h/2h+1 use input channels
//                   2c/2c+1 row h, and the width is doubled.
// Optional crop attributes oh/ow/lh/lw restrict the source window (origin
// oh/ow, length lh/lw; lh/lw=0 means full input) so an upstream Slice folds
// into this op.  Replaces the NCHW stack2 cat/reshape chain plus its
// surrounding NC1HWC0<->NCHW TransData conversions and fuses directly with
// the adjacent Conv2D / Add input in NC1HWC0.
class FusedDuplicateUpsample : public OpDef {
 public:
  explicit FusedDuplicateUpsample(const char *name) : OpDef(name) {
    this->Input("x")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_NC1HWC0})
      .UnknownShapeFormat({ge::FORMAT_NC1HWC0})
      .AutoContiguous();
    this->Output("y")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16})
      .Format({ge::FORMAT_NC1HWC0})
      .UnknownShapeFormat({ge::FORMAT_NC1HWC0})
      .AutoContiguous();
    this->Attr("oh").AttrType(OPTIONAL).Int(0);
    this->Attr("ow").AttrType(OPTIONAL).Int(0);
    this->Attr("lh").AttrType(OPTIONAL).Int(0);
    this->Attr("lw").AttrType(OPTIONAL).Int(0);
    this->Attr("mode").AttrType(OPTIONAL).Int(0);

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
OP_ADD(FusedDuplicateUpsample);
}  // namespace ops
