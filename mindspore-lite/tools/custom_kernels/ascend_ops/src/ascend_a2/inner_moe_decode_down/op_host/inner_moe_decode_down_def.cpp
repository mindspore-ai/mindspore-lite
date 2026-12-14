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

/* inner_moe_decode_down_def.cpp Op prototype for InnerMoeDecodeDown (ascend910b).
 *
 * One-token (T=1) MoE down projection + routed weighted sum: instead of
 * gathering the selected experts' down slices (8 MB) and running a batched
 * matmul plus a reduce, the kernel dots each selected expert row against the
 * activate output and accumulates the routed weight on the AIV.  The expert
 * ids are device data, so the op is graph-capture safe. */

#include "register/op_def_registry.h"

namespace ops {
class InnerMoeDecodeDown : public OpDef {
 public:
  explicit InnerMoeDecodeDown(const char *name) : OpDef(name) {
    this->Input("inter").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("w").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("idx").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
    this->Input("topk_w").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});

    this->Output("out").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();

    OpAICoreConfig aicoreConfig;
    // The op only accepts the static [E, H, I] contract enforced by InferShape,
    // so it does not advertise dynamic rank/shape support.
    aicoreConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(false)
      .DynamicShapeSupportFlag(false)
      .NeedCheckSupportFlag(false);

    this->AICore().AddConfig("ascend910b", aicoreConfig);
  }
};
OP_ADD(InnerMoeDecodeDown);
}  // namespace ops
