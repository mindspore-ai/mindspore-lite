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

/* inner_hyperconn_group_norm_def.cpp Op prototype for InnerHyperconnGroupNorm (ascend910b).

   Replaces lite_boost model.py::_fused_grouped_rms_norm_forward
   (4x npu_rms_norm + torch.stack, 6 kernels) with one AIV kernel: per-stream
   RMS norm in fp32 over the `group_size` slices of the last dim, each stream
   with its own gamma.

   NOTE: the ASCEND_OPS_PLAN interface draft omits the gamma tensor; it is
   carried here as a second REQUIRED input (the per-stream gamma, [cols] bf16,
   = model.py's `_fused_gamma` with the 1+w shift already folded).
*/

#include "register/op_def_registry.h"

namespace ops {

namespace {
constexpr int64_t INNER_HYPERCONN_GROUP_NORM_DEFAULT_GROUP_SIZE = 2048;  // per-stream width in the model
}  // namespace

class InnerHyperconnGroupNorm : public OpDef {
 public:
  explicit InnerHyperconnGroupNorm(const char *name) : OpDef(name) {
    // hyper_input: [B, T, cols] bf16 (hyper-connection streams concatenated on the last dim)
    this->Input("hyper_input").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
    // gamma: [cols] bf16, per-stream gamma concatenated (model.py `_fused_gamma`)
    this->Input("gamma").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();

    // normed: same shape as hyper_input, bf16
    this->Output("normed").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();

    this->Attr("group_size").AttrType(OPTIONAL).Int(INNER_HYPERCONN_GROUP_NORM_DEFAULT_GROUP_SIZE);
    this->Attr("eps").AttrType(OPTIONAL).Float(1e-6);

    OpAICoreConfig aicoreConfig;
    aicoreConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false);

    this->AICore().AddConfig("ascend910b", aicoreConfig);
  }
};
OP_ADD(InnerHyperconnGroupNorm);
}  // namespace ops
