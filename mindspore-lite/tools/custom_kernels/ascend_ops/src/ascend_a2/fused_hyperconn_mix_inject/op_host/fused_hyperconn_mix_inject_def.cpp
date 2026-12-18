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

/* fused_hyperconn_mix_inject_def.cpp Op prototype for FusedHyperconnMixInject (ascend910b).

   Replaces the elementwise/reduce segment of lite_boost
   model.py::_gated_residual_forward + the decoder-layer injection combine:

     mixed      = mean_s( sigmoid(mix_gate_s) (*) normed_s )          [B,T,hidden]
     new_hidden = hyper_input + (2*sigmoid(inject_logits/4))_s (.) block_out_s
                                                            (per-stream scalar
                                                             broadcast) [B,T,cols]

   The kernel evaluates sigmoid(z) as 1/(1+Exp(-z)), so the Exp input is
   -inject_logits/4 (bf16-rounded) while the sigmoid argument itself keeps the
   positive sign; this matches the model's
   2 * torch.sigmoid(block_inject_weight(x) / hc_count).

   with_inject=false is the model-level mixer call (block_inject_weight is
   None there): only `mixed` is written; `new_hidden` is shaped [.., 1] and
   its content is undefined (torch side must ignore it).

   with_mix=false is the decoder's inject-only call: only `new_hidden` is
   written; `mixed` is allocated with its normal [.., hiddenSize] shape but
   left unwritten, and its content is undefined (torch side must ignore it).
*/

#include "register/op_def_registry.h"

namespace ops {
class FusedHyperconnMixInject : public OpDef {
 public:
  explicit FusedHyperconnMixInject(const char *name) : OpDef(name) {
    // normed: [B, T, cols] bf16 (InnerHyperconnGroupNorm output)
    this->Input("normed").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
    // mix_gate: [B, T, cols] bf16 (input_mix_weight_up output, pre-sigmoid)
    this->Input("mix_gate").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
    // inject_logits: [B, T, numStreams] bf16 (block_inject_weight output, pre-scaling).
    // numStreams is taken from its last dim; REQUIRED in both modes (a small
    // [.., numStreams] dummy suffices when with_inject=false).
    this->Input("inject_logits").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
    // block_out: [B, T, hiddenSize] bf16 (attn/mlp block output). Ignored when with_inject=false.
    this->Input("block_out").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
    // hyper_input: [B, T, cols] bf16 (the GatedResidual call's input). Ignored when with_inject=false.
    this->Input("hyper_input").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();

    // mixed: [B, T, hiddenSize] bf16. with_mix=false: left unwritten, content undefined.
    this->Output("mixed").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();
    // new_hidden: [B, T, cols] bf16 when with_inject, else [B, T, 1] (unwritten, content undefined).
    this->Output("new_hidden").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND}).AutoContiguous();

    this->Attr("with_inject").AttrType(OPTIONAL).Bool(true);
    // with_mix=false: inject-only mode.  The decoder re-injection pass needs
    // new_hidden only; skipping the mix phase drops the normed/mix_gate
    // loads, the whole sigmoid-weighted mean and the `mixed` store.
    this->Attr("with_mix").AttrType(OPTIONAL).Bool(true);

    OpAICoreConfig aicoreConfig;
    aicoreConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(false)
      .DynamicShapeSupportFlag(false)
      .NeedCheckSupportFlag(false);

    this->AICore().AddConfig("ascend910b", aicoreConfig);
  }
};
OP_ADD(FusedHyperconnMixInject);
}  // namespace ops
