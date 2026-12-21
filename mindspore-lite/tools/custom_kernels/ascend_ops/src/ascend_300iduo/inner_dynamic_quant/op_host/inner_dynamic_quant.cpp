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

/*!
 * \brief OpDef registration for InnerDynamicQuant (Atlas 300I Duo).
 *
 * Renamed/vendored from the CANN DynamicQuant built-in, 310P only.
 * Per-token symmetric dynamic quantization:
 *   scale = row_max(abs(x)) / 127      (fp32, flat [RoundUp8(rows)], padded)
 *   y     = round(x * 127 / row_max)   (int8, same shape as x)
 * The kernels keep the raw row_max in the UB scale buffer while computing y
 * and multiply by 1/127 right before copying scale to GM, so the emitted
 * tensor is row_max / 127.
 * x is fp16/fp32 ND. Inputs smooth_scales (fp16) and group_index (int32) are
 * reserved on 310P and not consumed by the kernel; dst_type is accepted for
 * graph compatibility but must be 2 (DT_INT8) on this target.
 */

#include "register/op_def_registry.h"

namespace ops {
class InnerDynamicQuant : public OpDef {
 public:
  explicit InnerDynamicQuant(const char *opName) : OpDef(opName) {
    // Two positional dtype combinations (all ports must declare the same
    // count): [0] x/smooth fp16, [1] x/smooth fp32. Each required-dtype
    // combination is compiled into its own kernel binary (the opbuild driver
    // zips ports positionally and specializes -DDTYPE_X), selected at runtime
    // by the node's x dtype. NOTE: GE's force_fp16 dtype-selection pass (the
    // deployment default) rewrites fp32 x to fp16 when an fp16 combo exists;
    // to actually reach the fp32 kernel convert with
    // `precision_mode=enforce_origin` (must_keep_origin_dtype).
    this->Input("x")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
      .AutoContiguous();
    // Reserved on 310P: declared so graphs that carry it still bind, but the
    // kernel ignores it (the converter applies the smooth scale externally).
    this->Input("smooth_scales")
      .ParamType(OPTIONAL)
      .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
      .AutoContiguous();
    this->Input("group_index")
      .ParamType(OPTIONAL)
      .DataType({ge::DT_INT32, ge::DT_INT32})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
      .AutoContiguous();
    this->Output("y")
      .ParamType(REQUIRED)
      .DataType({ge::DT_INT8, ge::DT_INT8})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("scale")
      .ParamType(REQUIRED)
      .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
      .Format({ge::FORMAT_ND, ge::FORMAT_ND})
      .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Attr("dst_type").AttrType(OPTIONAL).Int(ge::DT_INT8);

    OpAICoreConfig aicConfig;
    aicConfig.DynamicCompileStaticFlag(true);
    aicConfig.DynamicRankSupportFlag(true);
    aicConfig.DynamicShapeSupportFlag(true);
    aicConfig.NeedCheckSupportFlag(false);
    // With positional dtype combinations, dynamic format makes opbuild emit
    // one kernel binary per dtype combination (fp16 and fp32).
    aicConfig.DynamicFormatFlag(true);
    // Kernel entry source name: snake_case opFile value "inner_dynamic_quant".
    aicConfig.ExtendCfgInfo("opFile.value", "inner_dynamic_quant");
    this->AICore().AddConfig("ascend310p", aicConfig);
  }
};

OP_ADD(InnerDynamicQuant);
}  // namespace ops
