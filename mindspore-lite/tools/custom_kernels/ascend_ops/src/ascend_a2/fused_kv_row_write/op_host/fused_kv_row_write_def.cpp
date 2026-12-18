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

/* fused_kv_row_write_def.cpp Op prototype for FusedKvRowWrite (ascend910b).
 *
 * In-place side-effect op: writes one decode row into both KV pools at the
 * per-batch position read from device memory.  It has no outputs on purpose --
 * an output aliasing the mutated input loses its write under NPU graph
 * capture, and a fresh full-pool output would defeat the point of the op. */

#include "register/op_def_registry.h"

namespace ops {
class FusedKvRowWrite : public OpDef {
 public:
  explicit FusedKvRowWrite(const char *name) : OpDef(name) {
    this->Input("k_store").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("v_store").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("k_row").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("v_row").ParamType(REQUIRED).DataType({ge::DT_BF16}).Format({ge::FORMAT_ND});
    this->Input("positions").ParamType(REQUIRED).DataType({ge::DT_INT64}).Format({ge::FORMAT_ND});

    OpAICoreConfig aicoreConfig;
    aicoreConfig.DynamicCompileStaticFlag(true)
      .DynamicFormatFlag(true)
      .DynamicRankSupportFlag(true)
      .DynamicShapeSupportFlag(true)
      .NeedCheckSupportFlag(false);

    this->AICore().AddConfig("ascend910b", aicoreConfig);
  }
};
OP_ADD(FusedKvRowWrite);
}  // namespace ops
