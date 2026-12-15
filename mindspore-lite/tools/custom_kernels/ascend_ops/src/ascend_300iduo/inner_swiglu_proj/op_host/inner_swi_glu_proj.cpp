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
// InnerSwiGLUProj: fused FFN gate/up projection + SwiGLU on Atlas 300I Duo.
//
//   z = x @ [Wgate | Wup]           (one GEMM, N_eff = 2N)
//   y = up * (gate * sigmoid(gate))  (silu(gate) * up)
//
// x1 [M,K] FRACTAL_NZ, x2 [K,2N] FRACTAL_NZ (gate weights first, then up), y [M,N] FRACTAL_NZ.
// The NZ output feeds the down projection's InnerBatchMatMul directly (no TransData).
// No bias, 2-D only (batch=1) in this version.
#include "register/op_def_registry.h"

namespace ops {
namespace {
// The operator is fp16-only and keeps every port in FRACTAL_NZ end to end.
constexpr ge::DataType kElementType = ge::DT_FLOAT16;
constexpr ge::Format kTensorFormat = ge::FORMAT_FRACTAL_NZ;
constexpr int64_t kDefaultAutoTiling = 0;

// One descriptor for every fp16/NZ port: the three ports share the same dtype and layout, so
// they are configured through this helper instead of three copies of the same fluent chain.
template <typename T>
void ConfigureFp16NzPort(T &&port, bool required) {
  port.ParamType(required ? REQUIRED : OPTIONAL);
  port.DataType({kElementType});
  port.Format({kTensorFormat});
  port.UnknownShapeFormat({kTensorFormat});
}

template <typename T>
void ConfigureFp16NzOutput(T &&port) {
  ConfigureFp16NzPort(port, true);
  port.AutoContiguous();
}

// Register an optional int attribute that defaults to automatic tiling behaviour.
void AddOptionalIntAttr(OpDef &op, const char *name, int64_t defaultValue) {
  op.Attr(name).AttrType(OPTIONAL).Int(defaultValue);
}

// Static-shape only: the tiling requires exact M/N/K divisibility, so the op deliberately
// advertises no dynamic shape/rank/format support; those flags would claim a capability the
// tiling cannot honour. softsync keeps the fuzzy sync contract.
void ConfigureStaticAicore(OpAICoreConfig &config) {
  config.DynamicCompileStaticFlag(true);
  config.NeedCheckSupportFlag(false);
  config.DynamicShapeSupportFlag(false);
  config.DynamicRankSupportFlag(false);
  config.DynamicFormatFlag(false);
  config.ExtendCfgInfo("softsync.flag", "true");
}
}  // namespace

class InnerSwiGLUProj : public OpDef {
 public:
  explicit InnerSwiGLUProj(const char *name) : OpDef(name) {
    ConfigureFp16NzPort(this->Input("x1"), true);
    ConfigureFp16NzPort(this->Input("x2"), true);
    ConfigureFp16NzOutput(this->Output("y"));

    // 0 = auto. Exposed for tiling experiments, not required by the export.
    AddOptionalIntAttr(*this, "base_m", kDefaultAutoTiling);
    AddOptionalIntAttr(*this, "base_n", kDefaultAutoTiling);
    // 1 = double-buffered resident B (next column prefetched under the current one).
    // Default 0: the single-region pipeline is the correctness-first path; validate it on
    // device before enabling this (see README "## 4 实现与调度", item R2).
    AddOptionalIntAttr(*this, "dbl_b", kDefaultAutoTiling);

    OpAICoreConfig aicConfig;
    ConfigureStaticAicore(aicConfig);
    this->AICore().AddConfig("ascend310p", aicConfig);
  }
};

OP_ADD(InnerSwiGLUProj);
}  // namespace ops
