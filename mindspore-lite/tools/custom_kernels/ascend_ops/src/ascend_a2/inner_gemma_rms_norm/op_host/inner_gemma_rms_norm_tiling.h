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
 * \file inner_gemma_rms_norm_tiling.h
 * \brief Host tiling for InnerGemmaRmsNorm (A2 / arch22). Standalone tiling class in the
 *        same de-frameworked style as fused_causal_conv_silu_tiling.h: plain methods, one
 *        IMPL_OP_OPTILING(...).Tiling(func, sizeof(struct)) registration.
 *
 * Schedule: x1/x2 are viewed as [rows, H] over the last dim (any leading dims flatten), rows are
 * dealt to AIV cores in contiguous blocks. The kernel is bandwidth-bound (one fp16 row in, one
 * fp16 row out + 4B rstd in pure mode; two rows in, two rows out in add mode), so one core per
 * row-stream is enough; no workspace, tiling key 0.
 */

#ifndef INNER_GEMMA_RMS_NORM_TILING_H
#define INNER_GEMMA_RMS_NORM_TILING_H

#include <cstdint>
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/inner_gemma_rms_norm_tiling_data.h"

namespace optiling {

class InnerGemmaRmsNormTiling {
 public:
  explicit InnerGemmaRmsNormTiling(gert::TilingContext *context) : context_(context) {}
  ~InnerGemmaRmsNormTiling() = default;

  // Runs validation and the PostTiling write-back in order.
  ge::graphStatus DoTiling();

 private:
  // Input/output indices (op-def order: x1, x2, gamma -> y, sum, rstd); epsilon is attr 0 and
  // add_residual is attr 1.
  static constexpr size_t X1_IDX = 0;
  static constexpr size_t X2_IDX = 1;
  static constexpr size_t GAMMA_IDX = 2;
  static constexpr size_t Y_IDX = 0;
  static constexpr size_t SUM_IDX = 1;
  static constexpr size_t RSTD_IDX = 2;
  static constexpr size_t EPSILON_ATTR_IDX = 0;
  static constexpr size_t ADD_RESIDUAL_ATTR_IDX = 1;

  // Validates ranks, the H constraints, shape consistency and dtypes; parses rows/h/attrs.
  ge::graphStatus ParseAndCheck();
  // Writes tilingData_, block dim, tiling key and workspace size into the context.
  ge::graphStatus PostTiling(uint64_t aivNum);

  gert::TilingContext *context_ = nullptr;
  tiling_detail::InnerGemmaRmsNormTilingData tilingData_{};
};
}  // namespace optiling
#endif  // INNER_GEMMA_RMS_NORM_TILING_H
