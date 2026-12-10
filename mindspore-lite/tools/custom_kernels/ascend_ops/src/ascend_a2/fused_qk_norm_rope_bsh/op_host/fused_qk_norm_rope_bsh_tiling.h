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
 * \file fused_qk_norm_rope_bsh_tiling.h
 * \brief Host tiling for FusedQKNormRopeBSH (A2 / arch22). Standalone tiling class in
 *        the same de-frameworked style as inner_gemma_rms_norm_tiling.h: plain methods, one
 *        IMPL_OP_OPTILING(...).Tiling(func, sizeof(struct)) registration.
 *
 * Schedule: q/k are flat BSH rows ([M..., H*D]); the leading dims flatten to tokens and each
 * block is `tokenBlock` tokens = tokenBlock*hq q rows followed by tokenBlock*hkv k rows (one
 * shared rotary half-table row per token). Blocks are dealt to AIV cores in contiguous ranges;
 * the block size is the largest of {8, 4, 2, 1} whose exact UB footprint fits the budget, and is
 * further capped so that a small-S launch still spreads at least two blocks per core.
 * Pure-AIV elementwise-class kernel: no workspace, tiling key 0.
 */

#ifndef FUSED_QK_NORM_ROPE_BSH_TILING_H
#define FUSED_QK_NORM_ROPE_BSH_TILING_H

#include <cstdint>
#include "exe_graph/runtime/tiling_context.h"
#include "../op_kernel/fused_qk_norm_rope_bsh_tiling_data.h"

namespace optiling {

class FusedQKNormRopeBSHTiling {
 public:
  explicit FusedQKNormRopeBSHTiling(gert::TilingContext *context) : context_(context) {}
  ~FusedQKNormRopeBSHTiling() = default;

  // Runs validation, block-size selection and the PostTiling write-back in order.
  ge::graphStatus DoTiling();

 private:
  // Socket indices follow the op definition: six inputs then two outputs; epsilon is attr 0.
  static constexpr size_t Q_IDX = 0;
  static constexpr size_t K_IDX = 1;
  static constexpr size_t GAMMA_Q_IDX = 2;
  static constexpr size_t GAMMA_K_IDX = 3;
  static constexpr size_t COS_IDX = 4;
  static constexpr size_t SIN_IDX = 5;
  static constexpr size_t Q_OUT_IDX = 0;
  static constexpr size_t K_OUT_IDX = 1;
  static constexpr size_t EPSILON_ATTR_IDX = 0;

  // True when the context and every input/output shape and desc accessor is non-null.
  bool AllTensorAccessorsPresent() const;
  // Validates ranks, shapes, the alignment constraints and dtypes; fills the shape fields.
  ge::graphStatus ParseAndCheck();
  // Largest token block whose exact UB footprint fits; 0 when even one token does not.
  uint32_t ChooseTokenBlock() const;
  // UB footprint of one block round, in bytes (mirrors the kernel's InitBuffer sizes).
  uint64_t BlockUbBytes(uint32_t tokenBlock) const;
  // Writes tilingData_, block dim, tiling key and workspace size into the context.
  ge::graphStatus PostTiling(uint64_t aivNum);

  gert::TilingContext *context_ = nullptr;
  tiling_detail::FusedQKNormRopeBSHTilingData tilingData_{};
};
}  // namespace optiling
#endif  // FUSED_QK_NORM_ROPE_BSH_TILING_H
