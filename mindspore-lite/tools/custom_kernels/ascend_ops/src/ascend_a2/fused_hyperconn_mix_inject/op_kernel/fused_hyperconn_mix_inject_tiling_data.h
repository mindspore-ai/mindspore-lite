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

/* fused_hyperconn_mix_inject_tiling_data.h Host/device tiling-data contract for
   FusedHyperconnMixInject (ascend910b, AIV vector kernel). */

#ifndef FUSED_HYPERCONN_MIX_INJECT_TILING_DATA_H
#define FUSED_HYPERCONN_MIX_INJECT_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

// Tile constants and the host/device tiling-data struct live in a named
// namespace to keep them out of the global scope. The header is shared by the
// host tiling and the device kernel; CANN's REGISTER_TILING_DEFAULT /
// GET_TILING_DATA accept the qualified type (see the kernel entry).
namespace fused_hyperconn_mix_inject_tiling_detail {
// Vector-kernel and UB-layout constants shared by host tiling and the device
// kernel. Both sides must reference these definitions so the host UB budget and
// the kernel's InitScratch offsets cannot drift apart.
constexpr int64_t HMI_ALIGN_LANES = 64;       // elementwise ops run on 64-lane fp32/bf16 windows
constexpr int64_t HMI_MAX_ROWS_PER_CORE = 8;  // row-block cap per core (UB bound)
constexpr int64_t HMI_MAX_STREAMS = 16;       // inject_logits last-dim cap (broadcast scratch bound)
constexpr int64_t HMI_VEC_LANES = 64;         // lanes per vector repeat window (Duplicate fan-out)
constexpr int64_t HMI_ONES_LANES = 64;        // fp32 ones buffer (sigmoid reciprocal Div)
constexpr int64_t HMI_INJ_PAD = 8;            // scratch pad on the small inject buffers
constexpr int64_t HMI_UB_SLACK = 1024;        // host-side slack in the UB budget (bytes)
constexpr int64_t HMI_BYTES_F32 = 4;          // bytes per fp32 element
constexpr int64_t HMI_BYTES_BF16 = 2;         // bytes per bf16 element

constexpr uint64_t FUSED_HYPERCONN_MIX_INJECT_STRUCT_ALIGNAS = 8;
#pragma pack(push, 8)
struct alignas(FUSED_HYPERCONN_MIX_INJECT_STRUCT_ALIGNAS) FusedHyperconnMixInjectTilingData {
  int64_t rows;        // B*T (all leading dims flattened)
  int64_t cols;        // normed/mix_gate/hyper_input last dim (8192 in the model)
  int64_t hiddenSize;  // per-stream / mixed / block_out width (2048 in the model)
  int64_t numStreams;  // cols / hiddenSize (4 in the model, from inject_logits last dim)
  int64_t rowsPerCore;
  int64_t usedCoreNum;
  int64_t withInject;  // 0: mixer call (only `mixed` is written); 1: also new_hidden
  int64_t withMix;     // 0: inject-only call (only new_hidden is written); 1: also mixed
  float avgFactor;     // 1 / numStreams
};
#pragma pack(pop)
}  // namespace fused_hyperconn_mix_inject_tiling_detail

static_assert(sizeof(fused_hyperconn_mix_inject_tiling_detail::FusedHyperconnMixInjectTilingData) == 72,
              "tiling struct size");

#endif
