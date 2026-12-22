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

#ifndef OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_STORE_H
#define OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_STORE_H

#include "fused_modulated_residual_layer_norm_nz.h"  // NOLINT(build/include_subdir)

namespace FusedModulatedResidualLayerNormNz {

// Write the hold tile as y NZ in 256-column chunks. Two TransDataTo5HD
// (16x16 transpose) passes move the chunk from row-major hold into a
// contiguous [chunkN1][16][16] NZ buffer, then one DataCopy writes chunkN1
// 512B bursts straight into the NZ fractals (stride m1 * 16 blocks of 32B).
// x1All_[0] is the transpose temp; outH_ is a double buffer, so MTE3
// overlaps the next chunk's vector work and the next group's phase 1.
// Fixed pointer tables are prepared once per call; only the 16 hold row
// pointers advance between chunks.
__aicore__ inline void FusedModulatedResidualLayerNormNz::StoreY(uint32_t g, uint32_t m0) {
  // A single 16-column block is already row-major in NZ storage
  // ([1][m1][16][16] == ND [rows][16]); copy the hold tile straight out and
  // avoid the single-repeat TransDataTo5HD transpose.
  if (n_ == kNzInnerDim) {
    SetFlag<HardEvent::V_MTE3>(evV2M3Out_[0]);
    WaitFlag<HardEvent::V_MTE3>(evV2M3Out_[0]);
    DataCopy(yGm_[static_cast<uint64_t>(m0) * n_], holdH_, kGroupRows * kNzInnerDim);
    SetFlag<HardEvent::MTE3_V>(evOutV_[0]);
    WaitFlag<HardEvent::MTE3_V>(evOutV_[0]);
    return;
  }
  const uint64_t holdBase = reinterpret_cast<uint64_t>(holdH_.GetPhyAddr());
  const uint64_t tempBase = reinterpret_cast<uint64_t>(x1All_.GetPhyAddr());
  const uint64_t outBase = reinterpret_cast<uint64_t>(outH_.GetPhyAddr());
  const uint32_t chunks = n_ / chunkCols_;
  const DataCopyParams yParams(static_cast<uint16_t>(chunkN1_), static_cast<uint16_t>(kNzInnerDim), 0,
                               static_cast<uint16_t>(m1_ * kNzInnerDim - kNzInnerDim));
  uint64_t holdRows[kGroupRows];
  uint64_t tempRows[kGroupRows];
  uint64_t outRows[2][kGroupRows];
  for (uint32_t i = 0; i < kGroupRows; ++i) {
    holdRows[i] = holdBase + static_cast<uint64_t>(i) * n_ * sizeof(half);
    tempRows[i] = tempBase + static_cast<uint64_t>(i) * kNzInnerDim * sizeof(half);
    outRows[0][i] = outBase + static_cast<uint64_t>(i) * kNzInnerDim * sizeof(half);
    outRows[1][i] = outBase + chunkElems_ * sizeof(half) + static_cast<uint64_t>(i) * kNzInnerDim * sizeof(half);
  }
  TransDataTo5HDParams p1;
  p1.dstHighHalf = false;
  p1.srcHighHalf = false;
  p1.repeatTimes = static_cast<uint8_t>(chunkN1_);
  p1.dstRepStride = static_cast<uint16_t>(kNzInnerDim);
  p1.srcRepStride = 1;
  TransDataTo5HDParams p2;
  p2.dstHighHalf = false;
  p2.srcHighHalf = false;
  p2.repeatTimes = static_cast<uint8_t>(chunkN1_);
  p2.dstRepStride = static_cast<uint16_t>(kNzInnerDim);
  p2.srcRepStride = static_cast<uint16_t>(kNzInnerDim);
  const uint64_t colStride = static_cast<uint64_t>(chunkCols_) * sizeof(half);
  for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
    const uint32_t slot = outSeq_ & 1U;
    if (outSeq_ >= 2U) {
      WaitFlag<HardEvent::MTE3_V>(evOutV_[slot]);
    }
    // Pass 1: hold rows -> temp [b][k][m].
    TransDataTo5HD<half>(tempRows, holdRows, p1);
    // Pass 2: temp -> out [b][m][k] (contiguous NZ chunk).
    TransDataTo5HD<half>(outRows[slot], tempRows, p2);
    SetFlag<HardEvent::V_MTE3>(evV2M3Out_[slot]);
    WaitFlag<HardEvent::V_MTE3>(evV2M3Out_[slot]);
    LocalTensor<half> out = outH_[slot * chunkElems_];
    const uint64_t gmOfs = (static_cast<uint64_t>(chunk) * chunkN1_ * m1_ + g) * kNzFractalElems;
    DataCopy(yGm_[gmOfs], out, yParams);
    SetFlag<HardEvent::MTE3_V>(evOutV_[slot]);
    ++outSeq_;
    for (uint32_t i = 0; i < kGroupRows; ++i) {
      holdRows[i] += colStride;
    }
  }
}

}  // namespace FusedModulatedResidualLayerNormNz

#endif  // OPT_FUSED_MODULATED_RESIDUAL_LAYER_NORM_NZ_STORE_H
