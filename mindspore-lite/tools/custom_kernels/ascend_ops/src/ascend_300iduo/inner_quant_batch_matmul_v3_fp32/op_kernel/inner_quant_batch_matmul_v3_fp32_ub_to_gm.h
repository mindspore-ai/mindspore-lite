/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details.
 * You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INNER_QUANT_BATCH_MATMUL_V3_FP32_UB_TO_GM_H
#define INNER_QUANT_BATCH_MATMUL_V3_FP32_UB_TO_GM_H

#if __has_include("utils/iterator.h")
#include "utils/iterator.h"
#else
#include "../../inner_quant_batch_matmul_v3/op_kernel/utils/iterator.h"
#endif

namespace PpMatMulNS {

// 4-byte (fp32) NZ output store (fp32-only extension; the sibling op's shared
// utils keep the generic form unchanged). A 16-element row of a column strip
// is 64B = two 32-byte data blocks, while the generic NZ form above derives
// its block counts from BLOCK_SIZE = 32/sizeof(DataType) (16 elements for a
// 2-byte type): applied to fp32 it would halve lenBurst and double nBurst,
// copying the right number of bytes to the wrong addresses. The tile geometry
// is the generic form's, only the 32B-block counts per row are doubled:
//   UB strip layout: [d/16][nTile*16] elements (strip-major, 16-element rows)
//   GM NZ layout:    [d/16][nVal*16] element slots (rows 0..nTileCeil of each
//                    strip written, the strip's tail left untouched).
template <ArchKind ArchTag>
struct ub_to_gm<ArchTag, float, DataFormat::NZ, DataFormat::NZ> {
  static constexpr uint32_t ELEMS_PER_ROW = 16;
  static constexpr uint32_t BLOCKS_PER_ROW = ELEMS_PER_ROW * sizeof(float) / 32;  // 2

  __aicore__ ub_to_gm(AscendC::GlobalTensor<float> gmTensor, AscendC::LocalTensor<float> ubTensor, uint32_t nTileActual,
                      uint32_t nTileCeil, uint32_t nVal, uint32_t dTileActual, uint32_t dTileCeil, uint32_t dVal) {
    constexpr uint64_t STRIDE_LIMIT = 65536;
    uint64_t dstStride = static_cast<uint64_t>(nVal - nTileCeil) * BLOCKS_PER_ROW;
    if (dstStride < STRIDE_LIMIT) {
      AscendC::DataCopy(gmTensor,                                            // dst
                        ubTensor,                                            // src
                        AscendC::DataCopyParams(dTileCeil / ELEMS_PER_ROW,   // nBurst
                                                nTileCeil * BLOCKS_PER_ROW,  // lenBurst
                                                0,                           // srcGap
                                                dstStride));                 // dstGap
    } else {
      for (uint64_t i = 0; i < dTileCeil / ELEMS_PER_ROW; ++i) {
        uint64_t dstOffset = i * nVal * ELEMS_PER_ROW;
        uint64_t srcOffset = i * nTileCeil * ELEMS_PER_ROW;
        AscendC::DataCopy(gmTensor[dstOffset],                                 // dst
                          ubTensor[srcOffset],                                 // src
                          AscendC::DataCopyParams(1,                           // nBurst
                                                  nTileCeil * BLOCKS_PER_ROW,  // lenBurst
                                                  0,                           // srcGap
                                                  0));                         // dstGap
      }
    }
  }
};

}  // namespace PpMatMulNS

#endif  // INNER_QUANT_BATCH_MATMUL_V3_FP32_UB_TO_GM_H
