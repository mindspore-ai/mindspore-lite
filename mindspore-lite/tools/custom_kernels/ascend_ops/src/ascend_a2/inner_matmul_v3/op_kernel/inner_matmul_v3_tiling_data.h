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
 * \file inner_matmul_v3_tiling_data.h
 * \brief Host/device tiling-data contract for InnerMatmulV3 (ascend910b).
 *
 * `matmulTiling` is a stock TCubeTiling produced on the host by
 * matmul_tiling::MatmulApiTiling and consumed on the device by the CANN high-level
 * Matmul API (MatmulImpl, lib/matmul_intf.h) -- the same tiling struct CANN's built-in
 * MatMulV3 kernel carries. Everything after it is what the API cannot express: the logical
 * GEMM shape (the API reads only the padded/paged fields of TCubeTiling), whether a bias was
 * connected, and whether the weight bytes are fractal NZ.
 *
 * The struct lives in namespace InnerMatmulV3 rather than in the global namespace. Every consumer
 * names it qualified -- REGISTER_TILING_DEFAULT / GET_TILING_DATA in the kernel, and the
 * GetTilingData<...> reservation plus sizeof in the host tiling registration -- so both halves
 * still see one byte-identical layout while nothing is added to the global namespace.
 */

#ifndef INNER_MATMUL_V3_TILING_DATA_H
#define INNER_MATMUL_V3_TILING_DATA_H

#include <cstdint>

#include "kernel_tiling/kernel_tiling.h"

// cppcheck-suppress syntaxError ; cppcheck assumes a standalone .h is C, every includer is C++.
namespace InnerMatmulV3 {

// Tiling-data struct alignment (bytes); mirrors STRUCT_ALIGNAS in the sibling ops.
constexpr uint32_t INNER_MATMUL_V3_STRUCT_ALIGNAS = 8;

#pragma pack(push, 8)
struct alignas(INNER_MATMUL_V3_STRUCT_ALIGNAS) InnerMatmulV3TilingData {
  // Multi-core Cube tiling: baseM/baseN/baseK, L1 depths, per-core shapes and usedCoreNum.
  // The framework reserves exactly this many bytes for the raw tiling buffer, so it has to be
  // first: the Matmul API is handed `&matmulTiling` and reads it as a plain TCubeTiling.
  TCubeTiling matmulTiling;

  // ── logical GEMM shape ──
  uint64_t m = 0;  // activation rows    (x1.dim0 ... dim(n-2) folded together)
  uint64_t n = 0;  // output features    (x2.dim0)
  uint64_t k = 0;  // input features     (x2.dim1; must be a multiple of 16 for the NZ path)

  // 1 when input 2 (bias) is present. Taken from tiling rather than from the GM pointer,
  // because GE may hand an unconnected optional input a non-null placeholder address.
  uint32_t hasBias = 0;
  // N is cut into tiles of two sizes: the first `nBigCores` cores take `matmulTiling.singleCoreN`
  // columns each and the last ones take `nSmallN` (the remainder), which together cover N exactly.
  // A tile that divides N evenly keeps a single size (nBigCores == usedCoreNum, nSmallN ==
  // singleCoreN). This pair is the only way the kernel's one-dimensional grid can express a
  // non-uniform cut.
  uint32_t nBigCores = 0;
  uint32_t nSmallN = 0;
  // 1 when x2 holds the fractal-ordered bytes of the [N, K] weight instead of ND row-major
  // (the `weight_nz` attribute). Only the B GM->L1 copy differs: NZ lands the same L1 bytes
  // with a plain fractal-block copy instead of the DMA's ND->NZ conversion.
  uint32_t weightNz = 0;
};
#pragma pack(pop)

}  // namespace InnerMatmulV3

#endif  // INNER_MATMUL_V3_TILING_DATA_H
