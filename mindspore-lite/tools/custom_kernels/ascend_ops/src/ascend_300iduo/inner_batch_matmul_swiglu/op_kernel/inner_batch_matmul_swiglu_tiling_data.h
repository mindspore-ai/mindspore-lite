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
 * ============================================================================
 */
// Host/device shared parameters of the hand-written Cube channel (POD, packed to 8 bytes so that
// both sides agree byte for byte).
// The structs are declared in namespace InnerBatchMatMulSwiGLU and re-exported through the global
// aliases below: CANN's REGISTER_TILING_DEFAULT / GET_TILING_DATA registration and the kernel
// entry resolve the names from the global scope, so the global names must stay visible. The host
// and device copies must stay identical.
#ifndef INNER_BATCH_MATMUL_SWIGLU_TILING_DATA_H_
#define INNER_BATCH_MATMUL_SWIGLU_TILING_DATA_H_

#include <cstdint>

namespace InnerBatchMatMulSwiGLU {
// Upper bound of the broadcast batch rank. The kernel walks the arrays below with this many
// entries (batchDimNum is always this value), so the host shape rules must agree -- the host
// tiling static_asserts IBMM_MAX_BATCH_DIM == kIbmmMaxBatchDim.
constexpr uint32_t kIbmmMaxBatchDim = 6;
// K span of one L1 chunk (InnerBatchMatMulSwiGLUKernel::kL1_): 128 for a narrow tile (baseN <= 128 on the
// 1x1 path), 64 once a 256-edge tile has to stay double buffered in L0 (tileMul = 2 or baseN > 128).
// The host tiling emits the same pair (kKL1Narrow / kKL1Wide -> tileK) and aligns the slab depth
// bSlabK to the wide value, so both sides read them from here instead of copying the literals.
constexpr uint32_t kIbmmKL1Narrow = 128;
constexpr uint32_t kIbmmKL1Wide = 64;
// The 8-byte packing CANN assumes for the host->device tiling byte stream; #pragma pack and
// alignas must use the same value.
constexpr uint32_t kTilingPackAlign = 8;

#pragma pack(push, 8)
struct alignas(kTilingPackAlign) InnerBatchMatMulSwiGLUParams {
  uint32_t m;            // output rows M (second-to-last dim of x1)
  uint32_t n;            // output columns N (last dim of x2)
  uint32_t k;            // reduction dim K
  uint32_t batchCount;   // total batch count after broadcasting
  uint32_t coreNum;      // available AI Core count
  uint32_t usedCoreNum;  // cores actually used (= even split of min(totalTiles, coreNum))
  uint32_t baseM;        // tile size along M (= rows of one L0C accumulator)
  uint32_t baseN;        // tile size along N (= columns of one L0C accumulator)
  uint32_t tileMul;      // 1 = single tile; 2 = 2x2 output blocking (4 L0C accumulators, A/B reused 2x)
  uint32_t mTiles;       // tile count along M
  uint32_t nTiles;       // tile count along N
  uint32_t totalTiles;   // batchCount * mTiles * nTiles
  uint32_t tilePerCore;  // tiles per core (contiguous column-major assignment)
  uint32_t batchDimNum;  // number of broadcast batch dims (always 6, right aligned)
  uint32_t outBatchDim[kIbmmMaxBatchDim];    // size of every broadcast batch dim
  uint64_t x1BatchStride[kIbmmMaxBatchDim];  // element stride of each x1 batch dim (0 when broadcast)
  uint64_t x2BatchStride[kIbmmMaxBatchDim];  // element stride of each x2 batch dim (0 when broadcast)
  uint64_t cBatchStride[kIbmmMaxBatchDim];   // element stride of each output batch dim
  uint32_t strideAssign;  // 1 = cross-core stride assignment (cores share one B column when B is not resident)
  uint32_t grpSched;      // 0 = contiguous (per tilePerCore); 1 = A-stationary phased (each core sweeps all ni of
                          // one mi before moving on); 2 = N-wave / grouped A-stationary (split by coreGroups)
  uint32_t biasMode;      // 0 = no bias; 1 = row bias ([batch..., 1, N]); 2 = full bias ([batch..., M, N])
  uint64_t biasBatchStride[kIbmmMaxBatchDim];  // element stride of each bias batch dim (0 when broadcast)
  uint32_t smallM;  // 1 = small-M path (M <= 64): baseM = M, single L0 buffer, per-chunk prefetch
  // Row-bias implementation of the 1x1 / small-M paths (appended field; see SelectRowBiasImpl):
  //   1 = extra K=16 bias Mmad accumulates bias inside L0C (A'=1, row 0 of B'=bias);
  //   0 = write-back fp32 broadcast Add (stage bias GM->UB, Cast, Add on the fp32 C tile).
  // The 2x2 path always uses the Mmad. Ignored when biasMode != 1.
  uint32_t rowBiasMmad;
  // 2x2 path only: K depth of one L1 "slab" that A and B are prefetched in (0 = disabled, the
  // per-chunk kL1 prefetch is kept). A slab must divide K exactly and be a multiple of the kernel
  // kL1, so the 2x2 K loop stays tail-free. The GM->L1 copies then become 4x longer bursts
  // (2 KB -> 8 KB per DataCopy block), which is what the MTE2 pipe needs to reach its peak
  // per-core rate; the per-chunk L0 fill / Mmad cadence is unchanged.
  uint32_t bSlabK;
  // A-stationary schedule (grpSched = 2): the cores are split into coreGroups groups, each owning a
  // contiguous slice of the N tiles, so a wave only keeps coreGroups B columns resident in L2.
  // 1 = all cores share the N sweep (biggest A footprint, one B column); 2 = halves the A footprint
  // at the cost of a second B column. Ignored unless grpSched == 2 and nTiles % coreGroups == 0.
  uint32_t coreGroups;
  // Fused SwiGLU epilogue (InnerBatchMatMulSwiGLU): 1 = write SwiGLU(gate, up) in NZ layout
  // with the weight columns interleaved per 128-column gate/up block pair; 0 = plain GEMM.
  uint32_t fuseSwiGLU;
  float outScale;  // fp16 output pre-scale folded into the SwiGLU sigmoid denominator numerator
};

struct alignas(kTilingPackAlign) InnerBatchMatMulSwiGLUTilingData {
  InnerBatchMatMulSwiGLUParams cube;  // Cube channel parameters
  uint32_t useCube;                   // reserved (always 1)
};
#pragma pack(pop)
}  // namespace InnerBatchMatMulSwiGLU

// Global names required by the CANN tiling registration and the kernel entry.
using InnerBatchMatMulSwiGLUParams = InnerBatchMatMulSwiGLU::InnerBatchMatMulSwiGLUParams;
using InnerBatchMatMulSwiGLUTilingData = InnerBatchMatMulSwiGLU::InnerBatchMatMulSwiGLUTilingData;

#endif  // INNER_BATCH_MATMUL_SWIGLU_TILING_DATA_H_
