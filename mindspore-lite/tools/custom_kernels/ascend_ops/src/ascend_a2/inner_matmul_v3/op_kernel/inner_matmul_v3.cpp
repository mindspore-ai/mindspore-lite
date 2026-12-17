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
 * \file inner_matmul_v3.cpp
 * \brief Device-kernel entry for InnerMatmulV3 (ascend910b).
 *
 * This is the ONLY .cpp under op_kernel/ -- the build globs *.cpp and would otherwise try to
 * compile every translation unit as its own kernel entry. Its name must equal `opFile.value`
 * from the op-def (set explicitly to "inner_matmul_v3"), since the CMake build compiles
 * op_kernel/${opFile}.cpp.
 *
 * The entry sits in an unnamed namespace: the CANN prebuild #includes this source into the
 * generated per-tiling-key translation unit and calls the (renamed) entry from that same unit,
 * so unqualified lookup still resolves it through the unnamed namespace's implicit
 * using-directive while the user symbol stays unexported. The tiling macros take the qualified
 * InnerMatmulV3::InnerMatmulV3TilingData, which the CANN codegen can name at global scope.
 *
 * Input order (must match the op-def and the ONNX Custom node):
 *   x1, x2, bias, y, workspace, tiling
 *
 * The GEMM itself is the CANN high-level Matmul API -- the same engine CANN's built-in MatMulV3
 * drives: Init() takes the host's TCubeTiling, SetTensorA/B describe the operands, IterateAll()
 * writes C. Multi-core placement is NOT part of that API: a core computes exactly the tile
 * described by singleCoreM/singleCoreN at the GM address it is handed and never consults its
 * block index, so handing every core the same base addresses makes them all compute tile (0, 0).
 * The kernel therefore derives each core's (m, n) offset from the block index itself, which the
 * host makes unambiguous by splitting only one of the two axes.
 *
 * The only thing that varies between the ND and the NZ weight is the CubeFormat in B's
 * MatmulType: NZ turns the GM->L1 fetch of the weight into a plain fractal-block copy instead of
 * the DMA's ND->NZ conversion, with L0 filling and the Mmad unchanged.
 */

#include <kernel_operator.h>

#include "lib/matmul_intf.h"
#include "./inner_matmul_v3_tiling_data.h"

using AscendC::GlobalTensor;
using AscendC::MatmulImpl;
using AscendC::MatmulType;
using AscendC::TPipe;
using AscendC::TPosition;

namespace {
using InnerMatmulV3::InnerMatmulV3TilingData;

// Both operands are positive: the host rejects m, n or k <= 0 during tiling.
__aicore__ inline int32_t CeilDiv(int32_t dividend, int32_t divisor) { return (dividend + divisor - 1) / divisor; }

__aicore__ inline int32_t MinI32(int32_t lhs, int32_t rhs) { return lhs < rhs ? lhs : rhs; }

// Where this core's tile sits in the M x N problem and how large it is. `valid == false` means
// the tiling cannot be placed on any block, so the caller leaves the output untouched.
struct CoreTile {
  int32_t mOffset;
  int32_t nOffset;
  int32_t rows;
  int32_t cols;
  bool valid;
};

// The core grid the host tiling describes. Host tiling pins the split to one axis, so the grid is
// mGrid x 1 or 1 x nGrid; for an N split the column tiles come in two widths (see the tiling-data
// header) -- the first `nBigCores` cores take `singleCoreN` columns and the rest take `nSmallN`,
// which together cover N exactly. Returns false for a tiling the host would not have written: a
// zero tile would divide by zero, and a usedCoreNum that disagrees with the tile sizes means the
// buffer is not the one this tiling produced.
__aicore__ inline bool DeriveCoreGrid(const InnerMatmulV3TilingData &tilingData, int32_t &mGrid, int32_t &nGrid) {
  const auto &tiling = tilingData.matmulTiling;
  if (tiling.singleCoreM <= 0 || tiling.singleCoreN <= 0) {
    return false;
  }
  const int32_t m = static_cast<int32_t>(tilingData.m);
  const int32_t n = static_cast<int32_t>(tilingData.n);
  mGrid = CeilDiv(m, tiling.singleCoreM);
  if (mGrid > 1) {
    // M is the split axis: a core takes one M tile and all of N.
    nGrid = 1;
    return tiling.usedCoreNum <= 0 || tiling.usedCoreNum == mGrid;
  }
  const int32_t bigCores = static_cast<int32_t>(tilingData.nBigCores);
  const int32_t smallN = static_cast<int32_t>(tilingData.nSmallN);
  if (bigCores < 1 || smallN < 1 || bigCores > tiling.usedCoreNum) {
    return false;
  }
  nGrid = bigCores + CeilDiv(n - bigCores * tiling.singleCoreN, smallN);
  return tiling.usedCoreNum <= 0 || tiling.usedCoreNum == nGrid;
}

// Maps the block index to its tile: cores are numbered along the one split axis, starting at the
// origin of the other one, so the block index alone identifies the tile.
__aicore__ inline CoreTile LocateCoreTile(const InnerMatmulV3TilingData &tilingData, int32_t blockIdx) {
  CoreTile tile{0, 0, 0, 0, false};
  int32_t mGrid = 0;
  int32_t nGrid = 0;
  if (!DeriveCoreGrid(tilingData, mGrid, nGrid) || blockIdx < 0 || blockIdx >= mGrid * nGrid) {
    return tile;
  }
  const int32_t m = static_cast<int32_t>(tilingData.m);
  const int32_t n = static_cast<int32_t>(tilingData.n);
  const auto &tiling = tilingData.matmulTiling;
  const bool mSplit = mGrid > 1;
  tile.mOffset = mSplit ? blockIdx * tiling.singleCoreM : 0;
  tile.cols = n;
  if (!mSplit) {
    const int32_t bigCores = static_cast<int32_t>(tilingData.nBigCores);
    const int32_t smallN = static_cast<int32_t>(tilingData.nSmallN);
    const bool isBig = blockIdx < bigCores;
    tile.nOffset =
      isBig ? blockIdx * tiling.singleCoreN : bigCores * tiling.singleCoreN + (blockIdx - bigCores) * smallN;
    tile.cols = isBig ? tiling.singleCoreN : smallN;
  }
  // The last tile along either axis is clamped to the axis end, so a tile the host sized to the
  // remainder never reads or writes past the tensor.
  tile.rows = MinI32(tiling.singleCoreM, m - tile.mOffset);
  tile.cols = MinI32(tile.cols, n - tile.nOffset);
  tile.valid = true;
  return tile;
}

// Operand addresses in op-def order, bundled so the helpers below take a parameter object.
struct InnerMatmulV3Operands {
  GM_ADDR x1;
  GM_ADDR x2;
  GM_ADDR bias;
  GM_ADDR y;
};

// y = x1 * x2^T + bias, with x1 [..., M, K] read as [M, K], x2 [N, K] read as the transposed
// operand, and bias fp32 [N].
template <typename T, CubeFormat WEIGHT_FORMAT>
__aicore__ inline void RunInnerMatmulV3(const InnerMatmulV3Operands &operands,
                                        const InnerMatmulV3TilingData &tilingData, TPipe &pipe) {
  using ActivationType = MatmulType<TPosition::GM, CubeFormat::ND, T, false>;
  using WeightType = MatmulType<TPosition::GM, WEIGHT_FORMAT, T, true>;
  using OutputType = MatmulType<TPosition::GM, CubeFormat::ND, T, false>;
  // The Cube's C2 bias table consumes fp32, so the input is fp32 for both activation dtypes.
  using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float, false>;

  const int32_t m = static_cast<int32_t>(tilingData.m);
  const int32_t n = static_cast<int32_t>(tilingData.n);
  const int32_t k = static_cast<int32_t>(tilingData.k);
  // Which tile of the M x N problem this core owns. An unplaceable tiling leaves the output
  // untouched rather than computing from data the host did not write.
  const CoreTile tile = LocateCoreTile(tilingData, static_cast<int32_t>(AscendC::GetBlockIdx()));
  if (!tile.valid) {
    return;
  }

  // The activation's leading dims were folded into M by the tiling pass and the buffers are
  // contiguous, so [..., M, K] is plain M x K here and [..., M, N] is plain M x N on the way out.
  // Every tensor is offset to this core's tile; the row strides stay the full M x K / M x N,
  // which is what SetOrgShape below tells the API.
  GlobalTensor<T> x1Global;
  x1Global.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(operands.x1) + static_cast<uint64_t>(tile.mOffset) * k,
                           static_cast<uint64_t>(tile.rows) * k);
  // Row nOffset of an ND weight sits nOffset * K elements in. In NZ the K fractals are
  // outermost and the N rows of one fractal run consecutively, so the same row sits nOffset *
  // C0 elements in -- the offset the Matmul API itself computes for an NZ operand
  // (CopyNZ2NZImpl: row * C0 + col * align16(orgN)). Both are expressible because the host
  // admits only whole fractals for N and K, so a tile never starts mid-fractal.
  constexpr uint64_t C0 = 32U / sizeof(T);
  const uint64_t weightOffset = (WEIGHT_FORMAT == CubeFormat::NZ) ? static_cast<uint64_t>(tile.nOffset) * C0
                                                                  : static_cast<uint64_t>(tile.nOffset) * k;
  GlobalTensor<T> x2Global;
  x2Global.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(operands.x2) + weightOffset,
                           static_cast<uint64_t>(tile.cols) * k);
  GlobalTensor<T> yGlobal;
  yGlobal.SetGlobalBuffer(
    reinterpret_cast<__gm__ T *>(operands.y) + static_cast<uint64_t>(tile.mOffset) * n + tile.nOffset,
    static_cast<uint64_t>(tile.rows) * n);

  MatmulImpl<ActivationType, WeightType, OutputType, BiasType> mm;
  mm.Init(&tilingData.matmulTiling, &pipe);
  // The GEMM is M x N x K with x2 read as [N, K]. The original shape is the whole problem, not
  // this core's tile: orgKc is C's row stride, so it has to be the full N for a tile that starts
  // mid-row. For an NZ weight these are also its padded physical dims, which the host keeps
  // equal to the logical ones by rejecting an N or K that is not a whole number of fractals.
  mm.SetOrgShape(m, n, k, k, n);
  // This core's tile -- the tiling's single-core shape for every core but the last, which gets
  // the remainder. SetSingleShape overrides what Init() took from the tiling.
  mm.SetSingleShape(tile.rows, tile.cols, k);
  mm.SetTensorA(x1Global);
  mm.SetTensorB(x2Global, true);  // x2 is [N, K]: the transposed operand
  if (tilingData.hasBias != 0U) {
    GlobalTensor<float> biasGlobal;
    biasGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(operands.bias) + static_cast<uint64_t>(tile.nOffset),
                               static_cast<uint64_t>(tile.cols));
    mm.SetBias(biasGlobal);
  }
  mm.IterateAll(yGlobal);
}

// hasBias and weightNz come from the tiling (the `weight_nz` attribute and input presence),
// never from the GM pointers: GE may hand an unconnected optional input a placeholder address.
// x1 and x2 share one dtype (the op-def declares no mixed combination and tiling re-checks it).
template <typename T>
__aicore__ inline void DispatchInnerMatmulV3(const InnerMatmulV3Operands &operands,
                                             const InnerMatmulV3TilingData &tilingData, TPipe &pipe) {
  if (tilingData.weightNz != 0U) {
    RunInnerMatmulV3<T, CubeFormat::NZ>(operands, tilingData, pipe);
  } else {
    RunInnerMatmulV3<T, CubeFormat::ND>(operands, tilingData, pipe);
  }
}

constexpr size_t kEntryArgCount = 6;

// Entry arguments in CANN ABI order. The generated wrapper passes
// (x1, x2, bias, y, workspace, tiling) by position, so the signature cannot be
// replaced by a parameter object at the call site; accept the pack, bind it to
// these names and check its arity so op-def / wrapper drift fails to compile
// instead of shifting arguments.
struct InnerMatmulV3EntryArgs {
  GM_ADDR x1;
  GM_ADDR x2;
  GM_ADDR bias;
  GM_ADDR y;
  GM_ADDR workspace;
  GM_ADDR tiling;
};

// The kernel entry is file-local (see the file header): the CANN prebuild renames it per tiling
// key and calls it from the same translation unit it is #included into.
template <typename... Args>
__aicore__ inline void inner_matmul_v3(Args... args) {
  static_assert(sizeof...(Args) == kEntryArgCount, "inner_matmul_v3 expects 4 operands plus workspace and tiling");
  const InnerMatmulV3EntryArgs entryArgs{args...};
  GM_ADDR tiling = entryArgs.tiling;
  REGISTER_TILING_DEFAULT(InnerMatmulV3::InnerMatmulV3TilingData);
  GET_TILING_DATA(tilingData, tiling);
  // The op is Cube-only. The workspace is the framework's system workspace; the Matmul API path
  // used here needs no scratch of its own, but it is registered so that any part of the API that
  // resolves a user workspace still has a valid base address.
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
  AscendC::SetSysWorkspace(entryArgs.workspace);
  TPipe pipe;
  const InnerMatmulV3Operands operands{entryArgs.x1, entryArgs.x2, entryArgs.bias, entryArgs.y};
  DispatchInnerMatmulV3<DTYPE_X1>(operands, tilingData, pipe);
}
}  // namespace
