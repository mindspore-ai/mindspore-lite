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
 * \file inner_matmul_v3_tiling.cpp
 * \brief Host tiling for InnerMatmulV3: validate the operands, cut the GEMM across cores, then
 * let CANN's matmul_tiling::MatmulApiTiling produce the TCubeTiling the Matmul API consumes.
 *
 * The tiling decisions made here are the ones the API has no opinion on:
 *   - which position/format/dtype each operand has (ND activation, ND-or-NZ weight, fp32 bias),
 *   - that the weight is the transposed operand (x2 is [N, K], i.e. transpose_x2 semantics),
 *   - the NZ preconditions (N and K must be whole fractal multiples),
 *   - how the GEMM is split across cores (the API places no cores; the kernel does).
 */

#include "op_tiling/inner_matmul_v3_tiling.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "securec.h"  // NOLINT(build/include_subdir)
#include "tiling/matrix/matmul_tiling.h"

namespace {
constexpr uint32_t X1_INDEX = 0;
constexpr uint32_t X2_INDEX = 1;
constexpr uint32_t BIAS_INDEX = 2;
constexpr uint32_t Y_INDEX = 0;
constexpr uint32_t WEIGHT_NZ_ATTR_INDEX = 0;

constexpr size_t MIN_ACTIVATION_RANK = 2;
constexpr size_t WEIGHT_RANK = 2;
constexpr size_t BIAS_RANK = 1;

// The Cube's fractal edge. An NZ tensor has no partial fractals, so both weight dims must be
// whole multiples of it.
constexpr uint64_t FRACTAL = 16;

constexpr int64_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int64_t INT32_MAX_AS_INT64 = 2147483647;

// Smallest tile worth giving a core on the split axis. Below one fractal the Cube has nothing
// to fill its L0 buffers with, so the split stops there instead of shaving the axis to the core
// count.
constexpr int64_t MIN_SPLIT_TILE = 16;

// Room for one line of the opt-in tiling dump (see DumpTilingDebug).
constexpr size_t DEBUG_LINE_SIZE = 512;

int64_t CeilDiv(int64_t dividend, int64_t divisor) { return (dividend + divisor - 1) / divisor; }

// Cut one axis into as many near-equal tiles as the core count and MIN_SPLIT_TILE allow, and
// return the tile length; the resulting core count is just how many such tiles cover the axis
// (CheckCoreGrid derives it, so the two cannot disagree).
// `alignToFractal` rounds the tile up so that every tile is a whole number of fractals, which is
// what an NZ weight needs to be addressable at a tile boundary.
int64_t SplitAxis(int64_t extent, int32_t cores, bool alignToFractal) {
  int64_t grid = CeilDiv(extent, MIN_SPLIT_TILE);
  if (grid > static_cast<int64_t>(cores)) {
    grid = cores;
  }
  if (grid < 1) {
    grid = 1;
  }
  int64_t tile = CeilDiv(extent, grid);
  if (alignToFractal) {
    tile = CeilDiv(tile, static_cast<int64_t>(FRACTAL)) * static_cast<int64_t>(FRACTAL);
  }
  return tile;
}

// How one axis is cut across cores: `grid` cores, the first `bigCores` of them taking `big`
// elements each and the rest taking `small`. A uniform split is the case bigCores == grid.
struct AxisSplit {
  int64_t big;
  int64_t small;
  int32_t bigCores;
  int32_t grid;
};

// Two tile sizes for a tile length that SplitAxis already chose: every core gets `tile` except the
// last, which takes whatever is left of the axis. A tile that divides the axis evenly keeps a
// single size.
// Splitting the axis into `q + 1` and `q` fractals instead -- so that all AICs start -- was tried
// and measured on the shapes this op serves (N = 2048 is 128 fractals over 20 AICs: 18 x 112 + 1 x 32
// here vs 8 x 112 + 12 x 96 there). It does not shorten the longest tile (128 fractals cannot be
// covered by 20 tiles shorter than 7 fractals), so the makespan is the same while the extra AICs
// only add per-core tiling and launch overhead: decode down_proj 38.03 -> 38.54 us, o_proj
// 15.17 -> 15.68 us, whole graph +0.3%. The remainder tile wins.
AxisSplit WithRemainderTile(int64_t extent, int64_t tile, int64_t grid) {
  AxisSplit split{};
  split.grid = static_cast<int32_t>(grid);
  split.big = tile;
  split.small = tile;
  split.bigCores = static_cast<int32_t>(grid);
  if (grid > 1) {
    const int64_t remainder = extent - (grid - 1) * tile;
    if (remainder < tile) {
      split.bigCores = static_cast<int32_t>(grid - 1);
      split.small = remainder;
    }
  } else {
    // One core owns the whole axis, so its tile is the axis (SplitAxis returns exactly that when
    // the grid is 1).
    split.small = extent;
    split.big = extent;
  }
  return split;
}

// Rows of an activation shaped [..., M, K] with every leading dim folded into M -- an N-D input
// is a batch of independent GEMMs sharing the weight, which is how F.linear reads it (and why
// the decode graph hands over a [B, S, H] tensor). Returns 0 for a leading dim that cannot be
// resolved (unknown or non-positive), which the caller rejects.
uint64_t ActivationRows(const gert::Shape &shape) {
  uint64_t rows = 1;
  for (size_t i = 0; i + 1 < shape.GetDimNum(); ++i) {
    const int64_t dim = shape.GetDim(i);
    if (dim <= 0) {
      return 0;
    }
    rows *= static_cast<uint64_t>(dim);
  }
  return rows;
}

// The op declares exactly two dtype combinations (bf16/fp16), so the mapping is total.
matmul_tiling::DataType ToTilingDtype(ge::DataType dtype) {
  return dtype == ge::DT_FLOAT16 ? matmul_tiling::DataType::DT_FLOAT16 : matmul_tiling::DataType::DT_BF16;
}

// Opt-in tiling dump: `INNER_MATMUL_V3_TILING_DEBUG=1` prints what the API chose for a given
// shape to stderr; when the value is an absolute path, the same line is appended to that file
// instead -- GE runs the tiling pass in a child process whose stderr it captures, so the file
// is the only way to see it from the converter. Off by default and silent otherwise.
void DumpTilingDebug(const InnerMatmulV3::InnerMatmulV3TilingData &tilingData, int32_t singleM, int32_t singleN) {
  const char *tilingDebug = std::getenv("INNER_MATMUL_V3_TILING_DEBUG");
  if (tilingDebug == nullptr || tilingDebug[0] == '\0') {
    return;
  }
  const auto &t = tilingData.matmulTiling;
  char line[DEBUG_LINE_SIZE];
  // A truncated line could show numbers that are not the tiling's, so securec reports an
  // overflow as an error and nothing is printed instead.
  const int len = snprintf_s(line, sizeof(line), sizeof(line) - 1,
                             "[inner_matmul_v3] m=%" PRId64 " n=%" PRId64 " k=%" PRId64
                             " | singleM=%d singleN=%d smallN=%u cores=%d "
                             "bigCores=%u | baseM=%d baseN=%d baseK=%d stepM=%d stepN=%d stepKa=%d stepKb=%d "
                             "depthA1=%d depthB1=%d iterateOrder=%d nz=%u\n",
                             static_cast<int64_t>(tilingData.m), static_cast<int64_t>(tilingData.n),
                             static_cast<int64_t>(tilingData.k), singleM, singleN, tilingData.nSmallN, t.usedCoreNum,
                             tilingData.nBigCores, t.baseM, t.baseN, t.baseK, t.stepM, t.stepN, t.stepKa, t.stepKb,
                             t.depthA1, t.depthB1, t.iterateOrder, tilingData.weightNz);
  if (len <= 0) {
    return;
  }
  std::fprintf(stderr, "%s", line);
  if (std::strchr(tilingDebug, '/') == nullptr) {
    return;
  }
  std::FILE *dump = std::fopen(tilingDebug, "a");
  if (dump == nullptr) {
    return;
  }
  std::fputs(line, dump);
  std::fclose(dump);
}
}  // namespace

namespace optiling {

void InnerMatmulV3Tiling::InitCompileInfo() {
  if (context_ == nullptr) {
    return;
  }
  auto platformInfoPtr = context_->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  compileInfo_.aicNum = ascendcPlatform.GetCoreNumAic();
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo_.l1Size);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfo_.l0ASize);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfo_.l0BSize);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfo_.l0CSize);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo_.ubSize);
}

ge::graphStatus InnerMatmulV3Tiling::GetPlatformInfo() {
  // The core count and the memory sizes are the inputs the tiler optimises against; a zero
  // means the platform query failed and the tiling would be meaningless.
  if (compileInfo_.aicNum == 0UL || compileInfo_.l1Size == 0UL || compileInfo_.l0CSize == 0UL) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InnerMatmulV3Tiling::CheckContext() {
  if (context_ == nullptr) {
    return ge::GRAPH_FAILED;
  }
  for (size_t i = X1_INDEX; i <= X2_INDEX; ++i) {
    if (context_->GetInputShape(i) == nullptr || context_->GetInputDesc(i) == nullptr) {
      return ge::GRAPH_FAILED;
    }
  }
  if (context_->GetOutputShape(Y_INDEX) == nullptr || context_->GetOutputDesc(Y_INDEX) == nullptr) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InnerMatmulV3Tiling::AnalyzeShapes() {
  const auto &x1Shape = context_->GetInputShape(X1_INDEX)->GetStorageShape();
  const auto &x2Shape = context_->GetInputShape(X2_INDEX)->GetStorageShape();
  const size_t x1Rank = x1Shape.GetDimNum();
  if (x1Rank < MIN_ACTIVATION_RANK || x2Shape.GetDimNum() != WEIGHT_RANK) {
    return ge::GRAPH_FAILED;
  }

  const uint64_t m = ActivationRows(x1Shape);
  const int64_t k = x1Shape.GetDim(x1Rank - 1);
  const int64_t n = x2Shape.GetDim(0);
  if (m == 0 || n <= 0 || k <= 0) {
    return ge::GRAPH_FAILED;
  }
  // x2 is the transposed operand: [N, K] shares K with the activation.
  if (x2Shape.GetDim(1) != k) {
    return ge::GRAPH_FAILED;
  }
  // The Matmul API carries the shapes in int32; a larger dim would silently wrap into a wrong
  // stride rather than failing. No real GEMM comes close, but this is what turns a silent
  // mis-read into a tiling error.
  if (m > INT32_MAX_AS_INT64 || n > INT32_MAX_AS_INT64 || k > INT32_MAX_AS_INT64) {
    return ge::GRAPH_FAILED;
  }

  tilingData_.m = m;
  tilingData_.n = static_cast<uint64_t>(n);
  tilingData_.k = static_cast<uint64_t>(k);

  // bias is an optional input, so "absent" has to be recorded here -- the device kernel cannot
  // tell, because GE may still hand it a placeholder address for the empty slot.
  const gert::StorageShape *biasShapePtr = context_->GetOptionalInputShape(BIAS_INDEX);
  if (biasShapePtr == nullptr) {
    tilingData_.hasBias = 0U;
    return ge::GRAPH_SUCCESS;
  }
  const auto &biasShape = biasShapePtr->GetStorageShape();
  if (biasShape.GetDimNum() != BIAS_RANK || biasShape.GetDim(0) != n) {
    return ge::GRAPH_FAILED;
  }
  tilingData_.hasBias = 1U;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InnerMatmulV3Tiling::AnalyzeDtype() {
  const ge::DataType activationDtype = context_->GetInputDesc(X1_INDEX)->GetDataType();
  if (activationDtype != ge::DT_BF16 && activationDtype != ge::DT_FLOAT16) {
    return ge::GRAPH_FAILED;
  }
  if (context_->GetInputDesc(X2_INDEX)->GetDataType() != activationDtype) {
    return ge::GRAPH_FAILED;
  }
  if (context_->GetOutputDesc(Y_INDEX)->GetDataType() != activationDtype) {
    return ge::GRAPH_FAILED;
  }
  if (tilingData_.hasBias != 0U) {
    const gert::CompileTimeTensorDesc *biasDesc = context_->GetOptionalInputDesc(BIAS_INDEX);
    if (biasDesc == nullptr || biasDesc->GetDataType() != ge::DT_FLOAT) {
      return ge::GRAPH_FAILED;
    }
  }
  return ge::GRAPH_SUCCESS;
}

// Reads the `weight_nz` attribute and checks the alignment an NZ weight needs: the fractal
// layout has no partial blocks, so N and K both have to be whole multiples of one.
ge::graphStatus InnerMatmulV3Tiling::ResolveWeightNz() {
  auto attrs = context_->GetAttrs();
  if (attrs == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const bool *weightNzPtr = attrs->GetAttrPointer<bool>(WEIGHT_NZ_ATTR_INDEX);
  if (weightNzPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  if (!*weightNzPtr) {
    tilingData_.weightNz = 0U;
    return ge::GRAPH_SUCCESS;
  }
  if (tilingData_.n % FRACTAL != 0 || tilingData_.k % FRACTAL != 0) {
    return ge::GRAPH_FAILED;
  }
  tilingData_.weightNz = 1U;
  return ge::GRAPH_SUCCESS;
}

// Ask CANN's tiler for the tiling of one core's tile.
// The split itself is decided here, not by the tiler. MultiCoreMatmulTiling does have a
// multi-core mode, but it is unusable under this op's contract: pinning it to one axis takes
// SetSingleShape, which replaces the split rather than restricting it, and the per-core N it
// picks on its own is not fractal-aligned, so an NZ weight could not be addressed at a tile
// boundary. What is left for it is the tile's internal tiling (base blocks, L1 depths), which it
// produces exactly as it would for CANN's own kernels.
ge::graphStatus InnerMatmulV3Tiling::PickTiling() {
  matmul_tiling::PlatformInfo platformInfo;
  platformInfo.socVersion = platform_ascendc::SocVersion::ASCEND910B;
  platformInfo.l1Size = static_cast<int64_t>(compileInfo_.l1Size);
  platformInfo.l0ASize = static_cast<int64_t>(compileInfo_.l0ASize);
  platformInfo.l0BSize = static_cast<int64_t>(compileInfo_.l0BSize);
  platformInfo.l0CSize = static_cast<int64_t>(compileInfo_.l0CSize);
  platformInfo.ubSize = static_cast<int64_t>(compileInfo_.ubSize);

  const matmul_tiling::DataType dtype = ToTilingDtype(context_->GetInputDesc(X1_INDEX)->GetDataType());
  const matmul_tiling::CubeFormat weightFormat =
    tilingData_.weightNz != 0U ? matmul_tiling::CubeFormat::NZ : matmul_tiling::CubeFormat::ND;
  const int32_t m = static_cast<int32_t>(tilingData_.m);
  const int32_t n = static_cast<int32_t>(tilingData_.n);
  const int32_t k = static_cast<int32_t>(tilingData_.k);
  const int64_t aicNum = static_cast<int64_t>(compileInfo_.aicNum);

  // Split the longer axis and only that one: the kernel places each core by its block index,
  // which names a tile unambiguously only if the grid is one-dimensional. Decode shapes (M == 1)
  // can only be split along N, so N wins a tie.
  //
  // The N side is recorded as two tile sizes (see AxisSplit): every core takes one full tile and
  // the last one takes the remainder, which for an NZ weight is still a whole fractal because N
  // already is (ResolveWeightNz).
  singleM_ = m;
  singleN_ = n;
  tilingData_.nBigCores = 1U;
  tilingData_.nSmallN = static_cast<uint32_t>(n);
  if (tilingData_.n >= tilingData_.m) {
    const int64_t tile = SplitAxis(n, aicNum, tilingData_.weightNz != 0U);
    const AxisSplit split = WithRemainderTile(n, tile, CeilDiv(n, tile));
    singleN_ = static_cast<int32_t>(split.big);
    tilingData_.nBigCores = static_cast<uint32_t>(split.bigCores);
    tilingData_.nSmallN = static_cast<uint32_t>(split.small);
  } else {
    singleM_ = static_cast<int32_t>(SplitAxis(m, aicNum, false));
  }

  matmul_tiling::MatmulApiTiling mm(platformInfo);
  mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dtype, false);
  // transpose_x2: x2 is [N, K], so B is the transposed operand.
  mm.SetBType(matmul_tiling::TPosition::GM, weightFormat, dtype, true);
  mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dtype);
  mm.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
  mm.SetBias(tilingData_.hasBias != 0U);
  // The original shape is the whole GEMM: it supplies the strides a tile cut out of it needs,
  // in particular C's row stride (orgN) for a tile that starts mid-row.
  mm.SetOrgShape(m, n, k);
  // One core's share, i.e. what the API is asked to lay its base blocks out for.
  mm.SetShape(singleM_, singleN_, k);

  const int64_t ret = mm.GetTiling(tilingData_.matmulTiling);
  if (ret == -1) {
    return ge::GRAPH_FAILED;
  }
  // The API never reads usedCoreNum -- it is for the caller, and here it tells the kernel how
  // many tiles the grid has. The grid comes from the split chosen above (not from dividing N by
  // the tile, which cannot see the two tile sizes); CheckCoreGrid re-derives it and rejects the
  // tiling if it is not the one asked for, so the two cannot drift apart.
  const int64_t mGrid = CeilDiv(static_cast<int64_t>(tilingData_.m), singleM_);
  const int64_t bigCores = static_cast<int64_t>(tilingData_.nBigCores);
  const int64_t nGrid = (mGrid > 1) ? 1
                                    : bigCores + CeilDiv(static_cast<int64_t>(tilingData_.n) - bigCores * singleN_,
                                                         static_cast<int64_t>(tilingData_.nSmallN));
  tilingData_.matmulTiling.usedCoreNum = static_cast<int32_t>(mGrid * nGrid);
  DumpTilingDebug(tilingData_, singleM_, singleN_);
  return CheckCoreGrid();
}

// Verifies that the tiler returned the tile it was asked for, and that the tiling splits only
// what the kernel can place: one axis across cores, K not at all. The kernel streams the whole K
// inside the API, so a singleCoreK below K would silently compute a partial GEMM instead of
// failing; likewise, a tiler that shrank a tile (to make it fit L1, say) would turn the grid the
// kernel derives into one that no longer covers the output.
ge::graphStatus InnerMatmulV3Tiling::CheckCoreGrid() {
  const auto &tiling = tilingData_.matmulTiling;
  if (tiling.singleCoreM != singleM_ || tiling.singleCoreN != singleN_) {
    return ge::GRAPH_FAILED;
  }
  if (tiling.singleCoreK != static_cast<int32_t>(tilingData_.k)) {
    return ge::GRAPH_FAILED;
  }
  const int64_t mGrid = CeilDiv(static_cast<int64_t>(tilingData_.m), tiling.singleCoreM);
  // Only one axis is ever cut, so the N grid is either the whole core count (N split) or one tile
  // (M split).
  const int64_t nGrid = (mGrid > 1) ? 1 : tiling.usedCoreNum;
  if (mGrid != 1 && nGrid != 1) {
    return ge::GRAPH_FAILED;
  }
  if (mGrid * nGrid != tiling.usedCoreNum) {
    return ge::GRAPH_FAILED;
  }
  // The two tile sizes have to add up to N exactly: an overlap would make two cores write the same
  // output columns and a gap would leave columns unwritten, and neither shows up as an error until
  // someone reads the logits.
  const int64_t bigCores = static_cast<int64_t>(tilingData_.nBigCores);
  const int64_t smallN = static_cast<int64_t>(tilingData_.nSmallN);
  if (bigCores < 1 || bigCores > nGrid || smallN < 1 || smallN > tiling.singleCoreN) {
    return ge::GRAPH_FAILED;
  }
  const int64_t nCovered = bigCores * tiling.singleCoreN + (nGrid - bigCores) * smallN;
  if (nCovered != static_cast<int64_t>(tilingData_.n)) {
    return ge::GRAPH_FAILED;
  }
  // An NZ weight is addressed in whole fractals, so a core's column slice has to be one too.
  if (tilingData_.weightNz != 0U &&
      (tiling.singleCoreN % static_cast<int32_t>(FRACTAL) != 0 || smallN % static_cast<int64_t>(FRACTAL) != 0)) {
    return ge::GRAPH_FAILED;
  }
  blockDim_ = static_cast<uint32_t>(tiling.usedCoreNum);
  if (blockDim_ < 1U) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InnerMatmulV3Tiling::PostTiling() {
  context_->SetBlockDim(blockDim_);
  auto td = context_->GetTilingData<InnerMatmulV3::InnerMatmulV3TilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }
  *td = tilingData_;
  size_t *workspaces = context_->GetWorkspaceSizes(1);
  if (workspaces == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspaces[0] = workspaceSize_;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InnerMatmulV3Tiling::DoTiling() {
  if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  if (CheckContext() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  if (AnalyzeShapes() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  if (AnalyzeDtype() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  // After AnalyzeShapes: it validates the layout against the resolved N and K.
  if (ResolveWeightNz() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  if (PickTiling() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  // The Matmul API allocates no user workspace of its own; the system workspace is reserved
  // because that is what the sibling ops ship and what the Cube pipeline expects to exist.
  workspaceSize_ = static_cast<uint64_t>(SYS_WORKSPACE_SIZE);
  return PostTiling();
}

// Tiling dispatch entry: construct a standalone tiling object and run the steps in order.
static ge::graphStatus InnerMatmulV3TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  InnerMatmulV3Tiling tiling(context);
  return tiling.DoTiling();
}

// Registration: standalone IMPL_OP_OPTILING. The second parameter is the tiling-data size, by
// which the framework reserves the buffer behind GetTilingData<>.
//
// Deliberately no TilingParse<CompileInfo> here, matching the sibling XliteMatmul and
// ChunkGatedDeltaRule registrations. Registering a tiling-parse func next to the tiling func
// makes GE treat the op as compile-time tiled and silently skip this function at model build:
// the kernel is then launched with the default block dim and never-reinitialised tiling
// buffer, which reads as a partially written output rather than as an error.
IMPL_OP_OPTILING(InnerMatmulV3).Tiling(InnerMatmulV3TilingFunc, sizeof(InnerMatmulV3::InnerMatmulV3TilingData));

}  // namespace optiling
