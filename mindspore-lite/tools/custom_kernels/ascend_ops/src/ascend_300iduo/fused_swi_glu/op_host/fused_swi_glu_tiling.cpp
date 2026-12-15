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

#include <cstdio>
#include <limits>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "fused_swi_glu_tiling.h"  // NOLINT(build/include_subdir)

// Host-side logging stub: CANN's op_common/log/log.h is not part of this
// project's opbuild include closure (opbuild passes only ${CANN}/include), so
// mirror the sibling custom-op stubs and print to stderr. opName is discarded;
// only the level tag and the caller's format string are emitted.
#define OP_LOGE(opName, ...)                              \
  do {                                                    \
    (void)(opName);                                       \
    fprintf(stderr, "[FusedSwiGlu][ERROR] " __VA_ARGS__); \
    fprintf(stderr, "\n");                                \
  } while (0)

using namespace ge;    // NOLINT(build/namespaces)
using namespace gert;  // NOLINT(build/namespaces)

namespace {
// Input indices of the FusedSwiGlu operator.
constexpr uint32_t kGateInput = 0;
constexpr uint32_t kUpInput = 1;
constexpr const char *kOpName = "FusedSwiGlu";

// The kernel is a flat elementwise walk (silu(gate)*up is a pure element-wise
// map), so gate/up/y are dense [totalElems] buffers under ND storage and the
// flat positions correspond one-to-one. Nothing in the kernel depends on the
// row structure; m/n are kept in the tiling for diagnostics and for the
// documented N contract.
//
// 16 elements = 32 B: the dav_m200 DMA granularity. The kernel has no
// DataCopyPad, so every DataCopy length and every chunk base offset must stay
// 32 B aligned -- i.e. whole multiples of 16 fp16 elements. (16, not 256: the
// op's documented contract is only N % 16 == 0, and a 256-element chunk
// granularity would reject legal shapes such as N=6192 with an odd M.)
constexpr uint32_t kChunkAlignElems = 16;
// N contract: the last dim must be 16-element (32 B) aligned so that every
// whole-row flat offset stays 32 B aligned for any leading-dim layout.
constexpr uint32_t kColAlign = 16;
constexpr uint32_t kMinCols = 16;
// Per-element UB footprint of the kernel (see fused_swi_glu.h):
//   gate/up/y ping-pong tiles  3 * 2 * 2 B = 12 B
//   f32 scratch A/B (g32/sig32, e32/d32/u32 reused)  2 * 4 B = 8 B
//                                                      total 20 B/elem
// 8192 elements -> 160 KB, under the 192 KB dav_m200 UB budget (the tiling
// re-checks the footprint against the UB size the runtime platform reports).
constexpr uint32_t kMaxChunkElems = 8192;
constexpr uint32_t kChunkBytesPerElem = 20;
constexpr uint32_t kUbBudgetBytes = 192 * 1024;
constexpr uint32_t kMinBlockDim = 1;
static_assert(kMaxChunkElems * kChunkBytesPerElem <= kUbBudgetBytes,
              "per-chunk UB footprint must fit the 192KB platform budget");
static_assert(kMaxChunkElems % kChunkAlignElems == 0, "chunk cap must be a whole number of 32 B-aligned chunks");

uint64_t CeilDiv(uint64_t val, uint64_t d) { return (val + d - 1) / d; }

bool GetPlatformInfo(const TilingContext *context, uint32_t &aivNum, uint64_t &ubBytes) {
  auto platformInfo = context->GetPlatformInfo();
  if (platformInfo == nullptr) {
    OP_LOGE(kOpName, "platform info is nullptr");
    return false;
  }
  platform_ascendc::PlatformAscendC platform(platformInfo);
  aivNum = platform.GetCoreNumAiv();
  if (aivNum == 0) {
    aivNum = platform.GetCoreNum();
  }
  ubBytes = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
  if (aivNum == 0 || ubBytes == 0) {
    OP_LOGE(kOpName, "invalid platform resources: aivNum=%u ubBytes=%lu", aivNum, ubBytes);
    return false;
  }
  return true;
}

// Product of every storage dim, rejecting non-positive dims and overflow.
// Templated on the shape type so the file does not have to name the
// StorageShape flavour returned by the tiling context.
template <typename ShapeT>
bool StorageProduct(const ShapeT &shape, uint64_t &total) {
  const size_t dimNum = shape.GetDimNum();
  if (dimNum == 0) {
    OP_LOGE(kOpName, "storage shape has rank 0");
    return false;
  }
  total = 1;
  for (size_t d = 0; d < dimNum; ++d) {
    const int64_t dim = shape.GetDim(d);
    if (dim <= 0 || static_cast<uint64_t>(dim) > std::numeric_limits<uint64_t>::max() / total) {
      OP_LOGE(kOpName, "invalid storage dim[%zu]=%ld (running product=%lu)", d, dim, total);
      return false;
    }
    total *= static_cast<uint64_t>(dim);
  }
  return true;
}

// Flat element stream: the kernel walks the STORAGE buffers, so totalElems is
// the storage-dim product (ND: identical to the origin shape). The graph
// contract requires up to mirror gate (the kernel does not re-validate per
// element) and the count must keep every chunk copy and every chunk base
// offset 32 B aligned.
bool GetTotalElems(const TilingContext *context, uint64_t &total) {
  auto gateShape = context->GetInputShape(kGateInput);
  auto upShape = context->GetInputShape(kUpInput);
  if (gateShape == nullptr || upShape == nullptr) {
    OP_LOGE(kOpName, "gate or up input shape is nullptr");
    return false;
  }
  uint64_t upTotal = 0;
  if (!StorageProduct(gateShape->GetStorageShape(), total) || !StorageProduct(upShape->GetStorageShape(), upTotal)) {
    return false;
  }
  if (upTotal != total) {
    OP_LOGE(kOpName, "gate total=%lu != up total=%lu", total, upTotal);
    return false;
  }
  if (total % kChunkAlignElems != 0) {
    OP_LOGE(kOpName, "total=%lu is not 32B aligned (need total %% %u == 0)", total, kChunkAlignElems);
    return false;
  }
  return true;
}

// N contract: the last origin dim is the inter size. It must be 16-element
// (32 B) aligned; m is the product of the leading dims. total is known to be
// 32 B aligned by GetTotalElems, so the aligned n makes every whole-row offset
// aligned as well.
bool ResolveMN(const TilingContext *context, uint64_t total, uint32_t &m, uint32_t &n) {
  auto gateShape = context->GetInputShape(kGateInput);
  if (gateShape == nullptr) {
    OP_LOGE(kOpName, "gate input shape is nullptr");
    return false;
  }
  const auto &origin = gateShape->GetOriginShape();
  const size_t originDimNum = origin.GetDimNum();
  if (originDimNum == 0) {
    OP_LOGE(kOpName, "gate origin shape has rank 0");
    return false;
  }
  const int64_t nDim = origin.GetDim(originDimNum - 1);
  if (nDim < static_cast<int64_t>(kMinCols) || nDim > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) ||
      nDim % kColAlign != 0) {
    OP_LOGE(kOpName, "invalid last dim n=%ld (need n >= %u, n <= UINT32_MAX, n %% %u == 0)", nDim, kMinCols, kColAlign);
    return false;
  }
  n = static_cast<uint32_t>(nDim);
  if (n == 0 || total % n != 0 || total / n > std::numeric_limits<uint32_t>::max()) {
    OP_LOGE(kOpName, "invalid n=%u for total=%lu (need total %% n == 0 and m <= UINT32_MAX)", n, total);
    return false;
  }
  m = static_cast<uint32_t>(total / n);
  return true;
}

// Chunk sizing: clamp to the tensor so small shapes run as one chunk. The cap
// is a multiple of the alignment and totalElems is aligned, so the clamp (and
// the ragged tail chunk) preserve the alignment contract. The footprint is
// re-checked against the UB size derived above instead of trusting the
// compile-time budget.
bool ResolveChunkElems(uint64_t total, uint64_t ubBytes, uint32_t &chunkElems) {
  chunkElems = (total < kMaxChunkElems) ? static_cast<uint32_t>(total) : kMaxChunkElems;
  if (static_cast<uint64_t>(chunkElems) * kChunkBytesPerElem > ubBytes) {
    OP_LOGE(kOpName, "chunkElems=%u * %u B exceeds UB budget %lu", chunkElems, kChunkBytesPerElem, ubBytes);
    return false;
  }
  return true;
}

// Chunks are striped over cores; never launch more cores than there are chunks
// and never launch zero cores. The kernel derives its range as
// [blockIdx*totalChunks/coreNum, (blockIdx+1)*totalChunks/coreNum).
uint32_t ResolveBlockDim(uint64_t totalChunks, uint32_t aivNum) {
  const uint32_t blockDim = (totalChunks < aivNum) ? static_cast<uint32_t>(totalChunks) : aivNum;
  return (blockDim == 0) ? kMinBlockDim : blockDim;
}

uint32_t FusedSwiGluTilingFunc(TilingContext *context) {
  uint32_t aivNum = 0;
  uint64_t ubBytes = 0;
  if (!GetPlatformInfo(context, aivNum, ubBytes)) {
    return GRAPH_FAILED;
  }

  uint64_t total = 0;
  if (!GetTotalElems(context, total)) {
    return GRAPH_FAILED;
  }
  uint32_t m = 0;
  uint32_t n = 0;
  if (!ResolveMN(context, total, m, n)) {
    return GRAPH_FAILED;
  }
  uint32_t chunkElems = 0;
  if (!ResolveChunkElems(total, ubBytes, chunkElems)) {
    return GRAPH_FAILED;
  }
  const uint64_t totalChunks = CeilDiv(total, chunkElems);

  auto td = context->GetTilingData<fused_swi_glu_tiling::FusedSwiGluTilingData>();
  if (td == nullptr) {
    OP_LOGE(kOpName, "tiling data buffer is nullptr");
    return GRAPH_FAILED;
  }
  const uint32_t blockDim = ResolveBlockDim(totalChunks, aivNum);
  td->totalElems = total;
  td->coreNum = blockDim;
  td->chunkElems = chunkElems;
  td->m = m;
  td->n = n;
  td->reserved0 = 0;
  td->reserved1 = 0;

  context->SetBlockDim(blockDim);
  context->SetTilingKey(0);

  size_t *ws = context->GetWorkspaceSizes(1);
  if (ws == nullptr) {
    OP_LOGE(kOpName, "workspace size slot is nullptr");
    return GRAPH_FAILED;
  }
  // No device workspace: elements stream straight from gate/up to y.
  ws[0] = 0;
  return GRAPH_SUCCESS;
}
}  // namespace

static IMPL_OP_OPTILING(FusedSwiGlu).Tiling(FusedSwiGluTilingFunc, sizeof(fused_swi_glu_tiling::FusedSwiGluTilingData));
