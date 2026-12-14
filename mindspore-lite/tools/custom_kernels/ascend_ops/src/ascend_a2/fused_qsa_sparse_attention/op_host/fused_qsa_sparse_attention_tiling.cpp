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

/**
 * @file fused_qsa_sparse_attention_tiling.cpp
 * @brief Host tiling for FusedQsaSparseAttention (ascend910b, MIX_AIC_1_2).
 *
 * Tiling derives from tensor shapes only (never values) so the op stays
 * ACL-graph-capture safe.
 *
 * Work splits into B * ceil(Tq/64) 64-row tasks, executed grid-stride over the
 * 2*usedCoreNum AIVs of usedCoreNum MIX_AIC_1_2 core groups.  A task serves all
 * Hq heads of its 64 query rows: the per-row selection mask is head-shared and
 * the whole KV prefix [0, 64*tileCount) of the task is processed densely by the
 * Cube (measured union overhead +48.7%, far cheaper than sparse gather).
 *
 * The Cube jobs are whole-job shapes (no per-tile matmul): for each KV head,
 * bmm1 S[ng*64, kv] = qG[ng*64, 256] x k[kv, 256]^T and
 * bmm2 O[ng*64, 256] = P[ng*64, kv] x v[kv, 256].
 * To bound the workspace, at most HEAD_CAP heads are processed per Cube call;
 * ng <= MAX_GROUPS and ng > HEAD_CAP is a multiple of HEAD_CAP, so every call
 * has exactly the tiling shape.
 *
 * Workspace layout per AIV slot (identical formula in the kernel):
 *   qG  bf16 [hq*64, 256]     (gathered q rows, padded to 64 rows)
 *   S   fp32 [cap*64, kv]     (scaled+masked q.k^T; row pitch is exactly kv
 *                              because the Cube writes C with N = kv)
 *   P   bf16 [cap*64, kv]     (softmax probabilities, same pitch)
 *   O   fp32 [hq*64, 256]     (attention output accumulator)
 *   lane fp32 [maxLanes*64]   (per-row 16-group presence lanes)
 * each 512B-aligned.
 */

#include <tiling/tiling_api.h>  // matmul_tiling::MultiCoreMatmulTiling

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/fused_qsa_sparse_attention_tiling_data.h"

namespace optiling {

namespace {
using qsa_sparse_attention::HEAD_DIM;
using qsa_sparse_attention::MAX_GROUPS;
using qsa_sparse_attention::MAX_HKV;
using qsa_sparse_attention::MAX_KV;
using qsa_sparse_attention::ROWS;
using qsa_sparse_attention::SYS_WORKSPACE_SIZE;
using qsa_sparse_attention::TOPK;

constexpr int64_t Q_DIM_NUM = 4;    // q      [B, Tq, Hq_local, 256]
constexpr int64_t KV_DIM_NUM = 4;   // k/v    [B, Hkv_local, kv, 256]
constexpr int64_t IDX_DIM_NUM = 3;  // idx    [B, Tq, 512]
constexpr int64_t HEAD_CAP = 4;     // heads per Cube job (must match the kernel)

// Tensor axis indices (q: [B, Tq, Hq, D], k/v: [B, Hkv, kv, D], idx: [B, Tq, TOPK]).
constexpr size_t kAxisBatch = 0;
constexpr size_t kAxisSeq = 1;
constexpr size_t kAxisKvHead = 1;
constexpr size_t kAxisHead = 2;
constexpr size_t kAxisKvLen = 2;
constexpr size_t kAxisDim = 3;

// Input indices of the op prototype.
constexpr uint32_t kQueryIdx = 0;
constexpr uint32_t kKeyIdx = 1;
constexpr uint32_t kValueIdx = 2;
constexpr uint32_t kTopkIdx = 3;

constexpr int64_t kAlignBytes = 512;     // workspace slot alignment
constexpr int64_t kBytesBf16 = 2;        // sizeof bfloat16_t
constexpr int64_t kBytesFp32 = 4;        // sizeof float / int32_t
constexpr int64_t kAivPerCoreGroup = 2;  // MIX_AIC_1_2: two AIVs per AIC
// qG plane holds b*hq*ROWS*HEAD_DIM bf16 elements in one 64-row task; the
// kernel indexes it with a 32-bit offset, so keep it below 2 GiB.
constexpr int64_t kMaxQGPlaneBytes = static_cast<int64_t>(1) << 31;

constexpr inline int64_t QsaAlign512(int64_t x) { return (x + kAlignBytes - 1) / kAlignBytes * kAlignBytes; }

// Per-AIV-slot workspace bytes.  Must stay in sync with the kernel layout.
inline int64_t QsaPerSlotBytes(int64_t hq, int64_t ng, int64_t tq, int64_t kv) {
  const int64_t mmRows = ng < HEAD_CAP ? ng : HEAD_CAP;
  const int64_t maxLanes = (tq + ROWS - 1) / ROWS;
  return QsaAlign512(hq * ROWS * HEAD_DIM * kBytesBf16)    // qG   bf16
         + QsaAlign512(mmRows * ROWS * kv * kBytesFp32)    // S    fp32
         + QsaAlign512(mmRows * ROWS * kv * kBytesBf16)    // P    bf16
         + QsaAlign512(hq * ROWS * HEAD_DIM * kBytesFp32)  // O    fp32
         + QsaAlign512(maxLanes * ROWS * kBytesFp32);      // lane fp32
}

ge::graphStatus CheckDims(const gert::Shape *s, int64_t dimNum) {
  if (s == nullptr || s->GetDimNum() != static_cast<uint64_t>(dimNum)) {
    return ge::GRAPH_FAILED;
  }
  for (uint64_t i = 0; i < s->GetDimNum(); i++) {
    if (s->GetDim(i) < 1) {
      return ge::GRAPH_FAILED;
    }
  }
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckDtype(const gert::TilingContext *context, uint32_t idx, ge::DataType want) {
  auto desc = context->GetInputDesc(idx);
  if (desc == nullptr || desc->GetDataType() != want) {
    return ge::GRAPH_FAILED;
  }
  return ge::GRAPH_SUCCESS;
}
}  // namespace

ge::graphStatus FusedQsaSparseAttentionTilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto shapeQ = context->GetInputShape(0);
  auto shapeK = context->GetInputShape(1);
  auto shapeV = context->GetInputShape(2);
  auto shapeIdx = context->GetInputShape(3);
  if (shapeQ == nullptr || shapeK == nullptr || shapeV == nullptr || shapeIdx == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &qO = shapeQ->GetOriginShape();
  const auto &kO = shapeK->GetOriginShape();
  const auto &vO = shapeV->GetOriginShape();
  const auto &idxO = shapeIdx->GetOriginShape();
  if (CheckDims(&qO, Q_DIM_NUM) != ge::GRAPH_SUCCESS || CheckDims(&kO, KV_DIM_NUM) != ge::GRAPH_SUCCESS ||
      CheckDims(&vO, KV_DIM_NUM) != ge::GRAPH_SUCCESS || CheckDims(&idxO, IDX_DIM_NUM) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  if (kO.GetDim(kAxisBatch) != qO.GetDim(kAxisBatch) || vO.GetDim(kAxisBatch) != qO.GetDim(kAxisBatch) ||
      kO.GetDim(kAxisKvHead) != vO.GetDim(kAxisKvHead) || kO.GetDim(kAxisKvLen) != vO.GetDim(kAxisKvLen) ||
      kO.GetDim(kAxisDim) != qO.GetDim(kAxisDim) || vO.GetDim(kAxisDim) != qO.GetDim(kAxisDim) ||
      idxO.GetDim(kAxisBatch) != qO.GetDim(kAxisBatch) || idxO.GetDim(kAxisSeq) != qO.GetDim(kAxisSeq)) {
    return ge::GRAPH_FAILED;
  }
  if (CheckDtype(context, kQueryIdx, ge::DT_BF16) != ge::GRAPH_SUCCESS ||
      CheckDtype(context, kKeyIdx, ge::DT_BF16) != ge::GRAPH_SUCCESS ||
      CheckDtype(context, kValueIdx, ge::DT_BF16) != ge::GRAPH_SUCCESS ||
      CheckDtype(context, kTopkIdx, ge::DT_INT32) != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }
  auto outDesc = context->GetOutputDesc(0);
  if (outDesc == nullptr || outDesc->GetDataType() != ge::DT_BF16) {
    return ge::GRAPH_FAILED;
  }

  const int64_t b = qO.GetDim(kAxisBatch);
  const int64_t tq = qO.GetDim(kAxisSeq);
  const int64_t hq = qO.GetDim(kAxisHead);
  const int64_t d = qO.GetDim(kAxisDim);
  const int64_t hkv = kO.GetDim(kAxisKvHead);
  const int64_t kv = kO.GetDim(kAxisKvLen);
  const int64_t nidx = idxO.GetDim(kAxisHead);
  if (d != HEAD_DIM || nidx != TOPK || kv > MAX_KV) {
    return ge::GRAPH_FAILED;
  }
  if (hq % hkv != 0 || hq / hkv > MAX_GROUPS || hkv > MAX_HKV) {
    return ge::GRAPH_FAILED;
  }
  // Each Cube job handles HEAD_CAP heads; the last job is still sized for a
  // full group (the matmul tiling's M is fixed), so it writes HEAD_CAP*ROWS
  // rows of O.  ng > HEAD_CAP must therefore be a multiple of HEAD_CAP, or the
  // last job would write past the O plane.  ng <= HEAD_CAP runs a single job
  // of exactly ng heads.
  const int64_t ngHeads = hq / hkv;
  if (ngHeads > HEAD_CAP && ngHeads % HEAD_CAP != 0) {
    return ge::GRAPH_FAILED;
  }
  // Contract (single-pass prefill):
  //   * tq == the number of real KV tokens (queries start at position 0, so
  //     the causal term is the tile-local c <= r).
  //   * kv == Align64(tq): the caller pads k/v with (kv - tq) < 64 zero rows
  //     so that every 64-column tile is full.  The padded tokens are masked
  //     by the diagonal tile's causal term; their softmax weight is exactly 0,
  //     so a zero-filled pad keeps the result unchanged.  Padding is required
  //     because the Cube writes S with row pitch N = kv and the vector stage
  //     indexes 32B-aligned columns.
  // A KV range shorter than Tq would read past the tail of k/v; a longer one
  // without 64 alignment would need a sub-tile tail load.
  const int64_t kvPadded = (tq + ROWS - 1) / ROWS * ROWS;
  if (tq > kv || kv != kvPadded) {
    return ge::GRAPH_FAILED;
  }
  if (tq <= 0) {
    return ge::GRAPH_FAILED;
  }
  if (b * hq * ROWS * HEAD_DIM * kBytesBf16 > kMaxQGPlaneBytes) {
    return ge::GRAPH_FAILED;
  }

  auto platformInfoPtr = context->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  uint64_t aicNum = ascendcPlatform.GetCoreNumAic();
  uint64_t aivNum = ascendcPlatform.GetCoreNumAiv();
  if (aicNum == 0 || aivNum == 0) {
    return ge::GRAPH_FAILED;
  }

  const int64_t ng = hq / hkv;
  const int64_t mmRows = (ng < HEAD_CAP ? ng : HEAD_CAP) * ROWS;
  const int64_t totalTasks = b * ((tq + ROWS - 1) / ROWS);
  int64_t usedCoreNum = static_cast<int64_t>(aicNum);
  if (usedCoreNum > totalTasks) {
    usedCoreNum = totalTasks;  // every launched core group must enter the KFC loop
  }

  auto td = context->GetTilingData<fused_qsa_sparse_attention_tiling_detail::FusedQsaSparseAttentionTilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }
  uint64_t l1Size = 0;
  uint64_t l0CSize = 0;
  uint64_t ubSize = 0;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0CSize);
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

  // bmm1: S[mmRows, kv] = qG[mmRows, 256] x k[kv, 256]^T   (transB, whole job)
  {
    matmul_tiling::MultiCoreMatmulTiling mm;
    mm.SetBufferSpace(l1Size, l0CSize, ubSize);
    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                false);
    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                true);
    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    mm.SetBias(false);
    mm.SetDim(1);
    mm.SetShape(mmRows, kv, HEAD_DIM);
    mm.SetOrgShape(mmRows, kv, HEAD_DIM, HEAD_DIM);
    if (mm.GetTiling(td->bmm1Tiling) == -1) {
      return ge::GRAPH_FAILED;
    }
  }
  // bmm2: O[mmRows, 256] = P[mmRows, kv] x v[kv, 256]   (whole job; the P
  // plane is exactly kv wide, so both K extents are kv)
  {
    matmul_tiling::MultiCoreMatmulTiling mm;
    mm.SetBufferSpace(l1Size, l0CSize, ubSize);
    mm.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                false);
    mm.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_BFLOAT16,
                false);
    mm.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    mm.SetBias(false);
    mm.SetDim(1);
    mm.SetShape(mmRows, HEAD_DIM, kv);
    mm.SetOrgShape(mmRows, HEAD_DIM, kv, kv);
    if (mm.GetTiling(td->bmm2Tiling) == -1) {
      return ge::GRAPH_FAILED;
    }
  }

  td->bSize = b;
  td->tqSize = tq;
  td->kvSize = kv;
  td->hqSize = hq;
  td->hkvSize = hkv;
  td->numGroups = ng;
  td->totalTasks = totalTasks;

  context->SetTilingKey(0);
  context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
  size_t *workspaces = context->GetWorkspaceSizes(1);
  if (workspaces == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspaces[0] = static_cast<size_t>(SYS_WORKSPACE_SIZE) + static_cast<size_t>(QsaPerSlotBytes(hq, ng, tq, kv)) *
                                                              static_cast<size_t>(usedCoreNum * kAivPerCoreGroup);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedQsaSparseAttention)
  .Tiling(FusedQsaSparseAttentionTilingFunc,
          sizeof(fused_qsa_sparse_attention_tiling_detail::FusedQsaSparseAttentionTilingData));

}  // namespace optiling
