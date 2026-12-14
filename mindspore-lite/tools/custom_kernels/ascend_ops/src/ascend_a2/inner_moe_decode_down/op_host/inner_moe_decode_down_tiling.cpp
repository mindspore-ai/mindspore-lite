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

/* inner_moe_decode_down_tiling.cpp Host tiling implementation for InnerMoeDecodeDown.
 *
 * The H output rows are cut into blocks of `rowsPerBlock` rows and the blocks
 * are handed out contiguously, so every core writes one contiguous,
 * 32B-aligned output span.  All blocks of a core are reduced by whole-vector
 * repeats of 64 fp32 lanes, one row per repeat.  The routed weights are staged
 * once per core; only their scalar values are consumed.  The block height is
 * chosen here: the tallest candidate whose UB footprint fits, because a taller
 * block pays the per-block fold/reduce/copy fixed cost on fewer blocks. */

#include "inner_moe_decode_down_tiling.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
constexpr int64_t INTER_DIM_NUM = 2;
constexpr int64_t W_DIM_NUM = 3;
constexpr int64_t MAX_ROWS = inner_moe_decode_down_tiling_detail::INNER_MOE_DECODE_DOWN_MAX_ROWS_PER_BLOCK;
constexpr int64_t MIN_ROWS = inner_moe_decode_down_tiling_detail::INNER_MOE_DECODE_DOWN_MIN_ROWS_PER_BLOCK;
constexpr int64_t RED_LANES = inner_moe_decode_down_tiling_detail::INNER_MOE_DECODE_DOWN_RED_LANES;
constexpr int64_t ALIGN_BYTES = 32;
constexpr int64_t BYTES_BF16 = 2;   // bytes per bf16 element
constexpr int64_t BYTES_F32 = 4;    // bytes per fp32 element
constexpr int64_t QUEUE_DEPTH = 2;  // depth of the weight-row / output-row / inter-row queues
constexpr int64_t W_I_DIM = 2;      // index of the I axis in w [E, H, I]
constexpr int64_t MAX_H = 8192;     // acc / prefetch footprint bound; H must also be MIN_ROWS-aligned
constexpr int64_t MAX_I = 1024;     // I/8 block strides stay within uint8
constexpr int64_t MAX_TOPK = 256;

int64_t AlignUp(int64_t bytes) { return (bytes + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES; }

// bf16 elements covered by the 32B-aligned routed-weight staging.
int64_t TopkStageElems(int64_t topk) { return AlignUp(topk * BYTES_BF16) / BYTES_BF16; }

// AIV UB footprint of one core, mirroring InitScratch in the kernel.
int64_t MoeDownUbBytes(int64_t I, int64_t rows, int64_t maxRows, int64_t topkStage) {
  int64_t o = 0;
  const auto take = [&o](int64_t elems, int64_t bytes) { o = AlignUp(o + elems * bytes); };
  take(I, BYTES_F32);                        // xRep
  take(rows * I, BYTES_F32);                 // tileF
  take(rows * RED_LANES, BYTES_F32);         // fold
  take(rows, BYTES_F32);                     // rowDot
  take(rows, BYTES_BF16);                    // rowB
  take(rows, BYTES_F32);                     // rowF
  take(topkStage, BYTES_BF16);               // topkB
  take(topkStage, BYTES_F32);                // topkF
  take(maxRows, BYTES_F32);                  // acc
  take(QUEUE_DEPTH * rows * I, BYTES_BF16);  // two-deep [rows, I] weight-row queue
  take(QUEUE_DEPTH * rows, BYTES_BF16);      // two-deep output-row queue
  take(QUEUE_DEPTH * I, BYTES_BF16);         // two-deep [I] inter-row prefetch queue
  return o;
}

struct MoeDownShape {
  int64_t i{0};
  int64_t h{0};
  int64_t e{0};
  int64_t topk{0};
};

bool GetShapes(const gert::TilingContext &context, MoeDownShape &s) {
  auto interShape = context.GetInputShape(0);
  auto wShape = context.GetInputShape(1);
  auto idxShape = context.GetInputShape(2);
  auto topkWShape = context.GetInputShape(3);
  if (interShape == nullptr || wShape == nullptr || idxShape == nullptr || topkWShape == nullptr) {
    return false;
  }
  const auto &inter = interShape->GetOriginShape();
  const auto &w = wShape->GetOriginShape();
  if (inter.GetDimNum() != INTER_DIM_NUM || w.GetDimNum() != W_DIM_NUM) {
    return false;
  }
  s.e = w.GetDim(0);
  s.h = w.GetDim(1);
  s.i = w.GetDim(W_I_DIM);
  s.topk = idxShape->GetOriginShape().GetShapeSize();
  // idx and topk_w are flat vectors; inter is [TOPK, I].
  return inter.GetDim(0) == s.topk && inter.GetDim(1) == s.i && topkWShape->GetOriginShape().GetShapeSize() == s.topk;
}

bool CheckShape(const MoeDownShape &s) {
  // Every block height is a multiple of MIN_ROWS, so H must be too; checking it
  // here reports the real constraint instead of failing later in PickRows.
  if (s.h <= 0 || s.h > MAX_H || s.h % MIN_ROWS != 0) {
    return false;
  }
  if (s.i < RED_LANES || s.i > MAX_I || s.i % RED_LANES != 0) {
    return false;
  }
  return s.e >= 1 && s.topk >= 1 && s.topk <= MAX_TOPK;
}

/* The tallest block height that tiles H and whose per-core UB footprint fits,
 * with the resulting core count and padded row count; 0 when none fits. */
int64_t PickRows(const MoeDownShape &s, int64_t ubBytes, int64_t aivNum, int64_t *usedCoreNum, int64_t *maxRows) {
  for (int64_t rows = MAX_ROWS; rows >= MIN_ROWS; rows -= MIN_ROWS) {
    if (s.h % rows != 0) {
      continue;
    }
    const int64_t nBlocks = s.h / rows;
    const int64_t used = nBlocks < aivNum ? nBlocks : aivNum;
    const int64_t padded = (nBlocks + used - 1) / used * rows;
    if (MoeDownUbBytes(s.i, rows, padded, TopkStageElems(s.topk)) <= ubBytes) {
      *usedCoreNum = used;
      *maxRows = padded;
      return rows;
    }
  }
  return 0;
}

bool CheckDtypes(const gert::TilingContext &context) {
  auto interDesc = context.GetInputDesc(0);
  auto wDesc = context.GetInputDesc(1);
  auto idxDesc = context.GetInputDesc(2);
  auto topkWDesc = context.GetInputDesc(3);
  if (interDesc == nullptr || wDesc == nullptr || idxDesc == nullptr || topkWDesc == nullptr) {
    return false;
  }
  return interDesc->GetDataType() == ge::DT_BF16 && wDesc->GetDataType() == ge::DT_BF16 &&
         idxDesc->GetDataType() == ge::DT_INT32 && topkWDesc->GetDataType() == ge::DT_BF16;
}

ge::graphStatus FillTiling(gert::TilingContext *context, const MoeDownShape &s, int64_t rows, int64_t usedCoreNum,
                           int64_t maxRows) {
  auto td = context->GetTilingData<inner_moe_decode_down_tiling_detail::InnerMoeDecodeDownTilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }
  td->I = s.i;
  td->H = s.h;
  td->E = s.e;
  td->TOPK = s.topk;
  td->usedCoreNum = usedCoreNum;
  td->rowsPerBlock = rows;
  td->rowBlocksPerCoreMax = maxRows / rows;

  context->SetTilingKey(0);
  context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
  size_t *workspaces = context->GetWorkspaceSizes(1);
  if (workspaces == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspaces[0] = 0;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  auto platformInfoPtr = context->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  const int64_t aivNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
  uint64_t ubBytes = 0;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
  MoeDownShape s;
  if (aivNum == 0 || !GetShapes(*context, s)) {
    return ge::GRAPH_FAILED;
  }
  if (!CheckShape(s) || !CheckDtypes(*context)) {
    return ge::GRAPH_FAILED;
  }
  int64_t usedCoreNum = 0;
  int64_t maxRows = 0;
  const int64_t rows = PickRows(s, static_cast<int64_t>(ubBytes), aivNum, &usedCoreNum, &maxRows);
  if (rows == 0) {
    return ge::GRAPH_FAILED;
  }
  return FillTiling(context, s, rows, usedCoreNum, maxRows);
}
}  // namespace

ge::graphStatus InnerMoeDecodeDownTilingFunc(gert::TilingContext *context) { return TilingFunc(context); }

IMPL_OP_OPTILING(InnerMoeDecodeDown)
  .Tiling(InnerMoeDecodeDownTilingFunc, sizeof(inner_moe_decode_down_tiling_detail::InnerMoeDecodeDownTilingData));

}  // namespace optiling
