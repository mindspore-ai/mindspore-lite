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

/* fused_kv_row_write_tiling.cpp Host tiling implementation for
 * FusedKvRowWrite. */

#include <cstdint>

#include "fused_kv_row_write_tiling.h"

#include "exe_graph/runtime/storage_shape.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
constexpr int64_t KV_DIM_NUM = 4;         // store / row: [B, H, L, W] / [B, H, 1, W]
constexpr int64_t POS_DIM_NUM = 2;        // positions: [B, 1]
constexpr int64_t ROW_LENGTH = 1;         // k_row / v_row carry exactly one row
constexpr int64_t ALIGN_ELEMS_BF16 = 16;  // one bf16 row must be a 32B multiple
constexpr int64_t BYTES_BF16 = 2;
constexpr int64_t BYTE_ALIGN = 32;           // DataCopy moves whole 32B blocks
constexpr int64_t UB_FIXED_OVERHEAD = 1024;  // pipe/tbuf bookkeeping and safety margin
constexpr size_t INPUT_DESC_NUM = 5;         // k_store, v_store, k_row, v_row, positions
constexpr size_t DIM_BATCH = 0;
constexpr size_t DIM_HEAD = 1;
constexpr size_t DIM_LENGTH = 2;
constexpr size_t DIM_WIDTH = 3;
constexpr size_t POS_DIM_BATCH = 0;
constexpr size_t POS_DIM_WIDTH = 1;

struct KvShape {
  int64_t batch{0};
  int64_t heads{0};
  int64_t length{0};
  int64_t width{0};
};

// Compare a 4-D tensor against the reference pool shape along all four axes,
// with an explicit expected length (the stores use L, the rows use 1).
bool SameKvShape(const gert::Shape &shape, const KvShape &kv, int64_t length) {
  return shape.GetDim(DIM_BATCH) == kv.batch && shape.GetDim(DIM_HEAD) == kv.heads &&
         shape.GetDim(DIM_LENGTH) == length && shape.GetDim(DIM_WIDTH) == kv.width;
}

bool GetKvShapes(const gert::TilingContext &context, KvShape &kv) {
  const gert::StorageShape *shapes[INPUT_DESC_NUM];
  for (size_t i = 0; i < INPUT_DESC_NUM; i++) {
    auto s = context.GetInputShape(i);
    if (s == nullptr) {
      return false;
    }
    shapes[i] = s;
  }
  const auto &kStore = shapes[0]->GetOriginShape();
  const auto &vStore = shapes[1]->GetOriginShape();
  const auto &kRow = shapes[2]->GetOriginShape();
  const auto &vRow = shapes[3]->GetOriginShape();
  const auto &pos = shapes[4]->GetOriginShape();
  if (kStore.GetDimNum() != KV_DIM_NUM || vStore.GetDimNum() != KV_DIM_NUM || kRow.GetDimNum() != KV_DIM_NUM ||
      vRow.GetDimNum() != KV_DIM_NUM || pos.GetDimNum() != POS_DIM_NUM) {
    return false;
  }
  kv.batch = kStore.GetDim(DIM_BATCH);
  kv.heads = kStore.GetDim(DIM_HEAD);
  kv.length = kStore.GetDim(DIM_LENGTH);
  kv.width = kStore.GetDim(DIM_WIDTH);
  if (!SameKvShape(vStore, kv, kv.length) || !SameKvShape(kRow, kv, ROW_LENGTH) || !SameKvShape(vRow, kv, ROW_LENGTH)) {
    return false;
  }
  return pos.GetDim(POS_DIM_BATCH) == kv.batch && pos.GetDim(POS_DIM_WIDTH) == ROW_LENGTH;
}

bool CheckKvShape(const KvShape &kv) {
  if (kv.batch < 1 || kv.heads < 1 || kv.length < 1) {
    return false;
  }
  if (kv.width < ALIGN_ELEMS_BF16 || kv.width % ALIGN_ELEMS_BF16 != 0) {
    return false;
  }
  // The kernel stages one row in an int32-sized UB buffer.  Reject widths
  // whose byte count would overflow that narrowing before any UB check.
  return kv.width <= INT32_MAX / BYTES_BF16;
}

int64_t AlignUp(int64_t bytes) { return (bytes + BYTE_ALIGN - 1) / BYTE_ALIGN * BYTE_ALIGN; }

// The kernel stages each row in a single UB buffer; reject shapes whose row
// cannot fit together with the fixed per-core overhead.
bool FitsUb(const gert::TilingContext *context, const KvShape &kv) {
  auto platformInfoPtr = context->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return false;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  uint64_t ubSize = 0;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
  if (ubSize == 0) {
    return false;
  }
  const int64_t rowBytes = AlignUp(kv.width * BYTES_BF16);
  return rowBytes + UB_FIXED_OVERHEAD <= static_cast<int64_t>(ubSize);
}

bool CheckKvDtypes(const gert::TilingContext &context) {
  for (size_t i = 0; i < INPUT_DESC_NUM; i++) {
    auto desc = context.GetInputDesc(i);
    if (desc == nullptr) {
      return false;
    }
    const auto want = (i == INPUT_DESC_NUM - 1) ? ge::DT_INT64 : ge::DT_BF16;
    if (desc->GetDataType() != want) {
      return false;
    }
  }
  return true;
}

ge::graphStatus FillTiling(gert::TilingContext *context, const KvShape &kv) {
  auto td = context->GetTilingData<fused_kv_row_write_tiling_detail::FusedKvRowWriteTilingData>();
  auto platformInfoPtr = context->GetPlatformInfo();
  if (td == nullptr || platformInfoPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  const int64_t aivNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
  if (aivNum == 0) {
    return ge::GRAPH_FAILED;
  }
  const int64_t tiles = kv.batch * kv.heads;
  const int64_t usedCoreNum = tiles < aivNum ? tiles : aivNum;

  td->B = kv.batch;
  td->H = kv.heads;
  td->L = kv.length;
  td->W = kv.width;
  td->usedCoreNum = usedCoreNum;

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
  KvShape kv;
  if (!GetKvShapes(*context, kv) || !CheckKvShape(kv) || !CheckKvDtypes(*context) || !FitsUb(context, kv)) {
    return ge::GRAPH_FAILED;
  }
  return FillTiling(context, kv);
}
}  // namespace

ge::graphStatus FusedKvRowWriteTilingFunc(gert::TilingContext *context) { return TilingFunc(context); }

IMPL_OP_OPTILING(FusedKvRowWrite)
  .Tiling(FusedKvRowWriteTilingFunc, sizeof(fused_kv_row_write_tiling_detail::FusedKvRowWriteTilingData));

}  // namespace optiling
