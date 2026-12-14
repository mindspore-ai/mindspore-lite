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

/* inner_moe_decode_up_tiling.cpp Host tiling implementation for InnerMoeDecodeUp.
 *
 * One task is one output element (expert slot e, swiglu column j): the kernel
 * reads the gate row w[idx[e], j, :] and the up row w[idx[e], I+j, :] and dots
 * both against x. Tasks are round-robined over the AIV cores, so the work is
 * independent of which experts the router picked. */

#include "inner_moe_decode_up_tiling.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {

namespace {
constexpr int64_t X_DIM_NUM = 1;
constexpr int64_t W_DIM_NUM = 3;
// 64 fp32 lanes per reduce window (mirrors the kernel).
constexpr int64_t RED_LANES = inner_moe_decode_up_tiling_detail::INNER_MOE_DECODE_UP_RED_LANES;
constexpr int64_t ALIGN_BYTES = 32;
constexpr int64_t BYTES_F32 = 4;
constexpr int64_t BYTES_BF16 = 2;
constexpr int64_t SCAL_LANES = 8;               // one 32B block per scalar staging buffer (mirrors the kernel)
constexpr int64_t GROUP = 8;                    // tasks sharing one batched epilogue (mirrors the kernel)
constexpr int64_t GLANES = GROUP * SCAL_LANES;  // 64 lanes: one vector repeat
constexpr int64_t SCAL_VECS = 6;                // neg / exp / den / sig / silu / outv staging vectors
constexpr int64_t GATE_UP_FACTOR = 2;           // the 2*I weight rows split into gate and up
constexpr int64_t QUEUE_DEPTH = 2;              // TQue depth in the kernel (prefetch and output)
constexpr int64_t W_HIDDEN_DIM = 2;             // w is [E, 2*I, H]
constexpr int64_t MAX_H = 4096;                 // H/64 <= 64 so the partial fold is one WRS

int64_t AlignUp(int64_t bytes) { return (bytes + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES; }

bool IsPowerOfTwo(int64_t value) { return value > 0 && (value & (value - 1)) == 0; }

// AIV UB footprint of one core, mirroring InitScratch in the kernel.
int64_t MoeUpUbBytes(int64_t H, int64_t maxTasks) {
  const int64_t m = H / RED_LANES;
  const int64_t scal = GLANES;
  int64_t o = 0;
  const auto take = [&o](int64_t elems, int64_t bytes) { o = AlignUp(o + elems * bytes); };
  take(H, BYTES_BF16);                  // xB (bf16 x staging)
  take(GATE_UP_FACTOR * H, BYTES_F32);  // xRep2 (fp32 [x, x])
  take(GATE_UP_FACTOR * H, BYTES_F32);  // tileF (fp32 gate/up rows)
  take(m, BYTES_F32);                   // partG
  take(m, BYTES_F32);                   // partU
  take(scal, BYTES_F32);                // dotG
  take(scal, BYTES_F32);                // dotU
  take(scal, BYTES_BF16);               // dotGB
  take(scal, BYTES_BF16);               // dotUB
  take(scal, BYTES_F32);                // gateF
  take(scal, BYTES_F32);                // upF
  take(SCAL_VECS * scal, BYTES_F32);    // neg / exp / den / sig / silu / outv
  take(scal, BYTES_F32);                // ones
  take(scal, BYTES_BF16);               // outB
  take(maxTasks, BYTES_F32);            // outSpan (this core's fp32 output span)
  // TQue::InitBuffer pads each block length up to 32B and then allocates
  // QUEUE_DEPTH blocks, so the padding has to be counted per block, not once
  // over the whole queue.
  o = AlignUp(o + QUEUE_DEPTH * AlignUp(GATE_UP_FACTOR * H * BYTES_BF16));  // prefetch queue for [gate, up]
  o = AlignUp(o + QUEUE_DEPTH * AlignUp(maxTasks * BYTES_BF16));            // packed output queue
  return o;
}

struct MoeUpShape {
  int64_t h{0};
  int64_t i{0};
  int64_t e{0};
  int64_t topk{0};
};

bool GetShapes(const gert::TilingContext &context, MoeUpShape &s) {
  auto xShape = context.GetInputShape(0);
  auto wShape = context.GetInputShape(1);
  auto idxShape = context.GetInputShape(2);
  if (xShape == nullptr || wShape == nullptr || idxShape == nullptr) {
    return false;
  }
  const auto &x = xShape->GetOriginShape();
  const auto &w = wShape->GetOriginShape();
  const auto &idx = idxShape->GetOriginShape();
  if (x.GetDimNum() != X_DIM_NUM || w.GetDimNum() != W_DIM_NUM) {
    return false;
  }
  if (w.GetDim(0) < 1 || w.GetDim(1) < GATE_UP_FACTOR || w.GetDim(1) % GATE_UP_FACTOR != 0) {
    return false;
  }
  s.e = w.GetDim(0);
  s.i = w.GetDim(1) / GATE_UP_FACTOR;
  s.h = w.GetDim(W_HIDDEN_DIM);
  s.topk = idx.GetShapeSize();
  // x is the dot operand; the id vector is deliberately shape-agnostic
  // ([TOPK] or [1, TOPK]) so both call conventions reach the same kernel.
  return x.GetDim(0) == s.h && s.topk >= 1;
}

bool CheckShape(const MoeUpShape &s, int64_t ubBytes, int64_t maxTasks) {
  if (s.h <= 0 || s.h > MAX_H || s.h % RED_LANES != 0 || !IsPowerOfTwo(s.h / RED_LANES)) {
    return false;
  }
  if (s.i < 1 || s.e < 1) {
    return false;
  }
  return MoeUpUbBytes(s.h, maxTasks) <= ubBytes;
}

bool CheckDtypes(const gert::TilingContext &context) {
  auto xDesc = context.GetInputDesc(0);
  auto wDesc = context.GetInputDesc(1);
  auto idxDesc = context.GetInputDesc(2);
  if (xDesc == nullptr || wDesc == nullptr || idxDesc == nullptr) {
    return false;
  }
  return xDesc->GetDataType() == ge::DT_BF16 && wDesc->GetDataType() == ge::DT_BF16 &&
         idxDesc->GetDataType() == ge::DT_INT32;
}

ge::graphStatus FillTiling(gert::TilingContext *context, const MoeUpShape &s, int64_t usedCoreNum) {
  auto td = context->GetTilingData<inner_moe_decode_up_tiling_detail::InnerMoeDecodeUpTilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }

  td->H = s.h;
  td->I = s.i;
  td->E = s.e;
  td->TOPK = s.topk;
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
  auto platformInfoPtr = context->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto &ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  const int64_t aivNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
  uint64_t ubBytes = 0;
  ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
  MoeUpShape s;
  if (aivNum == 0 || !GetShapes(*context, s)) {
    return ge::GRAPH_FAILED;
  }
  // One task is one (expert id, swiglu column) output element; cores own
  // contiguous spans, so a core needs room for ceil(tasks / usedCoreNum).
  const int64_t tasks = s.topk * s.i;
  const int64_t usedCoreNum = tasks < aivNum ? tasks : aivNum;
  const int64_t maxTasks = (tasks + usedCoreNum - 1) / usedCoreNum;
  if (!CheckShape(s, static_cast<int64_t>(ubBytes), maxTasks) || !CheckDtypes(*context)) {
    return ge::GRAPH_FAILED;
  }
  return FillTiling(context, s, usedCoreNum);
}
}  // namespace

ge::graphStatus InnerMoeDecodeUpTilingFunc(gert::TilingContext *context) { return TilingFunc(context); }

IMPL_OP_OPTILING(InnerMoeDecodeUp)
  .Tiling(InnerMoeDecodeUpTilingFunc, sizeof(inner_moe_decode_up_tiling_detail::InnerMoeDecodeUpTilingData));

}  // namespace optiling
