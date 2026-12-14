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

/* fused_kv_row_write.cpp FusedKvRowWrite device entry (ascend910b, AIV only).
 *
 * One decode row is scattered into both preallocated KV pools:
 *   store[b, h, positions[b], :] = row[b, h, 0, :]      (k and v alike)
 *
 * positions is read from device memory at launch time (it is refreshed by a
 * copy_ between captured-graph replays), so no value is baked into the graph.
 * Layout: stores [B, H, L, W], rows [B, H, 1, W], positions [B, 1] int64.
 * One AIV core handles one (b, h) tile; the row move is GM -> UB -> GM because
 * a direct GM -> GM DataCopy is not supported.  W * sizeof(bf16) is a multiple
 * of 32 by contract, so every transfer is 32B aligned. */

#include "kernel_operator.h"
#include "fused_kv_row_write_tiling_data.h"

using namespace AscendC;

namespace {

constexpr int64_t ALIGN = 32;
constexpr int64_t BYTES_BF16 = 2;

__aicore__ inline void SyncMte2ToMte3(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_MTE3));
  SetFlag<HardEvent::MTE2_MTE3>(id);
  WaitFlag<HardEvent::MTE2_MTE3>(id);
}

__aicore__ inline void SyncMte3ToMte2(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE3_MTE2));
  SetFlag<HardEvent::MTE3_MTE2>(id);
  WaitFlag<HardEvent::MTE3_MTE2>(id);
}

__aicore__ inline int64_t AlignUp(int64_t bytes) { return (bytes + ALIGN - 1) / ALIGN * ALIGN; }

// GM -> UB -> GM move of one contiguous row through the shared staging buffer.
__aicore__ inline void CopyRow(const GlobalTensor<bfloat16_t> &src, GlobalTensor<bfloat16_t> &dst,
                               const LocalTensor<bfloat16_t> &buf, int64_t srcOff, int64_t dstOff, int64_t width,
                               TPipe *p) {
  DataCopy(buf, src[srcOff], static_cast<uint32_t>(width));
  SyncMte2ToMte3(p);
  DataCopy(dst[dstOff], buf, static_cast<uint32_t>(width));
  SyncMte3ToMte2(p);
}

// Write the k and v rows of one (b, h) tile into their pools.
__aicore__ inline void WriteTile(const GlobalTensor<int64_t> &posGm, const GlobalTensor<bfloat16_t> &kRowGm,
                                 const GlobalTensor<bfloat16_t> &vRowGm, GlobalTensor<bfloat16_t> &kStoreGm,
                                 GlobalTensor<bfloat16_t> &vStoreGm, const LocalTensor<bfloat16_t> &buf, int64_t u,
                                 int64_t b, int64_t L, int64_t W, TPipe *p) {
  const int64_t pos = posGm.GetValue(b);
  if (pos < 0 || pos >= L) {
    // The position is device data, so it cannot be checked on the host; an
    // out-of-pool slot would write past the store, skip it instead.
    return;
  }
  const int64_t srcOff = u * W;
  const int64_t dstOff = (u * L + pos) * W;
  CopyRow(kRowGm, kStoreGm, buf, srcOff, dstOff, W, p);
  CopyRow(vRowGm, vStoreGm, buf, srcOff, dstOff, W, p);
}

}  // namespace

extern "C" __global__ __aicore__ void fused_kv_row_write(GM_ADDR k_store, GM_ADDR v_store, GM_ADDR k_row, GM_ADDR v_row,
                                                         GM_ADDR positions, GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(fused_kv_row_write_tiling_detail::FusedKvRowWriteTilingData);
  GET_TILING_DATA(tiling, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if ASCEND_IS_AIV {
    (void)workspaceGM;
    const int64_t B = tiling.B;
    const int64_t H = tiling.H;
    const int64_t L = tiling.L;
    const int64_t W = tiling.W;
    const int64_t cores = tiling.usedCoreNum;
    const int64_t bid = static_cast<int64_t>(GetBlockIdx());
    const int64_t tiles = B * H;

    GlobalTensor<bfloat16_t> kStoreGm, vStoreGm, kRowGm, vRowGm;
    GlobalTensor<int64_t> posGm;
    kStoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k_store), B * H * L * W);
    vStoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v_store), B * H * L * W);
    kRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(k_row), B * H * W);
    vRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(v_row), B * H * W);
    posGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(positions), B);

    TPipe pipe;
    TBuf<TPosition::VECCALC> rowBuf;
    pipe.InitBuffer(rowBuf, static_cast<int32_t>(AlignUp(W * BYTES_BF16)));
    LocalTensor<bfloat16_t> rowUb = rowBuf.Get<bfloat16_t>();

    for (int64_t u = bid; u < tiles; u += cores) {
      WriteTile(posGm, kRowGm, vRowGm, kStoreGm, vStoreGm, rowUb, u, u / H, L, W, &pipe);
    }
  }
}
