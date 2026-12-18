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

/* inner_moe_decode_down.cpp InnerMoeDecodeDown device entry (ascend910b, AIV only).
 *
 *   for r:  acc = 0
 *           for e: d = dot(inter[e], w[idx[e], r, :]); acc += f32(bf16(d)) * f32(topk_w[e])
 *           out[r] = bf16(acc)
 *
 * The deployed path gathers the selected down slices (8 MB) and runs a bmm
 * plus a routed reduce; here each selected row is read exactly once, GM -> UB.
 * The expert ids live in device memory and are read inside the kernel, so a
 * captured NPUGraph sees the ids copied in between replays.
 *
 * Numerics: the I-length dot is an fp32 64-lane fold (I/64 wide) followed by a
 * WholeReduceSum tree -- a deterministic fp32 order, not torch's cube order.
 * The dot is rounded to bf16 (the bmm output rounding), upcast for the routed
 * multiply, and accumulated over experts in top-k order; the final sum is
 * rounded to bf16.
 *
 * Layout: inter [TOPK, I], w [E, H, I], idx [TOPK] int32, topk_w [TOPK] bf16,
 * out [H].  A core owns a contiguous span of rowsPerBlock-row blocks and
 * keeps the per-expert weighted dot of every block in UB until every expert
 * is done.  The next expert's inter row is prefetched in a two-deep queue so
 * its DMA overlaps the current expert's dot blocks. */

#include "kernel_operator.h"
#include "inner_moe_decode_down_tiling_data.h"

using namespace AscendC;

namespace {

constexpr int64_t RED_LANES =
  inner_moe_decode_down_tiling_detail::INNER_MOE_DECODE_DOWN_RED_LANES;  // fp32 lanes per reduce window
constexpr int64_t BLK_F32 = 8;                                           // fp32 elements per 32B block
constexpr int64_t ALIGN = 32;
constexpr int64_t BYTES_F32 = 4;
constexpr int64_t BYTES_BF16 = 2;
constexpr int32_t QUEUE_DEPTH = 2;  // weight-row / output-row / inter-row double buffering

__aicore__ inline void SyncMte2ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_V));
  SetFlag<HardEvent::MTE2_V>(id);
  WaitFlag<HardEvent::MTE2_V>(id);
}
__aicore__ inline void SyncVToS(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_S));
  SetFlag<HardEvent::V_S>(id);
  WaitFlag<HardEvent::V_S>(id);
}

__aicore__ inline int64_t Align32(int64_t bytes) { return (bytes + ALIGN - 1) / ALIGN * ALIGN; }

// Reserve `elems` elements of `bytes` each at the running (32B-aligned) offset.
__aicore__ inline int64_t Take(int64_t &o, int64_t elems, int64_t bytes) {
  int64_t off = o;
  o = Align32(o + elems * bytes);
  return off;
}

// First slot at or after `from` whose routed id selects a real expert; -1 when
// the rest of the row is out of range (device data, skipped on the fly).
__aicore__ inline int64_t NextValid(GlobalTensor<int32_t> &idxGm, int64_t from, int64_t topk, int64_t numExperts) {
  for (int64_t i = from; i < topk; ++i) {
    const int32_t id = idxGm.GetValue(i);
    if (id >= 0 && id < numExperts) {
      return i;
    }
  }
  return -1;
}

// Queue one inter row so its DMA runs while the previous expert's blocks compute.
__aicore__ inline void PrefetchRow(TQue<TPosition::VECIN, QUEUE_DEPTH> &que, GlobalTensor<bfloat16_t> &src,
                                   int64_t offset, int64_t len) {
  LocalTensor<bfloat16_t> row = que.AllocTensor<bfloat16_t>();
  DataCopy(row, src[offset], static_cast<uint32_t>(len));
  que.EnQue(row);
}

struct UbScratch {
  TBuf<TPosition::VECCALC> buf;
  LocalTensor<float> xRep;        // [I] inter row, broadcast by the block multiply
  LocalTensor<float> tileF;       // [rows*I] fp32 weight rows of one block
  LocalTensor<float> fold;        // [rows*64] per-row 64-lane partial sums
  LocalTensor<float> rowDot;      // [rows] one dot per row
  LocalTensor<bfloat16_t> rowB;   // [rows] bf16 round-trip staging
  LocalTensor<float> rowF;        // [rows] rounded dot in fp32
  LocalTensor<bfloat16_t> topkB;  // [topkStage] routed weights, bf16 staging
  LocalTensor<float> topkF;       // [topkStage] routed weights in fp32
  LocalTensor<float> acc;         // [rowBlocksPerCoreMax*rows] pending sums
};

__aicore__ inline void InitScratch(TPipe *pipe, UbScratch &ub, int64_t I, int64_t rows, int64_t maxRows,
                                   int64_t topkStage) {
  int64_t o = 0;
  const int64_t oXRep = Take(o, I, BYTES_F32);
  const int64_t oTileF = Take(o, rows * I, BYTES_F32);
  const int64_t oFold = Take(o, rows * RED_LANES, BYTES_F32);
  const int64_t oRowDot = Take(o, rows, BYTES_F32);
  const int64_t oRowB = Take(o, rows, BYTES_BF16);
  const int64_t oRowF = Take(o, rows, BYTES_F32);
  const int64_t oTopkB = Take(o, topkStage, BYTES_BF16);
  const int64_t oTopkF = Take(o, topkStage, BYTES_F32);
  const int64_t oAcc = Take(o, maxRows, BYTES_F32);
  pipe->InitBuffer(ub.buf, static_cast<uint32_t>(o));

  ub.xRep = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(I), static_cast<uint32_t>(oXRep));
  ub.tileF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(rows * I), static_cast<uint32_t>(oTileF));
  ub.fold = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(rows * RED_LANES), static_cast<uint32_t>(oFold));
  ub.rowDot = ub.buf.GetWithOffset<float>(rows, static_cast<uint32_t>(oRowDot));
  ub.rowB = ub.buf.GetWithOffset<bfloat16_t>(rows, static_cast<uint32_t>(oRowB));
  ub.rowF = ub.buf.GetWithOffset<float>(rows, static_cast<uint32_t>(oRowF));
  ub.topkB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(topkStage), static_cast<uint32_t>(oTopkB));
  ub.topkF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(topkStage), static_cast<uint32_t>(oTopkF));
  ub.acc = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(maxRows), static_cast<uint32_t>(oAcc));
}

}  // namespace

extern "C" __global__ __aicore__ void inner_moe_decode_down(GM_ADDR inter, GM_ADDR w, GM_ADDR idx, GM_ADDR topk_w,
                                                            GM_ADDR out, GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(inner_moe_decode_down_tiling_detail::InnerMoeDecodeDownTilingData);
  GET_TILING_DATA(tiling, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if ASCEND_IS_AIV {
    (void)workspaceGM;
    const int64_t I = tiling.I;
    const int64_t H = tiling.H;
    const int64_t E = tiling.E;
    const int64_t TOPK = tiling.TOPK;
    const int64_t cores = tiling.usedCoreNum;
    const int64_t rows = tiling.rowsPerBlock;
    const int64_t maxRows = tiling.rowBlocksPerCoreMax * rows;
    const int64_t topkStage = Align32(TOPK * BYTES_BF16) / BYTES_BF16;
    const int64_t bid = static_cast<int64_t>(GetBlockIdx());
    const int64_t nBlocks = H / rows;
    const int64_t q = nBlocks / cores;
    const int64_t rem = nBlocks % cores;
    const int64_t myBlocks = q + (bid < rem ? 1 : 0);
    const int64_t startRow = (bid * q + (bid < rem ? bid : rem)) * rows;

    GlobalTensor<bfloat16_t> interGm, wGm, topkWGm, outGm;
    GlobalTensor<int32_t> idxGm;
    interGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(inter), TOPK * I);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(w), E * H * I);
    topkWGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(topk_w), TOPK);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out), H);
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx), TOPK);

    TPipe pipe;
    UbScratch ub;
    InitScratch(&pipe, ub, I, rows, maxRows, topkStage);

    // Routed weights: one bf16 -> fp32 cast per core; only fp32 scalars are
    // read afterwards (the backend rejects scalar bf16 handling).
    DataCopyExtParams twParams(1, static_cast<uint32_t>(TOPK * BYTES_BF16), 0, 0, 0);
    DataCopyPadExtParams<bfloat16_t> twPad;
    DataCopyPad(ub.topkB, topkWGm, twParams, twPad);
    SyncMte2ToV(&pipe);
    Cast(ub.topkF, ub.topkB, RoundMode::CAST_NONE, static_cast<int32_t>(TOPK));
    SyncVToS(&pipe);

    Duplicate(ub.acc, 0.0F, static_cast<int32_t>(maxRows));

    TQue<TPosition::VECIN, QUEUE_DEPTH> tileQue;
    pipe.InitBuffer(tileQue, QUEUE_DEPTH, static_cast<uint32_t>(Align32(rows * I * BYTES_BF16)));
    TQue<TPosition::VECOUT, QUEUE_DEPTH> outQue;
    pipe.InitBuffer(outQue, QUEUE_DEPTH, static_cast<uint32_t>(Align32(rows * BYTES_BF16)));
    // Two-deep inter-row queue: the next expert's [I] row is prefetched while
    // the current expert's dot blocks run, instead of draining the V pipe once
    // per expert.
    TQue<TPosition::VECIN, QUEUE_DEPTH> interQue;
    pipe.InitBuffer(interQue, QUEUE_DEPTH, static_cast<uint32_t>(Align32(I * BYTES_BF16)));
    const int64_t firstValid = NextValid(idxGm, 0, TOPK, E);
    if (firstValid >= 0) {
      PrefetchRow(interQue, interGm, firstValid * I, I);
    }

    const int64_t nChunks = I / RED_LANES;
    BinaryRepeatParams bp;
    bp.dstBlkStride = 1;
    bp.src0BlkStride = 1;
    bp.src1BlkStride = 1;
    bp.dstRepStride = static_cast<uint8_t>(RED_LANES / BLK_F32);  // fold is compact: 64 lanes per row
    bp.src1RepStride = static_cast<uint8_t>(I / BLK_F32);         // weight rows are I lanes apart
    // Block multiply: one repeat per 64-lane half row; the destination and
    // the weight source walk the rows (I lanes apart) while the inter source
    // repeats in place.
    BinaryRepeatParams bcast;
    bcast.dstBlkStride = 1;
    bcast.src0BlkStride = 1;
    bcast.src1BlkStride = 1;
    bcast.dstRepStride = static_cast<uint8_t>(I / BLK_F32);
    bcast.src0RepStride = static_cast<uint8_t>(I / BLK_F32);
    bcast.src1RepStride = 0;

    for (int64_t e = 0; e < TOPK; ++e) {
      const int32_t expert = idxGm.GetValue(e);
      if (expert < 0 || expert >= E) {
        continue;  // device data cannot be checked on the host: skip the term
      }
      const float tw = ub.topkF.GetValue(static_cast<uint32_t>(e));
      // inter row of this expert, upcast once; the block multiply broadcasts
      // it to every row, so no per-row copy is materialised.
      LocalTensor<bfloat16_t> interRow = interQue.DeQue<bfloat16_t>();
      Cast(ub.xRep, interRow, RoundMode::CAST_NONE, static_cast<int32_t>(I));
      interQue.FreeTensor(interRow);
      const int64_t nextValid = NextValid(idxGm, e + 1, TOPK, E);
      if (nextValid >= 0) {
        PrefetchRow(interQue, interGm, nextValid * I, I);
      }

      const int64_t rowOfExpert = static_cast<int64_t>(expert) * H;
      // Seed this expert's first block, then keep one block in flight.
      LocalTensor<bfloat16_t> first = tileQue.AllocTensor<bfloat16_t>();
      DataCopy(first, wGm[(rowOfExpert + startRow) * I], static_cast<uint32_t>(rows * I));
      tileQue.EnQue(first);
      for (int64_t k = 0; k < myBlocks; ++k) {
        LocalTensor<bfloat16_t> tb = tileQue.DeQue<bfloat16_t>();
        if (k + 1 < myBlocks) {
          LocalTensor<bfloat16_t> tn = tileQue.AllocTensor<bfloat16_t>();
          DataCopy(tn, wGm[(rowOfExpert + startRow + (k + 1) * rows) * I], static_cast<uint32_t>(rows * I));
          tileQue.EnQue(tn);
        }
        Cast(ub.tileF, tb, RoundMode::CAST_NONE, static_cast<int32_t>(rows * I));
        tileQue.FreeTensor(tb);
        for (int64_t c = 0; c < nChunks; ++c) {
          Mul(ub.tileF[c * RED_LANES], ub.tileF[c * RED_LANES], ub.xRep[c * RED_LANES], RED_LANES,
              static_cast<uint8_t>(rows), bcast);
        }
        // Fold the I/64 64-lane chunks of every row, then reduce each row.
        UnaryRepeatParams up;
        up.dstBlkStride = 1;
        up.srcBlkStride = 1;
        up.dstRepStride = static_cast<uint8_t>(RED_LANES / BLK_F32);  // compact fold rows
        up.srcRepStride = static_cast<uint8_t>(I / BLK_F32);          // weight rows are I lanes apart
        Adds(ub.fold, ub.tileF, 0.0F, RED_LANES, static_cast<uint8_t>(rows), up);
        for (int64_t c = 1; c < nChunks; ++c) {
          bp.src0RepStride = static_cast<uint8_t>(RED_LANES / BLK_F32);
          Add(ub.fold, ub.fold, ub.tileF[c * RED_LANES], RED_LANES, static_cast<uint8_t>(rows), bp);
        }
        WholeReduceSum(ub.rowDot, ub.fold, RED_LANES, static_cast<int32_t>(rows), 1, 1,
                       static_cast<int32_t>(RED_LANES / BLK_F32));
        Cast(ub.rowB, ub.rowDot, RoundMode::CAST_RINT, static_cast<int32_t>(rows));
        Cast(ub.rowF, ub.rowB, RoundMode::CAST_NONE, static_cast<int32_t>(rows));
        Muls(ub.rowF, ub.rowF, tw, static_cast<int32_t>(rows));
        Add(ub.acc[k * rows], ub.acc[k * rows], ub.rowF, static_cast<int32_t>(rows));
      }
    }

    for (int64_t k = 0; k < myBlocks; ++k) {
      LocalTensor<bfloat16_t> ob = outQue.AllocTensor<bfloat16_t>();
      Cast(ob, ub.acc[k * rows], RoundMode::CAST_RINT, static_cast<int32_t>(rows));
      outQue.EnQue(ob);
      LocalTensor<bfloat16_t> obr = outQue.DeQue<bfloat16_t>();
      DataCopy(outGm[startRow + k * rows], obr, static_cast<uint32_t>(rows));
      outQue.FreeTensor(obr);
    }
  }
}
