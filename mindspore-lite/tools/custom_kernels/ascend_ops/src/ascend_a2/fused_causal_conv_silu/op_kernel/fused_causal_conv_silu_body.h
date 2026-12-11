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

/* fused_causal_conv_silu_body.h Device body of FusedCausalConvSilu (A2, AIV vector
 * only), dispatched on tiling.isFp16 over one fp32 compute body for both the BF16 and FP16
 * interfaces, so any fix lands in both.
 *
 * Every work item (channel tile x token chunk) runs the conv + SiLU as 2D block ops over the
 * whole [TR, TILE_C] row panel instead of one dependent vector chain per row: the old per-row
 * chains shared one set of temporaries, so WAW/RAW forced the R rows to execute strictly one
 * after another (~13 dependent op latencies each, 82% of the kernel time was AIV vector time
 * at 27 ns per 512-element op). The block form issues ~50 instructions per panel, each covering
 * 4096..8192 elements, and the 8 independent 64-channel groups of the tap loop give the pipe
 * enough ILP to hide the vector latency.
 *
 * TILE_C is one 64-lane fp32 repeat, so each conv tap is ONE repeat-form instruction covering
 * TR rows: the 64-channel weight slice is exactly the repeat length (src1RepStride=0), and the
 * dst/src0 walks the panel rows contiguously (dstRepStride = 8 blocks). The SiLU stays fully
 * level-2 over the contiguous TR*TILE_C panel.
 */

#ifndef FUSED_CAUSAL_CONV_SILU_BODY_H
#define FUSED_CAUSAL_CONV_SILU_BODY_H

#include "kernel_operator.h"
#include "fused_causal_conv_silu_tiling_data.h"

namespace {

using namespace AscendC;

constexpr int64_t TILE_C = fused_causal_conv_silu_tiling_detail::kFusedConvTileC;
constexpr int64_t TR = fused_causal_conv_silu_tiling_detail::kFusedConvTileTR;
constexpr int64_t WIN = TR + 3;
constexpr int64_t ALIGN = 32;
constexpr int64_t BYTES_IO = 2;      // interface-dtype element size (FP16 and BF16 are both 2B)
constexpr int64_t BYTES_F32 = 4;     // sizeof(float)    as int64_t to keep offset arithmetic
constexpr int64_t NUM_TAP_ROWS = 4;  // conv tap rows (wB/wF per tap)
constexpr int64_t VAL_ELEMS = 8;     // seq_len int32 values loaded from GM
constexpr int64_t STG_C = 256;       // conv_state staging slice width (channels, 32B aligned)
// One vector repeat is 256B: 64 fp32 or 128 fp16 elements. The tap loop walks the panel in
// 64-channel groups so that one repeat is exactly one weight slice.
constexpr int64_t F32_PER_REP = 256 / BYTES_F32;
constexpr int64_t NCG = TILE_C / F32_PER_REP;               // channel groups per tile
constexpr int64_t ROW_BLKS = TILE_C * BYTES_F32 / ALIGN;    // 32B blocks per fp32 panel row
constexpr int64_t ROW_BLKS_IO = TILE_C * BYTES_IO / ALIGN;  // 32B blocks per IO panel row

__aicore__ inline void SyncMte2ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_V));
  SetFlag<HardEvent::MTE2_V>(id);
  WaitFlag<HardEvent::MTE2_V>(id);
}
__aicore__ inline void SyncMte2ToS(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_S));
  SetFlag<HardEvent::MTE2_S>(id);
  WaitFlag<HardEvent::MTE2_S>(id);
}
__aicore__ inline void SyncMte2ToMte3(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_MTE3));
  SetFlag<HardEvent::MTE2_MTE3>(id);
  WaitFlag<HardEvent::MTE2_MTE3>(id);
}
__aicore__ inline void SyncVToMte3(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_MTE3));
  SetFlag<HardEvent::V_MTE3>(id);
  WaitFlag<HardEvent::V_MTE3>(id);
}
__aicore__ inline void SyncMte3ToMte2(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE3_MTE2));
  SetFlag<HardEvent::MTE3_MTE2>(id);
  WaitFlag<HardEvent::MTE3_MTE2>(id);
}
__aicore__ inline void SyncVToMte2(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_MTE2));
  SetFlag<HardEvent::V_MTE2>(id);
  WaitFlag<HardEvent::V_MTE2>(id);
}
// Deferred store drain: the set stays right behind the y panel store, the wait moves to the
// next unit's prefetch point, so the store drains under the current unit's vector work. Uses an
// explicitly allocated event id so it never pairs with the adjacent set/wait pairs of
// EmitConvState (which take the first free id). The MTE3->MTE2 direction is the one CANN uses
// for double buffering; an MTE3->V deferral of the same shape corrupted the output panel.
__aicore__ inline void SetMte3ToMte2(const TPipe *p, int32_t id) { SetFlag<HardEvent::MTE3_MTE2>(id); }
__aicore__ inline void WaitMte3ToMte2(const TPipe *p, int32_t id) { WaitFlag<HardEvent::MTE3_MTE2>(id); }

template <typename IO>
struct UbScratch {
  TBuf<TPosition::VECCALC> buf;
  LocalTensor<IO> wB[NUM_TAP_ROWS];
  LocalTensor<float> wF[NUM_TAP_ROWS];
  LocalTensor<IO> biasB;
  LocalTensor<float> biasF;
  LocalTensor<float> onesF;
  LocalTensor<float> acc;  // [TR, TILE_C] conv accumulator / silu temporaries
  LocalTensor<float> xF;   // [WIN, TILE_C] fp32 window; reused as the silu activation panel
  LocalTensor<IO> yR;      // [TR, TILE_C] pre-silu fp16 round of the conv output
  LocalTensor<IO> yS[2];   // [TR, TILE_C] output panels, double buffered so one unit's store
                           // drains under the next unit's compute
  LocalTensor<IO> xB;      // [WIN, TILE_C] input window
  LocalTensor<IO> stg;     // [K, STG_C] conv_state staging slice
  LocalTensor<int32_t> val;
};

template <typename IO>
__aicore__ inline void InitScratch(TPipe *pipe, UbScratch<IO> &ub) {
  auto align = [](int64_t b) { return (b + ALIGN - 1) / ALIGN * ALIGN; };
  int64_t o = 0;
  int64_t offsW[NUM_TAP_ROWS];
  int64_t offsWF[NUM_TAP_ROWS];
  for (int j = 0; j < NUM_TAP_ROWS; j++) {
    offsW[j] = o;
    o = align(o + TILE_C * BYTES_IO);
  }
  for (int j = 0; j < NUM_TAP_ROWS; j++) {
    offsWF[j] = o;
    o = align(o + TILE_C * BYTES_F32);
  }
  int64_t oBiasB = o;
  o = align(o + TILE_C * BYTES_IO);
  int64_t oBiasF = o;
  o = align(o + TILE_C * BYTES_F32);
  int64_t oOne = o;
  o = align(o + TILE_C * BYTES_F32);
  int64_t oAcc = o;
  o = align(o + TR * TILE_C * BYTES_F32);
  int64_t oXF = o;
  o = align(o + WIN * TILE_C * BYTES_F32);
  int64_t oYR = o;
  o = align(o + TR * TILE_C * BYTES_IO);
  int64_t oYS = o;
  o = align(o + 2 * TR * TILE_C * BYTES_IO);
  int64_t oXB = o;
  o = align(o + WIN * TILE_C * BYTES_IO);
  int64_t oStR = o;
  o = align(o + NUM_TAP_ROWS * STG_C * BYTES_IO);
  int64_t oVal = o;
  o = align(o + VAL_ELEMS * BYTES_F32);
  pipe->InitBuffer(ub.buf, o);
  for (int j = 0; j < NUM_TAP_ROWS; j++) {
    ub.wB[j] = ub.buf.template GetWithOffset<IO>(static_cast<uint32_t>(TILE_C), static_cast<uint32_t>(offsW[j]));
    ub.wF[j] = ub.buf.template GetWithOffset<float>(static_cast<uint32_t>(TILE_C), static_cast<uint32_t>(offsWF[j]));
  }
  ub.biasB = ub.buf.template GetWithOffset<IO>(static_cast<uint32_t>(TILE_C), static_cast<uint32_t>(oBiasB));
  ub.biasF = ub.buf.template GetWithOffset<float>(static_cast<uint32_t>(TILE_C), static_cast<uint32_t>(oBiasF));
  ub.onesF = ub.buf.template GetWithOffset<float>(static_cast<uint32_t>(TILE_C), static_cast<uint32_t>(oOne));
  ub.acc = ub.buf.template GetWithOffset<float>(static_cast<uint32_t>(TR * TILE_C), static_cast<uint32_t>(oAcc));
  ub.xF = ub.buf.template GetWithOffset<float>(static_cast<uint32_t>(WIN * TILE_C), static_cast<uint32_t>(oXF));
  ub.yR = ub.buf.template GetWithOffset<IO>(static_cast<uint32_t>(TR * TILE_C), static_cast<uint32_t>(oYR));
  ub.yS[0] = ub.buf.template GetWithOffset<IO>(static_cast<uint32_t>(TR * TILE_C), static_cast<uint32_t>(oYS));
  ub.yS[1] = ub.buf.template GetWithOffset<IO>(static_cast<uint32_t>(TR * TILE_C),
                                               static_cast<uint32_t>(oYS + TR * TILE_C * BYTES_IO));
  ub.xB = ub.buf.template GetWithOffset<IO>(static_cast<uint32_t>(WIN * TILE_C), static_cast<uint32_t>(oXB));
  ub.stg = ub.buf.template GetWithOffset<IO>(static_cast<uint32_t>(NUM_TAP_ROWS * STG_C), static_cast<uint32_t>(oStR));
  ub.val = ub.buf.template GetWithOffset<int32_t>(VAL_ELEMS, static_cast<uint32_t>(oVal));
}

// First window's left context: k-1 rows from conv_state_in (its rows 1..k-1; row 0 only
// feeds the following step's cache). Fresh sequences pass a zeros conv_state_in, whose rows
// reproduce the zero pad. All copies ride the MTE2 queue ahead of the x window copy.
template <typename IO>
__aicore__ inline void FillLeftContext(GlobalTensor<IO> cacheGm, UbScratch<IO> &ub, int64_t K, int64_t C, int64_t c0) {
  for (int64_t r = 0; r < K - 1; r++) {
    DataCopy(ub.xB[static_cast<int32_t>(r * TILE_C)], cacheGm[(r + 1) * C + c0], static_cast<uint32_t>(TILE_C));
  }
}

// Queue one work item's input on the MTE2 pipe: 4 weight slices, the bias and the whole strided
// x window (bursts of TILE_C*2B from GM rows t0-3+r0 .. t0-3+win-1, skipping (S-TILE_C)*2B
// between rows; DataCopyParams counts in 32-byte blocks, blockLen AND strides). A free function,
// not a lambda: AscendC lambdas compile as host functions and cannot hold aicore calls.
// Advance a flat work index by `cores`: (dq, dr) = (cores / nChunks, cores % nChunks) are
// precomputed by the caller, because an int64 div/mod by a runtime value is a software divide
// (~50-100 cycles) and the prefetch would otherwise pay two of them per work item.
__aicore__ inline void AdvanceUnit(int64_t &tile, int64_t &chunk, int64_t dq, int64_t dr, int64_t nChunks) {
  tile += dq;
  chunk += dr;
  while (chunk >= nChunks) {
    chunk -= nChunks;
    ++tile;
  }
}

template <typename IO>
__aicore__ inline void IssueLoad(GlobalTensor<IO> xGm, GlobalTensor<IO> wGm, GlobalTensor<IO> bGm,
                                 GlobalTensor<IO> cacheGm, UbScratch<IO> &ub, int64_t tile, int64_t chunk, int64_t T,
                                 int64_t S, int64_t C, int64_t K) {
  const int64_t c0 = tile * TILE_C;
  const int64_t t0 = chunk * TR;
  const int64_t rows = (T - t0) < TR ? (T - t0) : TR;
  const int64_t win = rows + 3;
  for (int64_t j = 0; j < K; j++) {
    DataCopy(ub.wB[j], wGm[j * C + c0], static_cast<uint32_t>(TILE_C));
  }
  DataCopy(ub.biasB, bGm[c0], static_cast<uint32_t>(TILE_C));
  if (t0 == 0) {
    FillLeftContext(cacheGm, ub, K, C, c0);
  }
  const int64_t r0 = (t0 == 0) ? 3 : 0;
  DataCopyParams xIn{};
  xIn.blockCount = static_cast<uint16_t>(win - r0);
  xIn.blockLen = static_cast<uint16_t>(ROW_BLKS_IO);
  xIn.srcStride = static_cast<uint16_t>((S - TILE_C) * BYTES_IO / ALIGN);
  xIn.dstStride = 0;
  DataCopy(ub.xB[static_cast<int32_t>(r0 * TILE_C)], xGm[(t0 - 3 + r0) * S + c0], xIn);
}

// Cache output (dangling in the kev graphs): the last k input rows, clamped at row 0, so the
// next step's left context survives a realLen < k window. One channel slice, four rows per
// round trip; the per-tile path used to pay four latency-bound MTE2->MTE3 pairs per tile.
template <typename IO>
__aicore__ inline void EmitConvStateSlice(GlobalTensor<IO> xGm, GlobalTensor<IO> stGm, UbScratch<IO> &ub, TPipe *pipe,
                                          int64_t realLen, int64_t S, int64_t C, int64_t K, int64_t c0, int64_t len) {
  if (realLen >= K) {
    DataCopyParams p{};
    p.blockCount = static_cast<uint16_t>(K);
    p.blockLen = static_cast<uint16_t>(len * BYTES_IO / ALIGN);
    p.srcStride = static_cast<uint16_t>((S - len) * BYTES_IO / ALIGN);
    p.dstStride = 0;
    DataCopy(ub.stg, xGm[(realLen - K) * S + c0], p);
  } else {
    for (int64_t j = 0; j < K; j++) {
      const int64_t row = (realLen - K + j) < 0 ? 0 : (realLen - K + j);
      DataCopy(ub.stg[static_cast<int32_t>(j * len)], xGm[row * S + c0], static_cast<uint32_t>(len));
    }
  }
  SyncMte2ToMte3(pipe);
  DataCopyParams q{};
  q.blockCount = static_cast<uint16_t>(K);
  q.blockLen = static_cast<uint16_t>(len * BYTES_IO / ALIGN);
  q.srcStride = 0;
  q.dstStride = static_cast<uint16_t>((C - len) * BYTES_IO / ALIGN);
  DataCopy(stGm[c0], ub.stg, q);
  SyncMte3ToMte2(pipe);
}

// Emit the whole cache once per core before the main loop, split over the cores by channel
// slice: the cache is a copy of input rows, not a computed panel, so nothing ties it to the
// tile/chunk decomposition. Slices are 16-channel (32 B) aligned; the tail slice may be shorter.
template <typename IO>
__aicore__ inline void EmitConvState(GlobalTensor<IO> xGm, GlobalTensor<IO> stGm, UbScratch<IO> &ub, TPipe *pipe,
                                     int64_t realLen, int64_t S, int64_t C, int64_t K, int64_t bid, int64_t cores) {
  const int64_t per = ((C + cores - 1) / cores + 15) / 16 * 16;
  const int64_t beg = bid * per;
  const int64_t end = (beg + per) < C ? (beg + per) : C;
  for (int64_t c0 = beg; c0 < end; c0 += STG_C) {
    const int64_t len = (end - c0) < STG_C ? (end - c0) : STG_C;
    EmitConvStateSlice(xGm, stGm, ub, pipe, realLen, S, C, K, c0, len);
  }
}

template <typename IO>
__aicore__ void RunKernel(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR seq_len, GM_ADDR cacheIn, GM_ADDR y,
                          GM_ADDR conv_state,
                          const fused_causal_conv_silu_tiling_detail::FusedCausalConvSiluTilingData &tiling) {
  const int64_t T = tiling.T;
  const int64_t C = tiling.C;
  const int64_t S = tiling.S;
  const int64_t K = tiling.K;
  const int64_t cores = tiling.usedCoreNum;
  const int64_t bid = static_cast<int64_t>(GetBlockIdx());
  const int64_t nTiles = C / TILE_C;
  const int64_t nChunks = (T + TR - 1) / TR;
  const int64_t nUnits = nTiles * nChunks;

  GlobalTensor<IO> xGm, wGm, bGm, yGm, stGm, cacheGm;
  GlobalTensor<int32_t> valGm;
  xGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(x), T * S);
  wGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(weight), K * C);
  bGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(bias), C);
  valGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(seq_len), VAL_ELEMS);
  yGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(y), T * C);
  stGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(conv_state), K * C);
  cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ IO *>(cacheIn), K * C);

  TPipe pipe;
  UbScratch<IO> ub;
  InitScratch<IO>(&pipe, ub);

  DataCopy(ub.val, valGm, VAL_ELEMS);
  SyncMte2ToS(&pipe);

  const int64_t rlRaw = static_cast<int64_t>(ub.val.GetValue(0));
  const int64_t realLen = rlRaw < 1 ? 1 : (rlRaw > T ? T : rlRaw);
  Duplicate(ub.onesF, 1.0F, static_cast<int32_t>(TILE_C));
  // Whole conv_state in one shot, before the pipeline starts: it is a copy of input rows, so it
  // does not belong on the tile/chunk path (that cost 4 serialized round trips per tile).
  EmitConvState(xGm, stGm, ub, &pipe, realLen, S, C, K, bid, cores);

  // Tap/bias repeat form: one instruction covers TR rows of a 64-channel group. dst and src0
  // walk the panel rows (ROW_BLKS 32B blocks per row), src1 stays on the same weight slice
  // (src1RepStride = 0), which is how a [C] weight is broadcast across the row axis.
  const BinaryRepeatParams tapP(1, 1, 1, static_cast<uint8_t>(ROW_BLKS), static_cast<uint8_t>(ROW_BLKS), 0);
  // Div broadcasts src0 (the ones panel), not src1: src0RepStride must stay 0 while src1
  // (the 1 + exp(-x) panel) walks the rows. Reusing tapP here walked src0 off onesF into
  // the neighbouring UB panel and corrupted every row but the first of each chunk.
  const BinaryRepeatParams divP(1, 1, 1, static_cast<uint8_t>(ROW_BLKS), 0, static_cast<uint8_t>(ROW_BLKS));

  int64_t buf = 0;
  // Event id owned by the store drain; EmitConvState's adjacent pairs take the next free id.
  const int32_t stPid = static_cast<int32_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>());

  // Software pipeline: the load for the next work item is issued in the middle of the current
  // one (after the casts have consumed xB/wB/biasB) and the store drain is deferred to that
  // same point, so neither the MTE2 load nor the MTE3 store sits in series with the vector
  // chain. Both directions keep the MTE2 queue as the consumer, which is the direction the
  // AscendC double-buffer pattern is built on.
  SetMte3ToMte2(&pipe, stPid);  // seed: the first wait must not block
  // Work index carried as (tile, chunk) and advanced by a precomputed step: no runtime div/mod.
  const int64_t stepTile = cores / nChunks;
  const int64_t stepChunk = cores % nChunks;
  int64_t tile = bid / nChunks;
  int64_t chunk = bid % nChunks;
  if (bid < nUnits) {
    IssueLoad(xGm, wGm, bGm, cacheGm, ub, tile, chunk, T, S, C, K);
  }

  for (int64_t u = bid; u < nUnits; u += cores) {
    const int64_t c0 = tile * TILE_C;
    const int64_t t0 = chunk * TR;
    const int64_t rows = (T - t0) < TR ? (T - t0) : TR;
    const int64_t win = rows + 3;
    const int64_t n = rows * TILE_C;
    const uint8_t rep = static_cast<uint8_t>(rows);

    SyncMte2ToV(&pipe);  // this item's window/weights are in UB

    for (int64_t j = 0; j < K; j++) {
      Cast(ub.wF[j], ub.wB[j], RoundMode::CAST_NONE, static_cast<int32_t>(TILE_C));
    }
    Cast(ub.biasF, ub.biasB, RoundMode::CAST_NONE, static_cast<int32_t>(TILE_C));

    // Conv: upcast the whole fp16 window once; each tap then reads a 16-row slice of it
    // (tap j feeds rows j..j+rows-1), so the shared rows are converted only once instead of
    // once per tap.
    Cast(ub.xF, ub.xB, RoundMode::CAST_NONE, static_cast<int32_t>(win * TILE_C));

    // xB/wB/biasB are dead from here on: hand the MTE2 queue the next item, but only once the
    // store of the previous item has drained (transitively two items back, since MTE3 is in
    // order - that is what keeps the double-buffered y panel safe to overwrite).
    SyncVToMte2(&pipe);
    if (u + cores < nUnits) {
      AdvanceUnit(tile, chunk, stepTile, stepChunk, nChunks);
      IssueLoad(xGm, wGm, bGm, cacheGm, ub, tile, chunk, T, S, C, K);
    }

    for (int64_t g = 0; g < NCG; g++) {
      Mul(ub.acc[static_cast<int32_t>(g * F32_PER_REP)], ub.xF[static_cast<int32_t>(g * F32_PER_REP)],
          ub.wF[0][static_cast<int32_t>(g * F32_PER_REP)], static_cast<uint64_t>(F32_PER_REP), rep, tapP);
    }
    for (int64_t g = 0; g < NCG; g++) {
      MulAddDst(ub.acc[static_cast<int32_t>(g * F32_PER_REP)], ub.xF[static_cast<int32_t>(TILE_C + g * F32_PER_REP)],
                ub.wF[1][static_cast<int32_t>(g * F32_PER_REP)], static_cast<uint64_t>(F32_PER_REP), rep, tapP);
    }
    for (int64_t g = 0; g < NCG; g++) {
      MulAddDst(ub.acc[static_cast<int32_t>(g * F32_PER_REP)],
                ub.xF[static_cast<int32_t>(2 * TILE_C + g * F32_PER_REP)],
                ub.wF[2][static_cast<int32_t>(g * F32_PER_REP)], static_cast<uint64_t>(F32_PER_REP), rep, tapP);
    }
    for (int64_t g = 0; g < NCG; g++) {
      MulAddDst(ub.acc[static_cast<int32_t>(g * F32_PER_REP)],
                ub.xF[static_cast<int32_t>(3 * TILE_C + g * F32_PER_REP)],
                ub.wF[3][static_cast<int32_t>(g * F32_PER_REP)], static_cast<uint64_t>(F32_PER_REP), rep, tapP);
    }
    for (int64_t g = 0; g < NCG; g++) {
      Add(ub.acc[static_cast<int32_t>(g * F32_PER_REP)], ub.acc[static_cast<int32_t>(g * F32_PER_REP)],
          ub.biasF[static_cast<int32_t>(g * F32_PER_REP)], static_cast<uint64_t>(F32_PER_REP), rep, tapP);
    }

    // SiLU over the whole panel: y = x / (1 + exp(-x)). The pre-round to the interface dtype
    // (and back) reproduces the Conv2D(fp16)->SiLU chain this op replaces: the conv output was
    // rounded to the storage dtype before silu consumed it.
    Cast(ub.yR, ub.acc, RoundMode::CAST_RINT, static_cast<int32_t>(n));
    Cast(ub.xF, ub.yR, RoundMode::CAST_NONE, static_cast<int32_t>(n));
    // The conv accumulator is dead after the pre-round, so the SiLU denominator is built in
    // place there (same ops, same operands -> same rounding) instead of in a seventh panel.
    Muls(ub.acc, ub.xF, -1.0F, static_cast<int32_t>(n));
    Exp(ub.acc, ub.acc, static_cast<int32_t>(n));
    Adds(ub.acc, ub.acc, 1.0F, static_cast<int32_t>(n));
    for (int64_t g = 0; g < NCG; g++) {
      Div(ub.acc[static_cast<int32_t>(g * F32_PER_REP)], ub.onesF[static_cast<int32_t>(g * F32_PER_REP)],
          ub.acc[static_cast<int32_t>(g * F32_PER_REP)], static_cast<uint64_t>(F32_PER_REP), rep, divP);
    }
    Mul(ub.xF, ub.xF, ub.acc, static_cast<int32_t>(n));
    // Latest possible drain point: the previous item's y store must be off the pipe before this
    // panel (the same double buffer, two items back) is rewritten. MTE3 is in order, so waiting
    // for the previous store also settles the one before it.
    WaitMte3ToMte2(&pipe, stPid);
    Cast(ub.yS[buf], ub.xF, RoundMode::CAST_RINT, static_cast<int32_t>(n));
    SyncVToMte3(&pipe);

    // Same as the x window: all TR output rows leave UB in one strided copy
    // (bursts of TILE_C*2B, skipping (C-TILE_C)*2B between GM rows).
    DataCopyParams yOut{};
    yOut.blockCount = static_cast<uint16_t>(rows);
    yOut.blockLen = static_cast<uint16_t>(ROW_BLKS_IO);
    yOut.srcStride = 0;
    yOut.dstStride = static_cast<uint16_t>((C - TILE_C) * BYTES_IO / ALIGN);
    DataCopy(yGm[t0 * C + c0], ub.yS[buf], yOut);
    SetMte3ToMte2(&pipe, stPid);  // drained at the next item's prefetch point
    buf ^= 1;
  }
  WaitMte3ToMte2(&pipe, stPid);  // final store drain
}

}  // namespace

#endif
