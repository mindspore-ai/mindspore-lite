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

/* fused_qsa_sparse_attention.cpp -- QSA sparse attention (Cube+AIV, MIX_AIC_1_2).

   Semantics (recovered from the eager build_topk_attention_mask +
   _sparse_attention chain, verified row by row against a real mask dump):

     visible(r, t) = (t <= r)
                     AND ( group_bit(r, g(t))
                           OR (g(t) == r//4 AND (r & 3) != 3) )
     g(t) = t / 4 (GROUP_SIZE), group_bit(r, g) = "g is in row r's top-k list"
     out[r] = softmax_{t visible}(0.0625 * q[r].k[t]) . v[t]

   One task = 64 consecutive query rows of one batch element.  The KV range of
   a task is the contiguous prefix [0, 64*(tileIdx+1)): on the real data the
   per-row union is exactly that prefix, and a prefix is a safe superset in
   any case (see NOTES.md, 51.4% of dense).  Tiles are therefore dense 64-wide
   KV blocks and the only sparse machinery is one 16-bit "group present" lane
   per row and tile:

     lane(r, t) = sum over row r's selected groups g with g/16 == t of 2^(g&15)

   Group ids are distinct per row, so the sum is exactly the 16-bit OR.  It is
   produced once per task by BuildLanes (compare/select/reduce bucket over the
   512 entries of each row) and expanded per tile into the 64-column additive
   mask by BuildMaskTile.

   Per task:
     1. BuildLanes -- bucket the 512 group ids of every row into 16-group
        lanes.  2^(g&15) is built exactly with integer ops on the IEEE
        exponent field (no libm, no int32 and/or: the arch only has
        half/float compares, so everything is bucketed in float).
     2. GatherQ -- per head, one 2D MTE2 of the [64, 256] q rows (Hq row
        stride) into the KFC workspace so the Cube reads a contiguous A.
     3. For each KV head and each group of <= HEAD_CAP heads: one whole-job
          bmm1  S[cap*64, kv] = qG[cap*64, 256] x k[kv, 256]^T   (transB)
        then two vector passes over the [64, 64] tiles of every head:
          pass 1  scale + additive mask (+ causal clip on the diagonal tile)
                  + WholeReduceMax -> running row max;
          pass 2  reload, re-mask, exp(x - globalMax), WholeReduceSum ->
                  running row sum, cast to bf16 -> P tile.
        The two passes are hand-rolled (rather than SoftmaxFlashV2) because
        the fused API both needs its own tiling and reduces over its own
        "basic block" row grouping; the plain reduce ops pack one float per
        row, which is exactly the per-row state this op needs.
        Two passes keep P at the final exp() and make fully masked tiles
        harmless: masked entries carry kMask (-1e30) while the running max is
        initialised to kMaxInit (-1e20), so a fully masked tile contributes
        exp(-1e30 + 1e20) = 0 to the running sum (with a single floor
        exp(0) = 1 per column would corrupt the sum).
        Then one whole-job
          bmm2  O[cap*64, 256] = P[cap*64, kv] x v[kv, 256]
        and O is divided by the row sum, cast to bf16 and stored with the Hq
        head stride.

   The Cube is shared by the two AIVs of a core group through the KFC client /
   server protocol (REGIST_MATMUL_OBJ).  IterateAll is synchronous: the client
   waits for the fixpipe signal, so the AIV may read S/O from GM right after,
   and the client's PostMessage pipelines the message behind all pending MTE3
   stores, so qG/P are visible to the Cube.

   UB budget: 163840 B of the 188416 B available to the vector core; the rest
   is left to the KFC client (which keeps its message staging at the very top
   of UB) and the matmul.

   Known limit: the KV prefix is walked densely, so this op is meant for
   prefill (Tq <= kv); the host tiling rejects Tq > kv.
*/

#include "kernel_operator.h"
#include "lib/matmul_intf.h"
#include "fused_qsa_sparse_attention_tiling_data.h"

using namespace AscendC;

namespace fused_qsa_sparse_attention_kernel {

// ---- compile-time geometry (mirrors qsa_sparse_attention:: in the tiling data) ----
constexpr int32_t kRows = 64;       // query rows per task
constexpr int32_t kTileN = 64;      // KV tokens per tile / per lane
constexpr int32_t kDim = 256;       // head dim
constexpr int32_t kHeadCap = 4;     // heads per Cube job (host HEAD_CAP)
constexpr int32_t kLaneBatch = 16;  // lanes bucketed together in BuildLanes
constexpr int32_t kEntChunk = 64;   // top-k entries loaded per chunk
constexpr int32_t kChunks = 8;      // TOPK 512 / kEntChunk
constexpr int32_t kTileElems = kRows * kTileN;
constexpr float kScaleV = 0.0625f;     // 1/sqrt(256), exact in fp32
constexpr float kMaskV = -1.0e30f;     // additive mask of an invisible entry
constexpr float kMaxInitV = -1.0e20f;  // running-max floor, see two-floor note

// ---- misc geometry ----
constexpr int64_t kAlignBytes = 512;    // per-slot workspace alignment
constexpr int32_t kKfcParkBytes = 512;  // VECIN staging slot kept alive for the KFC client
constexpr int32_t kElemsPer32B = 8;     // 32B block: 8 fp32 / Brcb columns per row
constexpr int32_t kIdxPerGroup = 4;     // tokens per top-k group (GROUP_SIZE)
constexpr int32_t kGroupIdShift = 2;    // log2(kIdxPerGroup)
constexpr int32_t kGroupLaneBits = 4;   // log2(groups per 64-token lane = 16)
constexpr int32_t kExpBias = 127;       // IEEE-754 fp32 exponent bias
constexpr int32_t kExpShift = 23;       // IEEE-754 fp32 mantissa width
constexpr int32_t kBytesBf16 = 2;       // sizeof bfloat16_t
constexpr int32_t kBytesFp32 = 4;       // sizeof float
constexpr int32_t kBytesInt32 = 4;      // sizeof int32_t
constexpr int32_t kRowBytesF32 = kRows * kBytesFp32;

// ---- UB layout in bytes (163840 B total, see NOTES.md) ----
constexpr int32_t kOffInvPow = 0;    // 16K f32 [64][64] 2^-(c>>2)
constexpr int32_t kOffDiag = 16384;  // 16K f32 [64][64] causal term of the diagonal tile
constexpr int32_t kOffWin = 32768;   // 32K shared window
//   build :  accP 4K | redT 256B | cmpU 4K
//   attn  :  laneP 256B | lane8 2K | maxE 2K | sumE 2K
//   both  :  ones/zeros/band 768B | redM 256B | rowMaxT 1K | rowSumT 1K
//            rowF/colF 512B
// NOTE: the attention-phase Brcb writes all 2K of maxE_/sumE_, so nothing may
// live inside [kWinMaxE, kWinSumE + 2048).  An earlier layout put ones_/zeros_
// and colF_ there; the second AttentionCall then built the forming band out of
// row sums (only the 8 columns holding the largest sum survived the softmax).
constexpr int32_t kOffA = 65536;   // 16K build gI i32 | gather stage | attn sBuf f32
constexpr int32_t kOffB = 81920;   // 16K build qI i32 | attn maskU f32
constexpr int32_t kOffC = 98304;   // 16K build laneIdF f32 | attn bitsI i32
constexpr int32_t kOffD = 114688;  // 16K build bitsF i32 | attn bitsT i32
constexpr int32_t kOffE = 131072;  // 16K build contrib f32 | attn pBuf bf16
constexpr int32_t kOffF = 147456;  // 16K build zeroTile f32
constexpr int32_t kUbBytes = 163840;

constexpr int32_t kWinAccP = kOffWin;
constexpr int32_t kWinRedT = kOffWin + 4096;
constexpr int32_t kWinCmpU = kOffWin + 4352;
constexpr int32_t kWinLaneP = kOffWin + 18432;
constexpr int32_t kWinLane8 = kOffWin + 19456;
constexpr int32_t kWinMaxE = kOffWin + 21504;     // [64][8] Brcb(max) for pass-2 Sub
constexpr int32_t kWinSumE = kOffWin + 23552;     // [64][8] Brcb(sum) for normalize Div
constexpr int32_t kWinOnes = kOffWin + 25600;     // constant 1.0 row
constexpr int32_t kWinZeros = kOffWin + 25856;    // constant 0.0 row
constexpr int32_t kWinBand = kOffWin + 26112;     // forming-band scratch row
constexpr int32_t kWinRedM = kOffWin + 26368;     // [64] packed row max of one tile
constexpr int32_t kWinRowMaxT = kOffWin + 26624;  // [cap][64] running row max
constexpr int32_t kWinRowSumT = kOffWin + 27648;  // [cap][64] running row sum
constexpr int32_t kWinSmall = kOffWin + 28672;    // rowF / colF
static_assert(kWinSmall + 512 <= kOffWin + 32768, "UB window overflow");
static_assert(kWinOnes >= kWinSumE + 2048, "ones_ overlaps sumE_");
static_assert(kWinRedM >= kWinBand + 256, "redM_ overlaps bandRow_");
static_assert(kWinRowMaxT >= kWinRedM + 256, "rowMaxT_ overlaps redM_");
static_assert(kWinRowSumT >= kWinRowMaxT + 1024, "rowSumT_ overlaps rowMaxT_");
static_assert(kWinSmall >= kWinRowSumT + 1024, "colF_ overlaps rowSumT_");

__aicore__ inline int64_t Align512(int64_t x) { return (x + kAlignBytes - 1) / kAlignBytes * kAlignBytes; }

template <typename T>
__aicore__ inline GlobalTensor<T> GmAt(__gm__ uint8_t *base, int64_t byteOff, int64_t len) {
  GlobalTensor<T> g;
  // cppcheck-suppress invalidPointerCast  // byte-addressed workspace view, T chosen by the caller
  g.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(base + byteOff), len);
  return g;
}

template <typename T>
__aicore__ inline GlobalTensor<T> GmElem(__gm__ uint8_t *base, int64_t elemOff, int64_t len) {
  GlobalTensor<T> g;
  g.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(base) + elemOff, len);
  return g;
}

// tile dst/src0 are [64][64] f32, src1 is the [64][8] replicated row state
__aicore__ inline BinaryRepeatParams RowFromState() {
  return BinaryRepeatParams(1, 1, 0, kTileN / kElemsPer32B, kTileN / kElemsPer32B, 1);
}
// tile dst, src0 is the [64][8] replicated lane (broadcast inside a block)
__aicore__ inline BinaryRepeatParams RowFromLane() {
  return BinaryRepeatParams(1, 0, 1, kTileN / kElemsPer32B, 1, kTileN / kElemsPer32B);
}

// ---- pipe sync helpers (same idiom as inner_qsa_lightning_indexer) ----
__aicore__ inline void SyncMte2ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_V));
  SetFlag<HardEvent::MTE2_V>(id);
  WaitFlag<HardEvent::MTE2_V>(id);
}
__aicore__ inline void SyncVToMte2(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_MTE2));
  SetFlag<HardEvent::V_MTE2>(id);
  WaitFlag<HardEvent::V_MTE2>(id);
}
__aicore__ inline void SyncVToMte3(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_MTE3));
  SetFlag<HardEvent::V_MTE3>(id);
  WaitFlag<HardEvent::V_MTE3>(id);
}
__aicore__ inline void SyncMte3ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE3_V));
  SetFlag<HardEvent::MTE3_V>(id);
  WaitFlag<HardEvent::MTE3_V>(id);
}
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

// level-0 vector calls interpret their mask argument as a bit mask, so the
// pipe must be back in NORM mode after any level-2 call (which leaves COUNTER)
__aicore__ inline void NormMask() {
  SetMaskNorm();
  ResetMask();
}

class FusedQsaSparseAttentionKernel {
 public:
  using aGmType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
  using b1GmType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, true>;
  using b2GmType = MatmulType<TPosition::GM, CubeFormat::ND, bfloat16_t, false>;
  using cGmType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
  using biasGmType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
  matmul::Matmul<aGmType, b1GmType, cGmType, biasGmType> bmm1_;
  matmul::Matmul<aGmType, b2GmType, cGmType, biasGmType> bmm2_;

  __aicore__ inline FusedQsaSparseAttentionKernel(
    TPipe *pipe, const fused_qsa_sparse_attention_tiling_detail::FusedQsaSparseAttentionTilingData *td)
      : td_(td), pipe_(pipe) {}

  __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                              __gm__ uint8_t *topkIdx, __gm__ uint8_t *out, __gm__ uint8_t *user,
                              const fused_qsa_sparse_attention_tiling_detail::FusedQsaSparseAttentionTilingData *td,
                              TPipe *pipe) {
    td_ = td;
    pipe_ = pipe;
    b_ = static_cast<int32_t>(td->bSize);
    tq_ = static_cast<int32_t>(td->tqSize);
    kv_ = static_cast<int32_t>(td->kvSize);
    hq_ = static_cast<int32_t>(td->hqSize);
    hkv_ = static_cast<int32_t>(td->hkvSize);
    ng_ = static_cast<int32_t>(td->numGroups);
    blocksPerBatch_ = (tq_ + kRows - 1) / kRows;
    totalTasks_ = td->totalTasks;
    perCall_ = ng_ < kHeadCap ? ng_ : kHeadCap;

    qPtr_ = query;
    kPtr_ = key;
    vPtr_ = value;
    idxPtr_ = topkIdx;
    outPtr_ = out;
    user_ = user;

    // per-AIV workspace slot (must mirror QsaPerSlotBytes on the host)
    int64_t off = 0;
    offQG_ = off;
    off += Align512(static_cast<int64_t>(hq_) * kRows * kDim * kBytesBf16);
    offS_ = off;
    off += Align512(static_cast<int64_t>(perCall_) * kRows * kv_ * kBytesFp32);
    offP_ = off;
    off += Align512(static_cast<int64_t>(perCall_) * kRows * kv_ * kBytesBf16);
    offO_ = off;
    off += Align512(static_cast<int64_t>(hq_) * kRows * kDim * kBytesFp32);
    offLane_ = off;
    off += Align512(static_cast<int64_t>(blocksPerBatch_) * kRows * kBytesFp32);
    slotBytes_ = off;
  }

  __aicore__ inline void Process() {
    SetupUb();
    NormMask();
    BuildConsts();
    const int64_t aivId = static_cast<int64_t>(GetBlockIdx());
    int64_t numAiv = static_cast<int64_t>(GetBlockNum()) * static_cast<int64_t>(GetTaskRatio());
    if (numAiv <= 0) {
      numAiv = 1;  // guard the grid-stride loop against a zero task ratio
    }
    for (int64_t task = aivId; task < totalTasks_; task += numAiv) {
      ProcessTask(task);
    }
    bmm1_.End();
    bmm2_.End();
  }

 private:
  // ------------------------------------------------------------------ UB
  __aicore__ inline void SetupUb() {
    pipe_->InitBuffer(ub_, kUbBytes);
    // keep a VECIN base address alive for the KFC client's message staging
    pipe_->InitBuffer(kfcPark_, 1, kKfcParkBytes);
    invPow_ = ub_.GetWithOffset<float>(kTileElems, kOffInvPow);
    diagF_ = ub_.GetWithOffset<float>(kTileElems, kOffDiag);
    rowF_ = ub_.GetWithOffset<float>(kRows, kWinSmall);
    colF_ = ub_.GetWithOffset<float>(kRows, kWinSmall + kRowBytesF32);
    // build-phase views
    accP_ = ub_.GetWithOffset<float>(kLaneBatch * kRows, kWinAccP);
    redT_ = ub_.GetWithOffset<float>(kRows, kWinRedT);
    cmpU_ = ub_.GetWithOffset<uint8_t>(kTileElems, kWinCmpU);
    gI_ = ub_.GetWithOffset<int32_t>(kTileElems, kOffA);
    qI_ = ub_.GetWithOffset<int32_t>(kTileElems, kOffB);
    laneIdF_ = ub_.GetWithOffset<float>(kTileElems, kOffC);
    bitsF_ = ub_.GetWithOffset<int32_t>(kTileElems, kOffD);
    contrib_ = ub_.GetWithOffset<float>(kTileElems, kOffE);
    zeroTile_ = ub_.GetWithOffset<float>(kTileElems, kOffF);
    // attention-phase views
    laneP_ = ub_.GetWithOffset<float>(kRows, kWinLaneP);
    lane8_ = ub_.GetWithOffset<float>(kRows * kElemsPer32B, kWinLane8);
    maxE_ = ub_.GetWithOffset<float>(kRows * kElemsPer32B, kWinMaxE);
    sumE_ = ub_.GetWithOffset<float>(kRows * kElemsPer32B, kWinSumE);
    ones_ = ub_.GetWithOffset<float>(kRows, kWinOnes);
    zeros_ = ub_.GetWithOffset<float>(kRows, kWinZeros);
    bandRow_ = ub_.GetWithOffset<float>(kRows, kWinBand);
    redM_ = ub_.GetWithOffset<float>(kRows, kWinRedM);
    rowMaxT_ = ub_.GetWithOffset<float>(kHeadCap * kRows, kWinRowMaxT);
    rowSumT_ = ub_.GetWithOffset<float>(kHeadCap * kRows, kWinRowSumT);
    sBuf_ = ub_.GetWithOffset<float>(kTileElems, kOffA);
    maskU_ = ub_.GetWithOffset<float>(kTileElems, kOffB);
    bitsI_ = ub_.GetWithOffset<int32_t>(kTileElems, kOffC);
    bitsT_ = ub_.GetWithOffset<int32_t>(kTileElems, kOffD);
    pBuf_ = ub_.GetWithOffset<bfloat16_t>(kTileElems, kOffE);
  }

  // ------------------------------------------------------- constant tiles
  // Every vector call here works on whole 32B-aligned tiles: a level-2 call
  // whose base address is not 32B aligned faults ("UB address accessed by the
  // VEC instruction is not aligned"), so no small per-lane Duplicate is used.
  __aicore__ inline void BuildConsts() {
    // invPow[r][c] = 2^-(c>>2), built exactly from the IEEE exponent field:
    // g = floor(c * 0.25), bits = (127 - g) << 23 -> 2^-g
    CreateVecIndex(colF_, 0.0f, kTileN);
    PipeBarrier<PIPE_V>();
    Muls(bandRow_, colF_, 0.25f, kTileN);  // bandRow_ is write-only scratch here
    PipeBarrier<PIPE_V>();
    Cast(gI_, bandRow_, RoundMode::CAST_FLOOR, kTileN);
    PipeBarrier<PIPE_V>();
    Muls(gI_, gI_, -1, kTileN);
    PipeBarrier<PIPE_V>();
    Adds(gI_, gI_, kExpBias, kTileN);
    PipeBarrier<PIPE_V>();
    ShiftLeft(gI_, gI_, kExpShift, kTileN);
    PipeBarrier<PIPE_V>();
    Muls(invPow_, gI_.ReinterpretCast<float>(), 1.0f, kTileN);
    PipeBarrier<PIPE_V>();
    for (int32_t r = 1; r < kRows; r++) {
      Muls(invPow_[r * kTileN], invPow_, 1.0f, kTileN);
    }
    PipeBarrier<PIPE_V>();

    // diagF[r][c] = causal term only (0 when c <= r, kMaskV otherwise).  The
    // forming-group columns [4*(r>>2), r] are unioned into the lane mask in
    // the 0/1 domain by BuildMaskTile: an additive mask can only AND, so the
    // union cannot be expressed as a second additive term.
    Duplicate(ones_, 1.0f, kRows);
    Duplicate(zeros_, 0.0f, kRows);
    PipeBarrier<PIPE_V>();
    for (int32_t r = 0; r < kRows; r++) {
      Adds(rowF_, colF_, -static_cast<float>(r), kRows);
      PipeBarrier<PIPE_V>();
      Mins(rowF_, rowF_, 1.0f, kRows);
      PipeBarrier<PIPE_V>();
      Maxs(rowF_, rowF_, 0.0f, kRows);
      PipeBarrier<PIPE_V>();
      Muls(rowF_, rowF_, kMaskV, kRows);
      PipeBarrier<PIPE_V>();
      Muls(diagF_[r * kTileN], rowF_, 1.0f, kRows);
      PipeBarrier<PIPE_V>();
    }

    // the select fallback tile used by BuildLanes
    Duplicate(zeroTile_, 0.0f, kTileElems);
    PipeBarrier<PIPE_V>();
  }

  // ------------------------------------------------------------- one task
  __aicore__ inline void ProcessTask(int64_t task) {
    const int32_t bIdx = static_cast<int32_t>(task / blocksPerBatch_);
    const int32_t tileIdx = static_cast<int32_t>(task - static_cast<int64_t>(bIdx) * blocksPerBatch_);
    b_ = bIdx;
    r0_ = tileIdx * kRows;
    rowCount_ = tq_ - r0_;
    if (rowCount_ > kRows) {
      rowCount_ = kRows;
    }
    taskTileIdx_ = tileIdx;
    laneCount_ = tileIdx + 1;
    slot_ = user_ + static_cast<int64_t>(GetBlockIdx()) * slotBytes_;

    BuildLanes();
    GatherQ();
    for (int32_t kvh = 0; kvh < hkv_; kvh++) {
      for (int32_t j0 = 0; j0 < ng_; j0 += perCall_) {
        int32_t nJ = ng_ - j0;
        if (nJ > perCall_) {
          nJ = perCall_;
        }
        AttentionCall(kvh, j0, nJ);
      }
    }
  }

  // ---------------------------------------------------------- lane build
  // Buckets every row's 512 top-k group ids into the task's 16-group lanes.
  // lane id = g >> 4, bit value = 2^(g & 15) written straight into the IEEE
  // exponent field of (127 + (g & 15)) and reinterpreted as float: exact, and
  // the per-lane sum of distinct powers of two is exactly the OR of the bits.
  // -1 sentinels land in lane -1 / bit 15 and never match a real lane.
  __aicore__ inline void BuildLanes() {
    SyncMte3ToMte2(pipe_);  // prior task's lane stores
    for (int32_t bstart = 0; bstart < laneCount_; bstart += kLaneBatch) {
      // the previous batch's lane stores (MTE3) read accP_; the Duplicate below
      // rewrites it from the V pipe, so the two must be ordered
      if (bstart > 0) {
        SyncMte3ToV(pipe_);
      }
      int32_t nL = laneCount_ - bstart;
      if (nL > kLaneBatch) {
        nL = kLaneBatch;
      }
      Duplicate(accP_, 0.0f, nL * kRows);
      PipeBarrier<PIPE_V>();
      for (int32_t ch = 0; ch < kChunks; ch++) {
        SyncVToMte2(pipe_);
        if (rowCount_ < kRows) {
          Duplicate(gI_[rowCount_ * kEntChunk], static_cast<int32_t>(-1), (kRows - rowCount_) * kEntChunk);
          PipeBarrier<PIPE_V>();
        }
        DataCopyExtParams inExt{static_cast<uint16_t>(rowCount_), static_cast<uint32_t>(kEntChunk * kBytesInt32),
                                static_cast<uint32_t>((qsa_sparse_attention::TOPK - kEntChunk) * kBytesInt32), 0, 0};
        DataCopyPadExtParams<int32_t> padI{false, 0, 0, 0};
        DataCopyPad(
          gI_,
          GmElem<int32_t>(idxPtr_, (static_cast<int64_t>(b_) * tq_ + r0_) * qsa_sparse_attention::TOPK + ch * kEntChunk,
                          static_cast<int64_t>(kRows) * kEntChunk),
          inExt, padI);
        SyncMte2ToV(pipe_);

        ShiftRight(qI_, gI_, kGroupLaneBits, kTileElems);  // lane id = g >> 4
        PipeBarrier<PIPE_V>();
        Cast(laneIdF_, qI_, RoundMode::CAST_RINT, kTileElems);
        PipeBarrier<PIPE_V>();
        ShiftLeft(bitsF_, qI_, kGroupLaneBits, kTileElems);
        PipeBarrier<PIPE_V>();
        Sub(bitsF_, gI_, bitsF_, kTileElems);  // g & 15 (arithmetic, g >= 0)
        PipeBarrier<PIPE_V>();
        Adds(bitsF_, bitsF_, kExpBias, kTileElems);
        PipeBarrier<PIPE_V>();
        ShiftLeft(bitsF_, bitsF_, kExpShift, kTileElems);  // 2^(g & 15) as f32 bits
        PipeBarrier<PIPE_V>();
        LocalTensor<float> bitsFl = bitsF_.ReinterpretCast<float>();

        for (int32_t l = 0; l < nL; l++) {
          CompareScalar(cmpU_, laneIdF_, static_cast<float>(bstart + l), CMPMODE::EQ, kTileElems);
          PipeBarrier<PIPE_V>();
          Select(contrib_, cmpU_, bitsFl, zeroTile_, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTileElems);
          PipeBarrier<PIPE_V>();
          NormMask();  // WholeReduceSum is a level-0 call (bit-mask semantics)
          WholeReduceSum(redT_, contrib_, kTileN, kRows, 1, 1, kTileN / kElemsPer32B);
          PipeBarrier<PIPE_V>();
          Add(accP_[l * kRows], accP_[l * kRows], redT_, kRows);
          PipeBarrier<PIPE_V>();
        }
      }
      SyncVToMte3(pipe_);
      for (int32_t l = 0; l < nL; l++) {
        DataCopy(GmAt<float>(slot_, offLane_ + static_cast<int64_t>(bstart + l) * kRows * kBytesFp32, kRows),
                 accP_[l * kRows], kRows);
      }
    }
  }

  // ------------------------------------------------------------ q gather
  __aicore__ inline void GatherQ() {
    SyncVToMte2(pipe_);  // build phase last touched the stage window
    LocalTensor<bfloat16_t> stage = ub_.GetWithOffset<bfloat16_t>(kRows * kDim, kOffA);
    for (int32_t h = 0; h < hq_; h++) {
      if (rowCount_ < kRows) {
        Duplicate(stage.ReinterpretCast<int16_t>()[rowCount_ * kDim], static_cast<int16_t>(0),
                  (kRows - rowCount_) * kDim);
        PipeBarrier<PIPE_V>();
        // the MTE3 store below copies all kRows rows out of stage, so the V
        // zero-fill of the pad rows must land first (the MTE2 load only writes
        // [0, rowCount_) and needs no V->MTE2 order)
        SyncVToMte3(pipe_);
      }
      DataCopyExtParams inExt{static_cast<uint16_t>(rowCount_), static_cast<uint32_t>(kDim * kBytesBf16),
                              static_cast<uint32_t>((hq_ - 1) * kDim * kBytesBf16), 0, 0};
      DataCopyPadExtParams<bfloat16_t> padQ{false, 0, 0, 0};
      DataCopyPad(
        stage,
        GmElem<bfloat16_t>(qPtr_, (static_cast<int64_t>(b_) * tq_ + r0_) * hq_ * kDim + static_cast<int64_t>(h) * kDim,
                           static_cast<int64_t>(kRows) * kDim),
        inExt, padQ);
      SyncMte2ToMte3(pipe_);
      DataCopyExtParams outExt{static_cast<uint16_t>(kRows), static_cast<uint32_t>(kDim * kBytesBf16), 0, 0, 0};
      DataCopyPad(GmAt<bfloat16_t>(slot_, offQG_ + static_cast<int64_t>(h) * kRows * kDim * kBytesBf16,
                                   static_cast<int64_t>(kRows) * kDim),
                  stage, outExt);
      SyncMte3ToMte2(pipe_);
    }
  }

  // ------------------------------------------------- 16-bit lane -> mask
  // maskU[r][c] = 0 when bit (c>>2) of row r's lane for tile t is set, or
  // (diagonal tile only) when c is a forming-group token of row r, else
  // kMaskV.  The causal clip of the diagonal tile is added afterwards.
  __aicore__ inline void BuildMaskTile(int32_t t) {
    SyncVToMte2(pipe_);
    DataCopy(laneP_, GmAt<float>(slot_, offLane_ + static_cast<int64_t>(t) * kRows * kBytesFp32, kRows), kRows);
    SyncMte2ToV(pipe_);
    Brcb(lane8_, laneP_, static_cast<uint8_t>(kRows / kElemsPer32B), BrcbRepeatParams{1, kElemsPer32B});
    PipeBarrier<PIPE_V>();
    NormMask();
    Mul(maskU_, lane8_, invPow_, static_cast<uint64_t>(kTileN), static_cast<uint8_t>(kRows), RowFromLane());
    PipeBarrier<PIPE_V>();
    // bit = floor(lane / 2^g4) & 1 handled in the integer domain
    Cast(bitsI_, maskU_, RoundMode::CAST_FLOOR, kTileElems);
    PipeBarrier<PIPE_V>();
    ShiftRight(bitsT_, bitsI_, 1, kTileElems);
    PipeBarrier<PIPE_V>();
    ShiftLeft(bitsT_, bitsT_, 1, kTileElems);
    PipeBarrier<PIPE_V>();
    Sub(bitsI_, bitsI_, bitsT_, kTileElems);
    PipeBarrier<PIPE_V>();
    Cast(maskU_, bitsI_, RoundMode::CAST_RINT, kTileElems);  // lane bit as 0/1
    PipeBarrier<PIPE_V>();
    if (t == taskTileIdx_) {
      // Union in the forming-group tokens [4*(r>>2), r] (rows with r%4 != 3).
      // Still in the 0/1 domain so that Max is a logical OR.
      for (int32_t r = 0; r < kRows; r++) {
        if ((r & (kIdxPerGroup - 1)) == (kIdxPerGroup - 1)) {
          continue;
        }
        const float lo = static_cast<float>(kIdxPerGroup * (r >> kGroupIdShift));
        CompareScalar(cmpU_, colF_, lo, CMPMODE::GE, kTileN);
        PipeBarrier<PIPE_V>();
        Select(bandRow_, cmpU_, ones_, zeros_, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTileN);
        PipeBarrier<PIPE_V>();
        CompareScalar(cmpU_, colF_, static_cast<float>(r), CMPMODE::LE, kTileN);
        PipeBarrier<PIPE_V>();
        Select(bandRow_, cmpU_, bandRow_, zeros_, SELMODE::VSEL_TENSOR_TENSOR_MODE, kTileN);
        PipeBarrier<PIPE_V>();
        Max(maskU_[r * kTileN], maskU_[r * kTileN], bandRow_, kTileN);
        PipeBarrier<PIPE_V>();
      }
    }
    Muls(maskU_, maskU_, -kMaskV, kTileElems);  // 1 -> +1e30, 0 -> 0
    PipeBarrier<PIPE_V>();
    Adds(maskU_, maskU_, kMaskV, kTileElems);  // 1 -> 0, 0 -> kMaskV
    PipeBarrier<PIPE_V>();
    if (t == taskTileIdx_) {
      Add(maskU_, maskU_, diagF_, kTileElems);
      PipeBarrier<PIPE_V>();
    }
  }

  // ------------------------------------------------------- one Cube group
  __aicore__ inline void AttentionCall(int32_t kvh, int32_t j0, int32_t nJ) {
    const int32_t h0 = kvh * ng_ + j0;
    const int32_t rows = perCall_ * kRows;

    // bmm1: S[rows, kv] = qG[rows, 256] x k[kv, 256]^T
    bmm1_.SetTensorA(GmAt<bfloat16_t>(slot_, offQG_ + static_cast<int64_t>(h0) * kRows * kDim * kBytesBf16,
                                      static_cast<int64_t>(rows) * kDim));
    bmm1_.SetTensorB(
      GmElem<bfloat16_t>(kPtr_, (static_cast<int64_t>(b_) * hkv_ + kvh) * kv_ * kDim, static_cast<int64_t>(kv_) * kDim),
      true);
    bmm1_.IterateAll(GmAt<float>(slot_, offS_, static_cast<int64_t>(rows) * kv_));

    // pass 1: global row max over the masked prefix.  The running max starts
    // at kMaxInitV (-1e20) while an invisible entry is kMaskV (-1e30), so a
    // fully masked tile keeps the row at kMaxInitV and pass 2 contributes
    // exp(-1e30 + 1e20) = 0 (a single floor would contribute exp(0) = 1).
    Duplicate(rowMaxT_, kMaxInitV, nJ * kRows);
    PipeBarrier<PIPE_V>();
    for (int32_t t = 0; t < laneCount_; t++) {
      BuildMaskTile(t);
      for (int32_t j = 0; j < nJ; j++) {
        LoadSTile(j, t);
        Muls(sBuf_, sBuf_, kScaleV, kTileElems);
        PipeBarrier<PIPE_V>();
        Add(sBuf_, sBuf_, maskU_, kTileElems);
        PipeBarrier<PIPE_V>();
        NormMask();
        WholeReduceMax(redM_, sBuf_, kTileN, kRows, 1, 1, kTileN / kElemsPer32B, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(rowMaxT_[j * kRows], rowMaxT_[j * kRows], redM_, kRows);
        PipeBarrier<PIPE_V>();
      }
    }

    // pass 2: exp(x - globalMax), row sums, emit P as bf16.
    // bmm2 runs with K = kv (the P plane's row pitch), so every column of P
    // must be defined.  Columns [64*laneCount_, kv) hold tokens at or after
    // this task's prefix; they are invisible for every row of the task, so
    // their P is exactly 0.  Leaving them unwritten let whatever a previous
    // task or a previous op call left in the reused workspace flow into O
    // through bmm2 (garbage rows whenever an op call of a different shape ran
    // first in the same process).
    Duplicate(rowSumT_, 0.0f, nJ * kRows);
    PipeBarrier<PIPE_V>();
    const int32_t nTiles = kv_ / kTileN;
    for (int32_t t = 0; t < nTiles; t++) {
      const bool inPrefix = (t < laneCount_);
      if (inPrefix) {
        BuildMaskTile(t);
      }
      for (int32_t j = 0; j < nJ; j++) {
        if (!inPrefix) {
          Duplicate(pBuf_, static_cast<bfloat16_t>(0), kTileElems);
          PipeBarrier<PIPE_V>();
          StorePTile(j, t);
          continue;
        }
        LoadSTile(j, t);
        Muls(sBuf_, sBuf_, kScaleV, kTileElems);
        PipeBarrier<PIPE_V>();
        Add(sBuf_, sBuf_, maskU_, kTileElems);
        PipeBarrier<PIPE_V>();
        // the row max is packed ([64]); the block-broadcast Sub needs it
        // replicated over the 8 columns of each row's block
        Brcb(maxE_, rowMaxT_[j * kRows], static_cast<uint8_t>(kRows / kElemsPer32B), BrcbRepeatParams{1, kElemsPer32B});
        PipeBarrier<PIPE_V>();
        NormMask();
        Sub(sBuf_, sBuf_, maxE_, static_cast<uint64_t>(kTileN), static_cast<uint8_t>(kRows), RowFromState());
        PipeBarrier<PIPE_V>();
        Exp(sBuf_, sBuf_, kTileElems);
        PipeBarrier<PIPE_V>();
        NormMask();
        WholeReduceSum(redT_, sBuf_, kTileN, kRows, 1, 1, kTileN / kElemsPer32B);
        PipeBarrier<PIPE_V>();
        Add(rowSumT_[j * kRows], rowSumT_[j * kRows], redT_, kRows);
        PipeBarrier<PIPE_V>();
        Cast(pBuf_, sBuf_, RoundMode::CAST_RINT, kTileElems);
        StorePTile(j, t);
      }
    }

    // bmm2: O[rows, 256] = P[rows, kv] x v[kv, 256]
    bmm2_.SetTensorA(GmAt<bfloat16_t>(slot_, offP_, static_cast<int64_t>(rows) * kv_));
    bmm2_.SetTensorB(GmElem<bfloat16_t>(vPtr_, (static_cast<int64_t>(b_) * hkv_ + kvh) * kv_ * kDim,
                                        static_cast<int64_t>(kv_) * kDim));
    bmm2_.IterateAll(GmAt<float>(slot_, offO_ + static_cast<int64_t>(h0) * kRows * kDim * kBytesFp32,
                                 static_cast<int64_t>(rows) * kDim));

    for (int32_t j = 0; j < nJ; j++) {
      NormalizeHead(h0 + j, j);
    }
  }

  // P[j][64 rows][tile t] -> GM.  All tiles are full: the caller pads k/v so
  // that kv is a 64 multiple, hence the plane is kv wide with 64-aligned rows.
  __aicore__ inline void StorePTile(int32_t j, int32_t t) {
    SyncVToMte3(pipe_);
    DataCopyExtParams outExt{static_cast<uint16_t>(kRows), static_cast<uint32_t>(kTileN * kBytesBf16), 0,
                             static_cast<uint32_t>((kv_ - kTileN) * kBytesBf16), 0};
    DataCopyPad(
      GmAt<bfloat16_t>(slot_, offP_ + (static_cast<int64_t>(j) * kRows) * kv_ * kBytesBf16 + t * kTileN * kBytesBf16,
                       static_cast<int64_t>(kRows) * kTileN),
      pBuf_, outExt);
    SyncMte3ToV(pipe_);
  }

  __aicore__ inline void LoadSTile(int32_t j, int32_t t) {
    SyncVToMte2(pipe_);
    DataCopyExtParams inExt{static_cast<uint16_t>(kRows), static_cast<uint32_t>(kTileN * kBytesFp32),
                            static_cast<uint32_t>((kv_ - kTileN) * kBytesFp32), 0, 0};
    DataCopyPadExtParams<float> padS{false, 0, 0, 0};
    DataCopyPad(
      sBuf_,
      GmAt<float>(slot_, offS_ + (static_cast<int64_t>(j) * kRows) * kv_ * kBytesFp32 + t * kTileN * kBytesFp32,
                  static_cast<int64_t>(kRows) * kTileN),
      inExt, padS);
    SyncMte2ToV(pipe_);
  }

  // ------------------------------------------------------- O normalize
  __aicore__ inline void NormalizeHead(int32_t h, int32_t j) {
    const int64_t oHead = offO_ + static_cast<int64_t>(h) * kRows * kDim * kBytesFp32;
    // row sums are packed ([64]); replicate them over the 8 columns of a block
    Brcb(sumE_, rowSumT_[j * kRows], static_cast<uint8_t>(kRows / kElemsPer32B), BrcbRepeatParams{1, kElemsPer32B});
    PipeBarrier<PIPE_V>();
    for (int32_t cc = 0; cc < kDim / kTileN; cc++) {
      SyncVToMte2(pipe_);
      DataCopyExtParams inExt{static_cast<uint16_t>(kRows), static_cast<uint32_t>(kTileN * kBytesFp32),
                              static_cast<uint32_t>((kDim - kTileN) * kBytesFp32), 0, 0};
      DataCopyPadExtParams<float> padO{false, 0, 0, 0};
      DataCopyPad(sBuf_, GmAt<float>(slot_, oHead + cc * kTileN * kBytesFp32, static_cast<int64_t>(kRows) * kTileN),
                  inExt, padO);
      SyncMte2ToV(pipe_);
      NormMask();
      Div(sBuf_, sBuf_, sumE_, static_cast<uint64_t>(kTileN), static_cast<uint8_t>(kRows), RowFromState());
      PipeBarrier<PIPE_V>();
      Cast(pBuf_, sBuf_, RoundMode::CAST_RINT, kTileElems);
      SyncVToMte3(pipe_);
      DataCopyExtParams outExt{static_cast<uint16_t>(rowCount_), static_cast<uint32_t>(kTileN * kBytesBf16), 0,
                               static_cast<uint32_t>((hq_ * kDim - kTileN) * kBytesBf16), 0};
      DataCopyPad(
        GmElem<bfloat16_t>(
          outPtr_, (static_cast<int64_t>(b_) * tq_ + r0_) * hq_ * kDim + static_cast<int64_t>(h) * kDim + cc * kTileN,
          static_cast<int64_t>(rowCount_) * kTileN),
        pBuf_, outExt);
      SyncMte3ToV(pipe_);
    }
  }

  // ------------------------------------------------------------- members
  const fused_qsa_sparse_attention_tiling_detail::FusedQsaSparseAttentionTilingData *td_ = nullptr;
  TPipe *pipe_ = nullptr;
  TBuf<TPosition::VECCALC> ub_;
  TQue<TPosition::VECIN, 1> kfcPark_;  // never used, keeps a VECIN base alive

  LocalTensor<float> invPow_, diagF_, rowF_, colF_;
  LocalTensor<float> accP_, redT_;
  LocalTensor<uint8_t> cmpU_;
  LocalTensor<int32_t> gI_, qI_, bitsI_, bitsT_, bitsF_;
  LocalTensor<float> laneIdF_, contrib_, zeroTile_;
  LocalTensor<float> laneP_, lane8_, maxE_, sumE_;
  LocalTensor<float> ones_, zeros_, bandRow_, redM_, rowMaxT_, rowSumT_;
  LocalTensor<float> sBuf_, maskU_;
  LocalTensor<bfloat16_t> pBuf_;

  __gm__ uint8_t *qPtr_ = nullptr;
  __gm__ uint8_t *kPtr_ = nullptr;
  __gm__ uint8_t *vPtr_ = nullptr;
  __gm__ uint8_t *idxPtr_ = nullptr;
  __gm__ uint8_t *outPtr_ = nullptr;
  __gm__ uint8_t *user_ = nullptr;
  __gm__ uint8_t *slot_ = nullptr;

  int32_t b_ = 0;
  int32_t tq_ = 0;
  int32_t kv_ = 0;
  int32_t hq_ = 0;
  int32_t hkv_ = 0;
  int32_t ng_ = 0;
  int32_t perCall_ = 1;
  int32_t r0_ = 0;
  int32_t rowCount_ = 0;
  int32_t taskTileIdx_ = 0;
  int32_t laneCount_ = 0;
  int64_t blocksPerBatch_ = 0;
  int64_t totalTasks_ = 0;
  int64_t slotBytes_ = 0;
  int64_t offQG_ = 0;
  int64_t offS_ = 0;
  int64_t offP_ = 0;
  int64_t offO_ = 0;
  int64_t offLane_ = 0;
};

}  // namespace fused_qsa_sparse_attention_kernel

extern "C" __global__ __aicore__ void fused_qsa_sparse_attention(GM_ADDR query, GM_ADDR key, GM_ADDR value,
                                                                 GM_ADDR topkGroups, GM_ADDR out, GM_ADDR workspaceGM,
                                                                 GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(fused_qsa_sparse_attention_tiling_detail::FusedQsaSparseAttentionTilingData);
  GET_TILING_DATA(tilingData, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  TPipe pipe;
  __gm__ uint8_t *user = AscendC::GetUserWorkspace(workspaceGM);

  fused_qsa_sparse_attention_kernel::FusedQsaSparseAttentionKernel op(&pipe, &tilingData);
  REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), op.bmm1_, &tilingData.bmm1Tiling, op.bmm2_, &tilingData.bmm2Tiling);
  op.Init(query, key, value, topkGroups, out, user, &tilingData, &pipe);
  op.Process();
}
