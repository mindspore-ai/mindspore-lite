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
// InnerSwiGLUProj kernel (dev2): fused FFN gate/up projection + SwiGLU.
//
//   z = x @ [Wgate | Wup]            one GEMM, N_eff = 2*baseN per "column pair"
//   y = up * silu(gate)              (down projection reads y directly, y stays NZ)
//
// Numerics (unchanged from the validated v1 / the exported GE chain):
//   Cube accumulates fp32 -> gate/up each rounded to fp16 -> fp32 sigmoid
//   (Exp + Adds + Reciprocal; the Div count overload and adv Silu<half> are broken on this
//   CANN and were rejected earlier) -> silu * up -> one terminal fp16 rounding.
//   The four Casts are NOT removable: the reference golden rounds gate/up to fp16 first,
//   so dropping the round-trip changes the reference distance.
//
// Pipeline (the whole point of this design; v1 was 737.9 us because every pipe was serial):
//   1. ONE Mmad(m=baseM, n=2*baseN, k=kL1) per K chunk.  The gate and up weight columns are
//      staged contiguously in L1 as 2*baseN/16 n-fractals (gate first), so a single n=256
//      Mmad replaces v1's two n=128 Mmads; L0B is kL1*2*baseN*2 = 32 KB per slot at kL1=64,
//      which makes L0A AND L0B ping-pong possible inside the 64 KB L0A/L0B budgets.
//   2. L0C ping-pong: one C tile is baseM x 2*baseN fp32 = 128 KB; two halves fill L0C.
//      Tile t writes half t&1 while the epilogue of tile t-1 drains half (t-1)&1.
//   3. Deferred epilogue: at ci==2 of tile t the drain (L0C->UB) and the whole vector chain
//      of tile t-1 are *issued*; the scalar keeps issuing tile t's Mmads meanwhile, and only
//      blocks on V_MTE3 after the K loop (when it would block on the cube drain anyway).
//      The chain is sized so that V(6.5 us/tile) < M(7.3 us/tile).
//   4. A: aSlots-deep L1 ping-pong with per-slot MTE2->MTE1 tokens; B: whole-K resident per
//      column and filled chunk-by-chunk during the column's first tile (the cold DRAM
//      stream overlaps that tile's cube instead of running as a serial 512 KB prologue).
//   5. Optional dblB (tiling flag, default off): the resident B is split into
//      bResChunks resident boxes + bTailChunks boxes reloaded per tile from (L2-hot) GM,
//      which frees enough L1 for a SECOND resident region.  The next column's B is then
//      prefetched during the current column's tiles, hiding the per-column DRAM burst.
//
// B-stationary schedule: each core owns whole gate|up column pairs and sweeps every M tile
// (nTiles = n/baseN = 24, 8 cores -> 3 pairs each).  The cores sweep M in lockstep, so the
// re-read A tile (read once per column pair) hits L2; B is streamed from DRAM exactly once.
#ifndef INNER_SWIGLU_PROJ_KERNEL_H
#define INNER_SWIGLU_PROJ_KERNEL_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir)
#include "./inner_swi_glu_proj_tiling_data.h"

using namespace AscendC;  // NOLINT(build/namespaces)

namespace InnerSwiGLUProj {
constexpr uint32_t kFrac = 16;
constexpr uint32_t kFracElems = kFrac * kFrac;

class InnerSwiGLUProjKernel {
 public:
  __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y,
                              const inner_swiglu_proj_tiling::InnerSwiGLUProjTilingData *__restrict t, TPipe *pipe) {
    blockIdx_ = GetBlockIdx();
    LoadTiling(t);
    if (coreNum_ == 0U) {
      coreNum_ = 1U;
    }
    if (!HasValidDims()) {
      return;
    }
    // Contract guards (tiling already rejects these; repeating them on device turns a
    // silent wrong-fractal read into a no-op).
    if (!ContractValid()) {
      trap_ = true;
      return;
    }
    DeriveShape();
    NormalizeBRegions();
    NormalizeASlots();
    BindGlobalBuffers(x1, x2, y);
    InitBuffers(pipe);
    InitEvents(pipe);
  }

  __aicore__ inline void Process() {
    if (trap_ || m_ == 0U || k_ == 0U || n_ == 0U || blockIdx_ >= coreNum_) {
      return;
    }
    // B-stationary: each core owns whole gate|up column pairs and sweeps every M tile.
    for (uint32_t col = blockIdx_; col < nTiles_; col += coreNum_) {
      if (dblB_ && col != blockIdx_) {
        // The previous column prefetched this column's resident B into the other region.
        curB_ ^= 1U;
        bFilled_ = true;
        Sync<HardEvent::MTE2_MTE1>();
      }
      for (uint32_t mi = 0; mi < mTiles_; ++mi) {
        ProcessTile(col, mi);
      }
    }
    Finish();
  }

 private:
  __aicore__ inline void LoadTiling(const inner_swiglu_proj_tiling::InnerSwiGLUProjTilingData *__restrict t) {
    m_ = t->m;
    k_ = t->k;
    n_ = t->n;
    baseM_ = t->baseM;
    baseN_ = t->baseN;
    kL1_ = t->kL1;
    mTiles_ = t->mTiles;
    nTiles_ = t->nTiles;
    coreNum_ = t->coreNum;
    dblB_ = (t->dblB != 0U);
    bRes_ = t->bResChunks;
    bTail_ = t->bTailChunks;
    aSlots_ = t->aSlots;
  }

  __aicore__ inline bool HasValidDims() const {
    return m_ != 0U && k_ != 0U && n_ != 0U && baseM_ != 0U && baseN_ != 0U && kL1_ != 0U;
  }

  __aicore__ inline bool ContractValid() const {
    return (m_ % kFrac) == 0U && (k_ % kFrac) == 0U && (n_ % kFrac) == 0U && (k_ % kL1_) == 0U && (m_ % baseM_) == 0U &&
           (n_ % baseN_) == 0U && (baseN_ % 32U) == 0U;
  }

  __aicore__ inline void DeriveShape() {
    m1_ = baseM_ / kFrac;    // M fractals of one tile
    nl1_ = baseN_ / kFrac;   // n-fractals of one gate half (the up half follows)
    nf_ = 2U * nl1_;         // n-fractals of one Mmad (gate 0..nl1-1, up nl1..nf-1)
    halfN_ = nl1_ / 2U;      // n-fractals per epilogue pass (nl1 is even, baseN % 32)
    kf_ = kL1_ / kFrac;      // k-fractals per chunk
    kfAll_ = k_ / kFrac;     // k-fractals of the whole K
    mFracAll_ = m_ / kFrac;  // M fractals of the whole M
    nChunk_ = k_ / kL1_;
    elemsH_ = halfN_ * m1_ * kFracElems;
    chunkElems_ = nf_ * kL1_ * kFrac;  // half elements of one B chunk box (32768 bytes)
  }

  __aicore__ inline void NormalizeBRegions() {
    if (bRes_ == 0U) {
      bRes_ = nChunk_;
    }
    if (bRes_ + bTail_ != nChunk_ || bRes_ == 0U) {  // tiling/kernel mismatch -> safe path
      bRes_ = nChunk_;
      bTail_ = 0U;
      dblB_ = false;
    }
    bStride_ = bRes_ * kf_;   // k-frac stride between two n-fractals inside a B region
    tStride_ = bTail_ * kf_;  // k-frac stride inside the per-tile tail slot
  }

  __aicore__ inline void NormalizeASlots() {
    if (aSlots_ == 0U) {
      aSlots_ = 4U;
    }
    if (aSlots_ > nChunk_) {
      aSlots_ = nChunk_;
    }
    if (aSlots_ > 4U) {
      aSlots_ = 4U;
    }
    // Slot index = ci & aMask_, so the depth must be a power of two (1, 2 or 4).
    while ((aSlots_ & (aSlots_ - 1U)) != 0U) {
      --aSlots_;
    }
    if (aSlots_ == 0U) {
      aSlots_ = 1U;
    }
    aMask_ = aSlots_ - 1U;
  }

  __aicore__ inline void BindGlobalBuffers(GM_ADDR x1, GM_ADDR x2, GM_ADDR y) {
    x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x1), 1ULL << 31);
    x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x2), 1ULL << 31);
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y), 1ULL << 31);
  }

  __aicore__ inline void InitBuffers(TPipe *pipe) {
    // L1: aSlots A chunk slots + one or two resident B regions + the optional tail slot.
    pipe->InitBuffer(a1Buf_, aSlots_ * kL1_ * baseM_ * sizeof(half));
    pipe->InitBuffer(b1Buf_, bRes_ * chunkElems_ * sizeof(half));
    if (dblB_) {
      pipe->InitBuffer(b1Buf2_, bRes_ * chunkElems_ * sizeof(half));
    } else {
      pipe->InitBuffer(b1Buf2_, 32U);  // placeholder (TBuf requires a non-zero allocation)
    }
    if (bTail_ > 0U) {
      pipe->InitBuffer(bTailBuf_, bTail_ * chunkElems_ * sizeof(half));
    } else {
      pipe->InitBuffer(bTailBuf_, 32U);
    }
    // L0A / L0B ping-pong: 2 * (kL1 x baseM) half and 2 * (kL1 x 2*baseN) half.
    pipe->InitBuffer(a2Buf_, kL1_ * baseM_ * sizeof(half));
    pipe->InitBuffer(a2Buf2_, kL1_ * baseM_ * sizeof(half));
    pipe->InitBuffer(b2Buf_, chunkElems_ * sizeof(half));
    pipe->InitBuffer(b2Buf2_, chunkElems_ * sizeof(half));
    // L0C: two baseM x 2*baseN fp32 accumulators (ping-pong halves).
    pipe->InitBuffer(cBuf_, 2U * baseM_ * nf_ * kFrac * sizeof(float));
    // UB: gate/up for both epilogue halves are staged at once; yh has one buffer per half.
    pipe->InitBuffer(wfBuf_, 2U * elemsH_ * sizeof(float));
    pipe->InitBuffer(ufBuf_, 2U * elemsH_ * sizeof(float));
    pipe->InitBuffer(sfBuf_, elemsH_ * sizeof(float));
    pipe->InitBuffer(ghBuf_, elemsH_ * sizeof(half));
    pipe->InitBuffer(uhBuf_, elemsH_ * sizeof(half));
    pipe->InitBuffer(yhBuf_, 2U * elemsH_ * sizeof(half));
  }

  __aicore__ inline void InitEvents(TPipe *pipe) {
    for (uint32_t i = 0; i < 4U; ++i) {
      evIn_[i] = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_MTE1>());
    }
    evM_[0] = static_cast<event_t>(pipe->AllocEventID<HardEvent::M_MTE1>());
    evM_[1] = static_cast<event_t>(pipe->AllocEventID<HardEvent::M_MTE1>());
    evTail_ = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_MTE1>());
    // Seed the L0 release tokens: the first tile's drain wait must pass without an Mmad.
    SetFlag<HardEvent::M_MTE1>(evM_[0]);
    SetFlag<HardEvent::M_MTE1>(evM_[1]);
  }

  template <HardEvent e>
  __aicore__ inline void Sync() {
    const event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(e));
    SetFlag<e>(ev);
    WaitFlag<e>(ev);
  }

  __aicore__ inline LocalTensor<half> L1A(uint32_t slot) {
    return a1Buf_.Get<half>()[static_cast<uint32_t>(slot) * (kL1_ * baseM_)];
  }
  __aicore__ inline LocalTensor<half> L0A(uint32_t slot) {
    return (slot & 1U) != 0U ? a2Buf2_.Get<half>() : a2Buf_.Get<half>();
  }
  __aicore__ inline LocalTensor<half> L0B(uint32_t slot) {
    return (slot & 1U) != 0U ? b2Buf2_.Get<half>() : b2Buf_.Get<half>();
  }
  __aicore__ inline LocalTensor<half> BRegion(uint32_t idx) {
    return (idx & 1U) != 0U ? b1Buf2_.Get<half>() : b1Buf_.Get<half>();
  }

  // Gate/up GM bases (element offsets in the NZ weight): gate n-fractals start at
  // col*nl1, up n-fractals at n/16 + col*nl1.
  __aicore__ inline uint64_t GateBase(uint32_t col) const {
    return static_cast<uint64_t>(col) * nl1_ * kfAll_ * kFracElems;
  }
  __aicore__ inline uint64_t UpBase(uint32_t col) const {
    return (static_cast<uint64_t>(n_ / kFrac) + static_cast<uint64_t>(col) * nl1_) * kfAll_ * kFracElems;
  }

  // A chunk ci (kL1 x baseM) of the current M tile -> the given L1 slot.
  // NZ layout stays [k-frac][m1][16][16]; srcStride skips the other M fractals.
  __aicore__ inline void CopyChunkA(uint32_t ci, uint32_t slot, uint32_t mLo) {
    LocalTensor<half> aL1 = L1A(slot);
    DataCopyParams pa;
    pa.blockCount = static_cast<uint16_t>(kf_);
    pa.blockLen = static_cast<uint16_t>(m1_ * kFrac);  // 32B units: m1 fractals per k-frac
    pa.srcStride = static_cast<uint16_t>((mFracAll_ - m1_) * kFrac);
    pa.dstStride = 0;
    const uint32_t k0Frac = ci * kf_;
    const uint64_t aBase =
      static_cast<uint64_t>(k0Frac) * mFracAll_ * kFracElems + static_cast<uint64_t>(mLo / kFrac) * kFracElems;
    DataCopy(aL1, x1Gm_[aBase], pa);
  }

  // Chunk box ci of the gate|up column -> B region `region`.
  // L1 layout: [n-frac 0..nf-1][k-frac box][16][16], n-frac stride = bStride_ k-fractals.
  __aicore__ inline void FillBChunk(uint32_t ci, uint32_t col, uint32_t region) {
    LocalTensor<half> dst = BRegion(region);
    const uint32_t k0 = ci * kf_;
    const uint32_t k0Elems = k0 * kFracElems;
    DataCopyParams pb;
    pb.blockCount = static_cast<uint16_t>(nl1_);
    pb.blockLen = static_cast<uint16_t>(kf_ * kFrac);  // 32B units: kf fractals per n-frac
    pb.srcStride = static_cast<uint16_t>((kfAll_ - kf_) * kFrac);
    pb.dstStride = static_cast<uint16_t>((bStride_ - kf_) * kFrac);
    DataCopy(dst[k0Elems], x2Gm_[GateBase(col) + k0Elems], pb);
    DataCopy(dst[static_cast<uint32_t>(nl1_ * bStride_) * kFracElems + k0Elems], x2Gm_[UpBase(col) + k0Elems], pb);
  }

  // The bTail_ chunk boxes that are not resident -> the per-tile tail slot (same layout).
  __aicore__ inline void LoadTail(uint32_t col) {
    LocalTensor<half> dst = bTailBuf_.Get<half>();
    DataCopyParams pb;
    pb.blockCount = static_cast<uint16_t>(nl1_);
    pb.blockLen = static_cast<uint16_t>(kf_ * kFrac);
    pb.srcStride = static_cast<uint16_t>((kfAll_ - kf_) * kFrac);
    pb.dstStride = static_cast<uint16_t>((tStride_ - kf_) * kFrac);
    for (uint32_t tt = 0; tt < bTail_; ++tt) {
      const uint32_t ct = bRes_ + tt;  // chunk index in the column
      const uint32_t t0 = tt * kf_;
      const uint32_t t0Elems = t0 * kFracElems;
      const uint32_t s0Elems = ct * kf_ * kFracElems;
      DataCopy(dst[t0Elems], x2Gm_[GateBase(col) + s0Elems], pb);
      DataCopy(dst[static_cast<uint32_t>(nl1_ * tStride_) * kFracElems + t0Elems], x2Gm_[UpBase(col) + s0Elems], pb);
    }
  }

  // L1 -> L0A[m][k]. aL1 is the compact [kf][m1] chunk (MTE1 path).
  __aicore__ inline void LoadL0A(const LocalTensor<half> &aL1, const LocalTensor<half> &a2) {
    LoadData2DParams lda;
    lda.startIndex = 0;
    lda.repeatTimes = static_cast<uint8_t>(m1_);
    lda.srcStride = 1;
    lda.dstGap = static_cast<uint16_t>(kf_ - 1U);
    lda.ifTranspose = false;
    for (uint32_t kk = 0; kk < kf_; ++kk) {
      LoadData(a2[kk * kFracElems], aL1[kk * m1_ * kFracElems], lda);
    }
  }

  // L1 -> L0B[k][n] for one K chunk of the fused nf-n-fractal column pair.
  __aicore__ inline void LoadL0B(const LocalTensor<half> &b2, uint32_t ci) {
    const bool tail = (bTail_ > 0U) && (ci >= bRes_);
    LocalTensor<half> src = tail ? bTailBuf_.Get<half>() : BRegion(curB_);
    const uint32_t stride = tail ? tStride_ : bStride_;
    const uint32_t koff = tail ? ((ci - bRes_) * kf_) : (ci * kf_);
    LoadData2DParams ldb;
    ldb.startIndex = 0;
    ldb.repeatTimes = static_cast<uint8_t>(nf_);  // nf contiguous n-fractals -> one Mmad n=2*baseN
    ldb.srcStride = static_cast<uint16_t>(stride);
    ldb.dstGap = 0;
    ldb.ifTranspose = true;
    for (uint32_t kk = 0; kk < kf_; ++kk) {
      LoadData(b2[kk * nf_ * kFracElems], src[(koff + kk) * kFracElems], ldb);
    }
  }

  // Pending L0C half -> UB: gate block (nl1 n-fractals) then up block, in [n][m] fractal
  // order (which is also the NZ output order).
  __aicore__ inline void DrainC() {
    LocalTensor<float> cb = cBuf_.Get<float>()[static_cast<uint32_t>(pnHalf_) * (baseM_ * nf_ * kFrac)];
    DataCopyParams cp;
    cp.blockCount = static_cast<uint16_t>(nl1_);
    cp.blockLen = static_cast<uint16_t>(m1_);
    cp.srcStride = 0;
    cp.dstStride = 0;
    DataCopyEnhancedParams ep;
    ep.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(wfBuf_.Get<float>(), cb, cp, ep);
    DataCopy(ufBuf_.Get<float>(), cb[static_cast<uint32_t>(nl1_) * m1_ * kFracElems], cp, ep);
  }

  // Vector chain of the tile drained above.  Exactly the validated v1 op order; the two
  // halves are issued back-to-back (same V pipe, so program order is enough) and each writes
  // its own yh buffer, so the GM stores can be issued together after one V_MTE3 wait.
  __aicore__ inline void VectorChain() {
    LocalTensor<float> wfAll = wfBuf_.Get<float>();
    LocalTensor<float> ufAll = ufBuf_.Get<float>();
    LocalTensor<float> sf = sfBuf_.Get<float>();
    LocalTensor<half> gh = ghBuf_.Get<half>();
    LocalTensor<half> uh = uhBuf_.Get<half>();
    LocalTensor<half> yhAll = yhBuf_.Get<half>();
    for (uint32_t h = 0; h < 2U; ++h) {
      LocalTensor<float> wf = wfAll[h * elemsH_];
      LocalTensor<float> uf = ufAll[h * elemsH_];
      LocalTensor<half> yh = yhAll[h * elemsH_];
      Cast(gh, wf, RoundMode::CAST_NONE, elemsH_);  // gate fp16
      Cast(uh, uf, RoundMode::CAST_NONE, elemsH_);  // up fp16
      Cast(sf, gh, RoundMode::CAST_NONE, elemsH_);  // gate fp32 (rounded input)
      Muls(wf, sf, -1.0f, elemsH_);
      Exp(wf, wf, elemsH_);
      Adds(wf, wf, 1.0f, elemsH_);
      Reciprocal(wf, wf, elemsH_);                  // sigmoid
      Mul(uf, wf, sf, elemsH_);                     // silu(gate)
      Cast(sf, uh, RoundMode::CAST_NONE, elemsH_);  // up fp32 (rounded input)
      Mul(wf, uf, sf, elemsH_);                     // silu * up
      Cast(yh, wf, RoundMode::CAST_NONE, elemsH_);  // terminal fp16 rounding
    }
  }

  // Issue the deferred epilogue of the pending tile.  Runs while the current tile's Mmads
  // are in flight: only the MTE2 pipes are touched until the caller's V_MTE3 wait.
  __aicore__ inline void FlushIssue() {
    // The pending tile's Cube->L0C writes were already ordered against V and MTE2 by the
    // M_V / M_MTE2 barriers at the top of this tile (the Mmad queue is drained there), so the
    // drain below needs no additional Cube-side barrier.
    // UB consumers of the previous epilogue must be done: V read wf/uf/sf/gh/uh, MTE3 read yh.
    Sync<HardEvent::V_MTE2>();
    Sync<HardEvent::MTE3_V>();
    DrainC();
    // L0C read (MTE2) finished before the cube may write this half again (two tiles later);
    // and the vector chain must see the drained data.
    Sync<HardEvent::MTE2_M>();
    Sync<HardEvent::MTE2_V>();
    VectorChain();
  }

  // UB (NZ fp16) -> GM (NZ).  One 2D copy per epilogue half; the M fractals of one
  // n-fractal are contiguous in both.
  __aicore__ inline void StoreY() {
    const uint64_t outBase = (static_cast<uint64_t>(pnNlo_ / kFrac) * mFracAll_ + (pnMlo_ / kFrac)) * kFracElems;
    DataCopyParams gout;
    gout.blockCount = static_cast<uint16_t>(halfN_);
    gout.blockLen = static_cast<uint16_t>(m1_ * kFrac);  // 32B units: m1 fractals per n-fractal
    gout.srcStride = 0;
    gout.dstStride = static_cast<uint16_t>((mFracAll_ - m1_) * kFrac);
    LocalTensor<half> yhAll = yhBuf_.Get<half>();
    for (uint32_t h = 0; h < 2U; ++h) {
      const uint64_t off = outBase + static_cast<uint64_t>(h * halfN_) * mFracAll_ * kFracElems;
      DataCopy(yGm_[off], yhAll[h * elemsH_], gout);
    }
  }

  // One B-stationary step: prepare the column, wait for the previous tile's cube, prefetch
  // A/B, stream the K chunks, then drain the previous tile's deferred epilogue.
  __aicore__ inline void ProcessTile(uint32_t col, uint32_t mi) {
    const uint32_t cHalf = cFlip_;
    cFlip_ ^= 1U;
    const uint32_t mLo = mi * baseM_;
    const uint32_t nLo = col * baseN_;
    const bool firstOfCol = PrepareColumn(col);
    WaitCubeIdle();
    Prologue(col, mLo);
    PrefetchNextB(col, mi, firstOfCol);
    bool flushed = false;
    for (uint32_t ci = 0; ci < nChunk_; ++ci) {
      RunChunk(ci, col, mLo, cHalf, flushed);
    }
    DrainPending(flushed);

    // The resident B of this column is complete after its first tile (the fill copies were
    // consumed by this tile's L0 loads).  Later tiles of the column must not refill it.
    bFilled_ = true;

    // The current tile's C stays in L0C until the next tile's FlushIssue.
    pending_ = true;
    pnHalf_ = cHalf;
    pnMlo_ = mLo;
    pnNlo_ = nLo;
  }

  __aicore__ inline bool PrepareColumn(uint32_t col) {
    const bool firstOfCol = (col != bKey_);
    if (firstOfCol) {
      bKey_ = col;
      bPf_ = 0U;                               // restart the next-column prefetch cursor
      bFilled_ = dblB_ && (col != blockIdx_);  // a prefetched column needs no fill
      if (!dblB_) {
        curB_ = 0U;
      }
    }
    return firstOfCol;
  }

  // ---- previous tile's cube finished: both L0 slots are free again ----
  __aicore__ inline void WaitCubeIdle() {
    WaitFlag<HardEvent::M_MTE1>(evM_[0]);
    WaitFlag<HardEvent::M_MTE1>(evM_[1]);
    SetFlag<HardEvent::M_MTE1>(evM_[0]);
    SetFlag<HardEvent::M_MTE1>(evM_[1]);
    // The Mmad queue is drained here, so these two Cube-side barriers are free: they publish
    // the previous tile's L0C writes to V and MTE2 before this tile's deferred drain (ci==2).
    Sync<HardEvent::M_V>();
    Sync<HardEvent::M_MTE2>();
  }

  // ---- prologue: A chunks 0..aSlots-1 (+ B fill on the first tile of a column) ----
  // A goes first on the MTE2 queue: it is what the first Mmad of this tile waits on.
  __aicore__ inline void Prologue(uint32_t col, uint32_t mLo) {
    const uint32_t nPre = (aSlots_ < nChunk_) ? aSlots_ : nChunk_;
    for (uint32_t i = 0; i < nPre; ++i) {
      CopyChunkA(i, i, mLo);
      if (!bFilled_ && i < bRes_) {
        FillBChunk(i, col, curB_);
      }
      SetFlag<HardEvent::MTE2_MTE1>(evIn_[i]);
    }
  }

  // ---- dblB: stream the NEXT column's resident B into the other region ----
  // Two chunk boxes per tile over tiles 1..; ~32 KB/tile/core of DRAM, far below the
  // cube period, so the per-column cold burst is gone.
  __aicore__ inline void PrefetchNextB(uint32_t col, uint32_t mi, bool firstOfCol) {
    if (dblB_ && !firstOfCol && (mi >= 1U) && (col + coreNum_ < nTiles_)) {
      const uint32_t ncol = col + coreNum_;
      for (uint32_t t = 0; t < 2U && bPf_ < bRes_; ++t, ++bPf_) {
        FillBChunk(bPf_, ncol, curB_ ^ 1U);
      }
    }
  }

  __aicore__ inline void RunChunk(uint32_t ci, uint32_t col, uint32_t mLo, uint32_t cHalf, bool &flushed) {
    const uint32_t s = ci & aMask_;
    const uint32_t p = ci & 1U;
    const uint32_t flushAt = (nChunk_ > 2U) ? 2U : 0U;

    // Deferred epilogue of the previous tile: issued early enough that the vector pipe
    // starts at ~1 us into this tile, but after two Mmads are queued so the cube never
    // starves on the scalar.
    if (!flushed && pending_ && ci == flushAt) {
      FlushIssue();
      flushed = true;
    }
    // dblB: the per-tile tail boxes are issued *after* the drain on the MTE2 queue (they are
    // not needed until chunk bRes_), so they never delay the epilogue's L0C->UB copy.
    if (bTail_ > 0U && ci == flushAt) {
      LoadTail(col);
      SetFlag<HardEvent::MTE2_MTE1>(evTail_);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(evIn_[s]);  // L1 A slot (and B fill, if any) landed
    WaitFlag<HardEvent::M_MTE1>(evM_[p]);      // L0[p] released by the Mmad two chunks ago
    if (bTail_ > 0U && ci == bRes_) {
      WaitFlag<HardEvent::MTE2_MTE1>(evTail_);  // per-tile tail boxes landed
    }
    LoadL0A(L1A(s), L0A(p));
    LoadL0B(L0B(p), ci);
    Sync<HardEvent::MTE1_M>();

    MmadParams mp;
    mp.m = static_cast<uint16_t>(baseM_);
    mp.n = static_cast<uint16_t>(nf_ * kFrac);  // 2*baseN (gate | up)
    mp.k = static_cast<uint16_t>(kL1_);
    mp.cmatrixInitVal = (ci == 0U);
    mp.isBias = false;
    mp.unitFlag = 0;
    Mmad(cBuf_.Get<float>()[static_cast<uint32_t>(cHalf) * (baseM_ * nf_ * kFrac)], L0A(p), L0B(p), mp);
    SetFlag<HardEvent::M_MTE1>(evM_[p]);  // release L0[p]
    Sync<HardEvent::MTE1_MTE2>();         // MTE1 finished reading L1 slots -> they may be refilled

    if (ci + aSlots_ < nChunk_) {
      CopyChunkA(ci + aSlots_, s, mLo);
      if (!bFilled_ && (ci + aSlots_) < bRes_) {
        FillBChunk(ci + aSlots_, col, curB_);
      }
      SetFlag<HardEvent::MTE2_MTE1>(evIn_[s]);
    }
  }

  __aicore__ inline void DrainPending(bool flushed) {
    if (!flushed && pending_) {  // nChunk <= 2 fallback
      FlushIssue();
    }
    if (pending_) {
      Sync<HardEvent::V_MTE3>();  // vector chain done -> yh is complete
      StoreY();
      Sync<HardEvent::MTE3_V>();  // GM store read yh -> the next chain may rewrite it
      pending_ = false;
    }
  }

  // Nothing left to hide the last tile's epilogue behind.
  __aicore__ inline void Finish() {
    WaitFlag<HardEvent::M_MTE1>(evM_[0]);
    WaitFlag<HardEvent::M_MTE1>(evM_[1]);
    if (pending_) {
      Sync<HardEvent::M_V>();  // same Cube->V/MTE2 publication as the per-tile top barrier
      Sync<HardEvent::M_MTE2>();
      FlushIssue();
      Sync<HardEvent::V_MTE3>();
      StoreY();
      Sync<HardEvent::MTE3_V>();
      pending_ = false;
    }
  }

  bool trap_ = false;
  uint32_t blockIdx_ = 0;
  uint32_t m_ = 0;
  uint32_t k_ = 0;
  uint32_t n_ = 0;
  uint32_t baseM_ = 0;
  uint32_t baseN_ = 0;
  uint32_t kL1_ = 0;
  uint32_t mTiles_ = 0;
  uint32_t nTiles_ = 0;
  uint32_t coreNum_ = 1;
  uint32_t m1_ = 0;
  uint32_t nl1_ = 0;
  uint32_t nf_ = 0;
  uint32_t halfN_ = 0;
  uint32_t kf_ = 0;
  uint32_t kfAll_ = 0;
  uint32_t mFracAll_ = 0;
  uint32_t nChunk_ = 0;
  uint32_t elemsH_ = 0;
  uint32_t chunkElems_ = 0;
  uint32_t bRes_ = 0;
  uint32_t bTail_ = 0;
  uint32_t bStride_ = 0;
  uint32_t tStride_ = 0;
  uint32_t aSlots_ = 0;
  uint32_t aMask_ = 0;
  bool dblB_ = false;
  bool bFilled_ = false;         // the active resident B region holds this column's whole-K B
  uint32_t curB_ = 0;            // active resident B region (0/1)
  uint32_t bPf_ = 0;             // next-column prefetch cursor (chunk boxes issued)
  uint32_t bKey_ = 0xFFFFFFFFU;  // column currently resident in L1
  uint32_t cFlip_ = 0;           // L0C half selection, flipped once per tile
  bool pending_ = false;         // an L0C half holds a C tile not yet drained
  uint32_t pnHalf_ = 0;
  uint32_t pnMlo_ = 0;
  uint32_t pnNlo_ = 0;
  event_t evIn_[4]{};  // MTE2 -> MTE1, one per L1 A slot
  event_t evM_[2]{};   // M -> MTE1, one per L0 slot
  event_t evTail_{};   // MTE2 -> MTE1, per-tile tail boxes

  GlobalTensor<half> x1Gm_;
  GlobalTensor<half> x2Gm_;
  GlobalTensor<half> yGm_;

  TBuf<TPosition::A1> a1Buf_;
  TBuf<TPosition::B1> b1Buf_;
  TBuf<TPosition::B1> b1Buf2_;
  TBuf<TPosition::B1> bTailBuf_;
  TBuf<TPosition::A2> a2Buf_;
  TBuf<TPosition::A2> a2Buf2_;
  TBuf<TPosition::B2> b2Buf_;
  TBuf<TPosition::B2> b2Buf2_;
  TBuf<TPosition::CO1> cBuf_;
  TBuf<TPosition::VECCALC> wfBuf_;
  TBuf<TPosition::VECCALC> ufBuf_;
  TBuf<TPosition::VECCALC> sfBuf_;
  TBuf<TPosition::VECCALC> ghBuf_;
  TBuf<TPosition::VECCALC> uhBuf_;
  TBuf<TPosition::VECCALC> yhBuf_;
};

}  // namespace InnerSwiGLUProj

#endif  // INNER_SWIGLU_PROJ_KERNEL_H
