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
 * ============================================================================
 */
// 2x2 output blocking with a deep L1 slab prefetch of A and B.
//
// Why: with the plain per-chunk prefetch (kL1 = 64) one GM->L1 copy of B is 16 blocks of
// kf*16*32B = 2 KB each, spread over the whole K row of the B column. On the MTE2 pipe that
// pattern runs at roughly half the per-core rate of a 4 KB-burst copy, and the 2x2 tile size is
// fixed by L0C (256 KB = 256x256 fp32), so the burst cannot grow by changing the tile. Instead the
// K depth of one prefetch is raised to bSlabK (4x kL1 here): one slab holds 4 K chunks of A and B,
// the two 2 KB blocks become 8 KB blocks, and the per-chunk L0 fill / Mmad cadence is unchanged.
// L1 has room: one slab pair is 2*slabK*(tileM+tileN)*2B = 512 KB at slabK = 256, tile 256x256.
//
// Correctness: bSlabK divides K exactly (host contract), so every K chunk is full and the slab
// always ends on a chunk boundary; no tail path is needed on this route.
//   L1 A slot: [k-fractal][m-fractal][16][16] of the tile's 256 rows, bSlabKf k-fractals deep
//   L1 B slot: [n-fractal][k-fractal][16][16] of the tile's 256 columns, bSlabKf k-fractals deep
// Slot s is released only after the per-chunk Sync<MTE1_MTE2> of its last chunk, so overwriting
// slot s-1 while slot s is consumed is safe (same argument as the per-chunk ping-pong).
// Included from inner_batch_matmul_kernel.h after the class declaration (not standalone).
#ifndef INNER_BATCH_MATMUL_SWIGLU_KERNEL_SLAB_H_
#define INNER_BATCH_MATMUL_SWIGLU_KERNEL_SLAB_H_

namespace InnerBatchMatMulSwiGLU {

// GM -> L1 copy of slab s of A and B into slot `slot` (0/1). One DataCopy per operand: the slab of
// the tile's rows (A) / columns (B) is a strided walk over bSlabKf k-fractals.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2SlabLoad(uint32_t s, uint32_t slot, const Tile2Tile &t) {
  const uint32_t m1All = p_->m / kFractalDim;
  const uint32_t kfAll = p_->k / kFractalDim;
  const uint32_t k0Frac = s * bSlabKf_;  // absolute k-fractal index of the slab start
  DataCopyParams pa;
  pa.blockCount = static_cast<uint16_t>(bSlabKf_);
  pa.blockLen = static_cast<uint16_t>(t.m1 * kFractalDim);             // m1 fractals per k-fractal
  pa.srcStride = static_cast<uint16_t>((m1All - t.m1) * kFractalDim);  // skip the other m-fractals
  pa.dstStride = 0;
  const uint64_t aOff = t.aBase0 + static_cast<uint64_t>(k0Frac) * m1All * kFractalElems;
  DataCopy(L1A(slot), aGm_[aOff], pa);

  DataCopyParams pb;
  pb.blockCount = static_cast<uint16_t>(t.n1);
  pb.blockLen = static_cast<uint16_t>(bSlabKf_ * kFractalDim);  // bSlabKf k-fractals, contiguous
  pb.srcStride = static_cast<uint16_t>((kfAll - bSlabKf_) * kFractalDim);
  pb.dstStride = 0;
  const uint64_t bOff = t.bBase0 + static_cast<uint64_t>(k0Frac) * kFractalElems;
  DataCopy(L1B(slot), bGm_[bOff], pb);
}

// Cross-tile slab prefetch: the GM->L1 copy of slab 0 of `nextTileIdx`, using the same geometry the
// next ProcessTile2Slab will build (so the L1 layout matches exactly, tails included).
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2SlabLoadNextTile(uint32_t nextTileIdx, uint32_t slot) {
  const uint32_t mTiles = p_->mTiles;
  const uint32_t nTiles = p_->nTiles;
  const uint32_t nmi = nextTileIdx % mTiles;
  const uint32_t nni = (nextTileIdx / mTiles) % nTiles;
  const uint32_t nBatch = nextTileIdx / (mTiles * nTiles);
  const uint32_t nmLo = nmi * tileM_;
  const uint32_t nnLo = nni * tileN_;
  const uint32_t nmRows = (p_->m - nmLo) < tileM_ ? (p_->m - nmLo) : tileM_;
  const uint32_t nnCols = (p_->n - nnLo) < tileN_ ? (p_->n - nnLo) : tileN_;
  uint64_t nOffA = 0;
  uint64_t nOffB = 0;
  uint64_t nOffC = 0;
  ComputeOffsets(nBatch, nOffA, nOffB, nOffC);
  Tile2Tile nt;
  nt.m1 = (nmRows + kFractalDim - 1) / kFractalDim;
  nt.n1 = (nnCols + kFractalDim - 1) / kFractalDim;
  nt.aBase0 = nOffA + (static_cast<uint64_t>(nmLo) / kFractalDim) * kFractalElems;
  nt.bBase0 = nOffB + (static_cast<uint64_t>(nnLo) / kFractalDim) * (p_->k / kFractalDim) * kFractalElems;
  Tile2SlabLoad(0, slot, nt);
}

// L0A[m][k] / L0B[k][n] fill of chunk ci out of the current slab (offsets are slab-relative).
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2LoadL0Slab(uint32_t inSlab, uint32_t slot, uint32_t p,
                                                                     const Tile2Tile &t) {
  LocalTensor<half> a2 = L0A(p);
  LocalTensor<half> b2 = L0B(p);
  LocalTensor<half> aL1 = L1A(slot);
  LocalTensor<half> bL1 = L1B(slot);
  const uint32_t kOff = inSlab * t.kfFull;  // k-fractal offset of this chunk inside the slab
  for (uint32_t kk = 0; kk < t.kfFull; ++kk) {
    LoadData(a2[kk * kFractalElems], aL1[(kOff + kk) * t.m1 * kFractalElems], t.ldaFull);
  }
  LoadData2DParams ldb = t.ldbFull;
  // Every n-fractal of the slab is bSlabKf k-fractals apart (not kfFull).
  ldb.srcStride = static_cast<uint16_t>(bSlabKf_);
  for (uint32_t kk = 0; kk < t.kfFull; ++kk) {
    LoadData(b2[kk * t.n1 * kFractalElems], bL1[(kOff + kk) * kFractalElems], ldb);
  }
}

__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2SlabLookahead(uint32_t s, uint32_t baseSlot, uint32_t slots,
                                                                        uint32_t look, const Tile2Tile &t,
                                                                        const Tile2Tile &nt, bool hasNext,
                                                                        uint32_t &nextPref) {
  const uint32_t g = s + look;
  if (g < nSlab_) {
    const uint32_t gslot = (baseSlot + g) % slots;
    Tile2SlabLoad(g, gslot, t);
    SetFlag<HardEvent::MTE2_MTE1>(evInS_[gslot]);
  } else if (hasNext) {
    const uint32_t ns = g - nSlab_;
    if (ns < nSlab_) {
      const uint32_t gslot = (baseSlot + g) % slots;
      Tile2SlabLoad(ns, gslot, nt);
      SetFlag<HardEvent::MTE2_MTE1>(evInS_[gslot]);
      nextPref = ns + 1U;
    }
  }
}

// Slab variant of ProcessTile2: identical prologue / epilogue, the K loop is driven by slabs.
// The slab ring has `slabSlots_` slots (2, or 3 on the no-bias route) and keeps `look = slots-1`
// slabs issued ahead of consumption; the lookahead naturally continues into the next tile during
// the last `look` slabs of the current tile.
// #lizard forgives
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::ProcessTile2Slab(uint32_t tileIdx, uint32_t nextTileIdx,
                                                                      bool hasNext) {
  const uint32_t mTiles = p_->mTiles;
  const uint32_t nTiles = p_->nTiles;
  const uint32_t mi = tileIdx % mTiles;
  const uint32_t ni = (tileIdx / mTiles) % nTiles;
  const uint32_t batchIdx = tileIdx / (mTiles * nTiles);
  Tile2Tile t;
  t.mLo = mi * tileM_;
  t.nLo = ni * tileN_;
  const uint32_t mRows = (p_->m - t.mLo) < tileM_ ? (p_->m - t.mLo) : tileM_;
  t.nCols = (p_->n - t.nLo) < tileN_ ? (p_->n - t.nLo) : tileN_;
  t.m1 = (mRows + kFractalDim - 1) / kFractalDim;
  t.n1 = (t.nCols + kFractalDim - 1) / kFractalDim;
  t.m1sub = p_->baseM / kFractalDim;
  t.n1sub = p_->baseN / kFractalDim;
  t.qm = (t.m1 + t.m1sub - 1) / t.m1sub;
  t.qn = (t.n1 + t.n1sub - 1) / t.n1sub;
  t.nChunk = (p_->k + kL1_ - 1) / kL1_;

  ComputeOffsets(batchIdx, t.offA, t.offB, t.offC);
  const uint64_t biasOff = (p_->biasMode != 0) ? ComputeBiasOffset(batchIdx) : 0;
  LocalTensor<float> c1 = c1Buf_.Get<float>();

  Tile2Prepare(t, biasOff, batchIdx, ni);

  const uint32_t kAll = p_->k;
  const uint32_t kL1 = kL1_;
  t.kfFull = kL1 / kFractalDim;  // k-fractals of one chunk
  t.nChunkFull = kAll / kL1;
  t.aBase0 = t.offA + (static_cast<uint64_t>(t.mLo) / kFractalDim) * kFractalElems;
  t.bBase0 = t.offB + (static_cast<uint64_t>(t.nLo) / kFractalDim) * (kAll / kFractalDim) * kFractalElems;
  t.aStepElems = static_cast<uint64_t>(kL1) * p_->m;
  t.bStepElems = static_cast<uint64_t>(kL1) * kFractalDim;
  t.ldaFull.startIndex = 0;  // A: L1[k][m] -> L0A[m][k]
  t.ldaFull.repeatTimes = static_cast<uint8_t>(t.m1);
  t.ldaFull.srcStride = 1;
  t.ldaFull.dstGap = static_cast<uint16_t>(t.kfFull - 1);
  t.ldaFull.ifTranspose = false;
  t.ldbFull.startIndex = 0;  // B: L1[n][k] -> L0B[k][n] (transposed load, slab stride patched in)
  t.ldbFull.repeatTimes = static_cast<uint8_t>(t.n1);
  t.ldbFull.srcStride = static_cast<uint16_t>(bSlabKf_);
  t.ldbFull.dstGap = 0;
  t.ldbFull.ifTranspose = true;
  Tile2InitMmadParams(t);

  // Next tile's slab geometry (used when the ring lookahead crosses the tile boundary).
  Tile2Tile nt;
  if (hasNext) {
    const uint32_t nmi = nextTileIdx % mTiles;
    const uint32_t nni = (nextTileIdx / mTiles) % nTiles;
    const uint32_t nBatch = nextTileIdx / (mTiles * nTiles);
    const uint32_t nmLo = nmi * tileM_;
    const uint32_t nnLo = nni * tileN_;
    const uint32_t nmRows = (p_->m - nmLo) < tileM_ ? (p_->m - nmLo) : tileM_;
    const uint32_t nnCols = (p_->n - nnLo) < tileN_ ? (p_->n - nnLo) : tileN_;
    ComputeOffsets(nBatch, nt.offA, nt.offB, nt.offC);
    nt.m1 = (nmRows + kFractalDim - 1) / kFractalDim;
    nt.n1 = (nnCols + kFractalDim - 1) / kFractalDim;
    nt.aBase0 = nt.offA + (static_cast<uint64_t>(nmLo) / kFractalDim) * kFractalElems;
    nt.bBase0 = nt.offB + (static_cast<uint64_t>(nnLo) / kFractalDim) * (kAll / kFractalDim) * kFractalElems;
  }

  const uint32_t slots = slabSlots_;
  const uint32_t look = slots - 1U;
  uint32_t baseSlot = 0;
  uint32_t pref = slabPrefCnt_;
  if (pref > 0U) {
    baseSlot = slabBaseSlot_;
  }
  slabPrefCnt_ = 0;
  if (pref > look) {
    pref = look;
  }
  // Seed the ring lookahead (first tile of the core, or after a boundary that prefetched less).
  for (uint32_t gs = pref; gs < look && gs < nSlab_; ++gs) {
    const uint32_t gslot = (baseSlot + gs) % slots;
    Tile2SlabLoad(gs, gslot, t);
    SetFlag<HardEvent::MTE2_MTE1>(evInS_[gslot]);
  }
  uint32_t nextPref = 0;

  for (uint32_t ci = 0; ci < t.nChunk; ++ci) {
    const uint32_t s = ci / bSlabChunks_;
    const uint32_t slot = (baseSlot + s) % slots;
    const uint32_t inSlab = ci - s * bSlabChunks_;
    if (inSlab == 0U) {
      WaitFlag<HardEvent::MTE2_MTE1>(evInS_[slot]);  // this slab's data has landed
      if (relPending_) {
        WaitFlag<HardEvent::MTE1_MTE2>(evRel_);  // the slot reused by the lookahead is free
        relPending_ = false;
      }
      Tile2SlabLookahead(s, baseSlot, slots, look, t, nt, hasNext, nextPref);
    }
    const uint32_t p = ci & 1U;
    WaitFlag<HardEvent::M_MTE1>(evM_[p]);  // L0[p] was released by the Mmad two steps ago
    Tile2LoadL0Slab(inSlab, slot, p, t);
    if (inSlab + 1U == bSlabChunks_) {
      SetFlag<HardEvent::MTE1_MTE2>(evRel_);  // slab reads ordered before the slot is overwritten
      relPending_ = true;
    }
    SetFlag<HardEvent::MTE1_M>(evL0M_);
    WaitFlag<HardEvent::MTE1_M>(evL0M_);
    Tile2Chunk ck;
    ck.ci = ci;
    ck.isFull = true;  // bSlabK | k guarantees K % kL1 == 0 on this route
    ck.kLenL1 = kL1;
    ck.kf = t.kfFull;
    Tile2Mmad(ck, c1, t);
    SetFlag<HardEvent::M_MTE1>(evM_[p]);
    if (fuseSwiGLU_ && wbFused_) {
      SwiStepPending(3U);  // previous tile's SwiGLU vector tail overlaps this tile's Cube
    }
  }
  WaitFlag<HardEvent::M_MTE1>(evM_[0]);
  WaitFlag<HardEvent::M_MTE1>(evM_[1]);
  if (!hasNext && relPending_) {
    WaitFlag<HardEvent::MTE1_MTE2>(evRel_);  // drain the last release token on the final tile
    relPending_ = false;
  }

  if (fuseSwiGLU_ && wbFused_) {
    SwiFlushPending();  // all remaining tail ops of the previous tile before this tile's drains
  }
  Tile2PrefetchNextBias(nextTileIdx, hasNext);
  if (p_->biasMode == kBiasModeRow) {  // one extra K=16 Mmad accumulates the row bias into L0C
    IssueBiasMmad(c1, t.m1, t.n1, t.qm);
  }
  Tile2WriteBack(c1, t);
  if (hasNext) {
    slabBaseSlot_ = (baseSlot + nSlab_) % slots;
    slabPrefCnt_ = nextPref;
    slabPre_ = true;
  } else {
    slabPrefCnt_ = 0;
  }
}

}  // namespace InnerBatchMatMulSwiGLU

#endif  // INNER_BATCH_MATMUL_SWIGLU_KERNEL_SLAB_H_
