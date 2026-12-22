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
// 2x2 output-blocking main loop of the InnerBatchMatMul kernel.
// Included from inner_batch_matmul_kernel.h after the class declaration (not standalone).
#ifndef INNER_BATCH_MATMUL_SWIGLU_KERNEL_TILE2_H_
#define INNER_BATCH_MATMUL_SWIGLU_KERNEL_TILE2_H_

namespace InnerBatchMatMulSwiGLU {

// 2x2 main loop: one super tile = 4 accumulators (baseM x baseN), A and B are each reused twice.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::ProcessTile2(uint32_t tileIdx, uint32_t nextTileIdx,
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

  // ---- Hoisted tile-level state (descriptors/constants/tensors are built once; full chunks take
  // the fast path and tail chunks fall back to the generic helpers). ----
  const uint32_t kAll = p_->k;
  const uint32_t kL1 = kL1_;
  const uint32_t m1All = p_->m / kFractalDim;  // global M/16 (stride of the GM->L1 copies)
  // The L1->L0 source stride must be the real m-fractal count m1 of this tile (GM->L1 writes a
  // compact [k][m1] block); using tileM_/16 would read A from the wrong k-fractal for an M tail
  // tile (m1 < tileM_/16).
  t.kfFull = kL1 / kFractalDim;  // k-fractals of a full chunk
  t.nChunkFull = kAll / kL1;     // number of full chunks
  t.aBase0 = t.offA + (static_cast<uint64_t>(t.mLo) / kFractalDim) * kFractalElems;
  t.bBase0 = t.offB + (static_cast<uint64_t>(t.nLo) / kFractalDim) * (kAll / kFractalDim) * kFractalElems;
  t.aStepElems = static_cast<uint64_t>(kL1) * p_->m;        // A elements per chunk
  t.bStepElems = static_cast<uint64_t>(kL1) * kFractalDim;  // B elements per chunk
  t.paFull.blockCount = static_cast<uint16_t>(t.kfFull);    // A: full chunk GM->L1
  t.paFull.blockLen = static_cast<uint16_t>(t.m1 * kFractalDim);
  t.paFull.srcStride = static_cast<uint16_t>((m1All - t.m1) * kFractalDim);
  t.paFull.dstStride = 0;
  t.pbFull.blockCount = static_cast<uint16_t>(t.nCols / kFractalDim);  // B: full chunk GM->L1
  t.pbFull.blockLen = static_cast<uint16_t>(t.kfFull * kFractalDim);
  t.pbFull.srcStride = static_cast<uint16_t>((kAll / kFractalDim - t.kfFull) * kFractalDim);
  t.pbFull.dstStride = 0;
  t.ldaFull.startIndex = 0;  // A: L1->L0A
  t.ldaFull.repeatTimes = static_cast<uint8_t>(t.m1);
  t.ldaFull.srcStride = 1;
  t.ldaFull.dstGap = static_cast<uint16_t>(t.kfFull - 1);
  t.ldaFull.ifTranspose = false;
  t.ldbFull.startIndex = 0;  // B: L1->L0B (transposed load)
  t.ldbFull.repeatTimes = static_cast<uint8_t>(t.n1);
  t.ldbFull.srcStride = static_cast<uint16_t>(bResident_ ? kfAll_ : t.kfFull);
  t.ldbFull.dstGap = 0;
  t.ldbFull.ifTranspose = true;
  Tile2InitMmadParams(t);

  Tile2FirstChunk(t);

  for (uint32_t ci = 0; ci < t.nChunk; ++ci) {
    Tile2Chunk ck;
    ck.ci = ci;
    ck.isFull = (ci < t.nChunkFull);
    const uint32_t k0 = ci * kL1;
    ck.kLenL1 = (kAll - k0) < kL1 ? (kAll - k0) : kL1;
    ck.kf = (ck.kLenL1 + kFractalDim - 1) / kFractalDim;

    Tile2PrefetchChunk(ck, t);
    const uint32_t p = ci & 1U;
    WaitFlag<HardEvent::MTE2_MTE1>(evIn_[p]);  // L1[p] is ready (this slot only, no full barrier)
    WaitFlag<HardEvent::M_MTE1>(evM_[p]);      // L0[p] was released by the Mmad two steps ago
    Tile2LoadL0(ck, p, t);
    Sync<HardEvent::MTE1_M>();
    Tile2Mmad(ck, c1, t);
    SetFlag<HardEvent::M_MTE1>(evM_[p]);
    Sync<HardEvent::MTE1_MTE2>();  // explicit: L1[buf] order between MTE1 and MTE2
  }
  WaitFlag<HardEvent::M_MTE1>(evM_[0]);
  WaitFlag<HardEvent::M_MTE1>(evM_[1]);

  Tile2PrefetchNextBias(nextTileIdx, hasNext);
  if (p_->biasMode == kBiasModeRow) {  // one extra K=16 Mmad accumulates the row bias into L0C
    IssueBiasMmad(c1, t.m1, t.n1, t.qm);
  }
  Tile2WriteBack(c1, t);
}

// 2x2 tile prologue: full-size bias prefetch, resident-B reload, row-bias aux build, the full-bias
// "I x bias" L0C initialisation and the L0 ping-pong token seed.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2Prepare(const Tile2Tile &t, uint64_t biasOff,
                                                                  uint32_t batchIdx, uint32_t ni) {
  LocalTensor<float> c1 = c1Buf_.Get<float>();
  // Prefetch the whole-tile full-size bias into L1 (the B' source of the bias Mmad); GM->L1 is
  // much faster than GM->UB on this SoC.
  if (p_->biasMode == kBiasModeFull &&
      !hasPrefetch_) {  // normally prefetched by the previous tile; only the first tile reads here
    const uint32_t m1All = p_->m / kFractalDim;
    const uint64_t offT = biasOff + (static_cast<uint64_t>(t.nLo) / kFractalDim) * m1All * kFractalElems +
                          (static_cast<uint64_t>(t.mLo) / kFractalDim) * kFractalElems;
    PrefetchBiasL1(curBiasSlot_, t.m1, t.n1, offT);  // one read for the whole tile (8KB burst)
  }

  // Resident B: reload when the column changes.
  const uint32_t bKey = batchIdx * p_->nTiles + ni;
  if (bResident_ && bKey != bKey_) {
    LoadBFull(t.offB, t.nLo, t.nCols);
    bKey_ = bKey;
  }

  if (p_->biasMode == kBiasModeRow) {
    if (biasAuxKey_ != bKey) {
      BuildBiasAux(biasOff, t.nLo, t.n1);
      biasAuxKey_ = bKey;
    }
  }

  if (p_->biasMode == kBiasModeFull) {
    // Wait for the bias prefetch (GM->L1), then write bias straight into L0C with the
    // "I x bias" Mmad (first block cleared, see IssueBiasMmadFull). This must finish before the
    // L0 tokens are seeded and needs an explicit Sync<M_MTE1>: otherwise the first LoadL02
    // would overwrite the L0A/L0B the bias Mmad is reading.
    Sync<HardEvent::MTE2_MTE1>();
    IssueBiasMmadFull(c1, t.m1, t.n1, t.qm, t.qn);
    hasPrefetch_ = false;
  }
  SetFlag<HardEvent::M_MTE1>(evM_[0]);  // L0 ping-pong token seed
  SetFlag<HardEvent::M_MTE1>(evM_[1]);
}

// Issues the prefetch of the next K chunk into the other L1 slot. The slot (ci+1)&1 currently holds
// chunk ci-1, whose MTE1 reads finished before the Sync<MTE1_MTE2> at the end of the previous
// iteration, so overwriting is safe.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2PrefetchChunk(const Tile2Chunk &ck, const Tile2Tile &t) {
  if (ck.ci + 1 >= t.nChunk) {
    return;
  }
  const uint32_t nx = ck.ci + 1;
  if (nx < t.nChunkFull) {  // the next chunk is also full -> use the hoisted descriptors
    const uint64_t aOff = t.aBase0 + static_cast<uint64_t>(nx) * t.aStepElems;
    const uint64_t bOff = t.bBase0 + static_cast<uint64_t>(nx) * t.bStepElems;
    DataCopy(L1A(nx & 1U), aGm_[aOff], t.paFull);
    if (!bResident_) {
      DataCopy(L1B(nx & 1U), bGm_[bOff], t.pbFull);
    }
  } else {
    LoadChunkA(nx, t.offA, t.mLo, t.m1);
    if (!bResident_) {
      LoadChunkB(nx, t.offB, t.nLo, t.nCols);
    }
  }
  SetFlag<HardEvent::MTE2_MTE1>(evIn_[nx & 1U]);
}

// Hoisted Mmad parameters of a full chunk and the L0C/L0A offsets of row quadrant 1.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2InitMmadParams(Tile2Tile &t) {
  t.mpC.m = static_cast<uint16_t>((t.m1 < t.m1sub ? t.m1 : t.m1sub) * kFractalDim);
  t.mpC.n = static_cast<uint16_t>(t.n1 * kFractalDim);
  t.mpC.k = static_cast<uint16_t>(kL1_);
  t.mpC.isBias = false;
  t.mpE.m = static_cast<uint16_t>((t.m1 - t.m1sub) * kFractalDim);
  t.mpE.n = static_cast<uint16_t>(t.n1 * kFractalDim);
  t.mpE.k = static_cast<uint16_t>(kL1_);
  t.mpE.isBias = false;
  t.cq1 = tileM_ * p_->baseN;
  t.aq1 = t.m1sub * t.kfFull * kFractalElems;
}

// Issues the load of the first K chunk and seeds the "first chunk has landed" token (paired with
// the per-slot WaitFlag in the loop). The resident-B LoadBFull was also issued before this point and
// uses the same MTE2 queue, so waiting on evIn_[0] already guarantees the slot is readable.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2FirstChunk(const Tile2Tile &t) {
  if (t.nChunkFull > 0U) {  // ci = 0 is always full when nChunk > 1; nChunk == 1 takes the generic tail path
    DataCopy(L1A(0), aGm_[t.aBase0], t.paFull);
    if (!bResident_) {
      DataCopy(L1B(0), bGm_[t.bBase0], t.pbFull);
    }
  } else {
    LoadChunkA(0, t.offA, t.mLo, t.m1);
    if (!bResident_) {
      LoadChunkB(0, t.offB, t.nLo, t.nCols);
    }
  }
  SetFlag<HardEvent::MTE2_MTE1>(evIn_[0]);
}

// Loads the current K chunk from L1 into L0: the hoisted descriptors for full chunks, the generic
// LoadL02 helper for the tail chunk.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2LoadL0(const Tile2Chunk &ck, uint32_t p, const Tile2Tile &t) {
  if (!ck.isFull) {
    LoadL02(ck.ci, p, t.m1, t.n1, ck.kf);
    return;
  }
  LocalTensor<half> a2 = L0A(p);
  LocalTensor<half> b2 = L0B(p);
  LocalTensor<half> aL1 = L1A(p);
  if (bResident_) {
    LocalTensor<half> bL1 = b1Buf_.Get<half>();
    for (uint32_t kk = 0; kk < t.kfFull; ++kk) {
      LoadData(a2[kk * kFractalElems], aL1[kk * t.m1 * kFractalElems], t.ldaFull);
    }
    for (uint32_t kk = 0; kk < t.kfFull; ++kk) {
      LoadData(b2[kk * t.n1 * kFractalElems], bL1[(ck.ci * t.kfFull + kk) * kFractalElems], t.ldbFull);
    }
  } else {
    LocalTensor<half> bL1 = L1B(p);
    for (uint32_t kk = 0; kk < t.kfFull; ++kk) {
      LoadData(a2[kk * kFractalElems], aL1[kk * t.m1 * kFractalElems], t.ldaFull);
    }
    for (uint32_t kk = 0; kk < t.kfFull; ++kk) {
      LoadData(b2[kk * t.n1 * kFractalElems], bL1[kk * kFractalElems], t.ldbFull);
    }
  }
}

// Accumulates the current K chunk into the four L0C accumulators (one or two Mmad calls per chunk).
// cppcheck-suppress constParameterReference
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2Mmad(const Tile2Chunk &ck, LocalTensor<float> &c1,
                                                               Tile2Tile &t) {
  LocalTensor<half> a2 = L0A(ck.ci);
  LocalTensor<half> b2 = L0B(ck.ci);
  if (ck.isFull) {  // full chunk: hoisted Mmad parameters (only init/unitFlag change per chunk)
    t.mpC.cmatrixInitVal = (ck.ci == 0 && p_->biasMode != kBiasModeFull);
    t.mpC.unitFlag = (ck.ci + 1U < t.nChunk) ? 1U : 0U;
    Mmad(c1[0], a2, b2, t.mpC);
    if (t.m1 > t.m1sub) {
      t.mpE.cmatrixInitVal = t.mpC.cmatrixInitVal;
      t.mpE.unitFlag = t.mpC.unitFlag;
      Mmad(c1[t.cq1], a2[t.aq1], b2, t.mpE);
    }
    return;
  }
  for (uint32_t qi = 0; qi < t.qm; ++qi) {
    const uint32_t mq = (qi == 0) ? ((t.m1 < t.m1sub) ? t.m1 : t.m1sub) : (t.m1 - t.m1sub);
    MmadParams mp;
    mp.m = static_cast<uint16_t>(mq * kFractalDim);
    mp.n = static_cast<uint16_t>(t.n1 * kFractalDim);
    mp.k = static_cast<uint16_t>(ck.kLenL1);
    mp.cmatrixInitVal = (ck.ci == 0 && p_->biasMode != kBiasModeFull);
    mp.isBias = false;
    mp.unitFlag = (ck.ci + 1U < t.nChunk) ? 1U : 0U;
    Mmad(c1[qi * tileM_ * p_->baseN], a2[qi * t.m1sub * ck.kf * kFractalElems], b2, mp);
  }
}

// Full-size bias: prefetch the next tile's bias into the other slot so that it overlaps this tile's
// write-back and the next tile's K loop.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2PrefetchNextBias(uint32_t nextTileIdx, bool hasNext) {
  if (p_->biasMode != kBiasModeFull || !hasNext) {
    return;
  }
  const uint32_t mTiles = p_->mTiles;
  const uint32_t nTiles = p_->nTiles;
  const uint32_t nmi = nextTileIdx % mTiles;
  const uint32_t nni = (nextTileIdx / mTiles) % nTiles;
  const uint32_t nBatch = nextTileIdx / (mTiles * nTiles);
  const uint32_t nmLo = nmi * tileM_;
  const uint32_t nnLo = nni * tileN_;
  const uint32_t nmRows = (p_->m - nmLo) < tileM_ ? (p_->m - nmLo) : tileM_;
  const uint32_t nnCols = (p_->n - nnLo) < tileN_ ? (p_->n - nnLo) : tileN_;
  const uint32_t nm1 = (nmRows + kFractalDim - 1) / kFractalDim;
  const uint32_t nn1 = (nnCols + kFractalDim - 1) / kFractalDim;
  const uint32_t m1All = p_->m / kFractalDim;
  const uint64_t nOff = ComputeBiasOffset(nBatch) +
                        (static_cast<uint64_t>(nnLo) / kFractalDim) * m1All * kFractalElems +
                        (static_cast<uint64_t>(nmLo) / kFractalDim) * kFractalElems;
  const uint32_t nSlot = curBiasSlot_ ^ 1U;
  PrefetchBiasL1(nSlot, nm1, nn1, nOff);
  curBiasSlot_ = nSlot;
  hasPrefetch_ = true;
}

// Deferred no-bias write-back. Only the L0C -> UB drains (MTE2) must complete before the next tile's
// Cube writes L0C again; the Cast / NZ->ND / GM-store tail is issued afterwards and is deliberately
// NOT waited on here, so it overlaps the next tile's Cube. Shared UB stages are re-ordered where they
// are reused (V_MTE2 before the drain of ubFp32, MTE3_V before the NZ2ND that overwrites ubNd), never
// on the critical path to the next tile's Cube; the last tile's tail is drained in Process().
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2WriteBackDeferred(LocalTensor<float> &c1,
                                                                            const Tile2Tile &t) {
  if (dwbTail_) {
    Sync<HardEvent::V_MTE2>();  // previous tile's tail: its q1 Cast read ubFp32
  }
  QuadDesc q[2];
  for (uint32_t qi = 0; qi < t.qm; ++qi) {
    q[qi].m1 = (qi == 0) ? ((t.m1 < t.m1sub) ? t.m1 : t.m1sub) : (t.m1 - t.m1sub);
    q[qi].n1 = t.n1;  // all n-fractals of this row quadrant: contiguous in L0C
    q[qi].l0cOff = qi * tileM_ * p_->baseN;
    q[qi].mRowOff = t.mLo + qi * p_->baseM;
    q[qi].nColOff = t.nLo;
    q[qi].cOff = t.offC;
  }
  LocalTensor<float> ub32 = ubFp32_.Get<float>();
  LocalTensor<half> ub16 = ubFp16_.Get<half>();
  LocalTensor<half> ubNd = ubNd_.Get<half>();
  // Serial part: drain every row quadrant out of L0C. Only the first quadrant is cast here; the
  // remaining fp32 quadrant stays in ubFp32 (its Cast is part of the deferred tail).
  DrainQuad(q[0], c1);
  Sync<HardEvent::MTE2_V>();
  Cast(ub16, ub32, RoundMode::CAST_NONE, q[0].m1 * q[0].n1 * kFractalElems);
  for (uint32_t qi = 1; qi < t.qm; ++qi) {
    Sync<HardEvent::V_MTE2>();  // ubFp32 was released by the Cast above
    DrainQuad(q[qi], c1);
    Sync<HardEvent::MTE2_V>();
  }
  // All L0C reads are done and visible -> the next tile's Cube may overwrite the accumulators.
  Sync<HardEvent::MTE2_M>();
  // Deferred tail (no trailing wait): NZ2ND + GM store of every quadrant, plus the Cast of the
  // quadrants that stayed in fp32. It runs on the V/MTE3 pipes while the next tile's Cube runs.
  // ubNd is only reused by the NZ2ND below, so its MTE3_V wait is placed AFTER this quadrant's
  // Cast: the previous GM store (the q1 quadrant of the previous tile, or q0 of this tile) then
  // overlaps the drain above and this Cast instead of blocking them.
  for (uint32_t qi = 0; qi < t.qm; ++qi) {
    if (qi > 0) {
      Cast(ub16, ub32, RoundMode::CAST_NONE, q[qi].m1 * q[qi].n1 * kFractalElems);
    }
    if (qi > 0 || dwbTail_) {
      Sync<HardEvent::MTE3_V>();  // ubNd is free again for this quadrant's NZ2ND
    }
    Nz2NdByVec(ubNd, ub16, q[qi].m1, q[qi].n1);
    Sync<HardEvent::V_MTE3>();
    StoreQuadNd(q[qi]);
  }
  dwbTail_ = true;
}

// One vector instruction of the fused SwiGLU chain (same numeric sequence as SwiGluChain).
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::SwiChainOne(uint32_t qi, uint32_t op, uint32_t off, uint32_t len) {
  LocalTensor<float> fA = ubTmpF32A_.Get<float>();
  LocalTensor<float> fB = ubTmpF32B_.Get<float>();
  LocalTensor<float> ones = ubOnes_.Get<float>();
  LocalTensor<half> sigH = ubSigH_.Get<half>();
  LocalTensor<half> gateH = ubFp16_.Get<half>();
  LocalTensor<half> upH = gateH[swiPend_.upOff[qi]];
  LocalTensor<half> outH = ubYH_.Get<half>();
  switch (op) {
    case 0U:
      Cast(fA, gateH[off], RoundMode::CAST_NONE, len);
      break;
    case 1U:
      Muls(fB, fA, -1.0f, len);
      break;
    case 2U:
      Exp(fB, fB, len);
      break;
    case 3U:
      Adds(fB, fB, 1.0f, len);
      break;
    case 4U:
      Div(fA, ones, fB, len);
      break;
    case 5U:
      Cast(sigH, fA, RoundMode::CAST_NONE, len);
      break;
    case 6U:
      Mul(sigH, gateH[off], sigH, len);
      break;
    case 7U:
      Mul(outH[off], upH[off], sigH, len);
      break;
    default:
      if (outScale_ != 1.0f && !foldScale_) {
        Muls(outH[off], outH[off], static_cast<half>(outScale_), len);
      }
      break;
  }
}

// Issues at most `budget` micro-steps of the deferred SwiGLU epilogue. Called inside the next
// tile's K loop and when flushing, so the V/MTE3 work is spread across the Cube-bound loop.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::SwiStepPending(uint32_t budget) {
  if (!swiPend_.active) {
    return;
  }
  LocalTensor<float> ub32 = ubFp32_.Get<float>();
  LocalTensor<half> ub16 = ubFp16_.Get<half>();
  const uint32_t nOps = (outScale_ != 1.0f && !foldScale_) ? 9U : 8U;
  while (budget > 0U && swiPend_.active) {
    --budget;
    if (swiPend_.phase == 0U) {
      if (swiPend_.waitStore) {
        Sync<HardEvent::MTE3_V>();
        swiPend_.waitStore = false;
      }
      swiPend_.phase = 1U;
      swiPend_.qi = 0U;
      swiPend_.off = 0U;
      swiPend_.op = 0U;
    } else if (swiPend_.phase == 1U || swiPend_.phase == 5U) {
      const uint32_t qi = swiPend_.qi;
      const uint32_t elems = swiPend_.gateElems[qi];
      if (swiPend_.off >= elems) {
        swiPend_.phase = (qi == 0U) ? 2U : 6U;
        continue;
      }
      const uint32_t rem = elems - swiPend_.off;
      const uint32_t len = (rem < kSwiChunkElems) ? rem : kSwiChunkElems;
      SwiChainOne(qi, swiPend_.op, swiPend_.off, len);
      ++swiPend_.op;
      if (swiPend_.op >= nOps) {
        swiPend_.op = 0U;
        swiPend_.off += kSwiChunkElems;
      }
    } else if (swiPend_.phase == 2U) {
      Sync<HardEvent::V_MTE3>();
      StoreQuadNz(swiPend_.q[0], swiPend_.n1 / 2U);
      if (swiPend_.qm > 1U) {
        swiPend_.phase = 3U;
      } else {
        swiPend_.active = false;
        swiStoreInFlight_ = true;
      }
    } else if (swiPend_.phase == 3U) {
      Cast(ub16, ub32, RoundMode::CAST_NONE, swiPend_.q[1].m1 * swiPend_.q[1].n1 * kFractalElems);
      swiPend_.phase = 4U;
    } else if (swiPend_.phase == 4U) {
      Sync<HardEvent::MTE3_V>();  // q0 GM store finished reading ubYH
      swiPend_.phase = 5U;
      swiPend_.qi = 1U;
      swiPend_.off = 0U;
      swiPend_.op = 0U;
    } else {  // phase 6: store q1
      Sync<HardEvent::V_MTE3>();
      StoreQuadNz(swiPend_.q[1], swiPend_.n1 / 2U);
      swiPend_.active = false;
      swiStoreInFlight_ = true;
    }
  }
}

__aicore__ inline void InnerBatchMatMulSwiGLUKernel::SwiFlushPending() {
  while (swiPend_.active) {
    SwiStepPending(32U);
  }
}

__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2WriteBackFused(LocalTensor<float> &c1, const Tile2Tile &t) {
  if (bSlab_) {
    // Slab route: drain synchronously (cheap, hidden) and hand the Cast/SwiGLU/store tail to the
    // deferred micro-step scheduler that runs inside the next tile's K loop.
    Sync<HardEvent::V_MTE2>();  // previous pending V ops finished reading ubFp16/ubFp32
    QuadDesc q[2];
    for (uint32_t qi = 0; qi < t.qm; ++qi) {
      q[qi].m1 = (qi == 0) ? ((t.m1 < t.m1sub) ? t.m1 : t.m1sub) : (t.m1 - t.m1sub);
      q[qi].n1 = t.n1;
      q[qi].l0cOff = qi * tileM_ * p_->baseN;
      q[qi].mRowOff = t.mLo + qi * p_->baseM;
      q[qi].nColOff = t.nLo;
      q[qi].cOff = t.offC;
    }
    LocalTensor<float> ub32 = ubFp32_.Get<float>();
    LocalTensor<half> ub16 = ubFp16_.Get<half>();
    DrainQuad(q[0], c1);
    Sync<HardEvent::MTE2_V>();
    Sync<HardEvent::MTE2_M>();
    if (t.qm > 1U) {
      Cast(ub16, ub32, RoundMode::CAST_NONE, q[0].m1 * q[0].n1 * kFractalElems);
      Sync<HardEvent::V_MTE2>();
      DrainQuad(q[1], c1);
      Sync<HardEvent::MTE2_V>();
      Sync<HardEvent::MTE2_M>();
    } else {
      Cast(ub16, ub32, RoundMode::CAST_NONE, q[0].m1 * q[0].n1 * kFractalElems);
    }
    swiPend_.active = true;
    swiPend_.waitStore = swiStoreInFlight_;
    swiPend_.phase = 0U;
    swiPend_.qm = t.qm;
    swiPend_.n1 = t.n1;
    swiPend_.qi = 0U;
    swiPend_.off = 0U;
    swiPend_.op = 0U;
    for (uint32_t qi = 0; qi < 2U; ++qi) {
      swiPend_.q[qi] = q[qi];
      swiPend_.gateElems[qi] = q[qi].m1 * (t.n1 / 2U) * kFractalElems;
      swiPend_.upOff[qi] = swiPend_.gateElems[qi];
    }
    return;
  }
  if (dwbTail_) {
    Sync<HardEvent::V_MTE2>();  // previous tile's tail V chain finished reading ubFp16/ubFp32
  }
  QuadDesc q[2];
  for (uint32_t qi = 0; qi < t.qm; ++qi) {
    q[qi].m1 = (qi == 0) ? ((t.m1 < t.m1sub) ? t.m1 : t.m1sub) : (t.m1 - t.m1sub);
    q[qi].n1 = t.n1;
    q[qi].l0cOff = qi * tileM_ * p_->baseN;
    q[qi].mRowOff = t.mLo + qi * p_->baseM;
    q[qi].nColOff = t.nLo;
    q[qi].cOff = t.offC;
  }
  LocalTensor<float> ub32 = ubFp32_.Get<float>();
  LocalTensor<half> ub16 = ubFp16_.Get<half>();
  LocalTensor<half> ubY = ubYH_.Get<half>();

  // Drain q0, convert it to fp16 in ubFp16, then drain q1 into the freed ubFp32 and release L0C
  // as early as possible so the next tile's Cube overlaps both SwiGLU chains and GM stores.
  DrainQuad(q[0], c1);
  Sync<HardEvent::MTE2_V>();
  Sync<HardEvent::MTE2_M>();
  if (t.qm > 1U) {
    Cast(ub16, ub32, RoundMode::CAST_NONE, q[0].m1 * q[0].n1 * kFractalElems);
    Sync<HardEvent::V_MTE2>();
    DrainQuad(q[1], c1);
    Sync<HardEvent::MTE2_V>();
    Sync<HardEvent::MTE2_M>();
  }
  if (dwbTail_) {
    Sync<HardEvent::MTE3_V>();  // previous tile's GM store finished reading ubYH
  }
  if (t.qm == 1U) {
    Cast(ub16, ub32, RoundMode::CAST_NONE, q[0].m1 * q[0].n1 * kFractalElems);
  }
  const uint32_t gateElems0 = q[0].m1 * (t.n1 / 2U) * kFractalElems;
  LocalTensor<half> up0 = ub16[gateElems0];
  SwiGluChain(ub16, up0, ubY, gateElems0);
  Sync<HardEvent::V_MTE3>();
  StoreQuadNz(q[0], t.n1 / 2U);

  if (t.qm > 1U) {
    // q1 fp32 is in ub32; ub16 is free after q0's chain. Cast it, wait for q0's GM store to free
    // ubYH, run the second chain and store q1.
    Cast(ub16, ub32, RoundMode::CAST_NONE, q[1].m1 * q[1].n1 * kFractalElems);
    Sync<HardEvent::MTE3_V>();
    const uint32_t gateElems1 = q[1].m1 * (t.n1 / 2U) * kFractalElems;
    LocalTensor<half> up1 = ub16[gateElems1];
    SwiGluChain(ub16, up1, ubY, gateElems1);
    Sync<HardEvent::V_MTE3>();
    StoreQuadNz(q[1], t.n1 / 2U);
  }
  dwbTail_ = true;
}

}  // namespace InnerBatchMatMulSwiGLU

#endif  // INNER_BATCH_MATMUL_SWIGLU_KERNEL_TILE2_H_
