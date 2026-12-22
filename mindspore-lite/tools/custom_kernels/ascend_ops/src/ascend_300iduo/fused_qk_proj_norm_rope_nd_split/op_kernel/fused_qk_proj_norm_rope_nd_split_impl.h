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

#ifndef OPT_FUSED_QK_PROJ_NORM_ROPE_ND_SPLIT_IMPL_H
#define OPT_FUSED_QK_PROJ_NORM_ROPE_ND_SPLIT_IMPL_H

#include "fused_qk_proj_norm_rope_nd_split.h"  // NOLINT(build/include_subdir)

namespace FusedQkProjNormRopeNdSplit {

template <HardEvent e>
__aicore__ inline void FusedQkProjNormRopeNdSplit::Sync() {
  const event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(e));
  SetFlag<e>(ev);
  WaitFlag<e>(ev);
}

__aicore__ inline LocalTensor<half> FusedQkProjNormRopeNdSplit::L1A(uint32_t slot) {
  return a1Buf_[(slot < 3U) ? slot : 0U].Get<half>();
}

__aicore__ inline LocalTensor<half> FusedQkProjNormRopeNdSplit::L1B(uint32_t slot) {
  return b1Buf_[(slot < 3U) ? slot : 0U].Get<half>();
}

__aicore__ inline LocalTensor<half> FusedQkProjNormRopeNdSplit::L0A(uint32_t buf) {
  return a2Buf_[buf & 1U].Get<half>();
}

__aicore__ inline LocalTensor<half> FusedQkProjNormRopeNdSplit::L0B(uint32_t buf) {
  return b2Buf_[buf & 1U].Get<half>();
}

// #lizard forgives
__aicore__ inline void FusedQkProjNormRopeNdSplit::Init(
  GM_ADDR x1, GM_ADDR wq, GM_ADDR wk, GM_ADDR gamma_q, GM_ADDR gamma_k, GM_ADDR cos, GM_ADDR sin, GM_ADDR q_img,
  GM_ADDR q_txt, GM_ADDR k, GM_ADDR k_txt, const tiling_detail::FusedQkProjNormRopeNdSplitTilingData *__restrict tiling,
  TPipe *pipe) {
  blockIdx_ = GetBlockIdx();
  coreNum_ = tiling->coreNum;
  m_ = tiling->m;
  k_ = tiling->k;
  n_ = tiling->n;
  nh_ = tiling->nh;
  mTiles_ = tiling->mTiles;
  textLen_ = tiling->text_len;
  epsilon_ = tiling->epsilon;
  invD_ = tiling->invD;
  waveCount_ = (tiling->reserved >= 1U) ? tiling->reserved : 1U;
  if (coreNum_ == 0U || m_ == 0U || k_ == 0U || nh_ == 0U || mTiles_ == 0U) {
    return;
  }
  if ((m_ % kFractalDim) != 0U || (k_ % kSlabK) != 0U || (n_ != nh_ * kD) || (textLen_ == 0U) || (textLen_ >= m_) ||
      ((textLen_ % kMaxRows) != 0U)) {
    Trap();
    return;
  }
  kfAll_ = k_ / kFractalDim;
  m1All_ = m_ / kFractalDim;
  nSlab_ = k_ / kSlabK;

  xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x1), 1ULL << 31);
  wqGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(wq), 1ULL << 31);
  wkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(wk), 1ULL << 31);
  gammaQGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gamma_q), 1ULL << 31);
  gammaKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gamma_k), 1ULL << 31);
  cosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(cos), 1ULL << 31);
  sinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(sin), 1ULL << 31);
  qImgGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(q_img), 1ULL << 31);
  qTxtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(q_txt), 1ULL << 31);
  kGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(k), 1ULL << 31);
  kTxtGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(k_txt), 1ULL << 31);

  const uint32_t aL1Bytes = kTileM * kSlabK * static_cast<uint32_t>(sizeof(half));
  const uint32_t bL1Bytes = kTileN * kSlabK * static_cast<uint32_t>(sizeof(half));
  for (uint32_t i = 0; i < kSlots; ++i) {
    pipe->InitBuffer(a1Buf_[i], aL1Bytes);
    pipe->InitBuffer(b1Buf_[i], bL1Bytes);
  }
  const uint32_t aL0Bytes = kTileM * kKL1 * static_cast<uint32_t>(sizeof(half));
  const uint32_t bL0Bytes = kTileN * kKL1 * static_cast<uint32_t>(sizeof(half));
  for (uint32_t i = 0; i < kL0Slots; ++i) {
    pipe->InitBuffer(a2Buf_[i], aL0Bytes);
    pipe->InitBuffer(b2Buf_[i], bL0Bytes);
  }
  pipe->InitBuffer(c1Buf_, kTileM * kTileN * static_cast<uint32_t>(sizeof(float)));
  pipe->InitBuffer(rawBuf_, kUbRawBytes);
  pipe->InitBuffer(gBuf_, kGBufBytes);

  gQE_ = gBuf_.GetWithOffset<float>(kA, kGQEOff);
  gQO_ = gBuf_.GetWithOffset<float>(kA, kGQOOff);
  gKE_ = gBuf_.GetWithOffset<float>(kA, kGKEOff);
  gKO_ = gBuf_.GetWithOffset<float>(kA, kGKOOff);

  for (uint32_t i = 0; i < kSlots; ++i) {
    evInS_[i] = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_MTE1>());
  }
  evM_[0] = static_cast<event_t>(pipe->AllocEventID<HardEvent::M_MTE1>());
  evM_[1] = static_cast<event_t>(pipe->AllocEventID<HardEvent::M_MTE1>());
  evL0M_ = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE1_M>());
  evRel_ = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE1_MTE2>());
  for (uint32_t i = 0; i < kL0Slots; ++i) {
    evRotReady_[i] = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
    evRotFree_[i] = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE2>());
    evOutReady_[i] = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE3>());
    evOutFree_[i] = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_V>());
  }
}

__aicore__ inline void FusedQkProjNormRopeNdSplit::BuildGammaTables() {
  LocalTensor<half> gIn = gBuf_.GetWithOffset<half>(kD, kGInOff);
  LocalTensor<float> tmp = rawBuf_.GetWithOffset<float>(kD, 0);
  uint64_t cnt = 0;

  DataCopy(gIn, gammaQGm_, kD);
  Sync<HardEvent::MTE2_V>();
  Cast(tmp, gIn, RoundMode::CAST_NONE, kD);
  PipeBarrier<PIPE_V>();
  GatherMask(gQE_, tmp, kPatEven, true, kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
  GatherMask(gQO_, tmp, kPatOdd, true, kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
  PipeBarrier<PIPE_V>();
  Sync<HardEvent::V_MTE2>();

  DataCopy(gIn, gammaKGm_, kD);
  Sync<HardEvent::MTE2_V>();
  Cast(tmp, gIn, RoundMode::CAST_NONE, kD);
  PipeBarrier<PIPE_V>();
  GatherMask(gKE_, tmp, kPatEven, true, kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
  GatherMask(gKO_, tmp, kPatOdd, true, kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
  PipeBarrier<PIPE_V>();
  Sync<HardEvent::V_MTE2>();
}

__aicore__ inline void FusedQkProjNormRopeNdSplit::RunHeadRange(uint32_t h, uint32_t beginMi, uint32_t endMi) {
  head_ = h;
  for (uint32_t mi = beginMi; mi < endMi; ++mi) {
    Tile t;
    const bool hasNext = (mi + 1U) < endMi;
    ProcessTile(mi, hasNext, t);
    // The interleaved epilogue from the previous tile must have been fully
    // issued before this tile's drain reuses the UB staging region.
    while (pending_.active) {
      AdvanceEpilogue();
    }
    FlushOut();
    DrainConvertTile(t);
    pending_.active = true;
    pending_.mLo = t.mLo;
    pending_.m1 = t.m1;
    pending_.qm = t.qm;
    pending_.head = h;
    pending_.qi = 0;
    pending_.tensor = 0;
    pending_.sub = 0;
  }
  while (pending_.active) {
    AdvanceEpilogue();
  }
  FlushOut();
}

// #lizard forgives
__aicore__ inline void FusedQkProjNormRopeNdSplit::Process() {
  if (coreNum_ == 0U || m_ == 0U || k_ == 0U || nh_ == 0U || blockIdx_ >= coreNum_) {
    return;
  }
  BuildGammaTables();
  uint32_t waves = waveCount_;
  bool waveOk = false;
  uint32_t headsPerWave = 0;
  uint32_t coresPerHead = 0;
  if (waves > 1U && (nh_ % waves) == 0U && (coreNum_ % (nh_ / waves)) == 0U) {
    headsPerWave = nh_ / waves;
    coresPerHead = coreNum_ / headsPerWave;
    waveOk = (headsPerWave >= 1U) && (coresPerHead >= 1U) && (headsPerWave * waves == nh_) &&
             (headsPerWave * coresPerHead == coreNum_) && (coresPerHead <= mTiles_);
  }
  if (!waveOk) {
    for (uint32_t h = blockIdx_; h < nh_; h += coreNum_) {
      RunHeadRange(h, 0U, mTiles_);
    }
  } else {
    const uint32_t headInWave = blockIdx_ / coresPerHead;
    const uint32_t baseGroup = blockIdx_ % coresPerHead;
    for (uint32_t w = 0; w < waves; ++w) {
      const uint32_t h = w * headsPerWave + headInWave;
      const uint32_t g = (baseGroup + w) % coresPerHead;
      const uint32_t beginMi = (g * mTiles_) / coresPerHead;
      const uint32_t endMi = ((g + 1U) * mTiles_) / coresPerHead;
      if (beginMi < endMi) {
        RunHeadRange(h, beginMi, endMi);
      }
    }
  }
  for (uint32_t i = 0; i < 2U; ++i) {
    if (rotUsed_[i]) {
      WaitFlag<HardEvent::V_MTE2>(evRotFree_[i]);
      rotUsed_[i] = false;
    }
    if (outFreePending_[i]) {
      WaitFlag<HardEvent::MTE3_V>(evOutFree_[i]);
      outFreePending_[i] = false;
    }
  }
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void FusedQkProjNormRopeNdSplit::SlabLoad(uint32_t s, uint32_t slot, const Tile &t) {
  const uint32_t k0Frac = s * kSlabKf;
  DataCopyParams pa;
  pa.blockCount = static_cast<uint16_t>(kSlabKf);
  pa.blockLen = static_cast<uint16_t>(t.m1 * kFractalDim);
  pa.srcStride = static_cast<uint16_t>((m1All_ - t.m1) * kFractalDim);
  pa.dstStride = 0;
  const uint64_t aOff = t.aBase0 + static_cast<uint64_t>(k0Frac) * m1All_ * kFractalElems;
  DataCopy(L1A(slot), xGm_[aOff], pa);

  DataCopyParams pb;
  pb.blockCount = static_cast<uint16_t>(kN1 / 2U);  // 8 n-fractals per projection head
  pb.blockLen = static_cast<uint16_t>(kSlabKf * kFractalDim);
  pb.srcStride = static_cast<uint16_t>((kfAll_ - kSlabKf) * kFractalDim);
  pb.dstStride = 0;
  const uint64_t nFracBase = static_cast<uint64_t>(head_ * (kN1 / 2U)) * kfAll_;
  const uint64_t wOff = (nFracBase + k0Frac) * kFractalElems;
  LocalTensor<half> bL1 = L1B(slot);
  DataCopy(bL1, wqGm_[wOff], pb);
  DataCopy(bL1[8U * kSlabKf * kFractalElems], wkGm_[wOff], pb);
}

__aicore__ inline void FusedQkProjNormRopeNdSplit::LoadL0Slab(uint32_t inSlab, uint32_t slot, uint32_t p,
                                                              const Tile &t) {
  LocalTensor<half> a2 = L0A(p);
  LocalTensor<half> b2 = L0B(p);
  LocalTensor<half> aL1 = L1A(slot);
  LocalTensor<half> bL1 = L1B(slot);
  const uint32_t kOff = inSlab * kKfChunk;
  LoadData2DParams lda;
  lda.startIndex = 0;
  lda.repeatTimes = static_cast<uint8_t>(t.m1);
  lda.srcStride = 1;
  lda.dstGap = static_cast<uint16_t>(kKfChunk - 1U);
  lda.ifTranspose = false;
  for (uint32_t kk = 0; kk < kKfChunk; ++kk) {
    LoadData(a2[kk * kFractalElems], aL1[(kOff + kk) * t.m1 * kFractalElems], lda);
  }
  LoadData2DParams ldb;
  ldb.startIndex = 0;
  ldb.repeatTimes = static_cast<uint8_t>(kN1);
  ldb.srcStride = static_cast<uint16_t>(kSlabKf);
  ldb.dstGap = 0;
  ldb.ifTranspose = true;
  for (uint32_t kk = 0; kk < kKfChunk; ++kk) {
    LoadData(b2[kk * kN1 * kFractalElems], bL1[(kOff + kk) * kFractalElems], ldb);
  }
}

__aicore__ inline void FusedQkProjNormRopeNdSplit::DrainQuad(uint32_t qi, uint32_t mq, LocalTensor<float> &c1,
                                                             uint32_t dstOff) {
  DataCopyParams cp;
  cp.blockCount = static_cast<uint16_t>(kN1);
  cp.blockLen = static_cast<uint16_t>(mq);
  cp.srcStride = 0;
  cp.dstStride = 0;
  DataCopyEnhancedParams ep;
  ep.blockMode = BlockMode::BLOCK_MODE_MATRIX;
  LocalTensor<float> dst = rawBuf_.GetWithOffset<float>(kN1 * mq * kFractalElems, dstOff);
  const uint32_t l0cOff = qi * kTileM * kBaseN;
  DataCopy(dst, c1[l0cOff], cp, ep);
}

__aicore__ inline void FusedQkProjNormRopeNdSplit::Nz2NdByVec(LocalTensor<half> dst, LocalTensor<half> src, uint32_t m1,
                                                              uint32_t n1) {
  const uint32_t perFrac = m1 * kFractalElems;
  const uint8_t repeatTimes = static_cast<uint8_t>(m1 * 2U);
  UnaryRepeatParams rp;
  rp.dstBlkStride = static_cast<uint16_t>(n1);
  rp.srcBlkStride = 1;
  rp.dstRepStride = static_cast<uint8_t>(n1 * 8U);
  rp.srcRepStride = static_cast<uint8_t>(kDBlocksPerRow);
  uint64_t maskAll[2] = {~0ULL, ~0ULL};
  for (uint32_t kk = 0; kk < n1; ++kk) {
    Muls<half, true>(dst[kk * kFractalDim], src[kk * perFrac], static_cast<half>(1), maskAll, repeatTimes, rp);
  }
}

// #lizard forgives
__aicore__ inline void FusedQkProjNormRopeNdSplit::ProcessTile(uint32_t mi, bool hasNext, Tile &t) {
  t.mLo = mi * kTileM;
  const uint32_t mRows = ((m_ - t.mLo) < kTileM) ? (m_ - t.mLo) : kTileM;
  t.m1 = mRows / kFractalDim;
  t.qm = (t.m1 + kM1Sub - 1U) / kM1Sub;
  t.aBase0 = static_cast<uint64_t>(t.mLo / kFractalDim) * kFractalElems;

  Tile nt;
  if (hasNext) {
    const uint32_t nLo = (mi + 1U) * kTileM;
    const uint32_t nRows = ((m_ - nLo) < kTileM) ? (m_ - nLo) : kTileM;
    nt.m1 = nRows / kFractalDim;
    nt.mLo = nLo;
    nt.aBase0 = static_cast<uint64_t>(nLo / kFractalDim) * kFractalElems;
  }

  LocalTensor<float> c1 = c1Buf_.Get<float>();
  MmadParams mpC;
  mpC.m = static_cast<uint16_t>((t.m1 < kM1Sub ? t.m1 : kM1Sub) * kFractalDim);
  mpC.n = static_cast<uint16_t>(kTileN);
  mpC.k = static_cast<uint16_t>(kKL1);
  mpC.isBias = false;
  MmadParams mpE;
  mpE.m = static_cast<uint16_t>((t.m1 > kM1Sub ? (t.m1 - kM1Sub) : 0U) * kFractalDim);
  mpE.n = static_cast<uint16_t>(kTileN);
  mpE.k = static_cast<uint16_t>(kKL1);
  mpE.isBias = false;
  const uint32_t cq1 = kTileM * kBaseN;
  const uint32_t aq1 = kM1Sub * kKfChunk * kFractalElems;

  uint32_t baseSlot = 0;
  uint32_t pref = slabPrefCnt_;
  if (pref > 0U) {
    baseSlot = slabBaseSlot_;
  }
  slabPrefCnt_ = 0;
  if (pref > kLook) {
    pref = kLook;
  }
  for (uint32_t gs = pref; gs < kLook && gs < nSlab_; ++gs) {
    const uint32_t gslot = (baseSlot + gs) % kSlots;
    SlabLoad(gs, gslot, t);
    SetFlag<HardEvent::MTE2_MTE1>(evInS_[gslot]);
  }
  uint32_t nextPref = 0;

  SetFlag<HardEvent::M_MTE1>(evM_[0]);
  SetFlag<HardEvent::M_MTE1>(evM_[1]);

  const uint32_t nChunk = k_ / kKL1;
  const uint32_t epStride = (nChunk >= 16U) ? (nChunk / 16U) : 1U;
  for (uint32_t ci = 0; ci < nChunk; ++ci) {
    const uint32_t s = ci / kSlabChunks;
    const uint32_t slot = (baseSlot + s) % kSlots;
    const uint32_t inSlab = ci - s * kSlabChunks;
    if (inSlab == 0U) {
      WaitFlag<HardEvent::MTE2_MTE1>(evInS_[slot]);
      if (relPending_) {
        WaitFlag<HardEvent::MTE1_MTE2>(evRel_);
        relPending_ = false;
      }
      const uint32_t g = s + kLook;
      if (g < nSlab_) {
        const uint32_t gslot = (baseSlot + g) % kSlots;
        SlabLoad(g, gslot, t);
        SetFlag<HardEvent::MTE2_MTE1>(evInS_[gslot]);
      } else if (hasNext) {
        const uint32_t ns = g - nSlab_;
        if (ns < nSlab_) {
          const uint32_t gslot = (baseSlot + g) % kSlots;
          SlabLoad(ns, gslot, nt);
          SetFlag<HardEvent::MTE2_MTE1>(evInS_[gslot]);
          nextPref = ns + 1U;
        }
      }
    }
    const uint32_t p = ci & 1U;
    WaitFlag<HardEvent::M_MTE1>(evM_[p]);
    LoadL0Slab(inSlab, slot, p, t);
    if (inSlab + 1U == kSlabChunks) {
      SetFlag<HardEvent::MTE1_MTE2>(evRel_);
      relPending_ = true;
    }
    SetFlag<HardEvent::MTE1_M>(evL0M_);
    WaitFlag<HardEvent::MTE1_M>(evL0M_);
    LocalTensor<half> a2 = L0A(p);
    LocalTensor<half> b2 = L0B(p);
    mpC.cmatrixInitVal = (ci == 0U);
    mpC.unitFlag = (ci + 1U < nChunk) ? 1U : 0U;
    Mmad(c1[0], a2, b2, mpC);
    if (t.m1 > kM1Sub) {
      mpE.cmatrixInitVal = (ci == 0U);
      mpE.unitFlag = mpC.unitFlag;
      Mmad(c1[cq1], a2[aq1], b2, mpE);
    }
    SetFlag<HardEvent::M_MTE1>(evM_[p]);
    if (((ci + 1U) % epStride) == 0U) {
      AdvanceEpilogue();
    }
  }
  WaitFlag<HardEvent::M_MTE1>(evM_[0]);
  WaitFlag<HardEvent::M_MTE1>(evM_[1]);
  if (!hasNext && relPending_) {
    WaitFlag<HardEvent::MTE1_MTE2>(evRel_);
    relPending_ = false;
  }

  if (hasNext) {
    slabBaseSlot_ = (baseSlot + nSlab_) % kSlots;
    slabPrefCnt_ = nextPref;
  } else {
    slabPrefCnt_ = 0;
    slabBaseSlot_ = 0;
  }
}

}  // namespace FusedQkProjNormRopeNdSplit

#endif  // OPT_FUSED_QK_PROJ_NORM_ROPE_ND_SPLIT_IMPL_H
