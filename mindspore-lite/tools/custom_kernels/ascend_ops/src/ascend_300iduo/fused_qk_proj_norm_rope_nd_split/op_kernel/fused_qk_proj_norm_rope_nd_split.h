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

#ifndef OPT_FUSED_QK_PROJ_NORM_ROPE_ND_SPLIT_H
#define OPT_FUSED_QK_PROJ_NORM_ROPE_ND_SPLIT_H

#include "kernel_operator.h"                               // NOLINT(build/include_subdir)
#include "fused_qk_proj_norm_rope_nd_split_tiling_data.h"  // NOLINT(build/include_subdir)

using namespace AscendC;  // NOLINT(build/namespaces)

namespace FusedQkProjNormRopeNdSplit {

// Fused Q/K projection + per-head RMSNorm + GPT-J RoPE (Atlas 300I Duo / dav_m200).
//
// Two 2x2 Cube GEMMs per head (tile 256x256: 256 rows x 128 q-cols + 128 k-cols) run
// with the triple-slab L1 ring (256 K elements/slab, 64-element L0 chunks) followed by
// the exact OptFusedQKNormRopeNd fp32 vector chain.
//
// Pipelining: after a tile's GEMM the full 256-row fp16 ND (q and k) is staged in UB
// (4x32 KB slots), which releases L0C immediately; the vector epilogue of tile i is
// then interleaved into the K-chunk loop of tile i+1 so the vec pipe overlaps the
// MTE2/Cube work of the next tile.  UB raw layout (237568 B):
//   [0, 131072)      staged fp16 ND: q0@0, k0@32768, q1@65536, k1@98304
//   [65536, 196608)  L0C drain during tile conversion (overlaps q1/k1 and scratch)
//   [196608, 229376) conversion tmp (16K half)
//   [131072, 214528) epilogue scratch (used only while draining is idle)
// Plus gBuf_ (1280 B) persistent gamma tables.
class FusedQkProjNormRopeNdSplit {
 public:
  __aicore__ inline FusedQkProjNormRopeNdSplit() = default;

  // #lizard forgives
  __aicore__ inline void Init(GM_ADDR x1, GM_ADDR wq, GM_ADDR wk, GM_ADDR gamma_q, GM_ADDR gamma_k, GM_ADDR cos,
                              GM_ADDR sin, GM_ADDR q_img, GM_ADDR q_txt, GM_ADDR k, GM_ADDR k_txt,
                              const tiling_detail::FusedQkProjNormRopeNdSplitTilingData *__restrict tiling,
                              TPipe *pipe);

  __aicore__ inline void Process();

 private:
  static constexpr uint32_t kFractalDim = 16;
  static constexpr uint32_t kFractalElems = kFractalDim * kFractalDim;
  static constexpr uint32_t kTileM = 256;
  static constexpr uint32_t kTileN = 256;
  static constexpr uint32_t kBaseM = 128;
  static constexpr uint32_t kBaseN = 128;
  static constexpr uint32_t kM1Sub = kBaseM / kFractalDim;  // 8
  static constexpr uint32_t kN1 = kTileN / kFractalDim;     // 16
  static constexpr uint32_t kKL1 = 64;
  static constexpr uint32_t kSlabK = 256;
  static constexpr uint32_t kSlabChunks = kSlabK / kKL1;     // 4
  static constexpr uint32_t kSlabKf = kSlabK / kFractalDim;  // 16
  static constexpr uint32_t kKfChunk = kKL1 / kFractalDim;   // 4
  static constexpr uint32_t kSlots = 3;
  static constexpr uint32_t kLook = 2;
  static constexpr uint32_t kL0Slots = 2;

  // Vector epilogue constants (identical numeric chain to OptFusedQKNormRopeNd).
  static constexpr uint32_t kD = 128;
  static constexpr uint32_t kDBlocksPerRow = kD / kFractalDim;  // 8 x 32B blocks
  static constexpr uint32_t kA = 64;
  static constexpr uint32_t kStageHalfElems = 16384;  // 32KB half conversion tmp
  static constexpr uint32_t kMaxRows = 32;
  static constexpr uint32_t kRowBlocksF32 = 8;
  static constexpr uint32_t kF32PerBlk = 8;
  static constexpr int32_t kVcgSrcRepStride = 8;
  static constexpr uint8_t kBlkStride8 = 8;
  static constexpr uint8_t kPatEven = 1;
  static constexpr uint8_t kPatOdd = 2;

  // UB raw layout (bytes).
  static constexpr uint32_t kUbRawBytes = 237568;
  static constexpr uint32_t kNdQ0Off = 0;  // 32KB (128 rows x 128 half)
  static constexpr uint32_t kNdK0Off = 32768;
  static constexpr uint32_t kNdQ1Off = 65536;
  static constexpr uint32_t kNdK1Off = 98304;
  static constexpr uint32_t kDrainOff = 65536;     // 128KB fp32 drain (128x256)
  static constexpr uint32_t kConvTmpOff = 196608;  // 32KB half (16384)
  static constexpr uint32_t kEpiBase = 131072;
  static constexpr uint32_t kEpiXf32 = 0;    // 32*128 f32 (16KB)
  static constexpr uint32_t kEpiSq = 16384;  // 32*128 f32
  static constexpr uint32_t kEpiCE = 32768;  // 32*64 f32 (8KB)
  static constexpr uint32_t kEpiSE = 40960;
  static constexpr uint32_t kEpiCO = 49152;
  static constexpr uint32_t kEpiSO = 57344;
  static constexpr uint32_t kEpiOut = 65536;  // 2 x 8KB half (ping-pong)
  static constexpr uint32_t kEpiOutSlotBytes = 8192;
  static constexpr uint32_t kEpiRed = 81920;  // 32 f32
  static constexpr uint32_t kEpiInv = 82048;
  static constexpr uint32_t kEpiNewton = 82176;
  static constexpr uint32_t kEpiBrcb = 82304;  // 256 f32
  static constexpr uint32_t kEpiRot = 83456;   // 2 x (32*64 half cos + 32*64 half sin)
  static constexpr uint32_t kEpiRotSlotBytes = 8192;
  static constexpr uint32_t kEpiEnd = 99840;

  // Persistent gamma tables in gBuf_ (bytes).
  static constexpr uint32_t kGBufBytes = 1280;
  static constexpr uint32_t kGInOff = 0;    // 128 half
  static constexpr uint32_t kGQEOff = 256;  // 64 f32
  static constexpr uint32_t kGQOOff = 512;
  static constexpr uint32_t kGKEOff = 768;
  static constexpr uint32_t kGKOOff = 1024;

  struct Tile {
    uint32_t mLo = 0;
    uint32_t m1 = 0;
    uint32_t qm = 0;
    uint64_t aBase0 = 0;
  };

  struct Pending {
    bool active = false;
    uint32_t mLo = 0;
    uint32_t m1 = 0;
    uint32_t qm = 0;
    uint32_t head = 0;
    uint32_t qi = 0;
    uint32_t tensor = 0;  // 0 = q, 1 = k
    uint32_t sub = 0;     // row offset inside the quadrant
  };

  struct EpSub {
    bool valid = false;
    uint32_t ndOff = 0;
    uint32_t tensor = 0;
    uint32_t head = 0;
    uint32_t rowLo = 0;
    uint32_t rr = 0;
    uint32_t sub = 0;  // row offset inside the quadrant
  };
  struct OutPending {
    bool active = false;
    bool dupTxt = false;  // k row chunk also written to the split k_txt output
    uint32_t slot = 0;
    uint32_t rr = 0;
    uint64_t yBase = 0;
    uint64_t txtYBase = 0;
    GlobalTensor<half> *outGm = nullptr;
    GlobalTensor<half> *txtGm = nullptr;
  };

  __aicore__ inline void BuildGammaTables();
  __aicore__ inline void RunHeadRange(uint32_t h, uint32_t beginMi, uint32_t endMi);
  __aicore__ inline void ProcessTile(uint32_t mi, bool hasNext, Tile &tOut);
  __aicore__ inline void DrainConvertTile(const Tile &t);
  __aicore__ inline void AdvanceEpilogue();
  __aicore__ inline void FlushOut();
  __aicore__ inline void PrefetchRot(const EpSub &s, uint32_t slot);
  __aicore__ inline void EpilogueSub(const EpSub &s, uint32_t rotSlot, uint32_t outSlot, bool loadRot);
  __aicore__ inline void SlabLoad(uint32_t s, uint32_t slot, const Tile &t);
  __aicore__ inline void LoadL0Slab(uint32_t inSlab, uint32_t slot, uint32_t p, const Tile &t);
  __aicore__ inline void DrainQuad(uint32_t qi, uint32_t mq, LocalTensor<float> &c1, uint32_t dstOff);
  __aicore__ inline void Nz2NdByVec(LocalTensor<half> dst, LocalTensor<half> src, uint32_t m1, uint32_t n1);
  __aicore__ inline LocalTensor<half> L0A(uint32_t buf);
  __aicore__ inline LocalTensor<half> L0B(uint32_t buf);
  __aicore__ inline LocalTensor<half> L1A(uint32_t slot);
  __aicore__ inline LocalTensor<half> L1B(uint32_t slot);
  template <HardEvent e>
  __aicore__ inline void Sync();

  uint32_t blockIdx_ = 0;
  uint32_t coreNum_ = 1;
  uint32_t m_ = 0;
  uint32_t k_ = 0;
  uint32_t n_ = 0;
  uint32_t nh_ = 0;
  uint32_t mTiles_ = 0;
  uint32_t textLen_ = 0;
  uint32_t kfAll_ = 0;
  uint32_t m1All_ = 0;
  uint32_t nSlab_ = 0;
  uint32_t head_ = 0;
  uint32_t waveCount_ = 1;
  float epsilon_ = 1e-6f;
  float invD_ = 0.0f;

  GlobalTensor<half> xGm_;
  GlobalTensor<half> wqGm_;
  GlobalTensor<half> wkGm_;
  GlobalTensor<half> gammaQGm_;
  GlobalTensor<half> gammaKGm_;
  GlobalTensor<half> cosGm_;
  GlobalTensor<half> sinGm_;
  GlobalTensor<half> qImgGm_;
  GlobalTensor<half> qTxtGm_;
  GlobalTensor<half> kGm_;
  GlobalTensor<half> kTxtGm_;

  TBuf<TPosition::A1> a1Buf_[3];
  TBuf<TPosition::B1> b1Buf_[3];
  TBuf<TPosition::A2> a2Buf_[2];
  TBuf<TPosition::B2> b2Buf_[2];
  TBuf<TPosition::CO1> c1Buf_;
  TBuf<TPosition::VECCALC> rawBuf_;
  TBuf<TPosition::VECCALC> gBuf_;

  LocalTensor<float> gQE_;
  LocalTensor<float> gQO_;
  LocalTensor<float> gKE_;
  LocalTensor<float> gKO_;

  event_t evInS_[3]{};
  event_t evM_[2]{};
  event_t evL0M_ = EVENT_ID0;
  event_t evRel_ = EVENT_ID0;
  event_t evRotReady_[2]{};
  event_t evRotFree_[2]{};
  event_t evOutReady_[2]{};
  event_t evOutFree_[2]{};
  bool relPending_ = false;
  uint32_t slabPrefCnt_ = 0;
  uint32_t slabBaseSlot_ = 0;
  bool rotUsed_[2]{false, false};
  bool rotReady_[2]{false, false};
  bool outFreePending_[2]{false, false};
  uint32_t rotSlot_ = 0;
  uint32_t outSlot_ = 0;
  Pending pending_;
  OutPending outPend_;
};

}  // namespace FusedQkProjNormRopeNdSplit

#include "fused_qk_proj_norm_rope_nd_split_impl.h"  // NOLINT(build/include_subdir)

namespace FusedQkProjNormRopeNdSplit {

__aicore__ inline void FusedQkProjNormRopeNdSplit::DrainConvertTile(const Tile &t) {
  LocalTensor<float> c1 = c1Buf_.Get<float>();
  LocalTensor<float> drain = rawBuf_.GetWithOffset<float>(kN1 * kM1Sub * kFractalElems, kDrainOff);
  LocalTensor<half> tmp = rawBuf_.GetWithOffset<half>(kStageHalfElems, kConvTmpOff);
  // c1 is ready from the Mmad pipeline; the previous tile's epilogue (V/MTE3)
  // must release the UB staging and scratch regions before draining.
  Sync<HardEvent::M_V>();
  Sync<HardEvent::M_MTE2>();
  Sync<HardEvent::V_MTE2>();
  Sync<HardEvent::MTE3_V>();
  Sync<HardEvent::MTE3_MTE2>();
  for (uint32_t qi = 0; qi < t.qm; ++qi) {
    const uint32_t mq = (qi == 0U) ? ((t.m1 < kM1Sub) ? t.m1 : kM1Sub) : (t.m1 - kM1Sub);
    Sync<HardEvent::V_MTE2>();
    DrainQuad(qi, mq, c1, kDrainOff);
    Sync<HardEvent::MTE2_V>();
    Sync<HardEvent::MTE2_M>();
    const uint32_t elems = 8U * mq * kFractalElems;  // floats per projection
    const uint32_t qOff = (qi == 0U) ? kNdQ0Off : kNdQ1Off;
    const uint32_t kOff = (qi == 0U) ? kNdK0Off : kNdK1Off;
    LocalTensor<half> ndQ = rawBuf_.GetWithOffset<half>(kStageHalfElems, qOff);
    LocalTensor<half> ndK = rawBuf_.GetWithOffset<half>(kStageHalfElems, kOff);
    Cast(tmp, drain[0], RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Nz2NdByVec(ndQ, tmp, mq, 8U);
    PipeBarrier<PIPE_V>();
    Cast(tmp, drain[elems], RoundMode::CAST_NONE, elems);
    PipeBarrier<PIPE_V>();
    Nz2NdByVec(ndK, tmp, mq, 8U);
    PipeBarrier<PIPE_V>();
  }
  // Conversion V reads of tmp (which aliases epilogue out/rot scratch) must
  // complete before a subsequent MTE2 cos/sin prefetch overwrites that region.
  Sync<HardEvent::V_MTE2>();
}

__aicore__ inline void FusedQkProjNormRopeNdSplit::PrefetchRot(const EpSub &s, uint32_t slot) {
  if (rotUsed_[slot]) {
    WaitFlag<HardEvent::V_MTE2>(evRotFree_[slot]);
    rotUsed_[slot] = false;
  }
  LocalTensor<half> rot = rawBuf_.GetWithOffset<half>(2U * kMaxRows * kA, kEpiBase + kEpiRot + slot * kEpiRotSlotBytes);
  LocalTensor<half> cosBuf = rot;
  LocalTensor<half> sinBuf = rot[kMaxRows * kA];
  DataCopy(cosBuf, cosGm_[static_cast<uint64_t>(s.rowLo) * kA], s.rr * kA);
  DataCopy(sinBuf, sinGm_[static_cast<uint64_t>(s.rowLo) * kA], s.rr * kA);
  SetFlag<HardEvent::MTE2_V>(evRotReady_[slot]);
  rotReady_[slot] = true;
  rotUsed_[slot] = true;
}

__aicore__ inline void FusedQkProjNormRopeNdSplit::FlushOut() {
  if (!outPend_.active) {
    return;
  }
  const uint32_t sl = outPend_.slot;
  WaitFlag<HardEvent::V_MTE3>(evOutReady_[sl]);
  LocalTensor<half> out =
    rawBuf_.GetWithOffset<half>(kEpiOutSlotBytes / 2U, kEpiBase + kEpiOut + sl * kEpiOutSlotBytes);
  LocalTensor<half> outReal = out;
  LocalTensor<half> outImag = out[outPend_.rr * kA];
  const uint32_t outGap = (n_ - kA) * static_cast<uint32_t>(sizeof(half)) / 32U;
  DataCopyParams sp;
  sp.blockCount = static_cast<uint16_t>(outPend_.rr);
  sp.blockLen = static_cast<uint16_t>(kA * sizeof(half) / 32U);
  sp.srcStride = 0;
  sp.dstStride = static_cast<uint16_t>(outGap);
  GlobalTensor<half> &gm = *outPend_.outGm;
  DataCopy(gm[outPend_.yBase], outReal, sp);
  DataCopy(gm[outPend_.yBase + kA], outImag, sp);
  if (outPend_.dupTxt) {
    GlobalTensor<half> &tg = *outPend_.txtGm;
    DataCopy(tg[outPend_.txtYBase], outReal, sp);
    DataCopy(tg[outPend_.txtYBase + kA], outImag, sp);
  }
  SetFlag<HardEvent::MTE3_V>(evOutFree_[sl]);
  outFreePending_[sl] = true;
  outPend_.active = false;
}

__aicore__ inline void FusedQkProjNormRopeNdSplit::AdvanceEpilogue() {
  Pending &p = pending_;
  if (!p.active) {
    return;
  }
  const uint32_t mq = (p.qi == 0U) ? ((p.m1 < kM1Sub) ? p.m1 : kM1Sub) : (p.m1 - kM1Sub);
  const uint32_t rows2 = mq * kFractalDim;
  const uint32_t rr = ((rows2 - p.sub) < kMaxRows) ? (rows2 - p.sub) : kMaxRows;
  EpSub cur;
  cur.valid = true;
  cur.tensor = p.tensor;
  cur.head = p.head;
  cur.rowLo = p.mLo + p.qi * kBaseM + p.sub;
  cur.rr = rr;
  cur.sub = p.sub;
  if (p.qi == 0U) {
    cur.ndOff = (p.tensor == 0U) ? kNdQ0Off : kNdK0Off;
  } else {
    cur.ndOff = (p.tensor == 0U) ? kNdQ1Off : kNdK1Off;
  }
  const uint32_t curRot = rotSlot_;
  if (p.tensor == 0U && !rotReady_[curRot]) {
    PrefetchRot(cur, curRot);
  }
  EpilogueSub(cur, curRot, outSlot_, p.tensor == 0U);
  outSlot_ ^= 1U;

  if (p.tensor == 0U) {
    p.tensor = 1U;
  } else {
    p.tensor = 0U;
    p.sub += kMaxRows;
    if (p.sub >= rows2) {
      p.sub = 0;
      ++p.qi;
      if (p.qi >= p.qm) {
        p.active = false;
      }
    }
    rotSlot_ ^= 1U;
  }
  if (p.active && p.tensor == 0U) {
    const uint32_t nmq = (p.qi == 0U) ? ((p.m1 < kM1Sub) ? p.m1 : kM1Sub) : (p.m1 - kM1Sub);
    const uint32_t nrows = nmq * kFractalDim;
    EpSub nxt;
    nxt.valid = true;
    nxt.tensor = 0;
    nxt.head = p.head;
    nxt.rowLo = p.mLo + p.qi * kBaseM + p.sub;
    nxt.rr = ((nrows - p.sub) < kMaxRows) ? (nrows - p.sub) : kMaxRows;
    nxt.ndOff = 0;
    nxt.sub = p.sub;
    PrefetchRot(nxt, rotSlot_);
  }
}

// #lizard forgives
__aicore__ inline void FusedQkProjNormRopeNdSplit::EpilogueSub(const EpSub &s, uint32_t rotSlot, uint32_t outSlot,
                                                               bool loadRot) {
  const uint32_t rr = s.rr;
  if (loadRot) {
    WaitFlag<HardEvent::MTE2_V>(evRotReady_[rotSlot]);
    rotReady_[rotSlot] = false;
  }
  FlushOut();
  if (outFreePending_[outSlot]) {
    WaitFlag<HardEvent::MTE3_V>(evOutFree_[outSlot]);
    outFreePending_[outSlot] = false;
  }
  LocalTensor<half> nd = rawBuf_.GetWithOffset<half>(kStageHalfElems, s.ndOff);
  LocalTensor<half> ndSub = nd[s.sub * kD];
  const LocalTensor<float> &gE = (s.tensor == 0U) ? gQE_ : gKE_;
  const LocalTensor<float> &gO = (s.tensor == 0U) ? gQO_ : gKO_;
  const uint32_t head = s.head;
  const uint32_t rowLo = s.rowLo;

  LocalTensor<float> xf32 = rawBuf_.GetWithOffset<float>(rr * kD, kEpiBase + kEpiXf32);
  LocalTensor<float> sq = rawBuf_.GetWithOffset<float>(rr * kD, kEpiBase + kEpiSq);
  LocalTensor<float> cE = rawBuf_.GetWithOffset<float>(rr * kA, kEpiBase + kEpiCE);
  LocalTensor<float> sE = rawBuf_.GetWithOffset<float>(rr * kA, kEpiBase + kEpiSE);
  LocalTensor<float> cO = rawBuf_.GetWithOffset<float>(rr * kA, kEpiBase + kEpiCO);
  LocalTensor<float> sO = rawBuf_.GetWithOffset<float>(rr * kA, kEpiBase + kEpiSO);
  LocalTensor<half> out =
    rawBuf_.GetWithOffset<half>(kEpiOutSlotBytes / 2U, kEpiBase + kEpiOut + outSlot * kEpiOutSlotBytes);
  LocalTensor<float> red = rawBuf_.GetWithOffset<float>(rr, kEpiBase + kEpiRed);
  LocalTensor<float> invRow = rawBuf_.GetWithOffset<float>(rr, kEpiBase + kEpiInv);
  LocalTensor<float> newton = rawBuf_.GetWithOffset<float>(rr, kEpiBase + kEpiNewton);
  const uint32_t brcbFloats = ((rr + 7U) / 8U) * 8U * kF32PerBlk;
  LocalTensor<float> brcb = rawBuf_.GetWithOffset<float>(brcbFloats, kEpiBase + kEpiBrcb);
  LocalTensor<half> rot =
    rawBuf_.GetWithOffset<half>(2U * kMaxRows * kA, kEpiBase + kEpiRot + rotSlot * kEpiRotSlotBytes);
  LocalTensor<half> cosBuf = rot;
  LocalTensor<half> sinBuf = rot[kMaxRows * kA];

  const LocalTensor<half> &xIn = ndSub;
  const LocalTensor<half> &cosSub = cosBuf;
  const LocalTensor<half> &sinSub = sinBuf;

  Cast(cE, cosSub, RoundMode::CAST_NONE, rr * kA);
  Cast(sE, sinSub, RoundMode::CAST_NONE, rr * kA);
  if (!loadRot) {
    SetFlag<HardEvent::V_MTE2>(evRotFree_[rotSlot]);
  }
  Mul(cO, cE, gO, static_cast<uint64_t>(kA), static_cast<uint8_t>(rr),
      BinaryRepeatParams(1, 1, 1, kRowBlocksF32, kRowBlocksF32, 0));
  Mul(sO, sE, gO, static_cast<uint64_t>(kA), static_cast<uint8_t>(rr),
      BinaryRepeatParams(1, 1, 1, kRowBlocksF32, kRowBlocksF32, 0));
  Mul(cE, cE, gE, static_cast<uint64_t>(kA), static_cast<uint8_t>(rr),
      BinaryRepeatParams(1, 1, 1, kRowBlocksF32, kRowBlocksF32, 0));
  Mul(sE, sE, gE, static_cast<uint64_t>(kA), static_cast<uint8_t>(rr),
      BinaryRepeatParams(1, 1, 1, kRowBlocksF32, kRowBlocksF32, 0));

  Cast(xf32, xIn, RoundMode::CAST_NONE, rr * kD);
  Mul(sq, xf32, xf32, rr * kD);
  PipeBarrier<PIPE_V>();
  SetMaskCount();
  SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<int32_t>(rr * kD));
  BlockReduceSum<float, false>(sq, sq, 1, MASK_PLACEHOLDER, 1, 1, kVcgSrcRepStride);
  PipeBarrier<PIPE_V>();
  SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<int32_t>(rr * (kD / kF32PerBlk)));
  BlockReduceSum<float, false>(sq, sq, 1, MASK_PLACEHOLDER, 1, 1, kVcgSrcRepStride);
  PipeBarrier<PIPE_V>();
  SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<int32_t>(rr * 2U));
  PairReduceSum<float, false>(red, sq, 1, MASK_PLACEHOLDER, 1, 1, kVcgSrcRepStride);
  PipeBarrier<PIPE_V>();
  SetMaskNorm();
  ResetMask();

  Muls(red, red, invD_, rr);
  Adds(red, red, epsilon_, rr);
  Rsqrt(invRow, red, rr);
  Mul(newton, invRow, invRow, rr);
  Mul(newton, newton, red, rr);
  Muls(newton, newton, -0.5f, rr);
  Adds(newton, newton, 1.5f, rr);
  Mul(invRow, invRow, newton, rr);

  PipeBarrier<PIPE_V>();
  const uint8_t brcbRep = static_cast<uint8_t>((rr + 7U) / 8U);
  Brcb<float>(brcb, invRow, brcbRep, BrcbRepeatParams(1, kF32PerBlk));
  PipeBarrier<PIPE_V>();
  Mul<float, false>(
    xf32, xf32, brcb, static_cast<uint64_t>(kA), static_cast<uint8_t>(rr),
    BinaryRepeatParams(1, 1, 0, static_cast<uint8_t>(kFractalDim), static_cast<uint8_t>(kFractalDim), 1));
  Mul<float, false>(
    xf32[kA], xf32[kA], brcb, static_cast<uint64_t>(kA), static_cast<uint8_t>(rr),
    BinaryRepeatParams(1, 1, 0, static_cast<uint8_t>(kFractalDim), static_cast<uint8_t>(kFractalDim), 1));
  PipeBarrier<PIPE_V>();

  LocalTensor<float> xE = sq;
  LocalTensor<float> xO = sq[rr * kA];
  LocalTensor<float> rE = xf32;
  LocalTensor<float> rO = xf32[rr * kA];
  LocalTensor<half> outReal = out;
  LocalTensor<half> outImag = out[rr * kA];
  uint64_t cnt = 0;
  GatherMask(xE, xf32, kPatEven, true, rr * kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
  GatherMask(xO, xf32, kPatOdd, true, rr * kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
  PipeBarrier<PIPE_V>();
  Mul(rE, xE, cE, rr * kA);
  Mul(rO, xO, sO, rr * kA);
  Sub(rE, rE, rO, rr * kA);
  Mul(rO, xE, sE, rr * kA);
  Mul(xE, xO, cO, rr * kA);
  Add(rO, rO, xE, rr * kA);
  Cast(outReal, rE, RoundMode::CAST_NONE, rr * kA);
  Cast(outImag, rO, RoundMode::CAST_NONE, rr * kA);
  SetFlag<HardEvent::V_MTE3>(evOutReady_[outSlot]);
  const uint64_t fullYBase = static_cast<uint64_t>(rowLo) * n_ + static_cast<uint64_t>(head) * kD;
  outPend_.active = true;
  outPend_.slot = outSlot;
  outPend_.rr = rr;
  outPend_.dupTxt = false;
  if (s.tensor == 0U) {
    if (rowLo < textLen_) {
      outPend_.yBase = fullYBase;
      outPend_.outGm = &qTxtGm_;
    } else {
      outPend_.yBase = static_cast<uint64_t>(rowLo - textLen_) * n_ + static_cast<uint64_t>(head) * kD;
      outPend_.outGm = &qImgGm_;
    }
  } else {
    outPend_.yBase = fullYBase;
    outPend_.outGm = &kGm_;
    if (rowLo < textLen_) {
      outPend_.dupTxt = true;
      outPend_.txtYBase = fullYBase;
      outPend_.txtGm = &kTxtGm_;
    }
  }
}

}  // namespace FusedQkProjNormRopeNdSplit

#endif  // OPT_FUSED_QK_PROJ_NORM_ROPE_ND_SPLIT_H
