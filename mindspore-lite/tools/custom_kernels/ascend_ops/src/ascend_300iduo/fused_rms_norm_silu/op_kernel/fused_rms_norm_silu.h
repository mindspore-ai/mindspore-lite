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

#ifndef FUSED_RMS_NORM_SILU_H
#define FUSED_RMS_NORM_SILU_H

#include "kernel_operator.h"                  // NOLINT(build/include_subdir)
#include "fused_rms_norm_silu_tiling_data.h"  // NOLINT(build/include_subdir)

using namespace AscendC;  // NOLINT(build/namespaces)

namespace {                         // NOLINT(build/namespaces_headers)
constexpr uint32_t kPixLanes = 16;  // 16 channels per pixel (C0)
constexpr uint32_t kFp32PerBlk = 8;
// Event IDs must be distinct per event type: on dav_m200 the event-ID space
// is shared, so reusing id 0 across MTE2_V / MTE3_MTE2 races (observed on
// multi-chunk >=2 chunks/core). Pair slots: MTE2_V 0/1, V_MTE3 2/3,
// MTE3_MTE2 4/5, gamma 6.
constexpr uint8_t kEvtMte2V = 0;
constexpr uint8_t kEvtVToMte3 = 2;
constexpr uint8_t kEvtMte3ToMte2 = 4;
constexpr uint8_t kEvtGamma = 6;
constexpr uint8_t kEvtGammaSv = 7;
constexpr uint32_t kGamBlockLen = 128;  // 8 pixels x 16 lanes (full fp16 vector)
constexpr uint32_t kGamReplicates = kGamBlockLen / kPixLanes;
constexpr uint32_t kDoubleBufSlots = 2;
}  // namespace

// FusedRmsNormSilu on NC1HWC0 fp16 [1, C1, H, W, 16], gamma ND fp16 [C].
// Exact fp16 rounding chain of the GE graph (gamma16 is NEGATED pre-folded
// scale*gamma, and onesF is -1.0 so the sign cancels after the final Mul):
//   denom16 = fp16(sqrt_fp32(sum_c x^2)), clamp after sqrt
//   div16   = fp16(x / denom16)
//   t16     = fp16(div16 * (-gamma16)) = -mul16
//   e       = exp_fp32(float(t16)) = exp(-mul16)
//   sig16   = fp16(-1 / (1 + e)) = -sigmoid(mul16)
//   y16     = fp16(t16 * sig16) = fp16(mul16 * sig16)
// Pass 1 (sum of squares) keeps fp32 accumulation; pass 2 uses native fp16
// vector instructions.  Tail chunks (pixels_ % pc_ != 0) are supported: each
// chunk's real pixel count p is copied, while UB planes are padded to
// align8(pc_) pixels so Brcb/WholeReduceSum always see whole 8-pixel groups.
// NOTE: vector repeatTime is [0, 255]; all repeat-based calls split > 128.
namespace FusedRmsNormSilu {
class FusedRmsNormSilu {
 public:
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR y,
                              const tiling_detail::FusedRmsNormSiluTilingData *__restrict tiling, TPipe *pipe) {
    blockIdx_ = GetBlockIdx();
    coreNum_ = tiling->coreNum;
    c1_ = tiling->c1;
    pixels_ = tiling->pixels;
    pc_ = tiling->pc;
    doubleBuf_ = (tiling->reserved0 != 0) ? 1u : 0u;
    c_ = c1_ * kPixLanes;
    pcPad_ = ((pc_ + kFp32PerBlk - 1u) / kFp32PerBlk) * kFp32PerBlk;
    nPad_ = pcPad_ * kPixLanes;
    chunks_ = (pixels_ + pc_ - 1u) / pc_;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gamma));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));

    const uint32_t chunkStart = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx_) * chunks_) / coreNum_);
    const uint32_t chunkEnd = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx_ + 1) * chunks_) / coreNum_);
    chunkStart_ = chunkStart;
    chunkEnd_ = chunkEnd;

    pipe->InitBuffer(xHBuf_, (doubleBuf_ ? 2u : 1u) * c1_ * nPad_ * sizeof(half));
    pipe->InitBuffer(xFBuf_, nPad_ * sizeof(float));
    pipe->InitBuffer(accBuf_, nPad_ * sizeof(float));
    pipe->InitBuffer(onesFBuf_, nPad_ * sizeof(float));
    pipe->InitBuffer(sigHBuf_, nPad_ * sizeof(half));
    pipe->InitBuffer(denomTileHBuf_, nPad_ * sizeof(half));
    pipe->InitBuffer(sumRowBuf_, pcPad_ * sizeof(float));
    pipe->InitBuffer(denomHBuf_, pcPad_ * sizeof(half));
    pipe->InitBuffer(gammaHBuf_, c_ * sizeof(half));
    pipe->InitBuffer(gammaBlockHBuf_, c1_ * kGamBlockLen * sizeof(half));

    xH_ = xHBuf_.Get<half>();
    xF_ = xFBuf_.Get<float>();
    acc_ = accBuf_.Get<float>();
    onesF_ = onesFBuf_.Get<float>();
    sigH_ = sigHBuf_.Get<half>();
    denomTileH_ = denomTileHBuf_.Get<half>();
    sumRow_ = sumRowBuf_.Get<float>();
    denomH_ = denomHBuf_.Get<half>();
    gammaH_ = gammaHBuf_.Get<half>();
    gammaBlockH_ = gammaBlockHBuf_.Get<half>();
  }

  __aicore__ inline void Process() {
    if (chunkStart_ >= chunkEnd_) {
      return;
    }
    LoadGamma();
    Duplicate(onesF_, -1.0f, static_cast<int32_t>(nPad_));
    if (!doubleBuf_) {
      bool first = true;
      for (uint32_t chunk = chunkStart_; chunk < chunkEnd_; ++chunk) {
        if (!first) {
          WaitFlag<HardEvent::MTE3_MTE2>(kEvtMte3ToMte2);
        }
        first = false;
        const uint32_t p0 = chunk * pc_;
        const uint32_t p = ChunkPixels(chunk);
        LoadChunk(0, p0, p);
        ComputeChunk(0, p);
        SetFlag<HardEvent::V_MTE3>(kEvtVToMte3);
        WaitFlag<HardEvent::V_MTE3>(kEvtVToMte3);
        StoreChunk(0, p0, p);
        SetFlag<HardEvent::MTE3_MTE2>(kEvtMte3ToMte2);
      }
      WaitFlag<HardEvent::MTE3_MTE2>(kEvtMte3ToMte2);
      return;
    }
    const uint32_t count = chunkEnd_ - chunkStart_;
    LoadChunk(0, chunkStart_ * pc_, ChunkPixels(chunkStart_));
    SetFlag<HardEvent::MTE2_V>(kEvtMte2V);
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t cur = i & 1u;
      const uint32_t nxt = cur ^ 1u;
      if (i + 1 < count) {
        if (i >= 1) {
          WaitFlag<HardEvent::MTE3_MTE2>(kEvtMte3ToMte2 + nxt);
        }
        const uint32_t nchunk = chunkStart_ + i + 1;
        LoadChunk(nxt, nchunk * pc_, ChunkPixels(nchunk));
        SetFlag<HardEvent::MTE2_V>(kEvtMte2V + nxt);
      }
      WaitFlag<HardEvent::MTE2_V>(kEvtMte2V + cur);
      const uint32_t chunk = chunkStart_ + i;
      ComputeChunk(cur, ChunkPixels(chunk));
      SetFlag<HardEvent::V_MTE3>(kEvtVToMte3 + cur);
      WaitFlag<HardEvent::V_MTE3>(kEvtVToMte3 + cur);
      StoreChunk(cur, chunk * pc_, ChunkPixels(chunk));
      SetFlag<HardEvent::MTE3_MTE2>(kEvtMte3ToMte2 + cur);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(kEvtMte3ToMte2);
    if (count >= kDoubleBufSlots) {
      WaitFlag<HardEvent::MTE3_MTE2>(kEvtMte3ToMte2 + 1);
    }
  }

 private:
  __aicore__ inline uint32_t ChunkPixels(uint32_t chunk) const {
    const uint32_t p0 = chunk * pc_;
    const uint32_t rem = pixels_ - p0;
    return (rem < pc_) ? rem : pc_;
  }

  __aicore__ inline void LoadGamma() {
    DataCopy(gammaH_, gammaGm_, c_);
    SetFlag<HardEvent::MTE2_S>(kEvtGamma);
    WaitFlag<HardEvent::MTE2_S>(kEvtGamma);
    // Expand each 16-lane gamma block to 128 lanes (8 identical blocks) so
    // pass-2 Mul can use the full fp16 vector width instead of 16-lane repeats.
    for (uint32_t c1 = 0; c1 < c1_; ++c1) {
      for (uint32_t lane = 0; lane < kPixLanes; ++lane) {
        const half g = gammaH_.GetValue(c1 * kPixLanes + lane);
        for (uint32_t j = 0; j < kGamReplicates; ++j) {
          gammaBlockH_.SetValue(c1 * kGamBlockLen + j * kPixLanes + lane, g);
        }
      }
    }
    SetFlag<HardEvent::S_V>(kEvtGammaSv);
    WaitFlag<HardEvent::S_V>(kEvtGammaSv);
  }

  __aicore__ inline void LoadChunk(uint32_t buf, uint32_t p0, uint32_t p) {
    const uint32_t len = p * kPixLanes;
    const uint32_t base = buf * c1_ * nPad_;
    for (uint32_t c1 = 0; c1 < c1_; ++c1) {
      const uint64_t ofs = (static_cast<uint64_t>(c1) * pixels_ + p0) * kPixLanes;
      DataCopy(xH_[base + c1 * nPad_], xGm_[ofs], len);
    }
    if (!doubleBuf_) {
      SetFlag<HardEvent::MTE2_V>(kEvtMte2V);
      WaitFlag<HardEvent::MTE2_V>(kEvtMte2V);
    }
  }

  __aicore__ inline void StoreChunk(uint32_t buf, uint32_t p0, uint32_t p) {
    const uint32_t len = p * kPixLanes;
    const uint32_t base = buf * c1_ * nPad_;
    for (uint32_t c1 = 0; c1 < c1_; ++c1) {
      const uint64_t ofs = (static_cast<uint64_t>(c1) * pixels_ + p0) * kPixLanes;
      DataCopy(yGm_[ofs], xH_[base + c1 * nPad_], len);
    }
  }

  __aicore__ inline void ComputeChunk(uint32_t buf, uint32_t p) {
    const uint32_t pPad = ((p + kFp32PerBlk - 1u) / kFp32PerBlk) * kFp32PerBlk;
    const uint32_t n = pPad * kPixLanes;
    const uint32_t xbase = buf * c1_ * nPad_;
    // Pass 1: sum of squares per pixel in fp32 (same order as GE small-H).
    Duplicate(acc_, 0.0f, static_cast<int32_t>(n));
    for (uint32_t c1 = 0; c1 < c1_; ++c1) {
      const uint32_t plane = xbase + c1 * nPad_;
      Cast(xF_, xH_[plane], RoundMode::CAST_NONE, static_cast<int32_t>(n));
      MulAddDst(acc_, xF_, xF_, static_cast<int32_t>(n));
    }
    // repeatTime range is [0, 255]: split when pPad > 128.
    for (uint32_t done = 0; done < pPad; done += kGamBlockLen) {
      const uint32_t r = (pPad - done < 128) ? (pPad - done) : 128;
      WholeReduceSum(sumRow_[done], acc_[done * kPixLanes], kPixLanes, r, 1, 1, 2);
    }

    // denom = fp16(sqrt_fp32(sum)), clamp at 1e-12.
    Sqrt(sumRow_, sumRow_, static_cast<int32_t>(pPad));
    Maxs(sumRow_, sumRow_, 1e-12f, static_cast<int32_t>(pPad));
    Cast(denomH_, sumRow_, RoundMode::CAST_NONE, static_cast<int32_t>(pPad));

    // Broadcast denom16 over the 16 lanes of each pixel directly in fp16.
    Brcb(denomTileH_, denomH_, static_cast<uint8_t>(pPad / kFp32PerBlk), BrcbRepeatParams(1, kFp32PerBlk));

    // Pass 2: native fp16 Div -> Mul(-gamma) -> Sigmoid -> Mul.
    for (uint32_t c1 = 0; c1 < c1_; ++c1) {
      const uint32_t base = xbase + c1 * nPad_;
      Div(xH_[base], xH_[base], denomTileH_, static_cast<int32_t>(n));
      for (uint32_t done = 0; done < pPad; done += 128) {
        const uint32_t r = (pPad - done < 128) ? (pPad - done) : 128;
        // mask=128 half (8 pixels) per repeat; pPad is a multiple of 8.
        const uint8_t reps = static_cast<uint8_t>(r / 8);
        Mul(xH_[base + done * kPixLanes], xH_[base + done * kPixLanes], gammaBlockH_[c1 * kGamBlockLen],
            static_cast<uint64_t>(kGamBlockLen), reps, BinaryRepeatParams(1, 1, 1, kGamReplicates, kGamReplicates, 0));
      }
      Cast(xF_, xH_[base], RoundMode::CAST_NONE, static_cast<int32_t>(n));
      Exp(xF_, xF_, static_cast<int32_t>(n));
      Adds(xF_, xF_, 1.0f, static_cast<int32_t>(n));
      Div(xF_, onesF_, xF_, static_cast<int32_t>(n));
      Cast(sigH_, xF_, RoundMode::CAST_NONE, static_cast<int32_t>(n));
      Mul(xH_[base], xH_[base], sigH_, static_cast<int32_t>(n));
    }
  }

  uint32_t blockIdx_ = 0;
  uint32_t coreNum_ = 1;
  uint32_t c1_ = 0;
  uint32_t c_ = 0;
  uint32_t pixels_ = 0;
  uint32_t pc_ = 0;
  uint32_t pcPad_ = 0;
  uint32_t chunks_ = 0;
  uint32_t chunkStart_ = 0;
  uint32_t chunkEnd_ = 0;
  uint32_t doubleBuf_ = 0;
  uint32_t nPad_ = 0;

  GlobalTensor<half> xGm_;
  GlobalTensor<half> gammaGm_;
  GlobalTensor<half> yGm_;

  TBuf<TPosition::VECCALC> xHBuf_;
  TBuf<TPosition::VECCALC> xFBuf_;
  TBuf<TPosition::VECCALC> accBuf_;
  TBuf<TPosition::VECCALC> onesFBuf_;
  TBuf<TPosition::VECCALC> sigHBuf_;
  TBuf<TPosition::VECCALC> denomTileHBuf_;
  TBuf<TPosition::VECCALC> sumRowBuf_;
  TBuf<TPosition::VECCALC> denomHBuf_;
  TBuf<TPosition::VECCALC> gammaHBuf_;
  TBuf<TPosition::VECCALC> gammaBlockHBuf_;

  LocalTensor<half> xH_;
  LocalTensor<float> xF_;
  LocalTensor<float> acc_;
  LocalTensor<float> onesF_;
  LocalTensor<half> sigH_;
  LocalTensor<half> denomTileH_;
  LocalTensor<float> sumRow_;
  LocalTensor<half> denomH_;
  LocalTensor<half> gammaH_;
  LocalTensor<half> gammaBlockH_;
};

}  // namespace FusedRmsNormSilu

#endif  // FUSED_RMS_NORM_SILU_H
