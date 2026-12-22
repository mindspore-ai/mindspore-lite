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

#ifndef FUSED_DUPLICATE_UPSAMPLE_H
#define FUSED_DUPLICATE_UPSAMPLE_H

#include "kernel_operator.h"                       // NOLINT(build/include_subdir)
#include "fused_duplicate_upsample_tiling_data.h"  // NOLINT(build/include_subdir)

using namespace AscendC;  // NOLINT(build/namespaces)

namespace {                         // NOLINT(build/namespaces_headers)
constexpr uint32_t kPixLanes = 16;  // 16 fp16 channels per NC1HWC0 pixel
constexpr uint32_t kModePlain = 0;
constexpr uint32_t kModeSel = 1;
constexpr uint32_t kModeHalf = 2;
// Keep TransDataTo5HD repeat count >= kDoubleBufSlots (dav_m200 repeatTimes==1 corrupts
// UB output); must match the host tiling padding floor.
constexpr uint32_t kMinTransPixPad = 32;
constexpr uint32_t kFractalDim = 16;  // TransDataTo5HD 16x16 fractal side
constexpr uint32_t kDoubleBufSlots = 2;
// dav_m200 shares the event-ID space across event types: keep pairs distinct.
constexpr uint8_t kEvtMte2Mte3 = 0;
constexpr uint8_t kEvtMte3Mte2 = 2;
constexpr uint8_t kEvtMte2V = 0;    // per input slot (0,1)
constexpr uint8_t kEvtVToMte3 = 2;  // per output slot (2,3)
constexpr uint8_t kEvtMte3V = 4;    // per output slot (4,5)
constexpr uint8_t kEvtVToMte2 = 6;  // per input slot (6,7)
}  // namespace

// Unified nearest-neighbor duplication / channel folding on NC1HWC0 fp16
// [N, C1, H, W, 16], optionally restricted to a source crop (origin oh/ow,
// length lh/lw) so an upstream Slice folds in.
//   mode 0 (plain): [N, C1, H, W, 16] -> [N, C1, 2H, 2W, 16].
//     Work unit = one cropped input row (plane, row); two strided MTE2 copies
//     build the expanded 2W-pixel row in UB (blockCount=lw, blockLen=1 pixel
//     = 32B, dst gap=1 pixel -> even/odd); two contiguous MTE3 copies write
//     output rows 2h and 2h+1. Double-buffered row load/store.
//   mode 1 (sel): keep odd channels (C -> C/2) then 2x2 spatial duplicate:
//     [N, C1_in, H, W, 16] -> [N, C1_in/2, 2H, 2W, 16].
//     Output block b (channels 16b..16b+15) consumes input blocks 2b/2b+1;
//     lanes 0..7 take odd lanes of 2b, lanes 8..15 odd lanes of 2b+1.
//   mode 2 (half): channel pairs (2c, 2c+1) become output rows (2h, 2h+1) of
//     output channel c and the width is doubled:
//     [N, C1_in, H, W, 16] -> [N, C1_in/2, 2H, 2W, 16].
//     Output channel c row 2h uses input channel 2c row h; row 2h+1 uses
//     input channel 2c+1 row h; each column is duplicated.
// Mode 1/2 share the pure TransDataTo5HD vector path:
//   * MTE2 strided copies duplicate each input pixel into a 2W-pixel UB row
//     for input block 2b (row A) and 2b+1 (row B) (same trick as mode 0);
//   * T(A)/T(B) = transpose of 16-pixel tiles (rows = lanes, cols = pixels);
//   * second transpose selects virtual lane rows 2L+parity from T(A) (L<8)
//     and T(B) (L>=8): sel writes parity=1 to one row reused for output rows
//     2h/2h+1; half writes parity=0 and parity=1 into two output rows;
//   * MTE3 stores the output row pair.
// Work unit = (n, b, cropped input row); double-buffered input/output slots.
namespace FusedDuplicateUpsample {
class FusedDuplicateUpsample {
 public:
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                              const tiling_detail::FusedDuplicateUpsampleTilingData *__restrict tiling, TPipe *pipe) {
    blockIdx_ = GetBlockIdx();
    coreNum_ = tiling->coreNum;
    mode_ = tiling->mode;
    n_ = tiling->n;
    c1In_ = tiling->c1In;
    c1Out_ = tiling->c1Out;
    h_ = tiling->h;
    w_ = tiling->w;
    tasks_ = tiling->tasks;
    srcH_ = tiling->srcH;
    srcW_ = tiling->srcW;
    oh_ = tiling->oh;
    ow_ = tiling->ow;
    outW_ = 2u * w_;
    outH_ = 2u * h_;
    outElemsRow_ = outW_ * kPixLanes;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));

    if (mode_ == kModePlain) {
      planes_ = n_ * c1Out_;
      rows_ = tasks_;
      rowStart_ = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx_) * rows_) / coreNum_);
      rowEnd_ = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx_ + 1) * rows_) / coreNum_);
      pipe->InitBuffer(yBuf_, 2u * outElemsRow_ * sizeof(half));
      yUb_ = yBuf_.Get<half>();
      return;
    }

    nPixPad_ = ((outW_ + 15u) / 16u) * 16u;
    if (nPixPad_ < kMinTransPixPad) {
      nPixPad_ = kMinTransPixPad;
    }
    nTiles_ = static_cast<uint8_t>(nPixPad_ / 16u);
    rowPadElems_ = nPixPad_ * kPixLanes;
    tPlaneElems_ = nPixPad_ * 16u;  // 16 lanes x nPixPad pixels
    taskStart_ = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx_) * tasks_) / coreNum_);
    taskEnd_ = static_cast<uint32_t>((static_cast<uint64_t>(blockIdx_ + 1) * tasks_) / coreNum_);

    pipe->InitBuffer(xBuf_, 2u * 2u * rowPadElems_ * sizeof(half));
    const uint32_t ySlotRows = (mode_ == kModeSel) ? 1u : 2u;
    pipe->InitBuffer(yBuf_, 2u * ySlotRows * rowPadElems_ * sizeof(half));
    pipe->InitBuffer(tBuf_, 2u * tPlaneElems_ * sizeof(half));
    xUb_ = xBuf_.Get<half>();
    yUb_ = yBuf_.Get<half>();
    tUb_ = tBuf_.Get<half>();
  }

  __aicore__ inline void Process() {
    if (mode_ == kModePlain) {
      ProcessPlain();
    } else if (mode_ == kModeSel || mode_ == kModeHalf) {
      ProcessTranspose();
    }
  }

 private:
  // ------------------------------------------------------------------ mode 0
  __aicore__ inline void ProcessPlain() {
    if (rowStart_ >= rowEnd_) {
      return;
    }
    const uint32_t count = rowEnd_ - rowStart_;
    LoadRow(0, rowStart_);
    SetFlag<HardEvent::MTE2_MTE3>(kEvtMte2Mte3);
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t cur = i & 1u;
      const uint32_t nxt = cur ^ 1u;
      if (i + 1 < count) {
        if (i >= 1) {
          WaitFlag<HardEvent::MTE3_MTE2>(kEvtMte3Mte2 + nxt);
        }
        LoadRow(nxt, rowStart_ + i + 1);
        SetFlag<HardEvent::MTE2_MTE3>(kEvtMte2Mte3 + nxt);
      }
      WaitFlag<HardEvent::MTE2_MTE3>(kEvtMte2Mte3 + cur);
      StoreRow(cur, rowStart_ + i);
      SetFlag<HardEvent::MTE3_MTE2>(kEvtMte3Mte2 + cur);
    }
    WaitFlag<HardEvent::MTE3_MTE2>(kEvtMte3Mte2);
    if (count >= kDoubleBufSlots) {
      WaitFlag<HardEvent::MTE3_MTE2>(kEvtMte3Mte2 + 1);
    }
  }

  __aicore__ inline void LoadRow(uint32_t slot, uint32_t task) {
    const uint32_t plane = task / h_;
    const uint32_t row = task - plane * h_;
    const uint64_t src =
      (static_cast<uint64_t>(plane) * srcH_ * srcW_ + static_cast<uint64_t>(oh_ + row) * srcW_ + ow_) * kPixLanes;
    const uint32_t base = slot * outElemsRow_;
    // blockLen=1 (one 16-half pixel), dst gap=1 -> writes blocks 0,2,4,...;
    // then offset by one pixel writes blocks 1,3,5,... with the same input.
    DataCopyParams evenParams(static_cast<uint16_t>(w_), 1, 0, 1);
    DataCopy(yUb_[base], xGm_[src], evenParams);
    DataCopy(yUb_[base + kPixLanes], xGm_[src], evenParams);
  }

  __aicore__ inline void StoreRow(uint32_t slot, uint32_t task) {
    const uint32_t plane = task / h_;
    const uint32_t row = task - plane * h_;
    const uint64_t outH = static_cast<uint64_t>(outH_);
    const uint64_t outRow0 = static_cast<uint64_t>(plane) * outH * outW_ + static_cast<uint64_t>(2u * row) * outW_;
    const uint64_t dst0 = outRow0 * kPixLanes;
    const uint64_t dst1 = (outRow0 + outW_) * kPixLanes;
    const uint32_t base = slot * outElemsRow_;
    DataCopy(yGm_[dst0], yUb_[base], outElemsRow_);
    DataCopy(yGm_[dst1], yUb_[base], outElemsRow_);
  }

  // -------------------------------------------------------------- mode 1 / 2
  __aicore__ inline void ProcessTranspose() {
    if (taskStart_ >= taskEnd_) {
      return;
    }
    const uint32_t count = taskEnd_ - taskStart_;
    LoadTask(0, taskStart_);
    SetFlag<HardEvent::MTE2_V>(kEvtMte2V);
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t cur = i & 1u;
      const uint32_t nxt = cur ^ 1u;
      if (i + 1 < count) {
        if (i >= 1) {
          WaitFlag<HardEvent::V_MTE2>(kEvtVToMte2 + nxt);
        }
        LoadTask(nxt, taskStart_ + i + 1);
        SetFlag<HardEvent::MTE2_V>(kEvtMte2V + nxt);
      }
      WaitFlag<HardEvent::MTE2_V>(kEvtMte2V + cur);
      if (i >= kDoubleBufSlots) {
        WaitFlag<HardEvent::MTE3_V>(kEvtMte3V + cur);
      }
      TransformTask(cur);
      SetFlag<HardEvent::V_MTE2>(kEvtVToMte2 + cur);
      SetFlag<HardEvent::V_MTE3>(kEvtVToMte3 + cur);
      WaitFlag<HardEvent::V_MTE3>(kEvtVToMte3 + cur);
      StoreTask(cur, taskStart_ + i);
      SetFlag<HardEvent::MTE3_V>(kEvtMte3V + cur);
    }
    WaitFlag<HardEvent::MTE3_V>(kEvtMte3V);
    if (count >= kDoubleBufSlots) {
      WaitFlag<HardEvent::MTE3_V>(kEvtMte3V + 1);
    }
    WaitFlag<HardEvent::V_MTE2>(kEvtVToMte2 + ((count - 1u) & 1u));
    if (count >= kDoubleBufSlots) {
      WaitFlag<HardEvent::V_MTE2>(kEvtVToMte2 + ((count - 2u) & 1u));
    }
  }

  __aicore__ inline void LoadTask(uint32_t slot, uint32_t task) {
    const uint32_t planeOut = task / h_;
    const uint32_t row = task - planeOut * h_;
    const uint32_t n = planeOut / c1Out_;
    const uint32_t b = planeOut - n * c1Out_;
    const uint64_t blockElems = static_cast<uint64_t>(srcH_) * srcW_ * kPixLanes;
    const uint64_t srcA = (static_cast<uint64_t>(n) * c1In_ + 2u * b) * blockElems +
                          (static_cast<uint64_t>(oh_ + row) * srcW_ + ow_) * kPixLanes;
    const uint64_t srcB = srcA + blockElems;
    const uint32_t baseA = slot * 2u * rowPadElems_;
    const uint32_t baseB = baseA + rowPadElems_;
    DataCopyParams dupParams(static_cast<uint16_t>(w_), 1, 0, 1);
    DataCopy(xUb_[baseA], xGm_[srcA], dupParams);
    DataCopy(xUb_[baseA + kPixLanes], xGm_[srcA], dupParams);
    DataCopy(xUb_[baseB], xGm_[srcB], dupParams);
    DataCopy(xUb_[baseB + kPixLanes], xGm_[srcB], dupParams);
  }

  __aicore__ inline void TransposeInputToT(uint32_t xBase, uint32_t tBase) {
    uint64_t dstList[kFractalDim];
    uint64_t srcList[kFractalDim];
    for (uint32_t q = 0; q < kFractalDim; ++q) {
      srcList[q] = static_cast<uint64_t>(xUb_[xBase + q * kPixLanes].GetPhyAddr());
    }
    for (uint32_t l = 0; l < kFractalDim; ++l) {
      dstList[l] = static_cast<uint64_t>(tUb_[tBase + l * nPixPad_].GetPhyAddr());
    }
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;
    params.repeatTimes = nTiles_;
    params.dstRepStride = 1;
    params.srcRepStride = kFractalDim;
    TransDataTo5HD<half>(dstList, srcList, params);
  }

  // virtual lane rows = 2L+parity from T(A) (L<8) / T(B) (L>=8) -> output row.
  __aicore__ inline void TransposeTToOut(uint32_t tBaseA, uint32_t tBaseB, uint32_t yBase, uint32_t parity) {
    uint64_t dstList[kFractalDim];
    uint64_t srcList[kFractalDim];
    for (uint32_t l = 0; l < kFractalDim; ++l) {
      uint32_t rowIndex;
      uint32_t planeBase;
      if (l < 8u) {
        rowIndex = 2u * l + parity;
        planeBase = tBaseA;
      } else {
        rowIndex = 2u * (l - 8u) + parity;
        planeBase = tBaseB;
      }
      srcList[l] = static_cast<uint64_t>(tUb_[planeBase + rowIndex * nPixPad_].GetPhyAddr());
    }
    for (uint32_t q = 0; q < kFractalDim; ++q) {
      dstList[q] = static_cast<uint64_t>(yUb_[yBase + q * kPixLanes].GetPhyAddr());
    }
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;
    params.repeatTimes = nTiles_;
    params.dstRepStride = kFractalDim;
    params.srcRepStride = 1;
    TransDataTo5HD<half>(dstList, srcList, params);
  }

  __aicore__ inline void TransformTask(uint32_t slot) {
    const uint32_t xBaseA = slot * 2u * rowPadElems_;
    const uint32_t xBaseB = xBaseA + rowPadElems_;
    const uint32_t tBaseA = 0;
    const uint32_t tBaseB = tPlaneElems_;
    TransposeInputToT(xBaseA, tBaseA);
    TransposeInputToT(xBaseB, tBaseB);
    if (mode_ == kModeSel) {
      const uint32_t yBase = slot * rowPadElems_;
      TransposeTToOut(tBaseA, tBaseB, yBase, 1u);
    } else {
      const uint32_t yBase = slot * 2u * rowPadElems_;
      TransposeTToOut(tBaseA, tBaseB, yBase, 0u);
      TransposeTToOut(tBaseA, tBaseB, yBase + rowPadElems_, 1u);
    }
  }

  __aicore__ inline void StoreTask(uint32_t slot, uint32_t task) {
    const uint32_t planeOut = task / h_;
    const uint32_t row = task - planeOut * h_;
    const uint32_t n = planeOut / c1Out_;
    const uint32_t b = planeOut - n * c1Out_;
    const uint64_t outBlockElems = static_cast<uint64_t>(outH_) * outW_ * kPixLanes;
    const uint64_t outBase = (static_cast<uint64_t>(n) * c1Out_ + b) * outBlockElems;
    const uint64_t row0 = outBase + static_cast<uint64_t>(2u * row) * outElemsRow_;
    const uint64_t row1 = row0 + outElemsRow_;
    if (mode_ == kModeSel) {
      const uint32_t base = slot * rowPadElems_;
      DataCopy(yGm_[row0], yUb_[base], outElemsRow_);
      DataCopy(yGm_[row1], yUb_[base], outElemsRow_);
    } else {
      const uint32_t base = slot * 2u * rowPadElems_;
      DataCopy(yGm_[row0], yUb_[base], outElemsRow_);
      DataCopy(yGm_[row1], yUb_[base + rowPadElems_], outElemsRow_);
    }
  }

  uint32_t blockIdx_ = 0;
  uint32_t coreNum_ = 1;
  uint32_t mode_ = 0;
  uint32_t n_ = 1;
  uint32_t c1In_ = 0;
  uint32_t c1Out_ = 0;
  uint32_t h_ = 0;
  uint32_t w_ = 0;
  uint32_t tasks_ = 0;
  uint32_t srcH_ = 0;
  uint32_t srcW_ = 0;
  uint32_t oh_ = 0;
  uint32_t ow_ = 0;
  uint32_t outW_ = 0;
  uint32_t outH_ = 0;
  uint32_t outElemsRow_ = 0;
  uint32_t planes_ = 0;
  uint32_t rows_ = 0;
  uint32_t rowStart_ = 0;
  uint32_t rowEnd_ = 0;
  uint32_t nPixPad_ = 0;
  uint32_t rowPadElems_ = 0;
  uint32_t tPlaneElems_ = 0;
  uint8_t nTiles_ = 0;
  uint32_t taskStart_ = 0;
  uint32_t taskEnd_ = 0;

  GlobalTensor<half> xGm_;
  GlobalTensor<half> yGm_;
  TBuf<TPosition::VECCALC> xBuf_;
  TBuf<TPosition::VECCALC> yBuf_;
  TBuf<TPosition::VECCALC> tBuf_;
  LocalTensor<half> xUb_;
  LocalTensor<half> yUb_;
  LocalTensor<half> tUb_;
};
}  // namespace FusedDuplicateUpsample

#endif  // FUSED_DUPLICATE_UPSAMPLE_H
