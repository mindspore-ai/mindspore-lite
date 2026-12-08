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

#ifndef FUSED_QK_NORM_ROPE_INTERLEAVED_H
#define FUSED_QK_NORM_ROPE_INTERLEAVED_H

#include "kernel_operator.h"                             // NOLINT(build/include_subdir)
#include "fused_qk_norm_rope_interleaved_tiling_data.h"  // NOLINT(build/include_subdir)

using namespace AscendC;  // NOLINT(build/namespaces)

namespace FusedQKNormRopeInterleaved {

// ---------------------------------------------------------------------------
// Per-head RMSNorm (qk_norm) + GPT-J *interleaved* RoPE + BSH->BNSD transpose,
// for Atlas 300I Duo (dav_m200). Pure-vector kernel (AICore task). New op; the
// sibling FusedQKNormRopeBSH (NeoX rotate-half, BSH out) is untouched.
//
// Math per head h and row m (x = the head slice), fp32 throughout, one fp16
// rounding at the very end:
//   rms = rsqrt(mean_d(x^2) + eps)                       # eps carries block.norm_q.eps
//   u   = x * rms * gamma[d]
//   y[2i]   = u[2i]  *c[pos,i] - u[2i+1]*s[pos,i]          # A = D/2 = 64 pairs
//   y[2i+1] = u[2i]  *s[pos,i] + u[2i+1]*c[pos,i]
// Output y is written straight into [B, Nh, S, D] fp16 (the BSH->BNSD transpose
// is folded into the store; no separate transpose kernel).
//
// Tile = [b, s-chunk of 16 rows]; inside a tile ALL Nh heads of those 16 rows
// are processed (the 16 rows x Nh*D read is one contiguous 16*H slab, and the
// cos/sin rows are loaded/cast once and reused across heads).
//
// Interleaved-pair handling without any element-level permute of u:
//   GatherMask pattern 1/2  split u -> E (even d, A values) / O (odd d, A
//     values) compacted per row (production kv_rms_norm_rope_cache idiom).
//   6 fp32 plain ops (4 Mul + Sub + Add) -> outE, outO per row in fp32.
//   Single fp16 Cast of outE/outO (the only rounding).
//   FP16 block interleave: 16 lanes => exactly one 32B block per (pair, lane),
//     so re-interleaving outE/outO is a block-granular stride-2 write, which
//     IS expressible (Adds with dstRepStride=2 + mask=16).
//   Two vnchwconv_transpose (TransDataTo5HD, b16) turn [16 rows, A] into
//     [A pairs, 16 lanes] and back, using the sibling kernel's proven stride
//     pairs (InterleaveRow / DeinterleaveRow).
//
// Row reduction (across D=128) uses the fused_rms_norm_nz vcgadd ladder:
// whole-tile BlockReduceSum (counter mask) collapses each 32B block to one
// slot (128 -> 16 -> 2 per row), then a 1-fold lane reduction; the invRms
// chain (Sqrt/Reciprocal + 2 Newton, dav_m200's native sqrt/rcp are ~2.8e-3).
//
// Sync model: cross-pipe only (E0 MTE2_V, E1 V_MTE2, E2 V_MTE3, E3 MTE3_V);
// all V work is an in-order RAW chain (no V PipeBarrier). MTE3 outNat is
// double buffered so store(h) overlaps compute(h+1).
// ---------------------------------------------------------------------------
constexpr uint32_t kD = 128;              // head_dim (fixed)
constexpr uint32_t kA = kD / 2;           // rope half / pair count = 64
constexpr uint32_t kLanes = 16;           // vnchwconv streams == rows per tile
constexpr uint32_t kRowBlocksF32 = 8;     // 32B blocks per 64-fp32 rope/eo row (kA / 8)
constexpr uint32_t kF32PerBlk = 8;        // fp32 per 32B block
constexpr int32_t kVcgSrcRepStride = 8;   // BlockReduceSum tuple (rms_norm_nz verbatim)
constexpr uint8_t kBlkStride8 = 8;        // 32B block stride of a 64-lane fp32 row
constexpr uint8_t kInterleaveStride = 2;  // even/odd pair stride in the transposes
constexpr uint32_t kBufferDepth = 2;      // xIn/outNat double buffer
constexpr uint32_t kNewtonSteps = 1;

constexpr uint8_t kPatEven = 1;  // GatherMask preset pattern (see README risk R1)
constexpr uint8_t kPatOdd = 2;

// event ids (one channel each, strict 1:1 set/wait). Two channels per
// direction so the double-buffered pipeline never merges a set with the
// other buffer's wait.
// Event channels are two contiguous ids per direction, indexed by buffer
// (a global constexpr array is rejected in aicore functions on dav_m200).
constexpr uint8_t kEvtMte2VBase = 0;    // MTE2_V : x tile of buffer b landed
constexpr uint8_t kEvtVToMte2Base = 2;  // V_MTE2 : compute freed xIn[b]
constexpr uint8_t kEvtVToMte3Base = 4;  // V_MTE3 : outNat[b] ready
constexpr uint8_t kEvtMte3VBase = 6;    // MTE3_V : outNat[b] drained

template <typename TIn>
class FusedQKNormRopeInterleaved {
 public:
  // Scalar members carry in-class initializers; Init() fills the per-node
  // configuration and BuildTransposeLists() fills the vnchwconv address lists.
  __aicore__ inline FusedQKNormRopeInterleaved() = default;

  __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR cos, GM_ADDR sin, GM_ADDR y,
                              const tiling_detail::FusedQKNormRopeInterleavedTilingData *__restrict tiling,
                              TPipe *pipe) {
    blockIdx_ = GetBlockIdx();
    coreNum_ = tiling->coreNum;
    b_ = tiling->b;
    s_ = tiling->s;
    h_ = tiling->h;
    nh_ = tiling->nh;
    d_ = tiling->d;
    epsilon_ = tiling->epsilon;
    invD_ = tiling->invD;
    rowBlock_ = tiling->rowBlock;  // == kLanes
    sChunks_ = (s_ + rowBlock_ - 1) / rowBlock_;

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(x));
    gGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(gamma));
    cosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(cos));
    sinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ TIn *>(sin));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));

    const uint32_t tIn = sizeof(TIn);
    // x staging (TIn) + fp32 work. Two xIn buffers: the load of head h+2
    // overlaps the compute/store of heads h, h+1.
    pipe->InitBuffer(xInBuf_[0], kLanes * kD * tIn);
    pipe->InitBuffer(xInBuf_[1], kLanes * kD * tIn);
    xIn_[0] = xInBuf_[0].Get<TIn>();
    xIn_[1] = xInBuf_[1].Get<TIn>();
    if constexpr (sizeof(TIn) == 4) {
      // fp32 input: work in place (only the pinned fp16 combo is live today).
      xf32_ = xInBuf_[0].Get<float>();
    } else {
      pipe->InitBuffer(xf32Buf_, kLanes * kD * sizeof(float));
      xf32_ = xf32Buf_.Get<float>();
    }
    pipe->InitBuffer(sqBuf_, kLanes * kD * sizeof(float));
    pipe->InitBuffer(xEBuf_, kLanes * kA * sizeof(float));
    pipe->InitBuffer(xOBuf_, kLanes * kA * sizeof(float));
    pipe->InitBuffer(redBuf_, kLanes * sizeof(float));     // per-row sums (contiguous)
    pipe->InitBuffer(invBuf_, kLanes * sizeof(float));     // per-row invRms
    pipe->InitBuffer(newtonBuf_, kLanes * sizeof(float));  // Newton temp
    pipe->InitBuffer(rEBuf_, kLanes * kA * sizeof(float));
    pipe->InitBuffer(rOBuf_, kLanes * kA * sizeof(float));
    pipe->InitBuffer(tmpBuf_, kLanes * kA * sizeof(float));
    pipe->InitBuffer(eo16Buf_, kLanes * kD * sizeof(half));    // [rows, kD] even|odd
    pipe->InitBuffer(tTBuf_, kD * kLanes * sizeof(half));      // [kD,16]
    pipe->InitBuffer(zBufBuf_, kD * kLanes * sizeof(half));    // [D,16]
    pipe->InitBuffer(outBuf_[0], kLanes * kD * sizeof(half));  // [16,D] fp16 out
    pipe->InitBuffer(outBuf_[1], kLanes * kD * sizeof(half));
    // rotary staging + fp32 tables
    if constexpr (sizeof(TIn) == 4) {
      pipe->InitBuffer(cosF32Buf_, kLanes * kA * sizeof(float));
      pipe->InitBuffer(sinF32Buf_, kLanes * kA * sizeof(float));
      cosF32_ = cosF32Buf_.Get<float>();
      sinF32_ = sinF32Buf_.Get<float>();
    } else {
      pipe->InitBuffer(cosInBuf_, kLanes * kA * tIn);
      pipe->InitBuffer(sinInBuf_, kLanes * kA * tIn);
      pipe->InitBuffer(cosF32Buf_, kLanes * kA * sizeof(float));
      pipe->InitBuffer(sinF32Buf_, kLanes * kA * sizeof(float));
      cosIn_ = cosInBuf_.Get<TIn>();
      sinIn_ = sinInBuf_.Get<TIn>();
      cosF32_ = cosF32Buf_.Get<float>();
      sinF32_ = sinF32Buf_.Get<float>();
    }
    // gO-folded rotary tables (shared by every head of the tile)
    pipe->InitBuffer(cosOF32Buf_, kLanes * kA * sizeof(float));
    pipe->InitBuffer(sinOF32Buf_, kLanes * kA * sizeof(float));
    cosOF32_ = cosOF32Buf_.Get<float>();
    sinOF32_ = sinOF32Buf_.Get<float>();
    // gamma staging + deinterleaved fp32 tables (once per core)
    pipe->InitBuffer(gInBuf_, kD * tIn);
    pipe->InitBuffer(gammaEBuf_, kA * sizeof(float));
    pipe->InitBuffer(gammaOBuf_, kA * sizeof(float));
    gIn_ = gInBuf_.Get<TIn>();
    gammaE_ = gammaEBuf_.Get<float>();
    gammaO_ = gammaOBuf_.Get<float>();

    sq_ = sqBuf_.Get<float>();
    xE_ = xEBuf_.Get<float>();
    xO_ = xOBuf_.Get<float>();
    red_ = redBuf_.Get<float>();
    invRow_ = invBuf_.Get<float>();
    newton_ = newtonBuf_.Get<float>();
    rE_ = rEBuf_.Get<float>();
    rO_ = rOBuf_.Get<float>();
    tmp_ = tmpBuf_.Get<float>();
    eo16_ = eo16Buf_.Get<half>();
    tT_ = tTBuf_.Get<half>();
    zBuf_ = zBufBuf_.Get<half>();
    outNat_[0] = outBuf_[0].Get<half>();
    outNat_[1] = outBuf_[1].Get<half>();
    BuildTransposeLists();
  }

  __aicore__ inline void Process() {
    BuildGammaTables();
    const uint32_t tiles = b_ * sChunks_;
    for (uint32_t tid = blockIdx_; tid < tiles; tid += coreNum_) {
      const uint32_t bb = tid / sChunks_;
      const uint32_t sc = tid - bb * sChunks_;
      const uint32_t s0 = sc * rowBlock_;
      uint32_t rows = s_ - s0;
      if (rows > rowBlock_) {
        rows = rowBlock_;
      }
      ProcessTile(bb, s0, rows);
    }
  }

 private:
  // One-time per core: load gamma [D], cast fp32, deinterleave into the even /
  // odd per-channel tables (gammaE[i] = gamma[2i], gammaO[i] = gamma[2i+1]).
  __aicore__ inline void BuildGammaTables() {
    DataCopy(gIn_, gGm_, kD);
    SetFlag<HardEvent::MTE2_V>(kEvtMte2VBase);
    WaitFlag<HardEvent::MTE2_V>(kEvtMte2VBase);
    if constexpr (sizeof(TIn) == 4) {
      LocalTensor<float> gF32 = gInBuf_.Get<float>();
      uint64_t cnt = 0;
      PipeBarrier<PIPE_V>();
      GatherMask(gammaE_, gF32, kPatEven, true, kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
      GatherMask(gammaO_, gF32, kPatOdd, true, kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
      PipeBarrier<PIPE_V>();
    } else {
      // Need a fp32 copy of gamma for the split; reuse rE_ as scratch (dead).
      Cast(rE_, gIn_, RoundMode::CAST_NONE, kD);
      uint64_t cnt = 0;
      PipeBarrier<PIPE_V>();
      GatherMask(gammaE_, rE_, kPatEven, true, kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
      GatherMask(gammaO_, rE_, kPatOdd, true, kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
      PipeBarrier<PIPE_V>();
    }
  }

  // Load the 16-row (or tail) cos/sin rows for this tile and cast to fp32.
  __aicore__ inline void LoadRotary(uint32_t s0, uint32_t rows) {
    if constexpr (sizeof(TIn) == 4) {
      DataCopy(cosF32_, cosGm_[(uint64_t)s0 * kA], rows * kA);
      DataCopy(sinF32_, sinGm_[(uint64_t)s0 * kA], rows * kA);
      // MTE2 -> V barrier before the gO/gE fold below (the fp16 branch has the
      // same pair after its own DataCopy). Without it the fold reads cos/sin
      // before the copy has landed -> non-deterministic output. Channel
      // kEvtMte2VBase is idle here: LoadRotary runs before the tile's first
      // LoadHead, so this never consumes a pending x-load event.
      SetFlag<HardEvent::MTE2_V>(kEvtMte2VBase);
      WaitFlag<HardEvent::MTE2_V>(kEvtMte2VBase);
    } else {
      DataCopy(cosIn_, cosGm_[(uint64_t)s0 * kA], rows * kA);
      DataCopy(sinIn_, sinGm_[(uint64_t)s0 * kA], rows * kA);
      SetFlag<HardEvent::MTE2_V>(kEvtMte2VBase);
      WaitFlag<HardEvent::MTE2_V>(kEvtMte2VBase);
      Cast(cosF32_, cosIn_, RoundMode::CAST_NONE, rows * kA);
      Cast(sinF32_, sinIn_, RoundMode::CAST_NONE, rows * kA);
    }
    // Fold the per-channel gamma into the rotary tables ONCE PER TILE (shared by
    // all Nh heads) instead of multiplying every head's 2x64 pair values:
    //   cE = gE*cos, sE = gE*sin, cO = gO*cos, sO = gO*sin.
    // cos/sin are overwritten in place by cE/sE; the two gO tables are separate.
    // gO tables first (they read cos/sin before the in-place gE fold).
    Mul(cosOF32_, cosF32_, gammaO_, static_cast<uint64_t>(kA), static_cast<uint8_t>(rows),
        BinaryRepeatParams(1, 1, 1, kRowBlocksF32, kRowBlocksF32, 0));
    Mul(sinOF32_, sinF32_, gammaO_, static_cast<uint64_t>(kA), static_cast<uint8_t>(rows),
        BinaryRepeatParams(1, 1, 1, kRowBlocksF32, kRowBlocksF32, 0));
    Mul(cosF32_, cosF32_, gammaE_, static_cast<uint64_t>(kA), static_cast<uint8_t>(rows),
        BinaryRepeatParams(1, 1, 1, kRowBlocksF32, kRowBlocksF32, 0));
    Mul(sinF32_, sinF32_, gammaE_, static_cast<uint64_t>(kA), static_cast<uint8_t>(rows),
        BinaryRepeatParams(1, 1, 1, kRowBlocksF32, kRowBlocksF32, 0));
  }

  // Strided GM->UB load of `rows` rows of head `head`: blockLen = D elements,
  // row gap = (H - D) elements, rows land CONTIGUOUS in xIn_.
  __aicore__ inline void LoadHead(uint32_t bb, uint32_t s0, uint32_t rows, uint32_t head, uint32_t buf) {
    const uint32_t esz = sizeof(TIn);
    const uint32_t blk = kD * esz / 32;            // 32B blocks per row
    const uint32_t srcGap = (h_ - kD) * esz / 32;  // 32B blocks skipped per row
    DataCopyParams p(static_cast<uint16_t>(rows), static_cast<uint16_t>(blk), static_cast<uint16_t>(srcGap), 0);
    const uint64_t gmRow = ((uint64_t)bb * s_ + s0) * h_ + (uint64_t)head * kD;
    DataCopy(xIn_[buf], xGm_[gmRow], p);
  }

  // Double-buffered head loop: the MTE2 of head h+2 is issued right after the
  // compute of head h, so load / compute / store all overlap. Two xIn and two
  // outNat buffers, one event channel pair per buffer per direction.
  __aicore__ inline void ProcessTile(uint32_t bb, uint32_t s0, uint32_t rows) {
    LoadRotary(s0, rows);
    LoadHead(bb, s0, rows, 0, 0);
    SetFlag<HardEvent::MTE2_V>(kEvtMte2VBase);
    if (nh_ > 1) {
      LoadHead(bb, s0, rows, 1, 1);
      SetFlag<HardEvent::MTE2_V>((uint8_t)(kEvtMte2VBase + 1));
    }
    for (uint32_t head = 0; head < nh_; ++head) {
      const uint32_t b = head & 1U;
      // x tile of this buffer landed; its outNat is free (store head-2 drained).
      WaitFlag<HardEvent::MTE2_V>((uint8_t)(kEvtMte2VBase + b));
      if (head >= kBufferDepth) {
        WaitFlag<HardEvent::MTE3_V>((uint8_t)(kEvtMte3VBase + b));
      }

      ComputeHead(rows, b);

      SetFlag<HardEvent::V_MTE2>((uint8_t)(kEvtVToMte2Base + b));  // xIn[b] free for reload
      SetFlag<HardEvent::V_MTE3>((uint8_t)(kEvtVToMte3Base + b));  // outNat[b] ready
      WaitFlag<HardEvent::V_MTE3>((uint8_t)(kEvtVToMte3Base + b));
      const uint64_t yOff = ((uint64_t)(bb * nh_ + head) * s_ + s0) * kD;
      DataCopy(yGm_[yOff], outNat_[b], rows * kD);
      SetFlag<HardEvent::MTE3_V>((uint8_t)(kEvtMte3VBase + b));
      // Refill this buffer two heads ahead (the V drain is already complete).
      if (head + kBufferDepth < nh_) {
        WaitFlag<HardEvent::V_MTE2>((uint8_t)(kEvtVToMte2Base + b));
        LoadHead(bb, s0, rows, head + kBufferDepth, b);
        SetFlag<HardEvent::MTE2_V>((uint8_t)(kEvtMte2VBase + b));
      }
    }
    // Drain the tail of both pipelines so every set has exactly one wait:
    // the last two heads' V->MTE2 acks and their MTE3_V store acks. A single
    // head only ever armed channel 0, so channel 1 must not be waited on (a
    // wait without a matching set would hang the task).
    WaitFlag<HardEvent::V_MTE2>(kEvtVToMte2Base);
    WaitFlag<HardEvent::MTE3_V>(kEvtMte3VBase);
    if (nh_ > 1) {
      WaitFlag<HardEvent::V_MTE2>((uint8_t)(kEvtVToMte2Base + 1));
      WaitFlag<HardEvent::MTE3_V>((uint8_t)(kEvtMte3VBase + 1));
    }
  }

  __aicore__ inline void ComputeHead(uint32_t rows, uint32_t buf) {
    if constexpr (sizeof(TIn) != 4) {
      Cast(xf32_, xIn_[buf], RoundMode::CAST_NONE, rows * kD);
    } else {
      xf32_ = xInBuf_[buf].Get<float>();  // fp32 combo: work in place
    }
    outCur_ = outNat_[buf];
    // squares (fp32) -----------------------------------------------------------------
    Mul(sq_, xf32_, xf32_, rows * kD);
    ReduceRows(rows);
    // invRms per row, then u = x * invRms[r] (vector broadcast scale) ---------------
    InvRmsChain(rows);
    ApplyRowScale(rows);
    // split even / odd d (interleaved pair parts) -----------------------------------
    uint64_t cnt = 0;
    PipeBarrier<PIPE_V>();
    GatherMask(xE_, xf32_, kPatEven, true, rows * kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
    GatherMask(xO_, xf32_, kPatOdd, true, rows * kD, GatherMaskParams(1, 1, kBlkStride8, 0), cnt);
    PipeBarrier<PIPE_V>();
    // interleaved RoPE (fp32) with gamma folded into the tables ----------------------
    Mul(rE_, xE_, cosF32_, rows * kA);    // u_even*gE*cos
    Mul(tmp_, xO_, sinOF32_, rows * kA);  // u_odd*gO*sin
    Sub(rE_, rE_, tmp_, rows * kA);       // outE = u_even*cE - u_odd*sO
    Mul(rO_, xE_, sinF32_, rows * kA);    // u_even*gE*sin
    Mul(tmp_, xO_, cosOF32_, rows * kA);  // u_odd*gO*cos
    Add(rO_, rO_, tmp_, rows * kA);       // outO = u_even*sE + u_odd*cO
    // single fp16 rounding, even/odd halves packed into ONE [rows, kD] buffer so
    // the [rows, kD] -> [kD, 16] transpose is a single vnchwconv call (8 column
    // groups) instead of two: rows 0..63 = even pairs, 64..127 = odd pairs.
    Cast(eo16_, rE_, RoundMode::CAST_NONE, static_cast<uint64_t>(kA), static_cast<uint8_t>(rows),
         UnaryRepeatParams(1, 1, kBlkStride8, kBlkStride8));
    Cast(eo16_[kA], rO_, RoundMode::CAST_NONE, static_cast<uint64_t>(kA), static_cast<uint8_t>(rows),
         UnaryRepeatParams(1, 1, kBlkStride8, kBlkStride8));
    HalfTranspose16x128(trSrcE_);  // [rows, kD] -> [kD, 16] (one call)
    // even d blocks: zBuf[2i] = tT[i]; odd d blocks: zBuf[2i+1] = tT[kA+i]
    Muls(zBuf_, tT_, static_cast<half>(1.0f), static_cast<uint64_t>(kLanes), static_cast<uint8_t>(kA),
         UnaryRepeatParams(1, 1, kInterleaveStride, 1));
    Muls(zBuf_[kLanes], tT_[kA * kLanes], static_cast<half>(1.0f), static_cast<uint64_t>(kLanes),
         static_cast<uint8_t>(kA), UnaryRepeatParams(1, 1, kInterleaveStride, 1));
    // [D,16] -> [16,D] natural (inverse transpose), into the fp16 output buffer
    HalfTranspose128x16(buf);
  }

  // Whole-tile vcgadd ladder + pair fold -> per-row sum of squares, packed
  // CONTIGUOUS at red_[r]. Mirrors fused_rms_norm_nz's ReduceRows ladder for
  // n = D = 128, but replaces its sub-32B lane fold (t[0]+=t[1]) with a
  // PairReduceSum, so no vector op ever touches a non-32B-aligned base.
  __aicore__ inline void ReduceRows(uint32_t rows) {
    PipeBarrier<PIPE_V>();
    SetMaskCount();
    // 128 -> 16 partials/row (each whole 8-block collapses to one lane).
    SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<int32_t>(rows * kD));
    BlockReduceSum<float, false>(sq_, sq_, 1, MASK_PLACEHOLDER, 1, 1, kVcgSrcRepStride);
    PipeBarrier<PIPE_V>();
    // 16 -> 2 partials/row.
    SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<int32_t>(rows * (kD / kF32PerBlk)));
    BlockReduceSum<float, false>(sq_, sq_, 1, MASK_PLACEHOLDER, 1, 1, kVcgSrcRepStride);
    PipeBarrier<PIPE_V>();
    // 2 -> 1 per row (adjacent-pair sum); rows land contiguous at red_[0..rows).
    SetVectorMask<float, MaskMode::COUNTER>(0, static_cast<int32_t>(rows * 2));
    PairReduceSum<float, false>(red_, sq_, 1, MASK_PLACEHOLDER, 1, 1, kVcgSrcRepStride);
    PipeBarrier<PIPE_V>();
    SetMaskNorm();
    ResetMask();
  }

  // invRms for every row as ONE batched chain over the rows (fp32), left in the
  // invRow_ vector; ApplyRowScale reads it back per row (V_S once per head).
  __aicore__ inline void InvRmsChain(uint32_t rows) {
    Muls(red_, red_, invD_, rows);     // mean
    Adds(red_, red_, epsilon_, rows);  // + eps
    // Native vrsqrt (~2.8e-3) + ONE Newton step -> ~1.6e-5 relative; the old
    // Sqrt+native-Reciprocal+2-Newton chain cost 10 dependent vector ops per
    // head-tile (msprof ablation: 297 us, 21% of the kernel) and was pure
    // latency, so halving both the op count and the dependency depth here is
    // the single cheapest win.
    Rsqrt(invRow_, red_, rows);
    for (uint32_t it = 0; it < kNewtonSteps; ++it) {
      Mul(newton_, invRow_, invRow_, rows);  // y*y
      Mul(newton_, newton_, red_, rows);     // x*y*y
      Muls(newton_, newton_, -0.5f, rows);
      Adds(newton_, newton_, 1.5f, rows);
      Mul(invRow_, invRow_, newton_, rows);  // y *= 1.5 - 0.5*x*y*y
    }
  }

  // x[r, :] *= invRow_[r] for every row of the tile.
  __aicore__ inline void ApplyRowScale(uint32_t rows) {
    // Per-row scalar broadcast, the PROVEN idiom in this repo (fused_rms_norm_nz
    // and the sibling fused_qk_norm_rope_bsh): one V_S drain per head-tile, then
    // rows x (GetValue + Muls). It replaces the previous vgather over rows*kD
    // elements (scalar-pipe work, the top scalar contributor per the ablation).
    event_t ev = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(ev);
    WaitFlag<HardEvent::V_S>(ev);
    for (uint32_t r = 0; r < rows; ++r) {
      const float v = invRow_.GetValue(r);
      Muls(xf32_[r * kD], xf32_[r * kD], v, static_cast<uint64_t>(kD));
    }
  }

  // One-time per core: the vnchwconv address lists only depend on the fixed UB
  // bases, so they are built once here instead of 2 x 16 GetPhyAddr stores per
  // (head, tile) inside the hot loop.
  __aicore__ inline void BuildTransposeLists() {
    for (uint32_t m = 0; m < kLanes; ++m) {
      trDstT_[m] = (uint64_t)tT_[kLanes * m].GetPhyAddr();
      trDstN_[0][m] = (uint64_t)outNat_[0][kD * m].GetPhyAddr();
      trDstN_[1][m] = (uint64_t)outNat_[1][kD * m].GetPhyAddr();
    }
    for (uint32_t n = 0; n < kLanes; ++n) {
      trSrcE_[n] = (uint64_t)eo16_[kD * n].GetPhyAddr();
      trSrcZ_[n] = (uint64_t)zBuf_[kLanes * n].GetPhyAddr();
    }
  }

  // [L=16 rows, kD=128] -> [kD=128, 16] : dst[i*16+n] = src[n*kD+i].
  // Stride pair = sibling kernel InterleaveRow (dstRepStride=16, srcRepStride=1).
  __aicore__ inline void HalfTranspose16x128(uint64_t *srcList) {
    TransDataTo5HDParams p;
    p.dstHighHalf = false;
    p.srcHighHalf = false;
    p.repeatTimes = static_cast<uint8_t>(kD / kLanes);  // 8
    p.dstRepStride = kLanes;
    p.srcRepStride = 1;
    TransDataTo5HD<half>(trDstT_, srcList, p);
  }

  // [kD=128, 16] -> [16, kD=128] : dst[n*kD+d] = src[d*16+n].
  // Stride pair = sibling kernel DeinterleaveRow (dstRepStride=1, srcRepStride=16).
  __aicore__ inline void HalfTranspose128x16(uint32_t buf) {
    TransDataTo5HDParams p;
    p.dstHighHalf = false;
    p.srcHighHalf = false;
    p.repeatTimes = static_cast<uint8_t>(kD / kLanes);  // 8
    p.dstRepStride = 1;
    p.srcRepStride = kLanes;
    TransDataTo5HD<half>(trDstN_[buf], trSrcZ_, p);
  }

  uint32_t blockIdx_ = 0;
  uint32_t coreNum_ = 1;
  uint32_t b_ = 0;
  uint32_t s_ = 0;
  uint32_t h_ = 0;
  uint32_t nh_ = 0;
  uint32_t d_ = 0;
  uint32_t rowBlock_ = kLanes;
  uint32_t sChunks_ = 0;
  float epsilon_ = 1e-6;
  float invD_ = 0.0f;

  GlobalTensor<TIn> xGm_;
  GlobalTensor<TIn> gGm_;
  GlobalTensor<TIn> cosGm_;
  GlobalTensor<TIn> sinGm_;
  GlobalTensor<half> yGm_;

  TBuf<TPosition::VECCALC> xInBuf_[2];
  TBuf<TPosition::VECCALC> xf32Buf_;
  TBuf<TPosition::VECCALC> sqBuf_;
  TBuf<TPosition::VECCALC> xEBuf_;
  TBuf<TPosition::VECCALC> xOBuf_;
  TBuf<TPosition::VECCALC> redBuf_;
  TBuf<TPosition::VECCALC> invBuf_;
  TBuf<TPosition::VECCALC> newtonBuf_;
  TBuf<TPosition::VECCALC> rEBuf_;
  TBuf<TPosition::VECCALC> rOBuf_;
  TBuf<TPosition::VECCALC> tmpBuf_;
  TBuf<TPosition::VECCALC> eo16Buf_;
  TBuf<TPosition::VECCALC> tTBuf_;
  TBuf<TPosition::VECCALC> zBufBuf_;
  TBuf<TPosition::VECCALC> outBuf_[2];
  TBuf<TPosition::VECCALC> cosF32Buf_;
  TBuf<TPosition::VECCALC> sinF32Buf_;
  TBuf<TPosition::VECCALC> cosOF32Buf_;
  TBuf<TPosition::VECCALC> sinOF32Buf_;
  TBuf<TPosition::VECCALC> cosInBuf_;
  TBuf<TPosition::VECCALC> sinInBuf_;
  TBuf<TPosition::VECCALC> gInBuf_;
  TBuf<TPosition::VECCALC> gammaEBuf_;
  TBuf<TPosition::VECCALC> gammaOBuf_;

  LocalTensor<TIn> xIn_[2];
  LocalTensor<TIn> xCur_;
  LocalTensor<TIn> cosIn_;
  LocalTensor<TIn> sinIn_;
  LocalTensor<TIn> gIn_;
  LocalTensor<float> xf32_;
  LocalTensor<float> sq_;
  LocalTensor<float> xE_;
  LocalTensor<float> xO_;
  LocalTensor<float> red_;
  LocalTensor<float> invRow_;
  LocalTensor<float> newton_;
  LocalTensor<float> rE_;
  LocalTensor<float> rO_;
  LocalTensor<float> tmp_;
  LocalTensor<half> eo16_;
  LocalTensor<half> tT_;
  LocalTensor<half> zBuf_;
  LocalTensor<half> outNat_[2];
  LocalTensor<half> outCur_;
  LocalTensor<float> cosF32_;
  LocalTensor<float> sinF32_;
  LocalTensor<float> cosOF32_;
  LocalTensor<float> sinOF32_;
  LocalTensor<float> gammaE_;
  LocalTensor<float> gammaO_;

  // vnchwconv address lists (UB bases are fixed after InitBuffer).
  uint64_t trDstT_[kLanes];
  uint64_t trDstN_[2][kLanes];
  uint64_t trSrcE_[kLanes];
  uint64_t trSrcZ_[kLanes];
};

}  // namespace FusedQKNormRopeInterleaved

#endif  // FUSED_QK_NORM_ROPE_INTERLEAVED_H
