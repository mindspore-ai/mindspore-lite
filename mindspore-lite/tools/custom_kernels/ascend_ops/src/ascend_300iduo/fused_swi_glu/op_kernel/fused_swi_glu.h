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

#ifndef FUSED_SWI_GLU_H
#define FUSED_SWI_GLU_H

#include "kernel_operator.h"            // NOLINT(build/include_subdir)
#include "fused_swi_glu_tiling_data.h"  // NOLINT(build/include_subdir)

using namespace AscendC;  // NOLINT(build/namespaces)

namespace FusedSwiGlu {

// ---------------------------------------------------------------------------
// FusedSwiGlu: y = silu(gate) * up for Atlas 300I Duo (dav_m200), fp16 in/out,
// ND layout. Pure-vector kernel (unified AICore task, vector pipe only).
//
// silu(g) = g * sigmoid(g) = g / (1 + exp(-g)); the activation applies to the
// FIRST (gate) branch, matching the CANN built-in SwiGlu / te_swiglu and the
// sibling FusedSwiGLUActQuantNZ.
//
// Numerics -- one fp16 output rounding, everything else fp32:
//   g32  = cast(gate)            (fp16 -> fp32, exact)
//   e32  = exp(-g32)             (fp32 vexp, native)
//   d32  = 1 + e32               (fp32)
//   sig  = g32 / d32             (fp32 vdiv, native; NOT the fast
//                                 reciprocal approximation -- the unfused
//                                 chain also evaluates SiLU in fp32, and the
//                                 fp32 division keeps the fused result within
//                                 one fp16 output rounding of the exact math)
//   y16  = cast(sig * cast(up))  (fp16 -> fp32 exact, f32 Mul, one RN cast)
// Eight vector beats per chunk. The equivalent unfused chain
// (Cast + Silu + Cast + Mul) cannot be tighter than its own fp32 SiLU; the
// fused op reproduces that arithmetic and adds no extra rounding.
//
// Exp range behaviour (device-probed 2026-11-22, device 5): exp(-gate) simply
// underflows in fp32 for large positive gate (exp(-400) -> 0 -> sigmoid 1.0 ->
// y = gate exactly), and overflows to +inf for very negative gate (g/inf -> -0,
// matching silu -> 0). The 2^-9 Exp output floor that the sibling
// FusedGeluTanhNZ README documents does NOT bind on this path; the device
// follows the exact fp32 reference, which is what the test golden uses.
// If a future CANN re-introduces the floor, large positive gates would
// saturate sigmoid at 0.9980 (-0.195%, 4 fp16 ULP of the output scale).
//
// Layout: ND, and the kernel is layout-flat: silu(gate)*up is a pure
// element-wise map, so gate/up/y are dense [totalElems] buffers with
// one-to-one flat positions. Nothing is row-aware -- any leading-dim layout
// works as long as the N contract (16-element / 32 B alignment of the last
// dim) keeps every whole-row offset 32 B aligned (dav_m200 has no
// DataCopyPad). Chunks are whole multiples of 16 elements (32 B), so every
// DataCopy length and GM offset stays 32 B aligned.
//
// Tile model: flat chunks striped over cores. gate, up and y each stage in TWO
// ping-pong UB buffers so the three pipes overlap: while V computes chunk i,
// MTE2 prefetches chunk i+1 (both branches) and MTE3 drains chunk i-1's
// output. UB footprint 20 B/elem (3 x 2 x 2 B fp16 tiles + 2 x 4 B fp32
// scratch), 8192-element chunks = 160 KB, under the 192 KB dav_m200 budget.
// The fp32 scratch is two buffers, reused across the chain:
//   A: g32 -> sig32 -> act32        (consumed by the output cast)
//   B: -g32 -> e32 -> d32 -> u32    (d32 is dead once the division ran)
// The V pipe executes in order, so the same-pipe RAW chain needs no intra-V
// barriers (zero-barrier discipline proven bit-identical at scale in the
// sibling FusedGeluTanhNZ v5 / swiglu kernels).
// Do NOT stage the output in a gate/up tile in place: WaitFlag<MTE3_V> only
// orders the vector pipe, while the next iteration's MTE2 copy-in is an
// MTE2-queue op that no V-side wait guards.
// Four event channels, each consumed strictly FIFO (1:1 set/wait), pair the
// pipes across iterations (chunk i lives in buffer i%2):
//   MTE2_V  copy-in(i) landed   -> V may compute chunk i
//   V_MTE3  compute(i) landed   -> MTE3 may read yH_[i%2]
//   MTE3_V  copy-out(i) drained -> V(i+2) may rewrite yH_[i%2]
//   V_MTE2  V(i) read xH_[i%2]  -> MTE2(i+2) may rewrite it
// Each MTE3 burst stays ONE 1D copy (the 310P MTE3 copy-loss law: <=4 copies
// per four-flag gate, all 1D, never at queue head) and the first MTE3 work
// follows the first compute, so the queue-head position is not a store.
// ---------------------------------------------------------------------------
constexpr int32_t kPingPongBuffers = 2;    // gate/up/y staging buffers
constexpr uint32_t kMaxChunkElems = 8192;  // host cap (20 B/elem -> 160 KB)
constexpr float kNegOne = -1.0f;
constexpr float kOne = 1.0f;

class FusedSwiGlu {
 public:
  __aicore__ inline void Init(GM_ADDR gate, GM_ADDR up, GM_ADDR y,
                              const fused_swi_glu_tiling::FusedSwiGluTilingData *__restrict tiling, TPipe *pipe) {
    blockIdx_ = GetBlockIdx();
    coreNum_ = tiling->coreNum;
    totalElems_ = tiling->totalElems;
    chunkElems_ = tiling->chunkElems;
    // Malformed-tiling guard: a zero coreNum would divide by zero and an empty
    // tensor has no chunk to stripe. Clamp chunkElems to the same cap the host
    // uses (both the zero and the over-cap cases) so the UB footprint stays
    // inside the budget; an empty tensor exits before any chunk math.
    if (coreNum_ == 0) {
      coreNum_ = 1;
    }
    if (totalElems_ == 0) {
      return;
    }
    if (chunkElems_ == 0 || chunkElems_ > kMaxChunkElems) {
      chunkElems_ = (totalElems_ < kMaxChunkElems) ? static_cast<uint32_t>(totalElems_) : kMaxChunkElems;
    }
    // Chunk striping: chunk boundaries are integers, so every core's range is
    // disjoint and stays in the 64-bit domain.
    const uint64_t totalChunks = (totalElems_ + chunkElems_ - 1) / chunkElems_;
    chunkStart_ = static_cast<uint64_t>(blockIdx_) * totalChunks / coreNum_;
    chunkEnd_ = (static_cast<uint64_t>(blockIdx_) + 1) * totalChunks / coreNum_;

    gateGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(gate));
    upGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(up));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));

    // 20 B/elem: gate/up/y ping-pong (3 x 2 x 2 B) + fp32 A/B scratch (2 x 4 B)
    pipe->InitBuffer(gateBuf_[0], chunkElems_ * sizeof(half));
    pipe->InitBuffer(gateBuf_[1], chunkElems_ * sizeof(half));
    pipe->InitBuffer(upBuf_[0], chunkElems_ * sizeof(half));
    pipe->InitBuffer(upBuf_[1], chunkElems_ * sizeof(half));
    pipe->InitBuffer(yBuf_[0], chunkElems_ * sizeof(half));
    pipe->InitBuffer(yBuf_[1], chunkElems_ * sizeof(half));
    pipe->InitBuffer(f32ABuf_, chunkElems_ * sizeof(float));
    pipe->InitBuffer(f32BBuf_, chunkElems_ * sizeof(float));

    gateH_[0] = gateBuf_[0].Get<half>();
    gateH_[1] = gateBuf_[1].Get<half>();
    upH_[0] = upBuf_[0].Get<half>();
    upH_[1] = upBuf_[1].Get<half>();
    yH_[0] = yBuf_[0].Get<half>();
    yH_[1] = yBuf_[1].Get<half>();
    f32A_ = f32ABuf_.Get<float>();
    f32B_ = f32BBuf_.Get<float>();
  }

  __aicore__ inline void Process() {
    const uint64_t nChunks = chunkEnd_ - chunkStart_;
    if (nChunks == 0) {
      return;
    }
    // Prologue: chunk 0 -> buffer 0. Buffers alternate per chunk; the in-loop
    // prefetch of chunk i+1 overlaps the compute of chunk i.
    CopyIn(chunkStart_, gateH_[0], upH_[0]);
    for (uint64_t i = 0; i < nChunks; ++i) {
      const uint32_t b = static_cast<uint32_t>(i & 1u);
      const uint64_t chunk = chunkStart_ + i;
      // V: chunk i's tiles landed; yH_[b] was drained by chunk i-2's copy-out.
      WaitFlag<HardEvent::MTE2_V>(0);
      if (i >= static_cast<uint64_t>(kPingPongBuffers)) {
        WaitFlag<HardEvent::MTE3_V>(0);
      }
      Compute(gateH_[b], upH_[b], yH_[b], LenOf(chunk));
      SetFlag<HardEvent::V_MTE3>(0);  // yH_[b] ready for MTE3
      SetFlag<HardEvent::V_MTE2>(0);  // gate/up tiles free for the i+2 copy-in
      // MTE2: prefetch chunk i+1 into the other buffer pair, issued BEFORE the
      // V_MTE3 wait so the copies queue under the vector chain. The guard
      // consumes the PREVIOUS iteration's V_MTE2 flag (V(i-1) finished
      // reading those buffers); this iteration's own flag stays queued for
      // the i+2 guard (FIFO per channel).
      if (i + 1 < nChunks) {
        if (i + 1 >= static_cast<uint64_t>(kPingPongBuffers)) {
          WaitFlag<HardEvent::V_MTE2>(0);
        }
        CopyIn(chunkStart_ + i + 1, gateH_[(i + 1) & 1u], upH_[(i + 1) & 1u]);
      }
      // MTE3: one gated 1D copy-out; the wait consumes this iteration's
      // V_MTE3 flag (fires when the chain completes), so the copy overlaps
      // the next chunk's chain.
      WaitFlag<HardEvent::V_MTE3>(0);
      CopyOut(chunk, yH_[b]);
    }
    // Channel balance (1:1 set/wait): V_MTE2 and MTE3_V each end with up to
    // two unmatched sets -- the last two chunks have no successor compute /
    // copy-in to consume them.
    const uint32_t drains = (nChunks > static_cast<uint64_t>(kPingPongBuffers))
                              ? static_cast<uint32_t>(kPingPongBuffers)
                              : static_cast<uint32_t>(nChunks);
    for (uint32_t k = 0; k < drains; ++k) {
      WaitFlag<HardEvent::V_MTE2>(0);
      WaitFlag<HardEvent::MTE3_V>(0);
    }
  }

 private:
  // Elements of chunk `chunk` (clamped for the ragged tail chunk).
  __aicore__ inline uint32_t LenOf(uint64_t chunk) const {
    const uint64_t gmOfs = chunk * chunkElems_;
    uint32_t len = chunkElems_;
    if (gmOfs + len > totalElems_) {
      len = static_cast<uint32_t>(totalElems_ - gmOfs);
    }
    return len;
  }

  __aicore__ inline void CopyIn(uint64_t chunk, const LocalTensor<half> &gateDst, const LocalTensor<half> &upDst) {
    // Zero-barrier load: the SetFlag is queued on the MTE2 pipe behind both
    // DataCopy calls, so it fires exactly when the pair lands.
    const uint64_t ofs = chunk * chunkElems_;
    DataCopy(gateDst, gateGm_[ofs], LenOf(chunk));
    DataCopy(upDst, upGm_[ofs], LenOf(chunk));
    SetFlag<HardEvent::MTE2_V>(0);
  }

  __aicore__ inline void CopyOut(uint64_t chunk, const LocalTensor<half> &src) {
    DataCopy(yGm_[chunk * chunkElems_], src, LenOf(chunk));
    SetFlag<HardEvent::MTE3_V>(0);
  }

  // y = silu(gate) * up, fp32 chain, one fp16 output rounding. Zero intra-V
  // barriers: every dependency is a same-pipe RAW and the dav_m200 V pipe
  // executes in order (sibling-kernel discipline). A and B are the two fp32
  // scratch buffers; B is dead after the division, so it is reused for the u32
  // operand of the final multiply.
  __aicore__ inline void Compute(const LocalTensor<half> &gateH, const LocalTensor<half> &upH,
                                 const LocalTensor<half> &yH, uint32_t len) {
    Cast(f32A_, gateH, RoundMode::CAST_NONE, len);  // g32
    Muls(f32B_, f32A_, kNegOne, len);               // -g32
    Exp(f32B_, f32B_, len);                         // e32 = exp(-g32)
    Adds(f32B_, f32B_, kOne, len);                  // d32 = 1 + e32
    Div(f32A_, f32A_, f32B_, len);                  // sig32 = g32 / d32
    Cast(f32B_, upH, RoundMode::CAST_NONE, len);    // u32
    Mul(f32A_, f32A_, f32B_, len);                  // act32 = sig32 * u32
    Cast(yH, f32A_, RoundMode::CAST_NONE, len);     // one fp16 rounding
  }

  uint32_t blockIdx_ = 0;
  uint32_t coreNum_ = 1;
  uint64_t totalElems_ = 0;
  uint32_t chunkElems_ = 0;
  uint64_t chunkStart_ = 0;
  uint64_t chunkEnd_ = 0;

  GlobalTensor<half> gateGm_;
  GlobalTensor<half> upGm_;
  GlobalTensor<half> yGm_;

  TBuf<TPosition::VECCALC> gateBuf_[2];
  TBuf<TPosition::VECCALC> upBuf_[2];
  TBuf<TPosition::VECCALC> yBuf_[2];
  TBuf<TPosition::VECCALC> f32ABuf_;
  TBuf<TPosition::VECCALC> f32BBuf_;

  LocalTensor<half> gateH_[2];
  LocalTensor<half> upH_[2];
  LocalTensor<half> yH_[2];
  LocalTensor<float> f32A_;
  LocalTensor<float> f32B_;
};

}  // namespace FusedSwiGlu

#endif  // FUSED_SWI_GLU_H
