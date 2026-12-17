/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file inner_kv_rms_norm_rope_cache.h
 * @brief Fused decode-step KV prelude (GQA, ND ping-pong caches):
 *
 *          k_out[h, pos] = RoPE_rotate_half(RMSNorm(qkv_k[h]) * gamma)
 *          v_out[h, pos] = qkv_v[h]
 *          k_out / v_out = full copies of k_cache / v_cache with only the
 *                          row [h, pos] replaced (scatter-COPY — MS Lite GE
 *                          allocates separate in/out buffers, unlike the
 *                          in-place CANN built-in KvRmsNormRopeCache).
 *
 *        Semantics locked against the export reference:
 *          - gamma = raw RMSNorm scale weight (weight * x_normed, no +1)
 *          - RoPE  = rotate_half half-split pairing (HF/NeoX); cos/sin are the
 *            full-length duplicated-half bf16 tensors, only the first D/2
 *            values are needed:
 *              y[0:D/2]   = x[0:D/2]*cos[0:D/2] - x[D/2:D]*sin[0:D/2]
 *              y[D/2:D]   = x[D/2:D]*cos[0:D/2] + x[0:D/2]*sin[0:D/2]
 *          - RMSNorm in fp32 with the export reference's bf16 rounding
 *            boundaries ((x*rstd).to(bf16) * gamma -> bf16); RoPE in fp32,
 *            single final bf16 round (matches NPU elementwise-kernel convention).
 *
 *        Work split: flat rows r = h * L + s, totalRows = H * L. Each core
 *        owns a contiguous range [rowStart_, rowEnd_). The pos row of head h
 *        (rp = h*L + pos) is computed by its owning core (phase 1); all other
 *        rows are copied with a double-buffered MTE2(load)->MTE3(store)
 *        pipeline (phase 2), skipping the pos-row holes. Single writer per
 *        row — no cross-core synchronisation needed.
 *
 *        Sync notes (pipe mapping verified against CANN built-in sources):
 *          GM->UB loads = MTE2, UB->GM stores = MTE3.
 *          - index read: DataCopyPad + PipeBarrier<PIPE_ALL> + GetValue(0)
 *            (built-in ScatterUpdateV2 idiom), no TQue — event IDs stay free
 *            for the copy pipeline.
 *          - copy pipeline: per-tile SetFlag/WaitFlag<HardEvent::MTE2_MTE3>
 *            (load done -> store may read) then <HardEvent::MTE3_MTE2>
 *            (store done -> tile complete), fences adjacent and drained
 *            before the next tile (two outstanding same-direction SetFlags
 *            deadlock the 910B AIV — see CopyRange).
 *          - vector chains: PipeBarrier<PIPE_V> between dependent ops.
 */

#ifndef INNER_KV_RMS_NORM_ROPE_CACHE_H
#define INNER_KV_RMS_NORM_ROPE_CACHE_H

#include "kernel_operator.h"                           // NOLINT(build/include_subdir)
#include "inner_kv_rms_norm_rope_cache_tiling_data.h"  // NOLINT(build/include_subdir)

namespace InnerKv {

using namespace AscendC;  // NOLINT(build/namespaces)

// UB carve geometry — the counts must match the carve done by Init().
constexpr int64_t COPY_BUFFER_COUNT = 2;  // double-buffered copy tiles
constexpr int64_t BF16_PAD_COUNT = 5;     // bf16 landing pads: kRow, vRow, gamma, cos, sin
constexpr int64_t F32_WORK_COUNT = 8;     // fp32 work regions: x, xSq, cos, sin, gamma, rstd, out, t1
// fp32 elements per 32B UB block — the halving-tree alignment floor, and the
// number of partial sums the tree leaves in xSqF32_[0..F32_PER_BLOCK).
constexpr int64_t F32_PER_BLOCK = 8;
constexpr int64_t ROPE_HALVES = 2;  // rotate-half pairs the two halves of a row

// Kernel-entry GM addresses, bundled so Init() stays a small function with a
// single parameter.
struct InnerKvInitParams {
  GM_ADDR qkv;
  GM_ADDR gamma;
  GM_ADDR cos;
  GM_ADDR sin;
  GM_ADDR index;
  GM_ADDR kCache;
  GM_ADDR vCache;
  GM_ADDR kCacheOut;
  GM_ADDR vCacheOut;
};

class InnerKvRmsNormRopeCacheKernel {
 public:
  __aicore__ inline InnerKvRmsNormRopeCacheKernel(TPipe *pipe, const InnerKvRmsNormRopeCacheTilingData *td)
      : pipe_(pipe), td_(td) {}

  __aicore__ inline void Init(const InnerKvInitParams &params);

  __aicore__ inline void Process();

 private:
  __aicore__ inline void LoadTilingShape();
  __aicore__ inline void SetGlobalBuffers(const InnerKvInitParams &params);
  __aicore__ inline void ComputeRowRange();
  __aicore__ inline void InitCopyBuffer();
  __aicore__ inline void InitComputeBuffer();
  // Phase 1: RMSNorm + RoPE the pos row of head h, write k row + copy v row.
  __aicore__ inline void ProcessHead(int64_t h, int64_t rowPos);
  __aicore__ inline void LoadRowInputs(int64_t h);
  __aicore__ inline void NormalizeRow();
  __aicore__ inline void RotateHalfRow();
  __aicore__ inline void StoreRow(int64_t rowPos);
  // Phase 2: copy rows [rowA, rowB) src->dst through a double-buffered pipeline.
  __aicore__ inline void CopyRange(const GlobalTensor<bfloat16_t> &srcGm, const GlobalTensor<bfloat16_t> &dstGm,
                                   int64_t rowA, int64_t rowB);
  __aicore__ inline void TileIn(const GlobalTensor<bfloat16_t> &srcGm, int64_t rowA, int64_t rowsTotal, int64_t t,
                                const LocalTensor<bfloat16_t> &ub);
  __aicore__ inline void TileOut(const GlobalTensor<bfloat16_t> &dstGm, int64_t rowA, int64_t rowsTotal, int64_t t,
                                 const LocalTensor<bfloat16_t> &ub);

  TPipe *pipe_;
  const InnerKvRmsNormRopeCacheTilingData *td_;

  GlobalTensor<bfloat16_t> qkvGm_;
  GlobalTensor<bfloat16_t> gammaGm_;
  GlobalTensor<bfloat16_t> cosGm_;
  GlobalTensor<bfloat16_t> sinGm_;
  GlobalTensor<int64_t> indexGm_;
  GlobalTensor<int32_t> indexGm32_;  // int32 view of the same index GM address
  GlobalTensor<bfloat16_t> kCacheGm_;
  GlobalTensor<bfloat16_t> vCacheGm_;
  GlobalTensor<bfloat16_t> kOutGm_;
  GlobalTensor<bfloat16_t> vOutGm_;

  // Copy pipeline UB (two tiles of tileRows * headDim bf16).
  TBuf<TPosition::VECCALC> bufCopy_;
  LocalTensor<bfloat16_t> copyUb0_;
  LocalTensor<bfloat16_t> copyUb1_;

  // Compute UB. Layout (all regions 32B aligned: D % 16 == 0):
  //   bf16 landing pads: kRow[D], vRow[D], gamma[D], cos[D], sin[D]
  //   fp32 work: x[D], xSq[D], cos[D], sin[D], gamma[D], rstd[D], out[D], t1[D]
  //   int64 index scalar (8B).
  TBuf<TPosition::VECCALC> bufCalc_;
  LocalTensor<bfloat16_t> kRowUb_;
  LocalTensor<bfloat16_t> vRowUb_;
  LocalTensor<bfloat16_t> gammaUb_;
  LocalTensor<bfloat16_t> cosUb_;
  LocalTensor<bfloat16_t> sinUb_;
  LocalTensor<float> xF32_;
  LocalTensor<float> xSqF32_;
  LocalTensor<float> cosF32_;
  LocalTensor<float> sinF32_;
  LocalTensor<float> gammaF32_;
  LocalTensor<float> rstdF32_;
  LocalTensor<float> outF32_;
  LocalTensor<float> t1F32_;
  LocalTensor<int64_t> indexUb_;
  LocalTensor<int32_t> indexUb32_;  // int32 view of the same 8-byte UB slot

  int64_t H_ = 0;
  int64_t L_ = 0;
  int64_t D_ = 0;
  int64_t kvOffset_ = 0;
  int64_t totalRows_ = 0;
  int64_t rowStart_ = 0;
  int64_t rowEnd_ = 0;
  int64_t tileRows_ = 0;
};

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::Init(const InnerKvInitParams &params) {
  LoadTilingShape();
  SetGlobalBuffers(params);
  ComputeRowRange();
  InitCopyBuffer();
  InitComputeBuffer();
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::LoadTilingShape() {
  H_ = td_->numHead;
  L_ = td_->cacheLen;
  D_ = td_->headDim;
  kvOffset_ = td_->kvOffset;
  totalRows_ = td_->totalRows;
  tileRows_ = td_->tileRows;
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::SetGlobalBuffers(const InnerKvInitParams &params) {
  qkvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.qkv));
  gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.gamma));
  cosGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.cos));
  sinGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.sin));
  indexGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(params.index));
  indexGm32_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(params.index));
  kCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.kCache));
  vCacheGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.vCache));
  kOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.kCacheOut));
  vOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(params.vCacheOut));
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::ComputeRowRange() {
  // Contiguous row range owned by this core.
  uint64_t blockIdx = GetBlockIdx();
  rowStart_ = static_cast<int64_t>(blockIdx) * td_->rowsPerCore;
  rowEnd_ = rowStart_ + td_->rowsPerCore;
  if (rowStart_ > totalRows_) {
    rowStart_ = totalRows_;
  }
  if (rowEnd_ > totalRows_) {
    rowEnd_ = totalRows_;
  }
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::InitCopyBuffer() {
  // Copy double buffer: 2 tiles x tileRows * D bf16 (<= 32KB per tile).
  pipe_->InitBuffer(bufCopy_, static_cast<uint32_t>(COPY_BUFFER_COUNT * tileRows_ * D_ * sizeof(bfloat16_t)));
  copyUb0_ = bufCopy_.Get<bfloat16_t>();
  copyUb1_ = copyUb0_[tileRows_ * D_];
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::InitComputeBuffer() {
  // Compute buffer carve (byte offsets, each region a multiple of 32B).
  const uint32_t bf16Bytes = static_cast<uint32_t>(BF16_PAD_COUNT * D_ * sizeof(bfloat16_t));
  const uint32_t fp32Bytes = static_cast<uint32_t>(F32_WORK_COUNT * D_ * sizeof(float));
  pipe_->InitBuffer(bufCalc_, bf16Bytes + fp32Bytes + sizeof(int64_t));
  uint32_t off = 0;
  kRowUb_ = bufCalc_.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(bfloat16_t));
  vRowUb_ = bufCalc_.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(bfloat16_t));
  gammaUb_ = bufCalc_.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(bfloat16_t));
  cosUb_ = bufCalc_.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(bfloat16_t));
  sinUb_ = bufCalc_.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(bfloat16_t));
  xF32_ = bufCalc_.GetWithOffset<float>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(float));
  xSqF32_ = bufCalc_.GetWithOffset<float>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(float));
  cosF32_ = bufCalc_.GetWithOffset<float>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(float));
  sinF32_ = bufCalc_.GetWithOffset<float>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(float));
  gammaF32_ = bufCalc_.GetWithOffset<float>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(float));
  rstdF32_ = bufCalc_.GetWithOffset<float>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(float));
  outF32_ = bufCalc_.GetWithOffset<float>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(float));
  t1F32_ = bufCalc_.GetWithOffset<float>(static_cast<uint32_t>(D_), off);
  off += static_cast<uint32_t>(D_ * sizeof(float));
  indexUb_ = bufCalc_.GetWithOffset<int64_t>(1, off);
  indexUb32_ = bufCalc_.GetWithOffset<int32_t>(1, off);
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::Process() {
  if (rowStart_ >= rowEnd_) {
    return;  // idle core
  }
  // Phase 0: read the write position (scalar GM read via MTE2 + barrier).
  // The index arrives as int32 (mslite pipeline downgrades int64 graph
  // inputs) or int64; the tiling flag selects the decode width.
  int64_t pos = 0;
  if (td_->indexIsInt32 != 0) {
    DataCopyExtParams idxParams32{1, static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
    DataCopyPadExtParams<int32_t> idxPad32;
    DataCopyPad(indexUb32_, indexGm32_, idxParams32, idxPad32);
    PipeBarrier<PIPE_ALL>();
    pos = static_cast<int64_t>(indexUb32_.GetValue(0));
  } else {
    DataCopyExtParams idxParams{1, static_cast<uint32_t>(sizeof(int64_t)), 0, 0, 0};
    DataCopyPadExtParams<int64_t> idxPad;
    DataCopyPad(indexUb_, indexGm_, idxParams, idxPad);
    PipeBarrier<PIPE_ALL>();
    pos = indexUb_.GetValue(0);
  }

  if (pos < 0 || pos >= L_) {
    pos = 0;  // defensive clamp; tiling validates numel, host passes real position
  }

  // Phase 1: compute + write the pos rows this core owns.
  for (int64_t h = 0; h < H_; h++) {
    int64_t rowPos = h * L_ + pos;
    if (rowPos >= rowStart_ && rowPos < rowEnd_) {
      ProcessHead(h, rowPos);
    }
  }

  // Phase 2: copy everything else. The pos rows inside [rowStart_, rowEnd_)
  // are holes (already written by phase 1 / other cores own the rest).
  int64_t r = rowStart_;
  while (r < rowEnd_) {
    int64_t hole = -1;
    for (int64_t h = 0; h < H_; h++) {
      int64_t p = h * L_ + pos;
      if (p >= r && p < rowEnd_ && (hole < 0 || p < hole)) {
        hole = p;
      }
    }
    int64_t segEnd = (hole < 0) ? rowEnd_ : hole;
    if (segEnd > r) {
      CopyRange(kCacheGm_, kOutGm_, r, segEnd);
      CopyRange(vCacheGm_, vOutGm_, r, segEnd);
    }
    r = (hole < 0) ? rowEnd_ : hole + 1;
  }
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::ProcessHead(int64_t h, int64_t rowPos) {
  LoadRowInputs(h);
  NormalizeRow();
  RotateHalfRow();
  StoreRow(rowPos);
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::LoadRowInputs(int64_t h) {
  DataCopyExtParams rowParams{1, static_cast<uint32_t>(D_ * sizeof(bfloat16_t)), 0, 0, 0};
  DataCopyPadExtParams<bfloat16_t> padParams;

  // Load k row, v row, gamma, cos, sin (MTE2).
  DataCopyPad(kRowUb_, qkvGm_[static_cast<uint64_t>(kvOffset_ + h * D_)], rowParams, padParams);
  DataCopyPad(vRowUb_, qkvGm_[static_cast<uint64_t>(kvOffset_ + H_ * D_ + h * D_)], rowParams, padParams);
  DataCopyPad(gammaUb_, gammaGm_, rowParams, padParams);
  DataCopyPad(cosUb_, cosGm_, rowParams, padParams);
  DataCopyPad(sinUb_, sinGm_, rowParams, padParams);
  PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::NormalizeRow() {
  // Cast to fp32 (independent), then square.
  Cast(xF32_, kRowUb_, RoundMode::CAST_NONE, static_cast<int32_t>(D_));
  Cast(gammaF32_, gammaUb_, RoundMode::CAST_NONE, static_cast<int32_t>(D_));
  Cast(cosF32_, cosUb_, RoundMode::CAST_NONE, static_cast<int32_t>(D_));
  Cast(sinF32_, sinUb_, RoundMode::CAST_NONE, static_cast<int32_t>(D_));
  PipeBarrier<PIPE_V>();
  Mul(xSqF32_, xF32_, xF32_, static_cast<int32_t>(D_));
  PipeBarrier<PIPE_V>();

  // Halving tree while spans stay 32B aligned (>= F32_PER_BLOCK fp32 elements),
  // leaving F32_PER_BLOCK partial sums in xSqF32_[0..F32_PER_BLOCK).
  for (int64_t span = D_ >> 1; span >= F32_PER_BLOCK; span >>= 1) {
    Add(xSqF32_, xSqF32_, xSqF32_[span], static_cast<int32_t>(span));
    PipeBarrier<PIPE_V>();
  }

  // Scalar finish: sum the F32_PER_BLOCK partials, then mean + epsilon.
  float sq = xSqF32_.GetValue(0);
  for (int64_t i = 1; i < F32_PER_BLOCK; i++) {
    sq += xSqF32_.GetValue(static_cast<uint32_t>(i));
  }
  float meanEps = sq * td_->reciprocal + td_->epsilon;

  // Scalar -> vector injection via Duplicate (value rides the instruction,
  // no UB round trip), single-element Sqrt, read back, broadcast.
  Duplicate(xSqF32_, meanEps, 1);
  PipeBarrier<PIPE_V>();
  Sqrt(xSqF32_, xSqF32_, 1);
  PipeBarrier<PIPE_V>();
  float rms = xSqF32_.GetValue(0);
  Duplicate(rstdF32_, rms, static_cast<int32_t>(D_));
  PipeBarrier<PIPE_V>();

  // x = x / rms -> bf16 -> * gamma -> bf16: reproduce the export reference's
  // rounding boundaries ((k_fp32 * rstd).to(qkv.dtype) * gamma — torch bf16
  // elementwise rounds at each op output). Without these, the fused kernel
  // keeps fp32 through the whole chain and rounds once at the end, giving a
  // 1-2 ulp k-row difference vs the unfused graph that eventually flips
  // sampled tokens. bf16 landing pads already consumed: kRowUb (k input cast
  // above), gammaUb (gamma cast above).
  Div(xF32_, xF32_, rstdF32_, static_cast<int32_t>(D_));
  PipeBarrier<PIPE_V>();
  Cast(kRowUb_, xF32_, RoundMode::CAST_RINT, static_cast<int32_t>(D_));  // boundary 1
  PipeBarrier<PIPE_V>();
  Cast(xF32_, kRowUb_, RoundMode::CAST_NONE, static_cast<int32_t>(D_));
  PipeBarrier<PIPE_V>();
  Mul(xF32_, xF32_, gammaF32_, static_cast<int32_t>(D_));
  PipeBarrier<PIPE_V>();
  Cast(gammaUb_, xF32_, RoundMode::CAST_RINT, static_cast<int32_t>(D_));  // boundary 2
  PipeBarrier<PIPE_V>();
  Cast(xF32_, gammaUb_, RoundMode::CAST_NONE, static_cast<int32_t>(D_));
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::RotateHalfRow() {
  // RoPE rotate_half on the normed row (a = first half, b = second half,
  // c/s = cos/sin first half — the tensors carry duplicated halves).
  const int64_t half = D_ / ROPE_HALVES;
  LocalTensor<float> a = xF32_;
  LocalTensor<float> b = xF32_[half];
  LocalTensor<float> c = cosF32_;
  LocalTensor<float> s = sinF32_;
  LocalTensor<float> y0 = outF32_;
  LocalTensor<float> y1 = outF32_[half];
  Mul(y0, a, c, static_cast<int32_t>(half));  // a*c
  PipeBarrier<PIPE_V>();
  Mul(t1F32_, b, s, static_cast<int32_t>(half));  // b*s
  PipeBarrier<PIPE_V>();
  Sub(y0, y0, t1F32_, static_cast<int32_t>(half));  // out[0:h) = a*c - b*s
  PipeBarrier<PIPE_V>();
  Mul(y1, b, c, static_cast<int32_t>(half));  // b*c
  PipeBarrier<PIPE_V>();
  Mul(t1F32_, a, s, static_cast<int32_t>(half));  // a*s
  PipeBarrier<PIPE_V>();
  Add(y1, y1, t1F32_, static_cast<int32_t>(half));  // out[h:D) = b*c + a*s
  PipeBarrier<PIPE_V>();
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::StoreRow(int64_t rowPos) {
  DataCopyExtParams rowParams{1, static_cast<uint32_t>(D_ * sizeof(bfloat16_t)), 0, 0, 0};

  // Single bf16 round (reuse the k-row pad as output pad; its data was fully
  // consumed by the first Cast — V pipe is in order and barriers interleave).
  Cast(kRowUb_, outF32_, RoundMode::CAST_RINT, static_cast<int32_t>(D_));
  PipeBarrier<PIPE_ALL>();

  // Store the k row and the v row (MTE3, 3-arg UB->GM form — no pad params).
  DataCopyPad(kOutGm_[static_cast<uint64_t>(rowPos * D_)], kRowUb_, rowParams);
  DataCopyPad(vOutGm_[static_cast<uint64_t>(rowPos * D_)], vRowUb_, rowParams);
  PipeBarrier<PIPE_ALL>();  // drain before a following head reuses the pads
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::TileIn(const GlobalTensor<bfloat16_t> &srcGm, int64_t rowA,
                                                             int64_t rowsTotal, int64_t t,
                                                             const LocalTensor<bfloat16_t> &ub) {
  int64_t rows = rowsTotal - t * tileRows_;
  if (rows > tileRows_) {
    rows = tileRows_;
  }
  DataCopyExtParams params{1, static_cast<uint32_t>(rows * D_ * sizeof(bfloat16_t)), 0, 0, 0};
  DataCopyPadExtParams<bfloat16_t> padParams;
  DataCopyPad(ub, srcGm[static_cast<uint64_t>((rowA + t * tileRows_) * D_)], params, padParams);
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::TileOut(const GlobalTensor<bfloat16_t> &dstGm, int64_t rowA,
                                                              int64_t rowsTotal, int64_t t,
                                                              const LocalTensor<bfloat16_t> &ub) {
  int64_t rows = rowsTotal - t * tileRows_;
  if (rows > tileRows_) {
    rows = tileRows_;
  }
  DataCopyExtParams params{1, static_cast<uint32_t>(rows * D_ * sizeof(bfloat16_t)), 0, 0, 0};
  DataCopyPad(dstGm[static_cast<uint64_t>((rowA + t * tileRows_) * D_)], ub, params);  // 3-arg UB->GM form
}

__aicore__ inline void InnerKvRmsNormRopeCacheKernel::CopyRange(const GlobalTensor<bfloat16_t> &srcGm,
                                                                const GlobalTensor<bfloat16_t> &dstGm, int64_t rowA,
                                                                int64_t rowB) {
  if (rowB <= rowA) {
    return;
  }
  const int64_t rows = rowB - rowA;
  const int64_t numTiles = (rows + tileRows_ - 1) / tileRows_;

  // Sequential per-tile copy: load -> fence -> store -> fence. A classic
  // double-buffer pipeline (two outstanding MTE2_MTE3 SetFlags on different
  // event ids) deadlocks the 910B AIV core — only one outstanding set per
  // MTE2->MTE3 direction is safe with raw events, so keep the fences
  // adjacent and fully drained before the next tile. Per-core traffic is
  // ~100KB per decode step; the serialization costs single-digit us.
  for (int64_t t = 0; t < numTiles; t++) {
    TileIn(srcGm, rowA, rows, t, copyUb0_);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    TileOut(dstGm, rowA, rows, t, copyUb0_);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID2);
  }
}

}  // namespace InnerKv

#endif  // INNER_KV_RMS_NORM_ROPE_CACHE_H
