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

/* fused_causal_conv_update.cpp FusedCausalConvUpdate device entry
 * (ascend910b, AIV vector only).
 *
 * Single-token (T==1) / short-block decode causal conv, continuing from a
 * running [B, C, K] state:
 *   window   = concat(state[..., 1:], x)            (oldest .. newest)
 *   y[t]     = silu( (window[t : t+K] * w).sum(-1) + bias )
 *   newstate = window[L-K : L],  L = K-1+T
 *
 * Numerics mirror the deployed eager chain bit for bit:
 *   - every tap product is rounded to bf16 (the eager Mul is a bf16 op),
 *   - the K products are accumulated in fp32 and rounded to bf16 (torch sum
 *     accumulates half/bfloat16 in fp32 and returns bf16),
 *   - the bias add is an fp32 add of two bf16 values rounded to bf16,
 *   - SiLU is fp32 x*sigmoid(x) rounded to bf16 (F.silu on bf16).
 *
 * Layout: x/y [B, C, T], weight [C, K], bias [C], state in/out [B, C, K].
 * Channels are tiled by FUSED_CAUSAL_CONV_UPDATE_TILE_C; the K taps of a channel
 * are contiguous in weight/state, so per-tap columns are fetched with the
 * in-UB vector Gather (byte offsets), and the state/y columns are interleaved
 * back with a second Gather (Scatter is not implemented on dav_c220).
 */

#include "kernel_operator.h"
#include "fused_causal_conv_update_tiling_data.h"

using namespace AscendC;

namespace {

constexpr int64_t TILE_C = fused_causal_conv_update_tiling_detail::FUSED_CAUSAL_CONV_UPDATE_TILE_C;
constexpr int64_t NUM_TAPS = fused_causal_conv_update_tiling_detail::FUSED_CAUSAL_CONV_UPDATE_NUM_TAPS;
constexpr int64_t MAX_T = fused_causal_conv_update_tiling_detail::FUSED_CAUSAL_CONV_UPDATE_MAX_T;
constexpr int64_t ALIGN = 32;
constexpr int64_t BYTES_BF16 = 2;
constexpr int64_t BYTES_F32 = 4;
constexpr int64_t TAP_INDEX_2 = 2;
constexpr int64_t TAP_INDEX_3 = 3;

__aicore__ inline void SyncMte2ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_V));
  SetFlag<HardEvent::MTE2_V>(id);
  WaitFlag<HardEvent::MTE2_V>(id);
}
__aicore__ inline void SyncVToMte3(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_MTE3));
  SetFlag<HardEvent::V_MTE3>(id);
  WaitFlag<HardEvent::V_MTE3>(id);
}
__aicore__ inline void SyncMte3ToMte2(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE3_MTE2));
  SetFlag<HardEvent::MTE3_MTE2>(id);
  WaitFlag<HardEvent::MTE3_MTE2>(id);
}
__aicore__ inline void SyncMte3ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE3_V));
  SetFlag<HardEvent::MTE3_V>(id);
  WaitFlag<HardEvent::MTE3_V>(id);
}

struct UbScratch {
  TBuf<TPosition::VECCALC> buf;
  LocalTensor<bfloat16_t> sFlatB, wFlatB, xB, yB, biasB, newFlatB, prodB, yFlatB;
  LocalTensor<float> sFlatF, wFlatF, xF, biasF, accF, prodF, convF;
  LocalTensor<float> negF, expF, denF, sigF, onesF, newFlatF, yFlatF;
  LocalTensor<float> colsF, ycolsF;  // column-major staging for the interleave
  LocalTensor<float> wcolF[NUM_TAPS], scolF[NUM_TAPS];
  LocalTensor<float> xcolF[MAX_T], ycolF[MAX_T];
  LocalTensor<int32_t> idxW[NUM_TAPS], idxX[MAX_T];
  LocalTensor<int32_t> idxIK, idxIY;  // interleave perms for state and y
  LocalTensor<int32_t> ramp, tmpI;    // vector-built index base / scratch
};

__aicore__ inline int64_t Align32(int64_t b) { return (b + ALIGN - 1) / ALIGN * ALIGN; }

// Reserve `elems` elements of `bytes` each at the running (32B-aligned) offset.
__aicore__ inline int64_t Take(int64_t &o, int64_t elems, int64_t bytes) {
  int64_t off = o;
  o = Align32(o + elems * bytes);
  return off;
}

__aicore__ inline LocalTensor<float> WinAt(const UbScratch &ub, int64_t s, int64_t K) {
  if (s < K - 1) {
    return ub.scolF[s + 1];
  }
  return ub.xcolF[s - (K - 1)];
}

__aicore__ inline void InitScratch(TPipe *pipe, UbScratch &ub) {
  int64_t o = 0;
  const int64_t cN = TILE_C;
  const int64_t cNK = cN * NUM_TAPS;
  const int64_t cNT = cN * MAX_T;

  int64_t oSB = Take(o, cNK, BYTES_BF16);
  int64_t oWB = Take(o, cNK, BYTES_BF16);
  int64_t oXB = Take(o, cNT, BYTES_BF16);
  int64_t oYB = Take(o, cN, BYTES_BF16);
  int64_t oBB = Take(o, cN, BYTES_BF16);
  int64_t oNB = Take(o, cNK, BYTES_BF16);
  int64_t oPB = Take(o, cN, BYTES_BF16);
  int64_t oYFB = Take(o, cNT, BYTES_BF16);

  int64_t oSF = Take(o, cNK, BYTES_F32);
  int64_t oWF = Take(o, cNK, BYTES_F32);
  int64_t oXF = Take(o, cNT, BYTES_F32);
  int64_t oBF = Take(o, cN, BYTES_F32);
  int64_t oAcc = Take(o, cN, BYTES_F32);
  int64_t oProd = Take(o, cN, BYTES_F32);
  int64_t oConv = Take(o, cN, BYTES_F32);
  int64_t oNeg = Take(o, cN, BYTES_F32);
  int64_t oExp = Take(o, cN, BYTES_F32);
  int64_t oDen = Take(o, cN, BYTES_F32);
  int64_t oSig = Take(o, cN, BYTES_F32);
  int64_t oOne = Take(o, cN, BYTES_F32);
  int64_t oNF = Take(o, cNK, BYTES_F32);
  int64_t oYFF = Take(o, cNT, BYTES_F32);
  int64_t oCols = Take(o, cNK, BYTES_F32);
  int64_t oYCols = Take(o, cNT, BYTES_F32);
  int64_t oWC[NUM_TAPS];
  for (int k = 0; k < NUM_TAPS; k++) oWC[k] = Take(o, cN, BYTES_F32);
  int64_t oSC[NUM_TAPS];
  for (int k = 0; k < NUM_TAPS; k++) oSC[k] = Take(o, cN, BYTES_F32);
  int64_t oXC[MAX_T];
  for (int s = 0; s < MAX_T; s++) oXC[s] = Take(o, cN, BYTES_F32);
  int64_t oYC[MAX_T];
  for (int s = 0; s < MAX_T; s++) oYC[s] = Take(o, cN, BYTES_F32);
  int64_t oIW[NUM_TAPS];
  for (int k = 0; k < NUM_TAPS; k++) oIW[k] = Take(o, cN, BYTES_F32);
  int64_t oIX[MAX_T];
  for (int s = 0; s < MAX_T; s++) oIX[s] = Take(o, cN, BYTES_F32);
  int64_t oIIK = Take(o, cNK, BYTES_F32);
  int64_t oIIY = Take(o, cNT, BYTES_F32);
  int64_t oRamp = Take(o, cNK, BYTES_F32);
  int64_t oTmpI = Take(o, cNK, BYTES_F32);

  pipe->InitBuffer(ub.buf, o);
  ub.sFlatB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oSB));
  ub.wFlatB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oWB));
  ub.xB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cNT), static_cast<uint32_t>(oXB));
  ub.yB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oYB));
  ub.biasB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oBB));
  ub.newFlatB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oNB));
  ub.prodB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oPB));
  ub.yFlatB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(cNT), static_cast<uint32_t>(oYFB));

  ub.sFlatF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oSF));
  ub.wFlatF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oWF));
  ub.xF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cNT), static_cast<uint32_t>(oXF));
  ub.biasF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oBF));
  ub.accF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oAcc));
  ub.prodF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oProd));
  ub.convF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oConv));
  ub.negF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oNeg));
  ub.expF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oExp));
  ub.denF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oDen));
  ub.sigF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oSig));
  ub.onesF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oOne));
  ub.newFlatF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oNF));
  ub.yFlatF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cNT), static_cast<uint32_t>(oYFF));
  ub.colsF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oCols));
  ub.ycolsF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cNT), static_cast<uint32_t>(oYCols));
  ub.idxIK = ub.buf.GetWithOffset<int32_t>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oIIK));
  ub.idxIY = ub.buf.GetWithOffset<int32_t>(static_cast<uint32_t>(cNT), static_cast<uint32_t>(oIIY));
  ub.ramp = ub.buf.GetWithOffset<int32_t>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oRamp));
  ub.tmpI = ub.buf.GetWithOffset<int32_t>(static_cast<uint32_t>(cNK), static_cast<uint32_t>(oTmpI));
  for (int k = 0; k < NUM_TAPS; k++) {
    ub.wcolF[k] = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oWC[k]));
    ub.scolF[k] = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oSC[k]));
  }
  for (int s = 0; s < MAX_T; s++) {
    ub.xcolF[s] = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oXC[s]));
    ub.ycolF[s] = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oYC[s]));
  }
  for (int k = 0; k < NUM_TAPS; k++) {
    ub.idxW[k] = ub.buf.GetWithOffset<int32_t>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oIW[k]));
  }
  for (int s = 0; s < MAX_T; s++) {
    ub.idxX[s] = ub.buf.GetWithOffset<int32_t>(static_cast<uint32_t>(cN), static_cast<uint32_t>(oIX[s]));
  }
}

__aicore__ inline void InitIndices(UbScratch &ub, TPipe *p, int64_t K, int64_t T) {
  // Byte offsets (the Gather srcOffset table is in bytes).
  //  * idxW[k] / idxX[s]: pick tap k out of the packed [C, K] state/weight rows
  //    and token s out of the packed [C, T] x rows.
  //  * idxIK / idxIY: interleave K (resp. T) column-major staging buffers into
  //    the packed [C, K] / [C, T] output rows.  Scatter is not implemented on
  //    dav_c220, so this permutation is done with a second Gather instead.
  const int32_t cN = static_cast<int32_t>(TILE_C);
  const int32_t cNK = static_cast<int32_t>(TILE_C * NUM_TAPS);
  // Build the scalar-written table first, before any vector op touches this
  // TBuf: mixing a runtime-bound SetValue loop between vector writes made the
  // 910B toolchain emit a V->S/S->V pair that deadlocked the core.  The loop
  // shape (constant inner bound + guarded store) is the one the previous
  // all-scalar version used, and it is unrolled, not runtime-bound.
  if (T > 1) {
    for (int i = 0; i < cN; i++) {
      for (int t = 0; t < MAX_T; t++) {
        if (t < T) {
          ub.idxIY.SetValue(i * static_cast<int32_t>(T) + t, static_cast<int32_t>((t * TILE_C + i) * BYTES_F32));
        }
      }
    }
  }
  // The remaining tables are vector-built: `ramp` holds 0 .. cNK-1 from one
  // CreateVecIndex plus 3 Adds.  The old all-scalar build cost ~13.5 us per
  // launch (the fixed cost of this op at decode sizes), independent of C.
  CreateVecIndex(ub.ramp, static_cast<int32_t>(0), static_cast<uint32_t>(cN));
  for (int c = 1; c < NUM_TAPS; c++) {
    Adds(ub.ramp[c * cN], ub.ramp, static_cast<int32_t>(c * cN), cN);
  }

  // idxW[k][i] = (i*K + k) * 4 bytes.
  for (int k = 0; k < NUM_TAPS; k++) {
    Muls(ub.idxW[k], ub.ramp, static_cast<int32_t>(K * BYTES_F32), cN);
    Adds(ub.idxW[k], ub.idxW[k], static_cast<int32_t>(k * BYTES_F32), cN);
  }

  // idxIK[p] = (p%K)*TILE_C*4 + (p/K)*4
  //          = p*TILE_C*4 - (p/K)*(TILE_C*4*K - 4),  p/K = p >> 2.
  ShiftRight(ub.tmpI, ub.ramp, static_cast<int32_t>(2), cNK);
  Muls(ub.idxIK, ub.ramp, static_cast<int32_t>(TILE_C * BYTES_F32), cNK);
  Muls(ub.tmpI, ub.tmpI, static_cast<int32_t>(-(TILE_C * BYTES_F32 * NUM_TAPS - BYTES_F32)), cNK);
  Add(ub.idxIK, ub.idxIK, ub.tmpI, cNK);

  // idxX[s][i] = (i*T + s) * 4 bytes (only the T>1 gather path uses it).
  if (T > 1) {
    for (int s = 0; s < MAX_T; s++) {
      if (s < T) {
        Muls(ub.idxX[s], ub.ramp, static_cast<int32_t>(T * BYTES_F32), cN);
        Adds(ub.idxX[s], ub.idxX[s], static_cast<int32_t>(s * BYTES_F32), cN);
      }
    }
  }
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::S_V));
  SetFlag<HardEvent::S_V>(id);
  WaitFlag<HardEvent::S_V>(id);
}

// Gather-permute `n` contiguous columns of TILE_C fp32 values into packed rows.
// Column j lives at src[j*TILE_C ..], output element i*n+j comes from column j.
__aicore__ inline void Interleave(const LocalTensor<float> &src, const LocalTensor<int32_t> &idx,
                                  const LocalTensor<float> &dst, int64_t n) {
  Gather(dst, src, idx.ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0), static_cast<uint32_t>(TILE_C * n));
}

// out = silu(bf16((sum_k bf16(win_k * w_k)) + bias)), replicating the eager
// decode chain's rounding.  win_k are fp32 (exact bf16 values).
__aicore__ inline void ConvSiluColumn(UbScratch &ub, const LocalTensor<float> &win0, const LocalTensor<float> &win1,
                                      const LocalTensor<float> &win2, const LocalTensor<float> &win3,
                                      LocalTensor<float> &outF) {
  const int32_t n = static_cast<int32_t>(TILE_C);
  Mul(ub.accF, win0, ub.wcolF[0], n);
  Cast(ub.prodB, ub.accF, RoundMode::CAST_RINT, n);
  Cast(ub.accF, ub.prodB, RoundMode::CAST_NONE, n);

  Mul(ub.prodF, win1, ub.wcolF[1], n);
  Cast(ub.prodB, ub.prodF, RoundMode::CAST_RINT, n);
  Cast(ub.prodF, ub.prodB, RoundMode::CAST_NONE, n);
  Add(ub.accF, ub.accF, ub.prodF, n);

  Mul(ub.prodF, win2, ub.wcolF[TAP_INDEX_2], n);
  Cast(ub.prodB, ub.prodF, RoundMode::CAST_RINT, n);
  Cast(ub.prodF, ub.prodB, RoundMode::CAST_NONE, n);
  Add(ub.accF, ub.accF, ub.prodF, n);

  Mul(ub.prodF, win3, ub.wcolF[TAP_INDEX_3], n);
  Cast(ub.prodB, ub.prodF, RoundMode::CAST_RINT, n);
  Cast(ub.prodF, ub.prodB, RoundMode::CAST_NONE, n);
  Add(ub.accF, ub.accF, ub.prodF, n);

  // sum is a bf16 tensor in the eager chain -> round before the bias add.
  Cast(ub.prodB, ub.accF, RoundMode::CAST_RINT, n);
  Cast(ub.accF, ub.prodB, RoundMode::CAST_NONE, n);
  Add(ub.accF, ub.accF, ub.biasF, n);
  Cast(ub.prodB, ub.accF, RoundMode::CAST_RINT, n);
  Cast(ub.convF, ub.prodB, RoundMode::CAST_NONE, n);

  // silu(x) = x * (1 / (1 + exp(-x))) in fp32, rounded to bf16.
  Muls(ub.negF, ub.convF, static_cast<float>(-1.0), n);
  Exp(ub.expF, ub.negF, n);
  Adds(ub.denF, ub.expF, static_cast<float>(1.0), n);
  Div(ub.sigF, ub.onesF, ub.denF, n);
  Mul(outF, ub.convF, ub.sigF, n);
}

}  // namespace

extern "C" __global__ __aicore__ void fused_causal_conv_update(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR state,
                                                               GM_ADDR y, GM_ADDR state_out, GM_ADDR workspaceGM,
                                                               GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(fused_causal_conv_update_tiling_detail::FusedCausalConvUpdateTilingData);
  GET_TILING_DATA(tiling, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if ASCEND_IS_AIV {
    (void)workspaceGM;
    const int64_t B = tiling.B;
    const int64_t C = tiling.C;
    const int64_t T = tiling.T;
    const int64_t K = tiling.K;
    const int64_t cores = tiling.usedCoreNum;
    const int64_t bid = static_cast<int64_t>(GetBlockIdx());
    const int64_t nTiles = C / TILE_C;
    const int64_t units = B * nTiles;

    GlobalTensor<bfloat16_t> xGm, wGm, bGm, stGm, yGm, soGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x), B * C * T);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight), C * K);
    bGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(bias), C);
    stGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(state), B * C * K);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y), B * C * T);
    soGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(state_out), B * C * K);

    TPipe pipe;
    UbScratch ub;
    InitScratch(&pipe, ub);
    Duplicate(ub.onesF, static_cast<float>(1.0), static_cast<int32_t>(TILE_C));
    InitIndices(ub, &pipe, K, T);

    const int32_t cN = static_cast<int32_t>(TILE_C);

    for (int64_t u = bid; u < units; u += cores) {
      const int64_t b = u / nTiles;
      const int64_t tile = u % nTiles;
      const int64_t c0 = tile * TILE_C;
      const int64_t rowBase = (b * C + c0);

      DataCopy(ub.sFlatB, stGm[rowBase * K], static_cast<uint32_t>(TILE_C * K));
      DataCopy(ub.wFlatB, wGm[c0 * K], static_cast<uint32_t>(TILE_C * K));
      DataCopy(ub.biasB, bGm[c0], static_cast<uint32_t>(TILE_C));
      DataCopy(ub.xB, xGm[rowBase * T], static_cast<uint32_t>(TILE_C * T));
      SyncMte2ToV(&pipe);

      Cast(ub.sFlatF, ub.sFlatB, RoundMode::CAST_NONE, cN * static_cast<int32_t>(K));
      Cast(ub.wFlatF, ub.wFlatB, RoundMode::CAST_NONE, cN * static_cast<int32_t>(K));
      Cast(ub.biasF, ub.biasB, RoundMode::CAST_NONE, cN);
      Cast(ub.xF, ub.xB, RoundMode::CAST_NONE, cN * static_cast<int32_t>(T));

      for (int k = 0; k < NUM_TAPS; k++) {
        Gather(ub.wcolF[k], ub.wFlatF, ub.idxW[k].ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0),
               static_cast<uint32_t>(TILE_C));
        if (k >= 1) {
          Gather(ub.scolF[k], ub.sFlatF, ub.idxW[k].ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0),
                 static_cast<uint32_t>(TILE_C));
        }
      }
      if (T == 1) {
        // xF is already the (contiguous) single new-token column.
        Muls(ub.xcolF[0], ub.xF, static_cast<float>(1.0), cN);
      } else {
        for (int s = 0; s < MAX_T; s++) {
          if (s < T) {
            Gather(ub.xcolF[s], ub.xF, ub.idxX[s].ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0),
                   static_cast<uint32_t>(TILE_C));
          }
        }
      }

      for (int64_t t = 0; t < T; t++) {
        // window[t + k] -> state column (t+k+1) while t+k < K-1, else x column.
        ConvSiluColumn(ub, WinAt(ub, t, K), WinAt(ub, t + 1, K), WinAt(ub, t + 2, K), WinAt(ub, t + 3, K), ub.ycolF[t]);
      }

      // New state = window[L-K : L], L = K-1+T  ->  taps s = T-1 .. T+K-2.
      // Stage the K columns contiguously, then permute them into packed rows
      // (Muls by 1 keeps the exact fp32 value, including signed zero).
      for (int j = 0; j < NUM_TAPS; j++) {
        Muls(ub.colsF[j * TILE_C], WinAt(ub, T - 1 + j, K), static_cast<float>(1.0), cN);
      }
      Interleave(ub.colsF, ub.idxIK, ub.newFlatF, K);
      Cast(ub.newFlatB, ub.newFlatF, RoundMode::CAST_RINT, cN * static_cast<int32_t>(K));

      if (T == 1) {
        Cast(ub.yB, ub.ycolF[0], RoundMode::CAST_RINT, cN);
      } else {
        for (int64_t t = 0; t < T; t++) {
          Muls(ub.ycolsF[t * TILE_C], ub.ycolF[t], static_cast<float>(1.0), cN);
        }
        Interleave(ub.ycolsF, ub.idxIY, ub.yFlatF, T);
        Cast(ub.yFlatB, ub.yFlatF, RoundMode::CAST_RINT, cN * static_cast<int32_t>(T));
      }
      SyncVToMte3(&pipe);

      DataCopy(yGm[rowBase * T], (T == 1) ? ub.yB : ub.yFlatB, static_cast<uint32_t>(TILE_C * T));
      DataCopy(soGm[rowBase * K], ub.newFlatB, static_cast<uint32_t>(TILE_C * K));
      SyncMte3ToV(&pipe);
      SyncMte3ToMte2(&pipe);
    }
  }
}
