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
// 2x2 write-back of the InnerBatchMatMul kernel.
// Included from inner_batch_matmul_swiglu_kernel.h after the class declaration (not standalone).
#ifndef INNER_BATCH_MATMUL_SWIGLU_KERNEL_WRITEBACK_H_
#define INNER_BATCH_MATMUL_SWIGLU_KERNEL_WRITEBACK_H_

namespace InnerBatchMatMulSwiGLU {

// Write-back of the four quadrants (L0C->UB->Cast->NZ2ND->GM). There is no L0C ping-pong, so the
// write-back completes at the end of the tile.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::Tile2WriteBack(LocalTensor<float> &c1, const Tile2Tile &t) {
  Sync<HardEvent::M_V>();
  // M_V does not cover MTE2: the quadrants below read L0C on the MTE2 pipe, so the Cube write must
  // be ordered against that pipe explicitly instead of leaning on the M_MTE1 drain timing.
  Sync<HardEvent::M_MTE2>();
  if (wbFused_ && fuseSwiGLU_) {
    Tile2WriteBackFused(c1, t);
    return;
  }
  if (wbFused_) {
    Tile2WriteBackDeferred(c1, t);
    return;
  }
  const uint32_t nFrac0 = (t.n1 < t.n1sub) ? t.n1 : t.n1sub;
  const uint32_t nFrac1 = (t.n1 > t.n1sub) ? (t.n1 - t.n1sub) : 0U;
  for (uint32_t qi = 0; qi < t.qm; ++qi) {
    const uint32_t mq = (qi == 0) ? ((t.m1 < t.m1sub) ? t.m1 : t.m1sub) : (t.m1 - t.m1sub);
    for (uint32_t qj = 0; qj < t.qn; ++qj) {
      QuadDesc q;
      q.m1 = mq;
      q.n1 = (qj == 0) ? nFrac0 : nFrac1;
      // In the [n][m] L0C layout every n-fractal only spans mq m-fractals, so the column-quadrant
      // offset is qj*n1sub*mq rather than a fixed baseM*baseN: for an M tail tile (mq < baseM/16)
      // the second column quadrant would otherwise read from the wrong L0C position.
      q.l0cOff = qi * tileM_ * p_->baseN + qj * t.n1sub * mq * kFractalElems;
      q.mRowOff = t.mLo + qi * p_->baseM;  // global row offset
      q.nColOff = t.nLo + qj * p_->baseN;  // global column offset
      q.cOff = t.offC;
      WriteBackQuad(q);
    }
  }
}

// Fused gate/up + SwiGLU epilogue: the 256-column super tile has 128-column gate/up column block
// pairs interleaved in L2/GM, so each drained row quadrant holds 8 gate n-fractals followed by the
// matching 8 up n-fractals in UB. Compute y = fp16(up * fp16(gate * fp16(sigmoid_fp32(gate) * s)))
// with the exact OptSwiGluNDSplit numeric chain and store the N/2-column result directly in GM
// FRACTAL_NZ layout ([N1out][M1][16][16]), eliminating the intermediate ND write/read and
// OptSwiGluNDSplit kernel.
__aicore__ inline void InnerBatchMatMulSwiGLUKernel::SwiGluChain(const LocalTensor<half> &gateH,
                                                                 const LocalTensor<half> &upH, LocalTensor<half> &outH,
                                                                 uint32_t elems) {
  LocalTensor<float> fA = ubTmpF32A_.Get<float>();
  LocalTensor<float> fB = ubTmpF32B_.Get<float>();
  LocalTensor<float> ones = ubOnes_.Get<float>();
  LocalTensor<half> sigH = ubSigH_.Get<half>();
  for (uint32_t off = 0; off < elems; off += kSwiChunkElems) {
    const uint32_t len = ((elems - off) < kSwiChunkElems) ? (elems - off) : kSwiChunkElems;
    Cast(fA, gateH[off], RoundMode::CAST_NONE, len);  // g32 = float(g16)
    Muls(fB, fA, -1.0f, len);                         // -g32
    Exp(fB, fB, len);                                 // e32 = exp(-g32)
    Adds(fB, fB, 1.0f, len);                          // d32 = 1 + e32
    Div(fA, ones, fB, len);                           // sig32 = onesValue / d32
    Cast(sigH, fA, RoundMode::CAST_NONE, len);        // sig16
    Mul(sigH, gateH[off], sigH, len);                 // silu16 = gate * sig16
    Mul(outH[off], upH[off], sigH, len);              // y16 = up * silu16
    if (outScale_ != 1.0f && !foldScale_) {
      Muls(outH[off], outH[off], static_cast<half>(outScale_), len);
    }
  }
}

__aicore__ inline void InnerBatchMatMulSwiGLUKernel::StoreQuadNz(const QuadDesc &q, uint32_t outN1) {
  const uint32_t m1All = p_->m / kFractalDim;
  const uint32_t outN1Base = q.nColOff / (2U * kFractalDim);  // output NZ n-fractal start
  const uint32_t mBlock = q.mRowOff / kFractalDim;
  const uint64_t dstOff = q.cOff + (static_cast<uint64_t>(outN1Base) * m1All + mBlock) * kFractalElems;
  DataCopyParams gout;
  gout.blockCount = static_cast<uint16_t>(outN1);             // 8 output n-fractals
  gout.blockLen = static_cast<uint16_t>(q.m1 * kFractalDim);  // q.m1 m-fractals (16 blocks each)
  gout.srcStride = 0;
  gout.dstStride = static_cast<uint16_t>((m1All - q.m1) * kFractalDim);
  DataCopy(cGm_[dstOff], ubYH_.Get<half>(), gout);
}

}  // namespace InnerBatchMatMulSwiGLU

#endif  // INNER_BATCH_MATMUL_SWIGLU_KERNEL_WRITEBACK_H_
