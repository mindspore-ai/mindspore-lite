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

/* inner_moe_decode_up.cpp InnerMoeDecodeUp device entry (ascend910b, AIV only).
 *
 *   out[e, j] = bf16( f32(bf16(dot(x, w[idx[e], I+j, :]))) *
 *                    silu(f32(bf16(dot(x, w[idx[e], j, :])))) )
 *
 * The deployed path materializes both gathered expert slices (8 MB) and then
 * reads them back through a bmm; here each selected row is read exactly once,
 * GM -> UB, and the swiglu is applied on the AIV.  The expert ids live in
 * device memory and are read inside the kernel, so a captured NPUGraph sees
 * the ids copied in between replays.
 *
 * Numerics: every dot is an fp32 accumulation rounded to bf16 (the bmm output
 * rounding), the up half is upcast back to fp32 and multiplied by the fp32
 * silu of the rounded gate, and the product is rounded to bf16.  The
 * reduction is a 64-lane WholeReduceSum tree followed by a second WRS over the
 * H/64 partials -- a deterministic fp32 order, not torch's cube order, so a
 * dot may differ from the reference by one bf16 ulp.
 *
 * Layout: x [H], w [E, 2*I, H], idx [TOPK] int32, out [TOPK, I].  One task is
 * one (e, j) output element; the two rows are prefetched through a two-deep
 * queue so the HBM latency of the next task overlaps the current one.  The
 * per-element epilogue (bf16 round-trip, swiglu) is elementwise, so it runs
 * once per GROUP tasks over their 32B slots -- one vector repeat for eight
 * outputs instead of ten one-repeat instructions per output. */

#include "kernel_operator.h"
#include "inner_moe_decode_up_tiling_data.h"

using namespace AscendC;

namespace {

// fp32 lanes per reduce window (one WholeReduceSum step).
constexpr int64_t RED_LANES = inner_moe_decode_up_tiling_detail::INNER_MOE_DECODE_UP_RED_LANES;
constexpr int64_t BLK_F32 = 8;  // fp32 elements per 32B block
constexpr int64_t ALIGN = 32;
constexpr int64_t BYTES_F32 = 4;
constexpr int64_t BYTES_BF16 = 2;
constexpr int64_t SCAL_LANES = 8;               // one 32B block per scalar staging buffer
constexpr int64_t GROUP = 8;                    // tasks sharing one batched epilogue
constexpr int64_t GLANES = GROUP * SCAL_LANES;  // 64 lanes: one vector repeat
constexpr int64_t SCAL_VECS = 6;                // neg / exp / den / sig / silu / outv staging vectors
constexpr int64_t GATE_UP_FACTOR = 2;           // the 2*I weight rows split into gate and up
constexpr int64_t QUEUE_DEPTH = 2;              // TQue depth for the prefetch and output queues

__aicore__ inline void SyncMte2ToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::MTE2_V));
  SetFlag<HardEvent::MTE2_V>(id);
  WaitFlag<HardEvent::MTE2_V>(id);
}
__aicore__ inline void SyncVToS(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::V_S));
  SetFlag<HardEvent::V_S>(id);
  WaitFlag<HardEvent::V_S>(id);
}
__aicore__ inline void SyncSToV(TPipe *p) {
  int32_t id = static_cast<int32_t>(p->FetchEventID(HardEvent::S_V));
  SetFlag<HardEvent::S_V>(id);
  WaitFlag<HardEvent::S_V>(id);
}

__aicore__ inline int64_t Align32(int64_t bytes) { return (bytes + ALIGN - 1) / ALIGN * ALIGN; }

// Reserve `elems` elements of `bytes` each at the running (32B-aligned) offset.
__aicore__ inline int64_t Take(int64_t &o, int64_t elems, int64_t bytes) {
  int64_t off = o;
  o = Align32(o + elems * bytes);
  return off;
}

struct UbScratch {
  TBuf<TPosition::VECCALC> buf;
  LocalTensor<bfloat16_t> xB;     // [H] bf16 staging for the fp32 x broadcast
  LocalTensor<float> xRep2;       // [2H] [x, x] so one Mul produces both dots
  LocalTensor<float> tileF;       // [2H] fp32 gate row then up row
  LocalTensor<float> partG;       // [H/64] gate partial sums
  LocalTensor<float> partU;       // [H/64] up partial sums
  LocalTensor<float> dotG;        // [GLANES] gate dots, one 32B slot per task
  LocalTensor<float> dotU;        // [GLANES] up dots, one 32B slot per task
  LocalTensor<bfloat16_t> dotGB;  // [GLANES] gate bf16 round-trip
  LocalTensor<bfloat16_t> dotUB;  // [GLANES] up bf16 round-trip
  LocalTensor<float> gateF;       // [GLANES] rounded gate upcast to fp32
  LocalTensor<float> upF;         // [GLANES] rounded up upcast to fp32
  LocalTensor<float> scal;        // [6 * GLANES] neg/exp/den/sig/silu/outv
  LocalTensor<float> ones;        // [GLANES]
  LocalTensor<bfloat16_t> outB;   // [GLANES] final bf16 round-trip staging
  LocalTensor<float> outSpan;     // [maxTasksPerCore] this core's output span
};

__aicore__ inline void InitScratch(TPipe *pipe, UbScratch &ub, int64_t H, int64_t maxTasks) {
  const int64_t m = H / RED_LANES;
  int64_t o = 0;
  const int64_t oXB = Take(o, H, BYTES_BF16);
  const int64_t oXRep2 = Take(o, GATE_UP_FACTOR * H, BYTES_F32);
  const int64_t oTileF = Take(o, GATE_UP_FACTOR * H, BYTES_F32);
  const int64_t oPartG = Take(o, m, BYTES_F32);
  const int64_t oPartU = Take(o, m, BYTES_F32);
  const int64_t oDotG = Take(o, GLANES, BYTES_F32);
  const int64_t oDotU = Take(o, GLANES, BYTES_F32);
  const int64_t oDotGB = Take(o, GLANES, BYTES_BF16);
  const int64_t oDotUB = Take(o, GLANES, BYTES_BF16);
  const int64_t oGateF = Take(o, GLANES, BYTES_F32);
  const int64_t oUpF = Take(o, GLANES, BYTES_F32);
  const int64_t oScal = Take(o, SCAL_VECS * GLANES, BYTES_F32);
  const int64_t oOnes = Take(o, GLANES, BYTES_F32);
  const int64_t oOutB = Take(o, GLANES, BYTES_BF16);
  const int64_t oOutSpan = Take(o, maxTasks, BYTES_F32);
  pipe->InitBuffer(ub.buf, static_cast<uint32_t>(o));

  ub.xB = ub.buf.GetWithOffset<bfloat16_t>(static_cast<uint32_t>(H), static_cast<uint32_t>(oXB));
  ub.xRep2 = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(GATE_UP_FACTOR * H), static_cast<uint32_t>(oXRep2));
  ub.tileF = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(GATE_UP_FACTOR * H), static_cast<uint32_t>(oTileF));
  ub.partG = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(m), static_cast<uint32_t>(oPartG));
  ub.partU = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(m), static_cast<uint32_t>(oPartU));
  ub.dotG = ub.buf.GetWithOffset<float>(GLANES, static_cast<uint32_t>(oDotG));
  ub.dotU = ub.buf.GetWithOffset<float>(GLANES, static_cast<uint32_t>(oDotU));
  ub.dotGB = ub.buf.GetWithOffset<bfloat16_t>(GLANES, static_cast<uint32_t>(oDotGB));
  ub.dotUB = ub.buf.GetWithOffset<bfloat16_t>(GLANES, static_cast<uint32_t>(oDotUB));
  ub.gateF = ub.buf.GetWithOffset<float>(GLANES, static_cast<uint32_t>(oGateF));
  ub.upF = ub.buf.GetWithOffset<float>(GLANES, static_cast<uint32_t>(oUpF));
  ub.scal = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(SCAL_VECS * GLANES), static_cast<uint32_t>(oScal));
  ub.ones = ub.buf.GetWithOffset<float>(GLANES, static_cast<uint32_t>(oOnes));
  ub.outB = ub.buf.GetWithOffset<bfloat16_t>(GLANES, static_cast<uint32_t>(oOutB));
  ub.outSpan = ub.buf.GetWithOffset<float>(static_cast<uint32_t>(maxTasks), static_cast<uint32_t>(oOutSpan));
}

// GM -> UB of one task's gate row (first H) and up row (next H).
__aicore__ inline void LoadRows(const LocalTensor<bfloat16_t> &t, int32_t expert, int64_t j, int64_t H, int64_t I,
                                const GlobalTensor<bfloat16_t> &wGm) {
  const int64_t gate = (static_cast<int64_t>(expert) * 2 * I + j) * H;
  DataCopy(t, wGm[gate], static_cast<uint32_t>(H));
  DataCopy(t[H], wGm[gate + I * H], static_cast<uint32_t>(H));
}

/* One output element: the gate and up dots, written to lane 0 of this task's
 * 32B slot in the group vectors.  `t` holds [gate row, up row].  An
 * out-of-range id (device data cannot be checked on the host) contributes a
 * zero slot: the group prologue zeroes every slot and this returns early. */
__aicore__ inline void ComputeTask(UbScratch &ub, const LocalTensor<bfloat16_t> &t, bool ok, int64_t slot, int64_t H) {
  if (!ok) {
    return;
  }
  const int64_t m = H / RED_LANES;
  const uint32_t twoH = static_cast<uint32_t>(2 * H);
  Cast(ub.tileF, t, RoundMode::CAST_NONE, twoH);
  Mul(ub.tileF, ub.tileF, ub.xRep2, twoH);
  // gate partials then up partials; each row is H contiguous fp32 lanes.
  WholeReduceSum(ub.partG, ub.tileF, RED_LANES, static_cast<int32_t>(m), 1, 1, BLK_F32);
  WholeReduceSum(ub.partU, ub.tileF[H], RED_LANES, static_cast<int32_t>(m), 1, 1, BLK_F32);
  const int64_t d = slot * SCAL_LANES;
  WholeReduceSum(ub.dotG[d], ub.partG, static_cast<int32_t>(m), 1, 0, 1, 0);
  WholeReduceSum(ub.dotU[d], ub.partU, static_cast<int32_t>(m), 1, 0, 1, 0);
}

/* The bf16 round-trip and fp32 swiglu for a whole group of dots at once, then
 * one scalar store per task.  The epilogue is elementwise, so the 8 slots ride
 * one vector repeat: the fixed per-instruction overhead is paid 1/GROUP as
 * often as the per-task form, and the V->S->V handshakes drop from two per
 * task to two per group.  Padding lanes hold zero and their results are
 * ignored. */
__aicore__ inline void GroupEpilogue(UbScratch &ub, int64_t base, int64_t n, TPipe *pipe) {
  // bf16(matmul output) round-trip, then fp32 swiglu: up * gate * sigmoid(gate).
  Cast(ub.dotGB, ub.dotG, RoundMode::CAST_RINT, GLANES);
  Cast(ub.gateF, ub.dotGB, RoundMode::CAST_NONE, GLANES);
  Cast(ub.dotUB, ub.dotU, RoundMode::CAST_RINT, GLANES);
  Cast(ub.upF, ub.dotUB, RoundMode::CAST_NONE, GLANES);
  LocalTensor<float> neg = ub.scal[0];
  LocalTensor<float> expv = ub.scal[GLANES];
  LocalTensor<float> den = ub.scal[2 * GLANES];
  LocalTensor<float> sig = ub.scal[3 * GLANES];
  LocalTensor<float> silu = ub.scal[4 * GLANES];
  LocalTensor<float> outv = ub.scal[5 * GLANES];
  Muls(neg, ub.gateF, -1.0F, GLANES);
  Exp(expv, neg, GLANES);
  Adds(den, expv, 1.0F, GLANES);
  Div(sig, ub.ones, den, GLANES);
  Mul(silu, ub.gateF, sig, GLANES);  // gate * sigmoid(gate)
  Mul(outv, silu, ub.upF, GLANES);   // * up
  // bf16 rounding, then upcast back so the exact bf16 value is what this
  // core's output span holds; the vector unit writes GM from that span once.
  Cast(ub.outB, outv, RoundMode::CAST_RINT, GLANES);
  Cast(outv, ub.outB, RoundMode::CAST_NONE, GLANES);
  // The scalar stores must see the vector results and finish before the next
  // group's vector writes reuse these buffers (and before the closing Cast).
  SyncVToS(pipe);
  for (int64_t i = 0; i < n; ++i) {
    ub.outSpan.SetValue(static_cast<uint32_t>(base + i), outv.GetValue(static_cast<uint32_t>(i * SCAL_LANES)));
  }
  SyncSToV(pipe);
}

}  // namespace

extern "C" __global__ __aicore__ void inner_moe_decode_up(GM_ADDR x, GM_ADDR w, GM_ADDR idx, GM_ADDR out,
                                                          GM_ADDR workspaceGM, GM_ADDR tilingGM) {
  REGISTER_TILING_DEFAULT(inner_moe_decode_up_tiling_detail::InnerMoeDecodeUpTilingData);
  GET_TILING_DATA(tiling, tilingGM);
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  if ASCEND_IS_AIV {
    (void)workspaceGM;
    const int64_t H = tiling.H;
    const int64_t I = tiling.I;
    const int64_t E = tiling.E;
    const int64_t TOPK = tiling.TOPK;
    const int64_t cores = tiling.usedCoreNum;
    const int64_t bid = static_cast<int64_t>(GetBlockIdx());
    const int64_t tasks = TOPK * I;

    // Each core owns a contiguous span of output elements, so its results are
    // written to GM in one packed copy instead of one scalar store per element
    // (scalar 16-bit GM stores from different cores are not coherent here).
    const int64_t q = tasks / cores;
    const int64_t rem = tasks % cores;
    const int64_t start = bid * q + (bid < rem ? bid : rem);
    const int64_t count = q + (bid < rem ? 1 : 0);
    const int64_t maxTasks = q + (rem > 0 ? 1 : 0);

    GlobalTensor<bfloat16_t> xGm, wGm, outGm;
    GlobalTensor<int32_t> idxGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x), H);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(w), E * 2 * I * H);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out), tasks);
    idxGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(idx), TOPK);

    TPipe pipe;
    UbScratch ub;
    InitScratch(&pipe, ub, H, maxTasks);

    // x is shared by every task: cast it once and duplicate into both halves.
    DataCopy(ub.xB, xGm, static_cast<uint32_t>(H));
    SyncMte2ToV(&pipe);
    Cast(ub.xRep2, ub.xB, RoundMode::CAST_NONE, static_cast<uint32_t>(H));
    Cast(ub.xRep2[H], ub.xB, RoundMode::CAST_NONE, static_cast<uint32_t>(H));
    Duplicate(ub.ones, 1.0F, static_cast<int32_t>(GLANES));

    TQue<TPosition::VECIN, QUEUE_DEPTH> inQue;
    pipe.InitBuffer(inQue, QUEUE_DEPTH, static_cast<uint32_t>(Align32(GATE_UP_FACTOR * H * BYTES_BF16)));
    TQue<TPosition::VECOUT, QUEUE_DEPTH> outQue;
    pipe.InitBuffer(outQue, QUEUE_DEPTH, static_cast<uint32_t>(Align32(maxTasks * BYTES_BF16)));

    // Seed the pipeline with this core's first task, then keep one task in
    // flight while the current one is reduced.  The routed id is kept in a
    // scalar and only re-read from GM when the expert index changes, so
    // consecutive tasks of the same expert do not re-read the id.
    int32_t curExpert = 0;
    if (count > 0) {
      LocalTensor<bfloat16_t> first = inQue.AllocTensor<bfloat16_t>();
      curExpert = idxGm.GetValue(start / I);
      if (curExpert >= 0 && curExpert < E) {
        LoadRows(first, curExpert, start % I, H, I, wGm);
      }
      inQue.EnQue(first);
    }
    for (int64_t base = 0; base < count; base += GROUP) {
      const int64_t n = count - base < GROUP ? count - base : GROUP;
      // Every slot is zeroed first so a partial group (or an out-of-range id)
      // reduces to a zero contribution instead of stale lanes.
      Duplicate(ub.dotG, 0.0F, static_cast<int32_t>(GLANES));
      Duplicate(ub.dotU, 0.0F, static_cast<int32_t>(GLANES));
      for (int64_t i = 0; i < n; ++i) {
        const int64_t k = base + i;
        const int64_t u = start + k;
        LocalTensor<bfloat16_t> t = inQue.DeQue<bfloat16_t>();
        int32_t nextExpert = curExpert;
        if (k + 1 < count) {
          const int64_t un = u + 1;
          LocalTensor<bfloat16_t> tn = inQue.AllocTensor<bfloat16_t>();
          if (un / I != u / I) {
            nextExpert = idxGm.GetValue(un / I);
          }
          if (nextExpert >= 0 && nextExpert < E) {
            LoadRows(tn, nextExpert, un % I, H, I, wGm);
          }
          inQue.EnQue(tn);
        }
        ComputeTask(ub, t, curExpert >= 0 && curExpert < E, i, H);
        inQue.FreeTensor(t);
        curExpert = nextExpert;
      }
      GroupEpilogue(ub, base, n, &pipe);
    }
    if (count > 0) {
      LocalTensor<bfloat16_t> ob = outQue.AllocTensor<bfloat16_t>();
      Cast(ob, ub.outSpan, RoundMode::CAST_RINT, static_cast<int32_t>(count));
      outQue.EnQue(ob);
      LocalTensor<bfloat16_t> obr = outQue.DeQue<bfloat16_t>();
      DataCopyExtParams outParams(1, static_cast<uint32_t>(count * BYTES_BF16), 0, 0, 0);
      DataCopyPad(outGm[start], obr, outParams);
      outQue.FreeTensor(obr);
    }
  }
}
