/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inner_prompt_flash_attention_s1s2_bns1_x310_base.h
 * \brief
 */
#ifndef INNER_PROMPT_FLASH_ATTENTION_S1S2_BNS1_X310_BASE_H
#define INNER_PROMPT_FLASH_ATTENTION_S1S2_BNS1_X310_BASE_H

#include "kernel_tiling/kernel_tiling.h"
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_vec_intf.h"   // NOLINT(build/include_subdir)
#include "kernel_cube_intf.h"  // NOLINT(build/include_subdir)
#else
#include "kernel_operator.h"  // NOLINT(build/include_subdir)
#endif
#include "lib/matmul_intf.h"
#include "kernel_data_copy_transpose.h"          // NOLINT(build/include_subdir)
#include "kernel_operator_softmax_compute_nz.h"  // NOLINT(build/include_subdir)
#include "kernel_operator_softmax_flashv2_nz.h"  // NOLINT(build/include_subdir)

using namespace matmul;  // NOLINT(build/namespaces)

// Kernel-side constants, tags and the base class live in namespace pfa310 (not the
// global namespace) per repo convention. Only the kernel ENTRY stays global.
namespace pfa310 {

constexpr uint32_t BATCH_NUM_MAX_NZ = 300;          // 300 is batch size high limit
constexpr int32_t MAX_REPEATS_PER_BATCH = 255;      // max repeatTime in InitConstValue
constexpr int32_t REPEAT_DATASIZE_EACH_TIME = 512;  // processing a fixed amount of data per iteration
constexpr static uint32_t NEGATIVE_MIN_VAULE_FP32 = 0xFF7FFFFF;
constexpr static uint32_t NEGATIVE_MIN_VAULE_FP16 = 0xC61C4000;

enum class ModeNZ : uint32_t { HighPrecisionNZ = 0, HighPerformanceNZ };

enum class PFALayoutNZ {
  BSH = 0,
  BNSD,
};

template <PFALayoutNZ L, typename T, typename U, typename O = T, typename KV_T = T,
          ModeNZ M = ModeNZ::HighPerformanceNZ, typename... Args>
struct PFATypeNZ {
  using inputType = T;
  using maskType = U;
  using outputType = O;
  using kvInputType = KV_T;
  static constexpr PFALayoutNZ layout = L;
  static constexpr ModeNZ calcMode = M;
};

template <typename T, ModeNZ M = ModeNZ::HighPerformanceNZ>
struct InnerPromptFlashAttentionTypeTraitsNZ {
  using mmInputType = T;
  using mmBiasType = T;
  using mmOutputType = T;
  using softmaxType = typename std::conditional<M == ModeNZ::HighPrecisionNZ, float, T>::type;
  using mm1OutputType = typename std::conditional<M == ModeNZ::HighPrecisionNZ, float, T>::type;
};

constexpr uint32_t BOOLBYTENUM_NZ = 32U;
constexpr uint32_t UB_ALIGN_NZ = 32U;

template <typename PFAT>
class InnerPromptFlashAttentionS1s2Bns1X310Base {
 public:
  __aicore__ inline InnerPromptFlashAttentionS1s2Bns1X310Base() {}
  __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value,
                              __gm__ uint8_t *pseShift, __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengths,
                              __gm__ uint8_t *actualSeqLengthsKV, __gm__ uint8_t *blocktable,
                              __gm__ uint8_t *queryPaddingSize, __gm__ uint8_t *kvPaddingSize,
                              __gm__ uint8_t *keySharedPrefix, __gm__ uint8_t *valueSharedPrefix,
                              __gm__ uint8_t *actualSharedPrefixLen, __gm__ uint8_t *attentionOut,
                              __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
                              const InnerPromptFlashAttentionTilingData *__restrict tiling, __gm__ uint8_t *gmTiling,
                              TPipe *tPipe);
  __aicore__ inline void InitMsd(__gm__ uint8_t *key_antiquant_scale, __gm__ uint8_t *key_antiquant_offset,
                                 __gm__ uint8_t *value_antiquant_scale, __gm__ uint8_t *value_antiquant_offset);
  using T = typename PFAT::inputType;
  using U = typename PFAT::maskType;
  using O = typename PFAT::outputType;

  __aicore__ inline void Process();
  // define datatype
  using mmInputType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::mmInputType;
  using mmBiasType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::mmBiasType;
  using mmOutputType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::mmOutputType;
  using mm1OutputType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::mm1OutputType;
  using softmaxType = typename InnerPromptFlashAttentionTypeTraitsNZ<T, PFAT::calcMode>::softmaxType;
  // define matmul
  using a1Type = MatmulType<TPosition::A1, CubeFormat::NZ, mmInputType, false>;
  using b1Type = MatmulType<TPosition::A1, CubeFormat::NZ, mmInputType, true>;
  using bias1Type = MatmulType<TPosition::GM, CubeFormat::ND, mmBiasType>;
  using c1Type = MatmulType<TPosition::VECCALC, CubeFormat::NZ, mm1OutputType>;
  Matmul<a1Type, b1Type, c1Type, bias1Type> mm;
  // define batchmatmul
  using a2Type = MatmulType<TPosition::VECCALC, CubeFormat::NZ, mmInputType, false>;
  using b2Type = MatmulType<TPosition::A1, CubeFormat::NZ, mmInputType, false>;
  using bias2Type = MatmulType<TPosition::GM, CubeFormat::ND, mmBiasType>;
#if defined(__CCE_KT_TEST__)
  using c2Type = MatmulType<TPosition::VECCALC, CubeFormat::NZ, mmOutputType>;  // cpu
#else
  using c2Type = MatmulType<TPosition::VECCALC, CubeFormat::NZ, mmOutputType>;  // npu
#endif
  Matmul<a2Type, b2Type, c2Type, bias2Type> bmm2;

 protected:
  const InnerPromptFlashAttentionTilingData *__restrict tilingData;
  TPipe *pipe;
  // define the que
  TBuf<> attenMaskUb_;
  TQue<QuePosition::VECIN, 1> eleWiseInQueue;
  TQue<QuePosition::VECOUT, 1> tempBmm2Queue;
  TQue<QuePosition::VECOUT, 1> Bmm1Queue;
  TQue<QuePosition::VECOUT, 1> softmaxOutQueue;
  TBuf<QuePosition::A1> a1Buf_;
  TBuf<QuePosition::A1> b1Buf_;
  TBuf<QuePosition::A1> c1Buf_;
  TBuf<> selectSpaceUb;

  TBuf<> softmaxExpUb_;
  TBuf<> tempBmm2Ub;

  TBuf<> tmpSoftmaxFlashV2Ub_;
  TBuf<> tmpmm2Ub_;
  LocalTensor<mmOutputType> softmaxExpUb16_;
  LocalTensor<softmaxType> softmaxExpUb;
  LocalTensor<mmInputType> a1Local_;
  LocalTensor<mmInputType> b1Local_;
  LocalTensor<mmInputType> c1Local_;

  LocalTensor<mmOutputType> softmaxMaxUb16_;
  LocalTensor<mmOutputType> softmaxSumUb16_;
  LocalTensor<float> softmaxMaxUb32_;
  LocalTensor<float> softmaxSumUb32_;
  GlobalTensor<T> queryGm;
  GlobalTensor<T> keyGm;
  GlobalTensor<T> valueGm;
  GlobalTensor<U> attenMaskGm;
  GlobalTensor<O> attentionOutGm;
  GlobalTensor<int64_t> actualSeqLengthsGm;
  GlobalTensor<int64_t> actualSeqLengthsKVGm;
  GlobalTensor<softmaxType> workspaceGm;
  GlobalTensor<mmOutputType> workspaceGmProcessT;

  // quant: define quant variable
  uint64_t dequantScale1;
  float quantScale1;
  uint64_t dequantScale2;
  float quantScale2;
  float quantOffset2;

  bool isInnerLoopLast_ = false;
  bool isNextInnerLoopLast_ = false;  // record second last inner loop
  bool isOuterLoopLast_ = false;
  bool isOuterLoopStart_ = false;
  // [R4] cached matmul org-shape/tail of the last issued Set calls (see Bmm1/Bmm2Compute).
  int32_t bmm1OrgM_ = -1;
  int32_t bmm1OrgN_ = -1;
  int32_t bmm1OrgK_ = -1;
  int32_t bmm2OrgM_ = -1;
  int32_t bmm2OrgN_ = -1;
  int32_t bmm2OrgK_ = -1;
  bool isOuterTail_ = false;          // record outerloop tail
  bool isNextOuterLoopLast_ = false;  // record second last outer loop
  int32_t fetchOuterSize_ = -1;       // record next loop outer size

  bool useMask;
  bool needCalMask_ = false;
  // [mask-grid skip] Bit grid of "this (rowBlock, innerTile) mask tile is all
  // zero". The mask does not depend on the head, so one pass over the mask grid
  // at kernel start lets every inner tile whose mask is all zero skip its mask
  // copy, bool->half cast, -10000 scale and the score add. Skipping a +0.0 add is
  // bit-exact for every finite score (and a -0.0 -> +0.0 flip cannot reach the
  // output: exp(-0) == exp(+0) and the max only feeds a subtraction). Private per
  // core (no cross-core sharing, hence no extra synchronisation).
  bool useMaskFlagGrid_ = false;
  bool maskFlagActive_ = false;  // flags valid for the current outer block
  bool skipMaskTile_ = false;    // current inner tile needs no mask work
  uint32_t maskFlagInnerCount_ = 0;
  uint32_t maskFlagRowBlocks_ = 0;
  uint64_t maskFlagWordsPerCore_ = 0;
  uint64_t maskFlagCoreBase_ = 0;
  uint64_t maskFlagTileBase_ = 0;
  // [row-split mask probe] Production large-S shape: split outer row blocks
  // across cores (all heads per core) so each core probes only its own mask
  // rows instead of the full 4096x4128 bool mask. Flags stay private per core.
  bool rowSplitMode_ = false;
  uint32_t rowSplitRbStart_ = 0;
  uint32_t rowSplitRbEnd_ = 0;
  GlobalTensor<uint64_t> maskFlagGm_;
  bool isHighPrecision_ = true;
  uint32_t tmp_block_idx;
  uint32_t loopSNum;
  int32_t sOuterOffset;
  uint32_t batchNOffset;
  uint32_t maskOffset;
  uint32_t maskCoreOffset;
  uint64_t attenMaskCoreOffset;
  uint64_t valueOffset;
  uint64_t valueCoreOffset;
  uint64_t attenMaskOffset;
  uint64_t tensorAOffset;
  uint64_t tensorBOffset;
  uint64_t tensorACoreOffset;
  uint64_t tensorBCoreOffset;
  uint64_t attentionOutOffset;
  uint64_t offsetSS;
  uint64_t offsetSH;
  uint32_t offsetSTypeNum;
  uint32_t offsetNSTypeNum;
  uint64_t offsetNSS;
  uint64_t offsetNSH;
  uint32_t maskDataType;
  uint32_t attenMaskBatch;
  uint32_t maskCopyInCol;

  // tilingdata
  uint32_t singleProcessSOuterSize;
  uint32_t singleProcessSOuterSizeTail;
  uint32_t singleProcessSOuterSizeTailAlign;

  uint32_t singleProcessSInnerSize;
  uint32_t singleProcessSInnerSizeTail;
  uint32_t singleProcessSInnerSizeTailAlign;

  uint32_t mmResUbSize;
  uint32_t attenMaskUbSize;
  uint32_t maskSize;
  uint32_t softmaxMaxSize;
  uint32_t softmaxSumSize;
  uint32_t softmaxExpSize;
  uint32_t spmTmpSize;
  uint32_t scmTmpSize;
  uint32_t bmm2ResUbSize;
  uint32_t tmpMMResBmm2PreUbSize;
  uint32_t tmpSoftmaxBmm2UbSize;
  uint32_t padSize;
  uint32_t typeByteNum;
  uint32_t outputTypeByteNum;
  uint32_t softmaxTypeByteNum;
  uint32_t headNumRatio;
  uint32_t maskTypeByteNum;
  uint32_t selectSpaceUbSize;
  uint32_t softMaxV2Size_;
  uint32_t mm2TmpUbSize_;
  uint32_t splitS2;
  uint32_t layoutType;
  uint32_t maskInnerTailAlign;
  uint32_t negativeScalar = NEGATIVE_MIN_VAULE_FP32;
  bool isSoftmaxResNeedUpdate;

  SoftMaxTiling softmaxTilingData;
  SoftMaxTiling softmaxFlashTilingData;
  CopyTransposeTiling transposeTilingData;
  uint32_t MultiHeadQ;
  uint32_t MultiHeadKV;
  uint32_t startInBlock;
  uint32_t maxInnerLoopTimes;
  uint32_t seqListOffset;
  int64_t multiSeqOffset;

  uint32_t attentionMaskStride;
  int32_t attentionMaskType;
  uint32_t attentionMaskMaxSize;

  bool isActualLenDimsNull;
  bool isActualLenDimsKVNull;
  int32_t actualSeqLengthPerBatch;
  int32_t actualSeqLengthKVPerBatch;
  uint32_t accumSOuterTilingNums[BATCH_NUM_MAX_NZ];
  uint32_t actualSeqOffsets[BATCH_NUM_MAX_NZ];

  uint32_t queryStride;
  uint32_t keyValueStride;

  __aicore__ inline void ElewiseCompute310P(LocalTensor<mm1OutputType> &mmResUb, uint32_t SInnerSize,
                                            uint32_t SOuterSize);

  __aicore__ inline void AttenMaskCopyIn(uint64_t offset, uint32_t sinnerSize, uint32_t sInnerIdx);

  __aicore__ inline void AttenMaskTransND2NZ(uint32_t SInnerSize, uint32_t SOuterSize);

  __aicore__ inline void SoftmaxBasicComputeFirstTail(LocalTensor<mm1OutputType> &mmResUb,
                                                      LocalTensor<float> &softmaxMaxUb,
                                                      LocalTensor<float> &softmaxSumUb,
                                                      LocalTensor<softmaxType> &softmaxExpUb,
                                                      LocalTensor<uint8_t> &sharedTmpUb,
                                                      const SoftMaxShapeInfo &softmaxShapeInfo);
  __aicore__ inline void SoftmaxBasicComputeTail(LocalTensor<mm1OutputType> &mmResUb, LocalTensor<float> &softmaxMaxUb,
                                                 LocalTensor<float> &softmaxSumUb,
                                                 LocalTensor<softmaxType> &softmaxExpUb,
                                                 LocalTensor<uint8_t> &sharedTmpUb,
                                                 const SoftMaxShapeInfo &softmaxShapeInfo);
  __aicore__ inline void SoftmaxBasicComputeFirstTailTmp(LocalTensor<mmOutputType> &mmResUb,
                                                         LocalTensor<mmOutputType> &softmaxMaxUb,
                                                         LocalTensor<mmOutputType> &softmaxSumUb,
                                                         LocalTensor<mmOutputType> &softmaxExpUb,
                                                         LocalTensor<uint8_t> &sharedTmpUb,
                                                         const SoftMaxShapeInfo &softmaxShapeInfo);
  __aicore__ inline void SoftmaxBasicComputeTailTmp(LocalTensor<mmOutputType> &mmResUb,
                                                    LocalTensor<mmOutputType> &softmaxMaxUb,
                                                    LocalTensor<mmOutputType> &softmaxSumUb,
                                                    LocalTensor<mmOutputType> &softmaxExpUb,
                                                    LocalTensor<uint8_t> &sharedTmpUb,
                                                    const SoftMaxShapeInfo &softmaxShapeInfo);
  __aicore__ inline void QuantCompute(LocalTensor<int8_t> quantResUb, LocalTensor<mmOutputType> mmResUb, float scale,
                                      float offset, uint32_t computeSize);

  __aicore__ inline void CopyND2NZOnTheFly(const LocalTensor<mmOutputType> &dst, const GlobalTensor<mmOutputType> &src,
                                           const int height, const int width, const int gCol, const bool isA1);

  __aicore__ inline void Bmm2UpdateDivNoTail310P(LocalTensor<mmOutputType> &bmm2ResPreUb,
                                                 LocalTensor<float> &softmaxSumUb,
                                                 LocalTensor<softmaxType> &softmaxExpUb);

  __aicore__ inline void Bmm2UpdateDivNoTail310PTmp(LocalTensor<mmOutputType> &bmm2ResPreUb,
                                                    LocalTensor<mmOutputType> &softmaxSumUb,
                                                    LocalTensor<softmaxType> &softmaxExpUb);

  __aicore__ inline void Bmm2Compute(LocalTensor<mmOutputType> &bmm2ResL1);

  __aicore__ inline void UpdateVmul(LocalTensor<softmaxType> &softmaxExpUb);

  __aicore__ inline void Bmm2UpdateAdd(LocalTensor<mmOutputType> &bmm2ResUb);

  __aicore__ inline void DataCopyTransposeOut(LocalTensor<mmOutputType> &bmm2ResUb);

  __aicore__ inline void ComputeAttenMaskOffset(uint32_t sInnerLoopIdx, bool isLast);

  __aicore__ inline void ComputeOffset(uint32_t sInnerLoopIdx, bool isLast);

  __aicore__ inline void LoopSOuterOffsetInitWithBSH(uint64_t seqListOffsetSize, int sIdx);

  __aicore__ inline void LoopSOuterOffsetInitWithBNSD(uint64_t seqListOffsetSize, int sIdx);

  __aicore__ inline void LoopSOuterOffsetInit(uint64_t seqListOffsetSize, int sIdx);

  __aicore__ inline void initOffset();

  __aicore__ inline void InitTensorSize(const PromptAttentionSingleCoreTensorSize *tensorSizeTiling);

  __aicore__ inline void GetSingleCoreParam(int sIdx);

  __aicore__ inline void InitOutputSingleCore();

  __aicore__ inline void Bmm1Compute(LocalTensor<mmInputType> &a1Local, LocalTensor<mmInputType> &b1Local,
                                     int32_t singleM, int32_t singleN, int32_t singleK);

  // [mask-grid skip] mask-tile all-zero probe + per-tile lookup
  __aicore__ inline void BuildMaskFlagGrid();
  __aicore__ inline bool MaskTileIsZeroAt(uint64_t bitIndex) const {
    return ((maskFlagGm_.GetValue(maskFlagCoreBase_ + (bitIndex >> 6U)) >> (bitIndex & 63U)) & 1ULL) == 0ULL;
  }
};

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::Init(
  __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *value, __gm__ uint8_t *pseShift,
  __gm__ uint8_t *attenMask, __gm__ uint8_t *actualSeqLengths, __gm__ uint8_t *actualSeqLengthsKV,
  __gm__ uint8_t *blocktable, __gm__ uint8_t *queryPaddingSize, __gm__ uint8_t *kvPaddingSize,
  __gm__ uint8_t *keySharedPrefix, __gm__ uint8_t *valueSharedPrefix, __gm__ uint8_t *actualSharedPrefixLen,
  __gm__ uint8_t *attentionOut, __gm__ uint8_t *softmaxLse, __gm__ uint8_t *workspace,
  const InnerPromptFlashAttentionTilingData *__restrict tiling, __gm__ uint8_t *gmTiling, TPipe *tPipe) {
  tmp_block_idx = GetBlockIdx();
  // init global buffer
  tilingData = tiling;
  queryGm.SetGlobalBuffer((__gm__ T *)query);
  keyGm.SetGlobalBuffer((__gm__ T *)key);
  valueGm.SetGlobalBuffer((__gm__ T *)value);
  attentionOutGm.SetGlobalBuffer((__gm__ O *)attentionOut);
  workspaceGm.SetGlobalBuffer((__gm__ softmaxType *)workspace);

  pipe = tPipe;
  typeByteNum = tilingData->promptAttentionBaseParams.typeByteNum;
  outputTypeByteNum = tilingData->promptAttentionBaseParams.outputTypeByteNum;
  softmaxTypeByteNum = tilingData->promptAttentionBaseParams.softmaxTypeByteNum;
  headNumRatio = tilingData->promptAttentionBaseParams.headNumRatio;
  maskDataType = tilingData->promptAttentionBaseParams.attenMaskElemType;
  maskTypeByteNum = tilingData->promptAttentionBaseParams.maskTypeByteNum;
  attenMaskBatch = tilingData->promptAttentionSingleCoreParams.attenMaskBatch;
  layoutType = tilingData->promptAttentionBaseParams.layoutType;
  initOffset();

  isActualLenDimsNull = true;
  isActualLenDimsKVNull = true;
  if (!tilingData->promptAttentionBaseParams.isActualSeqLengthsNull) {  // actual seq length is null
    actualSeqLengthsGm.SetGlobalBuffer((__gm__ int64_t *)actualSeqLengths,
                                       tilingData->promptAttentionBaseParams.batchSize);
    isActualLenDimsNull = false;
  }
  if (!tilingData->promptAttentionBaseParams.isActualSeqLengthsKVNull) {
    actualSeqLengthsKVGm.SetGlobalBuffer((__gm__ int64_t *)actualSeqLengthsKV,
                                         tilingData->promptAttentionBaseParams.batchSize);
    isActualLenDimsKVNull = false;
  }

  uint32_t preAccumSOuter = 0;
  uint64_t h = static_cast<uint64_t>(tilingData->promptAttentionBaseParams.headNumSize) *
               tilingData->promptAttentionBaseParams.headSize;
  uint64_t s = tilingData->promptAttentionBaseParams.seqSize;
  uint64_t middle_actualSeqLengths = 0;
  uint32_t actualSeqLengthsIdx = 0;

  if constexpr (IsSameType<T, half>::value) {
    this->negativeScalar = NEGATIVE_MIN_VAULE_FP16;
  }

  for (int i = 0; i < tilingData->promptAttentionBaseParams.batchSize; i++) {
    actualSeqLengthsIdx =
      isActualLenDimsNull ? tilingData->promptAttentionBaseParams.seqSize : actualSeqLengthsGm.GetValue(i);
    if (tilingData->promptAttentionBaseParams.isActualSeqLengthsNull) {
      actualSeqOffsets[i] = static_cast<uint64_t>(i) * s * h;
    } else {
      if (tilingData->promptAttentionBaseParams.isLayoutSH) {
        actualSeqOffsets[i] = middle_actualSeqLengths * h;
        middle_actualSeqLengths += actualSeqLengthsIdx;
      } else {
        actualSeqOffsets[i] = static_cast<uint64_t>(i) * s * h;
      }
    }

    actualSeqLengthsIdx =
      ((int64_t)actualSeqLengthsIdx > (int64_t)tilingData->promptAttentionBaseParams.seqInnerSize +
                                        (int64_t)tilingData->promptAttentionBaseParams.preTokens)
        ? tilingData->promptAttentionBaseParams.seqInnerSize + tilingData->promptAttentionBaseParams.preTokens
        : actualSeqLengthsIdx;
    accumSOuterTilingNums[i] =
      (((actualSeqLengthsIdx + tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize - 1) /
        tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize) *
       tilingData->promptAttentionBaseParams.headNumSize) +
      preAccumSOuter;
    preAccumSOuter = accumSOuterTilingNums[i];
  }
  accumSOuterTilingNums[0] = (headNumRatio != 1 || tilingData->promptAttentionInitOutputParams.needInit ||
                              tilingData->promptAttentionBaseParams.batchSize != 1)
                               ? 0
                               : accumSOuterTilingNums[0];

  if ((tilingData->promptAttentionBaseParams.sparseMode == 99 ||
       tilingData->promptAttentionBaseParams.sparseMode == 98) &&
      PFAT::calcMode == ModeNZ::HighPerformanceNZ) {
    // 99 = approximate calculation (ExpFast); 98 = fast reduction with an accurate
    // exp (inner_precise=5). Both use the fp16 NZ softmax buffers.
    isHighPrecision_ = false;
  }
  pipe->InitBuffer(a1Buf_, tilingData->promptAttentionTensorSizeRect.scmTmpSize * sizeof(mmInputType));
  pipe->InitBuffer(b1Buf_, tilingData->promptAttentionTensorSizeRect.scmTmpSize * sizeof(mmInputType));
  pipe->InitBuffer(c1Buf_, tilingData->promptAttentionTensorSizeRect.scmTmpSize * sizeof(mmInputType));
  pipe->InitBuffer(attenMaskUb_, 2 * (tilingData->promptAttentionTensorSizeRect.attenMaskUbSize) * sizeof(U));
  if (!isHighPrecision_) {
    pipe->InitBuffer(softmaxOutQueue, 1,
                     2 * tilingData->promptAttentionTensorSizeRect.softmaxMaxSize * sizeof(mmOutputType));
  } else {
    pipe->InitBuffer(softmaxOutQueue, 1, 2 * tilingData->promptAttentionTensorSizeRect.softmaxMaxSize * sizeof(float));
  }
  pipe->InitBuffer(softmaxExpUb_, tilingData->promptAttentionTensorSizeRect.softmaxExpSize * sizeof(softmaxType));
  softmaxExpUb = softmaxExpUb_.Get<softmaxType>(tilingData->promptAttentionTensorSizeRect.softmaxExpSize);

  pipe->InitBuffer(tempBmm2Ub, tilingData->promptAttentionTensorSizeRect.bmm2ResUbSize * sizeof(mmOutputType));
  pipe->InitBuffer(tempBmm2Queue, 1, tilingData->promptAttentionTensorSizeRect.bmm2ResUbSize * sizeof(mmOutputType));

  pipe->InitBuffer(Bmm1Queue, 1, tilingData->promptAttentionTensorSizeRect.mmResUbSize * sizeof(mm1OutputType));
  if ((tilingData->promptAttentionTensorSizeRect.tmpSoftMaxV2Size) != 0 &&
      (tilingData->promptAttentionTensorSizeRect.mm2TmpUbSize != 0)) {
    pipe->InitBuffer(tmpSoftmaxFlashV2Ub_, tilingData->promptAttentionTensorSizeRect.tmpSoftMaxV2Size / UB_ALIGN_NZ *
                                             UB_ALIGN_NZ * sizeof(uint8_t));
    pipe->InitBuffer(tmpmm2Ub_, tilingData->promptAttentionTensorSizeRect.softmaxExpSize * sizeof(mmOutputType) * 2);
  }

  attentionMaskType = tilingData->promptAttentionBaseParams.sparseMode;
  if ((attenMask != NULL) && (tilingData->promptAttentionBaseParams.useMask == 1)) {
    needCalMask_ = true;
    attenMaskGm.SetGlobalBuffer((__gm__ U *)attenMask);
    attentionMaskStride = tilingData->promptAttentionBaseParams.maskKVsSize;
  }

  // [mask-grid skip] Bind this core's private flag grid in the user workspace.
  // The layout must match GetPFAWorkSpaceSize() on the host: wordsPerCore =
  // ceil(seqCount * rowBlocks * innerCount / 64) uint64 words per core.
  if (needCalMask_ && (workspace != nullptr) && (maskTypeByteNum == BOOLBYTENUM_NZ)) {
    InitTensorSize(&tilingData->promptAttentionTensorSizeRect);  // make the UB sizes below valid
    const uint32_t gridSOuter = tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize;
    const uint32_t gridSInner = tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize;
    const uint64_t gridSeqSize = tilingData->promptAttentionBaseParams.seqSize;
    const uint64_t gridSeqInner = tilingData->promptAttentionBaseParams.seqInnerSize;
    const uint32_t gridSeqCount = tilingData->promptAttentionBaseParams.dimNumOfseq;
    if ((gridSOuter != 0U) && (gridSInner != 0U) && (gridSeqCount == 1U) && (attenMaskBatch == 1U)) {
      maskFlagRowBlocks_ = static_cast<uint32_t>((gridSeqSize + gridSOuter - 1U) / gridSOuter);
      maskFlagInnerCount_ = static_cast<uint32_t>((gridSeqInner + gridSInner - 1U) / gridSInner);
      const uint64_t gridBits = static_cast<uint64_t>(gridSeqCount) * maskFlagRowBlocks_ * maskFlagInnerCount_;
      maskFlagWordsPerCore_ = (gridBits + 63U) / 64U;
      maskFlagGm_.SetGlobalBuffer((__gm__ uint64_t *)workspace);
      maskFlagCoreBase_ = static_cast<uint64_t>(tmp_block_idx) * maskFlagWordsPerCore_;
      // The all-zero probe casts the mask tile to half and reduces it: the cast
      // destination needs attenMaskUbSize half elements and the reduction scratch
      // 2 elements per 128-element repeat, both taken from the softmax tmp buffer.
      const uint32_t redTmpHalfs = 4U * ((attenMaskUbSize + 127U) / 128U) + 256U;
      // A full-mask scan is pure overhead on tiny grids: only build one when the
      // skippable tiles clearly outweigh it. The probe is paid once per core while
      // the skip is replayed per (head, row block), so even a 16-tile grid (S=512)
      // with 16 heads is worth it; measured on the 1280-token reranker shape the
      // mask add costs ~275us of vec in the full window, far above the 100-tile
      // (1.6MB) probe.
      const uint64_t minGridBits = 1024U;
      // redDst sits right after the reduction scratch, so leave at least one
      // element for it: requiring only ">=" would start the ReduceMax
      // destination exactly at the end of the tmp buffer.
      useMaskFlagGrid_ = (maskFlagInnerCount_ != 0U) && (maskFlagRowBlocks_ != 0U) && (maskFlagWordsPerCore_ != 0U) &&
                         (gridBits >= minGridBits) &&
                         (static_cast<uint64_t>(softMaxV2Size_) / sizeof(mmOutputType) >
                          static_cast<uint64_t>(attenMaskUbSize) + redTmpHalfs);
    }
  }

  if (tilingData->promptAttentionInitOutputParams.needInit == 1) {
    InitOutputSingleCore();
  }

  if constexpr (PFAT::layout == PFALayoutNZ::BSH) {
    // MultiHeadQ
    queryStride = tilingData->promptAttentionBaseParams.headSize * tilingData->promptAttentionBaseParams.headNumSize;
    // MultiHeadKV
    keyValueStride = queryStride / headNumRatio;
  } else {  // BNSD
    queryStride = tilingData->promptAttentionBaseParams.headSize;
    keyValueStride = tilingData->promptAttentionBaseParams.headSize;
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::InitMsd(
  __gm__ uint8_t *key_antiquant_scale, __gm__ uint8_t *key_antiquant_offset, __gm__ uint8_t *value_antiquant_scale,
  __gm__ uint8_t *value_antiquant_offset) {
  return;
}

template <typename PFAT>
// #lizard forgives
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::BuildMaskFlagGrid() {
  // [mask-grid skip] One pass over this core's mask grid. Every tile is copied
  // with exactly the parameters AttenMaskCopyIn() uses (same rows / blockLen /
  // srcStride / offset), so the flag describes the bytes the kernel would add.
  // A tile is flagged "mask in use" (bit 1) unless its whole copied region is
  // zero, and rows outside the sequence are flagged "in use" as well, so a wrong
  // flag can only cost the skip, never accuracy.
  if (!useMaskFlagGrid_) {
    return;
  }
  const uint32_t sOuter = tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize;
  const uint32_t sInner = tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize;
  const uint32_t kvSize = tilingData->promptAttentionBaseParams.maskKVsSize;
  const uint32_t maskQs = tilingData->promptAttentionBaseParams.maskQsSize;
  const uint32_t seqCount = tilingData->promptAttentionBaseParams.dimNumOfseq;
  const int64_t capLen = static_cast<int64_t>(tilingData->promptAttentionBaseParams.seqInnerSize) +
                         static_cast<int64_t>(static_cast<int32_t>(tilingData->promptAttentionBaseParams.preTokens));
  LocalTensor<U> srcUb = attenMaskUb_.template Get<U>(attenMaskUbSize);
  LocalTensor<mmOutputType> tmpUb =
    tmpSoftmaxFlashV2Ub_.template Get<mmOutputType>(softMaxV2Size_ / sizeof(mmOutputType));
  LocalTensor<mmOutputType> cvtUb = tmpUb;
  const uint32_t redTmpHalfs = 4U * ((attenMaskUbSize + 127U) / 128U) + 256U;
  LocalTensor<mmOutputType> redTmp = tmpUb[attenMaskUbSize];
  LocalTensor<mmOutputType> redDst = tmpUb[attenMaskUbSize + redTmpHalfs];

  DataCopyParams intriParams;
  intriParams.blockLen = static_cast<uint16_t>(sInner / maskTypeByteNum);
  intriParams.srcStride = static_cast<uint16_t>((kvSize - sInner) / maskTypeByteNum);
  intriParams.dstStride = 0;

  uint64_t bitPos = 0;
  uint64_t acc = 0;

  // Fast path (dav_m200, half): two-stage vcmax scan with double-buffered
  // tile copies and batched scalar readback.  Only used when every active
  // row block is full (rows == sOuter) and the byte tile is a multiple of
  // 256 B so the reduction tuple is constant for every tile.
  if constexpr (IsSameType<mmOutputType, half>::value) {
    bool fastOk = (seqCount == 1U) && (attenMaskBatch == 1U) && (maskFlagInnerCount_ > 0U) &&
                  (maskFlagRowBlocks_ > 0U) && (sOuter > 0U) && (sInner > 0U);
    int64_t actualLen = 0;
    uint32_t activeRb = 0;
    if (fastOk) {
      actualLen = isActualLenDimsNull ? static_cast<int64_t>(tilingData->promptAttentionBaseParams.seqSize)
                                      : actualSeqLengthsGm.GetValue(0);
      if ((attentionMaskType == 0) && (actualLen > capLen)) {
        actualLen = capLen;
      }
      const uint64_t tileBytes = static_cast<uint64_t>(sOuter) * static_cast<uint64_t>(sInner);
      if ((actualLen < 0) || ((actualLen % static_cast<int64_t>(sOuter)) != 0) || (tileBytes == 0ULL) ||
          ((tileBytes % 256ULL) != 0ULL) || (tileBytes > static_cast<uint64_t>(attenMaskUbSize))) {
        fastOk = false;
      } else {
        const uint64_t activeRb64 = static_cast<uint64_t>(actualLen / static_cast<int64_t>(sOuter));
        if (activeRb64 > static_cast<uint64_t>(maskFlagRowBlocks_)) {
          fastOk = false;
        } else {
          activeRb = static_cast<uint32_t>(activeRb64);
        }
      }
    }
    if (fastOk) {
      const uint32_t innerCount = maskFlagInnerCount_;
      const uint32_t totalTiles = activeRb * innerCount;
      const uint64_t totalBits = static_cast<uint64_t>(maskFlagRowBlocks_) * static_cast<uint64_t>(innerCount);

      // Pair-tile scan: copy two adjacent 128-column mask tiles per 2-D
      // DataCopy (row burst 2*sInner instead of sInner, halving the number
      // of tiny row requests), fold the sOuter rows with in-place elementwise
      // Max, then one vcmax picks both tile maxima.  A lone trailing tile is
      // copied with the original sInner burst and folded the same way.
      const uint32_t fullPairs = innerCount / 2U;
      const uint32_t soloCount = innerCount & 1U;
      const uint32_t jobsPerRb = fullPairs + soloCount;
      const uint64_t pairCopyBytes = static_cast<uint64_t>(sOuter) * 2ULL * static_cast<uint64_t>(sInner);
      const uint64_t pairBufBytes = 2ULL * (static_cast<uint64_t>(sOuter) * static_cast<uint64_t>(sInner));
      const uint32_t vcmaxSlot = 16U;
      const uint32_t tileHalfs = sInner / static_cast<uint32_t>(sizeof(mmOutputType));
      bool pairOk = (jobsPerRb > 0U) && ((sOuter & (sOuter - 1U)) == 0U) && (sOuter >= 2U) && ((sInner % 32U) == 0U) &&
                    (tileHalfs > 0U) && (tileHalfs <= 128U) &&
                    (pairBufBytes <= static_cast<uint64_t>(2U * attenMaskUbSize) * sizeof(U)) &&
                    (pairBufBytes + static_cast<uint64_t>(jobsPerRb) * vcmaxSlot * sizeof(mmOutputType) <=
                     static_cast<uint64_t>(softMaxV2Size_));
      if (pairOk && (fullPairs > 0U)) {
        const uint64_t usedCols = static_cast<uint64_t>(2U * fullPairs) * static_cast<uint64_t>(sInner);
        const uint64_t kv64 = static_cast<uint64_t>(kvSize);
        if ((usedCols > kv64) || (((kv64 - 2ULL * static_cast<uint64_t>(sInner)) % maskTypeByteNum) != 0ULL)) {
          pairOk = false;
        }
      }
      if (pairOk && (soloCount != 0U)) {
        const uint64_t kv64 = static_cast<uint64_t>(kvSize);
        if ((kv64 < static_cast<uint64_t>(sInner)) ||
            (((kv64 - static_cast<uint64_t>(sInner)) % maskTypeByteNum) != 0ULL)) {
          pairOk = false;
        }
      }
      if (pairOk && (attenMaskUbSize == 0U)) {
        pairOk = false;
      }
      if (pairOk) {
        LocalTensor<U> fullMaskUb = attenMaskUb_.template Get<U>(2U * attenMaskUbSize);
        LocalTensor<U> tileBuf0 = fullMaskUb;
        LocalTensor<U> tmpUbU = tmpUb.template ReinterpretCast<U>();
        LocalTensor<U> tileBuf1 = tmpUbU;
        LocalTensor<mmOutputType> pairBuf0 = tileBuf0.template ReinterpretCast<mmOutputType>();
        LocalTensor<mmOutputType> pairBuf1 = tmpUb;
        LocalTensor<mmOutputType> resBuf = tmpUb[pairBufBytes / sizeof(mmOutputType)];
        const uint64_t rowsOffsetStep = static_cast<uint64_t>(sOuter) * static_cast<uint64_t>(kvSize);
        const uint32_t pairBytes = static_cast<uint32_t>(2U * sInner);
        const uint64_t soloColOff = static_cast<uint64_t>(innerCount - 1U) * static_cast<uint64_t>(sInner);
        DataCopyParams pairParams;
        pairParams.blockCount = static_cast<uint16_t>(sOuter);
        pairParams.dstStride = 0;
        pairParams.blockLen = static_cast<uint16_t>(pairBytes / maskTypeByteNum);
        pairParams.srcStride = static_cast<uint16_t>((kvSize - pairBytes) / maskTypeByteNum);
        DataCopyParams soloParams = pairParams;
        soloParams.blockLen = static_cast<uint16_t>(sInner / maskTypeByteNum);
        soloParams.srcStride = static_cast<uint16_t>((kvSize - sInner) / maskTypeByteNum);
        (void)soloCount;

        const uint32_t rbLoopBegin = rowSplitMode_ ? rowSplitRbStart_ : 0U;
        const uint32_t rbLoopEnd = rowSplitMode_ ? rowSplitRbEnd_ : activeRb;
        const uint64_t gridFillBits =
          rowSplitMode_ ? static_cast<uint64_t>((rbLoopEnd > rbLoopBegin) ? (rbLoopEnd - rbLoopBegin) : 0U) * innerCount
                        : totalBits;
        for (uint32_t rb = rbLoopBegin; rb < rbLoopEnd; ++rb) {
          const uint64_t rbBase = static_cast<uint64_t>(rb) * rowsOffsetStep;
          for (uint32_t j = 0U; (j < 2U) && (j < jobsPerRb); ++j) {
            const bool isSolo0 = (j >= fullPairs);
            LocalTensor<U> dst0 = ((j & 1U) == 0U) ? tileBuf0 : tileBuf1;
            const uint64_t colOff0 =
              isSolo0 ? soloColOff : static_cast<uint64_t>(j) * 2ULL * static_cast<uint64_t>(sInner);
            DataCopy(dst0, attenMaskGm[rbBase + colOff0], isSolo0 ? soloParams : pairParams);
            if ((j & 1U) == 0U) {
              SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
            } else {
              SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
          }
          for (uint32_t job = 0U; job < jobsPerRb; ++job) {
            const uint32_t slot = job & 1U;
            const bool isSolo = (job >= fullPairs);
            LocalTensor<mmOutputType> buf = (slot == 0U) ? pairBuf0 : pairBuf1;
            if (slot == 0U) {
              WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
            } else {
              WaitFlag<HardEvent::MTE2_V>(EVENT_ID3);
            }
            const uint32_t rowHalfs = static_cast<uint32_t>((isSolo ? sInner : 2U * sInner) / sizeof(mmOutputType));
            for (uint32_t span = sOuter >> 1U; span > 0U; span >>= 1U) {
              const uint32_t foldLen = span * rowHalfs;
              const uint32_t foldDstOff = span * rowHalfs;
              for (uint32_t off = 0U; off < foldLen; off += 4096U) {
                const uint32_t chunk = ((foldLen - off) > 4096U) ? 4096U : (foldLen - off);
                Max(buf[off], buf[off], buf[foldDstOff + off], static_cast<int32_t>(chunk));
              }
            }
            PipeBarrier<PIPE_V>();
            SetMaskNorm();
            WholeReduceMax<half>(resBuf[job * vcmaxSlot], buf, static_cast<int32_t>(tileHalfs), isSolo ? 1 : 2, 1, 1,
                                 static_cast<int32_t>(tileHalfs / 16U), ReduceOrder::ORDER_VALUE_INDEX);
            PipeBarrier<PIPE_V>();
            SetMaskCount();
            const uint32_t nextJob = job + 2U;
            if (nextJob < jobsPerRb) {
              if (slot == 0U) {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
              } else {
                SetFlag<HardEvent::V_MTE2>(EVENT_ID3);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID3);
              }
              LocalTensor<U> dst = (slot == 0U) ? tileBuf0 : tileBuf1;
              const bool nextSolo = (nextJob >= fullPairs);
              const uint64_t colOff =
                nextSolo ? soloColOff : static_cast<uint64_t>(nextJob) * 2ULL * static_cast<uint64_t>(sInner);
              DataCopy(dst, attenMaskGm[rbBase + colOff], nextSolo ? soloParams : pairParams);
              if (slot == 0U) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
              } else {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID3);
              }
            }
          }
          {
            event_t evVs = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(evVs);
            WaitFlag<HardEvent::V_S>(evVs);
          }
          LocalTensor<uint16_t> resU16 = resBuf.template ReinterpretCast<uint16_t>();
          for (uint32_t job = 0U; job < jobsPerRb; ++job) {
            const bool isSolo = (job >= fullPairs);
            const uint16_t raw0 = resU16.GetValue(job * vcmaxSlot);
            uint64_t inUse0 = ((raw0 & 0x7FFFU) != 0U) ? 1ULL : 0ULL;
            acc |= (inUse0 << (bitPos & 63U));
            bitPos += 1U;
            if ((bitPos & 63U) == 0U) {
              maskFlagGm_.SetValue(maskFlagCoreBase_ + (bitPos >> 6U) - 1U, acc);
              acc = 0ULL;
            }
            if (!isSolo) {
              const uint16_t raw1 = resU16.GetValue(job * vcmaxSlot + 2U);
              uint64_t inUse1 = ((raw1 & 0x7FFFU) != 0U) ? 1ULL : 0ULL;
              acc |= (inUse1 << (bitPos & 63U));
              bitPos += 1U;
              if ((bitPos & 63U) == 0U) {
                maskFlagGm_.SetValue(maskFlagCoreBase_ + (bitPos >> 6U) - 1U, acc);
                acc = 0ULL;
              }
            }
          }
          {
            event_t evSv = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(evSv);
            WaitFlag<HardEvent::S_V>(evSv);
          }
        }
        while (bitPos < gridFillBits) {
          acc |= (1ULL << (bitPos & 63U));
          bitPos += 1U;
          if ((bitPos & 63U) == 0U) {
            maskFlagGm_.SetValue(maskFlagCoreBase_ + (bitPos >> 6U) - 1U, acc);
            acc = 0ULL;
          }
        }
        if ((bitPos & 63U) != 0U) {
          maskFlagGm_.SetValue(maskFlagCoreBase_ + (bitPos >> 6U), acc);
        }
        PipeBarrier<PIPE_V>();
        SetMaskCount();
        return;
      }
    }
  }

  for (uint32_t sIdx = 0; sIdx < seqCount; ++sIdx) {
    int64_t actualLen = isActualLenDimsNull ? static_cast<int64_t>(tilingData->promptAttentionBaseParams.seqSize)
                                            : actualSeqLengthsGm.GetValue(sIdx);
    if ((attentionMaskType == 0) && (actualLen > capLen)) {
      actualLen = capLen;
    }
    const uint64_t batchOff = (attenMaskBatch != 1U) ? static_cast<uint64_t>(sIdx) * kvSize * maskQs : 0ULL;
    for (uint32_t rb = 0; rb < maskFlagRowBlocks_; ++rb) {
      const int64_t rowStart = static_cast<int64_t>(rb) * static_cast<int64_t>(sOuter);
      uint32_t rows = 0U;
      if (rowStart < actualLen) {
        const int64_t left = actualLen - rowStart;
        rows = (left > static_cast<int64_t>(sOuter)) ? sOuter : static_cast<uint32_t>(left);
      }
      for (uint32_t t = 0; t < maskFlagInnerCount_; ++t) {
        uint64_t inUse = 1ULL;
        if (rows != 0U) {
          intriParams.blockCount = static_cast<uint16_t>(rows);
          DataCopy(srcUb,
                   attenMaskGm[batchOff + static_cast<uint64_t>(rowStart) * kvSize + static_cast<uint64_t>(t) * sInner],
                   intriParams);
          SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
          WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
          const int32_t count = static_cast<int32_t>(rows * sInner) / static_cast<int32_t>(sizeof(mmOutputType));
          LocalTensor<mmOutputType> srcAsOut = srcUb.template ReinterpretCast<mmOutputType>();
          ReduceMax(redDst, srcAsOut, redTmp, count);
          event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
          SetFlag<HardEvent::V_S>(eventIdVToS);
          WaitFlag<HardEvent::V_S>(eventIdVToS);
          event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
          // scalar compare of half values is rejected by the toolchain: test the bits
          inUse = ((redDst.template ReinterpretCast<uint16_t>().GetValue(0) & 0x7FFFU) != 0U) ? 1ULL : 0ULL;
          SetFlag<HardEvent::S_V>(eventIdSToV);
          WaitFlag<HardEvent::S_V>(eventIdSToV);
          event_t eventIdVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
          SetFlag<HardEvent::V_MTE2>(eventIdVToMTE2);
          WaitFlag<HardEvent::V_MTE2>(eventIdVToMTE2);
        }
        acc |= (inUse << (bitPos & 63U));
        bitPos += 1U;
        if ((bitPos & 63U) == 0U) {
          maskFlagGm_.SetValue(maskFlagCoreBase_ + (bitPos >> 6U) - 1U, acc);
          acc = 0ULL;
        }
      }
    }
  }
  if ((bitPos & 63U) != 0U) {
    maskFlagGm_.SetValue(maskFlagCoreBase_ + (bitPos >> 6U), acc);
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::InitOutputSingleCore() {
  auto &initParams = tilingData->promptAttentionInitOutputParams;
  uint32_t tailSize = initParams.totalOutputSize - tmp_block_idx * initParams.singleCoreSize;
  uint32_t singleInitOutputSize = tailSize < initParams.singleCoreSize ? tailSize : initParams.singleCoreSize;
  InitOutput<O>(attentionOutGm[tmp_block_idx * initParams.singleCoreSize], singleInitOutputSize, 0);
  SyncAll();
}

template <>
__aicore__ inline void
InnerPromptFlashAttentionS1s2Bns1X310Base<PFATypeNZ<PFALayoutNZ::BNSD, int8_t, bool, int8_t>>::InitOutputSingleCore() {}
template <>
__aicore__ inline void
InnerPromptFlashAttentionS1s2Bns1X310Base<PFATypeNZ<PFALayoutNZ::BSH, int8_t, bool, int8_t>>::InitOutputSingleCore() {}

template <>
__aicore__ inline void
InnerPromptFlashAttentionS1s2Bns1X310Base<PFATypeNZ<PFALayoutNZ::BNSD, int8_t, half, int8_t>>::InitOutputSingleCore() {}
template <>
__aicore__ inline void
InnerPromptFlashAttentionS1s2Bns1X310Base<PFATypeNZ<PFALayoutNZ::BSH, int8_t, half, int8_t>>::InitOutputSingleCore() {}

template <>
__aicore__ inline void
InnerPromptFlashAttentionS1s2Bns1X310Base<PFATypeNZ<PFALayoutNZ::BNSD, int8_t, float, int8_t>>::InitOutputSingleCore() {
}
template <>
__aicore__ inline void
InnerPromptFlashAttentionS1s2Bns1X310Base<PFATypeNZ<PFALayoutNZ::BSH, int8_t, float, int8_t>>::InitOutputSingleCore() {}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::initOffset() {
  offsetSS = static_cast<uint64_t>(tilingData->promptAttentionBaseParams.seqSize) *
             tilingData->promptAttentionBaseParams.seqSize;
  offsetSH = static_cast<uint64_t>(tilingData->promptAttentionBaseParams.seqSize) *
             tilingData->promptAttentionBaseParams.headSize;
  offsetSTypeNum = static_cast<uint64_t>(tilingData->promptAttentionBaseParams.seqSize) * typeByteNum;
  offsetNSTypeNum = static_cast<uint64_t>(tilingData->promptAttentionBaseParams.headNumSize) * offsetSTypeNum;
  offsetNSS = static_cast<uint64_t>(tilingData->promptAttentionBaseParams.headNumSize) * offsetSS;
  offsetNSH = static_cast<uint64_t>(tilingData->promptAttentionBaseParams.headNumSize) * offsetSH;
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::InitTensorSize(
  const PromptAttentionSingleCoreTensorSize *tensorSizeTiling) {
  mmResUbSize = tensorSizeTiling->mmResUbSize;
  attenMaskUbSize = tensorSizeTiling->attenMaskUbSize;
  maskSize = tensorSizeTiling->maskSize;
  softmaxMaxSize = tensorSizeTiling->softmaxMaxSize;
  softmaxSumSize = tensorSizeTiling->softmaxSumSize;
  softmaxExpSize = tensorSizeTiling->softmaxExpSize;
  spmTmpSize = tensorSizeTiling->spmTmpSize;
  scmTmpSize = tensorSizeTiling->scmTmpSize;
  bmm2ResUbSize = tensorSizeTiling->bmm2ResUbSize;
  tmpMMResBmm2PreUbSize = tensorSizeTiling->tmpMMResBmm2PreUbSize;
  tmpSoftmaxBmm2UbSize = tensorSizeTiling->tmpSoftmaxBmm2UbSize;
  selectSpaceUbSize = tensorSizeTiling->selectSpaceUbSize;
  softMaxV2Size_ = tensorSizeTiling->tmpSoftMaxV2Size / UB_ALIGN_NZ * UB_ALIGN_NZ;
  mm2TmpUbSize_ = tensorSizeTiling->mm2TmpUbSize;
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::AttenMaskCopyIn(uint64_t offset,
                                                                                        uint32_t sinnerSize,
                                                                                        uint32_t sInnerLoopIdx) {
  LocalTensor<U> attenMaskUb = this->attenMaskUb_.template Get<U>(this->attenMaskUbSize);
  attenMaskUb.SetSize(this->singleProcessSOuterSize * sinnerSize);
  DataCopyParams intriParams;
  // [S1!=S2 change ③] tail-aware Q-row count: on the last outer block only copy the
  // real (non-padded) rows, mirroring DataCopyTransposeOut. Avoids reading past the
  // mask tensor when S1 % singleProcessSOuterSize != 0.
  intriParams.blockCount = this->isOuterTail_ ? this->singleProcessSOuterSizeTail : this->singleProcessSOuterSize;
  intriParams.blockLen = sinnerSize / this->maskTypeByteNum;
  // [S1!=S2 change ①] the mask GM row stride is the mask tensor's own last dim
  // (maskKVsSize), NOT the KV sequence length. These are equal for an exact [S1,S2]
  // mask but differ for a padded mask (maskKVsSize > S2); maskKVsSize is the correct
  // general form and matches all the offset arithmetic (attenMaskCoreOffset etc.).
  intriParams.srcStride =
    (this->tilingData->promptAttentionBaseParams.maskKVsSize - sinnerSize) / this->maskTypeByteNum;
  intriParams.dstStride = 0;

  // [300IDUO bool-mask 32B copy constraint] srcStride/blockLen above are 32-byte-block
  // units: for 1-byte mask elems (maskTypeByteNum 32) both maskKVsSize and sinnerSize
  // must be 32-elem multiples, else the divisions silently truncate and every row's
  // source drifts -- rows attend past their true window boundary (uniform degradation,
  // no NaN; measured (32,2864) cos 0.9949 -> (128,2864) 0.978). Kernel-side workarounds
  // were tried and rejected on 300IDUO: a byte-granular multi-burst DataCopyPad yields
  // all-NaN, and a row-parity split (even rows via one 2D classic DataCopy -- exact --
  // plus odd rows via single-burst DataCopyPad from their 16B-misaligned GM bases)
  // reads garbage for every odd row. The constraint is therefore enforced host-side:
  // the GetBasicShape310P tiling gate rejects 1-byte masks whose last dim / inner
  // factor is not 32-aligned (advises padding the mask last dim and Kvs to a 32
  // multiple and masking the extra KV columns). 2-byte masks are inherently safe
  // (S2 % 16 gate; 16 halves = 32 B).
  DataCopy(attenMaskUb, this->attenMaskGm[offset], intriParams);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  this->AttenMaskTransND2NZ(this->singleProcessSInnerSize, this->singleProcessSOuterSize);
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::AttenMaskTransND2NZ(uint32_t SInnerSize,
                                                                                            uint32_t SOuterSize) {
  struct DataCopyParams dataCopyParams;
  LocalTensor<int8_t> tmpUb2 = this->attenMaskUb_.template Get<int8_t>(this->attenMaskUbSize);
  LocalTensor<mmOutputType> tmpUb = this->tmpSoftmaxFlashV2Ub_.template Get<mmOutputType>(this->attenMaskUbSize);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  Cast(tmpUb, tmpUb2, RoundMode::CAST_NONE, tmpUb.GetSize());
  PipeBarrier<PIPE_V>();
  // [S1=32/64 fix] i is the K-block index: dst base i*BLOCK_CUBE*SOuterSize is
  // k-block i's NZ region and src tmpUb[i*BLOCK_CUBE] is each ND row's 16-col
  // block i, so the loop must cover SInnerSize/BLOCK_CUBE blocks. The old
  // ceil(SOuterSize/16) bound coincides with it iff SOuterSize == SInnerSize
  // (true for every 128x128 production tile and the small pure-causal tiles
  // S1==S2), which hid the bug: for sOuter 32/64 x sInner 128 the k-blocks
  // [2..8)/[4..8) were never written -- stale UB garbage, scaled by the Muls
  // below, was then added to the scores over the full tile width by
  // ElewiseCompute310P -> all-NaN softmax. It also over-ran the buffer
  // (OOB dst writes) whenever SOuterSize > SInnerSize.
  int32_t calHigh = SInnerSize / BLOCK_CUBE;
  dataCopyParams.blockCount = SOuterSize;
  dataCopyParams.blockLen = 1;
  dataCopyParams.srcStride = SInnerSize / BLOCK_CUBE - 1;
  dataCopyParams.dstStride = 0;
  LocalTensor<mmOutputType> attenMaskUb = this->attenMaskUb_.template Get<mmOutputType>(this->attenMaskUbSize);
  for (int i = 0; i < calHigh; i++) {
    DataCopy(attenMaskUb[i * BLOCK_CUBE * singleProcessSOuterSize], tmpUb[i * BLOCK_CUBE], dataCopyParams);
  }
  PipeBarrier<PIPE_V>();
  Muls(attenMaskUb, attenMaskUb, static_cast<mmOutputType>(-10000.0), SOuterSize * SInnerSize);
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::ElewiseCompute310P(
  LocalTensor<mm1OutputType> &mmResUb, uint32_t SInnerSize, uint32_t SOuterSize) {
  uint32_t computeSize = SInnerSize * SOuterSize;

  Muls(mmResUb, mmResUb, static_cast<mm1OutputType>(tilingData->promptAttentionBaseParams.scaleValue), computeSize);
  PipeBarrier<PIPE_V>();
  if (needCalMask_ && !skipMaskTile_) {  // [mask-grid skip] all-zero mask tile adds nothing
    if constexpr (IsSameType<mm1OutputType, float>::value) {
      LocalTensor<mmOutputType> attenMaskUb = this->attenMaskUb_.template Get<mmOutputType>(this->attenMaskUbSize);
      LocalTensor<mm1OutputType> tmpUb = this->tmpSoftmaxFlashV2Ub_.template Get<mm1OutputType>(this->attenMaskUbSize);
      Cast(tmpUb, attenMaskUb, RoundMode::CAST_NONE, tmpUb.GetSize());
      PipeBarrier<PIPE_V>();
      Add(mmResUb, mmResUb, tmpUb, computeSize);
      PipeBarrier<PIPE_V>();
    } else {
      LocalTensor<mmOutputType> tmpUb = this->attenMaskUb_.template Get<mmOutputType>(this->attenMaskUbSize);
      Add(mmResUb, mmResUb, tmpUb, computeSize);
      PipeBarrier<PIPE_V>();
    }
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::SoftmaxBasicComputeFirstTail(
  LocalTensor<mm1OutputType> &mmResUb, LocalTensor<float> &softmaxMaxUb, LocalTensor<float> &softmaxSumUb,
  LocalTensor<softmaxType> &softmaxExpUb, LocalTensor<uint8_t> &sharedTmpUb, const SoftMaxShapeInfo &softmaxShapeInfo) {
  if constexpr (IsSameType<softmaxType, half>::value && IsSameType<mm1OutputType, half>::value) {
    SoftmaxFlashV2HalfF32NZ<false>(mmResUb, softmaxSumUb, softmaxMaxUb, mmResUb, softmaxExpUb, softmaxSumUb,
                                   softmaxMaxUb, sharedTmpUb, softmaxFlashTilingData, softmaxShapeInfo);
  } else {
    SoftmaxFlashV2<softmaxType, false, true, true, true>(mmResUb, softmaxSumUb, softmaxMaxUb, mmResUb, softmaxExpUb,
                                                         softmaxSumUb, softmaxMaxUb, sharedTmpUb,
                                                         softmaxFlashTilingData, softmaxShapeInfo);
  }
  if (this->isSoftmaxResNeedUpdate) {
    SoftMaxShapeInfo softmaxShapeInfo{
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize)};
    this->isSoftmaxResNeedUpdate =
      AdjustSoftMaxRes<mm1OutputType, float, true>(mmResUb, softmaxMaxUb, this->negativeScalar, 0.0, softmaxShapeInfo);
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::SoftmaxBasicComputeTail(
  LocalTensor<mm1OutputType> &mmResUb, LocalTensor<float> &softmaxMaxUb, LocalTensor<float> &softmaxSumUb,
  LocalTensor<softmaxType> &softmaxExpUb, LocalTensor<uint8_t> &sharedTmpUb, const SoftMaxShapeInfo &softmaxShapeInfo) {
  if constexpr (IsSameType<softmaxType, half>::value && IsSameType<mm1OutputType, half>::value) {
    SoftmaxFlashV2HalfF32NZ<true>(mmResUb, softmaxSumUb, softmaxMaxUb, mmResUb, softmaxExpUb, softmaxSumUb,
                                  softmaxMaxUb, sharedTmpUb, softmaxFlashTilingData, softmaxShapeInfo);
  } else {
    SoftmaxFlashV2<softmaxType, true, true, true, true>(mmResUb, softmaxSumUb, softmaxMaxUb, mmResUb, softmaxExpUb,
                                                        softmaxSumUb, softmaxMaxUb, sharedTmpUb, softmaxFlashTilingData,
                                                        softmaxShapeInfo);
  }
  if (this->isSoftmaxResNeedUpdate) {
    // Updates the softmaxSapeInfo using parameters from tilingData
    SoftMaxShapeInfo softmaxShapeInfo{
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize)};
    // Invokes the AdjustSoftMaxRes function to update the softmax results
    this->isSoftmaxResNeedUpdate =
      AdjustSoftMaxRes<mm1OutputType, float, true>(mmResUb, softmaxMaxUb, this->negativeScalar, 0.0, softmaxShapeInfo);
  }
}
template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::SoftmaxBasicComputeFirstTailTmp(
  LocalTensor<mmOutputType> &mmResUb, LocalTensor<mmOutputType> &softmaxMaxUb, LocalTensor<mmOutputType> &softmaxSumUb,
  LocalTensor<mmOutputType> &softmaxExpUb, LocalTensor<uint8_t> &sharedTmpUb,
  const SoftMaxShapeInfo &softmaxShapeInfo) {
  if (tilingData->promptAttentionBaseParams.sparseMode == 98U) {  // fast reduction + accurate exp
    SoftmaxFlashV2Tmp<mmOutputType, false, true, true, true, true>(
      mmResUb, softmaxSumUb, softmaxMaxUb, mmResUb, softmaxExpUb, softmaxSumUb, softmaxMaxUb, sharedTmpUb,
      softmaxFlashTilingData, softmaxShapeInfo);
  } else {
    SoftmaxFlashV2Tmp<mmOutputType, false, true, true, true>(mmResUb, softmaxSumUb, softmaxMaxUb, mmResUb, softmaxExpUb,
                                                             softmaxSumUb, softmaxMaxUb, sharedTmpUb,
                                                             softmaxFlashTilingData, softmaxShapeInfo);
  }
  if (this->isSoftmaxResNeedUpdate) {
    SoftMaxShapeInfo softmaxShapeInfo{
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize)};
    this->isSoftmaxResNeedUpdate = AdjustSoftMaxRes<mmOutputType, mmOutputType, true>(
      mmResUb, softmaxMaxUb, this->negativeScalar, 0.0, softmaxShapeInfo);
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::SoftmaxBasicComputeTailTmp(
  LocalTensor<mmOutputType> &mmResUb, LocalTensor<mmOutputType> &softmaxMaxUb, LocalTensor<mmOutputType> &softmaxSumUb,
  LocalTensor<mmOutputType> &softmaxExpUb, LocalTensor<uint8_t> &sharedTmpUb,
  const SoftMaxShapeInfo &softmaxShapeInfo) {
  if (tilingData->promptAttentionBaseParams.sparseMode == 98U) {  // fast reduction + accurate exp
    SoftmaxFlashV2Tmp<mmOutputType, true, true, true, true, true>(mmResUb, softmaxSumUb, softmaxMaxUb, mmResUb,
                                                                  softmaxExpUb, softmaxSumUb, softmaxMaxUb, sharedTmpUb,
                                                                  softmaxFlashTilingData, softmaxShapeInfo);
  } else {
    SoftmaxFlashV2Tmp<mmOutputType, true, true, true, true>(mmResUb, softmaxSumUb, softmaxMaxUb, mmResUb, softmaxExpUb,
                                                            softmaxSumUb, softmaxMaxUb, sharedTmpUb,
                                                            softmaxFlashTilingData, softmaxShapeInfo);
  }
  if (this->isSoftmaxResNeedUpdate) {
    SoftMaxShapeInfo softmaxShapeInfo{
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize),
      static_cast<uint32_t>(tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize)};
    this->isSoftmaxResNeedUpdate = AdjustSoftMaxRes<mmOutputType, mmOutputType, true>(
      mmResUb, softmaxMaxUb, this->negativeScalar, 0.0, softmaxShapeInfo);
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::Bmm2UpdateDivNoTail310P(
  LocalTensor<mmOutputType> &bmm2ResPreUb, LocalTensor<float> &softmaxSumUb, LocalTensor<softmaxType> &softmaxExpUb) {
  int32_t headLoop = tilingData->promptAttentionBaseParams.headSize / softmaxTypeByteNum;
  constexpr int32_t REPEAT_DATA_NUM = 256 / sizeof(softmaxType);
  BinaryRepeatParams repeatParams;
  // Default values of continuous calculation
  repeatParams.dstBlkStride = 1;
  repeatParams.dstRepStride = 8;
  repeatParams.src0BlkStride = 1;
  repeatParams.src0RepStride = 8;
  repeatParams.src1BlkStride = 1;
  repeatParams.src1RepStride = 8;

  int32_t loop = tilingData->promptAttentionBaseParams.headSize / BLOCK_CUBE;
  int32_t outerSize = isOuterTail_ ? singleProcessSOuterSizeTailAlign : singleProcessSOuterSize;
  int32_t repeat = 16 * outerSize * sizeof(mmOutputType) / 256;

  constexpr int32_t FP32_BLOCK_NUM = 8;
  int32_t calcSize = outerSize * FP32_BLOCK_NUM;
  LocalTensor<float> tmpBuffer = tmpmm2Ub_.template Get<float>();
  DataCopy(tmpBuffer, softmaxSumUb, {static_cast<uint16_t>(outerSize), 1, 0, 1});
  DataCopy(tmpBuffer[FP32_BLOCK_NUM], softmaxSumUb, {static_cast<uint16_t>(outerSize), 1, 0, 1});
  PipeBarrier<PIPE_V>();
  if constexpr (IsSameType<softmaxType, half>::value) {
    Cast(softmaxExpUb, tmpBuffer, RoundMode::CAST_ODD, calcSize * 2);
    PipeBarrier<PIPE_V>();

    for (int i = 0; i < loop; i++) {
      PipeBarrier<PIPE_V>();
      Div(bmm2ResPreUb[i * BLOCK_CUBE * outerSize], bmm2ResPreUb[i * BLOCK_CUBE * outerSize], softmaxExpUb,
          REPEAT_DATA_NUM, repeat, repeatParams);
      PipeBarrier<PIPE_V>();
    }

  } else if constexpr (IsSameType<softmaxType, float>::value) {
    LocalTensor<half> tmpSoftmaxSum = tmpmm2Ub_.template Get<half>();
    Cast(tmpSoftmaxSum, tmpBuffer, RoundMode::CAST_NONE, calcSize * 2);
    PipeBarrier<PIPE_V>();
    for (int i = 0; i < loop; i++) {
      PipeBarrier<PIPE_V>();
      Div(bmm2ResPreUb[i * BLOCK_CUBE * outerSize], bmm2ResPreUb[i * BLOCK_CUBE * outerSize], tmpSoftmaxSum,
          BLOCK_CUBE * outerSize);
      PipeBarrier<PIPE_V>();
    }
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::Bmm2UpdateDivNoTail310PTmp(
  LocalTensor<mmOutputType> &bmm2ResPreUb, LocalTensor<mmOutputType> &softmaxSumUb,
  LocalTensor<softmaxType> &softmaxExpUb) {
  int32_t headLoop = tilingData->promptAttentionBaseParams.headSize / softmaxTypeByteNum;
  constexpr int32_t REPEAT_DATA_NUM = 256 / sizeof(softmaxType);
  BinaryRepeatParams repeatParams;
  // Default values of continuous calculation
  repeatParams.src0BlkStride = 1;
  repeatParams.src1BlkStride = 1;
  repeatParams.dstBlkStride = 1;

  repeatParams.src0RepStride = 8;
  repeatParams.src1RepStride = 8;
  repeatParams.dstRepStride = 8;

  int32_t loop = tilingData->promptAttentionBaseParams.headSize / BLOCK_CUBE;
  int32_t outerSize = isOuterTail_ ? singleProcessSOuterSizeTailAlign : singleProcessSOuterSize;
  int32_t repeat = 16 * outerSize * sizeof(mmOutputType) / 256;
  if constexpr (IsSameType<softmaxType, half>::value) {
    for (int i = 0; i < loop; i++) {
      PipeBarrier<PIPE_V>();
      Div(bmm2ResPreUb[i * BLOCK_CUBE * outerSize], bmm2ResPreUb[i * BLOCK_CUBE * outerSize], softmaxSumUb,
          REPEAT_DATA_NUM, repeat, repeatParams);
      PipeBarrier<PIPE_V>();
    }
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::Bmm2Compute(
  LocalTensor<mmOutputType> &bmm2ResL1) {
  bmm2.SetTensorA(bmm2ResL1);
  bmm2.SetTensorB(c1Local_);

  int32_t singleM = isOuterTail_ ? singleProcessSOuterSizeTailAlign : singleProcessSOuterSize;
  int32_t singleN = tilingData->promptAttentionBaseParams.headSize;
  int32_t singleK = isInnerLoopLast_ ? singleProcessSInnerSizeTailAlign : singleProcessSInnerSize;

  // [R4] The org shape / tail are constant across the K loop of a full outer block (only the
  // tail tile shrinks singleK); re-issuing the same Set calls every tile is pure scalar work.
  if (bmm2OrgM_ != singleM || bmm2OrgN_ != singleN || bmm2OrgK_ != singleK) {
    bmm2.SetOrgShape(singleM, singleN, singleK);
    bmm2.SetTail(singleM, singleN, singleK);
    bmm2OrgM_ = singleM;
    bmm2OrgN_ = singleN;
    bmm2OrgK_ = singleK;
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::UpdateVmul(
  LocalTensor<softmaxType> &softmaxExpUb) {
  LocalTensor<mmOutputType> bmm2ResPreUb = tempBmm2Ub.Get<mmOutputType>(bmm2ResUbSize);
  BinaryRepeatParams repeatParams;
  repeatParams.src0RepStride = 8;
  repeatParams.src0BlkStride = 1;
  repeatParams.src1RepStride = 8;
  repeatParams.src1BlkStride = 1;
  repeatParams.dstRepStride = 8;
  constexpr int32_t REPEAT_DATA_NUM = 256 / sizeof(softmaxType);
  int32_t outerSize = isOuterTail_ ? singleProcessSOuterSizeTailAlign : singleProcessSOuterSize;
  int32_t repeat = 16 * outerSize * sizeof(mmOutputType) / 256;
  // only support singleProcessSOuterSize <=255, headsize 32B align
  int32_t numOneRep = 256 / sizeof(softmaxType);
  int32_t loop = tilingData->promptAttentionBaseParams.headSize / BLOCK_CUBE;

  if constexpr (IsSameType<softmaxType, float>::value) {
    constexpr int32_t FP32_BLOCK_NUM = 8;
    int32_t calcSize = outerSize * FP32_BLOCK_NUM;
    LocalTensor<float> tmpBuffer = tmpmm2Ub_.template Get<float>();
    LocalTensor<half> tmpSoftmaxExp = tmpmm2Ub_.template Get<half>();
    DataCopy(tmpBuffer, softmaxExpUb, {static_cast<uint16_t>(outerSize), 1, 0, 1});
    DataCopy(tmpBuffer[FP32_BLOCK_NUM], softmaxExpUb, {static_cast<uint16_t>(outerSize), 1, 0, 1});
    PipeBarrier<PIPE_V>();
    Cast(tmpSoftmaxExp, tmpBuffer, RoundMode::CAST_ODD, calcSize * 2);
    PipeBarrier<PIPE_V>();

    for (int i = 0; i < loop; i++) {
      PipeBarrier<PIPE_V>();
      Mul(bmm2ResPreUb[i * BLOCK_CUBE * outerSize], tmpSoftmaxExp, bmm2ResPreUb[i * BLOCK_CUBE * outerSize],
          BLOCK_CUBE * outerSize);
      PipeBarrier<PIPE_V>();
    }
  } else {
    for (int i = 0; i < loop; i++) {
      PipeBarrier<PIPE_V>();
      Mul(bmm2ResPreUb[i * BLOCK_CUBE * outerSize], softmaxExpUb, bmm2ResPreUb[i * BLOCK_CUBE * outerSize],
          REPEAT_DATA_NUM, repeat, repeatParams);
      PipeBarrier<PIPE_V>();
    }
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::ComputeAttenMaskOffset(uint32_t sInnerLoopIdx,
                                                                                               bool isLast) {
  uint64_t attenMaskOffsetDateSize = 0;
  if (!isLast) {
    attenMaskOffsetDateSize = static_cast<uint64_t>(sInnerLoopIdx + 1) * singleProcessSInnerSize;
    attenMaskOffset = attenMaskCoreOffset + attenMaskOffsetDateSize;
  } else {
    attenMaskOffset =
      attenMaskCoreOffset + this->singleProcessSOuterSize * (uint64_t)tilingData->promptAttentionBaseParams.maskKVsSize;
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::ComputeOffset(uint32_t sInnerLoopIdx,
                                                                                      bool isLast) {
  if constexpr (PFAT::layout == PFALayoutNZ::BSH) {
    uint64_t sInnerOffsetDataSize = static_cast<uint64_t>(sInnerLoopIdx) * singleProcessSInnerSize;
    ComputeAttenMaskOffset(sInnerLoopIdx, isLast);
    // tensorBOffset cannot be updated here, as it will erase the previously set values
    valueOffset = valueCoreOffset + sInnerOffsetDataSize * MultiHeadKV;
    tensorAOffset = tensorACoreOffset;
  } else {  // BNSD
    uint64_t sInnerOffsetDataSize = static_cast<uint64_t>(sInnerLoopIdx) * singleProcessSInnerSize;
    valueOffset = valueCoreOffset + sInnerOffsetDataSize * tilingData->promptAttentionBaseParams.headSize;
    ComputeAttenMaskOffset(sInnerLoopIdx, isLast);
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::DataCopyTransposeOut(
  LocalTensor<mmOutputType> &bmm2ResUb) {
  if ((PFAT::layout == PFALayoutNZ::BSH) ||
      (PFAT::layout == PFALayoutNZ::BNSD && this->tilingData->promptAttentionBaseParams.isBSNDOut == 1)) {
    // Copying here requires consideration of BNSD to BSH conversion and NZ to ND conversion
    int32_t outerSize = isOuterTail_ ? singleProcessSOuterSizeTailAlign : singleProcessSOuterSize;
    struct DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = isOuterTail_ ? singleProcessSOuterSizeTail : singleProcessSOuterSize;
    dataCopyParams.blockLen = 1;
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = MultiHeadQ / BLOCK_CUBE - 1;
    int32_t loop = tilingData->promptAttentionBaseParams.headSize / BLOCK_CUBE;
    event_t enQueEvtID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(enQueEvtID);
    WaitFlag<HardEvent::V_MTE3>(enQueEvtID);
    int64_t startAddr = this->multiSeqOffset +
                        static_cast<uint64_t>(batchNOffset) * tilingData->promptAttentionBaseParams.headSize +
                        static_cast<uint64_t>(sOuterOffset) * MultiHeadQ;
    for (int i = 0; i < loop; i++) {
      DataCopy(attentionOutGm[startAddr + i * BLOCK_CUBE], bmm2ResUb[i * BLOCK_CUBE * outerSize], dataCopyParams);
    }
  } else {  // BNSD
    int32_t outerSize = isOuterTail_ ? singleProcessSOuterSizeTailAlign : singleProcessSOuterSize;
    struct DataCopyParams dataCopyParams;
    dataCopyParams.blockCount = isOuterTail_ ? singleProcessSOuterSizeTail : singleProcessSOuterSize;
    dataCopyParams.blockLen = 1;
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = tilingData->promptAttentionBaseParams.headSize / BLOCK_CUBE - 1;
    int32_t loop = tilingData->promptAttentionBaseParams.headSize / BLOCK_CUBE;
    event_t enQueEvtID = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(enQueEvtID);
    WaitFlag<HardEvent::V_MTE3>(enQueEvtID);
    for (int i = 0; i < loop; i++) {
      DataCopy(attentionOutGm[attentionOutOffset + i * BLOCK_CUBE], bmm2ResUb[i * BLOCK_CUBE * outerSize],
               dataCopyParams);
    }
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::Bmm1Compute(LocalTensor<mmInputType> &a1Local,
                                                                                    LocalTensor<mmInputType> &b1Local,
                                                                                    int32_t singleM, int32_t singleN,
                                                                                    int32_t singleK) {
  mm.SetTensorA(a1Local);
  mm.SetTensorB(b1Local, true);
  // [R4] Skip the redundant org-shape / tail re-issue on every tile (see Bmm2Compute).
  if (bmm1OrgM_ != singleM || bmm1OrgN_ != singleN || bmm1OrgK_ != singleK) {
    mm.SetOrgShape(singleM, singleN, singleK);
    mm.SetTail(singleM, singleN, singleK);
    bmm1OrgM_ = singleM;
    bmm1OrgN_ = singleN;
    bmm1OrgK_ = singleK;
  }
  event_t eventIdM_MTE1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::M_MTE1));
  SetFlag<HardEvent::M_MTE1>(eventIdM_MTE1);
  WaitFlag<HardEvent::M_MTE1>(eventIdM_MTE1);
  mm.template Iterate<false>();
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::LoopSOuterOffsetInitWithBSH(
  uint64_t seqListOffsetSize, int sIdx) {
  uint64_t attenMaskBatchOffset = 0;
  if (attenMaskBatch != 1) {
    attenMaskBatchOffset = (uint64_t)sIdx * (uint64_t)tilingData->promptAttentionBaseParams.maskKVsSize *
                           (uint64_t)tilingData->promptAttentionBaseParams.maskQsSize;
  }

  // mask offset of core
  attenMaskCoreOffset =
    (uint64_t)sOuterOffset * (uint64_t)tilingData->promptAttentionBaseParams.maskKVsSize + attenMaskBatchOffset;

  tensorACoreOffset = seqListOffsetSize + static_cast<uint64_t>(sOuterOffset) * MultiHeadQ +
                      static_cast<uint64_t>(batchNOffset) * tilingData->promptAttentionBaseParams.headSize;

  uint64_t seqInnerOffsetSize =
    tilingData->promptAttentionBaseParams.seqSize == tilingData->promptAttentionBaseParams.seqInnerSize
      ? seqListOffsetSize / headNumRatio
      : static_cast<uint64_t>(sIdx) * tilingData->promptAttentionBaseParams.seqInnerSize * MultiHeadKV;
  // calculate the offset for tensor B (key or value tensor).
  tensorBCoreOffset = seqInnerOffsetSize + static_cast<uint64_t>(batchNOffset) / headNumRatio *
                                             tilingData->promptAttentionBaseParams.headSize;

  valueCoreOffset = tensorBCoreOffset;
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::LoopSOuterOffsetInitWithBNSD(
  uint64_t seqListOffsetSize, int sIdx) {
  uint64_t head_stride_q = static_cast<uint64_t>(tilingData->promptAttentionBaseParams.headSize) *
                           tilingData->promptAttentionBaseParams.seqSize;
  uint64_t head_stride_kv = static_cast<uint64_t>(tilingData->promptAttentionBaseParams.headSize) *
                            tilingData->promptAttentionBaseParams.seqInnerSize;
  uint64_t seq_stride = tilingData->promptAttentionBaseParams.headSize;

  uint64_t attenMaskBatchOffset = 0;
  if (attenMaskBatch != 1) {
    attenMaskBatchOffset = (uint64_t)sIdx * (uint64_t)tilingData->promptAttentionBaseParams.maskKVsSize *
                           (uint64_t)tilingData->promptAttentionBaseParams.maskQsSize;
  }
  attenMaskCoreOffset =
    (uint64_t)sOuterOffset * (uint64_t)tilingData->promptAttentionBaseParams.maskKVsSize + attenMaskBatchOffset;

  tensorACoreOffset = seqListOffsetSize + static_cast<uint64_t>(batchNOffset) * head_stride_q +
                      static_cast<uint64_t>(sOuterOffset) * seq_stride;

  uint64_t seqInnerOffsetSize =
    tilingData->promptAttentionBaseParams.seqSize == tilingData->promptAttentionBaseParams.seqInnerSize
      ? seqListOffsetSize / headNumRatio
      : static_cast<uint64_t>(sIdx) * head_stride_kv * tilingData->promptAttentionBaseParams.headNumSize / headNumRatio;

  tensorBCoreOffset = seqInnerOffsetSize + static_cast<uint64_t>(batchNOffset) / headNumRatio * head_stride_kv;

  valueCoreOffset = tensorBCoreOffset;

  attentionOutOffset = seqListOffsetSize + static_cast<uint64_t>(batchNOffset) * head_stride_q +
                       static_cast<uint64_t>(sOuterOffset) * seq_stride;
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::LoopSOuterOffsetInit(uint64_t seqListOffsetSize,
                                                                                             int sIdx) {
  if constexpr (PFAT::layout == PFALayoutNZ::BSH) {
    LoopSOuterOffsetInitWithBSH(seqListOffsetSize, sIdx);
  } else {  // BNSD
    LoopSOuterOffsetInitWithBNSD(seqListOffsetSize, sIdx);
  }
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::Bmm2UpdateAdd(
  LocalTensor<mmOutputType> &bmm2ResUb) {
  LocalTensor<mmOutputType> bmm2ResPreUb = tempBmm2Ub.Get<mmOutputType>(bmm2ResUbSize);
  Add(bmm2ResPreUb, bmm2ResUb, bmm2ResPreUb, bmm2ResUbSize);
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::GetSingleCoreParam(int sIdx) {
  singleProcessSInnerSize = tilingData->promptAttentionSingleCoreParams.singleProcessSInnerSize;
  singleProcessSOuterSize = tilingData->promptAttentionSingleCoreParams.singleProcessSOuterSize;
  MultiHeadQ = tilingData->promptAttentionBaseParams.headSize * tilingData->promptAttentionBaseParams.headNumSize;
  MultiHeadKV = MultiHeadQ / headNumRatio;

  actualSeqLengthPerBatch =
    isActualLenDimsNull ? tilingData->promptAttentionBaseParams.seqSize : actualSeqLengthsGm.GetValue(sIdx);
  actualSeqLengthPerBatch =
    ((int64_t)actualSeqLengthPerBatch > (int64_t)tilingData->promptAttentionBaseParams.seqInnerSize +
                                          (int64_t)tilingData->promptAttentionBaseParams.preTokens)
      ? tilingData->promptAttentionBaseParams.seqInnerSize + tilingData->promptAttentionBaseParams.preTokens
      : actualSeqLengthPerBatch;
  actualSeqLengthKVPerBatch =
    isActualLenDimsKVNull ? tilingData->promptAttentionBaseParams.seqInnerSize : actualSeqLengthsKVGm.GetValue(sIdx);
  singleProcessSOuterSizeTail = (actualSeqLengthPerBatch % singleProcessSOuterSize != 0)
                                  ? actualSeqLengthPerBatch % singleProcessSOuterSize
                                  : singleProcessSOuterSize;
  singleProcessSOuterSizeTailAlign = (singleProcessSOuterSizeTail + typeByteNum - 1) / typeByteNum * typeByteNum;
  maxInnerLoopTimes = (actualSeqLengthKVPerBatch + singleProcessSInnerSize - 1) / singleProcessSInnerSize;
  singleProcessSInnerSizeTail = (actualSeqLengthKVPerBatch % singleProcessSInnerSize != 0)
                                  ? actualSeqLengthKVPerBatch % singleProcessSInnerSize
                                  : singleProcessSInnerSize;
  singleProcessSInnerSizeTailAlign = (singleProcessSInnerSizeTail + typeByteNum - 1) / typeByteNum * typeByteNum;
  maskInnerTailAlign = (singleProcessSInnerSizeTail + maskTypeByteNum - 1) / maskTypeByteNum * maskTypeByteNum;
  padSize = maskInnerTailAlign - singleProcessSInnerSizeTail;

  InitTensorSize(&tilingData->promptAttentionTensorSizeRect);
  transposeTilingData = tilingData->transposeTilingDataRect;
  softmaxTilingData = tilingData->softmaxTilingDataRect;
  softmaxFlashTilingData = tilingData->softmaxFlashTilingDataRect;
}

template <typename PFAT>
__aicore__ inline void InnerPromptFlashAttentionS1s2Bns1X310Base<PFAT>::CopyND2NZOnTheFly(
  const LocalTensor<mmOutputType> &dst, const GlobalTensor<mmOutputType> &src, const int height, const int width,
  const int gCol, const bool isA1) {
  ASSERT(gCol >= width && "Copy ND block gm->ub width larger than origin matrix width.");
  int32_t dstOffset = 0;
  int32_t srcOffset = 0;
  int32_t calcWidth = width / BLOCK_CUBE;  // cube block numbers that do not need to be pad zero
  int32_t calcHeightAlign = (height + BLOCK_CUBE - 1) / BLOCK_CUBE;
  if (height % BLOCK_CUBE != 0) {
    int32_t totalRepeat = calcWidth * calcHeightAlign;
    int32_t initConstRepeatTimes = (totalRepeat + MAX_REPEATS_PER_BATCH - 1) / MAX_REPEATS_PER_BATCH;
    for (int32_t i = 0; i < initConstRepeatTimes; i++) {
      uint16_t curRepeat = (i == initConstRepeatTimes - 1)
                             ? static_cast<uint16_t>(totalRepeat - i * MAX_REPEATS_PER_BATCH)
                             : static_cast<uint16_t>(MAX_REPEATS_PER_BATCH);
      InitConstValue(dst[i * MAX_REPEATS_PER_BATCH * REPEAT_DATASIZE_EACH_TIME / sizeof(mmOutputType)],
                     {static_cast<uint16_t>(curRepeat), 0, 0, 0});
    }
    PipeBarrier<PIPE_MTE2>();
  }
  // gCol unaligned ,can not use dma copy repeat stride
  int src_gap = gCol * sizeof(mmOutputType) / UB_ALIGN_NZ - 1;
  for (int i = 0; i < calcWidth; i++) {
    dstOffset = i * calcHeightAlign * CUBE_MAX_SIZE;
    srcOffset = i * BLOCK_CUBE;
    DataCopy(dst[dstOffset], src[srcOffset], {static_cast<uint16_t>(height), 1, static_cast<uint16_t>(src_gap), 0});
  }
  SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
  WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID3);
}

}  // namespace pfa310

#endif  // INNER_PROMPT_FLASH_ATTENTION_S1S2_BNS1_X310_BASE_H
