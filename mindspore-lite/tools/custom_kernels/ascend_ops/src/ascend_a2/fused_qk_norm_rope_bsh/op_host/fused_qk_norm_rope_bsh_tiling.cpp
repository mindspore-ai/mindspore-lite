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

/*!
 * \file fused_qk_norm_rope_bsh_tiling.cpp
 * \brief Host tiling implementation for FusedQKNormRopeBSH (A2 / arch22).
 *
 * Alignment contracts enforced here (all rejected loudly with GRAPH_FAILED, never guessed):
 *   - D % 64 == 0: the per-row square sum is issued as D/64 raw vcadd repeats, one per 64-lane
 *     half of the row, so a row must be a whole number of repeats;
 *   - ROT/2 % 16 == 0: a half-table row is 32 B aligned, so the fp32 cos/sin rails and the
 *     rotate-half scratch rows stay aligned vector operands;
 *   - 32 <= ROT <= D: partial RoPE is supported, but both halves must be non-empty;
 *   - q/k tail dims are multiples of D (D comes from len(gamma_q)), and the leading dims of
 *     q/k/cos/sin agree;
 *   - the fp32 tile of one block (2 * tokenBlock * (Hq + Hkv) * D floats) must fit in UB with
 *     the double-buffered in/out queues: the block shrinks 8 -> 4 -> 2 -> 1 and is rejected if
 *     even one token does not fit.
 */

#include "fused_qk_norm_rope_bsh_tiling.h"

#include <algorithm>
#include <iterator>

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr int64_t RANK_MIN_QK = 2;      // q/k are [M..., H*D]
constexpr int64_t RANK_GAMMA = 1;       // gamma_q/gamma_k are [D]
constexpr int64_t D_REPEAT_ALIGN = 64;  // one vcadd repeat per 64 fp32 lanes of a row
constexpr int64_t D_COPY_ALIGN = 16;    // 32 B of fp16: sub-slice alignment inside a block
constexpr int64_t HALF_ALIGN = 16;      // half-table row must cover a 32 B fp16 block
constexpr int64_t ROT_MIN = 32;
constexpr int64_t UB_BUDGET_BYTES = 176 * 1024;  // A2 AIV UB is 192 KB in total
constexpr uint32_t TOKEN_BLOCK_CANDIDATES[] = {8, 4, 2, 1};
constexpr uint32_t BLOCKS_PER_CORE_MIN = 2;  // keep small-S launches spread over the cores
constexpr float EPSILON_DEFAULT = 1e-6F;
constexpr uint64_t kUint8Max = 255;       // repeat / stride fields of the level-0 instructions
constexpr uint64_t kHalfBytes = 2;        // sizeof(half) in host code
constexpr uint64_t kFloatBytes = 4;       // sizeof(float)
constexpr uint64_t kStreamNum = 2;        // q and k share one block schedule
constexpr uint64_t kRotaryTabs = 2;       // cos and sin per token
constexpr uint64_t kGammaTabs = 2;        // gamma_q and gamma_k
constexpr uint64_t kWorkTiles = 2;        // fp32 input tile and its square tile
constexpr uint64_t kSumRegions = 3;       // sum | ms | newton temporary
constexpr int64_t kHalfTableFactor = 2;   // the table is ROT/2 wide, so ROT = half * 2
constexpr int64_t kTokenLimitFactor = 2;  // token count flattened into int32 with margin
constexpr size_t kInputTensorNum = 6;     // q, k, gamma_q, gamma_k, cos, sin

inline uint64_t AlignUp(uint64_t value, uint64_t align) { return (value + align - 1) / align * align; }

// Product of the leading dims ([M...] of the flat BSH layout); false if any is unresolved or
// the product overflows int64.
bool LeadingProduct(const gert::Shape &shape, int64_t *product) {
  int64_t value = 1;
  for (size_t i = 0; i + 1 < shape.GetDimNum(); ++i) {
    const int64_t dim = shape.GetDim(i);
    if (dim <= 0 || value > INT64_MAX / dim) {
      return false;
    }
    value *= dim;
  }
  *product = value;
  return true;
}

// The leading dims of two layouts must agree index by index (token count alone is not enough:
// a [B, S] row-major pairing defines which rotary row a q/k row belongs to).
bool LeadingDimsMatch(const gert::Shape &lhs, const gert::Shape &rhs) {
  if (lhs.GetDimNum() != rhs.GetDimNum()) {
    return false;
  }
  for (size_t i = 0; i + 1 < lhs.GetDimNum(); ++i) {
    if (lhs.GetDim(i) != rhs.GetDim(i)) {
      return false;
    }
  }
  return true;
}
}  // namespace

ge::graphStatus FusedQKNormRopeBSHTiling::ParseAndCheck() {
  const auto &qShape = context_->GetInputShape(Q_IDX)->GetOriginShape();
  const auto &kShape = context_->GetInputShape(K_IDX)->GetOriginShape();
  const auto &gqShape = context_->GetInputShape(GAMMA_Q_IDX)->GetOriginShape();
  const auto &gkShape = context_->GetInputShape(GAMMA_K_IDX)->GetOriginShape();
  const auto &cosShape = context_->GetInputShape(COS_IDX)->GetOriginShape();
  const auto &sinShape = context_->GetInputShape(SIN_IDX)->GetOriginShape();
  const auto &qOutShape = context_->GetOutputShape(Q_OUT_IDX)->GetOriginShape();
  const auto &kOutShape = context_->GetOutputShape(K_OUT_IDX)->GetOriginShape();

  if (qShape.GetDimNum() < RANK_MIN_QK || kShape.GetDimNum() != qShape.GetDimNum() ||
      cosShape.GetDimNum() != qShape.GetDimNum() || sinShape.GetDimNum() != qShape.GetDimNum() ||
      gqShape.GetDimNum() != RANK_GAMMA || gkShape.GetDimNum() != RANK_GAMMA) {
    return ge::GRAPH_FAILED;
  }
  // Outputs mirror the inputs exactly (same layout: this op never transposes).
  if (qOutShape != qShape || kOutShape != kShape) {
    return ge::GRAPH_FAILED;
  }
  if (!LeadingDimsMatch(qShape, kShape) || !LeadingDimsMatch(qShape, cosShape) || !LeadingDimsMatch(qShape, sinShape)) {
    return ge::GRAPH_FAILED;
  }

  // Every dim must be concrete at tiling time (dynamic-S graphs are tiled per execution with
  // the resolved S; a -1 here would mean the block schedule cannot be computed -- fail loudly).
  int64_t tokens = 0;
  if (!LeadingProduct(qShape, &tokens) || tokens <= 0 || tokens > INT32_MAX / kTokenLimitFactor) {
    return ge::GRAPH_FAILED;
  }

  const size_t rank = qShape.GetDimNum();
  const int64_t d = gqShape.GetDim(0);
  const int64_t qTail = qShape.GetDim(rank - 1);
  const int64_t kTail = kShape.GetDim(rank - 1);
  if (d <= 0 || gkShape.GetDim(0) != d || qTail <= 0 || kTail <= 0 || qTail % d != 0 || kTail % d != 0) {
    return ge::GRAPH_FAILED;  // D comes from gamma_q; both tails must be whole head counts
  }
  const int64_t hq = qTail / d;
  const int64_t hkv = kTail / d;
  if (d % D_REPEAT_ALIGN != 0) {
    return ge::GRAPH_FAILED;
  }
  // The repeat-strided level-0 instructions carry their strides in uint8 fields (32 B blocks),
  // so one row must not exceed 255 blocks; the head count is a uint8 repeat count as well.
  if (d / 8 > 255 || hq > 255 || hkv > 255) {
    return ge::GRAPH_FAILED;
  }
  const int64_t half = cosShape.GetDim(rank - 1);
  if (half <= 0 || sinShape.GetDim(rank - 1) != half || half % HALF_ALIGN != 0) {
    return ge::GRAPH_FAILED;  // both tables carry the same half-form width, 32 B aligned
  }
  const int64_t rot = kHalfTableFactor * half;
  if (rot < ROT_MIN || rot > d) {
    return ge::GRAPH_FAILED;
  }

  const ge::DataType fp16 = ge::DT_FLOAT16;
  for (size_t i = 0; i < kInputTensorNum; ++i) {
    if (context_->GetInputDesc(i)->GetDataType() != fp16) {
      return ge::GRAPH_FAILED;
    }
  }
  if (context_->GetOutputDesc(Q_OUT_IDX)->GetDataType() != fp16 ||
      context_->GetOutputDesc(K_OUT_IDX)->GetDataType() != fp16) {
    return ge::GRAPH_FAILED;
  }

  float epsilon = EPSILON_DEFAULT;
  const auto attrs = context_->GetAttrs();
  if (attrs != nullptr) {
    const auto epsilonPtr = attrs->GetAttrPointer<float>(EPSILON_ATTR_IDX);
    if (epsilonPtr != nullptr) {
      epsilon = *epsilonPtr;
    }
  }
  // rsqrt(ms + eps) must never see a non-positive argument; the NaN-comparing form rejects NaN
  // as well.
  if (!(epsilon > 0.0F)) {
    return ge::GRAPH_FAILED;
  }

  tilingData_.tokens = static_cast<uint32_t>(tokens);
  tilingData_.hq = static_cast<uint32_t>(hq);
  tilingData_.hkv = static_cast<uint32_t>(hkv);
  tilingData_.d = static_cast<uint32_t>(d);
  tilingData_.half = static_cast<uint32_t>(half);
  tilingData_.rowsPerToken = static_cast<uint32_t>(hq + hkv);
  tilingData_.reduceHalves = static_cast<uint32_t>(d / D_REPEAT_ALIGN);
  tilingData_.epsilon = epsilon;
  tilingData_.invD = 1.0F / static_cast<float>(d);
  return ge::GRAPH_SUCCESS;
}

// Exact footprint of one block round: two-deep in/out queues, the fp32 q|k tile plus its square
// tile, the fp32 rotary half tables, the three reduce/rstd scratch rails, the rope temp, the two
// fp32 (1+gamma) tables and their fp16 staging area. Every InitBuffer size is 32 B rounded.
uint64_t FusedQKNormRopeBSHTiling::BlockUbBytes(uint32_t tokenBlock) const {
  const uint64_t rowElems = static_cast<uint64_t>(tokenBlock) * tilingData_.rowsPerToken * tilingData_.d;
  const uint64_t csElems = static_cast<uint64_t>(tokenBlock) * tilingData_.half;
  const uint64_t csBase = AlignUp(rowElems, D_COPY_ALIGN);
  const uint64_t sumElems = AlignUp(static_cast<uint64_t>(tokenBlock) * tilingData_.rowsPerToken, 8);
  const uint64_t inBytes = AlignUp((csBase + kRotaryTabs * csElems) * kHalfBytes, 32);
  const uint64_t outBytes = AlignUp(rowElems * kHalfBytes, 32);
  const uint64_t xBytes = kWorkTiles * rowElems * kFloatBytes;
  const uint64_t csBytes = kRotaryTabs * csElems * kFloatBytes;
  const uint64_t sumBytes = kSumRegions * sumElems * kFloatBytes;
  const uint64_t ropeRows = tilingData_.hq > tilingData_.hkv ? tilingData_.hq : tilingData_.hkv;
  const uint64_t ropeBytes = AlignUp(ropeRows * tilingData_.half, 8) * kFloatBytes;
  const uint64_t gBytes = kGammaTabs * AlignUp(tilingData_.d, 8) * kFloatBytes;
  const uint64_t gStageBytes = kGammaTabs * AlignUp(tilingData_.d, D_COPY_ALIGN) * kHalfBytes;
  return kStreamNum * inBytes + kStreamNum * outBytes + xBytes + csBytes + sumBytes + ropeBytes + gBytes + gStageBytes;
}

uint32_t FusedQKNormRopeBSHTiling::ChooseTokenBlock() const {
  // First candidate (largest block) whose whole working set fits in UB.
  const uint32_t *const begin = std::begin(TOKEN_BLOCK_CANDIDATES);
  const uint32_t *const end = std::end(TOKEN_BLOCK_CANDIDATES);
  const uint32_t *const found =
    std::find_if(begin, end, [this](uint32_t block) { return BlockUbBytes(block) <= UB_BUDGET_BYTES; });
  return found == end ? 0 : *found;
}

ge::graphStatus FusedQKNormRopeBSHTiling::PostTiling(uint64_t aivNum) {
  uint32_t tokenBlock = ChooseTokenBlock();
  if (tokenBlock == 0) {
    return ge::GRAPH_FAILED;  // (Hq + Hkv) * D too large for the UB budget
  }
  // Spread a small-S launch: never let one block per core collapse the core count.
  const uint64_t spreadCap =
    static_cast<uint64_t>(tilingData_.tokens) / (static_cast<uint64_t>(aivNum) * BLOCKS_PER_CORE_MIN);
  if (spreadCap == 0) {
    tokenBlock = 1;
  } else if (spreadCap < tokenBlock) {
    tokenBlock = static_cast<uint32_t>(spreadCap);
  }
  // The kernel passes tokenBlock * rowsPerToken requests to level-0 instructions whose repeat
  // counts are uint8; a larger block would truncate silently, so reject it here.
  if (static_cast<uint64_t>(tokenBlock) * tilingData_.rowsPerToken > kUint8Max) {
    return ge::GRAPH_FAILED;
  }
  tilingData_.tokenBlock = tokenBlock;

  const uint64_t blocks = (static_cast<uint64_t>(tilingData_.tokens) + tokenBlock - 1) / tokenBlock;
  const uint64_t blockDim = blocks < aivNum ? blocks : aivNum;
  tilingData_.coreNum = static_cast<uint32_t>(blockDim);
  context_->SetBlockDim(static_cast<uint32_t>(blockDim));
  context_->SetTilingKey(0);  // fp16-only kernel: single key

  auto td = context_->GetTilingData<tiling_detail::FusedQKNormRopeBSHTilingData>();
  if (td == nullptr) {
    return ge::GRAPH_FAILED;
  }
  *td = tilingData_;  // struct copy into the raw tiling buffer

  size_t *workspaces = context_->GetWorkspaceSizes(1);
  if (workspaces == nullptr) {
    return ge::GRAPH_FAILED;
  }
  workspaces[0] = 0;  // pure-AIV elementwise-class kernel: no workspace
  return ge::GRAPH_SUCCESS;
}

bool FusedQKNormRopeBSHTiling::AllTensorAccessorsPresent() const {
  if (context_ == nullptr) {
    return false;
  }
  constexpr size_t kInputs[] = {Q_IDX, K_IDX, GAMMA_Q_IDX, GAMMA_K_IDX, COS_IDX, SIN_IDX};
  constexpr size_t kOutputs[] = {Q_OUT_IDX, K_OUT_IDX};
  const auto inputOk = [this](size_t idx) {
    return context_->GetInputShape(idx) != nullptr && context_->GetInputDesc(idx) != nullptr;
  };
  const auto outputOk = [this](size_t idx) {
    return context_->GetOutputShape(idx) != nullptr && context_->GetOutputDesc(idx) != nullptr;
  };
  return std::all_of(std::begin(kInputs), std::end(kInputs), inputOk) &&
         std::all_of(std::begin(kOutputs), std::end(kOutputs), outputOk);
}

ge::graphStatus FusedQKNormRopeBSHTiling::DoTiling() {
  // ParseAndCheck dereferences every shape/desc accessor unconditionally, so all of them are
  // validated here up front (the accessors are nullable by contract even for REQUIRED params).
  if (!AllTensorAccessorsPresent()) {
    return ge::GRAPH_FAILED;
  }
  if (ParseAndCheck() != ge::GRAPH_SUCCESS) {
    return ge::GRAPH_FAILED;
  }

  auto platformInfoPtr = context_->GetPlatformInfo();
  if (platformInfoPtr == nullptr) {
    return ge::GRAPH_FAILED;
  }
  const auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
  const uint64_t aivNum = ascendcPlatform.GetCoreNumAiv();
  if (aivNum == 0) {
    return ge::GRAPH_FAILED;
  }

  return PostTiling(aivNum);
}

// Tiling dispatch entry: construct a standalone tiling object and run DoTiling.
static ge::graphStatus FusedQKNormRopeBSHTilingFunc(gert::TilingContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  FusedQKNormRopeBSHTiling t(context);
  return t.DoTiling();
}

// Registration: the second parameter is the tiling-data size, by which the framework reserves
// the buffer for GetTilingData<>.
IMPL_OP_OPTILING(FusedQKNormRopeBSH)
  .Tiling(FusedQKNormRopeBSHTilingFunc, sizeof(tiling_detail::FusedQKNormRopeBSHTilingData));

}  // namespace optiling
