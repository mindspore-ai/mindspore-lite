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

#ifndef RECURRENT_GATED_DELTA_RULE_TILING_DATA_H
#define RECURRENT_GATED_DELTA_RULE_TILING_DATA_H

#include "kernel_operator.h"  // NOLINT(build/include_subdir)

// RecurrentGatedDeltaRuleTilingData is wrapped in namespace tiling_detail to
// keep the type out of the global scope; the using-declaration below re-exports the
// type to global scope because the CANN tiling macros (REGISTER_TILING_DEFAULT
// / GET_TILING_DATA) expanded in the kernel entry require a globally-visible
// tiling-data type (see the NOTE in recurrent_gated_delta_rule.h).
namespace tiling_detail {
constexpr uint32_t kTilingDataAlign = 8;  // tiling-data struct alignment (bytes)
#pragma pack(push, 8)
struct alignas(kTilingDataAlign) RecurrentGatedDeltaRuleTilingData {
  uint32_t vectorCoreNum;
  uint32_t ubCalSize;
  uint32_t ubRestBytes;
  uint32_t t;
  uint32_t nk;
  uint32_t dk;
  uint32_t nv;
  uint32_t dv;
  uint32_t sBlockNum;
  uint32_t b;
  uint32_t vStep;
  uint32_t stateOutBufferNum;
  uint32_t attnOutBufferNum;
  float scale;
  uint32_t hasGama;
  uint32_t hasGamaK;
  uint32_t hasAcceptedTokens;
  uint32_t gamaKScalar;
  uint32_t cuSeqlensIsPrefix;
  uint32_t cuSeqlensIsInt64;
  uint32_t ssmStateIndicesIsInt64;
  uint32_t reserved;
};
#pragma pack(pop)
}  // namespace tiling_detail
using tiling_detail::RecurrentGatedDeltaRuleTilingData;

#endif  // RECURRENT_GATED_DELTA_RULE_TILING_DATA_H
