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
 * @file inner_kv_rms_norm_rope_cache_tiling.h
 * @brief Tiling: derive H/L/D from the k_cache shape, validate layouts,
 *        split flat rows across cores (~128 rows per core), pick the copy
 *        tile depth so each UB tile stays <= 32KB.
 */

#ifndef __OP_HOST_INNER_KV_RMS_NORM_ROPE_CACHE_TILING_H__
#define __OP_HOST_INNER_KV_RMS_NORM_ROPE_CACHE_TILING_H__

#include <exe_graph/runtime/tiling_context.h>

#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/inner_kv_rms_norm_rope_cache_tiling_data.h"

namespace Ops {
namespace NN {
namespace InnerKvRope {

struct InnerKvCompileInfo {
  uint64_t ubSize{0};
  uint64_t aicNum{0};
};

struct InnerKvInfo {
  int64_t numHead = 0;
  int64_t cacheLen = 0;
  int64_t headDim = 0;
  int64_t qkvNumel = 0;
  int64_t kvOffset = 0;
  int64_t indexIsInt32 = 0;
  float epsilon = 1e-6f;
  bool initFlag = false;
};

class InnerKvRmsNormRopeCacheTiling {
 public:
  explicit InnerKvRmsNormRopeCacheTiling(gert::TilingContext *context) : context_(context) { InitCompileInfo(); }
  ~InnerKvRmsNormRopeCacheTiling() = default;

  ge::graphStatus GetShapeAttrsInfo();
  ge::graphStatus DoOpTiling();
  ge::graphStatus PostTiling();

 private:
  void InitCompileInfo();
  ge::graphStatus CheckContext();
  bool ParseCacheShape();
  bool ParseQkvShape();
  bool CheckVectorInputs();
  ge::graphStatus ReadIndexDtype();
  void ReadEpsilon();

  gert::TilingContext *context_;
  InnerKv::InnerKvRmsNormRopeCacheTilingData tilingData_{};
  InnerKvInfo inputParams_;
  InnerKvCompileInfo compileInfo_;
  size_t tilingDataSize_ = 0;
};

}  // namespace InnerKvRope
}  // namespace NN
}  // namespace Ops

#endif  // __OP_HOST_INNER_KV_RMS_NORM_ROPE_CACHE_TILING_H__
