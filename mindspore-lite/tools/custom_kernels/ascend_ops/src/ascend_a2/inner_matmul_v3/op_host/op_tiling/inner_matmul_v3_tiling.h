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
 * \file inner_matmul_v3_tiling.h
 * \brief Host tiling for InnerMatmulV3 (ascend910b).
 *
 * A plain standalone class (no ops-nn TilingBaseClass / TilingRegistry dependency, the same
 * de-frameworking as the sibling custom ops). The host includes the KERNEL-side tiling-data
 * header so both halves share one definition of the struct.
 *
 * The tiling itself is not hand-rolled: matmul_tiling::MatmulApiTiling is the host counterpart
 * of the device-side Matmul API, and the TCubeTiling it returns is exactly what CANN's own
 * matmul ops pass to their kernels. This class supplies the operands' shape, position, format
 * and dtype, decides how the GEMM is cut across cores (the API places no cores, the kernel
 * does), enforces the op's preconditions, and records what the API cannot express (logical
 * shape, bias presence, NZ weight).
 */

#ifndef __OP_HOST_INNER_MATMUL_V3_TILING_H__
#define __OP_HOST_INNER_MATMUL_V3_TILING_H__

#include <tiling/tiling_api.h>

#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/compute_node_info.h"
#include "../../op_kernel/inner_matmul_v3_tiling_data.h"

namespace optiling {

struct InnerMatmulV3CompileInfo {
  uint64_t aicNum{0UL};
  uint64_t l1Size{0UL};
  uint64_t l0ASize{0UL};
  uint64_t l0BSize{0UL};
  uint64_t l0CSize{0UL};
  uint64_t ubSize{0UL};
};

class InnerMatmulV3Tiling {
 public:
  explicit InnerMatmulV3Tiling(gert::TilingContext *context) : context_(context) { InitCompileInfo(); }
  ~InnerMatmulV3Tiling() = default;

  // Runs the steps in order and stores the result into the raw tiling buffer.
  ge::graphStatus DoTiling();

 protected:
  void InitCompileInfo();

  ge::graphStatus GetPlatformInfo();
  ge::graphStatus CheckContext();
  ge::graphStatus AnalyzeShapes();
  ge::graphStatus AnalyzeDtype();
  ge::graphStatus ResolveWeightNz();

  ge::graphStatus PickTiling();
  ge::graphStatus CheckCoreGrid();
  ge::graphStatus PostTiling();

  gert::TilingContext *context_ = nullptr;
  InnerMatmulV3CompileInfo compileInfo_;
  InnerMatmulV3::InnerMatmulV3TilingData tilingData_{};
  // The tile one core is asked to compute, as decided in PickTiling. Kept so that CheckCoreGrid
  // can tell whether the tiler returned exactly that tile.
  int32_t singleM_{0};
  int32_t singleN_{0};
  // AIC blocks to launch, i.e. the tiling's usedCoreNum.
  uint32_t blockDim_{1U};
  uint64_t workspaceSize_{0UL};
};

}  // namespace optiling
#endif  // __OP_HOST_INNER_MATMUL_V3_TILING_H__
