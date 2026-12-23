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
 * \brief Kernel entry for InnerDynamicQuant (Atlas 300I Duo / Ascend310P3).
 *
 * Vendored from the CANN 9.1 built-in DynamicQuant 310P implementation. Only
 * the three 310P kernels are included: this operator targets Atlas 300I Duo
 * exclusively. On 310P smooth_scales / group_index are reserved and unused, so
 * x -> (y, scale) is the only data flow (offset is passed as nullptr, i.e.
 * symmetric quant).
 *
 * x is fp16 or fp32; opbuild compiles one binary per OpDef dtype combination
 * and specializes DTYPE_X (half / float) for it, so the kernel classes are
 * instantiated with the dtype that the runtime selected.
 */

#include "inner_dynamic_quant_tiling_data.h"   // NOLINT(build/include_subdir)
#include "dynamic_quant_align_310p.h"          // NOLINT(build/include_subdir)
#include "dynamic_quant_unalign_310p.h"        // NOLINT(build/include_subdir)
#include "dynamic_quant_unalign_large_310p.h"  // NOLINT(build/include_subdir)

using namespace AscendC;  // NOLINT(build/namespaces)

#if defined(__CCE_KT_TEST__)
#ifndef DTYPE_X
#define DTYPE_X half
#endif
#endif

namespace {
// smooth_scales / group_index are reserved and ignored on 310P; offset is
// always nullptr so the symmetric per-token path is taken.
template <typename XType>
__aicore__ inline void DispatchDynamicQuant(GM_ADDR x, GM_ADDR y, GM_ADDR scale,
                                            const idq_tiling_detail::DynamicQuantTilingData &tilingData) {
  if (TILING_KEY_IS(10100)) {
    DynamicQuantNDOpt::DynamicQuantAlign310p<XType> op;
    op.Init(x, y, scale, nullptr, &tilingData);
    op.Process();
  } else if (TILING_KEY_IS(11000)) {
    DynamicQuantNDOpt::DynamicQuantUnalign310P<XType> op;
    op.Init(x, y, scale, nullptr, &tilingData);
    op.Process();
  } else if (TILING_KEY_IS(11001)) {
    DynamicQuantNDOpt::DynamicQuantUnalignLarge310P<XType> op;
    op.Init(x, y, scale, nullptr, &tilingData);
    op.Process();
  }
}

__aicore__ inline void RunInnerDynamicQuant(GM_ADDR x, GM_ADDR y, GM_ADDR scale, GM_ADDR tiling) {
  using XType = DTYPE_X;
  if (x == nullptr || y == nullptr || scale == nullptr) {
    return;
  }
  // Vendor-op tiling contract: REGISTER_TILING_DEFAULT marks the tiling struct
  // and GET_TILING_DATA is the wrapper-generated accessor reading the bytes the
  // host tiling .so wrote (layout identical on both sides).
  REGISTER_TILING_DEFAULT(idq_tiling_detail::DynamicQuantTilingData);
  GET_TILING_DATA(tilingData, tiling);
  if (GetBlockIdx() >= tilingData.coreNum) {
    return;
  }
  // Atlas 300I Duo (dav_m200) runs pure-vector kernels as unified AICore tasks.
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AICORE);
  DispatchDynamicQuant<XType>(x, y, scale, tilingData);
}

__aicore__ inline GM_ADDR PickArg(uint32_t index) {
  (void)index;
  return nullptr;
}

template <typename First, typename... Rest>
__aicore__ inline GM_ADDR PickArg(uint32_t index, First first, Rest... rest) {
  if (index == 0) {
    return static_cast<GM_ADDR>(first);
  }
  return PickArg(index - 1, rest...);
}

// CANN's generated wrapper calls the entry with x, smooth_scales, group_index,
// y, scale, workSpace and tiling; a parameter pack accepts that fixed call
// signature while keeping the entry's declared parameter count minimal.
template <typename... Args>
__global__ __aicore__ void inner_dynamic_quant(Args... args) {
  RunInnerDynamicQuant(PickArg(0, args...), PickArg(3, args...), PickArg(4, args...), PickArg(6, args...));
}
}  // namespace
