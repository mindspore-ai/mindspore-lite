/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License file in the root of the software repository for the full text of the License.
 */

// InnerQuantBatchMatmulV3Fp32 kernel entry (Atlas 300I Duo / Ascend310P3,
// dav-m200 aicore 200), fp32 y (quant_dtype=0).
//
// Writes the dequantized fp32 workspace straight to GM without the final
// Cast<half>; the tiling-driven dispatch body is in
// inner_quant_batch_matmul_v3_fp32_dispatch.h.
#include "./inner_quant_batch_matmul_v3_fp32_dispatch.h"

namespace {
__aicore__ inline bool HasUserWorkspace(GM_ADDR workSpace) {
  if (workSpace == nullptr) {
    return false;
  }
  return AscendC::GetUserWorkspace(workSpace) != nullptr;
}

__aicore__ inline void DispatchFp32(const iqbmm_fp32_detail::QmmPertokenInputs &inputs, GM_ADDR tiling) {
  // Vendor-op tiling contract (REGISTER_TILING_DEFAULT + GET_TILING_DATA).
  REGISTER_TILING_DEFAULT(iqbmm_fp32_tiling_detail::QuantMatmulPertokenTilingDataArch20);
  GET_TILING_DATA(tilingData, tiling);
  iqbmm_fp32_detail::InnerQuantBatchMatmulV3Fp32Dispatch(inputs, tilingData);
}

// #lizard forgives
extern "C" __global__ __aicore__ void inner_quant_batch_matmul_v3_fp32(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale,
                                                                       GM_ADDR offset, GM_ADDR bias,
                                                                       GM_ADDR pertokenScale, GM_ADDR y,
                                                                       GM_ADDR workSpace, GM_ADDR tiling) {
  if (!HasUserWorkspace(workSpace)) {
    return;
  }
  (void)offset;
  const iqbmm_fp32_detail::QmmPertokenInputs inputs{x1, x2, bias, scale, pertokenScale, y};
  DispatchFp32(inputs, tiling);
}
}  // namespace
