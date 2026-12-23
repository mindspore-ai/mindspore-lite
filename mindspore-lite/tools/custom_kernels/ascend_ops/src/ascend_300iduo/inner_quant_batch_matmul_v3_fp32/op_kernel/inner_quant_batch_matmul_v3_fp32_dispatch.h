/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License file in the root of the software repository for the full text of the License.
 */

/*!
 * \file inner_quant_batch_matmul_v3_fp32_dispatch.h
 * \brief Kernel dispatch for InnerQuantBatchMatmulV3Fp32 (fp32 y): the
 * tiling-driven body specialized on the fp32 epilogue (OUT_TYPE = float).
 */
#ifndef INNER_QUANT_BATCH_MATMUL_V3_FP32_DISPATCH_H
#define INNER_QUANT_BATCH_MATMUL_V3_FP32_DISPATCH_H

// Include order mirrors the built-in quant_batch_matmul_v3.cpp (kernel_
// operator.h at its line 30, BEFORE arch20/..._pertoken_arch20.h at 34).
// The arch20 header's template params use CubeFormat, which the built-in
// resolved from its atcos -I build environment; the CANN tikcfw
// kernel_operator.h chain does NOT define it, so the arch header vendors
// the enum verbatim from CANN's adv_api/matmul/matmul_config.h via
// inner_quant_batch_matmul_v3_fp32_cube_format.h.
#include <kernel_operator.h>
#include "./inner_quant_batch_matmul_v3_fp32_pertoken_arch20.h"

namespace iqbmm_fp32_detail {
// Port formats are fixed by the op def; kept file-local.
constexpr PpMatMulNS::CubeFormat FORMAT_X1_NZ = PpMatMulNS::CubeFormat::NZ;
constexpr PpMatMulNS::CubeFormat FORMAT_X2_NZ = PpMatMulNS::CubeFormat::NZ;
constexpr PpMatMulNS::CubeFormat FORMAT_Y_NZ = PpMatMulNS::CubeFormat::NZ;
// ge::DataType and AscendC::DataType both assign DT_FLOAT = 0 (DT_INT32 = 3).
constexpr uint32_t kBiasDtypeFloat = 0;

// GM inputs of the vendored arch20 kernel, in its Init() order.
struct QmmPertokenInputs {
  GM_ADDR x1;
  GM_ADDR x2;
  GM_ADDR bias;
  GM_ADDR scale;
  GM_ADDR pertokenScale;
  GM_ADDR y;
};

// Instantiate and run the vendored arch20 per-token kernel for one format/bias
// combination (same dispatch the built-in's INVOKE macro performs).
template <uint32_t Swizzle, bool BiasFlag, typename BiasType>
__aicore__ inline void RunPertokenArch20(
  const QmmPertokenInputs &in, const iqbmm_fp32_tiling_detail::QuantMatmulPertokenTilingDataArch20 &tilingData) {
  PpMatMulNS::InnerQuantBatchMatmulV3Fp32PertokenArch20<Swizzle, BiasFlag, FORMAT_X1_NZ, FORMAT_X2_NZ, FORMAT_Y_NZ,
                                                        int8_t, float, BiasType, float>
    op;
  op.Init(in.x1, in.x2, in.bias, in.scale, in.pertokenScale, in.y, &tilingData);
  op.Process();
}

// Same runtime dispatch as the built-in INVOKE_QUANT_BATCH_MATMUL_PERTOKEN_
// ARCH20_IMPL: six template instantiations selected by tiling fields
// (swizzleDirect x withBias x biasDtype). Formats/dtypes are fixed by the op
// def (NZ/NZ/NZ, int8 x int8, fp32 descale), so the format templates are
// constants here. The output width is compile-time specialized to fp32, so the
// binary contains only the fp32 epilogue.
__aicore__ inline void InnerQuantBatchMatmulV3Fp32Dispatch(
  const QmmPertokenInputs &in, const iqbmm_fp32_tiling_detail::QuantMatmulPertokenTilingDataArch20 &tilingData) {
  const bool isFp32Bias = (tilingData.biasDtype == kBiasDtypeFloat);
  if (tilingData.swizzleDirect == 0 && !tilingData.withBias) {
    RunPertokenArch20<0, false, int32_t>(in, tilingData);
  } else if (tilingData.swizzleDirect == 0 && tilingData.withBias && isFp32Bias) {
    RunPertokenArch20<0, true, float>(in, tilingData);
  } else if (tilingData.swizzleDirect == 0 && tilingData.withBias) {
    RunPertokenArch20<0, true, int32_t>(in, tilingData);
  } else if (tilingData.swizzleDirect == 1 && !tilingData.withBias) {
    RunPertokenArch20<1, false, int32_t>(in, tilingData);
  } else if (tilingData.swizzleDirect == 1 && tilingData.withBias && isFp32Bias) {
    RunPertokenArch20<1, true, float>(in, tilingData);
  } else if (tilingData.swizzleDirect == 1 && tilingData.withBias) {
    RunPertokenArch20<1, true, int32_t>(in, tilingData);
  }
}
}  // namespace iqbmm_fp32_detail

#endif  // INNER_QUANT_BATCH_MATMUL_V3_FP32_DISPATCH_H
