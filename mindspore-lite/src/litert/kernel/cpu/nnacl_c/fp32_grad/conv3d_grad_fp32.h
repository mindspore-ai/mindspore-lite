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

#ifndef SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_CONV3D_GRAD_FP32_H
#define SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_CONV3D_GRAD_FP32_H

#include <stddef.h>
#include "nnacl_c/op_base.h"

#ifdef __cplusplus
extern "C" {
#endif

/*
 * FP32 backward for Conv3D, mirroring the forward Conv3DBaseFp32 / Conv3DBaseFp32Ndhw
 * (nnacl_c/base/conv3d_base.c): naive direct conv, dilation = 1, group = 1.
 *
 * Forward:
 *   out[n][oc][od][oh][ow] = bias[oc] + sum_{c,kz,ky,kx} in[n][c][iz][iy][ix] * w[oc][c][kz][ky][kx]
 *   iz = od*sd - pads[0] + kz    iy = oh*sh - pads[1] + ky    ix = ow*sw - pads[2] + kx
 *   terms with an out-of-range input index are skipped (implicit zero padding)
 *
 * Backward:
 *   dX[n][c][iz][iy][ix] += dy[n][oc][od][oh][ow] * w[oc][c][kz][ky][kx]
 *   dW[oc][c][kz][ky][kx]  = sum_{n,od,oh,ow} dy[n][oc][od][oh][ow] * in[n][c][iz][iy][ix]
 *   dB[oc]                 = sum_{n,od,oh,ow} dy[n][oc][od][oh][ow]
 *
 * Layout (selected by format; the layouts only change element strides, the semantic index
 * order stays x:(n,c,d,h,w) / w:(oc,c,kd,kh,kw) / y:(n,oc,od,oh,ow)):
 *   format = 0  NCDHW  in[N,C,D,H,W]    w[OC,C,KD,KH,KW]   out[N,OC,OD,OH,OW]
 *   format = 1  NDHWC  in[N,D,H,W,C]    w[KD,KH,KW,IC,OC]  out[N,OD,OH,OW,OC]
 *
 * Parameters:
 *   in_shape / w_shape / out_shape  length 5 each, in the layout listed above
 *   strides                         length 3, [sd, sh, sw], each >= 1
 *   pads                            length 6, [d_beg, h_beg, w_beg, d_end, h_end, w_end], each >= 0
 *                                   (the forward only consumes the 3 begin values to locate
 *                                   inputs; the end values feed shape-consistency checks in
 *                                   the coder)
 *
 * Write contract (callers must obey):
 *   dX  the caller zeroes dx first; this kernel scatter-adds (one input position can be hit
 *       by several output positions).
 *   dW  this kernel gathers over the full (oc,c,kd,kh,kw) domain and assigns directly --
 *       every element is written exactly once, so no pre-zeroing is needed.
 *   dB  same, gathered over the full oc domain and assigned directly.
 *
 * Aliasing: dx/dw/db must not alias dy/x/w nor each other. dX is a read-modify-write, so
 * sharing memory with dy or w would corrupt it. The framework's gradient slot allocation
 * guarantees this precondition; it is not checked here.
 *
 * Static validity (shapes/attributes) is verified by TrainNodeCoder::Prepare() at conversion
 * time; this layer only does defensive parameter/dimension checks, not user-friendly
 * diagnostics. All entry points are stateless, allocate no heap memory and keep no state.
 */

/* dX: dx is pre-zeroed by the caller; this kernel accumulates. */
int Conv3DGradInputFp32(const float *dy, const float *w, float *dx, const int *in_shape, const int *w_shape,
                        const int *out_shape, const int *strides, const int *pads, int format);

/* dW: assigned over the full filter domain. */
int Conv3DGradFilterFp32(const float *dy, const float *x, float *dw, const int *in_shape, const int *w_shape,
                         const int *out_shape, const int *strides, const int *pads, int format);

/* dB: assigned over the full oc domain. */
int Conv3DGradBiasFp32(const float *dy, float *db, const int *out_shape, int format);

#ifdef __cplusplus
}
#endif

#endif  // SRC_LITERT_KERNEL_CPU_NNACL_C_FP32_GRAD_CONV3D_GRAD_FP32_H
