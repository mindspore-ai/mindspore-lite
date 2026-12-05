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

#ifndef NNACL_BASE_CONV3D_BASE_H_
#define NNACL_BASE_CONV3D_BASE_H_

#include "nnacl_c/op_base.h"
#include "nnacl_c/errorcode.h"

#ifdef __cplusplus
extern "C" {
#endif

// TFLite NDHWC variants. in_shape: [N,D,H,W,C], w_shape: [KD,KH,KW,IC,OC],
// out_shape: [N,OD,OH,OW,OC].
int Conv3DBaseFp32Ndhw(float *out, const float *in, const float *weight, const float *bias, const int *in_shape,
                       const int *w_shape, const int *out_shape, const int *strides, const int *pads);
int Conv3DBaseInt8Ndhw(int8_t *out, const int8_t *in, const int8_t *weight, const int32_t *bias, const int *in_shape,
                       const int *w_shape, const int *out_shape, const int *strides, const int *pads, float in_scale,
                       int in_zp, float w_scale, int w_zp, float out_scale, int out_zp);

// Naive direct Conv3D, NCDHW layout, dilation=1, group=1.
// in_shape: [N, C, D, H, W], w_shape: [OC, C, KD, KH, KW], out_shape: [N, OC, OD, OH, OW]
// strides: [sd, sh, sw], pads: [d_begin, h_begin, w_begin, d_end, h_end, w_end]
// bias may be NULL (treated as 0).
int Conv3DBaseFp32(float *out, const float *in, const float *weight, const float *bias, const int *in_shape,
                   const int *w_shape, const int *out_shape, const int *strides, const int *pads);

// Int8 quantized version: activations/weights int8, bias int32, fp32 accumulate, requantized output.
// real(v) = (v - zp) * scale
int Conv3DBaseInt8(int8_t *out, const int8_t *in, const int8_t *weight, const int32_t *bias, const int *in_shape,
                   const int *w_shape, const int *out_shape, const int *strides, const int *pads, float in_scale,
                   int in_zp, float w_scale, int w_zp, float out_scale, int out_zp);

#ifdef __cplusplus
}
#endif

#endif  // NNACL_BASE_CONV3D_BASE_H_
