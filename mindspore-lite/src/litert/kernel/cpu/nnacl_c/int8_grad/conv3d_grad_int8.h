/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#ifndef NNACL_C_INT8_GRAD_CONV3D_GRAD_INT8_H_
#define NNACL_C_INT8_GRAD_CONV3D_GRAD_INT8_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* QAS (qas_int8) Conv3D backward in the quantized domain, mirroring Conv2DGradInt8:
 * dy is the FP32 gradient in this node's own output tick units; effective_scale =
 * s_in * s_w / s_out converts it to accumulator scale (dacc = dy * effective_scale).
 *   db[oc]           += dacc
 *   dw[..oc..]       += dacc * (x_q - input_zero_point)
 *   dx[..x layout..] += dacc * (w_q - weight_zero_point)   (per-tensor weight quant)
 * Index formulas follow Conv3DBaseInt8 exactly (begin pads only, out-of-range skipped):
 *   iz = od*sd - pads[0] + kz   (likewise H/W with pads[1]/pads[2])
 * dx/dw/db are zeroed here when non-NULL; each may be NULL independently. format 0 is
 * NCDHW (w [OC,C,KD,KH,KW]) and 1 is NDHWC (w [KD,KH,KW,IC,OC]); grads match each
 * tensor's storage layout, no transposes. */
void Conv3DGradInt8(const float *dy, const int8_t *input, const int8_t *weight, const int *in_shape, const int *w_shape,
                    const int *out_shape, const int *strides, const int *pads, int format, float effective_scale,
                    int input_zero_point, int weight_zero_point, float *dx, float *dw, float *db);

#ifdef __cplusplus
}
#endif
#endif  // NNACL_C_INT8_GRAD_CONV3D_GRAD_INT8_H_
