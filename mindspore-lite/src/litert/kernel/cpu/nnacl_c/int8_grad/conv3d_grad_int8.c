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
#include "nnacl_c/int8_grad/conv3d_grad_int8.h"

#include <string.h>

#include "nnacl_c/errorcode.h"

typedef struct {
  int n, ic, oc;
  int d, h, w;
  int kd, kh, kw;
  int od, oh, ow;
  int sd, sh, sw;
  int pd, ph, pw;
  int xs[5];
  int ws[5];
  int ys[5];
} Conv3DInt8GradShape;

static int Conv3DInt8GradAllPositive(const int *v, int len) {
  for (int i = 0; i < len; ++i) {
    if (v[i] <= 0) {
      return 0;
    }
  }
  return 1;
}

/* Same normalization as fp32_grad/conv3d_grad_fp32.c: both layouts collapse onto one
 * semantic index order (n, c, d, h, w) / (oc, c, kd, kh, kw) / (n, oc, od, oh, ow). */
static int Conv3DInt8GradShapeInit(Conv3DInt8GradShape *s, const int *in_shape, const int *w_shape,
                                   const int *out_shape, const int *strides, const int *pads, int format) {
  if (s == NULL || in_shape == NULL || w_shape == NULL || out_shape == NULL || strides == NULL || pads == NULL) {
    return NNACL_NULL_PTR;
  }
  if (format != 0 && format != 1) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  if (!Conv3DInt8GradAllPositive(in_shape, 5) || !Conv3DInt8GradAllPositive(w_shape, 5) ||
      !Conv3DInt8GradAllPositive(out_shape, 5) || !Conv3DInt8GradAllPositive(strides, 3)) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  for (int i = 0; i < 6; ++i) {
    if (pads[i] < 0) {
      return NNACL_INPUT_TENSOR_ERROR;
    }
  }

  s->n = in_shape[0];
  s->sd = strides[0];
  s->sh = strides[1];
  s->sw = strides[2];
  s->pd = pads[0];
  s->ph = pads[1];
  s->pw = pads[2];

  if (format == 0) {
    /* NCDHW: in[N,C,D,H,W]  w[OC,C,KD,KH,KW]  out[N,OC,OD,OH,OW] */
    if (in_shape[1] != w_shape[1] || out_shape[0] != in_shape[0] || out_shape[1] != w_shape[0]) {
      return NNACL_INPUT_TENSOR_ERROR;
    }
    s->ic = in_shape[1];
    s->d = in_shape[2];
    s->h = in_shape[3];
    s->w = in_shape[4];
    s->oc = w_shape[0];
    s->kd = w_shape[2];
    s->kh = w_shape[3];
    s->kw = w_shape[4];
    s->od = out_shape[2];
    s->oh = out_shape[3];
    s->ow = out_shape[4];

    s->xs[0] = s->ic * s->d * s->h * s->w;
    s->xs[1] = s->d * s->h * s->w;
    s->xs[2] = s->h * s->w;
    s->xs[3] = s->w;
    s->xs[4] = 1;

    s->ws[0] = s->ic * s->kd * s->kh * s->kw;
    s->ws[1] = s->kd * s->kh * s->kw;
    s->ws[2] = s->kh * s->kw;
    s->ws[3] = s->kw;
    s->ws[4] = 1;

    s->ys[0] = s->oc * s->od * s->oh * s->ow;
    s->ys[1] = s->od * s->oh * s->ow;
    s->ys[2] = s->oh * s->ow;
    s->ys[3] = s->ow;
    s->ys[4] = 1;
  } else {
    /* NDHWC: in[N,D,H,W,C]  w[KD,KH,KW,IC,OC]  out[N,OD,OH,OW,OC] */
    if (in_shape[4] != w_shape[3] || out_shape[4] != w_shape[4] || out_shape[0] != in_shape[0]) {
      return NNACL_INPUT_TENSOR_ERROR;
    }
    s->ic = in_shape[4];
    s->d = in_shape[1];
    s->h = in_shape[2];
    s->w = in_shape[3];
    s->kd = w_shape[0];
    s->kh = w_shape[1];
    s->kw = w_shape[2];
    s->oc = w_shape[4];
    s->od = out_shape[1];
    s->oh = out_shape[2];
    s->ow = out_shape[3];

    s->xs[0] = s->d * s->h * s->w * s->ic;
    s->xs[1] = 1;
    s->xs[2] = s->h * s->w * s->ic;
    s->xs[3] = s->w * s->ic;
    s->xs[4] = s->ic;

    s->ws[0] = 1;
    s->ws[1] = s->oc;
    s->ws[2] = s->kh * s->kw * s->ic * s->oc;
    s->ws[3] = s->kw * s->ic * s->oc;
    s->ws[4] = s->ic * s->oc;

    s->ys[0] = s->od * s->oh * s->ow * s->oc;
    s->ys[1] = 1;
    s->ys[2] = s->oh * s->ow * s->oc;
    s->ys[3] = s->ow * s->oc;
    s->ys[4] = s->oc;
  }
  return NNACL_OK;
}

void Conv3DGradInt8(const float *dy, const int8_t *input, const int8_t *weight, const int *in_shape, const int *w_shape,
                    const int *out_shape, const int *strides, const int *pads, int format, float effective_scale,
                    int input_zero_point, int weight_zero_point, float *dx, float *dw, float *db) {
  if (dy == NULL || input == NULL || weight == NULL) {
    return;
  }
  Conv3DInt8GradShape s;
  if (Conv3DInt8GradShapeInit(&s, in_shape, w_shape, out_shape, strides, pads, format) != NNACL_OK) {
    return;
  }
  const int input_elements = s.n * s.ic * s.d * s.h * s.w;
  const int weight_elements = s.oc * s.ic * s.kd * s.kh * s.kw;
  if (dx != NULL) {
    for (int i = 0; i < input_elements; ++i) {
      dx[i] = 0.0f;
    }
  }
  if (dw != NULL) {
    for (int i = 0; i < weight_elements; ++i) {
      dw[i] = 0.0f;
    }
  }
  if (db != NULL) {
    for (int i = 0; i < s.oc; ++i) {
      db[i] = 0.0f;
    }
  }
  /* Accumulation order (n -> od -> oh -> ow -> oc -> kd -> kh -> kw -> c) is part of the
   * bit-level contract with the reference simulator: float adds are not associative. */
  for (int ni = 0; ni < s.n; ++ni) {
    for (int odi = 0; odi < s.od; ++odi) {
      for (int ohi = 0; ohi < s.oh; ++ohi) {
        for (int owi = 0; owi < s.ow; ++owi) {
          for (int oci = 0; oci < s.oc; ++oci) {
            const int y_index = ni * s.ys[0] + oci * s.ys[1] + odi * s.ys[2] + ohi * s.ys[3] + owi * s.ys[4];
            const float dacc = dy[y_index] * effective_scale;
            if (db != NULL) {
              db[oci] += dacc;
            }
            for (int kz = 0; kz < s.kd; ++kz) {
              const int iz = odi * s.sd - s.pd + kz;
              if (iz < 0 || iz >= s.d) {
                continue;
              }
              for (int ky = 0; ky < s.kh; ++ky) {
                const int iy = ohi * s.sh - s.ph + ky;
                if (iy < 0 || iy >= s.h) {
                  continue;
                }
                for (int kx = 0; kx < s.kw; ++kx) {
                  const int ix = owi * s.sw - s.pw + kx;
                  if (ix < 0 || ix >= s.w) {
                    continue;
                  }
                  for (int ci = 0; ci < s.ic; ++ci) {
                    const int x_index = ni * s.xs[0] + ci * s.xs[1] + iz * s.xs[2] + iy * s.xs[3] + ix * s.xs[4];
                    const int w_index = oci * s.ws[0] + ci * s.ws[1] + kz * s.ws[2] + ky * s.ws[3] + kx * s.ws[4];
                    if (dw != NULL) {
                      dw[w_index] += dacc * (float)((int)input[x_index] - input_zero_point);
                    }
                    if (dx != NULL) {
                      dx[x_index] += dacc * (float)((int)weight[w_index] - weight_zero_point);
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}
