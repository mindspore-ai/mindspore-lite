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

#include "nnacl_c/fp32_grad/conv3d_grad_fp32.h"
#include <stdint.h>
#include "nnacl_c/errorcode.h"

/*
 * Normalizes both layouts into one element-stride table. The semantic index order is fixed:
 *   x:(n,c,d,h,w)   w:(oc,c,kd,kh,kw)   y:(n,oc,od,oh,ow)
 * A layout only changes the stride of each semantic dimension, so the three kernels below
 * share one set of index formulas with no per-format branching inside the loops.
 */
typedef struct Conv3DGradShape {
  int n, ic, oc;
  int d, h, w;
  int kd, kh, kw;
  int od, oh, ow;
  int sd, sh, sw;
  int pd, ph, pw;
  int xs[5];
  int ws[5];
  int ys[5];
} Conv3DGradShape;

static int Conv3DGradAllPositive(const int *v, int len) {
  for (int i = 0; i < len; ++i) {
    if (v[i] <= 0) {
      return 0;
    }
  }
  return 1;
}

/* Forward x/w index formulas: iz = od*sd - pads[0] + kz (likewise for H/W); out-of-range
 * terms are skipped. */
static int Conv3DGradBuffersValid(const float *dy, const float *input, const float *output) {
  return dy != NULL && input != NULL && output != NULL;
}

static int Conv3DGradValidDims(const int *in_shape, const int *w_shape, const int *out_shape, const int *strides) {
  return Conv3DGradAllPositive(in_shape, 5) && Conv3DGradAllPositive(w_shape, 5) &&
         Conv3DGradAllPositive(out_shape, 5) && Conv3DGradAllPositive(strides, 3);
}
static int Conv3DGradShapeInit(Conv3DGradShape *s, const int *in_shape, const int *w_shape, const int *out_shape,
                               const int *strides, const int *pads, int format) {
  if (s == NULL || in_shape == NULL || w_shape == NULL || out_shape == NULL || strides == NULL || pads == NULL) {
    return NNACL_NULL_PTR;
  }
  if (format != 0 && format != 1) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  if (!Conv3DGradValidDims(in_shape, w_shape, out_shape, strides)) {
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
    if (in_shape[1] != w_shape[1]) {
      return NNACL_INPUT_TENSOR_ERROR;
    }
    if (out_shape[0] != in_shape[0] || out_shape[1] != w_shape[0]) {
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

    s->xs[0] = s->ic * s->d * s->h * s->w; /* n */
    s->xs[1] = s->d * s->h * s->w;         /* c */
    s->xs[2] = s->h * s->w;                /* d */
    s->xs[3] = s->w;                       /* h */
    s->xs[4] = 1;                          /* w */

    s->ws[0] = s->ic * s->kd * s->kh * s->kw; /* oc */
    s->ws[1] = s->kd * s->kh * s->kw;         /* c  */
    s->ws[2] = s->kh * s->kw;                 /* kd */
    s->ws[3] = s->kw;                         /* kh */
    s->ws[4] = 1;                             /* kw */

    s->ys[0] = s->oc * s->od * s->oh * s->ow; /* n  */
    s->ys[1] = s->od * s->oh * s->ow;         /* oc */
    s->ys[2] = s->oh * s->ow;                 /* od */
    s->ys[3] = s->ow;                         /* oh */
    s->ys[4] = 1;                             /* ow */
  } else {
    /* NDHWC: in[N,D,H,W,C]  w[KD,KH,KW,IC,OC]  out[N,OD,OH,OW,OC] */
    if (in_shape[4] != w_shape[3] || out_shape[4] != w_shape[4]) {
      return NNACL_INPUT_TENSOR_ERROR;
    }
    if (out_shape[0] != in_shape[0]) {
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

    s->xs[0] = s->d * s->h * s->w * s->ic; /* n */
    s->xs[1] = 1;                          /* c */
    s->xs[2] = s->h * s->w * s->ic;        /* d */
    s->xs[3] = s->w * s->ic;               /* h */
    s->xs[4] = s->ic;                      /* w */

    s->ws[0] = 1;                             /* oc */
    s->ws[1] = s->oc;                         /* c  */
    s->ws[2] = s->kh * s->kw * s->ic * s->oc; /* kd */
    s->ws[3] = s->kw * s->ic * s->oc;         /* kh */
    s->ws[4] = s->ic * s->oc;                 /* kw */

    s->ys[0] = s->od * s->oh * s->ow * s->oc; /* n  */
    s->ys[1] = 1;                             /* oc */
    s->ys[2] = s->oh * s->ow * s->oc;         /* od */
    s->ys[3] = s->ow * s->oc;                 /* oh */
    s->ys[4] = s->oc;                         /* ow */
  }
  return NNACL_OK;
}

int Conv3DGradInputFp32(const float *dy, const float *w, float *dx, const int *in_shape, const int *w_shape,
                        const int *out_shape, const int *strides, const int *pads, int format) {
  if (!Conv3DGradBuffersValid(dy, w, dx)) {
    return NNACL_NULL_PTR;
  }
  Conv3DGradShape s;
  int ret = Conv3DGradShapeInit(&s, in_shape, w_shape, out_shape, strides, pads, format);
  if (ret != NNACL_OK) {
    return ret;
  }

  /* scatter-add: dx is pre-zeroed by the caller; accumulate into each hit input position. */
  for (int ni = 0; ni < s.n; ++ni) {
    const int64_t x_n = (int64_t)ni * s.xs[0];
    for (int odi = 0; odi < s.od; ++odi) {
      for (int ohi = 0; ohi < s.oh; ++ohi) {
        for (int owi = 0; owi < s.ow; ++owi) {
          const int64_t y_base =
            (int64_t)ni * s.ys[0] + (int64_t)odi * s.ys[2] + (int64_t)ohi * s.ys[3] + (int64_t)owi * s.ys[4];
          for (int kzi = 0; kzi < s.kd; ++kzi) {
            const int iz = odi * s.sd - s.pd + kzi;
            if (iz < 0 || iz >= s.d) {
              continue;
            }
            for (int kyi = 0; kyi < s.kh; ++kyi) {
              const int iy = ohi * s.sh - s.ph + kyi;
              if (iy < 0 || iy >= s.h) {
                continue;
              }
              for (int kxi = 0; kxi < s.kw; ++kxi) {
                const int ix = owi * s.sw - s.pw + kxi;
                if (ix < 0 || ix >= s.w) {
                  continue;
                }
                const int64_t x_spatial = (int64_t)iz * s.xs[2] + (int64_t)iy * s.xs[3] + (int64_t)ix * s.xs[4];
                const int64_t w_tap = (int64_t)kzi * s.ws[2] + (int64_t)kyi * s.ws[3] + (int64_t)kxi * s.ws[4];
                for (int oci = 0; oci < s.oc; ++oci) {
                  const float dy_val = dy[y_base + (int64_t)oci * s.ys[1]];
                  const int64_t w_oc = (int64_t)oci * s.ws[0] + w_tap;
                  for (int ci = 0; ci < s.ic; ++ci) {
                    dx[x_n + (int64_t)ci * s.xs[1] + x_spatial] += dy_val * w[w_oc + (int64_t)ci * s.ws[1]];
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return NNACL_OK;
}

int Conv3DGradFilterFp32(const float *dy, const float *x, float *dw, const int *in_shape, const int *w_shape,
                         const int *out_shape, const int *strides, const int *pads, int format) {
  if (!Conv3DGradBuffersValid(dy, x, dw)) {
    return NNACL_NULL_PTR;
  }
  Conv3DGradShape s;
  int ret = Conv3DGradShapeInit(&s, in_shape, w_shape, out_shape, strides, pads, format);
  if (ret != NNACL_OK) {
    return ret;
  }

  /* gather: every (oc,c,kz,ky,kx) is written exactly once, so assign directly; the caller
   * does not need to pre-zero. */
  for (int oci = 0; oci < s.oc; ++oci) {
    for (int ci = 0; ci < s.ic; ++ci) {
      for (int kzi = 0; kzi < s.kd; ++kzi) {
        for (int kyi = 0; kyi < s.kh; ++kyi) {
          for (int kxi = 0; kxi < s.kw; ++kxi) {
            float sum = 0.0f;
            for (int ni = 0; ni < s.n; ++ni) {
              const int64_t x_n = (int64_t)ni * s.xs[0];
              const int64_t y_n = (int64_t)ni * s.ys[0];
              for (int odi = 0; odi < s.od; ++odi) {
                const int iz = odi * s.sd - s.pd + kzi;
                if (iz < 0 || iz >= s.d) {
                  continue;
                }
                for (int ohi = 0; ohi < s.oh; ++ohi) {
                  const int iy = ohi * s.sh - s.ph + kyi;
                  if (iy < 0 || iy >= s.h) {
                    continue;
                  }
                  for (int owi = 0; owi < s.ow; ++owi) {
                    const int ix = owi * s.sw - s.pw + kxi;
                    if (ix < 0 || ix >= s.w) {
                      continue;
                    }
                    const int64_t y_idx = y_n + (int64_t)oci * s.ys[1] + (int64_t)odi * s.ys[2] +
                                          (int64_t)ohi * s.ys[3] + (int64_t)owi * s.ys[4];
                    const int64_t x_idx = x_n + (int64_t)ci * s.xs[1] + (int64_t)iz * s.xs[2] + (int64_t)iy * s.xs[3] +
                                          (int64_t)ix * s.xs[4];
                    sum += dy[y_idx] * x[x_idx];
                  }
                }
              }
            }
            dw[(int64_t)oci * s.ws[0] + (int64_t)ci * s.ws[1] + (int64_t)kzi * s.ws[2] + (int64_t)kyi * s.ws[3] +
               (int64_t)kxi * s.ws[4]] = sum;
          }
        }
      }
    }
  }
  return NNACL_OK;
}

int Conv3DGradBiasFp32(const float *dy, float *db, const int *out_shape, int format) {
  if (dy == NULL || db == NULL || out_shape == NULL) {
    return NNACL_NULL_PTR;
  }
  if (format != 0 && format != 1) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  if (!Conv3DGradAllPositive(out_shape, 5)) {
    return NNACL_INPUT_TENSOR_ERROR;
  }

  int n, oc, od, oh, ow;
  int64_t ys[5]; /* semantic order (n,oc,od,oh,ow) */
  if (format == 0) {
    /* out[N,OC,OD,OH,OW] */
    n = out_shape[0];
    oc = out_shape[1];
    od = out_shape[2];
    oh = out_shape[3];
    ow = out_shape[4];
    ys[0] = (int64_t)oc * od * oh * ow;
    ys[1] = (int64_t)od * oh * ow;
    ys[2] = (int64_t)oh * ow;
    ys[3] = ow;
    ys[4] = 1;
  } else {
    /* out[N,OD,OH,OW,OC] */
    n = out_shape[0];
    od = out_shape[1];
    oh = out_shape[2];
    ow = out_shape[3];
    oc = out_shape[4];
    ys[0] = (int64_t)od * oh * ow * oc;
    ys[1] = 1;
    ys[2] = (int64_t)oh * ow * oc;
    ys[3] = (int64_t)ow * oc;
    ys[4] = oc;
  }

  /* gather: every oc is written exactly once. */
  for (int oci = 0; oci < oc; ++oci) {
    float sum = 0.0f;
    for (int ni = 0; ni < n; ++ni) {
      for (int odi = 0; odi < od; ++odi) {
        for (int ohi = 0; ohi < oh; ++ohi) {
          for (int owi = 0; owi < ow; ++owi) {
            sum += dy[(int64_t)ni * ys[0] + (int64_t)oci * ys[1] + (int64_t)odi * ys[2] + (int64_t)ohi * ys[3] +
                      (int64_t)owi * ys[4]];
          }
        }
      }
    }
    db[oci] = sum;
  }
  return NNACL_OK;
}
