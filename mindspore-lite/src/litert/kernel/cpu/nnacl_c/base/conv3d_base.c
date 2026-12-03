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

#include "nnacl_c/base/conv3d_base.h"

static int Conv3DBaseCheckShapes(const int *in_shape, const int *w_shape, const int *out_shape) {
  if (in_shape[1] != w_shape[1]) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  if (out_shape[0] != in_shape[0] || out_shape[1] != w_shape[0]) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  return NNACL_OK;
}

int Conv3DBaseFp32(float *out, const float *in, const float *weight, const float *bias, const int *in_shape,
                   const int *w_shape, const int *out_shape, const int *strides, const int *pads) {
  if (out == NULL || in == NULL || weight == NULL || in_shape == NULL || w_shape == NULL || out_shape == NULL ||
      strides == NULL || pads == NULL) {
    return NNACL_NULL_PTR;
  }
  int ret = Conv3DBaseCheckShapes(in_shape, w_shape, out_shape);
  if (ret != NNACL_OK) {
    return ret;
  }
  int n = in_shape[0], c = in_shape[1], d = in_shape[2], h = in_shape[3], w = in_shape[4];
  int oc = w_shape[0], kd = w_shape[2], kh = w_shape[3], kw = w_shape[4];
  int od = out_shape[2], oh = out_shape[3], ow = out_shape[4];
  int sd = strides[0], sh = strides[1], sw = strides[2];
  for (int ni = 0; ni < n; ++ni) {
    const float *in_n = in + ni * c * d * h * w;
    float *out_n = out + ni * oc * od * oh * ow;
    for (int oci = 0; oci < oc; ++oci) {
      const float *w_oc = weight + oci * c * kd * kh * kw;
      float b = (bias != NULL) ? bias[oci] : 0.0f;
      for (int odi = 0; odi < od; ++odi) {
        for (int ohi = 0; ohi < oh; ++ohi) {
          for (int owi = 0; owi < ow; ++owi) {
            float acc = b;
            for (int ci = 0; ci < c; ++ci) {
              const float *in_c = in_n + ci * d * h * w;
              const float *w_c = w_oc + ci * kd * kh * kw;
              for (int kz = 0; kz < kd; ++kz) {
                int iz = odi * sd - pads[0] + kz;
                if (iz < 0 || iz >= d) {
                  continue;
                }
                for (int ky = 0; ky < kh; ++ky) {
                  int iy = ohi * sh - pads[1] + ky;
                  if (iy < 0 || iy >= h) {
                    continue;
                  }
                  for (int kx = 0; kx < kw; ++kx) {
                    int ix = owi * sw - pads[2] + kx;
                    if (ix < 0 || ix >= w) {
                      continue;
                    }
                    acc += in_c[(iz * h + iy) * w + ix] * w_c[(kz * kh + ky) * kw + kx];
                  }
                }
              }
            }
            out_n[((oci * od + odi) * oh + ohi) * ow + owi] = acc;
          }
        }
      }
    }
  }
  return NNACL_OK;
}

int Conv3DBaseInt8(int8_t *out, const int8_t *in, const int8_t *weight, const int32_t *bias, const int *in_shape,
                   const int *w_shape, const int *out_shape, const int *strides, const int *pads, float in_scale,
                   int in_zp, float w_scale, int w_zp, float out_scale, int out_zp) {
  if (out == NULL || in == NULL || weight == NULL || in_shape == NULL || w_shape == NULL || out_shape == NULL ||
      strides == NULL || pads == NULL) {
    return NNACL_NULL_PTR;
  }
  int ret = Conv3DBaseCheckShapes(in_shape, w_shape, out_shape);
  if (ret != NNACL_OK) {
    return ret;
  }
  int n = in_shape[0], c = in_shape[1], d = in_shape[2], h = in_shape[3], w = in_shape[4];
  int oc = w_shape[0], kd = w_shape[2], kh = w_shape[3], kw = w_shape[4];
  int od = out_shape[2], oh = out_shape[3], ow = out_shape[4];
  int sd = strides[0], sh = strides[1], sw = strides[2];
  float quant_multiplier = (in_scale * w_scale) / out_scale;
  for (int ni = 0; ni < n; ++ni) {
    const int8_t *in_n = in + ni * c * d * h * w;
    int8_t *out_n = out + ni * oc * od * oh * ow;
    for (int oci = 0; oci < oc; ++oci) {
      const int8_t *w_oc = weight + oci * c * kd * kh * kw;
      for (int odi = 0; odi < od; ++odi) {
        for (int ohi = 0; ohi < oh; ++ohi) {
          for (int owi = 0; owi < ow; ++owi) {
            float acc = 0.0f;
            for (int ci = 0; ci < c; ++ci) {
              const int8_t *in_c = in_n + ci * d * h * w;
              const int8_t *w_c = w_oc + ci * kd * kh * kw;
              for (int kz = 0; kz < kd; ++kz) {
                int iz = odi * sd - pads[0] + kz;
                if (iz < 0 || iz >= d) {
                  continue;
                }
                for (int ky = 0; ky < kh; ++ky) {
                  int iy = ohi * sh - pads[1] + ky;
                  if (iy < 0 || iy >= h) {
                    continue;
                  }
                  for (int kx = 0; kx < kw; ++kx) {
                    int ix = owi * sw - pads[2] + kx;
                    if (ix < 0 || ix >= w) {
                      continue;
                    }
                    float a = (float)(in_c[(iz * h + iy) * w + ix] - in_zp);
                    float k = (float)(w_c[(kz * kh + ky) * kw + kx] - w_zp);
                    acc += a * k;
                  }
                }
              }
            }
            // bias is quantized with in_scale * w_scale
            if (bias != NULL) {
              acc += (float)bias[oci];
            }
            int qv = (int)(acc * quant_multiplier + 0.5f) + out_zp;
            if (qv > 127) {
              qv = 127;
            }
            if (qv < -128) {
              qv = -128;
            }
            out_n[((oci * od + odi) * oh + ohi) * ow + owi] = (int8_t)qv;
          }
        }
      }
    }
  }
  return NNACL_OK;
}

int Conv3DBaseFp32Ndhw(float *out, const float *in, const float *weight, const float *bias, const int *in_shape,
                       const int *w_shape, const int *out_shape, const int *strides, const int *pads) {
  if (out == NULL || in == NULL || weight == NULL || in_shape == NULL || w_shape == NULL || out_shape == NULL ||
      strides == NULL || pads == NULL) {
    return NNACL_NULL_PTR;
  }
  if (in_shape[4] != w_shape[3] || out_shape[4] != w_shape[4]) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  int n = in_shape[0], d = in_shape[1], h = in_shape[2], w = in_shape[3], c = in_shape[4];
  int kd = w_shape[0], kh = w_shape[1], kw = w_shape[2], oc = w_shape[4];
  int od = out_shape[1], oh = out_shape[2], ow = out_shape[3];
  int sd = strides[0], sh = strides[1], sw = strides[2];
  for (int ni = 0; ni < n; ++ni) {
    const float *in_n = in + ni * d * h * w * c;
    float *out_n = out + ni * od * oh * ow * oc;
    for (int oci = 0; oci < oc; ++oci) {
      float b = (bias != NULL) ? bias[oci] : 0.0f;
      for (int odi = 0; odi < od; ++odi) {
        for (int ohi = 0; ohi < oh; ++ohi) {
          for (int owi = 0; owi < ow; ++owi) {
            float acc = b;
            for (int kz = 0; kz < kd; ++kz) {
              int iz = odi * sd - pads[0] + kz;
              if (iz < 0 || iz >= d) {
                continue;
              }
              for (int ky = 0; ky < kh; ++ky) {
                int iy = ohi * sh - pads[1] + ky;
                if (iy < 0 || iy >= h) {
                  continue;
                }
                for (int kx = 0; kx < kw; ++kx) {
                  int ix = owi * sw - pads[2] + kx;
                  if (ix < 0 || ix >= w) {
                    continue;
                  }
                  const float *in_ptr = in_n + ((iz * h + iy) * w + ix) * c;
                  const float *w_ptr = weight + ((kz * kh + ky) * kw + kx) * c * oc;
                  for (int ci = 0; ci < c; ++ci) {
                    acc += in_ptr[ci] * w_ptr[ci * oc + oci];
                  }
                }
              }
            }
            out_n[((odi * oh + ohi) * ow + owi) * oc + oci] = acc;
          }
        }
      }
    }
  }
  return NNACL_OK;
}

int Conv3DBaseInt8Ndhw(int8_t *out, const int8_t *in, const int8_t *weight, const int32_t *bias, const int *in_shape,
                       const int *w_shape, const int *out_shape, const int *strides, const int *pads, float in_scale,
                       int in_zp, float w_scale, int w_zp, float out_scale, int out_zp) {
  if (out == NULL || in == NULL || weight == NULL || in_shape == NULL || w_shape == NULL || out_shape == NULL ||
      strides == NULL || pads == NULL) {
    return NNACL_NULL_PTR;
  }
  if (in_shape[4] != w_shape[3] || out_shape[4] != w_shape[4]) {
    return NNACL_INPUT_TENSOR_ERROR;
  }
  int n = in_shape[0], d = in_shape[1], h = in_shape[2], w = in_shape[3], c = in_shape[4];
  int kd = w_shape[0], kh = w_shape[1], kw = w_shape[2], oc = w_shape[4];
  int od = out_shape[1], oh = out_shape[2], ow = out_shape[3];
  int sd = strides[0], sh = strides[1], sw = strides[2];
  float quant_multiplier = (in_scale * w_scale) / out_scale;
  for (int ni = 0; ni < n; ++ni) {
    const int8_t *in_n = in + ni * d * h * w * c;
    int8_t *out_n = out + ni * od * oh * ow * oc;
    for (int oci = 0; oci < oc; ++oci) {
      for (int odi = 0; odi < od; ++odi) {
        for (int ohi = 0; ohi < oh; ++ohi) {
          for (int owi = 0; owi < ow; ++owi) {
            float acc = 0.0f;
            for (int kz = 0; kz < kd; ++kz) {
              int iz = odi * sd - pads[0] + kz;
              if (iz < 0 || iz >= d) {
                continue;
              }
              for (int ky = 0; ky < kh; ++ky) {
                int iy = ohi * sh - pads[1] + ky;
                if (iy < 0 || iy >= h) {
                  continue;
                }
                for (int kx = 0; kx < kw; ++kx) {
                  int ix = owi * sw - pads[2] + kx;
                  if (ix < 0 || ix >= w) {
                    continue;
                  }
                  const int8_t *in_ptr = in_n + ((iz * h + iy) * w + ix) * c;
                  const int8_t *w_ptr = weight + ((kz * kh + ky) * kw + kx) * c * oc;
                  for (int ci = 0; ci < c; ++ci) {
                    float a = (float)(in_ptr[ci] - in_zp);
                    float k = (float)(w_ptr[ci * oc + oci] - w_zp);
                    acc += a * k;
                  }
                }
              }
            }
            if (bias != NULL) {
              acc += (float)bias[oci];
            }
            int qv = (int)(acc * quant_multiplier + 0.5f) + out_zp;
            if (qv > 127) {
              qv = 127;
            }
            if (qv < -128) {
              qv = -128;
            }
            out_n[((odi * oh + ohi) * ow + owi) * oc + oci] = (int8_t)qv;
          }
        }
      }
    }
  }
  return NNACL_OK;
}
