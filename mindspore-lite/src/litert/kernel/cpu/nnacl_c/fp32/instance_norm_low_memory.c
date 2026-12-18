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

#include <math.h>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/instance_norm_fp32.h"

// Baked-shape LowMemory variants, isolated in their own translation unit so
// linking them does not drag in the SIMD InstanceNorm/NC4HW4 kernels from
// instance_norm_fp32.o.

// Shared body for uint8 / int32 baked-shape variants.
#define INSTNORM_LOWMEMORY_IMPL(FUNC, TYPE)                                                                       \
  int FUNC(const float *src_data, float *dst_data, const float *gamma_data, const float *beta_data, TYPE param) { \
    const int inner = param.inner_size_;                                                                          \
    const float inv_inner = 1.0f / (float)inner;                                                                  \
    const int plane = param.channel_ * inner;                                                                     \
    for (int b = 0; b < param.batch_; b++) {                                                                      \
      const float *src_b = src_data + b * plane;                                                                  \
      float *dst_b = dst_data + b * plane;                                                                        \
      for (int ch = 0; ch < param.channel_; ch++) {                                                               \
        const float *src = src_b + ch;                                                                            \
        float *dst = dst_b + ch;                                                                                  \
        float mean = 0.0f;                                                                                        \
        float squ_m = 0.0f;                                                                                       \
        for (int index = 0; index < inner; index++) {                                                             \
          mean += src[index * param.channel_];                                                                    \
          squ_m += src[index * param.channel_] * src[index * param.channel_];                                     \
        }                                                                                                         \
        mean *= inv_inner;                                                                                        \
        squ_m *= inv_inner;                                                                                       \
        const float deno = gamma_data[ch] / sqrtf(squ_m - mean * mean + param.epsilon_);                          \
        const float beta = beta_data[ch];                                                                         \
        for (int index = 0; index < inner; index++) {                                                             \
          dst[index * param.channel_] = (src[index * param.channel_] - mean) * deno + beta;                       \
        }                                                                                                         \
      }                                                                                                           \
    }                                                                                                             \
    return NNACL_OK;                                                                                              \
  }

INSTNORM_LOWMEMORY_IMPL(InstanceNormLowMemory, InstanceNormInferParameter)
INSTNORM_LOWMEMORY_IMPL(InstanceNormLowMemory32, InstanceNormInferParameter32)
