/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#ifndef NNACL_FP32_GRAD_POOLING_GRAD_H_
#define NNACL_FP32_GRAD_POOLING_GRAD_H_

#include "nnacl_c/fp32/pooling_fp32.h"
#include "nnacl_c/kernel/pooling.h"

#ifdef __cplusplus
extern "C" {
#endif
void AvgPoolingGrad(const float *input_ptr, float *output_ptr, int count, const PoolingParameter *pooling_param,
                    const PoolingComputeParam *pooling_args);
void MaxPoolingGrad(const float *input_ptr, const float *dy_ptr, float *output_ptr, int output_batch,
                    const PoolingParameter *pooling_param, const PoolingComputeParam *pooling_args);
// Fused-ReLU variant: relu_out_ptr is the forward output (same layout as dy);
// contributions are kept only where relu_out_ptr > 0, i.e. the pooled max was
// positive. output_ptr must still be zero-initialized by the caller.
void MaxPoolingGradWithRelu(const float *input_ptr, const float *dy_ptr, const float *relu_out_ptr, float *output_ptr,
                            int output_batch, const PoolingParameter *pooling_param,
                            const PoolingComputeParam *pooling_args);
#ifdef __cplusplus
}
#endif

#endif  // NNACL_FP32_GRAD_POOLING_GRAD_H_
