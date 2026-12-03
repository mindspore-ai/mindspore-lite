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

#ifndef NNACL_FP32_SCATTER_ND_UPDATE_FP32_H_
#define NNACL_FP32_SCATTER_ND_UPDATE_FP32_H_

#include <stdint.h>
#include "nnacl_c/errorcode.h"

#ifdef __cplusplus
extern "C" {
#endif

int ScatterNDUpdateFp32Int32(const float *data, const int32_t *indices, const float *updates, float *output,
                             const int *data_shape, int data_rank, const int *indices_shape, int indices_rank,
                             const int *updates_shape, int updates_rank);
int ScatterNDUpdateFp32Int64(const float *data, const int64_t *indices, const float *updates, float *output,
                             const int *data_shape, int data_rank, const int *indices_shape, int indices_rank,
                             const int *updates_shape, int updates_rank);

#ifdef __cplusplus
}
#endif

#endif  // NNACL_FP32_SCATTER_ND_UPDATE_FP32_H_
