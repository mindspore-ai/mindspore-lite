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

#ifndef NNACL_INT8_SCATTER_ELEMENTS_INT8_H_
#define NNACL_INT8_SCATTER_ELEMENTS_INT8_H_

#include <stdint.h>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/int8/quantize.h"

#ifdef __cplusplus
extern "C" {
#endif

int ScatterElementsInt8Int32(const int8_t *data, const int32_t *indices, const int8_t *updates, int8_t *output,
                             const int *data_shape, const int *indices_shape, int rank, int axis, QuantArg data_quant,
                             QuantArg updates_quant, QuantArg output_quant);
int ScatterElementsInt8Int64(const int8_t *data, const int64_t *indices, const int8_t *updates, int8_t *output,
                             const int *data_shape, const int *indices_shape, int rank, int axis, QuantArg data_quant,
                             QuantArg updates_quant, QuantArg output_quant);

#ifdef __cplusplus
}
#endif

#endif  // NNACL_INT8_SCATTER_ELEMENTS_INT8_H_
