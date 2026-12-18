/**
 * Copyright 2020-2026 Huawei Technologies Co., Ltd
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

#ifndef NNACL_INT8_MUL_INT8_H_
#define NNACL_INT8_MUL_INT8_H_

#include "nnacl_c/op_base.h"
#include "nnacl_c/mul_parameter.h"
#include "nnacl_c/int8/common_func_int8.h"
#include "nnacl_c/int8/fixed_point.h"
#ifdef ENABLE_NEON
#include <arm_neon.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif
void MulSingleRepeatIn0LowMemory(const int8_t *input0, const int8_t *input1, int8_t *output, const int repeat_time,
                                 const int out_num, const int inner_num, int out_zp, float multiplier, int32_t in0_zp,
                                 int32_t in1_zp);
void MulSingleRepeatIn1LowMemory(const int8_t *input0, const int8_t *input1, int8_t *output, const int repeat_time,
                                 const int out_num, const int inner_num, int out_zp, float multiplier, int32_t in0_zp,
                                 int32_t in1_zp);
void Mul(const int8_t *input0_data, const int8_t *input1_data, int8_t *output_data, int64_t real_dst_count,
         const MulQuantArg *quant_arg);
void FastMulNHWC(const int8_t *input0_data, const int8_t *input1_data, int8_t *output_data, int depth,
                 int64_t real_dst_count, bool input1_broad, const MulQuantArg *quant_arg);
void FastMulNCHW(const int8_t *src, const int8_t *full, int8_t *output_data, int64_t nc_count, int hw, bool swap_zp,
                 const MulQuantArg *quant_arg);
#ifdef __cplusplus
}
#endif

#endif  // NNACL_INT8_MUL_INT8_H_
