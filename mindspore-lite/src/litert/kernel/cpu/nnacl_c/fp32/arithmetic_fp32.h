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
#ifndef MINDSPORE_NNACL_ARITHMETIC_H_
#define MINDSPORE_NNACL_ARITHMETIC_H_

#ifdef ENABLE_NEON
#include <arm_neon.h>
#endif
#include "nnacl_c/base/arithmetic_base.h"
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/add_fp32.h"
#include "nnacl_c/fp32/div_fp32.h"
#include "nnacl_c/fp32/mul_fp32.h"
#include "nnacl_c/fp32/squared_difference.h"
#include "nnacl_c/fp32/sub_fp32.h"
#include "nnacl_c/op_base.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef int (*ArithmeticRunFunc)(const float *input0, const float *input1, float *output, const int element_size);
typedef int (*ArithmeticOptRunFunc)(const float *input0, const float *input1, float *output, const int element_size,
                                    bool first_scalar);
typedef int (*ArithmeticIntRunFunc)(const int *input0, const int *input1, int *output, const int element_size);
typedef int (*ArithmeticOptIntRunFunc)(const int *input0, const int *input1, int *output, const int element_size,
                                       bool first_scalar);
typedef int (*ArithmeticBoolRunFunc)(const bool *input0, const bool *input1, bool *output, const int element_size);

void TileOneDimensionFp32(const void *inData, void *outData, int dim, size_t ndim, const int32_t *inShape,
                          const int32_t *inStrides, const int32_t *outStrides, const int32_t *multiple);
int TileDimensionsFp32(const float *data0, const float *data1, float *tile_data0, float *tile_data1,
                       ArithmeticParameter *param);
/* logical and */
int ElementLogicalAnd(const float *in0, const float *in1, float *out, int size);
int ElementOptLogicalAnd(const float *in0, const float *in1, float *out, int size, bool first_scalar);
int ElementLogicalAndInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size);
int ElementOptLogicalAndInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size, bool first_scalar);
int ElementLogicalAndBool(const bool *in0, const bool *in1, bool *out, int size);
int ElementOptLogicalAndBool(const bool *in0, const bool *in1, bool *out, int size, bool first_scalar);

/* logical or */
int ElementLogicalOr(const float *in0, const float *in1, float *out, int size);
int ElementOptLogicalOr(const float *in0, const float *in1, float *out, int size, bool first_scalar);
int ElementLogicalOrBool(const bool *in0, const bool *in1, bool *out, int size);
int ElementOptLogicalOrBool(const bool *in0, const bool *in1, bool *out, int size, bool first_scalar);

/* logical xor */
int ElementLogicalXorBool(const bool *in0, const bool *in1, bool *out, int size);

/* max min */
int ElementMaximum(const float *in0, const float *in1, float *out, int size);
int ElementOptMaximum(const float *in0, const float *in1, float *out, int size, bool first_scalar);
int ElementMinimum(const float *in0, const float *in1, float *out, int size);
int ElementOptMinimum(const float *in0, const float *in1, float *out, int size, bool first_scalar);
int ElementMaximumInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size);
int ElementOptMaximumInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size, bool first_scalar);
int ElementMinimumInt(const int32_t *input0, const int32_t *input1, int32_t *output, int size);
int ElementOptMinimumInt(const int32_t *input0, const int32_t *input1, int32_t *output, int size, bool first_scalar);

/* floor div */
int ElementFloorDiv(const float *in0, const float *in1, float *out, int size);
int ElementOptFloorDiv(const float *in0, const float *in1, float *out, int size, bool first_scalar);
int ElementFloorDivInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size);
int ElementOptFloorDivInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size, bool first_scalar);

/* floor mod */
int ElementFloorMod(const float *in0, const float *in1, float *out, int size);
int ElementOptFloorMod(const float *in0, const float *in1, float *out, int size, bool first_scalar);
int ElementFloorModInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size);
int ElementOptFloorModInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size, bool first_scalar);

/* mod */
int ElementMod(const float *in0, const float *in1, float *out, int size);
int ElementOptMod(const float *in0, const float *in1, float *out, int size, bool first_scalar);
int ElementModInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size);
int ElementOptModInt(const int32_t *in0, const int32_t *in1, int32_t *out, int size, bool first_scalar);
// fmod=0: remainder sign follows divisor (ONNX Mod default)
int ElementModInt0(const int32_t *in0, const int32_t *in1, int32_t *out, int size);
int ElementOptModInt0(const int32_t *in0, const int32_t *in1, int32_t *out, int size, bool first_scalar);

void AssignSubOpt(float *in0, const float *in1, size_t size);

void BroadcastRunSingleRepeatIn0(const void *input0, const void *input1, void *output,
                                 ArithmeticRunFunc arithmetic_func, const int repeat_time, const int out_num,
                                 const int inner_num);
void BroadcastRunSingleRepeatIn1(const void *input0, const void *input1, void *output,
                                 ArithmeticRunFunc arithmetic_func, const int repeat_time, const int out_num,
                                 const int inner_num);

#ifdef __cplusplus
}
#endif

#endif  // MINDSPORE_NNACL_ARITHMETIC_H_
