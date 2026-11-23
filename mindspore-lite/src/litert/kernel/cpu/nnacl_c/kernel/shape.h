/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#ifndef NNACL_KERNEL_SHAPE_H_
#define NNACL_KERNEL_SHAPE_H_

#include "nnacl_c/op_base.h"
#include "nnacl_c/tensor_c.h"
#include "nnacl_c/kernel.h"
#include "nnacl_c/shape_parameter.h"

typedef struct ShapeStruct {
  KernelBase base_;
  int shape_size_;
  int start_;
  int end_;
  bool has_end_;
} ShapeStruct;

// Compute clamped [start, end) slice range per ONNX Shape semantics.
// rank: input tensor rank. start/end: ONNX attrs (end ignored when has_end==false).
// out_start/out_len: resulting inclusive start and length (>= 0).
static inline void ShapeComputeSlice(int rank, int start, int end, bool has_end, int *out_start, int *out_len) {
  if (rank < 0) {
    rank = 0;
  }
  int s = start;
  if (s < 0) {
    s += rank;
    if (s < 0) {
      s = 0;
    }
  }
  if (s > rank) {
    s = rank;
  }
  int e;
  if (has_end) {
    e = end;
    if (e < 0) {
      e += rank;
      if (e < 0) {
        e = 0;
      }
    }
    if (e > rank) {
      e = rank;
    }
  } else {
    e = rank;
  }
  *out_start = s;
  *out_len = (e > s) ? (e - s) : 0;
}

KernelBase *CreateShape(OpParameter *param, int data_type);

#endif  // NNACL_KERNEL_SHAPE_H_
