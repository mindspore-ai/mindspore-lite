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

#include "nnacl_c/int8/pad_int8.h"
#include "nnacl_c/common_func.h"
#include "nnacl_c/errorcode.h"

int PadConstant4D(const int8_t *in_data, int8_t *out_data, const int32_t *in_dims, const int32_t *out_dims,
                  const int32_t *paddings, const int tid, const int thread_num) {
  if (thread_num == 0) {
    return NNACL_ERR;
  }
  int32_t copy_size = in_dims[3];
  for (int n = 0; n < in_dims[0]; n++) {
    for (int h = tid; h < in_dims[1]; h += thread_num) {
      for (int w = 0; w < in_dims[2]; w++) {
        const int8_t *in = in_data + Offset(in_dims, n, h, w, 0);
        int8_t *out = out_data + Offset(out_dims, n + paddings[0], h + paddings[2], w + paddings[4], paddings[6]);
        memcpy(out, in, (size_t)copy_size * sizeof(int8_t));
      }
    }
  }
  return NNACL_OK;
}

int PadConstant2D(const int8_t *in_data, int8_t *out_data, const int32_t *in_dims, const int32_t *out_dims,
                  const int32_t *paddings, const int tid, const int thread_num) {
  if (thread_num == 0) {
    return NNACL_ERR;
  }

  int32_t copy_size = in_dims[1];
  for (int h = tid; h < in_dims[0]; h += thread_num) {
    const int8_t *in = in_data + h * in_dims[1];
    int8_t *out = out_data + (h + paddings[0]) * out_dims[1] + paddings[2];
    memcpy(out, in, (size_t)copy_size * sizeof(int8_t));
  }

  return NNACL_OK;
}

int PadConstant3D(const int8_t *in_data, int8_t *out_data, const int32_t *in_dims, const int32_t *out_dims,
                  const int32_t *paddings, const int tid, const int thread_num) {
  if (thread_num == 0) {
    return NNACL_ERR;
  }

  int32_t copy_size = in_dims[2];
  for (int d = 0; d < in_dims[0]; d++) {
    for (int h = tid; h < in_dims[1]; h += thread_num) {
      const int8_t *in = in_data + (d * in_dims[1] + h) * in_dims[2];
      int8_t *out = out_data + ((d + paddings[0]) * out_dims[1] + (h + paddings[2])) * out_dims[2] + paddings[4];
      memcpy(out, in, (size_t)copy_size * sizeof(int8_t));
    }
  }

  return NNACL_OK;
}

int TransOut2InputDimIndexInt8(int out_dim_index, int left_pad, int in_dim, int offset) {
  int in_dim_index = out_dim_index - left_pad;
  if (in_dim_index >= 0 && in_dim_index < in_dim) {
    return in_dim_index;
  }
  // mirror padding by repeated reflection (np.pad semantics, exact for any pad width);
  // a size-1 dim degenerates to repeating its only element
  if (in_dim == 1) {
    return 0;
  }
  while (in_dim_index < 0 || in_dim_index >= in_dim) {
    if (in_dim_index < 0) {
      in_dim_index = offset - 1 - in_dim_index;
    } else {
      in_dim_index = 2 * in_dim - 1 - offset - in_dim_index;
    }
  }
  return in_dim_index;
}

int TransOut2InputDimIndexInt8Edge(int out_dim_index, int left_pad, int in_dim) {
  if (out_dim_index < left_pad) {
    return 0;
  }
  out_dim_index -= left_pad;
  if (out_dim_index < in_dim) {
    return out_dim_index;
  }
  return in_dim - 1;
}

int GetInputFlattenIndexInt8(int out_flatten_index, const int32_t *input_shape, int mirror_offset,
                             const int *in_strides, const int *out_strides, const int *paddings) {
  int in_flatten_index = 0;
  int i;
  for (i = 0; i < COMM_SHAPE_SIZE; ++i) {
    int left_pad = paddings[i * 2];
    NNACL_CHECK_ZERO_RETURN_ERR(out_strides[i]);
    int out_dim_index = out_flatten_index / out_strides[i];
    out_flatten_index %= out_strides[i];
    int in_dim_index;
    if (mirror_offset != -1) {
      in_dim_index = TransOut2InputDimIndexInt8(out_dim_index, left_pad, input_shape[i], mirror_offset);
    } else {
      in_dim_index = TransOut2InputDimIndexInt8Edge(out_dim_index, left_pad, input_shape[i]);
    }
    in_flatten_index += in_dim_index * in_strides[i];
  }
  return in_flatten_index;
}

void MirrorPadInt8(const int8_t *in, int8_t *out, const int32_t *input_shape, int mirror_offset, const int *in_strides,
                   const int *out_strides, const int *paddings, int begin, int end) {
  for (int i = begin; i < end; ++i) {
    out[i] = in[GetInputFlattenIndexInt8(i, input_shape, mirror_offset, in_strides, out_strides, paddings)];
  }
}
