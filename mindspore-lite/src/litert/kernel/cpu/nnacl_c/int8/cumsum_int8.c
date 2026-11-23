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

#include "nnacl_c/int8/cumsum_int8.h"
#include "nnacl_c/common_func.h"
#include "nnacl_c/int8/fixed_point.h"

static int8_t CumsumInt8Requantize(int32_t sum, const CumsumInt8QuantArg *quant_arg) {
  int32_t output =
    MultiplyByQuantizedMultiplier(sum, quant_arg->multiplier_, quant_arg->left_shift_, quant_arg->right_shift_) +
    quant_arg->output_zp_;
  output = MSMAX(output, quant_arg->output_activation_min_);
  output = MSMIN(output, quant_arg->output_activation_max_);
  return (int8_t)output;
}

void CumsumInt8(const int8_t *input, int8_t *output, int outer_dim, int axis_dim, int inner_dim, int exclusive,
                const CumsumInt8QuantArg *quant_arg) {
  for (int outer = 0; outer < outer_dim; ++outer) {
    const int outer_offset = outer * axis_dim * inner_dim;
    for (int inner = 0; inner < inner_dim; ++inner) {
      int32_t sum = 0;
      for (int axis = 0; axis < axis_dim; ++axis) {
        const int offset = outer_offset + axis * inner_dim + inner;
        if (exclusive) {
          output[offset] = CumsumInt8Requantize(sum, quant_arg);
        }
        sum += input[offset] - quant_arg->input_zp_;
        if (!exclusive) {
          output[offset] = CumsumInt8Requantize(sum, quant_arg);
        }
      }
    }
  }
}

void CumsumReverseInt8(const int8_t *input, int8_t *output, int outer_dim, int axis_dim, int inner_dim, int exclusive,
                       const CumsumInt8QuantArg *quant_arg) {
  for (int outer = 0; outer < outer_dim; ++outer) {
    const int outer_offset = outer * axis_dim * inner_dim;
    for (int inner = 0; inner < inner_dim; ++inner) {
      int32_t sum = 0;
      for (int axis = axis_dim - 1; axis >= 0; --axis) {
        const int offset = outer_offset + axis * inner_dim + inner;
        if (exclusive) {
          output[offset] = CumsumInt8Requantize(sum, quant_arg);
        }
        sum += input[offset] - quant_arg->input_zp_;
        if (!exclusive) {
          output[offset] = CumsumInt8Requantize(sum, quant_arg);
        }
      }
    }
  }
}

// Runtime-axis micro models cannot precompute the three flattened dimensions in the coder.
// This wrapper centralizes that small shape calculation instead of expanding it into every generated net*.c.
void CumsumInt8WithRuntimeAxis(const int8_t *input, int8_t *output, const int *shape, int rank, int axis, int exclusive,
                               int reverse, const CumsumInt8QuantArg *quant_arg) {
  if (input == NULL || output == NULL || shape == NULL || quant_arg == NULL) {
    return;
  }
  if (rank <= 0) {
    return;
  }
  if (axis < 0) {
    axis += rank;
  }
  if (axis < 0 || axis >= rank) {
    return;
  }

  int outer_dim = 1;
  for (int i = 0; i < axis; ++i) {
    outer_dim *= shape[i];
  }
  int axis_dim = shape[axis];
  int inner_dim = 1;
  for (int i = axis + 1; i < rank; ++i) {
    inner_dim *= shape[i];
  }

  if (reverse) {
    CumsumReverseInt8(input, output, outer_dim, axis_dim, inner_dim, exclusive, quant_arg);
  } else {
    CumsumInt8(input, output, outer_dim, axis_dim, inner_dim, exclusive, quant_arg);
  }
}
