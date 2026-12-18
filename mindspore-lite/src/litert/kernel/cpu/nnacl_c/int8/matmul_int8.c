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

#include "nnacl_c/int8/matmul_int8.h"
#include "nnacl_c/int8/fixed_point.h"
#ifdef __cplusplus
#if __cplusplus
extern "C" {
#endif
#endif

void RowMajor2Row2x16MajorInt8(const int8_t *src_ptr, int8_t *dst_ptr, int row, int col) {
  int col16 = UP_ROUND(col, C16NUM);
  for (int r = 0; r < row; r++) {
    int rd2 = r / C2NUM;
    int rm2 = r % C2NUM;
    for (int c = 0; c < col; c++) {
      int cd16 = c / C16NUM;
      int cm16 = c % C16NUM;
      int dst_index = rd2 * col16 * C2NUM + cd16 * C2NUM * C16NUM + rm2 * C16NUM + cm16;
      int src_index = r * col + c;
      dst_ptr[dst_index] = src_ptr[src_index];
    }
  }
}

void RowMajor2Row4x4MajorInt8(const int8_t *src, int8_t *dst, int row, int col) {
  int row_div = row / C4NUM * C4NUM;
  int col_4 = UP_ROUND(col, C4NUM);
  int col_div = col / C4NUM * C4NUM;

  const int8_t *src_r4 = src;
  int8_t *packed_r4 = dst;
  const int8_t *src_c4 = NULL;
  int8_t *packed_c4 = NULL;
  for (int r = 0; r < row_div; r += C4NUM) {
    src_c4 = src_r4;
    packed_c4 = packed_r4;

    for (int c = 0; c < col_div; c += C4NUM) {
      for (int i = 0; i < C4NUM; i++) {
        packed_c4[i * C4NUM + 0] = src_c4[i * col + 0];
        packed_c4[i * C4NUM + 1] = src_c4[i * col + 1];
        packed_c4[i * C4NUM + 2] = src_c4[i * col + 2];
        packed_c4[i * C4NUM + 3] = src_c4[i * col + 3];
      }
      src_c4 += C4NUM;
      packed_c4 += C16NUM;
    }

    if (col == col_div) {
      continue;
    }
    memset(packed_c4, 0, C16NUM * sizeof(int8_t));
    for (int i = 0; i < C4NUM; ++i) {
      for (int c = 0; c < col - col_div; ++c) {
        packed_c4[i * C4NUM + c] = src_c4[i * col + c];
      }
    }
    src_r4 += C4NUM * col;
    packed_r4 += C4NUM * col_4;
  }

  if (row == row_div) {
    return;
  }
  memset(packed_r4, 0, C4NUM * col_4);
  src_c4 = src_r4;
  packed_c4 = packed_r4;
  for (int c = 0; c < col_div; c += C4NUM) {
    for (int i = 0; i < row - row_div; ++i) {
      packed_c4[i * C4NUM + 0] = src_c4[i * col + 0];
      packed_c4[i * C4NUM + 1] = src_c4[i * col + 1];
      packed_c4[i * C4NUM + 2] = src_c4[i * col + 2];
      packed_c4[i * C4NUM + 3] = src_c4[i * col + 3];
    }
    src_c4 += C4NUM;
    packed_c4 += C16NUM;
  }
  if (col == col_div) {
    return;
  }
  for (int i = 0; i < row - row_div; ++i) {
    for (int c = 0; c < col - col_div; ++c) {
      packed_c4[i * C4NUM + c] = src_c4[i * col + c];
    }
  }
}

void RowMajor2Col16x2MajorInt8(const int8_t *src_ptr, int8_t *dst_ptr, int row, int col) {
  int row16 = UP_ROUND(row, C16NUM);
  int stride = C16NUM * C2NUM;
  for (int r = 0; r < row; ++r) {
    for (int c = 0; c < col; ++c) {
      int stride_idx = c / C2NUM * (row16 / C16NUM) + r / C16NUM;
      int dst_idx = stride * stride_idx + c % C2NUM * C16NUM + r % C16NUM;
      int src_idx = r * col + c;
      dst_ptr[dst_idx] = src_ptr[src_idx];
    }
  }
}

void RowMajor2Row8x4MajorInt8(const int8_t *src_ptr, int8_t *dst_ptr, int row, int col) {
  int col4 = UP_ROUND(col, C4NUM);
  for (int r = 0; r < row; r++) {
    int rd8 = r / C8NUM;
    int rm8 = r % C8NUM;
    for (int c = 0; c < col; c++) {
      int cd4 = c / C4NUM;
      int cm4 = c % C4NUM;
      int dst_index = rd8 * col4 * C8NUM + cd4 * C8NUM * C4NUM + rm8 * C4NUM + cm4;
      int src_index = r * col + c;
      dst_ptr[dst_index] = src_ptr[src_index];
    }
  }
}

void MatrixPack4x16UnitInt8(const int8_t *src, int8_t *dst, int row, int col, int stride) {
  for (int r = 0; r < row; r++) {
    const int8_t *src_r = src + r * stride;
    int8_t *dst_r = dst + r * C16NUM;
    memcpy(dst_r, src_r, col * sizeof(int8_t));
  }
  return;
}

void MatrixEmptyInt8(int8_t *dst, int row, int col) {
  for (int r = 0; r < row; r++) {
    int8_t *dst_r = dst + r * C16NUM;
    memset(dst_r, 0, col * sizeof(int8_t));
  }
  return;
}

void RowMajor2Row4x16MajorInt8(const int8_t *src_ptr, int8_t *dst_ptr, int row, int col) {
  int col4 = UP_ROUND(col, C4NUM);
  for (int r = 0; r < row; r++) {
    int rd16 = r / C16NUM;
    int rm16 = r % C16NUM;
    for (int c = 0; c < col; c++) {
      int cd4 = c / C4NUM;
      int cm4 = c % C4NUM;
      int dst_index = rd16 * col4 * C16NUM + cd4 * C16NUM * C4NUM + rm16 * C4NUM + cm4;
      int src_index = r * col + c;
      dst_ptr[dst_index] = src_ptr[src_index];
    }
  }
}

void RowMajor2Row16x4MajorInt8(const int8_t *src_ptr, int8_t *dst_ptr, int row, int col) {
  /* Row-major to row16x4-major (block row-major) */
  int col16 = UP_ROUND(col, C16NUM);
  int row_4div = row / C4NUM * C4NUM;
  int row_4res = row - row_4div;
  int col_16div = col / C16NUM * C16NUM;
  int col_16res = col - col_16div;
  int8_t *src_r = (int8_t *)src_ptr;
  int8_t *dst_r = (int8_t *)dst_ptr;

  for (int ri = 0; ri < row_4div; ri += C4NUM) {
    for (int ci = 0; ci < col_16div; ci += C16NUM) {
      size_t col_offset = (size_t)col;
      const int8_t *src_c = src_r + ci;
      int8_t *dst_c = dst_r + ci * C4NUM;
#ifdef ENABLE_ARM64
      asm volatile(
        "mov x10, %[src_c] \n"
        "mov x11, %[dst_c] \n"

        "ld1 {v0.16b}, [x10], %[col_offset]\n"
        "ld1 {v1.16b}, [x10], %[col_offset]\n"
        "ld1 {v2.16b}, [x10], %[col_offset]\n"
        "ld1 {v3.16b}, [x10], %[col_offset]\n"

        "st1 {v0.16b}, [x11], #16\n"
        "st1 {v1.16b}, [x11], #16\n"
        "st1 {v2.16b}, [x11], #16\n"
        "st1 {v3.16b}, [x11], #16\n"

        :
        : [dst_c] "r"(dst_c), [src_c] "r"(src_c), [col_offset] "r"(col_offset)
        : "x10", "x11", "v0", "v1", "v2", "v3");
#elif ENABLE_ARM32
      asm volatile(
        "mov r0, %[src_c] \n"
        "mov r1, %[dst_c] \n"
        "mov r2, %[col_offset] \n"
        "mov r3, #16 \n"

        "vld1.8 {q0}, [r0], r2 \n"
        "vld1.8 {q1}, [r0], r2 \n"
        "vld1.8 {q2}, [r0], r2 \n"
        "vld1.8 {q3}, [r0], r2 \n"

        "vst1.32 {d0, d1}, [r1], r3 \n"
        "vst1.32 {d2, d3}, [r1], r3 \n"
        "vst1.32 {d4, d5}, [r1], r3 \n"
        "vst1.32 {d6, d7}, [r1], r3 \n"

        :
        : [dst_c] "r"(dst_c), [src_c] "r"(src_c), [col_offset] "r"(col_offset)
        : "r0", "r1", "r2", "r3", "q0", "q1", "q2", "q3");
#else
      MatrixPack4x16UnitInt8(src_c, dst_c, C4NUM, C16NUM, col_offset);
#endif
    }

    if (col != col_16div) {
      MatrixPack4x16UnitInt8(src_r + col_16div, dst_r + col_16div * C4NUM, C4NUM, col_16res, col);
      MatrixEmptyInt8(dst_r + col_16div * C4NUM + col_16res, C4NUM, C16NUM - col_16res);
    }
    src_r += C4NUM * col;
    dst_r += C4NUM * col16;
  }

  if (row != row_4div) {
    memset(dst_r, 0, C4NUM * col16);

    for (int ci = 0; ci < col_16div; ci += C16NUM) {
      MatrixPack4x16UnitInt8(src_r + ci, dst_r + ci * C4NUM, row_4res, C16NUM, col);
    }

    if (col != col_16div) {
      MatrixPack4x16UnitInt8(src_r + col_16div, dst_r + col_16div * C4NUM, row_4res, col_16res, col);
    }
  }
  return;
}

void MatMulInt8_16x4(const int8_t *a, const int8_t *b, int32_t *dst, int row_4, int col_4, int deep_16,
                     const int32_t *input_sum, const int32_t *bias) {
  /*  row4x16-major * row16x4-major => row4x4-major  */
  for (int r = 0; r < row_4; r++) {
    for (int c = 0; c < col_4; c++) {
      int r4div = r / C4NUM, r4mod = r % C4NUM;
      int c4div = c / C4NUM, c4mod = c % C4NUM;
      int64_t ci = c4div * row_4 * C4NUM + r * C4NUM + c4mod;
      int32_t value = 0;
      for (int d = 0; d < deep_16; d++) {
        int d16div = d / C16NUM, d16mod = d % C16NUM;
        int64_t ai = r4div * deep_16 * C4NUM + d16div * C4NUM * C16NUM + r4mod * C16NUM + d16mod;
        int64_t bi = c4div * deep_16 * C4NUM + d16div * C4NUM * C16NUM + c4mod * C16NUM + d16mod;
        value = value + a[ai] * b[bi];
      }
      value -= input_sum[r];
      value += bias[c];
      ((int32_t *)dst)[ci] = value;
    }
  }
  return;
}

void MatMulInt8_4x2_r(const int8_t *a, const int8_t *b, int8_t *dst, size_t row, size_t col, size_t deep_16,
                      size_t stride, const int32_t *input_sum, const int32_t *bias, const int32_t *left_shift,
                      const int32_t *right_shift, const int32_t *multiplier, int32_t output_zp, int32_t mini,
                      int32_t maxi, bool peroc) {
  /* support per-layer && weight per-channel */
  /*  row4x16-major * row16x2-major => (int8)row-major*/
  for (size_t r = 0; r < row; r++) {
    for (size_t c = 0; c < col; c++) {
      size_t r4div = r / C4NUM, r4mod = r % C4NUM;
      size_t c2div = c / C2NUM, c2mod = c % C2NUM;
      size_t ci = r * stride + c;
      int32_t value = 0;
      for (size_t d = 0; d < deep_16; d++) {
        size_t d16div = d / C16NUM, d16mod = d % C16NUM;
        size_t ai = r4div * deep_16 * C4NUM + d16div * C4NUM * C16NUM + r4mod * C16NUM + d16mod;
        size_t bi = c2div * deep_16 * C2NUM + d16div * C2NUM * C16NUM + c2mod * C16NUM + d16mod;
        value = value + a[ai] * b[bi];
      }
      int32_t cur_input_sum =
        peroc ? input_sum[c2div * UP_ROUND(row, C4NUM) * C2NUM + r * C2NUM + c2mod] : input_sum[r];
      value -= cur_input_sum;
      value += bias[c];
      int32_t cur_left_shift = peroc ? left_shift[c] : left_shift[0];
      int32_t cur_right_shift = peroc ? right_shift[c] : right_shift[0];
      int32_t cur_multiplier = peroc ? multiplier[c] : multiplier[0];
      value = MultiplyByQuantizedMultiplier(value, cur_multiplier, cur_left_shift, cur_right_shift) + output_zp;
      value = MSMIN(maxi, value);
      value = MSMAX(mini, value);
      dst[ci] = (int8_t)value;
    }
  }
  return;
}

#define QUANT_COMMON(value, filter_peroc, a_sums, r, c, filter_zp, left_shift, right_shift, multiplier, out_zp, maxi, \
                     mini, bias)                                                                                      \
  int32_t cur_input_sum = filter_peroc ? a_sums[r] * filter_zp[c] : a_sums[r];                                        \
  value -= cur_input_sum;                                                                                             \
  value += bias[c];                                                                                                   \
  int32_t cur_left_shift = filter_peroc ? left_shift[c] : left_shift[0];                                              \
  int32_t cur_right_shift = filter_peroc ? right_shift[c] : right_shift[0];                                           \
  int32_t cur_multiplier = filter_peroc ? multiplier[c] : multiplier[0];                                              \
  value = MultiplyByQuantizedMultiplier(value, cur_multiplier, cur_left_shift, cur_right_shift) + out_zp;             \
  value = MSMIN(maxi, value);                                                                                         \
  value = MSMAX(mini, value);

void MatmulInt8LowMemory(const int8_t *a, const int8_t *b, int8_t *dst, int row, int col, int deep16,
                         const int32_t *a_sums, const int32_t *bias, int mini, int maxi, int out_zp,
                         const int32_t *multiplier, const int32_t *left_shift, const int32_t *right_shift,
                         size_t stride, size_t filter_peroc, const int32_t *filter_zp, bool transB, bool transA) {
  if (transB && !transA) {
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int32_t value = 0;
        size_t ci = (size_t)r * stride + (size_t)c;
        for (int d = 0; d < deep16; d++) {
          int32_t ai = r * deep16 + d;
          int32_t bi = c * deep16 + d;
          value = value + a[ai] * b[bi];
        }
        QUANT_COMMON(value, filter_peroc, a_sums, r, c, filter_zp, left_shift, right_shift, multiplier, out_zp, maxi,
                     mini, bias)
        dst[ci] = (int8_t)value;
      }
    }
  } else if (!transB && !transA) {
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int32_t value = 0;
        size_t ci = (size_t)r * stride + (size_t)c;
        for (int d = 0; d < deep16; d++) {
          int32_t ai = r * deep16 + d;
          int32_t bi = d * col + c;
          value = value + a[ai] * b[bi];
        }
        QUANT_COMMON(value, filter_peroc, a_sums, r, c, filter_zp, left_shift, right_shift, multiplier, out_zp, maxi,
                     mini, bias)
        dst[ci] = (int8_t)value;
      }
    }
  } else if (transB && transA) {
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int32_t value = 0;
        size_t ci = (size_t)r * stride + (size_t)c;
        for (int d = 0; d < deep16; d++) {
          int32_t ai = d * row + r;
          int32_t bi = c * deep16 + d;
          value = value + a[ai] * b[bi];
        }
        QUANT_COMMON(value, filter_peroc, a_sums, r, c, filter_zp, left_shift, right_shift, multiplier, out_zp, maxi,
                     mini, bias)
        dst[ci] = (int8_t)value;
      }
    }
  } else {
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int32_t value = 0;
        size_t ci = (size_t)r * stride + (size_t)c;
        for (int d = 0; d < deep16; d++) {
          int32_t ai = d * row + r;
          int32_t bi = d * col + c;
          value = value + a[ai] * b[bi];
        }
        QUANT_COMMON(value, filter_peroc, a_sums, r, c, filter_zp, left_shift, right_shift, multiplier, out_zp, maxi,
                     mini, bias)
        dst[ci] = (int8_t)value;
      }
    }
  }
}

#define MATMUL_LOW_MEMORY_INLINE_REQUANT(value, multiplier, left_shift, right_shift) \
  do {                                                                               \
    (value) = (value) * (1 << (left_shift));                                         \
    int64_t ab = (int64_t)(value) * (int64_t)(multiplier);                           \
    int64_t rounding = ab >= 0 ? (1ll << 30) : (1ll - (1ll << 30));                  \
    int32_t srdhm = (int32_t)((ab + rounding) / (1ll << 31));                        \
    int exponent = -(right_shift);                                                   \
    if (exponent > 31) {                                                             \
      exponent = 31;                                                                 \
    }                                                                                \
    const int mask = (1ll << exponent) - 1;                                          \
    const int remainder = srdhm & mask;                                              \
    const int threshold = (mask >> 1) + (srdhm < 0 ? 1 : 0);                         \
    (value) = (srdhm >> exponent) + (remainder > threshold ? 1 : 0);                 \
  } while (0)

void MatmulInt8LowMemoryInlineRequant(const int8_t *a, const int8_t *b, int8_t *dst, int row, int col, int deep16,
                                      const int32_t *a_sums, const int32_t *bias, int mini, int maxi, int out_zp,
                                      const int32_t *multiplier, const int32_t *left_shift, const int32_t *right_shift,
                                      size_t stride, size_t filter_peroc, const int32_t *filter_zp, bool transA) {
  // After RepackWeight, b is [col, deep] row-major regardless of transB, so only transA selects the a layout.
  if (!transA) {
    // After RepackWeight, b is [col, deep] row-major (transposed from original [deep, col]).
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int32_t value = 0;
        size_t ci = (size_t)r * stride + (size_t)c;
        for (int d = 0; d < deep16; d++) {
          int32_t ai = r * deep16 + d;
          int32_t bi = c * deep16 + d;
          value = value + a[ai] * b[bi];
        }
        int32_t cur_input_sum = filter_peroc ? a_sums[r] * filter_zp[c] : a_sums[r];
        value -= cur_input_sum;
        value += bias[c];
        int32_t cur_left_shift = filter_peroc ? left_shift[c] : left_shift[0];
        int32_t cur_right_shift = filter_peroc ? right_shift[c] : right_shift[0];
        int32_t cur_multiplier = filter_peroc ? multiplier[c] : multiplier[0];
        // Expand MultiplyByQuantizedMultiplier here to remove three nested requant calls in the RISC-V hot path.
        MATMUL_LOW_MEMORY_INLINE_REQUANT(value, cur_multiplier, cur_left_shift, cur_right_shift);
        value += out_zp;
        value = MSMIN(maxi, value);
        value = MSMAX(mini, value);
        dst[ci] = (int8_t)value;
      }
    }
  } else {
    // After RepackWeight, b is [col, deep] row-major (transposed from original [deep, col]).
    for (int r = 0; r < row; r++) {
      for (int c = 0; c < col; c++) {
        int32_t value = 0;
        size_t ci = (size_t)r * stride + (size_t)c;
        for (int d = 0; d < deep16; d++) {
          int32_t ai = d * row + r;
          int32_t bi = c * deep16 + d;
          value = value + a[ai] * b[bi];
        }
        int32_t cur_input_sum = filter_peroc ? a_sums[r] * filter_zp[c] : a_sums[r];
        value -= cur_input_sum;
        value += bias[c];
        int32_t cur_left_shift = filter_peroc ? left_shift[c] : left_shift[0];
        int32_t cur_right_shift = filter_peroc ? right_shift[c] : right_shift[0];
        int32_t cur_multiplier = filter_peroc ? multiplier[c] : multiplier[0];
        // Expand MultiplyByQuantizedMultiplier here to remove three nested requant calls in the RISC-V hot path.
        MATMUL_LOW_MEMORY_INLINE_REQUANT(value, cur_multiplier, cur_left_shift, cur_right_shift);
        value += out_zp;
        value = MSMIN(maxi, value);
        value = MSMAX(mini, value);
        dst[ci] = (int8_t)value;
      }
    }
  }
}

#undef MATMUL_LOW_MEMORY_INLINE_REQUANT

void MatmulInt8LowMemoryTransB(const int8_t *a, const int8_t *b, int8_t *dst, int row, int col, int deep,
                               const int32_t *a_sums, const int32_t *bias, int out_zp, const int32_t *multiplier,
                               const int32_t *left_shift, const int32_t *right_shift, const int32_t *filter_zp,
                               bool transB) {
  for (int r = 0; r < row; r++) {
    for (int c = 0; c < col; c++) {
      int32_t value = 0;
      int ci = r * col + c;
      for (int d = 0; d < deep; d++) {
        int ai = r * deep + d;
        int bi = transB ? (c * deep + d) : (d * col + c);
        value += a[ai] * b[bi];
      }
      int32_t cur_input_sum = a_sums[r] * filter_zp[c];
      value -= cur_input_sum;
      if (bias) {
        value += bias[c];
      }
      value = MultiplyByQuantizedMultiplier(value, multiplier[c], left_shift[c], right_shift[c]) + out_zp;
      value = MSMIN(127, value);
      value = MSMAX(-128, value);
      dst[ci] = (int8_t)value;
    }
  }
}

void MatmulInt8LowMemoryOnlyAccTransB(const int8_t *a, const int8_t *b, int8_t *dst, int row, int col, int deep,
                                      int32_t in_zp, int32_t filter_zp) {
  for (int r = 0; r < row; r++) {
    size_t row_base = (size_t)r * col;
    for (int c = 0; c < col; c++) {
      int32_t value = 0;
      for (int d = 0; d < deep; d++) {
        int32_t ai = (r * deep + d);
        int32_t bi = (c * deep + d);
        value += (a[ai] - in_zp) * (b[bi] - filter_zp);
      }
      ((int32_t *)dst)[row_base + (size_t)c] = value;
    }
  }
}

void MatmulInt8LowMemoryScaleOffset(const int8_t *a, const int8_t *b, int8_t *dst, int row, int col, int deep,
                                    const int32_t *bias, int out_zp, const float *real_multipiler, int32_t in_zp,
                                    int32_t filter_zp, bool transB) {
  for (int r = 0; r < row; r++) {
    size_t row_base = (size_t)r * col;
    for (int c = 0; c < col; c++) {
      int32_t value = 0;
      for (int d = 0; d < deep; d++) {
        int32_t ai = (r * deep + d);
        int32_t bi = transB ? (c * deep + d) : (d * col + c);
        value += (a[ai] - in_zp) * (b[bi] - filter_zp);
      }
      if (bias) {
        value += bias[c];
      }
      if (real_multipiler) {
        dst[row_base + (size_t)c] = (int8_t)Requant(value, 0, real_multipiler[c], out_zp);
      } else {
        ((int32_t *)dst)[row_base + (size_t)c] = value;
      }
    }
  }
}

#ifndef ENABLE_ARM
void MatmulInt8Opt(const int8_t *a, const int8_t *b, int8_t *dst, int row, int col, int deep16, const int32_t *a_sums,
                   const int32_t *bias, int mini, int maxi, int out_zp, const int32_t *multiplier,
                   const int32_t *left_shift, const int32_t *right_shift, size_t stride, size_t filter_peroc,
                   const int32_t *filter_zp) {
  /*
   * row4x16-major * row16x4-major => (int8)row-major
   * support per-layer && weight per-channel
   * a_sums is  perT  : input_row_sum * filter_zp
   *            perOc : input_row_sum
   * */
  for (int r = 0; r < row; r++) {
    for (int c = 0; c < col; c++) {
      int r4div = r / C4NUM, r4mod = r % C4NUM;
      int c4div = c / C4NUM, c4mod = c % C4NUM;
      int64_t ci = r * stride + c;
      int32_t value = 0;
      for (int d = 0; d < deep16; d++) {
        int d16div = d / C16NUM, d16mod = d % C16NUM;
        int64_t ai = r4div * deep16 * C4NUM + d16div * C4NUM * C16NUM + r4mod * C16NUM + d16mod;
        int64_t bi = c4div * deep16 * C4NUM + d16div * C4NUM * C16NUM + c4mod * C16NUM + d16mod;
        value = value + a[ai] * b[bi];
      }
      int32_t cur_input_sum = filter_peroc ? a_sums[r] * filter_zp[c] : a_sums[r];
      value -= cur_input_sum;
      value += bias[c];
      int32_t cur_left_shift = filter_peroc ? left_shift[c] : left_shift[0];
      int32_t cur_right_shift = filter_peroc ? right_shift[c] : right_shift[0];
      int32_t cur_multiplier = filter_peroc ? multiplier[c] : multiplier[0];
      value = MultiplyByQuantizedMultiplier(value, cur_multiplier, cur_left_shift, cur_right_shift) + out_zp;
      value = MSMIN(maxi, value);
      value = MSMAX(mini, value);
      dst[ci] = (int8_t)value;
    }
  }
  return;
}
#endif
void MatMulInt8_8x8_r(const int8_t *a, const int8_t *b, int8_t *dst, size_t row, size_t col, size_t deep_4,
                      size_t stride, const int32_t *input_sum, const int32_t *bias, const int32_t *left_shift,
                      const int32_t *right_shift, const int32_t *multiplier, int32_t output_zp, int32_t mini,
                      int32_t maxi, size_t per_channel) {
  /*  row8x4-major * row4x8-major => (int8)row-major  */
  for (size_t r = 0; r < row; r++) {
    for (size_t c = 0; c < col; c++) {
      size_t r8div = r / C8NUM, r8mod = r % C8NUM;
      size_t c8div = c / C8NUM, c8mod = c % C8NUM;
      size_t ci = r * stride + c;
      int32_t value = 0;
      for (size_t d = 0; d < deep_4; d++) {
        size_t d4div = d / C4NUM, d4mod = d % C4NUM;
        size_t ai = r8div * deep_4 * C8NUM + d4div * C8NUM * C4NUM + r8mod * C4NUM + d4mod;
        size_t bi = c8div * deep_4 * C8NUM + d4div * C8NUM * C4NUM + c8mod * C4NUM + d4mod;
        value = value + a[ai] * b[bi];
      }
      int32_t cur_input_sum =
        per_channel ? input_sum[c8div * UP_ROUND(row, C8NUM) * C8NUM + r * C8NUM + c8mod] : input_sum[r];
      value -= cur_input_sum;
      value += bias[c];
      int32_t cur_left_shift = per_channel ? left_shift[c] : left_shift[0];
      int32_t cur_right_shift = per_channel ? right_shift[c] : right_shift[0];
      int32_t cur_multiplier = per_channel ? multiplier[c] : multiplier[0];
      value = MultiplyByQuantizedMultiplier(value, cur_multiplier, cur_left_shift, cur_right_shift) + output_zp;
      value = MSMIN(maxi, value);
      value = MSMAX(mini, value);
      dst[ci] = (int8_t)value;
    }
  }
  return;
}

void MatMulInt8_4x16_r(const int8_t *a, const int8_t *b, int8_t *dst, size_t row, size_t col, size_t deep_4,
                       size_t stride, const int32_t *input_sum, const int32_t *bias, const int32_t *left_shift,
                       const int32_t *right_shift, const int32_t *multiplier, int32_t output_zp, int32_t mini,
                       int32_t maxi, size_t per_channel, const int32_t *filter_zp) {
  /*  row4x4-major * row4x16-major => (int8)row-major  */
  for (size_t r = 0; r < row; r++) {
    for (size_t c = 0; c < col; c++) {
      size_t r4div = r / C4NUM, r4mod = r % C4NUM;
      size_t c16div = c / C16NUM, c16mod = c % C16NUM;
      size_t ci = r * stride + c;
      int32_t value = 0;
      for (size_t d = 0; d < deep_4; d++) {
        size_t d4div = d / C4NUM, d4mod = d % C4NUM;
        size_t ai = r4div * deep_4 * C4NUM + d4div * C4NUM * C4NUM + r4mod * C4NUM + d4mod;
        size_t bi = c16div * deep_4 * C16NUM + d4div * C16NUM * C4NUM + c16mod * C4NUM + d4mod;
        value = value + a[ai] * b[bi];
      }
      int32_t cur_input_sum = per_channel ? input_sum[r] * filter_zp[c] : input_sum[r];
      value -= cur_input_sum;
      value += bias[c];
      int32_t cur_left_shift = per_channel ? left_shift[c] : left_shift[0];
      int32_t cur_right_shift = per_channel ? right_shift[c] : right_shift[0];
      int32_t cur_multiplier = per_channel ? multiplier[c] : multiplier[0];
      value = MultiplyByQuantizedMultiplier(value, cur_multiplier, cur_left_shift, cur_right_shift) + output_zp;
      value = MSMIN(maxi, value);
      value = MSMAX(mini, value);
      dst[ci] = (int8_t)value;
    }
  }
  return;
}

#ifdef ENABLE_ARM64
void PackInput4x4AndInputSumPert_arm64(const int8_t *src_ic, int8_t *pack_ic, int32_t *input_sum_r, size_t src_stride,
                                       size_t ic_4div, size_t ic_4res, int32_t filter_zp) {
  asm volatile(
    "dup v2.4s, wzr \n"
    "mov x14, %[input_sum_r] \n"
    "dup v3.4s, %w[filter_zp]  \n"

    "mov x10, %[src_ic] \n"
    "mov x11, %[pack_ic] \n"

    "mov x15, #0 \n"
    "1: \n"
    "cmp x15, %[ic_4div] \n"
    "add x15, x15, #4\n"
    "mov x12, x10 \n"
    "add x10, x10, #4\n"
    "blt 2f \n"
    "cmp %[ic_4res], #0\n"
    "beq 6f \n"
    "cmp %[ic_4res], #1\n"
    "beq 3f \n"
    "cmp %[ic_4res], #2\n"
    "beq 4f \n"
    "cmp %[ic_4res], #3\n"
    "beq 5f \n"

    "2: \n"
    "ld1 {v0.s}[0], [x12], %[src_stride]\n"
    "ld1 {v0.s}[1], [x12], %[src_stride]\n"
    "ld1 {v0.s}[2], [x12], %[src_stride]\n"
    "ld1 {v0.s}[3], [x12], %[src_stride]\n"

    "st1 {v0.16b}, [x11], #16\n"

    "saddlp v1.8h, v0.16b \n"
    "saddlp v0.4s, v1.8h \n"
    "add v2.4s, v2.4s, v0.4s \n"
    "b 1b \n"

    "3: \n" /* ic res 1 */
    "dup v0.4s, wzr \n"

    "ld1 {v0.b}[0],  [x12], %[src_stride]\n"
    "ld1 {v0.b}[4],  [x12], %[src_stride]\n"
    "ld1 {v0.b}[8],  [x12], %[src_stride]\n"
    "ld1 {v0.b}[12], [x12], %[src_stride]\n"

    "st1 {v0.16b}, [x11], #16\n"
    "saddlp v1.8h, v0.16b \n"
    "saddlp v0.4s, v1.8h \n"
    "add v2.4s, v2.4s, v0.4s \n"
    "b 6f \n"

    "4: \n" /* ic res 2 */
    "dup v0.4s, wzr \n"

    "ld1 {v0.h}[0], [x12], %[src_stride]\n"
    "ld1 {v0.h}[2], [x12], %[src_stride]\n"
    "ld1 {v0.h}[4], [x12], %[src_stride]\n"
    "ld1 {v0.h}[6], [x12], %[src_stride]\n"

    "st1 {v0.16b}, [x11], #16\n"
    "saddlp v1.8h, v0.16b \n"
    "saddlp v0.4s, v1.8h \n"
    "add v2.4s, v2.4s, v0.4s \n"
    "b 6f \n"

    "5: \n" /* ic res 3 */
    "dup v0.4s, wzr \n"
    "add x13, x12, #2 \n"

    "ld1 {v0.h}[0], [x12], %[src_stride]\n"
    "ld1 {v0.b}[2], [x13], %[src_stride]\n"
    "ld1 {v0.h}[2], [x12], %[src_stride]\n"
    "ld1 {v0.b}[6], [x13], %[src_stride]\n"
    "ld1 {v0.h}[4], [x12], %[src_stride]\n"
    "ld1 {v0.b}[10], [x13], %[src_stride]\n"
    "ld1 {v0.h}[6], [x12], %[src_stride]\n"
    "ld1 {v0.b}[14], [x13], %[src_stride]\n"

    "st1 {v0.16b}, [x11], #16\n"
    "saddlp v1.8h, v0.16b \n"
    "saddlp v0.4s, v1.8h \n"
    "add v2.4s, v2.4s, v0.4s \n"
    "b 6f \n"

    "6: \n"
    "mul v2.4s, v2.4s, v3.4s \n"

    "st1 {v2.4s}, [x14], #16 \n"

    :
    : [src_ic] "r"(src_ic), [pack_ic] "r"(pack_ic), [input_sum_r] "r"(input_sum_r), [src_stride] "r"(src_stride),
      [ic_4div] "r"(ic_4div), [ic_4res] "r"(ic_4res), [filter_zp] "r"(filter_zp)
    : "x10", "x11", "x12", "x13", "x14", "x15", "v0", "v1", "v2", "v3");
  return;
}
#endif
void PackInput4x4AndInputSumPert(const int8_t *src_input, int8_t *packed_input, int32_t *input_sum,
                                 size_t input_channel, size_t plane_size, int32_t filter_zp) {
  size_t ic4 = UP_ROUND(input_channel, C4NUM);
  size_t hw4 = UP_ROUND(plane_size, C4NUM);
  size_t hw_4div = plane_size / C4NUM * C4NUM;
  size_t ic_4div = input_channel / C4NUM * C4NUM;

  const int8_t *src_r = src_input;
  int8_t *pack_r = packed_input;
  /* per layer */
  for (size_t hwi = 0; hwi < hw_4div; hwi += C4NUM) {
    const int8_t *src_ic = src_r;
    int8_t *pack_ic = pack_r;
    int32_t *input_sum_r = input_sum + hwi;
#ifdef ENABLE_ARM64
    size_t src_stride = input_channel;
    size_t ic_4res = input_channel - ic_4div;
    PackInput4x4AndInputSumPert_arm64(src_ic, pack_ic, input_sum_r, src_stride, ic_4div, ic_4res, filter_zp);
#else
    int32_t tmp_sum_value[4] = {0};
    for (size_t ici = 0; ici < ic_4div; ici += C4NUM) {
      for (size_t i = 0; i < C4NUM; i++) {
        tmp_sum_value[i] += src_ic[0 + i * input_channel];
        tmp_sum_value[i] += src_ic[1 + i * input_channel];
        tmp_sum_value[i] += src_ic[2 + i * input_channel];
        tmp_sum_value[i] += src_ic[3 + i * input_channel];
        pack_ic[0 + i * C4NUM] = src_ic[0 + i * input_channel];
        pack_ic[1 + i * C4NUM] = src_ic[1 + i * input_channel];
        pack_ic[2 + i * C4NUM] = src_ic[2 + i * input_channel];
        pack_ic[3 + i * C4NUM] = src_ic[3 + i * input_channel];
      }
      src_ic += C4NUM;
      pack_ic += C4NUM * C4NUM;
    }
    for (size_t ici = ic_4div; ici < input_channel; ici += 1) {
      for (size_t i = 0; i < C4NUM; i++) {
        tmp_sum_value[i] += src_ic[i * input_channel];
        pack_ic[i * C4NUM] = src_ic[i * input_channel];
      }
      src_ic += 1;
      pack_ic += 1;
    }

    for (size_t ici = input_channel; ici < ic4; ici += 1) {
      for (size_t i = 0; i < C4NUM; i++) {
        pack_ic[i * C4NUM] = 0;
      }
      pack_ic += 1;
    }

    for (size_t i = 0; i < C4NUM; i++) {
      input_sum_r[i] = tmp_sum_value[i] * filter_zp;
    }
#endif
    src_r += input_channel * C4NUM;
    pack_r += ic4 * C4NUM;
  }

  if (hw_4div != plane_size) {
    (void)memset(pack_r, 0, C4NUM * ic4);
    for (size_t hwi = hw_4div; hwi < plane_size; hwi += 1) {
      int32_t tmp_sum_value = 0;
      const int8_t *src_ic = src_r;
      int8_t *pack_ic = pack_r;
      for (size_t ici = 0; ici < ic_4div; ici += C4NUM) {
        tmp_sum_value += src_ic[0];
        tmp_sum_value += src_ic[1];
        tmp_sum_value += src_ic[2];
        tmp_sum_value += src_ic[3];
        pack_ic[0] = src_ic[0];
        pack_ic[1] = src_ic[1];
        pack_ic[2] = src_ic[2];
        pack_ic[3] = src_ic[3];
        src_ic += C4NUM;
        pack_ic += C4NUM * C4NUM;
      }
      for (size_t ici = ic_4div; ici < input_channel; ici += 1) {
        tmp_sum_value += src_ic[0];
        pack_ic[0] = src_ic[0];
        src_ic += 1;
        pack_ic += 1;
      }
      input_sum[hwi] = tmp_sum_value * filter_zp;
      src_r += input_channel;
      pack_r += C4NUM;
    }
    for (size_t hwi = plane_size; hwi < hw4; hwi++) {
      input_sum[hwi] = 0;
    }
  }
  return;
}

#ifdef ENABLE_ARM64
void PackInput2Col4x4AndInputSumPert_arm64(const int8_t *src_ic, int8_t *packed_ic, int32_t *input_sum, int row,
                                           size_t row_stride, int32_t filter_zp) {
  asm volatile(
    "ld1 {v12.4s}, [%[input_sum]]\n"
    "mov w10, %w[row]\n"
    "mov x11, %[src_ic]\n"
    "mov x12, %[packed_ic]\n"
    "cmp w10, wzr\n"
    "beq 1f\n"
    "2:\n"
    "subs w10, w10, #4\n"
    "ld1 {v0.s}[0], [x11], %[row_stride]\n"
    "ld1 {v1.s}[0], [x11], %[row_stride]\n"
    "ld1 {v0.s}[1], [x11], %[row_stride]\n"
    "ld1 {v1.s}[1], [x11], %[row_stride]\n"
    "zip1 v2.8b, v0.8b, v1.8b\n"
    "zip2 v3.8b, v0.8b, v1.8b\n"
    "zip1 v4.4h, v2.4h, v3.4h\n"
    "zip2 v5.4h, v2.4h, v3.4h\n"
    "st1 {v4.4h, v5.4h}, [x12], #16\n"

    // The low and high halves contain rows 0/1 and 2/3 respectively. Keep all four column sums across tiles.
    "saddl v6.8h, v0.8b, v1.8b\n"
    "saddw v12.4s, v12.4s, v6.4h\n"
    "saddw2 v12.4s, v12.4s, v6.8h\n"
    "bgt 2b\n"
    "1:\n"
    "st1 {v12.4s}, [%[input_sum]]\n"

    :
    : [src_ic] "r"(src_ic), [packed_ic] "r"(packed_ic), [input_sum] "r"(input_sum), [row] "r"(row),
      [row_stride] "r"(row_stride), [filter_zp] "r"(filter_zp)
    : "memory", "w10", "x11", "x12", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v12");

  return;
}
#endif

// For matmul input a transpose case
void PackInput2Col4x4AndInputSumPert(const int8_t *src_input, int8_t *packed_input, int32_t *input_sum, int row,
                                     int col, int row_stride, int32_t filter_zp) {
  const int row_tile = C4NUM;
  int row_align = UP_ROUND(row, row_tile);
  int row_div = row / row_tile * row_tile;
  const int row_res = row - row_div;

  const int col_tile = C4NUM;
  int col_div = col / col_tile * col_tile;
  const int col_res = col - col_div;

  const int8_t *src_ic = NULL;
  int8_t *packed_ic = NULL;
  int32_t *tmp_sum = NULL;
  for (int c = 0; c < col_div; c += C4NUM) {
    int r = 0;
    src_ic = src_input + c;
    packed_ic = packed_input + c * row_align;
    tmp_sum = input_sum + c;
#ifdef ENABLE_ARM64
    PackInput2Col4x4AndInputSumPert_arm64(src_ic, packed_ic, tmp_sum, row_div, row_stride, filter_zp);
    packed_ic += C4NUM * row_div;
    src_ic += row_div * row_stride;
#else
    for (; r < row_div; r += C4NUM) {
      for (int i = 0; i < row_tile; i++) {
        packed_ic[0 * row_tile + i] = src_ic[i * row_stride + 0];
        packed_ic[1 * row_tile + i] = src_ic[i * row_stride + 1];
        packed_ic[2 * row_tile + i] = src_ic[i * row_stride + 2];
        packed_ic[3 * row_tile + i] = src_ic[i * row_stride + 3];

        tmp_sum[0] += src_ic[i * row_stride + 0];
        tmp_sum[1] += src_ic[i * row_stride + 1];
        tmp_sum[2] += src_ic[i * row_stride + 2];
        tmp_sum[3] += src_ic[i * row_stride + 3];
      }
      packed_ic += C16NUM;
      src_ic += row_tile * row_stride;
    }
#endif

    for (r = 0; r < row_res; ++r) {
      for (int i = 0; i < C4NUM; ++i) {
        packed_ic[i * row_tile + r] = src_ic[r * row_stride + i];
        tmp_sum[i] += src_ic[r * row_stride + i];
      }
    }
  }
  if (col_res == 0) {
    for (int i = 0; i < col; ++i) {
      input_sum[i] *= filter_zp;
    }
    return;
  }
  src_ic = src_input + col_div;
  packed_ic = packed_input + row_align * col_div;
  tmp_sum = input_sum + col_div;
  for (int r = 0; r < row_div; r += row_tile) {
    for (int i = 0; i < col_res; ++i) {
      packed_ic[i * row_tile + 0] = src_ic[0 * row_stride + i];
      packed_ic[i * row_tile + 1] = src_ic[1 * row_stride + i];
      packed_ic[i * row_tile + 2] = src_ic[2 * row_stride + i];
      packed_ic[i * row_tile + 3] = src_ic[3 * row_stride + i];

      tmp_sum[i] += src_ic[0 * row_stride + i];
      tmp_sum[i] += src_ic[1 * row_stride + i];
      tmp_sum[i] += src_ic[2 * row_stride + i];
      tmp_sum[i] += src_ic[3 * row_stride + i];
    }
    src_ic += row_tile * row_stride;
    packed_ic += row_tile * col_tile;
  }

  for (int r = 0; r < row_res; ++r) {
    for (int c = 0; c < col_res; ++c) {
      packed_ic[c * row_tile + r] = src_ic[r * row_stride + c];
      tmp_sum[c] += src_ic[r * row_stride + c];
    }
  }

  for (int i = 0; i < col; ++i) {
    input_sum[i] *= filter_zp;
  }
}

void RowMajor2Col16x4MajorInt8(const int8_t *src, int8_t *dst, int row, int col) {
  int row_16 = UP_ROUND(row, C16NUM);
  int stride = sizeof(int8_t) * 16 * 4;
  for (int r = 0; r < row_16; ++r) {
    for (int c = 0; c < col; ++c) {
      int stride_idx = c / 4 * (row_16 / 16) + r / 16;
      if (r >= row) {
        dst[stride * stride_idx + c % 4 * 16 + r % 16] = 0;
      } else {
        int src_idx = r * col + c;
        dst[stride * stride_idx + c % 4 * 16 + r % 16] = src[src_idx];
      }
    }
  }
}

void RowMajor2Col4x4MajorInt8(const int8_t *src, int row, int col, int8_t *dst) {
  int row_4 = UP_ROUND(row, C4NUM);
  int stride = C4NUM * C4NUM;
  for (int r = 0; r < row_4; ++r) {
    for (int c = 0; c < col; ++c) {
      int stride_idx = c / C4NUM * (row_4 / C4NUM) + r / C4NUM;
      if (r >= row) {
        dst[stride * stride_idx + c % C4NUM * C4NUM + r % C4NUM] = 0;
      } else {
        int src_idx = r * col + c;
        dst[stride * stride_idx + c % C4NUM * C4NUM + r % C4NUM] = src[src_idx];
      }
    }
  }
}

void RowMajor2Col4x16MajorPartInt8(const int8_t *src, int8_t *dst, int row, int col, int cur_oc) {
  int row_4 = UP_ROUND(row, C4NUM);
  int stride = C16NUM * C4NUM;
  for (int r = 0; r < row_4; ++r) {
    for (int c = 0; c < cur_oc; ++c) {
      int stride_idx = c / C16NUM * (row_4 / C4NUM) + r / C4NUM;
      if (r >= row) {
        dst[stride * stride_idx + c % C16NUM * C4NUM + r % C4NUM] = 0;
      } else {
        int src_idx = r * col + c;
        dst[stride * stride_idx + c % C16NUM * C4NUM + r % C4NUM] = src[src_idx];
      }
    }
  }
}

void RowMajor2Col4x16MajorInt8(const int8_t *src, int8_t *dst, int row, int col) {
  int row_4 = UP_ROUND(row, C4NUM);
  int stride = C16NUM * C4NUM;
  for (int r = 0; r < row_4; ++r) {
    for (int c = 0; c < col; ++c) {
      int stride_idx = c / C16NUM * (row_4 / C4NUM) + r / C4NUM;
      if (r >= row) {
        dst[stride * stride_idx + c % C16NUM * C4NUM + r % C4NUM] = 0;
      } else {
        int src_idx = r * col + c;
        dst[stride * stride_idx + c % C16NUM * C4NUM + r % C4NUM] = src[src_idx];
      }
    }
  }
}

void CalcInputSums(const int8_t *input, int row, int col, int weight_zp, int32_t *dst, DataOrder order) {
  for (int r = 0; r < row; ++r) {
    int sum = 0;
    for (int c = 0; c < col; ++c) {
      if (order == RowMajor) {
        sum += input[r * col + c];
      } else {
        sum += input[c * row + r];
      }
    }
    sum *= weight_zp;
    dst[r] = sum;
  }
}

// dst: bias + depth*input_zp*weight_zp - input_zp*weight_col_sums
void CalcWeightBiasSums(const int8_t *weight, int row, int col, int input_zp, const int32_t *weight_zp_ptr,
                        const int32_t *bias, int32_t *dst, DataOrder order, bool filter_per_channel) {
  for (int c = 0; c < col; ++c) {
    int sum = 0;
    for (int r = 0; r < row; ++r) {
      if (order == RowMajor) {
        sum += weight[r * col + c];
      } else {
        sum += weight[c * row + r];
      }
    }
    int weight_zp = filter_per_channel ? weight_zp_ptr[c] : weight_zp_ptr[0];
    dst[c] = row * input_zp * weight_zp - input_zp * sum;
    if (bias != NULL) {
      dst[c] += bias[c];
    }
  }
}

void CalcPartWeightBiasSums(const int8_t *weight, int row, int stride, int cur_col, int input_zp,
                            const int32_t *weight_zp_ptr, const int32_t *bias, int32_t *dst, DataOrder order,
                            bool filter_per_channel) {
  for (int c = 0; c < cur_col; ++c) {
    int sum = 0;
    for (int r = 0; r < row; ++r) {
      if (order == RowMajor) {
        sum += weight[r * stride + c];
      } else {
        sum += weight[c * row + r];
      }
    }
    int weight_zp = filter_per_channel ? weight_zp_ptr[c] : weight_zp_ptr[0];
    dst[c] = row * input_zp * weight_zp - input_zp * sum;
    if (bias != NULL) {
      dst[c] += bias[c];
    }
  }
}

void RepackWeight(const int8_t *src_weight, int8_t *dst_weight, int batch, int deep, int col) {
  for (int b = 0; b < batch; ++b) {
    const int8_t *src_batch = src_weight + (size_t)b * deep * col;
    int8_t *dst_batch = dst_weight + (size_t)b * deep * col;
    for (int r = 0; r < deep; ++r) {
      for (int c = 0; c < col; ++c) {
        dst_batch[(size_t)c * deep + r] = src_batch[(size_t)r * col + c];
      }
    }
  }
}

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif
