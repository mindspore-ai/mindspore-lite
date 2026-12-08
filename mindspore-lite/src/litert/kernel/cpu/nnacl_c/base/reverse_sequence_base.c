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

#include "nnacl_c/base/reverse_sequence_base.h"

const int32_t kInputDataInt8Min = -128;
const int32_t kInputDataInt8Max = 127;

void ReverseSequenceInt8(const int8_t *input0, const void *input1, int8_t *output, ReverseSequenceParameter *para,
                         const ReverseSequenceQuantArg *quant_param) {
  int seq_stride = para->input_stride_[para->seq_axis_];
  double alpha = quant_param->alpha_;
  int z1 = quant_param->zp_in_;
  int z2 = quant_param->zp_out_;
  memset(output, (int8_t)z2, para->total_data_size_);
  for (int i = 0; i < para->outer_count_; ++i) {
    const int8_t *in = input0 + i * para->outer_stride_;
    int8_t *out = output + i * para->outer_stride_;
    for (int batch = 0; batch < para->input_shape0_[para->batch_axis_]; batch++) {
      const int8_t *in_batch = in + batch * para->input_stride_[para->batch_axis_];
      int8_t *out_batch = out + batch * para->output_stride_[para->batch_axis_];
      int32_t seq_length = para->is_seq_length_int32_ ? *((int32_t *)input1 + batch) : *((int64_t *)input1 + batch);
      NNACL_CHECK_TRUE_RET_VOID(seq_length >= 0);
      NNACL_CHECK_TRUE_RET_VOID(seq_length <= para->input_shape0_[para->seq_axis_]);
      if (!seq_length) {
        continue;
      }
      for (int n = 0; n < seq_length; ++n) {
        const int8_t *in_seq = in_batch + (seq_length - 1 - n) * seq_stride;
        int8_t *out_seq = out_batch + n * seq_stride;
        for (int j = 0; j < para->inner_count_; ++j) {
          for (int b = 0; b < para->copy_byte_size_; b++) {
            int32_t tmp = round(alpha * (in_seq[j * para->inner_stride_ + b] - z1)) + z2;
            tmp = tmp > kInputDataInt8Max ? kInputDataInt8Max : tmp;
            tmp = tmp < kInputDataInt8Min ? kInputDataInt8Min : tmp;
            out_seq[j * para->inner_stride_ + b] = (int8_t)tmp;
          }
        }
      }
      for (int n = seq_length; n < para->input_shape0_[para->seq_axis_]; n++) {
        const int8_t *in_seq = in_batch + n * seq_stride;
        int8_t *out_seq = out_batch + n * seq_stride;
        for (int j = 0; j < para->inner_count_; ++j) {
          for (int b = 0; b < para->copy_byte_size_; b++) {
            int32_t tmp = round(alpha * (in_seq[j * para->inner_stride_ + b] - z1)) + z2;
            tmp = tmp > kInputDataInt8Max ? kInputDataInt8Max : tmp;
            tmp = tmp < kInputDataInt8Min ? kInputDataInt8Min : tmp;
            out_seq[j * para->inner_stride_ + b] = (int8_t)tmp;
          }
        }
      }
    }
  }
}
