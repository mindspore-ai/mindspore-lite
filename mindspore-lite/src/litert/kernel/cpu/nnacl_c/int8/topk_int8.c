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

#include "nnacl_c/int8/topk_int8.h"

static int CompareIndicesInt8(int32_t lhs, int32_t rhs) {
  if (lhs > rhs) {
    return 1;
  }
  if (lhs < rhs) {
    return -1;
  }
  return 0;
}

static int TopkNodeInt8DescendCmp(const void *a, const void *b) {
  const TopkNodeInt8 *lhs = (const TopkNodeInt8 *)a;
  const TopkNodeInt8 *rhs = (const TopkNodeInt8 *)b;
  if (lhs->element > rhs->element) {
    return -1;
  }
  if (lhs->element < rhs->element) {
    return 1;
  }
  return CompareIndicesInt8(lhs->index, rhs->index);
}

static int TopkNodeInt8AscendCmp(const void *a, const void *b) {
  const TopkNodeInt8 *lhs = (const TopkNodeInt8 *)a;
  const TopkNodeInt8 *rhs = (const TopkNodeInt8 *)b;
  if (lhs->element < rhs->element) {
    return -1;
  }
  if (lhs->element > rhs->element) {
    return 1;
  }
  return CompareIndicesInt8(lhs->index, rhs->index);
}

static int TopkNodeInt8IndexCmp(const void *a, const void *b) {
  return CompareIndicesInt8(((const TopkNodeInt8 *)a)->index, ((const TopkNodeInt8 *)b)->index);
}

void TopkInt8(int8_t *input_data, int8_t *output_data, int32_t *output_index, TopkParameter *parameter) {
  int dim_size = parameter->dim_size_;
  int outer_loop_num = parameter->outer_loop_num_;
  int inner_loop_num = parameter->inner_loop_num_;
  int k = parameter->k_;
  TopkNodeInt8 *top_map = (TopkNodeInt8 *)parameter->topk_node_list_;

  int8_t *cur_input_data = (int8_t *)input_data;
  int8_t *cur_output_data = (int8_t *)output_data;
  int32_t *cur_output_index = output_index;
  for (int i = 0; i < outer_loop_num; i++) {
    int in_offset = i * dim_size * inner_loop_num;
    int out_offset = i * k * inner_loop_num;
    for (int j = 0; j < inner_loop_num; j++) {
      for (int m = 0; m < dim_size; m++) {
        int offset = in_offset + m * inner_loop_num + j;
        top_map[m].element = *(cur_input_data + offset);
        top_map[m].index = m;
      }
      qsort(top_map, dim_size, sizeof(top_map[0]),
            parameter->largest_ ? TopkNodeInt8DescendCmp : TopkNodeInt8AscendCmp);
      if (!parameter->sorted_) {
        qsort(top_map, k, sizeof(top_map[0]), TopkNodeInt8IndexCmp);
      }
      for (int m = 0; m < k; m++) {
        int offset = out_offset + m * inner_loop_num + j;
        cur_output_data[offset] = top_map[m].element;
        cur_output_index[offset] = top_map[m].index;
      }
    }
  }
}
