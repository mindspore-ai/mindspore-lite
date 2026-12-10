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

#include "litert/allocator_dispatch.h"
#include "nnacl_c/kernel/where.h"
#include "nnacl_c/kernel/default_kernel_base.h"
#include "nnacl_c/common_func.h"
#include "nnacl_c/tensor_c_utils.h"
#include "nnacl_c/fp32/where_fp32.h"
#ifndef OP_INT8_CLIP
#include "nnacl_c/int8/where_int8.h"
#endif
#ifdef ENABLE_FP16
#include "nnacl_c/fp16/where_fp16.h"
#endif
#include "nnacl_c/base/broadcast_to.h"

int WhereExcuteFp16(WhereStruct *where, int task_id) {
#ifdef ENABLE_FP16
  WhereWithTripleInputsFp16((float16_t *)where->x_, (float16_t *)where->y_, (float16_t *)where->output_, &where->args_,
                            task_id, where->base_.thread_nr_);
  return NNACL_OK;
#endif
  return NNACL_DISABLE_FP16;
}

int WhereExcute(WhereStruct *where, int task_id) {
  WhereWithTripleInputs((float *)where->x_, (float *)where->y_, (float *)where->output_, &where->args_, task_id,
                        where->base_.thread_nr_);
  return NNACL_OK;
}

int WhereExcuteInt8(WhereStruct *where, int task_id) {
#ifndef OP_INT8_CLIP
  WhereWithTripleInputsInt8((int8_t *)where->x_, (int8_t *)where->y_, (int8_t *)where->output_, &where->args_, task_id,
                            where->base_.thread_nr_, (const WhereQuantArg *)where->args_.quant_arg_);
  return NNACL_OK;
#endif
  return NNACL_UNSUPPORTED_DATA_TYPE;
}

int WhereRun(void *cdata, int task_id, float l, float r) {
  WhereStruct *where = (WhereStruct *)cdata;
  NNACL_CHECK_NULL_RETURN_ERR(where);

  NNACL_CHECK_NULL_RETURN_ERR(where->x_);
  NNACL_CHECK_NULL_RETURN_ERR(where->y_);
  NNACL_CHECK_NULL_RETURN_ERR(where->output_);
  NNACL_CHECK_NULL_RETURN_ERR(where->args_.condition_);

  if (where->data_type_ == kNumberTypeFloat16) {
    return WhereExcuteFp16(where, task_id);
  }
  if (where->base_.out_[Index0]->data_type_ == kNumberTypeInt8) {
    return WhereExcuteInt8(where, task_id);
  }
  return WhereExcute(where, task_id);
}

static int WhereGetConditionData(TensorC *input, int data_type, void **condition_data) {
  switch (data_type) {
    case kNumberTypeInt32:
    case kNumberTypeFloat32:
    case kNumberTypeBool:
      *condition_data = input->data_;
      NNACL_CHECK_NULL_RETURN_ERR(*condition_data);
      return NNACL_OK;
    default:
      return NNACL_WHERE_CONDITION_DATA_TYPE_ERROR;
  }
}

static int WhereGetConditionValue(int data_type, const void *condition_data, int index, bool *condition) {
  switch (data_type) {
    case kNumberTypeInt32:
      *condition = (bool)(((int32_t *)condition_data)[index]);
      return NNACL_OK;
    case kNumberTypeFloat32:
      *condition = (bool)(((float *)condition_data)[index]);
      return NNACL_OK;
    case kNumberTypeBool:
      *condition = ((bool *)condition_data)[index];
      return NNACL_OK;
    default:
      return NNACL_WHERE_CONDITION_DATA_TYPE_ERROR;
  }
}

static int WhereFillResult(WhereStruct *where, TensorC *input, const int *strides, int32_t *result, int *true_num) {
  void *condition_data = NULL;
  int ret = WhereGetConditionData(input, where->data_type_, &condition_data);
  if (ret != NNACL_OK) {
    return ret;
  }

  int result_index = 0;
  *true_num = 0;
  for (int index = 0; index < where->args_.condition_num_; index++) {
    bool condition = false;
    ret = WhereGetConditionValue(where->data_type_, condition_data, index, &condition);
    if (ret != NNACL_OK) {
      return ret;
    }
    if (!condition) {
      continue;
    }
    (*true_num)++;
    int dim = index;
    for (int j = 0; j < where->args_.rank_; j++) {
      NNACL_CHECK_ZERO_RETURN_ERR(strides[j]);
      result[result_index++] = dim / strides[j];
      dim %= strides[j];
    }
  }
  return NNACL_OK;
}

static void WhereUpdateOutput(WhereStruct *where, int32_t *result, int true_num) {
  TensorC *output = where->base_.out_[OUTPUT_INDEX];
  if (output->data_ != NULL) {
    /* the data should be nullptr */
    where->base_.env_->Free(where->base_.env_->allocator_, output->data_);
  }
  int output_shape[] = {true_num, where->args_.rank_};
  output->shape_changed_ = ShapeEqual(output->shape_, output->shape_size_, output_shape, Num2);
  output->shape_size_ = Num2;
  memcpy(output->shape_, output_shape, Num2 * sizeof(int));

  if (true_num > 0) {
    output->data_ = result;
  }
}

int WhereRunWithSingleInput(WhereStruct *where) {
  TensorC *input = where->base_.in_[FIRST_INPUT];
  void *condition_data = NULL;
  int ret = WhereGetConditionData(input, where->data_type_, &condition_data);
  if (ret != NNACL_OK) {
    return ret;
  }
  WhereArgs *where_args = &where->args_;
  where_args->condition_num_ = NNACLGetElementNum(input);
  where_args->rank_ = input->shape_size_;
  int strides[MAX_SHAPE_SIZE];
  ret = ComputeStrides(input->shape_, strides, where_args->rank_);
  if (ret != NNACL_OK) {
    return ret;
  }
  NNACL_CHECK_INT_MUL_NOT_OVERFLOW(where_args->condition_num_, where_args->rank_, NNACL_ERR);
  int data_num_int = where_args->condition_num_ * where_args->rank_;
  NNACL_CHECK_TRUE_RET(data_num_int >= 0, NNACL_ERR);
  size_t result_size = (size_t)data_num_int * sizeof(int32_t);
  int32_t *result = where->base_.env_->Alloc(where->base_.env_->allocator_, result_size);
  NNACL_MALLOC_CHECK_NULL_RETURN_ERR(result);

  int true_num = 0;
  ret = WhereFillResult(where, input, strides, result, &true_num);
  if (ret != NNACL_OK) {
    where->base_.env_->Free(where->base_.env_->allocator_, result);
    return ret;
  }
  WhereUpdateOutput(where, result, true_num);
  return NNACL_OK;
}

int WhereBroadCastForInput(WhereStruct *where, TensorC *condition, TensorC *x, TensorC *y,
                           void **condition_broadcast_buf, void **x_broadcast_buf, void **y_broadcast_buf,
                           TensorC *output) {
  size_t broad_cast_buf_size = NNACLGetElementNum(output);
  if (output->data_type_ == kNumberTypeFloat32) {
    broad_cast_buf_size *= sizeof(float);
  } else {
    return NNACL_WHERE_BROAD_CAST_FAILED;
  }
  BroadcastShapeInfo condition_info;
  condition_info.input_shape_size_ = condition->shape_size_;
  condition_info.output_shape_size_ = output->shape_size_;
  memcpy(condition_info.input_shape_, condition->shape_, condition->shape_size_ * sizeof(int));
  memcpy(condition_info.output_shape_, output->shape_, output->shape_size_ * sizeof(int));

  BroadcastShapeInfo x_info;
  x_info.input_shape_size_ = x->shape_size_;
  x_info.output_shape_size_ = output->shape_size_;
  memcpy(x_info.input_shape_, x->shape_, x->shape_size_ * sizeof(int));
  memcpy(x_info.output_shape_, output->shape_, output->shape_size_ * sizeof(int));

  BroadcastShapeInfo y_info;
  y_info.input_shape_size_ = y->shape_size_;
  y_info.output_shape_size_ = output->shape_size_;
  memcpy(y_info.input_shape_, y->shape_, y->shape_size_ * sizeof(int));
  memcpy(y_info.output_shape_, output->shape_, output->shape_size_ * sizeof(int));

  *condition_broadcast_buf = where->base_.env_->Alloc(where->base_.env_->allocator_, broad_cast_buf_size);
  if (*condition_broadcast_buf == NULL) {
    return NNACL_WHERE_BROAD_CAST_FAILED;
  }
  BroadcastToSize8(condition->data_, &condition_info, *condition_broadcast_buf);

  *x_broadcast_buf = where->base_.env_->Alloc(where->base_.env_->allocator_, broad_cast_buf_size);
  if (*x_broadcast_buf == NULL) {
    where->base_.env_->Free(where->base_.env_->allocator_, *condition_broadcast_buf);
    return NNACL_WHERE_BROAD_CAST_FAILED;
  }
  BroadcastToSize32(x->data_, &x_info, *x_broadcast_buf);

  *y_broadcast_buf = where->base_.env_->Alloc(where->base_.env_->allocator_, broad_cast_buf_size);
  if (*y_broadcast_buf == NULL) {
    where->base_.env_->Free(where->base_.env_->allocator_, *condition_broadcast_buf);
    where->base_.env_->Free(where->base_.env_->allocator_, *x_broadcast_buf);
    return NNACL_WHERE_BROAD_CAST_FAILED;
  }
  BroadcastToSize32(y->data_, &y_info, *y_broadcast_buf);
  return NNACL_OK;
}

int WhereRunWithTripleInputs(WhereStruct *where) {
  TensorC *condition = where->base_.in_[Index0];
  NNACL_CHECK_NULL_RETURN_ERR(condition);
  TensorC *x = where->base_.in_[Index1];
  NNACL_CHECK_NULL_RETURN_ERR(x);
  TensorC *y = where->base_.in_[Index2];
  NNACL_CHECK_NULL_RETURN_ERR(y);
  TensorC *output = where->base_.out_[Index0];
  NNACL_CHECK_NULL_RETURN_ERR(output);

  int condition_nums = NNACLGetElementNum(condition);
  int x_num = NNACLGetElementNum(x);
  int y_num = NNACLGetElementNum(y);
  int out_num = NNACLGetElementNum(output);
  int num_max = condition_nums > x_num ? condition_nums : (x_num > y_num ? x_num : y_num);

  where->x_ = x->data_;
  where->y_ = y->data_;
  where->output_ = output->data_;

  WhereArgs *args = &where->args_;
  args->condition_ = (const bool *)condition->data_;
  args->condition_num_ = condition_nums;
  args->x_num_ = x_num;
  args->y_num_ = y_num;
  args->max_num_ = num_max;

  void *condition_broadcast_buf = NULL;
  void *x_broadcast_buf = NULL;
  void *y_broadcast_buf = NULL;

  if (out_num < num_max) {
    return NNACL_WHERE_INVALID_OUT_NUM;
  }
  /* Determine element size for x/y broadcast buffers from output dtype */
  int data_elem_size;
  if (output->data_type_ == kNumberTypeInt8) {
    data_elem_size = sizeof(int8_t);
  } else {
    data_elem_size = sizeof(float);
  }
  if (((condition_nums != 1) && (condition_nums != num_max)) || ((x_num != 1) && (x_num != num_max)) ||
      ((y_num != 1) && (y_num != num_max))) {
    if (condition_nums != out_num || x_num != out_num || y_num != out_num) {
      /* Broadcast condition (bool) to output shape using NumPy-style broadcast rules */
      if (condition_nums != out_num && condition_nums != 1) {
        condition_broadcast_buf =
          where->base_.env_->Alloc(where->base_.env_->allocator_, (size_t)out_num * sizeof(bool));
        if (condition_broadcast_buf == NULL) {
          return NNACL_WHERE_BROAD_CAST_FAILED;
        }
        const bool *cond_src = (const bool *)condition->data_;
        bool *cond_dst = (bool *)condition_broadcast_buf;
        int o_rank_bc = output->shape_size_;
        int c_rank = condition->shape_size_;
        for (int i = 0; i < out_num; i++) {
          int remaining = i;
          int cond_idx = 0;
          int cond_stride = 1;
          for (int d = o_rank_bc - 1; d >= 0; d--) {
            int out_dim_val = remaining % output->shape_[d];
            remaining /= output->shape_[d];
            int cd = d - (o_rank_bc - c_rank);
            if (cd >= 0 && condition->shape_[cd] != 1) {
              cond_idx += out_dim_val * cond_stride;
            }
            if (cd >= 0) {
              cond_stride *= condition->shape_[cd];
            }
          }
          cond_dst[i] = cond_src[cond_idx];
        }
        args->condition_ = (const bool *)condition_broadcast_buf;
      }
      /* Broadcast x (data tensor) to output shape when x_num differs from out_num */
      if (x_num != out_num && x_num != 1) {
        x_broadcast_buf = where->base_.env_->Alloc(where->base_.env_->allocator_, (size_t)out_num * data_elem_size);
        if (x_broadcast_buf == NULL) {
          if (condition_broadcast_buf != NULL) {
            where->base_.env_->Free(where->base_.env_->allocator_, condition_broadcast_buf);
            condition_broadcast_buf = NULL;
          }
          return NNACL_WHERE_BROAD_CAST_FAILED;
        }
        char *x_dst = (char *)x_broadcast_buf;
        const char *x_src = (const char *)x->data_;
        int o_rank_x = output->shape_size_;
        int x_rank = x->shape_size_;
        for (int i = 0; i < out_num; i++) {
          int remaining = i;
          int x_idx = 0;
          int x_stride = 1;
          for (int d = o_rank_x - 1; d >= 0; d--) {
            int out_dim_val = remaining % output->shape_[d];
            remaining /= output->shape_[d];
            int xd = d - (o_rank_x - x_rank);
            if (xd >= 0 && x->shape_[xd] != 1) {
              x_idx += out_dim_val * x_stride;
            }
            if (xd >= 0) {
              x_stride *= x->shape_[xd];
            }
          }
          memcpy(x_dst + (size_t)i * data_elem_size, x_src + (size_t)x_idx * data_elem_size, data_elem_size);
        }
      }
      /* Broadcast y (data tensor) to output shape when y_num differs from out_num */
      if (y_num != out_num && y_num != 1) {
        y_broadcast_buf = where->base_.env_->Alloc(where->base_.env_->allocator_, (size_t)out_num * data_elem_size);
        if (y_broadcast_buf == NULL) {
          if (condition_broadcast_buf != NULL) {
            where->base_.env_->Free(where->base_.env_->allocator_, condition_broadcast_buf);
            condition_broadcast_buf = NULL;
          }
          if (x_broadcast_buf != NULL) {
            where->base_.env_->Free(where->base_.env_->allocator_, x_broadcast_buf);
            x_broadcast_buf = NULL;
          }
          return NNACL_WHERE_BROAD_CAST_FAILED;
        }
        char *y_dst = (char *)y_broadcast_buf;
        const char *y_src = (const char *)y->data_;
        int o_rank_y = output->shape_size_;
        int y_rank = y->shape_size_;
        for (int i = 0; i < out_num; i++) {
          int remaining = i;
          int y_idx = 0;
          int y_stride = 1;
          for (int d = o_rank_y - 1; d >= 0; d--) {
            int out_dim_val = remaining % output->shape_[d];
            remaining /= output->shape_[d];
            int yd = d - (o_rank_y - y_rank);
            if (yd >= 0 && y->shape_[yd] != 1) {
              y_idx += out_dim_val * y_stride;
            }
            if (yd >= 0) {
              y_stride *= y->shape_[yd];
            }
          }
          memcpy(y_dst + (size_t)i * data_elem_size, y_src + (size_t)y_idx * data_elem_size, data_elem_size);
        }
      }
      /* Set effective pointers and sizes to output size after broadcasting */
      where->x_ = (x_broadcast_buf != NULL) ? x_broadcast_buf : x->data_;
      where->y_ = (y_broadcast_buf != NULL) ? y_broadcast_buf : y->data_;
      where->output_ = output->data_;
      args->condition_num_ = out_num;
      args->x_num_ = out_num;
      args->y_num_ = out_num;
      args->max_num_ = out_num;
    } else {
      /* The length of three inputs are not equal to 1 or length of output, which is unacceptable */
      return NNACL_WHERE_CONDITION_NUM_INVALID;
    }
    int ret = WhereBroadCastForInput(where, condition, x, y, &condition_broadcast_buf, &x_broadcast_buf,
                                     &y_broadcast_buf, output);
    if (ret != NNACL_OK) {
      return NNACL_WHERE_BROAD_CAST_FAILED;
    }
    int max_num = NNACLGetElementNum(output);
    args->condition_ = (bool *)condition_broadcast_buf;
    where->x_ = x_broadcast_buf;
    where->y_ = y_broadcast_buf;
    where->output_ = output->data_;
    args->condition_num_ = max_num;
    args->x_num_ = max_num;
    args->y_num_ = max_num;
    args->max_num_ = max_num;
  }
  if (num_max <= 0) {
    /* No elements to process — calibration/reshape may pass through with zero-size tensors */
    return NNACL_OK;
  }
  int ret =
    where->base_.env_->ParallelLaunch(where->base_.env_->thread_pool_, WhereRun, where, where->base_.thread_nr_);
  if (condition_broadcast_buf != NULL) {
    where->base_.env_->Free(where->base_.env_->allocator_, condition_broadcast_buf);
    condition_broadcast_buf = NULL;
  }
  if (x_broadcast_buf != NULL) {
    where->base_.env_->Free(where->base_.env_->allocator_, x_broadcast_buf);
    x_broadcast_buf = NULL;
  }
  if (y_broadcast_buf != NULL) {
    where->base_.env_->Free(where->base_.env_->allocator_, y_broadcast_buf);
    y_broadcast_buf = NULL;
  }
  return ret;
}

int WhereCompute(KernelBase *self) {
  WhereStruct *where = (WhereStruct *)self;
  NNACL_CHECK_NULL_RETURN_ERR(where);

  int ret = NNACL_ERR;
  if (self->in_size_ == Num1) {
    ret = WhereRunWithSingleInput(where);
  } else if (self->in_size_ == Num3) {
    ret = WhereRunWithTripleInputs(where);
  } else {
    ret = NNACL_WHERE_INPUT_NUM_INVALID;
  }
  return ret;
}

int WherePrepare(KernelBase *self) {
  NNACL_CHECK_TRUE_RET(self->in_size_ == Num1 || self->in_size_ == Num3, NNACL_WHERE_INPUT_NUM_INVALID);
  NNACL_CHECK_TRUE_RET(self->out_size_ == Num1, NNACL_OUTPUT_TENSOR_ERROR);
  NNACL_CHECK_NULL_RETURN_ERR(self->in_[FIRST_INPUT]);
  NNACL_CHECK_NULL_RETURN_ERR(self->out_[OUTPUT_INDEX]);
  return NNACL_OK;
}

KernelBase *CreateWhere(OpParameter *param, int data_type) {
  WhereStruct *where = (WhereStruct *)MSLiteMalloc(sizeof(WhereStruct));
  NNACL_CHECK_NULL_RETURN_NULL(where);
  memset(where, 0, sizeof(WhereStruct));
  where->data_type_ = data_type;
  where->base_.Prepare = WherePrepare;
  where->base_.Compute = WhereCompute;
  where->base_.Resize = DefaultResize;
  where->base_.Release = DefaultRelease;
  return (KernelBase *)where;
}

REG_KERNEL_CREATOR(PrimType_Where, kNumberTypeBool, CreateWhere)
REG_KERNEL_CREATOR(PrimType_Where, kNumberTypeInt32, CreateWhere)
REG_KERNEL_CREATOR(PrimType_Where, kNumberTypeFloat16, CreateWhere)
REG_KERNEL_CREATOR(PrimType_Where, kNumberTypeFloat32, CreateWhere)
