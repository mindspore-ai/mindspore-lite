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

#include "nnacl_c/kernel/fused_batch_norm.h"
#include <math.h>
#include "litert/allocator_dispatch.h"
#include "nnacl_c/op_base.h"
#include "nnacl_c/kernel/default_kernel_base.h"
#include "nnacl_c/tensor_c_utils.h"
#include "nnacl_c/batchnorm_parameter.h"
#include "nnacl_c/fp32/batchnorm_fp32.h"
#include "nnacl_c/fp32/scale_fp32.h"
#ifdef ENABLE_FP16
#include "nnacl_c/fp16/scale_fp16.h"
#include "nnacl_c/fp16/batchnorm_fp16.h"
#endif

int FusedBatchNormInitScaleParam(FusedBatchNormStruct *fused_batch_norm) {
  ScaleStruct *scale = &fused_batch_norm->scale_param_;
  scale->base_.thread_nr_ = fused_batch_norm->bn_.base_.thread_nr_;

  scale->axis_ = kNHWC_C;
  TensorC *in_tensor = fused_batch_norm->bn_.base_.in_[FIRST_INPUT];
  if (in_tensor->shape_size_ != DIMENSION_4D) {
    return NNACL_FUSED_BATCH_NORM_NO_CHANGE;
  }

  scale->outer_size_ = 1;
  for (int i = 0; i < scale->axis_; i++) {
    scale->outer_size_ *= in_tensor->shape_[i];
  }
  scale->axis_size_ = in_tensor->shape_[Index3];
  scale->inner_size_ = 1;
  return NNACL_OK;
}

void FusedBatchNormCalculateScaleF32(FusedBatchNormStruct *fbn, const void *scale_data, const void *bias_data,
                                     const void *mean_data, const void *var_data, float eps, int kernel_num) {
  float *fp32_scale_origin = (float *)scale_data;
  float *fp32_var_origin = (float *)var_data;
  float *fp32_bias_origin = (float *)bias_data;
  float *fp32_mean_origin = (float *)mean_data;

  float *fp32_scale = (float *)fbn->scale_;
  for (int i = 0; i < kernel_num; i++) {
    fp32_scale[i] = fp32_scale_origin[i] / sqrtf(fp32_var_origin[i] + eps);
  }

  float *fp32_offset = (float *)fbn->offset_;
  for (int i = 0; i < kernel_num; i++) {
    fp32_offset[i] = fp32_bias_origin[i] - fp32_mean_origin[i] * fp32_scale[i];
  }
}

void FusedBatchNormCalculateScaleF16(FusedBatchNormStruct *fbn, const void *scale_data, const void *bias_data,
                                     const void *mean_data, const void *var_data, float eps, int kernel_num) {
#ifdef ENABLE_FP16
  float16_t *fp16_scale_origin = (float16_t *)scale_data;
  float16_t *fp16_var_origin = (float16_t *)var_data;
  float16_t *fp16_bias_origin = (float16_t *)bias_data;
  float16_t *fp16_mean_origin = (float16_t *)mean_data;

  float16_t *fp16_scale = (float16_t *)fbn->scale_;
  for (int i = 0; i < kernel_num; i++) {
    fp16_scale[i] = fp16_scale_origin[i] / sqrtf(fp16_var_origin[i] + eps);
  }

  float16_t *fp16_offset = (float16_t *)fbn->offset_;
  for (int i = 0; i < kernel_num; i++) {
    fp16_offset[i] = fp16_bias_origin[i] - fp16_mean_origin[i] * fp16_scale[i];
  }
#endif
}

void FusedBatchNormRunFp16(FusedBatchNormStruct *fused_batch_norm, int task_id) {
#ifdef ENABLE_FP16
  void *in_data = fused_batch_norm->bn_.base_.in_[FIRST_INPUT]->data_;
  void *out_data = fused_batch_norm->bn_.base_.out_[OUTPUT_INDEX]->data_;

  if (fused_batch_norm->is_scale_) {
    DoScaleFp16((float16_t *)in_data, (float16_t *)out_data, (float16_t *)fused_batch_norm->scale_,
                (float16_t *)fused_batch_norm->offset_, task_id, &fused_batch_norm->scale_param_);
  } else {
    FusedBatchNormFp16((float16_t *)in_data, (float16_t *)fused_batch_norm->scale_,
                       (float16_t *)fused_batch_norm->offset_, (float16_t *)fused_batch_norm->bn_.mean_,
                       (float16_t *)fused_batch_norm->bn_.variance_, &fused_batch_norm->bn_, task_id,
                       fused_batch_norm->bn_.base_.thread_nr_, (float16_t *)out_data);
  }
#endif
}

int FusedBatchNormBatchnorm2Scale(FusedBatchNormStruct *fused_batch_norm, const void *scale_data, const void *bias_data,
                                  const void *mean_data, const void *var_data, float eps, int kernel_num) {
  int ret = FusedBatchNormInitScaleParam(fused_batch_norm);
  if (ret != NNACL_OK) {
    return ret;
  }

  ExecEnv *env = fused_batch_norm->bn_.base_.env_;
  TensorC *scale_tensor = fused_batch_norm->bn_.base_.in_[SECOND_INPUT];
  fused_batch_norm->scale_ = env->Alloc(env->allocator_, NNACLGetSize(scale_tensor));
  NNACL_MALLOC_CHECK_NULL_RETURN_ERR(fused_batch_norm->scale_);
  TensorC *offset_tensor = fused_batch_norm->bn_.base_.in_[THIRD_INPUT];
  fused_batch_norm->offset_ = env->Alloc(env->allocator_, NNACLGetSize(offset_tensor));
  NNACL_MALLOC_CHECK_NULL_RETURN_ERR(fused_batch_norm->offset_);

  // new scale: -scale / sqrt(variance + eps)
  // new bias: -scale * mean / sqrt(variance + eps) + bias
  if (fused_batch_norm->bn_.data_type_ == kNumberTypeFloat16) {
    FusedBatchNormCalculateScaleF16(fused_batch_norm, scale_data, bias_data, mean_data, var_data, eps, kernel_num);
  } else {
    FusedBatchNormCalculateScaleF32(fused_batch_norm, scale_data, bias_data, mean_data, var_data, eps, kernel_num);
  }

  fused_batch_norm->is_scale_ = true;
  return NNACL_OK;
}

static void FusedBatchNormFreeConstBuffers(FusedBatchNormStruct *fused_batch_norm) {
  ExecEnv *env = fused_batch_norm->bn_.base_.env_;
  if (fused_batch_norm->scale_ != NULL) {
    env->Free(env->allocator_, fused_batch_norm->scale_);
    fused_batch_norm->scale_ = NULL;
  }
  if (fused_batch_norm->offset_ != NULL) {
    env->Free(env->allocator_, fused_batch_norm->offset_);
    fused_batch_norm->offset_ = NULL;
  }
  if (fused_batch_norm->bn_.mean_ != NULL) {
    env->Free(env->allocator_, fused_batch_norm->bn_.mean_);
    fused_batch_norm->bn_.mean_ = NULL;
  }
  if (fused_batch_norm->bn_.variance_ != NULL) {
    env->Free(env->allocator_, fused_batch_norm->bn_.variance_);
    fused_batch_norm->bn_.variance_ = NULL;
  }
  fused_batch_norm->is_scale_ = false;
}

int FusedBatchNormInitConstTensor(FusedBatchNormStruct *fused_batch_norm) {
  FusedBatchNormFreeConstBuffers(fused_batch_norm);
  TensorC *scale_tensor = fused_batch_norm->bn_.base_.in_[SECOND_INPUT];
  TensorC *offset_tensor = fused_batch_norm->bn_.base_.in_[THIRD_INPUT];
  TensorC *mean_tensor = fused_batch_norm->bn_.base_.in_[FOURTH_INPUT];
  TensorC *variance_tensor = fused_batch_norm->bn_.base_.in_[FIFTH_INPUT];

  if (!fused_batch_norm->bn_.base_.train_session_) {
    int ret = FusedBatchNormBatchnorm2Scale(
      fused_batch_norm, (float *)scale_tensor->data_, (float *)offset_tensor->data_, (float *)mean_tensor->data_,
      (float *)variance_tensor->data_, fused_batch_norm->bn_.epsilon_, NNACLGetElementNum(scale_tensor));
    if (ret == NNACL_OK) {
      return NNACL_OK;
    } else {
      fused_batch_norm->bn_.base_.Release(&fused_batch_norm->bn_.base_);
      if (ret != NNACL_FUSED_BATCH_NORM_NO_CHANGE) {
        return NNACL_FUSED_BATCH_NORM_TO_SCALE_FAILED;
      }
    }
  }

  ExecEnv *env = fused_batch_norm->bn_.base_.env_;
  fused_batch_norm->scale_ = env->Alloc(env->allocator_, NNACLGetSize(scale_tensor));
  NNACL_MALLOC_CHECK_NULL_RETURN_ERR(fused_batch_norm->scale_);
  (void)memcpy(fused_batch_norm->scale_, scale_tensor->data_, NNACLGetSize(scale_tensor));
  fused_batch_norm->offset_ = env->Alloc(env->allocator_, NNACLGetSize(offset_tensor));
  NNACL_MALLOC_CHECK_NULL_RETURN_ERR(fused_batch_norm->offset_);
  (void)memcpy(fused_batch_norm->offset_, offset_tensor->data_, NNACLGetSize(offset_tensor));
  fused_batch_norm->bn_.mean_ = env->Alloc(env->allocator_, NNACLGetSize(mean_tensor));
  NNACL_MALLOC_CHECK_NULL_RETURN_ERR(fused_batch_norm->bn_.mean_);
  (void)memcpy(fused_batch_norm->bn_.mean_, mean_tensor->data_, NNACLGetSize(mean_tensor));
  fused_batch_norm->bn_.variance_ = env->Alloc(env->allocator_, NNACLGetSize(variance_tensor));
  NNACL_MALLOC_CHECK_NULL_RETURN_ERR(fused_batch_norm->bn_.variance_);
  (void)memcpy(fused_batch_norm->bn_.variance_, variance_tensor->data_, NNACLGetSize(variance_tensor));
  return NNACL_OK;
}

void FusedBatchNormRunFp32(FusedBatchNormStruct *fused_batch_norm, int task_id) {
  void *in_data = fused_batch_norm->bn_.base_.in_[FIRST_INPUT]->data_;
  void *out_data = fused_batch_norm->bn_.base_.out_[OUTPUT_INDEX]->data_;

  if (fused_batch_norm->is_scale_) {
    DoScale((float *)in_data, (float *)out_data, (float *)fused_batch_norm->scale_, (float *)fused_batch_norm->offset_,
            task_id, &fused_batch_norm->scale_param_);
  } else {
    FusedBatchNormFp32((float *)in_data, (float *)fused_batch_norm->scale_, (float *)fused_batch_norm->offset_,
                       (float *)fused_batch_norm->bn_.mean_, (float *)fused_batch_norm->bn_.variance_,
                       &fused_batch_norm->bn_, task_id, fused_batch_norm->bn_.base_.thread_nr_, (float *)out_data);
  }
}

int FusedBatchNormRun(void *cdata, int task_id, float l, float r) {
  FusedBatchNormStruct *fused_batch_norm = (FusedBatchNormStruct *)cdata;
  NNACL_CHECK_NULL_RETURN_ERR(fused_batch_norm);
  if (fused_batch_norm->bn_.data_type_ == kNumberTypeFloat16) {
    FusedBatchNormRunFp16(fused_batch_norm, task_id);
  } else if (fused_batch_norm->bn_.data_type_ == kNumberTypeFloat32) {
    FusedBatchNormRunFp32(fused_batch_norm, task_id);
  }
  return NNACL_OK;
}

// Pass 1 partials: each thread zeros its sum partial and accumulates the input over
// a disjoint unit slice (reads the input once).
static int FusedBatchNormMeanPartialRun(void *cdata, int task_id, float l, float r) {
  FusedBatchNormStruct *fbn = (FusedBatchNormStruct *)cdata;
  NNACL_CHECK_NULL_RETURN_ERR(fbn);
  int unit = fbn->bn_.unit_;
  int channel = fbn->bn_.channel_;
  int thread_nr = fbn->bn_.base_.thread_nr_;
  if (thread_nr <= 0) {
    return NNACL_ERR;
  }
  int stride = UP_DIV(unit, thread_nr);
  int start = stride * task_id;
  int count = MSMIN(stride, unit - start);
  float *sum_priv = fbn->mv_sum_priv_ + task_id * channel;
  for (int c = 0; c < channel; c++) {
    sum_priv[c] = 0.0f;
  }
  if (count <= 0) {
    return NNACL_OK;
  }
  const float *input = (const float *)(fbn->bn_.base_.in_[FIRST_INPUT]->data_);
  FusedBatchNormFp32MeanPartial(input, start, count, channel, sum_priv);
  return NNACL_OK;
}

// Pass 1 reduction: splits channels across threads (disjoint writes) and reduces the
// per-thread sum partials into run_mean = sum/N (stored in bn_.mean_).
static int FusedBatchNormMeanReduceRun(void *cdata, int task_id, float l, float r) {
  FusedBatchNormStruct *fbn = (FusedBatchNormStruct *)cdata;
  NNACL_CHECK_NULL_RETURN_ERR(fbn);
  int channel = fbn->bn_.channel_;
  int thread_nr = fbn->bn_.base_.thread_nr_;
  if (thread_nr <= 0) {
    return NNACL_ERR;
  }
  int stride = UP_DIV(channel, thread_nr);
  int start = stride * task_id;
  int count = MSMIN(stride, channel - start);
  if (count <= 0) {
    return NNACL_OK;
  }
  float *run_mean = (float *)(fbn->bn_.mean_);
  const float N = fbn->mv_n_;
  for (int c = start; c < start + count; c++) {
    float sum = 0.0f;
    for (int t = 0; t < thread_nr; t++) {
      sum += fbn->mv_sum_priv_[t * channel + c];
    }
    run_mean[c] = sum / N;
  }
  return NNACL_OK;
}

// Pass 2 partials: uses the now-reduced run_mean (bn_.mean_) to accumulate
// (input - run_mean)^2 over a disjoint unit slice.
static int FusedBatchNormVarPartialRun(void *cdata, int task_id, float l, float r) {
  FusedBatchNormStruct *fbn = (FusedBatchNormStruct *)cdata;
  NNACL_CHECK_NULL_RETURN_ERR(fbn);
  int unit = fbn->bn_.unit_;
  int channel = fbn->bn_.channel_;
  int thread_nr = fbn->bn_.base_.thread_nr_;
  if (thread_nr <= 0) {
    return NNACL_ERR;
  }
  int stride = UP_DIV(unit, thread_nr);
  int start = stride * task_id;
  int count = MSMIN(stride, unit - start);
  float *var_priv = fbn->mv_var_priv_ + task_id * channel;
  for (int c = 0; c < channel; c++) {
    var_priv[c] = 0.0f;
  }
  if (count <= 0) {
    return NNACL_OK;
  }
  const float *input = (const float *)(fbn->bn_.base_.in_[FIRST_INPUT]->data_);
  const float *run_mean = (const float *)(fbn->bn_.mean_);
  FusedBatchNormFp32VarPartial(input, run_mean, start, count, channel, var_priv);
  return NNACL_OK;
}

// Pass 2 reduction and finalization: splits channels across threads (disjoint writes),
// reduces the per-thread var partials into run_var, then applies the unbiased and
// momentum update per channel (same as the serial FusedBatchNormFp32MeanVar).
static int FusedBatchNormVarReduceRun(void *cdata, int task_id, float l, float r) {
  FusedBatchNormStruct *fbn = (FusedBatchNormStruct *)cdata;
  NNACL_CHECK_NULL_RETURN_ERR(fbn);
  int channel = fbn->bn_.channel_;
  int thread_nr = fbn->bn_.base_.thread_nr_;
  if (thread_nr <= 0) {
    return NNACL_ERR;
  }
  int stride = UP_DIV(channel, thread_nr);
  int start = stride * task_id;
  int count = MSMIN(stride, channel - start);
  if (count <= 0) {
    return NNACL_OK;
  }
  float *run_mean = (float *)(fbn->bn_.mean_);
  float *current_var = (float *)(fbn->bn_.variance_);
  float *save_mean = (float *)(fbn->bn_.base_.in_[FOURTH_INPUT]->data_);
  float *save_var = (float *)(fbn->bn_.base_.in_[FIFTH_INPUT]->data_);
  const float N = fbn->mv_n_;
  const float VN = N;
  const float VNUB = fbn->mv_vnub_;
  // momentum_ weights the incoming statistic, so the previous statistic keeps 1 - momentum_
  // (same update as the serial FusedBatchNormFp32MeanVar).
  const float old_weight = 1.0f - fbn->bn_.momentum_;
  for (int c = start; c < start + count; c++) {
    float var = 0.0f;
    for (int t = 0; t < thread_nr; t++) {
      var += fbn->mv_var_priv_[t * channel + c];
    }
    float unbiased_var = var / VNUB;
    current_var[c] = var / VN;  // run_var (biased) -> out_var
    save_mean[c] = old_weight * save_mean[c] + (1.0f - old_weight) * run_mean[c];
    save_var[c] = old_weight * save_var[c] + (1.0f - old_weight) * unbiased_var;
  }
  return NNACL_OK;
}

static int FusedBatchNormMeanVarFp32(FusedBatchNormStruct *fbn, bool isBatch2d) {
  TensorC *in_tensor = fbn->bn_.base_.in_[FIRST_INPUT];
  void *current_mean = fbn->bn_.mean_;
  void *current_var = fbn->bn_.variance_;
  int thread_nr = fbn->bn_.base_.thread_nr_;
  if (thread_nr <= 1) {
    FusedBatchNormFp32MeanVar((float *)in_tensor->data_, (float *)current_mean, current_var, &fbn->bn_,
                              (float *)fbn->bn_.base_.in_[FOURTH_INPUT]->data_,
                              (float *)fbn->bn_.base_.in_[FIFTH_INPUT]->data_, isBatch2d);
    return NNACL_OK;
  }
  // Parallel two-pass mean/var; same math as the serial path, only FP summation order differs.
  int channel = fbn->bn_.channel_;
  size_t priv_size = (size_t)channel * (size_t)thread_nr * sizeof(float);
  ExecEnv *env = fbn->bn_.base_.env_;
  // Allocate once and reuse across training steps; freed in Release (also called from ReSize).
  if (fbn->mv_sum_priv_ == NULL) {
    fbn->mv_sum_priv_ = (float *)(env->Alloc(env->allocator_, priv_size));
    NNACL_MALLOC_CHECK_NULL_RETURN_ERR(fbn->mv_sum_priv_);
  }
  if (fbn->mv_var_priv_ == NULL) {
    fbn->mv_var_priv_ = (float *)(env->Alloc(env->allocator_, priv_size));
    NNACL_MALLOC_CHECK_NULL_RETURN_ERR(fbn->mv_var_priv_);
  }
  float N = (float)fbn->bn_.unit_;
  fbn->mv_n_ = N;
  fbn->mv_vnub_ = (isBatch2d == false) ? N : ((N > 1.0f) ? (N - 1.0f) : 1.0f);
  // current_mean (bn_.mean_) holds run_mean after pass 1 reduce; zero it first
  // so the reduce task's assignment (not +=) is clean. current_var finalized in pass 2.
  int ret = env->ParallelLaunch(env->thread_pool_, FusedBatchNormMeanPartialRun, fbn, thread_nr);
  if (ret == NNACL_OK) {
    ret = env->ParallelLaunch(env->thread_pool_, FusedBatchNormMeanReduceRun, fbn, thread_nr);
  }
  if (ret == NNACL_OK) {
    ret = env->ParallelLaunch(env->thread_pool_, FusedBatchNormVarPartialRun, fbn, thread_nr);
  }
  if (ret == NNACL_OK) {
    ret = env->ParallelLaunch(env->thread_pool_, FusedBatchNormVarReduceRun, fbn, thread_nr);
  }
  return ret;
}

int FusedBatchNormTrainComputeInit(FusedBatchNormStruct *fbn) {
  if (fbn->bn_.base_.out_size_ < Num5) {
    return NNACL_OK;
  }

  TensorC *out_scale = fbn->bn_.base_.out_[SECOND_INPUT];
  TensorC *out_offset = fbn->bn_.base_.out_[THIRD_INPUT];
  TensorC *out_mean = fbn->bn_.base_.out_[FOURTH_INPUT];
  TensorC *out_var = fbn->bn_.base_.out_[FIFTH_INPUT];

  void *current_mean = fbn->bn_.mean_;
  void *current_var = fbn->bn_.variance_;

  bool schema_trained = ((BatchNormParameter *)fbn->bn_.base_.param_)->is_training_;
  if (fbn->train_mode_ && schema_trained && fbn->bn_.base_.in_size_ >= Num5) {
    TensorC *in_tensor = fbn->bn_.base_.in_[FIRST_INPUT];
    TensorC *scale_tensor = fbn->bn_.base_.in_[SECOND_INPUT];
    TensorC *offset_tensor = fbn->bn_.base_.in_[THIRD_INPUT];
    TensorC *mean_tensor = fbn->bn_.base_.in_[FOURTH_INPUT];
    TensorC *var_tensor = fbn->bn_.base_.in_[FIFTH_INPUT];
    if (in_tensor->data_ == NULL || scale_tensor->data_ == NULL || offset_tensor->data_ == NULL ||
        mean_tensor->data_ == NULL || var_tensor->data_ == NULL) {
      return NNACL_FUSED_BATCH_TRAIN_DATA_INVALID;
    }

    memset(current_mean, 0, NNACLGetSize(mean_tensor));
    memset(current_var, 0, NNACLGetSize(var_tensor));

    bool isBatch2d = true;
    if (fbn->bn_.base_.in_[FIRST_INPUT]->shape_size_ == Num2) isBatch2d = false;

    if (fbn->bn_.data_type_ == kNumberTypeFloat16) {
#ifdef ENABLE_FP16
      FusedBatchNormFp16MeanVar((float16_t *)in_tensor->data_, (float16_t *)current_mean, current_var, &fbn->bn_,
                                (float16_t *)mean_tensor->data_, (float16_t *)var_tensor->data_);
#endif
    } else {
      int ret = FusedBatchNormMeanVarFp32(fbn, isBatch2d);
      if (ret != NNACL_OK) {
        return ret;
      }
    }

    (void)memcpy(out_scale->data_, scale_tensor->data_, NNACLGetSize(out_scale));
    (void)memcpy(out_offset->data_, offset_tensor->data_, NNACLGetSize(out_offset));
    (void)memcpy(out_mean->data_, current_mean, NNACLGetSize(out_mean));
    (void)memcpy(out_var->data_, current_var, NNACLGetSize(out_var));

    // Copy to local variables
    (void)memcpy(fbn->scale_, scale_tensor->data_, NNACLGetSize(scale_tensor));
    (void)memcpy(fbn->offset_, offset_tensor->data_, NNACLGetSize(offset_tensor));

    fbn->trained_ = true;  // trained at least once
    return NNACL_OK;
  }

  if (fbn->bn_.base_.train_session_) {
    (void)memcpy(out_scale->data_, fbn->scale_, NNACLGetSize(out_scale));
    (void)memcpy(out_offset->data_, fbn->offset_, NNACLGetSize(out_offset));
    (void)memcpy(out_mean->data_, current_mean, NNACLGetSize(out_mean));
    (void)memcpy(out_var->data_, current_var, NNACLGetSize(out_var));
  }

  return NNACL_OK;
}

int FusedBatchNormCompute(KernelBase *self) {
  FusedBatchNormStruct *fused_batch_norm = (FusedBatchNormStruct *)self;
  NNACL_CHECK_NULL_RETURN_ERR(fused_batch_norm);
  int ret = FusedBatchNormInitConstTensor(fused_batch_norm);
  if (ret != NNACL_OK) {
    return ret;
  }

  ret = FusedBatchNormTrainComputeInit(fused_batch_norm);
  if (ret != NNACL_OK) {
    return ret;
  }

  ret = self->env_->ParallelLaunch(self->env_->thread_pool_, FusedBatchNormRun, self, self->thread_nr_);
  if (ret != NNACL_OK) {
    return ret;
  }
  return NNACL_OK;
}

int FusedBatchNormReSize(KernelBase *self) {
  FusedBatchNormStruct *fused_batch_norm = (FusedBatchNormStruct *)self;
  NNACL_CHECK_NULL_RETURN_ERR(fused_batch_norm);

  int ret = BatchNormFillParam(&fused_batch_norm->bn_);
  if (ret != NNACL_OK) {
    return ret;
  }

  (void)self->Release(self);

  return NNACL_OK;
}

int FusedBatchNormPrepare(KernelBase *self) {
  NNACL_CHECK_FALSE(self->in_size_ < FIVE_TENSOR, NNACL_ERR);
  NNACL_CHECK_FALSE(self->out_size_ < ONE_TENSOR, NNACL_ERR);

  FusedBatchNormStruct *fused_batch_norm = (FusedBatchNormStruct *)self;
  NNACL_CHECK_NULL_RETURN_ERR(fused_batch_norm);
  fused_batch_norm->bn_.momentum_ = ((BatchNormParameter *)self->param_)->momentum_;
  fused_batch_norm->bn_.epsilon_ = ((BatchNormParameter *)self->param_)->epsilon_;
  return NNACL_OK;
}

int FusedBatchNormRelease(KernelBase *self) {
  FusedBatchNormStruct *fused_batch_norm = (FusedBatchNormStruct *)self;
  NNACL_CHECK_NULL_RETURN_ERR(fused_batch_norm);

  (void)BatchNormRelease(&fused_batch_norm->bn_.base_);

  if (fused_batch_norm->scale_ != NULL) {
    self->env_->Free(self->env_->allocator_, fused_batch_norm->scale_);
    fused_batch_norm->scale_ = NULL;
  }
  if (fused_batch_norm->offset_ != NULL) {
    self->env_->Free(self->env_->allocator_, fused_batch_norm->offset_);
    fused_batch_norm->offset_ = NULL;
  }
  if (fused_batch_norm->mv_sum_priv_ != NULL) {
    self->env_->Free(self->env_->allocator_, fused_batch_norm->mv_sum_priv_);
    fused_batch_norm->mv_sum_priv_ = NULL;
  }
  if (fused_batch_norm->mv_var_priv_ != NULL) {
    self->env_->Free(self->env_->allocator_, fused_batch_norm->mv_var_priv_);
    fused_batch_norm->mv_var_priv_ = NULL;
  }
  return NNACL_OK;
}

KernelBase *CreateFusedBatchNorm(OpParameter *param, int data_type) {
  FusedBatchNormStruct *fused_batch_norm = (FusedBatchNormStruct *)MSLiteMalloc(sizeof(FusedBatchNormStruct));
  NNACL_MALLOC_CHECK_NULL_RETURN_NULL(fused_batch_norm);
  memset(fused_batch_norm, 0, sizeof(FusedBatchNormStruct));
  fused_batch_norm->bn_.data_type_ = data_type;
  fused_batch_norm->bn_.base_.Prepare = FusedBatchNormPrepare;
  fused_batch_norm->bn_.base_.Resize = FusedBatchNormReSize;
  fused_batch_norm->bn_.base_.Release = FusedBatchNormRelease;
  fused_batch_norm->bn_.base_.Compute = FusedBatchNormCompute;
  return (KernelBase *)fused_batch_norm;
}

REG_KERNEL_CREATOR(PrimType_FusedBatchNorm, kNumberTypeFloat16, CreateFusedBatchNorm)
REG_KERNEL_CREATOR(PrimType_FusedBatchNorm, kNumberTypeFloat32, CreateFusedBatchNorm)
