/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/int8_grad/sgd_int8.h"

#include "nnacl_c/common_func.h"

// Match the binary32 arithmetic barriers used by the training reference.  The
// RISC-V target has fused floating-point instructions enabled; without these
// barriers the compiler may contract the momentum multiply/add or update
// multiply/subtract, changing ties at int8 rounding boundaries.
static inline float SgdMul(float left, float right) {
  volatile float result = left * right;
  return result;
}

static inline float SgdAdd(float left, float right) {
  volatile float result = left + right;
  return result;
}

static inline float SgdSub(float left, float right) {
  volatile float result = left - right;
  return result;
}

static void SgdMomentumUpdateInt8Impl(int8_t *weight, float *momentum, const float *grad, const float *inv_scale_square,
                                      int output_size, int inner_size, float learning_rate, float momentum_value) {
  for (int out = 0; out < output_size; ++out) {
    for (int inner = 0; inner < inner_size; ++inner) {
      const int index = out * inner_size + inner;
      const float old_momentum = SgdMul(momentum[index], momentum_value);
      const float scaled_gradient = SgdMul(grad[index], inv_scale_square[out]);
      momentum[index] = SgdAdd(old_momentum, scaled_gradient);
      weight[index] = NNACLRoundClampInt8(SgdSub((float)weight[index], SgdMul(learning_rate, momentum[index])));
    }
  }
}

static void SgdMomentumUpdateInt32Impl(int32_t *weight, float *momentum, const float *grad,
                                       const float *inv_scale_square, int output_size, int inner_size,
                                       float learning_rate, float momentum_value) {
  for (int out = 0; out < output_size; ++out) {
    for (int inner = 0; inner < inner_size; ++inner) {
      const int index = out * inner_size + inner;
      const float old_momentum = SgdMul(momentum[index], momentum_value);
      const float scaled_gradient = SgdMul(grad[index], inv_scale_square[out]);
      momentum[index] = SgdAdd(old_momentum, scaled_gradient);
      weight[index] = NNACLRoundClampInt32(SgdSub((float)weight[index], SgdMul(learning_rate, momentum[index])));
    }
  }
}

void SgdMomentumUpdateInt8(int8_t *weight, float *momentum, const float *grad, const float *inv_scale_square,
                           int output_size, int inner_size, float learning_rate, float momentum_value) {
  SgdMomentumUpdateInt8Impl(weight, momentum, grad, inv_scale_square, output_size, inner_size, learning_rate,
                            momentum_value);
}

void SgdMomentumUpdateInt32(int32_t *weight, float *momentum, const float *grad, const float *inv_scale_square,
                            int output_size, int inner_size, float learning_rate, float momentum_value) {
  SgdMomentumUpdateInt32Impl(weight, momentum, grad, inv_scale_square, output_size, inner_size, learning_rate,
                             momentum_value);
}
