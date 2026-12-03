/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "nnacl_c/int8_grad/quant_dtype_cast_grad_int8.h"
void QuantDTypeCastGradInt8(const float *dy, float *dx, int elements, float scale) {
  for (int i = 0; i < elements; ++i) {
    dx[i] = dy[i] * scale;
  }
}
