/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef NNACL_C_INT8_GRAD_QUANT_DTYPE_CAST_GRAD_INT8_H_
#define NNACL_C_INT8_GRAD_QUANT_DTYPE_CAST_GRAD_INT8_H_
#ifdef __cplusplus
extern "C" {
#endif
void QuantDTypeCastGradInt8(const float *dy, float *dx, int elements, float scale);
#ifdef __cplusplus
}
#endif
#endif
