/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "coder/generator/component/const_blocks/mtensor.h"

namespace mindspore::lite::micro {
const char tensor_header[] = R"RAW(
/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_TENSOR_H_
#define MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_TENSOR_H_

#include "c_api/data_type_c.h"
#include "c_api/format_c.h"
#include "c_api/tensor_c.h"
#include <stdbool.h>
#ifdef ENABLE_FP16
#include <arm_neon.h>
#endif

typedef struct {
  enum MSDataType type;
  enum MSFormat format;
  char *name;
  int ndim;
  int64_t *shape;
  void *data;
  int quant_nums;
  bool owned;
} MicroTensor; // if change MicroTensor parameter, need to update kMicroTensorSize

typedef struct {
  int num;
  MicroTensor **tensor;
} MicroTensorList;

typedef struct {
  int bit_num;
  double scale;
  int32_t zero_point;
  double min;
  double max;
} QuantParam;

enum TypeTransMode {
  TypeTransMode_FP32_TO_FP16 = 0,
  TypeTransMode_FP16_TO_FP32 = 1,
  TypeTransMode_UNSUPPORT = 2,
  TypeTransMode_MAX = TypeTransMode_UNSUPPORT
};

void *TransformInput(MSTensorHandle tensor, int expect_type, bool *type_changed);

#ifdef ENABLE_FP16
void Fp32CastToFp16(const float *input, float16_t *output, int number);
void Fp16CastToFp32(const float16_t *input, float *output, int number);
#endif

#endif  // MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_TENSOR_H_

)RAW";

const char TENSOR_HEADER_STATIC[] = R"RAW(
/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_TENSOR_H_
#define MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_TENSOR_H_

#include <stdbool.h>
#include "ai_mcu.h"
#ifdef ENABLE_FP16
#include <arm_neon.h>
#endif

typedef struct {
  enum MSDataType type;
  enum MSFormat format;
  char *name;
  int ndim;
  int64_t *shape;
  void *data;
  int quant_nums;
  bool owned;
} MicroTensor; // if change MicroTensor parameter, need to update kMicroTensorSize

typedef struct {
  int num;
  MicroTensor **tensor;
} MicroTensorList;

typedef struct {
  int bit_num;
  double scale;
  int32_t zero_point;
  double min;
  double max;
} QuantParam;

enum TypeTransMode {
  TypeTransMode_FP32_TO_FP16 = 0,
  TypeTransMode_FP16_TO_FP32 = 1,
  TypeTransMode_UNSUPPORT = 2,
  TypeTransMode_MAX = TypeTransMode_UNSUPPORT
};

void *TransformInput(MSTensorHandle tensor, int expect_type, bool *type_changed);
#ifdef ENABLE_FP16
void MSTensorResetStaticTransformBuf(void);
#endif

size_t DataTypeSize(const MSDataType type);
MSTensorHandle MSTensorCreate(const char *name, MSDataType type, const int64_t *shape, size_t shape_num,
                              const void *data, size_t data_len);
void MSTensorDestroy(MSTensorHandle *tensor);
void MSTensorSetName(MSTensorHandle tensor, const char *name);
MSTensorHandle MSTensorClone(MSTensorHandle tensor);
const char *MSTensorGetName(const MSTensorHandle tensor);
void MSTensorSetDataType(MSTensorHandle tensor, MSDataType type);
void MSTensorSetShape(MSTensorHandle tensor, const int64_t *shape, size_t shape_num);
void MSTensorSetFormat(MSTensorHandle tensor, MSFormat format);
MSFormat MSTensorGetFormat(const MSTensorHandle tensor);
void MSTensorSetData(MSTensorHandle tensor, void *data);
const void *MSTensorGetData(const MSTensorHandle tensor);

#ifdef ENABLE_FP16
void Fp32CastToFp16(const float *input, float16_t *output, int number);
void Fp16CastToFp32(const float16_t *input, float *output, int number);
#endif

#endif  // MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_TENSOR_H_

)RAW";

const char tensor_source[] = R"RAW(
/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "tensor.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "include/c_api/tensor_c.h"

size_t DataTypeSize(const MSDataType type) {
  switch (type) {
    case kMSDataTypeNumberTypeFloat64:
      return sizeof(double);
    case kMSDataTypeNumberTypeFloat32:
      return sizeof(float);
    case kMSDataTypeNumberTypeInt8:
      return sizeof(int8_t);
    case kMSDataTypeNumberTypeUInt8:
      return sizeof(uint8_t);
    case kMSDataTypeNumberTypeFloat16:
    case kMSDataTypeNumberTypeInt16:
      return sizeof(int16_t);
    case kMSDataTypeNumberTypeInt32:
      return sizeof(int32_t);
    case kMSDataTypeNumberTypeInt64:
      return sizeof(int64_t);
    case kMSDataTypeNumberTypeUInt16:
      return sizeof(uint16_t);
    case kMSDataTypeNumberTypeUInt32:
      return sizeof(uint32_t);
    case kMSDataTypeNumberTypeUInt64:
      return sizeof(uint64_t);
    case kMSDataTypeNumberTypeBool:
      return sizeof(bool);
    case kMSDataTypeObjectTypeString:
      return sizeof(char);
    default:
      return 0;
  }
}

MSTensorHandle MSTensorCreate(const char *name, MSDataType type, const int64_t *shape, size_t shape_num,
                              const void *data, size_t data_len) {
  size_t data_type_len = DataTypeSize(type);
  size_t acc_sum = 1;
  for (int i = 0; i < shape_num; i++) {
    acc_sum = acc_sum * shape[i];
  }
  if (acc_sum * data_type_len != data_len) {
    return NULL;
  }
  MicroTensor *micro_tensor = malloc(sizeof(MicroTensor));
  if (micro_tensor == NULL) {
    printf("MSTensorCreate failed, micro_tensor is NULL.");
    return NULL;
  }
  size_t len = strlen(name);
  micro_tensor->name = malloc(len + 1);
  if (micro_tensor->name == NULL) {
    printf("MSTensorCreate failed, micro_tensor->name is NULL.");
    return NULL;
  }
  memcpy(micro_tensor->name, name, len + 1);
  micro_tensor->type = type;
  micro_tensor->ndim = shape_num;
  micro_tensor->data = malloc(data_len);
  if (micro_tensor->data == NULL) {
    printf("MSTensorCreate failed, micro_tensor->data is NULL.");
    return NULL;
  }
  micro_tensor->owned = true;
  memcpy(micro_tensor->data, data, data_len);
  micro_tensor->shape = malloc(shape_num * sizeof(int64_t));
  if (micro_tensor->shape == NULL) {
    printf("MSTensorCreate failed, micro_tensor->shape is NULL.");
    return NULL;
  }
  memcpy(micro_tensor->shape, shape, shape_num * sizeof(int64_t));
  micro_tensor->format = kMSFormatNHWC;
  return micro_tensor;
}

void MSTensorDestroy(MSTensorHandle *tensor) {
  MicroTensor* micro_tensor = (MicroTensor*)(*tensor);
  if (micro_tensor == NULL) {
    printf("micro_tensor is NULL, no need to free.");
    return;
  }
  if (micro_tensor->data != NULL && micro_tensor->owned) {
    free(micro_tensor->data);
    micro_tensor->data = NULL;
  }
  if (micro_tensor->name != NULL) {
    free(micro_tensor->name);
    micro_tensor->name = NULL;
  }
  if (micro_tensor->shape != NULL) {
    free(micro_tensor->shape);
    micro_tensor->shape = NULL;
  }
  free(micro_tensor);
  *tensor = NULL;
}

void MSTensorSetName(MSTensorHandle tensor, const char *name) {
  if (tensor == NULL) {
    printf("MSTensorSetName failed, tensor is NULL.");
    return;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  if(micro_tensor->name != NULL) {
    free(micro_tensor->name);
  }
  size_t len = strlen(name);
  micro_tensor->name = malloc(len + 1);
  if (micro_tensor->name == NULL) {
    printf("MSTensorSetName failed, micro_tensor->name is NULL.");
    return;
  }
  memcpy(micro_tensor->name, name, len + 1);
}

MSTensorHandle MSTensorClone(MSTensorHandle tensor) {
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  MicroTensor *clone_tensor = malloc( sizeof(MicroTensor));
  if (clone_tensor == NULL) {
    printf("MSTensorClone failed, clone_tensor is NULL.");
    return NULL;
  }
  size_t tensor_data_size = MSTensorGetDataSize(micro_tensor);
  clone_tensor->data = malloc(tensor_data_size);
  if (clone_tensor->data == NULL) {
    free(clone_tensor);
    printf("MSTensorClone failed, clone_tensor->data is NULL.");
    return NULL;
  }
  clone_tensor->owned = true;
  memcpy(clone_tensor->data, micro_tensor->data, tensor_data_size);
  clone_tensor->type = micro_tensor->type;
  clone_tensor->ndim = micro_tensor->ndim;
  size_t shape_data_size = sizeof(int64_t) * micro_tensor->ndim;
  int64_t* clone_shape = malloc(shape_data_size);
  if (clone_shape == NULL) {
    free(clone_tensor->data);
    free(clone_tensor);
    printf("MSTensorClone failed, clone_shape is NULL.");
    return NULL;
  }
  memcpy(clone_shape, micro_tensor->shape, shape_data_size);
  clone_tensor->shape = clone_shape;
  char* clone_name = malloc(strlen(micro_tensor->name) + 1);
  if (clone_name == NULL) {
    free(clone_shape);
    free(clone_tensor->data);
    free(clone_tensor);
    printf("MSTensorClone failed, clone_name is NULL.");
    return NULL;
  }
  strcpy(clone_name, micro_tensor->name);
  clone_tensor->name = clone_name;
  clone_tensor->format = kMSFormatNHWC;
  return clone_tensor;
}

const char *MSTensorGetName(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    printf("MSTensorGetName failed, tensor is NULL.");
    return NULL;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  return micro_tensor->name;
}

void MSTensorSetDataType(MSTensorHandle tensor, MSDataType type) {
  if (tensor == NULL) {
    printf("MSTensorSetDataType failed, tensor is NULL.");
    return;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  micro_tensor->type = type;
}

MSDataType MSTensorGetDataType(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    printf("MSTensorGetDataType failed, tensor is NULL.");
    return kMSDataTypeUnknown;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  return micro_tensor->type;
}

void MSTensorSetShape(MSTensorHandle tensor, const int64_t *shape, size_t shape_num) {
  if (tensor == NULL) {
    printf("MSTensorSetShape failed, tensor is NULL.");
    return;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  if(micro_tensor->shape != NULL) {
    free(micro_tensor->shape);
  }
  micro_tensor->ndim = shape_num;
  micro_tensor->shape = malloc(shape_num * sizeof(int64_t));
  if (micro_tensor->shape == NULL) {
    printf("MSTensorSetShape failed, micro_tensor->shape is NULL.");
    return;
  }
  memcpy(micro_tensor->shape, shape, shape_num * sizeof(int64_t));
}

const int64_t *MSTensorGetShape(const MSTensorHandle tensor, size_t *shape_num) {
  if (tensor == NULL) {
    printf("MSTensorGetShape failed, tensor is NULL.");
    return NULL;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  *shape_num =  micro_tensor->ndim;
  return micro_tensor->shape;
}

void MSTensorSetFormat(MSTensorHandle tensor, MSFormat format) {
  if (tensor == NULL) {
    printf("MSTensorSetFormat failed, tensor is NULL.");
    return;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  micro_tensor->format = format;
}

MSFormat MSTensorGetFormat(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    printf("MSTensorGetFormat failed, tensor is NULL.");
    return kMSFormatNCHW;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  return micro_tensor->format;
}

void MSTensorSetData(MSTensorHandle tensor, void *data) {
  if (tensor == NULL) {
    printf("MSTensorSetData failed, tensor is NULL.");
    return;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  if (micro_tensor->data == data) {
    return;
  }
  if(micro_tensor->data != NULL) {
    if (micro_tensor->owned) {
      free(micro_tensor->data);
      micro_tensor->owned = false;
    }
  }
  micro_tensor->data = data;
}

const void *MSTensorGetData(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    printf("MSTensorGetData failed, tensor is NULL.");
    return NULL;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  return micro_tensor->data;
}

void *MSTensorGetMutableData(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    return NULL;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  if(micro_tensor->data) {
    return micro_tensor->data;
  }
  void* data = malloc(MSTensorGetDataSize(tensor));
  if (data == NULL) {
    printf("MSTensorGetMutableData failed, data is NULL.");
    return NULL;
  }
  micro_tensor->owned = true;
  micro_tensor->data = data;
  return data;
}

int64_t MSTensorGetElementNum(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    return -1;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  int64_t acc_sum = 1;
  for(int i = 0; i < micro_tensor->ndim; i++) {
    acc_sum = acc_sum * micro_tensor->shape[i];
  }
  return acc_sum;
}

size_t MSTensorGetDataSize(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    return 0;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  size_t data_type_size = DataTypeSize(micro_tensor->type);
  int64_t elements = MSTensorGetElementNum(tensor);
  return data_type_size * elements;
}

#ifdef ENABLE_FP16
void Fp32CastToFp16(const float *input, float16_t *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float16_t)(input[i]);
  }
}

void Fp16CastToFp32(const float16_t *input, float *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float)(input[i]);
  }
}
#endif

void *TransformInput(MSTensorHandle tensor, int expect_type, bool *type_changed) {
  if (tensor == NULL) {
    return NULL;
  }
  if (type_changed != NULL) {
    *type_changed = false;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  int cur_type = micro_tensor->type;
  if (cur_type == expect_type) {
    return micro_tensor->data;
  }
  int type_trans_mode = TypeTransMode_MAX;
  if (expect_type == kMSDataTypeNumberTypeFloat16 && cur_type == kMSDataTypeNumberTypeFloat32) {
    type_trans_mode = TypeTransMode_FP32_TO_FP16;
  } else if (expect_type == kMSDataTypeNumberTypeFloat32 && cur_type == kMSDataTypeNumberTypeFloat16) {
    type_trans_mode = TypeTransMode_FP16_TO_FP32;
  }
  if (type_trans_mode == TypeTransMode_UNSUPPORT) {
    return NULL;
  }
#ifdef ENABLE_FP16
  int shape_size = micro_tensor->ndim;
  int num = 1;
  for (int i = 0; i < shape_size; ++i) {
    num *= micro_tensor->shape[i];
  }
  if (type_trans_mode == TypeTransMode_FP32_TO_FP16) {
    void *expect_input_fp16 = (void *)malloc(DataTypeSize(expect_type) * num);
    if (expect_input_fp16 == NULL) {
      printf("TransformInput failed, expect_input_fp16 is NULL.");
      return NULL;
    }
    Fp32CastToFp16((float *)micro_tensor->data, (float16_t *)expect_input_fp16, num);
    *type_changed = true;
    return expect_input_fp16;
  } else if (type_trans_mode == TypeTransMode_FP16_TO_FP32) {
    void *expect_input_fp32 = (void *)malloc(DataTypeSize(expect_type) * num);
    if (expect_input_fp32 == NULL) {
      printf("TransformInput failed, expect_input_fp32 is NULL.");
      return NULL;
    }
    Fp16CastToFp32((float16_t *)micro_tensor->data, (float *)expect_input_fp32, num);
    *type_changed = true;
    return expect_input_fp32;
  }
#endif
  return NULL;
}

)RAW";

const char TENSOR_SOURCE_STATIC[] = R"RAW(
/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "tensor.h"

#include <string.h>
#include <stdio.h>
#include <limits.h>

static char g_static_tensor_buf[__MICRO_TENSOR_STATIC_BUF_SIZE__];
static size_t g_static_tensor_buf_offset = 0;
#ifdef ENABLE_FP16
static char g_static_transform_buf[__MICRO_TENSOR_STATIC_BUF_SIZE__];
static size_t g_static_transform_buf_offset = 0;

// Called once per MSModelPredict before its inputs are transformed, so slices from the
// previous predict can be reused and the offset does not grow across predicts.
void MSTensorResetStaticTransformBuf(void) { g_static_transform_buf_offset = 0; }
#endif

size_t DataTypeSize(const MSDataType type) {
  switch (type) {
    case kMSDataTypeNumberTypeFloat64:
      return sizeof(double);
    case kMSDataTypeNumberTypeFloat32:
      return sizeof(float);
    case kMSDataTypeNumberTypeInt8:
      return sizeof(int8_t);
    case kMSDataTypeNumberTypeUInt8:
      return sizeof(uint8_t);
    case kMSDataTypeNumberTypeFloat16:
    case kMSDataTypeNumberTypeInt16:
      return sizeof(int16_t);
    case kMSDataTypeNumberTypeInt32:
      return sizeof(int32_t);
    case kMSDataTypeNumberTypeInt64:
      return sizeof(int64_t);
    case kMSDataTypeNumberTypeUInt16:
      return sizeof(uint16_t);
    case kMSDataTypeNumberTypeUInt32:
      return sizeof(uint32_t);
    case kMSDataTypeNumberTypeUInt64:
      return sizeof(uint64_t);
    case kMSDataTypeNumberTypeBool:
      return sizeof(bool);
    case kMSDataTypeObjectTypeString:
      return sizeof(char);
    default:
      return 0;
  }
}

const char *MSTensorGetName(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    printf("MSTensorGetName failed, tensor is NULL.");
    return NULL;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  return micro_tensor->name;
}

MSDataType MSTensorGetDataType(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    printf("MSTensorGetDataType failed, tensor is NULL.");
    return kMSDataTypeUnknown;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  return micro_tensor->type;
}

const int64_t *MSTensorGetShape(const MSTensorHandle tensor, size_t *shape_num) {
  if (tensor == NULL) {
    printf("MSTensorGetShape failed, tensor is NULL.");
    return NULL;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  *shape_num =  micro_tensor->ndim;
  return micro_tensor->shape;
}

const void *MSTensorGetData(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    printf("MSTensorGetData failed, tensor is NULL.");
    return NULL;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  return micro_tensor->data;
}

void *MSTensorGetMutableData(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    return NULL;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  if(micro_tensor->data) {
    return micro_tensor->data;
  }
  size_t data_size = MSTensorGetDataSize(tensor);
  size_t aligned_size = (data_size + 7U) & ~((size_t)7U);
  if (aligned_size < data_size || aligned_size > sizeof(g_static_tensor_buf) - g_static_tensor_buf_offset) {
    printf("MSTensorGetMutableData failed, data_size exceeds static buffer size.");
    return NULL;
  }
  void *ptr = g_static_tensor_buf + g_static_tensor_buf_offset;
  g_static_tensor_buf_offset += aligned_size;
  micro_tensor->owned = false;
  micro_tensor->data = ptr;
  return ptr;
}

int64_t MSTensorGetElementNum(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    return -1;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  int64_t acc_sum = 1;
  for(int i = 0; i < micro_tensor->ndim; i++) {
    acc_sum = acc_sum * micro_tensor->shape[i];
  }
  return acc_sum;
}

size_t MSTensorGetDataSize(const MSTensorHandle tensor) {
  if (tensor == NULL) {
    return 0;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  size_t data_type_size = DataTypeSize(micro_tensor->type);
  int64_t elements = MSTensorGetElementNum(tensor);
  return data_type_size * elements;
}

#ifdef ENABLE_FP16
void Fp32CastToFp16(const float *input, float16_t *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float16_t)(input[i]);
  }
}

void Fp16CastToFp32(const float16_t *input, float *output, int number) {
  for (int i = 0; i < number; ++i) {
    output[i] = (float)(input[i]);
  }
}
#endif

void *TransformInput(MSTensorHandle tensor, int expect_type, bool *type_changed) {
  if (tensor == NULL) {
    return NULL;
  }
  if (type_changed != NULL) {
    *type_changed = false;
  }
  MicroTensor* micro_tensor = (MicroTensor*)(tensor);
  int cur_type = micro_tensor->type;
  if (cur_type == expect_type) {
    return micro_tensor->data;
  }
  int type_trans_mode = TypeTransMode_MAX;
  if (expect_type == kMSDataTypeNumberTypeFloat16 && cur_type == kMSDataTypeNumberTypeFloat32) {
    type_trans_mode = TypeTransMode_FP32_TO_FP16;
  } else if (expect_type == kMSDataTypeNumberTypeFloat32 && cur_type == kMSDataTypeNumberTypeFloat16) {
    type_trans_mode = TypeTransMode_FP16_TO_FP32;
  }
  if (type_trans_mode == TypeTransMode_UNSUPPORT) {
    return NULL;
  }
#ifdef ENABLE_FP16
  int shape_size = micro_tensor->ndim;
  if (shape_size < 0 || (shape_size > 0 && micro_tensor->shape == NULL)) {
    return NULL;
  }
  const size_t capacity = sizeof(g_static_transform_buf);
  size_t num = 1;
  for (int i = 0; i < shape_size; ++i) {
    int64_t dim = micro_tensor->shape[i];
    if (dim <= 0 || dim > (int64_t)capacity || num > capacity / (size_t)dim) {
      printf("TransformInput failed, input data exceeds static transform buffer.");
      return NULL;
    }
    num *= (size_t)dim;
  }
  if (num > (size_t)INT_MAX) {
    return NULL;
  }
  if (type_trans_mode == TypeTransMode_FP32_TO_FP16) {
    if (num > capacity / sizeof(float16_t)) {
      printf("TransformInput failed, fp16 data_size exceeds static transform buffer size.");
      return NULL;
    }
    size_t fp16_size = (size_t)num * sizeof(float16_t);
    size_t fp16_aligned_size = (fp16_size + 7U) & ~((size_t)7U);
    if (fp16_aligned_size < fp16_size ||
        fp16_aligned_size > sizeof(g_static_transform_buf) - g_static_transform_buf_offset) {
      printf("TransformInput failed, fp16 data_size exceeds static transform buffer size.");
      return NULL;
    }
    void *expect_input_fp16 = (void *)(g_static_transform_buf + g_static_transform_buf_offset);
    g_static_transform_buf_offset += fp16_aligned_size;
    Fp32CastToFp16((float *)micro_tensor->data, (float16_t *)expect_input_fp16, (int)num);
    return expect_input_fp16;
  } else if (type_trans_mode == TypeTransMode_FP16_TO_FP32) {
    if (num > capacity / sizeof(float)) {
      printf("TransformInput failed, fp32 data_size exceeds static transform buffer size.");
      return NULL;
    }
    size_t fp32_size = (size_t)num * sizeof(float);
    size_t fp32_aligned_size = (fp32_size + 7U) & ~((size_t)7U);
    if (fp32_aligned_size < fp32_size ||
        fp32_aligned_size > sizeof(g_static_transform_buf) - g_static_transform_buf_offset) {
      printf("TransformInput failed, fp32 data_size exceeds static transform buffer size.");
      return NULL;
    }
    void *expect_input_fp32 = (void *)(g_static_transform_buf + g_static_transform_buf_offset);
    g_static_transform_buf_offset += fp32_aligned_size;
    Fp16CastToFp32((float16_t *)micro_tensor->data, (float *)expect_input_fp32, (int)num);
    return expect_input_fp32;
  }
#endif
  return NULL;
}

)RAW";

const char tensor_header_minimal[] = R"RAW(/**
* Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_TENSOR_H_
#define MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_TENSOR_H_

#include "c_api/tensor_c.h"

#ifdef __cplusplus
#if __cplusplus
extern "C" {
#endif
#endif

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif

#endif  // MINDSPORE_LITE_MICRO_LIBRARY_SOURCE_TENSOR_H_

)RAW";

const char tensor_source_minimal[] = R"RAW(/**
* Copyright 2021 Huawei Technologies Co., Ltd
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

#include "include/c_api/tensor_c.h"
#include "src/tensor.h"

#ifdef __cplusplus
#if __cplusplus
extern "C" {
#endif
#endif

// The caller retains ownership of the data and may rebind the handle between predictions.
void MSTensorSetMutableData(MSTensorHandle *tensor, void *data) {
  if (tensor != NULL) {
    *tensor = data;
  }
}

#ifdef __cplusplus
#if __cplusplus
}
#endif
#endif

)RAW";

}  // namespace mindspore::lite::micro
