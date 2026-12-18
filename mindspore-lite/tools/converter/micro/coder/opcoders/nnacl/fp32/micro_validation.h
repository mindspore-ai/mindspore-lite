/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 */
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_FP32_MICRO_VALIDATION_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_FP32_MICRO_VALIDATION_H_

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include "nnacl_c/op_base.h"

namespace mindspore::lite::micro::nnacl {
inline bool CalcMicroFloatBufferBytes(std::initializer_list<int> dims, size_t *bytes) {
  if (bytes == nullptr) {
    return false;
  }
  size_t elements = 1;
  for (int dim : dims) {
    if (dim <= 0 || SIZE_MUL_OVERFLOW(elements, static_cast<size_t>(dim))) {
      return false;
    }
    elements *= static_cast<size_t>(dim);
    if (elements > static_cast<size_t>(INT32_MAX) / sizeof(float)) {
      return false;
    }
  }
  *bytes = elements * sizeof(float);
  return true;
}

inline std::string TopKRuntimeGuardSnippet(int expected_k, const char *on_error) {
  // The output shape fixes K, and its bounds have already been checked during code generation.
  return "  if (topk_param.k_ != " + std::to_string(expected_k) + ") { " + on_error + " }\n";
}
}  // namespace mindspore::lite::micro::nnacl
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_FP32_MICRO_VALIDATION_H_
