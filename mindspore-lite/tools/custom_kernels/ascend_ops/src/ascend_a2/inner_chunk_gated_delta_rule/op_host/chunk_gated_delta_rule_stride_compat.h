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

/*!
 * \file chunk_gated_delta_rule_stride_compat.h
 * \brief CANN 8.x/9.x tensor-stride compatibility shim.
 *
 * gert::TilingContext::GetInputStride() exists only from CANN 9.x; CANN 8.x
 * has neither the accessor nor exe_graph/runtime/stride.h. The accessor is
 * detected directly on gert::TilingContext rather than inferred from a
 * header's presence, so a toolkit that ships stride.h without the accessor
 * (or moves the header) still compiles. When the accessor is unavailable,
 * or when CGDR_HAS_TENSOR_STRIDE is forced to 0 by the build, callers fall
 * back to contiguous strides.
 */

#ifndef CHUNK_GATED_DELTA_RULE_STRIDE_COMPAT_H
#define CHUNK_GATED_DELTA_RULE_STRIDE_COMPAT_H

#include <exe_graph/runtime/tiling_context.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Build with -DCGDR_HAS_TENSOR_STRIDE=0 to force the contiguous-stride
// fallback even where the accessor is available.

namespace optiling {

// Detects gert::TilingContext::GetInputStride() itself; a header's presence
// is not a reliable proxy for the accessor.
template <typename T>
auto HasGetInputStrideTest(int) -> decltype(static_cast<void>(&T::GetInputStride), std::true_type{});
template <typename T>
std::false_type HasGetInputStrideTest(...);

template <typename T>
inline bool QueryStateStride(const T *context, size_t index, size_t dimNum, uint64_t (&stride)[2], std::true_type) {
  auto strideState = context->GetInputStride(index);
  if (strideState != nullptr && strideState->GetDimNum() == dimNum) {
    stride[0] = strideState->GetStride(0);
    stride[1] = strideState->GetStride(1);
    return true;
  }
  return false;
}

template <typename T>
inline bool QueryStateStride(const T *, size_t, size_t, uint64_t (&)[2], std::false_type) {
  return false;
}

// Returns true and fills stride0/stride1 when the real stride was read; false
// means the caller must derive contiguous strides.
template <typename T>
inline bool QueryStateStride(const T *context, size_t index, size_t dimNum, uint64_t &stride0, uint64_t &stride1) {
#ifdef CGDR_HAS_TENSOR_STRIDE
  constexpr bool hasTensorStride = (CGDR_HAS_TENSOR_STRIDE != 0) && decltype(HasGetInputStrideTest<T>(0))::value;
#else
  constexpr bool hasTensorStride = decltype(HasGetInputStrideTest<T>(0))::value;
#endif
  uint64_t stride[2] = {0, 0};
  if (!QueryStateStride(context, index, dimNum, stride, std::integral_constant<bool, hasTensorStride>{})) {
    return false;
  }
  stride0 = stride[0];
  stride1 = stride[1];
  return true;
}

}  // namespace optiling

#endif  // CHUNK_GATED_DELTA_RULE_STRIDE_COMPAT_H
