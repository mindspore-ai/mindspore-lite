/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file inner_kv_rms_norm_rope_cache_infershape.cpp
 * @brief Outputs mirror the cache inputs (scatter-copy semantics).
 */

#include "register/op_impl_registry.h"

namespace ops {

namespace {
// Op-def I/O indexes — order fixed by the registration in
// inner_kv_rms_norm_rope_cache.cpp.
constexpr uint32_t IDX_KCACHE = 5;
constexpr uint32_t IDX_VCACHE = 6;
constexpr uint32_t IDX_KCACHE_OUT = 0;
constexpr uint32_t IDX_VCACHE_OUT = 1;
}  // namespace

static ge::graphStatus InnerKvRmsNormRopeCacheInferShape(gert::InferShapeContext *context) {
  if (context == nullptr || context->GetInputShape(IDX_KCACHE) == nullptr ||
      context->GetInputShape(IDX_VCACHE) == nullptr || context->GetOutputShape(IDX_KCACHE_OUT) == nullptr ||
      context->GetOutputShape(IDX_VCACHE_OUT) == nullptr) {
    return ge::GRAPH_FAILED;
  }
  // k_cache_out shape == k_cache shape ([1, H, L, D]).
  const auto *kDims = context->GetInputShape(IDX_KCACHE);
  const auto *vDims = context->GetInputShape(IDX_VCACHE);
  auto *kOutShape = context->GetOutputShape(IDX_KCACHE_OUT);
  auto *vOutShape = context->GetOutputShape(IDX_VCACHE_OUT);
  kOutShape->SetDimNum(kDims->GetDimNum());
  vOutShape->SetDimNum(vDims->GetDimNum());
  for (size_t i = 0; i < kDims->GetDimNum(); i++) {
    kOutShape->SetDim(i, kDims->GetDim(i));
  }
  for (size_t i = 0; i < vDims->GetDimNum(); i++) {
    vOutShape->SetDim(i, vDims->GetDim(i));
  }
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InnerKvRmsNormRopeCacheInferDataType(gert::InferDataTypeContext *context) {
  if (context == nullptr) {
    return ge::GRAPH_FAILED;
  }
  context->SetOutputDataType(IDX_KCACHE_OUT, ge::DT_BF16);
  context->SetOutputDataType(IDX_VCACHE_OUT, ge::DT_BF16);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(InnerKvRmsNormRopeCache)
  .InferShape(InnerKvRmsNormRopeCacheInferShape)
  .InferDataType(InnerKvRmsNormRopeCacheInferDataType);

}  // namespace ops
