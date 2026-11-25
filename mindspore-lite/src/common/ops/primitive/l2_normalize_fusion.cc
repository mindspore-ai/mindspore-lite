/**
 * Copyright 2020-2026 Huawei Technologies Co., Ltd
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

#include "src/common/ops/primitive/l2_normalize_fusion.h"
#include "mindapi/helper.h"
#include "primitive/op_name.h"
#include "ops/primitive_c.h"

namespace mindspore {
namespace ops {
namespace {
// Fallback order for nodes converted before the `p` attribute existed (L2 normalization).
constexpr int64_t kDefaultNormOrder = 2;
}  // namespace

MIND_API_OPERATOR_IMPL(L2NormalizeFusion, L2Normalize);
void L2NormalizeFusion::Init(const std::vector<int64_t> &axis, const float epsilon,
                             const ActivationType &activation_type, const int64_t p) {
  this->set_axis(axis);
  this->set_epsilon(epsilon);
  this->set_activation_type(activation_type);
  this->set_p(p);
}

void L2NormalizeFusion::set_p(const int64_t p) { (void)this->AddAttr(kP, api::MakeValue(p)); }

int64_t L2NormalizeFusion::get_p() const {
  auto value_ptr = GetAttr(kP);
  if (value_ptr == nullptr) {
    return kDefaultNormOrder;
  }
  return GetValue<int64_t>(value_ptr);
}

void L2NormalizeFusion::set_activation_type(const ActivationType &activation_type) {
  int64_t swi = activation_type;
  (void)this->AddAttr(kActivationType, api::MakeValue(swi));
}

ActivationType L2NormalizeFusion::get_activation_type() const {
  auto value_ptr = GetAttr(kActivationType);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return ActivationType(GetValue<int64_t>(value_ptr));
}
REGISTER_PRIMITIVE_C(kNameL2NormalizeFusion, L2NormalizeFusion);
}  // namespace ops
}  // namespace mindspore
