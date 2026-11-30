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

#ifndef MINDSPORE_LITE_SRC_COMMON_OPS_PRIMITIVE_MAT_MUL_INTEGER_H_
#define MINDSPORE_LITE_SRC_COMMON_OPS_PRIMITIVE_MAT_MUL_INTEGER_H_

#include <memory>
#include "ir/primitive.h"
#include "mindapi/helper.h"
#include "ops/base_operator.h"

namespace mindspore {
namespace ops {
constexpr auto kNameMatMulInteger = "MatMulInteger";

// This lite-local wrapper is header-only because this fork does not compile primitive/*.cc.
class MatMulInteger : public BaseOperator {
 public:
  MatMulInteger() : BaseOperator(kNameMatMulInteger) {}
  explicit MatMulInteger(const PrimitivePtr &primitive) : BaseOperator(primitive) {}
  ~MatMulInteger() override = default;

  void set_has_a_zero_point(bool value) { (void)AddAttr("has_a_zero_point", api::MakeValue(value)); }
  void set_has_b_zero_point(bool value) { (void)AddAttr("has_b_zero_point", api::MakeValue(value)); }

  bool get_has_a_zero_point() const {
    auto value = GetAttr("has_a_zero_point");
    return value == nullptr ? false : GetValue<bool>(value);
  }

  bool get_has_b_zero_point() const {
    auto value = GetAttr("has_b_zero_point");
    return value == nullptr ? false : GetValue<bool>(value);
  }
};
}  // namespace ops

namespace prim {
inline const PrimitivePtr kPrimMatMulInteger = std::make_shared<Primitive>(ops::kNameMatMulInteger);
}  // namespace prim
}  // namespace mindspore

#endif  // MINDSPORE_LITE_SRC_COMMON_OPS_PRIMITIVE_MAT_MUL_INTEGER_H_
