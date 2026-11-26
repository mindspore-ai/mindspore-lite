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

#include "src/common/ops/primitive/arg_min_fusion.h"
#include "mindapi/helper.h"
#include "primitive/array_ops.h"
#include "primitive/op_name.h"
#include "mindapi/ir/type.h"

namespace mindspore {
namespace ops {
namespace {
// Not present in the shared op_name.h yet, so keep the key local to the arg min/max fusion classes.
constexpr auto kSelectLastIndex = "select_last_index";
}  // namespace

MIND_API_OPERATOR_IMPL(ArgMinFusion, BaseOperator);
void ArgMinFusion::Init(bool keep_dims, bool out_max_value, int64_t top_k, int64_t axis, bool select_last_index) {
  set_axis(axis);
  set_keep_dims(keep_dims);
  set_out_max_value(out_max_value);
  set_top_k(top_k);
  set_select_last_index(select_last_index);
}

void ArgMinFusion::set_keep_dims(const bool keep_dims) { (void)this->AddAttr(kKeepDims, api::MakeValue(keep_dims)); }
void ArgMinFusion::set_out_max_value(bool out_max_value) { (void)AddAttr(kOutMaxValue, api::MakeValue(out_max_value)); }
void ArgMinFusion::set_top_k(int64_t top_k) { (void)this->AddAttr(kTopK, api::MakeValue(top_k)); }

bool ArgMinFusion::get_keep_dims() const {
  auto keep_dims = GetAttr(kKeepDims);
  MS_EXCEPTION_IF_NULL(keep_dims);
  return GetValue<bool>(keep_dims);
}

bool ArgMinFusion::get_out_max_value() const {
  auto value_ptr = GetAttr(kOutMaxValue);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<bool>(value_ptr);
}

int64_t ArgMinFusion::get_top_k() const {
  auto value_ptr = GetAttr(kTopK);
  MS_EXCEPTION_IF_NULL(value_ptr);
  return GetValue<int64_t>(value_ptr);
}

void ArgMinFusion::set_select_last_index(bool select_last_index) {
  (void)this->AddAttr(kSelectLastIndex, api::MakeValue(select_last_index));
}

bool ArgMinFusion::get_select_last_index() const {
  auto value_ptr = GetAttr(kSelectLastIndex);
  if (value_ptr == nullptr) {
    return false;
  }
  return GetValue<bool>(value_ptr);
}

void ArgMinFusion::set_axis(const int64_t axis) { (void)this->AddAttr(kAxis, api::MakeValue(axis)); }

void ArgMinFusion::set_output_type(const TypeId output_type) {
  (void)this->AddAttr(kOutputType, api::Type::GetType(output_type));
}

int64_t ArgMinFusion::get_axis() const { return GetValue<int64_t>(GetAttr(kAxis)); }

TypeId ArgMinFusion::get_output_type() const {
  auto output_type = GetAttr(kOutputType);
  MS_EXCEPTION_IF_NULL(output_type);
  auto tensor_type = output_type->cast<api::TensorTypePtr>();
  MS_EXCEPTION_IF_NULL(tensor_type);
  auto type_ptr = tensor_type->element();
  MS_EXCEPTION_IF_NULL(type_ptr);
  return type_ptr->type_id();
}
}  // namespace ops
}  // namespace mindspore
