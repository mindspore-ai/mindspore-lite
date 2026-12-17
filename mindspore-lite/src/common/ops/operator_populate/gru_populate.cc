/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#include "src/common/ops/operator_populate/operator_populate_register.h"
#include "nnacl_c/fp32/gru_fp32.h"
#include "infer/gru.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"
using mindspore::ops::kBidirectional;
using mindspore::ops::kNameGRU;
using mindspore::schema::PrimitiveType_GRU;

namespace mindspore {
namespace lite {
namespace {
constexpr auto kGruAttrHiddenSize = "hidden_size";
constexpr auto kGruAttrLinearBeforeReset = "linear_before_reset";
constexpr auto kGruAttrReverse = "reverse";
}  // namespace

OpParameter *PopulateGruOpParameter(const BaseOperatorPtr &base_operator) {
  auto param = reinterpret_cast<GruParameter *>(PopulateOpParameter<GruParameter>(base_operator));
  if (param == nullptr) {
    MS_LOG(ERROR) << "new GruParameter failed.";
    return nullptr;
  }

  auto attr_bidirectional = base_operator->GetPrim()->GetAttr(kBidirectional);
  if (attr_bidirectional == nullptr) {
    MS_LOG(ERROR) << "The attr(" << kBidirectional << ") of operator(" << base_operator->name() << ") not exist";
    MSLiteFree(param);
    return nullptr;
  }
  param->bidirectional_ = GetValue<bool>(attr_bidirectional);
  param->reverse_ = false;
  param->has_bias_ = false;
  param->has_seq_lens_ = false;
  param->has_initial_h_ = false;
  param->linear_before_reset_ = 0;

  // hidden_size
  auto attr_hidden_size = base_operator->GetPrim()->GetAttr(kGruAttrHiddenSize);
  if (attr_hidden_size != nullptr) {
    param->hidden_size_ = static_cast<int>(GetValue<int64_t>(attr_hidden_size));
  }

  // linear_before_reset
  auto attr_linear_before_reset = base_operator->GetPrim()->GetAttr(kGruAttrLinearBeforeReset);
  if (attr_linear_before_reset != nullptr) {
    param->linear_before_reset_ = GetValue<int64_t>(attr_linear_before_reset) != 0;
  }

  auto attr_reverse = base_operator->GetPrim()->GetAttr(kGruAttrReverse);
  if (attr_reverse != nullptr) {
    param->reverse_ = GetValue<bool>(attr_reverse);
  }

  // has_bias / has_seq_lens / has_initial_h: set by onnx_inputs_adjust when optional inputs are filled
  auto attr_has_bias = base_operator->GetPrim()->GetAttr("has_bias");
  if (attr_has_bias != nullptr) {
    param->has_bias_ = GetValue<bool>(attr_has_bias);
  }
  auto attr_has_seq_lens = base_operator->GetPrim()->GetAttr("has_seq_lens");
  if (attr_has_seq_lens != nullptr) {
    param->has_seq_lens_ = GetValue<bool>(attr_has_seq_lens);
  }
  auto attr_has_initial_h = base_operator->GetPrim()->GetAttr("has_initial_h");
  if (attr_has_initial_h != nullptr) {
    param->has_initial_h_ = GetValue<bool>(attr_has_initial_h);
  }

  return reinterpret_cast<OpParameter *>(param);
}

REG_OPERATOR_POPULATE(kNameGRU, PrimitiveType_GRU, PopulateGruOpParameter)
}  // namespace lite
}  // namespace mindspore
