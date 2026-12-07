/**
 * Copyright 2023-2026 Huawei Technologies Co., Ltd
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
#include "src/litert/allocator_dispatch.h"
#include "src/common/ops/operator_populate/operator_populate_register.h"
#include "nnacl_c/fp32/activation_fp32.h"
#include "mindspore/ops/op_def/auto_generate/gen_lite_ops.h"
#include "src/common/ops/primitive/activation.h"
#include "infer/leaky_relu.h"
#include "infer/ops_func_impl/hswish.h"
#include "infer/softplus.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_a.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_e.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_g.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_h.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_l.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_s.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
using mindspore::ops::kActivationType;
using mindspore::ops::kAlpha;
using mindspore::ops::kApproximate;
using mindspore::ops::kBeta;
using mindspore::ops::kMaxVal;
using mindspore::ops::kMinVal;
using mindspore::ops::kNameActivation;
using mindspore::ops::kNameCeLU;
using mindspore::ops::kNameElu;
using mindspore::ops::kNameGeLU;
using mindspore::ops::kNameHSigmoid;
using mindspore::ops::kNameHSwish;
using mindspore::ops::kNameLeakyRelu;
using mindspore::ops::kNameReLU;
using mindspore::ops::kNameReLU6;
using mindspore::ops::kNameSigmoid;
using mindspore::ops::kNameSoftplus;
using mindspore::ops::kNameTanh;
using mindspore::schema::PrimitiveType_Activation;

namespace mindspore {
namespace lite {
OpParameter *PopulateActivationOpParameter(const BaseOperatorPtr &base_operator) {
  auto param = reinterpret_cast<ActivationParameter *>(PopulateOpParameter<ActivationParameter>());
  if (param == nullptr) {
    MS_LOG(ERROR) << "new ActivationParameter failed.";
    return nullptr;
  }
  mindspore::ValuePtr attr = base_operator->GetPrim()->GetAttr(kActivationType);
  if (attr != nullptr) {
    auto activation_type = ActivationType(GetValue<int64_t>(attr));
    static const std::set<ActivationType> activation_types = {RELU,
                                                              RELU6,
                                                              LEAKY_RELU,
                                                              SIGMOID,
                                                              TANH,
                                                              SWISH,
                                                              HSWISH,
                                                              HSIGMOID,
                                                              HARD_TANH,
                                                              GELU,
                                                              SOFTPLUS,
                                                              ELU,
                                                              static_cast<ActivationType>(schema::ActivationType_CELU)};
    if (activation_types.find(activation_type) == activation_types.end()) {
      MS_LOG(ERROR) << "invalid activation type: " << activation_type;
      MSLiteFree(param);
      return nullptr;
    }
    param->type_ = static_cast<int>(activation_type);
  } else {
    auto type_name = base_operator->name();
    static const std::map<std::string, ActivationType> op_type_map = {
      {kNameReLU, RELU},
      {kNameReLU6, RELU6},
      {kNameLeakyRelu, LEAKY_RELU},
      {kNameSigmoid, SIGMOID},
      {kNameTanh, TANH},
      {kNameHSwish, HSWISH},
      {kNameHSigmoid, HSIGMOID},
      {kNameGeLU, GELU},
      {kNameSoftplus, SOFTPLUS},
      {kNameElu, ELU},
      {kNameCeLU, static_cast<ActivationType>(schema::ActivationType_CELU)}};
    auto iter = op_type_map.find(type_name);
    if (iter == op_type_map.end()) {
      MS_LOG(ERROR) << "invalid activation type: " << type_name;
      MSLiteFree(param);
      return nullptr;
    }
    param->type_ = static_cast<int>(iter->second);
  }

  mindspore::ValuePtr alpha = base_operator->GetPrim()->GetAttr(kAlpha);
  if (alpha != nullptr) {
    param->alpha_ = GetValue<float>(alpha);
  }
  mindspore::ValuePtr beta = base_operator->GetPrim()->GetAttr(kBeta);
  if (beta != nullptr) {
    param->beta_ = GetValue<float>(beta);
  }
  mindspore::ValuePtr min_val = base_operator->GetPrim()->GetAttr(kMinVal);
  if (min_val != nullptr) {
    param->min_val_ = GetValue<float>(min_val);
  }
  mindspore::ValuePtr max_val = base_operator->GetPrim()->GetAttr(kMaxVal);
  if (max_val != nullptr) {
    param->max_val_ = GetValue<float>(max_val);
  }
  mindspore::ValuePtr approximate = base_operator->GetPrim()->GetAttr(kApproximate);
  if (approximate != nullptr) {
    param->approximate_ = GetValue<bool>(approximate);
  }

  return reinterpret_cast<OpParameter *>(param);
}

REG_OPERATOR_POPULATE(kNameActivation, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameReLU, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameReLU6, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameLeakyRelu, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameSigmoid, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameTanh, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameHSwish, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameHSigmoid, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameGeLU, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameSoftplus, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameElu, PrimitiveType_Activation, PopulateActivationOpParameter)
REG_OPERATOR_POPULATE(kNameCeLU, PrimitiveType_Activation, PopulateActivationOpParameter)
}  // namespace lite
}  // namespace mindspore
