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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_FP32_GRAD_RULE_REGISTRY_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_FP32_GRAD_RULE_REGISTRY_H_

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include "tools/converter/micro/coder/train/grad_rule.h"

namespace mindspore::lite::micro {
using GradRuleCreator = std::function<std::unique_ptr<GradRule>()>;

class Fp32GradRuleRegistry {
 public:
  static Fp32GradRuleRegistry *GetInstance();
  // builtin_custom_type is non-empty only for built-in custom operators (node_type_ ==
  // schema::PrimitiveType_Custom, e.g. the "Conv3D" type name); every other operator passes
  // "", keeping register/lookup behavior identical to before this dimension existed. It
  // mirrors CoderKey::builtin_custom_type_ of the forward OpCoderFactory: the integer
  // primitive_type alone cannot distinguish custom operators sharing PrimitiveType_Custom.
  int Register(int primitive_type, GradRuleCreator creator, const std::string &builtin_custom_type = "");
  std::unique_ptr<GradRule> Create(int primitive_type, const std::string &builtin_custom_type = "") const;

 private:
  std::map<std::pair<int, std::string>, GradRuleCreator> creators_;
};

int RegisterBuiltinFp32GradRules();
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_FP32_GRAD_RULE_REGISTRY_H_
