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

#include "tools/converter/config_parser/train_param_parser.h"

#include <cerrno>
#include <cstdint>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>
#include <string>

#include "src/common/log_adapter.h"
#include "src/common/log_util.h"
#include "tools/common/string_util.h"

namespace mindspore {
namespace lite {
namespace {
const std::map<std::string, micro::TrainMode> kSupportedTrainModes = {{"fp32", micro::TrainMode::kFp32},
                                                                      {"qas_int8", micro::TrainMode::kQasInt8}};
const std::map<std::string, micro::LossType> kSupportedLosses = {
  {"softmax_cross_entropy", micro::LossType::kSoftmaxCrossEntropy},
  {"mean_squared_error", micro::LossType::kMeanSquaredError}};
const std::map<std::string, micro::OptimizerType> kSupportedOptimizers = {
  {"sgd_with_momentum", micro::OptimizerType::kSgdWithMomentum}, {"adam", micro::OptimizerType::kAdam}};

bool IsTrainConfigEmpty(const TrainParamString &train_param_string) {
  return train_param_string.train_mode.empty() && train_param_string.dump_training_graph.empty() &&
         train_param_string.loss.empty() && train_param_string.label_tensor_name.empty() &&
         train_param_string.optimizer.empty() && train_param_string.learning_rate.empty() &&
         train_param_string.momentum.empty() && train_param_string.beta1.empty() && train_param_string.beta2.empty() &&
         train_param_string.epsilon.empty() && train_param_string.batch_size.empty();
}

template <typename T>
STATUS ParseEnumValue(const std::map<std::string, T> &supported_values, const std::string &str, const std::string &name,
                      T *value) {
  if (str.empty()) {
    MS_LOG(ERROR) << name << " must be set in [train].";
    return RET_INPUT_PARAM_INVALID;
  }
  auto iter = supported_values.find(str);
  if (iter == supported_values.end()) {
    MS_LOG(ERROR) << name << " is not supported in [train], value: " << str;
    return RET_INPUT_PARAM_INVALID;
  }
  *value = iter->second;
  return RET_OK;
}

STATUS ParseFloatValue(const std::string &str, const std::string &name, float *value) {
  MS_CHECK_TRUE_MSG(value != nullptr, RET_INPUT_PARAM_INVALID, value must be non - null);
  if (str.empty()) {
    MS_LOG(ERROR) << name << " must be set in [train].";
    return RET_INPUT_PARAM_INVALID;
  }
  std::istringstream iss(str);
  float result = 0.0f;
  iss >> result;
  if (iss.fail() || !iss.eof() || !std::isfinite(result)) {
    MS_LOG(ERROR) << name << " is invalid in [train], value: " << str;
    return RET_INPUT_PARAM_INVALID;
  }
  *value = result;
  return RET_OK;
}

STATUS ParseIntValue(const std::string &str, const std::string &name, int *value) {
  MS_CHECK_TRUE_MSG(value != nullptr, RET_INPUT_PARAM_INVALID, value must be non - null);
  if (str.empty()) {
    MS_LOG(ERROR) << name << " must be set in [train].";
    return RET_INPUT_PARAM_INVALID;
  }
  std::istringstream iss(str);
  int64_t result = 0;
  iss >> result;
  if (iss.fail() || !iss.eof() || result > INT_MAX || result < INT_MIN) {
    MS_LOG(ERROR) << name << " is invalid in [train], value: " << str;
    return RET_INPUT_PARAM_INVALID;
  }
  *value = static_cast<int>(result);
  return RET_OK;
}
}  // namespace

STATUS TrainParamParser::ParseTrainParam(const TrainParamString &train_param_string,
                                         micro::MicroTrainParam *train_param) {
  CHECK_NULL_RETURN(train_param);
  if (!train_param_string.configured && IsTrainConfigEmpty(train_param_string)) {
    train_param->train_mode = micro::TrainMode::kNone;
    return RET_OK;
  }

  STATUS ret =
    ParseEnumValue(kSupportedTrainModes, train_param_string.train_mode, "train_mode", &train_param->train_mode);
  if (ret != RET_OK) {
    return ret;
  }

  if (!train_param_string.dump_training_graph.empty() &&
      !ConvertBool(train_param_string.dump_training_graph, &train_param->dump_training_graph)) {
    MS_LOG(ERROR) << "dump_training_graph is invalid in [train], value: " << train_param_string.dump_training_graph;
    return RET_INPUT_PARAM_INVALID;
  }

  ret = ParseEnumValue(kSupportedLosses, train_param_string.loss, "loss", &train_param->loss);
  if (ret != RET_OK) {
    return ret;
  }

  if (train_param_string.label_tensor_name.empty()) {
    MS_LOG(ERROR) << "label_tensor_name must be set in [train].";
    return RET_INPUT_PARAM_INVALID;
  }
  train_param->label_tensor_name = train_param_string.label_tensor_name;

  ret = ParseEnumValue(kSupportedOptimizers, train_param_string.optimizer, "optimizer", &train_param->optimizer);
  if (ret != RET_OK) {
    return ret;
  }

  ret = ParseFloatValue(train_param_string.learning_rate, "learning_rate", &train_param->learning_rate);
  if (ret != RET_OK) {
    return ret;
  }
  if (train_param->learning_rate <= 0.0f) {
    MS_LOG(ERROR) << "learning_rate in [train] must be greater than 0.";
    return RET_INPUT_PARAM_INVALID;
  }

  if (train_param->optimizer == micro::OptimizerType::kSgdWithMomentum) {
    ret = ParseFloatValue(train_param_string.momentum, "momentum", &train_param->momentum);
    if (ret != RET_OK) {
      return ret;
    }
    if (train_param->momentum < 0.0f) {
      MS_LOG(ERROR) << "momentum in [train] must be greater than or equal to 0.";
      return RET_INPUT_PARAM_INVALID;
    }
  } else {
    if (!train_param_string.momentum.empty()) {
      MS_LOG(ERROR) << "momentum is only supported by sgd_with_momentum in [train].";
      return RET_INPUT_PARAM_INVALID;
    }
    if (!train_param_string.beta1.empty()) {
      ret = ParseFloatValue(train_param_string.beta1, "beta1", &train_param->beta1);
      if (ret != RET_OK) {
        return ret;
      }
    }
    if (!train_param_string.beta2.empty()) {
      ret = ParseFloatValue(train_param_string.beta2, "beta2", &train_param->beta2);
      if (ret != RET_OK) {
        return ret;
      }
    }
    if (!train_param_string.epsilon.empty()) {
      ret = ParseFloatValue(train_param_string.epsilon, "epsilon", &train_param->epsilon);
      if (ret != RET_OK) {
        return ret;
      }
    }
    if (train_param->beta1 < 0.0f || train_param->beta1 >= 1.0f || train_param->beta2 < 0.0f ||
        train_param->beta2 >= 1.0f || train_param->epsilon <= 0.0f) {
      MS_LOG(ERROR) << "Adam requires beta1 and beta2 in [0, 1), and epsilon greater than 0.";
      return RET_INPUT_PARAM_INVALID;
    }
  }

  ret = ParseIntValue(train_param_string.batch_size, "batch_size", &train_param->batch_size);
  if (ret != RET_OK) {
    return ret;
  }
  if (train_param->batch_size <= 0) {
    MS_LOG(ERROR) << "batch_size in [train] must be greater than 0.";
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}
}  // namespace lite
}  // namespace mindspore
