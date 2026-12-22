/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_CONFIG_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_CONFIG_H_

#include <map>
#include <string>
#include <vector>

namespace mindspore::lite::micro {
enum class Target {
  kX86 = 0,
  kARM64 = 1,
  kARM32 = 2,
  kCortex_M = 3,
  kRiscV = 4,
  kAllTargets = 90,
  kTargetUnknown = 99
};
enum CodeMode { Inference = 0, Train = 1, Code_Unknown = 99 };
enum class AllocateMemoryType { kDynamic = 0, kStatic = 1, kAllocUnknown = 99 };
enum class TrainMode { kNone = 0, kFp32 = 1, kQasInt8 = 2 };
enum class LossType {
  kNone = 0,
  kSoftmaxCrossEntropy = 1,
  kMeanSquaredError = 2,
  kCrossEntropy = 3,
  kNLLLoss = 4,
  kBCEWithLogits = 5
};
enum class OptimizerType { kSgdWithMomentum = 0, kAdam = 1 };

constexpr float kDefaultAdamBeta1 = 0.9f;
constexpr float kDefaultAdamBeta2 = 0.999f;
constexpr float kDefaultAdamEpsilon = 1e-8f;
constexpr int kDefaultTrainBatchSize = 1;

struct MicroTrainParam {
  TrainMode train_mode = TrainMode::kNone;
  bool dump_training_graph = false;
  LossType loss = LossType::kNone;
  std::string label_tensor_name;
  OptimizerType optimizer = OptimizerType::kSgdWithMomentum;
  float learning_rate = 0.0f;
  float momentum = 0.0f;
  float beta1 = kDefaultAdamBeta1;
  float beta2 = kDefaultAdamBeta2;
  float epsilon = kDefaultAdamEpsilon;
  int batch_size = kDefaultTrainBatchSize;
  std::vector<std::string> frozen_node;
};

struct MicroParam {
  std::string codegen_mode = "Inference";
  std::string target;
  std::string changeable_weights_name;
  bool enable_micro{false};
  bool enable_micro_minimal{false};
  std::string math_lib{"expf"};
  bool support_parallel{false};
  bool debug_mode{false};
  std::string save_path;
  std::string project_name;
  bool is_last_model{false};
  bool keep_original_weight{false};
  std::vector<std::vector<std::string>> graph_inputs_template;
  std::map<std::string, std::vector<std::string>> graph_inputs_origin_info;
  std::vector<std::string> dynamic_symbols;
  std::vector<size_t> dynamic_symbols_num;
  std::map<std::string, std::vector<int>> dynamic_symbols_map;
  std::vector<std::vector<std::vector<int>>> graph_inputs_shape_infos;
  std::map<std::string, std::vector<std::vector<int>>> inputs_shape_by_scenes;
  std::string allocate_memory_type = "dynamic";
  MicroTrainParam train_param;
  bool riscv_optimize{false};
};

class Configurator {
 public:
  static Configurator *GetInstance() {
    static Configurator configurator;
    return &configurator;
  }

  void set_code_path(const std::string &code_path) { code_path_ = code_path; }
  std::string code_path() const { return code_path_; }

  void set_target(Target target) { target_ = target; }
  Target target() const { return target_; }

  // The name the user wrote in the config (e.g. "x86" instead of Target::kX86);
  // diagnostics should speak the user's vocabulary.
  void set_target_name(const std::string &target_name) { target_name_ = target_name; }
  const std::string &target_name() const { return target_name_; }

  void set_code_mode(CodeMode code_mode) { code_mode_ = code_mode; }
  CodeMode code_mode() const { return code_mode_; }

  void set_debug_mode(bool debug) { debug_mode_ = debug; }
  bool debug_mode() const { return debug_mode_; }

  void set_micro_minimal(bool minimal) { micro_minimal_ = minimal; }
  bool micro_minimal() const { return micro_minimal_; }

  // C symbol substituted for libm expf in generated sigmoid code; the value
  // must have the expf signature. The default uses the original Sigmoid kernel.
  void set_math_lib(const std::string &math_lib) { math_lib_ = math_lib.empty() ? "expf" : math_lib; }
  const std::string &math_lib() const { return math_lib_; }
  // math_lib accepts "header.h:symbol" - the header is included at the call
  // site instead of an extern prototype; without a header the extern is emitted
  std::string math_lib_header() const {
    auto pos = math_lib_.find(':');
    return pos == std::string::npos ? "" : math_lib_.substr(0, pos);
  }
  std::string math_lib_symbol() const {
    auto pos = math_lib_.find(':');
    return pos == std::string::npos ? math_lib_ : math_lib_.substr(pos + 1);
  }
  void set_support_parallel(bool parallel) { support_parallel_ = parallel; }
  bool support_parallel() const { return support_parallel_; }

  void set_proj_dir(const std::string &dir) { proj_dir_ = dir; }
  std::string proj_dir() const { return proj_dir_; }

  void set_keep_original_weight(bool keep_weight) { keep_original_weight_ = keep_weight; }
  bool keep_original_weight() const { return keep_original_weight_; }

  void set_changeable_weights_name(const std::string &weights_name) { changeable_weights_name_ = weights_name; }
  const std::string &changeable_weights_name() const { return changeable_weights_name_; }

  void set_dynamic_shape(bool dynamic_shape) { dynamic_shape_ = dynamic_shape; }
  bool dynamic_shape() const { return dynamic_shape_; }

  void set_riscv_optimize(bool riscv_optimize) { riscv_optimize_ = riscv_optimize; }
  bool riscv_optimize() const { return riscv_optimize_; }

  void set_dynamic_symbols(const std::vector<std::string> &dynamic_symbols) { dynamic_symbols_ = dynamic_symbols; }
  const std::vector<std::string> &dynamic_symbols() const { return dynamic_symbols_; }

  void set_dynamic_symbols_num(const std::vector<size_t> &dynamic_symbols_num) {
    dynamic_symbols_num_ = dynamic_symbols_num;
  }
  const std::vector<size_t> &dynamic_symbols_num() const { return dynamic_symbols_num_; }

  void set_dynamic_symbols_map(const std::map<std::string, std::vector<int>> &dynamic_symbols_map) {
    dynamic_symbols_map_ = dynamic_symbols_map;
  }
  const std::map<std::string, std::vector<int>> &dynamic_symbols_map() const { return dynamic_symbols_map_; }

  void set_user_graph_inputs_template(const std::vector<std::vector<std::string>> &graph_inputs_template) {
    user_graph_inputs_template_ = graph_inputs_template;
  }
  const std::vector<std::vector<std::string>> &user_graph_inputs_template() const {
    return user_graph_inputs_template_;
  }

  void set_graph_inputs_shape_infos(const std::vector<std::vector<std::vector<int>>> &graph_inputs_shape_infos) {
    graph_inputs_shape_infos_ = graph_inputs_shape_infos;
  }
  const std::vector<std::vector<std::vector<int>>> &graph_inputs_shape_infos() { return graph_inputs_shape_infos_; }

  void set_allocate_memory_type(AllocateMemoryType allocate_memory_type) {
    allocate_memory_type_ = allocate_memory_type;
  }
  AllocateMemoryType allocate_memory_type() const { return allocate_memory_type_; }

  void set_train_param(const MicroTrainParam &train_param) { train_param_ = train_param; }
  const MicroTrainParam &train_param() const { return train_param_; }
  bool uses_legacy_train_graph() const {
    return code_mode_ == CodeMode::Train && train_param_.train_mode == TrainMode::kNone;
  }

 private:
  Configurator() = default;
  ~Configurator() = default;
  std::string code_path_;
  Target target_{Target::kTargetUnknown};
  std::string target_name_;
  CodeMode code_mode_{Code_Unknown};
  bool support_parallel_{false};
  bool micro_minimal_{false};
  std::string math_lib_{"expf"};
  bool debug_mode_{false};
  bool keep_original_weight_{false};
  bool dynamic_shape_{false};
  std::string proj_dir_;
  std::string changeable_weights_name_;
  std::vector<std::string> dynamic_symbols_;
  std::vector<size_t> dynamic_symbols_num_;
  std::map<std::string, std::vector<int>> dynamic_symbols_map_;
  std::vector<std::vector<std::vector<int>>> graph_inputs_shape_infos_;
  std::vector<std::vector<std::string>> user_graph_inputs_template_;
  bool riscv_optimize_{false};
  AllocateMemoryType allocate_memory_type_{AllocateMemoryType::kDynamic};
  MicroTrainParam train_param_;
};
}  // namespace mindspore::lite::micro
using mindspore::lite::micro::Target;
constexpr mindspore::lite::micro::Target kX86 = mindspore::lite::micro::Target::kX86;
constexpr mindspore::lite::micro::Target kARM64 = mindspore::lite::micro::Target::kARM64;
constexpr mindspore::lite::micro::Target kARM32 = mindspore::lite::micro::Target::kARM32;
constexpr mindspore::lite::micro::Target kCortex_M = mindspore::lite::micro::Target::kCortex_M;
constexpr mindspore::lite::micro::Target kRiscV = mindspore::lite::micro::Target::kRiscV;
constexpr mindspore::lite::micro::Target kAllTargets = mindspore::lite::micro::Target::kAllTargets;
constexpr mindspore::lite::micro::Target kTargetUnknown = mindspore::lite::micro::Target::kTargetUnknown;
#endif  // MICRO_CODER_CONFIG_H
