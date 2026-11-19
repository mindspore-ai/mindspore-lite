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

#include "extendrt/delegate/ascend_acl/profiling.h"
#include <iostream>
#include <memory>
#include <map>
#include <set>
#include <nlohmann/json.hpp>
#include "src/common/file_utils.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_prof_symbol.h"
#include "plugin/ascend/res_manager/symbol_interface/symbol_utils.h"

namespace mindspore {
namespace {
std::map<std::string, aclprofAicoreMetrics> kAicMetrics{{"ArithmeticUtilization", ACL_AICORE_ARITHMETIC_UTILIZATION},
                                                        {"PipeUtilization", ACL_AICORE_PIPE_UTILIZATION},
                                                        {"Memory", ACL_AICORE_MEMORY_BANDWIDTH},
                                                        {"MemoryL0", ACL_AICORE_L0B_AND_WIDTH},
                                                        {"ResourceConflictRatio", ACL_AICORE_RESOURCE_CONFLICT_RATIO},
                                                        {"MemoryUB", ACL_AICORE_MEMORY_UB},
                                                        {"None", ACL_AICORE_NONE}};
// The only value that enables a switch, matching the schema documented for the profiling config file.
constexpr auto kSwitchOn = "on";
constexpr auto kProfilerNode = "profiler";
// "msprofix" is a typo of "msproftx" that this file accepted for a long time. It is still honored so that
// config files written against the old spelling keep working, but a warning asks the user to rename it.
constexpr auto kMsprofTxKey = "msproftx";
constexpr auto kMsprofTxLegacyKey = "msprofix";
// Switches understood by the ACL backend. Unknown keys used to be dropped without any trace, which made a
// misspelled switch look like it worked (it simply collected less data), so they are reported now.
const std::set<std::string> kProfilerKeys{"switch", "output", "aic_metrics", "training_trace",  "aicpu",
                                          "hccl",   "l2",     kMsprofTxKey,  kMsprofTxLegacyKey};

bool GetProfilingSwitch(const nlohmann::json &profiling_info, const std::string &key,
                        const std::string &legacy_key = "") {
  auto item = profiling_info.find(key);
  if (item == profiling_info.end() && !legacy_key.empty()) {
    item = profiling_info.find(legacy_key);
    if (item != profiling_info.end()) {
      MS_LOG(WARNING) << "The key \"" << legacy_key << "\" in the profiling config file is a typo of \"" << key
                      << "\", please rename it. It is still honored for compatibility.";
    }
  }
  if (item == profiling_info.end()) {
    return false;
  }
  if (!item->is_string()) {
    MS_LOG(WARNING) << "The value of \"" << key << "\" in the profiling config file should be a string, ignore it.";
    return false;
  }
  return item->get<std::string>() == kSwitchOn;
}

std::string GetProfilingString(const nlohmann::json &profiling_info, const std::string &key) {
  auto item = profiling_info.find(key);
  if (item == profiling_info.end()) {
    return "";
  }
  if (!item->is_string()) {
    MS_LOG(WARNING) << "The value of \"" << key << "\" in the profiling config file should be a string, ignore it.";
    return "";
  }
  return item->get<std::string>();
}

void WarnUnknownProfilingKeys(const nlohmann::json &profiling_info) {
  for (auto item = profiling_info.begin(); item != profiling_info.end(); ++item) {
    if (kProfilerKeys.count(item.key()) == 0) {
      MS_LOG(WARNING) << "The key \"" << item.key() << "\" is not supported by the ACL profiling backend, ignore it.";
    }
  }
}

// Mask collected when the profiler is switched on without any additional switch.
const uint64_t kDefaultProfilingMask =
  ACL_PROF_ACL_API | ACL_PROF_TASK_TIME | ACL_PROF_AICORE_METRICS | ACL_PROF_RUNTIME_API;

uint64_t GetProfilingMask(const nlohmann::json &profiling_info) {
  WarnUnknownProfilingKeys(profiling_info);
  uint64_t mask = kDefaultProfilingMask;
  if (GetProfilingSwitch(profiling_info, "training_trace")) {
    mask |= ACL_PROF_TRAINING_TRACE;
  }
  if (GetProfilingSwitch(profiling_info, "aicpu")) {
    mask |= ACL_PROF_AICPU;
  }
  if (GetProfilingSwitch(profiling_info, "hccl")) {
    mask |= ACL_PROF_HCCL_TRACE;
  }
  if (GetProfilingSwitch(profiling_info, "l2")) {
    mask |= ACL_PROF_L2CACHE;
  }
  if (GetProfilingSwitch(profiling_info, kMsprofTxKey, kMsprofTxLegacyKey)) {
    mask |= ACL_PROF_MSPROFTX;
  }
  return mask;
}

std::string RealPath(const char *path) {
  if (path == nullptr) {
    MS_LOG(ERROR) << "path is nullptr";
    return "";
  }
  if ((strlen(path)) >= PATH_MAX) {
    MS_LOG(ERROR) << "path is too long";
    return "";
  }
  auto resolved_path = std::make_unique<char[]>(PATH_MAX);
  if (resolved_path == nullptr) {
    MS_LOG(ERROR) << "new resolved_path failed";
    return "";
  }
  auto real_path = realpath(path, resolved_path.get());
  if (real_path == nullptr || strlen(real_path) == 0) {
    MS_LOG(ERROR) << "file path not exists: " << path;
    return "";
  }
  std::string res = resolved_path.get();
  return res;
}
}  // namespace

bool Profiling::Init(const std::string &profiling_file, uint32_t device_id) {
  device_id_ = device_id;
  auto real_path = RealPath(profiling_file.c_str());
  std::ifstream ifs(real_path);
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return false;
  }
  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << " open failed";
    return false;
  }
  try {
    profiling_json_ = nlohmann::json::parse(ifs);
  } catch (const nlohmann::json::parse_error &error) {
    MS_LOG(ERROR) << "parse json file failed, please check your file.";
    return false;
  }
  auto profiler_item = profiling_json_.find(kProfilerNode);
  if (profiler_item == profiling_json_.end() || !profiler_item->is_object()) {
    MS_LOG(ERROR) << "profiler is required in profiling json file.";
    return false;
  }
  const auto &profiling_info = *profiler_item;
  if (GetProfilingSwitch(profiling_info, "switch")) {
    is_profiling_open_ = true;
    profiling_mask_ = GetProfilingMask(profiling_info);
  }
  auto output_path = GetProfilingString(profiling_info, "output");
  if (!output_path.empty()) {
    output_path_ = output_path;
  }
  auto aic_metrics_key = GetProfilingString(profiling_info, "aic_metrics");
  if (!aic_metrics_key.empty()) {
    if (kAicMetrics.find(aic_metrics_key) != kAicMetrics.end()) {
      aic_metrics_ = kAicMetrics.at(aic_metrics_key);
    } else {
      MS_LOG(WARNING) << "The value of aic_metrics is invalid";
    }
  }
  return true;
}

bool Profiling::StartProfiling(const aclrtStream &stream) {
  MS_LOG(INFO) << "Start to profile";
  aclError ret = CALL_ASCEND_API(aclprofInit, output_path_.c_str(), output_path_.length());
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "aclprofInit failed, ret = " << ret;
    return false;
  }
  uint32_t device_list[1] = {device_id_};
  uint32_t device_num = 1;
  acl_config_ = CALL_ASCEND_API(aclprofCreateConfig, device_list, device_num, aic_metrics_, nullptr, profiling_mask_);
  ret = CALL_ASCEND_API(aclprofStart, acl_config_);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "aclprofStart start failed, ret = " << ret;
    return false;
  }
  return true;
}

bool Profiling::StopProfiling(const aclrtStream &stream) {
  MS_LOG(INFO) << "End to profile";
  aclError ret = CALL_ASCEND_API(aclprofStop, acl_config_);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "aclprofDestroyConfig failed, ret = " << ret;
    return false;
  }
  ret = CALL_ASCEND_API(aclprofDestroyConfig, acl_config_);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "aclprofDestroyConfig failed, ret = " << ret;
    return false;
  }
  ret = CALL_ASCEND_API(aclprofFinalize);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "aclProfFinalize failed, ret = " << ret;
    return false;
  }
  return true;
}
}  // namespace mindspore
