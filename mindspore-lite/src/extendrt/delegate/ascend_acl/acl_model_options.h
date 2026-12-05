/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#ifndef delegate_MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ASCEND_SRC_ACL_MODEL_OPTIONS_H_
#define delegate_MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ASCEND_SRC_ACL_MODEL_OPTIONS_H_

#include <string>
#include <set>
#include <vector>
#include <utility>
#include <memory>
#include "mindapi/base/format.h"
#include "acl/acl_mdl.h"

namespace mindspore {

template <typename T>
struct ModelExecConfigAttr {
 private:
  T value_;

 public:
  ModelExecConfigAttr() = default;
  explicit ModelExecConfigAttr(const T &value) : value_(value) {}
  T &Value() { return value_; }
  static constexpr size_t Size() { return sizeof(T); }
};

struct ModelExecConfig {
  ModelExecConfigAttr<int32_t> stream_sync_timeout{0};
  ModelExecConfigAttr<int32_t> priority{0};
  bool has_priority = false;
};

struct AclModelOptions {
  int32_t device_id;
  std::string dump_path;
  std::string profiling_path;
  std::string model_path;
  bool enable_default_context = false;
  bool multi_model_sharing_mem_prepare = false;
  bool multi_model_sharing_mem = false;
  bool share_weightspace = false;
  bool share_workspace = false;
  bool share_weightspace_workspace = false;
  bool is_bundle_model = false;
  std::vector<std::string> input_names;
  std::vector<std::string> output_names;
  std::string pids = "";
  uint64_t sharable_handle = 0;
  ModelExecConfig model_exec_config;
  AclModelOptions() : device_id(0) {}
};

struct AclDynamicShapeOptions {
  std::set<uint64_t> batch_size;
  std::set<std::pair<uint64_t, uint64_t>> image_size;
  std::pair<aclmdlIODims *, size_t> dynamic_dims;
  std::vector<Format> input_format;
  std::vector<std::vector<int64_t>> input_shapes;
};

}  // namespace mindspore
#endif  // MINDSPORE_LITE_SRC_EXTENDRT_KERNEL_ASCEND_SRC_ACL_MODEL_OPTIONS_H_
