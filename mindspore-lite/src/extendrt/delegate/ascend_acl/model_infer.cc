/**
 * Copyright 2021-2026 Huawei Technologies Co., Ltd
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

#include "extendrt/delegate/ascend_acl/model_infer.h"
#include <memory>
#include <string>
#include <vector>
#include "common/log_adapter.h"
#include "src/common/utils.h"
#include "plugin/ascend/res_manager/symbol_interface/acl_rt_symbol.h"
#include "plugin/ascend/res_manager/symbol_interface/symbol_utils.h"

namespace mindspore {
namespace {
std::mutex g_context_mutex;

struct ModelInferContextGuard {
  ModelInferContextGuard() {
    aclError ret = CALL_ASCEND_API(aclrtGetCurrentContext, &context_);
    if (ret != ACL_SUCCESS) {
      if (ret != ACL_ERROR_RT_CONTEXT_NULL) {
        MS_LOG(WARNING) << "Acl store env context failed. aclError: " << ret;
      }
    } else {
      stored_ = true;
    }
  }
  ~ModelInferContextGuard() {
    if (stored_) {
      aclError ret = CALL_ASCEND_API(aclrtSetCurrentContext, context_);
      if (ret != ACL_SUCCESS) {
        MS_LOG(WARNING) << "Acl restore env context failed.";
      }
    }
  }

 private:
  aclrtContext context_;
  bool stored_ = false;
};
void CleanupContextAndStream(aclrtContext *context, aclrtStream *stream, bool enable_default_context) {
  if (stream != nullptr && *stream != nullptr) {
    aclError ret = CALL_ASCEND_API(aclrtDestroyStream, *stream);
    if (ret != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Destroy stream failed, ret = " << ret;
    }
    *stream = nullptr;
  }
  // A shared context is owned by the caller, destroying it here would invalidate other models using it.
  if (!enable_default_context && context != nullptr && *context != nullptr) {
    aclError ret = CALL_ASCEND_API(aclrtDestroyContext, *context);
    if (ret != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Destroy context failed, ret = " << ret;
    }
  }
  if (context != nullptr) {
    *context = nullptr;
  }
}

Status SetDeviceOverflowMode() {
  std::string overflow_mode = common::GetEnv("MS_ASCEND_CHECK_OVERFLOW_MODE");
  if (overflow_mode == "INFNAN_MODE") {
    auto mode = aclrtFloatOverflowMode::ACL_RT_OVERFLOW_MODE_INFNAN;
    aclError ret = CALL_ASCEND_API(aclrtSetDeviceSatMode, mode);
    if (ret != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Set INFNAN mode failed";
      return Status(kLiteAclInitFailed, "Set INFNAN mode failed!");
    }
  } else if (overflow_mode == "SATURATION_MODE") {
    auto mode = aclrtFloatOverflowMode::ACL_RT_OVERFLOW_MODE_SATURATION;
    aclError ret = CALL_ASCEND_API(aclrtSetDeviceSatMode, mode);
    if (ret != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Set SATURATION mode failed";
      return Status(kLiteAclInitFailed, "Set SATURATION mode failed!");
    }
  }
  return kSuccess;
}
}  // namespace

ModelInfer::ModelInfer(const std::shared_ptr<AclModelOptions> &options)
    : init_flag_(false),
      device_type_("AscendCL"),
      context_(nullptr),
      stream_(nullptr),
      options_(options),
      model_process_(options),
      acl_env_(nullptr) {}

Status ModelInfer::Init() {
  auto start_time = lite::GetTimeUs();
  if (init_flag_) {
    MS_LOG(INFO) << "Acl has been initialized, skip.";
    return kSuccess;
  }
  if (options_ == nullptr) {
    MS_LOG(ERROR) << "Acl options is nullptr.";
    return Status(kLiteAclInitFailed, "Acl options is nullptr!");
  }
  std::string acl_init_option = !options_->dump_path.empty() ? options_->dump_path : std::string();
  acl_env_ = AclEnvGuard::GetAclEnv(acl_init_option);
  if (acl_env_ == nullptr) {
    MS_LOG(ERROR) << "Acl init failed.";
    return Status(kLiteAclInitFailed, "acl_env_ is nullptr, Acl init failed!");
  }
  if (!options_->profiling_path.empty()) {
    if (!profiling_.Init(options_->profiling_path, options_->device_id)) {
      MS_LOG(ERROR) << "Profiling init failed";
      return Status(kLiteFileError, "Profiling init failed, please check your file.");
    }
  }
  std::lock_guard<std::mutex> lock(g_context_mutex);
  int32_t device_id = options_->device_id;
  aclError ret = CALL_ASCEND_API(aclrtSetDevice, device_id);
  if (ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Acl open device " << device_id << " failed.";
    return Status(kLiteParamInvalid, "Acl open device failed, device_id is invalid.");
  }
  MS_LOG(INFO) << "Open device " << device_id << " success.";

  auto overflow_status = SetDeviceOverflowMode();
  if (overflow_status != kSuccess) {
    return overflow_status;
  }
  {
    ModelInferContextGuard guard;
    if (options_->enable_default_context) {
      ret = CALL_ASCEND_API(aclrtGetCurrentContext, &context_);
      if (ret != ACL_SUCCESS || context_ == nullptr) {
        context_ = nullptr;
        MS_LOG(ERROR) << "Get current acl context failed, ret " << ret;
        return Status(kLiteAclInitFailed, "Get current acl context failed!");
      }
    } else {
      ret = CALL_ASCEND_API(aclrtCreateContext, &context_, device_id);
      if (ret != ACL_SUCCESS) {
        context_ = nullptr;
        MS_LOG(ERROR) << "Acl create context failed.";
        return Status(kLiteAclInitFailed, "Acl create context failed!");
      }
    }

    aclrtRunMode run_mode;
    ret = CALL_ASCEND_API(aclrtGetRunMode, &run_mode);
    if (ret != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Acl get run mode failed.";
      CleanupContextAndStream(&context_, &stream_, options_->enable_default_context);
      return Status(kLiteAclInitFailed, "Acl get run mode failed!");
    }
    bool is_device = (run_mode == ACL_DEVICE);
    model_process_.SetIsDevice(is_device);
    MS_LOG(INFO) << "Get run mode success is device input/output " << is_device;
    if (profiling_.IsProfilingOpen()) {
      ret = CALL_ASCEND_API(aclrtCreateStream, &stream_);
      if (ret != ACL_SUCCESS) {
        stream_ = nullptr;
        MS_LOG(ERROR) << "Acl create stream failed";
        CleanupContextAndStream(&context_, &stream_, options_->enable_default_context);
        return Status(kLiteAclInitFailed, "Acl create stream failed!");
      }
      MS_LOG(INFO) << "Create stream for profiling success on device id " << device_id;
    }
    MS_LOG(INFO) << "Init model success, device id " << device_id << ", enable default context "
                 << options_->enable_default_context;
  }
  init_flag_ = true;
  auto end_time = lite::GetTimeUs();
  auto cost = end_time - start_time;
  MS_LOG(INFO) << "[init time] ModelInfer::Init() cost " << cost << " us";
  return kSuccess;
}

Status ModelInfer::Finalize(bool process_ends) {
  std::lock_guard<std::mutex> lock(g_context_mutex);
  if (!init_flag_) {
    MS_LOG(INFO) << "Init is not ok, no need to finalize.";
    return kSuccess;
  }
  {
    ModelInferContextGuard guard;
    aclError rt_ret = CALL_ASCEND_API(aclrtSetCurrentContext, context_);
    if (rt_ret != ACL_SUCCESS) {
      MS_LOG(ERROR) << "Set the ascend device context failed.";
      return Status(kLiteAclInitFailed, "Set the ascend device context failed!");
    }
    if (!model_process_.UnLoad()) {
      MS_LOG(ERROR) << "Unload model inner failed.";
    }
    if (profiling_.IsProfilingOpen()) {
      if (!profiling_.StopProfiling(stream_)) {
        MS_LOG(ERROR) << "Stop profiling failed";
      }
    }

    if (stream_ != nullptr) {
      rt_ret = CALL_ASCEND_API(aclrtDestroyStream, stream_);
      if (rt_ret != ACL_SUCCESS) {
        MS_LOG(ERROR) << "Destroy stream failed";
      }
      stream_ = nullptr;
    }
    // A shared context is owned by the caller, destroying it here would invalidate the other models using it.
    if (!options_->enable_default_context && context_ != nullptr) {
      rt_ret = CALL_ASCEND_API(aclrtDestroyContext, context_);
      if (rt_ret != ACL_SUCCESS) {
        MS_LOG(ERROR) << "Destroy context failed";
      }
    }
    // The handle must not outlive this model, even when the context itself belongs to the caller.
    context_ = nullptr;
    MS_LOG(INFO) << "End to destroy context.";
  }
  if (process_ends || AclEnvGuard::GetModelNum() == 0) {
    AclSharedMemoryManager::GetInstance().ReleaseDeviceMem(options_->device_id, options_->model_path);
  }
  aclError rt_ret = CALL_ASCEND_API(aclrtResetDevice, options_->device_id);
  if (rt_ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Reset device " << options_->device_id << " failed.";
  }
  MS_LOG(INFO) << "End to reset device " << options_->device_id;

  acl_env_ = nullptr;
  init_flag_ = false;
  return kSuccess;
}

Status ModelInfer::Load(const void *om_data, size_t om_data_size) {
  auto start_time = lite::GetTimeUs();
  ModelInferContextGuard guard;
  aclError rt_ret = CALL_ASCEND_API(aclrtSetCurrentContext, context_);
  if (rt_ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Set the ascend device context failed, ret = " << rt_ret;
    return Status(kLiteAclInitFailed, "Set the ascend device context failed!");
  }
  if (profiling_.IsProfilingOpen()) {
    MS_LOG(INFO) << "Ascend profiling is open";
    if (!profiling_.StartProfiling(stream_)) {
      MS_LOG(ERROR) << "Start profiling failed";
      return Status(kLiteAclInitFailed, "Start profiling failed!");
    }
  }
  auto ret = model_process_.Load(om_data, om_data_size);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Load model model failed.";
    return ret;
  }
  sharable_handle_ = model_process_.GetSharableHandle();
  auto end_time = lite::GetTimeUs();
  auto cost = end_time - start_time;
  MS_LOG(INFO) << "[init time] ModelInfer::Load() cost " << cost << " us";
  return kSuccess;
}

Status ModelInfer::Inference(const std::vector<mindspore::MSTensor> &inputs,
                             std::vector<mindspore::MSTensor> *outputs) {
  ModelInferContextGuard guard;
  aclError rt_ret = CALL_ASCEND_API(aclrtSetCurrentContext, context_);
  if (rt_ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Set the ascend device context failed, ret = " << rt_ret;
    return Status(kLiteAclInitFailed, "Set the ascend device context failed!");
  }
  auto ret = model_process_.PredictFromHost(inputs, outputs);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Model predict failed";
    return ret;
  }
  return kSuccess;
}

bool ModelInfer::UpdateWeights(const std::vector<MSTensor> &inputs) {
  ModelInferContextGuard guard;
  aclError rt_ret = CALL_ASCEND_API(aclrtSetCurrentContext, context_);
  if (rt_ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Set the ascend device context failed, ret = " << rt_ret;
    return false;
  }
  auto ret = model_process_.UpdateWeights(inputs);
  if (!ret) {
    MS_LOG(ERROR) << "Model UpdateWeights failed";
    return false;
  }
  return true;
}

const std::vector<std::vector<int64_t>> ModelInfer::GetOutputShape() { return model_process_.GetOutputShape(); }
const std::vector<std::vector<int64_t>> ModelInfer::GetInputShape() { return model_process_.GetInputShape(); }
const std::vector<TypeId> ModelInfer::GetInputDataType() { return model_process_.GetInputDataType(); }
const std::vector<TypeId> ModelInfer::GetOutputDataType() { return model_process_.GetOutputDataType(); }

Status ModelInfer::Resize(const std::vector<std::vector<int64_t>> &new_shapes) {
  ModelInferContextGuard guard;
  aclError rt_ret = CALL_ASCEND_API(aclrtSetCurrentContext, context_);
  if (rt_ret != ACL_SUCCESS) {
    MS_LOG(ERROR) << "Set the ascend device context failed, ret = " << rt_ret;
    return Status(kLiteAclInitFailed, "Set the ascend device context failed!");
  }
  auto ret = model_process_.Resize(new_shapes);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "model resize failed.";
    return ret;
  }
  return kSuccess;
}
}  // namespace mindspore
