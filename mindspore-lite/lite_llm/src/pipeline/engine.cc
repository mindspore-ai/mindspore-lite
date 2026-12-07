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
#include "pipeline/engine_internal.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#include "manifest/msl_format.h"

namespace mslite_llm {
namespace pipeline {

constexpr int kDefaultNumThreads = 2;

MSLlmGenerateConfig DefaultGenConfig() {
  constexpr int kDefaultMaxNewTokens = 256;
  MSLlmGenerateConfig gc = {};
  gc.max_new_tokens = kDefaultMaxNewTokens;
  gc.temperature = 0.0f;
  gc.top_k = 1;
  gc.top_p = 1.0f;
  gc.repetition_penalty = 1.0f;
  gc.override_sampler = 1;
  return gc;
}

void SetError(InternalEngine *e, const std::string &msg) {
  std::lock_guard<std::mutex> lock(e->error_mutex);
  e->last_error = msg;
}

bool PathDoesNotExist(const std::string &path) {
  struct stat path_stat {};
  if (::stat(path.c_str(), &path_stat) == 0) {
    return false;
  }
  return errno == ENOENT || errno == ENOTDIR;
}

/// The internal MSLlmStatus and public MSLLMStatus enums share values 0-6 but
/// diverge from 7 up (internal INTERNAL=7 vs public BUSY=7): map explicitly.
MSLLMStatus ToPublicStatus(MSLlmStatus status) {
  switch (status) {
    case MSLLM_SUCCESS:
      return kMSLLM_SUCCESS;
    case MSLLM_ERROR_INVALID_ARGS:
      return kMSLLM_ERROR_INVALID_ARGS;
    case MSLLM_ERROR_MODEL_LOAD:
      return kMSLLM_ERROR_MODEL_LOAD;
    case MSLLM_ERROR_INFERENCE:
      return kMSLLM_ERROR_INFERENCE;
    case MSLLM_ERROR_OOM:
      return kMSLLM_ERROR_OOM;
    case MSLLM_ERROR_NOT_SUPPORTED:
      return kMSLLM_ERROR_NOT_SUPPORTED;
    case MSLLM_ERROR_IO:
      return kMSLLM_ERROR_IO;
    case MSLLM_ERROR_INTERNAL:
      return kMSLLM_ERROR_INTERNAL;
    case MSLLM_ERROR_MISMATCHED_LORA:
      return kMSLLM_ERROR_MISMATCHED_LORA;
  }
  return kMSLLM_ERROR_INTERNAL;
}

MSLLMStatus LoadEngineResources(InternalEngine *e, const std::string &path) {
  std::string error;
  // A failed Build may be retried with a different package on the same handle.
  ModelResources resources;
  ModelManifest manifest;
  auto status = mslite_llm::LoadModelResources(path, &resources, MSLLM_BACKEND_NNRT, &error);
  if (status == MSLLM_ERROR_OOM) {
    return kMSLLM_ERROR_OOM;
  }
  if (status != MSLLM_SUCCESS) {
    SetError(e, "resource load: " + error);
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  if (resources.single_file) {
    status = mslite_llm::BuildModelManifestFromKv(*resources.package_reader, &manifest, &error);
  } else {
    status = mslite_llm::LoadModelManifest(path + "/manifest.json", &manifest, &error);
  }
  if (status != MSLLM_SUCCESS) {
    SetError(e, "manifest load: " + error);
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  e->resources = std::move(resources);
  e->manifest = std::move(manifest);
  return kMSLLM_SUCCESS;
}

MSLLMStatus LoadEngineModel(InternalEngine *e, const std::string &path) {
  MSLlmModelConfig model_cfg = {};
  model_cfg.max_context_len =
    e->manifest.npu.present ? e->manifest.npu.max_length : e->manifest.architecture.max_position_embeddings;
  model_cfg.max_batch_size = 1;
  MSLlmEngineConfig engine_cfg = {};
  engine_cfg.backend_type = MSLLM_BACKEND_NNRT;
  engine_cfg.num_threads = kDefaultNumThreads;
  e->model = std::make_unique<mslite_llm::ModelInstance>();
  auto status = e->resources.single_file ? e->model->Load(path, e->manifest, model_cfg, engine_cfg)
                                         : e->model->Load(path, model_cfg, engine_cfg);
  if (status != MSLLM_SUCCESS) {
    SetError(e, "model load failed");
    e->model.reset();
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  mslite_llm::BackendConfig backend_cfg;
  backend_cfg.resources = &e->resources;
  backend_cfg.manifest = &e->manifest;
  backend_cfg.num_threads = kDefaultNumThreads;
  if (e->manifest.RequiresLora()) {
    backend_cfg.has_lora = true;
    backend_cfg.lora_weight_bytes = static_cast<size_t>(e->manifest.lora.total_bytes);
  }
  const auto backend_status = e->model->InitBackend(backend_cfg);
  if (backend_status == MSLLM_ERROR_OOM) {
    e->model.reset();
    return kMSLLM_ERROR_OOM;
  }
  if (backend_status != MSLLM_SUCCESS) {
    SetError(e, "backend init failed");
    e->model.reset();
    if (backend_status == MSLLM_ERROR_NOT_SUPPORTED) {
      return kMSLLM_ERROR_NOT_SUPPORTED;
    }
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  if (e->manifest.RequiresLora()) {
    e->lora_zero_weights.assign(static_cast<size_t>(e->manifest.lora.total_bytes), 0);
  }
  return kMSLLM_SUCCESS;
}

// Starts the background tokenizer parse; the pending future is owned by this Build call.
MSLLMStatus LoadEngineTokenizer(InternalEngine *e, const std::string &path,
                                std::future<std::unique_ptr<mslite_llm::TokenizerBase>> *out_future) {
  if (e->resources.single_file) {
    std::vector<uint8_t> vocab;
    if (!e->resources.package_reader || !e->resources.package_reader->Read(e->resources.tokenizer_path, &vocab)) {
      SetError(e, "tokenizer entry not found in .msl");
      return kMSLLM_ERROR_MODEL_LOAD;
    }
    *out_future = mslite_llm::CreateTokenizerFromBufferAsync(std::move(vocab));
  } else {
    std::string vocab_path = e->resources.tokenizer_path;
    if (vocab_path.empty()) {
      vocab_path = path + "/vocab.bin";
    }
    // Fallback: look for tokenizer.model (SentencePiece).
    {
      std::ifstream test(vocab_path, std::ios::binary);
      if (!test.good()) {
        vocab_path = path + "/tokenizer.model";
      }
    }
    *out_future = mslite_llm::CreateTokenizerAsync(vocab_path);
  }
  return kMSLLM_SUCCESS;
}

static MSLLMStatus ValidateEngineTask(InternalEngine *e, EngineTask task, const int32_t *truncate_dim) {
  const bool embedding = task == EngineTask::kEmbedding;
  if (e->manifest.IsEmbeddingTask() != embedding) {
    return embedding ? kMSLLM_ERROR_MODEL_LOAD : kMSLLM_ERROR_NOT_SUPPORTED;
  }
  if (embedding && (e->manifest.architecture.hidden_size <= 0 ||
                    (truncate_dim != nullptr && *truncate_dim > e->manifest.architecture.hidden_size))) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  return kMSLLM_SUCCESS;
}

MSLLMStatus BindCurrentLoraWeights(InternalEngine *e, const uint8_t *data, size_t size) try {
  if (e->model == nullptr) {
    return kMSLLM_ERROR_INTERNAL;
  }
  return ToPublicStatus(e->model->BindLoraWeights(data, size));
} catch (const std::bad_alloc &) {
  return kMSLLM_ERROR_OOM;
} catch (const std::length_error &) {
  return kMSLLM_ERROR_OOM;
}

MSLLMStatus ReplaceLoraBinding(InternalEngine *e, const uint8_t *data, size_t size) {
  auto status = BindCurrentLoraWeights(e, data, size);
  if (status == kMSLLM_SUCCESS) {
    try {
      status = ToPublicStatus(e->model->ResetGenerationState());
    } catch (const std::bad_alloc &) {
      status = kMSLLM_ERROR_OOM;
    } catch (const std::length_error &) {
      status = kMSLLM_ERROR_OOM;
    }
  }
  if (status == kMSLLM_SUCCESS) {
    return status;
  }
  e->state.store(EngineState::Value::kFailed);
  return status == kMSLLM_ERROR_OOM ? status : kMSLLM_ERROR_INTERNAL;
}

MSLLMStatus ValidateLoraBaseFields(InternalEngine *e) {
  if (e->resources.single_file &&
      (e->resources.package_reader->container_version() != mslite_llm::msl_format::kLoraContainerVersion ||
       e->manifest.format_version != mslite_llm::msl_format::kFormatVersionV11 ||
       e->manifest.package_kind != mslite_llm::kPackageKindBase)) {
    SetError(e, "LoRA-graph base requires container version 2, format version 1.1 and package.kind=base_model");
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  if (!e->resources.single_file && !e->manifest.package_kind.empty() &&
      e->manifest.package_kind != mslite_llm::kPackageKindBase) {
    SetError(e, "LoRA-graph base package.kind must be base_model");
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  if (!e->manifest.lora.input_name.empty() && e->manifest.lora.input_name != mslite_llm::kLoraWeightsInputName) {
    SetError(e, "LoRA graph input name must be lora_weights");
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  if (e->manifest.lora.total_bytes == 0) {
    SetError(e, "LoRA-graph base is missing lora.total_bytes");
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  if (e->manifest.lora.total_bytes > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    SetError(e, "lora.total_bytes exceeds the NNRT tensor dimension limit");
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  const auto &id = e->manifest.lora_id;
  if (id.size() != 64 ||
      !std::all_of(id.begin(), id.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); })) {
    SetError(e, "base package lora_id must be 64 lowercase hexadecimal characters");
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  return kMSLLM_SUCCESS;
}

MSLLMStatus PrepareZeroLoraAtBuild(InternalEngine *e, const std::string &path) {
  e->lora_package.reset();
  e->lora_zero_weights.clear();
  e->lora_base_meta.clear();
  if (e->manifest.package_kind == mslite_llm::kPackageKindLora) {
    SetError(e, "Build does not accept package.kind=lora");
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  if (!e->manifest.RequiresLora()) {
    return kMSLLM_SUCCESS;
  }
  auto status = ValidateLoraBaseFields(e);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  if (e->resources.package_reader) {
    if (!e->resources.package_reader->Read(mslite_llm::kLoraMetaResourceName, &e->lora_base_meta) ||
        e->lora_base_meta.empty()) {
      SetError(e, "base package is missing lora_meta.json");
      return kMSLLM_ERROR_MODEL_LOAD;
    }
  } else {
    const std::string meta_path = path + "/" + mslite_llm::kLoraMetaResourceName;
    int fd = ::open(meta_path.c_str(), O_RDONLY | O_NONBLOCK);
    if (fd < 0) {
      SetError(e, "base package is missing lora_meta.json");
      return kMSLLM_ERROR_MODEL_LOAD;
    }
    const auto close_fd = [](int *value) { ::close(*value); };
    std::unique_ptr<int, decltype(close_fd)> fd_guard(&fd, close_fd);
    struct stat meta_stat {};
    if (::fstat(fd, &meta_stat) != 0 || !S_ISREG(meta_stat.st_mode)) {
      SetError(e, "failed to read base lora_meta.json");
      return kMSLLM_ERROR_MODEL_LOAD;
    }
    uint8_t buffer[4096];
    ssize_t bytes_read;
    while ((bytes_read = ::read(fd, buffer, sizeof(buffer))) != 0) {
      if (bytes_read < 0) {
        if (errno == EINTR) {
          continue;
        }
        SetError(e, "failed to read base lora_meta.json");
        return kMSLLM_ERROR_MODEL_LOAD;
      }
      e->lora_base_meta.insert(e->lora_base_meta.end(), buffer, buffer + bytes_read);
    }
    if (e->lora_base_meta.empty()) {
      SetError(e, "failed to read base lora_meta.json");
      return kMSLLM_ERROR_MODEL_LOAD;
    }
  }
  if (!e->lora_base_meta.empty()) {
    std::string error;
    if (!mslite_llm::ValidateLoraBaseMetadata(e->lora_base_meta, e->manifest.lora.total_bytes, &error)) {
      SetError(e, "base LoRA meta: " + error);
      return kMSLLM_ERROR_MODEL_LOAD;
    }
  }
  return kMSLLM_SUCCESS;
}

MSLLMStatus AcquireLoraLock(InternalEngine *e, std::unique_lock<std::mutex> *lock) {
  *lock = std::unique_lock<std::mutex>(e->engine_mutex, std::try_to_lock);
  if (!lock->owns_lock()) {
    return kMSLLM_ERROR_BUSY;
  }
  if (e->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }
  return kMSLLM_SUCCESS;
}

MSLLMStatus CheckLoraHandleReady(InternalEngine *e, bool allow_failed = false) {
  const auto state = e->state.load();
  if ((state != EngineState::Value::kReady && !(allow_failed && state == EngineState::Value::kFailed)) ||
      e->model == nullptr || !e->model->IsLoaded()) {
    SetError(
      e, state == EngineState::Value::kFailed ? "LoRA cleanup required; call MSLLMResetLora" : "model is not built");
    return kMSLLM_ERROR_NOT_SUPPORTED;
  }
  if (!e->manifest.RequiresLora()) {
    SetError(e, "model has no LoRA branch");
    return kMSLLM_ERROR_NOT_SUPPORTED;
  }
  return kMSLLM_SUCCESS;
}

MSLLMStatus SetLoraEngine(InternalEngine *e, const char *lora_msl_path) try {
  if (e == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (lora_msl_path == nullptr || lora_msl_path[0] == '\0') {
    SetError(e, "LoRA package path is empty");
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  std::unique_lock<std::mutex> lock;
  const auto lock_status = AcquireLoraLock(e, &lock);
  if (lock_status != kMSLLM_SUCCESS) {
    return lock_status;
  }
  const auto ready = CheckLoraHandleReady(e);
  if (ready != kMSLLM_SUCCESS) {
    return ready;
  }

  auto loaded = std::make_unique<mslite_llm::LoraPackage>();
  std::string error;
  auto status = mslite_llm::LoadLoraPackage(lora_msl_path, e->manifest.lora_id, e->lora_base_meta,
                                            e->manifest.lora.total_bytes, loaded.get(), &error);
  if (status == MSLLM_ERROR_OOM) {
    return kMSLLM_ERROR_OOM;
  }
  if (status != MSLLM_SUCCESS) {
    SetError(e, "LoRA package load: " + error);
    return ToPublicStatus(status);
  }

  const auto bind_status = ReplaceLoraBinding(e, loaded->weights.data(), loaded->weights.size());
  if (bind_status != kMSLLM_SUCCESS) {
    return bind_status;
  }
  e->lora_package = std::move(loaded);
  return kMSLLM_SUCCESS;
} catch (const std::bad_alloc &) {
  return kMSLLM_ERROR_OOM;
} catch (const std::length_error &) {
  return kMSLLM_ERROR_OOM;
}

MSLLMStatus ResetLoraEngine(InternalEngine *e) try {
  if (e == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  std::unique_lock<std::mutex> lock;
  const auto lock_status = AcquireLoraLock(e, &lock);
  if (lock_status != kMSLLM_SUCCESS) {
    return lock_status;
  }
  const auto ready = CheckLoraHandleReady(e, true);
  if (ready != kMSLLM_SUCCESS) {
    return ready;
  }
  if (e->lora_package == nullptr && e->state.load() == EngineState::Value::kReady) {
    return kMSLLM_SUCCESS;
  }
  const auto bind_status = ReplaceLoraBinding(e, e->lora_zero_weights.data(), e->lora_zero_weights.size());
  if (bind_status != kMSLLM_SUCCESS) {
    return bind_status;
  }
  e->lora_package.reset();
  e->state.store(EngineState::Value::kReady);
  return kMSLLM_SUCCESS;
} catch (const std::bad_alloc &) {
  return kMSLLM_ERROR_OOM;
} catch (const std::length_error &) {
  return kMSLLM_ERROR_OOM;
}

static MSLLMStatus BuildEngineLocked(InternalEngine *e, const char *model_path, EngineTask task,
                                     const int32_t *truncate_dim) {
  const std::string path(model_path);
  if (path.empty()) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (PathDoesNotExist(path)) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  auto status = LoadEngineResources(e, path);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  status = PrepareZeroLoraAtBuild(e, path);
  if (status != kMSLLM_SUCCESS) {
    e->lora_package.reset();
    e->lora_zero_weights.clear();
    return status;
  }
  e->backend_sampling = e->manifest.npu.present && e->manifest.npu.backend_sampling;
  status = ValidateEngineTask(e, task, truncate_dim);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  // The tokenizer parse overlaps the model load; consumed below.
  std::future<std::unique_ptr<mslite_llm::TokenizerBase>> tokenizer_future;
  status = LoadEngineTokenizer(e, path, &tokenizer_future);
  if (status != kMSLLM_SUCCESS) {
    e->lora_package.reset();
    return status;
  }
  status = LoadEngineModel(e, path);
  if (status != kMSLLM_SUCCESS) {
    e->lora_package.reset();
    return status;
  }
  // Join the background tokenizer parse and move the result into e->tokenizer.
  auto async_tokenizer = tokenizer_future.get();
  if (async_tokenizer != nullptr) {
    e->tokenizer = std::move(async_tokenizer);
  } else {
    SetError(e, "tokenizer creation failed");
    e->model.reset();
    e->lora_package.reset();
    return kMSLLM_ERROR_MODEL_LOAD;
  }

  if (task == EngineTask::kGeneration) {
    e->sampler = std::make_unique<mslite_llm::Sampler>(DefaultGenConfig());
  }
  e->state.store(EngineState::Value::kReady);
  return kMSLLM_SUCCESS;
}

MSLLMStatus BuildEngine(InternalEngine *e, const char *model_path, EngineTask task, const int32_t *truncate_dim) {
  if (e == nullptr || model_path == nullptr || e->task != task) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  std::lock_guard<std::mutex> lock(e->engine_mutex);
  const auto state = e->state.load();
  if (state == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }
  if (state == EngineState::Value::kReady) {
    return kMSLLM_ERROR_NOT_SUPPORTED;
  }
  if (state != EngineState::Value::kCreated) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  MSLLMStatus status = kMSLLM_ERROR_OOM;
  try {
    status = BuildEngineLocked(e, model_path, task, truncate_dim);
  } catch (const std::bad_alloc &) {
    // No error formatting here: reporting OOM must not allocate.
  } catch (const std::length_error &) {
    // Keep the allocation failure status without allocating an error message.
  }
  if (status != kMSLLM_SUCCESS) {
    e->model.reset();
    e->tokenizer.reset();
    e->sampler.reset();
    e->lora_package.reset();
    std::vector<uint8_t>().swap(e->lora_zero_weights);
    e->resources = ModelResources{};
    e->manifest = ModelManifest{};
  }
  return status;
}

}  // namespace pipeline
}  // namespace mslite_llm
