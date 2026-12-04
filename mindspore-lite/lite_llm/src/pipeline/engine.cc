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

#include <sys/stat.h>
#include <cerrno>
#include <fstream>
#include <future>
#include <vector>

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
  }
  return kMSLLM_ERROR_INTERNAL;
}

MSLLMStatus LoadEngineResources(InternalEngine *e, const std::string &path) {
  std::string error;
  // A failed Build may be retried with a different package on the same handle.
  ModelResources resources;
  ModelManifest manifest;
  auto status = mslite_llm::LoadModelResources(path, &resources, MSLLM_BACKEND_NNRT, &error);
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
  const auto backend_status = e->model->InitBackend(backend_cfg);
  if (backend_status != MSLLM_SUCCESS) {
    SetError(e, "backend init failed");
    e->model.reset();
    if (backend_status == MSLLM_ERROR_NOT_SUPPORTED) {
      return kMSLLM_ERROR_NOT_SUPPORTED;
    }
    return kMSLLM_ERROR_MODEL_LOAD;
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

MSLLMStatus BuildEngine(InternalEngine *e, const char *model_path, EngineTask task, const int32_t *truncate_dim) {
  if (e == nullptr || model_path == nullptr || e->task != task) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  std::lock_guard<std::mutex> lock(e->engine_mutex);
  if (e->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }
  if (e->state.load() == EngineState::Value::kReady) {
    return kMSLLM_ERROR_NOT_SUPPORTED;
  }
  if (e->state.load() != EngineState::Value::kCreated) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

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
  e->backend_sampling = e->manifest.npu.present && e->manifest.npu.backend_sampling;
  status = ValidateEngineTask(e, task, truncate_dim);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  // The tokenizer parse overlaps the model load; consumed below.
  std::future<std::unique_ptr<mslite_llm::TokenizerBase>> tokenizer_future;
  status = LoadEngineTokenizer(e, path, &tokenizer_future);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  status = LoadEngineModel(e, path);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  // Join the background tokenizer parse and move the result into e->tokenizer.
  auto async_tokenizer = tokenizer_future.get();
  if (async_tokenizer != nullptr) {
    e->tokenizer = std::move(async_tokenizer);
  } else {
    SetError(e, "tokenizer creation failed");
    e->model.reset();
    return kMSLLM_ERROR_MODEL_LOAD;
  }

  if (task == EngineTask::kGeneration) {
    e->sampler = std::make_unique<mslite_llm::Sampler>(DefaultGenConfig());
  }
  e->state.store(EngineState::Value::kReady);
  return kMSLLM_SUCCESS;
}

}  // namespace pipeline
}  // namespace mslite_llm
