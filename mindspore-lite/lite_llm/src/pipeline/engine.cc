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
#include <algorithm>
#include <cerrno>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <vector>

#include "graph/graph_node_log.h"
#include "pipeline/lora_package.h"

namespace mslite_llm {
namespace pipeline {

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

MSLLMStatus LoadEngineResources(const std::string &path, mslite_llm::ModelResources *resources,
                                mslite_llm::GraphManifest *manifest) {
  std::string error;
  // A failed Build may be retried with a different package on the same handle.
  auto status = mslite_llm::LoadModelResources(path, resources, manifest, &error);
  if (status != MSLLM_SUCCESS) {
    GraphLogError() << "resource load: " << error;
    return status == MSLLM_ERROR_NOT_SUPPORTED ? kMSLLM_ERROR_NOT_SUPPORTED : kMSLLM_ERROR_MODEL_LOAD;
  }
  return kMSLLM_SUCCESS;
}

MSLLMStatus LoadEnginePipeline(InternalEngine *e, const mslite_llm::GraphManifest &manifest,
                               const mslite_llm::ModelResources &resources) {
  e->pipeline = std::make_unique<mslite_llm::pipeline::Pipeline>();
  mslite_llm::pipeline::PipelineConfig config;
  config.manifest = &manifest;
  config.resources = &resources;
  const MSLlmStatus status = e->pipeline->Compile(config);
  if (status != MSLLM_SUCCESS) {
    GraphLogError() << "pipeline compile failed";
    e->pipeline.reset();
    if (status == MSLLM_ERROR_NOT_SUPPORTED) {
      return kMSLLM_ERROR_NOT_SUPPORTED;
    }
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  return kMSLLM_SUCCESS;
}

// The adapter contract of a base package. Container / manifest versions and
// package.kind are already enforced by LoadModelResources; this adds the
// fields every adapter package is matched against.
static MSLLMStatus ValidateLoraBaseFields(const mslite_llm::GraphManifest &manifest) {
  if (manifest.lora.input_name != mslite_llm::kLoraWeightsInputName) {
    GraphLogError() << "lora.input_name must be '" << mslite_llm::kLoraWeightsInputName << "'";
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  if (manifest.lora.total_bytes > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
    GraphLogError() << "lora.total_bytes exceeds the int32 tensor size limit";
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  if (!mslite_llm::IsLoraId(manifest.lora_id)) {
    GraphLogError() << "lora_id of the base package must be 64 lowercase hex characters";
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  return kMSLLM_SUCCESS;
}

// Fixes the LoRA identity of the built package on the engine: the fields
// every adapter is validated against, plus the base lora_meta.json read from
// the package. Called after Compile, so the engine is only committed to the
// contract when the pipeline was accepted.
static MSLLMStatus ReadBaseLoraMetaFromReader(InternalEngine *e, const mslite_llm::ModelResources &resources) {
  if (!resources.package_reader->Read(mslite_llm::kLoraMetaResourceName, &e->lora_base_meta) ||
      e->lora_base_meta.empty()) {
    GraphLogError() << "base package is missing " << mslite_llm::kLoraMetaResourceName;
    e->lora_base_meta.clear();
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  return kMSLLM_SUCCESS;
}

static MSLLMStatus ReadBaseLoraMetaFromFile(InternalEngine *e, const std::string &path) {
  const std::string meta_path = path + "/" + mslite_llm::kLoraMetaResourceName;
  struct stat meta_stat {};
  if (::stat(meta_path.c_str(), &meta_stat) != 0 || !S_ISREG(meta_stat.st_mode)) {
    GraphLogError() << "base package is missing " << meta_path;
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  std::ifstream input(meta_path, std::ios::binary);
  const std::string content((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (content.empty()) {
    GraphLogError() << "base package has an empty " << meta_path;
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  e->lora_base_meta.assign(content.begin(), content.end());
  return kMSLLM_SUCCESS;
}

static MSLLMStatus LoadEngineLora(InternalEngine *e, const mslite_llm::GraphManifest &manifest,
                                  const mslite_llm::ModelResources &resources, const std::string &path) {
  // A failed Build may be retried on the same handle: start from no contract.
  e->lora_id.clear();
  e->lora_total_bytes = 0;
  e->lora_base_meta.clear();
  e->lora_bound = false;
  if (!manifest.RequiresLora()) {
    return kMSLLM_SUCCESS;
  }
  const MSLLMStatus base_fields = ValidateLoraBaseFields(manifest);
  if (base_fields != kMSLLM_SUCCESS) {
    return base_fields;
  }
  const MSLLMStatus meta_status =
    resources.single_file ? ReadBaseLoraMetaFromReader(e, resources) : ReadBaseLoraMetaFromFile(e, path);
  if (meta_status != kMSLLM_SUCCESS) {
    return meta_status;
  }
  std::string error;
  if (!mslite_llm::ValidateLoraBaseMetadata(e->lora_base_meta, manifest.lora.total_bytes, &error)) {
    GraphLogError() << "base package lora_meta.json is invalid: " << error;
    e->lora_base_meta.clear();
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  e->lora_id = manifest.lora_id;
  e->lora_total_bytes = manifest.lora.total_bytes;
  return kMSLLM_SUCCESS;
}

// Starts the background tokenizer parse; the pending future is owned by this Build call.
MSLLMStatus LoadEngineTokenizer(const mslite_llm::ModelResources &resources, const std::string &path,
                                std::future<std::unique_ptr<mslite_llm::TokenizerBase>> *out_future) {
  if (resources.single_file) {
    std::vector<uint8_t> vocab;
    if (!resources.package_reader || !resources.package_reader->Read(resources.tokenizer_path, &vocab)) {
      GraphLogError() << "tokenizer entry not found in .msl";
      return kMSLLM_ERROR_MODEL_LOAD;
    }
    *out_future = mslite_llm::CreateTokenizerFromBufferAsync(std::move(vocab));
  } else {
    std::string vocab_path = resources.tokenizer_path;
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

static MSLLMStatus ValidateEngineTask(const mslite_llm::GraphManifest &manifest, EngineTask task,
                                      const int32_t *truncate_dim) {
  const bool embedding = task == EngineTask::kEmbedding;
  if ((manifest.task == "embedding") != embedding) {
    return embedding ? kMSLLM_ERROR_MODEL_LOAD : kMSLLM_ERROR_NOT_SUPPORTED;
  }
  if (embedding && truncate_dim != nullptr && *truncate_dim < 0) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  return kMSLLM_SUCCESS;
}

// State and path preconditions for a build; the caller holds engine_mutex.
static MSLLMStatus CheckBuildState(InternalEngine *e, const std::string &path) {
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
  if (path.empty() || PathDoesNotExist(path)) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  return kMSLLM_SUCCESS;
}

MSLLMStatus BuildEngine(InternalEngine *e, const char *model_path, EngineTask task, const int32_t *truncate_dim) {
  if (e == nullptr || model_path == nullptr || e->task != task) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  std::lock_guard<std::mutex> lock(e->engine_mutex);
  const std::string path(model_path);
  auto status = CheckBuildState(e, path);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }

  // The package only feeds the compile: the pipeline keeps its own copies.
  mslite_llm::ModelResources resources;
  mslite_llm::GraphManifest manifest;
  status = LoadEngineResources(path, &resources, &manifest);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  status = ValidateEngineTask(manifest, task, truncate_dim);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  // The tokenizer parse overlaps the pipeline compile; consumed below.
  std::future<std::unique_ptr<mslite_llm::TokenizerBase>> tokenizer_future;
  status = LoadEngineTokenizer(resources, path, &tokenizer_future);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  status = LoadEnginePipeline(e, manifest, resources);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  status = LoadEngineLora(e, manifest, resources, path);
  if (status != kMSLLM_SUCCESS) {
    e->pipeline.reset();
    return status;
  }
  if (task == EngineTask::kEmbedding && truncate_dim != nullptr &&
      *truncate_dim > static_cast<int32_t>(e->pipeline->hidden_size())) {
    e->pipeline.reset();
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  // Join the background tokenizer parse and move the result into e->tokenizer.
  auto async_tokenizer = tokenizer_future.get();
  if (async_tokenizer != nullptr) {
    e->tokenizer = std::move(async_tokenizer);
  } else {
    GraphLogError() << "tokenizer creation failed";
    e->pipeline.reset();
    return kMSLLM_ERROR_MODEL_LOAD;
  }

  if (task == EngineTask::kGeneration) {
    e->sampler = std::make_unique<mslite_llm::Sampler>(DefaultGenConfig());
    if (e->pipeline->on_device_sampling()) {
      e->in_graph_sampler = std::make_unique<mslite_llm::InGraphSampler>(true);
    }
  }
  e->state.store(EngineState::Value::kReady);
  return kMSLLM_SUCCESS;
}

}  // namespace pipeline
}  // namespace mslite_llm
