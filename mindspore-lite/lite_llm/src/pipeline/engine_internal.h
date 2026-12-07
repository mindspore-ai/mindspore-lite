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
#ifndef MSLLM_PIPELINE_ENGINE_INTERNAL_H
#define MSLLM_PIPELINE_ENGINE_INTERNAL_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "llm/llm_types.h"
#include "pipeline/lora_package.h"
#include "pipeline/model_instance.h"
#include "tokenizer/tokenizer.h"
#include "sampler/sampler.h"

namespace mslite_llm {
namespace pipeline {

struct EngineState {
  // kFailed means backend LoRA state may be partial; Reset or Destroy is required.
  enum class Value { kCreated = 0, kReady, kGenerating, kFailed };
};

enum class EngineTask { kGeneration, kEmbedding };

struct InternalEngine {
  explicit InternalEngine(EngineTask task = EngineTask::kGeneration) : task(task) {}

  void RequestGenerationAbort(uint64_t generation_id) {
    std::lock_guard<std::mutex> lock(engine_mutex);
    if (active_generation_id.load() == generation_id) {
      abort_flag.store(true);
    }
  }

  const EngineTask task;
  // ── Lifecycle ───────────────────────────────────────────────────────
  std::atomic<EngineState::Value> state{EngineState::Value::kCreated};

  // ── Model ───────────────────────────────────────────────────────────
  std::unique_ptr<mslite_llm::ModelInstance> model;
  mslite_llm::ModelResources resources;
  mslite_llm::ModelManifest manifest;

  // ── Tokenizer / Sampler ─────────────────────────────────────────────
  std::unique_ptr<mslite_llm::TokenizerBase> tokenizer;
  std::unique_ptr<mslite_llm::Sampler> sampler;

  // ── Generation config ───────────────────────────────────────────────
  static_assert(sizeof(MSLLMGenerationConfig) == 64,
                "MSLLMGenerationConfig size must remain 64 bytes for ABI stability");
  MSLLMGenerationConfig gen_config = {};
  std::mutex config_mutex;

  // ── Concurrency ─────────────────────────────────────────────────────
  std::mutex engine_mutex;
  // The counter is guarded by engine_mutex. Zero denotes an idle engine.
  uint64_t last_generation_id{0};
  std::atomic<uint64_t> active_generation_id{0};
  std::atomic<bool> abort_flag{false};

  // ── Error ───────────────────────────────────────────────────────────
  std::string last_error;
  std::mutex error_mutex;

  // ── LoRA (zero fill at Build; optional bound adapter until Reset) ──
  std::vector<uint8_t> lora_base_meta;
  std::vector<uint8_t> lora_zero_weights;
  std::unique_ptr<mslite_llm::LoraPackage> lora_package;

  // ── Backend sampling ────────────────────────────────────────────────
  bool backend_sampling = false;  // fused in-graph MsSample emits token_id
};

void SetError(InternalEngine *engine, const std::string &message);
MSLLMStatus ToPublicStatus(MSLlmStatus status);

MSLLMStatus BuildEngine(InternalEngine *engine, const char *path, EngineTask task,
                        const int32_t *truncate_dim = nullptr);

MSLLMStatus SetLoraEngine(InternalEngine *engine, const char *lora_msl_path);
MSLLMStatus ResetLoraEngine(InternalEngine *engine);

}  // namespace pipeline
}  // namespace mslite_llm

#endif  // MSLLM_PIPELINE_ENGINE_INTERNAL_H
