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
#ifndef LITE_LLM_SRC_PIPELINE_ENGINE_INTERNAL_H
#define LITE_LLM_SRC_PIPELINE_ENGINE_INTERNAL_H

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>
#include "llm/llm_types.h"
#include "pipeline/pipeline.h"
#include "sampler/sampler.h"
#include "sampler/sampler_ingraph.h"
#include "tokenizer/tokenizer.h"

namespace mslite_llm {
namespace pipeline {

// kFailed: a LoRA write did not reach every graph input. The model refuses
// to generate until MSLLMResetLora has restored the all-zero LoRA state.
struct EngineState {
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
  // The pipeline keeps its own copies of the manifest and resources, so the
  // engine only holds the compiled pipeline; embedding metadata is read
  // from it live.
  std::unique_ptr<mslite_llm::pipeline::Pipeline> pipeline;

  // ── LoRA ────────────────────────────────────────────────────────────
  // Identity of the built base package, fixed by Build when the package
  // declares a LoRA graph; every adapter package is validated against it.
  // The engine keeps no adapter weights: MSLLMSetLora writes them into the
  // graph inputs and drops the package.
  std::string lora_id;
  uint64_t lora_total_bytes = 0;
  // Bytes of the base package lora_meta.json (single-file and directory
  // packages alike).
  std::vector<uint8_t> lora_base_meta;
  // Whether an adapter is bound; false means every LoRA input is all-zero.
  bool lora_bound = false;

  // ── Tokenizer / Sampler ─────────────────────────────────────────────
  std::unique_ptr<mslite_llm::TokenizerBase> tokenizer;
  std::unique_ptr<mslite_llm::Sampler> sampler;
  // The host side of the in-graph sampler; only built when the pipeline
  // exports a token output (backend_sampling exports).
  std::unique_ptr<mslite_llm::InGraphSampler> in_graph_sampler;

  // ── Generation config ───────────────────────────────────────────────
  static_assert(sizeof(MSLLMGenerationConfig) == 64,
                "MSLLMGenerationConfig size must remain 64 bytes for ABI stability");
  MSLLMGenerationConfig gen_config = {};
  std::mutex config_mutex;

  // Only the generation thread writes while generating. Readers hold
  // engine_mutex and require kReady. A zero struct_size means no result.
  MSLLMGenerationStats generation_stats = {};

  // ── Concurrency ─────────────────────────────────────────────────────
  std::mutex engine_mutex;
  // The counter is guarded by engine_mutex. Zero denotes an idle engine.
  uint64_t last_generation_id{0};
  std::atomic<uint64_t> active_generation_id{0};
  std::atomic<bool> abort_flag{false};
};

MSLLMStatus ToPublicStatus(MSLlmStatus status);

MSLLMStatus BuildEngine(InternalEngine *engine, const char *path, EngineTask task,
                        const int32_t *truncate_dim = nullptr);

}  // namespace pipeline
}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_PIPELINE_ENGINE_INTERNAL_H
