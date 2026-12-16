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
/**
 * @file inference_engine.cpp
 * @brief Internal engine implementing the LLM-API.md public C API.
 *
 * State machine: CREATED → READY ⇄ GENERATING; a failed LoRA binding moves
 * READY to FAILED, which only MSLLMResetLora leaves back to READY.
 * Streaming (MSLLMStreamGenerate) blocks on the caller's thread and invokes
 * a callback per confirmed token batch.
 *
 * Buffer contract: caller pre-allocates; BUFFER_TOO_SMALL on overflow.
 */

#include "llm/llm.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstddef>
#include <cstring>
#include <functional>
#include <mutex>
#include <memory>
#include <string>
#include <vector>

#include "../llm_types_internal.h"
#include "graph/graph_node_log.h"
#include "pipeline/lora_package.h"
#include "tokenizer/tokenizer.h"
#include "sampler/sampler.h"
#include "include/securec.h"
#include "pipeline/engine_internal.h"
// Internal Engine

namespace {

using mslite_llm::pipeline::BuildEngine;
using mslite_llm::pipeline::EngineState;
using mslite_llm::pipeline::InternalEngine;
using mslite_llm::pipeline::ToPublicStatus;

// Defaults applied when the caller leaves generation knobs at their zero
// value (see ToInternalGenConfig).
constexpr int kDefaultMaxNewTokens = 256;

// ─── Config conversion ──────────────────────────────────────────────────────

MSLlmGenerateConfig ToInternalGenConfig(const MSLLMGenerationConfig &c) {
  MSLlmGenerateConfig gc = {};
  gc.max_new_tokens = c.max_new_tokens > 0 ? c.max_new_tokens : kDefaultMaxNewTokens;
  gc.temperature = c.do_sample ? c.temperature : 0.0f;
  gc.top_k = c.top_k;
  gc.top_p = c.top_p;
  gc.repetition_penalty = c.repetition_penalty;
  gc.seed = c.seed;
  gc.override_sampler = 1;
  return gc;
}

// ─── Helpers ────────────────────────────────────────────────────────────────

int32_t GetMaxSeqLen(const InternalEngine *e) {
  if (e->pipeline && e->pipeline->compiled()) {
    return static_cast<int32_t>(e->pipeline->context_limit());
  }
  return 0;
}

// ─── Generation loop helper ─────────────────────────────────────────────────

mslite_llm::PipelineRequest MakeStepRequest(const std::vector<int32_t> &token_ids, int32_t position,
                                            const mslite_llm::SamplingParams *sampling) {
  mslite_llm::PipelineRequest request;
  request.input_ids = token_ids.data();
  request.input_len = token_ids.size();
  request.position = position;
  request.sampling = sampling;
  return request;
}

// Normalize the ordinary scalar result to the same borrowed batch view as
// node postprocessing. The in-graph sampler keeps its own token history.
bool SampleStepOutput(InternalEngine *e, int32_t *token, mslite_llm::PipelineOutput *output) {
  if (e->in_graph_sampler != nullptr) {
    if (!e->in_graph_sampler->PickToken(*e->sampler, *output, static_cast<int32_t>(e->pipeline->sample_vocab()),
                                        token)) {
      return false;
    }
    e->in_graph_sampler->RecordToken(*token);
  } else {
    if (!output->logits || output->logits_rows != 1 || output->logits_size == 0 || output->logits_size > INT32_MAX) {
      return false;
    }
    *token = e->sampler->Sample(output->logits, output->logits_size);
    if (*token < 0 || static_cast<size_t>(*token) >= output->logits_size) {
      return false;
    }
  }
  output->generated_token_ids = token;
  output->generated_token_count = 1;
  return true;
}

/// Run the pipeline for one token batch: prefill on the first call of a
/// sequence, decode afterwards. Returns false on error.
bool StepForward(InternalEngine *e, mslite_llm::PipelineRequest request, bool prompt, int32_t *sampled_token,
                 mslite_llm::PipelineOutput *output) {
  if (e->in_graph_sampler != nullptr) {
    request.sampling = e->in_graph_sampler->PrepareStep(*e->sampler);
  }
  const MSLlmStatus status = prompt ? e->pipeline->RunPrompt(request, output) : e->pipeline->RunStep(request, output);
  if (status != MSLLM_SUCCESS) {
    return false;
  }
  if (output->generated_token_count == 0) {
    if (!SampleStepOutput(e, sampled_token, output)) {
      return false;
    }
  }
  return output->generated_token_ids != nullptr;
}

void FinishGeneration(InternalEngine *e) {
  std::lock_guard<std::mutex> lock(e->engine_mutex);
  e->state.store(EngineState::Value::kReady);
}

MSLLMStatus PrepareGeneration(InternalEngine *e, const char *prompt, std::vector<int32_t> *input_ids,
                              MSLLMGenerationConfig *cfg) {
  {
    std::lock_guard<std::mutex> lock(e->engine_mutex);
    if (e->state.load() != EngineState::Value::kReady) {
      if (e->state.load() == EngineState::Value::kGenerating) {
        return kMSLLM_ERROR_BUSY;
      }
      return kMSLLM_ERROR_INVALID_ARGS;
    }
    if (!e->pipeline || !e->pipeline->compiled() || !e->tokenizer || !e->sampler) {
      return kMSLLM_ERROR_INVALID_ARGS;
    }
    e->abort_flag.store(false);
    e->generation_stats = {};
    e->active_generation_id.store(++e->last_generation_id);
    e->state.store(EngineState::Value::kGenerating);
  }
  {
    std::lock_guard<std::mutex> lock(e->config_mutex);
    *cfg = e->gen_config;
  }
  e->sampler->ApplyConfigOverrides(ToInternalGenConfig(*cfg));
  *input_ids = e->tokenizer->Encode(prompt);
  if (input_ids->empty()) {
    FinishGeneration(e);
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  const int32_t max_seq_len = GetMaxSeqLen(e);
  if (max_seq_len > 0 && static_cast<int32_t>(input_ids->size()) >= max_seq_len) {
    FinishGeneration(e);
    return kMSLLM_ERROR_CONTEXT_OVERFLOW;
  }
  if (e->pipeline->Reset() != MSLLM_SUCCESS) {
    FinishGeneration(e);
    return kMSLLM_ERROR_INFERENCE;
  }
  e->sampler->Reset();
  if (e->in_graph_sampler) {
    e->in_graph_sampler->Reset();
  }
  return kMSLLM_SUCCESS;
}

MSLLMFinishReason GenerationLimit(int32_t max_new, int32_t generated_count, int32_t max_seq_len, int32_t position) {
  // Zero means no explicit output cap; an explicit cap wins over context.
  if (max_new > 0 && generated_count >= max_new) {
    return kMSLLM_FINISHED_BY_MAX_OUTPUT_LENGTH;
  }
  if (max_seq_len > 0 && position + 1 >= max_seq_len) {
    return kMSLLM_FINISHED_BY_MAX_CONTEXT_LENGTH;
  }
  return kMSLLM_RUNNING;
}

struct GenerationOutcome {
  MSLLMStatus status = kMSLLM_SUCCESS;
  MSLLMFinishReason reason = kMSLLM_FINISHED_BY_EOS;
  bool emitted_token = false;
};

// The consumer checks stop tokens while collecting ids or decoding text and
// returns the number consumed. A shorter prefix means it reached EOS.
GenerationOutcome RunGeneration(InternalEngine *e, const std::vector<int32_t> &input_ids, int32_t max_new,
                                const std::atomic<bool> *cancel,
                                const std::function<size_t(const int32_t *, size_t)> &consume_batch) {
  auto &stats = e->generation_stats;
  stats.struct_size = sizeof(stats);
  stats.input_tokens = static_cast<int32_t>(input_ids.size());
  if (cancel != nullptr && cancel->load()) {
    return {kMSLLM_SUCCESS, kMSLLM_STOPPED_BY_USER, false};
  }
  const int32_t max_seq_len = GetMaxSeqLen(e);
  const size_t capacity = static_cast<size_t>(max_seq_len > 0 ? max_seq_len : INT32_MAX) - input_ids.size();
  mslite_llm::SamplingParams sampling;
  sampling.sample_logits = [sampler = e->sampler.get()](const float *logits, size_t vocab) {
    return sampler->Sample(logits, vocab);
  };
  mslite_llm::PipelineRequest request = MakeStepRequest(input_ids, 0, &sampling);
  size_t remaining_tokens = max_new > 0 ? std::min(capacity, static_cast<size_t>(max_new)) : capacity;
  int32_t token_id = -1;
  mslite_llm::PipelineOutput backend_output;
  std::chrono::duration<double, std::milli> step_time{};
  double decode_ms = 0;
  auto run_step = [e, &request, &token_id, &backend_output, &step_time](bool prompt) {
    const auto start = std::chrono::steady_clock::now();
    const bool ok = StepForward(e, request, prompt, &token_id, &backend_output);
    step_time = std::chrono::steady_clock::now() - start;
    return ok;
  };
  if (!run_step(true)) {
    stats = {};
    return {kMSLLM_ERROR_INFERENCE, kMSLLM_FINISHED_BY_ERROR};
  }
  int32_t position = static_cast<int32_t>(input_ids.size()) - 1;
  int32_t generated_count = 0;
  bool emitted_token = false;
  for (;;) {
    if (cancel != nullptr && cancel->load()) {
      return {kMSLLM_SUCCESS, kMSLLM_STOPPED_BY_USER, emitted_token};
    }
    const auto *ids = backend_output.generated_token_ids;
    const size_t available = std::min(backend_output.generated_token_count, remaining_tokens);
    const size_t count = consume_batch(ids, available);
    if (count != 0) {
      token_id = backend_output.generated_token_ids[count - 1];
      position += static_cast<int32_t>(count);
      generated_count += static_cast<int32_t>(count);
      remaining_tokens -= count;
      if (!emitted_token) {
        stats.ttft_ms = step_time.count();
      } else {
        decode_ms += step_time.count();
        stats.tpot_ms = decode_ms / (generated_count - 1);
      }
      stats.output_tokens = generated_count;
      emitted_token = true;
    }
    if (cancel != nullptr && cancel->load()) {
      return {kMSLLM_SUCCESS, kMSLLM_STOPPED_BY_USER, emitted_token};
    }
    const auto limit = GenerationLimit(max_new, generated_count, max_seq_len, position);
    if (limit != kMSLLM_RUNNING) {
      return {kMSLLM_SUCCESS, limit, emitted_token};
    }
    if (count < available) {
      break;
    }
    request.input_ids = &token_id;
    request.input_len = 1;
    request.position = position;
    if (!run_step(false)) {
      stats = {};
      return {kMSLLM_ERROR_INFERENCE, kMSLLM_FINISHED_BY_ERROR, emitted_token};
    }
  }
  return {kMSLLM_SUCCESS, kMSLLM_FINISHED_BY_EOS, emitted_token};
}

MSLLMStatus GenerateText(InternalEngine *e, const std::vector<int32_t> &input_ids, int32_t max_new,
                         const std::atomic<bool> *cancel, std::string *output) {
  std::vector<int32_t> generated_ids;
  const auto result =
    RunGeneration(e, input_ids, max_new, cancel, [e, &generated_ids](const int32_t *ids, size_t count) {
      size_t consumed = 0;
      for (; consumed < count; ++consumed) {
        if (e->tokenizer->IsStopTokenId(ids[consumed])) {
          break;
        }
        generated_ids.push_back(ids[consumed]);
      }
      return consumed;
    });
  if (result.status == kMSLLM_SUCCESS && !generated_ids.empty()) {
    *output = e->tokenizer->Decode(generated_ids);
  }
  return result.reason == kMSLLM_STOPPED_BY_USER ? kMSLLM_ERROR_ABORTED : result.status;
}

MSLLMStatus GenerateStream(InternalEngine *e, const std::vector<int32_t> &input_ids, int32_t max_new,
                           MSLLMStreamCallback callback, void *user_data) {
  const auto result =
    RunGeneration(e, input_ids, max_new, &e->abort_flag, [e, callback, user_data](const int32_t *ids, size_t count) {
      std::string delta;
      size_t consumed = 0;
      for (; consumed < count; ++consumed) {
        if (e->tokenizer->IsStopTokenId(ids[consumed])) {
          break;
        }
        delta += e->tokenizer->DecodeIncremental(ids[consumed]);
      }
      if (consumed != 0) {
        callback(delta.c_str(), kMSLLM_RUNNING, user_data);
      }
      return consumed;
    });
  if (result.status != kMSLLM_SUCCESS && !result.emitted_token) {
    callback(nullptr, kMSLLM_FINISHED_BY_ERROR, user_data);
    return result.status;
  }
  // Flush buffered incomplete UTF-8 before the terminal callback (#17).
  std::string tail = e->tokenizer->FlushDecode();
  if (!tail.empty()) {
    callback(tail.c_str(), kMSLLM_RUNNING, user_data);
  }
  callback(nullptr, result.reason, user_data);
  // Once a token was delivered, the legacy streaming API reports a later
  // decode failure through the terminal callback rather than its status.
  return kMSLLM_SUCCESS;
}

}  // namespace

using mslite_llm::pipeline::BuildEngine;
using mslite_llm::pipeline::EngineState;
using mslite_llm::pipeline::InternalEngine;
using mslite_llm::pipeline::ToPublicStatus;

// Public C API Implementation

extern "C" {
MSLLMModelHandle MSLLMCreateModel(void) {
  auto *e = new InternalEngine();
  // Set sensible defaults
  e->gen_config.max_new_tokens = kDefaultMaxNewTokens;
  e->gen_config.do_sample = false;
  e->gen_config.temperature = 1.0f;
  e->gen_config.top_k = 1;
  e->gen_config.top_p = 1.0f;
  e->gen_config.repetition_penalty = 1.0f;
  e->gen_config.add_generation_prompt = false;
  return reinterpret_cast<MSLLMModelHandle>(e);
}

MSLLMStatus MSLLMDestroyModel(MSLLMModelHandle *llm_model) {
  if (llm_model == nullptr || *llm_model == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *e = reinterpret_cast<InternalEngine *>(*llm_model);
  if (e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  // Refuse to destroy while a generation is in-flight. Caller sequence:
  // Abort -> wait for StreamGenerate to return -> Destroy.
  if (e->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }

  delete e;
  *llm_model = nullptr;
  return kMSLLM_SUCCESS;
}

MSLLMStatus MSLLMBuildModel(MSLLMModelHandle model, const char *path) {
  return BuildEngine(reinterpret_cast<InternalEngine *>(model), path, mslite_llm::pipeline::EngineTask::kGeneration);
}

MSLLMStatus MSLLMSetGenerationConfig(MSLLMModelHandle llm_model, const MSLLMGenerationConfig config) {
  if (llm_model == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *e = reinterpret_cast<InternalEngine *>(llm_model);
  if (e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  // Boundary validation (#3/#4/#5/#6): only the parameters actually used by
  // the sampling strategy are validated (whitelist); out-of-range values are
  // rejected and the caller's previous config is preserved on rejection.
  // max_new_tokens: -1 and 0 both mean "no explicit output cap" (#3).
  if (config.max_new_tokens < -1) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (config.do_sample) {
    // do_sample=true consumes temperature/top_k/top_p; do_sample=false
    // (greedy) ignores them, so they are not validated then (#5).
    // repetition_penalty applies to both strategies (sampler applies it
    // before sampling), has no defined range and 0 falls back to 1.0.
    if (config.temperature < 0.0f || config.temperature > 2.0f || config.top_k < 0 || config.top_p < 0.0f ||
        config.top_p > 1.0f) {
      return kMSLLM_ERROR_INVALID_ARGS;
    }
  }

  auto normalized_config = config;
  if (normalized_config.repetition_penalty == 0.0f) {
    normalized_config.repetition_penalty = 1.0f;
  }

  std::lock_guard<std::mutex> lock(e->config_mutex);
  if (e->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }

  e->gen_config = normalized_config;
  return kMSLLM_SUCCESS;
}

MSLLMStatus MSLLMGetGenerationConfig(MSLLMModelHandle llm_model, MSLLMGenerationConfig *config) {
  if (llm_model == nullptr || config == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *e = reinterpret_cast<InternalEngine *>(llm_model);
  if (e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  std::lock_guard<std::mutex> lock(e->config_mutex);
  *config = e->gen_config;
  return kMSLLM_SUCCESS;
}

MSLLMStatus MSLLMSetLora(MSLLMModelHandle llm_model, const char *lora_msl_path) {
  if (llm_model == nullptr || lora_msl_path == nullptr || lora_msl_path[0] == '\0') {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *e = reinterpret_cast<InternalEngine *>(llm_model);
  if (e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  // Never wait on a running generate: binding is only accepted between
  // generations, so a busy engine reports BUSY instead of blocking.
  std::unique_lock<std::mutex> lock(e->engine_mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    return kMSLLM_ERROR_BUSY;
  }
  if (e->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }
  // Also covers kFailed: the LoRA inputs hold an unknown mix until
  // MSLLMResetLora restores the all-zero state.
  if (e->state.load() != EngineState::Value::kReady || !e->pipeline || !e->pipeline->compiled()) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  // A model without a LoRA contract (no lora.* KV and no lora graph input)
  // cannot take an adapter.
  if (!e->pipeline->has_lora() || e->lora_base_meta.empty()) {
    return kMSLLM_ERROR_NOT_SUPPORTED;
  }

  // The package is validated against the base contract and released as soon
  // as its weights are copied into the graph inputs.
  mslite_llm::LoraPackage package;
  std::string error;
  const mslite_llm::LoraBaseBinding base{e->lora_id, &e->lora_base_meta, e->lora_total_bytes};
  MSLlmStatus status = mslite_llm::LoadLoraPackageTrustedBase(lora_msl_path, base, &package, &error);
  if (status != MSLLM_SUCCESS) {
    GraphLogError() << "lora package '" << lora_msl_path << "': " << error;
    return ToPublicStatus(status);
  }
  // A large adapter is validated but not staged: its weights stream from the
  // package straight into the graph inputs, so peak memory stays bounded.
  status = package.weights.empty() ? e->pipeline->SetLora(std::string(lora_msl_path), package.total_bytes)
                                   : e->pipeline->SetLora(package.weights.data(), package.weights.size());
  if (status != MSLLM_SUCCESS) {
    e->state.store(EngineState::Value::kFailed);
    return ToPublicStatus(status);
  }
  e->lora_bound = true;
  return kMSLLM_SUCCESS;
}

MSLLMStatus MSLLMResetLora(MSLLMModelHandle llm_model) {
  if (llm_model == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *e = reinterpret_cast<InternalEngine *>(llm_model);
  if (e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  std::unique_lock<std::mutex> lock(e->engine_mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    return kMSLLM_ERROR_BUSY;
  }
  if (e->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }
  // Reset is also the recovery path out of kFailed.
  const bool failed = e->state.load() == EngineState::Value::kFailed;
  if (!failed && (e->state.load() != EngineState::Value::kReady || !e->pipeline || !e->pipeline->compiled())) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (!e->pipeline || !e->pipeline->has_lora()) {
    return kMSLLM_ERROR_NOT_SUPPORTED;
  }
  if (!failed && !e->lora_bound) {
    return kMSLLM_SUCCESS;  // already the all-zero state
  }
  const MSLlmStatus status = e->pipeline->ResetLora();
  if (status != MSLLM_SUCCESS) {
    e->state.store(EngineState::Value::kFailed);
    return ToPublicStatus(status);
  }
  e->lora_bound = false;
  e->state.store(EngineState::Value::kReady);
  return kMSLLM_SUCCESS;
}

MSLLMStatus MSLLMApplyChatTemplate(MSLLMModelHandle llm_model, const MSLLMChatMessage *messages, int num_messages,
                                   char *generated_prompt, int prompt_size) {
  if (llm_model == nullptr || messages == nullptr || num_messages <= 0 || generated_prompt == nullptr ||
      prompt_size <= 0) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *e = reinterpret_cast<InternalEngine *>(llm_model);
  if (e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  std::vector<MSLlmChatMessage> msgs;
  msgs.reserve(static_cast<size_t>(num_messages));
  for (int i = 0; i < num_messages; ++i) {
    if (messages[i].content == nullptr) {
      return kMSLLM_ERROR_INVALID_ARGS;
    }
    if (messages[i].role != MSLLM_ROLE_SYSTEM && messages[i].role != MSLLM_ROLE_USER &&
        messages[i].role != MSLLM_ROLE_ASSISTANT) {
      return kMSLLM_ERROR_INVALID_ARGS;
    }
    MSLlmChatMessage m;
    m.role = static_cast<MSLlmChatRole>(messages[i].role);
    m.content = messages[i].content;
    msgs.push_back(m);
  }

  // D9: during a generation the template interface reports BUSY, regardless
  // of resource availability.
  {
    std::lock_guard<std::mutex> lock(e->engine_mutex);
    if (e->state.load() == EngineState::Value::kGenerating) {
      return kMSLLM_ERROR_BUSY;
    }
  }

  if (!e->tokenizer) {
    return kMSLLM_ERROR_NOT_SUPPORTED;
  }

  // Template-less packages are rejected: the runtime has no builtin renderer
  // The template is pinned at export time.
  if (!e->tokenizer->HasChatTemplate()) {
    return kMSLLM_ERROR_MODEL_LOAD;
  }

  bool add_generation_prompt = false;
  {
    std::lock_guard<std::mutex> lock(e->config_mutex);
    add_generation_prompt = e->gen_config.add_generation_prompt;
  }
  std::string rendered = e->tokenizer->ApplyChatTemplate(msgs, add_generation_prompt);
  int64_t needed = static_cast<int64_t>(rendered.size()) + 1;
  if (needed < 0 || static_cast<size_t>(needed) > static_cast<size_t>(prompt_size)) {
    return kMSLLM_ERROR_BUFFER_TOO_SMALL;
  }

  if (memcpy_s(generated_prompt, static_cast<size_t>(prompt_size), rendered.c_str(), static_cast<size_t>(needed)) !=
      EOK) {
    return kMSLLM_ERROR_BUFFER_TOO_SMALL;
  }
  return kMSLLM_SUCCESS;
}

MSLLMStatus MSLLMGenerate(MSLLMModelHandle llm_model, const char *prompt, char *generated_text, int text_size) {
  if (llm_model == nullptr || prompt == nullptr || generated_text == nullptr || text_size <= 0) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *e = reinterpret_cast<InternalEngine *>(llm_model);
  if (e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  std::vector<int32_t> input_ids;
  MSLLMGenerationConfig cfg = {};
  auto status = PrepareGeneration(e, prompt, &input_ids, &cfg);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  std::string output;
  status = GenerateText(e, input_ids, cfg.max_new_tokens, &e->abort_flag, &output);
  FinishGeneration(e);
  if (status != kMSLLM_SUCCESS && status != kMSLLM_ERROR_ABORTED) {
    return status;
  }
  int64_t needed = static_cast<int64_t>(output.size()) + 1;
  if (needed < 0 || static_cast<size_t>(needed) > static_cast<size_t>(text_size)) {
    return kMSLLM_ERROR_BUFFER_TOO_SMALL;
  }
  if (memcpy_s(generated_text, static_cast<size_t>(text_size), output.c_str(), static_cast<size_t>(needed)) != EOK) {
    return kMSLLM_ERROR_BUFFER_TOO_SMALL;
  }
  return status;
}

MSLLMStatus MSLLMStreamGenerate(MSLLMModelHandle llm_model, const char *prompt, MSLLMStreamCallback callback,
                                void *user_data) {
  if (llm_model == nullptr || prompt == nullptr || callback == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *e = reinterpret_cast<InternalEngine *>(llm_model);
  if (e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  std::vector<int32_t> input_ids;
  MSLLMGenerationConfig cfg = {};
  auto status = PrepareGeneration(e, prompt, &input_ids, &cfg);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  status = GenerateStream(e, input_ids, cfg.max_new_tokens, callback, user_data);
  FinishGeneration(e);
  return status;
}

MSLLMStatus MSLLMGetGenerationStats(MSLLMModelHandle llm_model, MSLLMGenerationStats *stats) {
  auto *e = reinterpret_cast<InternalEngine *>(llm_model);
  if (e == nullptr || stats == nullptr || e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  constexpr size_t kV1Size = offsetof(MSLLMGenerationStats, tpot_ms) + sizeof(double);
  if (stats->struct_size < kV1Size) {
    return kMSLLM_ERROR_BUFFER_TOO_SMALL;
  }
  std::lock_guard<std::mutex> lock(e->engine_mutex);
  if (e->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }
  if (e->state.load() != EngineState::Value::kReady || e->generation_stats.struct_size == 0) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  const size_t bytes = std::min(stats->struct_size, sizeof(*stats));
  if (memcpy_s(stats, bytes, &e->generation_stats, bytes) != EOK) {
    return kMSLLM_ERROR_INTERNAL;
  }
  stats->struct_size = bytes;
  return kMSLLM_SUCCESS;
}

MSLLMStatus MSLLMAbort(MSLLMModelHandle llm_model) {
  if (llm_model == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *e = reinterpret_cast<InternalEngine *>(llm_model);
  if (e->task != mslite_llm::pipeline::EngineTask::kGeneration) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  const auto generation_id = e->active_generation_id.load();
  if (generation_id != 0) {
    e->RequestGenerationAbort(generation_id);
  }
  return kMSLLM_SUCCESS;
}

}  // extern "C"
