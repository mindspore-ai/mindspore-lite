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
#ifndef LLM_TEST_FAKE_BACKEND_H
#define LLM_TEST_FAKE_BACKEND_H

#include <condition_variable>
#include <chrono>
#include <map>
#include <mutex>
#include <new>
#include <vector>

#include "backend/common/backend.h"

namespace mslite_llm_test {

/// Test double for the NNRT/NPU system boundary.
///
/// Scripted behavior:
///  - QueueLogits(logits): return owned logits.
///  - QueueLogitsView(logits): return a step-scoped borrowed logits view.
///  - Both repeat their last scripted result for prefill and decode calls.
///  - QueueError(status, at_call): make the `at_call`-th (1-based) backend
///    call return `status`.
///  - QueueEmbedding(values): serve `values` (verbatim, no normalization) as
///    the Embed() output.
///  - ScriptInit(status): make Init() return `status`.
///  - BlockExecute()/UnblockExecute(): hold backend calls until unblocked, so a
///    test can keep a generation in-flight deterministically.
class FakeBackend : public mslite_llm::Backend {
 public:
  void QueueLogits(std::vector<float> logits) { script_.push_back({std::move(logits), false}); }

  void QueueLogitsView(std::vector<float> logits) { script_.push_back({std::move(logits), true}); }

  /// Script an in-graph sampler result: this step's output carries next_token_id
  /// directly (>= 0). The scripted logits still land in logits_view for parity.
  void QueueNextToken(std::vector<float> logits, int32_t token_id) {
    script_.push_back({std::move(logits), true, token_id});
  }

  void QueueEmbedding(std::vector<float> embedding) { embedding_ = std::move(embedding); }

  void QueueError(MSLlmStatus status, int at_call) { error_script_[at_call] = status; }

  void ScriptInit(MSLlmStatus status) { init_status_ = status; }

  void ExpectLoraBytes(size_t bytes) { expected_lora_bytes_ = bytes; }

  void ScriptBindLora(MSLlmStatus status) { bind_status_ = status; }

  void QueueBindLoraFailure(MSLlmStatus status, int at_call, bool partial_write = false, bool throws = false) {
    bind_script_[at_call] = {status, partial_write, throws};
  }

  void SeedKvCache(std::vector<int32_t> tokens) { cached_tokens_ = std::move(tokens); }

  const std::vector<int32_t> &cached_tokens() const { return cached_tokens_; }

  const std::vector<uint8_t> &last_lora_weights() const { return last_lora_weights_; }

  int bind_lora_calls() const { return bind_lora_calls_; }

  void BlockExecute() {
    std::lock_guard<std::mutex> lk(block_mu_);
    block_ = true;
    execute_started_ = false;
    embed_started_ = false;
  }

  void UnblockExecute() {
    {
      std::lock_guard<std::mutex> lk(block_mu_);
      block_ = false;
    }
    block_cv_.notify_all();
  }

  void BlockReset() {
    std::lock_guard<std::mutex> lk(block_mu_);
    block_reset_ = true;
    reset_started_ = false;
  }

  void UnblockReset() {
    {
      std::lock_guard<std::mutex> lk(block_mu_);
      block_reset_ = false;
    }
    block_cv_.notify_all();
  }

  int execute_calls() const { return execute_calls_; }

  /// Last SamplingParams handed to the backend, with the history/bias arrays
  /// copied (the caller's vectors die with the generation context).
  const mslite_llm::SamplingParams &last_sampling() const { return last_sampling_; }

  int embed_calls() const { return embed_calls_; }

  bool WaitForFirstExecute() {
    std::unique_lock<std::mutex> lock(block_mu_);
    constexpr auto kExecuteStartTimeout = std::chrono::seconds(5);
    return block_cv_.wait_for(lock, kExecuteStartTimeout, [this] { return execute_started_; });
  }

  bool WaitForReset() {
    std::unique_lock<std::mutex> lock(block_mu_);
    constexpr auto kResetStartTimeout = std::chrono::seconds(5);
    return block_cv_.wait_for(lock, kResetStartTimeout, [this] { return reset_started_; });
  }

  bool WaitForEmbed() {
    std::unique_lock<std::mutex> lock(block_mu_);
    constexpr auto kEmbedStartTimeout = std::chrono::seconds(5);
    return block_cv_.wait_for(lock, kEmbedStartTimeout, [this] { return embed_started_; });
  }

  // Last multimodal Embed() attachment (empty on text-only calls).
  const std::vector<mslite_llm::EmbedImageSpan> &last_image_spans() const { return last_image_spans_; }
  size_t last_pixel_count() const { return last_pixel_count_; }
  // Last Embed() token ids (for prompt-wrap assertions).
  const std::vector<int32_t> &last_embed_ids() const { return last_embed_ids_; }

  MSLlmStatus Init(const mslite_llm::BackendConfig &config) override {
    if (init_status_ != MSLLM_SUCCESS) {
      return init_status_;
    }
    if (config.has_lora) {
      if (expected_lora_bytes_ != 0 && config.lora_weight_bytes != expected_lora_bytes_) {
        return MSLLM_ERROR_MODEL_LOAD;
      }
      last_lora_weights_.assign(config.lora_weight_bytes, 0);
    }
    return MSLLM_SUCCESS;
  }

  MSLlmStatus Prefill(const mslite_llm::BackendInput &input, mslite_llm::BackendOutput *output) override {
    return RunForward(input, output);
  }

  MSLlmStatus Decode(const mslite_llm::BackendInput &input, mslite_llm::BackendOutput *output) override {
    return RunForward(input, output);
  }

  MSLlmStatus Embed(const mslite_llm::BackendInput &input, mslite_llm::BackendOutput *output) override {
    {
      std::unique_lock<std::mutex> lock(block_mu_);
      embed_started_ = true;
      block_cv_.notify_all();
      block_cv_.wait(lock, [this] { return !block_; });
    }
    ++embed_calls_;
    last_image_spans_ = input.image_spans;
    last_pixel_count_ = input.pixel_values.size();
    last_embed_ids_ = input.input_ids;
    output->embedding = embedding_;
    return MSLLM_SUCCESS;
  }

  MSLlmStatus Reset() override {
    {
      std::unique_lock<std::mutex> lk(block_mu_);
      reset_started_ = true;
      block_cv_.notify_all();
      block_cv_.wait(lk, [this] { return !block_reset_; });
    }
    ++reset_calls_;
    if (reset_status_ == MSLLM_SUCCESS) {
      cached_tokens_.clear();
    }
    return reset_status_;
  }

  void ScriptReset(MSLlmStatus status) { reset_status_ = status; }

  int reset_calls() const { return reset_calls_; }

  MSLlmStatus BindLoraWeights(const uint8_t *data, size_t size) override {
    ++bind_lora_calls_;
    const auto scripted = bind_script_.find(bind_lora_calls_);
    if (scripted != bind_script_.end()) {
      if (scripted->second.partial_write && size > 0 && !last_lora_weights_.empty()) {
        last_lora_weights_[0] = data[0];
      }
      if (scripted->second.throws) {
        throw std::bad_alloc();
      }
      return scripted->second.status;
    }
    if (bind_status_ != MSLLM_SUCCESS) {
      return bind_status_;
    }
    if (data == nullptr && size > 0) {
      return MSLLM_ERROR_INTERNAL;
    }
    last_lora_weights_.assign(data, data + size);
    return MSLLM_SUCCESS;
  }

 private:
  void CaptureSampling(const mslite_llm::SamplingParams &sampling) {
    last_sampling_ = sampling;
    if (sampling.valid_len > 0 && sampling.generated_tokens != nullptr) {
      last_gen_tokens_.assign(sampling.generated_tokens, sampling.generated_tokens + sampling.valid_len);
      last_sampling_.generated_tokens = last_gen_tokens_.data();
    }
    if (sampling.bias_len > 0 && sampling.bias_tokens != nullptr && sampling.bias_values != nullptr) {
      last_bias_tokens_.assign(sampling.bias_tokens, sampling.bias_tokens + sampling.bias_len);
      last_bias_values_.assign(sampling.bias_values, sampling.bias_values + sampling.bias_len);
      last_sampling_.bias_tokens = last_bias_tokens_.data();
      last_sampling_.bias_values = last_bias_values_.data();
    }
  }

  MSLlmStatus RunForward(const mslite_llm::BackendInput &input, mslite_llm::BackendOutput *output) {
    {
      std::unique_lock<std::mutex> lk(block_mu_);
      execute_started_ = true;
      block_cv_.notify_all();
      block_cv_.wait(lk, [this] { return !block_; });
    }
    ++execute_calls_;
    CaptureSampling(input.sampling);
    auto it = error_script_.find(execute_calls_);
    if (it != error_script_.end()) {
      return it->second;
    }
    if (script_.empty()) {
      output->logits.clear();
      output->logits_view = nullptr;
      output->logits_view_size = 0;
      return MSLLM_SUCCESS;
    }
    size_t idx = static_cast<size_t>(execute_calls_ - 1);
    if (idx >= script_.size()) {
      idx = script_.size() - 1;  // repeat last
    }
    const auto &scripted = script_[idx];
    if (scripted.use_view) {
      output->logits.clear();
      output->logits_view = scripted.logits.data();
      output->logits_view_size = scripted.logits.size();
    } else {
      output->logits = scripted.logits;
      output->logits_view = nullptr;
      output->logits_view_size = 0;
    }
    output->next_token_id = scripted.next_token_id;
    return MSLLM_SUCCESS;
  }

  struct ScriptedLogits {
    std::vector<float> logits;
    bool use_view = false;
    int32_t next_token_id = -1;  // >= 0 emulates the fused in-graph sampler
  };

  struct ScriptedBinding {
    MSLlmStatus status;
    bool partial_write;
    bool throws;
  };

  std::map<int, ScriptedBinding> bind_script_;
  std::vector<int32_t> cached_tokens_;
  std::vector<ScriptedLogits> script_;
  std::vector<float> embedding_;
  std::map<int, MSLlmStatus> error_script_;
  MSLlmStatus init_status_ = MSLLM_SUCCESS;
  MSLlmStatus bind_status_ = MSLLM_SUCCESS;
  MSLlmStatus reset_status_ = MSLLM_SUCCESS;
  int bind_lora_calls_ = 0;
  size_t expected_lora_bytes_ = 0;
  int reset_calls_ = 0;
  std::vector<uint8_t> last_lora_weights_;
  int execute_calls_ = 0;
  mslite_llm::SamplingParams last_sampling_;
  std::vector<int32_t> last_gen_tokens_;
  std::vector<int32_t> last_bias_tokens_;
  std::vector<float> last_bias_values_;
  int embed_calls_ = 0;
  std::vector<mslite_llm::EmbedImageSpan> last_image_spans_;
  size_t last_pixel_count_ = 0;
  std::vector<int32_t> last_embed_ids_;
  std::mutex block_mu_;
  std::condition_variable block_cv_;
  bool block_ = false;
  bool execute_started_ = false;
  bool embed_started_ = false;
  bool block_reset_ = false;
  bool reset_started_ = false;
};

}  // namespace mslite_llm_test

#endif  // LLM_TEST_FAKE_BACKEND_H
