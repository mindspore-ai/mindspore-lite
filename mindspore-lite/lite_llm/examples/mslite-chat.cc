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
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "llm/llm.h"
#include "examples/mslite_common.h"

namespace {
using mslite_llm::examples::PrintModelInfo;
using mslite_llm::examples::StatusName;

void DebugLog(const char *tag) { std::cout << "[m] " << tag << '\n' << std::flush; }

bool ParsePositiveInt(const std::string &value, int32_t *out) {
  if (out == nullptr) {
    return false;
  }
  try {
    std::size_t pos = 0;
    const std::int64_t parsed = std::stoll(value, &pos, 10);
    if (pos != value.size() || parsed <= 0 || parsed > std::numeric_limits<int32_t>::max()) {
      return false;
    }
    *out = static_cast<int32_t>(parsed);
    return true;
  } catch (const std::exception &e) {
    std::cerr << "[error] invalid max_tokens \"" << value << "\": " << e.what() << '\n';
    return false;
  }
}

void PrintUsage(const char *program) {
  std::cerr << "Usage: " << program << " MODEL_PACKAGE [PROMPT] [MAX_TOKENS=64] [--verbose] [--profiling DIR]\n"
            << "  PROMPT is rendered as a user message with the model chat template by default.\n"
            << "  --verbose bypasses chat-template rendering and uses PROMPT verbatim.\n"
            << "  PROMPT may be omitted when --prompt-file supplies the prompt text instead.\n"
            << "  Sampling (default greedy): --do-sample [--temperature F] [--top-k N] [--top-p F]\n"
            << "                            [--repetition-penalty F] [--seed N] [--prompt-file PATH]\n";
}

constexpr int kUsageExitCode = 2;  // conventional CLI usage-error exit (see PrintUsage)
constexpr int kMinArgc = 2;        // program + MODEL_PACKAGE (PROMPT is optional with --prompt-file)

// Double the render buffer on MSLLM_ERROR_BUFFER_TOO_SMALL.
constexpr size_t kBufferGrowthFactor = 2;

bool RenderUserPrompt(MSLLMModelHandle model, const char *user_prompt, std::string *rendered_prompt) {
  if (model == nullptr || user_prompt == nullptr || rendered_prompt == nullptr) {
    return false;
  }

  const MSLLMChatMessage messages[] = {{MSLLM_ROLE_SYSTEM, "You are a helpful assistant."},
                                       {MSLLM_ROLE_USER, user_prompt}};
  size_t capacity = std::max<size_t>(4096, std::strlen(user_prompt) + 256);
  while (capacity <= static_cast<size_t>(std::numeric_limits<int>::max())) {
    std::vector<char> buffer(capacity);
    MSLLMStatus status = MSLLMApplyChatTemplate(model, messages, 2, buffer.data(), static_cast<int>(buffer.size()));
    if (status == kMSLLM_SUCCESS) {
      *rendered_prompt = buffer.data();
      return true;
    }
    if (status != kMSLLM_ERROR_BUFFER_TOO_SMALL) {
      std::cerr << "[error] MSLLMApplyChatTemplate failed: " << StatusName(status) << '\n';
      return false;
    }
    if (capacity > static_cast<size_t>(std::numeric_limits<int>::max()) / kBufferGrowthFactor) {
      break;
    }
    capacity *= kBufferGrowthFactor;
  }
  std::cerr << "[error] rendered chat prompt is too large\n";
  return false;
}

const char *ReasonName(MSLLMFinishReason reason) {
  switch (reason) {
    case kMSLLM_RUNNING:
      return "RUNNING";
    case kMSLLM_FINISHED_BY_EOS:
      return "EOS";
    case kMSLLM_FINISHED_BY_MAX_CONTEXT_LENGTH:
      return "MAX_CONTEXT_LENGTH";
    case kMSLLM_FINISHED_BY_MAX_OUTPUT_LENGTH:
      return "MAX_OUTPUT_LENGTH";
    case kMSLLM_STOPPED_BY_USER:
      return "STOPPED_BY_USER";
    case kMSLLM_FINISHED_BY_ERROR:
      return "ERROR";
    default:
      return "UNKNOWN";
  }
}

void PrintSamplingConfig(const MSLLMGenerationConfig &cfg) {
  std::cout << "[info] sampling: max_new_tokens=" << cfg.max_new_tokens
            << " do_sample=" << (cfg.do_sample ? "true" : "false") << " temperature=" << cfg.temperature
            << " top_k=" << cfg.top_k << " top_p=" << cfg.top_p << " repetition_penalty=" << cfg.repetition_penalty
            << " seed=" << cfg.seed << "\n"
            << std::flush;
}

// ── Streaming pipeline ─────────────────────────────────────────────────────
// MSLLMStreamGenerate runs on a worker thread; its per-token callback only
// queues the token and signals a condition variable.  The main thread waits on
// the condvar and prints tokens as they arrive (plus per-token timing stats),
// so console I/O never blocks the inference loop.
struct StreamSink {
  std::mutex mtx;
  std::condition_variable cv;
  std::deque<std::string> tokens;  // pending tokens for the main thread
  bool done = false;               // generator finished (null token seen)
  MSLLMFinishReason final_reason = kMSLLM_FINISHED_BY_EOS;
  MSLLMStatus generate_status = kMSLLM_SUCCESS;

  // timing stats, computed on the main thread as tokens are printed
  std::chrono::steady_clock::time_point t_start;
  std::chrono::steady_clock::time_point t_last;
  int prefill_tokens = 0;  // 1st generated token comes from the prefill step
  int decode_tokens = 0;   // subsequent tokens come from decode steps
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  std::string output;
  bool token_written = false;
};

// Worker-thread callback: enqueue the token (or the end marker) and wake the
// main thread.  Never performs I/O itself.
void OnStreamToken(const char *token, MSLLMFinishReason reason, void *user_data) {
  auto *s = static_cast<StreamSink *>(user_data);
  {
    std::lock_guard<std::mutex> lock(s->mtx);
    if (token != nullptr) {
      s->tokens.emplace_back(token);
    } else {
      s->final_reason = reason;
      s->done = true;
    }
  }
  s->cv.notify_one();
}

}  // namespace

int main(int argc, char **argv) {
  DebugLog("start");
  if (argc < kMinArgc) {
    PrintUsage(argv[0]);
    return kUsageExitCode;
  }

  int32_t max_tokens = 64;
  bool use_chat_template = true;
  bool max_tokens_set = false;
  const char *profiling_dir = nullptr;
  // Sampling knobs: defaults stay the greedy baseline; the flags exist so the
  // same binary drives both sides of the backend-sampling comparison without a
  // re-export (knobs are runtime graph inputs).
  bool do_sample = false;
  float temperature = 1.0f;
  int32_t top_k = 1;
  float top_p = 1.0f;
  float repetition_penalty = 1.0f;
  int32_t seed = 0;
  const char *prompt_file = nullptr;
  const char *prompt_arg = nullptr;  // first free positional = PROMPT
  auto parse_float = [](const char *s, float *out) {
    if (s == nullptr) {  // value-taking flag as the last argv entry
      return false;
    }
    char *end = nullptr;
    const float v = std::strtof(s, &end);
    // isfinite: strtof happily parses "inf"/"nan", and NaN slips through every
    // range comparison downstream.
    if (end == s || *end != '\0' || !std::isfinite(v)) {
      return false;
    }
    *out = v;
    return true;
  };
  // top_k/seed accept 0 (disabled / non-deterministic per the API contract).
  auto parse_non_negative = [](const char *s, int32_t *out) {
    if (s == nullptr) {  // value-taking flag as the last argv entry
      return false;
    }
    char *end = nullptr;
    errno = 0;
    const int64_t v = std::strtol(s, &end, 10);
    // ERANGE: on 32-bit-long targets LONG_MAX == INT32_MAX, so an out-of-range
    // value saturates to a number the bound check below would accept.
    if (errno == ERANGE || end == s || *end != '\0' || v < 0 || v > std::numeric_limits<int32_t>::max()) {
      return false;
    }
    *out = static_cast<int32_t>(v);
    return true;
  };
  int i = kMinArgc;
  // Value-taking flag helper: consumes the value, reports a usage error when
  // the flag is malformed (explicit failure instead of a hidden empty body).
  auto next_value = [argc, argv, &i]() {
    if (i + 1 >= argc) {
      return static_cast<const char *>(nullptr);
    }
    return static_cast<const char *>(argv[++i]);
  };
  auto usage_exit = [argv]() {
    PrintUsage(argv[0]);
    return kUsageExitCode;
  };
  for (; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--verbose") {
      use_chat_template = false;
    } else if (arg == "--do-sample") {
      do_sample = true;
    } else if (arg == "--temperature") {
      if (!parse_float(next_value(), &temperature)) {
        return usage_exit();
      }
    } else if (arg == "--top-p") {
      if (!parse_float(next_value(), &top_p)) {
        return usage_exit();
      }
    } else if (arg == "--repetition-penalty") {
      // 0 falls back to the 1.0 default per the API contract; negatives are invalid.
      if (!parse_float(next_value(), &repetition_penalty) || repetition_penalty < 0.0f) {
        return usage_exit();
      }
    } else if (arg == "--top-k") {
      if (!parse_non_negative(next_value(), &top_k)) {
        return usage_exit();
      }
    } else if (arg == "--seed") {
      if (!parse_non_negative(next_value(), &seed)) {
        return usage_exit();
      }
    } else if (arg == "--prompt-file" && prompt_file == nullptr) {
      const char *v = next_value();
      if (v == nullptr || v[0] == '\0' || v[0] == '-') {
        return usage_exit();
      }
      prompt_file = v;  // long prompts travel as a pushed file, not argv
    } else if (arg == "--profiling" && profiling_dir == nullptr) {
      const char *v = next_value();
      if (v == nullptr || v[0] == '\0' || v[0] == '-') {
        return usage_exit();
      }
      profiling_dir = v;
    } else if (prompt_arg == nullptr) {
      prompt_arg = argv[i];  // first free positional: the PROMPT
    } else if (!max_tokens_set && ParsePositiveInt(argv[i], &max_tokens)) {
      max_tokens_set = true;
    } else {
      return usage_exit();
    }
  }

  const char *model_path = argv[1];
  if (profiling_dir != nullptr) {
    const int env_status = setenv("MSLITE_LLM_PROFILING_DIR", profiling_dir, 1);
    if (env_status != 0) {
      std::cerr << "[error] cannot configure profiling directory\n";
      return 1;
    }
  }
  if (prompt_arg == nullptr && prompt_file == nullptr) {
    return usage_exit();  // neither a positional PROMPT nor --prompt-file
  }
  std::string prompt_text = prompt_arg != nullptr ? prompt_arg : "";
  std::string prompt_from_file;
  if (prompt_file != nullptr) {
    std::FILE *f = std::fopen(prompt_file, "rb");
    if (f == nullptr) {
      std::cerr << "[error] cannot open prompt file: " << prompt_file << " (errno " << errno << ")\n";
      return 1;
    }
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
      prompt_from_file.append(buf, n);
    }
    const bool read_failed = std::ferror(f) != 0;
    std::fclose(f);
    if (read_failed) {
      std::cerr << "[error] failed reading prompt file: " << prompt_file << '\n';
      return 1;
    }
    while (!prompt_from_file.empty() && (prompt_from_file.back() == '\n' || prompt_from_file.back() == '\r')) {
      prompt_from_file.pop_back();
    }
    if (prompt_from_file.empty()) {
      std::cerr << "[error] prompt file is empty or contains only newlines: " << prompt_file << '\n';
      return 1;
    }
    prompt_text = std::move(prompt_from_file);
  }

  if (!PrintModelInfo(model_path)) {
    return 1;
  }
  DebugLog("info-ok");

  MSLLMModelHandle model = MSLLMCreateModel();
  if (model == nullptr) {
    std::cerr << "[error] MSLLMCreateModel failed\n";
    return 1;
  }

  MSLLMStatus status = MSLLMBuildModel(model, model_path);
  if (status != kMSLLM_SUCCESS) {
    std::cerr << "[error] MSLLMBuildModel failed: " << StatusName(status) << '\n';
    MSLLMDestroyModel(&model);
    return 1;
  }

  MSLLMGenerationConfig config = {};
  config.max_new_tokens = max_tokens;
  config.do_sample = do_sample;
  config.temperature = temperature;
  config.top_k = top_k;
  config.top_p = top_p;
  config.repetition_penalty = repetition_penalty;
  config.seed = seed;
  config.add_generation_prompt = true;
  PrintSamplingConfig(config);
  status = MSLLMSetGenerationConfig(model, config);
  if (status != kMSLLM_SUCCESS) {
    std::cerr << "[error] MSLLMSetGenerationConfig failed: " << StatusName(status) << '\n';
    MSLLMDestroyModel(&model);
    return 1;
  }
  DebugLog("config-ok");

  std::string rendered_prompt;
  if (use_chat_template) {
    if (!RenderUserPrompt(model, prompt_text.c_str(), &rendered_prompt)) {
      MSLLMDestroyModel(&model);
      return 1;
    }
    prompt_text = std::move(rendered_prompt);
  }

  StreamSink sink;
  sink.t_start = std::chrono::steady_clock::now();
  sink.t_last = sink.t_start;
  DebugLog("stream-begin");

  // Worker thread runs the blocking stream generator; its callback queues
  // tokens and signals the condvar.  The main thread below prints tokens as
  // they arrive.
  std::thread worker([&sink, model, &prompt_text] {
    sink.generate_status = MSLLMStreamGenerate(model, prompt_text.c_str(), OnStreamToken, &sink);
    {  // generator returned: no more tokens will be queued
      std::lock_guard<std::mutex> lock(sink.mtx);
      sink.done = true;
    }
    sink.cv.notify_all();
  });

  for (;;) {
    std::string token;
    {
      std::unique_lock<std::mutex> lock(sink.mtx);
      sink.cv.wait(lock, [&sink] { return !sink.tokens.empty() || sink.done; });
      if (!sink.tokens.empty()) {
        token = std::move(sink.tokens.front());
        sink.tokens.pop_front();
      } else if (sink.done) {
        break;
      }
    }
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - sink.t_last).count();
    if (sink.prefill_tokens == 0 && sink.decode_tokens == 0) {
      sink.prefill_ms = ms;  // time-to-first-token == prefill + first sample
      ++sink.prefill_tokens;
    } else {
      sink.decode_ms += ms;  // inter-token gap == one decode step
      ++sink.decode_tokens;
    }
    sink.t_last = now;
    std::cout << token << std::flush;
    sink.output += token;
    sink.token_written = true;
  }
  worker.join();
  DebugLog("stream-done");

  status = sink.generate_status;
  if (status != kMSLLM_SUCCESS) {
    std::cerr << "[error] MSLLMStreamGenerate failed: " << StatusName(status) << '\n';
    MSLLMDestroyModel(&model);
    return 1;
  }
  std::cout << "\n[finish reason] " << ReasonName(sink.final_reason) << '\n' << std::flush;
  if (!sink.token_written) {
    std::cout << '\n';  // immediate EOS: nothing generated
  }

  std::cout << "[stats] prefill: " << sink.prefill_tokens << " token, " << sink.prefill_ms << " ms\n";
  if (sink.decode_tokens > 0) {
    std::cout << "[stats] decode: " << sink.decode_tokens << " tokens, total " << sink.decode_ms << " ms, avg "
              << (sink.decode_ms / sink.decode_tokens) << " ms/token\n";
  }

  MSLLMStatus destroy_status = MSLLMDestroyModel(&model);
  return destroy_status == kMSLLM_SUCCESS ? 0 : 1;
}
