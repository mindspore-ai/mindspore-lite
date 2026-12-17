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
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "llm/llm.h"
#include "manifest/msl_package_reader.h"
#include "tokenizer/tokenizer.h"

namespace {
constexpr size_t kMaxBoundaryPromptAttempts = 256;
constexpr size_t kCapacityGrowthFactor = 2;
constexpr int kDecimalBase = 10;
constexpr int kExpectedArgc = 6;
constexpr int kPromptArgIndex = 4;
constexpr size_t kHeaderSize = 32;
constexpr size_t kKvPrefixBytes = 4096;
constexpr int kMinGeneratedTokens = 2;
constexpr int kNibbleShift = 4;
constexpr size_t kReadBufferSize = 8192;
constexpr size_t kReferenceStageBase = 6;
constexpr size_t kSha256HexLen = 64;
constexpr size_t kTextCapacity = 1024 * 1024;
constexpr int32_t kMaxTokens = 4096;
constexpr int kNotRun = -1;
constexpr int kInvariantFailure = -2;
constexpr std::array<const char *, 9> kStageNames = {
  // NOLINTNEXTLINE(whitespace/indent_namespace)
  "baseline", "a", "b", "a_again", "reset", "reset_again", "reference_a", "reference_b", "reference_zero"};

struct Arguments {
  const char *base{nullptr};
  const char *adapter_a{nullptr};
  const char *adapter_b{nullptr};
  const char *prompt{nullptr};
  int32_t max_tokens{0};
};

struct Stage {
  int status{kNotRun};
  std::string generated;
  int token_count{0};
  int finish_reason{kNotRun};
};

struct Result {
  std::array<Stage, kStageNames.size()> stages;
  std::string error;
  int cleanup_status{kMSLLM_SUCCESS};
};

class Model {
 public:
  explicit Model(Result *result) : result_(result) {}
  ~Model() noexcept {
    if (handle != nullptr) {
      const auto status = MSLLMDestroyModel(&handle);
      if (status != kMSLLM_SUCCESS && result_->cleanup_status == kMSLLM_SUCCESS) {
        result_->cleanup_status = status;
      }
    }
  }
  Model(const Model &) = delete;
  Model &operator=(const Model &) = delete;
  MSLLMModelHandle handle{nullptr};

 private:
  Result *result_{nullptr};
};

bool ParseArguments(int argc, char **argv, Arguments *args) {
  if (argc != kExpectedArgc) {
    return false;
  }
  for (int i = 1; i < argc; ++i) {
    if (argv[i][0] == '\0') {
      return false;
    }
  }
  int32_t tokens = 0;
  for (const char *p = argv[5]; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9' || tokens > (kMaxTokens - (*p - '0')) / kDecimalBase) {
      return false;
    }
    tokens = tokens * kDecimalBase + (*p - '0');
  }
  if (tokens < kMinGeneratedTokens || std::strlen(argv[kPromptArgIndex]) >= kTextCapacity) {
    return false;
  }
  *args = {argv[1], argv[2], argv[3], argv[kPromptArgIndex], tokens};
  return true;
}

bool CheckStatus(MSLLMStatus status, const char *operation, Result *result) {
  if (status == kMSLLM_SUCCESS) {
    return true;
  }
  result->error = std::string(operation) + " failed with status " + std::to_string(status);
  return false;
}

bool Initialize(const Arguments &args, Model *model, Result *result) {
  model->handle = MSLLMCreateModel();
  if (model->handle == nullptr) {
    result->error = "MSLLMCreateModel returned null";
    return false;
  }
  if (!CheckStatus(MSLLMBuildModel(model->handle, args.base), "MSLLMBuildModel", result)) {
    return false;
  }
  MSLLMGenerationConfig config = {};
  config.max_new_tokens = args.max_tokens;
  config.do_sample = false;
  config.temperature = 1.0f;
  config.top_k = 1;
  config.top_p = 1.0f;
  config.repetition_penalty = 1.0f;
  config.add_generation_prompt = true;
  if (!CheckStatus(MSLLMSetGenerationConfig(model->handle, config), "MSLLMSetGenerationConfig", result) ||
      !CheckStatus(MSLLMGetGenerationConfig(model->handle, &config), "MSLLMGetGenerationConfig", result)) {
    return false;
  }
  if (config.max_new_tokens != args.max_tokens || config.do_sample) {
    result->error = "Generation configuration differs from requested deterministic token limit";
    return false;
  }
  return true;
}

bool RenderPrompt(MSLLMModelHandle handle, const char *prompt, std::string *rendered, Result *result) {
  const MSLLMChatMessage messages[] = {{MSLLM_ROLE_SYSTEM, "You are a helpful assistant."}, {MSLLM_ROLE_USER, prompt}};
  for (size_t capacity = 4096; capacity <= kTextCapacity; capacity *= kCapacityGrowthFactor) {
    std::vector<char> buffer(capacity);
    const auto status = MSLLMApplyChatTemplate(handle, messages, 2, buffer.data(), static_cast<int>(capacity));
    if (status == kMSLLM_SUCCESS) {
      *rendered = buffer.data();
      return true;
    }
    if (status != kMSLLM_ERROR_BUFFER_TOO_SMALL) {
      return CheckStatus(status, "MSLLMApplyChatTemplate", result);
    }
  }
  return CheckStatus(kMSLLM_ERROR_BUFFER_TOO_SMALL, "MSLLMApplyChatTemplate", result);
}

struct StreamCapture {
  std::vector<char> bytes = std::vector<char>(kTextCapacity);
  size_t size{0};
  int token_count{0};
  int terminal_count{0};
  int finish_reason{kNotRun};
  bool invalid{false};
};

void CaptureToken(const char *token, MSLLMFinishReason reason, void *user_data) noexcept {
  auto *capture = static_cast<StreamCapture *>(user_data);
  if (token == nullptr) {
    ++capture->terminal_count;
    capture->finish_reason = reason;
    return;
  }
  ++capture->token_count;
  const size_t size = std::strlen(token);
  if (capture->terminal_count != 0 || reason != kMSLLM_RUNNING || size > capture->bytes.size() - capture->size) {
    capture->invalid = true;
    return;
  }
  std::copy_n(token, size, capture->bytes.data() + capture->size);
  capture->size += size;
}

bool Generate(MSLLMModelHandle handle, const std::string &prompt, Stage *stage, Result *result) {
  MSLLMGenerationConfig config = {};
  const auto config_status = MSLLMGetGenerationConfig(handle, &config);
  if (!CheckStatus(config_status, "MSLLMGetGenerationConfig", result)) {
    stage->status = config_status;
    return false;
  }
  StreamCapture capture;
  const auto status = MSLLMStreamGenerate(handle, prompt.c_str(), CaptureToken, &capture);
  stage->status = status;
  stage->generated.assign(capture.bytes.data(), capture.size);
  stage->token_count = capture.token_count;
  stage->finish_reason = capture.finish_reason;
  if (!CheckStatus(status, "MSLLMStreamGenerate", result)) {
    return false;
  }
  const bool finished =
    capture.finish_reason == kMSLLM_FINISHED_BY_EOS || capture.finish_reason == kMSLLM_FINISHED_BY_MAX_OUTPUT_LENGTH;
  if (capture.invalid || capture.terminal_count != 1 || !finished || capture.token_count < kMinGeneratedTokens) {
    stage->status = kInvariantFailure;
    result->error = "Generation must finish normally with at least two tokens and one terminal callback";
    return false;
  }
  if (capture.token_count > config.max_new_tokens ||
      (capture.finish_reason == kMSLLM_FINISHED_BY_MAX_OUTPUT_LENGTH && capture.token_count != config.max_new_tokens)) {
    stage->status = kInvariantFailure;
    result->error = "Generation token count " + std::to_string(capture.token_count) + " violates max_new_tokens " +
                    std::to_string(config.max_new_tokens) + " with finish reason " +
                    std::to_string(capture.finish_reason);
    return false;
  }
  return true;
}

class TemporaryPackage {
 public:
  TemporaryPackage() = default;
  TemporaryPackage(const TemporaryPackage &) = delete;
  TemporaryPackage &operator=(const TemporaryPackage &) = delete;
  ~TemporaryPackage() {
    if (file_ != nullptr) {
      std::fclose(file_);
    }
    if (!path_.empty()) {
      std::remove(path_.c_str());
    }
  }
  bool Create(const char *source) {
    std::string name = std::string(source) + ".XXXXXX";
    const int fd = mkstemp(&name[0]);
    if (fd == -1) {
      return false;
    }
    path_ = name;
    file_ = fdopen(fd, "w+b");
    if (file_ == nullptr) {
      close(fd);
      return false;
    }
    return true;
  }
  bool Write(const char *data, size_t size) { return std::fwrite(data, 1, size, file_) == size; }
  bool Replace(std::streamoff offset, char value) {
    return fseeko(file_, static_cast<off_t>(offset), SEEK_SET) == 0 && std::fputc(value, file_) != EOF;
  }
  bool Flush() { return std::fflush(file_) == 0; }
  const std::string &path() const { return path_; }

 private:
  std::string path_;
  FILE *file_ = nullptr;
};

class TruncatedPackage {
 public:
  bool Create(const char *source) {
    std::ifstream input(source, std::ios::binary);
    std::array<char, kHeaderSize> header{};
    input.read(header.data(), header.size());
    return input.gcount() == static_cast<std::streamsize>(header.size()) && file_.Create(source) &&
           file_.Write(header.data(), header.size()) && file_.Flush();
  }
  const std::string &path() const { return file_.path(); }

 private:
  TemporaryPackage file_;
};

class CorruptPackage {
 public:
  bool Create(const char *source, bool corrupt_id) {
    mslite_llm::MslPackageReader reader;
    if (!reader.Open(source)) {
      return false;
    }
    std::ifstream input(source, std::ios::binary);
    if (!input) {
      return false;
    }
    std::streamoff offset = 0;
    char replacement = '!';
    if (corrupt_id) {
      std::string id;
      if (!reader.GetKvString("lora_id", &id) || id.size() != kSha256HexLen) {
        return false;
      }
      input.clear();
      input.seekg(0);
      std::string prefix(kKvPrefixBytes, '\0');
      input.read(&prefix[0], prefix.size());
      prefix.resize(static_cast<size_t>(input.gcount()));
      const auto position = prefix.find(id);
      if (position == std::string::npos || prefix.find(id, position + 1) != std::string::npos) {
        return false;
      }
      offset = static_cast<std::streamoff>(position);
      replacement = id[0] == '0' ? '1' : '0';
    } else {
      const auto *entry = reader.Lookup("lora_meta.json");
      if (entry == nullptr || entry->size == 0) {
        return false;
      }
      offset = static_cast<std::streamoff>(entry->offset);
    }
    input.clear();
    input.seekg(0);
    if (!input || !file_.Create(source)) {
      return false;
    }
    std::array<char, kReadBufferSize> buffer{};
    while (input.read(buffer.data(), buffer.size()) || input.gcount() > 0) {
      if (!file_.Write(buffer.data(), static_cast<size_t>(input.gcount()))) {
        return false;
      }
    }
    return !input.bad() && file_.Replace(offset, replacement) && file_.Flush();
  }
  const std::string &path() const { return file_.path(); }

 private:
  TemporaryPackage file_;
};

bool CheckRejectedPackages(const Arguments &args, MSLLMModelHandle handle, const std::string &prompt,
                           const Stage &previous, Result *result) {
  TruncatedPackage truncated;
  if (!truncated.Create(args.adapter_a)) {
    result->error = "Unable to create truncated adapter";
    return false;
  }
  CorruptPackage bad_id;
  CorruptPackage bad_meta;
  if (!bad_id.Create(args.adapter_a, true) || !bad_meta.Create(args.adapter_a, false)) {
    result->error = "Unable to create corrupt adapters";
    return false;
  }
  const std::array<std::string, 5> invalid = {args.base, "", truncated.path(), bad_id.path(), bad_meta.path()};
  const std::array<MSLLMStatus, 5> expected = {kMSLLM_ERROR_MODEL_LOAD, kMSLLM_ERROR_INVALID_ARGS,
                                               kMSLLM_ERROR_MODEL_LOAD, kMSLLM_ERROR_MISMATCHED_LORA,
                                               kMSLLM_ERROR_MODEL_LOAD};
  for (size_t i = 0; i < invalid.size(); ++i) {
    const auto status = MSLLMSetLora(handle, invalid[i].c_str());
    if (status != expected[i]) {
      result->error = "Invalid adapter returned unexpected status " + std::to_string(status);
      return false;
    }
    Stage after;
    if (!Generate(handle, prompt, &after, result)) {
      return false;
    }
    if (after.generated != previous.generated) {
      result->error = "Rejected adapter changed the active generation";
      return false;
    }
  }
  return true;
}

bool CheckBuildRejectsAdapter(const Arguments &args, Result *result) {
  Model model(result);
  model.handle = MSLLMCreateModel();
  if (model.handle == nullptr) {
    result->error = "MSLLMCreateModel returned null";
    return false;
  }
  TruncatedPackage truncated;
  if (!truncated.Create(args.base)) {
    result->error = "Unable to create truncated base";
    return false;
  }
  const std::array<std::string, 2> invalid_bases = {args.adapter_a, truncated.path()};
  for (const auto &path : invalid_bases) {
    const auto status = MSLLMBuildModel(model.handle, path.c_str());
    if (status != kMSLLM_ERROR_MODEL_LOAD) {
      result->error = "Invalid base returned unexpected status " + std::to_string(status);
      return false;
    }
  }
  return true;
}

bool MakeBoundaryPrompt(MSLLMModelHandle handle, mslite_llm::TokenizerBase *tokenizer, size_t target,
                        std::string *prompt, Result *result) {
  std::string user_prompt;
  for (size_t i = 0; i < kMaxBoundaryPromptAttempts; ++i) {
    if (!RenderPrompt(handle, user_prompt.c_str(), prompt, result)) {
      return false;
    }
    const size_t length = tokenizer->Encode(*prompt).size();
    if (length == target) {
      return true;
    }
    if (length > target) {
      break;
    }
    user_prompt += " hello";
  }
  result->error = "Cannot construct exact token boundary " + std::to_string(target);
  return false;
}

bool RunTokenBoundaries(const Arguments &args, Result *result) {
  mslite_llm::MslPackageReader reader;
  std::vector<uint8_t> vocab;
  if (!reader.Open(args.base) || !reader.Read("vocab/vocab.bin", &vocab)) {
    result->error = "Cannot read base tokenizer";
    return false;
  }
  auto tokenizer = mslite_llm::CreateTokenizerFromBuffer(vocab.data(), vocab.size());
  if (!tokenizer) {
    result->error = "Cannot initialize base tokenizer";
    return false;
  }
  Model model(result);
  if (!Initialize(args, &model, result)) {
    return false;
  }
  for (size_t target : {63U, 64U, 65U}) {
    std::string prompt;
    if (!MakeBoundaryPrompt(model.handle, tokenizer.get(), target, &prompt, result)) {
      return false;
    }
    Stage baseline, adapted, reset;
    if (!Generate(model.handle, prompt, &baseline, result) ||
        !CheckStatus(MSLLMSetLora(model.handle, args.adapter_a), "boundary Set", result) ||
        !Generate(model.handle, prompt, &adapted, result) ||
        !CheckStatus(MSLLMResetLora(model.handle), "boundary Reset", result) ||
        !Generate(model.handle, prompt, &reset, result)) {
      return false;
    }
    if (baseline.generated != reset.generated) {
      result->error = "Boundary Reset changed base generation at " + std::to_string(target);
      return false;
    }
  }
  return true;
}

bool RunShared(const Arguments &args, Result *result) {
  Model model(result);
  std::string prompt;
  if (!Initialize(args, &model, result) || !RenderPrompt(model.handle, args.prompt, &prompt, result)) {
    return false;
  }
  const std::array<const char *, 6> adapters = {nullptr,        args.adapter_a, args.adapter_b,
                                                args.adapter_a, nullptr,        nullptr};
  for (size_t i = 0; i < adapters.size(); ++i) {
    auto &stage = result->stages[i];
    if (i != 0) {
      const auto status =
        adapters[i] == nullptr ? MSLLMResetLora(model.handle) : MSLLMSetLora(model.handle, adapters[i]);
      stage.status = status;
      if (!CheckStatus(status, kStageNames[i], result)) {
        return false;
      }
    }
    if (!Generate(model.handle, prompt, &stage, result)) {
      return false;
    }
    if (i == 1 && !CheckRejectedPackages(args, model.handle, prompt, stage, result)) {
      return false;
    }
  }
  return true;
}

bool RunReference(const Arguments &args, const char *adapter, Stage *stage, Result *result) {
  Model model(result);
  std::string prompt;
  if (!Initialize(args, &model, result) || !RenderPrompt(model.handle, args.prompt, &prompt, result)) {
    return false;
  }
  if (adapter != nullptr) {
    const auto status = MSLLMSetLora(model.handle, adapter);
    stage->status = status;
    if (!CheckStatus(status, "MSLLMSetLora reference", result)) {
      return false;
    }
  }
  return Generate(model.handle, prompt, stage, result);
}

void PrintJsonString(const std::string &text) {
  constexpr char kHex[] = "0123456789abcdef";
  std::cout << '"';
  for (unsigned char ch : text) {
    if (ch == '"' || ch == '\\') {
      std::cout << '\\' << static_cast<char>(ch);
    } else if (ch < 0x20) {
      std::cout << "\\u00" << kHex[ch >> kNibbleShift] << kHex[ch & 0xf];
    } else {
      std::cout << static_cast<char>(ch);
    }
  }
  std::cout << '"';
}

struct Check {
  const char *name;
  bool passed;
};

std::array<Check, 8> Evaluate(const Result &result) {
  const auto &s = result.stages;
  const auto equal = [&s](size_t a, size_t b) {
    return s[a].status == kMSLLM_SUCCESS && s[b].status == kMSLLM_SUCCESS && s[a].generated == s[b].generated;
  };
  const bool changed = s[0].status == kMSLLM_SUCCESS && s[1].status == kMSLLM_SUCCESS &&
                       s[2].status == kMSLLM_SUCCESS && s[1].generated != s[0].generated &&
                       s[2].generated != s[0].generated && s[1].generated != s[2].generated;
  const bool multiple = std::all_of(
    s.begin(), s.end(), [](const Stage &stage) { return stage.status == kMSLLM_SUCCESS && stage.token_count > 1; });
  return {{{"a_matches_reference", equal(1, 6)},
           {"b_matches_reference", equal(2, 7)},
           {"a_again_matches_reference", equal(3, 6)},
           {"reset_matches_baseline", equal(4, 0)},
           {"reset_again_matches_baseline", equal(5, 0)},
           {"zero_matches_baseline", equal(8, 0)},
           {"adapters_change_output", changed},
           {"multiple_tokens", multiple}}};
}

int PrintResult(Result *result) {
  const auto checks = Evaluate(*result);
  const bool passed = std::all_of(checks.begin(), checks.end(), [](const Check &check) { return check.passed; });
  if (result->error.empty() && (!passed || result->cleanup_status != kMSLLM_SUCCESS)) {
    result->error = "LoRA invariant or model destruction failed";
  }
  const int status = result->error.empty() ? 0 : 1;
  std::cout << "\nLORA_ST_RESULT {\"status\":" << status << ",\"error\":";
  PrintJsonString(result->error);
  std::cout << ",\"cleanup_status\":" << result->cleanup_status << ",\"stages\":{";
  for (size_t i = 0; i < result->stages.size(); ++i) {
    const auto &stage = result->stages[i];
    std::cout << (i == 0 ? "" : ",");
    PrintJsonString(kStageNames[i]);
    std::cout << ":{\"status\":" << stage.status << ",\"generated\":";
    PrintJsonString(stage.generated);
    std::cout << ",\"token_count\":" << stage.token_count << ",\"finish_reason\":" << stage.finish_reason << '}';
  }
  std::cout << "},\"checks\":{";
  for (size_t i = 0; i < checks.size(); ++i) {
    std::cout << (i == 0 ? "" : ",");
    PrintJsonString(checks[i].name);
    std::cout << ':' << (checks[i].passed ? "true" : "false");
  }
  std::cout << "}}" << std::endl;
  return status;
}
}  // namespace

int main(int argc, char **argv) {
  Arguments args;
  Result result;
  if (!ParseArguments(argc, argv, &args)) {
    result.error = "Usage: lora_runner base.msl task_a.msl task_b.msl prompt max_tokens (2..4096)";
    return PrintResult(&result);
  }
  if (!CheckBuildRejectsAdapter(args, &result) || !RunShared(args, &result) || !RunTokenBoundaries(args, &result)) {
    return PrintResult(&result);
  }
  const std::array<const char *, 3> adapters = {args.adapter_a, args.adapter_b, nullptr};
  for (size_t i = 0; i < adapters.size(); ++i) {
    if (!RunReference(args, adapters[i], &result.stages[kReferenceStageBase + i], &result)) {
      return PrintResult(&result);
    }
  }
  return PrintResult(&result);
}
