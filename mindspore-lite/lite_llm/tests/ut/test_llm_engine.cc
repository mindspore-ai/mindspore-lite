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
 * @file test_llm_engine.cpp
 * @brief Seam ② — Public C API driven by an injected FakeBackend + a
 * runtime-generated model fixture (no committed test data files, no NPU).
 *
 * The FakeBackend substitutes the NNRT/NPU hardware boundary so the C API
 * state machine (BuildModel → Generate/StreamGenerate → Destroy) runs on an
 * x86 host. All fixture bytes (manifest.json, vocab.bin, dummy assets) are
 * written into a tempdir at test setup by llm_test_fixture.h.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <type_traits>
#include <chrono>
#include <fstream>
#include <filesystem>  // NOLINT(build/c++17)
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include "backend/common/backend_factory.h"
#include "llm/llm.h"
#include "llm/embed.h"
#include "llm/llm_types.h"
#include "pipeline/engine_internal.h"
#include "tokenizer/tokenizer.h"

#include "ut/fake_backend.h"
#include "ut/llm_test_fixture.h"

namespace {

/// Build a model with an injectable FakeBackend; returns the raw backend
/// pointer so tests can script it.
struct TestModel {
  mslite_llm_test::FakeBackend *backend = nullptr;
  MSLLMModelHandle handle = nullptr;

  ~TestModel() {
    if (handle != nullptr) MSLLMDestroyModel(&handle);
  }
};

TestModel BuildTestModel(int32_t npu_max_length = 64) {
  TestModel tm;
  mslite_llm::SetBackendFactory([&tm] {
    auto *b = new mslite_llm_test::FakeBackend();
    tm.backend = b;
    return std::unique_ptr<mslite_llm::Backend>(b);
  });
  auto fixture = mslite_llm_test::WriteMinimalModelDir(npu_max_length);
  tm.handle = MSLLMCreateModel();
  MSLLMBuildModel(tm.handle, fixture.dir.c_str());
  mslite_llm::SetBackendFactory(nullptr);
  // Note: fixture's tempdir is removed when it goes out of scope; the model
  // has already loaded its resources into memory by now.
  return tm;
}

// ─── BuildModel with injected backend ────────────────────────────────────────

TEST(BuildModel, SucceedsWithInjectedFakeBackend) {
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });

  auto fixture = mslite_llm_test::WriteMinimalModelDir();
  ASSERT_FALSE(fixture.dir.empty());

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_SUCCESS);
  MSLLMDestroyModel(&h);

  mslite_llm::SetBackendFactory(nullptr);
}

TEST(BuildModel, SecondBuildReturnsNotSupported) {
  mslite_llm_test::FakeBackend *raw = nullptr;
  mslite_llm::SetBackendFactory([&raw] {
    auto *b = new mslite_llm_test::FakeBackend();
    raw = b;
    return std::unique_ptr<mslite_llm::Backend>(b);
  });

  auto fixture = mslite_llm_test::WriteMinimalModelDir();
  ASSERT_FALSE(fixture.dir.empty());

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  ASSERT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_SUCCESS);
  // Re-compile in READY state is rejected (#20).
  EXPECT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  MSLLMDestroyModel(&h);

  mslite_llm::SetBackendFactory(nullptr);
}

TEST(BuildModel, NullHandleReturnsInvalidArgs) {
  EXPECT_EQ(MSLLMBuildModel(nullptr, "/tmp/x"), kMSLLM_ERROR_INVALID_ARGS);
}

TEST(BuildModel, NullPathReturnsInvalidArgs) {
  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(MSLLMBuildModel(h, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  MSLLMDestroyModel(&h);
}

TEST(BuildModel, EmptyPathReturnsInvalidArgs) {
  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(MSLLMBuildModel(h, ""), kMSLLM_ERROR_INVALID_ARGS);
  MSLLMDestroyModel(&h);
}

TEST(BuildModel, NonexistentPathReturnsInvalidArgs) {
  const auto missing_path =
    std::filesystem::temp_directory_path() /
    ("mslite_llm_missing_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  ASSERT_FALSE(std::filesystem::exists(missing_path));
  const auto missing_path_string = missing_path.string();

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(MSLLMBuildModel(h, missing_path_string.c_str()), kMSLLM_ERROR_INVALID_ARGS);
  MSLLMDestroyModel(&h);
}

TEST(LLMApi, PublicStatusValuesKeepAbortDistinctFromLoraMismatch) {
  EXPECT_EQ(static_cast<int>(kMSLLM_ERROR_ABORTED), 11);
  EXPECT_EQ(static_cast<int>(kMSLLM_ERROR_MISMATCHED_LORA), 12);
}

// ─── Destroy during generation (#16) ────────────────────────────────────────

TEST(LLMApi, DestroyDuringGeneratingReturnsBusy) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  ASSERT_NE(tm.backend, nullptr);

  std::vector<float> logits(8, 0.0f);
  logits[3] = 1.0f;  // argmax → token id 3
  tm.backend->QueueLogits(logits);
  tm.backend->BlockExecute();

  MSLLMStatus status = kMSLLM_SUCCESS;
  std::thread t([&tm, &status] {
    char text[16] = {};
    status = MSLLMGenerate(tm.handle, "a", text, sizeof(text));
  });

  const bool started = tm.backend->WaitForFirstExecute();
  if (started) {
    EXPECT_EQ(MSLLMDestroyModel(&tm.handle), kMSLLM_ERROR_BUSY);
    EXPECT_NE(tm.handle, nullptr);
    EXPECT_EQ(MSLLMAbort(tm.handle), kMSLLM_SUCCESS);
    EXPECT_EQ(MSLLMDestroyModel(&tm.handle), kMSLLM_ERROR_BUSY);
  }

  tm.backend->UnblockExecute();
  t.join();
  ASSERT_TRUE(started);
  EXPECT_EQ(status, kMSLLM_ERROR_ABORTED);

  // After the generation returns, Destroy succeeds.
  EXPECT_EQ(MSLLMDestroyModel(&tm.handle), kMSLLM_SUCCESS);
  EXPECT_EQ(tm.handle, nullptr);
}

// ─── Abort semantics (#13/#15) ─────────────────────────────────────────────

TEST(Abort, IdleAbortReturnsSuccess) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  // No generation in flight: Abort is a no-op but still succeeds.
  EXPECT_EQ(MSLLMAbort(tm.handle), kMSLLM_SUCCESS);
}

TEST(Abort, NullHandleReturnsInvalidArgs) { EXPECT_EQ(MSLLMAbort(nullptr), kMSLLM_ERROR_INVALID_ARGS); }

// ─── ApplyChatTemplate message validation (#10) ────────────────────────────

TEST(ApplyChatTemplate, NullContentReturnsInvalidArgs) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);

  MSLLMChatMessage msgs[] = {{MSLLM_ROLE_USER, nullptr}};
  char buf[256];
  EXPECT_EQ(MSLLMApplyChatTemplate(tm.handle, msgs, 1, buf, sizeof(buf)), kMSLLM_ERROR_INVALID_ARGS);
}

TEST(ApplyChatTemplate, InvalidRoleReturnsInvalidArgs) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  for (int role : {3, 99}) {
    for (int position : {0, 1}) {
      MSLLMChatMessage msgs[] = {{MSLLM_ROLE_USER, "hello"}, {MSLLM_ROLE_ASSISTANT, "reply"}};
      msgs[position].role = static_cast<MSLLMRole>(role);
      std::vector<char> buf(256, 'x');
      const auto original = buf;
      EXPECT_EQ(MSLLMApplyChatTemplate(tm.handle, msgs, 2, buf.data(), static_cast<int>(buf.size())),
                kMSLLM_ERROR_INVALID_ARGS);
      EXPECT_EQ(buf, original);
    }
  }
}

TEST(ApplyChatTemplate, AllLegalRolesRenderSuccessfully) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  MSLLMChatMessage msgs[] = {
    {MSLLM_ROLE_SYSTEM, "system content"},
    {MSLLM_ROLE_USER, "user content"},
    {MSLLM_ROLE_ASSISTANT, "assistant content"},
  };
  char buf[256] = {};
  EXPECT_EQ(MSLLMApplyChatTemplate(tm.handle, msgs, 3, buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "system:system contentuser:user contentassistant:assistant content\n");
}

TEST(ApplyChatTemplate, EmptyContentAccepted) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);

  MSLLMChatMessage msgs[] = {{MSLLM_ROLE_USER, ""}};
  char buf[256];
  // Empty content is legal (#10); the fixture package carries a minimal chat
  // template, so the render succeeds and emits "role:content\n".
  EXPECT_EQ(MSLLMApplyChatTemplate(tm.handle, msgs, 1, buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "user:\n");
}

TEST(ApplyChatTemplate, SmallBufferReturnsBufferTooSmall) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);

  MSLLMChatMessage msgs[] = {{MSLLM_ROLE_USER, "hello world"}};
  char tiny[4] = {};  // rendered "user:hello world\n" (17 bytes) does not fit
  EXPECT_EQ(MSLLMApplyChatTemplate(tm.handle, msgs, 1, tiny, sizeof(tiny)), kMSLLM_ERROR_BUFFER_TOO_SMALL);
}

TEST(ApplyChatTemplate, LastMessageAssistantAccepted) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);

  // #9: a conversation whose last message is an assistant turn is legal; the
  // template renders it verbatim (model decides how to continue).
  MSLLMChatMessage msgs[] = {{MSLLM_ROLE_USER, "hi"}, {MSLLM_ROLE_ASSISTANT, "hello!"}};
  char buf[256];
  EXPECT_EQ(MSLLMApplyChatTemplate(tm.handle, msgs, 2, buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "user:hiassistant:hello!\n");
}

TEST(ApplyChatTemplate, AddGenerationPromptControlsSuffix) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);

  MSLLMChatMessage msgs[] = {{MSLLM_ROLE_USER, "hi"}};
  char buf[256] = {};
  EXPECT_EQ(MSLLMApplyChatTemplate(tm.handle, msgs, 1, buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "user:hi\n");

  MSLLMGenerationConfig cfg = {};
  cfg.add_generation_prompt = true;
  ASSERT_EQ(MSLLMSetGenerationConfig(tm.handle, cfg), kMSLLM_SUCCESS);
  MSLLMGenerationConfig out = {};
  ASSERT_EQ(MSLLMGetGenerationConfig(tm.handle, &out), kMSLLM_SUCCESS);
  EXPECT_TRUE(out.add_generation_prompt);

  EXPECT_EQ(MSLLMApplyChatTemplate(tm.handle, msgs, 1, buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "user:hi\nassistant:");

  cfg.add_generation_prompt = false;
  ASSERT_EQ(MSLLMSetGenerationConfig(tm.handle, cfg), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMApplyChatTemplate(tm.handle, msgs, 1, buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "user:hi\n");
}

// ─── Generation semantics (#3/#14) ────────────────────────────────────────

struct StreamResult {
  std::vector<std::string> tokens;
  MSLLMFinishReason reason = kMSLLM_RUNNING;
  int callback_calls = 0;
};

void CollectTokens(const char *token, MSLLMFinishReason reason, void *data) {
  auto *r = static_cast<StreamResult *>(data);
  ++r->callback_calls;
  if (token != nullptr) {
    r->tokens.emplace_back(token);
  }
  if (reason != kMSLLM_RUNNING) {
    r->reason = reason;
  }
}

constexpr int kNonEosTokenId = 3;  // 'a': argmax token that never hits EOS

// Scripted logits of vocab_size 8 with argmax at `token_id`.
std::vector<float> LogitsFor(int token_id) {
  constexpr size_t kFixtureVocabSize = 8;  // must match llm_test_fixture.h vocab_size
  std::vector<float> logits(kFixtureVocabSize, 0.0f);
  logits[token_id] = 1.0f;
  return logits;
}

void SetConfig(MSLLMModelHandle h, int32_t max_new_tokens) {
  MSLLMGenerationConfig cfg = {};
  cfg.max_new_tokens = max_new_tokens;
  cfg.do_sample = false;
  cfg.temperature = 1.0f;
  cfg.top_k = 1;
  cfg.top_p = 1.0f;
  cfg.repetition_penalty = 1.0f;
  ASSERT_EQ(MSLLMSetGenerationConfig(h, cfg), kMSLLM_SUCCESS);
}

// ─── BuildModel tokenizer async load paths ──────────────────────────────────

TEST(BuildModel, CorruptVocabFailsBuild) {
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });

  auto fixture = mslite_llm_test::WriteMinimalModelDir();
  ASSERT_FALSE(fixture.dir.empty());
  auto corrupt = mslite_llm_test::BuildMinimalVocabBin();
  for (size_t i = 0; i < 4; ++i) {
    corrupt[i] = 0xff;  // break the magic
  }
  ASSERT_TRUE(mslite_llm_test::WriteFile(fixture.dir + "/vocab.bin", corrupt.data(), corrupt.size()));

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  MSLLMDestroyModel(&h);

  mslite_llm::SetBackendFactory(nullptr);
}

TEST(BuildModel, MissingVocabFailsBuild) {
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });

  auto fixture = mslite_llm_test::WriteMinimalModelDir();
  ASSERT_FALSE(fixture.dir.empty());
  ::unlink((fixture.dir + "/vocab.bin").c_str());  // neither vocab.bin nor the tokenizer.model fallback exists

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  MSLLMDestroyModel(&h);

  mslite_llm::SetBackendFactory(nullptr);
}

TEST(BuildModel, ModelFailureJoinsTokenizerTask) {
  // InitBackend fails while the background tokenizer parse is in flight;
  // Build must still join the task before returning (a hang fails via ctest).
  mslite_llm::SetBackendFactory([] {
    auto *b = new mslite_llm_test::FakeBackend();
    b->ScriptInit(MSLLM_ERROR_INFERENCE);
    return std::unique_ptr<mslite_llm::Backend>(b);
  });

  auto fixture = mslite_llm_test::WriteMinimalModelDir();
  ASSERT_FALSE(fixture.dir.empty());

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(MSLLMDestroyModel(&h), kMSLLM_SUCCESS);

  mslite_llm::SetBackendFactory(nullptr);
}

TEST(BuildModel, RetryAfterFailedBuildSucceeds) {
  mslite_llm_test::FakeBackend *raw = nullptr;
  mslite_llm::SetBackendFactory([&raw] {
    auto *b = new mslite_llm_test::FakeBackend();
    raw = b;
    return std::unique_ptr<mslite_llm::Backend>(b);
  });

  auto fixture = mslite_llm_test::WriteMinimalModelDir();
  ASSERT_FALSE(fixture.dir.empty());

  auto corrupt = mslite_llm_test::BuildMinimalVocabBin();
  for (size_t i = 0; i < 4; ++i) {
    corrupt[i] = 0xff;
  }
  ASSERT_TRUE(mslite_llm_test::WriteFile(fixture.dir + "/vocab.bin", corrupt.data(), corrupt.size()));

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_ERROR_MODEL_LOAD);

  // The failed build consumed its async result and left the state re-buildable.
  auto good = mslite_llm_test::BuildMinimalVocabBin();
  ASSERT_TRUE(mslite_llm_test::WriteFile(fixture.dir + "/vocab.bin", good.data(), good.size()));
  EXPECT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_SUCCESS);

  SetConfig(h, 4);
  raw->QueueLogits(LogitsFor(kNonEosTokenId));
  raw->QueueLogits(LogitsFor(mslite_llm_test::kEosTokenId));
  char buf[4096] = {};
  EXPECT_EQ(MSLLMGenerate(h, "a", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "a");
  MSLLMDestroyModel(&h);

  mslite_llm::SetBackendFactory(nullptr);
}

TEST(BuildModel, TwoHandlesConcurrentBuildUseOwnTokenizers) {
  // Each Build owns its background tokenizer result: two handles built
  // concurrently with distinguishable vocabularies must each end up with
  // their own tokenizer. A process-global result slot would let one build
  // silently grab the other's tokenizer (wrong-vocab encode/decode) while
  // the other build fails.
  std::vector<mslite_llm_test::FakeBackend *> backends;
  std::mutex backends_mu;
  mslite_llm::SetBackendFactory([&backends, &backends_mu] {
    auto *b = new mslite_llm_test::FakeBackend();
    {
      std::lock_guard<std::mutex> lock(backends_mu);
      backends.push_back(b);
    }
    return std::unique_ptr<mslite_llm::Backend>(b);
  });

  auto fixture_a = mslite_llm_test::WriteMinimalModelDir();
  auto fixture_b = mslite_llm_test::WriteMinimalModelDir();
  ASSERT_FALSE(fixture_a.dir.empty());
  ASSERT_FALSE(fixture_b.dir.empty());
  // Model B stores 'q' at id 4 where model A stores 'b'.
  const auto vocab_q = mslite_llm_test::BuildMinimalVocabBin(false, 'q');
  ASSERT_TRUE(mslite_llm_test::WriteFile(fixture_b.dir + "/vocab.bin", vocab_q.data(), vocab_q.size()));
  // Bulk embeddings widen the model-load window so both background tokenizer
  // parses are in flight together; the race is repeated for reliability.
  const std::vector<char> bulk(32 << 20, 0);
  ASSERT_TRUE(mslite_llm_test::WriteFile(fixture_a.dir + "/embedding.bin", bulk.data(), bulk.size()));
  ASSERT_TRUE(mslite_llm_test::WriteFile(fixture_b.dir + "/embedding.bin", bulk.data(), bulk.size()));

  for (int round = 0; round < 4; ++round) {
    SCOPED_TRACE("round " + std::to_string(round));
    backends.clear();  // previous round's instances were deleted by Destroy

    auto *ha = MSLLMCreateModel();
    auto *hb = MSLLMCreateModel();
    ASSERT_NE(ha, nullptr);
    ASSERT_NE(hb, nullptr);

    std::atomic<int> at_start{0};
    auto build = [&at_start](MSLLMModelHandle h, const std::string &dir) {
      ++at_start;
      while (at_start.load() < 2) {
        std::this_thread::yield();
      }
      return MSLLMBuildModel(h, dir.c_str());
    };
    MSLLMStatus status_a = kMSLLM_ERROR_INFERENCE;
    MSLLMStatus status_b = kMSLLM_ERROR_INFERENCE;
    std::thread thread_a([&status_a, &build, ha, &fixture_a] { status_a = build(ha, fixture_a.dir); });
    std::thread thread_b([&status_b, &build, hb, &fixture_b] { status_b = build(hb, fixture_b.dir); });
    thread_a.join();
    thread_b.join();
    ASSERT_EQ(status_a, kMSLLM_SUCCESS);
    ASSERT_EQ(status_b, kMSLLM_SUCCESS);

    for (auto *b : backends) {
      b->QueueLogits(LogitsFor(4));  // id 4 decodes to 'b' (A) vs 'q' (B)
      b->QueueLogits(LogitsFor(mslite_llm_test::kEosTokenId));
    }
    SetConfig(ha, 4);
    SetConfig(hb, 4);
    char buf_a[4096] = {};
    char buf_b[4096] = {};
    EXPECT_EQ(MSLLMGenerate(ha, "a", buf_a, sizeof(buf_a)), kMSLLM_SUCCESS);
    EXPECT_EQ(MSLLMGenerate(hb, "a", buf_b, sizeof(buf_b)), kMSLLM_SUCCESS);
    EXPECT_STREQ(buf_a, "b") << "handle A ended up with B's tokenizer";
    EXPECT_STREQ(buf_b, "q") << "handle B ended up with A's tokenizer";

    ASSERT_EQ(MSLLMDestroyModel(&ha), kMSLLM_SUCCESS);
    ASSERT_EQ(MSLLMDestroyModel(&hb), kMSLLM_SUCCESS);
  }

  mslite_llm::SetBackendFactory(nullptr);
}

TEST(BackendSampling, UsesInGraphTokenId) {
  // The manifest carries npu.backend_sampling=true and the scripted outputs
  // carry next_token_id directly: the generation loop must consume the
  // in-graph token instead of host argmax over the logits (which point at a
  // different token).
  mslite_llm_test::FakeBackend *raw = nullptr;
  mslite_llm::SetBackendFactory([&raw] {
    auto *b = new mslite_llm_test::FakeBackend();
    raw = b;
    return std::unique_ptr<mslite_llm::Backend>(b);
  });

  constexpr bool kBackendSampling = true;
  auto fixture = mslite_llm_test::WriteMinimalModelDir(64, kBackendSampling);
  ASSERT_FALSE(fixture.dir.empty());

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  ASSERT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_SUCCESS);

  SetConfig(h, 4);
  raw->QueueNextToken(LogitsFor(5), kNonEosTokenId);
  raw->QueueNextToken(LogitsFor(5), mslite_llm_test::kEosTokenId);
  char buf[4096] = {};
  EXPECT_EQ(MSLLMGenerate(h, "a", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "a");
  MSLLMDestroyModel(&h);

  mslite_llm::SetBackendFactory(nullptr);
}

TEST(BackendSampling, GatesFilterKnobsByHostStrategy) {
  // The in-graph sampler picks its filter by value (top_k > 0 first), so the
  // pipeline must zero the knob the host strategy did not select — otherwise
  // a TEMPERATURE/TOP_P config carrying a leftover top_k would run topK
  // in-graph while the CPU path runs nucleus.
  mslite_llm_test::FakeBackend *raw = nullptr;
  mslite_llm::SetBackendFactory([&raw] {
    auto *b = new mslite_llm_test::FakeBackend();
    raw = b;
    return std::unique_ptr<mslite_llm::Backend>(b);
  });

  constexpr bool kBackendSampling = true;
  auto fixture = mslite_llm_test::WriteMinimalModelDir(64, kBackendSampling);
  ASSERT_FALSE(fixture.dir.empty());

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  ASSERT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_SUCCESS);

  auto set_sampling_config = [h](float temperature, int32_t top_k, float top_p) {
    MSLLMGenerationConfig cfg = {};
    cfg.max_new_tokens = 2;
    cfg.do_sample = true;
    cfg.temperature = temperature;
    cfg.top_k = top_k;
    cfg.top_p = top_p;
    cfg.repetition_penalty = 1.0f;
    ASSERT_EQ(MSLLMSetGenerationConfig(h, cfg), kMSLLM_SUCCESS);
  };

  // TOP_P strategy (top_k=0): top_p passes through, top_k stays 0.
  set_sampling_config(0.8f, 0, 0.9f);
  raw->QueueNextToken(LogitsFor(5), mslite_llm_test::kEosTokenId);
  char buf[256] = {};
  ASSERT_EQ(MSLLMGenerate(h, "a", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_EQ(raw->last_sampling().do_sample, 1);
  EXPECT_EQ(raw->last_sampling().top_k, 0);
  EXPECT_FLOAT_EQ(raw->last_sampling().top_p, 0.9f);
  EXPECT_GT(raw->last_sampling().random, 0.0f);
  EXPECT_LT(raw->last_sampling().random, 1.0f);

  // top_p = 1.0 is "disabled" per the API contract: the strategy stays
  // TEMPERATURE and the graph must receive 0.0, or the kernel would run the
  // nucleus branch (full-vocab sort) with no filtering effect.
  set_sampling_config(0.8f, 0, 1.0f);
  raw->QueueNextToken(LogitsFor(5), mslite_llm_test::kEosTokenId);
  ASSERT_EQ(MSLLMGenerate(h, "a", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_FLOAT_EQ(raw->last_sampling().top_p, 0.0f);

  // TOP_K strategy (both knobs set, top_k wins): top_p must be zeroed.
  set_sampling_config(0.8f, 5, 0.8f);
  raw->QueueNextToken(LogitsFor(5), mslite_llm_test::kEosTokenId);
  ASSERT_EQ(MSLLMGenerate(h, "a", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_EQ(raw->last_sampling().top_k, 5);
  EXPECT_FLOAT_EQ(raw->last_sampling().top_p, 0.0f);

  // Greedy (do_sample=false forces temperature 0): the knob transport stays
  // consistent (do_sample=0, no random consumed beyond this check).
  MSLLMGenerationConfig cfg = {};
  cfg.max_new_tokens = 2;
  cfg.do_sample = false;
  cfg.temperature = 1.0f;
  cfg.top_k = 1;
  cfg.top_p = 1.0f;
  cfg.repetition_penalty = 1.0f;
  ASSERT_EQ(MSLLMSetGenerationConfig(h, cfg), kMSLLM_SUCCESS);
  raw->QueueNextToken(LogitsFor(5), mslite_llm_test::kEosTokenId);
  ASSERT_EQ(MSLLMGenerate(h, "a", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_EQ(raw->last_sampling().do_sample, 0);

  MSLLMDestroyModel(&h);
  mslite_llm::SetBackendFactory(nullptr);
}

TEST(Generate, SameSeedReproducesStochasticTokens) {
  // Host-side stochastic path: re-setting the same seed before each
  // generation reseeds the shared mt19937, so two runs over the same
  // scripted logits must produce identical token sequences.
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);

  auto run = [&tm](int32_t seed, char *buf, size_t len) {
    MSLLMGenerationConfig cfg = {};
    cfg.max_new_tokens = 6;
    cfg.do_sample = true;
    cfg.temperature = 1.0f;
    cfg.top_k = 0;
    cfg.top_p = 0.0f;
    cfg.repetition_penalty = 1.0f;
    cfg.seed = seed;
    ASSERT_EQ(MSLLMSetGenerationConfig(tm.handle, cfg), kMSLLM_SUCCESS);
    // Wide, nearly flat distribution: the tempered draw genuinely depends on
    // the random value (argmax alone would not exercise the stream). EOS (2)
    // is suppressed so the seeded draw cannot end the generation at once.
    std::vector<float> logits(8, 0.0f);
    logits[2] = -10.0f;
    logits[3] = 0.6f;
    logits[4] = 0.55f;
    logits[5] = 0.5f;
    tm.backend->QueueLogits(logits);
    tm.backend->QueueLogits(logits);
    ASSERT_EQ(MSLLMGenerate(tm.handle, "a", buf, static_cast<uint32_t>(len)), kMSLLM_SUCCESS);
  };

  char first[256] = {};
  char second[256] = {};
  run(7, first, sizeof(first));
  run(7, second, sizeof(second));
  EXPECT_STRNE(first, "");  // sanity: something was generated
  EXPECT_STREQ(first, second);
}

TEST(GenerateConfig, RejectsNegativeSeed) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  MSLLMGenerationConfig cfg = {};
  cfg.max_new_tokens = 2;
  cfg.do_sample = true;
  cfg.temperature = 1.0f;
  cfg.seed = -1;
  EXPECT_EQ(MSLLMSetGenerationConfig(tm.handle, cfg), kMSLLM_ERROR_INVALID_ARGS);
}

TEST(GenerateConfig, RejectsOutOfRangeSamplingParams) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  const auto reject = [&tm](float temperature, int32_t top_k, float top_p) {
    MSLLMGenerationConfig cfg = {};
    cfg.max_new_tokens = 2;
    cfg.do_sample = true;
    cfg.temperature = temperature;
    cfg.top_k = top_k;
    cfg.top_p = top_p;
    EXPECT_EQ(MSLLMSetGenerationConfig(tm.handle, cfg), kMSLLM_ERROR_INVALID_ARGS);
  };
  reject(2.5f, 1, 1.0f);   // temperature above [0, 2]
  reject(-0.5f, 1, 1.0f);  // negative temperature
  reject(1.0f, -1, 1.0f);  // top_k < 0
  reject(1.0f, 1, 1.5f);   // top_p above [0, 1]
  reject(1.0f, 1, -0.1f);  // top_p < 0
  // Greedy (do_sample=false) never consumes these knobs, so out-of-range
  // values are not validated then (whitelist principle).
  MSLLMGenerationConfig greedy = {};
  greedy.max_new_tokens = 2;
  greedy.do_sample = false;
  greedy.temperature = 99.0f;
  greedy.top_k = -5;
  greedy.top_p = 7.0f;
  EXPECT_EQ(MSLLMSetGenerationConfig(tm.handle, greedy), kMSLLM_SUCCESS);
}

TEST(GenerateConfig, RejectsNegativeRepetitionPenalty) {
  // repetition_penalty applies to greedy AND sampling, so negatives are
  // rejected in both modes; 0 stays valid (falls back to the 1.0 default).
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  for (bool do_sample : {false, true}) {
    MSLLMGenerationConfig cfg = {};
    cfg.max_new_tokens = 2;
    cfg.do_sample = do_sample;
    cfg.temperature = 1.0f;
    cfg.repetition_penalty = -0.5f;
    EXPECT_EQ(MSLLMSetGenerationConfig(tm.handle, cfg), kMSLLM_ERROR_INVALID_ARGS);
  }
  MSLLMGenerationConfig zero = {};
  zero.max_new_tokens = 2;
  zero.repetition_penalty = 0.0f;
  EXPECT_EQ(MSLLMSetGenerationConfig(tm.handle, zero), kMSLLM_SUCCESS);
}

TEST(Generate, EmptyPromptStartsFromBos) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  ASSERT_NE(tm.backend, nullptr);
  SetConfig(tm.handle, 4);
  tm.backend->QueueLogits(LogitsFor(3));
  tm.backend->QueueLogits(LogitsFor(2));

  char buf[4096] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, nullptr, buf, sizeof(buf)), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(tm.backend->execute_calls(), 0);
  EXPECT_EQ(MSLLMGenerate(tm.handle, "", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "a");
  EXPECT_EQ(tm.backend->execute_calls(), 2);
}

TEST(StreamGenerate, EmptyPromptStartsFromBos) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  ASSERT_NE(tm.backend, nullptr);
  SetConfig(tm.handle, 4);
  tm.backend->QueueLogits(LogitsFor(3));
  tm.backend->QueueLogits(LogitsFor(2));

  StreamResult result;
  EXPECT_EQ(MSLLMStreamGenerate(tm.handle, nullptr, CollectTokens, &result), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(result.callback_calls, 0);
  EXPECT_EQ(MSLLMStreamGenerate(tm.handle, "", CollectTokens, &result), kMSLLM_SUCCESS);
  EXPECT_EQ(result.tokens, (std::vector<std::string>{"a"}));
  EXPECT_EQ(result.reason, kMSLLM_FINISHED_BY_EOS);
  EXPECT_EQ(result.callback_calls, 2);
  EXPECT_EQ(tm.backend->execute_calls(), 2);
}

TEST(Generate, StopsAtEos) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 0);

  tm.backend->QueueLogits(LogitsFor(3));  // prefill → 'a'
  tm.backend->QueueLogits(LogitsFor(2));  // decode → EOS

  char buf[256] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, "a", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "a");
}

TEST(Generate, SamplesBorrowedLogitsViewBeforeNextForward) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 0);

  tm.backend->QueueLogitsView(LogitsFor(3));  // prefill → 'a'
  tm.backend->QueueLogitsView(LogitsFor(2));  // decode → EOS

  char buf[256] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, "a", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "a");
}

TEST(Generate, PromptOverflowReturnsContextOverflow) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 0);

  // Fixture max_position_embeddings is 64, so 64 'a' tokens exactly fill the window.
  std::string prompt(64, 'a');
  char buf[256] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, prompt.c_str(), buf, sizeof(buf)), kMSLLM_ERROR_CONTEXT_OVERFLOW);
}

TEST(Generate, PromptAtNpuLimitReturnsContextOverflowBeforePrefill) {
  // The model architecture supports 64 positions, but this exported NPU model
  // only has resources for 16. Byte-level BPE does not inject BOS, so 16 'a'
  // tokens fill the NPU context and leave no position for generation.
  constexpr int32_t npu_max_length = 16;
  auto tm = BuildTestModel(npu_max_length);
  ASSERT_NE(tm.handle, nullptr);
  ASSERT_NE(tm.backend, nullptr);

  // Emulate the real NNRT failure if the pipeline incorrectly lets the
  // full-window prompt reach the first Prefill call.
  tm.backend->QueueError(MSLLM_ERROR_INFERENCE, 1);

  std::string prompt(16, 'a');
  char buf[256] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, prompt.c_str(), buf, sizeof(buf)), kMSLLM_ERROR_CONTEXT_OVERFLOW);
  EXPECT_EQ(tm.backend->execute_calls(), 0);
}

TEST(Generate, NpuContextLimitStopsDecodeWithNoExplicitOutputCap) {
  // The architecture supports 64 positions, while the exported NPU model and
  // its KV cache only support 16. An 8-token prompt therefore has room for
  // exactly 8 generated tokens when max_new_tokens=0.
  constexpr int32_t npu_max_length = 16;
  auto tm = BuildTestModel(npu_max_length);
  ASSERT_NE(tm.handle, nullptr);
  ASSERT_NE(tm.backend, nullptr);
  SetConfig(tm.handle, 0);

  tm.backend->QueueLogits(LogitsFor(3));  // never EOS
  // With the old architecture-only limit, execution continued past the NPU
  // boundary: call 9 filled history to 16 and call 10 failed in Decode.
  tm.backend->QueueError(MSLLM_ERROR_INFERENCE, 10);

  std::string prompt(8, 'a');
  char buf[256] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, prompt.c_str(), buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "aaaaaaaa");
  EXPECT_EQ(tm.backend->execute_calls(), 8);
}

TEST(Generate, BufferTooSmallReturnsError) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 5);  // 5 'a' tokens → "aaaaa\0" = 6 bytes

  tm.backend->QueueLogits(LogitsFor(3));  // never EOS

  char buf[3] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, "a", buf, sizeof(buf)), kMSLLM_ERROR_BUFFER_TOO_SMALL);
  // Nothing written on overflow (#1): buffer unchanged.
  EXPECT_EQ(buf[0], '\0');
}

TEST(Generate, DoSampleFalseIgnoresSamplingParams) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);

  // do_sample=false with non-default sampling params: greedy (argmax) still
  // wins (#5), sampling params are silently ignored.
  MSLLMGenerationConfig cfg = {};
  cfg.max_new_tokens = 3;
  cfg.do_sample = false;
  cfg.temperature = 1.5f;
  cfg.top_k = 4;
  cfg.top_p = 0.5f;
  cfg.repetition_penalty = 1.0f;
  ASSERT_EQ(MSLLMSetGenerationConfig(tm.handle, cfg), kMSLLM_SUCCESS);

  tm.backend->QueueLogits(LogitsFor(3));  // argmax = 3

  char buf[256] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, "a", buf, sizeof(buf)), kMSLLM_SUCCESS);
  EXPECT_STREQ(buf, "aaa");  // deterministic argmax, not sampled
}

TEST(StreamGenerate, EosFinishReason) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 0);

  tm.backend->QueueLogits(LogitsFor(3));  // prefill → 'a'
  tm.backend->QueueLogits(LogitsFor(2));  // decode → EOS

  StreamResult r;
  EXPECT_EQ(MSLLMStreamGenerate(tm.handle, "a", CollectTokens, &r), kMSLLM_SUCCESS);
  ASSERT_EQ(r.tokens.size(), 1u);
  EXPECT_EQ(r.tokens[0], "a");
  EXPECT_EQ(r.reason, kMSLLM_FINISHED_BY_EOS);
}

TEST(StreamGenerate, PromptAtNpuLimitReturnsContextOverflowWithoutCallback) {
  constexpr int32_t npu_max_length = 16;
  auto tm = BuildTestModel(npu_max_length);
  ASSERT_NE(tm.handle, nullptr);
  ASSERT_NE(tm.backend, nullptr);

  // The current bug reaches Prefill and turns this failure into INFERENCE.
  // The fixed pipeline must reject the prompt before this scripted call.
  tm.backend->QueueError(MSLLM_ERROR_INFERENCE, 1);

  std::string prompt(16, 'a');  // Fills the NPU context, leaving no output position.
  StreamResult r;
  EXPECT_EQ(MSLLMStreamGenerate(tm.handle, prompt.c_str(), CollectTokens, &r), kMSLLM_ERROR_CONTEXT_OVERFLOW);
  EXPECT_EQ(tm.backend->execute_calls(), 0);
  EXPECT_EQ(r.callback_calls, 0);
  EXPECT_TRUE(r.tokens.empty());
  EXPECT_EQ(r.reason, kMSLLM_RUNNING);
}

TEST(StreamGenerate, MaxOutputLengthFinishReason) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 2);

  tm.backend->QueueLogits(LogitsFor(3));  // never EOS

  StreamResult r;
  EXPECT_EQ(MSLLMStreamGenerate(tm.handle, "a", CollectTokens, &r), kMSLLM_SUCCESS);
  EXPECT_EQ(r.tokens.size(), 2u);
  EXPECT_EQ(r.reason, kMSLLM_FINISHED_BY_MAX_OUTPUT_LENGTH);
}

TEST(StreamGenerate, MaxContextLengthFinishReason) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 0);  // no output cap

  tm.backend->QueueLogits(LogitsFor(3));  // never EOS

  StreamResult r;
  EXPECT_EQ(MSLLMStreamGenerate(tm.handle, "a", CollectTokens, &r), kMSLLM_SUCCESS);
  // Byte-level BPE does not inject BOS: prompt = 'a' = 1 token, so a
  // 64-token context window has room for 63 generated tokens.
  EXPECT_EQ(r.tokens.size(), 63u);
  EXPECT_EQ(r.reason, kMSLLM_FINISHED_BY_MAX_CONTEXT_LENGTH);
}

TEST(StreamGenerate, NpuContextLimitStopsDecodeBeforeLargeOutputCap) {
  constexpr int32_t npu_max_length = 16;
  auto tm = BuildTestModel(npu_max_length);
  ASSERT_NE(tm.handle, nullptr);
  ASSERT_NE(tm.backend, nullptr);
  SetConfig(tm.handle, 10000);  // Explicit output cap is larger than the NPU context.

  tm.backend->QueueLogits(LogitsFor(3));  // never EOS
  // Reproduce the real NNRT boundary failure if generation incorrectly uses
  // architecture.max_position_embeddings (64) instead of npu.max_length (16).
  tm.backend->QueueError(MSLLM_ERROR_INFERENCE, 10);

  std::string prompt(8, 'a');
  StreamResult r;
  EXPECT_EQ(MSLLMStreamGenerate(tm.handle, prompt.c_str(), CollectTokens, &r), kMSLLM_SUCCESS);
  EXPECT_EQ(r.tokens.size(), 8u);
  EXPECT_EQ(r.reason, kMSLLM_FINISHED_BY_MAX_CONTEXT_LENGTH);
  EXPECT_EQ(tm.backend->execute_calls(), 8);
}

TEST(Generate, AbortReturnsPartialTextAndAllowsNextGeneration) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 3);
  tm.backend->QueueLogits(LogitsFor(3));  // Repeat 'a'.
  tm.backend->BlockExecute();

  char partial[16];
  std::fill_n(partial, sizeof(partial), 'Z');
  MSLLMStatus status = kMSLLM_SUCCESS;
  std::thread worker([&tm, &partial, &status] { status = MSLLMGenerate(tm.handle, "a", partial, sizeof(partial)); });
  const bool started = tm.backend->WaitForFirstExecute();
  if (started) {
    EXPECT_EQ(MSLLMAbort(tm.handle), kMSLLM_SUCCESS);
    char competing[16] = {};
    EXPECT_EQ(MSLLMGenerate(tm.handle, "a", competing, sizeof(competing)), kMSLLM_ERROR_BUSY);
  }
  tm.backend->UnblockExecute();
  worker.join();

  ASSERT_TRUE(started);
  EXPECT_EQ(status, kMSLLM_ERROR_ABORTED);
  ASSERT_EQ(partial[1], '\0');
  EXPECT_STREQ(partial, "a");
  EXPECT_EQ(tm.backend->execute_calls(), 1);

  char complete[16] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, "a", complete, sizeof(complete)), kMSLLM_SUCCESS);
  EXPECT_STREQ(complete, "aaa");
}

TEST(Generate, AbortBeforePrefillReturnsEmptyCancelledWithoutBackendExecute) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 3);
  tm.backend->QueueLogits(LogitsFor(3));  // Repeat 'a'.
  tm.backend->BlockReset();

  char partial[16];
  std::fill_n(partial, sizeof(partial), 'Z');
  MSLLMStatus status = kMSLLM_SUCCESS;
  std::thread worker([&tm, &partial, &status] { status = MSLLMGenerate(tm.handle, "a", partial, sizeof(partial)); });
  const bool reset_started = tm.backend->WaitForReset();
  if (reset_started) {
    EXPECT_EQ(MSLLMAbort(tm.handle), kMSLLM_SUCCESS);
  }
  tm.backend->UnblockReset();
  worker.join();

  ASSERT_TRUE(reset_started);
  EXPECT_EQ(status, kMSLLM_ERROR_ABORTED);
  ASSERT_EQ(partial[0], '\0');
  EXPECT_STREQ(partial, "");
  EXPECT_EQ(tm.backend->execute_calls(), 0);

  char complete[16] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, "a", complete, sizeof(complete)), kMSLLM_SUCCESS);
  EXPECT_STREQ(complete, "aaa");
}

TEST(Generate, AbortWithSmallBufferReturnsBufferTooSmallAndAllowsNextGeneration) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 3);
  tm.backend->QueueLogits(LogitsFor(3));  // Repeat 'a'.
  tm.backend->BlockExecute();

  char tiny[1] = {'X'};
  MSLLMStatus status = kMSLLM_SUCCESS;
  std::thread worker([&tm, &tiny, &status] { status = MSLLMGenerate(tm.handle, "a", tiny, sizeof(tiny)); });
  const bool started = tm.backend->WaitForFirstExecute();
  if (started) {
    EXPECT_EQ(MSLLMAbort(tm.handle), kMSLLM_SUCCESS);
  }
  tm.backend->UnblockExecute();
  worker.join();

  ASSERT_TRUE(started);
  EXPECT_EQ(status, kMSLLM_ERROR_BUFFER_TOO_SMALL);
  EXPECT_EQ(tiny[0], 'X');

  char complete[16] = {};
  EXPECT_EQ(MSLLMGenerate(tm.handle, "a", complete, sizeof(complete)), kMSLLM_SUCCESS);
  EXPECT_STREQ(complete, "aaa");
}

TEST(Generate, StaleAbortDoesNotCancelNextGeneration) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  ASSERT_NE(tm.backend, nullptr);
  SetConfig(tm.handle, 3);
  tm.backend->QueueLogits(LogitsFor(kNonEosTokenId));

  auto *engine = reinterpret_cast<mslite_llm::pipeline::InternalEngine *>(tm.handle);
  char output[16] = {};
  MSLLMStatus status = kMSLLM_ERROR_INTERNAL;
  auto generate = [&tm, &output, &status] { status = MSLLMGenerate(tm.handle, "a", output, sizeof(output)); };

  tm.backend->BlockExecute();
  std::thread first(generate);
  const bool first_started = tm.backend->WaitForFirstExecute();
  // Pause the cancellation request after observing the first generation.
  const auto observed_generation_id = engine->active_generation_id.load();
  tm.backend->UnblockExecute();
  first.join();
  ASSERT_TRUE(first_started);
  ASSERT_NE(observed_generation_id, 0u);
  ASSERT_EQ(status, kMSLLM_SUCCESS);

  output[0] = '\0';
  status = kMSLLM_ERROR_INTERNAL;
  tm.backend->BlockExecute();
  std::thread second(generate);
  const bool second_started = tm.backend->WaitForFirstExecute();
  if (second_started) {
    EXPECT_NE(engine->active_generation_id.load(), observed_generation_id);
    // Resume the lock-protected part of MSLLMAbort while the second run is active.
    engine->RequestGenerationAbort(observed_generation_id);
  }
  tm.backend->UnblockExecute();
  second.join();

  ASSERT_TRUE(second_started);
  EXPECT_EQ(status, kMSLLM_SUCCESS);
  EXPECT_STREQ(output, "aaa");
}

TEST(StreamGenerate, AbortBeforePrefillOnlyReportsStoppedByUser) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 3);
  tm.backend->QueueLogits(LogitsFor(3));
  tm.backend->BlockReset();

  StreamResult result;
  MSLLMStatus status = kMSLLM_ERROR_INTERNAL;
  std::thread worker([&tm, &result, &status] { status = MSLLMStreamGenerate(tm.handle, "a", CollectTokens, &result); });
  const bool reset_started = tm.backend->WaitForReset();
  if (reset_started) {
    EXPECT_EQ(MSLLMAbort(tm.handle), kMSLLM_SUCCESS);
  }
  tm.backend->UnblockReset();
  worker.join();

  ASSERT_TRUE(reset_started);
  EXPECT_EQ(status, kMSLLM_SUCCESS);
  EXPECT_EQ(result.reason, kMSLLM_STOPPED_BY_USER);
  EXPECT_EQ(result.callback_calls, 1);
  EXPECT_TRUE(result.tokens.empty());
  EXPECT_EQ(tm.backend->execute_calls(), 0);
}

TEST(StreamGenerate, AbortDuringGenerationYieldsStoppedByUser) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 1000);             // long generation, never EOS
  tm.backend->QueueLogits(LogitsFor(3));  // argmax 'a' repeatedly

  // Hold the first backend call so the generation is deterministically
  // in-flight when the aborter thread fires (#15).
  tm.backend->BlockExecute();

  StreamResult r;
  std::thread aborter([&tm] {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    EXPECT_EQ(MSLLMAbort(tm.handle), kMSLLM_SUCCESS);  // external thread, allowed
    tm.backend->UnblockExecute();                      // let the loop observe the flag
  });
  EXPECT_EQ(MSLLMStreamGenerate(tm.handle, "a", CollectTokens, &r), kMSLLM_SUCCESS);
  aborter.join();
  EXPECT_EQ(r.reason, kMSLLM_STOPPED_BY_USER);  // #15: terminal reason reported
}

// Defensive checks for callback misuse (#19). Reentry is outside the public contract.

enum class ReentryOp {
  kGenerate,
  kStreamGenerate,
  kSetConfig,
  kApplyChatTemplate,
  kAbort,
  kDestroy,
};

struct ReentryCtx {
  MSLLMModelHandle handle = nullptr;
  ReentryOp op = ReentryOp::kGenerate;
  MSLLMStatus result = kMSLLM_SUCCESS;
};

void ReentrantCallback(const char *token, MSLLMFinishReason reason, void *data) {
  auto *ctx = static_cast<ReentryCtx *>(data);
  if (token == nullptr || reason != kMSLLM_RUNNING) {
    return;
  }

  char buf[64];
  switch (ctx->op) {
    case ReentryOp::kGenerate:
      ctx->result = MSLLMGenerate(ctx->handle, "a", buf, sizeof(buf));
      break;
    case ReentryOp::kStreamGenerate: {
      StreamResult inner;
      ctx->result = MSLLMStreamGenerate(ctx->handle, "a", CollectTokens, &inner);
      break;
    }
    case ReentryOp::kSetConfig: {
      MSLLMGenerationConfig cfg = {};
      cfg.max_new_tokens = 1;
      ctx->result = MSLLMSetGenerationConfig(ctx->handle, cfg);
      break;
    }
    case ReentryOp::kApplyChatTemplate: {
      MSLLMChatMessage m[] = {{MSLLM_ROLE_USER, "x"}};
      ctx->result = MSLLMApplyChatTemplate(ctx->handle, m, 1, buf, sizeof(buf));
      break;
    }
    case ReentryOp::kAbort:
      ctx->result = MSLLMAbort(ctx->handle);
      break;
    case ReentryOp::kDestroy:
      ctx->result = MSLLMDestroyModel(&ctx->handle);
      break;
  }
}

MSLLMStatus RunReentrant(MSLLMModelHandle handle, mslite_llm_test::FakeBackend *backend, ReentryOp op) {
  constexpr int32_t kReentrantMaxNewTokens = 4;  // a few tokens so the callback fires
  SetConfig(handle, kReentrantMaxNewTokens);
  backend->QueueLogits(LogitsFor(kNonEosTokenId));  // never EOS

  ReentryCtx ctx{handle, op};
  MSLLMStreamGenerate(handle, "a", ReentrantCallback, &ctx);
  return ctx.result;
}

TEST(Reentry, GenerateReturnsBusy) {
  auto tm = BuildTestModel();
  EXPECT_EQ(RunReentrant(tm.handle, tm.backend, ReentryOp::kGenerate), kMSLLM_ERROR_BUSY);
}

TEST(Reentry, StreamGenerateReturnsBusy) {
  auto tm = BuildTestModel();
  EXPECT_EQ(RunReentrant(tm.handle, tm.backend, ReentryOp::kStreamGenerate), kMSLLM_ERROR_BUSY);
}

TEST(Reentry, SetGenerationConfigReturnsBusy) {
  auto tm = BuildTestModel();
  EXPECT_EQ(RunReentrant(tm.handle, tm.backend, ReentryOp::kSetConfig), kMSLLM_ERROR_BUSY);
}

TEST(Reentry, ApplyChatTemplateReturnsBusy) {
  auto tm = BuildTestModel();
  EXPECT_EQ(RunReentrant(tm.handle, tm.backend, ReentryOp::kApplyChatTemplate), kMSLLM_ERROR_BUSY);
}

TEST(Reentry, AbortReturnsSuccess) {
  auto tm = BuildTestModel();
  EXPECT_EQ(RunReentrant(tm.handle, tm.backend, ReentryOp::kAbort), kMSLLM_SUCCESS);
}

TEST(Reentry, DestroyReturnsBusy) {
  auto tm = BuildTestModel();
  EXPECT_EQ(RunReentrant(tm.handle, tm.backend, ReentryOp::kDestroy), kMSLLM_ERROR_BUSY);
}

// ─── Incremental decode (#17) ────────────────────────────────────────────

TEST(TokenizerEncode, EmptyPromptUsesConfiguredBos) {
  for (bool sentencepiece : {false, true}) {
    auto vocab =
      sentencepiece ? mslite_llm_test::BuildMinimalSentencePieceVocabBin() : mslite_llm_test::BuildMinimalVocabBin();
    auto tok = mslite_llm::CreateTokenizerFromBuffer(vocab.data(), vocab.size());
    ASSERT_NE(tok, nullptr);
    EXPECT_EQ(tok->Encode(""), (std::vector<int32_t>{1}));
  }
}

TEST(TokenizerEncode, EmptyPromptWithoutBosRemainsEmpty) {
  auto vocab = mslite_llm_test::BuildMinimalVocabBin();
  // Disable the configured start token in the vocabulary header.
  for (size_t i = 16; i < 20; ++i) {
    vocab[i] = 0xff;
  }
  auto tok = mslite_llm::CreateTokenizerFromBuffer(vocab.data(), vocab.size());
  ASSERT_NE(tok, nullptr);
  EXPECT_TRUE(tok->Encode("").empty());
  EXPECT_EQ(tok->Encode("a"), (std::vector<int32_t>{3}));
}

TEST(TokenizerEncode, ByteLevelBpePreservesWhitespaceWithoutImplicitBos) {
  auto vocab = mslite_llm_test::BuildMinimalVocabBin(true);
  auto tok = mslite_llm::CreateTokenizerFromBuffer(vocab.data(), vocab.size());
  ASSERT_NE(tok, nullptr);

  // GPT-style byte encoding maps tab/LF/CR to ĉ/Ċ/č respectively.  The BOS
  // configured in the fixture must not be injected for a byte-level BPE.
  EXPECT_EQ(tok->Encode("a\t\n\rb"), (std::vector<int32_t>{3, 8, 9, 10, 4}));
}

TEST(TokenizerEncode, SentencePieceRetainsImplicitBos) {
  auto vocab = mslite_llm_test::BuildMinimalSentencePieceVocabBin();
  auto tok = mslite_llm::CreateTokenizerFromBuffer(vocab.data(), vocab.size());
  ASSERT_NE(tok, nullptr);

  const auto ids = tok->Encode("a");
  ASSERT_FALSE(ids.empty());
  EXPECT_EQ(ids.front(), 1);
}

// ─── Tokenizer async load (CreateTokenizerAsync / CreateTokenizerFromBufferAsync) ──

TEST(TokenizerAsync, FromBufferMatchesSync) {
  auto vocab = mslite_llm_test::BuildMinimalVocabBin();
  auto sync_tok = mslite_llm::CreateTokenizerFromBuffer(vocab.data(), vocab.size());
  auto async_tok = mslite_llm::CreateTokenizerFromBufferAsync(std::move(vocab)).get();
  ASSERT_NE(sync_tok, nullptr);
  ASSERT_NE(async_tok, nullptr);
  EXPECT_EQ(async_tok->Encode("ab"), sync_tok->Encode("ab"));
  EXPECT_EQ(async_tok->Decode({3, 4}), sync_tok->Decode({3, 4}));
}

TEST(TokenizerAsync, BadPayloadYieldsNull) {
  auto corrupt = mslite_llm_test::BuildMinimalVocabBin();
  for (size_t i = 0; i < 4; ++i) {
    corrupt[i] = 0xff;  // break the magic
  }
  auto fut = mslite_llm::CreateTokenizerFromBufferAsync(std::move(corrupt));
  EXPECT_EQ(fut.get(), nullptr);
}

TEST(TokenizerAsync, PathLoadMatchesSync) {
  const auto vocab_path =
    (std::filesystem::temp_directory_path() /
     ("msllm_tok_path_async_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
      .string();
  const auto vocab = mslite_llm_test::BuildMinimalVocabBin();
  ASSERT_TRUE(mslite_llm_test::WriteFile(vocab_path, vocab.data(), vocab.size()));

  auto sync_tok = mslite_llm::CreateTokenizer(vocab_path);
  auto async_tok = mslite_llm::CreateTokenizerAsync(vocab_path).get();
  ASSERT_NE(sync_tok, nullptr);
  ASSERT_NE(async_tok, nullptr);
  EXPECT_EQ(async_tok->Encode("ab"), sync_tok->Encode("ab"));
  EXPECT_EQ(async_tok->Decode({3, 4}), sync_tok->Decode({3, 4}));
  std::filesystem::remove(vocab_path);

  // Missing path: background read fails -> nullptr result.
  EXPECT_EQ(mslite_llm::CreateTokenizerAsync("/nonexistent/msllm_vocab.bin").get(), nullptr);
}

TEST(TokenizerIncremental, SplitsMultibyteUtf8) {
  auto vocab = mslite_llm_test::BuildMinimalVocabBin();
  auto tok = mslite_llm::CreateTokenizerFromBuffer(vocab.data(), vocab.size());
  ASSERT_NE(tok, nullptr);

  // Ground truth: ids 5/6/7 decode to the three bytes of '你'.
  EXPECT_EQ(tok->Decode({5, 6, 7}), "你");

  // Incremental: incomplete UTF-8 bytes are buffered until the char completes.
  EXPECT_EQ(tok->DecodeIncremental(5), "");
  EXPECT_EQ(tok->DecodeIncremental(6), "");
  EXPECT_EQ(tok->DecodeIncremental(7), "你");
  EXPECT_EQ(tok->FlushDecode(), "");
}

TEST(StreamGenerate, EmitsCompleteUtf8Char) {
  auto tm = BuildTestModel();
  ASSERT_NE(tm.handle, nullptr);
  SetConfig(tm.handle, 0);

  // Script: prefill → token 5, then 6, 7, then EOS.
  tm.backend->QueueLogits(LogitsFor(5));
  tm.backend->QueueLogits(LogitsFor(6));
  tm.backend->QueueLogits(LogitsFor(7));
  tm.backend->QueueLogits(LogitsFor(2));

  StreamResult r;
  EXPECT_EQ(MSLLMStreamGenerate(tm.handle, "a", CollectTokens, &r), kMSLLM_SUCCESS);
  // The three byte-level tokens must be delivered as one complete char, not
  // as mojibake fragments ("ä½ł" with the old per-token Decode).
  ASSERT_EQ(r.tokens.size(), 3u);
  EXPECT_EQ(r.tokens[0], "");
  EXPECT_EQ(r.tokens[1], "");
  EXPECT_EQ(r.tokens[2], "你");
  EXPECT_EQ(r.reason, kMSLLM_FINISHED_BY_EOS);
}

// Embedding-task public API. Distinct handles cannot be implicitly converted.
static_assert(!std::is_convertible<MSLLMEmbedderHandle, MSLLMModelHandle>::value);

class EmbedApiTest : public ::testing::Test {
 protected:
  static constexpr int kEmbeddingDim = 64;
  [[maybe_unused]] static constexpr size_t kContextLimit = 64;
  static constexpr float kFirstComponent = 3.0f;
  static constexpr float kSecondComponent = 4.0f;
  [[maybe_unused]] static constexpr float kOutputSentinel = 123.0f;
  static constexpr size_t kBatchSize = 2;
  [[maybe_unused]] static constexpr size_t kBatchCapacity = kBatchSize * kEmbeddingDim;

  void SetUp() override {
    mslite_llm::SetBackendFactory([this] {
      auto backend = std::make_unique<mslite_llm_test::FakeBackend>();
      backend_ = backend.get();
      return backend;
    });
    handle_ = MSLLMCreateEmbedder();
    ASSERT_NE(handle_, nullptr);
  }
  void TearDown() override {
    if (handle_) {
      EXPECT_EQ(MSLLMDestroyEmbedder(&handle_), kMSLLM_SUCCESS);
    }
    mslite_llm::SetBackendFactory(nullptr);
  }
  void Build(bool vision = false) {
    auto fixture = vision ? mslite_llm_test::WriteMinimalVisionEmbeddingModelDir()
                          : mslite_llm_test::WriteMinimalEmbeddingModelDir();
    ASSERT_EQ(MSLLMBuildEmbedder(handle_, fixture.dir.c_str()), kMSLLM_SUCCESS);
    std::vector<float> values(kEmbeddingDim, 0.0f);
    values[0] = kFirstComponent;
    values[1] = kSecondComponent;
    backend_->QueueEmbedding(values);
  }
  MSLLMEmbedderHandle handle_ = nullptr;
  mslite_llm_test::FakeBackend *backend_ = nullptr;
  [[maybe_unused]] MSLLMContent text_{MSLLM_CONTENT_TEXT, {"a"}};
};

TEST_F(EmbedApiTest, RejectsCrossTaskHandlesWithoutChangingInstances) {
  auto model = MSLLMCreateModel();
  ASSERT_NE(model, nullptr);
  auto wrong_embedder = reinterpret_cast<MSLLMEmbedderHandle>(model);
  auto wrong_model = reinterpret_cast<MSLLMModelHandle>(handle_);
  MSLLMEmbedConfig embed_config{false, 1};
  MSLLMGenerationConfig generation_config{};
  float output = kOutputSentinel;
  int dim = -1;
  char text[2] = {};

  EXPECT_EQ(MSLLMBuildEmbedder(wrong_embedder, "unused"), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMSetEmbedConfig(wrong_embedder, embed_config), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMGetEmbedConfig(wrong_embedder, &embed_config), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMEmbed(wrong_embedder, nullptr, 1, &output, 1, &dim), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(output, kOutputSentinel);
  EXPECT_EQ(dim, -1);
  EXPECT_EQ(MSLLMDestroyEmbedder(&wrong_embedder), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(wrong_embedder, reinterpret_cast<MSLLMEmbedderHandle>(model));

  EXPECT_EQ(MSLLMBuildModel(wrong_model, "unused"), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMSetGenerationConfig(wrong_model, generation_config), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMGetGenerationConfig(wrong_model, &generation_config), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMGenerate(wrong_model, "a", text, sizeof(text)), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMAbort(wrong_model), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMDestroyModel(&wrong_model), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(wrong_model, reinterpret_cast<MSLLMModelHandle>(handle_));

  EXPECT_EQ(MSLLMGetGenerationConfig(model, &generation_config), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMGetEmbedConfig(handle_, &embed_config), kMSLLM_SUCCESS);
  EXPECT_TRUE(embed_config.normalize_embeddings);
  EXPECT_EQ(embed_config.truncate_dim, 0);
  EXPECT_EQ(MSLLMDestroyModel(&model), kMSLLM_SUCCESS);
}

TEST_F(EmbedApiTest, ConfigLifecycleAndBuildValidation) {
  MSLLMEmbedConfig config{};
  ASSERT_EQ(MSLLMGetEmbedConfig(handle_, &config), kMSLLM_SUCCESS);
  EXPECT_TRUE(config.normalize_embeddings);
  EXPECT_EQ(config.truncate_dim, 0);
  EXPECT_EQ(MSLLMSetEmbedConfig(handle_, {true, -1}), kMSLLM_ERROR_INVALID_ARGS);
  ASSERT_EQ(MSLLMSetEmbedConfig(handle_, {false, kEmbeddingDim + 1}), kMSLLM_SUCCESS);
  auto fixture = mslite_llm_test::WriteMinimalEmbeddingModelDir();
  EXPECT_EQ(MSLLMBuildEmbedder(handle_, fixture.dir.c_str()), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(backend_, nullptr);
  ASSERT_EQ(MSLLMSetEmbedConfig(handle_, {false, 1}), kMSLLM_SUCCESS);
  ASSERT_EQ(MSLLMBuildEmbedder(handle_, fixture.dir.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMBuildEmbedder(handle_, fixture.dir.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMSetEmbedConfig(handle_, {true, kEmbeddingDim + 1}), kMSLLM_ERROR_INVALID_ARGS);
  ASSERT_EQ(MSLLMGetEmbedConfig(handle_, &config), kMSLLM_SUCCESS);
  EXPECT_FALSE(config.normalize_embeddings);
  EXPECT_EQ(config.truncate_dim, 1);
  EXPECT_EQ(MSLLMGetEmbedConfig(handle_, nullptr), kMSLLM_ERROR_INVALID_ARGS);
}

TEST_F(EmbedApiTest, BuildRejectsWrongTaskBeforeBackendInit) {
  auto generation = mslite_llm_test::WriteMinimalModelDir();
  EXPECT_EQ(MSLLMBuildEmbedder(handle_, generation.dir.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(backend_, nullptr);
  auto embedding = mslite_llm_test::WriteMinimalEmbeddingModelDir();
  auto model = MSLLMCreateModel();
  EXPECT_EQ(MSLLMBuildModel(model, embedding.dir.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(backend_, nullptr);
  EXPECT_EQ(MSLLMDestroyModel(&model), kMSLLM_SUCCESS);
  ASSERT_EQ(MSLLMBuildEmbedder(handle_, embedding.dir.c_str()), kMSLLM_SUCCESS);
  ASSERT_EQ(MSLLMDestroyEmbedder(&handle_), kMSLLM_SUCCESS);
  EXPECT_EQ(handle_, nullptr);
  EXPECT_EQ(MSLLMDestroyEmbedder(&handle_), kMSLLM_ERROR_INVALID_ARGS);
}

TEST_F(EmbedApiTest, BuildPropagatesUnsupportedArchitectureFromBackend) {
  mslite_llm::SetBackendFactory([] {
    auto backend = std::make_unique<mslite_llm_test::FakeBackend>();
    backend->ScriptInit(MSLLM_ERROR_NOT_SUPPORTED);
    return backend;
  });
  auto fixture = mslite_llm_test::WriteMinimalEmbeddingModelDir();
  EXPECT_EQ(MSLLMBuildEmbedder(handle_, fixture.dir.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
}

TEST_F(EmbedApiTest, QueryCapacityAndOverflowValidation) {
  Build();
  int dim = -1;
  EXPECT_EQ(MSLLMEmbed(handle_, nullptr, 1, nullptr, 0, &dim), kMSLLM_SUCCESS);
  EXPECT_EQ(dim, kEmbeddingDim);
  float output = kOutputSentinel;
  EXPECT_EQ(MSLLMEmbed(handle_, nullptr, 1, &output, 1, &dim), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(dim, kEmbeddingDim);
  MSLLMEmbedInput input{&text_, 1, nullptr};
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, &output, 1, &dim), kMSLLM_ERROR_BUFFER_TOO_SMALL);
  EXPECT_EQ(output, kOutputSentinel);
  EXPECT_EQ(backend_->embed_calls(), 0);
  EXPECT_EQ(MSLLMEmbed(handle_, nullptr, 1, nullptr, 1, &dim), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMEmbed(handle_, nullptr, 1, nullptr, 0, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  dim = -1;
  EXPECT_EQ(MSLLMEmbed(handle_, nullptr, 0, nullptr, 0, &dim), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(dim, -1);
  EXPECT_EQ(MSLLMEmbed(handle_, nullptr, std::numeric_limits<size_t>::max(), nullptr, 0, &dim),
            kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(dim, -1);
}

TEST_F(EmbedApiTest, UnsupportedImageAndContextOverflowRestoreReady) {
  Build();
  const char encoded[] = "placeholder";
  MSLLMContent image{};
  image.type = MSLLM_CONTENT_IMAGE;
  image.value.image = {encoded, sizeof(encoded)};
  MSLLMEmbedInput input{&image, 1, nullptr};
  float output[kEmbeddingDim];
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_NOT_SUPPORTED);
  constexpr int kInvalidContentType = 99;
  image.type = static_cast<MSLLMContentType>(kInvalidContentType);
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  const std::string long_text(kContextLimit + 1, 'a');
  MSLLMContent text{MSLLM_CONTENT_TEXT, {long_text.c_str()}};
  input.items = &text;
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_CONTEXT_OVERFLOW);
  input.items = &text_;
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_SUCCESS);
}

TEST_F(EmbedApiTest, TruncateNormalizeAndBatchLayout) {
  Build();
  MSLLMEmbedInput inputs[] = {{&text_, 1, nullptr}, {&text_, 1, nullptr}};
  std::vector<float> output(kBatchCapacity + 1, kOutputSentinel);
  int dim = 0;
  ASSERT_EQ(MSLLMEmbed(handle_, inputs, kBatchSize, output.data(), output.size(), &dim), kMSLLM_SUCCESS);
  EXPECT_EQ(dim, kEmbeddingDim);
  EXPECT_NEAR(output[0], 0.6f, 1e-6f);
  EXPECT_NEAR(output[kEmbeddingDim + 1], 0.8f, 1e-6f);
  EXPECT_EQ(output.back(), kOutputSentinel);
  ASSERT_EQ(MSLLMSetEmbedConfig(handle_, {false, 1}), kMSLLM_SUCCESS);
  ASSERT_EQ(MSLLMEmbed(handle_, nullptr, 1, nullptr, 0, &dim), kMSLLM_SUCCESS);
  EXPECT_EQ(dim, 1);
  ASSERT_EQ(MSLLMEmbed(handle_, inputs, kBatchSize, output.data(), output.size(), &dim), kMSLLM_SUCCESS);
  EXPECT_EQ(output[0], kFirstComponent);
  EXPECT_EQ(output[1], kFirstComponent);
  ASSERT_EQ(MSLLMSetEmbedConfig(handle_, {true, 1}), kMSLLM_SUCCESS);
  ASSERT_EQ(MSLLMEmbed(handle_, inputs, 1, output.data(), output.size(), &dim), kMSLLM_SUCCESS);
  EXPECT_EQ(output[0], 1);
}

TEST_F(EmbedApiTest, ValidatesWholeBatchBeforeExecution) {
  Build();
  MSLLMEmbedInput inputs[] = {{&text_, 1, nullptr}, {&text_, 1, " \t\n"}};
  float output[kBatchCapacity];
  std::fill(std::begin(output), std::end(output), kOutputSentinel);
  int dim = 0;
  EXPECT_EQ(MSLLMEmbed(handle_, inputs, kBatchSize, output, kBatchCapacity, &dim), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(dim, kEmbeddingDim);
  EXPECT_EQ(backend_->embed_calls(), 0);
  EXPECT_EQ(output[0], kOutputSentinel);
  inputs[1].instruction = "custom task";
  EXPECT_EQ(MSLLMEmbed(handle_, inputs, kBatchSize, output, kBatchCapacity, nullptr), kMSLLM_SUCCESS);
  inputs[1] = {nullptr, 0, nullptr};
  EXPECT_EQ(MSLLMEmbed(handle_, inputs, kBatchSize, output, kBatchCapacity, nullptr), kMSLLM_ERROR_INVALID_ARGS);
}

static std::vector<unsigned char> BlackBmp() {
  constexpr size_t kFileSizeOffset = 2;
  constexpr size_t kPixelDataOffsetField = 10;
  constexpr size_t kDibSizeOffset = 14;
  constexpr size_t kWidthOffset = 18;
  constexpr size_t kHeightOffset = 22;
  constexpr size_t kPlanesOffset = 26;
  constexpr size_t kBitsPerPixelOffset = 28;
  constexpr size_t kImageSizeOffset = 34;
  constexpr unsigned char kBitmapFileHeaderSize = 14;
  constexpr unsigned char kBitmapInfoHeaderSize = 40;
  constexpr unsigned char kPixelDataOffset = kBitmapFileHeaderSize + kBitmapInfoHeaderSize;
  constexpr unsigned char kBitsPerPixel = 24;
  constexpr unsigned char kPaddedRowSize = 4;
  constexpr unsigned char kFileSize = kPixelDataOffset + kPaddedRowSize;

  // A single black pixel. The vector initializes the upper bytes of each field to zero.
  std::vector<unsigned char> bytes(kFileSize, 0);
  bytes[0] = 'B';
  bytes[1] = 'M';
  bytes[kFileSizeOffset] = kFileSize;
  bytes[kPixelDataOffsetField] = kPixelDataOffset;
  bytes[kDibSizeOffset] = kBitmapInfoHeaderSize;
  bytes[kWidthOffset] = 1;
  bytes[kHeightOffset] = 1;
  bytes[kPlanesOffset] = 1;
  bytes[kBitsPerPixelOffset] = kBitsPerPixel;
  bytes[kImageSizeOffset] = kPaddedRowSize;
  return bytes;
}

TEST_F(EmbedApiTest, DecodesBytesAndPreservesMixedContentOrder) {
  Build(true);
  auto bytes = BlackBmp();
  MSLLMContent image{};
  image.type = MSLLM_CONTENT_IMAGE;
  image.value.image = {bytes.data(), bytes.size()};
  MSLLMContent items[] = {text_, image, image, text_};
  MSLLMEmbedInput input{items, sizeof(items) / sizeof(items[0]), nullptr};
  float output[kEmbeddingDim];
#ifndef MSLITE_LLM_TEST_IMAGE_DECODE
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(backend_->embed_calls(), 0);
#else
  ASSERT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_SUCCESS);
  EXPECT_EQ(backend_->last_embed_ids(),
            (std::vector<int32_t>{3, 4, 3, 4, 3, 4, 3, 4, 5, 5, 5, 5, 6, 4, 5, 5, 5, 5, 6, 3, 4}));
  constexpr size_t kImageCount = 2;
  constexpr size_t kFirstImageTokenStart = 8;
  constexpr size_t kSecondImageTokenStart = 14;
  constexpr size_t kPatchesPerImage = 16;
  constexpr size_t kPatchElements = 1536;
  ASSERT_EQ(backend_->last_image_spans().size(), kImageCount);
  EXPECT_EQ(backend_->last_image_spans()[0].start, kFirstImageTokenStart);
  EXPECT_EQ(backend_->last_image_spans()[1].start, kSecondImageTokenStart);
  EXPECT_EQ(backend_->last_pixel_count(), kImageCount * kPatchesPerImage * kPatchElements);
#endif
}

TEST_F(EmbedApiTest, AllocationFailureDuringEmbedRestoresReady) {
  class FailingBackend : public mslite_llm_test::FakeBackend {
   public:
    MSLlmStatus Embed(const mslite_llm::BackendInput &, mslite_llm::BackendOutput *) override {
      throw std::bad_alloc();
    }
  };
  mslite_llm::SetBackendFactory([] { return std::make_unique<FailingBackend>(); });
  auto fixture = mslite_llm_test::WriteMinimalEmbeddingModelDir();
  ASSERT_EQ(MSLLMBuildEmbedder(handle_, fixture.dir.c_str()), kMSLLM_SUCCESS);
  MSLLMEmbedInput input{&text_, 1, nullptr};
  float output[kEmbeddingDim];
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_OOM);
  EXPECT_EQ(MSLLMSetEmbedConfig(handle_, {true, 0}), kMSLLM_SUCCESS);
}

TEST_F(EmbedApiTest, NormalizesLargeFiniteComponents) {
  Build();
  backend_->QueueEmbedding(std::vector<float>(kEmbeddingDim, std::numeric_limits<float>::max()));
  MSLLMEmbedInput input{&text_, 1, nullptr};
  float output[kEmbeddingDim];
  ASSERT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_SUCCESS);
  for (const auto value : output) {
    EXPECT_FLOAT_EQ(value, 1.0f / std::sqrt(static_cast<float>(kEmbeddingDim)));
  }
}

TEST_F(EmbedApiTest, InstructionUsesSystemMessageAndPackageDefault) {
  auto fixture = mslite_llm_test::WriteMinimalEmbeddingModelDir();
  ASSERT_EQ(MSLLMBuildEmbedder(handle_, fixture.dir.c_str()), kMSLLM_SUCCESS);
  backend_->QueueEmbedding(std::vector<float>(kEmbeddingDim, 0));
  MSLLMEmbedInput input{&text_, 1, nullptr};
  float output[kEmbeddingDim];
  ASSERT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_SUCCESS);
  // Fixture IR emits ab + content + b for EACH message: system then user.
  EXPECT_EQ(backend_->last_embed_ids(), (std::vector<int32_t>{3, 4, 3, 4, 3, 4, 3, 4}));
  input.instruction = "b";
  ASSERT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_SUCCESS);
  EXPECT_EQ(backend_->last_embed_ids(), (std::vector<int32_t>{3, 4, 4, 4, 3, 4, 3, 4}));
  input.instruction = "\xe3\x80\x80";  // Unicode ideographic space.
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_INVALID_ARGS);
}

TEST_F(EmbedApiTest, FailureRestoresReadyAndDoesNotSilentlyChangeWidth) {
  Build();
  MSLLMEmbedInput input{&text_, 1, nullptr};
  float output[kEmbeddingDim];
  backend_->QueueEmbedding(std::vector<float>(kEmbeddingDim - 1, 0));
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_INFERENCE);
  EXPECT_EQ(MSLLMSetEmbedConfig(handle_, {true, 0}), kMSLLM_SUCCESS);
  backend_->QueueEmbedding(std::vector<float>(kEmbeddingDim, 0));
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_SUCCESS);
}

TEST_F(EmbedApiTest, BusyRejectsMutationAndQueryButAllowsGet) {
  Build();
  backend_->BlockExecute();
  float output[kEmbeddingDim];
  MSLLMEmbedInput input{&text_, 1, nullptr};
  MSLLMStatus result = kMSLLM_ERROR_INFERENCE;
  std::thread thread(
    [this, &result, &input, &output] { result = MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr); });
  const bool entered = backend_->WaitForEmbed();
  if (entered) {
    int dim = 0;
    MSLLMEmbedConfig config{};
    EXPECT_EQ(MSLLMGetEmbedConfig(handle_, &config), kMSLLM_SUCCESS);
    EXPECT_TRUE(config.normalize_embeddings);
    EXPECT_EQ(MSLLMSetEmbedConfig(handle_, {false, 1}), kMSLLM_ERROR_BUSY);
    EXPECT_EQ(MSLLMEmbed(handle_, nullptr, 1, nullptr, 0, &dim), kMSLLM_ERROR_BUSY);
    EXPECT_EQ(MSLLMBuildEmbedder(handle_, "unused"), kMSLLM_ERROR_BUSY);
  }
  backend_->UnblockExecute();
  thread.join();
  EXPECT_TRUE(entered);
  EXPECT_EQ(result, kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMDestroyEmbedder(&handle_), kMSLLM_SUCCESS);
  EXPECT_EQ(handle_, nullptr);
}

TEST_F(EmbedApiTest, DestroyDuringBatchReturnsBusy) {
  Build();
  backend_->BlockExecute();
  const auto original_handle = handle_;
  const MSLLMEmbedInput inputs[kBatchSize] = {{&text_, 1, nullptr}, {&text_, 1, nullptr}};
  float output[kBatchCapacity] = {};
  int dim = 0;
  MSLLMStatus result = kMSLLM_ERROR_INFERENCE;
  std::thread worker([original_handle, &inputs, &output, &dim, &result] {
    result = MSLLMEmbed(original_handle, inputs, kBatchSize, output, kBatchCapacity, &dim);
  });
  const bool entered = backend_->WaitForEmbed();
  if (entered) {
    EXPECT_EQ(MSLLMDestroyEmbedder(&handle_), kMSLLM_ERROR_BUSY);
    EXPECT_EQ(handle_, original_handle);
  }
  backend_->UnblockExecute();
  worker.join();

  ASSERT_TRUE(entered);
  ASSERT_EQ(result, kMSLLM_SUCCESS);
  ASSERT_EQ(dim, kEmbeddingDim);
  for (size_t i = 0; i < kBatchSize; ++i) {
    EXPECT_FLOAT_EQ(output[i * kEmbeddingDim], 0.6f);
    EXPECT_FLOAT_EQ(output[i * kEmbeddingDim + 1], 0.8f);
  }
  EXPECT_EQ(MSLLMDestroyEmbedder(&handle_), kMSLLM_SUCCESS);
  EXPECT_EQ(handle_, nullptr);
}

TEST_F(EmbedApiTest, InvalidAndCorruptImageInputs) {
  Build(true);
  MSLLMContent image{};
  image.type = MSLLM_CONTENT_IMAGE;
  MSLLMEmbedInput input{&image, 1, nullptr};
  float output[kEmbeddingDim];
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  const char corrupt[] = "not an image";
  image.value.image = {corrupt, sizeof(corrupt)};
#ifdef MSLITE_LLM_TEST_IMAGE_DECODE
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_INVALID_ARGS);
#else
  EXPECT_EQ(MSLLMEmbed(handle_, &input, 1, output, kEmbeddingDim, nullptr), kMSLLM_ERROR_NOT_SUPPORTED);
#endif
  EXPECT_EQ(backend_->embed_calls(), 0);
  MSLLMEmbedInput text{&text_, 1, nullptr};
  EXPECT_EQ(MSLLMEmbed(handle_, &text, 1, output, kEmbeddingDim, nullptr), kMSLLM_SUCCESS);
}

TEST(CosineSimilarity, MatrixCapacityAndOverflow) {
  const float a[] = {3, 4, 0, 0};
  const float b[] = {6, 8, 0, 0};
  float scores[5] = {123, 123, 123, 123, 123};
  EXPECT_EQ(MSLLMCosineSimilarity(a, 2, b, 2, 2, scores, 3), kMSLLM_ERROR_BUFFER_TOO_SMALL);
  EXPECT_EQ(scores[0], 123);
  ASSERT_EQ(MSLLMCosineSimilarity(a, 2, b, 2, 2, scores, 5), kMSLLM_SUCCESS);
  EXPECT_NEAR(scores[0], 1, 1e-6);
  EXPECT_EQ(scores[1], 0);
  EXPECT_EQ(scores[2], 0);
  EXPECT_EQ(scores[3], 0);
  EXPECT_EQ(scores[4], 123);
  EXPECT_EQ(MSLLMCosineSimilarity(a, std::numeric_limits<size_t>::max(), b, 2, 2, scores, 5),
            kMSLLM_ERROR_BUFFER_TOO_SMALL);
  EXPECT_EQ(MSLLMCosineSimilarity(nullptr, 1, b, 1, 2, scores, 5), kMSLLM_ERROR_INVALID_ARGS);
}

TEST(Manifest, UnsupportedTaskRejectedAtBuild) {
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
  std::string manifest = mslite_llm_test::MinimalManifestJson();
  const std::string from = "\"version\": \"1.0.0\",";
  const auto pos = manifest.find(from);
  ASSERT_NE(pos, std::string::npos);
  manifest.replace(pos, from.size(), from + "\n  \"task\": \"rerank\",");

  auto fixture = mslite_llm_test::WriteModelDirWithManifest(manifest);
  ASSERT_FALSE(fixture.dir.empty());

  auto *h = MSLLMCreateModel();
  ASSERT_NE(h, nullptr);
  EXPECT_EQ(MSLLMBuildModel(h, fixture.dir.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  MSLLMDestroyModel(&h);
  mslite_llm::SetBackendFactory(nullptr);
}

}  // namespace
