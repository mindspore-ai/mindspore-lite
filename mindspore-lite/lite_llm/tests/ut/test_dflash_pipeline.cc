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
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "graph/embedding_table.h"
#include "speculative/dflash/dflash_graph_node.h"
#include "graph/graph_node_factory.h"
#include "pipeline/pipeline.h"
#include "pipeline/engine_internal.h"
#include "llm/llm.h"
#include "sampler/sampler.h"
#include "sampler/sampler_ingraph.h"
namespace mslite_llm {
namespace {
std::vector<std::string> launches;
int bad_proposal = -1;
bool fail_next = false;
bool soft_logits = false;
int logical_limit = 32;
int reported_logit_rows = 0;
std::atomic<bool> *abort_flag_on_run = nullptr;
size_t abort_at_launch = 0;
ExecutorBuffer target_cache;
ExecutorBuffer draft_cache;
ExecutorBuffer last_target_embeddings;
ExecutorBuffer last_target_lmhead;
class TestExecutor final : public GraphExecutor {
 public:
  struct Storage {
    std::shared_ptr<std::vector<uint8_t>> memory;
    ExecutorBuffer buffer;
  };
  MSLlmStatus Build(const GraphBuildPlan &plan) override {
    plan_ = plan;
    inputs_.resize(plan.gears.size());
    outputs_.resize(plan.gears.size());
    for (size_t gear = 0; gear < plan.gears.size(); ++gear) {
      const auto &desc = plan.gears[gear];
      for (size_t slot = 0; slot < desc.input_feeds.size(); ++slot) {
        if (std::find(plan.imported_inputs.begin(), plan.imported_inputs.end(), slot) != plan.imported_inputs.end()) {
          TensorAttr attr{desc.input_shapes[slot], desc.input_dtypes[slot], true, 0, 0};
          attr.bytes = attr.ElementCount() * TensorDtypeSize(attr.dtype);
          inputs_[gear].push_back({{}, {attr, nullptr}});
        } else if (gear > 0 && (desc.input_feeds[slot] == Feed::kNone || desc.input_feeds[slot] == Feed::kConstant)) {
          inputs_[gear].push_back(inputs_[0][slot]);
        } else {
          inputs_[gear].push_back(Allocate(desc.input_shapes[slot], desc.input_dtypes[slot]));
        }
      }
      for (size_t slot = 0; slot < desc.output_consumes.size(); ++slot) {
        const bool logits = desc.output_consumes[slot] == Consume::kLogits;
        if (logits && reported_logit_rows > 0) {
          outputs_[gear].push_back(Allocate({1, reported_logit_rows, 8}, TensorDtype::kFp32));
        } else if (!desc.output_shapes.empty() && !desc.output_shapes[slot].empty()) {
          outputs_[gear].push_back(
            Allocate(desc.output_shapes[slot], logits ? TensorDtype::kFp32 : TensorDtype::kFp16));
        } else {
          // The ordinary fake model has an 8-entry LM head and 2-wide features.
          outputs_[gear].push_back(
            Allocate(logits ? std::vector<int64_t>{1, 1, 8} : std::vector<int64_t>{1, desc.seq, 2},
                     logits ? TensorDtype::kFp32 : TensorDtype::kFp16));
        }
      }
    }
    return MSLLM_SUCCESS;
  }
  ExecutorBuffer Input(size_t gear, size_t slot) override { return inputs_.at(gear).at(slot).buffer; }
  ExecutorBuffer Output(size_t gear, size_t slot) override { return outputs_.at(gear).at(slot).buffer; }
  void *InputTensor(size_t gear, size_t slot) override { return Input(gear, slot).data; }
  MSLlmStatus AttachInput(size_t slot, void *tensor, const ExecutorBuffer &buffer) override {
    if (!tensor || !buffer.data ||
        std::find(plan_.imported_inputs.begin(), plan_.imported_inputs.end(), slot) == plan_.imported_inputs.end()) {
      return MSLLM_ERROR_INVALID_ARGS;
    }
    for (auto &gear : inputs_) {
      if (gear[slot].buffer.attr.shape != buffer.attr.shape || gear[slot].buffer.attr.dtype != buffer.attr.dtype) {
        return MSLLM_ERROR_INVALID_ARGS;
      }
      gear[slot] = {{}, buffer};
    }
    return MSLLM_SUCCESS;
  }
  MSLlmStatus Reset() override {
    for (size_t slot : plan_.gears[0].inplace_inputs) {
      auto buffer = Input(0, slot);
      std::fill_n(static_cast<uint8_t *>(buffer.data), buffer.attr.bytes, 0);
    }
    return MSLLM_SUCCESS;
  }
  MSLlmStatus Run(size_t gear) override {
    if (fail_next) {
      fail_next = false;
      return MSLLM_ERROR_INFERENCE;
    }
    const auto &desc = plan_.gears[gear];
    // The fake compiled graphs have fixed positional inputs, independent of
    // manifest port names. Target also exposes injection feature outputs.
    const bool predict = std::none_of(desc.output_consumes.begin(), desc.output_consumes.end(),
                                      [](Consume consume) { return consume == Consume::kFeature; });
    const size_t seq_slot = predict ? 3 : 0;
    const size_t embeds_slot = predict ? 0 : 4;
    const size_t mask_slot = predict ? 4 : 5;
    const size_t lmhead_slot = 1;
    const int position = *static_cast<int32_t *>(Input(gear, seq_slot).data);
    const auto *embeds = static_cast<uint16_t *>(Input(gear, embeds_slot).data);
    auto cache = Input(gear, desc.inplace_inputs.front());
    const size_t hidden = desc.input_shapes[embeds_slot].back();
    const size_t context = desc.input_shapes[mask_slot].back();
    const size_t vocab = Output(gear, 0).attr.shape.back();
    auto *history = static_cast<uint16_t *>(cache.data);
    launches.push_back(std::string(predict ? "predict" : "target") + std::to_string(desc.seq) + "@" +
                       std::to_string(position));
    if (abort_flag_on_run != nullptr && launches.size() == abort_at_launch) {
      abort_flag_on_run->store(true);
    }
    if (!predict) {
      target_cache = cache;
      last_target_embeddings = Input(gear, embeds_slot);
      last_target_lmhead = Input(gear, lmhead_slot);
      const size_t draft_layers =
        std::count(desc.output_consumes.begin(), desc.output_consumes.end(), Consume::kFeature);
      draft_cache = Input(gear, desc.inplace_inputs[desc.inplace_inputs.size() - 2 * draft_layers]);
    }
    if (predict) {
      EXPECT_EQ(cache.data, draft_cache.data);
      const auto *truth = static_cast<uint16_t *>(target_cache.data);
      for (size_t i = 0; i < position * hidden; ++i) EXPECT_EQ(history[i], truth[i]);
      const auto *mask = static_cast<uint16_t *>(Input(gear, mask_slot).data);
      for (int row = 0; row < desc.seq; ++row)
        for (size_t col = 0; col < context; ++col)
          EXPECT_EQ(
            mask[row * context + col],
            col < static_cast<size_t>(std::min(position + static_cast<int>(desc.seq), logical_limit)) ? 0 : 0xfbff);
    }
    for (int row = 0; row < desc.seq; ++row) {
      const int token = static_cast<int>(Fp16BitsToFp32(embeds[row * hidden]));
      if (position + row >= logical_limit) {
        for (size_t col = 0; col < hidden; ++col) EXPECT_EQ(embeds[row * hidden + col], 0);
      }
      std::copy_n(embeds + row * hidden, hidden, history + (position + row) * hidden);
      const bool one_row = Output(gear, 0).attr.ElementCount() == vocab;
      // Scalar LM-head selection is part of the ordinary fake compiled graph.
      const int selected = one_row ? *static_cast<int32_t *>(Input(gear, lmhead_slot).data) : row;
      auto *logits = static_cast<float *>(Output(gear, 0).data) + (one_row ? 0 : row) * vocab;
      if (row != selected) {
        continue;
      }
      std::fill_n(logits, vocab, -10.0f);
      int next = (token + 1) % (vocab - 1);
      if (predict) {
        next = (static_cast<int>(Fp16BitsToFp32(embeds[0])) + row) % (vocab - 1);
      }
      if (predict && row == bad_proposal) {
        next = (next + 2) % (vocab - 1);
      }
      logits[next] = 10.0f;
      if (soft_logits && !predict) {
        for (size_t i = 0; i < vocab; ++i) logits[i] = -0.3f * static_cast<float>(i);
        logits[next] = 1.0f;
      }
      // Padding rows deliberately contain unusable logits: nodes must ignore them.
      if (position + row >= logical_limit) {
        std::fill_n(logits, vocab, std::numeric_limits<float>::quiet_NaN());
      }
      if (!predict) {
        auto *draft = static_cast<uint16_t *>(draft_cache.data);
        std::copy_n(embeds + row * hidden, hidden, draft + (position + row) * hidden);
      }
    }
    return MSLLM_SUCCESS;
  }

 private:
  static Storage Allocate(const std::vector<int64_t> &shape, TensorDtype dtype) {
    TensorAttr attr{shape, dtype, true, 0, 0};
    attr.bytes = attr.ElementCount() * TensorDtypeSize(dtype);
    Storage storage;
    storage.memory = std::make_shared<std::vector<uint8_t>>(attr.bytes);
    storage.buffer = {std::move(attr), storage.memory->data()};
    return storage;
  }
  GraphBuildPlan plan_;
  std::vector<std::vector<Storage>> inputs_;
  std::vector<std::vector<Storage>> outputs_;
};
// This fixture publishes a known token batch from one graph node to exercise
// the generic pipeline output contract independently of DFlash acceptance.
class LookupBlockNode final : public LlmGraphNode {
 public:
  MSLlmStatus Reset() override {
    prefill_complete_ = false;
    return LlmGraphNode::Reset();
  }

 protected:
  MSLlmStatus OnBuild() override {
    const auto status = LlmGraphNode::OnBuild();
    tokens_.resize(static_cast<size_t>(chunk_size()));
    generated_.resize(tokens_.size());
    return status;
  }
  MSLlmStatus OnPrepareInput(PipelineContext *ctx, size_t gear) override {
    if (prefill_complete_) {
      const auto valid = static_cast<size_t>(std::min(gear_seq(gear), SequenceLimit() - ctx->position));
      tokens_[0] = ctx->request->input_ids[0];
      for (size_t i = 1; i < valid; ++i) tokens_[i] = (tokens_[i - 1] + 1) % (vocab_size() - 1);
      request_ = *ctx->request;
      request_.input_ids = tokens_.data();
      request_.input_len = valid;
      ctx->request = &request_;
      ctx->valid = valid;
    }
    return LlmGraphNode::OnPrepareInput(ctx, gear);
  }
  MSLlmStatus OnCollectOutput(PipelineContext *ctx, size_t gear) override {
    if (!prefill_complete_) {
      prefill_complete_ = ctx->tail_chunk;
      return LlmGraphNode::OnCollectOutput(ctx, gear);
    }
    const auto buffer = OutputBuffer(gear, 0);
    *ctx->output = {};
    ctx->output->logits = static_cast<const float *>(buffer.data);
    ctx->output->logits_size = sample_vocab();
    if (!ctx->sampling || !ctx->sampling->sample_logits) {
      return MSLLM_SUCCESS;
    }
    const size_t count = ctx->valid;
    for (size_t row = 0; row < count; ++row) generated_[row] = (tokens_[row] + 1) % (vocab_size() - 1);
    ctx->output->generated_token_ids = generated_.data();
    ctx->output->generated_token_count = count;
    return MSLLM_SUCCESS;
  }

 private:
  std::vector<int32_t> tokens_;
  std::vector<int32_t> generated_;
  PipelineRequest request_;
  bool prefill_complete_ = false;
};
// Model the upstream sampled-token output contract without a device sampler.
class SampledOutputNode final : public LlmGraphNode {
 public:
  bool OnDeviceSampling() const override { return true; }

 protected:
  MSLlmStatus OnCollectOutput(PipelineContext *ctx, size_t) override {
    if (!ctx->tail_chunk) {
      return MSLLM_SUCCESS;
    }
    if (ctx->sampling == nullptr) {
      return MSLLM_ERROR_INVALID_ARGS;
    }
    EXPECT_FALSE(ctx->sampling->sample_logits);
    for (int32_t i = 0; i < ctx->sampling->valid_len; ++i) {
      EXPECT_EQ(ctx->sampling->generated_tokens[i], i + 2);
    }
    *ctx->output = {};
    ctx->output->next_token_id = ctx->sampling->valid_len + 2;
    return MSLLM_SUCCESS;
  }
};
class DigitTokenizer final : public TokenizerBase {
 public:
  std::vector<int32_t> Encode(const std::string &text) override { return prompt_tokens; }
  std::string Decode(const std::vector<int32_t> &tokens) override {
    std::string text;
    for (int32_t token : tokens) text += std::to_string(token);
    return text;
  }
  std::string DecodeIncremental(int32_t token) override { return std::to_string(token); }
  std::string FlushDecode() override { return {}; }
  bool HasChatTemplate() const override { return false; }
  std::string ApplyChatTemplate(const std::vector<MSLlmChatMessage> &, bool) override { return {}; }
  const std::vector<int32_t> &SuppressedTokenIds() const override { return suppressed_; }
  bool IsStopTokenId(int32_t token) const override { return token == stop; }
  int stop = -1;
  std::vector<int32_t> prompt_tokens{0};

 private:
  std::vector<int32_t> suppressed_;
};
struct StreamCapture {
  MSLLMModelHandle handle = nullptr;
  std::string text;
  MSLLMFinishReason finish = kMSLLM_RUNNING;
  std::vector<std::string> chunks;
  size_t cancel_after = 0;
  size_t fail_after = 0;
  static void Receive(const char *text, MSLLMFinishReason reason, void *data) {
    auto *capture = static_cast<StreamCapture *>(data);
    if (reason != kMSLLM_RUNNING) {
      capture->finish = reason;
      return;
    }
    capture->chunks.emplace_back(text);
    capture->text += text;
    if (capture->cancel_after != 0 && capture->text.size() >= capture->cancel_after) {
      EXPECT_EQ(MSLLMAbort(capture->handle), kMSLLM_SUCCESS);
    }
    if (capture->fail_after != 0 && capture->text.size() == capture->fail_after) {
      fail_next = true;
    }
  }
};
class DFlashTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static bool registered =
      GraphExecutorFactory::Instance().Register("test_dflash", [] { return std::make_unique<TestExecutor>(); });
    (void)registered;
    soft_logits = false;
    launches.clear();
    logical_limit = 32;
    reported_logit_rows = 0;
    abort_flag_on_run = nullptr;
    abort_at_launch = 0;
    bad_proposal = -1;
    fail_next = false;
    std::string error;
    ASSERT_EQ(LoadModelResources(DFLASH_FIXTURE, &resources_, &manifest_, &error), MSLLM_SUCCESS) << error;
    engine_.pipeline = std::make_unique<pipeline::Pipeline>();
    engine_.sampler = std::make_unique<Sampler>(MSLlmGenerateConfig{});
    engine_.tokenizer = std::make_unique<DigitTokenizer>();
    sampling_.sample_logits = [sampler = engine_.sampler.get()](const float *logits, size_t vocab) {
      return sampler->Sample(logits, vocab);
    };
    request_.sampling = &sampling_;
    ASSERT_EQ(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
  }
  void UseSingleGraph(const std::string &kind, bool all_rows = false) {
    manifest_.graphs.erase(manifest_.graphs.begin() + 1);
    manifest_.graphs[0].kind = kind;
    for (auto &input : manifest_.graphs[0].inputs) {
      if (input.role == "lmhead_index") {
        input.shape = {ShapeDim{true, 1, {}}};
      }
    }
    if (kind == "llm" && !all_rows) {
      for (auto &output : manifest_.graphs[0].outputs) output.shape.clear();
    }
    auto &entry = manifest_.pipelines[0];
    entry.stages.erase(entry.stages.begin() + 1);
    entry.sharing.clear();
  }
  GraphDecl *MutableGraph(const std::string &id) {
    auto found = std::find_if(manifest_.graphs.begin(), manifest_.graphs.end(),
                              [&id](const auto &graph) { return graph.id == id; });
    return found == manifest_.graphs.end() ? nullptr : &*found;
  }
  int Sample() const {
    return static_cast<int>(std::max_element(output_.logits, output_.logits + output_.logits_size) - output_.logits);
  }
  void Prompt(const std::vector<int32_t> &tokens) {
    ASSERT_EQ(engine_.pipeline->Reset(), MSLLM_SUCCESS);
    ASSERT_EQ(engine_.pipeline->RunPrompt({tokens.data(), tokens.size(), 0}, &output_), MSLLM_SUCCESS);
  }
  void Decode(int32_t token, int position) {
    ASSERT_EQ(engine_.pipeline->RunStep({&token, 1, position}, &output_), MSLLM_SUCCESS);
  }
  void PromptBatch(const std::vector<int32_t> &tokens) {
    ASSERT_EQ(engine_.pipeline->Reset(), MSLLM_SUCCESS);
    engine_.sampler->Reset();
    PipelineRequest request = request_;
    request.input_ids = tokens.data();
    request.input_len = tokens.size();
    ASSERT_EQ(engine_.pipeline->RunPrompt(request, &output_), MSLLM_SUCCESS);
  }
  MSLlmStatus StepBatch(int32_t anchor, int position) {
    PipelineRequest request = request_;
    request.input_ids = &anchor;
    request.input_len = 1;
    request.position = position;
    return engine_.pipeline->RunStep(request, &output_);
  }
  std::vector<int32_t> Tokens() const {
    if (output_.generated_token_count == 0) {
      return {};
    }
    return {output_.generated_token_ids, output_.generated_token_ids + output_.generated_token_count};
  }
  void PrepareEngine(pipeline::InternalEngine *engine, int max_new) {
    engine->pipeline = std::make_unique<pipeline::Pipeline>();
    ASSERT_EQ(engine->pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
    engine->tokenizer = std::make_unique<DigitTokenizer>();
    engine->sampler = std::make_unique<Sampler>(MSLlmGenerateConfig{});
    engine->gen_config.max_new_tokens = max_new;
    engine->state.store(pipeline::EngineState::Value::kReady);
  }
  GraphManifest manifest_;
  ModelResources resources_;
  pipeline::InternalEngine engine_;
  PipelineOutput output_;
  size_t sample_calls_ = 0;
  SamplingParams sampling_;
  PipelineRequest request_;
};
TEST_F(DFlashTest, GraphSampledArTokensPreserveHistoryAndResetBetweenRequests) {
  static const bool registered =
    GraphNodeFactory::Instance().Register("test_sampled", [] { return std::make_unique<SampledOutputNode>(); });
  ASSERT_TRUE(registered);
  UseSingleGraph("llm");
  manifest_.graphs[0].kind = "test_sampled";
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 6);
  ASSERT_TRUE(engine.pipeline->on_device_sampling());
  ASSERT_GT(engine.pipeline->sample_vocab(), 0);
  engine.in_graph_sampler = std::make_unique<InGraphSampler>(true);
  auto *tokenizer = static_cast<DigitTokenizer *>(engine.tokenizer.get());
  tokenizer->stop = 4;
  tokenizer->prompt_tokens.assign(9, 0);  // Two chunks, one sampled prefill result.
  const auto handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  char text[32] = {};
  ASSERT_EQ(MSLLMGenerate(handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  EXPECT_STREQ(text, "23");
  StreamCapture capture;
  capture.handle = handle;
  ASSERT_EQ(MSLLMStreamGenerate(handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_EQ(capture.chunks, (std::vector<std::string>{"2", "3"}));
  EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_EOS);
}

TEST_F(DFlashTest, SynchronousAbortReturnsPartialTextAndResetsForNextRequest) {
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 6);
  abort_flag_on_run = &engine.abort_flag;
  abort_at_launch = 2;  // Abort during predict, after the prefill token was consumed.
  const auto handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  char text[32] = {};
  EXPECT_EQ(MSLLMGenerate(handle, "prompt", text, sizeof(text)), kMSLLM_ERROR_ABORTED);
  EXPECT_STREQ(text, "1");
  const auto generation = engine.last_generation_id;
  EXPECT_EQ(engine.state.load(), pipeline::EngineState::Value::kReady);
  abort_flag_on_run = nullptr;
  EXPECT_EQ(MSLLMGenerate(handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  EXPECT_STREQ(text, "123456");
  EXPECT_GT(engine.last_generation_id, generation);
  engine.RequestGenerationAbort(generation);
  EXPECT_FALSE(engine.abort_flag.load());
}

TEST_F(DFlashTest, CandidateTokenIdsAreEmbeddedByTargetWithoutBindings) {
  ASSERT_TRUE(manifest_.pipelines[0].bindings.empty());
  Prompt({0});
  Decode(1, 1);
  const auto *embeds = static_cast<const uint16_t *>(last_target_embeddings.data);
  const auto hidden = last_target_embeddings.attr.shape.back();
  for (size_t row = 0; row < 4; ++row) EXPECT_EQ(Fp16BitsToFp32(embeds[row * hidden]), row + 1);
  EXPECT_EQ(Sample(), 2);
}

TEST_F(DFlashTest, MissingVerificationDoesNotPublishCandidatesAsGeneratedTokens) {
  manifest_.pipelines[0].stages.pop_back();
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 6);
  StreamCapture capture;
  capture.handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  EXPECT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_EQ(capture.text, "1");
  EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_ERROR);
  EXPECT_EQ(launches, (std::vector<std::string>{"target8@0", "predict4@1"}));
}

TEST_F(DFlashTest, SkippedPredictFailsWhenTargetPreparesItsInput) {
  manifest_.pipelines[0].stages[1].when = StageCondition::kHasImages;
  ASSERT_EQ(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
  PromptBatch({0});
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{1}));
  EXPECT_NE(StepBatch(1, 1), MSLLM_SUCCESS);
  EXPECT_EQ(output_.generated_token_count, 0);
  EXPECT_EQ(launches, (std::vector<std::string>{"target8@0"}));
}

TEST_F(DFlashTest, PrefillMergedGraphRunsOncePerChunk) {
  Prompt({0, 1, 2, 3, 4, 5, 6, 0, 1});
  EXPECT_EQ(Sample(), 2);
  EXPECT_EQ(launches, (std::vector<std::string>{"target8@0", "target8@8"}));
}
TEST_F(DFlashTest, FailedPredictCanBeRetriedAtSamePosition) {
  Prompt({0});
  fail_next = true;
  int32_t token = 1;
  EXPECT_EQ(engine_.pipeline->RunStep({&token, 1, 1}, &output_), MSLLM_ERROR_INFERENCE);
  Decode(1, 1);
  EXPECT_EQ(Sample(), 2);
}

TEST_F(DFlashTest, PredictRequiresSharedKvInputs) {
  manifest_.pipelines.front().sharing.clear();
  pipeline::Pipeline candidate;
  EXPECT_EQ(candidate.Compile({&manifest_, &resources_, 0}), MSLLM_ERROR_INVALID_ARGS);
}

TEST_F(DFlashTest, DuplicateSharedDestinationIsRejected) {
  auto &links = manifest_.pipelines[0].sharing;
  links.push_back(links.front());
  pipeline::Pipeline candidate;
  EXPECT_NE(candidate.Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, CyclicSharedProvidersAreRejected) {
  manifest_.pipelines[0].sharing.push_back({"cycle", "predict", {"past_key_0"}, "prefill", {"draft_past_key_0"}});
  pipeline::Pipeline candidate;
  EXPECT_NE(candidate.Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, SharingRequiresDonorStageBeforeBorrower) {
  auto &stages = manifest_.pipelines[0].stages;
  std::swap(stages[0], stages[1]);
  EXPECT_NE(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, VerificationUsesTargetTableWhenDraftEmbeddingsDiffer) {
  auto &links = manifest_.pipelines[0].sharing;
  for (auto &link : links) {
    for (size_t i = link.to_inputs.size(); i-- > 0;) {
      if (link.to_inputs[i] == "embedding_weight") {
        link.to_inputs.erase(link.to_inputs.begin() + i);
        link.from_inputs.erase(link.from_inputs.begin() + i);
      }
    }
  }
  for (auto &input : MutableGraph("predict")->inputs) {
    if (input.role == "embedding_weight") {
      input.table = "assets/draft_embedding.bin";
    }
  }
  ASSERT_EQ(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
  Prompt({0});
  Decode(1, 1);
  EXPECT_EQ(Sample(), 2);
  const auto *embeds = static_cast<const uint16_t *>(last_target_embeddings.data);
  const auto hidden = last_target_embeddings.attr.shape.back();
  for (size_t row = 0; row < 4; ++row) {
    for (int64_t col = 0; col < hidden; ++col) {
      EXPECT_EQ(Fp16BitsToFp32(embeds[row * hidden + col]), row + 1);
    }
  }
}

void RenameContract(GraphManifest *manifest) {
  auto &entry = manifest->pipelines[0];
  for (auto &graph : manifest->graphs) {
    for (auto &port : graph.inputs) {
      const std::string name = "port_" + std::to_string(&port - graph.inputs.data());
      for (auto &link : entry.sharing) {
        for (const auto &stage : entry.stages) {
          if (stage.graph != graph.id) {
            continue;
          }
          if (link.from_stage == stage.id) {
            std::replace(link.from_inputs.begin(), link.from_inputs.end(), port.name, name);
          }
          if (link.to_stage == stage.id) {
            std::replace(link.to_inputs.begin(), link.to_inputs.end(), port.name, name);
          }
        }
      }
      for (auto &binding : entry.bindings) {
        for (const auto &stage : entry.stages) {
          if (stage.graph == graph.id && stage.id == binding.to_stage && binding.to_input == port.name) {
            binding.to_input = name;
          }
        }
      }
      port.name = name;
    }
    const std::string id = "model_" + std::to_string(&graph - manifest->graphs.data());
    for (auto &stage : entry.stages) {
      if (stage.graph == graph.id) {
        stage.graph = id;
      }
    }
    graph.id = id;
  }
}

TEST_F(DFlashTest, MalformedPipelineSharingIsRejectedDuringLoad) {
  for (const auto *name :
       {"unknown_stage", "unknown_input", "duplicate", "self", "reverse", "bad_array", "zero_limit", "large_limit"}) {
    std::ifstream file(std::string(DFLASH_FIXTURE) + "/invalid_" + name + ".json");
    ASSERT_TRUE(file.good());
    const std::string json((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    GraphManifest parsed;
    std::string error;
    EXPECT_NE(ParseGraphManifest(json, &parsed, &error), MSLLM_SUCCESS) << name;
    EXPECT_FALSE(error.empty()) << name;
  }
}
TEST_F(DFlashTest, WholeBindingStillRequiresPassthroughInput) {
  BindingDecl binding;
  binding.id = "invalid_candidate_embeddings";
  binding.from_stage = "predict";
  binding.from_output = "logits";
  binding.to_stage = "verify";
  binding.to_input = "inputs_embeds";
  binding.mode = BindingMode::kWhole;
  manifest_.pipelines[0].bindings.push_back(binding);
  pipeline::Pipeline candidate;
  EXPECT_NE(candidate.Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, KvInputsUseInplacePortsWithoutKind) {
  std::ifstream file(std::string(DFLASH_FIXTURE) + "/manifest.json");
  ASSERT_TRUE(file.good());
  std::string json((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  EXPECT_EQ(json.find("\"kind\": \"key\""), std::string::npos);
  EXPECT_EQ(json.find("\"kind\": \"val\""), std::string::npos);
  GraphManifest parsed;
  std::string error;
  ASSERT_EQ(ParseGraphManifest(json, &parsed, &error), MSLLM_SUCCESS) << error;
  size_t cache_count = 0;
  for (const auto &graph : parsed.graphs) {
    for (const auto &input : graph.inputs) {
      if (input.role != kRoleKvCache) {
        continue;
      }
      EXPECT_EQ(input.feed, Feed::kNone);
      EXPECT_TRUE(input.inplace);
      ++cache_count;
    }
  }
  EXPECT_EQ(cache_count, 6U);
}
TEST_F(DFlashTest, SharedTensorShapeMismatchIsRejected) {
  auto &graph = *MutableGraph("predict");
  graph.dims["kv_heads"] = 2;
  pipeline::Pipeline candidate;
  EXPECT_NE(candidate.Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, InvalidMaskIsRejectedDuringNodeBuild) {
  MutableGraph("predict")->options.mask_token_id = 8;
  pipeline::Pipeline candidate;
  EXPECT_NE(candidate.Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, MismatchedVerificationGearFailsBeforeTargetLaunch) {
  MutableGraph("target")->gears.at("verify").vars["seq"] = 2;
  ASSERT_EQ(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
  PromptBatch({0});
  EXPECT_NE(StepBatch(1, 1), MSLLM_SUCCESS);
  EXPECT_EQ(output_.generated_token_count, 0);
  EXPECT_EQ(launches, (std::vector<std::string>{"target8@0", "predict4@1"}));
}

TEST_F(DFlashTest, PackedS16S4WeightSizeInfersFullVocabulary) {
  auto graph = *MutableGraph("target");
  graph.options.embedding_format = EmbeddingFormat::kS16S4;
  graph.options.embedding_activation_scale = 128.0f;
  graph.dims["hidden_size"] = 128;
  graph.dims["vocab_size"] = 128;
  for (auto &input : graph.inputs) {
    if (input.role != "embedding_weight") {
      continue;
    }
    input.dtype = TensorDtype::kInt8;
    input.shape = {ShapeDim{true, 128, {}}, ShapeDim{true, 64, {}}};
  }
  DFlashGraphNode node;
  // Packed weights hold two 4-bit values per byte. Inferring vocab=32 would
  // fail the S16S4 tile contract; the correct value is 128.
  EXPECT_EQ(node.Init(graph, &resources_, 0), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, GearVariablesAndNestedWeightPathsReachExecutorPlan) {
  DFlashGraphNode node;
  auto graph = *MutableGraph("target");
  graph.weights = "target/SubGraph_0.weight";
  ASSERT_EQ(node.Init(graph, &resources_, 0), MSLLM_SUCCESS);
  EXPECT_EQ(node.plan().source.weight_entry, "target/SubGraph_0.weight");
  for (const auto &gear : node.plan().gears) {
    EXPECT_EQ(gear.output_shapes[0][1], gear.seq);
    EXPECT_EQ(gear.output_shapes[0][2], graph.dims.at("vocab_size"));
  }
}
TEST_F(DFlashTest, ThreeStagesAndDraftLogitsHandoff) {
  ASSERT_EQ(manifest_.pipelines[0].stages.size(), 3);
  EXPECT_EQ(manifest_.pipelines[0].stages.back().id, "verify");
  EXPECT_TRUE(manifest_.pipelines[0].bindings.empty());
  EXPECT_EQ(MutableGraph("predict")->outputs[0].name, "logits");
  EXPECT_EQ(manifest_.graphs.size(), 2);
}
TEST_F(DFlashTest, StageIdsAreIdentityLabels) {
  auto &entry = manifest_.pipelines[0];
  for (auto &stage : entry.stages) {
    const std::string renamed = "renamed_" + stage.id;
    for (auto &binding : entry.bindings) {
      if (binding.from_stage == stage.id) {
        binding.from_stage = renamed;
      }
      if (binding.to_stage == stage.id) {
        binding.to_stage = renamed;
      }
    }
    for (auto &sharing : entry.sharing) {
      if (sharing.from_stage == stage.id) {
        sharing.from_stage = renamed;
      }
      if (sharing.to_stage == stage.id) {
        sharing.to_stage = renamed;
      }
    }
    stage.id = renamed;
  }
  pipeline::Pipeline candidate;
  EXPECT_EQ(candidate.Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, TargetUsesOnlyPrefillAndVerifyGears) {
  const auto &gears = MutableGraph("target")->gears;
  EXPECT_EQ(gears.size(), 2);
  EXPECT_EQ(gears.count("decode"), 0);
}
TEST_F(DFlashTest, SingleRemainingTokenStillUsesBlockGear) {
  Prompt(std::vector<int32_t>(31, 0));
  launches.clear();
  Decode(1, 31);
  EXPECT_EQ(Sample(), 2);
  EXPECT_EQ(launches, (std::vector<std::string>{"predict4@31", "target4@31"}));
}
TEST_F(DFlashTest, InsufficientPaddingCapacityIsRejected) {
  MutableGraph("target")->options.logical_context_length = 40;
  pipeline::Pipeline candidate;
  EXPECT_NE(candidate.Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, VerificationKeepsBlockMetadataInsideTarget) {
  Prompt({0});
  Decode(1, 1);
  ASSERT_EQ(output_.logits_rows, 4);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(GreedyArgMax(output_.logits + i * output_.logits_size, output_.logits_size), i + 2);
  }
  Decode(2, 2);  // Pipeline calls always execute rounds, irrespective of old logits.
  EXPECT_EQ(launches.size(), 5);
}
TEST_F(DFlashTest, EveryStepExecutesGraphsAndReturnsTheWholeAcceptedBatch) {
  PromptBatch({0});
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{1}));
  ASSERT_EQ(StepBatch(1, 1), MSLLM_SUCCESS);
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{2, 3, 4, 5}));
  EXPECT_EQ(launches, (std::vector<std::string>{"target8@0", "predict4@1", "target4@1"}));
  ASSERT_EQ(StepBatch(5, 5), MSLLM_SUCCESS);
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{6, 0, 1, 2}));
  EXPECT_EQ(launches[3], "predict4@5");
  EXPECT_EQ(launches[4], "target4@5");
}

TEST_F(DFlashTest, BatchAcceptanceHandlesEveryRejectionOffsetAndBonus) {
  for (int reject = -1; reject < 4; ++reject) {
    bad_proposal = reject;
    PromptBatch({0, 1, 2});
    EXPECT_EQ(Tokens(), (std::vector<int32_t>{3}));
    int position = 3;
    int anchor = 3;
    while (position + 1 < logical_limit) {
      const auto before = launches.size();
      ASSERT_EQ(StepBatch(anchor, position), MSLLM_SUCCESS);
      ASSERT_GT(output_.generated_token_count, 0);
      EXPECT_EQ(launches.size(), before + 2);
      for (auto token : Tokens()) EXPECT_EQ(token, (++position) % 7);
      anchor = output_.generated_token_ids[output_.generated_token_count - 1];
    }
    EXPECT_EQ(position, logical_limit - 1);
  }
}

TEST_F(DFlashTest, HostCallbackControlsAcceptanceAndStopsAtMismatch) {
  sampling_.sample_logits = [this](const float *logits, size_t vocab) {
    ++sample_calls_;
    return sample_calls_ == 3 ? 6 : GreedyArgMax(logits, vocab);
  };
  PromptBatch(std::vector<int32_t>(9, 0));
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{1}));
  EXPECT_EQ(sample_calls_, 1);
  ASSERT_EQ(StepBatch(1, 9), MSLLM_SUCCESS);
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{2, 6}));
  EXPECT_EQ(sample_calls_, 3);
}

TEST_F(DFlashTest, EmptyHostCallbackReturnsRawLogits) {
  sampling_.sample_logits = {};
  PromptBatch({0});
  EXPECT_TRUE(Tokens().empty());
  ASSERT_NE(output_.logits, nullptr);
  EXPECT_EQ(output_.logits_rows, 1);
  ASSERT_EQ(StepBatch(1, 1), MSLLM_SUCCESS);
  EXPECT_TRUE(Tokens().empty());
  ASSERT_NE(output_.logits, nullptr);
  EXPECT_EQ(output_.logits_rows, 4);
}

TEST_F(DFlashTest, HostCallbackInvalidTokenFailsWithoutPublishingBatch) {
  for (int32_t token : {-1, 8}) {
    sampling_.sample_logits = [token](const float *, size_t) { return token; };
    ASSERT_EQ(engine_.pipeline->Reset(), MSLLM_SUCCESS);
    int32_t prompt = 0;
    PipelineRequest request = request_;
    request.input_ids = &prompt;
    request.input_len = 1;
    EXPECT_EQ(engine_.pipeline->RunPrompt(request, &output_), MSLLM_ERROR_INFERENCE);
    EXPECT_EQ(output_.generated_token_count, 0);
    Prompt({0});
    EXPECT_EQ(StepBatch(1, 1), MSLLM_ERROR_INFERENCE);
    EXPECT_EQ(output_.generated_token_count, 0);
  }
}

TEST_F(DFlashTest, AcceptanceStopsBeforeRejectedRowsAffectSamplerHistory) {
  engine_.sampler->SetFrequencyPenalty(10);
  for (int reject : {1, 2, 3}) {
    bad_proposal = reject;
    Sampler oracle{MSLlmGenerateConfig{}};
    oracle.SetFrequencyPenalty(10);
    PromptBatch({0});
    ASSERT_EQ(oracle.Sample(output_.logits, output_.logits_size), 1);
    ASSERT_EQ(StepBatch(1, 1), MSLLM_SUCCESS);
    ASSERT_EQ(output_.generated_token_count, static_cast<size_t>(reject));
    const size_t vocab = output_.logits_size;
    for (size_t row = 0; row < output_.generated_token_count; ++row) {
      EXPECT_EQ(output_.generated_token_ids[row], oracle.Sample(output_.logits + row * vocab, vocab));
    }
    const int32_t unused = GreedyArgMax(output_.logits + reject * vocab, vocab);
    ASSERT_GE(unused, 0);
    std::vector<float> probe(vocab, -100);
    probe[0] = -1;
    probe[unused] = 0;
    EXPECT_EQ(engine_.sampler->Sample(probe.data(), vocab), oracle.Sample(probe.data(), vocab));
  }
}

TEST_F(DFlashTest, PublicOutputBudgetTruncatesAcceptedBatch) {
  for (int budget : {1, 2, 3, 4, 5}) {
    pipeline::InternalEngine engine;
    PrepareEngine(&engine, budget);
    StreamCapture capture;
    capture.handle = reinterpret_cast<MSLLMModelHandle>(&engine);
    ASSERT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
    EXPECT_EQ(capture.text, std::string("12345").substr(0, budget));
    EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_MAX_OUTPUT_LENGTH);
    char text[16] = {};
    ASSERT_EQ(MSLLMGenerate(capture.handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
    EXPECT_EQ(text, std::string("12345").substr(0, budget));
  }
}

TEST_F(DFlashTest, PublicOutputBudgetPrecedesEosInDiscardedBatchSuffix) {
  for (int stop : {3, 4, 5}) {
    pipeline::InternalEngine engine;
    PrepareEngine(&engine, 2);
    static_cast<DigitTokenizer *>(engine.tokenizer.get())->stop = stop;
    StreamCapture capture;
    capture.handle = reinterpret_cast<MSLLMModelHandle>(&engine);
    ASSERT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
    EXPECT_EQ(capture.text, "12");
    EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_MAX_OUTPUT_LENGTH);
    char text[16] = {};
    ASSERT_EQ(MSLLMGenerate(capture.handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
    EXPECT_STREQ(text, "12");
  }
}

TEST_F(DFlashTest, PipelineReturnsStopTokensForGenerationLayerToHandle) {
  auto *tokenizer = static_cast<DigitTokenizer *>(engine_.tokenizer.get());
  tokenizer->stop = 1;
  PromptBatch({0});
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{1}));
  tokenizer->stop = 3;
  ASSERT_EQ(StepBatch(1, 1), MSLLM_SUCCESS);
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{2, 3, 4, 5}));
}

TEST_F(DFlashTest, PublicArAndDFlashStopAtEachBatchPosition) {
  pipeline::InternalEngine speculative_engine;
  PrepareEngine(&speculative_engine, 8);
  UseSingleGraph("llm");
  pipeline::InternalEngine ar_engine;
  PrepareEngine(&ar_engine, 8);
  for (auto *engine : {&speculative_engine, &ar_engine}) {
    for (int stop : {1, 2, 3, 4, 5}) {
      static_cast<DigitTokenizer *>(engine->tokenizer.get())->stop = stop;
      StreamCapture capture;
      capture.handle = reinterpret_cast<MSLLMModelHandle>(engine);
      ASSERT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
      const auto expected = std::string("12345").substr(0, stop - 1);
      EXPECT_EQ(capture.text, expected);
      EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_EOS);
      char text[16] = {};
      ASSERT_EQ(MSLLMGenerate(capture.handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
      EXPECT_EQ(text, expected);
    }
  }
}

TEST_F(DFlashTest, BatchTailIgnoresPaddedLogitsAndOverwritesRejectedCache) {
  for (int reject : {-1, 1}) {
    bad_proposal = reject;
    PromptBatch(std::vector<int32_t>(29, 0));
    EXPECT_EQ(Tokens(), (std::vector<int32_t>{1}));
    launches.clear();
    ASSERT_EQ(StepBatch(1, 29), MSLLM_SUCCESS);
    if (reject == -1) {
      EXPECT_EQ(Tokens(), (std::vector<int32_t>{2, 3}));
    } else {
      EXPECT_EQ(Tokens(), (std::vector<int32_t>{2}));
      ASSERT_EQ(StepBatch(2, 30), MSLLM_SUCCESS);
      EXPECT_EQ(Tokens(), (std::vector<int32_t>{3}));
      EXPECT_EQ(launches[2], "predict4@30");
    }
    EXPECT_EQ(launches[0], "predict4@29");
    EXPECT_EQ(launches.size(), reject == -1 ? 2 : 4);
  }
}

TEST_F(DFlashTest, BatchRequestResetsAndRecoversAfterFailure) {
  PromptBatch({0});
  fail_next = true;
  EXPECT_NE(StepBatch(1, 1), MSLLM_SUCCESS);
  EXPECT_EQ(output_.generated_token_count, 0);
  PromptBatch({3});
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{4}));
  ASSERT_EQ(StepBatch(4, 1), MSLLM_SUCCESS);
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{5, 6, 0, 1}));
}

TEST_F(DFlashTest, BatchSupportsAnotherManifestAndUnalignedContext) {
  std::string error;
  ASSERT_EQ(LoadModelResources(std::string(DFLASH_FIXTURE) + "/alternate", &resources_, &manifest_, &error),
            MSLLM_SUCCESS)
    << error;
  logical_limit = 47;
  for (auto &graph : manifest_.graphs) graph.options.logical_context_length = logical_limit;
  RenameContract(&manifest_);
  ASSERT_EQ(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
  for (int reject : {-1, 1, 3, 5}) {
    bad_proposal = reject;
    PromptBatch({0, 1, 2});
    int position = 3;
    int anchor = 3;
    while (position + 1 < logical_limit) {
      ASSERT_EQ(StepBatch(anchor, position), MSLLM_SUCCESS);
      ASSERT_GT(output_.generated_token_count, 0);
      for (auto token : Tokens()) EXPECT_EQ(token, (++position) % 11);
      anchor = output_.generated_token_ids[output_.generated_token_count - 1];
    }
  }
}

TEST_F(DFlashTest, OnlyFinalPromptChunkUpdatesSamplerHistory) {
  soft_logits = true;
  engine_.sampler->SetFrequencyPenalty(10.0f);
  Sampler oracle{MSLlmGenerateConfig{}};
  oracle.SetFrequencyPenalty(10.0f);
  // The exported DFlash pipeline has one prefill stage with multiple chunks.
  PromptBatch({0, 1, 2, 3, 4, 5, 6, 0, 1});
  EXPECT_EQ(launches, (std::vector<std::string>{"target8@0", "target8@8"}));
  ASSERT_EQ(output_.generated_token_count, 1);
  EXPECT_EQ(output_.generated_token_ids[0], oracle.Sample(output_.logits, output_.logits_size));
  const float tied[] = {1, 1, 1, 1, 1, 1, 1, 1};
  EXPECT_EQ(engine_.sampler->Sample(tied, 8), oracle.Sample(tied, 8));
}
TEST_F(DFlashTest, ZeroImageStageDoesNotSuppressTheActualFinalOutput) {
  auto unused = manifest_.pipelines[0].stages.front();
  unused.id = "empty_images";
  unused.iterate = IterationMode::kPerImage;
  manifest_.pipelines[0].stages.push_back(unused);
  ASSERT_EQ(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
  PromptBatch({0});
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{1}));
  EXPECT_EQ(launches.size(), 1);
}
TEST_F(DFlashTest, PublicCancellationDuringGraphExecutionDiscardsReturnedBatch) {
  for (size_t abort_at : {size_t{1}, size_t{3}}) {
    launches.clear();
    pipeline::InternalEngine engine;
    PrepareEngine(&engine, 8);
    abort_flag_on_run = &engine.abort_flag;
    abort_at_launch = abort_at;
    StreamCapture capture;
    capture.handle = reinterpret_cast<MSLLMModelHandle>(&engine);
    ASSERT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
    EXPECT_EQ(capture.text, abort_at == 1 ? "" : "1");
    EXPECT_EQ(capture.finish, kMSLLM_STOPPED_BY_USER);
    abort_flag_on_run = nullptr;
    char text[16] = {};
    ASSERT_EQ(MSLLMGenerate(capture.handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
    EXPECT_STREQ(text, "12345601");
  }
}
TEST_F(DFlashTest, PublicBatchStopsAtBudgetAndAtImmediateEos) {
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 3);
  StreamCapture capture;
  capture.handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  ASSERT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_EQ(capture.chunks, (std::vector<std::string>{"1", "23"}));
  EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_MAX_OUTPUT_LENGTH);
  launches.clear();
  static_cast<DigitTokenizer *>(engine.tokenizer.get())->stop = 1;
  capture.text.clear();
  capture.chunks.clear();
  ASSERT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_TRUE(capture.chunks.empty());
  EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_EOS);
  EXPECT_EQ(launches.size(), 1);
}
TEST_F(DFlashTest, PublicBatchHonorsContextLimitAndOutputLimitPrecedence) {
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 0);
  StreamCapture capture;
  capture.handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  ASSERT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_EQ(capture.text.size(), 31);
  EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_MAX_CONTEXT_LENGTH);
  engine.gen_config.max_new_tokens = 31;
  capture.text.clear();
  capture.chunks.clear();
  ASSERT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_EQ(capture.text.size(), 31);
  EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_MAX_OUTPUT_LENGTH);
}

TEST_F(DFlashTest, GraphKindsSelectBatchProcessingWithoutAlgorithmSelectors) {
  std::ifstream file(std::string(DFLASH_FIXTURE) + "/manifest.json");
  const std::string json((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  EXPECT_EQ(json.find("speculative_algorithm"), std::string::npos);
  EXPECT_EQ(json.find("decoding"), std::string::npos);
  EXPECT_EQ(manifest_.graphs[0].kind, "dflash_target");
  EXPECT_EQ(manifest_.graphs[1].kind, "dflash_predict");
  PromptBatch({0});
  ASSERT_EQ(StepBatch(1, 1), MSLLM_SUCCESS);
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{2, 3, 4, 5}));
}
TEST_F(DFlashTest, GenerationStatsChecksStateAndCallerSize) {
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 1);
  const auto handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  struct ExtendedStats {
    MSLLMGenerationStats stats;
    int64_t extra;
  } extended = {};
  auto &stats = extended.stats;
  stats.struct_size = sizeof(stats);
  EXPECT_EQ(MSLLMGetGenerationStats(nullptr, &stats), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMGetGenerationStats(handle, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMGetGenerationStats(handle, &stats), kMSLLM_ERROR_INVALID_ARGS);
  engine.state.store(pipeline::EngineState::Value::kGenerating);
  EXPECT_EQ(MSLLMGetGenerationStats(handle, &stats), kMSLLM_ERROR_BUSY);
  engine.state.store(pipeline::EngineState::Value::kReady);

  char text[16] = {};
  ASSERT_EQ(MSLLMGenerate(handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  stats.struct_size = offsetof(MSLLMGenerationStats, tpot_ms);
  EXPECT_EQ(MSLLMGetGenerationStats(handle, &stats), kMSLLM_ERROR_BUFFER_TOO_SMALL);
  EXPECT_EQ(stats.output_tokens, 0);
  extended.extra = 42;
  stats.ttft_ms = -1;
  stats.struct_size = sizeof(extended);
  ASSERT_EQ(MSLLMGetGenerationStats(handle, &stats), kMSLLM_SUCCESS);
  EXPECT_EQ(stats.struct_size, sizeof(stats));
  EXPECT_EQ(extended.extra, 42);
  EXPECT_EQ(stats.input_tokens, 1);
  EXPECT_EQ(stats.output_tokens, 1);
  // A mock inference step can complete within one clock tick.
  EXPECT_GE(stats.ttft_ms, 0);
  EXPECT_EQ(stats.tpot_ms, 0);
}

TEST_F(DFlashTest, GenerationStatsResetOnImmediateEos) {
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 6);
  const auto handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  char text[16] = {};
  MSLLMGenerationStats stats = {};
  stats.struct_size = sizeof(stats);
  stats.tpot_ms = -1;
  ASSERT_EQ(MSLLMGenerate(handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  ASSERT_EQ(MSLLMGetGenerationStats(handle, &stats), kMSLLM_SUCCESS);
  EXPECT_EQ(stats.output_tokens, 6);
  EXPECT_GE(stats.tpot_ms, 0);
  static_cast<DigitTokenizer *>(engine.tokenizer.get())->stop = 1;
  ASSERT_EQ(MSLLMGenerate(handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  ASSERT_EQ(MSLLMGetGenerationStats(handle, &stats), kMSLLM_SUCCESS);
  EXPECT_EQ(stats.output_tokens, 0);
  EXPECT_EQ(stats.ttft_ms, 0);
  EXPECT_EQ(stats.tpot_ms, 0);
}

TEST_F(DFlashTest, PublicGenerationStopsAndResetsBetweenRequests) {
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 6);
  const auto handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  char text[64] = {};
  EXPECT_EQ(MSLLMGenerate(handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  EXPECT_STREQ(text, "123456");
  EXPECT_EQ(launches.size(), 5);
  launches.clear();
  auto config = engine.gen_config;
  config.max_new_tokens = 2;
  ASSERT_EQ(MSLLMSetGenerationConfig(handle, config), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMGenerate(handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  EXPECT_STREQ(text, "12");
  EXPECT_EQ(launches.size(), 3);
}
TEST_F(DFlashTest, PublicStreamingHonorsEosAndCancellationAtBatchBoundary) {
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 12);
  const auto handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  auto *tokenizer = static_cast<DigitTokenizer *>(engine.tokenizer.get());
  tokenizer->stop = 4;
  StreamCapture capture;
  capture.handle = handle;
  EXPECT_EQ(MSLLMStreamGenerate(handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_EQ(capture.text, "123");
  EXPECT_EQ(capture.chunks, (std::vector<std::string>{"1", "23"}));
  EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_EOS);
  MSLLMGenerationStats stats = {};
  stats.struct_size = sizeof(stats);
  ASSERT_EQ(MSLLMGetGenerationStats(handle, &stats), kMSLLM_SUCCESS);
  EXPECT_EQ(stats.output_tokens, 3);
  EXPECT_EQ(launches.size(), 3);
  launches.clear();
  tokenizer->stop = -1;
  capture = {};
  capture.handle = handle;
  capture.cancel_after = 2;
  EXPECT_EQ(MSLLMStreamGenerate(handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_EQ(capture.text, "12345");
  EXPECT_EQ(capture.chunks, (std::vector<std::string>{"1", "2345"}));
  EXPECT_EQ(capture.finish, kMSLLM_STOPPED_BY_USER);
  ASSERT_EQ(MSLLMGetGenerationStats(handle, &stats), kMSLLM_SUCCESS);
  EXPECT_EQ(stats.output_tokens, 5);
  EXPECT_EQ(launches.size(), 3);
  EXPECT_EQ(engine.state.load(), pipeline::EngineState::Value::kReady);
}
TEST_F(DFlashTest, PublicStreamingReportsRoundFailureAndRecovers) {
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 3);
  StreamCapture capture;
  capture.handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  MSLLMGenerationStats stats = {};
  stats.struct_size = sizeof(stats);
  char text[16] = {};
  ASSERT_EQ(MSLLMGenerate(capture.handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  ASSERT_EQ(MSLLMGetGenerationStats(capture.handle, &stats), kMSLLM_SUCCESS);
  capture.fail_after = 1;
  EXPECT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_EQ(capture.text, "1");
  EXPECT_EQ(capture.finish, kMSLLM_FINISHED_BY_ERROR);
  EXPECT_EQ(MSLLMGetGenerationStats(capture.handle, &stats), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMGenerate(capture.handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  EXPECT_STREQ(text, "123");
}
TEST_F(DFlashTest, OrdinaryPrefillSelectsLastValidPromptRow) {
  UseSingleGraph("llm");
  ASSERT_EQ(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
  Prompt({0, 1, 4});
  EXPECT_EQ(Sample(), 5);
  EXPECT_EQ(output_.generated_token_count, 0);
  const auto *indices = static_cast<const int32_t *>(last_target_lmhead.data);
  ASSERT_EQ(last_target_lmhead.attr.ElementCount(), 1);
  EXPECT_EQ(indices[0], 2);
  Decode(5, 3);
  EXPECT_EQ(Sample(), 6);
  EXPECT_EQ(*static_cast<const int32_t *>(last_target_lmhead.data), 0);
  EXPECT_EQ(launches, (std::vector<std::string>{"target8@0", "target4@3"}));
}

TEST_F(DFlashTest, OrdinaryLlmRequiresLmheadIndex) {
  LlmGraphNode node;
  EXPECT_EQ(node.Init(*MutableGraph("predict"), &resources_, 0), MSLLM_ERROR_INVALID_ARGS);
}

TEST_F(DFlashTest, DFlashLmheadIndicesSelectAllRowsAcrossGearsAndReset) {
  for (int repeat = 0; repeat < 2; ++repeat) {
    Prompt({0, 1, 4});
    ASSERT_EQ(last_target_lmhead.attr.ElementCount(), 8);
    const auto *prefill = static_cast<const int32_t *>(last_target_lmhead.data);
    for (int32_t row = 0; row < 8; ++row) EXPECT_EQ(prefill[row], row);
    Decode(5, 3);
    ASSERT_EQ(last_target_lmhead.attr.ElementCount(), 4);
    const auto *verify = static_cast<const int32_t *>(last_target_lmhead.data);
    for (int32_t row = 0; row < 4; ++row) EXPECT_EQ(verify[row], row);
  }
}

TEST_F(DFlashTest, OrdinaryLlmKeepsSingleRowOutputContract) {
  UseSingleGraph("llm");
  auto graph = *MutableGraph("target");
  reported_logit_rows = 8;
  LlmGraphNode node;
  ASSERT_EQ(node.Init(graph, &resources_, 0), MSLLM_SUCCESS);
  ASSERT_EQ(node.Build(), MSLLM_SUCCESS);
  EXPECT_NE(node.FinishBuild(), MSLLM_SUCCESS);
}

TEST_F(DFlashTest, DFlashRequiresOneLogitRowPerBlockPosition) {
  reported_logit_rows = 1;
  DFlashGraphNode node;
  ASSERT_EQ(node.Init(*MutableGraph("target"), &resources_, 0), MSLLM_SUCCESS);
  ASSERT_EQ(node.Build(), MSLLM_SUCCESS);
  EXPECT_EQ(node.FinishBuild(), MSLLM_ERROR_INVALID_ARGS);
}

TEST_F(DFlashTest, PublicOrdinaryGenerationCallsPipelineDirectly) {
  UseSingleGraph("llm");
  manifest_.generation = GenerationPolicy{};
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 6);
  char text[16] = {};
  EXPECT_EQ(MSLLMGenerate(reinterpret_cast<MSLLMModelHandle>(&engine), "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  EXPECT_STREQ(text, "123456");
  EXPECT_EQ(launches.size(), 6);
}
TEST_F(DFlashTest, PipelineAcceptsBatchFromIndependentBlockNode) {
  static const bool registered =
    GraphNodeFactory::Instance().Register("test_lookup", [] { return std::make_unique<LookupBlockNode>(); });
  ASSERT_TRUE(registered);
  UseSingleGraph("test_lookup");
  ASSERT_EQ(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
  PromptBatch({0});
  ASSERT_EQ(StepBatch(1, 1), MSLLM_SUCCESS);
  EXPECT_EQ(Tokens(), (std::vector<int32_t>{2, 3, 4, 5}));
  EXPECT_EQ(launches.size(), 2);
}

TEST_F(DFlashTest, InvalidRequestDoesNotPublishPreviousBatch) {
  PromptBatch({0});
  ASSERT_EQ(StepBatch(1, 1), MSLLM_SUCCESS);
  EXPECT_NE(engine_.pipeline->RunPrompt({nullptr, 1, 0}, &output_), MSLLM_SUCCESS);
  EXPECT_EQ(output_.generated_token_count, 0);
  const int32_t token = 0;
  EXPECT_NE(engine_.pipeline->RunPrompt({&token, 1, 0}, nullptr), MSLLM_SUCCESS);
}

TEST_F(DFlashTest, IndependentEnginesOwnSeparateBatchStorage) {
  PromptBatch({0});
  ASSERT_EQ(StepBatch(1, 1), MSLLM_SUCCESS);
  const PipelineOutput first = output_;
  pipeline::InternalEngine other;
  PrepareEngine(&other, 6);
  int32_t prompt = 3;
  PipelineRequest request{&prompt, 1, 0};
  SamplingParams sampling;
  sampling.sample_logits = [sampler = other.sampler.get()](const float *logits, size_t vocab) {
    return sampler->Sample(logits, vocab);
  };
  request.sampling = &sampling;
  PipelineOutput output;
  ASSERT_EQ(other.pipeline->RunPrompt(request, &output), MSLLM_SUCCESS);
  EXPECT_EQ(output.generated_token_ids[0], 4);
  EXPECT_EQ((std::vector<int32_t>{first.generated_token_ids, first.generated_token_ids + first.generated_token_count}),
            (std::vector<int32_t>{2, 3, 4, 5}));
  ASSERT_EQ(engine_.pipeline->Reset(), MSLLM_SUCCESS);
  EXPECT_EQ(output.generated_token_ids[0], 4);
}

TEST_F(DFlashTest, OrdinaryStreamingHonorsCancellationAndResetsSampler) {
  UseSingleGraph("llm");
  manifest_.generation = GenerationPolicy{};
  pipeline::InternalEngine engine;
  PrepareEngine(&engine, 6);
  StreamCapture capture;
  capture.handle = reinterpret_cast<MSLLMModelHandle>(&engine);
  capture.cancel_after = 2;
  EXPECT_EQ(MSLLMStreamGenerate(capture.handle, "prompt", StreamCapture::Receive, &capture), kMSLLM_SUCCESS);
  EXPECT_EQ(capture.text, "12");
  EXPECT_EQ(capture.finish, kMSLLM_STOPPED_BY_USER);
  EXPECT_EQ(launches.size(), 2);
  launches.clear();
  char text[16] = {};
  EXPECT_EQ(MSLLMGenerate(capture.handle, "prompt", text, sizeof(text)), kMSLLM_SUCCESS);
  EXPECT_STREQ(text, "123456");
  EXPECT_EQ(launches.size(), 6);
}
TEST_F(DFlashTest, SpeculativeSamplingMatchesDirectArWithPenalties) {
  pipeline::InternalEngine speculative_engine;
  PrepareEngine(&speculative_engine, 30);
  UseSingleGraph("llm");
  manifest_.generation = GenerationPolicy{};
  pipeline::InternalEngine ar_engine;
  PrepareEngine(&ar_engine, 30);
  soft_logits = true;
  for (auto *engine : {&speculative_engine, &ar_engine}) {
    engine->gen_config.do_sample = true;
    engine->gen_config.temperature = 0.9f;
    engine->gen_config.top_k = 5;
    engine->gen_config.top_p = 0.95f;
    engine->gen_config.repetition_penalty = 1.2f;
    engine->sampler->SetStrategy(MSLLM_SAMPLER_TEMPERATURE);
    engine->sampler->SetPresencePenalty(0.2f);
    engine->sampler->SetFrequencyPenalty(0.1f);
  }
  for (int seed : {1, 123, 456}) {
    speculative_engine.sampler->SetSeed(seed);
    ar_engine.sampler->SetSeed(seed);
    char spec_text[64] = {};
    char ar_text[64] = {};
    EXPECT_EQ(
      MSLLMGenerate(reinterpret_cast<MSLLMModelHandle>(&speculative_engine), "prompt", spec_text, sizeof(spec_text)),
      kMSLLM_SUCCESS);
    EXPECT_EQ(MSLLMGenerate(reinterpret_cast<MSLLMModelHandle>(&ar_engine), "prompt", ar_text, sizeof(ar_text)),
              kMSLLM_SUCCESS);
    EXPECT_STREQ(spec_text, ar_text);
    const std::string expected = ar_text;
    // Reset clears penalty history; explicitly reseed each request for reproducibility.
    speculative_engine.sampler->SetSeed(seed);
    ar_engine.sampler->SetSeed(seed);
    EXPECT_EQ(
      MSLLMGenerate(reinterpret_cast<MSLLMModelHandle>(&speculative_engine), "prompt", spec_text, sizeof(spec_text)),
      kMSLLM_SUCCESS);
    EXPECT_EQ(MSLLMGenerate(reinterpret_cast<MSLLMModelHandle>(&ar_engine), "prompt", ar_text, sizeof(ar_text)),
              kMSLLM_SUCCESS);
    EXPECT_EQ(spec_text, expected);
    EXPECT_EQ(ar_text, expected);
  }
}
TEST_F(DFlashTest, FactoryCreatesDFlashNodesWithoutPipelineContext) {
  EXPECT_NE(GraphNodeFactory::Instance().Create("dflash_target"), nullptr);
  EXPECT_NE(GraphNodeFactory::Instance().Create("dflash_predict"), nullptr);
}

TEST_F(DFlashTest, OrdinaryModelDoesNotValidateUnusedDFlashGraphs) {
  auto unused = manifest_.graphs[1];
  unused.id = "unused_predict";
  UseSingleGraph("llm");
  manifest_.generation = GenerationPolicy{};
  manifest_.graphs.push_back(unused);
  EXPECT_EQ(engine_.pipeline->Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, SharingCannotWriteSameGraphInputThroughAnotherStage) {
  auto duplicate = manifest_.pipelines[0].stages[1];
  duplicate.id = "other_predict_stage";
  manifest_.pipelines[0].stages.push_back(duplicate);
  auto link = manifest_.pipelines[0].sharing.front();
  link.id = "other_stage_same_input";
  link.to_stage = duplicate.id;
  manifest_.pipelines[0].sharing.push_back(link);
  // Different stages reference the same physical input slot.
  pipeline::Pipeline candidate;
  EXPECT_NE(candidate.Compile({&manifest_, &resources_, 0}), MSLLM_SUCCESS);
}
TEST_F(DFlashTest, OverflowingRequestIsRejectedBeforeAnyGraphLaunch) {
  int32_t token = 0;
  EXPECT_EQ(engine_.pipeline->RunPrompt({&token, std::numeric_limits<size_t>::max(), 1}, &output_),
            MSLLM_ERROR_INVALID_ARGS);
  EXPECT_TRUE(launches.empty());
}

class PipelineSharingTest : public ::testing::Test {
 protected:
  void SetUp() override {
    static const bool registered_node =
      GraphNodeFactory::Instance().Register("test_shared_binding", [] { return std::make_unique<GraphNodeBase>(); });
    static const bool registered_executor =
      GraphExecutorFactory::Instance().Register("test_shared_binding", [] { return std::make_unique<TestExecutor>(); });
    ASSERT_TRUE(registered_node);
    ASSERT_TRUE(registered_executor);
    manifest_.task = "generation";
    TensorDecl input;
    input.name = "in";
    input.role = kRolePassthrough;
    input.feed = Feed::kWhole;
    input.dtype = TensorDtype::kFp16;
    input.shape = {{true, 1, {}}, {true, 1, {}}, {true, 2, {}}};
    TensorDecl output;
    output.name = "out";
    output.role = kRoleEmbedding;
    output.consume = Consume::kEmbedding;
    for (const char *id : {"source", "donor", "consumer"}) {
      GraphDecl graph;
      graph.id = id;
      graph.kind = "test_shared_binding";
      graph.backend = "test_shared_binding";
      graph.inputs = {input};
      graph.outputs = {output};
      manifest_.graphs.push_back(graph);
    }
    PipelineDecl entry;
    entry.id = manifest_.task;
    entry.stages = {{"source", "source", ""},
                    {"donor", "donor", ""},
                    {"consumer", "consumer", ""},
                    {"consumer_again", "consumer", ""}};
    entry.sharing = {{"shared", "donor", {"in"}, "consumer", {"in"}}};
    entry.bindings = {{"fill", "source", "out", "donor", "in", BindingMode::kWhole}};
    manifest_.pipelines.push_back(entry);
  }

  MSLlmStatus Compile() {
    ModelResources resources;
    pipeline::Pipeline candidate;
    return candidate.Compile({&manifest_, &resources, 0});
  }

  GraphManifest manifest_;
};

TEST_F(PipelineSharingTest, WholeBindingCanFillSharingDonor) { EXPECT_EQ(Compile(), MSLLM_SUCCESS); }

TEST_F(PipelineSharingTest, WholeBindingCannotFillSharingConsumer) {
  manifest_.pipelines[0].bindings[0].to_stage = "consumer";
  EXPECT_EQ(Compile(), MSLLM_ERROR_INVALID_ARGS);
}

TEST_F(PipelineSharingTest, WholeBindingCannotFillConsumerThroughAnotherStage) {
  manifest_.pipelines[0].bindings[0].to_stage = "consumer_again";
  EXPECT_EQ(Compile(), MSLLM_ERROR_INVALID_ARGS);
}

TEST(DFlashSamplerTest, SharedGreedyHandlesEmptyAndTiedRows) {
  const float row[] = {1.0f, 4.0f, 4.0f, -1.0f};
  EXPECT_EQ(GreedyArgMax(row, 4), 1);
  EXPECT_EQ(GreedyArgMax(row, 0), -1);
  EXPECT_EQ(GreedyArgMax(nullptr, 4), -1);
}
}  // namespace
}  // namespace mslite_llm
