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
// Engine-level LoRA contract: MSLLMBuildModel fixes the LoRA identity of the
// base package, MSLLMSetLora validates an adapter .msl against it and copies
// its weights into the graph inputs, MSLLMResetLora zeroes them again. A fake
// executor stands in for the hardware, so the public API is driven end to
// end without a device.

#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

#include "backend/common/graph_executor.h"
#include "graph/graph_node_base.h"
#include "graph/graph_node_factory.h"
#include "llm/llm.h"
#include "llm/llm_types.h"
#include "manifest/msl_format.h"
#include "pipeline/engine_internal.h"
#include "ut/msl_test_util.h"

namespace {

using mslite_llm::ExecutorBuffer;
using mslite_llm::GearDesc;
using mslite_llm::GraphBuildPlan;
using mslite_llm::TensorAttr;
using mslite_llm_test::kPkgBytes;
using mslite_llm_test::kSharedLoraId;
using mslite_llm_test::KvBuilder;
using mslite_llm_test::LoraMslOptions;
using mslite_llm_test::MslResource;
using mslite_llm_test::TempDir;
using mslite_llm_test::TempPath;
using mslite_llm_test::WriteLoraMsl;
using mslite_llm_test::WriteMsl;

constexpr char kBackend[] = "ut_lora_backend";
constexpr char kKind[] = "ut_lora_graph";
constexpr char kModelEntry[] = "graph/model.bin";
constexpr char kVocabEntry[] = "vocab/vocab.bin";
constexpr uint32_t kLoraRank = 16;

// Compiled graph with host buffers only. The latest instance is published
// for the test to inspect the LoRA input it handed out.
class FakeExecutor : public mslite_llm::GraphExecutor {
 public:
  FakeExecutor() { latest = this; }
  ~FakeExecutor() override {
    if (latest == this) {
      latest = nullptr;
    }
  }

  MSLlmStatus Build(const GraphBuildPlan &plan) override {
    size_t total = 0;
    for (const GearDesc &gear : plan.gears) {
      for (size_t i = 0; i < gear.input_dtypes.size(); ++i) {
        const auto &shape = gear.input_shapes[i];
        const size_t width = mslite_llm::TensorDtypeSize(gear.input_dtypes[i]);
        total += std::accumulate(shape.begin(), shape.end(), width, std::multiplies<size_t>());
      }
    }
    storage_.assign(total + sizeof(float), 0);
    inputs_.assign(plan.gears.size(), {});
    size_t offset = 0;
    for (size_t g = 0; g < plan.gears.size(); ++g) {
      const GearDesc &gear = plan.gears[g];
      for (size_t i = 0; i < gear.input_dtypes.size(); ++i) {
        TensorAttr attr;
        attr.dtype = gear.input_dtypes[i];
        attr.dtype_known = true;
        attr.shape = gear.input_shapes[i];
        attr.bytes = attr.ElementCount() * mslite_llm::TensorDtypeSize(attr.dtype);
        inputs_[g].push_back({attr, storage_.data() + offset});
        offset += attr.bytes;
      }
    }
    // Shared inputs are one tensor across gears.
    for (const size_t index : plan.shared_inputs) {
      for (size_t g = 1; g < inputs_.size(); ++g) {
        inputs_[g][index] = inputs_[0][index];
      }
    }
    TensorAttr out;
    out.dtype = mslite_llm::TensorDtype::kFp32;
    out.dtype_known = true;
    out.shape = {1};
    out.bytes = sizeof(float);
    for (size_t g = 0; g < plan.gears.size(); ++g) {
      outputs_.push_back({out, storage_.data() + total});
    }
    return MSLLM_SUCCESS;
  }

  ExecutorBuffer Input(size_t gear, size_t index) override {
    return gear < inputs_.size() && index < inputs_[gear].size() ? inputs_[gear][index] : ExecutorBuffer{};
  }
  ExecutorBuffer Output(size_t gear, size_t index) override {
    return gear < outputs_.size() && index == 0 ? outputs_[gear] : ExecutorBuffer{};
  }
  MSLlmStatus Run(size_t gear) override {
    (void)gear;
    return MSLLM_SUCCESS;
  }
  MSLlmStatus Reset() override { return MSLLM_SUCCESS; }

  // The lora_weights input is slot 0 of the LoRA test graphs.
  const uint8_t *LoraData() const { return static_cast<const uint8_t *>(inputs_[0][0].data); }

  static FakeExecutor *latest;

 private:
  std::vector<uint8_t> storage_;
  std::vector<std::vector<ExecutorBuffer>> inputs_;
  std::vector<ExecutorBuffer> outputs_;
};

FakeExecutor *FakeExecutor::latest = nullptr;

// The node of the test graph: no tables, no capability beyond the defaults.
class FakeNode : public mslite_llm::GraphNodeBase {};

void EnsureRegistered() {
  static std::once_flag once;
  std::call_once(once, [] {
    EXPECT_TRUE(mslite_llm::GraphNodeFactory::Instance().Register(kKind, [] { return std::make_unique<FakeNode>(); }));
    EXPECT_TRUE(
      mslite_llm::GraphExecutorFactory::Instance().Register(kBackend, [] { return std::make_unique<FakeExecutor>(); }));
  });
}

// The smallest vocab.bin the BPE codec accepts: one token, no merges.
std::vector<uint8_t> BuildVocabBin() {
  std::vector<uint8_t> out;
  mslite_llm_test::AppendU32(&out, 0x4D534C54);  // "MSLT"
  mslite_llm_test::AppendU32(&out, 1);           // format version
  mslite_llm_test::AppendU32(&out, 0);           // codec: plain BPE
  mslite_llm_test::AppendU32(&out, 1);           // vocab size
  mslite_llm_test::AppendU32(&out, 0xffffffff);  // bos
  mslite_llm_test::AppendU32(&out, 0xffffffff);  // eos
  mslite_llm_test::AppendU32(&out, 0xffffffff);  // pad
  mslite_llm_test::AppendU32(&out, 0xffffffff);  // unk
  mslite_llm_test::AppendU32(&out, 0);           // legacy chat template type
  mslite_llm_test::AppendU32(&out, 1);
  out.push_back('a');
  mslite_llm_test::AppendU32(&out, 0);  // token id
  mslite_llm_test::AppendU32(&out, 0);  // merges
  mslite_llm_test::AppendU32(&out, 0);  // custom chat template payload
  mslite_llm_test::AppendU32(&out, 0);  // stop tokens
  mslite_llm_test::AppendU32(&out, 0);  // suppressed tokens
  return out;
}

struct BaseOptions {
  bool with_lora = true;
  std::string lora_id = kSharedLoraId;
  std::string input_name = mslite_llm::kLoraWeightsInputName;
  uint64_t total_bytes = kPkgBytes;
  std::string meta;  // empty: canonical meta of total_bytes
  bool omit_meta = false;
};

// \p tokenizer_entry: false for the directory layout, whose tokenizer is
// resolved from vocab.bin at the package root.
std::string BaseManifest(bool with_lora, bool tokenizer_entry = true) {
  std::string inputs;
  if (with_lora) {
    inputs = "{\"name\":\"lora_weights\",\"role\":\"lora\",\"dtype\":\"int8\",\"shape\":[32]},";
  }
  inputs += "{\"name\":\"seq_len\",\"role\":\"seq_len\",\"dtype\":\"int32\",\"shape\":[1]}";
  const std::string tokenizer = tokenizer_entry ? ",\"tokenizer\":\"" + std::string(kVocabEntry) + "\"" : "";
  return std::string(
           "{\"format_version\":\"1.0\",\"model\":{\"name\":\"ut_lora\",\"version\":\"1.0.0\","
           "\"task\":\"generation\"") +
         tokenizer + "},\"graphs\":[{\"id\":\"text\",\"kind\":\"" + kKind + "\",\"backend\":\"" + kBackend +
         "\",\"file\":\"" + kModelEntry + "\",\"inputs\":[" + inputs +
         "],\"outputs\":[{\"name\":\"logits\",\"role\":\"logits\"}]}],"
         "\"pipelines\":[{\"id\":\"generation\",\"request\":{},\"stages\":[{\"id\":\"decode\",\"graph\":\"text\","
         "\"iterate\":\"per_step\"}]}]}";
}

bool WriteFile(const std::string &path, const std::vector<uint8_t> &bytes) {
  const std::string data(bytes.begin(), bytes.end());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
  return out.good();
}

// Writes a base model package (container version 1, format 1.0); the caller
// owns the returned temp file.
std::string WriteBaseModel(const BaseOptions &opt) {
  const std::string path = mslite_llm_test::MakeTempPath();
  if (path.empty()) {
    return "";
  }
  KvBuilder kv;
  kv.AddString(mslite_llm::msl_format::key::kPackageKind, mslite_llm::msl_format::package_kind::kBase);
  kv.AddString(mslite_llm::msl_format::key::kModelFormatVersion, mslite_llm::msl_format::kFormatVersionV10);
  std::string meta = opt.meta.empty() ? mslite_llm_test::CanonicalLoraMeta(opt.total_bytes, 0, "int8") : opt.meta;
  if (opt.with_lora) {
    kv.AddBool(mslite_llm::msl_format::key::kLoraPresent, true);
    kv.AddString(mslite_llm::msl_format::key::kLoraInputName, opt.input_name);
    kv.AddUint64(mslite_llm::msl_format::key::kLoraTotalBytes, opt.total_bytes);
    kv.AddUint32(mslite_llm::msl_format::key::kLoraRank, kLoraRank);
    kv.AddString(mslite_llm::msl_format::key::kLoraId, opt.lora_id);
  }
  const std::string manifest = BaseManifest(opt.with_lora);
  std::vector<MslResource> resources;
  resources.push_back({"manifest.json", {manifest.begin(), manifest.end()}});
  resources.push_back({kVocabEntry, BuildVocabBin()});
  resources.push_back({kModelEntry, {0x6f, 0x6d}});
  if (opt.with_lora && !opt.omit_meta) {
    resources.push_back({mslite_llm::kLoraMetaResourceName, mslite_llm_test::MetaBytes(meta)});
  }
  if (!WriteMsl(path, mslite_llm::msl_format::kVersion, kv, resources)) {
    ::unlink(path.c_str());
    return "";
  }
  return path;
}

std::vector<uint8_t> WeightsOf(uint8_t value) { return std::vector<uint8_t>(kPkgBytes, value); }

std::string WriteAdapter(uint8_t value, const std::string &lora_id = kSharedLoraId) {
  LoraMslOptions opt;
  opt.weights = WeightsOf(value);
  opt.lora_id_override = lora_id;
  return WriteLoraMsl(opt);
}

bool LoraInputEquals(const std::vector<uint8_t> &expected) {
  const uint8_t *data = FakeExecutor::latest->LoraData();
  return data != nullptr && std::memcmp(data, expected.data(), expected.size()) == 0;
}

bool LoraInputIsZero() { return LoraInputEquals(std::vector<uint8_t>(kPkgBytes, 0)); }

// A built LoRA model plus its handle; destroys the handle on scope exit.
class BuiltModel {
 public:
  explicit BuiltModel(const BaseOptions &opt) {
    EnsureRegistered();
    base.path = WriteBaseModel(opt);
    path = base.path;
    handle = MSLLMCreateModel();
  }
  // Adopts a package the caller owns (a directory or a file it cleans up).
  explicit BuiltModel(const std::string &package_path) : path(package_path), handle(MSLLMCreateModel()) {
    EnsureRegistered();
  }
  ~BuiltModel() {
    if (handle != nullptr) {
      MSLLMDestroyModel(&handle);
    }
  }
  BuiltModel(const BuiltModel &) = delete;
  BuiltModel &operator=(const BuiltModel &) = delete;

  MSLLMStatus Build() { return MSLLMBuildModel(handle, path.c_str()); }

  // Single-file package written by the first constructor; empty otherwise.
  TempPath base;
  // Package handed to MSLLMBuildModel.
  std::string path;
  MSLLMModelHandle handle = nullptr;
};

// ─── argument validation ───────────────────────────────────────────────────

TEST(LlmLora, SetLoraAndResetValidateArguments) {
  EXPECT_EQ(MSLLMSetLora(nullptr, "/tmp/x"), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMResetLora(nullptr), kMSLLM_ERROR_INVALID_ARGS);

  auto *handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  TempPath adapter;
  adapter.path = WriteAdapter(0x11);
  ASSERT_FALSE(adapter.path.empty());
  // Not built yet.
  EXPECT_EQ(MSLLMSetLora(handle, adapter.path.c_str()), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMResetLora(handle), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMSetLora(handle, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMSetLora(handle, ""), kMSLLM_ERROR_INVALID_ARGS);
  MSLLMDestroyModel(&handle);
}

TEST(LlmLora, ModelWithoutLoraContractRejectsAdapters) {
  BaseOptions opt;
  opt.with_lora = false;
  BuiltModel model(opt);
  ASSERT_NE(model.handle, nullptr);
  ASSERT_FALSE(model.path.empty());
  ASSERT_EQ(model.Build(), kMSLLM_SUCCESS);

  TempPath adapter;
  adapter.path = WriteAdapter(0x11);
  ASSERT_FALSE(adapter.path.empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, adapter.path.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_ERROR_NOT_SUPPORTED);
}

TEST(LlmLora, BuildModelRejectsAdapterPackage) {
  EnsureRegistered();
  TempPath adapter;
  adapter.path = WriteAdapter(0x11);
  ASSERT_FALSE(adapter.path.empty());
  auto *handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(MSLLMBuildModel(handle, adapter.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  MSLLMDestroyModel(&handle);
}

// ─── binding / reset ───────────────────────────────────────────────────────

TEST(LlmLora, SetLoraCopiesAdapterWeightsAndResetZeroesThem) {
  BuiltModel model(BaseOptions{});
  ASSERT_NE(model.handle, nullptr);
  ASSERT_FALSE(model.path.empty());
  ASSERT_EQ(model.Build(), kMSLLM_SUCCESS);
  ASSERT_NE(FakeExecutor::latest, nullptr);
  // A fresh model starts from the all-zero state; resetting it is a no-op.
  ASSERT_TRUE(LoraInputIsZero());
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_TRUE(LoraInputIsZero());

  TempPath first;
  first.path = WriteAdapter(0x11);
  TempPath second;
  second.path = WriteAdapter(0x22);
  ASSERT_FALSE(first.path.empty());
  ASSERT_FALSE(second.path.empty());
  ASSERT_EQ(MSLLMSetLora(model.handle, first.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_TRUE(LoraInputEquals(WeightsOf(0x11)));
  // Switching adapters between generations overwrites in place.
  ASSERT_EQ(MSLLMSetLora(model.handle, second.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_TRUE(LoraInputEquals(WeightsOf(0x22)));

  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_TRUE(LoraInputIsZero());
  // The model binds again after a reset.
  ASSERT_EQ(MSLLMSetLora(model.handle, first.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_TRUE(LoraInputEquals(WeightsOf(0x11)));
}

// The LoRA contract of a base package lives in the container KV region, so
// an unpacked directory has none: it builds (the lora input stays zeroed)
// but cannot take an adapter until it is packed.
TEST(LlmLora, DirectoryPackageHasNoLoraContract) {
  TempDir dir = mslite_llm_test::MakeTempDir();
  ASSERT_FALSE(dir.path.empty());
  ASSERT_EQ(::mkdir((dir.path + "/graph").c_str(), 0700), 0);
  dir.OwnDir("graph");
  dir.Own("manifest.json");
  dir.Own("vocab.bin");
  dir.Own(kModelEntry);
  const std::string manifest = BaseManifest(true, false);
  ASSERT_TRUE(WriteFile(dir.path + "/manifest.json", {manifest.begin(), manifest.end()}));
  ASSERT_TRUE(WriteFile(dir.path + "/vocab.bin", BuildVocabBin()));
  ASSERT_TRUE(WriteFile(dir.path + "/" + kModelEntry, {0x6f, 0x6d}));

  BuiltModel model(dir.path);
  ASSERT_NE(model.handle, nullptr);
  ASSERT_EQ(model.Build(), kMSLLM_SUCCESS);
  TempPath adapter;
  adapter.path = WriteAdapter(0x33);
  ASSERT_FALSE(adapter.path.empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, adapter.path.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_TRUE(LoraInputIsZero());
  // Nothing is bound, so a reset is a no-op rather than a rejection.
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_TRUE(LoraInputIsZero());
}

// ─── rejected adapters leave the model untouched ───────────────────────────

TEST(LlmLora, RejectedAdaptersKeepTheAllZeroState) {
  BuiltModel model(BaseOptions{});
  ASSERT_NE(model.handle, nullptr);
  ASSERT_FALSE(model.path.empty());
  ASSERT_EQ(model.Build(), kMSLLM_SUCCESS);

  TempPath valid;
  valid.path = WriteAdapter(0x44);
  TempPath other_id;
  other_id.path = WriteAdapter(0x44, std::string(64, 'b'));
  LoraMslOptions size_opt;
  size_opt.weights.assign(64, 0x44);
  size_opt.kv_total_bytes = 64;
  size_opt.meta = mslite_llm_test::CanonicalLoraMeta(64, 0, "int8");
  TempPath other_size;
  other_size.path = WriteLoraMsl(size_opt);
  LoraMslOptions broken_meta;
  broken_meta.meta = "{not json";
  TempPath bad_meta;
  bad_meta.path = WriteLoraMsl(broken_meta);
  TempPath truncated;
  truncated.path = WriteAdapter(0x44);
  ASSERT_FALSE(truncated.path.empty());
  ASSERT_EQ(::truncate(truncated.path.c_str(), 40), 0);
  ASSERT_FALSE(valid.path.empty());
  ASSERT_FALSE(other_id.path.empty());
  ASSERT_FALSE(other_size.path.empty());
  ASSERT_FALSE(bad_meta.path.empty());

  // The base package itself is not an adapter.
  EXPECT_EQ(MSLLMSetLora(model.handle, model.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(MSLLMSetLora(model.handle, other_id.path.c_str()), kMSLLM_ERROR_MISMATCHED_LORA);
  EXPECT_EQ(MSLLMSetLora(model.handle, other_size.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(MSLLMSetLora(model.handle, bad_meta.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(MSLLMSetLora(model.handle, truncated.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  // A path that is not a package file is an argument error, as for MSLLMBuildModel.
  EXPECT_EQ(MSLLMSetLora(model.handle, "/tmp/msllm_ut_missing_adapter.msl"), kMSLLM_ERROR_INVALID_ARGS);
  // A rejected package never reaches the graph inputs and never blocks a
  // valid one afterwards.
  EXPECT_TRUE(LoraInputIsZero());
  EXPECT_EQ(MSLLMSetLora(model.handle, valid.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_TRUE(LoraInputEquals(WeightsOf(0x44)));
}

// ─── the base contract is validated at Build ──────────────────────────────

TEST(LlmLora, BuildModelRejectsBrokenBaseContract) {
  EnsureRegistered();
  struct Case {
    const char *name = nullptr;
    BaseOptions options;
  };
  BaseOptions wrong_name;
  wrong_name.input_name = "other_weights";
  BaseOptions short_id;
  short_id.lora_id = "abc";
  BaseOptions no_meta;
  no_meta.omit_meta = true;
  BaseOptions meta_size;
  meta_size.meta = mslite_llm_test::CanonicalLoraMeta(64, 0, "int8");
  const Case cases[] = {
    {"input_name", wrong_name}, {"lora_id", short_id}, {"missing meta", no_meta}, {"meta size", meta_size}};

  auto *handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  for (const Case &item : cases) {
    TempPath base;
    base.path = WriteBaseModel(item.options);
    ASSERT_FALSE(base.path.empty()) << item.name;
    EXPECT_EQ(MSLLMBuildModel(handle, base.path.c_str()), kMSLLM_ERROR_MODEL_LOAD) << item.name;
  }
  // A rejected Build leaves the handle usable.
  BuiltModel good(BaseOptions{});
  ASSERT_FALSE(good.path.empty());
  ASSERT_EQ(MSLLMBuildModel(handle, good.path.c_str()), kMSLLM_SUCCESS);
  TempPath adapter;
  adapter.path = WriteAdapter(0x55);
  ASSERT_FALSE(adapter.path.empty());
  EXPECT_EQ(MSLLMSetLora(handle, adapter.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_TRUE(LoraInputEquals(WeightsOf(0x55)));
  MSLLMDestroyModel(&handle);
}

// The manifest lora.total_bytes and the graph's lora input size must agree;
// reconciling them at Build keeps an inconsistent package from ever compiling.
TEST(LlmLora, BuildModelRejectsLoraInputSizeMismatch) {
  BaseOptions opt;
  opt.total_bytes = 64;  // KV and meta agree on 64, but the graph input is [32] int8.
  BuiltModel model(opt);
  ASSERT_NE(model.handle, nullptr);
  ASSERT_FALSE(model.path.empty());
  EXPECT_EQ(model.Build(), kMSLLM_ERROR_MODEL_LOAD);
}

TEST(LlmLora, SharedLoraSlotMustBeUniqueAndHaveTheSameSizeAcrossGears) {
  mslite_llm::GraphDecl graph;
  graph.has_gears = true;
  graph.gears["prefill"].vars["seq"] = 64;
  graph.gears["decode"].vars["seq"] = 1;
  mslite_llm::TensorDecl lora;
  lora.name = "lora_weights";
  lora.feed = mslite_llm::Feed::kLora;
  lora.dtype = mslite_llm::TensorDtype::kInt8;
  lora.shape = {{true, 32, {}}};
  graph.inputs.push_back(lora);

  FakeNode shared;
  ASSERT_EQ(shared.Init(graph, nullptr, 0), MSLLM_SUCCESS);
  EXPECT_EQ(shared.LoraBytes(), 32U);
  EXPECT_EQ(shared.plan().shared_inputs, std::vector<size_t>{0});

  lora.name = "other_weights";
  graph.inputs.push_back(lora);
  FakeNode duplicate;
  EXPECT_EQ(duplicate.Init(graph, nullptr, 0), MSLLM_ERROR_INVALID_ARGS);

  graph.inputs.pop_back();
  graph.inputs.front().shape = {{false, 0, {"seq"}}};
  FakeNode inconsistent;
  EXPECT_EQ(inconsistent.Init(graph, nullptr, 0), MSLLM_ERROR_INVALID_ARGS);
}

// The LoRA input byte size multiplies the dtype size by every declared dim; a
// shape whose product overflows size_t must be rejected at plan time instead of
// silently wrapping (mirrors the overflow guard in ResolveInputShapes).
TEST(LlmLora, BuildPlanRejectsLoraInputSizeOverflow) {
  mslite_llm::GraphDecl decl;
  decl.id = "text";
  decl.kind = kKind;
  decl.backend = kBackend;
  decl.has_gears = false;

  mslite_llm::TensorDecl lora;
  lora.name = "lora_weights";
  lora.role = "lora";
  lora.feed = mslite_llm::Feed::kLora;
  lora.dtype = mslite_llm::TensorDtype::kInt8;
  lora.shape.push_back(mslite_llm::ShapeDim{true, static_cast<int64_t>(1) << 62, {}});
  lora.shape.push_back(mslite_llm::ShapeDim{true, 4, {}});
  decl.inputs.push_back(lora);

  FakeNode node;
  EXPECT_EQ(node.Init(decl, nullptr, 0), MSLLM_ERROR_INVALID_ARGS);
}

// ─── concurrency ───────────────────────────────────────────────────────────

TEST(LlmLora, SetLoraAndResetReportBusyWhileTheEngineIsLocked) {
  BuiltModel model(BaseOptions{});
  ASSERT_NE(model.handle, nullptr);
  ASSERT_FALSE(model.path.empty());
  ASSERT_EQ(model.Build(), kMSLLM_SUCCESS);
  TempPath adapter;
  adapter.path = WriteAdapter(0x66);
  ASSERT_FALSE(adapter.path.empty());

  auto *engine = reinterpret_cast<mslite_llm::pipeline::InternalEngine *>(model.handle);
  std::unique_lock<std::mutex> held(engine->engine_mutex, std::try_to_lock);
  ASSERT_TRUE(held.owns_lock());
  EXPECT_EQ(MSLLMSetLora(model.handle, adapter.path.c_str()), kMSLLM_ERROR_BUSY);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_ERROR_BUSY);
  held.unlock();
  EXPECT_EQ(MSLLMSetLora(model.handle, adapter.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_TRUE(LoraInputEquals(WeightsOf(0x66)));
}

}  // namespace
