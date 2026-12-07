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
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backend/common/backend_factory.h"
#include "llm/llm.h"
#include "manifest/model_manifest.h"
#include "manifest/msl_format.h"
#include "pipeline/engine_internal.h"
#include "pipeline/lora_package.h"
#include "ut/fake_backend.h"
#include "ut/llm_test_fixture.h"

namespace allocation_failure {
thread_local bool enabled = false;
thread_local bool exhausted = false;
thread_local size_t target_size = 0;

class Scope {
 public:
  explicit Scope(size_t size) {
    target_size = size;
    exhausted = size == 0;
    enabled = true;
  }
  ~Scope() {
    enabled = false;
    exhausted = false;
  }
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;
};
}  // namespace allocation_failure

// Scoped to this executable and this thread. Once the selected allocation fails,
// all later allocations fail too, including any attempted OOM diagnostic.
void *operator new(size_t size) {
  if (allocation_failure::enabled && (allocation_failure::exhausted || size == allocation_failure::target_size)) {
    allocation_failure::exhausted = true;
    throw std::bad_alloc();
  }
  if (void *result = std::malloc(size == 0 ? 1 : size)) {
    return result;
  }
  throw std::bad_alloc();
}

void *operator new[](size_t size) { return ::operator new(size); }
void operator delete(void *pointer) noexcept { std::free(pointer); }
void operator delete[](void *pointer) noexcept { std::free(pointer); }
#if defined(__cpp_sized_deallocation)
void operator delete(void *pointer, size_t) noexcept { std::free(pointer); }
void operator delete[](void *pointer, size_t) noexcept { std::free(pointer); }
#endif

namespace {

constexpr uint64_t kPkgBytes = 32;
constexpr uint32_t kTestAlignment = 32;
const char kTensorName[] = "/model/layers.0/self_attn/q_proj/lora_a/weight";

struct TempPath {
  std::string path;

  ~TempPath() {
    if (!path.empty()) {
      ::unlink(path.c_str());
    }
  }
};

struct TempDir {
  std::string path;

  ~TempDir() {
    if (path.empty()) {
      return;
    }
    ::unlink((path + "/meta.json").c_str());
    ::unlink((path + "/lora_weights.bin").c_str());
    ::rmdir(path.c_str());
  }
};

struct BackendFactoryGuard {
  ~BackendFactoryGuard() { mslite_llm::SetBackendFactory(nullptr); }
};

std::string MakeTempPath() {
  const char *env = std::getenv("TMPDIR");
  std::string base = (env != nullptr && env[0] != '\0') ? env : "/tmp";
  while (!base.empty() && base.back() == '/') {
    base.pop_back();
  }
  std::string tmpl = base + "/msllm_lora_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  const int fd = ::mkstemp(buf.data());
  if (fd < 0) {
    return "";
  }
  ::close(fd);
  return buf.data();
}

TempDir MakeTempDir() {
  const char *env = std::getenv("TMPDIR");
  std::string base = (env != nullptr && env[0] != '\0') ? env : "/tmp";
  while (!base.empty() && base.back() == '/') {
    base.pop_back();
  }
  std::string tmpl = base + "/msllm_lora_dir_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  char *made = ::mkdtemp(buf.data());
  if (made == nullptr) {
    return {};
  }
  return TempDir{made};
}

void AppendU32(std::vector<uint8_t> *out, uint32_t value) {
  for (int shift = 0; shift < 32; shift += 8) {
    out->push_back(static_cast<uint8_t>((value >> shift) & 0xff));
  }
}

void AppendU64(std::vector<uint8_t> *out, uint64_t value) {
  for (int shift = 0; shift < 64; shift += 8) {
    out->push_back(static_cast<uint8_t>((value >> shift) & 0xff));
  }
}

void AppendKvString(std::vector<uint8_t> *out, const std::string &key, const std::string &value) {
  AppendU32(out, static_cast<uint32_t>(key.size()));
  out->insert(out->end(), key.begin(), key.end());
  AppendU32(out, mslite_llm::msl_format::kTypeString);
  AppendU32(out, static_cast<uint32_t>(value.size()));
  out->insert(out->end(), value.begin(), value.end());
}

void AppendKvUint64(std::vector<uint8_t> *out, const std::string &key, uint64_t value) {
  AppendU32(out, static_cast<uint32_t>(key.size()));
  out->insert(out->end(), key.begin(), key.end());
  AppendU32(out, mslite_llm::msl_format::kTypeUint64);
  AppendU32(out, 8);
  AppendU64(out, value);
}

void AppendKvUint32(std::vector<uint8_t> *out, const std::string &key, uint32_t value) {
  AppendU32(out, static_cast<uint32_t>(key.size()));
  out->insert(out->end(), key.begin(), key.end());
  AppendU32(out, mslite_llm::msl_format::kTypeUint32);
  AppendU32(out, 4);
  AppendU32(out, value);
}

size_t AlignUp(size_t value, size_t alignment) { return (value + alignment - 1) & ~(alignment - 1); }

struct MslResource {
  std::string name;
  std::vector<uint8_t> bytes;
};

bool WriteMsl(const std::string &path, uint32_t version, uint32_t kv_count, const std::vector<uint8_t> &kv,
              const std::vector<MslResource> &resources, uint32_t alignment = kTestAlignment) {
  const size_t table_bytes = resources.size() * mslite_llm::msl_format::kEntrySize;
  const size_t table_end = mslite_llm::msl_format::kHeaderSize + kv.size() + table_bytes;
  std::vector<uint64_t> offsets(resources.size());
  size_t cursor = AlignUp(table_end, alignment);
  for (size_t i = 0; i < resources.size(); ++i) {
    offsets[i] = cursor;
    cursor = AlignUp(cursor + resources[i].bytes.size(), alignment);
  }
  const size_t file_size = cursor;

  std::vector<uint8_t> file(file_size, 0);
  std::copy(std::begin(mslite_llm::msl_format::kMagic), std::end(mslite_llm::msl_format::kMagic), file.begin());
  auto write_u32 = [&file](size_t pos, uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
      file[pos++] = static_cast<uint8_t>((value >> shift) & 0xff);
    }
  };
  auto write_u64 = [&file](size_t pos, uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
      file[pos++] = static_cast<uint8_t>((value >> shift) & 0xff);
    }
  };
  write_u32(mslite_llm::msl_format::kHeaderVersionPos, version);
  write_u32(mslite_llm::msl_format::kHeaderKvCountPos, kv_count);
  write_u32(mslite_llm::msl_format::kHeaderResourceCountPos, static_cast<uint32_t>(resources.size()));
  write_u32(mslite_llm::msl_format::kHeaderAlignmentPos, alignment);

  std::copy(kv.begin(), kv.end(), file.begin() + mslite_llm::msl_format::kHeaderSize);
  uint8_t *table = file.data() + mslite_llm::msl_format::kHeaderSize + kv.size();
  for (size_t i = 0; i < resources.size(); ++i) {
    uint8_t *entry = table + i * mslite_llm::msl_format::kEntrySize;
    const auto &name = resources[i].name;
    const size_t n = std::min(name.size(), mslite_llm::msl_format::kNameSize - 1);
    std::copy_n(name.begin(), n, entry);
    write_u64(static_cast<size_t>(entry + mslite_llm::msl_format::kEntryOffsetPos - file.data()), offsets[i]);
    write_u64(static_cast<size_t>(entry + mslite_llm::msl_format::kEntrySizePos - file.data()),
              resources[i].bytes.size());
    write_u32(static_cast<size_t>(entry + mslite_llm::msl_format::kEntryAccessPos - file.data()),
              mslite_llm::msl_format::kAccessRead);
    if (!resources[i].bytes.empty()) {
      std::copy(resources[i].bytes.begin(), resources[i].bytes.end(), file.begin() + offsets[i]);
    }
  }

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return false;
  }
  out.write(reinterpret_cast<const char *>(file.data()), static_cast<std::streamsize>(file.size()));
  return out.good();
}

std::string CanonicalLoraMeta(uint64_t total_bytes, uint64_t offset, const char *dtype, int32_t rank = 16) {
  return std::string("{\"format_name\":\"mslite_lora\",\"format_version\":\"0.1\",\"num_tensors\":1,\"rank\":") +
         std::to_string(rank) + ",\"tensors\":[{\"dtype\":\"" + dtype + "\",\"name\":\"" + kTensorName +
         "\",\"offset\":" + std::to_string(offset) +
         ",\"shape\":[32,1],\"size\":32}],\"total_bytes\":" + std::to_string(total_bytes) + "}";
}

std::string ForbiddenFieldMeta() {
  return std::string(
           "{\"format_name\":\"mslite_lora\",\"format_version\":\"0.1\",\"group_size\":32,\"num_tensors\":1,"
           "\"rank\":16,\"tensors\":[{\"dtype\":\"int8\",\"name\":\"") +
         kTensorName + "\",\"offset\":0,\"shape\":[32,1],\"size\":32}],\"total_bytes\":32}";
}

struct LoraMslOptions {
  uint32_t container_version = mslite_llm::msl_format::kLoraContainerVersion;
  std::string package_kind = mslite_llm::kPackageKindLora;
  std::string format_version = mslite_llm::msl_format::kFormatVersionV11;
  std::string meta;
  std::string lora_id_override;
  bool include_legacy_digest = false;
  std::vector<uint8_t> weights;
  bool omit_meta = false;
  bool omit_weights = false;
  uint64_t kv_total_bytes = kPkgBytes;
  bool kv_total_bytes_uint32 = false;
};

std::string WriteLoraMsl(const LoraMslOptions &opt) {
  const std::string path = MakeTempPath();
  if (path.empty()) {
    return "";
  }
  std::string meta = opt.meta;
  if (meta.empty()) {
    meta = CanonicalLoraMeta(kPkgBytes, 0, "int8");
  }
  std::vector<uint8_t> meta_bytes(meta.begin(), meta.end());
  std::vector<uint8_t> weights = opt.weights;
  if (weights.empty() && !opt.omit_weights) {
    weights.assign(static_cast<size_t>(kPkgBytes), 0x22);
  }
  const std::string lora_id = opt.lora_id_override.empty() ? std::string(64, 'a') : opt.lora_id_override;

  std::vector<uint8_t> kv;
  uint32_t kv_count = 0;
  auto add_str = [&kv, &kv_count](const char *key, const std::string &value) {
    AppendKvString(&kv, key, value);
    ++kv_count;
  };
  auto add_u64 = [&kv, &kv_count](const char *key, uint64_t value) {
    AppendKvUint64(&kv, key, value);
    ++kv_count;
  };
  add_str(mslite_llm::msl_format::key::kPackageKind, opt.package_kind);
  add_str(mslite_llm::msl_format::key::kModelFormatVersion, opt.format_version);
  add_str(mslite_llm::msl_format::key::kLoraId, lora_id);
  if (opt.include_legacy_digest) {
    add_str("lora.weight_sha256", std::string(64, 'b'));
  }
  if (opt.kv_total_bytes_uint32) {
    AppendKvUint32(&kv, mslite_llm::msl_format::key::kLoraTotalBytes, static_cast<uint32_t>(opt.kv_total_bytes));
    ++kv_count;
  } else {
    add_u64(mslite_llm::msl_format::key::kLoraTotalBytes, opt.kv_total_bytes);
  }

  std::vector<MslResource> resources;
  if (!opt.omit_meta) {
    resources.push_back({mslite_llm::kLoraMetaResourceName, std::move(meta_bytes)});
  }
  if (!opt.omit_weights) {
    resources.push_back({mslite_llm::kLoraWeightsResourceName, std::move(weights)});
  }
  if (!WriteMsl(path, opt.container_version, kv_count, kv, resources)) {
    ::unlink(path.c_str());
    return "";
  }
  return path;
}

std::string SharedMeta() { return CanonicalLoraMeta(kPkgBytes, 0, "int8"); }

std::string SharedLoraId() { return std::string(64, 'a'); }

std::vector<uint8_t> MetaBytes(const std::string &meta) { return {meta.begin(), meta.end()}; }

struct BaseMslOptions {
  uint32_t version = mslite_llm::msl_format::kLoraContainerVersion;
  std::string format_version = "1.1";
  std::string kind = "base_model";
  std::string id = SharedLoraId();
  bool omit_format = false;
  bool omit_kind = false;
  bool omit_id = false;
};

std::string WriteBaseMsl(uint64_t total_bytes, uint64_t meta_bytes, bool explicit_lora_false = false,
                         const BaseMslOptions &options = {}) {
  const std::string path = MakeTempPath();
  if (path.empty()) {
    return "";
  }
  std::vector<uint8_t> kv;
  const std::string meta = CanonicalLoraMeta(meta_bytes, 0, "int8");
  uint32_t count = 0;
  auto add_string = [&kv, &count](const char *key, const std::string &value) {
    AppendKvString(&kv, key, value);
    ++count;
  };
  if (!options.omit_format) add_string(mslite_llm::msl_format::key::kModelFormatVersion, options.format_version);
  if (!options.omit_kind) add_string(mslite_llm::msl_format::key::kPackageKind, options.kind);
  if (!options.omit_id) add_string(mslite_llm::msl_format::key::kLoraId, options.id);
  add_string(mslite_llm::msl_format::key::kLitertPrefillPath, "graph");
  add_string(mslite_llm::msl_format::key::kAssetTokenizer, "vocab");
  add_string(mslite_llm::msl_format::key::kAssetEmbedding, "asset");
  add_string(mslite_llm::msl_format::key::kAssetRopeSin, "asset");
  add_string(mslite_llm::msl_format::key::kAssetRopeCos, "asset");
  add_string(mslite_llm::msl_format::key::kAssetAttentionMask, "asset");
  AppendKvUint32(&kv, mslite_llm::msl_format::key::kNpuMaxLength, 64);
  ++count;
  AppendKvUint64(&kv, mslite_llm::msl_format::key::kLoraTotalBytes, total_bytes);
  ++count;
  if (explicit_lora_false) {
    const std::string key = mslite_llm::msl_format::key::kLoraPresent;
    AppendU32(&kv, static_cast<uint32_t>(key.size()));
    kv.insert(kv.end(), key.begin(), key.end());
    AppendU32(&kv, mslite_llm::msl_format::kTypeBool);
    AppendU32(&kv, 1);
    kv.push_back(0);
    ++count;
    add_string(mslite_llm::msl_format::key::kLoraInputName, "lora_weights");
  }
  const std::vector<MslResource> resources = {{"graph", {1}},
                                              {"asset", {1}},
                                              {"vocab", mslite_llm_test::BuildMinimalVocabBin()},
                                              {mslite_llm::kLoraMetaResourceName, {meta.begin(), meta.end()}}};
  if (!WriteMsl(path, options.version, count, kv, resources)) {
    ::unlink(path.c_str());
    return "";
  }
  return path;
}

class BlockingBindBackend : public mslite_llm_test::FakeBackend {
 public:
  void BlockBind() {
    std::lock_guard<std::mutex> lock(mutex_);
    blocked_ = true;
    entered_ = false;
  }
  bool WaitForBind() {
    std::unique_lock<std::mutex> lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5), [this] { return entered_; });
  }
  void UnblockBind() {
    std::lock_guard<std::mutex> lock(mutex_);
    blocked_ = false;
    cv_.notify_all();
  }
  MSLlmStatus BindLoraWeights(const uint8_t *data, size_t size) override {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      entered_ = true;
      cv_.notify_all();
      cv_.wait(lock, [this] { return !blocked_; });
    }
    return FakeBackend::BindLoraWeights(data, size);
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool blocked_ = false;
  bool entered_ = false;
};

std::string MinimalLoraManifestJson(uint64_t total_bytes = kPkgBytes, int32_t rank = 16,
                                    const std::string &package_kind = "base_model", const std::string &lora_id = "",
                                    const char *input_name = "lora_weights") {
  std::string json = mslite_llm_test::MinimalManifestJson();
  const auto version_key = json.find("\"format_version\"");
  if (version_key == std::string::npos) {
    json.insert(json.find('{') + 1, "\n  \"format_version\": \"1.1\",");
  } else {
    const auto value_start = json.find('"', json.find(':', version_key) + 1);
    const auto value_end = json.find('"', value_start + 1);
    json.replace(value_start + 1, value_end - value_start - 1, "1.1");
  }
  const std::string id = lora_id.empty() ? SharedLoraId() : lora_id;
  const auto brace = json.find('{');
  json.insert(brace + 1, "\n  \"package_kind\": \"" + package_kind + "\",\n  \"lora_id\": \"" + id + "\",");
  const std::string npu = "\"npu\": {";
  const auto pos = json.find(npu);
  if (pos == std::string::npos) {
    return "";
  }
  const std::string lora = std::string("\"lora\": {\"present\": true, \"input_name\": \"") + input_name +
                           "\", \"total_bytes\": " + std::to_string(total_bytes) +
                           ", \"rank\": " + std::to_string(rank) + "},\n  ";
  json.insert(pos, lora);
  return json;
}

struct BuiltLoraModel {
  mslite_llm_test::ModelFixture fixture;
  mslite_llm_test::FakeBackend *backend = nullptr;
  MSLLMModelHandle handle = nullptr;

  BuiltLoraModel() = default;
  BuiltLoraModel(const BuiltLoraModel &) = delete;
  BuiltLoraModel &operator=(const BuiltLoraModel &) = delete;
  BuiltLoraModel(BuiltLoraModel &&other) noexcept
      : fixture(std::move(other.fixture)), backend(other.backend), handle(other.handle) {
    other.handle = nullptr;
    other.backend = nullptr;
  }
  BuiltLoraModel &operator=(BuiltLoraModel &&) = delete;
  ~BuiltLoraModel() {
    if (handle != nullptr) {
      MSLLMDestroyModel(&handle);
    }
    mslite_llm::SetBackendFactory(nullptr);
  }
};

BuiltLoraModel BuildLoraBase(const std::string &manifest_json) {
  BuiltLoraModel model;
  mslite_llm_test::FakeBackend *backend = nullptr;
  mslite_llm::SetBackendFactory([&backend] {
    auto fake = std::make_unique<mslite_llm_test::FakeBackend>();
    backend = fake.get();
    return fake;
  });
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(manifest_json);
  if (fixture.dir.empty()) {
    return model;
  }
  mslite_llm::ModelManifest manifest;
  std::string error;
  if (mslite_llm::ParseManifest(manifest_json, &manifest, &error) != MSLLM_SUCCESS) {
    return model;
  }
  std::ofstream(fixture.dir + "/lora_meta.json", std::ios::binary)
    << CanonicalLoraMeta(manifest.lora.total_bytes, 0, "int8");
  model.fixture.dir = fixture.dir;
  fixture.dir.clear();
  model.handle = MSLLMCreateModel();
  if (model.handle == nullptr) {
    return model;
  }
  if (MSLLMBuildModel(model.handle, model.fixture.dir.c_str()) != kMSLLM_SUCCESS) {
    MSLLMDestroyModel(&model.handle);
    return model;
  }
  model.backend = backend;
  return model;
}

void CollectTokens(const char *, MSLLMFinishReason, void *) {}

}  // namespace

TEST(LoraPackage, LoadsValidMsl) {
  TempPath pkg;
  pkg.path = WriteLoraMsl({});
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  ASSERT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_SUCCESS)
    << error;
  EXPECT_EQ(package.total_bytes, kPkgBytes);
  EXPECT_EQ(package.package_kind, "lora");
  EXPECT_EQ(package.format_version, "0.1");
  EXPECT_EQ(package.lora_id, SharedLoraId());
  EXPECT_EQ(package.tensors.size(), 1u);
  EXPECT_EQ(package.weights.size(), static_cast<size_t>(kPkgBytes));
}

TEST(LoraPackage, RejectsDirectoryPath) {
  auto dir = MakeTempDir();
  ASSERT_FALSE(dir.path.empty());
  std::ofstream(dir.path + "/meta.json") << "x";
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage(dir.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_INVALID_ARGS);
}

TEST(LoraPackage, RejectsEmptyAndMissingPath) {
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage("", SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(mslite_llm::LoadLoraPackage("/tmp/msllm_missing_lora_package.msl", SharedLoraId(), MetaBytes(SharedMeta()),
                                        kPkgBytes, &package, &error),
            MSLLM_ERROR_INVALID_ARGS);
}

TEST(LoraPackage, RejectsContainerVersionOne) {
  LoraMslOptions opt;
  opt.container_version = mslite_llm::msl_format::kVersion;
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsWrongPackageKind) {
  LoraMslOptions opt;
  opt.package_kind = mslite_llm::kPackageKindBase;
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsFormatVersion10) {
  LoraMslOptions opt;
  opt.format_version = mslite_llm::msl_format::kFormatVersionV10;
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsDifferentId) {
  LoraMslOptions opt;
  opt.lora_id_override = std::string(64, 'b');
  TempPath pkg{WriteLoraMsl(opt)};
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_MISMATCHED_LORA);
}

TEST(SetLora, DistinguishesDifferentValidIdFromInvalidIdWithDifferentMetadataLength) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  LoraMslOptions opt;
  opt.meta = CanonicalLoraMeta(64, 32, "int8");
  opt.weights.assign(64, 0x22);
  opt.kv_total_bytes = 64;
  opt.lora_id_override = std::string(64, 'b');
  TempPath different{WriteLoraMsl(opt)};
  ASSERT_FALSE(different.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  ASSERT_EQ(
    mslite_llm::LoadLoraPackage(different.path, opt.lora_id_override, MetaBytes(opt.meta), 64, &package, &error),
    MSLLM_SUCCESS);
  EXPECT_EQ(MSLLMSetLora(model.handle, different.path.c_str()), kMSLLM_ERROR_MISMATCHED_LORA);

  opt.meta = "{\"invalid\":true}";
  TempPath malformed{WriteLoraMsl(opt)};
  ASSERT_FALSE(malformed.path.empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, malformed.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);

  opt.meta = CanonicalLoraMeta(64, 32, "int8");
  opt.lora_id_override = std::string(64, 'g');
  TempPath invalid{WriteLoraMsl(opt)};
  ASSERT_FALSE(invalid.path.empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, invalid.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, AcceptsWeightsWithoutDigest) {
  LoraMslOptions opt;
  opt.weights.assign(kPkgBytes, 0x7f);
  opt.include_legacy_digest = true;
  TempPath pkg{WriteLoraMsl(opt)};
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  ASSERT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_SUCCESS);
  EXPECT_EQ(package.weights, opt.weights);
}

TEST(LoraPackage, RejectsTruncatedWeights) {
  LoraMslOptions opt;
  opt.weights.assign(16, 0x11);
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_MODEL_LOAD);
}

TEST(SetLora, RejectsOversizedWeightResourceWithoutAllocatingIt) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath valid{WriteLoraMsl({})};
  ASSERT_EQ(MSLLMSetLora(model.handle, valid.path.c_str()), kMSLLM_SUCCESS);
  model.backend->SeedKvCache({2, 7});
  constexpr size_t kOversizedBytes = 4128;
  LoraMslOptions opt;
  opt.weights.assign(kOversizedBytes, 0x11);
  TempPath oversized{WriteLoraMsl(opt)};
  ASSERT_FALSE(oversized.path.empty());
  MSLLMStatus status;
  {
    allocation_failure::Scope fail(kOversizedBytes);
    status = MSLLMSetLora(model.handle, oversized.path.c_str());
  }
  EXPECT_EQ(status, kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0x22));
  EXPECT_EQ(model.backend->cached_tokens(), (std::vector<int32_t>{2, 7}));
  EXPECT_EQ(MSLLMSetLora(model.handle, valid.path.c_str()), kMSLLM_SUCCESS);
}

TEST(SetLora, RejectsOversizedMetadataWithoutAllocatingIt) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath valid{WriteLoraMsl({})};
  ASSERT_EQ(MSLLMSetLora(model.handle, valid.path.c_str()), kMSLLM_SUCCESS);
  model.backend->SeedKvCache({2, 7});
  constexpr size_t kOversizedBytes = 8192;
  LoraMslOptions opt;
  opt.meta.assign(kOversizedBytes, 'x');
  TempPath oversized{WriteLoraMsl(opt)};
  ASSERT_FALSE(oversized.path.empty());
  MSLLMStatus status;
  {
    allocation_failure::Scope fail(kOversizedBytes);
    status = MSLLMSetLora(model.handle, oversized.path.c_str());
  }
  EXPECT_EQ(status, kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0x22));
  EXPECT_EQ(model.backend->cached_tokens(), (std::vector<int32_t>{2, 7}));
  EXPECT_EQ(MSLLMSetLora(model.handle, valid.path.c_str()), kMSLLM_SUCCESS);
}

TEST(SetLora, ValidatesTotalBytesInBothIntegerEncodings) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  for (bool use_uint32 : {false, true}) {
    LoraMslOptions opt;
    opt.kv_total_bytes_uint32 = use_uint32;
    TempPath valid{WriteLoraMsl(opt)};
    ASSERT_FALSE(valid.path.empty());
    EXPECT_EQ(MSLLMSetLora(model.handle, valid.path.c_str()), kMSLLM_SUCCESS);
    opt.kv_total_bytes = kPkgBytes + 1;
    TempPath mismatched{WriteLoraMsl(opt)};
    ASSERT_FALSE(mismatched.path.empty());
    EXPECT_EQ(MSLLMSetLora(model.handle, mismatched.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);
    EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0x22));
  }
}

TEST(LoraPackage, RejectsMisalignedOffset) {
  LoraMslOptions opt;
  opt.weights.assign(64, 0x22);
  opt.kv_total_bytes = 64;
  opt.meta = CanonicalLoraMeta(64, 32, "int8");
  TempPath aligned{WriteLoraMsl(opt)};
  ASSERT_FALSE(aligned.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  ASSERT_EQ(mslite_llm::LoadLoraPackage(aligned.path, SharedLoraId(), MetaBytes(opt.meta), 64, &package, &error),
            MSLLM_SUCCESS)
    << error;

  opt.meta = CanonicalLoraMeta(64, 16, "int8");
  TempPath pkg{WriteLoraMsl(opt)};
  ASSERT_FALSE(pkg.path.empty());
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(opt.meta), 64, &package, &error),
            MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsUnsupportedDtype) {
  LoraMslOptions opt;
  opt.meta = CanonicalLoraMeta(kPkgBytes, 0, "float32");
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsForbiddenSharedMetaFields) {
  LoraMslOptions opt;
  opt.meta = ForbiddenFieldMeta();
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsMissingOrUnsupportedRank) {
  for (const std::string &rank : {"", "\"rank\":32,", "\"rank\":4294967312,", "\"rank\":16e1,"}) {
    LoraMslOptions opt;
    opt.meta = CanonicalLoraMeta(kPkgBytes, 0, "int8");
    const std::string original = "\"rank\":16,";
    opt.meta.replace(opt.meta.find(original), original.size(), rank);
    TempPath pkg{WriteLoraMsl(opt)};
    ASSERT_FALSE(pkg.path.empty());
    mslite_llm::LoraPackage package;
    std::string error;
    EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(opt.meta), kPkgBytes, &package, &error),
              MSLLM_ERROR_MODEL_LOAD);
    const std::vector<uint8_t> metadata(opt.meta.begin(), opt.meta.end());
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(metadata, kPkgBytes, &error));
  }
}

TEST(LoraPackage, RejectsMalformedMetadata) {
  const std::string valid = SharedMeta();
  const std::vector<std::pair<std::string, std::string>> changes = {
    {"[32,1]", "[32oops,1]"},
    {"[32,1]", "[32,1,]"},
    {"[32,1]", "[32]"},
    {"[32,1]", "[32,1,1]"},
    {"[32,1]", "[4294967296,1]"},
    {"[32,1]", "[0,1]"},
    {"\"num_tensors\":1", "\"num_tensors\":2"},
    {"\"num_tensors\":1,", ""},
    {"\"rank\":16", "\"rank\":16,\"rank\":16"},
    {"\"offset\":0", "\"offset\":0,\"offset\":0"},
    {"\"offset\":0", "\"offset\":-0"},
    {"\"offset\":0", "\"offset\":18446744073709551616"},
    {"\"offset\":0", "\"offset\":32"},
    {"\"size\":32", "\"size\":31"},
    {"\"dtype\":\"int8\"", "\"dtype\":1"},
    {"\"name\":", "\"unknown\":1,\"name\":"},
    {"\"rank\":16", "\"rank\":16.0"},
    {"\"rank\":16", "\"rank\":016"},
    {"\"format_name\":\"mslite_lora\"", "\"format_name\":\"bad\""}};
  for (const auto &change : changes) {
    std::string meta = valid;
    const auto pos = meta.find(change.first);
    ASSERT_NE(pos, std::string::npos);
    meta.replace(pos, change.first.size(), change.second);
    LoraMslOptions opt;
    opt.meta = meta;
    TempPath pkg{WriteLoraMsl(opt)};
    ASSERT_FALSE(pkg.path.empty());
    mslite_llm::LoraPackage package;
    std::string error;
    EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(meta), kPkgBytes, &package, &error),
              MSLLM_ERROR_MODEL_LOAD)
      << meta;
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error)) << meta;
  }
  for (const std::string &suffix : {"", "garbage"}) {
    std::string meta = valid.substr(0, valid.size() - 1) + suffix;
    std::string error;
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error));
  }
  for (const std::string &suffix : {std::string("\0", 1), std::string("\0junk", 5)}) {
    std::string error;
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(valid + suffix), kPkgBytes, &error));
  }
  std::string oversized = valid;
  oversized.replace(oversized.find(kTensorName), std::string(kTensorName).size(), std::string(6 * (1 << 20) + 1, 'x'));
  std::string error;
  EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(oversized), kPkgBytes, &error));
}

TEST(LoraPackage, RejectsMissingResourcesAndInvalidIds) {
  for (int scenario = 0; scenario < 5; ++scenario) {
    LoraMslOptions opt;
    opt.omit_meta = scenario == 0;
    opt.omit_weights = scenario == 1;
    if (scenario == 2) opt.lora_id_override = "abc";
    if (scenario == 3) opt.lora_id_override = std::string(64, 'A');
    if (scenario == 4) opt.lora_id_override = std::string(64, 'g');
    TempPath pkg{WriteLoraMsl(opt)};
    ASSERT_FALSE(pkg.path.empty());
    mslite_llm::LoraPackage package;
    std::string error;
    EXPECT_EQ(
      mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
      MSLLM_ERROR_MODEL_LOAD);
  }
}

TEST(LoraPackage, RejectsPhysicallyTruncatedFile) {
  TempPath pkg{WriteLoraMsl({})};
  ASSERT_FALSE(pkg.path.empty());
  struct stat st = {};
  ASSERT_EQ(::stat(pkg.path.c_str(), &st), 0);
  ASSERT_EQ(::truncate(pkg.path.c_str(), st.st_size - 1), 0);
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, &error),
            MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsDuplicateOrOverlappingTensorRanges) {
  const std::string entry =
    std::string("{\"dtype\":\"int8\",\"name\":\"") + kTensorName + "\",\"offset\":0,\"shape\":[32,1],\"size\":32}";
  for (bool duplicate_name : {false, true}) {
    std::string second = entry;
    if (!duplicate_name) {
      second.replace(second.find(kTensorName), std::string(kTensorName).size(), "other");
    }
    std::string meta = SharedMeta();
    meta.replace(meta.find("\"num_tensors\":1"), std::string("\"num_tensors\":1").size(), "\"num_tensors\":2");
    meta.replace(meta.find(entry), entry.size(), entry + "," + second);
    LoraMslOptions opt;
    opt.meta = meta;
    TempPath pkg{WriteLoraMsl(opt)};
    ASSERT_FALSE(pkg.path.empty());
    mslite_llm::LoraPackage package;
    std::string error;
    EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(meta), kPkgBytes, &package, &error),
              MSLLM_ERROR_MODEL_LOAD);
  }
}

TEST(LoraPackage, ParsesUnicodeEscapesAndRejectsInvalidSurrogates) {
  for (const auto &entry : std::vector<std::pair<std::string, std::string>>{{"\\u0061", "a"},
                                                                            {"\\u00e9", "\xc3\xa9"},
                                                                            {"\\ud83d\\ude00", "\xf0\x9f\x98\x80"},
                                                                            {"\\u0001", "\x01"},
                                                                            {"\\u0000", std::string(1, '\0')}}) {
    LoraMslOptions opt;
    opt.meta = SharedMeta();
    opt.meta.replace(opt.meta.find(kTensorName), std::string(kTensorName).size(), entry.first);
    TempPath pkg{WriteLoraMsl(opt)};
    ASSERT_FALSE(pkg.path.empty());
    mslite_llm::LoraPackage package;
    std::string error;
    ASSERT_EQ(mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(opt.meta), kPkgBytes, &package, &error),
              MSLLM_SUCCESS)
      << entry.first << error;
    ASSERT_EQ(package.tensors.size(), 1);
    EXPECT_EQ(package.tensors[0].name, entry.second);
  }
  for (const std::string &encoded : {"\\ud800", "\\udc00", "\\ud800\\u0041", "\\u12xz"}) {
    std::string meta = SharedMeta();
    meta.replace(meta.find(kTensorName), std::string(kTensorName).size(), encoded);
    std::string error;
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error)) << encoded;
  }
  std::string meta = SharedMeta();
  meta.replace(meta.find("\"rank\":16"), std::string("\"rank\":16").size(), "\"rank\":16,\"\\u0072ank\":16");
  std::string error;
  EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error));
}

TEST(LoraPackage, RejectsInvalidUtf8InMetadata) {
  for (const std::string &invalid :
       {std::string("\xc0\x80", 2), std::string("\xed\xa0\x80", 3), std::string("\xf4\x90\x80\x80", 4)}) {
    std::string meta = SharedMeta();
    meta.replace(meta.find(kTensorName), std::string(kTensorName).size(), invalid);
    std::string error;
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error));
  }
}

TEST(BuildModel, RejectsInvalidLoraBasePackageIdentity) {
  for (int scenario = 0; scenario < 9; ++scenario) {
    BaseMslOptions options;
    if (scenario == 0) options.version = mslite_llm::msl_format::kVersion;
    if (scenario == 1) options.format_version = "1.0";
    if (scenario == 2) options.omit_format = true;
    if (scenario == 3) options.kind = "lora";
    if (scenario == 4) options.omit_kind = true;
    if (scenario == 5) options.id = "abc";
    if (scenario == 6) options.id = std::string(64, 'A');
    if (scenario == 7) options.id = std::string(64, 'g');
    if (scenario == 8) options.omit_id = true;
    TempPath base{WriteBaseMsl(kPkgBytes, kPkgBytes, false, options)};
    ASSERT_FALSE(base.path.empty());
    // cppcheck-suppress unusedVariable
    BackendFactoryGuard guard;
    mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
    auto handle = MSLLMCreateModel();
    ASSERT_NE(handle, nullptr);
    EXPECT_NE(MSLLMBuildModel(handle, base.path.c_str()), kMSLLM_SUCCESS) << scenario;
    EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_SUCCESS);
  }
}

TEST(BuildModel, RejectsLoraDirectoryWithoutMetadata) {
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson());
  ASSERT_FALSE(fixture.dir.empty());
  BackendFactoryGuard guard;
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
  auto handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  EXPECT_NE(MSLLMBuildModel(handle, fixture.dir.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_SUCCESS);
}

TEST(BuildModel, RejectsFifoMetadataWithoutBlocking) {
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson());
  ASSERT_FALSE(fixture.dir.empty());
  TempPath fifo{fixture.dir + "/lora_meta.json"};
  ASSERT_EQ(::mkfifo(fifo.path.c_str(), 0600), 0);
  const pid_t child = ::fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    ::alarm(2);
    mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
    auto handle = MSLLMCreateModel();
    if (handle == nullptr) {
      ::_exit(1);
    }
    const auto status = MSLLMBuildModel(handle, fixture.dir.c_str());
    MSLLMDestroyModel(&handle);
    ::_exit(status == kMSLLM_ERROR_MODEL_LOAD ? 0 : 1);
  }
  int status = 0;
  ASSERT_EQ(::waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(LoraManifest, ParsesLayoutContract) {
  mslite_llm::ModelManifest manifest;
  std::string error;
  ASSERT_EQ(mslite_llm::ParseManifest(MinimalLoraManifestJson(), &manifest, &error), MSLLM_SUCCESS) << error;
  EXPECT_EQ(manifest.format_version, "1.1");
  EXPECT_TRUE(manifest.RequiresLora());
  EXPECT_EQ(manifest.lora.total_bytes, kPkgBytes);
  EXPECT_EQ(manifest.lora.rank, 16);
  EXPECT_EQ(manifest.lora.input_name, "lora_weights");
  EXPECT_EQ(manifest.package_kind, "base_model");
  EXPECT_EQ(manifest.lora_id, SharedLoraId());
}

TEST(LoraManifest, RejectsUnsupportedRank) {
  mslite_llm::ModelManifest manifest;
  std::string error;
  EXPECT_EQ(mslite_llm::ParseManifest(MinimalLoraManifestJson(kPkgBytes, 32), &manifest, &error),
            MSLLM_ERROR_NOT_SUPPORTED);
}

TEST(BuildModel, AcceptsLoraGraphWithZeros) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  ASSERT_NE(model.backend, nullptr);
  EXPECT_EQ(model.backend->last_lora_weights().size(), static_cast<size_t>(kPkgBytes));
  for (uint8_t byte : model.backend->last_lora_weights()) {
    EXPECT_EQ(byte, 0);
  }
}

TEST(BuildModel, RejectsLoraKindPackage) {
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson(kPkgBytes, 16, "lora"));
  ASSERT_FALSE(fixture.dir.empty());
  auto *handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(MSLLMBuildModel(handle, fixture.dir.c_str()), kMSLLM_ERROR_MODEL_LOAD);
  MSLLMDestroyModel(&handle);
}

TEST(SetLora, InvalidArgsForNullEmptyAndDirectory) {
  EXPECT_EQ(MSLLMSetLora(nullptr, "lora.msl"), kMSLLM_ERROR_INVALID_ARGS);
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  EXPECT_EQ(MSLLMSetLora(model.handle, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMSetLora(model.handle, ""), kMSLLM_ERROR_INVALID_ARGS);
  auto dir = MakeTempDir();
  ASSERT_FALSE(dir.path.empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, dir.path.c_str()), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMSetLora(model.handle, "/tmp/msllm_missing_lora_package.msl"), kMSLLM_ERROR_INVALID_ARGS);
}

TEST(SetLora, NotSupportedBeforeBuildOrWithoutBranch) {
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
  auto *handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  TempPath pkg;
  pkg.path = WriteLoraMsl({});
  ASSERT_FALSE(pkg.path.empty());
  EXPECT_EQ(MSLLMSetLora(handle, pkg.path.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMResetLora(handle), kMSLLM_ERROR_NOT_SUPPORTED);
  MSLLMDestroyModel(&handle);

  auto plain = mslite_llm_test::WriteMinimalModelDir();
  ASSERT_FALSE(plain.dir.empty());
  handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  ASSERT_EQ(MSLLMBuildModel(handle, plain.dir.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMSetLora(handle, pkg.path.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMResetLora(handle), kMSLLM_ERROR_NOT_SUPPORTED);
  MSLLMDestroyModel(&handle);
}

TEST(SetLora, BindsMatchingAdapter) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg;
  LoraMslOptions opt;
  opt.weights.assign(static_cast<size_t>(kPkgBytes), 0x5a);
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  const int resets_before = model.backend->reset_calls();
  model.backend->SeedKvCache({3, 4, 5});
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
  ASSERT_EQ(model.backend->last_lora_weights().size(), static_cast<size_t>(kPkgBytes));
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0x5a);
  EXPECT_EQ(model.backend->reset_calls(), resets_before + 1);
  EXPECT_TRUE(model.backend->cached_tokens().empty());
}

TEST(SetLora, ReplacesPreviousAdapter) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath first;
  LoraMslOptions opt_a;
  opt_a.weights.assign(static_cast<size_t>(kPkgBytes), 0x11);
  first.path = WriteLoraMsl(opt_a);
  ASSERT_FALSE(first.path.empty());
  ASSERT_EQ(MSLLMSetLora(model.handle, first.path.c_str()), kMSLLM_SUCCESS);

  TempPath second;
  LoraMslOptions opt_b;
  opt_b.weights.assign(static_cast<size_t>(kPkgBytes), 0x22);
  second.path = WriteLoraMsl(opt_b);
  ASSERT_FALSE(second.path.empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, second.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0x22);
}

TEST(SetLora, IdentityMismatchIsMismatchedLora) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  const std::string other_meta =
    "{\"format_name\":\"mslite_lora\",\"format_version\":\"0.1\",\"num_tensors\":1,\"rank\":16,"
    "\"tensors\":[{\"dtype\":\"int8\",\"name\":\"/model/layers.0/self_attn/k_proj/lora_a/weight\","
    "\"offset\":0,\"shape\":[32,1],\"size\":32}],\"total_bytes\":32}";
  LoraMslOptions opt;
  opt.meta = other_meta;
  opt.lora_id_override = std::string(64, 'b');
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  const int resets_before = model.backend->reset_calls();
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_MISMATCHED_LORA);
  // Previous zero binding and KVCache must remain.
  ASSERT_FALSE(model.backend->last_lora_weights().empty());
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0);
  EXPECT_EQ(model.backend->reset_calls(), resets_before);
}

TEST(SetLora, RejectsDifferentMetaWithSameIdBeforeCopy) {
  constexpr size_t kWeightBytes = 4128;
  LoraMslOptions opt;
  opt.meta = CanonicalLoraMeta(kWeightBytes, 0, "int8");
  opt.weights.assign(kWeightBytes, 0x5a);
  opt.kv_total_bytes = kWeightBytes;
  TempPath pkg{WriteLoraMsl(opt)};
  ASSERT_FALSE(pkg.path.empty());
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  model.backend->SeedKvCache({2, 7});
  MSLLMStatus status;
  {
    allocation_failure::Scope fail(kWeightBytes);
    status = MSLLMSetLora(model.handle, pkg.path.c_str());
  }
  EXPECT_EQ(status, kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0));
  EXPECT_EQ(model.backend->cached_tokens(), (std::vector<int32_t>{2, 7}));
}

TEST(SetLora, LengthMismatchAgainstLargerBaseIsModelLoad) {
  const std::string lora_id = SharedLoraId();
  auto model = BuildLoraBase(MinimalLoraManifestJson(64, 16, "base_model", lora_id));
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg;
  pkg.path = WriteLoraMsl({});
  ASSERT_FALSE(pkg.path.empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);
}

TEST(SetLora, WrongKindFileIsModelLoad) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  LoraMslOptions opt;
  opt.package_kind = mslite_llm::kPackageKindBase;
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_MODEL_LOAD);
}

TEST(SetLora, FirstPartialBindFailureRequiresReset) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg{WriteLoraMsl({})};
  ASSERT_FALSE(pkg.path.empty());
  const int binds = model.backend->bind_lora_calls();
  model.backend->QueueBindLoraFailure(MSLLM_ERROR_INTERNAL, binds + 1, true);
  model.backend->SeedKvCache({3, 4, 5});
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_INTERNAL);
  EXPECT_EQ(model.backend->bind_lora_calls(), binds + 1);
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0x22);
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMStreamGenerate(model.handle, "a", CollectTokens, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0));
  EXPECT_TRUE(model.backend->cached_tokens().empty());
  model.backend->QueueLogits(std::vector<float>(8, 0.0f));
  EXPECT_EQ(MSLLMStreamGenerate(model.handle, "a", CollectTokens, nullptr), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
}

TEST(ResetLora, IsIdempotentAndRestoresZeros) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  TempPath pkg;
  LoraMslOptions opt;
  opt.weights.assign(static_cast<size_t>(kPkgBytes), 0x3c);
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  ASSERT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0x3c);
  const int resets_after_set = model.backend->reset_calls();
  model.backend->SeedKvCache({3, 4, 5});
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0);
  EXPECT_EQ(model.backend->reset_calls(), resets_after_set + 1);
  EXPECT_TRUE(model.backend->cached_tokens().empty());
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->reset_calls(), resets_after_set + 1);
}

TEST(ResetLora, InvalidHandle) { EXPECT_EQ(MSLLMResetLora(nullptr), kMSLLM_ERROR_INVALID_ARGS); }

TEST(SetLora, ReturnsBusyDuringGenerate) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  MSLLMGenerationConfig cfg = {};
  cfg.max_new_tokens = 8;
  cfg.temperature = 0.0f;
  cfg.top_k = 1;
  cfg.top_p = 1.0f;
  cfg.repetition_penalty = 1.0f;
  ASSERT_EQ(MSLLMSetGenerationConfig(model.handle, cfg), kMSLLM_SUCCESS);
  model.backend->QueueLogits(std::vector<float>(8, 0.0f));
  model.backend->QueueLogits(std::vector<float>(8, 0.0f));
  model.backend->BlockExecute();

  TempPath pkg;
  pkg.path = WriteLoraMsl({});
  ASSERT_FALSE(pkg.path.empty());

  std::atomic<MSLLMStatus> set_status{kMSLLM_SUCCESS};
  std::atomic<MSLLMStatus> reset_status{kMSLLM_SUCCESS};
  bool started = false;
  std::thread worker([&started, &model, &pkg, &set_status, &reset_status] {
    started = model.backend->WaitForFirstExecute();
    if (started) {
      set_status.store(MSLLMSetLora(model.handle, pkg.path.c_str()));
      reset_status.store(MSLLMResetLora(model.handle));
    }
    model.backend->UnblockExecute();
  });
  EXPECT_EQ(MSLLMStreamGenerate(model.handle, "a", CollectTokens, nullptr), kMSLLM_SUCCESS);
  worker.join();
  EXPECT_TRUE(started);
  EXPECT_EQ(set_status.load(), kMSLLM_ERROR_BUSY);
  EXPECT_EQ(reset_status.load(), kMSLLM_ERROR_BUSY);
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0);
}

TEST(LoraPackage, CorruptHeadersIgnoreStaleErrno) {
  TempPath pkg{MakeTempPath()};
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  errno = EACCES;
  EXPECT_EQ(
    mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, nullptr),
    MSLLM_ERROR_MODEL_LOAD);
  std::ofstream(pkg.path, std::ios::binary) << std::string(64, 'x');
  errno = ENOMEM;
  EXPECT_EQ(
    mslite_llm::LoadLoraPackage(pkg.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, nullptr),
    MSLLM_ERROR_MODEL_LOAD);
}

TEST(SetLora, UnreadableExistingPackageReturnsIoAndPreservesState) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "root bypasses file permissions";
  }
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg{WriteLoraMsl({})};
  ASSERT_FALSE(pkg.path.empty());
  ASSERT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
  const auto previous = model.backend->last_lora_weights();
  model.backend->SeedKvCache({2, 7});
  ASSERT_EQ(::chmod(pkg.path.c_str(), 0), 0);
  const auto status = MSLLMSetLora(model.handle, pkg.path.c_str());
  EXPECT_EQ(::chmod(pkg.path.c_str(), S_IRUSR | S_IWUSR), 0);
  EXPECT_EQ(status, kMSLLM_ERROR_IO);
  EXPECT_EQ(model.backend->last_lora_weights(), previous);
  EXPECT_EQ(model.backend->cached_tokens(), (std::vector<int32_t>{2, 7}));
}

TEST(LoraPackage, UnreadableDirectoryReturnsInvalidArgs) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "root bypasses directory permissions";
  }
  auto directory = MakeTempDir();
  ASSERT_FALSE(directory.path.empty());
  ASSERT_EQ(::chmod(directory.path.c_str(), 0), 0);
  mslite_llm::LoraPackage package;
  const auto status =
    mslite_llm::LoadLoraPackage(directory.path, SharedLoraId(), MetaBytes(SharedMeta()), kPkgBytes, &package, nullptr);
  EXPECT_EQ(::chmod(directory.path.c_str(), S_IRWXU), 0);
  EXPECT_EQ(status, MSLLM_ERROR_INVALID_ARGS);
}

TEST(SetLora, PartialReplacementRequiresReset) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath first{WriteLoraMsl({})};
  ASSERT_EQ(MSLLMSetLora(model.handle, first.path.c_str()), kMSLLM_SUCCESS);
  LoraMslOptions replacement;
  replacement.weights.assign(kPkgBytes, 0x5a);
  TempPath next{WriteLoraMsl(replacement)};
  model.backend->SeedKvCache({2, 7});
  const int binds = model.backend->bind_lora_calls();
  model.backend->QueueBindLoraFailure(MSLLM_ERROR_INTERNAL, binds + 1, true);
  EXPECT_EQ(MSLLMSetLora(model.handle, next.path.c_str()), kMSLLM_ERROR_INTERNAL);
  EXPECT_EQ(model.backend->bind_lora_calls(), binds + 1);
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0x5a);
  EXPECT_EQ(model.backend->last_lora_weights()[1], 0x22);
  EXPECT_EQ(MSLLMSetLora(model.handle, next.path.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0));
  EXPECT_TRUE(model.backend->cached_tokens().empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, next.path.c_str()), kMSLLM_SUCCESS);
}

TEST(ResetLora, PartialWriteFailureCanBeRetried) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg{WriteLoraMsl({})};
  ASSERT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
  model.backend->SeedKvCache({2, 7});
  const int binds = model.backend->bind_lora_calls();
  model.backend->QueueBindLoraFailure(MSLLM_ERROR_INTERNAL, binds + 1, true);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_ERROR_INTERNAL);
  EXPECT_EQ(model.backend->bind_lora_calls(), binds + 1);
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0);
  EXPECT_EQ(model.backend->last_lora_weights()[1], 0x22);
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0));
  EXPECT_TRUE(model.backend->cached_tokens().empty());
}

TEST(SetLora, InvalidationFailureRequiresRetryableCleanup) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg{WriteLoraMsl({})};
  model.backend->SeedKvCache({2, 7});
  model.backend->ScriptReset(MSLLM_ERROR_INTERNAL);
  const int binds = model.backend->bind_lora_calls();
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_INTERNAL);
  EXPECT_EQ(model.backend->bind_lora_calls(), binds + 1);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0x22));
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_ERROR_INTERNAL);
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMStreamGenerate(model.handle, "a", CollectTokens, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  model.backend->ScriptReset(MSLLM_SUCCESS);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0));
  EXPECT_TRUE(model.backend->cached_tokens().empty());
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
}

TEST(SetLora, BackendAllocationFailureRequiresReset) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg{WriteLoraMsl({})};
  model.backend->SeedKvCache({2, 7});
  model.backend->QueueBindLoraFailure(MSLLM_ERROR_OOM, model.backend->bind_lora_calls() + 1, true, true);
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_OOM);
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0x22);
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0));
  EXPECT_TRUE(model.backend->cached_tokens().empty());
}

TEST(ResetLora, BackendAllocationFailureCanBeRetried) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg{WriteLoraMsl({})};
  ASSERT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
  model.backend->SeedKvCache({2, 7});
  model.backend->QueueBindLoraFailure(MSLLM_ERROR_OOM, model.backend->bind_lora_calls() + 1, true, true);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_ERROR_OOM);
  EXPECT_EQ(model.backend->last_lora_weights()[0], 0);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0));
  EXPECT_TRUE(model.backend->cached_tokens().empty());
}

TEST(SetLora, WeightAllocationFailureDoesNotAllocateDiagnosticsOrChangeBinding) {
  constexpr size_t kWeightBytes = 4128;
  LoraMslOptions opt;
  opt.meta = CanonicalLoraMeta(kWeightBytes, 0, "int8");
  opt.weights.assign(kWeightBytes, 0x5a);
  opt.kv_total_bytes = kWeightBytes;
  auto model = BuildLoraBase(MinimalLoraManifestJson(kWeightBytes));
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg{WriteLoraMsl(opt)};
  model.backend->SeedKvCache({2, 7});
  MSLLMStatus status;
  {
    allocation_failure::Scope fail(kWeightBytes);
    status = MSLLMSetLora(model.handle, pkg.path.c_str());
  }
  EXPECT_EQ(status, kMSLLM_ERROR_OOM);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kWeightBytes, 0));
  EXPECT_EQ(model.backend->cached_tokens(), (std::vector<int32_t>{2, 7}));
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(model.backend->last_lora_weights(), opt.weights);
}

TEST(SetLora, AllocationFailureBeforeLoadAndDuringDiagnosticReturnsOom) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg{WriteLoraMsl({})};
  MSLLMStatus load_status;
  MSLLMStatus error_status;
  {
    allocation_failure::Scope fail(0);
    load_status = MSLLMSetLora(model.handle, pkg.path.c_str());
    error_status = MSLLMSetLora(model.handle, "");
  }
  EXPECT_EQ(load_status, kMSLLM_ERROR_OOM);
  EXPECT_EQ(error_status, kMSLLM_ERROR_OOM);
  EXPECT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
}

TEST(BuildModel, ZeroWeightAllocationFailureCanBeRetried) {
  constexpr size_t kWeightBytes = 4128;
  BuiltLoraModel model;
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson(kWeightBytes));
  model.fixture.dir.swap(fixture.dir);
  ASSERT_FALSE(model.fixture.dir.empty());
  std::ofstream(model.fixture.dir + "/lora_meta.json", std::ios::binary) << CanonicalLoraMeta(kWeightBytes, 0, "int8");
  model.handle = MSLLMCreateModel();
  ASSERT_NE(model.handle, nullptr);
  MSLLMStatus status;
  {
    allocation_failure::Scope fail(kWeightBytes);
    status = MSLLMBuildModel(model.handle, model.fixture.dir.c_str());
  }
  EXPECT_EQ(status, kMSLLM_ERROR_OOM);
  EXPECT_EQ(MSLLMBuildModel(model.handle, model.fixture.dir.c_str()), kMSLLM_SUCCESS);
}

TEST(BuildModel, BackendAllocationFailureCanBeRetried) {
  BuiltLoraModel model;
  bool fail = true;
  mslite_llm::SetBackendFactory([&fail]() -> std::unique_ptr<mslite_llm::Backend> {
    if (fail) {
      throw std::bad_alloc();
    }
    return std::make_unique<mslite_llm_test::FakeBackend>();
  });
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson());
  model.fixture.dir.swap(fixture.dir);
  ASSERT_FALSE(model.fixture.dir.empty());
  std::ofstream(model.fixture.dir + "/lora_meta.json", std::ios::binary) << SharedMeta();
  model.handle = MSLLMCreateModel();
  ASSERT_NE(model.handle, nullptr);
  EXPECT_EQ(MSLLMBuildModel(model.handle, model.fixture.dir.c_str()), kMSLLM_ERROR_OOM);
  fail = false;
  EXPECT_EQ(MSLLMBuildModel(model.handle, model.fixture.dir.c_str()), kMSLLM_SUCCESS);
}

TEST(ResetLora, InvalidationFailureCanBeRetried) {
  auto model = BuildLoraBase(MinimalLoraManifestJson());
  ASSERT_NE(model.handle, nullptr);
  TempPath pkg{WriteLoraMsl({})};
  ASSERT_EQ(MSLLMSetLora(model.handle, pkg.path.c_str()), kMSLLM_SUCCESS);
  model.backend->SeedKvCache({2, 7});
  model.backend->ScriptReset(MSLLM_ERROR_OOM);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_ERROR_OOM);
  EXPECT_EQ(model.backend->last_lora_weights(), std::vector<uint8_t>(kPkgBytes, 0));
  EXPECT_EQ(model.backend->cached_tokens(), (std::vector<int32_t>{2, 7}));
  EXPECT_EQ(MSLLMStreamGenerate(model.handle, "a", CollectTokens, nullptr), kMSLLM_ERROR_INVALID_ARGS);
  model.backend->ScriptReset(MSLLM_SUCCESS);
  EXPECT_EQ(MSLLMResetLora(model.handle), kMSLLM_SUCCESS);
  EXPECT_TRUE(model.backend->cached_tokens().empty());
}

TEST(BuildModel, BackendOomStatusCanBeRetried) {
  BuiltLoraModel model;
  bool fail = true;
  mslite_llm::SetBackendFactory([&fail] {
    auto backend = std::make_unique<mslite_llm_test::FakeBackend>();
    backend->ScriptInit(fail ? MSLLM_ERROR_OOM : MSLLM_SUCCESS);
    return backend;
  });
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson());
  model.fixture.dir.swap(fixture.dir);
  ASSERT_FALSE(model.fixture.dir.empty());
  std::ofstream(model.fixture.dir + "/lora_meta.json", std::ios::binary) << SharedMeta();
  model.handle = MSLLMCreateModel();
  ASSERT_NE(model.handle, nullptr);
  EXPECT_EQ(MSLLMBuildModel(model.handle, model.fixture.dir.c_str()), kMSLLM_ERROR_OOM);
  fail = false;
  EXPECT_EQ(MSLLMBuildModel(model.handle, model.fixture.dir.c_str()), kMSLLM_SUCCESS);
}

TEST(BuildModel, BackendOomReleasesZeroBufferBeforeRetry) {
  BuiltLoraModel model;
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson(4128));
  model.fixture.dir.swap(fixture.dir);
  ASSERT_FALSE(model.fixture.dir.empty());
  std::ofstream(model.fixture.dir + "/lora_meta.json", std::ios::binary) << CanonicalLoraMeta(4128, 0, "int8");
  for (bool throw_exception : {false, true}) {
    bool fail = true;
    mslite_llm::SetBackendFactory([&]() -> std::unique_ptr<mslite_llm::Backend> {
      if (fail && throw_exception) {
        throw std::bad_alloc();
      }
      auto backend = std::make_unique<mslite_llm_test::FakeBackend>();
      backend->ScriptInit(fail ? MSLLM_ERROR_OOM : MSLLM_SUCCESS);
      return backend;
    });
    mslite_llm::pipeline::InternalEngine engine;
    const auto task = mslite_llm::pipeline::EngineTask::kGeneration;
    EXPECT_EQ(mslite_llm::pipeline::BuildEngine(&engine, model.fixture.dir.c_str(), task), kMSLLM_ERROR_OOM);
    EXPECT_EQ(engine.lora_zero_weights.capacity(), 0);
    EXPECT_EQ(engine.model, nullptr);
    fail = false;
    EXPECT_EQ(mslite_llm::pipeline::BuildEngine(&engine, model.fixture.dir.c_str(), task), kMSLLM_SUCCESS);
  }
}

TEST(LoraManifest, ExplicitFalseDoesNotEnableLora) {
  std::string json = mslite_llm_test::MinimalManifestJson();
  json.insert(json.find('{') + 1, "\"lora\":{\"present\":false,\"input_name\":\"lora_weights\",\"total_bytes\":32},");
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(json);
  ASSERT_FALSE(fixture.dir.empty());
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
  auto handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(MSLLMBuildModel(handle, fixture.dir.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMResetLora(handle), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_SUCCESS);
}

TEST(LoraManifest, SingleFileExplicitFalseDoesNotEnableLora) {
  TempPath base{WriteBaseMsl(kPkgBytes, kPkgBytes, true)};
  ASSERT_FALSE(base.path.empty());
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
  auto handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  EXPECT_EQ(MSLLMBuildModel(handle, base.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMResetLora(handle), kMSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_SUCCESS);
}

TEST(LoraManifest, InfersLoraWhenPresentIsOmitted) {
  std::string json = mslite_llm_test::MinimalManifestJson();
  json.insert(json.find('{') + 1, "\"lora\":{\"input_name\":\"lora_weights\",\"total_bytes\":32},");
  mslite_llm::ModelManifest manifest;
  std::string error;
  ASSERT_EQ(mslite_llm::ParseManifest(json, &manifest, &error), MSLLM_SUCCESS) << error;
  EXPECT_TRUE(manifest.RequiresLora());
}

TEST(BuildModel, ChecksLoraInt32DimensionBeforeAllocating) {
  constexpr uint64_t kMax = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
  for (uint64_t bytes : {kMax, kMax + 1}) {
    TempPath package{WriteBaseMsl(bytes, bytes)};
    ASSERT_FALSE(package.path.empty());
    auto handle = MSLLMCreateModel();
    ASSERT_NE(handle, nullptr);
    MSLLMStatus status;
    {
      allocation_failure::Scope fail(static_cast<size_t>(bytes));
      status = MSLLMBuildModel(handle, package.path.c_str());
    }
    EXPECT_EQ(status, bytes == kMax ? kMSLLM_ERROR_OOM : kMSLLM_ERROR_MODEL_LOAD);
    if (bytes > kMax) {
      const auto *engine = reinterpret_cast<const mslite_llm::pipeline::InternalEngine *>(handle);
      EXPECT_EQ(engine->last_error, "lora.total_bytes exceeds the NNRT tensor dimension limit");
    }
    EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_SUCCESS);
  }
}

TEST(BuildModel, ValidatesBaseMetadataLengthBeforeAllocating) {
  constexpr uint64_t kDeclaredBytes = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  TempPath mismatched{WriteBaseMsl(kDeclaredBytes, kPkgBytes)};
  TempPath matched{WriteBaseMsl(kPkgBytes, kPkgBytes)};
  ASSERT_FALSE(mismatched.path.empty());
  ASSERT_FALSE(matched.path.empty());
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([] { return std::make_unique<mslite_llm_test::FakeBackend>(); });
  auto handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  MSLLMStatus status;
  {
    allocation_failure::Scope fail(static_cast<size_t>(kDeclaredBytes));
    status = MSLLMBuildModel(handle, mismatched.path.c_str());
  }
  EXPECT_EQ(status, kMSLLM_ERROR_MODEL_LOAD);
  const auto *engine = reinterpret_cast<const mslite_llm::pipeline::InternalEngine *>(handle);
  EXPECT_EQ(engine->last_error, "base LoRA meta: lora.total_bytes does not match embedded meta");
  EXPECT_EQ(MSLLMBuildModel(handle, matched.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMResetLora(handle), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_SUCCESS);
}

TEST(BuildModel, RejectsGraphLengthMismatchBeforeAllocatingAndCanRetry) {
  constexpr size_t kDeclaredBytes = 4128;
  TempPath mismatched{WriteBaseMsl(kDeclaredBytes, kDeclaredBytes)};
  TempPath matched{WriteBaseMsl(kPkgBytes, kPkgBytes)};
  ASSERT_FALSE(mismatched.path.empty());
  ASSERT_FALSE(matched.path.empty());
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([] {
    auto backend = std::make_unique<mslite_llm_test::FakeBackend>();
    backend->ExpectLoraBytes(kPkgBytes);
    return backend;
  });
  auto handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  MSLLMStatus status;
  {
    allocation_failure::Scope fail(kDeclaredBytes);
    status = MSLLMBuildModel(handle, mismatched.path.c_str());
  }
  EXPECT_EQ(status, kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(MSLLMBuildModel(handle, matched.path.c_str()), kMSLLM_SUCCESS);
  TempPath adapter{WriteLoraMsl({})};
  EXPECT_EQ(MSLLMSetLora(handle, adapter.path.c_str()), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMResetLora(handle), kMSLLM_SUCCESS);
  EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_SUCCESS);
}

TEST(BuildModel, NonOomFailureReleasesResourcesBeforeOrdinaryRetry) {
  auto lora = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson(4128));
  auto ordinary = mslite_llm_test::WriteMinimalModelDir();
  ASSERT_FALSE(lora.dir.empty());
  ASSERT_FALSE(ordinary.dir.empty());
  bool fail = true;
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([&fail] {
    auto backend = std::make_unique<mslite_llm_test::FakeBackend>();
    backend->ScriptInit(fail ? MSLLM_ERROR_INTERNAL : MSLLM_SUCCESS);
    return backend;
  });
  mslite_llm::pipeline::InternalEngine engine;
  const auto task = mslite_llm::pipeline::EngineTask::kGeneration;
  EXPECT_EQ(mslite_llm::pipeline::BuildEngine(&engine, lora.dir.c_str(), task), kMSLLM_ERROR_MODEL_LOAD);
  EXPECT_EQ(engine.lora_zero_weights.capacity(), 0);
  EXPECT_TRUE(engine.resources.package_root.empty());
  fail = false;
  EXPECT_EQ(mslite_llm::pipeline::BuildEngine(&engine, ordinary.dir.c_str(), task), kMSLLM_SUCCESS);
  EXPECT_EQ(engine.lora_zero_weights.capacity(), 0);
}

TEST(DestroyModel, ReturnsBusyDuringSetAndResetLora) {
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson());
  TempPath package{WriteLoraMsl({})};
  ASSERT_FALSE(fixture.dir.empty());
  std::ofstream(fixture.dir + "/lora_meta.json", std::ios::binary) << CanonicalLoraMeta(kPkgBytes, 0, "int8");
  ASSERT_FALSE(package.path.empty());
  BlockingBindBackend *backend = nullptr;
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([&backend] {
    auto result = std::make_unique<BlockingBindBackend>();
    backend = result.get();
    return result;
  });
  auto handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  ASSERT_EQ(MSLLMBuildModel(handle, fixture.dir.c_str()), kMSLLM_SUCCESS);
  ASSERT_NE(backend, nullptr);
  for (bool reset : {false, true}) {
    backend->BlockBind();
    MSLLMStatus operation_status = kMSLLM_ERROR_INTERNAL;
    std::thread worker([&operation_status, reset, handle, &package] {
      operation_status = reset ? MSLLMResetLora(handle) : MSLLMSetLora(handle, package.path.c_str());
    });
    const bool entered = backend->WaitForBind();
    EXPECT_TRUE(entered);
    if (entered) {
      EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_ERROR_BUSY);
    }
    backend->UnblockBind();
    worker.join();
    EXPECT_EQ(operation_status, kMSLLM_SUCCESS);
  }
  EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_SUCCESS);
}

TEST(LoraConcurrency, OperationsExcludeEachOtherAndGenerate) {
  auto fixture = mslite_llm_test::WriteModelDirWithManifest(MinimalLoraManifestJson());
  TempPath package{WriteLoraMsl({})};
  ASSERT_FALSE(fixture.dir.empty());
  ASSERT_FALSE(package.path.empty());
  std::ofstream(fixture.dir + "/lora_meta.json", std::ios::binary) << SharedMeta();
  BlockingBindBackend *backend = nullptr;
  BackendFactoryGuard factory_guard;
  mslite_llm::SetBackendFactory([&backend] {
    auto result = std::make_unique<BlockingBindBackend>();
    backend = result.get();
    return result;
  });
  auto handle = MSLLMCreateModel();
  ASSERT_NE(handle, nullptr);
  ASSERT_EQ(MSLLMBuildModel(handle, fixture.dir.c_str()), kMSLLM_SUCCESS);
  ASSERT_NE(backend, nullptr);
  for (bool reset : {false, true}) {
    if (reset) {
      ASSERT_EQ(MSLLMSetLora(handle, package.path.c_str()), kMSLLM_SUCCESS);
    }
    backend->BlockBind();
    MSLLMStatus status = kMSLLM_ERROR_INTERNAL;
    std::thread worker([&status, reset, handle, &package] {
      status = reset ? MSLLMResetLora(handle) : MSLLMSetLora(handle, package.path.c_str());
    });
    const bool entered = backend->WaitForBind();
    EXPECT_TRUE(entered);
    if (entered) {
      EXPECT_EQ(MSLLMSetLora(handle, package.path.c_str()), kMSLLM_ERROR_BUSY);
      EXPECT_EQ(MSLLMResetLora(handle), kMSLLM_ERROR_BUSY);
      EXPECT_EQ(MSLLMStreamGenerate(handle, "a", CollectTokens, nullptr), kMSLLM_ERROR_BUSY);
    }
    backend->UnblockBind();
    worker.join();
    EXPECT_EQ(status, kMSLLM_SUCCESS);
  }
  EXPECT_EQ(MSLLMDestroyModel(&handle), kMSLLM_SUCCESS);
}
