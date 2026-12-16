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
// LoRA contract of a base package (the lora.* / lora_id / package.kind KV
// metadata of a single-file .msl): what LoadModelResources hands to the
// engine, and the malformed contracts it rejects at Load. Packages are built
// byte-by-byte here so the reader is tested against the raw container
// contract rather than the Python packer.

#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "manifest/graph_manifest.h"
#include "manifest/msl_format.h"

namespace {

namespace msl = mslite_llm::msl_format;

constexpr uint64_t kTotalBytes = 4096;
constexpr uint32_t kRank = 16;
constexpr uint32_t kTestAlignment = 32;
constexpr int kBitsPerByte = 8;
constexpr int kUint32Bits = 32;
constexpr int kUint64Bits = 64;
const char kLoraId[] = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

// The smallest manifest ParseGraphManifest accepts: two vision graphs whose
// files sit beside manifest.json, with no tokenizer and no weights.
constexpr const char kBaseManifest[] = R"({
  "format_version": "1.0",
  "model": { "name": "t", "task": "embedding" },
  "graphs": [
    {
      "id": "a", "kind": "vision", "backend": "nnrt", "file": "a.omc",
      "inputs": [
        { "name": "pixel_values", "role": "pixels", "dtype": "fp16",
          "image": { "height": 32, "width": 32, "patch_size": 16,
                     "temporal_patch_size": 2, "spatial_merge_size": 2, "in_channels": 3 } }
      ],
      "outputs": [ { "name": "out", "role": "feature" } ]
    },
    {
      "id": "b", "kind": "vision", "backend": "nnrt", "file": "b.omc",
      "inputs": [ { "name": "in", "role": "passthrough", "dtype": "fp16", "shape": [1] } ],
      "outputs": [ { "name": "emb", "role": "embedding" } ]
    }
  ],
  "pipelines": [
    {
      "id": "embedding",
      "request": {},
      "stages": [
        { "id": "a_stage", "graph": "a", "iterate": "once" },
        { "id": "b_stage", "graph": "b", "iterate": "once" }
      ],
      "bindings": [
        { "id": "edge", "mode": "whole", "from": { "stage": "a_stage", "output": "out" },
          "to": { "stage": "b_stage", "input": "in" } }
      ]
    }
  ]
})";

struct TempPath {
  std::string path;

  ~TempPath() {
    if (!path.empty()) {
      ::unlink(path.c_str());
    }
  }
};

std::string MakeTempPath() {
  const char *env = std::getenv("TMPDIR");
  std::string base = (env != nullptr && env[0] != '\0') ? env : "/tmp";
  while (!base.empty() && base.back() == '/') {
    base.pop_back();
  }
  std::string tmpl = base + "/msllm_manifest_lora_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  const int fd = ::mkstemp(buf.data());
  if (fd < 0) {
    return "";
  }
  ::close(fd);
  return buf.data();
}

void AppendU32(std::vector<uint8_t> *out, uint32_t value) {
  for (int shift = 0; shift < kUint32Bits; shift += kBitsPerByte) {
    out->push_back(static_cast<uint8_t>((value >> shift) & 0xff));
  }
}

void AppendU64(std::vector<uint8_t> *out, uint64_t value) {
  for (int shift = 0; shift < kUint64Bits; shift += kBitsPerByte) {
    out->push_back(static_cast<uint8_t>((value >> shift) & 0xff));
  }
}

// KV region builder: key_len | key | type | value_len | value per record.
struct KvRegion {
  std::vector<uint8_t> bytes;
  uint32_t count = 0;

  void Add(const std::string &key, uint32_t type, const std::vector<uint8_t> &value) {
    AppendU32(&bytes, static_cast<uint32_t>(key.size()));
    bytes.insert(bytes.end(), key.begin(), key.end());
    AppendU32(&bytes, type);
    AppendU32(&bytes, static_cast<uint32_t>(value.size()));
    bytes.insert(bytes.end(), value.begin(), value.end());
    ++count;
  }
  void String(const std::string &key, const std::string &value) {
    Add(key, msl::kTypeString, {value.begin(), value.end()});
  }
  void Bool(const std::string &key, bool value) { Add(key, msl::kTypeBool, {static_cast<uint8_t>(value)}); }
  void Uint32(const std::string &key, uint32_t value) {
    std::vector<uint8_t> encoded;
    AppendU32(&encoded, value);
    Add(key, msl::kTypeUint32, encoded);
  }
  void Uint64(const std::string &key, uint64_t value) {
    std::vector<uint8_t> encoded;
    AppendU64(&encoded, value);
    Add(key, msl::kTypeUint64, encoded);
  }
};

// The contract the exporter writes for a LoRA-capable base model; \p omit
// names the one key to leave out.
void AddLoraContract(KvRegion *kv, const char *omit = nullptr) {
  const auto wanted = [omit](const char *key) { return omit == nullptr || std::string(key) != omit; };
  if (wanted(msl::key::kLoraPresent)) {
    kv->Bool(msl::key::kLoraPresent, true);
  }
  if (wanted(msl::key::kLoraInputName)) {
    kv->String(msl::key::kLoraInputName, "lora_weights");
  }
  if (wanted(msl::key::kLoraTotalBytes)) {
    kv->Uint64(msl::key::kLoraTotalBytes, kTotalBytes);
  }
  if (wanted(msl::key::kLoraRank)) {
    kv->Uint32(msl::key::kLoraRank, kRank);
  }
  if (wanted(msl::key::kLoraId)) {
    kv->String(msl::key::kLoraId, kLoraId);
  }
}

struct MslResource {
  std::string name;
  std::vector<uint8_t> bytes;
};

size_t AlignUp(size_t value, size_t alignment) { return (value + alignment - 1) & ~(alignment - 1); }

// Serialises a container by hand: header | KV region | resource table | data.
bool WriteMsl(const std::string &path, const KvRegion &kv, const std::vector<MslResource> &resources) {
  const size_t table_bytes = resources.size() * msl::kEntrySize;
  const size_t table_end = msl::kHeaderSize + kv.bytes.size() + table_bytes;
  std::vector<uint64_t> offsets(resources.size());
  size_t cursor = AlignUp(table_end, kTestAlignment);
  for (size_t i = 0; i < resources.size(); ++i) {
    offsets[i] = cursor;
    cursor = AlignUp(cursor + resources[i].bytes.size(), kTestAlignment);
  }

  std::vector<uint8_t> file(cursor, 0);
  std::copy(std::begin(msl::kMagic), std::end(msl::kMagic), file.begin());
  auto write_u32 = [&file](size_t pos, uint32_t value) {
    for (int shift = 0; shift < kUint32Bits; shift += kBitsPerByte) {
      file[pos++] = static_cast<uint8_t>((value >> shift) & 0xff);
    }
  };
  auto write_u64 = [&file](size_t pos, uint64_t value) {
    for (int shift = 0; shift < kUint64Bits; shift += kBitsPerByte) {
      file[pos++] = static_cast<uint8_t>((value >> shift) & 0xff);
    }
  };
  write_u32(msl::kHeaderVersionPos, msl::kVersion);
  write_u32(msl::kHeaderKvCountPos, kv.count);
  write_u32(msl::kHeaderResourceCountPos, static_cast<uint32_t>(resources.size()));
  write_u32(msl::kHeaderAlignmentPos, kTestAlignment);

  const auto data_begin = file.begin() + static_cast<std::ptrdiff_t>(msl::kHeaderSize);
  std::copy(kv.bytes.begin(), kv.bytes.end(), data_begin);
  const size_t table_pos = msl::kHeaderSize + kv.bytes.size();
  for (size_t i = 0; i < resources.size(); ++i) {
    const size_t entry_pos = table_pos + i * msl::kEntrySize;
    const std::string &name = resources[i].name;
    const size_t n = std::min(name.size(), msl::kNameSize - 1);
    std::copy_n(name.begin(), n, file.begin() + static_cast<std::ptrdiff_t>(entry_pos));
    write_u64(entry_pos + msl::kEntryOffsetPos, offsets[i]);
    write_u64(entry_pos + msl::kEntrySizePos, resources[i].bytes.size());
    write_u32(entry_pos + msl::kEntryAccessPos, msl::kAccessRead);
    std::copy(resources[i].bytes.begin(), resources[i].bytes.end(),
              file.begin() + static_cast<std::ptrdiff_t>(offsets[i]));
  }

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return false;
  }
  const std::string data(file.begin(), file.end());
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
  return out.good();
}

// A base model package carrying \p kv: manifest.json plus the two graph
// files it references. \p with_manifest=false yields a manifest-less package
// so tests can tell which check fired first.
std::string WriteBasePackage(const KvRegion &kv, bool with_manifest) {
  std::vector<MslResource> resources = {{"a.omc", {0x11}}, {"b.omc", {0x22}}};
  if (with_manifest) {
    resources.push_back({"manifest.json", {std::begin(kBaseManifest), std::end(kBaseManifest) - 1}});
  }
  TempPath tmp;
  tmp.path = MakeTempPath();
  if (tmp.path.empty() || !WriteMsl(tmp.path, kv, resources)) {
    return "";
  }
  const std::string path = tmp.path;
  tmp.path.clear();
  return path;
}

// Writes the package and loads it the way MSLLMBuildModel does.
MSLlmStatus LoadBasePackage(const KvRegion &kv, mslite_llm::GraphManifest *manifest, std::string *error,
                            bool with_manifest = true) {
  TempPath pkg;
  pkg.path = WriteBasePackage(kv, with_manifest);
  if (pkg.path.empty()) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  mslite_llm::ModelResources resources;
  return mslite_llm::LoadModelResources(pkg.path, &resources, manifest, error);
}

TEST(ManifestLora, PackageWithoutKvHasNoLora) {
  mslite_llm::GraphManifest manifest;
  std::string error;
  ASSERT_EQ(LoadBasePackage(KvRegion{}, &manifest, &error), MSLLM_SUCCESS) << error;
  EXPECT_FALSE(manifest.RequiresLora());
  EXPECT_TRUE(manifest.lora_id.empty());
  EXPECT_TRUE(manifest.lora.input_name.empty());
  EXPECT_EQ(manifest.lora.total_bytes, 0u);
  EXPECT_EQ(manifest.lora.rank, 0);
}

TEST(ManifestLora, ReadsTheBaseContract) {
  KvRegion kv;
  AddLoraContract(&kv);
  mslite_llm::GraphManifest manifest;
  std::string error;
  ASSERT_EQ(LoadBasePackage(kv, &manifest, &error), MSLLM_SUCCESS) << error;
  EXPECT_TRUE(manifest.RequiresLora());
  EXPECT_EQ(manifest.lora_id, kLoraId);
  EXPECT_EQ(manifest.lora.input_name, "lora_weights");
  EXPECT_EQ(manifest.lora.total_bytes, kTotalBytes);
  EXPECT_EQ(manifest.lora.rank, static_cast<int32_t>(kRank));
}

TEST(ManifestLora, TotalBytesAcceptsUint32) {
  KvRegion kv;
  AddLoraContract(&kv, msl::key::kLoraTotalBytes);
  kv.Uint32(msl::key::kLoraTotalBytes, static_cast<uint32_t>(kTotalBytes));
  mslite_llm::GraphManifest manifest;
  std::string error;
  ASSERT_EQ(LoadBasePackage(kv, &manifest, &error), MSLLM_SUCCESS) << error;
  EXPECT_EQ(manifest.lora.total_bytes, kTotalBytes);
}

TEST(ManifestLora, PresentFalseIsNotALoraModel) {
  KvRegion kv;
  kv.Bool(msl::key::kLoraPresent, false);
  mslite_llm::GraphManifest manifest;
  std::string error;
  ASSERT_EQ(LoadBasePackage(kv, &manifest, &error), MSLLM_SUCCESS) << error;
  EXPECT_FALSE(manifest.RequiresLora());
}

TEST(ManifestLora, ContractWithoutPresentIsIgnored) {
  // lora.present is the switch: without it the remaining keys do not make
  // the model a LoRA model.
  KvRegion kv;
  AddLoraContract(&kv, msl::key::kLoraPresent);
  mslite_llm::GraphManifest manifest;
  std::string error;
  ASSERT_EQ(LoadBasePackage(kv, &manifest, &error), MSLLM_SUCCESS) << error;
  EXPECT_FALSE(manifest.RequiresLora());
  EXPECT_TRUE(manifest.lora_id.empty());
}

TEST(ManifestLora, MissingFieldIsRejected) {
  for (const char *field :
       {msl::key::kLoraInputName, msl::key::kLoraTotalBytes, msl::key::kLoraRank, msl::key::kLoraId}) {
    KvRegion kv;
    AddLoraContract(&kv, field);
    mslite_llm::GraphManifest manifest;
    std::string error;
    EXPECT_EQ(LoadBasePackage(kv, &manifest, &error), MSLLM_ERROR_INVALID_ARGS) << field;
    EXPECT_NE(error.find(field), std::string::npos) << error;
  }
}

TEST(ManifestLora, WrongFieldTypesAreRejected) {
  struct WrongType {
    const char *key;
    void (*add)(KvRegion *);
  };
  const WrongType wrong_types[] = {
    {msl::key::kLoraPresent, [](KvRegion *kv) { kv->String(msl::key::kLoraPresent, "true"); }},
    {msl::key::kLoraTotalBytes, [](KvRegion *kv) { kv->String(msl::key::kLoraTotalBytes, "4096"); }},
    {msl::key::kLoraRank, [](KvRegion *kv) { kv->Uint64(msl::key::kLoraRank, kRank); }},
    {msl::key::kLoraId, [](KvRegion *kv) { kv->Uint64(msl::key::kLoraId, 1); }},
  };
  for (const WrongType &wrong : wrong_types) {
    KvRegion kv;
    AddLoraContract(&kv, wrong.key);
    wrong.add(&kv);
    mslite_llm::GraphManifest manifest;
    std::string error;
    EXPECT_EQ(LoadBasePackage(kv, &manifest, &error), MSLLM_ERROR_INVALID_ARGS) << wrong.key;
    EXPECT_NE(error.find(wrong.key), std::string::npos) << error;
  }
}

TEST(ManifestLora, ZeroTotalBytesIsRejected) {
  KvRegion kv;
  AddLoraContract(&kv, msl::key::kLoraTotalBytes);
  kv.Uint64(msl::key::kLoraTotalBytes, 0);
  mslite_llm::GraphManifest manifest;
  std::string error;
  EXPECT_EQ(LoadBasePackage(kv, &manifest, &error), MSLLM_ERROR_INVALID_ARGS);
  EXPECT_NE(error.find(msl::key::kLoraTotalBytes), std::string::npos) << error;
}

TEST(ManifestLora, BasePackageKindIsAccepted) {
  KvRegion kv;
  kv.String(msl::key::kPackageKind, msl::package_kind::kBase);
  AddLoraContract(&kv);
  mslite_llm::GraphManifest manifest;
  std::string error;
  ASSERT_EQ(LoadBasePackage(kv, &manifest, &error), MSLLM_SUCCESS) << error;
  EXPECT_TRUE(manifest.RequiresLora());
}

TEST(ManifestLora, LoraAdapterPackageIsRejected) {
  // An adapter has no manifest.json; the package.kind check must name the
  // actual mistake instead of reporting a missing manifest.
  KvRegion kv;
  kv.String(msl::key::kPackageKind, msl::package_kind::kLora);
  mslite_llm::GraphManifest manifest;
  std::string error;
  EXPECT_EQ(LoadBasePackage(kv, &manifest, &error, false), MSLLM_ERROR_MODEL_LOAD);
  EXPECT_NE(error.find("MSLLMSetLora"), std::string::npos) << error;
}

TEST(ManifestLora, UnknownPackageKindIsRejected) {
  KvRegion kv;
  kv.String(msl::key::kPackageKind, "plugin");
  mslite_llm::GraphManifest manifest;
  std::string error;
  EXPECT_EQ(LoadBasePackage(kv, &manifest, &error), MSLLM_ERROR_NOT_SUPPORTED);
  EXPECT_NE(error.find("plugin"), std::string::npos) << error;
}

}  // namespace
