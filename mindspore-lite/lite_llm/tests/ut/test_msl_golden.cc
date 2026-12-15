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
// Golden test for the single-file .msl container contract.
//
// Validates tests/data/golden.msl (produced by msl_pack.py via
// tests/data/gen_golden.py) against the container layout:
//
//   MslHeader(24B): ".MSL" | version=1 | kv_count=0 | resource_count
//                   | alignment=4096 | reserved
//   KV region:      empty (kv_count == 0)
//   Resource table: name[64] | offset(u64) | size(u64) | access(u32) | reserved(u32)
//   Data region:    payloads, offsets aligned to `alignment`
//
// The model contract travels as the `manifest.json` resource (a graph
// manifest, format_version "1.0"). The raw-byte checks pin the container
// layout; the reader + ParseGraphManifest checks pin the runtime path that
// loads the manifest out of the package.

#include <gtest/gtest.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "manifest/graph_manifest.h"
#include "manifest/msl_package_reader.h"
#include "include/securec.h"

#ifndef MSL_GOLDEN_FILE
#error "MSL_GOLDEN_FILE must be set by the build (absolute path to golden.msl)"
#endif

namespace {

constexpr uint32_t kVersion = 1;
constexpr size_t kHeaderSize = 24;
constexpr size_t kEntrySize = 88;
constexpr size_t kNameSize = 64;
constexpr uint32_t kAlignment = 4096;

// Container scalar field widths.
constexpr size_t kU32Size = 4;

// Container header offset chain (five u32 fields after the magic).
constexpr size_t kMagicSize = 4;                                      // ".MSL" magic length
constexpr size_t kVersionOffset = kMagicSize;                         // 4
constexpr size_t kKvCountOffset = kVersionOffset + kU32Size;          // 8
constexpr size_t kResourceCountOffset = kKvCountOffset + kU32Size;    // 12
constexpr size_t kAlignmentOffset = kResourceCountOffset + kU32Size;  // 16
constexpr size_t kReservedOffset = kAlignmentOffset + kU32Size;       // 20

constexpr int kPayloadCoefficient = 7;  // mirrors gen_golden.py payload()
constexpr int kPayloadOffset = 3;
constexpr int kPayloadModulus = 256;  // mirrors gen_golden.py payload() % 256

constexpr uint64_t kOmcResourceSize = 70000;  // golden npu_offline/model.omc payload size (gen_golden.py)

struct ExpectedResource {
  const char *name;
  uint64_t offset;
  uint64_t size;
  uint32_t access;
};

// Expected resource table, in file order (see gen_golden.py). The manifest.json
// size depends on the serialized manifest, so it is checked structurally only.
const std::vector<ExpectedResource> &ExpectedResources() {
  static const std::vector<ExpectedResource> res = {
    {"npu_offline/model.omc", 4096, kOmcResourceSize, 0},
    {"weights/SubGraph_0.weight", 77824, 40000, 0},
    {"vocab/vocab.bin", 118784, 3000, 1},
    {"assets/embedding_quant.bin", 122880, 12345, 0},
    {"assets/rope_cos.bin", 139264, 2048, 1},
    {"assets/rope_sin.bin", 143360, 2048, 1},
    {"assets/attention_mask.bin", 147456, 4096, 1},
  };
  return res;
}

// The manifest.json resource is the last table entry; its payload size varies.
constexpr const char *kManifestName = "manifest.json";

// Deterministic payload bytes used by gen_golden.py.
uint8_t PayloadByte(size_t i) {
  return static_cast<uint8_t>((i * kPayloadCoefficient + kPayloadOffset) % kPayloadModulus);
}

uint32_t ReadU32(const uint8_t *p) {
  uint32_t v = 0;
  if (memcpy_s(&v, sizeof(v), p, sizeof(v)) != EOK) {
    return 0;
  }
  return v;
}
uint64_t ReadU64(const uint8_t *p) {
  uint64_t v = 0;
  if (memcpy_s(&v, sizeof(v), p, sizeof(v)) != EOK) {
    return 0;
  }
  return v;
}

std::vector<uint8_t> ReadWholeFile(const std::string &path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  EXPECT_GE(fd, 0) << "cannot open " << path;
  if (fd < 0) {
    return {};
  }
  struct stat st {};
  EXPECT_EQ(::fstat(fd, &st), 0);
  std::vector<uint8_t> data(static_cast<size_t>(st.st_size));
  size_t off = 0;
  while (off < data.size()) {
    ssize_t n = ::read(fd, data.data() + off, data.size() - off);
    if (n <= 0) {
      break;
    }
    off += static_cast<size_t>(n);
  }
  ::close(fd);
  return data;
}

// Total resources = blob resources + the manifest.json entry.
size_t ExpectedResourceCount() { return ExpectedResources().size() + 1; }

class MslGoldenTest : public ::testing::Test {
 protected:
  void SetUp() override {
    struct stat st {};
    if (::stat(MSL_GOLDEN_FILE, &st) != 0) {
      // golden.msl is a generated binary kept out of the repo; it is
      // provisioned by the CI data repo.  Skip (not fail) when absent.
      GTEST_SKIP() << "golden.msl not provisioned; see tests/data/gen_golden.py";
    }
    data_ = ReadWholeFile(MSL_GOLDEN_FILE);
  }

  std::vector<uint8_t> data_;
};

TEST_F(MslGoldenTest, Header) {
  ASSERT_GE(data_.size(), kHeaderSize);
  EXPECT_EQ(std::memcmp(data_.data(), ".MSL", kMagicSize), 0);
  EXPECT_EQ(ReadU32(data_.data() + kVersionOffset), kVersion);
  EXPECT_EQ(ReadU32(data_.data() + kKvCountOffset), 0u);  // key-value region is empty
  EXPECT_EQ(ReadU32(data_.data() + kResourceCountOffset), ExpectedResourceCount());
  EXPECT_EQ(ReadU32(data_.data() + kAlignmentOffset), kAlignment);
  EXPECT_EQ(ReadU32(data_.data() + kReservedOffset), 0u);  // reserved
}

TEST_F(MslGoldenTest, ResourceTable) {
  // The key-value region is empty: the resource table starts at the header end.
  const size_t table = kHeaderSize;
  const auto &expected = ExpectedResources();
  for (size_t i = 0; i < expected.size(); ++i) {
    size_t base = table + kEntrySize * i;
    ASSERT_LE(base + kEntrySize, data_.size());
    std::string name(reinterpret_cast<const char *>(data_.data() + base), kNameSize);
    const size_t nul = name.find('\0');
    name.resize(nul == std::string::npos ? name.size() : nul);
    EXPECT_EQ(name, expected[i].name) << "resource name mismatch at index " << i;
    uint64_t offset = ReadU64(data_.data() + base + kNameSize);
    uint64_t size = ReadU64(data_.data() + base + kNameSize + 8);
    uint32_t access = ReadU32(data_.data() + base + kNameSize + 16);
    EXPECT_EQ(offset, expected[i].offset) << "offset for " << expected[i].name;
    EXPECT_EQ(size, expected[i].size) << "size for " << expected[i].name;
    EXPECT_EQ(access, expected[i].access) << "access for " << expected[i].name;
    EXPECT_EQ(offset % kAlignment, 0u) << "payload not aligned: " << expected[i].name;
    EXPECT_LE(offset + size, data_.size());
  }
  // The manifest.json entry follows the blob resources, aligned and read-access.
  const size_t manifest_base = table + kEntrySize * expected.size();
  ASSERT_LE(manifest_base + kEntrySize, data_.size());
  std::string name(reinterpret_cast<const char *>(data_.data() + manifest_base), kNameSize);
  const size_t nul = name.find('\0');
  name.resize(nul == std::string::npos ? name.size() : nul);
  EXPECT_EQ(name, kManifestName);
  uint64_t offset = ReadU64(data_.data() + manifest_base + kNameSize);
  uint32_t access = ReadU32(data_.data() + manifest_base + kNameSize + 16);
  EXPECT_EQ(offset % kAlignment, 0u) << "manifest.json payload not aligned";
  EXPECT_EQ(access, 1u) << "manifest.json must be read-access";
}

TEST_F(MslGoldenTest, PayloadBytes) {
  const auto &expected = ExpectedResources();
  for (const auto &res : expected) {
    ASSERT_LE(res.offset + res.size, data_.size());
    for (uint64_t j = 0; j < res.size; ++j) {
      EXPECT_EQ(data_[res.offset + j], PayloadByte(static_cast<size_t>(j)))
        << "payload byte " << j << " of " << res.name;
    }
  }
}

TEST_F(MslGoldenTest, RuntimeReader) {
  // The runtime reader must accept the golden file and surface the same
  // resources the raw-byte checks above pin down.
  mslite_llm::MslPackageReader reader;
  ASSERT_TRUE(reader.Open(MSL_GOLDEN_FILE));
  EXPECT_EQ(reader.kv_count(), 0u);  // the container's key-value region is empty
  EXPECT_EQ(reader.entry_count(), ExpectedResourceCount());

  // Mmap'd graph: addressable in place, payload intact across reclaim.
  const auto *entry = reader.Lookup("npu_offline/model.omc");
  ASSERT_NE(entry, nullptr);
  EXPECT_EQ(entry->size, kOmcResourceSize);
  const uint8_t *data = nullptr;
  size_t size = 0;
  ASSERT_TRUE(reader.Mmap("npu_offline/model.omc", &data, &size));
  EXPECT_EQ(size, kOmcResourceSize);
  EXPECT_EQ(data[0], PayloadByte(0));
  EXPECT_EQ(data[kOmcResourceSize - 1], PayloadByte(static_cast<size_t>(kOmcResourceSize - 1)));
  EXPECT_TRUE(reader.Reclaim("npu_offline/model.omc"));
  EXPECT_FALSE(reader.Reclaim("missing.bin"));
  EXPECT_EQ(data[0], PayloadByte(0));

  // Read-access tokenizer resource copies out its bytes.
  std::vector<uint8_t> out;
  EXPECT_TRUE(reader.Read("vocab/vocab.bin", &out));
  ASSERT_EQ(out.size(), 3000u);
  EXPECT_EQ(out[0], PayloadByte(0));
  EXPECT_EQ(reader.Lookup("missing.bin"), nullptr);
}

TEST_F(MslGoldenTest, EmbeddedManifestParses) {
  // The manifest.json resource must parse and validate as a graph manifest,
  // exposing the model contract the runtime executes.
  mslite_llm::MslPackageReader reader;
  ASSERT_TRUE(reader.Open(MSL_GOLDEN_FILE));
  std::vector<uint8_t> manifest_bytes;
  ASSERT_TRUE(reader.Read(kManifestName, &manifest_bytes));
  std::string content(manifest_bytes.begin(), manifest_bytes.end());

  mslite_llm::GraphManifest manifest;
  std::string error;
  ASSERT_EQ(mslite_llm::ParseGraphManifest(content, &manifest, &error), kMSLLM_SUCCESS) << error;
  EXPECT_EQ(manifest.format_version, "1.0");
  EXPECT_EQ(manifest.model_name, "qwen3");
  EXPECT_EQ(manifest.task, "generation");
  EXPECT_EQ(manifest.tokenizer, "vocab/vocab.bin");

  const auto *text = mslite_llm::FindGraph(manifest, "text");
  ASSERT_NE(text, nullptr);
  EXPECT_EQ(text->file, "npu_offline/model.omc");
  EXPECT_EQ(text->weights, "weights/SubGraph_0.weight");
  EXPECT_EQ(text->backend, "nnrt");
  EXPECT_TRUE(text->has_gears);
  EXPECT_EQ(text->options.embedding_format, mslite_llm::EmbeddingFormat::kW4A16);

  const auto *pipeline = mslite_llm::FindPipeline(manifest, "generation");
  ASSERT_NE(pipeline, nullptr);
  ASSERT_EQ(pipeline->stages.size(), 2u);
  EXPECT_EQ(pipeline->stages[0].id, "prefill");
  EXPECT_EQ(pipeline->stages[1].id, "decode");

  // Every resource the manifest names must exist in the package.
  EXPECT_NE(reader.Lookup(text->file), nullptr);
  EXPECT_NE(reader.Lookup(text->weights), nullptr);
  EXPECT_NE(reader.Lookup(manifest.tokenizer), nullptr);
}

}  // namespace
