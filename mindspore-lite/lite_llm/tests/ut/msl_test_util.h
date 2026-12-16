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
// Hand-rolled .msl container and LoRA adapter package writers shared by the
// package-level and the engine-level LoRA tests: the runtime is exercised
// against the raw container contract rather than the Python packer.
#ifndef LITE_LLM_TESTS_UT_MSL_TEST_UTIL_H
#define LITE_LLM_TESTS_UT_MSL_TEST_UTIL_H

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "manifest/msl_format.h"
#include "pipeline/lora_package.h"

namespace mslite_llm_test {

// One adapter weights block: 32 int8 values, matching ``shape`` of
// kTensorName below.
inline constexpr uint64_t kPkgBytes = 32;
inline constexpr uint32_t kTestAlignment = 32;
inline constexpr int kBitsPerByte = 8;
inline constexpr int kUint32Bits = 32;
inline constexpr int kUint64Bits = 64;
inline constexpr uint32_t kUint32Bytes = 4;
inline constexpr uint32_t kUint64Bytes = 8;
inline constexpr size_t kSha256HexLen = 64;
inline constexpr char kTensorName[] = "/model/layers.0/self_attn/q_proj/lora_a/weight";
// Identity every valid adapter shares with its base package.
inline const std::string kSharedLoraId = std::string(kSha256HexLen, 'a');

struct TempPath {
  std::string path;

  ~TempPath() {
    if (!path.empty()) {
      ::unlink(path.c_str());
    }
  }
};

inline std::string TempBase() {
  const char *env = std::getenv("TMPDIR");
  std::string base = (env != nullptr && env[0] != '\0') ? env : "/tmp";
  while (!base.empty() && base.back() == '/') {
    base.pop_back();
  }
  return base;
}

inline std::string MakeTempPath() {
  std::string tmpl = TempBase() + "/msllm_lora_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  const int fd = ::mkstemp(buf.data());
  if (fd < 0) {
    return "";
  }
  ::close(fd);
  return buf.data();
}

// A scratch directory for directory-layout packages; removes the files
// registered with Own / OwnDir on destruction.
class TempDir {
 public:
  TempDir() = default;
  TempDir(const TempDir &) = delete;
  TempDir &operator=(const TempDir &) = delete;
  TempDir(TempDir &&) = default;
  TempDir &operator=(TempDir &&) = default;
  ~TempDir() {
    for (const std::string &name : owned_) {
      ::unlink((path + "/" + name).c_str());
    }
    for (const std::string &name : owned_dirs_) {
      ::rmdir((path + "/" + name).c_str());
    }
    if (!path.empty()) {
      ::rmdir(path.c_str());
    }
  }
  std::string path;

  void Own(const std::string &name) { owned_.push_back(name); }
  void OwnDir(const std::string &name) { owned_dirs_.push_back(name); }

 private:
  std::vector<std::string> owned_;
  std::vector<std::string> owned_dirs_;
};

inline TempDir MakeTempDir() {
  std::string tmpl = TempBase() + "/msllm_lora_dir_XXXXXX";
  std::vector<char> buf(tmpl.begin(), tmpl.end());
  buf.push_back('\0');
  if (::mkdtemp(buf.data()) == nullptr) {
    return TempDir{};
  }
  TempDir dir;
  dir.path = buf.data();
  return dir;
}

inline void AppendU32(std::vector<uint8_t> *out, uint32_t value) {
  for (int shift = 0; shift < kUint32Bits; shift += kBitsPerByte) {
    out->push_back(static_cast<uint8_t>((value >> shift) & 0xff));
  }
}

inline void AppendU64(std::vector<uint8_t> *out, uint64_t value) {
  for (int shift = 0; shift < kUint64Bits; shift += kBitsPerByte) {
    out->push_back(static_cast<uint8_t>((value >> shift) & 0xff));
  }
}

inline void AppendKvString(std::vector<uint8_t> *out, const std::string &key, const std::string &value) {
  AppendU32(out, static_cast<uint32_t>(key.size()));
  out->insert(out->end(), key.begin(), key.end());
  AppendU32(out, mslite_llm::msl_format::kTypeString);
  AppendU32(out, static_cast<uint32_t>(value.size()));
  out->insert(out->end(), value.begin(), value.end());
}

inline void AppendKvUint64(std::vector<uint8_t> *out, const std::string &key, uint64_t value) {
  AppendU32(out, static_cast<uint32_t>(key.size()));
  out->insert(out->end(), key.begin(), key.end());
  AppendU32(out, mslite_llm::msl_format::kTypeUint64);
  AppendU32(out, kUint64Bytes);
  AppendU64(out, value);
}

inline void AppendKvUint32(std::vector<uint8_t> *out, const std::string &key, uint32_t value) {
  AppendU32(out, static_cast<uint32_t>(key.size()));
  out->insert(out->end(), key.begin(), key.end());
  AppendU32(out, mslite_llm::msl_format::kTypeUint32);
  AppendU32(out, kUint32Bytes);
  AppendU32(out, value);
}

inline void AppendKvBool(std::vector<uint8_t> *out, const std::string &key, bool value) {
  AppendU32(out, static_cast<uint32_t>(key.size()));
  out->insert(out->end(), key.begin(), key.end());
  AppendU32(out, mslite_llm::msl_format::kTypeBool);
  AppendU32(out, 1);
  out->push_back(value ? 1 : 0);
}

// Accumulates a KV region and keeps its entry count in step.
class KvBuilder {
 public:
  void AddString(const char *key, const std::string &value) {
    AppendKvString(&bytes_, key, value);
    ++count_;
  }
  void AddBool(const char *key, bool value) {
    AppendKvBool(&bytes_, key, value);
    ++count_;
  }
  void AddUint64(const char *key, uint64_t value) {
    AppendKvUint64(&bytes_, key, value);
    ++count_;
  }
  void AddUint32(const char *key, uint32_t value) {
    AppendKvUint32(&bytes_, key, value);
    ++count_;
  }
  uint32_t count() const { return count_; }
  const std::vector<uint8_t> &bytes() const { return bytes_; }

 private:
  std::vector<uint8_t> bytes_;
  uint32_t count_ = 0;
};

inline size_t AlignUp(size_t value, size_t alignment) { return (value + alignment - 1) & ~(alignment - 1); }

struct MslResource {
  std::string name;
  std::vector<uint8_t> bytes;
};

// Serialises a container by hand: header | KV region | resource table | data.
inline bool WriteMsl(const std::string &path, uint32_t version, const KvBuilder &kv,
                     const std::vector<MslResource> &resources) {
  const size_t table_bytes = resources.size() * mslite_llm::msl_format::kEntrySize;
  const size_t table_end = mslite_llm::msl_format::kHeaderSize + kv.bytes().size() + table_bytes;
  std::vector<uint64_t> offsets(resources.size());
  size_t cursor = AlignUp(table_end, kTestAlignment);
  for (size_t i = 0; i < resources.size(); ++i) {
    offsets[i] = cursor;
    cursor = AlignUp(cursor + resources[i].bytes.size(), kTestAlignment);
  }

  std::vector<uint8_t> file(cursor, 0);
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
  write_u32(mslite_llm::msl_format::kHeaderKvCountPos, kv.count());
  write_u32(mslite_llm::msl_format::kHeaderResourceCountPos, static_cast<uint32_t>(resources.size()));
  write_u32(mslite_llm::msl_format::kHeaderAlignmentPos, kTestAlignment);

  std::copy(kv.bytes().begin(), kv.bytes().end(), file.begin() + mslite_llm::msl_format::kHeaderSize);
  const size_t table_pos = mslite_llm::msl_format::kHeaderSize + kv.bytes().size();
  for (size_t i = 0; i < resources.size(); ++i) {
    const size_t entry_pos = table_pos + i * mslite_llm::msl_format::kEntrySize;
    const std::string &name = resources[i].name;
    const size_t n = std::min(name.size(), mslite_llm::msl_format::kNameSize - 1);
    std::copy_n(name.begin(), n, file.begin() + static_cast<std::ptrdiff_t>(entry_pos));
    write_u64(entry_pos + mslite_llm::msl_format::kEntryOffsetPos, offsets[i]);
    write_u64(entry_pos + mslite_llm::msl_format::kEntrySizePos, resources[i].bytes.size());
    write_u32(entry_pos + mslite_llm::msl_format::kEntryAccessPos, mslite_llm::msl_format::kAccessRead);
    std::copy(resources[i].bytes.begin(), resources[i].bytes.end(),
              file.begin() + static_cast<std::ptrdiff_t>(offsets[i]));
  }

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) {
    return false;
  }
  out.write(reinterpret_cast<const char *>(file.data()), static_cast<std::streamsize>(file.size()));
  return out.good();
}

// A canonical lora_meta.json with one int8 tensor of \p total_bytes bytes.
inline std::string CanonicalLoraMeta(uint64_t total_bytes, uint64_t offset, const char *dtype, int32_t rank = 16) {
  return std::string("{\"format_name\":\"mslite_lora\",\"format_version\":\"0.1\",\"num_tensors\":1,\"rank\":") +
         std::to_string(rank) + ",\"tensors\":[{\"dtype\":\"" + dtype + "\",\"name\":\"" + kTensorName +
         "\",\"offset\":" + std::to_string(offset) +
         ",\"shape\":[32,1],\"size\":32}],\"total_bytes\":" + std::to_string(total_bytes) + "}";
}

inline std::string CanonicalLoraMeta() { return CanonicalLoraMeta(kPkgBytes, 0, "int8"); }

inline std::vector<uint8_t> MetaBytes(const std::string &meta) { return {meta.begin(), meta.end()}; }

struct LoraMslOptions {
  uint32_t container_version = mslite_llm::msl_format::kVersion;
  std::string package_kind = mslite_llm::msl_format::package_kind::kLora;
  std::string format_version = mslite_llm::msl_format::kFormatVersionV10;
  std::string meta;
  std::string lora_id_override;
  bool include_legacy_digest = false;
  std::vector<uint8_t> weights;
  bool omit_meta = false;
  bool omit_weights = false;
  uint64_t kv_total_bytes = kPkgBytes;
  bool kv_total_bytes_uint32 = false;
};

// Writes a LoRA adapter .msl; the caller owns the returned temp file.
inline std::string WriteLoraMsl(const LoraMslOptions &opt) {
  const std::string path = MakeTempPath();
  if (path.empty()) {
    return "";
  }
  std::string meta = opt.meta.empty() ? CanonicalLoraMeta() : opt.meta;
  std::vector<uint8_t> weights = opt.weights;
  if (weights.empty() && !opt.omit_weights) {
    weights.assign(static_cast<size_t>(kPkgBytes), 0x22);
  }
  const std::string lora_id = opt.lora_id_override.empty() ? kSharedLoraId : opt.lora_id_override;

  KvBuilder kv;
  kv.AddString(mslite_llm::msl_format::key::kPackageKind, opt.package_kind);
  kv.AddString(mslite_llm::msl_format::key::kModelFormatVersion, opt.format_version);
  kv.AddString(mslite_llm::msl_format::key::kLoraId, lora_id);
  if (opt.include_legacy_digest) {
    kv.AddString("lora.weight_sha256", std::string(kSha256HexLen, 'b'));
  }
  if (opt.kv_total_bytes_uint32) {
    kv.AddUint32(mslite_llm::msl_format::key::kLoraTotalBytes, static_cast<uint32_t>(opt.kv_total_bytes));
  } else {
    kv.AddUint64(mslite_llm::msl_format::key::kLoraTotalBytes, opt.kv_total_bytes);
  }

  std::vector<MslResource> resources;
  if (!opt.omit_meta) {
    resources.push_back({mslite_llm::kLoraMetaResourceName, MetaBytes(meta)});
  }
  if (!opt.omit_weights) {
    resources.push_back({mslite_llm::kLoraWeightsResourceName, std::move(weights)});
  }
  if (!WriteMsl(path, opt.container_version, kv, resources)) {
    ::unlink(path.c_str());
    return "";
  }
  return path;
}

}  // namespace mslite_llm_test

#endif  // LITE_LLM_TESTS_UT_MSL_TEST_UTIL_H
