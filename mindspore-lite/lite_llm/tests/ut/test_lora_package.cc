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
// LoRA adapter package (.msl) loading: every malformed, truncated or
// mismatched package must be rejected before any weight byte is handed to
// the graph. Packages are built byte-by-byte here so the loader is tested
// against the raw container contract rather than the Python packer.

#include <gtest/gtest.h>

#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

#include "manifest/msl_package_reader.h"
#include "ut/msl_test_util.h"

namespace {

using mslite_llm_test::CanonicalLoraMeta;
using mslite_llm_test::kPkgBytes;
using mslite_llm_test::kSha256HexLen;
using mslite_llm_test::kTensorName;
using mslite_llm_test::LoraMslOptions;
using mslite_llm_test::MakeTempDir;
using mslite_llm_test::MakeTempPath;
using mslite_llm_test::MetaBytes;
using mslite_llm_test::TempBase;
using mslite_llm_test::TempDir;
using mslite_llm_test::TempPath;
using mslite_llm_test::WriteLoraMsl;

// A deliberately small package the misaligned-offset tests build by hand.
constexpr uint64_t kSmallLoraBytes = 64;

std::string ForbiddenFieldMeta() {
  return std::string(
           "{\"format_name\":\"mslite_lora\",\"format_version\":\"0.1\",\"group_size\":32,\"num_tensors\":1,"
           "\"rank\":16,\"tensors\":[{\"dtype\":\"int8\",\"name\":\"") +
         kTensorName + "\",\"offset\":0,\"shape\":[32,1],\"size\":32}],\"total_bytes\":32}";
}

std::string SharedMeta() { return CanonicalLoraMeta(kPkgBytes, 0, "int8"); }

std::string SharedLoraId() { return mslite_llm_test::kSharedLoraId; }

MSLlmStatus Load(const std::string &path, const std::string &meta, mslite_llm::LoraPackage *package,
                 std::string *error) {
  const std::vector<uint8_t> base_meta = MetaBytes(meta);
  const mslite_llm::LoraBaseBinding base{SharedLoraId(), &base_meta, kPkgBytes};
  return mslite_llm::LoadLoraPackage(path, base, package, error);
}

MSLlmStatus LoadTrusted(const std::string &path, const std::string &meta, mslite_llm::LoraPackage *package,
                        std::string *error) {
  const std::vector<uint8_t> base_meta = MetaBytes(meta);
  const mslite_llm::LoraBaseBinding base{SharedLoraId(), &base_meta, kPkgBytes};
  return mslite_llm::LoadLoraPackageTrustedBase(path, base, package, error);
}

TEST(LoraPackage, LoadsValidMsl) {
  TempPath pkg;
  pkg.path = WriteLoraMsl({});
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  ASSERT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_SUCCESS) << error;
  EXPECT_EQ(package.package_kind, mslite_llm::msl_format::package_kind::kLora);
  EXPECT_EQ(package.format_name, mslite_llm::kLoraPackageFormatName);
  EXPECT_EQ(package.format_version, mslite_llm::kLoraLayoutFormatVersion);
  EXPECT_EQ(package.lora_id, SharedLoraId());
  EXPECT_EQ(package.total_bytes, kPkgBytes);
  EXPECT_EQ(package.rank, mslite_llm::kLoraEndToEndRank);
  ASSERT_EQ(package.tensors.size(), 1u);
  EXPECT_EQ(package.tensors[0].name, kTensorName);
  EXPECT_EQ(package.tensors[0].shape, (std::vector<int32_t>{32, 1}));
  EXPECT_EQ(package.tensors[0].dtype, "int8");
  EXPECT_EQ(package.meta_bytes, MetaBytes(SharedMeta()));
  EXPECT_EQ(package.weights, std::vector<uint8_t>(static_cast<size_t>(kPkgBytes), 0x22));
}

// The streaming path reads the weights in pieces; the primitive must return
// any in-range slice unchanged and reject a slice that runs past the entry.
TEST(LoraPackage, ReadsWeightsRange) {
  TempPath pkg;
  pkg.path = WriteLoraMsl({});
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::MslPackageReader reader;
  std::string error;
  ASSERT_TRUE(reader.OpenForRead(pkg.path, &error)) << error;

  std::vector<uint8_t> mid(8, 0);
  ASSERT_EQ(reader.ReadEntryRange(mslite_llm::kLoraWeightsResourceName, 8, mid.size(), mid.data(), &error),
            MSLLM_SUCCESS)
    << error;
  EXPECT_EQ(mid, std::vector<uint8_t>(mid.size(), 0x22));

  std::vector<uint8_t> tail(4, 0);
  const size_t tail_offset = static_cast<size_t>(kPkgBytes) - tail.size();
  ASSERT_EQ(reader.ReadEntryRange(mslite_llm::kLoraWeightsResourceName, tail_offset, tail.size(), tail.data(), &error),
            MSLLM_SUCCESS)
    << error;
  EXPECT_EQ(tail, std::vector<uint8_t>(tail.size(), 0x22));

  EXPECT_EQ(
    reader.ReadEntryRange(mslite_llm::kLoraWeightsResourceName, tail_offset + 1, tail.size(), tail.data(), &error),
    MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, ValidatesTotalBytesInBothIntegerEncodings) {
  mslite_llm::LoraPackage package;
  std::string error;
  for (bool use_uint32 : {false, true}) {
    LoraMslOptions opt;
    opt.kv_total_bytes_uint32 = use_uint32;
    TempPath valid{WriteLoraMsl(opt)};
    ASSERT_FALSE(valid.path.empty());
    EXPECT_EQ(Load(valid.path, SharedMeta(), &package, &error), MSLLM_SUCCESS) << error;

    opt.kv_total_bytes = kPkgBytes + 1;
    TempPath mismatched{WriteLoraMsl(opt)};
    ASSERT_FALSE(mismatched.path.empty());
    EXPECT_EQ(Load(mismatched.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD);
  }
}

TEST(LoraPackage, RejectsDirectoryPath) {
  auto dir = MakeTempDir();
  ASSERT_FALSE(dir.path.empty());
  dir.Own("meta.json");
  std::ofstream(dir.path + "/meta.json") << "x";
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(Load(dir.path, SharedMeta(), &package, &error), MSLLM_ERROR_INVALID_ARGS);
}

TEST(LoraPackage, RejectsEmptyAndMissingPath) {
  mslite_llm::LoraPackage package;
  std::string error;
  const std::vector<uint8_t> base_meta = MetaBytes(SharedMeta());
  const mslite_llm::LoraBaseBinding base{SharedLoraId(), &base_meta, kPkgBytes};
  EXPECT_EQ(mslite_llm::LoadLoraPackage("", base, &package, &error), MSLLM_ERROR_INVALID_ARGS);
  EXPECT_EQ(Load(TempBase() + "/msllm_missing_lora_package.msl", SharedMeta(), &package, &error),
            MSLLM_ERROR_INVALID_ARGS);
}

TEST(LoraPackage, RejectsUnsupportedContainerVersion) {
  LoraMslOptions opt;
  opt.container_version = mslite_llm::msl_format::kVersion + 1;
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsWrongPackageKind) {
  LoraMslOptions opt;
  opt.package_kind = mslite_llm::msl_format::package_kind::kBase;
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsUnsupportedOrMissingFormatVersion) {
  for (const std::string &format_version : {std::string("1.1"), std::string("2.0"), std::string()}) {
    LoraMslOptions opt;
    opt.format_version = format_version;
    TempPath pkg{WriteLoraMsl(opt)};
    ASSERT_FALSE(pkg.path.empty());
    mslite_llm::LoraPackage package;
    std::string error;
    EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD) << format_version;
  }
}

TEST(LoraPackage, RejectsDifferentId) {
  LoraMslOptions opt;
  opt.lora_id_override = std::string(kSha256HexLen, 'b');
  TempPath pkg{WriteLoraMsl(opt)};
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MISMATCHED_LORA);
}

TEST(LoraPackage, AcceptsWeightsWithoutDigest) {
  LoraMslOptions opt;
  opt.weights.assign(static_cast<size_t>(kPkgBytes), 0x7f);
  opt.include_legacy_digest = true;
  TempPath pkg{WriteLoraMsl(opt)};
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  ASSERT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_SUCCESS) << error;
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
  EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsMisalignedOffset) {
  LoraMslOptions opt;
  opt.weights.assign(kSmallLoraBytes, 0x22);
  opt.kv_total_bytes = kSmallLoraBytes;
  opt.meta = CanonicalLoraMeta(kSmallLoraBytes, 32, "int8");
  TempPath aligned{WriteLoraMsl(opt)};
  ASSERT_FALSE(aligned.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  const std::vector<uint8_t> base_meta = MetaBytes(opt.meta);
  const mslite_llm::LoraBaseBinding base{SharedLoraId(), &base_meta, kSmallLoraBytes};
  ASSERT_EQ(mslite_llm::LoadLoraPackage(aligned.path, base, &package, &error), MSLLM_SUCCESS) << error;

  opt.meta = CanonicalLoraMeta(kSmallLoraBytes, 16, "int8");
  TempPath pkg{WriteLoraMsl(opt)};
  ASSERT_FALSE(pkg.path.empty());
  const std::vector<uint8_t> bad_meta = MetaBytes(opt.meta);
  const mslite_llm::LoraBaseBinding bad_base{SharedLoraId(), &bad_meta, kSmallLoraBytes};
  EXPECT_EQ(mslite_llm::LoadLoraPackage(pkg.path, bad_base, &package, &error), MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsUnsupportedDtype) {
  LoraMslOptions opt;
  opt.meta = CanonicalLoraMeta(kPkgBytes, 0, "float32");
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsForbiddenSharedMetaFields) {
  LoraMslOptions opt;
  opt.meta = ForbiddenFieldMeta();
  TempPath pkg;
  pkg.path = WriteLoraMsl(opt);
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, RejectsMissingOrUnsupportedRank) {
  for (const char *rank : {"", "\"rank\":32,", "\"rank\":4294967312,", "\"rank\":16e1,"}) {
    LoraMslOptions opt;
    opt.meta = CanonicalLoraMeta(kPkgBytes, 0, "int8");
    const std::string original = "\"rank\":16,";
    opt.meta.replace(opt.meta.find(original), original.size(), rank);
    TempPath pkg{WriteLoraMsl(opt)};
    ASSERT_FALSE(pkg.path.empty());
    mslite_llm::LoraPackage package;
    std::string error;
    EXPECT_EQ(Load(pkg.path, opt.meta, &package, &error), MSLLM_ERROR_MODEL_LOAD);
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(opt.meta), kPkgBytes, &error));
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
    EXPECT_EQ(Load(pkg.path, meta, &package, &error), MSLLM_ERROR_MODEL_LOAD) << meta;
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error)) << meta;
  }
  std::string error;
  for (const char *suffix : {"", "garbage"}) {
    const std::string meta = valid.substr(0, valid.size() - 1) + suffix;
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error));
  }
  for (const std::string &suffix : {std::string("\0", 1), std::string("\0junk", 5)}) {
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(valid + suffix), kPkgBytes, &error));
  }
  std::string oversized = valid;
  oversized.replace(oversized.find(kTensorName), std::string(kTensorName).size(), std::string(6 * (1 << 20) + 1, 'x'));
  EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(oversized), kPkgBytes, &error));
}

TEST(LoraPackage, BaseMetadataMustMatchDeclaredTotalBytes) {
  std::string error;
  ASSERT_TRUE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(SharedMeta()), kPkgBytes, &error)) << error;
  EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(SharedMeta()), kPkgBytes + 1, &error));
  EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata({}, kPkgBytes, &error));
}

TEST(LoraPackage, RejectsMissingResourcesAndInvalidIds) {
  for (int scenario = 0; scenario < 5; ++scenario) {
    LoraMslOptions opt;
    opt.omit_meta = scenario == 0;
    opt.omit_weights = scenario == 1;
    if (scenario == 2) {
      opt.lora_id_override = "abc";
    }
    if (scenario == 3) {
      opt.lora_id_override = std::string(kSha256HexLen, 'A');
    }
    if (scenario == 4) {
      opt.lora_id_override = std::string(kSha256HexLen, 'g');
    }
    TempPath pkg{WriteLoraMsl(opt)};
    ASSERT_FALSE(pkg.path.empty());
    mslite_llm::LoraPackage package;
    std::string error;
    EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD);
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
  EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD);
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
    EXPECT_EQ(Load(pkg.path, meta, &package, &error), MSLLM_ERROR_MODEL_LOAD);
  }
}

TEST(LoraPackage, ParsesUnicodeEscapesAndRejectsInvalidSurrogates) {
  const std::vector<std::pair<std::string, std::string>> cases = {{"\\u0061", "a"},
                                                                  {"\\u00e9", "\xc3\xa9"},
                                                                  {"\\ud83d\\ude00", "\xf0\x9f\x98\x80"},
                                                                  {"\\u0001", "\x01"},
                                                                  {"\\u0000", std::string(1, '\0')}};
  for (const auto &entry : cases) {
    LoraMslOptions opt;
    opt.meta = SharedMeta();
    opt.meta.replace(opt.meta.find(kTensorName), std::string(kTensorName).size(), entry.first);
    TempPath pkg{WriteLoraMsl(opt)};
    ASSERT_FALSE(pkg.path.empty());
    mslite_llm::LoraPackage package;
    std::string error;
    ASSERT_EQ(Load(pkg.path, opt.meta, &package, &error), MSLLM_SUCCESS) << entry.first << error;
    ASSERT_EQ(package.tensors.size(), 1u);
    EXPECT_EQ(package.tensors[0].name, entry.second);
  }
  std::string error;
  for (const char *encoded : {"\\ud800", "\\udc00", "\\ud800\\u0041", "\\u12xz"}) {
    std::string meta = SharedMeta();
    meta.replace(meta.find(kTensorName), std::string(kTensorName).size(), encoded);
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error)) << encoded;
  }
  std::string meta = SharedMeta();
  meta.replace(meta.find("\"rank\":16"), std::string("\"rank\":16").size(), "\"rank\":16,\"\\u0072ank\":16");
  EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error));
}

TEST(LoraPackage, RejectsInvalidUtf8InMetadata) {
  std::string error;
  for (const std::string &invalid :
       {std::string("\xc0\x80", 2), std::string("\xed\xa0\x80", 3), std::string("\xf4\x90\x80\x80", 4)}) {
    std::string meta = SharedMeta();
    meta.replace(meta.find(kTensorName), std::string(kTensorName).size(), invalid);
    EXPECT_FALSE(mslite_llm::ValidateLoraBaseMetadata(MetaBytes(meta), kPkgBytes, &error));
  }
}

TEST(LoraPackage, CorruptHeadersIgnoreStaleErrno) {
  TempPath pkg{MakeTempPath()};
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  errno = EACCES;
  EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, nullptr), MSLLM_ERROR_MODEL_LOAD);
  std::ofstream(pkg.path, std::ios::binary) << std::string(kSha256HexLen, 'x');
  errno = ENOMEM;
  EXPECT_EQ(Load(pkg.path, SharedMeta(), &package, nullptr), MSLLM_ERROR_MODEL_LOAD);
}

TEST(LoraPackage, UnreadableDirectoryReturnsInvalidArgs) {
  if (::geteuid() == 0) {
    GTEST_SKIP() << "root bypasses directory permissions";
  }
  auto directory = MakeTempDir();
  ASSERT_FALSE(directory.path.empty());
  ASSERT_EQ(::chmod(directory.path.c_str(), 0), 0);
  mslite_llm::LoraPackage package;
  const auto status = Load(directory.path, SharedMeta(), &package, nullptr);
  EXPECT_EQ(::chmod(directory.path.c_str(), S_IRWXU), 0);
  EXPECT_EQ(status, MSLLM_ERROR_INVALID_ARGS);
}

TEST(LoraPackage, TrustedBaseReusesValidatedLayout) {
  TempPath pkg{WriteLoraMsl({})};
  ASSERT_FALSE(pkg.path.empty());

  mslite_llm::LoraPackage strict;
  std::string error;
  ASSERT_EQ(Load(pkg.path, SharedMeta(), &strict, &error), MSLLM_SUCCESS) << error;
  ASSERT_EQ(strict.tensors.size(), 1u);

  mslite_llm::LoraPackage trusted;
  ASSERT_EQ(LoadTrusted(pkg.path, SharedMeta(), &trusted, &error), MSLLM_SUCCESS) << error;
  // Byte-identical meta: the layout was already validated at Build, so it is
  // reused instead of parsed again, but the size and weights still come through.
  EXPECT_TRUE(trusted.tensors.empty());
  EXPECT_EQ(trusted.total_bytes, kPkgBytes);
  EXPECT_EQ(trusted.meta_bytes, MetaBytes(SharedMeta()));
  EXPECT_EQ(trusted.weights, std::vector<uint8_t>(static_cast<size_t>(kPkgBytes), 0x22));
}

TEST(LoraPackage, TrustedBaseStillRejectsDivergentMeta) {
  LoraMslOptions opt;
  opt.weights.assign(kSmallLoraBytes, 0x22);
  opt.kv_total_bytes = kSmallLoraBytes;
  opt.meta = CanonicalLoraMeta(kSmallLoraBytes, 0, "int8");
  TempPath pkg{WriteLoraMsl(opt)};
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  // The adapter meta differs from the base, so it is fully parsed and then
  // rejected by the binding check.
  EXPECT_EQ(LoadTrusted(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MODEL_LOAD);
  EXPECT_FALSE(error.empty());
}

TEST(LoraPackage, TrustedBaseStillRejectsForeignLoraId) {
  LoraMslOptions opt;
  opt.lora_id_override = std::string(kSha256HexLen, 'b');
  TempPath pkg{WriteLoraMsl(opt)};
  ASSERT_FALSE(pkg.path.empty());
  mslite_llm::LoraPackage package;
  std::string error;
  EXPECT_EQ(LoadTrusted(pkg.path, SharedMeta(), &package, &error), MSLLM_ERROR_MISMATCHED_LORA);
}

}  // namespace
