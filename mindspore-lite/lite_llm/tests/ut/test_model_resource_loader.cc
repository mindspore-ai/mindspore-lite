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

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <string>
#include <vector>
#include <utility>

#include "manifest/model_manifest.h"
#include "manifest/msl_package_reader.h"

namespace mslite_llm {
namespace {

using namespace std::chrono;  // NOLINT(build/namespaces)

std::string MakeStamp() { return std::to_string(steady_clock::now().time_since_epoch().count()); }

constexpr char kModelMetadataJson[] = R"({
  "model_name": "test-model",
  "version": "0.1.0",
  "format_version": "1.0",
  "dtype": "float32",
  "architecture": {
    "name": "qwen3",
    "num_layers": 28,
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_heads": 16,
    "num_kv_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "max_position_embeddings": 40960,
    "rope_theta": 1000000.0,
    "norm_eps": 1e-6,
    "tie_word_embeddings": true
  },)";

/// Create a minimal valid manifest.json in `root`.
void WriteManifest(const std::filesystem::path &root, const std::string &extra_json = "",
                   const std::string &npu_extra_json = "") {
  auto path = root / "manifest.json";
  std::ofstream out(path);
  out << kModelMetadataJson << extra_json << R"(
  "litert": {
    "precision": "float32",
    "capabilities": {
      "prefill": { "path": "prefill/graph.ms", "seq_len": 4096 },
      "decode": { "path": "decode/graph.ms", "dynamic_past_len": true, "max_past_len": 4096 }
    },
    "graph_io": {
      "prefill": {
        "inputs": [{"name": "input_ids", "role": "input_ids", "dtype": "int32", "shape": [1, -1]}],
        "outputs": [{"name": "logits", "role": "logits", "dtype": "float32", "shape": [1, -1, 151936],
                     "token_axis": 1, "vocab_axis": 2}]
      },
      "decode": {
        "inputs": [{"name": "input_ids", "role": "input_ids", "dtype": "int32", "shape": [1, 1]}],
        "outputs": [{"name": "logits", "role": "logits", "dtype": "float32", "shape": [1, 1, 151936],
                     "token_axis": 1, "vocab_axis": 2}]
      }
    }
  },
  "assets": {
    "tokenizer": "vocab/vocab.bin",
    "embedding": "embedding/embedding.bin",
    "embedding_fp16": "embedding/embedding_fp16.bin",
    "rope_sin": "rope/sin.bin",
    "rope_cos": "rope/cos.bin",
    "attention_mask": "mask/attention_mask.bin"
  },
  "npu": {
    "max_length": 4096,
    "chunk_size": 128)"
      << npu_extra_json << R"(
  }
})";
}

/// Create a minimal directory tree for a valid .msl package.
std::filesystem::path MakePackage(const std::string &suffix = "") {
  auto root = std::filesystem::temp_directory_path() / ("test_msl_" + MakeStamp() + suffix);
  std::filesystem::create_directories(root);
  std::filesystem::create_directories(root / "prefill");
  std::filesystem::create_directories(root / "decode");
  std::filesystem::create_directories(root / "vocab");
  std::filesystem::create_directories(root / "embedding");
  std::filesystem::create_directories(root / "rope");
  std::filesystem::create_directories(root / "mask");
  // Touch required asset files.
  std::ofstream(root / "prefill/graph.ms").close();
  std::ofstream(root / "decode/graph.ms").close();
  std::ofstream(root / "vocab/vocab.bin").close();
  std::ofstream(root / "embedding/embedding.bin").close();
  std::ofstream(root / "embedding/embedding_fp16.bin").close();
  std::ofstream(root / "rope/sin.bin").close();
  std::ofstream(root / "rope/cos.bin").close();
  std::ofstream(root / "mask/attention_mask.bin").close();
  return root;
}

// Path Safety Tests

TEST(PathSafety, RejectsEmptyPath) { EXPECT_FALSE(IsPackageRelativePath("")); }

TEST(PathSafety, RejectsAbsolutePath) {
  EXPECT_FALSE(IsPackageRelativePath("/etc/passwd"));
  EXPECT_FALSE(IsPackageRelativePath("C:\\windows\\system32"));
}

TEST(PathSafety, RejectsParentTraversal) {
  EXPECT_FALSE(IsPackageRelativePath("../outside/vocab.bin"));
  EXPECT_FALSE(IsPackageRelativePath("subdir/../../../escape.bin"));
  EXPECT_FALSE(IsPackageRelativePath(".."));
}

TEST(PathSafety, AcceptsSimpleRelative) {
  EXPECT_TRUE(IsPackageRelativePath("vocab/vocab.bin"));
  EXPECT_TRUE(IsPackageRelativePath("prefill/graph.ms"));
  EXPECT_TRUE(IsPackageRelativePath("a/b/c/d.bin"));
}

TEST(PathSafety, RejectsDriveColon) { EXPECT_FALSE(IsPackageRelativePath("D:file.bin")); }

// Manifest Parsing with Assets

TEST(ManifestAssets, ParsesAssetsSection) {
  auto root = MakePackage("_assets");
  WriteManifest(root);
  ModelManifest manifest;
  auto status = LoadModelManifest((root / "manifest.json").string(), &manifest);
  ASSERT_EQ(status, MSLLM_SUCCESS);
  EXPECT_TRUE(manifest.assets.present);
  EXPECT_EQ(manifest.model_name, "test-model");
  EXPECT_EQ(manifest.architecture.name, "qwen3");
  EXPECT_EQ(manifest.assets.tokenizer, "vocab/vocab.bin");
  EXPECT_EQ(manifest.assets.embedding, "embedding/embedding.bin");
  EXPECT_EQ(manifest.assets.rope_sin, "rope/sin.bin");
  EXPECT_EQ(manifest.assets.rope_cos, "rope/cos.bin");
  std::filesystem::remove_all(root);
}

TEST(ManifestAssets, HandlesMissingAssetsSection) {
  auto root = MakePackage("_no_assets");
  // Write manifest without assets field
  {
    auto path = root / "manifest.json";
    std::ofstream out(path);
    out << R"({"model_name":"test","version":"1","format_version":"1.0","dtype":"float32"})";
  }
  ModelManifest manifest;
  auto status = LoadModelManifest((root / "manifest.json").string(), &manifest);
  ASSERT_EQ(status, MSLLM_SUCCESS);
  EXPECT_FALSE(manifest.assets.present);
  EXPECT_TRUE(manifest.assets.tokenizer.empty());
  std::filesystem::remove_all(root);
}

TEST(ManifestVision, RectangularGridGeometry) {
  const std::string manifest_json = R"({
    "model_name": "rect", "version": "1.0.0",
    "architecture": {
      "vision": {"image_size": 224, "image_width": 448, "patch_size": 16,
                 "spatial_merge_size": 2}
    }
  })";
  ModelManifest manifest;
  ASSERT_EQ(ParseManifest(manifest_json, &manifest), MSLLM_SUCCESS);
  EXPECT_TRUE(manifest.vision.present);
  EXPECT_EQ(manifest.vision.image_size, 224);
  EXPECT_EQ(manifest.vision.image_width, 448);
  EXPECT_EQ(manifest.vision.Width(), 448);
  EXPECT_EQ(manifest.vision.GridH(), 7);
  EXPECT_EQ(manifest.vision.GridW(), 14);
  EXPECT_EQ(manifest.vision.ImageTokenCount(), 98);
}

TEST(ManifestVision, RejectsZeroPatchAndUnrepresentableGraphShapes) {
  for (const std::string fields :
       {R"("patch_size":0)", R"("temporal_patch_size":0)", R"("image_size":1048576,"patch_size":1)",
        R"("image_size":131072,"patch_size":65536)"}) {
    const std::string json = R"({"model_name":"invalid","version":"1.0.0","architecture":{"vision":{)" + fields + "}}}";
    ModelManifest manifest;
    std::string error;
    EXPECT_EQ(ParseManifest(json, &manifest, &error), MSLLM_ERROR_INVALID_ARGS) << fields;
    EXPECT_EQ(error, "invalid vision geometry");
  }
}

TEST(ManifestVision, SquareFallbackWhenWidthAbsent) {
  const std::string manifest_json = R"({
    "model_name": "square", "version": "1.0.0",
    "architecture": {
      "vision": {"image_size": 448, "patch_size": 16, "spatial_merge_size": 2}
    }
  })";
  ModelManifest manifest;
  ASSERT_EQ(ParseManifest(manifest_json, &manifest), MSLLM_SUCCESS);
  EXPECT_EQ(manifest.vision.image_width, 0);
  EXPECT_EQ(manifest.vision.Width(), 448);
  EXPECT_EQ(manifest.vision.GridH(), 14);
  EXPECT_EQ(manifest.vision.GridW(), 14);
  EXPECT_EQ(manifest.vision.ImageTokenCount(), 196);
}

// Resource Loader Tests

TEST(ModelResourceLoader, LoadsValidNpuPackage) {
  auto root = MakePackage("_npu");
  WriteManifest(root);
  ModelResources resources;
  auto status = LoadModelResources(root.string(), &resources, MSLLM_BACKEND_NNRT);
  ASSERT_EQ(status, MSLLM_SUCCESS);
  EXPECT_FALSE(resources.prefill_path.empty());
  EXPECT_FALSE(resources.decode_path.empty());
  EXPECT_FALSE(resources.tokenizer_path.empty());
  std::filesystem::remove_all(root);
}

TEST(ModelResourceLoader, RejectsMissingNpuPrefill) {
  auto root = MakePackage("_npu_no_prefill");
  // Write manifest without prefill graph.
  auto path = root / "manifest.json";
  std::ofstream out(path);
  out << R"({
  "model_name": "test", "version": "1", "format_version": "1.0", "dtype": "float32",
  "architecture": {"num_layers": 1, "hidden_size": 128, "intermediate_size": 512, "num_heads": 2,
                   "num_kv_heads": 2, "head_dim": 64, "vocab_size": 100, "max_position_embeddings": 512,
                   "rope_theta": 10000, "norm_eps": 1e-6, "tie_word_embeddings": false},
  "litert": {"precision": "float32",
             "capabilities": {"decode": {"path": "decode/graph.ms"}},
             "graph_io": {"prefill": {"inputs": [], "outputs": []}}},
  "assets": {"tokenizer": "vocab/vocab.bin"}
})";
  out.close();  // flush before the loader reads the manifest
  ModelResources resources;
  std::string error;
  auto status = LoadModelResources(root.string(), &resources, MSLLM_BACKEND_NNRT, &error);
  EXPECT_EQ(status, MSLLM_ERROR_MODEL_LOAD);
  EXPECT_FALSE(error.empty());
  std::filesystem::remove_all(root);
}

TEST(ModelResourceLoader, RejectsMissingManifest) {
  auto root = MakePackage("_no_manifest");
  std::filesystem::remove(root / "manifest.json");
  ModelResources resources;
  auto status = LoadModelResources(root.string(), &resources, MSLLM_BACKEND_NNRT);
  EXPECT_EQ(status, MSLLM_ERROR_IO);
  std::filesystem::remove_all(root);
}

TEST(ModelResourceLoader, NullResourcesIsInvalidArg) {
  std::string error;
  auto status = LoadModelResources("/nonexistent", nullptr, MSLLM_BACKEND_NNRT, &error);
  EXPECT_EQ(status, MSLLM_ERROR_INVALID_ARGS);
  EXPECT_FALSE(error.empty());
}

// Single-file .msl (v1) Tests

// Little-endian serialization helpers: field widths in bytes and bits.
constexpr int kU32SizeBytes = 4;
constexpr int kU64SizeBytes = 8;
constexpr int kBitsPerByte = 8;

void WriteU32(std::vector<uint8_t> *buf, uint32_t v) {
  for (int i = 0; i < kU32SizeBytes; ++i) {
    buf->push_back(static_cast<uint8_t>((v >> (kBitsPerByte * i)) & 0xFF));
  }
}

void WriteU64(std::vector<uint8_t> *buf, uint64_t v) {
  for (int i = 0; i < kU64SizeBytes; ++i) {
    buf->push_back(static_cast<uint8_t>((v >> (kBitsPerByte * i)) & 0xFF));
  }
}

std::vector<uint8_t> StrVal(const std::string &s) { return std::vector<uint8_t>(s.begin(), s.end()); }
std::vector<uint8_t> U32Val(uint32_t v) {
  std::vector<uint8_t> b;
  WriteU32(&b, v);
  return b;
}
std::vector<uint8_t> BoolVal(bool v) { return std::vector<uint8_t>{static_cast<uint8_t>(v ? 1u : 0u)}; }

void WriteKvEntry(std::vector<uint8_t> *buf, const std::string &key, uint32_t type, const std::vector<uint8_t> &value) {
  WriteU32(buf, static_cast<uint32_t>(key.size()));
  buf->insert(buf->end(), key.begin(), key.end());
  WriteU32(buf, type);
  WriteU32(buf, static_cast<uint32_t>(value.size()));
  buf->insert(buf->end(), value.begin(), value.end());
}

constexpr size_t kNameSize = 64;  // .msl v1 resource-table name field width

/// Build a single-file .msl (v1: .MSL header + KV region + resource table +
/// data) from KV pairs and (name, content) resource pairs.
void WriteSingleFileMslV1(const std::filesystem::path &path,
                          const std::vector<std::pair<std::string, std::pair<uint32_t, std::vector<uint8_t>>>> &kv,
                          const std::vector<std::pair<std::string, std::string>> &resources,
                          uint32_t alignment = 4096) {
  std::vector<uint8_t> buf;
  const char kMagic[4] = {'.', 'M', 'S', 'L'};
  buf.insert(buf.end(), kMagic, kMagic + sizeof(kMagic));
  WriteU32(&buf, 1);                                        // version
  WriteU32(&buf, static_cast<uint32_t>(kv.size()));         // kv_count
  WriteU32(&buf, static_cast<uint32_t>(resources.size()));  // resource_count
  WriteU32(&buf, alignment);                                // alignment
  WriteU32(&buf, 0);                                        // reserved

  for (const auto &[key, typed] : kv) {
    WriteKvEntry(&buf, key, typed.first, typed.second);
  }

  // Layout: header | KV region | resource table | aligned payloads.
  uint64_t cursor = 24 + static_cast<uint64_t>(buf.size()) + 88 * resources.size();
  std::vector<uint64_t> offsets;
  for (const auto &[name, content] : resources) {
    const uint64_t aligned = ((cursor + alignment - 1) / alignment) * alignment;
    offsets.push_back(aligned);
    for (size_t j = 0; j < kNameSize; ++j) {
      buf.push_back(j < name.size() ? static_cast<uint8_t>(name[j]) : 0);
    }
    WriteU64(&buf, aligned);
    WriteU64(&buf, content.size());
    WriteU32(&buf, 1);  // access (read)
    WriteU32(&buf, 0);  // reserved
    cursor = aligned + content.size();
  }

  // Append payloads, padding each to its aligned offset from the table.
  for (size_t i = 0; i < resources.size(); ++i) {
    while (buf.size() < offsets[i]) {
      buf.push_back(0);
    }
    buf.insert(buf.end(), resources[i].second.begin(), resources[i].second.end());
  }

  std::ofstream out(path, std::ios::binary);
  const void *bytes = buf.data();
  out.write(static_cast<const char *>(bytes), static_cast<std::streamsize>(buf.size()));
}

struct QuantLayoutCase {
  const char *name = "";
  bool quantized = false;
  const char *layout = "";
  int group_size = 0;
  bool valid = false;
  const char *layout_key = "q4_0_weight_layout";
  const char *embedding_format = "W4A16";
};

const QuantLayoutCase kQuantLayoutCases[] = {
  {"compact_phase4", true, "q4_0_nzf_compact_phase4", 32, true},
  {"old_padded_phase4", true, "q4_0_nzf_phase4", 32, false},
  {"old_adjacent_byte_nzf", true, "q4_0_nzf", 32, false},
  {"legacy_generic_layout_key", true, "q4_0_nzf_compact_phase4", 32, false, "weight_layout"},
  {"legacy_planar_missing_marker", true, "", 32, false},
  {"legacy_planar_explicit_marker", true, "q4_0_planar", 32, false},
  {"unknown_layout", true, "future_layout", 32, false},
  {"wrong_group_size", true, "q4_0_nzf_compact_phase4", 16, false},
  {"fp16_without_layout", false, "", 32, true, "q4_0_weight_layout", "FP16"},
  {"unquantized_w4a16", false, "", 32, false},
  {"s16s4_without_q4_marker", true, "", 128, false, "q4_0_weight_layout", "S16S4_NZ_A1024"},
  {"s16s4_static128", true, "", 128, false, "q4_0_weight_layout", "S16S4_NZ_A128"},
  {"s16s4_legacy_v1", true, "", 128, false, "q4_0_weight_layout", "S16S4_NZ_V1"},
  {"s16s4_unified", true, "", 128, true, "q4_0_weight_layout", "S16S4"},
  {"s16s4_static128_wrong_group", true, "", 32, false, "q4_0_weight_layout", "S16S4_NZ_A128"},
  {"s16s4_static128_unquantized", false, "", 128, false, "q4_0_weight_layout", "S16S4_NZ_A128"},
  {"s16s4_wrong_group", true, "", 32, false, "q4_0_weight_layout", "S16S4_NZ_A1024"},
  {"s16s4_unquantized", false, "", 128, false, "q4_0_weight_layout", "S16S4_NZ_A1024"},
  {"unknown_embedding_format", true, "q4_0_nzf_compact_phase4", 32, false, "q4_0_weight_layout", "unknown"},
};

TEST(ManifestQuantLayout, ValidatesJsonLayoutAndPreservesFp16Compatibility) {
  for (const auto &item : kQuantLayoutCases) {
    SCOPED_TRACE(item.name);
    const auto root = MakePackage(item.name);
    std::string npu = std::string(",\"embedding_quant\":") + (item.quantized ? "true" : "false") +
                      ",\"scale_gp_size\":" + std::to_string(item.group_size);
    if (item.layout[0] != '\0') {
      npu += std::string(",\"") + item.layout_key + "\":\"" + item.layout + "\"";
    }
    npu += std::string(",\"embedding_format\":\"") + item.embedding_format + "\"";
    WriteManifest(root, "", npu);
    ModelManifest manifest;
    std::string error;
    const auto status = LoadModelManifest((root / "manifest.json").string(), &manifest, &error);
    EXPECT_EQ(status, item.valid ? MSLLM_SUCCESS : MSLLM_ERROR_INVALID_ARGS) << error;
    if (item.valid) {
      EXPECT_EQ(manifest.npu.embedding_quant, item.quantized);
      EXPECT_EQ(manifest.npu.q4_0_weight_layout, item.layout);
      EXPECT_EQ(manifest.npu.scale_gp_size, item.group_size);
      EXPECT_EQ(manifest.npu.embedding_format, std::string(item.embedding_format) == "FP16" ? EmbeddingFormat::kFP16
                                               : std::string(item.embedding_format) == "W4A16"
                                                 ? EmbeddingFormat::kW4A16
                                                 : EmbeddingFormat::kS16S4);
    }
    // Reject padded, adjacent-byte NZF and planar packages before the
    // embedding payload can be silently interpreted as compact phase4.
    ModelResources resources;
    EXPECT_EQ(LoadModelResources(root.string(), &resources, MSLLM_BACKEND_NNRT, &error),
              item.valid ? MSLLM_SUCCESS : MSLLM_ERROR_INVALID_ARGS)
      << error;
    std::filesystem::remove_all(root);
  }
}

TEST(ManifestEmbeddingFormat, Fp16RequiresUnquantizedStorage) {
  for (bool quantized : {false, true}) {
    const auto root = MakePackage("_fp16");
    WriteManifest(root, "",
                  std::string(",\"embedding_format\":\"FP16\",\"embedding_quant\":") + (quantized ? "true" : "false"));
    ModelManifest manifest;
    EXPECT_EQ(LoadModelManifest((root / "manifest.json").string(), &manifest),
              quantized ? MSLLM_ERROR_INVALID_ARGS : MSLLM_SUCCESS);
    if (!quantized) {
      EXPECT_EQ(manifest.npu.embedding_format, EmbeddingFormat::kFP16);
    }
    std::filesystem::remove_all(root);
  }
}

// npu.skip_lmhead=true requires a quantized embedding format: only S16S4 and
// W4A16 ship a skip shell operator for the tied lm_head MatMul.
TEST(ManifestSkipLmhead, RejectsFp16AndAcceptsQuantizedFormats) {
  struct SkipLmheadCase {
    const char *name;
    const char *embedding_format;
    bool valid;
  };
  const SkipLmheadCase kCases[] = {
    {"s16s4_accepted", "S16S4", true},
    {"w4a16_accepted", "W4A16", true},
    {"fp16_rejected", "FP16", false},
  };
  for (const auto &item : kCases) {
    SCOPED_TRACE(item.name);
    const bool quantized = std::string(item.embedding_format) != "FP16";
    const auto root = MakePackage(std::string("_skip_") + item.name);
    std::string npu = std::string(",\"skip_lmhead\":true,\"embedding_format\":\"") + item.embedding_format +
                      "\",\"embedding_quant\":" + (quantized ? "true" : "false");
    if (std::string(item.embedding_format) == "S16S4") {
      npu += ",\"scale_gp_size\":128";
    } else if (quantized) {
      npu += ",\"scale_gp_size\":32,\"q4_0_weight_layout\":\"q4_0_nzf_compact_phase4\"";
    }
    WriteManifest(root, "", npu);
    ModelManifest manifest;
    std::string error;
    const auto status = LoadModelManifest((root / "manifest.json").string(), &manifest, &error);
    EXPECT_EQ(status, item.valid ? MSLLM_SUCCESS : MSLLM_ERROR_INVALID_ARGS) << error;
    if (!item.valid) {
      EXPECT_NE(error.find("npu.skip_lmhead"), std::string::npos);
    } else {
      EXPECT_TRUE(manifest.npu.skip_lmhead);
    }
    std::filesystem::remove_all(root);
  }
}

TEST(ManifestSkipLmhead, ValidatesKvFormatGate) {
  struct SkipLmheadCase {
    const char *name;
    const char *embedding_format;
    const char *layout;
    uint32_t group_size;
    bool valid;
  };
  const SkipLmheadCase kCases[] = {
    {"s16s4_accepted", "S16S4", "", 128, true},
    {"w4a16_accepted", "W4A16", "q4_0_nzf_compact_phase4", 32, true},
    {"fp16_rejected", "FP16", "", 32, false},
  };
  for (const auto &item : kCases) {
    SCOPED_TRACE(item.name);
    const bool quantized = std::string(item.embedding_format) != "FP16";
    const auto path = std::filesystem::temp_directory_path() / ("test_msl_skip_" + MakeStamp() + ".msl");
    const uint32_t kString = msl_format::kTypeString;
    const uint32_t kUint32 = msl_format::kTypeUint32;
    std::vector<std::pair<std::string, std::pair<uint32_t, std::vector<uint8_t>>>> kv = {
      {"model.name", {kString, StrVal("test")}},
      {"arch.name", {kString, StrVal("qwen3")}},
      {"litert.prefill.path", {kString, StrVal("npu_offline/x.omc")}},
      {"asset.tokenizer", {kString, StrVal("vocab/vocab.bin")}},
      {"asset.embedding", {kString, StrVal("assets/embedding.bin")}},
      {"asset.rope_cos", {kString, StrVal("assets/rope_cos.bin")}},
      {"asset.rope_sin", {kString, StrVal("assets/rope_sin.bin")}},
      {"asset.attention_mask", {kString, StrVal("assets/attention_mask.bin")}},
      {"npu.max_length", {kUint32, U32Val(1024)}},
      {"npu.chunk_size", {kUint32, U32Val(128)}},
      {"npu.embedding_quant", {msl_format::kTypeBool, BoolVal(quantized)}},
      {"npu.skip_lmhead", {msl_format::kTypeBool, BoolVal(true)}},
      {"npu.scale_gp_size", {kUint32, U32Val(item.group_size)}},
      {"npu.embedding_format", {kString, StrVal(item.embedding_format)}},
    };
    if (item.layout[0] != '\0') {
      kv.emplace_back("npu.q4_0_weight_layout", std::make_pair(kString, StrVal(item.layout)));
    }
    WriteSingleFileMslV1(path, kv,
                         {{"npu_offline/x.omc", "omc"},
                          {"vocab/vocab.bin", "v"},
                          {"assets/embedding.bin", "e"},
                          {"assets/rope_cos.bin", "c"},
                          {"assets/rope_sin.bin", "s"},
                          {"assets/attention_mask.bin", "m"}});
    MslPackageReader reader;
    std::string error;
    ASSERT_TRUE(reader.Open(path.string(), &error)) << error;
    ModelManifest manifest;
    const auto status = BuildModelManifestFromKv(reader, &manifest, &error);
    EXPECT_EQ(status, item.valid ? MSLLM_SUCCESS : MSLLM_ERROR_INVALID_ARGS) << error;
    if (!item.valid) {
      EXPECT_NE(error.find("npu.skip_lmhead"), std::string::npos);
    } else {
      EXPECT_TRUE(manifest.npu.skip_lmhead);
    }
    std::filesystem::remove(path);
  }
}

TEST(ManifestArchitecture, ReadsNameIndependentlyOfPackageName) {
  const auto path = std::filesystem::temp_directory_path() / ("test_msl_arch_" + MakeStamp() + ".msl");
  const uint32_t kString = msl_format::kTypeString;
  WriteSingleFileMslV1(
    path, {{"model.name", {kString, StrVal("custom-output")}}, {"arch.name", {kString, StrVal("qwen3")}}}, {});
  MslPackageReader reader;
  std::string error;
  ASSERT_TRUE(reader.Open(path.string(), &error)) << error;
  ModelManifest manifest;
  ASSERT_EQ(BuildModelManifestFromKv(reader, &manifest, &error), MSLLM_SUCCESS) << error;
  EXPECT_EQ(manifest.model_name, "custom-output");
  EXPECT_EQ(manifest.architecture.name, "qwen3");
  std::filesystem::remove(path);
}

TEST(ManifestQuantLayout, ValidatesKvLayoutAndPreservesFp16Compatibility) {
  // Reuse the output so a prior compact marker cannot authorize a later
  // unmarked package or a legacy key.
  ModelManifest manifest;
  for (const auto &item : kQuantLayoutCases) {
    SCOPED_TRACE(item.name);
    const auto path = std::filesystem::temp_directory_path() / ("test_msl_layout_" + MakeStamp() + ".msl");
    const uint32_t kString = msl_format::kTypeString;
    const uint32_t kUint32 = msl_format::kTypeUint32;
    std::vector<std::pair<std::string, std::pair<uint32_t, std::vector<uint8_t>>>> kv = {
      {"model.name", {kString, StrVal("test")}},
      {"arch.name", {kString, StrVal("qwen3")}},
      {"litert.prefill.path", {kString, StrVal("npu_offline/x.omc")}},
      {"asset.tokenizer", {kString, StrVal("vocab/vocab.bin")}},
      {"asset.embedding", {kString, StrVal("assets/embedding.bin")}},
      {"asset.rope_cos", {kString, StrVal("assets/rope_cos.bin")}},
      {"asset.rope_sin", {kString, StrVal("assets/rope_sin.bin")}},
      {"asset.attention_mask", {kString, StrVal("assets/attention_mask.bin")}},
      {"npu.max_length", {kUint32, U32Val(1024)}},
      {"npu.chunk_size", {kUint32, U32Val(128)}},
      {"npu.embedding_quant", {msl_format::kTypeBool, BoolVal(item.quantized)}},
      {"npu.scale_gp_size", {kUint32, U32Val(item.group_size)}},
      {"npu.embedding_format", {kString, StrVal(item.embedding_format)}},
    };
    if (item.layout[0] != '\0') {
      kv.emplace_back(std::string("npu.") + item.layout_key, std::make_pair(kString, StrVal(item.layout)));
    }
    WriteSingleFileMslV1(path, kv,
                         {{"npu_offline/x.omc", "omc"},
                          {"vocab/vocab.bin", "v"},
                          {"assets/embedding.bin", "e"},
                          {"assets/rope_cos.bin", "c"},
                          {"assets/rope_sin.bin", "s"},
                          {"assets/attention_mask.bin", "m"}});
    MslPackageReader reader;
    std::string error;
    ASSERT_TRUE(reader.Open(path.string(), &error)) << error;
    const auto status = BuildModelManifestFromKv(reader, &manifest, &error);
    if (status == MSLLM_SUCCESS) {
      EXPECT_EQ(manifest.model_name, "test");
      EXPECT_EQ(manifest.architecture.name, "qwen3");
    }
    EXPECT_EQ(status, item.valid ? MSLLM_SUCCESS : MSLLM_ERROR_INVALID_ARGS) << error;
    if (item.valid) {
      EXPECT_EQ(manifest.npu.embedding_quant, item.quantized);
      EXPECT_EQ(manifest.npu.q4_0_weight_layout, item.layout);
      EXPECT_EQ(manifest.npu.scale_gp_size, item.group_size);
      EXPECT_EQ(manifest.npu.embedding_format, std::string(item.embedding_format) == "FP16" ? EmbeddingFormat::kFP16
                                               : std::string(item.embedding_format) == "W4A16"
                                                 ? EmbeddingFormat::kW4A16
                                                 : EmbeddingFormat::kS16S4);
    }
    ModelResources resources;
    EXPECT_EQ(LoadModelResources(path.string(), &resources, MSLLM_BACKEND_NNRT, &error),
              item.valid ? MSLLM_SUCCESS : MSLLM_ERROR_INVALID_ARGS)
      << error;
    std::filesystem::remove(path);
  }
}

TEST(MslPackageReader, ParsesAndReadsEntries) {
  auto path = std::filesystem::temp_directory_path() / ("test_msl_single_" + MakeStamp() + ".msl");
  const uint32_t kTypeString = mslite_llm::msl_format::kTypeString;
  WriteSingleFileMslV1(path, {{"model.name", {kTypeString, StrVal("t")}}},
                       {{"npu_offline/x.omc", "omcdata"}, {"assets/embedding_quant.bin", "embdata"}});

  MslPackageReader reader;
  std::string err;
  ASSERT_TRUE(reader.Open(path.string(), &err)) << err;
  EXPECT_EQ(reader.entry_count(), 2u);
  EXPECT_EQ(reader.kv_count(), 1u);
  EXPECT_NE(reader.Lookup("npu_offline/x.omc"), nullptr);
  EXPECT_EQ(reader.Lookup("missing.bin"), nullptr);

  std::string name;
  EXPECT_TRUE(reader.GetKvString("model.name", &name));
  EXPECT_EQ(name, "t");

  std::vector<uint8_t> out;
  ASSERT_TRUE(reader.Read("npu_offline/x.omc", &out));
  EXPECT_EQ(std::string(out.begin(), out.end()), "omcdata");

  const uint8_t *data = nullptr;
  size_t size = 0;
  ASSERT_TRUE(reader.Mmap("assets/embedding_quant.bin", &data, &size));
  EXPECT_EQ(size, 7u);
  EXPECT_EQ(std::string(reinterpret_cast<const char *>(data), size), "embdata");
  std::filesystem::remove(path);
}

TEST(MslPackageReader, ReadModeUsesOpenedFileAndReportsTruncation) {
  auto path = std::filesystem::temp_directory_path() / ("test_msl_pread_" + MakeStamp() + ".msl");
  auto original = path.string() + ".original";
  WriteSingleFileMslV1(path, {{"model.name", {msl_format::kTypeString, StrVal("original")}}},
                       {{"weights.bin", "original weights"}});
  MslPackageReader reader;
  std::string error;
  ASSERT_TRUE(reader.OpenForRead(path.string(), &error)) << error;
  std::filesystem::rename(path, original);
  WriteSingleFileMslV1(path, {}, {{"weights.bin", "replacement"}});
  std::vector<uint8_t> weights;
  ASSERT_EQ(reader.ReadEntry("weights.bin", &weights, &error), MSLLM_SUCCESS);
  EXPECT_EQ(std::string(weights.begin(), weights.end()), "original weights");
  std::filesystem::resize_file(original, 0);
  EXPECT_EQ(reader.ReadEntry("weights.bin", &weights, &error), MSLLM_ERROR_MODEL_LOAD);
  EXPECT_TRUE(weights.empty());
  std::filesystem::remove(path);
  std::filesystem::remove(original);
}

TEST(MslPackageReader, SkipsUnknownKvAndRejectsUnknownType) {
  const uint32_t kTypeString = mslite_llm::msl_format::kTypeString;

  auto path = std::filesystem::temp_directory_path() / ("test_msl_kv_" + MakeStamp() + ".msl");
  WriteSingleFileMslV1(path,
                       {{"model.name", {kTypeString, StrVal("t")}}, {"future.key", {kTypeString, StrVal("skipped")}}},
                       {{"a.bin", "x"}});
  MslPackageReader reader;
  std::string err;
  ASSERT_TRUE(reader.Open(path.string(), &err)) << err;
  EXPECT_EQ(reader.kv_count(), 2u);
  // Unknown keys are tolerated (forward compatible): stored but never
  // consumed by the typed getters of this reader version.
  std::string name;
  EXPECT_TRUE(reader.GetKvString("model.name", &name));
  EXPECT_EQ(name, "t");
  EXPECT_TRUE(reader.GetKvString("future.key", &name));  // stored, no error
  EXPECT_EQ(name, "skipped");
  std::filesystem::remove(path);

  auto bad_path = std::filesystem::temp_directory_path() / ("test_msl_badtype_" + MakeStamp() + ".msl");
  WriteSingleFileMslV1(bad_path, {{"bad", {99, StrVal("x")}}}, {{"a.bin", "x"}});
  MslPackageReader bad_reader;
  EXPECT_FALSE(bad_reader.Open(bad_path.string(), &err));  // unknown type: rejected
  EXPECT_FALSE(err.empty());
  std::filesystem::remove(bad_path);
}

TEST(MslPackageReader, RejectsBadMagic) {
  auto path = std::filesystem::temp_directory_path() / ("test_msl_bad_" + MakeStamp() + ".msl");
  std::ofstream out(path, std::ios::binary);
  out.write("NOTMSL", 6);
  out.close();

  MslPackageReader reader;
  std::string err;
  EXPECT_FALSE(reader.Open(path.string(), &err));
  EXPECT_FALSE(err.empty());
  std::filesystem::remove(path);
}

TEST(ModelResourceLoader, LoadsSingleFileNpuPackage) {
  auto path = std::filesystem::temp_directory_path() / ("test_msl_pkg_" + MakeStamp() + ".msl");
  const uint32_t kTypeString = mslite_llm::msl_format::kTypeString;
  const uint32_t kTypeUint32 = mslite_llm::msl_format::kTypeUint32;
  const uint32_t kTypeBool = mslite_llm::msl_format::kTypeBool;
  WriteSingleFileMslV1(path,
                       {{"model.name", {kTypeString, StrVal("test")}},
                        {"model.format_version", {kTypeString, StrVal("1.0")}},
                        {"litert.prefill.path", {kTypeString, StrVal("npu_offline/x.omc")}},
                        {"asset.tokenizer", {kTypeString, StrVal("vocab/vocab.bin")}},
                        {"asset.embedding", {kTypeString, StrVal("assets/embedding_quant.bin")}},
                        {"asset.rope_cos", {kTypeString, StrVal("assets/rope_cos.bin")}},
                        {"asset.rope_sin", {kTypeString, StrVal("assets/rope_sin.bin")}},
                        {"asset.attention_mask", {kTypeString, StrVal("assets/attention_mask.bin")}},
                        {"npu.max_length", {kTypeUint32, U32Val(1024)}},
                        {"npu.chunk_size", {kTypeUint32, U32Val(128)}},
                        {"npu.embedding_quant", {kTypeBool, BoolVal(true)}},
                        {"npu.embedding_format", {kTypeString, StrVal("W4A16")}},
                        {"npu.q4_0_weight_layout", {kTypeString, StrVal("q4_0_nzf_compact_phase4")}},
                        {"npu.scale_gp_size", {kTypeUint32, U32Val(32)}}},
                       {{"npu_offline/x.omc", "omc"},
                        {"assets/embedding_quant.bin", "e"},
                        {"assets/rope_cos.bin", "c"},
                        {"assets/rope_sin.bin", "s"},
                        {"assets/attention_mask.bin", "m"},
                        {"vocab/vocab.bin", "v"}});

  ModelResources resources;
  std::string err;
  auto status = LoadModelResources(path.string(), &resources, MSLLM_BACKEND_NNRT, &err);
  ASSERT_EQ(status, MSLLM_SUCCESS) << err;
  EXPECT_TRUE(resources.single_file);
  EXPECT_NE(resources.package_reader, nullptr);
  EXPECT_EQ(resources.prefill_path, "npu_offline/x.omc");
  EXPECT_EQ(resources.embedding_path, "assets/embedding_quant.bin");
  EXPECT_EQ(resources.rope_cos_path, "assets/rope_cos.bin");
  EXPECT_EQ(resources.rope_sin_path, "assets/rope_sin.bin");
  EXPECT_EQ(resources.attention_mask_path, "assets/attention_mask.bin");
  EXPECT_EQ(resources.tokenizer_path, "vocab/vocab.bin");
  std::filesystem::remove(path);
}

TEST(BuildModelManifestFromKv, RejectsUnsupportedIdentity) {
  for (const auto &entry : {std::make_pair("model.task", "ranking"), std::make_pair("model.format_version", "9.0")}) {
    SCOPED_TRACE(entry.first);
    const auto path = std::filesystem::temp_directory_path() / ("test_msl_identity_" + MakeStamp() + ".msl");
    WriteSingleFileMslV1(path, {{entry.first, {msl_format::kTypeString, StrVal(entry.second)}}},
                         {{"npu_offline/x.omc", "omc"}});
    MslPackageReader reader;
    std::string error;
    ASSERT_TRUE(reader.Open(path.string(), &error)) << error;
    ModelManifest manifest;
    EXPECT_EQ(BuildModelManifestFromKv(reader, &manifest, &error), MSLLM_ERROR_NOT_SUPPORTED);
    EXPECT_NE(error.find(entry.second), std::string::npos);
    std::filesystem::remove(path);
  }
}

TEST(BuildModelManifestFromKv, ParsesEmbeddingArchitectureAndInstruction) {
  const uint32_t kTypeString = mslite_llm::msl_format::kTypeString;

  auto path = std::filesystem::temp_directory_path() / ("test_msl_style_" + MakeStamp() + ".msl");
  WriteSingleFileMslV1(path,
                       {{"model.name", {kTypeString, StrVal("t")}},
                        {"arch.name", {kTypeString, StrVal("qwen3_vl")}},
                        {"arch.embedding_instruction", {kTypeString, StrVal("Represent the user's input.")}}},
                       {{"npu_offline/x.omc", "omc"}});
  MslPackageReader reader;
  std::string err;
  ASSERT_TRUE(reader.Open(path.string(), &err)) << err;
  mslite_llm::ModelManifest m;
  ASSERT_EQ(mslite_llm::BuildModelManifestFromKv(reader, &m, &err), MSLLM_SUCCESS) << err;
  EXPECT_EQ(m.architecture.name, "qwen3_vl");
  EXPECT_EQ(m.embedding_instruction, "Represent the user's input.");
  std::filesystem::remove(path);
}

TEST(ModelResourceLoader, ValidatesSingleFileExternalWeights) {
  const uint32_t kTypeString = mslite_llm::msl_format::kTypeString;
  const uint32_t kTypeUint32 = mslite_llm::msl_format::kTypeUint32;
  const std::vector<std::pair<std::string, std::pair<uint32_t, std::vector<uint8_t>>>> kv = {
    {"model.name", {kTypeString, StrVal("test")}},
    {"litert.prefill.path", {kTypeString, StrVal("npu_offline/x.omc")}},
    {"asset.tokenizer", {kTypeString, StrVal("vocab/vocab.bin")}},
    {"asset.embedding", {kTypeString, StrVal("assets/embedding_quant.bin")}},
    {"asset.rope_cos", {kTypeString, StrVal("assets/rope_cos.bin")}},
    {"asset.rope_sin", {kTypeString, StrVal("assets/rope_sin.bin")}},
    {"asset.attention_mask", {kTypeString, StrVal("assets/attention_mask.bin")}},
    {"npu.max_length", {kTypeUint32, U32Val(128)}},
    {"npu.chunk_size", {kTypeUint32, U32Val(32)}},
    {"npu.om_weight_dir", {kTypeString, StrVal("weights")}},
  };
  const std::vector<std::pair<std::string, std::string>> resources = {
    {"npu_offline/x.omc", "omc"}, {"assets/embedding_quant.bin", "e"}, {"assets/rope_cos.bin", "c"},
    {"assets/rope_sin.bin", "s"}, {"assets/attention_mask.bin", "m"},  {"vocab/vocab.bin", "v"},
  };

  auto missing_path = std::filesystem::temp_directory_path() / ("test_msl_ext_missing_" + MakeStamp() + ".msl");
  WriteSingleFileMslV1(missing_path, kv, resources);
  ModelResources missing_resources;
  std::string error;
  EXPECT_EQ(LoadModelResources(missing_path.string(), &missing_resources, MSLLM_BACKEND_NNRT, &error),
            MSLLM_ERROR_MODEL_LOAD);
  EXPECT_FALSE(error.empty());
  std::filesystem::remove(missing_path);

  auto valid_path = std::filesystem::temp_directory_path() / ("test_msl_ext_valid_" + MakeStamp() + ".msl");
  auto resources_with_weight = resources;
  resources_with_weight.emplace_back("SubGraph_0.weight", "weights");
  WriteSingleFileMslV1(valid_path, kv, resources_with_weight);
  ModelResources valid_resources;
  error.clear();
  ASSERT_EQ(LoadModelResources(valid_path.string(), &valid_resources, MSLLM_BACKEND_NNRT, &error), MSLLM_SUCCESS)
    << error;
  EXPECT_EQ(valid_resources.om_weight_dir, "weights");
  std::filesystem::remove(valid_path);
}

TEST(ModelResourceLoader, RejectsSingleFileMissingNpuConfig) {
  auto path = std::filesystem::temp_directory_path() / ("test_msl_nonpu_" + MakeStamp() + ".msl");
  // Only a resource table, no KV metadata: NPU validation must reject it.
  WriteSingleFileMslV1(path, {}, {{"npu_offline/x.omc", "omc"}});

  ModelResources resources;
  std::string err;
  auto status = LoadModelResources(path.string(), &resources, MSLLM_BACKEND_NNRT, &err);
  EXPECT_EQ(status, MSLLM_ERROR_MODEL_LOAD);
  EXPECT_FALSE(err.empty());
  std::filesystem::remove(path);
}

}  // namespace
}  // namespace mslite_llm
