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
#ifndef LLM_TEST_FIXTURE_H
#define LLM_TEST_FIXTURE_H

#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>
namespace mslite_llm_test {

// Permissions for fixture temp directories created by the helper below.
constexpr int kCreateDirMode = 0755;
constexpr int32_t kEosTokenId = 2;  // "</s>" in BuildMinimalVocabBin

/// Builds the bytes of a minimal valid v2 BPE vocab.bin understood by
/// Tokenizer::LoadFromBuffer. Format (little-endian):
///   u32 magic(0x4D534C54) | u32 version(2) | u32 codec(0=BPE) | u32 vocab_size
///   i32 bos | i32 eos | i32 pad | i32 unk | u32 legacy_type(0)
///   vocab_size x (u32 len + token bytes + i32 id)
///   u32 num_merges(0) | u32 template_len(0)
///   u32 stop_count + stop tokens | u32 suppress_count + suppress tokens
/// `id4_token` swaps the token stored at id 4 ('b' by default) so two models
/// can carry distinguishable vocabularies.
inline std::vector<uint8_t> BuildMinimalVocabBin(bool include_whitespace_tokens = false, char id4_token = 'b',
                                                 const char *extra_token = nullptr, int32_t extra_id = -1,
                                                 const std::vector<uint8_t> *template_ir = nullptr) {
  constexpr uint32_t kMagic = 0x4D534C54;
  constexpr uint32_t kVersion = 2;
  constexpr uint32_t kCodecBPE = 0;

  // Sorted by token id. Ids 5/6/7 are the byte-encoder tokens for the three
  // UTF-8 bytes of '你' (0xE4 0xBD 0xA0), used by the incremental-decode test.
  std::vector<std::pair<std::string, int32_t>> vocab = {
    {"<unk>", 0}, {"<s>", 1}, {"</s>", kEosTokenId}, {"a", 3}, {std::string(1, id4_token), 4}, {"ä", 5},
    {"½", 6},     {"ł", 7},
  };
  if (include_whitespace_tokens) {
    vocab.insert(vocab.end(), {{"ĉ", 8}, {"Ċ", 9}, {"č", 10}});
  }
  if (extra_token != nullptr) {
    vocab.insert(vocab.end(), {{extra_token, extra_id}});
  }

  std::vector<uint8_t> b;
  auto u32 = [&b](uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFF));
  };
  auto i32 = [&u32](int32_t v) { u32(static_cast<uint32_t>(v)); };
  auto str = [&b, &u32](const std::string &s) {
    u32(static_cast<uint32_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
  };

  u32(kMagic);
  u32(kVersion);
  u32(kCodecBPE);
  u32(static_cast<uint32_t>(vocab.size()));
  i32(1);            // bos
  i32(kEosTokenId);  // eos
  i32(-1);           // pad
  i32(0);            // unk
  u32(0);            // legacy chat template type

  for (const auto &[tok, id] : vocab) {
    str(tok);
    i32(id);
  }

  u32(0);  // num_merges
  // Minimal chat-template IR (v1): for each message emit "role:content",
  // emit "\n", optionally emit "assistant:" when add_generation_prompt is true,
  // then END.  Lets ApplyChatTemplate exercise the render path (buffer size,
  // arbitrary role sequences, add_generation_prompt) instead of short-circuiting
  // with MODEL_LOAD.
  // Bytes: magic(4) ver(1) | LOOP_START | EMIT_ROLE | EMIT_CONST(":") |
  //        EMIT_CONTENT | LOOP_END | EMIT_CONST("\n") | IF_ADD_GEN_START |
  //        EMIT_CONST("assistant:") | IF_END | END
  const std::vector<uint8_t> tmpl = {0x49, 0x4c, 0x53, 0x4d, 0x01, 0x04, 0x02, 0x01, 0x01, 0x00, 0x00, 0x00, 0x3a,
                                     0x03, 0x05, 0x01, 0x01, 0x00, 0x00, 0x00, 0x0a, 0x06, 0x01, 0x0a, 0x00, 0x00,
                                     0x00, 0x61, 0x73, 0x73, 0x69, 0x73, 0x74, 0x61, 0x6e, 0x74, 0x3a, 0x07, 0x08};
  const std::vector<uint8_t> &ir = (template_ir != nullptr) ? *template_ir : tmpl;
  u32(static_cast<uint32_t>(ir.size()));
  b.insert(b.end(), ir.begin(), ir.end());

  // u32 captures the vector object by reference; insert only invalidates its elements.
  // cppcheck-suppress invalidContainer
  u32(1);  // stop_count
  str("</s>");
  u32(0);  // suppress_count

  return b;
}

/// The minimal vocab plus a dedicated <|endoftext|> token (id 8). The
/// tokenizer auto-registers it as a special stop token, so embedding pooling
/// resolves to it instead of the stop id 2.
inline std::vector<uint8_t> BuildMinimalEndOfTextVocabBin() {
  constexpr int kBadIrVersion = 8;
  return BuildMinimalVocabBin(false, 'b', "<|endoftext|>", kBadIrVersion);
}

/// Envelope-template variant: the vocab's chat-template IR renders
/// "ab" + content + "b" (the envelope's own terminator — its final token is
/// the pooled row, mirroring the exporter's embedding_*_template pins).
inline std::vector<uint8_t> BuildEnvelopeTemplateVocabBin() {
  // LOOP_START | EMIT_CONST("ab") | EMIT_CONTENT | EMIT_CONST("b") | LOOP_END | END
  const std::vector<uint8_t> envelope_ir = {0x49, 0x4c, 0x53, 0x4d, 0x01, 0x04, 0x01, 0x02, 0x00, 0x00, 0x00,
                                            'a',  'b',  0x03, 0x01, 0x01, 0x00, 0x00, 0x00, 'b',  0x05, 0x08};
  return BuildMinimalVocabBin(false, 'b', nullptr, -1, &envelope_ir);
}

inline std::vector<uint8_t> BuildMinimalSentencePieceVocabBin() {
  auto b = BuildMinimalVocabBin();
  constexpr size_t kCodecFieldOffset = 8;  // u32 magic + u32 version precede the codec field
  b[kCodecFieldOffset] = 1;  // codec=SentencePiece; its empty model has the same u32 layout as zero BPE merges.
  return b;
}

inline std::string MinimalManifestJson(int32_t npu_max_length = 64, bool backend_sampling = false) {
  return std::string(R"({
  "model_name": "test-llm",
  "version": "1.0.0",
  "dtype": "float16",
  "architecture": {
    "num_layers": 1,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 1,
    "num_kv_heads": 1,
    "head_dim": 64,
    "vocab_size": 8,
    "max_position_embeddings": 64,
    "rope_theta": 10000.0,
    "norm_eps": 1e-06
  },
  "generation": {
    "stop_token_ids": [2],
    "suppress_token_ids": []
  },
  "litert": {
    "precision": "float16",
    "prefill": "npu/prefill.omc",
    "decode": "npu/decode.omc"
  },
  "assets": {
    "tokenizer": "vocab.bin",
    "embedding": "embedding.bin",
    "rope_sin": "rope_sin.bin",
    "rope_cos": "rope_cos.bin",
    "attention_mask": "attention_mask.bin"
  },
  "npu": {
    "max_length": )") +
         std::to_string(npu_max_length) + R"(,
    "chunk_size": 16)" +
         std::string(backend_sampling ? R"(,
    "backend_sampling": true)"
                                      : "") +
         R"(
  }
})";
}

/// Embedding-task variant: task=embedding + one deepstack input. Same asset
/// layout (the FakeBackend ignores resources; only manifest fields matter).
inline const char *MinimalEmbeddingManifestJson() {
  return R"({
  "model_name": "test-embed",
  "version": "1.0.0",
  "task": "embedding",
  "dtype": "float16",
  "architecture": {
    "name": "qwen3_vl",
    "embedding_instruction": "a",
    "num_layers": 1,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 1,
    "num_kv_heads": 1,
    "head_dim": 64,
    "vocab_size": 8,
    "max_position_embeddings": 64,
    "rope_theta": 10000.0,
    "norm_eps": 1e-06,
    "num_deepstack": 1
  },
  "generation": {
    "stop_token_ids": [2],
    "suppress_token_ids": []
  },
  "litert": {
    "precision": "float16",
    "prefill": "npu/prefill.omc",
    "decode": "npu/decode.omc"
  },
  "assets": {
    "tokenizer": "vocab.bin",
    "embedding": "embedding.bin",
    "rope_sin": "rope_sin.bin",
    "rope_cos": "rope_cos.bin",
    "attention_mask": "attention_mask.bin"
  },
  "npu": {
    "max_length": 64,
    "chunk_size": 16
  }
})";
}

/// A model-package directory written under a tempdir. All files are removed on
/// destruction. Nothing is committed to the repo.
struct ModelFixture {
  std::string dir;

  ~ModelFixture() {
    if (dir.empty()) {
      return;
    }
    RemoveFile(dir + "/manifest.json");
    RemoveFile(dir + "/lora_meta.json");
    RemoveFile(dir + "/vocab.bin");
    RemoveFile(dir + "/tokenizer.model");
    RemoveFile(dir + "/embedding.bin");
    RemoveFile(dir + "/rope_sin.bin");
    RemoveFile(dir + "/rope_cos.bin");
    RemoveFile(dir + "/attention_mask.bin");
    RemoveFile(dir + "/npu/prefill.omc");
    RemoveFile(dir + "/npu/decode.omc");
    RemoveFile(dir + "/npu/vision.omc");
    RemoveFile(dir + "/vision_weights/SubGraph_0.weight");
    ::rmdir((dir + "/vision_weights").c_str());
    ::rmdir((dir + "/npu").c_str());
    ::rmdir(dir.c_str());
  }

  ModelFixture(const ModelFixture &) = delete;
  ModelFixture &operator=(const ModelFixture &) = delete;
  ModelFixture(ModelFixture &&o) noexcept : dir(std::move(o.dir)) { o.dir.clear(); }
  ModelFixture() = default;

 private:
  static void RemoveFile(const std::string &p) { ::unlink(p.c_str()); }
};

inline bool WriteFile(const std::string &path, const void *data, size_t size) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f.is_open()) {
    return false;
  }
  f.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
  return f.good();
}

inline bool TouchFile(const std::string &path) {
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  return f.is_open();
}

/// Write a minimal, valid model package (manifest + vocab + dummy assets) into
/// a fresh tempdir and return it. Returns a fixture with empty `dir` on failure.
inline ModelFixture WriteModelDirWithManifestAndVocab(const std::string &manifest_json,
                                                      const std::vector<uint8_t> &vocab) {
  std::string dir = "/tmp/msllm_fixture_XXXXXX";
  if (::mkdtemp(dir.data()) == nullptr) {
    return {};
  }

  ModelFixture fx;
  fx.dir = std::move(dir);

  ::mkdir((fx.dir + "/npu").c_str(), kCreateDirMode);

  bool ok = WriteFile(fx.dir + "/manifest.json", manifest_json.data(), manifest_json.size()) &&
            WriteFile(fx.dir + "/vocab.bin", vocab.data(), vocab.size()) && TouchFile(fx.dir + "/embedding.bin") &&
            TouchFile(fx.dir + "/rope_sin.bin") && TouchFile(fx.dir + "/rope_cos.bin") &&
            TouchFile(fx.dir + "/attention_mask.bin") && TouchFile(fx.dir + "/npu/prefill.omc") &&
            TouchFile(fx.dir + "/npu/decode.omc");
  if (!ok) {
    fx.dir.clear();
  }
  return fx;
}

inline ModelFixture WriteModelDirWithManifest(const std::string &manifest_json) {
  return WriteModelDirWithManifestAndVocab(manifest_json, BuildMinimalVocabBin());
}

inline ModelFixture WriteMinimalModelDir(int32_t npu_max_length = 64, bool backend_sampling = false) {
  return WriteModelDirWithManifest(MinimalManifestJson(npu_max_length, backend_sampling));
}

inline ModelFixture WriteMinimalEmbeddingModelDir() {
  return WriteModelDirWithManifestAndVocab(MinimalEmbeddingManifestJson(), BuildEnvelopeTemplateVocabBin());
}

/// <|endoftext|-vocab variant: the base manifest with vocab_size bumped to
/// match the minimal vocab plus a dedicated <|endoftext|> token (id 8), so
/// the pooling token resolves to endoftext instead of the stop id.
inline std::string MinimalEmbeddingManifestJsonWithEndOfText() {
  std::string json = MinimalEmbeddingManifestJson();
  const size_t vs = json.find("\"vocab_size\": 8");
  if (vs == std::string::npos) {
    return std::string();
  }
  json.replace(vs, std::string("\"vocab_size\": 8").size(), "\"vocab_size\": 9");
  return json;
}

inline ModelFixture WriteEndOfTextEmbeddingModelDir() {
  return WriteModelDirWithManifestAndVocab(MinimalEmbeddingManifestJsonWithEndOfText(),
                                           BuildMinimalEndOfTextVocabBin());
}

/// Multimodal embedding-task variant: vision graph + 64×64/16/2 geometry
/// (grid 2 → 4 image tokens, pixel_values 16×1536 fp16) and in-vocab special
/// token ids (image 5, vision_start 4, vision_end 6).
inline const char *MinimalVisionEmbeddingManifestJson() {
  return R"({
  "model_name": "test-embed-vision",
  "version": "1.0.0",
  "task": "embedding",
  "dtype": "float16",
  "architecture": {
    "name": "qwen3_vl",
    "embedding_instruction": "a",
    "num_layers": 1,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_heads": 1,
    "num_kv_heads": 1,
    "head_dim": 64,
    "vocab_size": 8,
    "max_position_embeddings": 64,
    "rope_theta": 10000.0,
    "norm_eps": 1e-06,
    "num_deepstack": 1,
    "mrope_section": [24, 20, 20],
    "vision": {
      "image_size": 64,
      "patch_size": 16,
      "temporal_patch_size": 2,
      "spatial_merge_size": 2,
      "in_channels": 3,
      "image_token_id": 5,
      "vision_start_token_id": 4,
      "vision_end_token_id": 6
    }
  },
  "generation": {
    "stop_token_ids": [2],
    "suppress_token_ids": []
  },
  "litert": {
    "precision": "float16",
    "prefill": "npu/prefill.omc",
    "decode": "npu/decode.omc",
    "vision": "npu/vision.omc",
    "vision_weight": "vision_weights/SubGraph_0.weight"
  },
  "assets": {
    "tokenizer": "vocab.bin",
    "embedding": "embedding.bin",
    "rope_sin": "rope_sin.bin",
    "rope_cos": "rope_cos.bin",
    "attention_mask": "attention_mask.bin"
  },
  "npu": {
    "max_length": 64,
    "chunk_size": 16
  }
})";
}

inline ModelFixture WriteMinimalVisionEmbeddingModelDir(const std::string &manifest_json = {}) {
  auto fx = WriteModelDirWithManifestAndVocab(
    manifest_json.empty() ? std::string(MinimalVisionEmbeddingManifestJson()) : manifest_json,
    BuildEnvelopeTemplateVocabBin());
  if (fx.dir.empty()) {
    return fx;
  }
  constexpr mode_t kVisionWeightDirMode = 0755;
  ::mkdir((fx.dir + "/vision_weights").c_str(), kVisionWeightDirMode);
  if (!TouchFile(fx.dir + "/npu/vision.omc") || !TouchFile(fx.dir + "/vision_weights/SubGraph_0.weight")) {
    fx.dir.clear();
  }
  return fx;
}

}  // namespace mslite_llm_test

#endif  // LLM_TEST_FIXTURE_H
