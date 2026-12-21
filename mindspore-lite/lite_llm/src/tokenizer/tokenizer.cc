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
#include "tokenizer/tokenizer.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "tokenizer/bpe_codec.h"
#include "tokenizer/sentencepiece_codec.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/vocabulary.h"
#include "include/securec.h"

namespace mslite_llm {

namespace {

constexpr uint32_t kMagic = 0x4D534C54;
// The chat template payload is restricted IR (the only on-disk tokenizer
// package format).
constexpr uint32_t kVersion = 1;
constexpr uint32_t kCodecBPE = 0;
constexpr uint32_t kCodecQwenBPE = 2;
constexpr uint32_t kCodecSentencePiece = 1;

// UTF-8 sequence lengths by leading byte class.
constexpr size_t kUtf8SeqLen2B = 2;
constexpr size_t kUtf8SeqLen3B = 3;
constexpr size_t kUtf8SeqLen4B = 4;

uint32_t ReadU32(const uint8_t *data, size_t &offset, size_t size) {
  if (offset + sizeof(uint32_t) > size) {
    return 0;
  }
  uint32_t val;
  if (memcpy_s(&val, sizeof(val), data + offset, sizeof(val)) != EOK) {
    return 0;
  }
  offset += sizeof(val);
  return val;
}

int32_t ReadI32(const uint8_t *data, size_t &offset, size_t size) {
  if (offset + sizeof(int32_t) > size) {
    return -1;
  }
  int32_t val;
  if (memcpy_s(&val, sizeof(val), data + offset, sizeof(val)) != EOK) {
    return -1;
  }
  offset += sizeof(val);
  return val;
}

std::string ReadStr(const uint8_t *data, size_t &offset, size_t size) {
  uint32_t len = ReadU32(data, offset, size);
  if (offset + len > size) {
    return "";
  }
  std::string s(reinterpret_cast<const char *>(data + offset), len);
  offset += len;
  return s;
}

struct TextSegment {
  std::string text;
  bool is_special{false};
};

bool IsDefaultStopToken(const std::string_view &token) {
  return token == "<|endoftext|>" || token == "<|im_end|>" || token == "</s>";
}

bool IsDefaultSuppressedToken(const std::string_view &token) { return token == "<|im_start|>"; }

bool IsDefaultSpecialToken(const std::string_view &token) {
  return IsDefaultStopToken(token) || IsDefaultSuppressedToken(token);
}

std::vector<TextSegment> SplitOnSpecialTokens(const std::string &text,
                                              const std::unordered_map<std::string, int32_t> &special_tokens) {
  std::vector<TextSegment> segments;
  size_t i = 0;

  while (i < text.size()) {
    bool found_special = false;
    for (const auto &entry : special_tokens) {
      const std::string &token_str = entry.first;
      if (text.compare(i, token_str.size(), token_str) == 0) {
        segments.push_back({token_str, true});
        i += token_str.size();
        found_special = true;
        break;
      }
    }

    if (found_special) {
      continue;
    }

    size_t start = i;
    while (i < text.size()) {
      bool is_special_boundary = false;
      for (const auto &entry : special_tokens) {
        const std::string &token_str = entry.first;
        if (text.compare(i, token_str.size(), token_str) == 0) {
          is_special_boundary = true;
          break;
        }
      }
      if (is_special_boundary) {
        break;
      }
      i++;
    }

    if (i > start) {
      segments.push_back({text.substr(start, i - start), false});
    }
  }

  return segments;
}

}  // namespace

class Tokenizer : public TokenizerBase {
 public:
  Tokenizer() : bos_token_id_(-1), eos_token_id_(-1), pad_token_id_(-1), unk_token_id_(-1) {}

  bool Load(const std::string &vocab_path) {
    std::ifstream ifs(vocab_path, std::ios::binary | std::ios::ate);
    if (!ifs.good()) {
      return false;
    }

    auto file_size = ifs.tellg();
    if (file_size <= 0) {
      return false;
    }

    size_t data_size = static_cast<size_t>(file_size);
    ifs.seekg(0, std::ios::beg);

    std::vector<uint8_t> data(data_size);
    auto *buffer = static_cast<char *>(static_cast<void *>(data.data()));
    if (!ifs.read(buffer, static_cast<std::streamsize>(data_size))) {
      return false;
    }

    return LoadFromBuffer(data.data(), data_size);
  }

  bool LoadFromBuffer(const uint8_t *data, size_t data_size) {
    if (data == nullptr || data_size == 0) {
      return false;
    }

    size_t offset = 0;

    uint32_t magic = ReadU32(data, offset, data_size);
    if (magic != kMagic) {
      return false;
    }

    uint32_t version = ReadU32(data, offset, data_size);
    if (version != kVersion) {
      return false;
    }

    uint32_t codec_type = ReadU32(data, offset, data_size);
    uint32_t vocab_size = ReadU32(data, offset, data_size);

    bos_token_id_ = ReadI32(data, offset, data_size);
    eos_token_id_ = ReadI32(data, offset, data_size);
    pad_token_id_ = ReadI32(data, offset, data_size);
    unk_token_id_ = ReadI32(data, offset, data_size);

    // Legacy chat template type (builtin families removed): read
    // only to advance past the header field, value carries no meaning.
    (void)ReadU32(data, offset, data_size);
    constexpr size_t kMinVocabEntrySize = sizeof(uint32_t) + sizeof(int32_t);
    if (offset > data_size || vocab_size > (data_size - offset) / kMinVocabEntrySize ||
        vocab_size > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
      return false;
    }

    if (!LoadVocabulary(data, data_size, &offset, vocab_size) || !LoadCodec(data, data_size, &offset, codec_type)) {
      return false;
    }

    // Legacy type field: kept for byte layout, carries no meaning anymore
    // (only the custom template below matters).
    chat_template_ = std::make_unique<ChatTemplate>();

    if (offset + sizeof(uint32_t) <= data_size) {
      uint32_t tmpl_len = ReadU32(data, offset, data_size);
      if (tmpl_len > 0 && offset + tmpl_len <= data_size) {
        std::string custom_tmpl(reinterpret_cast<const char *>(data + offset), tmpl_len);
        chat_template_->SetCustomTemplate(custom_tmpl);
        offset += tmpl_len;
      }
    }

    // Recognize template markers during encoding while honoring the package's generation policy.
    const bool has_policy = LoadSpecialTokenPolicy(data, offset, data_size);
    RegisterDefaultSpecialTokens(has_policy);
    MarkSpecialTokenId(bos_token_id_, false);
    MarkSpecialTokenId(eos_token_id_, true);
    MarkSpecialTokenId(pad_token_id_, true);
    MarkSpecialTokenId(unk_token_id_, false);

    return true;
  }

  bool LoadVocabulary(const uint8_t *data, size_t data_size, size_t *offset, uint32_t vocab_size) {
    if (offset == nullptr) {
      return false;
    }
    vocabulary_.token_to_id.clear();
    vocabulary_.id_to_token.clear();
    vocabulary_.token_to_id.reserve(vocab_size);
    vocabulary_.id_to_token.resize(vocab_size);
    special_tokens_.clear();
    special_token_ids_.clear();
    suppressed_token_ids_.clear();
    stop_token_ids_.clear();

    for (uint32_t i = 0; i < vocab_size; ++i) {
      std::string token = ReadStr(data, *offset, data_size);
      const int32_t id = ReadI32(data, *offset, data_size);
      if (token.empty() || id < 0 || static_cast<uint32_t>(id) >= vocab_size ||
          !vocabulary_.id_to_token[static_cast<size_t>(id)].empty()) {
        return false;
      }
      vocabulary_.id_to_token[static_cast<size_t>(id)] = std::move(token);
    }
    for (size_t id = 0; id < vocabulary_.id_to_token.size(); ++id) {
      const std::string &token = vocabulary_.id_to_token[id];
      if (token.empty() || !vocabulary_.token_to_id.emplace(token, static_cast<int32_t>(id)).second) {
        return false;
      }
    }
    return true;
  }

  bool LoadQwenRules(const uint8_t *data, size_t size, size_t *offset) {
    constexpr size_t kQwenRuleFields = 3;
    constexpr uint32_t kQwenRuleFirstKind = 1;
    constexpr uint32_t kQwenRuleLastKind = 3;
    if (*offset > size || size - *offset < sizeof(uint32_t)) {
      return false;
    }
    uint32_t count = ReadU32(data, *offset, size);
    if (count == 0 || count > (size - *offset) / (kQwenRuleFields * sizeof(uint32_t))) {
      return false;
    }
    std::vector<std::array<uint32_t, kQwenRuleFields>> rules;
    uint32_t previous_end = 0;
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t begin = ReadU32(data, *offset, size);
      uint32_t end = ReadU32(data, *offset, size);
      uint32_t kind = ReadU32(data, *offset, size);
      if (begin > end || end > 0x10FFFF || kind < kQwenRuleFirstKind || kind > kQwenRuleLastKind ||
          (i > 0 && begin <= previous_end)) {
        return false;
      }
      rules.push_back({begin, end, kind});
      previous_end = end;
    }
    if (size - *offset < sizeof(uint32_t)) {
      return false;
    }
    count = ReadU32(data, *offset, size);
    if (count > (size - *offset) / sizeof(uint32_t)) {
      return false;
    }
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t id = ReadU32(data, *offset, size);
      if (id >= vocabulary_.id_to_token.size() || vocabulary_.id_to_token[id].empty()) {
        return false;
      }
      // Added input tokens need not stop or suppress generated output.
      special_tokens_[vocabulary_.id_to_token[id]] = static_cast<int32_t>(id);
    }
    bpe_codec_->SetQwenRules(std::move(rules));
    return true;
  }

  bool LoadCodec(const uint8_t *data, size_t data_size, size_t *offset, uint32_t codec_type) {
    if (offset == nullptr) {
      return false;
    }
    bpe_codec_.reset();
    sp_codec_.reset();
    if (codec_type == kCodecBPE || codec_type == kCodecQwenBPE) {
      bpe_codec_ = std::make_unique<BPECodec>();
      bpe_codec_->SetVocab(vocabulary_);
      if (!bpe_codec_->Load(data, data_size, *offset)) {
        return false;
      }
      return codec_type != kCodecQwenBPE || LoadQwenRules(data, data_size, offset);
    }
    if (codec_type == kCodecSentencePiece) {
      sp_codec_ = std::make_unique<SentencePieceCodec>();
      sp_codec_->SetVocab(vocabulary_);
      return sp_codec_->Load(data, data_size, *offset);
    }
    return false;
  }

  std::vector<int32_t> Encode(const std::string &text) override {
    std::vector<int32_t> ids;

    // Preserve empty-prompt generation without changing non-empty BPE inputs.
    if ((sp_codec_ || text.empty()) && bos_token_id_ >= 0) {
      ids.push_back(bos_token_id_);
    }

    if (!special_tokens_.empty()) {
      auto segments = SplitOnSpecialTokens(text, special_tokens_);

      for (const auto &segment : segments) {
        if (segment.is_special) {
          auto it = vocabulary_.token_to_id.find(segment.text);
          if (it != vocabulary_.token_to_id.end()) {
            ids.push_back(it->second);
          } else if (unk_token_id_ >= 0) {
            ids.push_back(unk_token_id_);
          }
        } else {
          EncodeRegularText(segment.text, ids);
        }
      }
    } else {
      EncodeRegularText(text, ids);
    }

    return ids;
  }

  std::string Decode(const std::vector<int32_t> &token_ids) override {
    std::vector<std::string> tokens;
    for (auto id : token_ids) {
      if (special_token_ids_.count(id) > 0) {
        continue;
      }
      if (id >= 0 && static_cast<size_t>(id) < vocabulary_.id_to_token.size()) {
        tokens.push_back(vocabulary_.id_to_token[static_cast<size_t>(id)]);
      }
    }

    if (bpe_codec_) {
      return bpe_codec_->Decode(tokens);
    } else if (sp_codec_) {
      return sp_codec_->Decode(tokens);
    }
    return "";
  }

  std::string DecodeIncremental(int32_t token_id) override {
    if (special_token_ids_.count(token_id) > 0) {
      return "";
    }
    if (token_id < 0 || static_cast<size_t>(token_id) >= vocabulary_.id_to_token.size()) {
      return "";
    }
    const std::string &token = vocabulary_.id_to_token[static_cast<size_t>(token_id)];

    if (bpe_codec_) {
      pending_bytes_ += bpe_codec_->Decode({token});
    } else if (sp_codec_) {
      pending_bytes_ += sp_codec_->Decode({token});
    }
    return DrainCompleteUtf8();
  }

  std::string FlushDecode() override {
    std::string out = std::move(pending_bytes_);
    pending_bytes_.clear();
    return out;
  }

  std::string ApplyChatTemplate(const std::vector<MSLlmChatMessage> &messages, bool add_generation_prompt) override {
    if (chat_template_ && chat_template_->HasTemplate()) {
      return chat_template_->Apply(messages, add_generation_prompt);
    }
    return {};
  }

  bool HasChatTemplate() const override { return chat_template_ != nullptr && chat_template_->HasTemplate(); }

  const std::vector<int32_t> &SuppressedTokenIds() const override { return suppressed_token_ids_; }

  bool IsStopTokenId(int32_t token_id) const override { return stop_token_ids_.count(token_id) > 0; }

 private:
  void MarkSpecialTokenId(int32_t id, bool stop) {
    if (id < 0) {
      return;
    }
    special_token_ids_.insert(id);
    if (stop) {
      stop_token_ids_.insert(id);
    } else if (std::find(suppressed_token_ids_.begin(), suppressed_token_ids_.end(), id) ==
               suppressed_token_ids_.end()) {
      suppressed_token_ids_.push_back(id);
    }
  }

  void MarkSpecialTokenString(std::string_view token, bool stop) {
    auto it = vocabulary_.token_to_id.find(token);
    if (it == vocabulary_.token_to_id.end()) {
      return;
    }
    special_tokens_[std::string(token)] = it->second;
    MarkSpecialTokenId(it->second, stop);
  }

  void RegisterDefaultSpecialTokens(bool has_policy) {
    for (const auto &entry : vocabulary_.token_to_id) {
      if (!IsDefaultSpecialToken(entry.first)) {
        continue;
      }
      if (has_policy) {
        special_tokens_[std::string(entry.first)] = entry.second;
      } else {
        MarkSpecialTokenString(entry.first, IsDefaultStopToken(entry.first));
      }
    }
  }

  bool LoadSpecialTokenPolicy(const uint8_t *data, size_t &offset, size_t size) {
    if (offset + sizeof(uint32_t) > size) {
      return false;
    }

    constexpr size_t kMinTokenEntrySize = sizeof(uint32_t) + 1;
    const uint32_t stop_count = ReadU32(data, offset, size);
    if (stop_count > (size - offset) / kMinTokenEntrySize) {
      return false;
    }
    std::vector<std::string> stop_tokens;
    stop_tokens.reserve(stop_count);
    for (uint32_t i = 0; i < stop_count; ++i) {
      if (offset + sizeof(uint32_t) > size) {
        return false;
      }
      std::string token = ReadStr(data, offset, size);
      if (token.empty()) {
        return false;
      }
      stop_tokens.push_back(token);
    }

    if (offset + sizeof(uint32_t) > size) {
      return false;
    }
    const uint32_t suppress_count = ReadU32(data, offset, size);
    if (suppress_count > (size - offset) / kMinTokenEntrySize) {
      return false;
    }
    std::vector<std::string> suppress_tokens;
    suppress_tokens.reserve(suppress_count);
    for (uint32_t i = 0; i < suppress_count; ++i) {
      if (offset + sizeof(uint32_t) > size) {
        return false;
      }
      std::string token = ReadStr(data, offset, size);
      if (token.empty()) {
        return false;
      }
      suppress_tokens.push_back(token);
    }

    for (const auto &token : stop_tokens) {
      MarkSpecialTokenString(token, true);
    }
    for (const auto &token : suppress_tokens) {
      MarkSpecialTokenString(token, false);
    }
    return true;
  }

  /// Emit complete UTF-8 characters from pending_bytes_, keeping any
  /// incomplete trailing sequence buffered.
  std::string DrainCompleteUtf8() {
    std::string out;
    size_t i = 0;
    const size_t n = pending_bytes_.size();
    while (i < n) {
      size_t len = Utf8SeqLen(static_cast<uint8_t>(pending_bytes_[i]));
      if (i + len > n) {
        break;  // incomplete tail
      }
      out.append(pending_bytes_, i, len);
      i += len;
    }
    pending_bytes_.erase(0, i);
    return out;
  }

  static size_t Utf8SeqLen(uint8_t lead) {
    if ((lead & 0x80u) == 0) {
      return 1;
    }
    if ((lead & 0xE0u) == 0xC0u) {
      return kUtf8SeqLen2B;
    }
    if ((lead & 0xF0u) == 0xE0u) {
      return kUtf8SeqLen3B;
    }
    if ((lead & 0xF8u) == 0xF0u) {
      return kUtf8SeqLen4B;
    }
    return 1;  // invalid leading byte: pass through as a single byte
  }

  void EncodeRegularText(const std::string &text, std::vector<int32_t> &ids) {
    if (text.empty()) {
      return;
    }

    std::vector<std::string> tokens;
    if (bpe_codec_) {
      tokens = bpe_codec_->Encode(text);
    } else if (sp_codec_) {
      tokens = sp_codec_->Encode(text);
    }

    for (const auto &tok : tokens) {
      auto it = vocabulary_.token_to_id.find(tok);
      if (it != vocabulary_.token_to_id.end()) {
        ids.push_back(it->second);
      } else if (unk_token_id_ >= 0) {
        ids.push_back(unk_token_id_);
      }
    }
  }

  Vocabulary vocabulary_;
  std::unique_ptr<BPECodec> bpe_codec_;
  std::unique_ptr<SentencePieceCodec> sp_codec_;
  std::unique_ptr<ChatTemplate> chat_template_;
  std::string pending_bytes_;
  std::unordered_map<std::string, int32_t> special_tokens_;
  std::unordered_set<int32_t> special_token_ids_;
  std::unordered_set<int32_t> stop_token_ids_;
  std::vector<int32_t> suppressed_token_ids_;

  int32_t bos_token_id_;
  int32_t eos_token_id_;
  int32_t pad_token_id_;
  int32_t unk_token_id_;
};

std::unique_ptr<TokenizerBase> CreateTokenizer(const std::string &vocab_path) {
  auto impl = std::make_unique<Tokenizer>();
  if (!impl->Load(vocab_path)) {
    return nullptr;
  }
  return impl;
}

std::unique_ptr<TokenizerBase> CreateTokenizerFromBuffer(const uint8_t *data, size_t size) {
  auto impl = std::make_unique<Tokenizer>();
  if (!impl->LoadFromBuffer(data, size)) {
    return nullptr;
  }
  return impl;
}

namespace {

// Background-thread parse with a synchronous fallback: std::async throws on
// thread exhaustion, and that exception must not cross the extern "C"
// boundary. The task is taken by value so the fallback keeps a usable copy.
template <typename Task>
std::future<std::unique_ptr<TokenizerBase>> LaunchTokenizerTask(Task task) {
  try {
    return std::async(std::launch::async, task);
  } catch (...) {
    // Rare: the parse loses its overlap with the model load.
    std::fprintf(stderr,
                 "[WARN]  tokenizer: background thread unavailable, "
                 "tokenizer parse degraded to synchronous execution\n");
    std::promise<std::unique_ptr<TokenizerBase>> ready;
    ready.set_value(task());
    return ready.get_future();
  }
}

}  // namespace

// Sink parameter: the vocab buffer is moved into the background parse task.
// cppcheck-suppress passedByValue
std::future<std::unique_ptr<TokenizerBase>> CreateTokenizerFromBufferAsync(std::vector<uint8_t> vocab_buffer) {
  auto buf = std::make_shared<std::vector<uint8_t>>(std::move(vocab_buffer));
  return LaunchTokenizerTask([buf] { return CreateTokenizerFromBuffer(buf->data(), buf->size()); });
}

std::future<std::unique_ptr<TokenizerBase>> CreateTokenizerAsync(const std::string &vocab_path) {
  return LaunchTokenizerTask([p = vocab_path] { return CreateTokenizer(p); });
}

}  // namespace mslite_llm
