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
#ifndef MSLLM_BPE_CODEC_H
#define MSLLM_BPE_CODEC_H

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tokenizer/vocabulary.h"

namespace mslite_llm {

class BPECodec {
  static constexpr size_t kQwenRuleFields = 3;

 public:
  BPECodec();
  ~BPECodec();

  bool Load(const uint8_t *data, size_t size, size_t &offset);
  std::vector<std::string> Encode(const std::string &text);
  std::string Decode(const std::vector<std::string> &tokens);

  void SetVocab(const Vocabulary &vocabulary);
  void SetQwenRules(std::vector<std::array<uint32_t, kQwenRuleFields>> rules) { qwen_rules_ = std::move(rules); }

 private:
  void InitByteEncoder();
  static std::string CodePointToUTF8(uint32_t cp);
  static uint32_t UTF8ToCodePoint(const std::string &s, size_t &pos);
  std::vector<std::string> PreTokenize(const std::string &text);
  // PreTokenize dispatch helpers (chunk push order is load-bearing):
  // contractions ('s/'t/'re/...), space-led tokens, everything else.
  static bool TryPushContraction(const std::string &text, size_t &i, std::vector<std::string> &chunks);
  static void PushSpacePrefixed(const std::string &text, size_t &i, std::vector<std::string> &chunks);
  static void PushStandalone(const std::string &text, size_t &i, std::vector<std::string> &chunks);
  std::vector<std::string> PreTokenizeQwen(const std::string &text);
  std::vector<std::string> ApplyBPE(const std::string &token);

  static bool IsAlpha(unsigned char c);
  static bool IsDigit(unsigned char c);
  static uint64_t MergeKey(int32_t left, int32_t right);

  std::unordered_map<uint64_t, int32_t> merge_rank_;
  const TokenToIdMap *token_to_id_{nullptr};
  std::vector<std::array<uint32_t, kQwenRuleFields>> qwen_rules_;

  std::unordered_map<uint8_t, std::string> byte_encoder_;
  std::unordered_map<uint32_t, uint8_t> byte_decoder_cp_;
};

}  // namespace mslite_llm

#endif
