// Copyright 2026 Huawei Technologies Co., Ltd
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ============================================================================
// BPECodec golden tests. The mini vocab.bin image is assembled in-memory in
// the exact export_tokenizer._export_bpe byte layout; expected token ids were
// generated with the HF `tokenizers` BPE over the same vocab/merges and the
// exact Qwen2-family pretokenizer regex (Split isolated + ByteLevel), which
// is the behavior the runtime codec must reproduce.

#include <unistd.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <string>
#include <vector>

#include "tokenizer/tokenizer.h"

namespace {

void AppendU32(std::vector<uint8_t> *out, uint32_t v) {
  constexpr size_t kBitsPerByte = 8;
  for (size_t i = 0; i < sizeof(v); ++i) {
    out->push_back(static_cast<uint8_t>((v >> (kBitsPerByte * i)) & 0xFF));
  }
}

void AppendI32(std::vector<uint8_t> *out, int32_t v) { AppendU32(out, static_cast<uint32_t>(v)); }

void AppendStr(std::vector<uint8_t> *out, const std::string &s) {
  AppendU32(out, static_cast<uint32_t>(s.size()));
  out->insert(out->end(), s.begin(), s.end());
}

constexpr uint32_t kMagic = 0x4D534C54;  // "MSLT"
constexpr uint32_t kVersion = 2;

// Sorted by construction: vocab entries carry their index as the token id.
const std::vector<std::string> kTokens = {
  "'",
  "'S",
  "'l",
  "'ll",
  "'t",
  ".",
  "1",
  "2",
  "3",
  "9",
  "I",
  "N",
  "S",
  "a",
  "b",
  "d",
  "e",
  "en",
  "end",
  "h",
  "he",
  "he"
  "l",
  "hell",
  "hello",
  "hi",
  "i",
  "l",
  "n",
  "o",
  "r",
  "s",
  "t",
  "w",
  "x",
  "\xc2\xa2",
  "\xc2\xa5",
  "\xc2\xae",
  "\xc2\xb7",
  "\xc2\xba",
  "\xc2\xbd",
  "\xc3\xa4",
  "\xc3\xa4\xc2\xba",
  "\xc3\xa4\xc2\xba\xc2\xba",
  "\xc3\xa4\xc2\xba\xc2\xba\xc3\xa5\xc2\xb7\xc2\xa5",
  "\xc3\xa5",
  "\xc3\xa5\xc2\xb7",
  "\xc3\xa5\xc2\xb7\xc2\xa5",
  "\xc3\xa5\xc4\xa7",
  "\xc3\xa5\xc4\xa7\xc4\xa5",
  "\xc3\xa6",
  "\xc3\xa6\xc4\xbb",
  "\xc3\xa6\xc4\xbb\xc2\xba",
  "\xc3\xa6\xc4\xbb\xc2\xba\xc3\xa8\xc4\xa5\xc2\xbd",
  "\xc3\xa8",
  "\xc3\xa8\xc2\xae",
  "\xc3\xa8\xc2\xae\xc2\xa2",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5\xc4\xaf",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5\xc4\xaf\xc4\xb7",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5\xc4\xaf\xc4\xb7\xc3\xa5",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5\xc4\xaf\xc4\xb7\xc3\xa5\xc4\xb1",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5\xc4\xaf\xc4\xb7\xc3\xa5\xc4\xb1\xc2\xb7",
  "\xc3\xa8\xc4\xa5",
  "\xc3\xa8\xc4\xa5\xc2\xbd",
  "\xc4\x89",
  "\xc4\x89t",
  "\xc4\x89ta",
  "\xc4\x89tab",
  "\xc4\x89tabs",
  "\xc4\x8a",
  "\xc4\xa0",
  "\xc4\xa0N",
  "\xc4\xa0Ne",
  "\xc4\xa0Nex",
  "\xc4\xa0Next",
  "\xc4\xa0"
  "a",
  "\xc4\xa0"
  "b",
  "\xc4\xa0"
  "d",
  "\xc4\xa0"
  "do",
  "\xc4\xa0"
  "don",
  "\xc4\xa0t",
  "\xc4\xa0te",
  "\xc4\xa0tes",
  "\xc4\xa0test",
  "\xc4\xa0w",
  "\xc4\xa0we",
  "\xc4\xa0wo",
  "\xc4\xa0wor",
  "\xc4\xa0worl",
  "\xc4\xa0world",
  "\xc4\xa0\xc4\x8a",
  "\xc4\xa5",
  "\xc4\xa7",
  "\xc4\xaf",
  "\xc4\xb1",
  "\xc4\xb7",
  "\xc4\xbb",
  "<|im_end|>",
};

const std::vector<std::string> kMerges = {
  "h e",
  "he l",
  "he"
  "l l",
  "hell o",
  "\xc4\xa0 w",
  "\xc4\xa0w o",
  "\xc4\xa0wo r",
  "\xc4\xa0wor l",
  "\xc4\xa0worl d",
  "\xc4\xa0 a",
  "\xc4\xa0 t",
  "\xc4\xa0t e",
  "\xc4\xa0te s",
  "\xc4\xa0tes t",
  "\xc4\xa0 d",
  "\xc4\xa0"
  "d o",
  "\xc4\xa0"
  "do n",
  "' t",
  "' S",
  "\xc4\xa0 w",
  "\xc4\xa0w e",
  "' l",
  "'l l",
  "\xc4\xa0 b",
  "\xc4\xa0 \xc4\x8a",
  "h i",
  "\xc4\x89 t",
  "\xc4\x89t a",
  "\xc4\x89ta b",
  "\xc4\x89tab s",
  "e n",
  "en d",
  "\xc4\xa0 N",
  "\xc4\xa0N e",
  "\xc4\xa0Ne x",
  "\xc4\xa0Nex t",
  "\xc3\xa8 \xc2\xae",
  "\xc3\xa8\xc2\xae \xc2\xa2",
  "\xc3\xa8\xc2\xae\xc2\xa2 \xc3\xa5",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5 \xc4\xaf",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5\xc4\xaf \xc4\xb7",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5\xc4\xaf\xc4\xb7 \xc3\xa5",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5\xc4\xaf\xc4\xb7\xc3\xa5 \xc4\xb1",
  "\xc3\xa8\xc2\xae\xc2\xa2\xc3\xa5\xc4\xaf\xc4\xb7\xc3\xa5\xc4\xb1 \xc2\xb7",
  "\xc3\xa5 \xc4\xa7",
  "\xc3\xa5\xc4\xa7 \xc4\xa5",
  "\xc3\xa4 \xc2\xba",
  "\xc3\xa4\xc2\xba \xc2\xba",
  "\xc3\xa5 \xc2\xb7",
  "\xc3\xa5\xc2\xb7 \xc2\xa5",
  "\xc3\xa6 \xc4\xbb",
  "\xc3\xa6\xc4\xbb \xc2\xba",
  "\xc3\xa8 \xc4\xa5",
  "\xc3\xa8\xc4\xa5 \xc2\xbd",
  "\xc3\xa4\xc2\xba\xc2\xba \xc3\xa5\xc2\xb7\xc2\xa5",
  "\xc3\xa6\xc4\xbb\xc2\xba \xc3\xa8\xc4\xa5\xc2\xbd",
};

std::vector<uint8_t> BuildVocabBin() {
  std::vector<uint8_t> out;
  AppendU32(&out, kMagic);
  AppendU32(&out, kVersion);
  constexpr uint32_t kQwenBpeCodec = 2;
  AppendU32(&out, kQwenBpeCodec);
  AppendU32(&out, static_cast<uint32_t>(kTokens.size()));
  AppendI32(&out, -1);  // bos
  AppendI32(&out, -1);  // eos
  AppendI32(&out, -1);  // pad
  AppendI32(&out, -1);  // unk
  AppendU32(&out, 0);   // legacy chat template type
  for (size_t i = 0; i < kTokens.size(); ++i) {
    AppendStr(&out, kTokens[i]);
    AppendU32(&out, static_cast<uint32_t>(i));
  }
  AppendU32(&out, static_cast<uint32_t>(kMerges.size()));
  for (const auto &m : kMerges) {
    AppendStr(&out, m);
  }
  // Qwen-rules table (codec 2): sorted non-overlapping Unicode category
  // ranges [begin, end, kind] covering the classes the HF regex needs —
  // kind 1 = letter, 2 = number, 3 = whitespace; unlisted = other.
  struct RuleRange {
    uint32_t begin;
    uint32_t end;
    uint32_t kind;
  };
  const RuleRange rules[] = {
    {0x09, 0x0A, 3},      // tab / line feed
    {0x0D, 0x0D, 3},      // carriage return
    {0x20, 0x20, 3},      // space
    {0x30, 0x39, 2},      // digits
    {0x41, 0x5A, 1},      // A-Z
    {0x61, 0x7A, 1},      // a-z
    {0x4E00, 0x9FFF, 1},  // CJK unified ideographs
  };
  AppendU32(&out, sizeof(rules) / sizeof(rules[0]));
  for (const auto &r : rules) {
    AppendU32(&out, r.begin);
    AppendU32(&out, r.end);
    AppendU32(&out, r.kind);
  }
  AppendU32(&out, 0);  // no added special-token ids
  AppendU32(&out, 0);  // no custom chat template payload
  AppendU32(&out, 0);  // stop tokens
  AppendU32(&out, 0);  // suppressed tokens
  return out;
}

std::vector<int32_t> EncodeWithMiniVocab(const std::string &text) {
  const std::vector<uint8_t> image = BuildVocabBin();
  auto tokenizer = mslite_llm::CreateTokenizerFromBuffer(image.data(), image.size());
  EXPECT_NE(tokenizer, nullptr);
  return tokenizer->Encode(text);
}

TEST(BpeCodecTest, RecognizesTemplateMarkerWithoutChangingExplicitStopPolicy) {
  const auto vocab = BuildVocabBin();
  auto tokenizer = mslite_llm::CreateTokenizerFromBuffer(vocab.data(), vocab.size());
  ASSERT_NE(tokenizer, nullptr);
  const auto marker = static_cast<int32_t>(kTokens.size() - 1);
  EXPECT_EQ(tokenizer->Encode("<|im_end|>"), std::vector<int32_t>{marker});
  EXPECT_FALSE(tokenizer->IsStopTokenId(marker));
}

TEST(BpeCodecTest, ReproducesHfPretokenizeAndBpe) {
  struct Case {
    const char *text;
    std::vector<int32_t> expected;
  };
  const std::vector<Case> cases = {
    {"hello world", {23, 89}},
    {"hello  world", {23, 70, 89}},
    {"It'S a test don't we'll", {10, 31, 1, 75, 83, 79, 4, 85, 3}},
    {" 123", {70, 6, 7, 8}},
    {"a \x0a b", {13, 90, 76}},
    {"hi\x09tabs", {24, 68}},
    {"end. Next", {18, 5, 74}},
    {"\xe4\xba\xba\xe5\xb7\xa5\xe6\x99\xba\xe8\x83\xbd", {43, 52}},
    {"\xe8\xae\xa2\xe5\x8d\x95\xe5\x8f\xb7"
     "123",
     {61, 6, 7, 8}},
    {"99.99\xe5\x85\x83", {9, 9, 5, 9, 9, 48}},
  };
  const std::vector<uint8_t> image = BuildVocabBin();
  auto tokenizer = mslite_llm::CreateTokenizerFromBuffer(image.data(), image.size());
  ASSERT_NE(tokenizer, nullptr);
  for (const auto &c : cases) {
    const auto got = EncodeWithMiniVocab(c.text);
    EXPECT_EQ(got, c.expected) << "text: " << c.text << " decoded: " << tokenizer->Decode(got);
  }
}

}  // namespace
