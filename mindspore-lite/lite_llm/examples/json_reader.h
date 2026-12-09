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
#ifndef MSLITE_LLM_EXAMPLES_JSON_READER_H_
#define MSLITE_LLM_EXAMPLES_JSON_READER_H_

#include <cstddef>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "llm/embed.h"

namespace mslite_llm::examples {

// ── Minimal JSON reader for the --input file ────────────────────────────────
// Document: A = [sample,...] (one encode group) or B = {queries, documents}
// (two groups plus similarity matrix). A sample is {"text"}, {"image"}, both
// (image first, official d3 order) or an explicit item array [{..},{..}].

struct SampleSpec {
  const char *instruction = nullptr;
  std::vector<MSLLMContent> items;
};

class JsonReader {
 public:
  explicit JsonReader(const std::string &text) : text_(text) {}

  const std::string &error() const { return error_; }

  // Storage keeps every parsed string alive (deque: stable element addresses).
  std::deque<std::string> storage;
  std::deque<std::vector<char>> image_storage;

  bool ParseDocument(bool *grouped, std::vector<SampleSpec> *group_a, std::vector<SampleSpec> *group_q,
                     std::vector<SampleSpec> *group_d) {
    SkipWs();
    if (Peek() == '[') {
      *grouped = false;
      if (!ParseSampleList(group_a)) {
        return Fail("sample list expected");
      }
      SkipWs();
      return cursor_ >= text_.size() || Fail("trailing content after document");
    }
    if (Peek() != '{') {
      return Fail("document must be a JSON array or a {queries, documents} object");
    }
    *grouped = true;
    return ParseGroupedDocument(group_q, group_d);
  }

 private:
  bool ParseGroupedDocument(std::vector<SampleSpec> *group_q, std::vector<SampleSpec> *group_d) {
    ++cursor_;
    SkipWs();
    bool have_q = false;
    bool have_d = false;
    while (Peek() != '}') {
      if (!ParseGroupEntry(group_q, group_d, &have_q, &have_d)) {
        return false;
      }
      SkipWs();
      if (Peek() != ',') {
        break;
      }
      ++cursor_;
      SkipWs();
      // A comma must be followed by another field, even before a closing brace.
      if (Peek() == '}') {
        return Fail("object key expected");
      }
    }
    if (!Expect('}')) {
      return Fail("'}' expected");
    }
    if (!have_q || !have_d) {
      return Fail("both queries and documents are required");
    }
    SkipWs();
    return cursor_ >= text_.size() || Fail("trailing content after document");
  }

  bool Fail(const std::string &msg) {
    if (!failed_) {
      failed_ = true;
      error_ = msg + " (at byte " + std::to_string(cursor_) + ")";
    }
    return false;
  }

  char Peek() const { return cursor_ < text_.size() ? text_[cursor_] : '\0'; }

  void SkipWs() {
    while (cursor_ < text_.size() &&
           (text_[cursor_] == ' ' || text_[cursor_] == '\t' || text_[cursor_] == '\n' || text_[cursor_] == '\r')) {
      ++cursor_;
    }
  }

  bool Expect(char c) {
    if (Peek() != c) {
      return false;
    }
    ++cursor_;
    return true;
  }

  bool ReadHexCodeUnit(uint32_t *value) {
    constexpr size_t kBitsPerHexDigit = 4;
    constexpr size_t kHexDigits = 4;
    constexpr uint32_t kFirstHexLetterValue = 10;
    *value = 0;
    for (size_t i = 0; i < kHexDigits; ++i) {
      const char digit = Peek();
      uint32_t nibble;
      if (digit >= '0' && digit <= '9') {
        nibble = digit - '0';
      } else if (digit >= 'a' && digit <= 'f') {
        nibble = digit - 'a' + kFirstHexLetterValue;
      } else if (digit >= 'A' && digit <= 'F') {
        nibble = digit - 'A' + kFirstHexLetterValue;
      } else {
        return Fail("invalid Unicode escape");
      }
      *value = (*value << kBitsPerHexDigit) | nibble;
      ++cursor_;
    }
    return true;
  }

  static void AppendUtf8(uint32_t code_point, std::string *out) {
    constexpr uint32_t kContinuationPayloadBits = 6;
    constexpr uint32_t kTwoContinuationBytesShift = 2 * kContinuationPayloadBits;
    constexpr uint32_t kThreeContinuationBytesShift = 3 * kContinuationPayloadBits;
    if (code_point <= 0x7F) {
      out->push_back(static_cast<char>(code_point));
      return;
    }
    const auto append_byte = [out](uint32_t byte) { out->push_back(static_cast<char>(byte)); };
    if (code_point <= 0x7FF) {
      append_byte(0xC0 | (code_point >> kContinuationPayloadBits));
    } else if (code_point <= 0xFFFF) {
      append_byte(0xE0 | (code_point >> kTwoContinuationBytesShift));
      append_byte(0x80 | ((code_point >> kContinuationPayloadBits) & 0x3F));
    } else {
      append_byte(0xF0 | (code_point >> kThreeContinuationBytesShift));
      append_byte(0x80 | ((code_point >> kTwoContinuationBytesShift) & 0x3F));
      append_byte(0x80 | ((code_point >> kContinuationPayloadBits) & 0x3F));
    }
    append_byte(0x80 | (code_point & 0x3F));
  }

  bool ParseUnicodeEscape(std::string *out) {
    constexpr uint32_t kSurrogatePayloadBits = 10;
    constexpr uint32_t kHighSurrogate = 0xD800;
    constexpr uint32_t kLowSurrogate = 0xDC00;
    constexpr uint32_t kSurrogateEnd = 0xE000;
    uint32_t code_point;
    if (!ReadHexCodeUnit(&code_point)) {
      return false;
    }
    if (code_point >= kHighSurrogate && code_point < kLowSurrogate) {
      uint32_t low;
      if (!Expect('\\') || !Expect('u') || !ReadHexCodeUnit(&low) || low < kLowSurrogate || low >= kSurrogateEnd) {
        return Fail("high surrogate must be followed by a low surrogate");
      }
      code_point = 0x10000 + ((code_point - kHighSurrogate) << kSurrogatePayloadBits) + (low - kLowSurrogate);
    } else if (code_point >= kLowSurrogate && code_point < kSurrogateEnd) {
      return Fail("unexpected low surrogate");
    }
    if (code_point == 0) {
      return Fail("NUL cannot be passed to a C string field");
    }
    AppendUtf8(code_point, out);
    return true;
  }

  bool ParseString(std::string *out) {
    if (!Expect('"')) {
      return false;
    }
    out->clear();
    while (cursor_ < text_.size()) {
      const char c = text_[cursor_++];
      if (c == '"') {
        return true;
      }
      if (static_cast<unsigned char>(c) < 0x20) {
        return Fail("unescaped control character in string");
      }
      if (c != '\\') {
        *out += c;
        continue;
      }
      if (cursor_ >= text_.size()) {
        return false;
      }
      const char esc = text_[cursor_++];
      switch (esc) {
        case '"':
          *out += '"';
          break;
        case '\\':
          *out += '\\';
          break;
        case '/':
          *out += '/';
          break;
        case 'b':
          *out += '\b';
          break;
        case 'f':
          *out += '\f';
          break;
        case 'n':
          *out += '\n';
          break;
        case 'r':
          *out += '\r';
          break;
        case 't':
          *out += '\t';
          break;
        case 'u':
          if (!ParseUnicodeEscape(out)) {
            return false;
          }
          break;
        default:
          return Fail("unsupported escape in string");
      }
    }
    return false;
  }

  // One sample: an object (text/image keys) or an array of such objects.
  bool ParseSample(SampleSpec *sample) {
    SkipWs();
    if (Peek() == '[') {  // explicit item order
      ++cursor_;
      SkipWs();
      if (Peek() == ']') {
        ++cursor_;
        return Fail("explicit item array must not be empty");
      }
      while (true) {
        if (!ParseSampleObject(sample)) {
          return false;
        }
        SkipWs();
        if (Peek() == ',') {
          ++cursor_;
          SkipWs();
          continue;
        }
        break;
      }
      return Expect(']') || Fail("']' expected after explicit items");
    }
    return ParseSampleObject(sample);
  }

  bool AppendSampleItems(SampleSpec *sample, std::string text, const std::string &image, bool have_text,
                         bool have_image) {
    // Official d3 content order: the image comes first, then the text.
    if (have_image) {
      std::ifstream file(image, std::ios::binary);
      if (!file) {
        return Fail("cannot open image: " + image);
      }
      image_storage.emplace_back(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
      if (image_storage.back().empty()) {
        return Fail("empty image: " + image);
      }
      MSLLMContent item{};
      item.type = MSLLM_CONTENT_IMAGE;
      item.value.image = {image_storage.back().data(), image_storage.back().size()};
      sample->items.push_back(item);
    }
    if (have_text) {
      storage.push_back(std::move(text));
      sample->items.push_back(MSLLMContent{MSLLM_CONTENT_TEXT, {storage.back().c_str()}});
    }
    return true;
  }

  bool ParseGroupEntry(std::vector<SampleSpec> *group_q, std::vector<SampleSpec> *group_d, bool *have_q, bool *have_d) {
    std::string key;
    if (!ParseString(&key)) {
      return Fail("object key expected");
    }
    SkipWs();
    if (!Expect(':')) {
      return Fail("':' expected");
    }
    SkipWs();
    if (key == "queries") {
      if (!ParseSampleList(group_q)) {
        return Fail("queries sample list expected");
      }
      *have_q = true;
    } else if (key == "documents") {
      if (!ParseSampleList(group_d)) {
        return Fail("documents sample list expected");
      }
      *have_d = true;
    } else {
      return Fail("unknown key (only queries/documents): " + key);
    }
    return true;
  }

  struct SampleFields {
    std::string text;
    std::string image;
    bool have_text = false;
    bool have_image = false;
  };

  bool ParseSampleField(SampleSpec *sample, SampleFields *fields) {
    std::string key;
    if (!ParseString(&key)) {
      return Fail("sample key expected");
    }
    SkipWs();
    if (!Expect(':')) {
      return Fail("':' expected in sample");
    }
    SkipWs();
    if (key == "text") {
      if (!ParseString(&fields->text)) {
        return Fail("text value must be a string");
      }
      fields->have_text = true;
    } else if (key == "image") {
      if (!ParseString(&fields->image)) {
        return Fail("image value must be a string");
      }
      fields->have_image = true;
    } else if (key == "instruction") {
      std::string instruction;
      if (!ParseString(&instruction)) {
        return Fail("instruction must be a string");
      }
      storage.push_back(std::move(instruction));
      sample->instruction = storage.back().c_str();
    } else {
      return Fail("unknown sample key (text/image/instruction): " + key);
    }
    return true;
  }

  bool ParseSampleObject(SampleSpec *sample) {
    SkipWs();
    if (!Expect('{')) {
      return Fail("sample object expected");
    }
    SampleFields fields;
    SkipWs();
    if (Peek() != '}') {
      while (true) {
        if (!ParseSampleField(sample, &fields)) {
          return false;
        }
        SkipWs();
        if (Peek() == ',') {
          ++cursor_;
          SkipWs();
          continue;
        }
        break;
      }
    }
    if (!Expect('}')) {
      return Fail("'}' expected in sample");
    }
    if (!fields.have_text && !fields.have_image) {
      return Fail("sample needs at least text or image");
    }
    return AppendSampleItems(sample, std::move(fields.text), fields.image, fields.have_text, fields.have_image);
  }

  bool ParseSampleList(std::vector<SampleSpec> *list) {
    SkipWs();
    if (!Expect('[')) {
      return false;
    }
    SkipWs();
    if (Peek() == ']') {
      ++cursor_;
      return Fail("sample list must not be empty");
    }
    while (true) {
      SampleSpec sample;
      if (!ParseSample(&sample)) {
        return false;
      }
      list->push_back(std::move(sample));
      SkipWs();
      if (Peek() == ',') {
        ++cursor_;
        SkipWs();
        continue;
      }
      break;
    }
    return Expect(']') || Fail("']' expected after sample list");
  }

  std::string text_;
  size_t cursor_ = 0;
  bool failed_ = false;
  std::string error_;
};

}  // namespace mslite_llm::examples

#endif  // MSLITE_LLM_EXAMPLES_JSON_READER_H_
