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
#include "manifest/json_parser.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <vector>
#include <utility>

namespace mslite_llm {
namespace json {

// Manifest metadata holds short config strings/numbers; 1 MiB is far above any real value
// and bounds memory when a malformed manifest declares a huge token.
constexpr size_t kMaxTokenLen = 1 << 20;
// Real manifests nest only a few levels; the cap turns deep recursion into a clean parse error.
constexpr size_t kMaxJsonDepth = 32;
// RFC 8259 \uXXXX escapes carry exactly 4 hex digits.
constexpr size_t kUnicodeEscapeHexDigits = 4;

std::string Lower(std::string value) {
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return value;
}

std::string Trim(std::string value) {
  auto is_space = [](unsigned char c) { return std::isspace(c) != 0; };
  value.erase(value.begin(), std::find_if(value.begin(), value.end(),
                                          [is_space](char c) { return !is_space(static_cast<unsigned char>(c)); }));
  value.erase(
    std::find_if(value.rbegin(), value.rend(), [is_space](char c) { return !is_space(static_cast<unsigned char>(c)); })
      .base(),
    value.end());
  return value;
}

bool JsonParser::Parse(JsonValue *out, std::string *error) {
  SkipWhitespace();
  if (!ParseValue(out, error)) {
    return false;
  }
  SkipWhitespace();
  if (pos_ != text_.size()) {
    SetError(error, "unexpected trailing content");
    return false;
  }
  return true;
}

void JsonParser::SkipWhitespace() {
  while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_])) != 0) {
    ++pos_;
  }
}

bool JsonParser::Consume(char expected) {
  SkipWhitespace();
  if (pos_ >= text_.size() || text_[pos_] != expected) {
    return false;
  }
  ++pos_;
  return true;
}

bool JsonParser::MatchLiteral(const char *literal) {
  SkipWhitespace();
  const std::string word(literal);
  if (text_.compare(pos_, word.size(), word) != 0) {
    return false;
  }
  pos_ += word.size();
  return true;
}

void JsonParser::SetError(std::string *error, const std::string &message) const {
  if (error != nullptr) {
    *error = message + " at byte " + std::to_string(pos_);
  }
}

bool JsonParser::ParseValue(JsonValue *out, std::string *error, size_t depth) {
  SkipWhitespace();
  if (pos_ >= text_.size()) {
    SetError(error, "unexpected end of JSON");
    return false;
  }

  const char ch = text_[pos_];
  if (ch == '{') {
    return ParseObject(out, error, depth);
  }
  if (ch == '[') {
    return ParseArray(out, error, depth);
  }
  if (ch == '"') {
    out->type = JsonValue::Type::kString;
    return ParseString(&out->string_value, error);
  }
  if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch)) != 0) {
    return ParseNumber(out, error);
  }
  if (MatchLiteral("true")) {
    out->type = JsonValue::Type::kBool;
    out->bool_value = true;
    return true;
  }
  if (MatchLiteral("false")) {
    out->type = JsonValue::Type::kBool;
    out->bool_value = false;
    return true;
  }
  if (MatchLiteral("null")) {
    out->type = JsonValue::Type::kNull;
    return true;
  }
  SetError(error, "unexpected JSON token");
  return false;
}

bool JsonParser::ParseObject(JsonValue *out, std::string *error, size_t depth) {
  if (!Consume('{')) {
    SetError(error, "expected object");
    return false;
  }
  if (depth > kMaxJsonDepth) {
    SetError(error, "JSON nesting too deep");
    return false;
  }
  out->type = JsonValue::Type::kObject;
  out->object_value.clear();

  SkipWhitespace();
  if (Consume('}')) {
    return true;
  }

  while (pos_ < text_.size()) {
    std::string key;
    if (!ParseString(&key, error)) {
      return false;
    }
    if (!Consume(':')) {
      SetError(error, "expected ':' after object key");
      return false;
    }
    JsonValue value;
    if (!ParseValue(&value, error, depth + 1)) {
      return false;
    }
    out->object_value[key] = std::move(value);

    SkipWhitespace();
    if (Consume('}')) {
      return true;
    }
    if (!Consume(',')) {
      SetError(error, "expected ',' or '}' in object");
      return false;
    }
  }

  SetError(error, "unterminated object");
  return false;
}

bool JsonParser::ParseArray(JsonValue *out, std::string *error, size_t depth) {
  if (!Consume('[')) {
    SetError(error, "expected array");
    return false;
  }
  if (depth > kMaxJsonDepth) {
    SetError(error, "JSON nesting too deep");
    return false;
  }
  out->type = JsonValue::Type::kArray;
  out->array_value.clear();

  SkipWhitespace();
  if (Consume(']')) {
    return true;
  }

  while (pos_ < text_.size()) {
    JsonValue value;
    if (!ParseValue(&value, error, depth + 1)) {
      return false;
    }
    out->array_value.push_back(std::move(value));

    SkipWhitespace();
    if (Consume(']')) {
      return true;
    }
    if (!Consume(',')) {
      SetError(error, "expected ',' or ']' in array");
      return false;
    }
  }

  SetError(error, "unterminated array");
  return false;
}

bool JsonParser::ParseString(std::string *out, std::string *error) {
  SkipWhitespace();
  if (pos_ >= text_.size() || text_[pos_] != '"') {
    SetError(error, "expected string");
    return false;
  }
  ++pos_;
  out->clear();

  while (pos_ < text_.size()) {
    // Cppcheck 2.7 keeps the initial zero size across loop iterations,
    // overlooking the push_back calls below. The growing length needs this guard.
    // cppcheck-suppress unsignedLessThanZero
    if (out->size() > kMaxTokenLen) {
      SetError(error, "string too long");
      return false;
    }
    const char ch = text_[pos_++];
    if (ch == '"') {
      return true;
    }
    if (ch != '\\') {
      out->push_back(ch);
      continue;
    }
    if (pos_ >= text_.size()) {
      SetError(error, "unterminated string escape");
      return false;
    }
    const char esc = text_[pos_++];
    switch (esc) {
      case '"':
      case '\\':
      case '/':
        out->push_back(esc);
        break;
      case 'b':
        out->push_back('\b');
        break;
      case 'f':
        out->push_back('\f');
        break;
      case 'n':
        out->push_back('\n');
        break;
      case 'r':
        out->push_back('\r');
        break;
      case 't':
        out->push_back('\t');
        break;
      case 'u':
        if (pos_ + kUnicodeEscapeHexDigits > text_.size()) {
          SetError(error, "short unicode escape");
          return false;
        }
        out->push_back('?');
        pos_ += kUnicodeEscapeHexDigits;
        break;
      default:
        SetError(error, "unsupported string escape");
        return false;
    }
  }

  SetError(error, "unterminated string");
  return false;
}

void JsonParser::SkipNumberDigits() {
  while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_])) != 0) {
    ++pos_;
  }
}

bool JsonParser::ParseNumber(JsonValue *out, std::string *error) {
  SkipWhitespace();
  const size_t start = pos_;
  if (pos_ < text_.size() && text_[pos_] == '-') {
    ++pos_;
  }
  SkipNumberDigits();
  if (pos_ < text_.size() && text_[pos_] == '.') {
    ++pos_;
    SkipNumberDigits();
  }
  if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
    ++pos_;
    if (pos_ < text_.size() && (text_[pos_] == '-' || text_[pos_] == '+')) {
      ++pos_;
    }
    SkipNumberDigits();
  }

  const std::string token = text_.substr(start, pos_ - start);
  if (token.size() > kMaxTokenLen) {
    SetError(error, "number too long");
    return false;
  }
  try {
    std::size_t pos = 0;
    const double value = std::stod(token, &pos);
    if (pos != token.size()) {
      SetError(error, "invalid number");
      return false;
    }
    out->type = JsonValue::Type::kNumber;
    out->number_value = value;
    return true;
  } catch (const std::exception &e) {
    SetError(error, std::string("invalid number: ") + e.what());
    return false;
  }
}

const JsonValue *Find(const JsonValue &object, const std::string &key) {
  if (!object.IsObject()) {
    return nullptr;
  }
  auto it = object.object_value.find(key);
  if (it == object.object_value.end()) {
    return nullptr;
  }
  return &it->second;
}

std::string GetString(const JsonValue &object, const std::string &key, const std::string &fallback) {
  const JsonValue *value = Find(object, key);
  if (value == nullptr) {
    return fallback;
  }
  if (value->IsString()) {
    return value->string_value;
  }
  if (value->IsNumber()) {
    const int64_t as_int = static_cast<int64_t>(value->number_value);
    if (static_cast<double>(as_int) == value->number_value) {
      return std::to_string(as_int);
    }
  }
  if (value->IsBool()) {
    return value->bool_value ? "true" : "false";
  }
  return fallback;
}

bool GetInt(const JsonValue &object, const std::string &key, int32_t *out) {
  const JsonValue *value = Find(object, key);
  if (value == nullptr) {
    return false;
  }
  if (value->IsNumber()) {
    const double val = value->number_value;
    if (val > static_cast<double>(std::numeric_limits<int32_t>::max()) ||
        val < static_cast<double>(std::numeric_limits<int32_t>::min())) {
      return false;
    }
    *out = static_cast<int32_t>(val);
    return true;
  }
  if (value->IsString()) {
    try {
      *out = std::stoi(value->string_value);
      return true;
    } catch (...) {
      return false;
    }
  }
  return false;
}

bool GetFloat(const JsonValue &object, const std::string &key, float *out) {
  const JsonValue *value = Find(object, key);
  if (value == nullptr) {
    return false;
  }
  if (value->IsNumber()) {
    *out = static_cast<float>(value->number_value);
    return true;
  }
  if (value->IsString()) {
    try {
      *out = std::stof(value->string_value);
      return true;
    } catch (...) {
      return false;
    }
  }
  return false;
}

bool GetBool(const JsonValue &object, const std::string &key, bool *out) {
  const JsonValue *value = Find(object, key);
  if (value == nullptr) {
    return false;
  }
  if (value->IsBool()) {
    *out = value->bool_value;
    return true;
  }
  if (value->IsNumber()) {
    *out = value->number_value != 0.0;
    return true;
  }
  if (value->IsString()) {
    const std::string normalized = Lower(Trim(value->string_value));
    if (normalized == "true" || normalized == "1") {
      *out = true;
      return true;
    }
    if (normalized == "false" || normalized == "0") {
      *out = false;
      return true;
    }
  }
  return false;
}
}  // namespace json
}  // namespace mslite_llm
