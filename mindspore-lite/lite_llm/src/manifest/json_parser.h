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
//! Minimal dependency-free JSON reader used by the graph manifest parser.
//! Parse-only: documents are never written back, so there is no serialiser.
#ifndef LITE_LLM_SRC_MANIFEST_JSON_PARSER_H
#define LITE_LLM_SRC_MANIFEST_JSON_PARSER_H

#include <map>
#include <string>
#include <vector>

namespace mslite_llm {
namespace json {

struct JsonValue {
  enum class Type {
    kNull,
    kBool,
    kNumber,
    kString,
    kArray,
    kObject,
  };

  Type type = Type::kNull;
  bool bool_value = false;
  double number_value = 0.0;
  // Verbatim digits of a number literal; only the strict parser fills it in,
  // so unsigned 64-bit fields can be read without double rounding.
  std::string number_token;
  std::string string_value;
  std::vector<JsonValue> array_value;
  std::map<std::string, JsonValue> object_value;

  bool IsObject() const { return type == Type::kObject; }
  bool IsArray() const { return type == Type::kArray; }
  bool IsString() const { return type == Type::kString; }
  bool IsNumber() const { return type == Type::kNumber; }
  bool IsBool() const { return type == Type::kBool; }
};

/// Recursive-descent parser for the RFC 8259 subset used by manifests.
class JsonParser {
 public:
  explicit JsonParser(std::string text) : text_(std::move(text)) {}

  /// Parses one complete JSON document. On failure returns false and, when
  /// `error` is non-null, stores a message with the offending byte offset.
  bool Parse(JsonValue *out, std::string *error);

 private:
  void SkipWhitespace();
  bool Consume(char expected);
  bool MatchLiteral(const char *literal);
  void SetError(std::string *error, const std::string &message) const;
  bool ParseValue(JsonValue *out, std::string *error, size_t depth = 0);
  bool ParseObject(JsonValue *out, std::string *error, size_t depth);
  bool ParseArray(JsonValue *out, std::string *error, size_t depth);
  bool ParseString(std::string *out, std::string *error);
  void SkipNumberDigits();
  bool ParseNumber(JsonValue *out, std::string *error);

  std::string text_;
  size_t pos_ = 0;
};

/// Member lookup; returns nullptr when `object` is not an object or lacks `key`.
const JsonValue *Find(const JsonValue &object, const std::string &key);

/// Accessors. Each returns the fallback (or false) when the member is absent
/// or has a non-convertible type; numbers, numeric strings and booleans are
/// accepted interchangeably where the target type allows it.
std::string GetString(const JsonValue &object, const std::string &key, const std::string &fallback = {});
bool GetInt(const JsonValue &object, const std::string &key, int32_t *out);
bool GetFloat(const JsonValue &object, const std::string &key, float *out);
bool GetBool(const JsonValue &object, const std::string &key, bool *out);

std::string Lower(std::string value);
std::string Trim(std::string value);

}  // namespace json
}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_MANIFEST_JSON_VALUE_H
