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
#include "manifest/strict_json.h"

#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "manifest/json_parser.h"

namespace mslite_llm {
namespace json {
namespace {
constexpr size_t kMaxTokenLen = 1 << 20;
constexpr size_t kMaxJsonDepth = 32;
// A UTF-8 byte-order mark is a three-byte prefix.
constexpr size_t kUtf8BomSize = 3;
// A single decoded byte can be represented by a six-byte Unicode escape.
constexpr size_t kMaxEncodedTokenLen = 6 * kMaxTokenLen;

// Reject NUL bytes and over-long string literals before the SAX parser sees
// them, so the parser never has to guard its own token buffers.
bool ValidateInput(const std::string &content, std::string *error) {
  bool in_string = false;
  bool escaped = false;
  size_t length = 0;
  for (char ch : content) {
    if (ch == '\0') {
      if (error != nullptr) {
        *error = "unexpected NUL byte";
      }
      return false;
    }
    if (!in_string) {
      if (ch == '"') {
        in_string = true;
        length = 0;
      }
    } else if (!escaped && ch == '"') {
      in_string = false;
    } else {
      if (++length > kMaxEncodedTokenLen) {
        if (error != nullptr) {
          *error = "encoded string too long";
        }
        return false;
      }
      escaped = !escaped && ch == '\\';
    }
  }
  return true;
}

// Builds a JsonValue tree directly from the SAX events, rejecting every value
// the strict contract does not allow.
class StrictJson : public nlohmann::json_sax<nlohmann::json> {
 public:
  StrictJson(JsonValue *root, std::string *error) : root_(root), error_(error) {}

  bool null() override { return Add(JsonValue::Type::kNull) != nullptr; }

  bool boolean(bool value) override {
    auto *node = Add(JsonValue::Type::kBool);
    node->bool_value = value;
    return true;
  }

  bool number_integer(number_integer_t) override { return Fail("expected unsigned integer"); }

  bool number_unsigned(number_unsigned_t value) override {
    auto *node = Add(JsonValue::Type::kNumber);
    node->number_value = static_cast<double>(value);
    node->number_token = std::to_string(value);
    return true;
  }

  bool number_float(number_float_t, const string_t &) override { return Fail("expected unsigned integer"); }

  bool string(string_t &value) override {
    if (value.size() > kMaxTokenLen) {
      return Fail("string too long");
    }
    Add(JsonValue::Type::kString)->string_value = std::move(value);
    return true;
  }

  bool binary(binary_t &) override { return Fail("binary value is not JSON"); }

  bool start_object(std::size_t) override { return Start(JsonValue::Type::kObject); }

  bool key(string_t &value) override {
    if (value.size() > kMaxTokenLen) {
      return Fail("string too long");
    }
    if (stack_.back().node->object_value.count(value) != 0) {
      return Fail("duplicate object key");
    }
    stack_.back().key = std::move(value);
    return true;
  }

  bool end_object() override {
    stack_.pop_back();
    return true;
  }

  bool start_array(std::size_t) override { return Start(JsonValue::Type::kArray); }

  bool end_array() override {
    stack_.pop_back();
    return true;
  }

  bool parse_error(std::size_t, const std::string &, const nlohmann::detail::exception &exception) override {
    return Fail(exception.what());
  }

 private:
  struct Frame {
    JsonValue *node = nullptr;
    std::string key;
  };

  bool Fail(const std::string &message) {
    if (error_ != nullptr) {
      *error_ = message;
    }
    return false;
  }

  // Appends a node of `type` to the current container (or the root) and
  // returns it for the caller to fill in.
  JsonValue *Add(JsonValue::Type type) {
    JsonValue *node = root_;
    if (!stack_.empty()) {
      auto &parent = stack_.back();
      if (parent.node->IsArray()) {
        parent.node->array_value.emplace_back();
        node = &parent.node->array_value.back();
      } else {
        node = &parent.node->object_value.emplace(std::move(parent.key), JsonValue{}).first->second;
      }
    }
    node->type = type;
    return node;
  }

  bool Start(JsonValue::Type type) {
    if (stack_.size() > kMaxJsonDepth) {
      return Fail("JSON nesting too deep");
    }
    stack_.push_back({Add(type), {}});
    return true;
  }

  JsonValue *root_;
  std::string *error_;
  std::vector<Frame> stack_;
};
}  // namespace

bool ParseStrictJson(const std::string &content, JsonValue *value, std::string *error) {
  if (content.compare(0, kUtf8BomSize, "\xef\xbb\xbf") == 0) {
    if (error != nullptr) {
      *error = "unexpected UTF-8 BOM";
    }
    return false;
  }
  if (!ValidateInput(content, error)) {
    return false;
  }
  StrictJson parser(value, error);
  return nlohmann::json::sax_parse(content, &parser);
}
}  // namespace json
}  // namespace mslite_llm
