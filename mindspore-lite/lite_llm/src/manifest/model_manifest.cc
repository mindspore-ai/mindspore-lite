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
#include "manifest/model_manifest.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_set>
#include <utility>

#include "manifest/msl_format.h"
#include "manifest/msl_package_reader.h"

namespace mslite_llm {

namespace {

// Default W4A16 embedding scale group size when the manifest omits it.
constexpr int kDefaultScaleGroupSize = 32;
constexpr int kS16S4ScaleGroupSize = 128;
constexpr int kRgbChannels = 3;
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

class JsonParser {
 public:
  explicit JsonParser(std::string text) : text_(std::move(text)) {}

  bool Parse(JsonValue *out, std::string *error) {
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

 private:
  void SkipWhitespace() {
    while (pos_ < text_.size() && std::isspace(static_cast<unsigned char>(text_[pos_])) != 0) {
      ++pos_;
    }
  }

  bool Consume(char expected) {
    SkipWhitespace();
    if (pos_ >= text_.size() || text_[pos_] != expected) {
      return false;
    }
    ++pos_;
    return true;
  }

  bool MatchLiteral(const char *literal) {
    SkipWhitespace();
    const std::string word(literal);
    if (text_.compare(pos_, word.size(), word) != 0) {
      return false;
    }
    pos_ += word.size();
    return true;
  }

  void SetError(std::string *error, const std::string &message) const {
    if (error != nullptr) {
      *error = message + " at byte " + std::to_string(pos_);
    }
  }

  bool ParseValue(JsonValue *out, std::string *error, size_t depth = 0) {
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

  bool ParseObject(JsonValue *out, std::string *error, size_t depth) {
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

  bool ParseArray(JsonValue *out, std::string *error, size_t depth) {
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

  bool ParseEscape(std::string *out, std::string *error) {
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
        return true;
      case 'b':
        out->push_back('\b');
        return true;
      case 'f':
        out->push_back('\f');
        return true;
      case 'n':
        out->push_back('\n');
        return true;
      case 'r':
        out->push_back('\r');
        return true;
      case 't':
        out->push_back('\t');
        return true;
      case 'u':
        if (pos_ + kUnicodeEscapeHexDigits > text_.size()) {
          SetError(error, "short unicode escape");
          return false;
        }
        out->push_back('?');
        pos_ += kUnicodeEscapeHexDigits;
        return true;
      default:
        SetError(error, "unsupported string escape");
        return false;
    }
  }

  bool ParseString(std::string *out, std::string *error) {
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
      if (!ParseEscape(out, error)) {
        return false;
      }
    }

    SetError(error, "unterminated string");
    return false;
  }

  void SkipNumberDigits() {
    while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_])) != 0) {
      ++pos_;
    }
  }

  bool ParseNumber(JsonValue *out, std::string *error) {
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
      out->number_token = token;
      out->number_value = value;
      return true;
    } catch (const std::exception &e) {
      SetError(error, std::string("invalid number: ") + e.what());
      return false;
    }
  }

  std::string text_;
  size_t pos_ = 0;
};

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

std::string GetString(const JsonValue &object, const std::string &key, const std::string &fallback = {}) {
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

void ReadIntAlias(const JsonValue &object, const std::string &first, const std::string &second, int32_t *out) {
  if (!GetInt(object, first, out)) {
    GetInt(object, second, out);
  }
}

bool ValidVisionGeometry(const VisionConfig &v) {
  const int patch = v.patch_size;
  const int merge = v.spatial_merge_size;
  if (patch <= 0 || merge <= 0 || v.temporal_patch_size <= 0 || v.in_channels != kRgbChannels || v.image_size <= 0 ||
      v.image_width < 0 || v.image_size % patch != 0 || v.Width() % patch != 0) {
    return false;
  }
  const int rows = v.image_size / patch;
  const int cols = v.Width() / patch;
  const int limit = std::numeric_limits<int32_t>::max();
  // The vision graph's input shape is [rows * cols, channels * temporal * patch * patch].
  return rows % merge == 0 && cols % merge == 0 && rows <= limit / cols &&
         patch <= limit / patch / v.in_channels / v.temporal_patch_size;
}

void ParseArchitectureFrom(const JsonValue &source, ModelArchitecture *arch) {
  constexpr size_t kMropeAxisCount = 3;
  arch->name = GetString(source, "name");
  ReadIntAlias(source, "num_layers", "num_hidden_layers", &arch->num_layers);
  GetInt(source, "hidden_size", &arch->hidden_size);
  GetInt(source, "intermediate_size", &arch->intermediate_size);
  ReadIntAlias(source, "num_heads", "num_attention_heads", &arch->num_heads);
  ReadIntAlias(source, "num_kv_heads", "num_key_value_heads", &arch->num_kv_heads);
  GetInt(source, "head_dim", &arch->head_dim);
  GetInt(source, "vocab_size", &arch->vocab_size);
  GetInt(source, "max_position_embeddings", &arch->max_position_embeddings);
  GetInt(source, "num_deepstack", &arch->num_deepstack);
  GetFloat(source, "rope_theta", &arch->rope_theta);
  if (!GetFloat(source, "norm_eps", &arch->norm_eps)) {
    GetFloat(source, "rms_norm_eps", &arch->norm_eps);
  }

  // Interleaved MRoPE section split [t, h, w] (head half-dimension).
  const JsonValue *mrope_section = Find(source, "mrope_section");
  if (mrope_section != nullptr) {
    arch->mrope_section[0] = 0;  // An explicitly supplied section must parse completely.
  }
  if (mrope_section != nullptr && mrope_section->IsArray() && mrope_section->array_value.size() == kMropeAxisCount) {
    bool valid = true;
    int32_t parsed[kMropeAxisCount] = {0, 0, 0};
    for (size_t i = 0; i < kMropeAxisCount; ++i) {
      const double number = mrope_section->array_value[i].number_value;
      if (!mrope_section->array_value[i].IsNumber() || std::trunc(number) != number || number <= 0.0 ||
          number > std::numeric_limits<int32_t>::max()) {
        valid = false;
        break;
      }
      parsed[i] = static_cast<int32_t>(number);
    }
    if (valid) {
      std::copy_n(parsed, kMropeAxisCount, arch->mrope_section);
    }
  }

  bool tie = false;
  if (GetBool(source, "tie_word_embeddings", &tie)) {
    arch->tie_word_embeddings = tie ? 1 : 0;
  } else {
    GetInt(source, "tie_word_embeddings", &arch->tie_word_embeddings);
  }

  arch->present = arch->num_layers > 0 || arch->hidden_size > 0 || arch->vocab_size > 0;
}

bool ParseTokenIdArray(const JsonValue &policy, const std::string &field, std::vector<int32_t> *out,
                       std::string *error) {
  const JsonValue *value = Find(policy, field);
  if (value == nullptr) {
    return true;
  }
  if (!value->IsArray()) {
    if (error != nullptr) {
      *error = "generation." + field + " must be an array";
    }
    return false;
  }

  std::unordered_set<int32_t> seen;
  for (const auto &entry : value->array_value) {
    const double number = entry.number_value;
    if (!entry.IsNumber() || !std::isfinite(number) || std::trunc(number) != number || number < 0.0 ||
        number > static_cast<double>(std::numeric_limits<int32_t>::max())) {
      if (error != nullptr) {
        *error = "generation." + field + " must contain non-negative integer token IDs";
      }
      return false;
    }
    const int32_t token_id = static_cast<int32_t>(number);
    if (!seen.insert(token_id).second) {
      if (error != nullptr) {
        *error = "generation." + field + " contains duplicate token IDs";
      }
      return false;
    }
    out->push_back(token_id);
  }
  return true;
}

bool ParseGenerationPolicy(const JsonValue &root, ModelManifest *manifest, std::string *error) {
  const JsonValue *generation = Find(root, "generation");
  if (generation == nullptr) {
    return true;
  }
  if (!generation->IsObject()) {
    if (error != nullptr) {
      *error = "manifest generation policy must be an object";
    }
    return false;
  }

  auto &policy = manifest->generation;
  policy.present = true;
  if (!ParseTokenIdArray(*generation, "stop_token_ids", &policy.stop_token_ids, error) ||
      !ParseTokenIdArray(*generation, "suppress_token_ids", &policy.suppress_token_ids, error)) {
    return false;
  }

  std::unordered_set<int32_t> stop_ids(policy.stop_token_ids.begin(), policy.stop_token_ids.end());
  for (int32_t token_id : policy.suppress_token_ids) {
    if (stop_ids.find(token_id) != stop_ids.end()) {
      if (error != nullptr) {
        *error = "generation stop and suppress token IDs must not overlap";
      }
      return false;
    }
  }

  if (manifest->architecture.vocab_size > 0) {
    auto out_of_range = [manifest](int32_t token_id) { return token_id >= manifest->architecture.vocab_size; };
    if (std::any_of(policy.stop_token_ids.begin(), policy.stop_token_ids.end(), out_of_range) ||
        std::any_of(policy.suppress_token_ids.begin(), policy.suppress_token_ids.end(), out_of_range)) {
      if (error != nullptr) {
        *error = "generation token ID exceeds architecture.vocab_size";
      }
      return false;
    }
  }
  return true;
}

void ParseLiteRtDecodeVariants(const JsonValue &source, LiteRtManifest *out) {
  const JsonValue *variants = Find(source, "decode_variants");
  if (variants == nullptr || !variants->IsArray()) {
    return;
  }
  for (const auto &entry : variants->array_value) {
    if (!entry.IsObject()) {
      continue;
    }
    LiteRtDecodeVariant variant;
    GetInt(entry, "past_len", &variant.past_len);
    variant.path = GetString(entry, "path");
    if (variant.past_len >= 0 && !variant.path.empty()) {
      out->decode_variants.push_back(std::move(variant));
    }
  }
}

void ParseLiteRtCapabilities(const JsonValue &capabilities, LiteRtManifest *manifest) {
  auto &out = *manifest;
  const JsonValue *prefill = Find(capabilities, "prefill");
  if (prefill != nullptr && prefill->IsObject()) {
    const std::string path = GetString(*prefill, "path");
    if (!path.empty()) {
      out.has_prefill = true;
      out.prefill_path = path;
    }
    GetInt(*prefill, "seq_len", &out.prefill_seq_len);
  }

  const JsonValue *decode = Find(capabilities, "decode");
  if (decode != nullptr && decode->IsObject()) {
    const std::string path = GetString(*decode, "path");
    if (!path.empty()) {
      out.has_decode = true;
      out.decode_path = path;
    }
    bool dynamic = false;
    if (GetBool(*decode, "dynamic_past_len", &dynamic)) {
      out.decode_dynamic_past_len = dynamic;
    }
    GetInt(*decode, "past_len", &out.decode_past_len);
    GetInt(*decode, "max_past_len", &out.decode_max_past_len);
  }

  ParseLiteRtDecodeVariants(capabilities, manifest);
}

bool ValidateLiteRtGraphPaths(const LiteRtManifest &out, std::string *error) {
  if ((out.has_prefill && !IsPackageRelativePath(out.prefill_path)) ||
      (out.has_decode && !IsPackageRelativePath(out.decode_path)) ||
      (out.has_vision && !IsPackageRelativePath(out.vision_path)) ||
      (!out.vision_weight_path.empty() && !IsPackageRelativePath(out.vision_weight_path))) {
    if (error != nullptr) {
      *error = "LiteRT graph paths must be relative to the model package";
    }
    return false;
  }
  if (std::any_of(out.decode_variants.begin(), out.decode_variants.end(),
                  [](const auto &variant) { return !IsPackageRelativePath(variant.path); })) {
    if (error != nullptr) {
      *error = "LiteRT decode variant paths must be relative to the model package";
    }
    return false;
  }

  return true;
}

bool ParseLiteRtManifest(const JsonValue &root, ModelManifest *manifest, std::string *error) {
  const JsonValue *litert = Find(root, "litert");
  if (litert == nullptr || !litert->IsObject()) {
    return true;
  }

  auto &out = manifest->litert;
  out.present = true;
  out.precision = manifest->dtype;
  const std::string precision = GetString(*litert, "precision");
  if (!precision.empty() && !ParseDTypeName(precision, &out.precision)) {
    if (error != nullptr) {
      *error = "unsupported litert.precision: " + precision;
    }
    return false;
  }

  const std::string top_prefill = GetString(*litert, "prefill");
  if (!top_prefill.empty()) {
    out.has_prefill = true;
    out.prefill_path = top_prefill;
  }
  const std::string top_decode = GetString(*litert, "decode");
  if (!top_decode.empty()) {
    out.has_decode = true;
    out.decode_path = top_decode;
  }
  const std::string vision_path = GetString(*litert, "vision");
  if (!vision_path.empty()) {
    out.has_vision = true;
    out.vision_path = vision_path;
  }
  out.vision_weight_path = GetString(*litert, "vision_weight");

  const JsonValue *capabilities = Find(*litert, "capabilities");
  if (capabilities != nullptr && capabilities->IsObject()) {
    ParseLiteRtCapabilities(*capabilities, &out);
  }

  ParseLiteRtDecodeVariants(*litert, &out);

  return ValidateLiteRtGraphPaths(out, error);
}

std::string ReadTextFile(const std::string &path) {
  std::ifstream file(path);
  if (!file.is_open()) {
    return {};
  }
  std::stringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

}  // namespace

bool ModelArchitecture::IsComplete() const {
  return num_layers > 0 && hidden_size > 0 && intermediate_size > 0 && num_heads > 0 && num_kv_heads > 0 &&
         head_dim > 0 && vocab_size > 0 && max_position_embeddings > 0 && rope_theta > 0.0f && norm_eps > 0.0f;
}

bool ParseDTypeName(const std::string &raw, MSLlmDType *out) {
  if (out == nullptr) {
    return false;
  }
  const std::string value = Lower(Trim(raw));
  if (value.empty()) {
    return false;
  }
  if (value == "float32" || value == "fp32") {
    *out = MSLLM_DTYPE_FLOAT32;
    return true;
  }
  if (value == "float16" || value == "fp16") {
    *out = MSLLM_DTYPE_FLOAT16;
    return true;
  }
  if (value == "int8") {
    *out = MSLLM_DTYPE_INT8;
    return true;
  }
  if (value == "int4") {
    *out = MSLLM_DTYPE_INT4;
    return true;
  }
  if (value == "bfloat16" || value == "bf16") {
    *out = MSLLM_DTYPE_BFLOAT16;
    return true;
  }
  return false;
}

namespace {

bool ParseEmbeddingFormat(const std::string &raw, NpuConfig &config, std::string *error_message) {
  if (raw == "FP16") {
    config.embedding_format = EmbeddingFormat::kFP16;
    return true;
  }
  if (raw == "W4A16") {
    config.embedding_format = EmbeddingFormat::kW4A16;
    return true;
  }
  if (raw == "S16S4") {
    config.embedding_format = EmbeddingFormat::kS16S4;
    return true;
  }
  if (error_message != nullptr) {
    *error_message = "Unknown embedding format: " + raw;
  }
  return false;
}

bool ValidateQ4Layout(const NpuConfig &config, std::string *error_message) {
  if (config.embedding_format == EmbeddingFormat::kFP16) {
    if (!config.embedding_quant) {
      return true;
    }
    if (error_message != nullptr) {
      *error_message = "FP16 embedding requires embedding_quant=false";
    }
    return false;
  }
  if (IsS16S4Embedding(config.embedding_format)) {
    if (config.embedding_quant && config.scale_gp_size == kS16S4ScaleGroupSize) {
      return true;
    }
    if (error_message != nullptr) {
      *error_message = "S16S4 embedding requires quantization with group size 128";
    }
    return false;
  }
  if (config.embedding_format != EmbeddingFormat::kW4A16) {
    if (error_message != nullptr) {
      *error_message = "Unknown embedding format";
    }
    return false;
  }
  if (config.embedding_quant && config.q4_0_weight_layout == kQ4_0WeightLayout &&
      config.scale_gp_size == kDefaultScaleGroupSize) {
    return true;
  }
  if (error_message != nullptr) {
    *error_message = std::string("W4A16 embedding requires embedding_quant=true, npu.q4_0_weight_layout=") +
                     kQ4_0WeightLayout + " and npu.scale_gp_size=" + std::to_string(kDefaultScaleGroupSize) +
                     "; padded, old NZF, planar and unmarked packages must be re-exported";
  }
  return false;
}

bool ValidateSkipLmheadSupport(const NpuConfig &config, std::string *error_message) {
  if (!config.skip_lmhead || config.embedding_format == EmbeddingFormat::kS16S4 ||
      config.embedding_format == EmbeddingFormat::kW4A16) {
    return true;
  }
  if (error_message != nullptr) {
    *error_message = "npu.skip_lmhead requires embedding_format S16S4 or W4A16 (FP16 has no skip shell operator)";
  }
  return false;
}

MSLlmStatus ParseManifestPrecision(const JsonValue &root, ModelManifest &parsed, std::string *error_message) {
  bool precision_declared = false;
  auto apply_precision = [&error_message, &parsed, &precision_declared](const std::string &value,
                                                                        const std::string &field) {
    if (value.empty()) {
      return true;
    }
    MSLlmDType candidate = MSLLM_DTYPE_FLOAT32;
    if (!ParseDTypeName(value, &candidate)) {
      if (error_message != nullptr) {
        *error_message = "unsupported " + field + ": " + value;
      }
      return false;
    }
    if (precision_declared && candidate != parsed.dtype) {
      if (error_message != nullptr) {
        *error_message = "conflicting precision declaration in " + field;
      }
      return false;
    }
    parsed.dtype = candidate;
    precision_declared = true;
    return true;
  };
  if (!apply_precision(GetString(root, "dtype"), "manifest dtype")) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  const JsonValue *pipeline_config = Find(root, "pipeline_config");
  if (pipeline_config != nullptr && pipeline_config->IsObject()) {
    if (!apply_precision(GetString(*pipeline_config, "precision"), "pipeline_config.precision")) {
      return MSLLM_ERROR_INVALID_ARGS;
    }
  }
  const JsonValue *litert_config = Find(root, "litert");
  if (litert_config != nullptr && litert_config->IsObject() &&
      !apply_precision(GetString(*litert_config, "precision"), "litert.precision")) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return MSLLM_SUCCESS;
}

void ParseManifestAssets(const JsonValue &root, ModelManifest &parsed) {
  const JsonValue *assets = Find(root, "assets");
  if (assets != nullptr && assets->IsObject()) {
    auto &out = parsed.assets;
    out.present = true;
    out.tokenizer = GetString(*assets, "tokenizer");
    out.embedding = GetString(*assets, "embedding");
    out.embedding_fp16 = GetString(*assets, "embedding_fp16");
    out.rope_sin = GetString(*assets, "rope_sin");
    out.rope_cos = GetString(*assets, "rope_cos");
    out.attention_mask = GetString(*assets, "attention_mask");
  }
}

MSLlmStatus ParseNpuConfig(const JsonValue &root, NpuConfig &out, std::string *error_message) {
  const JsonValue *npu = Find(root, "npu");
  if (npu == nullptr || !npu->IsObject()) {
    return MSLLM_SUCCESS;
  }
  out.present = true;
  GetInt(*npu, "max_length", &out.max_length);
  GetInt(*npu, "chunk_size", &out.chunk_size);
  GetBool(*npu, "embedding_quant", &out.embedding_quant);
  GetBool(*npu, "backend_sampling", &out.backend_sampling);
  GetInt(*npu, "scale_gp_size", &out.scale_gp_size);
  GetBool(*npu, "skip_lmhead", &out.skip_lmhead);
  if (!ParseEmbeddingFormat(GetString(*npu, "embedding_format", "FP16"), out, error_message)) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  out.q4_0_weight_layout = GetString(*npu, "q4_0_weight_layout");
  if (!ValidateQ4Layout(out, error_message)) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (!ValidateSkipLmheadSupport(out, error_message)) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  out.om_weight_dir = GetString(*npu, "om_weight_dir");
  if (out.max_length <= 0 || out.chunk_size <= 0) {
    if (error_message != nullptr) {
      *error_message = "npu.max_length and npu.chunk_size must be positive";
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (out.max_length % out.chunk_size != 0) {
    if (error_message != nullptr) {
      *error_message = "npu.max_length must be a multiple of npu.chunk_size";
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (out.scale_gp_size <= 0) {
    out.scale_gp_size = kDefaultScaleGroupSize;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus ParseLoraConfig(const JsonValue &root, LoraConfig &out, std::string *error_message) {
  const JsonValue *lora = Find(root, "lora");
  if (lora == nullptr || !lora->IsObject()) {
    return MSLLM_SUCCESS;
  }
  const bool has_present = GetBool(*lora, "present", &out.present);
  out.input_name = GetString(*lora, "input_name");
  int32_t total_bytes = 0;
  if (GetInt(*lora, "total_bytes", &total_bytes)) {
    if (total_bytes <= 0) {
      if (error_message != nullptr) {
        *error_message = "lora.total_bytes must be positive";
      }
      return MSLLM_ERROR_INVALID_ARGS;
    }
    out.total_bytes = static_cast<uint64_t>(total_bytes);
  }
  GetInt(*lora, "rank", &out.rank);
  GetInt(*lora, "group_size", &out.group_size);
  if (!has_present && (out.total_bytes > 0 || !out.input_name.empty())) {
    out.present = true;
  }
  if (out.present && out.total_bytes == 0) {
    if (error_message != nullptr) {
      *error_message = "lora.total_bytes is required when LoRA is present";
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (out.present && out.rank != 0 && out.rank != 16) {
    if (error_message != nullptr) {
      *error_message = "end-to-end LoRA rank must be 16";
    }
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  if (out.input_name.empty()) {
    out.input_name = "lora_weights";
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus ValidateManifestIdentity(ModelManifest &parsed, std::string *error_message) {
  if (parsed.task.empty()) {
    parsed.task = "generation";
  }
  if (parsed.task != "generation" && parsed.task != "embedding") {
    if (error_message != nullptr) {
      *error_message = "unsupported manifest task: " + parsed.task;
    }
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  if (!msl_format::IsSupportedFormatVersion(parsed.format_version)) {
    if (error_message != nullptr) {
      *error_message = "unsupported manifest format_version: " + parsed.format_version;
    }
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  return MSLLM_SUCCESS;
}

bool ParseManifestVision(const JsonValue &architecture, ModelManifest *parsed, std::string *error_message) {
  const JsonValue *vision = Find(architecture, "vision");
  if (vision == nullptr || !vision->IsObject()) {
    return true;
  }
  auto &out = parsed->vision;
  out.present = true;
  GetInt(*vision, "image_size", &out.image_size);
  GetInt(*vision, "image_width", &out.image_width);
  GetInt(*vision, "patch_size", &out.patch_size);
  GetInt(*vision, "temporal_patch_size", &out.temporal_patch_size);
  GetInt(*vision, "spatial_merge_size", &out.spatial_merge_size);
  GetInt(*vision, "in_channels", &out.in_channels);
  GetInt(*vision, "image_token_id", &out.image_token_id);
  GetInt(*vision, "vision_start_token_id", &out.vision_start_token_id);
  GetInt(*vision, "vision_end_token_id", &out.vision_end_token_id);
  if (!ValidVisionGeometry(out)) {
    if (error_message != nullptr) {
      *error_message = "invalid vision geometry";
    }
    return false;
  }
  return true;
}

}  // namespace

MSLlmStatus ParseManifest(const std::string &content, ModelManifest *manifest, std::string *error_message) {
  if (manifest == nullptr) {
    if (error_message != nullptr) {
      *error_message = "manifest output is null";
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }

  if (content.empty()) {
    if (error_message != nullptr) {
      *error_message = "manifest content is empty";
    }
    return MSLLM_ERROR_IO;
  }

  JsonValue root;
  std::string parse_error;
  if (!JsonParser(content).Parse(&root, &parse_error) || !root.IsObject()) {
    if (error_message != nullptr) {
      *error_message = "invalid manifest JSON: " + parse_error;
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }

  ModelManifest parsed;
  parsed.model_name = GetString(root, "model_name");
  parsed.version = GetString(root, "version");
  parsed.format_version = GetString(root, "format_version");
  parsed.task = GetString(root, "task");
  const auto identity_status = ValidateManifestIdentity(parsed, error_message);
  if (identity_status != MSLLM_SUCCESS) {
    return identity_status;
  }

  if (ParseManifestPrecision(root, parsed, error_message) != MSLLM_SUCCESS) {
    return MSLLM_ERROR_INVALID_ARGS;
  }

  const JsonValue *architecture = Find(root, "architecture");
  const bool has_architecture = architecture != nullptr && architecture->IsObject();
  const JsonValue &arch_source = has_architecture ? *architecture : root;
  ParseArchitectureFrom(arch_source, &parsed.architecture);
  if (has_architecture && !ParseManifestVision(arch_source, &parsed, error_message)) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  parsed.embedding_instruction = GetString(arch_source, "embedding_instruction");

  if (!ParseGenerationPolicy(root, &parsed, error_message) || !ParseLiteRtManifest(root, &parsed, error_message)) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (parsed.litert.present) {
    parsed.dtype = parsed.litert.precision;
  }

  ParseManifestAssets(root, parsed);

  if (ParseNpuConfig(root, parsed.npu, error_message) != MSLLM_SUCCESS) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  parsed.package_kind = GetString(root, "package_kind");
  parsed.lora_id = GetString(root, "lora_id");
  const auto lora_status = ParseLoraConfig(root, parsed.lora, error_message);
  if (lora_status != MSLLM_SUCCESS) {
    return lora_status;
  }

  if (parsed.architecture.mrope_section[0] == 0) {
    if (error_message != nullptr) {
      *error_message = "invalid mrope_section";
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }
  *manifest = std::move(parsed);
  return MSLLM_SUCCESS;
}

MSLlmStatus LoadModelManifest(const std::string &manifest_path, ModelManifest *manifest, std::string *error_message) {
  if (manifest == nullptr) {
    if (error_message != nullptr) {
      *error_message = "manifest output is null";
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }

  const std::string content = ReadTextFile(manifest_path);
  if (content.empty()) {
    if (error_message != nullptr) {
      *error_message = "manifest is missing or empty: " + manifest_path;
    }
    return MSLLM_ERROR_IO;
  }

  return ParseManifest(content, manifest, error_message);
}

bool IsPackageRelativePath(const std::string &path) {
  if (path.empty() || path.front() == '/' || path.front() == '\\' || path.find(':') != std::string::npos) {
    return false;
  }
  size_t start = 0;
  while (start <= path.size()) {
    const size_t end = path.find_first_of("/\\", start);
    const std::string component = path.substr(start, end == std::string::npos ? std::string::npos : end - start);
    if (component == "..") {
      return false;
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  return true;
}

bool ResolvePackagePath(const std::string &package_root, const std::string &candidate, std::string *resolved) {
  if (resolved == nullptr || package_root.empty()) {
    return false;
  }
  if (!IsPackageRelativePath(candidate)) {
    return false;
  }
  // Build a clean concatenation: package_root + "/" + candidate.
  std::string combined = package_root;
  if (combined.back() != '/' && combined.back() != '\\') {
    combined.push_back('/');
  }
  combined.append(candidate);
  // Canonicalise (realpath) to resolve symlinks and "."
  char *real = ::realpath(combined.c_str(), nullptr);
  if (real == nullptr) {
    return false;  // path does not exist or is inaccessible
  }
  *resolved = real;
  std::free(real);
  // Verify the resolved path is inside package_root.
  // Canonicalise the root separately.
  char *root_real = ::realpath(package_root.c_str(), nullptr);
  if (root_real != nullptr) {
    std::string root_str(root_real);
    std::free(root_real);
    if (!root_str.empty() && root_str.back() != '/') {
      root_str.push_back('/');
    }
    bool inside = resolved->size() >= root_str.size() && resolved->compare(0, root_str.size(), root_str) == 0;
    return inside;
  }
  // Fallback: prefix match against the non-canonicalised root.
  return resolved->size() >= package_root.size() && resolved->compare(0, package_root.size(), package_root) == 0;
}

namespace {

void ReadKvVision(const MslPackageReader &reader, ModelManifest &m) {
  const std::pair<const char *, int32_t VisionConfig::*> fields[] = {
    {msl_format::key::kArchVisionImageSize, &VisionConfig::image_size},
    {msl_format::key::kArchVisionImageWidth, &VisionConfig::image_width},
    {msl_format::key::kArchVisionPatchSize, &VisionConfig::patch_size},
    {msl_format::key::kArchVisionTemporalPatchSize, &VisionConfig::temporal_patch_size},
    {msl_format::key::kArchVisionSpatialMergeSize, &VisionConfig::spatial_merge_size},
    {msl_format::key::kArchVisionInChannels, &VisionConfig::in_channels},
    {msl_format::key::kArchVisionImageTokenId, &VisionConfig::image_token_id},
    {msl_format::key::kArchVisionStartTokenId, &VisionConfig::vision_start_token_id},
    {msl_format::key::kArchVisionEndTokenId, &VisionConfig::vision_end_token_id},
  };
  for (const auto &field : fields) {
    uint32_t value = 0;
    if (reader.GetKvUint32(field.first, &value)) {
      m.vision.present = true;
      m.vision.*field.second = static_cast<int32_t>(value);
    }
  }
}

void ReadKvMropeSection(const std::string &text, ModelArchitecture *architecture) {
  std::istringstream stream(text);
  int32_t temporal = 0;
  int32_t height = 0;
  int32_t width = 0;
  char first_separator = 0;
  char second_separator = 0;
  if ((stream >> temporal >> first_separator >> height >> second_separator >> width) && first_separator == ',' &&
      second_separator == ',' && temporal > 0 && height > 0 && width > 0 && (stream >> std::ws).eof()) {
    const int32_t sections[] = {temporal, height, width};
    std::copy_n(sections, sizeof(sections) / sizeof(sections[0]), architecture->mrope_section);
  } else {
    architecture->mrope_section[0] = 0;
  }
}

void ReadKvArchitecture(const MslPackageReader &reader, ModelManifest &m) {
  reader.GetKvString(msl_format::key::kArchName, &m.architecture.name);
  uint32_t u32 = 0;
  if (reader.GetKvUint32(msl_format::key::kArchNumLayers, &u32)) {
    m.architecture.num_layers = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kArchHiddenSize, &u32)) {
    m.architecture.hidden_size = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kArchIntermediateSize, &u32)) {
    m.architecture.intermediate_size = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kArchNumHeads, &u32)) {
    m.architecture.num_heads = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kArchNumKvHeads, &u32)) {
    m.architecture.num_kv_heads = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kArchHeadDim, &u32)) {
    m.architecture.head_dim = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kArchVocabSize, &u32)) {
    m.architecture.vocab_size = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kArchMaxPositionEmbeddings, &u32)) {
    m.architecture.max_position_embeddings = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kArchTieWordEmbeddings, &u32)) {
    m.architecture.tie_word_embeddings = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kArchNumDeepstack, &u32)) {
    m.architecture.num_deepstack = u32;
  }
  // Interleaved MRoPE section "t,h,w" (head half-dimension split).
  std::string mrope_section;
  if (reader.GetKvString(msl_format::key::kArchMropeSection, &mrope_section) && !mrope_section.empty()) {
    ReadKvMropeSection(mrope_section, &m.architecture);
  }
  reader.GetKvString(msl_format::key::kArchEmbeddingInstruction, &m.embedding_instruction);
  ReadKvVision(reader, m);
  float f32 = 0.0f;
  if (reader.GetKvFloat32(msl_format::key::kArchRopeTheta, &f32)) {
    m.architecture.rope_theta = f32;
  }
  if (reader.GetKvFloat32(msl_format::key::kArchNormEps, &f32)) {
    m.architecture.norm_eps = f32;
  }
  m.architecture.present = m.architecture.num_layers > 0;
}

bool ReadKvNpuConfig(const MslPackageReader &reader, NpuConfig &out, std::string *error_message) {
  NpuConfig parsed;
  uint32_t u32 = 0;
  bool flag = false;
  if (reader.GetKvUint32(msl_format::key::kNpuMaxLength, &u32)) {
    parsed.max_length = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kNpuChunkSize, &u32)) {
    parsed.chunk_size = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kNpuScaleGpSize, &u32)) {
    parsed.scale_gp_size = u32;
  }
  if (reader.GetKvBool(msl_format::key::kNpuEmbeddingQuant, &flag)) {
    parsed.embedding_quant = flag;
  }
  if (reader.GetKvBool(msl_format::key::kNpuSkipLmhead, &flag)) {
    parsed.skip_lmhead = flag;
  }
  if (reader.GetKvBool(msl_format::key::kNpuBackendSampling, &flag)) {
    parsed.backend_sampling = flag;
  }
  std::string embedding_format;
  if (reader.GetKvString("npu.embedding_format", &embedding_format) &&
      !ParseEmbeddingFormat(embedding_format, parsed, error_message)) {
    return false;
  }
  reader.GetKvString(msl_format::key::kNpuQ4_0WeightLayout, &parsed.q4_0_weight_layout);
  if (!ValidateQ4Layout(parsed, error_message)) {
    return false;
  }
  if (!ValidateSkipLmheadSupport(parsed, error_message)) {
    return false;
  }
  reader.GetKvString(msl_format::key::kNpuOmWeightDir, &parsed.om_weight_dir);
  parsed.present = parsed.max_length > 0;
  out = std::move(parsed);
  return true;
}

MSLlmStatus ReadKvLiteRt(const MslPackageReader &reader, ModelManifest &m, std::string *error_message) {
  uint32_t u32 = 0;
  bool flag = false;
  std::string str;
  if (reader.GetKvString(msl_format::key::kLitertPrefillPath, &str)) {
    m.litert.present = true;
    m.litert.has_prefill = true;
    m.litert.prefill_path = str;
  }
  if (reader.GetKvUint32(msl_format::key::kLitertPrefillSeqLen, &u32)) {
    m.litert.prefill_seq_len = u32;
  }
  if (reader.GetKvString(msl_format::key::kLitertDecodePath, &str)) {
    m.litert.present = true;
    m.litert.has_decode = true;
    m.litert.decode_path = str;
  }
  if (reader.GetKvString(msl_format::key::kLitertVisionPath, &str)) {
    m.litert.present = true;
    m.litert.has_vision = true;
    m.litert.vision_path = str;
  }
  if (reader.GetKvString(msl_format::key::kLitertVisionWeightPath, &str)) {
    m.litert.vision_weight_path = str;
  }
  if (reader.GetKvBool(msl_format::key::kLitertDecodeDynamicPastLen, &flag)) {
    m.litert.decode_dynamic_past_len = flag;
  }
  if (reader.GetKvUint32(msl_format::key::kLitertDecodePastLen, &u32)) {
    m.litert.decode_past_len = u32;
  }
  if (reader.GetKvUint32(msl_format::key::kLitertDecodeMaxPastLen, &u32)) {
    m.litert.decode_max_past_len = u32;
  }

  std::string variants_json;
  if (reader.GetKvString(msl_format::key::kLitertDecodeVariants, &variants_json) && !variants_json.empty()) {
    JsonValue root;
    std::string parse_error;
    if (JsonParser(variants_json).Parse(&root, &parse_error) && root.IsArray()) {
      for (const auto &entry : root.array_value) {
        if (!entry.IsObject()) {
          continue;
        }
        LiteRtDecodeVariant variant;
        GetInt(entry, "past_len", &variant.past_len);
        variant.path = GetString(entry, "path");
        if (variant.past_len >= 0 && !variant.path.empty()) {
          m.litert.decode_variants.push_back(std::move(variant));
        }
      }
    } else if (error_message != nullptr) {
      *error_message = "invalid litert.decode_variants JSON: " + parse_error;
      return MSLLM_ERROR_INVALID_ARGS;
    }
  }
  return MSLLM_SUCCESS;
}

}  // namespace

MSLlmStatus BuildModelManifestFromKv(const MslPackageReader &reader, ModelManifest *manifest,
                                     std::string *error_message) {
  if (manifest == nullptr) {
    if (error_message != nullptr) {
      *error_message = "manifest output is null";
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }
  ModelManifest m;

  reader.GetKvString(msl_format::key::kModelName, &m.model_name);
  reader.GetKvString(msl_format::key::kModelVersion, &m.version);
  reader.GetKvString(msl_format::key::kModelFormatVersion, &m.format_version);
  reader.GetKvString(msl_format::key::kModelTask, &m.task);
  const auto identity_status = ValidateManifestIdentity(m, error_message);
  if (identity_status != MSLLM_SUCCESS) {
    return identity_status;
  }
  std::string dtype_name;
  if (reader.GetKvString(msl_format::key::kModelDtype, &dtype_name) && !ParseDTypeName(dtype_name, &m.dtype)) {
    if (error_message != nullptr) {
      *error_message = "unknown dtype in KV metadata: " + dtype_name;
    }
    return MSLLM_ERROR_NOT_SUPPORTED;
  }

  ReadKvArchitecture(reader, m);
  if (m.architecture.mrope_section[0] == 0) {
    if (error_message != nullptr) {
      *error_message = "invalid arch.mrope_section";
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (m.vision.present && !ValidVisionGeometry(m.vision)) {
    if (error_message != nullptr) {
      *error_message = "invalid vision geometry";
    }
    return MSLLM_ERROR_INVALID_ARGS;
  }

  if (!ReadKvNpuConfig(reader, m.npu, error_message)) {
    return MSLLM_ERROR_INVALID_ARGS;
  }

  // ── generation (eos token id; NNRTBackend reads stop_token_ids.front) ──
  uint32_t u32 = 0;
  if (reader.GetKvUint32(msl_format::key::kGenEosTokenId, &u32)) {
    m.generation.present = true;
    m.generation.stop_token_ids.assign(1, static_cast<int32_t>(u32));
  }

  const auto litert_status = ReadKvLiteRt(reader, m, error_message);
  if (litert_status != MSLLM_SUCCESS) {
    return litert_status;
  }

  // ── assets (resolved against the resource table by the loader) ────────
  std::string str;
  if (reader.GetKvString(msl_format::key::kAssetTokenizer, &str)) {
    m.assets.present = true;
    m.assets.tokenizer = str;
  }
  if (reader.GetKvString(msl_format::key::kAssetEmbedding, &str)) {
    m.assets.embedding = str;
  }
  if (reader.GetKvString(msl_format::key::kAssetEmbeddingFp16, &str)) {
    m.assets.embedding_fp16 = str;
  }
  if (reader.GetKvString(msl_format::key::kAssetRopeSin, &str)) {
    m.assets.rope_sin = str;
  }
  if (reader.GetKvString(msl_format::key::kAssetRopeCos, &str)) {
    m.assets.rope_cos = str;
  }
  if (reader.GetKvString(msl_format::key::kAssetAttentionMask, &str)) {
    m.assets.attention_mask = str;
  }

  const bool has_lora_present = reader.GetKvBool(msl_format::key::kLoraPresent, &m.lora.present);
  reader.GetKvString(msl_format::key::kLoraInputName, &m.lora.input_name);
  uint64_t total_bytes = 0;
  if (reader.GetKvUint64(msl_format::key::kLoraTotalBytes, &total_bytes)) {
    m.lora.total_bytes = total_bytes;
  } else {
    uint32_t total32 = 0;
    if (reader.GetKvUint32(msl_format::key::kLoraTotalBytes, &total32)) {
      m.lora.total_bytes = total32;
    }
  }
  if (reader.GetKvUint32(msl_format::key::kLoraRank, &u32)) {
    m.lora.rank = static_cast<int32_t>(u32);
  }
  if (reader.GetKvUint32(msl_format::key::kLoraGroupSize, &u32)) {
    m.lora.group_size = static_cast<int32_t>(u32);
  }
  if (!has_lora_present && (m.lora.total_bytes > 0 || !m.lora.input_name.empty())) {
    m.lora.present = true;
  }
  if (m.lora.present) {
    if (m.lora.input_name.empty()) {
      m.lora.input_name = "lora_weights";
    }
  }

  reader.GetKvString(msl_format::key::kPackageKind, &m.package_kind);
  reader.GetKvString(msl_format::key::kLoraId, &m.lora_id);
  *manifest = std::move(m);
  return MSLLM_SUCCESS;
}

}  // namespace mslite_llm
