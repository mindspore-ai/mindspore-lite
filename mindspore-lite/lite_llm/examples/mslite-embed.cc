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
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <iterator>
#include <string>
#include <vector>

#include "llm/embed.h"
#include "examples/mslite_common.h"

namespace {
using mslite_llm::examples::PrintModelInfo;
using mslite_llm::examples::StatusName;

// ── .npy writer (v1.0, little-endian '<f4', one 2-D [rows, dim] matrix) ──
bool WriteNpy(const char *path, const float *data, size_t rows, size_t cols) {
  constexpr size_t kNpyHeaderAlignment = 16;
  constexpr size_t kNpyPreambleSize = 10;
  std::FILE *f = std::fopen(path, "wb");
  if (f == nullptr) {
    std::cerr << "[error] --out: cannot open " << path << '\n';
    return false;
  }
  // header dict is padded with spaces so 10 + header_len stays 16-aligned
  std::string header =
    "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(rows) + ", " + std::to_string(cols) + "), }";
  const size_t padding =
    (kNpyHeaderAlignment - (kNpyPreambleSize + header.size() + 1) % kNpyHeaderAlignment) % kNpyHeaderAlignment;
  header += std::string(padding, ' ');
  header += '\n';
  const unsigned char preamble[] = {0x93,
                                    'N',
                                    'U',
                                    'M',
                                    'P',
                                    'Y',
                                    0x01,
                                    0x00,
                                    static_cast<unsigned char>(header.size() & 0xFF),
                                    static_cast<unsigned char>(header.size() >> 8)};
  const size_t elems = rows * cols;
  bool ok = std::fwrite(preamble, 1, sizeof(preamble), f) == sizeof(preamble) &&
            std::fwrite(header.data(), 1, header.size(), f) == header.size() &&
            std::fwrite(data, sizeof(float), elems, f) == elems;
  ok = std::fclose(f) == 0 && ok;
  if (ok) {
    std::cout << "[embed] saved " << rows << " x " << cols << " fp32 vectors to " << path << '\n';
  } else {
    std::cerr << "[error] --out: write failed for " << path << '\n';
  }
  return ok;
}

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
    constexpr size_t kHexDigits = 4;
    *value = 0;
    for (size_t i = 0; i < kHexDigits; ++i) {
      const char digit = Peek();
      uint32_t nibble;
      if (digit >= '0' && digit <= '9') {
        nibble = digit - '0';
      } else if (digit >= 'a' && digit <= 'f') {
        nibble = digit - 'a' + 10;
      } else if (digit >= 'A' && digit <= 'F') {
        nibble = digit - 'A' + 10;
      } else {
        return Fail("invalid Unicode escape");
      }
      *value = (*value << 4) | nibble;
      ++cursor_;
    }
    return true;
  }

  static void AppendUtf8(uint32_t code_point, std::string *out) {
    if (code_point <= 0x7F) {
      out->push_back(static_cast<char>(code_point));
      return;
    }
    const auto append_byte = [out](uint32_t byte) { out->push_back(static_cast<char>(byte)); };
    if (code_point <= 0x7FF) {
      append_byte(0xC0 | (code_point >> 6));
    } else if (code_point <= 0xFFFF) {
      append_byte(0xE0 | (code_point >> 12));
      append_byte(0x80 | ((code_point >> 6) & 0x3F));
    } else {
      append_byte(0xF0 | (code_point >> 18));
      append_byte(0x80 | ((code_point >> 12) & 0x3F));
      append_byte(0x80 | ((code_point >> 6) & 0x3F));
    }
    append_byte(0x80 | (code_point & 0x3F));
  }

  bool ParseUnicodeEscape(std::string *out) {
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
      code_point = 0x10000 + ((code_point - kHighSurrogate) << 10) + (low - kLowSurrogate);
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

void PrintUsage() {
  std::cerr << "Usage: mslite-embed MODEL --input samples.json [--out FILE.npy]\n"
            << "\n"
            << "  Encode text/image inputs from a JSON description and print\n"
            << "  per-input summaries (dim, L2 norm, first values) and timing.\n"
            << "\n"
            << "  JSON forms:\n"
            << "    A  [ {\"text\": \"..\"}, {\"image\": \"a.jpg\"},\n"
            << "         {\"text\": \"..\", \"image\": \"a.jpg\"} ]        one group\n"
            << "    B  { \"queries\":   [ {\"text\": \"..\"}, ... ],\n"
            << "         \"documents\": [ {\"image\": \"a.jpg\"}, ... ] }  two groups +\n"
            << "                                                        NxM similarity matrix\n"
            << "  A sample is {\"text\"}, {\"image\"} or both (image first, official\n"
            << "  content order); an explicit item array [{..},{..}] sets the order.\n"
            << "  --out FILE.npy saves all vectors as fp32 [N, dim].\n";
}

struct GroupResult {
  std::string name;
  std::vector<float> vectors;
  size_t count = 0;
  double ms = 0.0;
};
struct SampleGroups {
  bool grouped = false;
  std::vector<SampleSpec> inputs;
  std::vector<SampleSpec> queries;
  std::vector<SampleSpec> documents;
};

void PrintGroup(const GroupResult *out, int dim) {
  constexpr int kEmbeddingPrintPrecision = 6;
  std::cout << "[embed] " << out->name << ": " << out->count << " inputs, " << out->ms << " ms total\n";
  for (size_t i = 0; i < out->count; ++i) {
    const float *v = out->vectors.data() + i * static_cast<size_t>(dim);
    double norm_sq = 0.0;
    for (int k = 0; k < dim; ++k) {
      norm_sq += static_cast<double>(v[k]) * v[k];
    }
    std::cout << "[embed]   #" << i << " dim=" << dim << " l2_norm=" << std::sqrt(norm_sq) << " first:";
    const size_t head = dim < 8 ? static_cast<size_t>(dim) : 8;
    for (size_t k = 0; k < head; ++k) {
      std::ostringstream value;
      value << std::fixed << std::setprecision(kEmbeddingPrintPrecision) << v[k];
      std::cout << " " << value.str();
    }
    std::cout << '\n';
  }
  std::cout << std::flush;
}

bool RunGroup(MSLLMEmbedderHandle model, int *dim, const std::string &name, const std::vector<SampleSpec> &samples,
              GroupResult *out) {
  std::vector<MSLLMEmbedInput> encode_inputs;
  encode_inputs.reserve(samples.size());
  std::transform(samples.begin(), samples.end(), std::back_inserter(encode_inputs), [](const SampleSpec &sample) {
    return MSLLMEmbedInput{sample.items.data(), sample.items.size(), sample.instruction};
  });
  out->count = samples.size();
  out->name = name;
  out->vectors.assign(samples.size() * static_cast<size_t>(*dim), 0.0f);
  const auto t0 = std::chrono::steady_clock::now();
  const MSLLMStatus s =
    MSLLMEmbed(model, encode_inputs.data(), encode_inputs.size(), out->vectors.data(), out->vectors.size(), dim);
  const auto t1 = std::chrono::steady_clock::now();
  if (s != kMSLLM_SUCCESS) {
    std::cerr << "[error] MSLLMEmbed(" << name << ") failed: " << StatusName(s) << '\n';
    return false;
  }
  out->ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  PrintGroup(out, *dim);
  return true;
}

bool PrintSimilarity(const GroupResult &group_q, const GroupResult &group_d, int dim) {
  constexpr int kSimilarityColumnWidth = 9;
  constexpr int kSimilarityPrintPrecision = 4;
  std::vector<float> sim(group_q.count * group_d.count, 0.0f);
  const auto status = MSLLMCosineSimilarity(group_q.vectors.data(), group_q.count, group_d.vectors.data(),
                                            group_d.count, dim, sim.data(), sim.size());
  if (status != kMSLLM_SUCCESS) {
    std::cerr << "[error] MSLLMCosineSimilarity failed: " << StatusName(status) << '\n';
    return false;
  }
  std::cout << "[similarity] " << group_q.count << " x " << group_d.count << ":\n";
  for (size_t i = 0; i < group_q.count; ++i) {
    for (size_t j = 0; j < group_d.count; ++j) {
      std::ostringstream value;
      value << std::fixed << std::setprecision(kSimilarityPrintPrecision) << std::setw(kSimilarityColumnWidth)
            << sim[i * group_d.count + j];
      std::cout << value.str();
    }
    std::cout << '\n';
  }
  std::cout << std::flush;
  return true;
}

bool ProcessSamples(MSLLMEmbedderHandle model, int dim, const SampleGroups &samples, const char *out_npy) {
  const bool grouped = samples.grouped;
  const auto &inputs = samples.inputs;
  const auto &queries = samples.queries;
  const auto &documents = samples.documents;
  GroupResult group_a;
  GroupResult group_q;
  GroupResult group_d;
  if (grouped) {
    if (!RunGroup(model, &dim, "queries", queries, &group_q) ||
        !RunGroup(model, &dim, "documents", documents, &group_d)) {
      return false;
    }
  } else {
    if (!RunGroup(model, &dim, "inputs", inputs, &group_a)) {
      return false;
    }
  }

  if (grouped && !PrintSimilarity(group_q, group_d, dim)) {
    return false;
  }

  // ── Optional npy dump of all vectors ──────────────────────────────────
  bool out_ok = true;
  if (out_npy != nullptr) {
    if (grouped) {
      const size_t total = group_q.count + group_d.count;
      std::vector<float> all;
      all.reserve(total * static_cast<size_t>(dim));
      all.insert(all.end(), group_q.vectors.begin(), group_q.vectors.end());
      all.insert(all.end(), group_d.vectors.begin(), group_d.vectors.end());
      out_ok = WriteNpy(out_npy, all.data(), total, static_cast<size_t>(dim));
    } else {
      out_ok = WriteNpy(out_npy, group_a.vectors.data(), group_a.count, static_cast<size_t>(dim));
    }
  }

  return out_ok;
}

struct EmbedOptions {
  const char *model_path = nullptr;
  const char *input_json = nullptr;
  const char *out_npy = nullptr;
};

bool ParseOptions(int argc, const char *const *argv, EmbedOptions *options) {
  auto &model_path = options->model_path;
  auto &input_json = options->input_json;
  int i = 1;
  while (i < argc) {
    const std::string a = argv[i];
    if (a == "--input" && i + 1 < argc) {
      input_json = argv[++i];
    } else if (a == "--out" && i + 1 < argc) {
      options->out_npy = argv[++i];
    } else if (a.rfind("--", 0) == 0 || model_path != nullptr) {
      PrintUsage();
      return false;
    } else {
      model_path = argv[i];
    }
    ++i;
  }
  if (model_path == nullptr || input_json == nullptr) {
    PrintUsage();
    return false;
  }

  return true;
}

}  // namespace

int main(int argc, const char **argv) {
  constexpr int kUsageError = 2;
  EmbedOptions options;
  if (!ParseOptions(argc, argv, &options)) {
    return kUsageError;
  }
  const auto *model_path = options.model_path;
  const auto *input_json = options.input_json;

  // ── Read the input description ─────────────────────────────────────────
  std::ifstream json_file(input_json, std::ios::binary);
  if (!json_file.is_open()) {
    std::cerr << "[error] cannot open --input " << input_json << '\n';
    return 1;
  }
  const std::string json_text((std::istreambuf_iterator<char>(json_file)), std::istreambuf_iterator<char>());
  JsonReader reader(json_text);
  SampleGroups samples;
  if (!reader.ParseDocument(&samples.grouped, &samples.inputs, &samples.queries, &samples.documents)) {
    std::cerr << "[error] --input JSON: " << reader.error() << '\n';
    constexpr int kInvalidInputExitCode = 2;
    return kInvalidInputExitCode;
  }

  if (!PrintModelInfo(model_path)) {
    return 1;
  }

  MSLLMEmbedderHandle model = MSLLMCreateEmbedder();
  if (model == nullptr) {
    std::cerr << "[error] MSLLMCreateEmbedder failed\n";
    return 1;
  }

  MSLLMStatus status = MSLLMBuildEmbedder(model, model_path);
  if (status != kMSLLM_SUCCESS) {
    std::cerr << "[error] MSLLMBuildEmbedder failed: " << StatusName(status) << '\n';
    MSLLMDestroyEmbedder(&model);
    return 1;
  }

  int dim = 0;
  status = MSLLMEmbed(model, nullptr, 1, nullptr, 0, &dim);
  if (status != kMSLLM_SUCCESS || dim <= 0) {
    std::cerr << "[error] embedding dimension query failed: " << StatusName(status) << " dim=" << dim << '\n';
    MSLLMDestroyEmbedder(&model);
    return 1;
  }
  std::cout << "[info] embedding dim: " << dim << '\n' << std::flush;

  // ── Encode every group (one MSLLMEmbed call per group) ───────────────
  const bool out_ok = ProcessSamples(model, dim, samples, options.out_npy);

  const MSLLMStatus destroy_status = MSLLMDestroyEmbedder(&model);
  if (!out_ok) {
    return 1;
  }
  return destroy_status == kMSLLM_SUCCESS ? 0 : 1;
}
