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
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <iterator>
#include <string>
#include <vector>

#include "llm/embed.h"
#include "examples/json_reader.h"
#include "examples/mslite_common.h"

namespace {
using mslite_llm::examples::JsonReader;
using mslite_llm::examples::PrintModelInfo;
using mslite_llm::examples::SampleSpec;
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
