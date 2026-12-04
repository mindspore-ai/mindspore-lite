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
#include "examples/mslite_common.h"

#include <sys/stat.h>

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include "manifest/model_manifest.h"
#include "manifest/msl_package_reader.h"

namespace mslite_llm::examples {
namespace {
std::string FormatSize(uint64_t bytes) {
  constexpr uint64_t kBytesPerKiB = 1024;
  constexpr uint64_t kBytesPerMiB = kBytesPerKiB * kBytesPerKiB;
  constexpr uint64_t kBytesPerGiB = kBytesPerMiB * kBytesPerKiB;
  std::ostringstream text;
  text << std::fixed << std::setprecision(1);
  if (bytes >= kBytesPerGiB) {
    text << static_cast<double>(bytes) / kBytesPerGiB << " GiB";
  } else if (bytes >= kBytesPerMiB) {
    text << static_cast<double>(bytes) / kBytesPerMiB << " MiB";
  } else if (bytes >= kBytesPerKiB) {
    text << static_cast<double>(bytes) / kBytesPerKiB << " KiB";
  } else {
    text << bytes << " B";
  }
  return text.str();
}
}  // namespace

const char *StatusName(MSLLMStatus status) {
  switch (status) {
    case kMSLLM_SUCCESS:
      return "SUCCESS";
    case kMSLLM_ERROR_INVALID_ARGS:
      return "INVALID_ARGS";
    case kMSLLM_ERROR_MODEL_LOAD:
      return "MODEL_LOAD";
    case kMSLLM_ERROR_INFERENCE:
      return "INFERENCE";
    case kMSLLM_ERROR_OOM:
      return "OOM";
    case kMSLLM_ERROR_IO:
      return "IO";
    case kMSLLM_ERROR_BUSY:
      return "BUSY";
    case kMSLLM_ERROR_NOT_SUPPORTED:
      return "NOT_SUPPORTED";
    case kMSLLM_ERROR_CONTEXT_OVERFLOW:
      return "CONTEXT_OVERFLOW";
    case kMSLLM_ERROR_BUFFER_TOO_SMALL:
      return "BUFFER_TOO_SMALL";
    case kMSLLM_ERROR_ABORTED:
      return "ABORTED";
    case kMSLLM_ERROR_INTERNAL:
      return "INTERNAL";
    default:
      return "UNKNOWN";
  }
}

bool PrintModelInfo(const char *path) {
  struct stat st;
  if (stat(path, &st) != 0) {
    std::cerr << "[info] stat failed: " << path << '\n';
    return false;
  }
  std::cout << "[info] model file: " << path << " (" << FormatSize(static_cast<uint64_t>(st.st_size)) << ")\n"
            << std::flush;

  mslite_llm::MslPackageReader reader;
  std::string err;
  if (!reader.Open(path, &err)) {
    std::cerr << "[info] open .msl failed: " << err << '\n';
    return false;
  }
  std::cout << "[info] msl entries (" << reader.entry_count() << "):\n";
  for (const auto &e : reader.entries()) {
    std::cout << "[info]   " << e.name << "  " << FormatSize(e.size) << (e.access == 0 ? "  mmap" : "  read") << '\n';
  }

  mslite_llm::ModelManifest m;
  if (mslite_llm::BuildModelManifestFromKv(reader, &m, &err) != MSLLM_SUCCESS) {
    std::cerr << "[info] parse manifest failed: " << err << '\n';
    return false;
  }
  const auto &a = m.architecture;
  std::cout << "[info] manifest: model=" << m.model_name << " task=" << m.task << " layers=" << a.num_layers
            << " hidden=" << a.hidden_size << " heads=" << a.num_heads << " kv=" << a.num_kv_heads
            << " head_dim=" << a.head_dim << " vocab=" << a.vocab_size << " max_pos=" << a.max_position_embeddings
            << " rope=" << a.rope_theta << " eps=" << a.norm_eps << " tie=" << a.tie_word_embeddings
            << " num_deepstack=" << a.num_deepstack << '\n';
  if (m.npu.present) {
    std::cout << "[info] npu: max_length=" << m.npu.max_length << " chunk_size=" << m.npu.chunk_size
              << " embedding_quant=" << (m.npu.embedding_quant ? "on" : "off")
              << " scale_gp_size=" << m.npu.scale_gp_size << '\n';
  }
  if (m.generation.present) {
    std::cout << "[info] generation policy: stop=[";
    for (size_t i = 0; i < m.generation.stop_token_ids.size(); ++i) {
      if (i != 0) {
        std::cout << ",";
      }
      std::cout << m.generation.stop_token_ids[i];
    }
    std::cout << "] suppress=[";
    for (size_t i = 0; i < m.generation.suppress_token_ids.size(); ++i) {
      if (i != 0) {
        std::cout << ",";
      }
      std::cout << m.generation.suppress_token_ids[i];
    }
    std::cout << "]\n" << std::flush;
  }
  return true;
}
}  // namespace mslite_llm::examples
