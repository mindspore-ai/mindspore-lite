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
#ifndef LITE_LLM_SRC_GRAPH_EMBEDDING_TABLE_H
#define LITE_LLM_SRC_GRAPH_EMBEDDING_TABLE_H

#include <cstddef>
#include <cstdint>

#include "manifest/graph_manifest.h"

namespace mslite_llm {

/// IEEE-754 binary16 bits to float.
float Fp16BitsToFp32(uint16_t bits);
/// Float to IEEE-754 binary16 bits (round to nearest even).
uint16_t Fp32ToFp16Bits(float value);

/// Host-side token embedding lookup (hardware neutral). Encoding and scale
/// come from graphs.<id>.options, dimensions from the graph's own tensors.
/// Layouts are those of the exporter: fp16 rows, W4A16 (Q4 NZF) or S16S4.
class EmbeddingTable {
 public:
  static constexpr int64_t kUnknownVocab = -1;

  /// Fix the logical dimensions and the encoding. \p vocab may be
  /// kUnknownVocab when the row count is derived from the blob size in Load.
  bool Configure(int64_t vocab, int64_t hidden, EmbeddingFormat format, float activation_scale);

  /// Row count implied by a blob of \p blob_bytes for \p hidden and \p format.
  /// False when the size is not consistent with the encoding.
  static bool RowsFromBlobBytes(EmbeddingFormat format, size_t blob_bytes, int64_t hidden, int64_t *vocab);

  /// Bind the table to one blob of \p blob_bytes: the weights, followed by the
  /// scales of S16S4 / W4A16. The memory must outlive the table. With an
  /// unknown row count the vocab is derived from the blob size.
  bool Load(const uint8_t *blob, size_t blob_bytes);

  /// Point the table at storage that already holds the blob: \p weights
  /// (and \p scales for S16S4) must hold what Load would have read. Used
  /// after the blob was uploaded to the graph, so the host keeps no copy.
  bool Bind(const uint8_t *weights, const uint8_t *scales);

  /// fp16 row of \p token, \p hidden_size() values.
  bool Row(int token, uint16_t *output) const;

  int64_t vocab_size() const { return vocab_size_; }
  int64_t hidden_size() const { return hidden_size_; }
  size_t weight_bytes() const { return weight_bytes_; }
  size_t scale_bytes() const { return scale_bytes_; }

 private:
  bool InitStorage();
  bool DequantizeS16S4Row(int token, uint16_t *output) const;
  bool DequantizeW4A16Row(int token, uint16_t *output) const;

  int64_t vocab_size_ = 0;
  int64_t hidden_size_ = 0;
  EmbeddingFormat format_ = EmbeddingFormat::kFP16;
  float activation_scale_ = 0.0f;
  size_t weight_bytes_ = 0;
  size_t scale_bytes_ = 0;
  const uint8_t *weights_ = nullptr;
  const uint8_t *scales_ = nullptr;
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_GRAPH_EMBEDDING_TABLE_H
