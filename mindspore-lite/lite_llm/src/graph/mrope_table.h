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
#ifndef LITE_LLM_SRC_GRAPH_MROPE_TABLE_H
#define LITE_LLM_SRC_GRAPH_MROPE_TABLE_H

#include <cstddef>
#include <cstdint>

#include "graph/pipeline_image.h"

namespace mslite_llm {

enum MropeAxis {
  kMropeTimeAxis = 0,
  kMropeHeightAxis = 1,
  kMropeWidthAxis = 2,
  kMropeAxisCount = 3,
};

/// Per-token MRoPE position triple (text tokens carry t == h == w).
struct MropePos {
  int32_t t = 0;
  int32_t h = 0;
  int32_t w = 0;
};

/// Interleaved MRoPE slot -> section index (0 = t, 1 = h, 2 = w) for the head
/// half-dimension (transformers apply_interleaved_mrope). H fills slots with
/// s % 3 == 1 up to section[1] of them, W fills slots with s % 3 == 2 up to
/// section[2] of them, and every other slot stays T.
inline int MropeSlotSection(int slot, const int32_t section[kMropeAxisCount]) {
  if (slot % kMropeAxisCount == kMropeHeightAxis && slot / kMropeAxisCount < section[kMropeHeightAxis]) {
    return kMropeHeightAxis;
  }
  if (slot % kMropeAxisCount == kMropeWidthAxis && slot / kMropeAxisCount < section[kMropeWidthAxis]) {
    return kMropeWidthAxis;
  }
  return kMropeTimeAxis;
}

/// The merged image batch of one prefill step together with the grid it was
/// tiled into.
struct MropeImageLayout {
  const PipelineImage *images = nullptr;
  size_t image_count = 0;
  int grid_h = 0;
  int grid_w = 0;
};

/// A pair of canonical (interleaved) rope tables.
struct MropeTables {
  const uint16_t *cos = nullptr;
  const uint16_t *sin = nullptr;
};

/// A pair of destination rows receiving the composed cos/sin values.
struct MropeRowPair {
  uint16_t *cos = nullptr;
  uint16_t *sin = nullptr;
};

/// Fill \p positions[0, token_count) (HF get_rope_index semantics): text
/// tokens advance t / h / w together starting at \p position; image token
/// (r, c) gets t = base, h = base + r, w = base + c over the merged grid of
/// \p images.grid_h x \p images.grid_w; the base after an image advances by
/// max(grid_h, grid_w).
void BuildMropePositions(int32_t position, size_t token_count, const MropeImageLayout &images, MropePos *positions);

/// Compose one token's rope rows from the canonical (text-only) tables, whose
/// row p is the interleaved-MRoPE composition at t = h = w = p laid out
/// [table_width] fp16 with the head half repeated in the second half.
/// row[s] = table[pos(section)][s], row[width / 2 + s] = row[s].
void ComposeMropeRows(const MropePos &pos, const MropeTables &tables, int table_width,
                      const int32_t section[kMropeAxisCount], MropeRowPair dst);

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_GRAPH_MROPE_TABLE_H
