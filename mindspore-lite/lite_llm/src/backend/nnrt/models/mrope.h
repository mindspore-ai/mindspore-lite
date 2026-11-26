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
#ifndef MSLLM_NNRT_MODELS_MROPE_H
#define MSLLM_NNRT_MODELS_MROPE_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include "backend/common/backend.h"

namespace mslite {
namespace backend {
namespace nnrt {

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

/// Interleaved MRoPE slot → section index (0 = t, 1 = h, 2 = w) for the head
/// half-dimension. Mirrors transformers apply_interleaved_mrope
/// (modeling_qwen3_vl.py): H fills slots s%3==1 for s < 3*section[1], W fills
/// s%3==2 for s < 3*section[2]; every other slot (including the tail past the
/// interleaved region) stays T.
inline int MropeSlotSection(int slot, const int32_t section[kMropeAxisCount]) {
  if (slot % kMropeAxisCount == kMropeHeightAxis && slot / kMropeAxisCount < section[kMropeHeightAxis]) {
    return kMropeHeightAxis;
  }
  if (slot % kMropeAxisCount == kMropeWidthAxis && slot / kMropeAxisCount < section[kMropeWidthAxis]) {
    return kMropeWidthAxis;
  }
  return kMropeTimeAxis;
}

/// Position table for any number of image spans (HF get_rope_index
/// semantics): text tokens advance t/h/w together; image token (r, c) gets
/// t = base, h = base + r, w = base + c (row-major over the merged grid,
/// columns advance with grid_w, axes restart per image); the position base
/// after an image advances by max(grid_h, grid_w) (HF's next-section
/// st_idx = prev max + 1), so bases accumulate across the whole sequence.
inline std::vector<MropePos> BuildMropePositions(size_t token_count,
                                                 const std::vector<mslite_llm::EmbedImageSpan> &images, int grid_h,
                                                 int grid_w) {
  std::vector<MropePos> positions(token_count);
  int32_t st = 0;
  size_t cursor = 0;
  for (const auto &img : images) {
    for (size_t i = cursor; i < static_cast<size_t>(img.start) && i < token_count; ++i) {
      positions[i] = {st, st, st};
      ++st;
    }
    const int32_t len = img.len > 0 ? img.len : grid_h * grid_w;
    for (int32_t i = 0; i < len; ++i) {
      const size_t idx = static_cast<size_t>(img.start) + static_cast<size_t>(i);
      if (idx >= token_count) {
        break;
      }
      positions[idx] = {st, st + i / grid_w, st + i % grid_w};
    }
    st += grid_h > grid_w ? grid_h : grid_w;
    cursor = static_cast<size_t>(img.start) + static_cast<size_t>(len);
  }
  for (size_t i = cursor; i < token_count; ++i) {
    positions[i] = {st, st, st};
    ++st;
  }
  return positions;
}

/// Compose one token's rope rows from the canonical (text-only) tables. The
/// canonical table row p is the interleaved-MRoPE composition at t = h = w = p,
/// laid out [table_width] fp16 where slot s of the head half repeats in the
/// second half (cat(freqs, freqs)). A multimodal row therefore gathers, per
/// slot, the section's own position from the canonical table:
/// row[s] = table[pos(section)][s], row[width/2 + s] = row[s].
inline void ComposeMropeRows(const MropePos &pos, const uint16_t *cos_table, const uint16_t *sin_table, int table_width,
                             const int32_t section[kMropeAxisCount], uint16_t *dst_cos, uint16_t *dst_sin) {
  const int half = table_width / 2;
  const int32_t coords[kMropeAxisCount] = {pos.t, pos.h, pos.w};
  for (int s = 0; s < half; ++s) {
    const int32_t p = coords[MropeSlotSection(s, section)];
    const size_t row = static_cast<size_t>(p) * static_cast<size_t>(table_width);
    dst_cos[s] = cos_table[row + s];
    dst_sin[s] = sin_table[row + s];
    dst_cos[half + s] = dst_cos[s];
    dst_sin[half + s] = dst_sin[s];
  }
}

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite

#endif  // MSLLM_NNRT_MODELS_MROPE_H
