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
#include "graph/mrope_table.h"

#include <algorithm>

namespace mslite_llm {
namespace {

// The head half-dimension is repeated into the second half of the row.
constexpr int kMropeHalfDivisor = 2;

/// Text tokens advance t / h / w together over [begin, end).
void FillTextRun(MropePos *positions, size_t begin, size_t end, int32_t *st) {
  for (size_t i = begin; i < end; ++i) {
    positions[i] = {*st, *st, *st};
    ++(*st);
  }
}

}  // namespace

void BuildMropePositions(int32_t position, size_t token_count, const MropeImageLayout &images, MropePos *positions) {
  const int grid_h = images.grid_h;
  const int grid_w = images.grid_w;
  if (positions == nullptr || token_count == 0 || grid_h <= 0 || grid_w <= 0) {
    return;
  }
  int32_t st = position;
  size_t cursor = 0;
  for (size_t index = 0; index < images.image_count; ++index) {
    const PipelineImage &img = images.images[index];
    const size_t start = std::min(static_cast<size_t>(img.token_start), token_count);
    FillTextRun(positions, cursor, start, &st);
    // An image without a declared token count covers the whole merged grid.
    const int32_t len = img.token_len > 0 ? img.token_len : grid_h * grid_w;
    const size_t image_end = std::min(start + static_cast<size_t>(len), token_count);
    for (size_t i = start; i < image_end; ++i) {
      const size_t offset = i - start;
      positions[i] = {st, st + static_cast<int32_t>(offset / grid_w), st + static_cast<int32_t>(offset % grid_w)};
    }
    // The base after an image advances by the longer grid axis.
    st += grid_h > grid_w ? grid_h : grid_w;
    cursor = image_end;
  }
  FillTextRun(positions, cursor, token_count, &st);
}

void ComposeMropeRows(const MropePos &pos, const MropeTables &tables, int table_width,
                      const int32_t section[kMropeAxisCount], MropeRowPair dst) {
  // row[s] = table[axis(s)][s] for s in [0, half), mirrored into the second
  // half (the head half-dimension is repeated).
  const int half = table_width / kMropeHalfDivisor;
  const int32_t coords[kMropeAxisCount] = {pos.t, pos.h, pos.w};
  for (int s = 0; s < half; ++s) {
    const size_t row = static_cast<size_t>(coords[MropeSlotSection(s, section)]) * static_cast<size_t>(table_width);
    dst.cos[s] = tables.cos[row + s];
    dst.sin[s] = tables.sin[row + s];
    dst.cos[half + s] = dst.cos[s];
    dst.sin[half + s] = dst.sin[s];
  }
}

}  // namespace mslite_llm
