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
#include "vision/image_preprocess.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "include/securec.h"

namespace mslite {
namespace vision {
namespace {
constexpr size_t kRgbChannels = 3;
constexpr float kMaxChannelValue = 255.0f;

// PIL BICUBIC kernel (a = -0.5, the classic Catmull-Rom cubic): zero at
// |x| = 1 and |x| = 2, support 2.
float BicubicWeight(float x) {
  const float ax = std::fabs(x);
  if (ax < 1.0f) {
    return (1.5f * ax - 2.5f) * ax * ax + 1.0f;
  }
  if (ax < 2.0f) {
    return ((-0.5f * ax + 2.5f) * ax - 4.0f) * ax + 2.0f;
  }
  return 0.0f;
}

// Resampling taps for one axis, PIL Resample semantics: output pixel centers
// map back as (out + 0.5) * scale - 0.5; when downscaling (scale > 1) the
// kernel support widens by the scale factor (antialiasing), when upscaling
// the support stays at the filter's native width.  Sample indices clamp at
// the borders (edge replication) and the weights renormalize over the
// clamped window.
struct AxisTaps {
  std::vector<int> start;      // first input index per output index
  std::vector<float> weights;  // flat [out_count][taps_per_pixel]
  int taps_per_pixel = 0;
};

AxisTaps BuildAxisTaps(int in_len, int out_len) {
  const double scale = static_cast<double>(in_len) / static_cast<double>(out_len);
  const double filter_scale = scale > 1.0 ? scale : 1.0;
  const double support = 2.0 * filter_scale;  // bicubic support is 2

  std::vector<double> centers(static_cast<size_t>(out_len));
  std::vector<int> xmin(static_cast<size_t>(out_len));
  std::vector<int> xmax(static_cast<size_t>(out_len));
  int max_taps = 0;
  for (int o = 0; o < out_len; ++o) {
    const double center = (static_cast<double>(o) + 0.5) * scale - 0.5;
    centers[static_cast<size_t>(o)] = center;
    xmin[static_cast<size_t>(o)] = std::max(0, static_cast<int>(std::floor(center - support)));
    xmax[static_cast<size_t>(o)] = std::min(in_len - 1, static_cast<int>(std::ceil(center + support)));
    max_taps = std::max(max_taps, xmax[static_cast<size_t>(o)] - xmin[static_cast<size_t>(o)] + 1);
  }

  AxisTaps taps;
  taps.taps_per_pixel = max_taps;
  taps.start.resize(static_cast<size_t>(out_len));
  taps.weights.resize(static_cast<size_t>(out_len) * static_cast<size_t>(max_taps), 0.0f);
  for (int o = 0; o < out_len; ++o) {
    const size_t oi = static_cast<size_t>(o);
    const int x0 = xmin[oi];
    const int x1 = xmax[oi];
    double sum = 0.0;
    float *row = taps.weights.data() + oi * static_cast<size_t>(max_taps);
    for (int k = x0; k <= x1; ++k) {
      const double w = BicubicWeight(static_cast<float>((k - centers[oi]) / filter_scale));
      row[k - x0] = static_cast<float>(w);
      sum += w;
    }
    if (sum == 0.0) {
      sum = 1.0;
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (int k = x0; k <= x1; ++k) {
      row[k - x0] *= inv;
    }
    taps.start[oi] = x0;
  }
  return taps;
}

std::array<float, kRgbChannels> ResampleHorizontalPixel(const uint8_t *row, const AxisTaps &taps, int column) {
  const float *weights = taps.weights.data() + static_cast<size_t>(column) * taps.taps_per_pixel;
  const int first = taps.start[static_cast<size_t>(column)];
  std::array<float, kRgbChannels> result{};
  for (int tap = 0; tap < taps.taps_per_pixel; ++tap) {
    const float weight = weights[tap];
    if (weight == 0.0f) {
      continue;
    }
    const uint8_t *pixel = row + static_cast<size_t>(first + tap) * kRgbChannels;
    for (size_t channel = 0; channel < kRgbChannels; ++channel) {
      result[channel] += weight * pixel[channel];
    }
  }
  return result;
}

std::vector<float> ResizeHorizontal(const uint8_t *src, int src_h, int src_w, int dst_w) {
  const AxisTaps taps = BuildAxisTaps(src_w, dst_w);
  // Horizontal pass: [src_h, dst_w, C] float.
  std::vector<float> mid(static_cast<size_t>(src_h) * dst_w * kRgbChannels);
  for (int row = 0; row < src_h; ++row) {
    const uint8_t *source = src + static_cast<size_t>(row) * src_w * kRgbChannels;
    float *destination = mid.data() + static_cast<size_t>(row) * dst_w * kRgbChannels;
    for (int column = 0; column < dst_w; ++column) {
      const auto pixel = ResampleHorizontalPixel(source, taps, column);
      std::copy(pixel.begin(), pixel.end(), destination + static_cast<size_t>(column) * kRgbChannels);
    }
  }
  return mid;
}

std::array<uint8_t, kRgbChannels> ResampleVerticalPixel(const std::vector<float> &mid, const AxisTaps &taps, int row,
                                                        int column, int width) {
  const float *weights = taps.weights.data() + static_cast<size_t>(row) * taps.taps_per_pixel;
  const int first = taps.start[static_cast<size_t>(row)];
  std::array<float, kRgbChannels> accumulated{};
  for (int tap = 0; tap < taps.taps_per_pixel; ++tap) {
    const float weight = weights[tap];
    if (weight == 0.0f) {
      continue;
    }
    const float *pixel = mid.data() + (static_cast<size_t>(first + tap) * width + column) * kRgbChannels;
    for (size_t channel = 0; channel < kRgbChannels; ++channel) {
      accumulated[channel] += weight * pixel[channel];
    }
  }
  std::array<uint8_t, kRgbChannels> result{};
  std::transform(accumulated.begin(), accumulated.end(), result.begin(), [](float value) {
    const float clamped = std::min(kMaxChannelValue, std::max(0.0f, value));
    return static_cast<uint8_t>(std::floor(clamped + 0.5f));
  });
  return result;
}

// Two-pass separable BICUBIC resample with float intermediates, rounding the
// final result to uint8 (PIL's fixed-point pipeline has the same quantization).
std::vector<uint8_t> ResizeBicubic(const uint8_t *src, int src_h, int src_w, int dst_h, int dst_w) {
  const AxisTaps taps = BuildAxisTaps(src_h, dst_h);
  const auto mid = ResizeHorizontal(src, src_h, src_w, dst_w);
  std::vector<uint8_t> destination(static_cast<size_t>(dst_h) * dst_w * kRgbChannels);
  for (int row = 0; row < dst_h; ++row) {
    for (int column = 0; column < dst_w; ++column) {
      const auto pixel = ResampleVerticalPixel(mid, taps, row, column, dst_w);
      auto *output = destination.data() + (static_cast<size_t>(row) * dst_w + column) * kRgbChannels;
      std::copy(pixel.begin(), pixel.end(), output);
    }
  }
  return destination;
}

// IEEE fp32 -> fp16 bits, round-to-nearest-even.  The value domain here is
// normalized pixel values in [-1, 1], so only the normal path is exercised;
// infinities/NaN still map sanely.  (nnrt has its own converter behind the
// backend switch; this module stays backend-independent.)
uint16_t Fp32ToFp16Bits(float value) {
  constexpr int kFp16MantissaBits = 10;
  uint32_t bits = 0;
  if (memcpy_s(&bits, sizeof(bits), &value, sizeof(value)) != EOK) {
    return 0;
  }
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp32 = static_cast<int32_t>((bits >> 23) & 0xffu);
  const uint32_t mant32 = bits & 0x7fffffu;
  if (exp32 == 0xff) {
    return static_cast<uint16_t>(sign | 0x7c00u | (mant32 != 0 ? 1u : 0u));
  }
  if (exp32 == 0) {
    // fp32 subnormal: magnitude < 2^-126 underflows fp16 (or barely reaches
    // its subnormal range); round via the exponent-biased path below.
    if (mant32 == 0) {
      return static_cast<uint16_t>(sign);
    }
  }
  const int32_t exp16 = exp32 - 127 + 15;
  if (exp16 >= 0x1f) {
    return static_cast<uint16_t>(sign | 0x7c00u);  // overflow -> inf
  }
  if (exp16 <= 0) {
    // fp16 subnormal: shift the implicit bit in and round to the reduced
    // precision; a value below half the smallest subnormal rounds to zero.
    if (exp16 < -kFp16MantissaBits) {
      return static_cast<uint16_t>(sign);
    }
    const uint32_t sub = mant32 | 0x800000u;
    const int shift = 14 - exp16;  // 24-bit mantissa -> 10-bit subnormal
    const uint32_t kept = sub >> shift;
    const uint32_t rem = sub & ((1u << shift) - 1u);
    const uint32_t half = 1u << (shift - 1);
    uint16_t out = static_cast<uint16_t>(kept);
    if (rem > half || (rem == half && (kept & 1u) != 0)) {
      ++out;
    }
    return static_cast<uint16_t>(sign | out);
  }
  uint32_t mant16 = mant32 >> 13;
  const uint32_t rem = mant32 & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && ((mant16 & 1u) != 0))) {
    ++mant16;  // carry into the exponent field is intentional
  }
  return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exp16) << kFp16MantissaBits) + mant16));
}

}  // namespace

namespace {
struct PatchChannel {
  int row;
  int column;
  int channel;
};

void NormalizePatchChannel(const std::vector<uint8_t> &resized, const PreprocessConfig &cfg, const PatchChannel &patch,
                           uint16_t *output) {
  const float normalization = 1.0f / cfg.std_dev[patch.channel];
  size_t index = 0;
  for (int temporal = 0; temporal < cfg.temporal_patch_size; ++temporal) {
    for (int dy = 0; dy < cfg.patch_size; ++dy) {
      const uint8_t *source =
        resized.data() +
        (static_cast<size_t>(patch.row * cfg.patch_size + dy) * cfg.target_width + patch.column * cfg.patch_size) *
          kRgbChannels;
      for (int dx = 0; dx < cfg.patch_size; ++dx) {
        const float value =
          (static_cast<float>(source[static_cast<size_t>(dx) * kRgbChannels + patch.channel]) / kMaxChannelValue -
           cfg.mean[patch.channel]) *
          normalization;
        output[index++] = Fp32ToFp16Bits(value);
      }
    }
  }
}

void NormalizePatch(const std::vector<uint8_t> &resized, const PreprocessConfig &cfg, int row, int column,
                    uint16_t *output) {
  const size_t channel_elements = static_cast<size_t>(cfg.temporal_patch_size) * cfg.patch_size * cfg.patch_size;
  for (int channel = 0; channel < cfg.in_channels; ++channel) {
    NormalizePatchChannel(resized, cfg, {row, column, channel}, output + channel * channel_elements);
  }
}

bool SetPreprocessError(std::string *error, const char *message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

bool ValidatePreprocessGeometry(int32_t src_height, int32_t src_width, const PreprocessConfig &cfg,
                                std::string *error) {
  const int32_t p = cfg.patch_size;
  if (src_height <= 0 || src_width <= 0 || cfg.target_height <= 0 || cfg.target_width <= 0 || p <= 0 ||
      cfg.temporal_patch_size <= 0 || cfg.in_channels != static_cast<int>(kRgbChannels)) {
    return SetPreprocessError(error, "invalid geometry");
  }
  if (cfg.target_height % p != 0 || cfg.target_width % p != 0) {
    return SetPreprocessError(error, "target size must be a multiple of the patch size");
  }

  return true;
}

bool PatchifyRgbImage(const std::vector<uint8_t> &resized, const PreprocessConfig &cfg,
                      std::vector<uint16_t> *pixel_values, std::string *error) {
  const int32_t p = cfg.patch_size;
  // Patchify, replicating HF _preprocess (image_processing_qwen2_vl.py):
  // patch rows are ordered by MERGE BLOCK — (block_h, block_w, merge_h,
  // merge_w) nesting, i.e. one spatial_merge² block's patches are
  // consecutive — and each row carries [C, T, P, P] elements (channel-major,
  // then temporal, then the two patch axes) with the single frame duplicated
  // across T.  The merger in the vision graph relies on this grouping.
  const int grid_h = cfg.target_height / p;
  const int grid_w = cfg.target_width / p;
  const int gm = cfg.spatial_merge_size;
  if (gm <= 0 || grid_h % gm != 0 || grid_w % gm != 0) {
    return SetPreprocessError(error, "patch grid must be a multiple of the spatial merge size");
  }
  const int block_cols = grid_w / gm;
  const int patches_per_block = gm * gm;
  const size_t row_len = static_cast<size_t>(cfg.in_channels) * cfg.temporal_patch_size * p * p;
  const size_t patch_count = static_cast<size_t>(grid_h) * grid_w;
  pixel_values->assign(patch_count * row_len, 0);
  for (size_t row_index = 0; row_index < patch_count; ++row_index) {
    const size_t block = row_index / patches_per_block;
    const size_t within_block = row_index % patches_per_block;
    const int patch_row = static_cast<int>(block / block_cols) * gm + static_cast<int>(within_block / gm);
    const int patch_column = static_cast<int>(block % block_cols) * gm + static_cast<int>(within_block % gm);
    NormalizePatch(resized, cfg, patch_row, patch_column, pixel_values->data() + row_index * row_len);
  }
  return true;
}

}  // namespace

bool PreprocessRgbImage(const uint8_t *rgb, int32_t src_height, int32_t src_width, const PreprocessConfig &cfg,
                        std::vector<uint16_t> *pixel_values, std::string *error) {
  if (rgb == nullptr || pixel_values == nullptr) {
    return SetPreprocessError(error, "null buffer");
  }
  if (!ValidatePreprocessGeometry(src_height, src_width, cfg, error)) {
    return false;
  }
  const std::vector<uint8_t> resized = ResizeBicubic(rgb, src_height, src_width, cfg.target_height, cfg.target_width);

  return PatchifyRgbImage(resized, cfg, pixel_values, error);
}

}  // namespace vision
}  // namespace mslite
