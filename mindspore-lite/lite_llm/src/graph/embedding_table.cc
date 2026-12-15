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
#include "graph/embedding_table.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "include/securec.h"

namespace mslite_llm {
namespace {

constexpr int kBitsPerByte = 8;
constexpr size_t kFp16Bytes = 2;
constexpr int kWeightBits = 4;
constexpr int kWeightsPerByte = kBitsPerByte / kWeightBits;
constexpr int kWeightSignBit = 1 << (kWeightBits - 1);
constexpr int kWeightValueCount = 1 << kWeightBits;
constexpr int kWeightMask = kWeightValueCount - 1;

// S16S4 uses [N/128, K/64, 128, 32] packed weights and
// [N/128, K/128, 128, 2] FP16 effective-scale records.
constexpr int kS16S4RowsPerTile = 128;
constexpr int kS16S4ColumnsPerTile = 64;
constexpr int kS16S4GroupSize = 128;
constexpr int kS16S4PackedRowBytes = kS16S4ColumnsPerTile / kWeightsPerByte;
constexpr int kS16S4ScaleRecordBytes = 2;

// Q4 NZF stores one FP16 scale per Group32 and phase-interleaved 16x16 tiles.
constexpr int kQ4GroupElems = 32;
constexpr int kQ4PackedBytesPerGroup = 16;
constexpr int kQ4ScaleBytesPerGroup = 2;
constexpr int kQ4BytesPerGroup = kQ4PackedBytesPerGroup + kQ4ScaleBytesPerGroup;
constexpr int kQ4NzFractalRows = 16;
constexpr int kQ4ElementsPerScaleByte = kQ4GroupElems / kQ4ScaleBytesPerGroup;
constexpr int kQ4FractalBytes = kQ4NzFractalRows * kQ4NzFractalRows / kWeightsPerByte;
constexpr int kQ4RowsPerTile = 64;
constexpr int kQ4ColumnsPerTile = 1024;
constexpr int kQ4PackingPhases = 4;
constexpr int kQ4BytesPerPhase = kQ4FractalBytes / kQ4PackingPhases;

/// Reinterpret-cast between trivially copyable types of equal size.  C++17
/// has no std::bit_cast, so use memcpy — the portable, optimizer-transparent
/// equivalent — instead of union type-punning.
template <typename To, typename From>
To BitCast(const From &src) {
  static_assert(sizeof(To) == sizeof(From), "BitCast requires equal sizes");
  To dst;
  (void)memcpy_s(&dst, sizeof(dst), &src, sizeof(dst));
  return dst;
}

inline float Fp32FromBits(uint32_t w) { return BitCast<float>(w); }

inline uint32_t Fp32ToBits(float f) { return BitCast<uint32_t>(f); }

// fp16 conversion constants shared by Fp32ToFp16Bits / Fp16BitsToFp32.
constexpr int kFp16MinNormalExp = -14;
constexpr int kFp16MaxExp = 15;
constexpr uint32_t kFp16MantissaCarry = 1024;
constexpr int kFp16SubnormalMantExp = 24;
constexpr double kFp16MantQuantScale = 2048.0;
constexpr int kFp32MantissaLsb = 23;
constexpr int kFp16ToFp32MantShift = 13;
constexpr int kFp16ToFp32ExpBiasDelta = 112;

bool Q4NzfEmbeddingSize(int64_t rows, int64_t hidden, size_t *packed_bytes, size_t *total_bytes) {
  if (rows <= 0 || hidden <= 0 || rows % kQ4NzFractalRows != 0 || hidden % kQ4GroupElems != 0 ||
      packed_bytes == nullptr || total_bytes == nullptr) {
    return false;
  }
  const size_t groups_per_row = static_cast<size_t>(hidden) / kQ4GroupElems;
  if (static_cast<size_t>(rows) > std::numeric_limits<size_t>::max() / kQ4BytesPerGroup / groups_per_row) {
    return false;
  }
  const size_t groups = static_cast<size_t>(rows) * groups_per_row;
  *packed_bytes = groups * kQ4PackedBytesPerGroup;
  *total_bytes = groups * kQ4BytesPerGroup;
  return true;
}

}  // namespace

uint16_t Fp32ToFp16Bits(float value) {
  // IEEE-754 binary16 conversion via standard math decomposition (frexp /
  // ldexp / round-to-nearest-even).  Results are bit-identical to the
  // scale_to_inf / scale_to_zero trick: round-to-nearest-even, overflow ->
  // +/-inf, NaN canonical.
  const uint16_t sign = static_cast<uint16_t>((Fp32ToBits(value) & 0x80000000u) >> 16);

  if (std::isnan(value)) {
    return static_cast<uint16_t>(sign | 0x7E00u);
  }
  if (std::isinf(value)) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (value == 0.0f) {
    return sign;
  }

  int exp = 0;
  const float abs_mant = std::fabs(std::frexp(value, &exp));
  const int lead_exp = exp - 1;

  if (lead_exp < kFp16MinNormalExp) {
    // Subnormal: |value| = m * 2^-24, m in (0, 1024); round m to nearest-even.
    const double m_d = std::ldexp(static_cast<double>(std::fabs(value)), kFp16SubnormalMantExp);
    const uint32_t m = static_cast<uint32_t>(std::nearbyint(m_d));
    if (m >= kFp16MantissaCarry) {
      return static_cast<uint16_t>(sign | 0x0400u);
    }
    return static_cast<uint16_t>(sign | m);
  }

  // Normal: 10-bit mantissa rounded to nearest-even; a carry bumps the exponent.
  const double frac = static_cast<double>(abs_mant) - 0.5;
  uint32_t m = static_cast<uint32_t>(std::nearbyint(frac * kFp16MantQuantScale));
  int16_t fexp = static_cast<int16_t>(lead_exp);
  if (m >= kFp16MantissaCarry) {
    m = 0;
    ++fexp;
  }
  if (fexp > kFp16MaxExp) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  const uint16_t exp_bits = static_cast<uint16_t>((fexp + 15) << 10);
  return static_cast<uint16_t>(sign | exp_bits | static_cast<uint16_t>(m));
}

float Fp16BitsToFp32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int shift = 0;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        ++shift;
      }
      mant &= 0x03FFu;
      const uint32_t fexp = static_cast<uint32_t>(127 - 15 + 1 - shift);
      bits = sign | (fexp << kFp32MantissaLsb) | (mant << kFp16ToFp32MantShift);
    }
  } else if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (mant << kFp16ToFp32MantShift);
  } else {
    bits = sign | ((exp + kFp16ToFp32ExpBiasDelta) << kFp32MantissaLsb) | (mant << kFp16ToFp32MantShift);
  }
  return Fp32FromBits(bits);
}

bool EmbeddingTable::RowsFromBlobBytes(EmbeddingFormat format, size_t blob_bytes, int64_t hidden, int64_t *vocab) {
  if (hidden <= 0 || blob_bytes == 0 || vocab == nullptr) {
    return false;
  }
  // The row count must be an exact integer with the tile alignment the
  // encoding needs; use integer arithmetic so the check is exact.
  int64_t candidate = 0;
  if (format == EmbeddingFormat::kFP16) {
    if (blob_bytes % (kFp16Bytes * static_cast<size_t>(hidden)) != 0) {
      return false;
    }
    candidate = static_cast<int64_t>(blob_bytes / (kFp16Bytes * static_cast<size_t>(hidden)));
  } else if (format == EmbeddingFormat::kW4A16) {
    const size_t groups = blob_bytes / kQ4BytesPerGroup;
    const size_t groups_per_row = static_cast<size_t>(hidden) / kQ4GroupElems;
    if (groups % groups_per_row != 0) {
      return false;
    }
    candidate = static_cast<int64_t>(groups / groups_per_row);
    if (candidate % kQ4NzFractalRows != 0) {
      return false;
    }
  } else {
    if (hidden % kS16S4GroupSize != 0) {
      return false;
    }
    // blob = V * H / 2 + V * (H / 128) * 2
    const size_t bytes_per_row = static_cast<size_t>(hidden) / kWeightsPerByte +
                                 static_cast<size_t>(hidden) / kS16S4GroupSize * kS16S4ScaleRecordBytes;
    if (blob_bytes % bytes_per_row != 0) {
      return false;
    }
    candidate = static_cast<int64_t>(blob_bytes / bytes_per_row);
    if (candidate % kS16S4RowsPerTile != 0) {
      return false;
    }
  }
  if (candidate <= 0) {
    return false;
  }
  *vocab = candidate;
  return true;
}

bool EmbeddingTable::InitStorage() {
  const uint64_t elements = static_cast<uint64_t>(vocab_size_) * hidden_size_;
  uint64_t weight_bytes = 0;
  uint64_t scale_bytes = 0;
  if (IsS16S4Embedding(format_)) {
    if (vocab_size_ % kS16S4RowsPerTile != 0 || hidden_size_ % kS16S4GroupSize != 0 ||
        !std::isfinite(activation_scale_) || activation_scale_ <= 0.0f) {
      return false;
    }
    weight_bytes = elements / kWeightsPerByte;
    scale_bytes = elements / kS16S4GroupSize * kS16S4ScaleRecordBytes;
  } else if (format_ == EmbeddingFormat::kFP16) {
    weight_bytes = elements * sizeof(uint16_t);
  } else if (format_ == EmbeddingFormat::kW4A16) {
    size_t packed_bytes = 0;
    size_t total_bytes = 0;
    if (!Q4NzfEmbeddingSize(vocab_size_, hidden_size_, &packed_bytes, &total_bytes)) {
      return false;
    }
    weight_bytes = packed_bytes;
    scale_bytes = total_bytes - packed_bytes;
  } else {
    return false;
  }
  if (weight_bytes > std::numeric_limits<int32_t>::max() || scale_bytes > std::numeric_limits<int32_t>::max()) {
    return false;
  }
  weight_bytes_ = static_cast<size_t>(weight_bytes);
  scale_bytes_ = static_cast<size_t>(scale_bytes);
  return true;
}

bool EmbeddingTable::Load(const uint8_t *blob, size_t blob_bytes) {
  if (blob == nullptr) {
    return false;
  }
  if (vocab_size_ == kUnknownVocab) {
    if (!RowsFromBlobBytes(format_, blob_bytes, hidden_size_, &vocab_size_) || !InitStorage()) {
      return false;
    }
  }
  if (blob_bytes != weight_bytes_ + scale_bytes_) {
    return false;
  }
  weights_ = blob;
  scales_ = scale_bytes_ == 0 ? nullptr : blob + weight_bytes_;
  return true;
}

bool EmbeddingTable::Bind(const uint8_t *weights, const uint8_t *scales) {
  if (weights == nullptr || vocab_size_ <= 0 || (scale_bytes_ > 0 && scales == nullptr)) {
    return false;
  }
  weights_ = weights;
  scales_ = scale_bytes_ == 0 ? nullptr : scales;
  return true;
}

bool EmbeddingTable::Configure(int64_t vocab, int64_t hidden, EmbeddingFormat format, float activation_scale) {
  if (hidden <= 0 || (vocab <= 0 && vocab != kUnknownVocab)) {
    return false;
  }
  vocab_size_ = vocab;
  hidden_size_ = hidden;
  format_ = format;
  activation_scale_ = activation_scale;
  return vocab_size_ == kUnknownVocab || InitStorage();
}

bool EmbeddingTable::Row(int token, uint16_t *output) const {
  if (token < 0 || static_cast<int64_t>(token) >= vocab_size_ || output == nullptr || weights_ == nullptr) {
    return false;
  }
  if (format_ == EmbeddingFormat::kFP16) {
    const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(uint16_t);
    return memcpy_s(output, row_bytes, weights_ + static_cast<size_t>(token) * row_bytes, row_bytes) == EOK;
  }
  if (IsS16S4Embedding(format_)) {
    return DequantizeS16S4Row(token, output);
  }
  return DequantizeW4A16Row(token, output);
}

bool EmbeddingTable::DequantizeS16S4Row(int token, uint16_t *output) const {
  if (scales_ == nullptr || hidden_size_ % kS16S4GroupSize != 0 || vocab_size_ % kS16S4RowsPerTile != 0 ||
      !std::isfinite(activation_scale_) || activation_scale_ <= 0.0f) {
    return false;
  }
  const size_t hidden = static_cast<size_t>(hidden_size_);
  const size_t vocab = static_cast<size_t>(vocab_size_);
  if (vocab > std::numeric_limits<size_t>::max() / hidden) {
    return false;
  }
  if (weight_bytes_ != vocab * hidden / kWeightsPerByte ||
      scale_bytes_ != vocab * (hidden / kS16S4GroupSize) * kS16S4ScaleRecordBytes) {
    return false;
  }
  const size_t row = static_cast<size_t>(token);
  const size_t row_tile = row / kS16S4RowsPerTile;
  const size_t row_in_tile = row % kS16S4RowsPerTile;
  const size_t groups_per_row = hidden / kS16S4GroupSize;
  const size_t column_tiles = hidden / kS16S4ColumnsPerTile;
  for (size_t group = 0; group < groups_per_row; ++group) {
    const size_t scale_offset =
      ((row_tile * groups_per_row + group) * kS16S4RowsPerTile + row_in_tile) * kS16S4ScaleRecordBytes;
    uint16_t scale_bits = 0;
    if (memcpy_s(&scale_bits, sizeof(scale_bits), scales_ + scale_offset, sizeof(scale_bits)) != EOK) {
      return false;
    }
    // Recover the group scale from the activation-scaled FP16 encoding.
    const float scale = Fp16BitsToFp32(scale_bits) * activation_scale_;
    if (!std::isfinite(scale)) {
      return false;
    }
    uint16_t dequantized[kWeightValueCount];
    uint32_t initialized = 0;
    for (size_t lane = 0; lane < kS16S4GroupSize; ++lane) {
      const size_t k = group * kS16S4GroupSize + lane;
      const size_t offset = ((row_tile * column_tiles + k / kS16S4ColumnsPerTile) * kS16S4RowsPerTile + row_in_tile) *
                              kS16S4PackedRowBytes +
                            k % kS16S4ColumnsPerTile / kWeightsPerByte;
      const uint8_t packed = weights_[offset];
      const int nibble = (packed >> ((k % kWeightsPerByte) * kWeightBits)) & kWeightMask;
      const uint32_t bit = 1U << nibble;
      if ((initialized & bit) == 0) {
        // Convert only values present in this group, using the original converter
        // to preserve rounding and avoid extra floating-point exceptions.
        const int weight = nibble >= kWeightSignBit ? nibble - kWeightValueCount : nibble;
        dequantized[nibble] = Fp32ToFp16Bits(static_cast<float>(weight) * scale);
        initialized |= bit;
      }
      output[k] = dequantized[nibble];
    }
  }
  return true;
}

bool EmbeddingTable::DequantizeW4A16Row(int token, uint16_t *output) const {
  size_t packed_bytes = 0;
  size_t total_bytes = 0;
  if (!Q4NzfEmbeddingSize(vocab_size_, hidden_size_, &packed_bytes, &total_bytes) || packed_bytes != weight_bytes_ ||
      total_bytes != weight_bytes_ + scale_bytes_) {
    return false;
  }
  const size_t hidden = static_cast<size_t>(hidden_size_);
  const size_t n = static_cast<size_t>(token);
  const size_t n0 = n / kQ4RowsPerTile * kQ4RowsPerTile;
  const size_t nc = std::min(size_t{kQ4RowsPerTile}, static_cast<size_t>(vocab_size_) - n0);
  for (size_t k_base = 0; k_base < hidden; k_base += kQ4GroupElems) {
    const size_t k0 = k_base / kQ4ColumnsPerTile * kQ4ColumnsPerTile;
    const size_t kc = std::min(size_t{kQ4ColumnsPerTile}, hidden - k0);
    // Divide before multiplying: the compact byte count may fit size_t even
    // when the logical element count does not (notably on 32-bit hosts).
    const size_t cell_offset = n0 * (hidden / kWeightsPerByte) + nc * (k0 / kWeightsPerByte);
    const size_t scale_offset = packed_bytes + n0 * (hidden / kQ4ElementsPerScaleByte) +
                                nc * (k0 / kQ4ElementsPerScaleByte) + (n - n0) * (kc / kQ4ElementsPerScaleByte) +
                                (k_base - k0) / kQ4ElementsPerScaleByte;
    const uint16_t scale_bits = static_cast<uint16_t>(weights_[scale_offset]) |
                                (static_cast<uint16_t>(weights_[scale_offset + 1]) << kBitsPerByte);
    const float scale = Fp16BitsToFp32(scale_bits);
    for (size_t lane = 0; lane < kQ4GroupElems; ++lane) {
      const size_t k = k_base + lane;
      const size_t fractal = ((k - k0) / kQ4NzFractalRows) * (nc / kQ4NzFractalRows) + (n - n0) / kQ4NzFractalRows;
      const size_t flat = (n % kQ4NzFractalRows) * kQ4NzFractalRows + k % kQ4NzFractalRows;
      const size_t packed_index = flat / kWeightsPerByte;
      const size_t phase4_index =
        kQ4PackingPhases * (packed_index % kQ4BytesPerPhase) + packed_index / kQ4BytesPerPhase;
      const uint8_t byte = weights_[cell_offset + fractal * kQ4FractalBytes + phase4_index];
      const int nibble = (byte >> ((flat % kWeightsPerByte) * kWeightBits)) & kWeightMask;
      const int value = nibble < kWeightSignBit ? nibble : nibble - kWeightValueCount;
      output[k] = Fp32ToFp16Bits(static_cast<float>(value) * scale);
    }
  }
  return true;
}

}  // namespace mslite_llm
