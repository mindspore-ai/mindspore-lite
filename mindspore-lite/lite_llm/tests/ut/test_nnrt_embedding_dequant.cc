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
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "backend/nnrt/nnrt_embedding.h"
#include "backend/nnrt/nnrt_config.h"
#include "backend/nnrt/nnrt_wrapper.h"
#include "include/securec.h"

namespace mslite {
namespace backend {
namespace nnrt {
namespace {

NnrtConfig EmbeddingConfig(bool quantized, bool separate_scales) {
  NnrtConfig config;
  constexpr int kVocabSize = 128;
  config.vocab_size = kVocabSize;
  constexpr int kHiddenSize = 128;
  config.hidden_size = kHiddenSize;
  config.embedding_quant = quantized;
  config.embedding_format =
    separate_scales ? EmbeddingFormat::kS16S4 : (quantized ? EmbeddingFormat::kW4A16 : EmbeddingFormat::kFP16);
  config.architecture_name = "qwen3";
  constexpr int kLayerCount = 28;
  config.num_layers = kLayerCount;
  return config;
}

TEST(NnrtEmbedding, UploadsSharedInputsAndUsesTheirBuffersForLookup) {
  auto static_scale_config = EmbeddingConfig(true, true);
  static_scale_config.num_layers = 36;
  auto other_model_config = static_scale_config;
  other_model_config.architecture_name = "other";
  for (const auto &config : {EmbeddingConfig(false, false), EmbeddingConfig(true, false), EmbeddingConfig(true, true),
                             static_scale_config, other_model_config}) {
    NnrtEmbedding embedding;
    ASSERT_TRUE(embedding.Configure(config));
    std::vector<uint8_t> source(
      config.embedding_format == EmbeddingFormat::kS16S4 ? 8448 : (config.embedding_quant ? 9216 : 32768), 0);
    ASSERT_TRUE(embedding.Load([&source](const std::string &, std::vector<uint8_t> *bytes) {
      *bytes = source;
      return true;
    }));
    EXPECT_EQ(embedding.InputCount(), mslite_llm::IsS16S4Embedding(config.embedding_format) ? 2 : 1);
    std::vector<std::vector<uint8_t>> buffers(embedding.InputCount());
    std::vector<NN_Tensor *> inputs(6 + embedding.InputCount());
    auto create = [&buffers, &config](size_t index, const std::vector<int32_t> &shape, int32_t dtype, size_t bytes) {
      EXPECT_EQ(dtype, !config.embedding_quant ? kOhNnFloat16 : (buffers.size() == 2 ? kOhNnInt8 : kOhNnUint8));
      const std::vector<int32_t> expected =
        buffers.size() == 2 ? (index == 6 ? std::vector<int32_t>{128, 64} : std::vector<int32_t>{1, 1, 128, 2})
                            : std::vector<int32_t>{config.embedding_quant ? 9216 : 16384};
      EXPECT_EQ(shape, expected);
      buffers[index - 6].resize(bytes);
      return reinterpret_cast<NN_Tensor *>(&buffers[index - 6]);
    };
    auto get_buffer = [](NN_Tensor *tensor, size_t size) -> uint8_t * {
      auto *buffer = reinterpret_cast<std::vector<uint8_t> *>(tensor);
      EXPECT_EQ(buffer->size(), size);
      return buffer->size() == size ? buffer->data() : nullptr;
    };
    ASSERT_TRUE(embedding.CreateInputs(create, get_buffer, &inputs));
    std::vector<uint16_t> output(128, 0xffff);
    ASSERT_TRUE(embedding.Row(0, output.data()));
    EXPECT_EQ(output, std::vector<uint16_t>(128, 0));
    // Mutate the uploaded source to prove lookup no longer reads the temporary copy.
    if (!config.embedding_quant) {
      buffers[0][1] = 0x3c;
    } else {
      buffers[0][0] = 1;
      if (buffers.size() == 2) {
        const bool static128 = config.architecture_name == "qwen3" && config.num_layers == 36;
        const uint16_t scale = static128 ? 0x2000 : 0x1400;  // FP16 1/128 or 1/1024
        ASSERT_EQ(memcpy_s(buffers[1].data(), buffers[1].size(), &scale, sizeof(scale)), EOK);
      } else {
        buffers[0][8193] = 0x3c;  // first fp16 scale = 1
      }
    }
    ASSERT_TRUE(embedding.Row(0, output.data()));
    EXPECT_EQ(output[0], 0x3c00);
    EXPECT_FALSE(embedding.Row(-1, output.data()));
    EXPECT_FALSE(embedding.Row(128, output.data()));
  }
}

TEST(NnrtEmbedding, RejectsInvalidDimensionsAndTruncatedAssets) {
  NnrtEmbedding embedding;
  EXPECT_FALSE(embedding.Configure(NnrtConfig{}));
  ASSERT_TRUE(embedding.Configure(EmbeddingConfig(true, true)));
  EXPECT_FALSE(embedding.Load([](const std::string &, std::vector<uint8_t> *bytes) {
    bytes->resize(8192);
    return true;
  }));
}

TEST(NnrtEmbedding, CopiesUploadAcrossChunkBoundaries) {
  auto config = EmbeddingConfig(false, false);
  config.vocab_size = 4097;
  config.hidden_size = 1024;
  NnrtEmbedding embedding;
  ASSERT_TRUE(embedding.Configure(config));
  std::vector<uint8_t> source(static_cast<size_t>(config.vocab_size) * config.hidden_size * sizeof(uint16_t));
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = static_cast<uint8_t>(i * 7 + 3);
  }
  ASSERT_TRUE(embedding.Load([&source](const std::string &, std::vector<uint8_t> *bytes) {
    *bytes = source;
    return true;
  }));
  std::vector<uint8_t> buffer;
  auto create = [&buffer](size_t, const std::vector<int32_t> &, int32_t, size_t bytes) {
    buffer.resize(bytes);
    return reinterpret_cast<NN_Tensor *>(&buffer);
  };
  auto get_buffer = [&buffer](NN_Tensor *, size_t size) -> uint8_t * {
    EXPECT_EQ(buffer.size(), size);
    return buffer.size() == size ? buffer.data() : nullptr;
  };
  std::vector<NN_Tensor *> inputs(7);
  ASSERT_TRUE(embedding.CreateInputs(create, get_buffer, &inputs));
  EXPECT_EQ(buffer, source);
}

TEST(NnrtEmbedding, RejectsUnsupportedLayoutsAndStorageOverflow) {
  NnrtEmbedding embedding;
  auto fp16_config = EmbeddingConfig(false, false);
  fp16_config.embedding_quant = true;
  EXPECT_FALSE(embedding.Configure(fp16_config));
  fp16_config = EmbeddingConfig(false, false);
  fp16_config.embedding_format = EmbeddingFormat::kW4A16;
  EXPECT_FALSE(embedding.Configure(fp16_config));
  auto config = EmbeddingConfig(true, false);
  config.vocab_size = 17;
  EXPECT_FALSE(embedding.Configure(config));
  config = EmbeddingConfig(true, false);
  config.hidden_size = 31;
  EXPECT_FALSE(embedding.Configure(config));
  config = EmbeddingConfig(true, true);
  config.hidden_size = 64;
  EXPECT_FALSE(embedding.Configure(config));
  config = EmbeddingConfig(false, true);
  EXPECT_FALSE(embedding.Configure(config));
  config = EmbeddingConfig(true, false);
  config.embedding_format = EmbeddingFormat::kUnknown;
  EXPECT_FALSE(embedding.Configure(config));
  for (const auto &base : {EmbeddingConfig(false, false), EmbeddingConfig(true, false), EmbeddingConfig(true, true)}) {
    config = base;
    config.vocab_size = std::numeric_limits<int32_t>::max() - 127;
    EXPECT_FALSE(embedding.Configure(config));
  }
}

TEST(NnrtEmbedding, KeepsCreatedInputsVisibleWhenUploadFails) {
  NnrtEmbedding embedding;
  ASSERT_TRUE(embedding.Configure(EmbeddingConfig(true, true)));
  ASSERT_TRUE(embedding.Load([](const std::string &, std::vector<uint8_t> *bytes) {
    bytes->resize(8448);
    return true;
  }));
  std::vector<NN_Tensor *> inputs(8);
  uint8_t handles[2] = {};
  auto create = [&handles](size_t index, const std::vector<int32_t> &, int32_t, size_t) {
    return reinterpret_cast<NN_Tensor *>(&handles[index - 6]);
  };
  std::vector<uint8_t> buffer(8192);
  auto get_buffer = [&handles, &buffer](const NN_Tensor *tensor, size_t) -> uint8_t * {
    return tensor == reinterpret_cast<NN_Tensor *>(&handles[1]) ? nullptr : buffer.data();
  };
  EXPECT_FALSE(embedding.CreateInputs(create, get_buffer, &inputs));
  EXPECT_EQ(inputs[6], reinterpret_cast<NN_Tensor *>(&handles[0]));
  EXPECT_EQ(inputs[7], reinterpret_cast<NN_Tensor *>(&handles[1]));
}

constexpr int kRowsPerBlock = 64;
constexpr int kHiddenPerBlock = 1024;
constexpr int kWeightsPerGroup = 32;

int QuantValue(int row, int k) {
  constexpr int kRowPatternMultiplier = 5;
  constexpr int kColumnPatternMultiplier = 3;
  constexpr int kQuantValueCount = 16;
  constexpr int kQuantZeroPoint = 8;
  const int pattern = row * kRowPatternMultiplier + k * kColumnPatternMultiplier + k / kWeightsPerGroup +
                      row / kRowsPerBlock + k / kHiddenPerBlock;
  return pattern % kQuantValueCount - kQuantZeroPoint;
}
int ScaleExponent(int row, int group) {
  constexpr int kRowExponentMultiplier = 3;
  constexpr int kExponentCount = 4;
  constexpr int kExponentOffset = 2;
  const int pattern = row * kRowExponentMultiplier + group + row / kRowsPerBlock + group / kWeightsPerGroup;
  return pattern % kExponentCount - kExponentOffset;
}
bool NegativeScale(int row, int group) {
  constexpr int kScaleSignPeriod = 2;
  return (row + group + row / kRowsPerBlock + group / kWeightsPerGroup) % kScaleSignPeriod != 0;
}

// All fixture scales are signed powers of two, exactly representable in fp16.
uint16_t ScaleBits(int row, int group) {
  constexpr int kFp16ExponentBias = 15;
  constexpr int kFp16FractionBits = 10;
  return static_cast<uint16_t>(((kFp16ExponentBias + ScaleExponent(row, group)) << kFp16FractionBits) |
                               (NegativeScale(row, group) ? 0x8000 : 0));
}

// Scalar oracle: encode the exact dyadic product using known integer fp16
// encodings, without the decoder's indexing or either runtime fp16 converter.
uint16_t ExpectedBits(int row, int k) {
  constexpr uint16_t kIntegerBits[] = {0, 0x3c00, 0x4000, 0x4200, 0x4400, 0x4500, 0x4600, 0x4700, 0x4800};
  constexpr int kFp16ExponentUnit = 1024;
  const int q = QuantValue(row, k);
  const int magnitude = q < 0 ? -q : q;
  const int group = k / kWeightsPerGroup;
  const uint16_t sign = ((q < 0) != NegativeScale(row, group)) ? 0x8000 : 0;
  const int scaled = magnitude == 0 ? 0 : kIntegerBits[magnitude] + ScaleExponent(row, group) * kFp16ExponentUnit;
  return static_cast<uint16_t>(sign | scaled);
}

// Serialize a 16x16 tile in physical phase4 order, independently of the
// decoder's random-access offset expressions.
void AppendTile(int row_base, int k_base, std::vector<uint8_t> *blob) {
  constexpr int kRowsPerPhase = 4;
  for (int row_in_phase = 0; row_in_phase < kRowsPerPhase; ++row_in_phase) {
    constexpr int kPairsPerTileRow = 8;
    for (int pair = 0; pair < kPairsPerTileRow; ++pair) {
      constexpr int kPhaseCount = 4;
      for (int phase = 0; phase < kPhaseCount; ++phase) {
        const int row = row_base + phase * kRowsPerPhase + row_in_phase;
        constexpr int kWeightsPerByte = 2;
        constexpr int kBitsPerWeight = 4;
        constexpr int kMask = (1 << kBitsPerWeight) - 1;
        const int k = k_base + pair * kWeightsPerByte;
        const int low = QuantValue(row, k) & kMask;
        const int high = QuantValue(row, k + 1) & kMask;
        blob->push_back(static_cast<uint8_t>(low | (high << kBitsPerWeight)));
      }
    }
  }
}

// Traverse compact physical axes [nt, ks, k16, n16], then [nt, ks, row, g32].
// Terminal cells retain only complete logical n16/g32 groups, never padding.
std::vector<uint8_t> MakeNzfBlob(int rows, int hidden) {
  constexpr int kBytesPerGroup = 18;
  constexpr int kTileSize = 16;
  std::vector<uint8_t> blob;
  blob.reserve(static_cast<size_t>(rows) * (hidden / kWeightsPerGroup) * kBytesPerGroup);
  for (int n0 = 0; n0 < rows; n0 += kRowsPerBlock) {
    for (int k0 = 0; k0 < hidden; k0 += kHiddenPerBlock) {
      for (int k = k0; k < std::min(k0 + kHiddenPerBlock, hidden); k += kTileSize) {
        for (int n = n0; n < std::min(n0 + kRowsPerBlock, rows); n += kTileSize) {
          AppendTile(n, k, &blob);
        }
      }
    }
  }
  for (int n0 = 0; n0 < rows; n0 += kRowsPerBlock) {
    for (int k0 = 0; k0 < hidden; k0 += kHiddenPerBlock) {
      for (int row = n0; row < std::min(n0 + kRowsPerBlock, rows); ++row) {
        for (int k = k0; k < std::min(k0 + kHiddenPerBlock, hidden); k += kWeightsPerGroup) {
          const uint16_t bits = ScaleBits(row, k / kWeightsPerGroup);
          constexpr uint16_t kByteMask = 0xff;
          blob.push_back(static_cast<uint8_t>(bits & kByteMask));
          blob.push_back(static_cast<uint8_t>(bits >> std::numeric_limits<uint8_t>::digits));
        }
      }
    }
  }
  return blob;
}

TEST(NnrtEmbeddingDequant, SizesExcludePaddingAndSeparateScales) {
  const Q4EmbeddingShape shapes[] = {{16, 32}, {64, 1024}, {80, 1056}, {144, 2080}};
  for (const auto &item : shapes) {
    SCOPED_TRACE(::testing::Message() << item.rows << "x" << item.hidden);
    size_t packed = 0;
    size_t total = 0;
    ASSERT_TRUE(Q4NzfEmbeddingSize(item.rows, item.hidden, &packed, &total));
    EXPECT_EQ(packed, static_cast<size_t>(item.rows) * item.hidden / 2);
    EXPECT_EQ(total, static_cast<size_t>(item.rows) * (item.hidden / 32) * 18);
  }
}

TEST(NnrtEmbeddingDequant, DecodesSignedNibblesAndPerRowGroupScalesAcrossTiles) {
  const Q4EmbeddingShape shapes[] = {{80, 1056}, {112, 1152}, {144, 2080}};
  for (const auto shape : shapes) {
    SCOPED_TRACE(::testing::Message() << shape.rows << "x" << shape.hidden);
    const auto blob = MakeNzfBlob(shape.rows, shape.hidden);
    ASSERT_EQ(blob.size(), static_cast<size_t>(shape.rows) * (shape.hidden / 32) * 18);
    // Full rows include every g32 boundary, K1024 and the final compact group.
    // Rows straddle n16 sub-tiles and N64, including both logical edge rows.
    for (int row : {0, 1, 15, 16, 31, 32, 47, 48, 63, 64, shape.rows - 1}) {
      SCOPED_TRACE(row);
      std::vector<uint16_t> output(shape.hidden + 2, 0x7bff);
      ASSERT_TRUE(DequantizeEmbeddingRow(blob.data(), blob.size(), shape, row, output.data() + 1));
      EXPECT_EQ(output.front(), 0x7bff);
      EXPECT_EQ(output.back(), 0x7bff);
      for (int k = 0; k < shape.hidden; ++k) {
        ASSERT_EQ(output[k + 1], ExpectedBits(row, k)) << "column " << k;
      }
    }
  }
}

TEST(NnrtEmbeddingDequant, DecodesIndependentPhaseInterleavedWireBytes) {
  // A complete 16x16 tile begins with four interleaved rows 0, 4, 8, 12.
  // Distinct signed nibbles make the old adjacent-byte indexing fail.
  std::vector<uint8_t> blob(16 * 18, 0);
  const uint8_t wire[] = {0x21, 0x43, 0x65, 0x87, 0xa9, 0xcb, 0xed, 0x0f};
  for (size_t i = 0; i < sizeof(wire); ++i) {
    blob[i] = wire[i];
  }
  const uint16_t expected[][4] = {
    {0x3c00, 0x4000, 0xc700, 0xc600},  // 1, 2, -7, -6
    {0x4200, 0x4400, 0xc500, 0xc400},  // 3, 4, -5, -4
    {0x4500, 0x4600, 0xc200, 0xc000},  // 5, 6, -3, -2
    {0x4700, 0xc800, 0xbc00, 0x0000},  // 7, -8, -1, 0
  };
  for (int phase = 0; phase < 4; ++phase) {
    const int row = phase * 4;
    blob[256 + row * 2 + 1] = 0x3c;  // g32 scale = fp16 1.
    uint16_t output[32] = {};
    ASSERT_TRUE(DequantizeEmbeddingRow(blob.data(), blob.size(), {16, 32}, row, output));
    for (int k = 0; k < 32; ++k) {
      EXPECT_EQ(output[k], k < 4 ? expected[phase][k] : 0) << "row " << row << ", column " << k;
    }
  }
}

TEST(NnrtEmbeddingDequant, RoundsProductsToFp16InLastCompactGroup) {
  // Last row/group of the minimal compact cell: scale 0x3555, q=7.
  // Exact product rounds from 2.332763671875 to fp16 0x40aa (ties to even).
  std::vector<uint8_t> blob(16 * 18, 0x77);
  blob[286] = 0x55;
  blob[287] = 0x35;
  uint16_t output[32] = {};
  ASSERT_TRUE(DequantizeEmbeddingRow(blob.data(), blob.size(), {16, 32}, 15, output));
  for (uint16_t value : output) {
    EXPECT_EQ(value, 0x40aa);
  }
}

TEST(NnrtEmbeddingDequant, ChecksSizeOverflowBeforeMultiplication) {
  constexpr int kRows = std::numeric_limits<int>::max() / 16 * 16;
  constexpr int kHidden = std::numeric_limits<int>::max() / 32 * 32;
  constexpr uint64_t kBytes = static_cast<uint64_t>(kRows) * (kHidden / 32) * 18;
  size_t packed = 123;
  size_t total = 456;
  const bool fits = kBytes <= std::numeric_limits<size_t>::max();
  EXPECT_EQ(Q4NzfEmbeddingSize(kRows, kHidden, &packed, &total), fits);
  EXPECT_EQ(packed, fits ? static_cast<size_t>(kBytes / 18 * 16) : 123);
  EXPECT_EQ(total, fits ? static_cast<size_t>(kBytes) : 456);
}

TEST(NnrtEmbeddingDequant, RejectsInvalidDimensionsAndNullSizeOutputs) {
  size_t packed = 123;
  size_t total = 456;
  const std::pair<int, int> invalid_dims[] = {{0, 32},  {-1, 32}, {64, 0},  {64, -1},  {1, 32},
                                              {17, 32}, {64, 16}, {64, 33}, {65, 1057}};
  for (const auto &dims : invalid_dims) {
    SCOPED_TRACE(::testing::Message() << dims.first << "x" << dims.second);
    EXPECT_FALSE(Q4NzfEmbeddingSize(dims.first, dims.second, &packed, &total));
    EXPECT_EQ(packed, 123u);
    EXPECT_EQ(total, 456u);
    uint8_t blob = 0;
    uint16_t output = 0x7bff;
    EXPECT_FALSE(DequantizeEmbeddingRow(&blob, 1, {dims.first, dims.second}, 0, &output));
    EXPECT_EQ(output, 0x7bff);
  }
  EXPECT_FALSE(Q4NzfEmbeddingSize(64, 1024, nullptr, &total));
  EXPECT_FALSE(Q4NzfEmbeddingSize(64, 1024, &packed, nullptr));
}

TEST(NnrtEmbeddingDequant, RejectsInvalidRowsPointersAndNonExactBlobSizesWithoutWriting) {
  auto blob = MakeNzfBlob(80, 1056);
  blob.push_back(0);
  const size_t valid_size = blob.size() - 1;
  std::vector<uint16_t> output(1056, 0x7bff);
  const auto untouched = output;
  for (int row : {-1, 80, 81}) {
    EXPECT_FALSE(DequantizeEmbeddingRow(blob.data(), valid_size, {80, 1056}, row, output.data()));
    EXPECT_EQ(output, untouched);
  }
  for (size_t size : {size_t{0}, valid_size - 1, valid_size + 1, size_t{4 * 36864}}) {
    EXPECT_FALSE(DequantizeEmbeddingRow(blob.data(), size, {80, 1056}, 0, output.data()));
    EXPECT_EQ(output, untouched);
  }
  EXPECT_FALSE(DequantizeEmbeddingRow(nullptr, valid_size, {80, 1056}, 0, output.data()));
  EXPECT_EQ(output, untouched);
  EXPECT_FALSE(DequantizeEmbeddingRow(blob.data(), valid_size, {80, 1056}, 0, nullptr));
}

}  // namespace
}  // namespace nnrt
}  // namespace backend
}  // namespace mslite
