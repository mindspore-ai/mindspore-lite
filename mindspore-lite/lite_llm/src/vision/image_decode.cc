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
#include "vision/image_decode.h"

#include <dlfcn.h>
#include <zlib.h>
#include <multimedia/image_framework/image/image_source_native.h>
#include <multimedia/image_framework/image/pixelmap_native.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

#include "include/securec.h"

namespace mslite {
namespace vision {
namespace {
constexpr int kPngAverageFilterSamples = 2;
constexpr size_t kRgbChannels = 3;
constexpr size_t kRgbaChannels = 4;
constexpr int kBitsPerByte = 8;
constexpr size_t kPngSignatureSize = 8;
constexpr size_t kPngChunkTypeSize = 4;
constexpr size_t kPngChunkOverhead = 12;
constexpr size_t kPngBitDepthIndex = 8;
constexpr size_t kPngColorTypeIndex = 9;
constexpr uint8_t kPngGrayscaleAlpha = 4;
constexpr int kPngBitDepth16 = 16;
constexpr size_t kGrayAlphaChannels = 2;

bool Fail(std::string *error, const std::string &message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

// Qwen composites Pillow RGBA onto white, but discards alpha in LA/P images.
// Remove that alpha before ImageSource can premultiply and lose hidden RGB.
struct ImageDecodeInput {
  std::vector<uint8_t> storage;
  bool composite_alpha = true;
};

uint32_t ReadBigEndian(const uint8_t *p) {
  uint32_t value = 0;
  for (size_t byte = 0; byte < sizeof(value); ++byte) {
    value = (value << kBitsPerByte) | p[byte];
  }
  return value;
}

void AppendBigEndian(uint32_t value, std::vector<uint8_t> *out) {
  for (int shift = (sizeof(value) - 1) * kBitsPerByte; shift >= 0; shift -= kBitsPerByte) {
    out->push_back(static_cast<uint8_t>(value >> shift));
  }
}

struct PngChunk {
  size_t offset = 0;
  uint32_t length = 0;
};

bool IsChunk(const uint8_t *bytes, const PngChunk &chunk, const char *name) {
  return std::memcmp(bytes + chunk.offset + sizeof(uint32_t), name, kPngChunkTypeSize) == 0;
}

struct PngPass {
  size_t width = 0;
  size_t height = 0;
};

bool GetPngPasses(const uint8_t *header, std::vector<PngPass> *passes, size_t *size) {
  constexpr size_t kPngInterlaceIndex = 12;
  constexpr size_t kPngHeightOffset = sizeof(uint32_t);
  constexpr int kPngBitDepth8 = 8;
  const size_t width = ReadBigEndian(header);
  const size_t height = ReadBigEndian(header + kPngHeightOffset);
  const size_t bytes_per_pixel = (header[kPngColorTypeIndex] == kPngGrayscaleAlpha ? kGrayAlphaChannels : 1) *
                                 (header[kPngBitDepthIndex] / kBitsPerByte);
  if (width == 0 || height == 0 ||
      (header[kPngBitDepthIndex] != kPngBitDepth8 && header[kPngBitDepthIndex] != kPngBitDepth16) ||
      header[kPngInterlaceIndex] > 1) {
    return false;
  }
  constexpr std::array<size_t, 7> kX = {0, 4, 0, 2, 0, 1, 0};
  constexpr std::array<size_t, 7> kY = {0, 0, 4, 0, 2, 0, 1};
  constexpr std::array<size_t, 7> kDx = {8, 8, 4, 4, 2, 2, 1};
  constexpr std::array<size_t, 7> kDy = {8, 8, 8, 4, 4, 2, 2};
  const size_t count = header[kPngInterlaceIndex] == 0 ? 1 : 7;
  for (size_t i = 0; i < count; ++i) {
    const size_t w =
      header[kPngInterlaceIndex] == 0 ? width : (width > kX[i] ? (width - kX[i] + kDx[i] - 1) / kDx[i] : 0);
    const size_t h =
      header[kPngInterlaceIndex] == 0 ? height : (height > kY[i] ? (height - kY[i] + kDy[i] - 1) / kDy[i] : 0);
    if (w == 0 || h == 0) {
      continue;
    }
    const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max());
    if (w > (limit - 1) / bytes_per_pixel || h > (limit - *size) / (w * bytes_per_pixel + 1)) {
      return false;
    }
    *size += h * (w * bytes_per_pixel + 1);
    passes->push_back({w, h});
  }
  return true;
}

int PredictPngPixel(int left, int up, int upper_left) {
  const int p = left + up - upper_left;
  const int a = std::abs(p - left);
  const int b = std::abs(p - up);
  const int c = std::abs(p - upper_left);
  return a <= b && a <= c ? left : (b <= c ? up : upper_left);
}

bool UnfilterRow(uint8_t *row, const uint8_t *previous, size_t size, size_t bpp, uint8_t filter) {
  constexpr uint8_t kPngFilterSub = 1;
  constexpr uint8_t kPngFilterUp = 2;
  constexpr uint8_t kPngFilterAverage = 3;
  constexpr uint8_t kPngFilterPaeth = 4;
  if (filter > kPngFilterPaeth) {
    return false;
  }
  for (size_t x = 0; x < size; ++x) {
    const int left = x >= bpp ? row[x - bpp] : 0;
    const int up = previous != nullptr ? previous[x] : 0;
    const int upper_left = previous != nullptr && x >= bpp ? previous[x - bpp] : 0;
    int prediction = 0;
    switch (filter) {
      case kPngFilterSub:
        prediction = left;
        break;
      case kPngFilterUp:
        prediction = up;
        break;
      case kPngFilterAverage:
        prediction = (left + up) / kPngAverageFilterSamples;
        break;
      case kPngFilterPaeth:
        prediction = PredictPngPixel(left, up, upper_left);
        break;
      default:
        break;
    }
    row[x] = static_cast<uint8_t>(row[x] + prediction);
  }
  return true;
}

bool NormalizeGrayscale(const uint8_t *header, const std::vector<uint8_t> &compressed, std::vector<uint8_t> *output) {
  std::vector<PngPass> passes;
  size_t size = 0;
  if (!GetPngPasses(header, &passes, &size)) {
    return false;
  }
  std::vector<uint8_t> pixels(size);
  uLongf length = pixels.size();
  if (uncompress(pixels.data(), &length, compressed.data(), compressed.size()) != Z_OK || length != size) {
    return false;
  }
  const size_t bpp = (header[kPngColorTypeIndex] == kPngGrayscaleAlpha ? kGrayAlphaChannels : 1) *
                     (header[kPngBitDepthIndex] / kBitsPerByte);
  size_t offset = 0;
  for (const auto &pass : passes) {
    const size_t stride = pass.width * bpp + 1;
    // Unfilter a complete pass before changing alpha: later rows depend on
    // the original samples of the preceding row, including its alpha bytes.
    for (size_t y = 0; y < pass.height; ++y) {
      auto *row = pixels.data() + offset + y * stride;
      const auto *previous = y == 0 ? nullptr : row - stride + 1;
      if (!UnfilterRow(row + 1, previous, stride - 1, bpp, row[0])) {
        return false;
      }
    }
    for (size_t y = 0; y < pass.height; ++y) {
      auto *row = pixels.data() + offset + y * stride;
      row[0] = 0;
      for (size_t x = 0; x < pass.width; ++x) {
        auto *pixel = row + 1 + x * bpp;
        if (header[kPngColorTypeIndex] == kPngGrayscaleAlpha) {
          const size_t sample_bytes = bpp / kGrayAlphaChannels;
          std::fill_n(pixel + sample_bytes, sample_bytes, std::numeric_limits<uint8_t>::max());
        } else {
          // Pillow opens 16-bit gray as mode I. convert("RGB") clamps its
          // integer values to 255 instead of taking their high byte.
          const auto gray = static_cast<uint8_t>(std::min((unsigned{pixel[0]} << 8) | pixel[1], 255u));
          pixel[0] = gray;
          pixel[1] = gray;
        }
      }
    }
    offset += pass.height * stride;
  }
  length = compressBound(pixels.size());
  output->resize(length);
  if (compress2(output->data(), &length, pixels.data(), pixels.size(), Z_BEST_SPEED) != Z_OK) {
    return false;
  }
  output->resize(length);
  return true;
}

void AppendIdat(const std::vector<uint8_t> &data, std::vector<uint8_t> *out) {
  AppendBigEndian(static_cast<uint32_t>(data.size()), out);
  const size_t start = out->size();
  out->insert(out->end(), {'I', 'D', 'A', 'T'});
  out->insert(out->end(), data.begin(), data.end());
  AppendBigEndian(static_cast<uint32_t>(crc32(0, out->data() + start, data.size() + kPngChunkTypeSize)), out);
}

struct PngChunkInput {
  const uint8_t *bytes;
  size_t size;
  std::string *error;
};

bool ReadPngChunks(const PngChunkInput &input, std::vector<PngChunk> *chunks, std::vector<uint8_t> *idat,
                   bool *remove_transparency) {
  const auto *bytes = input.bytes;
  const auto size = input.size;
  auto *error = input.error;
  size_t offset = kPngSignatureSize;
  while (offset < size) {
    if (size - offset < kPngChunkOverhead) {
      return Fail(error, "truncated PNG chunk");
    }
    PngChunk chunk{offset, ReadBigEndian(bytes + offset)};
    if (chunk.length > size - offset - kPngChunkOverhead) {
      return Fail(error, "invalid PNG chunk length");
    }
    chunks->push_back(chunk);
    *remove_transparency |= IsChunk(bytes, chunk, "tRNS");
    if (idat != nullptr && IsChunk(bytes, chunk, "IDAT")) {
      idat->insert(idat->end(), bytes + offset + sizeof(uint32_t) + kPngChunkTypeSize,
                   bytes + offset + sizeof(uint32_t) + kPngChunkTypeSize + chunk.length);
    }
    offset += chunk.length + kPngChunkOverhead;
    if (IsChunk(bytes, chunk, "IEND")) {
      break;
    }
  }
  return true;
}

bool RebuildPng(const uint8_t *bytes, const std::vector<PngChunk> &chunks, const std::vector<uint8_t> &opaque,
                bool normalize_grayscale, ImageDecodeInput *input) {
  input->storage.assign(bytes, bytes + kPngSignatureSize);
  bool wrote_idat = false;
  for (const auto &chunk : chunks) {
    if (IsChunk(bytes, chunk, "tRNS")) {
      continue;
    }
    if (normalize_grayscale && IsChunk(bytes, chunk, "IDAT")) {
      if (!wrote_idat) {
        AppendIdat(opaque, &input->storage);
      }
      wrote_idat = true;
    } else {
      input->storage.insert(input->storage.end(), bytes + chunk.offset,
                            bytes + chunk.offset + chunk.length + kPngChunkOverhead);
    }
  }
  return true;
}

bool PreparePng(const uint8_t *bytes, size_t size, ImageDecodeInput *input, std::string *error) {
  constexpr size_t kPngHeaderSize = 13;
  constexpr uint8_t kPngRgba = 6;
  if (size < kPngSignatureSize + kPngChunkOverhead + kPngHeaderSize ||
      ReadBigEndian(bytes + kPngSignatureSize) != kPngHeaderSize ||
      std::memcmp(bytes + kPngSignatureSize + sizeof(uint32_t), "IHDR", kPngChunkTypeSize) != 0) {
    return Fail(error, "invalid PNG header");
  }
  const uint8_t *header = bytes + kPngSignatureSize + sizeof(uint32_t) + kPngChunkTypeSize;
  // Pillow exposes 16-bit grayscale-alpha PNGs as RGBA, not LA.
  input->composite_alpha =
    header[kPngColorTypeIndex] == kPngRgba ||
    (header[kPngColorTypeIndex] == kPngGrayscaleAlpha && header[kPngBitDepthIndex] == kPngBitDepth16);
  if (input->composite_alpha) {
    return true;
  }
  const bool normalize_grayscale = header[kPngColorTypeIndex] == kPngGrayscaleAlpha ||
                                   (header[kPngColorTypeIndex] == 0 && header[kPngBitDepthIndex] == kPngBitDepth16);
  std::vector<PngChunk> chunks;
  std::vector<uint8_t> idat;
  bool remove_transparency = false;
  if (!ReadPngChunks({bytes, size, error}, &chunks, normalize_grayscale ? &idat : nullptr, &remove_transparency)) {
    return false;
  }
  if (!normalize_grayscale && !remove_transparency) {
    return true;
  }
  std::vector<uint8_t> opaque;
  if (normalize_grayscale && !NormalizeGrayscale(header, idat, &opaque)) {
    return Fail(error, "cannot normalize grayscale PNG input");
  }
  return RebuildPng(bytes, chunks, opaque, normalize_grayscale, input);
}

bool PrepareGif(const uint8_t *bytes, size_t size, ImageDecodeInput *input, std::string *error) {
  constexpr size_t kGifHeaderSize = 13;
  constexpr size_t kGifPackedFieldIndex = 10;
  constexpr size_t kGifControlExtensionSize = 6;
  constexpr uint8_t kGifControlPayloadSize = 4;
  input->composite_alpha = false;
  if (size < kGifHeaderSize) {
    return Fail(error, "truncated GIF header");
  }
  size_t offset =
    kGifHeaderSize +
    ((bytes[kGifPackedFieldIndex] & 0x80) != 0 ? kRgbChannels * (size_t{2} << (bytes[kGifPackedFieldIndex] & 7)) : 0);
  while (offset < size) {
    const uint8_t marker = bytes[offset++];
    if (marker == 0x2c || marker == 0x3b) {
      return true;  // First frame or trailer.
    }
    if (marker != 0x21 || offset == size) {
      return Fail(error, "invalid GIF extension");
    }
    const uint8_t label = bytes[offset++];
    if (label == 0xf9 && size - offset >= kGifControlExtensionSize && bytes[offset] == kGifControlPayloadSize) {
      if (input->storage.empty()) {
        input->storage.assign(bytes, bytes + size);
      }
      input->storage[offset + 1] &= ~uint8_t{1};
    }
    while (offset < size) {
      const size_t length = bytes[offset++];
      if (length == 0) {
        break;
      }
      if (length > size - offset) {
        return Fail(error, "truncated GIF extension");
      }
      offset += length;
    }
  }
  return Fail(error, "truncated GIF image");
}

bool PrepareImageDecodeInput(const uint8_t *bytes, size_t size, ImageDecodeInput *input, std::string *error) {
  constexpr size_t kGifSignatureSize = 6;
  constexpr uint8_t kPng[] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (size >= sizeof(kPng) && std::memcmp(bytes, kPng, sizeof(kPng)) == 0) {
    return PreparePng(bytes, size, input, error);
  }
  if (size >= kGifSignatureSize &&
      (std::memcmp(bytes, "GIF87a", kGifSignatureSize) == 0 || std::memcmp(bytes, "GIF89a", kGifSignatureSize) == 0)) {
    return PrepareGif(bytes, size, input, error);
  }
  return true;
}

bool CheckImageStatus(Image_ErrorCode status, const char *operation, std::string *error) {
  return status == IMAGE_SUCCESS || Fail(error, std::string(operation) + " failed: " + std::to_string(status));
}

template <typename T>
bool LoadSymbol(void *library, const char *name, T *function, std::string *error) {
  dlerror();
  void *symbol = dlsym(library, name);
  // POSIX dlsym returns function addresses as void pointers.
  static_assert(sizeof(*function) == sizeof(symbol), "incompatible function pointer size");
  const char *message = dlerror();
  return (message == nullptr && memcpy_s(function, sizeof(T), &symbol, sizeof(T)) == EOK && *function != nullptr) ||
         Fail(error, std::string("dlsym ") + name + ": " + (message != nullptr ? message : "missing symbol"));
}

// Public C entry points, resolved without link-time references. The decoded
// alpha-mode query requires API 20; GetAlphaType reads a different field.
struct ImageSourceApi {
  decltype(&OH_ImageSourceNative_CreateFromData) create_source = nullptr;
  decltype(&OH_DecodingOptions_Create) create_options = nullptr;
  decltype(&OH_DecodingOptions_SetPixelFormat) set_format = nullptr;
  decltype(&OH_DecodingOptions_SetDesiredDynamicRange) set_dynamic_range = nullptr;
  decltype(&OH_ImageSourceNative_CreatePixelmap) decode = nullptr;
  decltype(&OH_PixelmapImageInfo_Create) create_info = nullptr;
  decltype(&OH_PixelmapNative_GetImageInfo) get_info = nullptr;
  decltype(&OH_PixelmapImageInfo_GetWidth) get_width = nullptr;
  decltype(&OH_PixelmapImageInfo_GetHeight) get_height = nullptr;
  decltype(&OH_PixelmapImageInfo_GetPixelFormat) get_format = nullptr;
  decltype(&OH_PixelmapImageInfo_GetAlphaMode) get_alpha_mode = nullptr;
  decltype(&OH_PixelmapNative_ReadPixels) read_pixels = nullptr;
  decltype(&OH_PixelmapImageInfo_Release) release_info = nullptr;
  decltype(&OH_PixelmapNative_Destroy) destroy_pixels = nullptr;
  decltype(&OH_DecodingOptions_Release) release_options = nullptr;
  decltype(&OH_ImageSourceNative_Release) release_source = nullptr;
  std::string error;

  ImageSourceApi() {
    image_library_ = dlopen("libimage_source.so", RTLD_NOW | RTLD_LOCAL);
    if (image_library_ == nullptr) {
      error = std::string("dlopen libimage_source.so: ") + dlerror();
      return;
    }
    pixel_library_ = dlopen("libpixelmap.so", RTLD_NOW | RTLD_LOCAL);
    if (pixel_library_ == nullptr) {
      error = std::string("dlopen libpixelmap.so: ") + dlerror();
      return;
    }
    LoadFunctions();
  }

  // Keep system framework/worker state alive until process exit, including
  // partial initialization. Unloading these modules can race that state.
  ~ImageSourceApi() = default;
  ImageSourceApi(const ImageSourceApi &) = delete;
  ImageSourceApi &operator=(const ImageSourceApi &) = delete;

 private:
  void LoadFunctions() {
    // Short-circuit on the first missing symbol, preserving its error.
    if (!LoadSymbol(image_library_, "OH_ImageSourceNative_CreateFromData", &create_source, &error) ||
        !LoadSymbol(image_library_, "OH_DecodingOptions_Create", &create_options, &error) ||
        !LoadSymbol(image_library_, "OH_DecodingOptions_SetPixelFormat", &set_format, &error) ||
        !LoadSymbol(image_library_, "OH_DecodingOptions_SetDesiredDynamicRange", &set_dynamic_range, &error) ||
        !LoadSymbol(image_library_, "OH_ImageSourceNative_CreatePixelmap", &decode, &error) ||
        !LoadSymbol(pixel_library_, "OH_PixelmapImageInfo_Create", &create_info, &error) ||
        !LoadSymbol(pixel_library_, "OH_PixelmapNative_GetImageInfo", &get_info, &error) ||
        !LoadSymbol(pixel_library_, "OH_PixelmapImageInfo_GetWidth", &get_width, &error) ||
        !LoadSymbol(pixel_library_, "OH_PixelmapImageInfo_GetHeight", &get_height, &error) ||
        !LoadSymbol(pixel_library_, "OH_PixelmapImageInfo_GetPixelFormat", &get_format, &error) ||
        !LoadSymbol(pixel_library_, "OH_PixelmapImageInfo_GetAlphaMode", &get_alpha_mode, &error) ||
        !LoadSymbol(pixel_library_, "OH_PixelmapNative_ReadPixels", &read_pixels, &error) ||
        !LoadSymbol(pixel_library_, "OH_PixelmapImageInfo_Release", &release_info, &error) ||
        !LoadSymbol(pixel_library_, "OH_PixelmapNative_Destroy", &destroy_pixels, &error) ||
        !LoadSymbol(image_library_, "OH_DecodingOptions_Release", &release_options, &error) ||
        !LoadSymbol(image_library_, "OH_ImageSourceNative_Release", &release_source, &error)) {
      return;
    }
  }

  void *image_library_ = nullptr;
  void *pixel_library_ = nullptr;
};

struct ImageResources {
  explicit ImageResources(const ImageSourceApi &functions) : api(functions) {}
  ~ImageResources() {
    if (info != nullptr) {
      api.release_info(info);
    }
    if (pixels != nullptr) {
      api.destroy_pixels(&pixels);
    }
    if (options != nullptr) {
      api.release_options(options);
    }
    if (source != nullptr) {
      api.release_source(source);
    }
  }
  ImageResources(const ImageResources &) = delete;
  ImageResources &operator=(const ImageResources &) = delete;

  const ImageSourceApi &api;
  OH_ImageSourceNative *source = nullptr;
  OH_DecodingOptions *options = nullptr;
  OH_PixelmapNative *pixels = nullptr;
  OH_Pixelmap_ImageInfo *info = nullptr;
};

bool CreatePixelmap(const void *bytes, size_t size, ImageResources *image, std::string *error) {
  const auto &api = image->api;
  // ImageSource does not rotate unless requested in the decoding options.
  // Request an explicit 8-bit format rather than a device-dependent default.
  return CheckImageStatus(api.create_source(static_cast<uint8_t *>(const_cast<void *>(bytes)), size, &image->source),
                          "create image source", error) &&
         CheckImageStatus(api.create_options(&image->options), "create decoding options", error) &&
         CheckImageStatus(api.set_format(image->options, PIXEL_FORMAT_RGBA_8888), "set RGBA format", error) &&
         CheckImageStatus(api.set_dynamic_range(image->options, IMAGE_DYNAMIC_RANGE_SDR), "set SDR range", error) &&
         CheckImageStatus(api.decode(image->source, image->options, &image->pixels), "decode image", error) &&
         CheckImageStatus(api.create_info(&image->info), "create image info", error) &&
         CheckImageStatus(api.get_info(image->pixels, image->info), "get image info", error);
}

struct RgbaImage {
  uint32_t width = 0;
  uint32_t height = 0;
  int32_t alpha_type = PIXELMAP_ALPHA_TYPE_UNKNOWN;
  std::vector<uint8_t> bytes;
};

bool ReadRgba(const ImageResources &image, RgbaImage *rgba, std::string *error) {
  uint32_t image_width = 0;
  uint32_t image_height = 0;
  int32_t format = PIXEL_FORMAT_UNKNOWN;
  const auto &api = image.api;
  if (!CheckImageStatus(api.get_width(image.info, &image_width), "get image width", error) ||
      !CheckImageStatus(api.get_height(image.info, &image_height), "get image height", error) ||
      !CheckImageStatus(api.get_format(image.info, &format), "get pixel format", error) ||
      !CheckImageStatus(api.get_alpha_mode(image.info, &rgba->alpha_type), "get alpha mode", error)) {
    return false;
  }
  const auto max_dimension = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  if (image_width == 0 || image_height == 0 || image_width > max_dimension || image_height > max_dimension ||
      static_cast<size_t>(image_width) > std::numeric_limits<size_t>::max() / kRgbaChannels / image_height ||
      format != PIXEL_FORMAT_RGBA_8888) {
    return Fail(error, "invalid decoded RGB image");
  }
  const size_t expected_size = static_cast<size_t>(image_width) * image_height * kRgbaChannels;
  std::vector<uint8_t> decoded(expected_size);
  size_t buffer_size = decoded.size();
  // ReadPixels copies to a packed CPU buffer, including when the underlying
  // PixelMap uses a padded row stride or DMA allocation.
  if (!CheckImageStatus(api.read_pixels(image.pixels, decoded.data(), &buffer_size), "read RGBA pixels", error)) {
    return false;
  }
  if (buffer_size != expected_size) {
    return Fail(error, "unexpected packed RGBA buffer size");
  }
  rgba->width = image_width;
  rgba->height = image_height;
  rgba->bytes = std::move(decoded);
  return true;
}

bool ConvertRgb(const RgbaImage &rgba, bool composite_alpha, std::vector<uint8_t> *rgb, std::string *error) {
  constexpr uint32_t kOpaqueAlpha = 255;
  if (rgba.alpha_type != PIXELMAP_ALPHA_TYPE_OPAQUE && rgba.alpha_type != PIXELMAP_ALPHA_TYPE_PREMULTIPLIED &&
      rgba.alpha_type != PIXELMAP_ALPHA_TYPE_UNPREMULTIPLIED) {
    return Fail(error, "unsupported PixelMap alpha type: " + std::to_string(rgba.alpha_type));
  }
  std::vector<uint8_t> result(rgba.bytes.size() / kRgbaChannels * kRgbChannels);
  for (size_t i = 0; i < result.size() / kRgbChannels; ++i) {
    const uint32_t alpha = rgba.bytes[i * kRgbaChannels + kRgbChannels];
    if (!composite_alpha && alpha != kOpaqueAlpha) {
      return Fail(error, "unexpected alpha after input preparation");
    }
    for (size_t c = 0; c < kRgbChannels; ++c) {
      const uint32_t color = rgba.bytes[i * kRgbaChannels + c];
      const uint32_t value =
        rgba.alpha_type == PIXELMAP_ALPHA_TYPE_PREMULTIPLIED
          ? color + kOpaqueAlpha - alpha
          : (color * alpha + kOpaqueAlpha * (kOpaqueAlpha - alpha) + kOpaqueAlpha / 2) / kOpaqueAlpha;
      result[i * kRgbChannels + c] = static_cast<uint8_t>(std::min(value, kOpaqueAlpha));
    }
  }
  *rgb = std::move(result);
  return true;
}

bool DecodeRgba(const void *bytes, size_t size, ImageResources *image, RgbaImage *rgba, std::string *error) {
  return CreatePixelmap(bytes, size, image, error) && ReadRgba(*image, rgba, error);
}
}  // namespace

bool DecodeImageRgb(const void *bytes, size_t size, DecodedRgbImage *decoded, std::string *error) {
  if (bytes == nullptr || size == 0 || size > static_cast<size_t>(std::numeric_limits<int>::max()) ||
      decoded == nullptr) {
    return Fail(error, "invalid image decode argument");
  }
  static const ImageSourceApi api;
  if (!api.error.empty()) {
    return Fail(error, api.error);
  }
  ImageDecodeInput input;
  if (!PrepareImageDecodeInput(static_cast<const uint8_t *>(bytes), size, &input, error)) {
    return false;
  }
  if (!input.storage.empty()) {
    bytes = input.storage.data();
    size = input.storage.size();
  }
  ImageResources image(api);
  RgbaImage rgba;
  if (!DecodeRgba(bytes, size, &image, &rgba, error) ||
      !ConvertRgb(rgba, input.composite_alpha, &decoded->pixels, error)) {
    return false;
  }
  decoded->height = static_cast<int32_t>(rgba.height);
  decoded->width = static_cast<int32_t>(rgba.width);
  return true;
}

bool LoadImageFileRgb(const char *path, std::vector<uint8_t> *rgb, int32_t *height, int32_t *width,
                      std::string *error) {
  if (path == nullptr || rgb == nullptr || height == nullptr || width == nullptr) {
    return Fail(error, "null argument");
  }
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file.is_open()) {
    return Fail(error, "cannot open image file");
  }
  const auto size = file.tellg();
  if (size <= 0 || size > std::numeric_limits<int>::max()) {
    return Fail(error, "invalid image file size");
  }
  std::vector<char> encoded(static_cast<size_t>(size));
  file.seekg(0);
  if (!file.read(encoded.data(), static_cast<std::streamsize>(encoded.size()))) {
    return Fail(error, "cannot read image file");
  }
  DecodedRgbImage decoded;
  if (!DecodeImageRgb(encoded.data(), encoded.size(), &decoded, error)) {
    return false;
  }
  *rgb = std::move(decoded.pixels);
  *height = decoded.height;
  *width = decoded.width;
  return true;
}
}  // namespace vision
}  // namespace mslite
