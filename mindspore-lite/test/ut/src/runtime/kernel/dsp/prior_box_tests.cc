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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "nnacl_c/prior_box_parameter.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr int kFmapH = 4;
constexpr int kFmapW = 6;
constexpr int kImageH = 150;
constexpr int kImageW = 100;
constexpr int kFeatureMapChannels = 8;
constexpr int kImageChannels = 3;
// The steps a case takes straight from the parameter; a case that leaves them
// zero gets them derived from the image, which is the other path the operator
// offers.
constexpr float kStepH = 8.0f;
constexpr float kStepW = 16.0f;
constexpr float kOffset = 0.5f;
constexpr float kVarXy = 0.1f;
constexpr float kVarWh = 0.2f;
constexpr float kVariances[COMM_SHAPE_SIZE] = {kVarXy, kVarXy, kVarWh, kVarWh};
// A box carries four coordinates, and the output carries a second block of four
// variances behind the coordinates.
constexpr int64_t kBoxCoordinateCount = 4;
constexpr int64_t kOutputBlockCount = 2;
// A ratio that builds a pair of mirrored boxes with its flip, and the square
// ratio a parameter may list on purpose: the operator has to emit the square
// box once and not twice.
constexpr float kRatioWide = 2.0f;
constexpr float kRatioTall = 3.0f;
constexpr float kRatioSquare = 1.0f;
constexpr float kRatioSameTolerance = 1e-6f;
constexpr float kErrBound = 1e-4f;

struct PriorBoxCase {
  int fmap_h{kFmapH};
  int fmap_w{kFmapW};
  std::vector<int> min_sizes{10, 20};
  std::vector<int> max_sizes{30, 40};
  std::vector<float> aspect_ratios{kRatioWide};
  bool flip{true};
  bool clip{false};
  float offset{kOffset};
  float step_h{kStepH};
  float step_w{kStepW};
  int image_size_h{kImageH};
  int image_size_w{kImageW};
  // Overrides the NHWC shape the feature map is built with; an empty vector
  // keeps the one the geometry above describes.
  std::vector<int> feature_map_shape;
  // Overrides the NHWC shape the image is built with, so a rank the operator
  // does not read can be handed to it.
  std::vector<int> image_shape;
};

std::vector<int> FeatureMapShape(const PriorBoxCase &config) {
  if (!config.feature_map_shape.empty()) {
    return config.feature_map_shape;
  }
  return {1, config.fmap_h, config.fmap_w, kFeatureMapChannels};
}

std::vector<int> ImageShape(const PriorBoxCase &config) {
  if (!config.image_shape.empty()) {
    return config.image_shape;
  }
  return {1, kImageH, kImageW, kImageChannels};
}

// The step the device gets: the one the parameter carries, or the image divided
// by the feature map when the parameter leaves it zero.
float EffectiveStep(float step, int image_size, int tensor_image_size, int fmap) {
  if (step > 0.0f) {
    return step;
  }
  const int resolved_image = image_size > 0 ? image_size : tensor_image_size;
  return static_cast<float>(resolved_image) / static_cast<float>(fmap);
}

// The square box first, then every ratio the parameter lists once, mirrored when
// flip asks for it.
std::vector<float> RatiosOf(const PriorBoxCase &config) {
  std::vector<float> ratios = {kRatioSquare};
  for (float ratio : config.aspect_ratios) {
    const auto seen = std::find_if(ratios.begin(), ratios.end(),
                                   [ratio](float kept) { return std::fabs(ratio - kept) < kRatioSameTolerance; });
    if (seen != ratios.end()) {
      continue;
    }
    ratios.push_back(ratio);
    if (config.flip) {
      ratios.push_back(kRatioSquare / ratio);
    }
  }
  return ratios;
}

void AppendBox(std::vector<float> *out, float cx, float cy, float box_w, float box_h, float step_w, float step_h,
               const PriorBoxCase &config) {
  out->push_back((cx - box_w / (2.0f * step_w)) / static_cast<float>(config.fmap_w));
  out->push_back((cy - box_h / (2.0f * step_h)) / static_cast<float>(config.fmap_h));
  out->push_back((cx + box_w / (2.0f * step_w)) / static_cast<float>(config.fmap_w));
  out->push_back((cy + box_h / (2.0f * step_h)) / static_cast<float>(config.fmap_h));
}

// What the operator documents: every cell of the feature map, every size, every
// ratio, then the four variances behind each box.
std::vector<float> PriorBoxReference(const PriorBoxCase &config) {
  const std::vector<float> ratios = RatiosOf(config);
  const float step_w = EffectiveStep(config.step_w, config.image_size_w, kImageW, config.fmap_w);
  const float step_h = EffectiveStep(config.step_h, config.image_size_h, kImageH, config.fmap_h);
  std::vector<float> out;
  for (int row = 0; row < config.fmap_h; ++row) {
    for (int column = 0; column < config.fmap_w; ++column) {
      const float cx = static_cast<float>(column) + config.offset;
      const float cy = static_cast<float>(row) + config.offset;
      for (size_t index = 0; index < config.min_sizes.size(); ++index) {
        const auto min_size = static_cast<float>(config.min_sizes[index]);
        AppendBox(&out, cx, cy, min_size, min_size, step_w, step_h, config);
        if (index < config.max_sizes.size()) {
          const auto max_size = static_cast<float>(config.max_sizes[index]);
          const float prime = std::sqrt(min_size * max_size);
          AppendBox(&out, cx, cy, prime, prime, step_w, step_h, config);
        }
        for (float ratio : ratios) {
          if (std::fabs(ratio - kRatioSquare) < kRatioSameTolerance) {
            continue;
          }
          const float root = std::sqrt(ratio);
          AppendBox(&out, cx, cy, min_size * root, min_size / root, step_w, step_h, config);
        }
      }
    }
  }
  const int64_t box_count = static_cast<int64_t>(out.size()) / kBoxCoordinateCount;
  for (int64_t box = 0; box < box_count; ++box) {
    out.insert(out.end(), kVariances, kVariances + COMM_SHAPE_SIZE);
  }
  return out;
}

int64_t ElementsFor(const PriorBoxCase &config) { return static_cast<int64_t>(PriorBoxReference(config).size()); }

PriorBoxParameter *MakeParameter(const PriorBoxCase &config) {
  auto *param = reinterpret_cast<PriorBoxParameter *>(malloc(sizeof(PriorBoxParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  (void)memset(param, 0, sizeof(PriorBoxParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_PriorBox;
  param->min_sizes_size = static_cast<int32_t>(config.min_sizes.size());
  std::copy(config.min_sizes.begin(), config.min_sizes.end(), param->min_sizes);
  param->max_sizes_size = static_cast<int32_t>(config.max_sizes.size());
  std::copy(config.max_sizes.begin(), config.max_sizes.end(), param->max_sizes);
  param->aspect_ratios_size = static_cast<int32_t>(config.aspect_ratios.size());
  std::copy(config.aspect_ratios.begin(), config.aspect_ratios.end(), param->aspect_ratios);
  std::copy(kVariances, kVariances + COMM_SHAPE_SIZE, param->variances);
  param->flip = config.flip;
  param->clip = config.clip;
  param->offset = config.offset;
  param->image_size_h = config.image_size_h;
  param->image_size_w = config.image_size_w;
  param->step_h = config.step_h;
  param->step_w = config.step_w;
  return param;
}

// Sizes and steps the parameter carries, with a second size of each list and the
// flip of the ratio as the ways to tell the boxes apart.
PriorBoxCase FullCase() {
  PriorBoxCase config;
  config.min_sizes = {10, 20};
  config.max_sizes = {30, 40};
  config.aspect_ratios = {kRatioWide};
  return config;
}

// No max sizes, a ratio the parameter repeats as the square one, and steps left
// to the image.
PriorBoxCase DerivedStepCase() {
  PriorBoxCase config;
  config.min_sizes = {12};
  config.max_sizes = {};
  config.aspect_ratios = {kRatioSquare, kRatioTall};
  config.flip = false;
  config.step_h = 0.0f;
  config.step_w = 0.0f;
  config.image_size_h = 0;
  config.image_size_w = 0;
  return config;
}

// The geometry the device library is exercised with in its own reference case:
// an even step, no max sizes and no aspect ratio.
PriorBoxCase SquareStepCase() {
  PriorBoxCase config;
  config.fmap_w = 8;
  config.min_sizes = {1, 2};
  config.max_sizes = {};
  config.aspect_ratios = {};
  config.flip = false;
  config.step_h = 2.0f;
  config.step_w = 2.0f;
  return config;
}

// One min size and one non-square ratio with flip: three boxes a cell, which
// pins the order the operator documents (min box, then each ratio, mirrored).
PriorBoxCase GoldenCase() {
  PriorBoxCase config;
  config.fmap_h = 2;
  config.fmap_w = 2;
  config.min_sizes = {4};
  config.max_sizes = {};
  config.aspect_ratios = {4.0f};
  config.flip = true;
  config.step_h = 2.0f;
  config.step_w = 2.0f;
  config.image_size_h = 4;
  config.image_size_w = 4;
  return config;
}

// The expected output of GoldenCase, written out from the operator's specification rather than computed by
// PriorBoxReference(): 12 boxes (4 cells times [min, ratio 4, ratio 1/4]), coordinates first and then the four
// variances of every box. Keeping this expectation off RatiosOf() is the point -- a slip in the ratio mirroring or in
// the box order cannot hide behind a reference that shares that code.
constexpr float kGoldenExpected[] = {
  -0.25f, -0.25f, 0.75f,  0.75f,  -0.75f, 0.0f,   1.25f, 0.5f,   0.0f,  -0.75f, 0.5f,   1.25f, 0.25f,  -0.25f,
  1.25f,  0.75f,  -0.25f, 0.0f,   1.75f,  0.5f,   0.5f,  -0.75f, 1.0f,  1.25f,  -0.25f, 0.25f, 0.75f,  1.25f,
  -0.75f, 0.5f,   1.25f,  1.0f,   0.0f,   -0.25f, 0.5f,  1.75f,  0.25f, 0.25f,  1.25f,  1.25f, -0.25f, 0.5f,
  1.75f,  1.0f,   0.5f,   -0.25f, 1.0f,   1.75f,  0.1f,  0.1f,   0.2f,  0.2f,   0.1f,   0.1f,  0.2f,   0.2f,
  0.1f,   0.1f,   0.2f,   0.2f,   0.1f,   0.1f,   0.2f,  0.2f,   0.1f,  0.1f,   0.2f,   0.2f,  0.1f,   0.1f,
  0.2f,   0.2f,   0.1f,   0.1f,   0.2f,   0.2f,   0.1f,  0.1f,   0.2f,  0.2f,   0.1f,   0.1f,  0.2f,   0.2f,
  0.1f,   0.1f,   0.2f,   0.2f,   0.1f,   0.1f,   0.2f,  0.2f,   0.1f,  0.1f,   0.2f,   0.2f,
};
constexpr size_t kGoldenExpectedCount = sizeof(kGoldenExpected) / sizeof(kGoldenExpected[0]);
}  // namespace

class TestDSP_PriorBox : public DSPCommonTest {
 public:
  void RunCase(const PriorBoxCase &config) { RunCaseWithExpected(config, PriorBoxReference(config)); }

  void RunCaseWithExpected(const PriorBoxCase &config, const std::vector<float> &expected) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> owned;
    auto *param = MakeParameter(config);
    ASSERT_NE(param, nullptr);
    auto *feature_map = MakeTensor(FeatureMapShape(config), &owned);
    auto *image = MakeTensor(ImageShape(config), &owned);
    const int64_t coordinate_count = static_cast<int64_t>(expected.size()) / kOutputBlockCount;
    auto *output = MakeTensor({1, static_cast<int>(coordinate_count), 1, 2}, &owned);
    ASSERT_NE(feature_map, nullptr);
    ASSERT_NE(image, nullptr);
    ASSERT_NE(output, nullptr);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    std::vector<lite::Tensor *> inputs = {feature_map, image};
    std::vector<lite::Tensor *> outputs = {output};
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_PriorBox};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *got = reinterpret_cast<const float *>(output->data());
    for (size_t index = 0; index < expected.size(); ++index) {
      ASSERT_LE(std::fabs(got[index] - expected[index]), kErrBound) << "prior_box differs at element " << index;
    }
    Release(kernel, ctx, owned);
  }

  // A key the registry holds nothing for.
  void ExpectNoKernel(TypeId dtype) {
    InitDSPRuntime();
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_PriorBox};
    EXPECT_EQ(KernelRegistry::GetInstance()->GetCreator(key), nullptr);
    delete ctx;
    UninitDSPRuntime();
  }

  // A key the registry does hold, met by a description the kernel turns down.
  void ExpectRejected(const PriorBoxCase &config, TypeId output_dtype, int64_t output_elements) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> owned;
    auto *param = MakeParameter(config);
    ASSERT_NE(param, nullptr);
    auto *feature_map = MakeTensor(FeatureMapShape(config), &owned);
    auto *image = MakeTensor(ImageShape(config), &owned);
    auto *output = MakeTensor({1, static_cast<int>(output_elements / kOutputBlockCount), 1, 2}, &owned, output_dtype);
    ASSERT_NE(feature_map, nullptr);
    ASSERT_NE(image, nullptr);
    ASSERT_NE(output, nullptr);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    std::vector<lite::Tensor *> inputs = {feature_map, image};
    std::vector<lite::Tensor *> outputs = {output};
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_PriorBox};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);
    Release(kernel, ctx, owned);
  }

 private:
  lite::Tensor *MakeTensor(const std::vector<int> &shape, std::vector<lite::Tensor *> *owned,
                           TypeId dtype = kNumberTypeFloat32) {
    auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    owned->push_back(tensor);
    if (tensor->MallocData(allocator_) != lite::RET_OK) {
      return nullptr;
    }
    return tensor;
  }

  // The parameter belongs to the kernel, which frees it on the way out; the
  // tensors belong to the case, and the runtime they were allocated from has to
  // go last.
  void Release(kernel::LiteKernel *kernel, lite::InnerContext *ctx, std::vector<lite::Tensor *> &owned) {
    delete kernel;
    delete ctx;
    for (auto *tensor : owned) {
      delete tensor;
    }
    owned.clear();
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_PriorBox, Fp32) { RunCase(FullCase()); }
TEST_F(TestDSP_PriorBox, DerivedSteps) { RunCase(DerivedStepCase()); }
TEST_F(TestDSP_PriorBox, SquareSteps) { RunCase(SquareStepCase()); }

TEST_F(TestDSP_PriorBox, Int32IsRejected) { ExpectNoKernel(kNumberTypeInt32); }
TEST_F(TestDSP_PriorBox, Int8IsRejected) { ExpectNoKernel(kNumberTypeInt8); }
// FT04 serves this operator in fp16 as well, but the half width kernel of the
// image this was verified against writes 0x7FFF for every coordinate, so fp16 is
// left unregistered and falls back to the CPU.
TEST_F(TestDSP_PriorBox, Fp16IsRejected) { ExpectNoKernel(kNumberTypeFloat16); }

// The device writes the raw coordinates and does not clip them.
TEST_F(TestDSP_PriorBox, ClipIsRejected) {
  PriorBoxCase config = FullCase();
  config.clip = true;
  ExpectRejected(config, kNumberTypeFloat32, ElementsFor(FullCase()));
}

// One max size against two min sizes: the device reads the lists as pairs.
TEST_F(TestDSP_PriorBox, MismatchedMaxSizesIsRejected) {
  PriorBoxCase config = FullCase();
  config.max_sizes = {30};
  ExpectRejected(config, kNumberTypeFloat32, ElementsFor(FullCase()));
}

TEST_F(TestDSP_PriorBox, EmptyMinSizesIsRejected) {
  PriorBoxCase config = FullCase();
  config.min_sizes = {};
  ExpectRejected(config, kNumberTypeFloat32, ElementsFor(FullCase()));
}

// A ratio of zero has no square root, and flip would divide by it.
TEST_F(TestDSP_PriorBox, ZeroRatioIsRejected) {
  PriorBoxCase config = FullCase();
  config.aspect_ratios = {0.0f};
  ExpectRejected(config, kNumberTypeFloat32, ElementsFor(FullCase()));
}

// The steps are measured along the NHWC axes of the feature map.
TEST_F(TestDSP_PriorBox, FeatureMapRankIsRejected) {
  PriorBoxCase config = FullCase();
  config.feature_map_shape = {kFmapH, kFmapW, kFeatureMapChannels};
  ExpectRejected(config, kNumberTypeFloat32, ElementsFor(FullCase()));
}

// The output is the coordinate block and the variance block, nothing else.
TEST_F(TestDSP_PriorBox, OutputWidthIsRejected) {
  const PriorBoxCase config = FullCase();
  ExpectRejected(config, kNumberTypeFloat32, ElementsFor(config) + kBoxCoordinateCount * kOutputBlockCount);
}

// The device writes the boxes in the width it reads them in.
TEST_F(TestDSP_PriorBox, OutputWidthOfAnotherDtypeIsRejected) {
  ExpectRejected(FullCase(), kNumberTypeInt32, ElementsFor(FullCase()));
}

// The expectation is written out from the specification, so the ratio mirroring and the box order are pinned without
// the reference implementation that PriorBoxReference() shares with the kernel.
TEST_F(TestDSP_PriorBox, GoldenMatchesSpec) {
  RunCaseWithExpected(GoldenCase(), std::vector<float>(kGoldenExpected, kGoldenExpected + kGoldenExpectedCount));
}

// The image is read as NHWC; a rank-3 image would have its W and C axes taken for H and W when the steps are
// derived from it, and the wrong steps are still positive, so nothing else would catch it.
TEST_F(TestDSP_PriorBox, RankThreeImageIsRejected) {
  PriorBoxCase config = FullCase();
  config.image_shape = {kImageH, kImageW, kImageChannels};
  ExpectRejected(config, kNumberTypeFloat32, ElementsFor(FullCase()));
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
