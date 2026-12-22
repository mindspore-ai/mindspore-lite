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
#include "ut/src/runtime/kernel/dsp/dsp_test.h"
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/resize_parameter.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {

namespace {
constexpr int kInN = 1;
constexpr int kInH = 4;
constexpr int kInW = 4;
constexpr int kInC = 1;
constexpr int kOutH = 2;
constexpr int kOutW = 2;
constexpr int kNumBoxes = 1;
constexpr float kExtrapolation = 0.5f;
constexpr float kFp32Tol = 1e-4f;
constexpr float kFp16Tol = 2e-2f;
constexpr int kBoxCoords = 4;
constexpr int kCropSizeElems = 2;

CropAndResizeParameter *CreateParam(int method = 0) {
  auto *param = static_cast<CropAndResizeParameter *>(malloc(sizeof(CropAndResizeParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(CropAndResizeParameter));
  param->op_parameter_.type_ = schema::PrimitiveType_CropAndResize;
  param->extrapolation_value_ = kExtrapolation;
  param->method_ = method;
  return param;
}

float StoredValue(TypeId dtype, const void *data, int index) {
  if (dtype == kNumberTypeFloat16) {
    return Fp16ToFp32(reinterpret_cast<const uint16_t *>(data)[index]);
  }
  return reinterpret_cast<const float *>(data)[index];
}

void StoreValue(TypeId dtype, void *data, int index, float value) {
  if (dtype == kNumberTypeFloat16) {
    reinterpret_cast<uint16_t *>(data)[index] = Fp32ToFp16(value);
  } else {
    reinterpret_cast<float *>(data)[index] = value;
  }
}

// Mirrors dsplib/armc bilinear reference: box=[y1,x1,y2,x2] normalized to (H-1)/(W-1),
// with extrapolation_value outside the image.
float ReferenceAt(const std::vector<float> &image, const std::vector<float> &box, int oh, int ow) {
  const float y = box[0] * (kInH - 1) + static_cast<float>(oh) * (box[2] - box[0]) * (kInH - 1) / (kOutH - 1);
  const float x = box[1] * (kInW - 1) + static_cast<float>(ow) * (box[3] - box[1]) * (kInW - 1) / (kOutW - 1);
  if (y < 0 || y > kInH - 1 || x < 0 || x > kInW - 1) {
    return kExtrapolation;
  }
  const int y0 = std::min(static_cast<int>(std::floor(y)), kInH - 1);
  const int y1 = std::min(y0 + 1, kInH - 1);
  const int x0 = std::min(static_cast<int>(std::floor(x)), kInW - 1);
  const int x1 = std::min(x0 + 1, kInW - 1);
  const float wy = y - static_cast<float>(y0);
  const float wx = x - static_cast<float>(x0);
  const float bottom = image[(y0 * kInW + x0) * kInC] * (1 - wx) + image[(y0 * kInW + x1) * kInC] * wx;
  const float top = image[(y1 * kInW + x0) * kInC] * (1 - wx) + image[(y1 * kInW + x1) * kInC] * wx;
  return bottom * (1 - wy) + top * wy;
}
struct TestTensors {
  lite::Tensor *image{nullptr};
  lite::Tensor *boxes{nullptr};
  lite::Tensor *box_index{nullptr};
  lite::Tensor *crop_size{nullptr};
  lite::Tensor *output{nullptr};
};
}  // namespace

class TestDSP_CropAndResize : public DSPCommonTest {
 private:
  TestTensors AllocateTensors(TypeId dtype) {
    TestTensors t;
    const std::vector<int> image_shape = {kInN, kInH, kInW, kInC};
    const std::vector<int> boxes_shape = {kNumBoxes, kBoxCoords};
    const std::vector<int> box_index_shape = {kNumBoxes};
    const std::vector<int> crop_size_shape = {kCropSizeElems};
    const std::vector<int> output_shape = {kNumBoxes, kOutH, kOutW, kInC};
    t.image = new lite::Tensor(dtype, image_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    t.boxes = new lite::Tensor(kNumberTypeFloat32, boxes_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    t.box_index = new lite::Tensor(kNumberTypeInt32, box_index_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    t.crop_size = new lite::Tensor(kNumberTypeInt32, crop_size_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    t.output = new lite::Tensor(dtype, output_shape, mindspore::NHWC, lite::Category::CONST_TENSOR);
    EXPECT_EQ(lite::RET_OK, t.image->MallocData(allocator_));
    EXPECT_EQ(lite::RET_OK, t.boxes->MallocData(allocator_));
    EXPECT_EQ(lite::RET_OK, t.box_index->MallocData(allocator_));
    EXPECT_EQ(lite::RET_OK, t.crop_size->MallocData(allocator_));
    EXPECT_EQ(lite::RET_OK, t.output->MallocData(allocator_));
    return t;
  }

  void ReleaseTensors(const TestTensors &t) {
    delete t.image;
    delete t.boxes;
    delete t.box_index;
    delete t.crop_size;
    delete t.output;
  }

  void VerifyOutput(const TestTensors &t, TypeId dtype, const std::vector<float> &image_ref,
                    const std::vector<float> &box) {
    const float tol = dtype == kNumberTypeFloat16 ? kFp16Tol : kFp32Tol;
    for (int oh = 0; oh < kOutH; ++oh) {
      for (int ow = 0; ow < kOutW; ++ow) {
        const int out_idx = oh * kOutW + ow;
        const float expected = ReferenceAt(image_ref, box, oh, ow);
        const float actual = StoredValue(dtype, t.output->data(), out_idx);
        EXPECT_LE(std::fabs(actual - expected), tol) << "oh=" << oh << " ow=" << ow;
      }
    }
  }

 public:
  void RunCase(TypeId dtype, const std::vector<float> &box) {
    InitDSPRuntime();
    const TestTensors t = AllocateTensors(dtype);
    auto *image = t.image;
    auto *boxes = t.boxes;
    auto *box_index = t.box_index;
    auto *crop_size = t.crop_size;
    auto *output = t.output;

    std::vector<float> image_ref(kInN * kInH * kInW * kInC);
    for (size_t i = 0; i < image_ref.size(); ++i) {
      image_ref[i] = static_cast<float>(i) * 0.5f;
      StoreValue(dtype, image->MutableData(), static_cast<int>(i), image_ref[i]);
    }
    for (int i = 0; i < kBoxCoords; ++i) {
      reinterpret_cast<float *>(boxes->MutableData())[i] = box[i];
    }
    reinterpret_cast<int32_t *>(box_index->MutableData())[0] = 0;
    reinterpret_cast<int32_t *>(crop_size->MutableData())[0] = kOutH;
    reinterpret_cast<int32_t *>(crop_size->MutableData())[1] = kOutW;
    std::memset(output->MutableData(), 0,
                static_cast<size_t>(kNumBoxes * kOutH * kOutW * kInC) * lite::DataTypeSize(dtype));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, dtype, NHWC, schema::PrimitiveType_CropAndResize};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel =
      creator({image, boxes, box_index, crop_size}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    VerifyOutput(t, dtype, image_ref, box);

    delete kernel;
    ReleaseTensors(t);
    delete ctx;
    UninitDSPRuntime();
  }

  void RunNullDataRejected() {
    InitDSPRuntime();
    TestTensors t = AllocateTensors(kNumberTypeFloat32);
    auto *image = t.image;
    auto *boxes = t.boxes;
    auto *box_index = t.box_index;
    auto *crop_size = t.crop_size;
    // Reallocate without output data to exercise the run-time guard.
    delete t.output;
    auto *output = t.output = new lite::Tensor(kNumberTypeFloat32, {kNumBoxes, kOutH, kOutW, kInC}, mindspore::NHWC,
                                               lite::Category::CONST_TENSOR);
    ASSERT_EQ(output->data(), nullptr);

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_CropAndResize};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel =
      creator({image, boxes, box_index, crop_size}, {output}, reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);

    delete kernel;
    ReleaseTensors(t);
    delete ctx;
    UninitDSPRuntime();
  }

  void RunNearestMethodRejected() {
    InitDSPRuntime();
    const TestTensors t = AllocateTensors(kNumberTypeFloat32);
    auto *param = CreateParam(1);  // schema::ResizeMethod_NEAREST; DSP only supports LINEAR.
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_CropAndResize};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({t.image, t.boxes, t.box_index, t.crop_size}, {t.output},
                           reinterpret_cast<OpParameter *>(param), ctx, key);
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    ReleaseTensors(t);
    delete ctx;
    UninitDSPRuntime();
  }

  // box_index selects the image batch entry. A value outside [0, batch) must not
  // reach the device, where it would index image memory out of bounds.
  void RunBoxIndexOutOfRangeRejected() {
    InitDSPRuntime();
    TestTensors t = AllocateTensors(kNumberTypeFloat32);
    std::memset(t.image->MutableData(), 0, static_cast<size_t>(kInN * kInH * kInW * kInC) * sizeof(float));
    const float box[kBoxCoords] = {0.0f, 0.0f, 1.0f, 1.0f};
    std::memcpy(t.boxes->MutableData(), box, sizeof(box));
    auto *indices = reinterpret_cast<int32_t *>(t.box_index->MutableData());
    indices[0] = 0;
    reinterpret_cast<int32_t *>(t.crop_size->MutableData())[0] = kOutH;
    reinterpret_cast<int32_t *>(t.crop_size->MutableData())[1] = kOutW;
    std::memset(t.output->MutableData(), 0, static_cast<size_t>(kNumBoxes * kOutH * kOutW * kInC) * sizeof(float));

    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_CropAndResize};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator({t.image, t.boxes, t.box_index, t.crop_size}, {t.output},
                           reinterpret_cast<OpParameter *>(param), ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    indices[0] = kInN;
    EXPECT_EQ(kernel->Run(), lite::RET_ERROR);

    delete kernel;
    ReleaseTensors(t);
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_CropAndResize, CropAndResize_Fp32) { RunCase(kNumberTypeFloat32, {0.2f, 0.4f, 0.8f, 0.6f}); }
TEST_F(TestDSP_CropAndResize, CropAndResize_Fp16) { RunCase(kNumberTypeFloat16, {0.2f, 0.4f, 0.8f, 0.6f}); }
TEST_F(TestDSP_CropAndResize, CropAndResize_Extrapolation) {
  // Box extends beyond the image; all sampled points must become extrapolation_value (0.5).
  RunCase(kNumberTypeFloat32, {-0.5f, -0.5f, 1.5f, 1.5f});
}
TEST_F(TestDSP_CropAndResize, CropAndResize_NullDataRejected) { RunNullDataRejected(); }
TEST_F(TestDSP_CropAndResize, CropAndResize_NearestMethodRejected) { RunNearestMethodRejected(); }
TEST_F(TestDSP_CropAndResize, CropAndResize_BoxIndexOutOfRangeRejected) { RunBoxIndexOutOfRangeRejected(); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
