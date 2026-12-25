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

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/common/string_utils.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
constexpr uint64_t kMaxDimension = 1000000u;
constexpr int64_t kEmptyOutputCount = 1;
constexpr int kLabelOutputCount = 1;
constexpr int kBadLabelOutputCount = 2;

bool IsBlacklisted(const std::string &value) {
  static const char *const kBlacklist[] = {"<S>", "<E>", "<S> <E>"};
  for (const auto *entry : kBlacklist) {
    if (value == entry) {
      return true;
    }
  }
  return false;
}

int ExpectedWeight(const std::string &value) {
  if (IsBlacklisted(value)) {
    return 0;
  }
  int spaces = 0;
  for (char c : value) {
    if (c == ' ') {
      ++spaces;
    }
  }
  return spaces + 1;
}

int ExpectedLabel(const std::string &value) {
  return IsBlacklisted(value) ? 0 : static_cast<int>(lite::StringHash64(value.data(), value.size()) % kMaxDimension);
}
}  // namespace

class TestDSP_CustomExtractFeatures : public DSPCommonTest {
 public:
  lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape) {
    auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    tensor->set_allocator(allocator_);
    EXPECT_EQ(tensor->MallocData(allocator_), lite::RET_OK);
    return tensor;
  }

  lite::Tensor *MakeStringTensor(const std::vector<std::string> &strings) {
    auto *tensor =
      new lite::Tensor(kObjectTypeString, {static_cast<int>(strings.size())}, NHWC, lite::Category::CONST_TENSOR);
    tensor->set_allocator(allocator_);
    std::vector<lite::StringPack> packs;
    for (const auto &value : strings) {
      packs.push_back(lite::StringPack{static_cast<int>(value.size()), value.data()});
    }
    EXPECT_EQ(lite::WriteStringsToTensor(tensor, packs), lite::RET_OK);
    return tensor;
  }

  OpParameter *CreateParam() {
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    if (param == nullptr) {
      return nullptr;
    }
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_CustomExtractFeatures;
    param->thread_num_ = 1;
    return param;
  }

  void RunCase(const std::vector<std::string> &strings) {
    InitDSPRuntime();
    auto *input = MakeStringTensor(strings);
    const int64_t out_count = strings.empty() ? kEmptyOutputCount : static_cast<int64_t>(strings.size());
    auto *label = MakeTensor(kNumberTypeInt32, {static_cast<int>(out_count)});
    auto *weight = MakeTensor(kNumberTypeFloat32, {static_cast<int>(out_count)});
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {label, weight};

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kObjectTypeString, NHWC,
                             schema::PrimitiveType_CustomExtractFeatures};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *labels = reinterpret_cast<const int32_t *>(label->data());
    const auto *weights = reinterpret_cast<const float *>(weight->data());
    ASSERT_NE(labels, nullptr);
    ASSERT_NE(weights, nullptr);
    for (size_t i = 0; i < static_cast<size_t>(out_count); ++i) {
      const int expected_label = strings.empty() ? 0 : ExpectedLabel(strings[i]);
      const int expected_weight = strings.empty() ? 0 : ExpectedWeight(strings[i]);
      EXPECT_EQ(labels[i], expected_label) << "label differs at string " << i;
      EXPECT_EQ(weights[i], static_cast<float>(expected_weight)) << "weight differs at string " << i;
    }

    delete kernel;
    delete ctx;
    delete input;
    delete label;
    delete weight;
    UninitDSPRuntime();
  }

  void ExpectRejected(TypeId input_dtype, TypeId label_dtype, TypeId weight_dtype, const std::vector<int> &label_shape,
                      int output_count = 2) {
    InitDSPRuntime();
    auto *input = input_dtype == kObjectTypeString ? MakeStringTensor({"hello world"})
                                                   : MakeTensor(input_dtype, {kLabelOutputCount});
    auto *label = MakeTensor(label_dtype, label_shape);
    auto *weight = MakeTensor(weight_dtype, label_shape);
    std::vector<lite::Tensor *> inputs = {input};
    std::vector<lite::Tensor *> outputs = {label};
    if (output_count > kLabelOutputCount) {
      outputs.push_back(weight);
    }

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    auto *param = CreateParam();
    ASSERT_NE(param, nullptr);
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kObjectTypeString, NHWC,
                             schema::PrimitiveType_CustomExtractFeatures};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);
    delete kernel;
    delete ctx;
    delete input;
    delete label;
    delete weight;
    UninitDSPRuntime();
  }
};

// A mixture of plain strings, spaces, empty strings and the three fixed blacklist entries.
TEST_F(TestDSP_CustomExtractFeatures, Normal) {
  RunCase({"hello world", "<S>", "<E>", "<S> <E>", "a", "", "the quick brown fox jumps over the lazy dog"});
}
// A single empty string still produces one label/weight slot.
TEST_F(TestDSP_CustomExtractFeatures, EmptyString) { RunCase({""}); }
// An input with no strings produces the single {0, 0} slot required by the CPU infer contract.
TEST_F(TestDSP_CustomExtractFeatures, EmptyInput) { RunCase({}); }
// The label output has to be int32 and the weight output has to be float32.
TEST_F(TestDSP_CustomExtractFeatures, LabelDtypeIsRejected) {
  ExpectRejected(kObjectTypeString, kNumberTypeFloat32, kNumberTypeFloat32, {kLabelOutputCount});
}
TEST_F(TestDSP_CustomExtractFeatures, WeightDtypeIsRejected) {
  ExpectRejected(kObjectTypeString, kNumberTypeInt32, kNumberTypeFloat16, {kLabelOutputCount});
}
TEST_F(TestDSP_CustomExtractFeatures, InputDtypeIsRejected) {
  ExpectRejected(kNumberTypeInt32, kNumberTypeInt32, kNumberTypeFloat32, {kLabelOutputCount});
}
TEST_F(TestDSP_CustomExtractFeatures, OutputShapeIsRejected) {
  ExpectRejected(kObjectTypeString, kNumberTypeInt32, kNumberTypeFloat32, {kBadLabelOutputCount});
}
TEST_F(TestDSP_CustomExtractFeatures, OutputCountIsRejected) {
  ExpectRejected(kObjectTypeString, kNumberTypeInt32, kNumberTypeFloat32, {kLabelOutputCount}, 1);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
