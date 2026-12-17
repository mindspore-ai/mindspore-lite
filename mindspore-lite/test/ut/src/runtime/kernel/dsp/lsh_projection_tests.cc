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
#include <vector>

#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

#ifdef SUPPORT_FT04

namespace mindspore::lite::dsp::test {
namespace {
// Four groups of eight seeds and sixteen features: a sign taken from the wrong seed would move a bit of a group, which
// the answer of that group would show.
constexpr int kHashGroupNum = 4;
constexpr int kBitsPerHash = 8;
constexpr int kFeatureNum = 16;
constexpr int kSeedLength = kHashGroupNum * kBitsPerHash;
// More seeds in a group than one output slot holds bits; the kernel cannot pack such a group.
constexpr int kWideHashBits = 33;

uint64_t Fetch64(const char *source) {
  uint64_t value = 0;
  (void)memcpy(&value, source, sizeof(uint64_t));
  return value;
}

uint64_t Rotate64(uint64_t value, int shift) {
  if (shift == 0) {
    return value;
  }
  return (value >> static_cast<unsigned>(shift)) | (value << static_cast<unsigned>(64 - shift));
}

uint64_t HashLen16(uint64_t left, uint64_t right, uint64_t multiple) {
  uint64_t mixed = (left ^ right) * multiple;
  mixed ^= (mixed >> 47);
  uint64_t other = (right ^ mixed) * multiple;
  other ^= (other >> 47);
  other *= multiple;
  return other;
}

// The hash the kernels on both sides of the device agree on: Lite's StringHash64 over the eight bytes of one seed and
// one feature.
uint64_t StringHash64(const char *source) {
  constexpr uint64_t kMul = 0x9ae16a3b2f90404fULL;
  constexpr uint64_t kLength = 8;
  const uint64_t multiple = kMul + kLength * 2;
  const uint64_t first = Fetch64(source) + kMul;
  const uint64_t second = Fetch64(source + kLength - 8);
  const uint64_t c = Rotate64(second, 37) * multiple + first;
  const uint64_t d = (Rotate64(first, 25) + second) * multiple;
  return HashLen16(c, d, multiple);
}

float SeedAt(int64_t index) { return static_cast<float>(index % 17) * 0.25f - 1.5f; }

int32_t FeatureAt(int64_t index) { return static_cast<int32_t>((index + 1) * 11 - 20); }

int32_t SignBit(const int32_t *feature, float seed) {
  double score = 0.0;
  char buffer[sizeof(float) + sizeof(int32_t)];
  for (int i = 0; i < kFeatureNum; ++i) {
    (void)memcpy(buffer, &seed, sizeof(float));
    (void)memcpy(buffer + sizeof(float), &feature[i], sizeof(int32_t));
    score += static_cast<double>(static_cast<int64_t>(StringHash64(buffer)));
  }
  return score > 0.0 ? 1 : 0;
}

int32_t GroupAnswer(const int32_t *feature, const float *seeds, int group) {
  int32_t answer = 0;
  for (int bit = 0; bit < kBitsPerHash; ++bit) {
    const int32_t sign = SignBit(feature, seeds[group * kBitsPerHash + bit]);
    answer = (answer << 1) | sign;
  }
  return answer;
}

// What a rejection case hands the kernel. Every field starts at the well formed description the operator is defined
// over, so a case names only the one field it breaks instead of overwriting an operand of an already built vector.
struct RejectCase {
  std::vector<int> seed_shape{kHashGroupNum, kBitsPerHash};
  TypeId seed_dtype{kNumberTypeFloat32};
  std::vector<int> feature_shape{kFeatureNum};
  TypeId feature_dtype{kNumberTypeInt32};
  // The three operand form, which carries one weight per feature.
  bool weighted{false};
  std::vector<int> output_shape{kHashGroupNum};
  TypeId output_dtype{kNumberTypeInt32};
};
}  // namespace

class TestDSP_LshProjection : public DSPCommonTest {
 public:
  // One projection: the seeds and the features are laid out as the case names them, and every group answer is read back
  // against the ones the hash gives.
  void RunProjectionCase() {
    InitDSPRuntime();
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_LshProjection;

    auto *seeds = MakeTensor(kNumberTypeFloat32, {kHashGroupNum, kBitsPerHash});
    ASSERT_NE(seeds, nullptr);
    auto *seed_data = reinterpret_cast<float *>(seeds->MutableData());
    for (int64_t i = 0; i < kSeedLength; ++i) {
      seed_data[i] = SeedAt(i);
    }
    auto *features = MakeTensor(kNumberTypeInt32, {kFeatureNum});
    ASSERT_NE(features, nullptr);
    auto *feature_data = reinterpret_cast<int32_t *>(features->MutableData());
    for (int64_t i = 0; i < kFeatureNum; ++i) {
      feature_data[i] = FeatureAt(i);
    }
    inputs.push_back(seeds);
    inputs.push_back(features);

    auto *output = MakeTensor(kNumberTypeInt32, {kHashGroupNum});
    ASSERT_NE(output, nullptr);
    outputs.push_back(output);

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_LshProjection};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);

    const auto *got = reinterpret_cast<const int32_t *>(output->data());
    for (int group = 0; group < kHashGroupNum; ++group) {
      ASSERT_EQ(got[group], GroupAnswer(feature_data, seed_data, group)) << "lsh_projection differs at group " << group;
    }

    delete kernel;
    for (auto *tensor : inputs) {
      delete tensor;
    }
    for (auto *tensor : outputs) {
      delete tensor;
    }
    delete ctx;
    UninitDSPRuntime();
  }

  // A description the kernel turns down. The tensors are built here, after the runtime is up: building them in the test
  // body would find no allocator yet, hand the kernel a set of null tensors, and pass for that reason instead of the
  // one the case names.
  void ExpectRejected(const RejectCase &spec) {
    InitDSPRuntime();
    std::vector<lite::Tensor *> owned;
    std::vector<lite::Tensor *> inputs;
    std::vector<lite::Tensor *> outputs;
    auto *seeds = MakeTensor(spec.seed_dtype, spec.seed_shape);
    ASSERT_NE(seeds, nullptr);
    owned.push_back(seeds);
    inputs.push_back(seeds);

    auto *features = MakeTensor(spec.feature_dtype, spec.feature_shape);
    ASSERT_NE(features, nullptr);
    owned.push_back(features);
    inputs.push_back(features);
    if (spec.weighted) {
      auto *weight = MakeTensor(kNumberTypeFloat32, {kFeatureNum});
      ASSERT_NE(weight, nullptr);
      owned.push_back(weight);
      inputs.push_back(weight);
    }

    auto *output = MakeTensor(spec.output_dtype, spec.output_shape);
    ASSERT_NE(output, nullptr);
    owned.push_back(output);
    outputs.push_back(output);

    auto *param = reinterpret_cast<OpParameter *>(malloc(sizeof(OpParameter)));
    ASSERT_NE(param, nullptr);
    (void)memset(param, 0, sizeof(OpParameter));
    param->type_ = schema::PrimitiveType_LshProjection;

    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(lite::RET_OK, ctx->Init());
    kernel::KernelKey key = {kernel::KERNEL_ARCH::kDSP, kNumberTypeFloat32, NHWC, schema::PrimitiveType_LshProjection};
    auto creator = KernelRegistry::GetInstance()->GetCreator(key);
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, key);
    EXPECT_EQ(kernel, nullptr);

    // Nothing is freed here: a creator that turns the kernel down deletes the object it built, and LiteKernel's
    // destructor is what frees the parameter. Freeing it again here is a double free.
    delete kernel;
    delete ctx;
    for (auto *tensor : owned) {
      delete tensor;
    }
    UninitDSPRuntime();
  }

 private:
  lite::Tensor *MakeTensor(TypeId dtype, const std::vector<int> &shape) {
    auto *tensor = new lite::Tensor(dtype, shape, NHWC, lite::Category::CONST_TENSOR);
    if (tensor == nullptr || tensor->MallocData(allocator_) != lite::RET_OK) {
      delete tensor;
      return nullptr;
    }
    (void)memset(tensor->MutableData(), 0, static_cast<size_t>(tensor->ElementsNum()) * lite::DataTypeSize(dtype));
    return tensor;
  }
};

TEST_F(TestDSP_LshProjection, Fp32) { RunProjectionCase(); }

// A weight per feature selects a device kernel in the weight's width, which this kernel does not carry.
TEST_F(TestDSP_LshProjection, WeightOperandIsRejected) {
  RejectCase spec;
  spec.weighted = true;
  ExpectRejected(spec);
}

// The features are hashed as 32 bit values.
TEST_F(TestDSP_LshProjection, FeatureIsNotInt32) {
  RejectCase spec;
  spec.feature_dtype = kNumberTypeFloat32;
  ExpectRejected(spec);
}

// The seeds are a matrix of one row per group, which is where the group and bit counts come from.
TEST_F(TestDSP_LshProjection, SeedsAreNotAMatrix) {
  RejectCase spec;
  spec.seed_shape = {kSeedLength};
  ExpectRejected(spec);
}

// A group of more seeds than one output slot holds bits: the answer of that group would not fit the int32 it is
// written into.
TEST_F(TestDSP_LshProjection, WideHashGroupsAreRejected) {
  RejectCase spec;
  spec.seed_shape = {kHashGroupNum, kWideHashBits};
  ExpectRejected(spec);
}

// One answer per group.
TEST_F(TestDSP_LshProjection, OutputWidthIsRejected) {
  RejectCase spec;
  spec.output_shape = {kHashGroupNum - 1};
  ExpectRejected(spec);
}

// The answer is one integer per group, not a float.
TEST_F(TestDSP_LshProjection, OutputIsNotInt32) {
  RejectCase spec;
  spec.output_dtype = kNumberTypeFloat32;
  ExpectRejected(spec);
}
}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
