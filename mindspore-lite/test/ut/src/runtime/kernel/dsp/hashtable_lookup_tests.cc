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

#ifdef SUPPORT_FT04

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <new>
#include <string>
#include <vector>
#include "include/api/context.h"
#include "include/api/data_type.h"
#include "schema/inner/model_generated.h"
#include "src/common/string_utils.h"
#include "src/litert/kernel_registry.h"
#include "ut/src/runtime/kernel/dsp/dsp_test.h"

namespace mindspore::lite::dsp::test {

namespace {
constexpr int32_t kKey10 = 10;
constexpr int32_t kKey20 = 20;
constexpr int32_t kKey30 = 30;

struct LookupCase {
  std::vector<int32_t> input;
  std::vector<int32_t> keys;
  std::vector<std::string> values;
  std::vector<uint8_t> hits;
  std::vector<std::string> expected;
};

OpParameter *CreateHashtableLookupParam() {
  auto *param = static_cast<OpParameter *>(malloc(sizeof(OpParameter)));
  if (param == nullptr) {
    return nullptr;
  }
  std::memset(param, 0, sizeof(OpParameter));
  param->type_ = schema::PrimitiveType_HashtableLookup;
  return param;
}

lite::Tensor *CreateInt32Tensor(const std::vector<int32_t> &values,
                                const std::shared_ptr<lite::dsp::DSPAllocator> &allocator) {
  auto *tensor = new (std::nothrow)
    lite::Tensor(kNumberTypeInt32, {static_cast<int>(values.size())}, NHWC, lite::Category::CONST_TENSOR);
  if (tensor == nullptr) {
    return nullptr;
  }
  tensor->set_allocator(allocator);
  if (tensor->MallocData(allocator) != lite::RET_OK) {
    delete tensor;
    return nullptr;
  }
  std::memcpy(tensor->MutableData(), values.data(), values.size() * sizeof(int32_t));
  return tensor;
}

bool WriteStringTable(lite::Tensor *tensor, const std::vector<std::string> &strings) {
  std::vector<lite::StringPack> packs;
  packs.reserve(strings.size());
  std::transform(strings.begin(), strings.end(), std::back_inserter(packs),
                 [](const std::string &str) { return lite::StringPack{static_cast<int>(str.size()), str.data()}; });
  return lite::WriteStringsToTensor(tensor, packs) == lite::RET_OK;
}

lite::Tensor *CreateStringTensor(const std::vector<std::string> &strings,
                                 const std::shared_ptr<lite::dsp::DSPAllocator> &allocator) {
  auto *tensor = new (std::nothrow)
    lite::Tensor(kObjectTypeString, {static_cast<int>(strings.size())}, NHWC, lite::Category::CONST_TENSOR);
  if (tensor == nullptr) {
    return nullptr;
  }
  tensor->set_allocator(allocator);
  if (!WriteStringTable(tensor, strings)) {
    delete tensor;
    return nullptr;
  }
  return tensor;
}

std::vector<int32_t> DefaultKeys() { return {kKey10, kKey20, kKey30}; }
std::vector<std::string> DefaultValues() { return {"ten", "twenty", "thirty"}; }

void CheckHits(const lite::Tensor *hits, const std::vector<uint8_t> &expected) {
  const auto *hit_data = reinterpret_cast<const uint8_t *>(hits->data());
  ASSERT_NE(hit_data, nullptr);
  ASSERT_EQ(expected.size(), static_cast<size_t>(hits->ElementsNum()));
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(hit_data[i], expected[i]) << "hit slot " << i;
  }
}

void CheckOutput(lite::Tensor *output, const std::vector<std::string> &expected) {
  const auto packs = lite::ParseTensorBuffer(output);
  ASSERT_EQ(packs.size(), expected.size());
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(std::string(packs[i].data, static_cast<size_t>(packs[i].len)), expected[i]) << "string slot " << i;
  }
}

kernel::LiteKernel *CreateKernel(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                 OpParameter *param, const lite::InnerContext *ctx, const kernel::KernelKey &key) {
  auto creator = KernelRegistry::GetInstance()->GetCreator(key);
  if (creator == nullptr) {
    return nullptr;
  }
  return creator(inputs, outputs, param, ctx, key);
}

// The output contract of the operator: a string tensor plus a same-sized uint8 hits tensor.
struct TestOutputs {
  lite::Tensor *strings{nullptr};
  lite::Tensor *hits{nullptr};
  bool Allocated() const { return strings != nullptr && hits != nullptr; }
  void Release() {
    delete strings;
    delete hits;
    strings = nullptr;
    hits = nullptr;
  }
};

TestOutputs CreateOutputs(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, size_t len) {
  TestOutputs out;
  out.strings =
    new (std::nothrow) lite::Tensor(kObjectTypeString, {static_cast<int>(len)}, NHWC, lite::Category::CONST_TENSOR);
  out.hits =
    new (std::nothrow) lite::Tensor(kNumberTypeUInt8, {static_cast<int>(len)}, NHWC, lite::Category::CONST_TENSOR);
  if (out.strings == nullptr || out.hits == nullptr) {
    out.Release();
    return out;
  }
  out.strings->set_allocator(allocator);
  out.hits->set_allocator(allocator);
  if (out.strings->MallocData(allocator) != lite::RET_OK || out.hits->MallocData(allocator) != lite::RET_OK) {
    out.Release();
    return out;
  }
  std::memset(out.hits->MutableData(), 0, out.hits->Size());
  return out;
}

kernel::KernelKey LookupKernelKey() {
  return {kernel::KERNEL_ARCH::kDSP, kNumberTypeInt32, NHWC, schema::PrimitiveType_HashtableLookup};
}
}  // namespace

class TestDSP_HashtableLookup : public DSPCommonTest {
 public:
  void RunLookupCase(const LookupCase &tc) {
    InitDSPRuntime();
    auto *param = CreateHashtableLookupParam();
    ASSERT_NE(param, nullptr);
    auto *input = CreateInt32Tensor(tc.input, allocator_);
    auto *keys = CreateInt32Tensor(tc.keys, allocator_);
    auto *values = CreateStringTensor(tc.values, allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(keys, nullptr);
    ASSERT_NE(values, nullptr);
    TestOutputs out = CreateOutputs(allocator_, tc.input.size());
    ASSERT_TRUE(out.Allocated());

    std::vector<lite::Tensor *> inputs = {input, keys, values};
    std::vector<lite::Tensor *> outputs = {out.strings, out.hits};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *kernel = CreateKernel(inputs, outputs, param, ctx, LookupKernelKey());
    ASSERT_NE(kernel, nullptr);
    ASSERT_EQ(kernel->Prepare(), lite::RET_OK);
    ASSERT_EQ(kernel->Run(), lite::RET_OK);
    CheckHits(out.hits, tc.hits);
    CheckOutput(out.strings, tc.expected);

    delete kernel;
    delete input;
    delete keys;
    delete values;
    out.Release();
    delete ctx;
    UninitDSPRuntime();
  }

  // A contract the scheduler must reject when the kernel is created: dtypes and the values/keys count.
  void ExpectCreateRejected(TypeId keys_dtype, const std::vector<std::string> &value_list) {
    InitDSPRuntime();
    auto *param = CreateHashtableLookupParam();
    ASSERT_NE(param, nullptr);
    auto *input = CreateInt32Tensor({kKey10, kKey20}, allocator_);
    ASSERT_NE(input, nullptr);
    auto *keys = CreateInt32Tensor({kKey10, kKey20}, allocator_);
    ASSERT_NE(keys, nullptr);
    keys->set_data_type(keys_dtype);
    auto *values = CreateStringTensor(value_list, allocator_);
    ASSERT_NE(values, nullptr);
    TestOutputs out = CreateOutputs(allocator_, 2);
    ASSERT_TRUE(out.Allocated());

    std::vector<lite::Tensor *> inputs = {input, keys, values};
    std::vector<lite::Tensor *> outputs = {out.strings, out.hits};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto creator = KernelRegistry::GetInstance()->GetCreator(LookupKernelKey());
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, LookupKernelKey());
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete input;
    delete keys;
    delete values;
    out.Release();
    delete ctx;
    UninitDSPRuntime();
  }

  // An unsorted key table is a contract violation the scheduler must catch when the table data is
  // already materialized: the kernel must not be created over it.
  void ExpectSortedKeysRejectedAtCreate(const std::vector<int32_t> &keys_data) {
    InitDSPRuntime();
    auto *param = CreateHashtableLookupParam();
    ASSERT_NE(param, nullptr);
    auto *input = CreateInt32Tensor({kKey10, kKey20}, allocator_);
    auto *keys = CreateInt32Tensor(keys_data, allocator_);
    auto *values = CreateStringTensor(DefaultValues(), allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(keys, nullptr);
    ASSERT_NE(values, nullptr);
    TestOutputs out = CreateOutputs(allocator_, 2);
    ASSERT_TRUE(out.Allocated());

    std::vector<lite::Tensor *> inputs = {input, keys, values};
    std::vector<lite::Tensor *> outputs = {out.strings, out.hits};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto creator = KernelRegistry::GetInstance()->GetCreator(LookupKernelKey());
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, LookupKernelKey());
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete input;
    delete keys;
    delete values;
    out.Release();
    delete ctx;
    UninitDSPRuntime();
  }

  // The same contract when the table is not settled at creation: the kernel is built against a
  // placeholder sorted table, then the table changes to an unsorted one before the run.
  void ExpectRunRejectedWithKeys(const std::vector<int32_t> &keys_data) {
    InitDSPRuntime();
    auto *param = CreateHashtableLookupParam();
    ASSERT_NE(param, nullptr);
    auto *input = CreateInt32Tensor({kKey10, kKey20}, allocator_);
    auto *keys = CreateInt32Tensor({kKey10, kKey20, kKey30}, allocator_);
    auto *values = CreateStringTensor(DefaultValues(), allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(keys, nullptr);
    ASSERT_NE(values, nullptr);
    TestOutputs out = CreateOutputs(allocator_, 2);
    ASSERT_TRUE(out.Allocated());

    std::vector<lite::Tensor *> inputs = {input, keys, values};
    std::vector<lite::Tensor *> outputs = {out.strings, out.hits};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto *kernel = CreateKernel(inputs, outputs, param, ctx, LookupKernelKey());
    ASSERT_NE(kernel, nullptr);
    std::memcpy(keys->MutableData(), keys_data.data(), keys_data.size() * sizeof(int32_t));
    EXPECT_NE(kernel->Run(), lite::RET_OK);

    delete kernel;
    delete input;
    delete keys;
    delete values;
    out.Release();
    delete ctx;
    UninitDSPRuntime();
  }

  struct MultiFrameState {
    lite::Tensor *input{nullptr};
    lite::Tensor *keys{nullptr};
    lite::Tensor *values{nullptr};
    TestOutputs out;
    kernel::LiteKernel *kernel{nullptr};
    lite::InnerContext *ctx{nullptr};
    OpParameter *param{nullptr};

    void Release() {
      delete kernel;
      delete input;
      delete keys;
      delete values;
      out.Release();
      delete ctx;
    }
  };

  // Feeds one frame: rewrites the value strings and inputs, runs the same kernel, checks the result.
  void RunFrame(MultiFrameState *state, const std::vector<std::string> &values, const std::vector<int32_t> &input,
                const std::vector<uint8_t> &hits, const std::vector<std::string> &expected) {
    ASSERT_TRUE(WriteStringTable(state->values, values));
    std::memcpy(state->input->MutableData(), input.data(), input.size() * sizeof(int32_t));
    ASSERT_EQ(state->kernel->Run(), lite::RET_OK);
    CheckHits(state->out.hits, hits);
    CheckOutput(state->out.strings, expected);
  }

  // One kernel instance reused across frames: the staging buffers, the pointer->string map and the
  // key order validation must follow the input tensors that change between runs.
  void RunMultiFrameCase() {
    InitDSPRuntime();
    MultiFrameState state;
    state.param = CreateHashtableLookupParam();
    ASSERT_NE(state.param, nullptr);
    state.input = CreateInt32Tensor({kKey10, kKey20}, allocator_);
    state.keys = CreateInt32Tensor(DefaultKeys(), allocator_);
    state.values = CreateStringTensor(DefaultValues(), allocator_);
    ASSERT_NE(state.input, nullptr);
    ASSERT_NE(state.keys, nullptr);
    ASSERT_NE(state.values, nullptr);
    state.out = CreateOutputs(allocator_, 2);
    ASSERT_TRUE(state.out.Allocated());

    std::vector<lite::Tensor *> inputs = {state.input, state.keys, state.values};
    std::vector<lite::Tensor *> outputs = {state.out.strings, state.out.hits};
    state.ctx = new lite::InnerContext;
    ASSERT_EQ(state.ctx->Init(), lite::RET_OK);
    state.kernel = CreateKernel(inputs, outputs, state.param, state.ctx, LookupKernelKey());
    ASSERT_NE(state.kernel, nullptr);
    ASSERT_EQ(state.kernel->Prepare(), lite::RET_OK);

    // Frame 1: baseline table.
    RunFrame(&state, DefaultValues(), {kKey10, kKey20}, {1, 1}, {"ten", "twenty"});
    // Frame 2: longer value strings grow the staging buffer and shift every offset.
    RunFrame(&state, {"ten-thousand", "twenty-thousand", "thirty-thousand"}, {kKey30, kKey10}, {1, 1},
             {"thirty-thousand", "ten-thousand"});
    // Frame 3: another sorted key table replaces the first, so the reverse map is rebuilt.
    std::memcpy(state.keys->MutableData(), std::vector<int32_t>{1, 2, 3}.data(), 3 * sizeof(int32_t));
    RunFrame(&state, {"one", "two", "three"}, {3, 1}, {1, 1}, {"three", "one"});
    // Frame 4: every value string becomes empty; the staged bytes drop to zero while the buffer stays.
    RunFrame(&state, {"", "", ""}, {3, 1}, {1, 1}, {"", ""});

    state.Release();
    UninitDSPRuntime();
  }

  void ExpectHitsDtypeRejected(TypeId hits_dtype) {
    InitDSPRuntime();
    auto *param = CreateHashtableLookupParam();
    ASSERT_NE(param, nullptr);
    auto *input = CreateInt32Tensor({kKey10, kKey20}, allocator_);
    auto *keys = CreateInt32Tensor({kKey10, kKey20, kKey30}, allocator_);
    auto *values = CreateStringTensor(DefaultValues(), allocator_);
    ASSERT_NE(input, nullptr);
    ASSERT_NE(keys, nullptr);
    ASSERT_NE(values, nullptr);
    TestOutputs out = CreateOutputs(allocator_, 2);
    ASSERT_TRUE(out.Allocated());
    out.hits->set_data_type(hits_dtype);

    std::vector<lite::Tensor *> inputs = {input, keys, values};
    std::vector<lite::Tensor *> outputs = {out.strings, out.hits};
    auto *ctx = new lite::InnerContext;
    ASSERT_EQ(ctx->Init(), lite::RET_OK);
    auto creator = KernelRegistry::GetInstance()->GetCreator(LookupKernelKey());
    ASSERT_NE(creator, nullptr);
    auto *kernel = creator(inputs, outputs, param, ctx, LookupKernelKey());
    EXPECT_EQ(kernel, nullptr);

    delete kernel;
    delete input;
    delete keys;
    delete values;
    out.Release();
    delete ctx;
    UninitDSPRuntime();
  }
};

TEST_F(TestDSP_HashtableLookup, Basic) {
  LookupCase tc;
  tc.input = {kKey10, kKey20, kKey30, 15};
  tc.keys = DefaultKeys();
  tc.values = DefaultValues();
  tc.hits = {1, 1, 1, 0};
  tc.expected = {"ten", "twenty", "thirty", ""};
  RunLookupCase(tc);
}

TEST_F(TestDSP_HashtableLookup, AllMiss) {
  LookupCase tc;
  tc.input = {-1, 0, 100};
  tc.keys = DefaultKeys();
  tc.values = DefaultValues();
  tc.hits = {0, 0, 0};
  tc.expected = {"", "", ""};
  RunLookupCase(tc);
}

TEST_F(TestDSP_HashtableLookup, RepeatedKeys) {
  LookupCase tc;
  tc.input = {kKey30, kKey10, kKey30, kKey20};
  tc.keys = DefaultKeys();
  tc.values = DefaultValues();
  tc.hits = {1, 1, 1, 1};
  tc.expected = {"thirty", "ten", "thirty", "twenty"};
  RunLookupCase(tc);
}

TEST_F(TestDSP_HashtableLookup, EmptyValueString) {
  LookupCase tc;
  tc.input = {5, 6};
  tc.keys = {5, 6};
  tc.values = {"", "six"};
  tc.hits = {1, 1};
  tc.expected = {"", "six"};
  RunLookupCase(tc);
}

TEST_F(TestDSP_HashtableLookup, NegativeKeys) {
  LookupCase tc;
  tc.input = {7, -5, 100};
  tc.keys = {-5, 0, 7};
  tc.values = {"minus", "zero", "seven"};
  tc.hits = {1, 1, 0};
  tc.expected = {"seven", "minus", ""};
  RunLookupCase(tc);
}

TEST_F(TestDSP_HashtableLookup, SingleKey) {
  LookupCase tc;
  tc.input = {kKey10, kKey10, kKey20};
  tc.keys = {kKey10};
  tc.values = {"ten"};
  tc.hits = {1, 1, 0};
  tc.expected = {"ten", "ten", ""};
  RunLookupCase(tc);
}

TEST_F(TestDSP_HashtableLookup, UnsortedKeysRejectedAtCreate) {
  ExpectSortedKeysRejectedAtCreate({kKey30, kKey10, kKey20});
}

TEST_F(TestDSP_HashtableLookup, DuplicateKeysRejectedAtCreate) {
  ExpectSortedKeysRejectedAtCreate({kKey10, kKey20, kKey20});
}

TEST_F(TestDSP_HashtableLookup, UnsortedKeysRejectedAtRun) { ExpectRunRejectedWithKeys({kKey30, kKey10, kKey20}); }

TEST_F(TestDSP_HashtableLookup, InvalidKeyDtypeRejected) {
  ExpectCreateRejected(kNumberTypeFloat32, {"ten", "twenty"});
}

TEST_F(TestDSP_HashtableLookup, ValueCountMismatchRejected) { ExpectCreateRejected(kNumberTypeInt32, {"only-one"}); }

TEST_F(TestDSP_HashtableLookup, InvalidHitsDtypeRejected) { ExpectHitsDtypeRejected(kNumberTypeInt32); }

TEST_F(TestDSP_HashtableLookup, MultiFrameReuse) { RunMultiFrameCase(); }

}  // namespace mindspore::lite::dsp::test

#endif  // SUPPORT_FT04
