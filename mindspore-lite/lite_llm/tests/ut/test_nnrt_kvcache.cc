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
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "backend/common/backend.h"
#include "backend/nnrt/nnrt_config.h"
#include "backend/nnrt/nnrt_embedding.h"
#include "backend/nnrt/nnrt_graph.h"
#include "backend/nnrt/nnrt_kvcache.h"
#include "backend/nnrt/nnrt_wrapper.h"
#include "manifest/msl_package_reader.h"
#include "sampler/sampler_npu.h"
#include "include/securec.h"

#define private public
#include "backend/nnrt/models/single_graph_decoder.h"
#undef private

namespace {
bool fail_clear = false;
int TestMemset(void *buffer, size_t size, int value, size_t count) {
  if (fail_clear) {
    return 1;
  }
  return memset_s(buffer, size, value, count);
}
}  // namespace

#define memset_s TestMemset
#include "backend/nnrt/nnrt_kvcache.cc"  // NOLINT(build/include)
#undef memset_s

struct NN_TensorDesc {};
struct NN_Tensor {
  std::vector<unsigned char> bytes = std::vector<unsigned char>(8, 0x7f);
};

namespace mslite {
namespace backend {
namespace nnrt {
namespace {

bool null_buffer = false;
int executor_handle;

NNRTFunctions FakeApi() {
  NNRTFunctions api{};
  api.Executor_CreateInputTensorDesc = [](const OH_NNExecutor *, size_t) { return new NN_TensorDesc; };
  api.TensorDesc_SetShape = [](NN_TensorDesc *, const int32_t *, size_t) { return 0; };
  api.TensorDesc_SetDataType = [](NN_TensorDesc *, int32_t) { return 0; };
  api.TensorDesc_Destroy = [](NN_TensorDesc **desc) {
    delete *desc;
    *desc = nullptr;
    return 0;
  };
  api.Tensor_Create = [](size_t, NN_TensorDesc *) { return new NN_Tensor; };
  api.Tensor_Destroy = [](NN_Tensor **tensor) {
    delete *tensor;
    *tensor = nullptr;
    return 0;
  };
  api.Tensor_GetDataBuffer = [](const NN_Tensor *tensor) -> void * {
    return null_buffer ? nullptr : const_cast<unsigned char *>(tensor->bytes.data());
  };
  return api;
}

class KVCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    saved_ = NNRTWrapper::GetApi();
    null_buffer = false;
    fail_clear = false;
    NNRTWrapper::SetApiForTesting(FakeApi());
  }
  void TearDown() override { NNRTWrapper::SetApiForTesting(saved_); }
  OH_NNExecutor *Executor() { return reinterpret_cast<OH_NNExecutor *>(&executor_handle); }
  NNRTFunctions saved_{};
};

TEST_F(KVCacheTest, AllocRejectsUnavailableBufferAndClearFailure) {
  KVCacheManager cache;
  null_buffer = true;
  EXPECT_FALSE(cache.Alloc(1, 1, 2, 2, 0, Executor()));
  EXPECT_EQ(cache.NumLayers(), 0U);
  null_buffer = false;
  fail_clear = true;
  EXPECT_FALSE(cache.Alloc(1, 1, 2, 2, 0, Executor()));
  EXPECT_EQ(cache.NumLayers(), 0U);
}

TEST_F(KVCacheTest, ResetClearsBothCachesAndReportsFailures) {
  KVCacheManager cache;
  ASSERT_TRUE(cache.Alloc(1, 1, 2, 2, 0, Executor()));
  auto *key = cache.GetKeyTensor(0);
  auto *value = cache.GetValueTensor(0);
  std::fill(key->bytes.begin(), key->bytes.end(), 0x42);
  std::fill(value->bytes.begin(), value->bytes.end(), 0x42);
  null_buffer = true;
  EXPECT_FALSE(cache.Reset());
  null_buffer = false;
  fail_clear = true;
  EXPECT_FALSE(cache.Reset());
  fail_clear = false;
  ASSERT_TRUE(cache.Reset());
  EXPECT_EQ(key->bytes, std::vector<unsigned char>(8, 0));
  EXPECT_EQ(value->bytes, std::vector<unsigned char>(8, 0));
}

TEST_F(KVCacheTest, DecoderPropagatesResetFailureUntilExplicitResetSucceeds) {
  SingleGraphDecoder decoder;
  decoder.nn_executor_ = Executor();
  ASSERT_TRUE(decoder.kv_cache_manager_.Alloc(1, 1, 2, 2, 0, Executor()));
  decoder.history_ = 3;
  decoder.sequence_ready_ = true;
  null_buffer = true;
  EXPECT_FALSE(decoder.Reset());
  EXPECT_EQ(decoder.history_, 3);
  EXPECT_TRUE(decoder.sequence_ready_);
  null_buffer = false;
  fail_clear = true;
  EXPECT_FALSE(decoder.Reset());
  fail_clear = false;
  EXPECT_TRUE(decoder.Reset());
  EXPECT_EQ(decoder.history_, 0);
  EXPECT_FALSE(decoder.sequence_ready_);
}

}  // namespace

TEST_F(KVCacheTest, EmbeddingStopsWhenCacheCannotBeCleared) {
  SingleGraphDecoder decoder;
  decoder.nn_executor_ = Executor();
  decoder.is_embedding_ = true;
  decoder.history_ = 3;
  ASSERT_TRUE(decoder.kv_cache_manager_.Alloc(1, 1, 2, 2, 0, Executor()));
  null_buffer = true;
  std::vector<float> output;
  EXPECT_FALSE(decoder.EmbedWithPlan({1}, NnrtChunkPlan{}, &output));
  EXPECT_EQ(decoder.history_, 3);
}
}  // namespace nnrt
}  // namespace backend
}  // namespace mslite
