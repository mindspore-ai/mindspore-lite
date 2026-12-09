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
// Exercise the real Build -> LoadExternalWeights path with a fake NNRT API.

#include <gtest/gtest.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>  // NOLINT(build/c++17)
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include "backend/nnrt/models/single_graph_decoder.h"
#include "backend/nnrt/nnrt_config.h"
#include "backend/nnrt/nnrt_wrapper.h"
#include "manifest/msl_format.h"
#include "manifest/msl_package_reader.h"

namespace allocation_failure {
thread_local bool enabled = false;

class Scope {
 public:
  Scope() { enabled = true; }
  ~Scope() { enabled = false; }
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;
};
}  // namespace allocation_failure

void *operator new(size_t size) {
  if (allocation_failure::enabled) {
    throw std::bad_alloc();
  }
  if (void *result = std::malloc(size == 0 ? 1 : size)) {
    return result;
  }
  throw std::bad_alloc();
}

void *operator new[](size_t size) { return ::operator new(size); }
void operator delete(void *pointer) noexcept { std::free(pointer); }
void operator delete[](void *pointer) noexcept { std::free(pointer); }
#if defined(__cpp_sized_deallocation)
void operator delete(void *pointer, size_t) noexcept { std::free(pointer); }
void operator delete[](void *pointer, size_t) noexcept { std::free(pointer); }
#endif

namespace mslite {
namespace backend {
namespace nnrt {
namespace {

struct WeightRuntime {
  int compilation = 0;
  int executor = 0;
  int init_calls = 0;
  int output_desc_calls = 0;
  int init_result = 0;
  bool contract_queried = false;
  std::string directory;
  std::vector<char> bytes;
};
WeightRuntime runtime;

NNRTFunctions WeightApi() {
  NNRTFunctions api{};
  api.Compilation_ConstructWithOfflineModelBuffer = [](const void *, size_t) {
    return reinterpret_cast<OH_NNCompilation *>(&runtime.compilation);
  };
  api.Compilation_SetDevice = [](OH_NNCompilation *, size_t) { return 0; };
  api.Compilation_SetPerformanceMode = [](OH_NNCompilation *, NnrtPerformanceMode) { return 0; };
  api.HIAIOptions_SetAsyncModeEnable = [](OH_NNCompilation *, bool) { return 0; };
  api.Compilation_Build = [](OH_NNCompilation *) { return 0; };
  api.Compilation_Destroy = [](OH_NNCompilation **handle) { *handle = nullptr; };
  api.Executor_Construct = [](OH_NNCompilation *) { return reinterpret_cast<OH_NNExecutor *>(&runtime.executor); };
  api.Executor_Destroy = [](OH_NNExecutor **handle) { *handle = nullptr; };
  api.HIAIExecutor_InitWeights = [](OH_NNExecutor *, const char *directory) {
    ++runtime.init_calls;
    runtime.directory = directory;
    std::ifstream file(runtime.directory + "/SubGraph_0.weight", std::ios::binary);
    EXPECT_TRUE(file.is_open());
    runtime.bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    return runtime.init_result;
  };
  // Stop after successful weight initialization, before unrelated tensor setup.
  // Build returns false deliberately; tests also assert this boundary was reached.
  api.Executor_GetInputCount = [](const OH_NNExecutor *, size_t *) {
    runtime.contract_queried = true;
    return -1;
  };
  api.Executor_GetOutputCount = [](const OH_NNExecutor *, size_t *) { return -1; };
  return api;
}

class ExternalWeightExportTest : public ::testing::Test {
 protected:
  void SetUp() override {
    saved_api_ = NNRTWrapper::GetApi();
    runtime = {};
    NNRTWrapper::SetApiForTesting(WeightApi());
    std::string pattern = (std::filesystem::temp_directory_path() / "msl_export_XXXXXX").string();
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    const char *created = ::mkdtemp(name.data());
    ASSERT_NE(created, nullptr);
    root_ = created;
    constexpr int kVocabSize = 128;
    config_.vocab_size = kVocabSize;
    constexpr int kHiddenSize = 128;
    config_.hidden_size = kHiddenSize;
    config_.num_layers = 1;
    config_.num_key_value_heads = 1;
    config_.head_dim = kHiddenSize;
    constexpr int kMaxLength = 64;
    config_.max_length = kMaxLength;
    config_.chunk_size = kMaxLength;
    config_.single_file = true;
    config_.has_external_weights = true;
    config_.prefill_path = "npu_offline/x.omc";
    config_.package_root = root_ + "/model.msl";
    config_.om_weight_dir = "weights";
  }

  void TearDown() override {
    text_model_.reset();
    config_.package_reader.reset();
    NNRTWrapper::SetApiForTesting(saved_api_);
    if (!root_.empty()) {
      std::error_code error;
      std::filesystem::remove_all(root_, error);
      EXPECT_FALSE(error);
    }
  }

  void Prepare(size_t size, bool aligned = true) {
    const auto page_size = ::sysconf(_SC_PAGESIZE);
    ASSERT_GT(page_size, 0);
    payload_.resize(size);
    constexpr size_t kPayloadRepeatInterval = 251;
    for (size_t i = 0; i < size; ++i) {
      payload_[i] = static_cast<char>(i % kPayloadRepeatInterval);
    }
    using mslite_llm::msl_format::MslHeader;
    using mslite_llm::msl_format::MslResourceEntry;
    const uint32_t alignment = aligned ? static_cast<uint32_t>(page_size) : 1;
    MslHeader header{{'.', 'M', 'S', 'L'}, 1, 0, 2, alignment, 0};
    MslResourceEntry omc{};
    std::copy(config_.prefill_path.begin(), config_.prefill_path.end(), omc.name);
    omc.offset = page_size;
    omc.size = 1;
    MslResourceEntry weight{};
    std::copy(config_.external_weight_entry.begin(), config_.external_weight_entry.end(), weight.name);
    constexpr int kWeightPageIndex = 2;
    weight.offset = kWeightPageIndex * page_size + (aligned ? 0 : 1);
    weight.size = size;
    std::ofstream file(config_.package_root, std::ios::binary);
    const auto write_record = [&file](const void *bytes, std::streamsize size) {
      file.write(static_cast<const char *>(bytes), size);
    };
    write_record(&header, sizeof(header));
    write_record(&omc, sizeof(omc));
    write_record(&weight, sizeof(weight));
    file.seekp(omc.offset);
    file.put(0);
    file.seekp(weight.offset - 1);
    file.put(0);
    file.write(payload_.data(), static_cast<std::streamsize>(size));
    file.close();
    ASSERT_TRUE(file.good());
    config_.package_reader = std::make_shared<mslite_llm::MslPackageReader>();
    ASSERT_TRUE(config_.package_reader->Open(config_.package_root));
    ASSERT_TRUE(config_.package_reader->Mmap(config_.external_weight_entry, &data_, &size_));
  }

  void BuildAndCheckExport() {
    text_model_ = std::make_unique<SingleGraphDecoder>();
    EXPECT_FALSE(text_model_->Build(config_));
    ASSERT_EQ(runtime.init_calls, 1);
    EXPECT_TRUE(runtime.contract_queried);
    EXPECT_EQ(runtime.bytes, payload_);
    EXPECT_TRUE(std::equal(payload_.begin(), payload_.end(), reinterpret_cast<const char *>(data_)));
  }

  void BuildAndCheckRejected() {
    text_model_ = std::make_unique<SingleGraphDecoder>();
    EXPECT_FALSE(text_model_->Build(config_));
    EXPECT_EQ(runtime.init_calls, 0);
    EXPECT_FALSE(runtime.contract_queried);
  }

  // Run in a child: never alter the test runner's resource limits or signals.
  void RejectWriteWithFileLimit() {
    struct rlimit limit {};
    if (::getrlimit(RLIMIT_FSIZE, &limit) != 0) {
      constexpr int kGetLimitFailed = 2;
      ::_exit(kGetLimitFailed);
    }
    const struct rlimit original = limit;
    limit.rlim_cur = 0;
    if (std::signal(SIGXFSZ, SIG_IGN) == SIG_ERR || ::setrlimit(RLIMIT_FSIZE, &limit) != 0) {
      constexpr int kApplyLimitFailed = 3;
      ::_exit(kApplyLimitFailed);
    }
    std::ostringstream errors;
    auto *original_buffer = std::cerr.rdbuf(errors.rdbuf());
    bool built = false;
    {
      SingleGraphDecoder text_model;
      built = text_model.Build(config_);
    }
    if (::setrlimit(RLIMIT_FSIZE, &original) != 0) {
      constexpr int kRestoreLimitFailed = 4;
      ::_exit(kRestoreLimitFailed);
    }
    std::cerr.rdbuf(original_buffer);
    std::cerr << errors.str();
    ::_exit(!built && runtime.init_calls == 0 && !runtime.contract_queried ? 0 : 1);
  }

  std::string root_;
  NnrtConfig config_;
  NNRTFunctions saved_api_{};
  std::unique_ptr<SingleGraphDecoder> text_model_;
  std::vector<char> payload_;
  const uint8_t *data_{nullptr};
  size_t size_{0};
};

constexpr size_t kBytesCrossingChunkBoundary = 4194305;

TEST_F(ExternalWeightExportTest, PreservesBytesAcrossChunkBoundaries) {
  for (size_t bytes : {1UL, 4194303UL, 4194304UL, 4194305UL, 8388625UL}) {
    SCOPED_TRACE(bytes);
    text_model_.reset();
    runtime = {};
    ASSERT_NO_FATAL_FAILURE(Prepare(bytes));
    ASSERT_NO_FATAL_FAILURE(BuildAndCheckExport());
  }
}

TEST_F(ExternalWeightExportTest, ReclaimFailureStillExportsAllChunks) {
  constexpr size_t kBytesBeyondTwoChunks = 8388625;
  ASSERT_NO_FATAL_FAILURE(Prepare(kBytesBeyondTwoChunks, false));
  ASSERT_FALSE(config_.package_reader->Reclaim(config_.external_weight_entry));
  ASSERT_NO_FATAL_FAILURE(BuildAndCheckExport());
}

TEST_F(ExternalWeightExportTest, OpenFailureIsReported) {
  config_.external_weight_entry = "missing/SubGraph_0.weight";
  ASSERT_NO_FATAL_FAILURE(Prepare(1));
  BuildAndCheckRejected();
}

TEST_F(ExternalWeightExportTest, BufferedFlushFailureIsReported) {
  ASSERT_NO_FATAL_FAILURE(Prepare(1));
  ASSERT_EXIT(RejectWriteWithFileLimit(), ::testing::ExitedWithCode(0), "Failed to close extracted external weight");
}

TEST_F(ExternalWeightExportTest, LargeWriteFailureIsReported) {
  ASSERT_NO_FATAL_FAILURE(Prepare(kBytesCrossingChunkBoundary));
  ASSERT_EXIT(RejectWriteWithFileLimit(), ::testing::ExitedWithCode(0), "Failed to extract external weight");
}

TEST_F(ExternalWeightExportTest, ExtractsAndRemovesTemporaryWeightFile) {
  ASSERT_NO_FATAL_FAILURE(Prepare(kBytesCrossingChunkBoundary));
  ASSERT_NO_FATAL_FAILURE(BuildAndCheckExport());
  const auto directory = std::filesystem::path(runtime.directory).parent_path();
  ASSERT_TRUE(std::filesystem::exists(directory / "weights/SubGraph_0.weight"));
  text_model_.reset();
  EXPECT_FALSE(std::filesystem::exists(directory));
}

TEST_F(ExternalWeightExportTest, RemovesNestedWeightsWithoutAllocating) {
  config_.om_weight_dir = "weights/nested";
  ASSERT_NO_FATAL_FAILURE(Prepare(32));
  ASSERT_NO_FATAL_FAILURE(BuildAndCheckExport());
  const auto directory = std::filesystem::path(runtime.directory).parent_path().parent_path();
  ASSERT_TRUE(std::filesystem::exists(directory / "weights/nested/SubGraph_0.weight"));
  {
    allocation_failure::Scope fail_allocations;
    text_model_.reset();
  }
  EXPECT_FALSE(std::filesystem::exists(directory));
}

TEST_F(ExternalWeightExportTest, MissingEntryAndReaderAreRejected) {
  ASSERT_NO_FATAL_FAILURE(Prepare(1));
  config_.external_weight_entry = "missing";
  BuildAndCheckRejected();
  config_.package_reader.reset();
  BuildAndCheckRejected();
}

TEST_F(ExternalWeightExportTest, EmptyWeightIsRejected) {
  ASSERT_NO_FATAL_FAILURE(Prepare(0));
  BuildAndCheckRejected();
}

TEST_F(ExternalWeightExportTest, RejectsLoraSizeBeyondInt32BeforeLoadingWeights) {
  ASSERT_NO_FATAL_FAILURE(Prepare(1));
  config_.has_lora = true;
  config_.lora_weight_bytes = static_cast<size_t>(std::numeric_limits<int32_t>::max());
  ASSERT_NO_FATAL_FAILURE(BuildAndCheckExport());
  text_model_.reset();
  runtime = {};
  ++config_.lora_weight_bytes;
  BuildAndCheckRejected();
}

TEST_F(ExternalWeightExportTest, MissingInputNameApiRejectsLoraButPreservesLegacyFallback) {
  ASSERT_NO_FATAL_FAILURE(Prepare(1));
  auto api = WeightApi();
  api.Executor_GetOutputCount = [](const OH_NNExecutor *, size_t *count) {
    *count = 1;
    return 0;
  };
  api.Executor_CreateOutputTensorDesc = [](const OH_NNExecutor *, size_t) -> NN_TensorDesc * {
    ++runtime.output_desc_calls;
    return nullptr;
  };
  api.Executor_CreateInputTensorDesc = [](const OH_NNExecutor *, size_t) -> NN_TensorDesc * { return nullptr; };
  api.TensorDesc_Destroy = [](NN_TensorDesc **) { return 0; };
  api.TensorDesc_GetShape = [](const NN_TensorDesc *, int32_t **, size_t *) { return -1; };
  config_.has_lora = true;
  config_.lora_weight_bytes = 32;
  api.Executor_GetInputCount = [](const OH_NNExecutor *, size_t *count) {
    *count = 10;
    return 0;
  };
  NNRTWrapper::SetApiForTesting(api);
  text_model_ = std::make_unique<SingleGraphDecoder>();
  EXPECT_FALSE(text_model_->Build(config_));
  EXPECT_EQ(runtime.output_desc_calls, 0);

  text_model_.reset();
  config_.has_lora = false;
  api.Executor_GetInputCount = [](const OH_NNExecutor *, size_t *count) {
    *count = 9;
    return 0;
  };
  NNRTWrapper::SetApiForTesting(api);
  text_model_ = std::make_unique<SingleGraphDecoder>();
  EXPECT_FALSE(text_model_->Build(config_));
  EXPECT_EQ(runtime.output_desc_calls, 1);
}

TEST_F(ExternalWeightExportTest, InitWeightsFailureStopsBuildAndCleansExport) {
  ASSERT_NO_FATAL_FAILURE(Prepare(kBytesCrossingChunkBoundary));
  runtime.init_result = -1;
  text_model_ = std::make_unique<SingleGraphDecoder>();
  EXPECT_FALSE(text_model_->Build(config_));
  EXPECT_EQ(runtime.init_calls, 1);
  EXPECT_EQ(runtime.bytes, payload_);
  EXPECT_FALSE(runtime.contract_queried);
  const auto directory = std::filesystem::path(runtime.directory).parent_path();
  ASSERT_FALSE(directory.empty());
  text_model_.reset();
  EXPECT_FALSE(std::filesystem::exists(directory));
}

}  // namespace
}  // namespace nnrt
}  // namespace backend
}  // namespace mslite
