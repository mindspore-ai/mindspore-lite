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
#include "backend/nnrt/nnrt_graph.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>

#include "backend/nnrt/nnrt_log.h"
#include "include/securec.h"
#include "manifest/msl_package_reader.h"

namespace {
constexpr mode_t kExtractedDirectoryMode = 0755;
constexpr char kWeightExtension[] = ".weight";
constexpr size_t kWeightExtensionLength = sizeof(kWeightExtension) - 1;
std::string DirName(const std::string &path) {
  const size_t slash = path.find_last_of("/\\");
  return slash == std::string::npos ? "." : path.substr(0, slash);
}

std::string BaseName(const std::string &path) {
  const size_t slash = path.find_last_of("/\\");
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

bool EnsureDir(const std::string &path) {
  if (path.empty()) {
    return false;
  }
  size_t offset = path.front() == '/' ? 1 : 0;
  while (offset <= path.size()) {
    const size_t slash = path.find('/', offset);
    const std::string part = path.substr(0, slash);
    if (!part.empty() && ::mkdir(part.c_str(), kExtractedDirectoryMode) != 0 && errno != EEXIST) {
      return false;
    }
    if (slash == std::string::npos) {
      break;
    }
    offset = slash + 1;
  }
  return true;
}

bool MakeTempDir(const std::string &parent, const std::string &prefix, std::string *result) {
  std::string pattern = parent + "/" + prefix + "XXXXXX";
  if (::mkdtemp(pattern.data()) == nullptr) {
    return false;
  }
  result->swap(pattern);
  return true;
}

bool SafePackagePath(const std::string &path) {
  if (path.empty() || path.front() == '/' || path.find('\\') != std::string::npos ||
      path.find(':') != std::string::npos) {
    return false;
  }
  size_t start = 0;
  while (start < path.size()) {
    const size_t slash = path.find('/', start);
    const std::string component = path.substr(start, slash - start);
    if (component.empty() || component == "." || component == "..") {
      return false;
    }
    if (slash == std::string::npos) {
      return true;
    }
    start = slash + 1;
  }
  return false;
}
}  // namespace

namespace mslite {
namespace backend {
namespace nnrt {

NnrtGraph::~NnrtGraph() { Reset(); }

void NnrtGraph::Reset() {
  const auto &api = NNRTWrapper::GetApi();
  for (auto *tensor : tensors_) {
    if (tensor != nullptr && api.Tensor_Destroy != nullptr) {
      api.Tensor_Destroy(&tensor);
    }
  }
  tensors_.clear();
  tensor_capacities_.clear();
  if (executor_ != nullptr && api.Executor_Destroy != nullptr) {
    api.Executor_Destroy(&executor_);
  }
  if (compilation_ != nullptr && api.Compilation_Destroy != nullptr) {
    api.Compilation_Destroy(&compilation_);
  }
  if (model_mapping_ != nullptr) {
    ::munmap(model_mapping_, model_mapping_size_);
  }
  model_mapping_ = nullptr;
  model_mapping_size_ = 0;
  for (auto it = temp_weight_files_.rbegin(); it != temp_weight_files_.rend(); ++it) {
    ::unlink(it->c_str());
  }
  temp_weight_files_.clear();
  if (!temp_weight_dir_.empty()) {
    while (temp_weight_leaf_dir_.size() > temp_weight_dir_.size()) {
      ::rmdir(temp_weight_leaf_dir_.c_str());
      temp_weight_leaf_dir_.resize(temp_weight_leaf_dir_.find_last_of('/'));
    }
    ::rmdir(temp_weight_dir_.c_str());
    temp_weight_dir_.clear();
    temp_weight_leaf_dir_.clear();
  }
  if (!temp_model_file_.empty()) {
    ::unlink(temp_model_file_.c_str());
  }
  if (!temp_model_dir_.empty()) {
    ::rmdir(temp_model_dir_.c_str());
  }
  temp_model_file_.clear();
  temp_model_dir_.clear();
  source_ = NnrtGraphSource{};
}

bool NnrtGraph::Build(const NnrtGraphSource &source) {
  Reset();
  if (source.model_path.empty()) {
    return false;
  }
  if (!source.weight_entry.empty() &&
      ((!source.extract_sibling_weights && BaseName(source.weight_entry) != source.weight_entry) ||
       (source.package_reader != nullptr && (!SafePackagePath(source.weight_entry) ||
                                             (!source.weight_dir.empty() && !SafePackagePath(source.weight_dir)))))) {
    MS_LOG(ERROR) << "Invalid packaged weight path: " << source.weight_entry;
    return false;
  }
  source_ = source;
  if (!ConstructCompilation() || !ConfigureAndBuild()) {
    return false;
  }
  const auto &api = NNRTWrapper::GetApi();
  executor_ = api.Executor_Construct(compilation_);
  if (executor_ == nullptr || !LoadWeights()) {
    MS_LOG(ERROR) << "NNRT graph executor or external weights failed for " << source_.model_path;
    return false;
  }
  ReclaimModelPages();
  return true;
}

bool NnrtGraph::MapModelFile() {
  const int fd = ::open(source_.model_path.c_str(), O_RDONLY);
  if (fd < 0) {
    return false;
  }
  struct stat st {};
  const bool valid =
    ::fstat(fd, &st) == 0 && st.st_size > 0 && static_cast<uintmax_t>(st.st_size) <= std::numeric_limits<size_t>::max();
  if (valid) {
    model_mapping_size_ = static_cast<size_t>(st.st_size);
    model_mapping_ = ::mmap(nullptr, model_mapping_size_, PROT_READ, MAP_PRIVATE, fd, 0);
  }
  ::close(fd);
  if (model_mapping_ == MAP_FAILED) {
    model_mapping_ = nullptr;
  }
  if (model_mapping_ == nullptr) {
    model_mapping_size_ = 0;
  }
  return model_mapping_ != nullptr;
}

bool NnrtGraph::ConstructCompilation() {
  const auto &api = NNRTWrapper::GetApi();
  if (source_.package_reader != nullptr) {
    const uint8_t *data = nullptr;
    size_t size = 0;
    if (api.Compilation_ConstructWithOfflineModelBuffer == nullptr ||
        !source_.package_reader->Mmap(source_.model_path, &data, &size) || data == nullptr || size == 0) {
      MS_LOG(ERROR) << "Cannot mmap packaged graph " << source_.model_path;
      return false;
    }
    compilation_ = api.Compilation_ConstructWithOfflineModelBuffer(data, size);
  } else {
    if (api.Compilation_ConstructWithOfflineModelBuffer != nullptr && MapModelFile()) {
      compilation_ = api.Compilation_ConstructWithOfflineModelBuffer(model_mapping_, model_mapping_size_);
    }
    if (compilation_ == nullptr && api.Compilation_ConstructWithOfflineModelFile != nullptr) {
      compilation_ = api.Compilation_ConstructWithOfflineModelFile(source_.model_path.c_str());
    }
  }
  if (compilation_ == nullptr) {
    MS_LOG(ERROR) << "Cannot construct graph " << source_.model_path;
  }
  return compilation_ != nullptr;
}

bool NnrtGraph::ConfigureAndBuild() {
  const auto &api = NNRTWrapper::GetApi();
  auto configure = [&]() {
    if (api.Compilation_SetDevice(compilation_, source_.device_id) != 0) {
      return false;
    }
    if (source_.extreme_performance &&
        api.Compilation_SetPerformanceMode(compilation_, NnrtPerformanceMode::kExtreme) != 0) {
      return false;
    }
    if (api.HIAIOptions_SetAsyncModeEnable(compilation_, false) != 0) {
      return false;
    }
    const char *profiling_dir = std::getenv("MSLITE_LLM_PROFILING_DIR");
    if (profiling_dir != nullptr && profiling_dir[0] != '\0' && source_.extreme_performance) {
      struct stat st {};
      if (api.HIAIOptions_SetOmOptions == nullptr || (::mkdir(profiling_dir, 0700) != 0 && errno != EEXIST) ||
          ::stat(profiling_dir, &st) != 0 || !S_ISDIR(st.st_mode) || ::access(profiling_dir, W_OK | X_OK) != 0 ||
          api.HIAIOptions_SetOmOptions(compilation_, 1, profiling_dir) != 0) {
        return false;
      }
    }
    return true;
  };
  if (!configure()) {
    MS_LOG(ERROR) << "NNRT graph configuration failed for " << source_.model_path;
    return false;
  }
  if (api.Compilation_Build(compilation_) == 0) {
    return true;
  }
  if (source_.package_reader != nullptr && BuildFromExtractedFile()) {
    return true;
  }
  MS_LOG(ERROR) << "NNRT Compilation_Build failed for " << source_.model_path;
  return false;
}

bool NnrtGraph::BuildFromExtractedFile() {
  const auto &api = NNRTWrapper::GetApi();
  if (api.Compilation_ConstructWithOfflineModelFile == nullptr || source_.package_root.empty()) {
    return false;
  }
  const uint8_t *data = nullptr;
  size_t size = 0;
  if (!source_.package_reader->Mmap(source_.model_path, &data, &size) || data == nullptr || size == 0 ||
      !MakeTempDir(DirName(source_.package_root), ".msl_omc_", &temp_model_dir_)) {
    return false;
  }
  temp_model_file_ = temp_model_dir_ + "/" + BaseName(source_.model_path);
  std::ofstream out(temp_model_file_, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
  out.close();
  if (!out.good()) {
    return false;
  }
  api.Compilation_Destroy(&compilation_);
  compilation_ = api.Compilation_ConstructWithOfflineModelFile(temp_model_file_.c_str());
  if (compilation_ == nullptr) {
    return false;
  }
  if (api.Compilation_SetDevice(compilation_, source_.device_id) != 0 ||
      api.HIAIOptions_SetAsyncModeEnable(compilation_, false) != 0) {
    return false;
  }
  // Keep the file fallback's original device behavior: only the buffer build
  // uses the optional performance and profiling configuration.
  if (api.Compilation_Build(compilation_) != 0) {
    return false;
  }
  MS_LOG(INFO) << "Built graph through file API fallback: " << source_.model_path;
  return true;
}

bool NnrtGraph::ExtractWeight(const std::string &entry) {
  if (!SafePackagePath(entry)) {
    return false;
  }
  const uint8_t *data = nullptr;
  size_t size = 0;
  if (!source_.package_reader->Mmap(entry, &data, &size) || data == nullptr || size == 0) {
    return false;
  }
  const std::string relative_dir = source_.weight_dir.empty() ? DirName(source_.weight_entry) : source_.weight_dir;
  const std::string path = temp_weight_dir_ + "/" + relative_dir + "/" + BaseName(entry);
  temp_weight_files_.push_back(path);
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    MS_LOG(ERROR) << "Failed to open extracted external weight: " << path;
    return false;
  }
  constexpr size_t kChunk = 4 * 1024 * 1024;
  for (size_t offset = 0; offset < size; offset += std::min(kChunk, size - offset)) {
    const size_t bytes = std::min(kChunk, size - offset);
    out.write(reinterpret_cast<const char *>(data + offset), static_cast<std::streamsize>(bytes));
    if (!out.good()) {
      MS_LOG(ERROR) << "Failed to extract external weight: " << path;
      return false;
    }
    source_.package_reader->Reclaim(entry);
  }
  out.close();
  if (!out.good()) {
    MS_LOG(ERROR) << "Failed to close extracted external weight: " << path;
    return false;
  }
  return true;
}

bool NnrtGraph::LoadWeights() {
  if (source_.weight_entry.empty()) {
    return true;
  }
  const auto &api = NNRTWrapper::GetApi();
  if (api.HIAIExecutor_InitWeights == nullptr) {
    return false;
  }
  std::string directory = source_.weight_dir;
  if (source_.package_reader != nullptr) {
    if (source_.package_root.empty() ||
        !MakeTempDir(DirName(source_.package_root), ".msl_weights_", &temp_weight_dir_)) {
      return false;
    }
    const std::string relative_dir = source_.weight_dir.empty() ? DirName(source_.weight_entry) : source_.weight_dir;
    directory = temp_weight_dir_ + "/" + relative_dir;
    temp_weight_leaf_dir_ = directory;
    if (!EnsureDir(directory) || !ExtractWeight(source_.weight_entry)) {
      return false;
    }
    if (source_.extract_sibling_weights) {
      const auto &entries = source_.package_reader->entries();
      if (std::any_of(entries.begin(), entries.end(), [this](const auto &item) {
            const std::string &name = item.name;
            const std::string base = BaseName(name);
            return name != source_.weight_entry && DirName(name) == DirName(source_.weight_entry) &&
                   base.rfind("SubGraph_", 0) == 0 && base.size() > kWeightExtensionLength &&
                   base.compare(base.size() - kWeightExtensionLength, kWeightExtensionLength, kWeightExtension) == 0 &&
                   !ExtractWeight(name);
          })) {
        return false;
      }
    }
  }
  const std::string weight_path = directory + "/" + BaseName(source_.weight_entry);
  struct stat st {};
  if (::stat(weight_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
    return false;
  }
  return api.HIAIExecutor_InitWeights(executor_, directory.c_str()) == 0;
}

void NnrtGraph::ReclaimModelPages() const {
  if (source_.package_reader != nullptr) {
    source_.package_reader->Reclaim(source_.model_path);
  } else if (model_mapping_ != nullptr) {
    ::madvise(model_mapping_, model_mapping_size_, MADV_DONTNEED);
  }
}

NN_Tensor *NnrtGraph::CreateTensor(NN_TensorDesc *desc) {
  if (desc == nullptr) {
    return nullptr;
  }
  const auto &api = NNRTWrapper::GetApi();
  size_t capacity = 0;
  const bool known_capacity = api.TensorDesc_GetByteSize != nullptr && api.TensorDesc_GetByteSize(desc, &capacity) == 0;
  NN_Tensor *tensor = api.Tensor_Create(source_.device_id, desc);
  api.TensorDesc_Destroy(&desc);
  if (tensor != nullptr) {
    OwnTensor(tensor);
    if (known_capacity && capacity != 0) {
      tensor_capacities_[tensor] = capacity;
    }
  }
  return tensor;
}

NN_Tensor *NnrtGraph::CreateInputTensor(size_t index, const int32_t *shape, size_t rank, int32_t dtype,
                                        size_t expected_bytes) {
  if (executor_ == nullptr || shape == nullptr || rank == 0) {
    return nullptr;
  }
  const auto &api = NNRTWrapper::GetApi();
  NN_TensorDesc *desc = api.Executor_CreateInputTensorDesc(executor_, index);
  if (desc == nullptr) {
    MS_LOG(ERROR) << "CreateInputTensorDesc " << index << " failed";
    return nullptr;
  }
  // Constant input size belongs to the compiled graph. Check before setting
  // the original ONNX rank, which NNRT can pad in the reported descriptor.
  size_t graph_bytes = 0;
  if (expected_bytes != 0 && api.TensorDesc_GetByteSize != nullptr &&
      api.TensorDesc_GetByteSize(desc, &graph_bytes) == 0 && graph_bytes != 0 && graph_bytes != expected_bytes) {
    MS_LOG(ERROR) << "Input " << index << " graph size " << graph_bytes << " != configured size " << expected_bytes;
    api.TensorDesc_Destroy(&desc);
    return nullptr;
  }
  if (api.TensorDesc_SetShape(desc, shape, rank) != 0 || api.TensorDesc_SetDataType(desc, dtype) != 0) {
    MS_LOG(ERROR) << "TensorDesc config failed for input " << index;
    api.TensorDesc_Destroy(&desc);
    return nullptr;
  }
  NN_Tensor *tensor = CreateTensor(desc);
  if (tensor == nullptr) {
    MS_LOG(ERROR) << "Tensor_Create failed for input " << index;
  }
  return tensor;
}

NN_Tensor *NnrtGraph::CreateOutputTensor(size_t index, const int32_t *fallback_shape, size_t fallback_rank,
                                         int32_t fallback_dtype, bool force_shape, int32_t *actual_dtype,
                                         size_t *elements) {
  if (executor_ == nullptr) {
    return nullptr;
  }
  const auto &api = NNRTWrapper::GetApi();
  NN_TensorDesc *desc = api.Executor_CreateOutputTensorDesc(executor_, index);
  if (desc == nullptr) {
    MS_LOG(ERROR) << "CreateOutputTensorDesc " << index << " failed";
    return nullptr;
  }
  int32_t dtype = fallback_dtype;
  if (api.TensorDesc_GetDataType == nullptr || api.TensorDesc_GetDataType(desc, &dtype) != 0) {
    MS_LOG(WARNING) << "NNRT cannot report output " << index << " dtype; assuming " << fallback_dtype;
    dtype = fallback_dtype;
  }
  int32_t *shape = nullptr;
  size_t rank = 0;
  size_t element_count = 1;
  const bool valid =
    api.TensorDesc_GetShape(desc, &shape, &rank) == 0 && TensorElementCount(shape, rank, &element_count);
  if (force_shape || !valid) {
    if (!force_shape) {
      MS_LOG(WARNING) << "NNRT cannot report output " << index << " shape; using fallback";
    }
    if (fallback_shape == nullptr || fallback_rank == 0 ||
        api.TensorDesc_SetShape(desc, fallback_shape, fallback_rank) != 0 ||
        api.TensorDesc_SetDataType(desc, fallback_dtype) != 0) {
      api.TensorDesc_Destroy(&desc);
      return nullptr;
    }
    dtype = fallback_dtype;
    if (!TensorElementCount(fallback_shape, fallback_rank, &element_count)) {
      api.TensorDesc_Destroy(&desc);
      return nullptr;
    }
  }
  NN_Tensor *tensor = CreateTensor(desc);
  if (tensor == nullptr) {
    return nullptr;
  }
  if (actual_dtype != nullptr) {
    *actual_dtype = dtype;
  }
  if (elements != nullptr) {
    *elements = element_count;
  }
  return tensor;
}

void NnrtGraph::OwnTensor(NN_Tensor *tensor) {
  if (tensor != nullptr && std::find(tensors_.begin(), tensors_.end(), tensor) == tensors_.end()) {
    tensors_.push_back(tensor);
  }
}

uint8_t *NnrtGraph::GetTensorBuffer(NN_Tensor *tensor, size_t bytes) const {
  const auto capacity = tensor_capacities_.find(tensor);
  if (tensor == nullptr || bytes == 0 || (capacity != tensor_capacities_.end() && bytes > capacity->second)) {
    MS_LOG(ERROR) << "Invalid tensor upload capacity";
    return nullptr;
  }
  auto *buffer = static_cast<uint8_t *>(NNRTWrapper::GetApi().Tensor_GetDataBuffer(tensor));
  if (buffer == nullptr) {
    MS_LOG(ERROR) << "Tensor has no CPU-accessible buffer";
  }
  return buffer;
}

bool NnrtGraph::WriteTensor(NN_Tensor *tensor, const void *data, size_t bytes) const {
  if (tensor == nullptr || data == nullptr || bytes == 0) {
    MS_LOG(ERROR) << "WriteTensor: invalid argument (null tensor/data or zero size)";
    return false;
  }
  const auto capacity = tensor_capacities_.find(tensor);
  if (capacity != tensor_capacities_.end() && bytes > capacity->second) {
    MS_LOG(ERROR) << "WriteTensor: size " << bytes << " exceeds tensor capacity " << capacity->second;
    return false;
  }
  void *dst = NNRTWrapper::GetApi().Tensor_GetDataBuffer(tensor);
  if (dst == nullptr) {
    MS_LOG(ERROR) << "WriteTensor: null data buffer";
    return false;
  }
  if (memcpy_s(dst, bytes, data, bytes) != EOK) {
    MS_LOG(ERROR) << "WriteTensor: copy failure";
    return false;
  }
  return true;
}

bool NnrtGraph::Run(std::vector<NN_Tensor *> &inputs, std::vector<NN_Tensor *> &outputs) const {
  if (executor_ == nullptr) {
    return false;
  }
  auto &api = NNRTWrapper::GetApi();
  return api.Executor_RunSync(executor_, inputs.data(), inputs.size(), outputs.data(), outputs.size()) == 0;
}

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite
