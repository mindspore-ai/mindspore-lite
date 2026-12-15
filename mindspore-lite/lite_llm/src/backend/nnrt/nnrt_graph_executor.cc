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
#include "backend/nnrt/nnrt_graph_executor.h"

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
#include <numeric>

#include "backend/nnrt/nnrt_log.h"
#include "backend/nnrt/nnrt_wrapper.h"
#include "include/securec.h"
#include "manifest/msl_package_reader.h"

namespace mslite_llm {
namespace {

namespace nnrt = mslite::backend::nnrt;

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

int32_t ToOhNnDType(TensorDtype dtype) {
  switch (dtype) {
    case TensorDtype::kInt32:
      return kOhNnInt32;
    case TensorDtype::kFp16:
      return kOhNnFloat16;
    case TensorDtype::kFp32:
      return kOhNnFloat32;
    case TensorDtype::kUint8:
      return kOhNnUint8;
    case TensorDtype::kInt8:
      return kOhNnInt8;
  }
  return -1;
}

size_t ShapeBytes(const std::vector<int64_t> &shape, TensorDtype dtype) {
  return std::accumulate(shape.begin(), shape.end(), TensorDtypeSize(dtype),
                         [](size_t bytes, int64_t dim) { return bytes * static_cast<size_t>(dim); });
}

size_t OhNnDTypeSize(int32_t dtype) {
  constexpr size_t kInt8Bytes = 1;
  constexpr size_t kInt32Bytes = 4;
  constexpr size_t kFp16Bytes = 2;
  if (dtype == kOhNnInt8 || dtype == kOhNnUint8) {
    return kInt8Bytes;
  }
  return dtype == kOhNnInt32 || dtype == kOhNnFloat32 ? kInt32Bytes : kFp16Bytes;
}

bool TensorElementCount(const int32_t *shape, size_t rank, size_t *elements) {
  if (shape == nullptr || rank == 0) {
    return false;
  }
  *elements = 1;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] <= 0 || *elements > std::numeric_limits<size_t>::max() / static_cast<size_t>(shape[i])) {
      return false;
    }
    *elements *= static_cast<size_t>(shape[i]);
  }
  return true;
}

}  // namespace

// The NPU is selected by name (HIAI_F), as the former backend did; the device id
// of the plan is the fallback for devices that do not expose one.
size_t SelectDeviceId(size_t fallback) {
  const auto &api = nnrt::NNRTWrapper::GetApi();
  if (api.NNDevice_GetAllDevicesID == nullptr || api.NNDevice_GetName == nullptr) {
    MS_LOG(ERROR) << "NNDevice_GetAllDevicesID or NNDevice_GetName is unavailable";
    return fallback;
  }
  const size_t *device_list = nullptr;
  uint32_t device_count = 0;
  if (api.NNDevice_GetAllDevicesID(&device_list, &device_count) != 0 || device_list == nullptr || device_count == 0) {
    MS_LOG(ERROR) << "NNDevice_GetAllDevicesID failed";
    return fallback;
  }
  for (uint32_t i = 0; i < device_count; ++i) {
    const char *name = nullptr;
    if (api.NNDevice_GetName(device_list[i], &name) == 0 && name != nullptr && std::string(name) == "HIAI_F") {
      MS_LOG(INFO) << "Selected device HIAI_F with ID " << device_list[i];
      return device_list[i];
    }
  }
  return fallback;
}

NnrtGraphExecutor::~NnrtGraphExecutor() { Release(); }

void NnrtGraphExecutor::Release() {
  const auto &api = nnrt::NNRTWrapper::GetApi();
  auto destroy = [&api](std::vector<void *> &tensors) {
    for (void *tensor : tensors) {
      if (tensor != nullptr && api.Tensor_Destroy != nullptr) {
        api.Tensor_Destroy(reinterpret_cast<NN_Tensor **>(&tensor));
      }
    }
    tensors.clear();
  };
  for (auto &set : gears_) {
    destroy(set.owned_outputs);
    destroy(set.owned_inputs);
  }
  gears_.clear();
  inplace_inputs_.clear();
  shared_inputs_.clear();
  if (executor_ != nullptr && api.Executor_Destroy != nullptr) {
    api.Executor_Destroy(&executor_);
  }
  executor_ = nullptr;
  if (compilation_ != nullptr && api.Compilation_Destroy != nullptr) {
    api.Compilation_Destroy(&compilation_);
  }
  compilation_ = nullptr;
  if (model_mapping_ != nullptr) {
    ::munmap(model_mapping_, model_mapping_size_);
  }
  model_mapping_ = nullptr;
  model_mapping_size_ = 0;
  for (auto it = temp_weight_files_.rbegin(); it != temp_weight_files_.rend(); ++it) {
    ::unlink(it->c_str());
  }
  temp_weight_files_.clear();
  for (auto it = weight_dirs_.rbegin(); it != weight_dirs_.rend(); ++it) {
    ::rmdir(it->c_str());
  }
  weight_dirs_.clear();
  if (!temp_weight_dir_.empty()) {
    ::rmdir(temp_weight_dir_.c_str());
    temp_weight_dir_.clear();
  }
  if (!temp_model_file_.empty()) {
    ::unlink(temp_model_file_.c_str());
    temp_model_file_.clear();
  }
  if (!temp_model_dir_.empty()) {
    ::rmdir(temp_model_dir_.c_str());
    temp_model_dir_.clear();
  }
  has_previous_ = false;
  previous_inputs_.clear();
  previous_outputs_.clear();
}

void NnrtGraphExecutor::MapModelFile() {
  const int fd = ::open(model_path_.c_str(), O_RDONLY);
  if (fd < 0) {
    return;
  }
  struct stat st {};
  if (::fstat(fd, &st) == 0 && st.st_size > 0 &&
      static_cast<uintmax_t>(st.st_size) <= std::numeric_limits<size_t>::max()) {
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
}

MSLlmStatus NnrtGraphExecutor::ConstructCompilation(const nnrt::NNRTFunctions &api, const MslPackageReader *reader) {
  if (reader != nullptr) {
    const uint8_t *data = nullptr;
    size_t size = 0;
    if (api.Compilation_ConstructWithOfflineModelBuffer == nullptr || !reader->Mmap(model_path_, &data, &size) ||
        data == nullptr || size == 0) {
      MS_LOG(ERROR) << "Cannot mmap packaged graph " << model_path_;
      return MSLLM_ERROR_MODEL_LOAD;
    }
    compilation_ = api.Compilation_ConstructWithOfflineModelBuffer(data, size);
  } else {
    MapModelFile();
    if (api.Compilation_ConstructWithOfflineModelBuffer != nullptr && model_mapping_ != nullptr) {
      compilation_ = api.Compilation_ConstructWithOfflineModelBuffer(model_mapping_, model_mapping_size_);
    }
    if (compilation_ == nullptr && api.Compilation_ConstructWithOfflineModelFile != nullptr) {
      compilation_ = api.Compilation_ConstructWithOfflineModelFile(model_path_.c_str());
    }
  }
  if (compilation_ == nullptr) {
    MS_LOG(ERROR) << "Cannot construct graph " << model_path_;
    return MSLLM_ERROR_MODEL_LOAD;
  }
  return MSLLM_SUCCESS;
}

bool NnrtGraphExecutor::ConfigureProfiling(const nnrt::NNRTFunctions &api) {
  const char *profiling_dir = std::getenv("MSLITE_LLM_PROFILING_DIR");
  if (profiling_dir == nullptr || profiling_dir[0] == '\0' || !source_.extreme_performance) {
    return true;
  }
  if (api.HIAIOptions_SetOmOptions == nullptr) {
    return false;
  }
  const bool created = ::mkdir(profiling_dir, 0700) == 0 || errno == EEXIST;
  struct stat st {};
  if (!created || ::stat(profiling_dir, &st) != 0 || !S_ISDIR(st.st_mode)) {
    return false;
  }
  if (::access(profiling_dir, W_OK | X_OK) != 0) {
    return false;
  }
  return api.HIAIOptions_SetOmOptions(compilation_, 1, profiling_dir) == 0;
}

bool NnrtGraphExecutor::ConfigureCompilation(const nnrt::NNRTFunctions &api) {
  if (api.Compilation_SetDevice(compilation_, device_id_) != 0) {
    return false;
  }
  if (source_.extreme_performance &&
      api.Compilation_SetPerformanceMode(compilation_, nnrt::NnrtPerformanceMode::kExtreme) != 0) {
    return false;
  }
  if (api.HIAIOptions_SetAsyncModeEnable(compilation_, false) != 0) {
    return false;
  }
  return ConfigureProfiling(api);
}

MSLlmStatus NnrtGraphExecutor::CompileGraph() {
  const auto &api = nnrt::NNRTWrapper::GetApi();
  const MslPackageReader *reader = source_.resources->package_reader.get();
  const MSLlmStatus constructed = ConstructCompilation(api, reader);
  if (constructed != MSLLM_SUCCESS) {
    return constructed;
  }
  if (!ConfigureCompilation(api)) {
    MS_LOG(ERROR) << "NNRT graph configuration failed for " << model_path_;
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (api.Compilation_Build(compilation_) != 0) {
    if (source_.resources->package_reader != nullptr && BuildFromExtractedFile() == MSLLM_SUCCESS) {
      return MSLLM_SUCCESS;
    }
    MS_LOG(ERROR) << "NNRT Compilation_Build failed for " << model_path_;
    return MSLLM_ERROR_MODEL_LOAD;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::BuildFromExtractedFile() {
  const auto &api = nnrt::NNRTWrapper::GetApi();
  const MslPackageReader *reader = source_.resources->package_reader.get();
  if (api.Compilation_ConstructWithOfflineModelFile == nullptr || source_.resources->package_root.empty()) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  const uint8_t *data = nullptr;
  size_t size = 0;
  if (!reader->Mmap(model_path_, &data, &size) || data == nullptr || size == 0 ||
      !MakeTempDir(DirName(source_.resources->package_root), ".msl_omc_", &temp_model_dir_)) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  temp_model_file_ = temp_model_dir_ + "/" + BaseName(model_path_);
  std::ofstream out(temp_model_file_, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  out.write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(size));
  out.close();
  if (!out.good()) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  api.Compilation_Destroy(&compilation_);
  compilation_ = api.Compilation_ConstructWithOfflineModelFile(temp_model_file_.c_str());
  if (compilation_ == nullptr) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (api.Compilation_SetDevice(compilation_, device_id_) != 0 ||
      api.HIAIOptions_SetAsyncModeEnable(compilation_, false) != 0) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  // Keep the file fallback's original device behavior: only the buffer build
  // uses the optional performance and profiling configuration.
  if (api.Compilation_Build(compilation_) != 0) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  MS_LOG(INFO) << "Built graph through file API fallback: " << model_path_;
  return MSLLM_SUCCESS;
}

bool NnrtGraphExecutor::ExtractWeight(const std::string &entry) {
  if (!SafePackagePath(entry)) {
    return false;
  }
  const uint8_t *data = nullptr;
  size_t size = 0;
  MslPackageReader *reader = source_.resources->package_reader.get();
  if (!reader->Mmap(entry, &data, &size) || data == nullptr || size == 0) {
    return false;
  }
  const std::string path = temp_weight_dir_ + "/" + entry;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    MS_LOG(ERROR) << "Failed to open extracted external weight: " << path;
    return false;
  }
  temp_weight_files_.push_back(path);
  constexpr size_t kChunk = 4 * 1024 * 1024;
  for (size_t offset = 0; offset < size; offset += std::min(kChunk, size - offset)) {
    const size_t bytes = std::min(kChunk, size - offset);
    out.write(reinterpret_cast<const char *>(data + offset), static_cast<std::streamsize>(bytes));
    if (!out.good()) {
      MS_LOG(ERROR) << "Failed to extract external weight: " << path;
      return false;
    }
    reader->Reclaim(entry);
  }
  out.close();
  if (!out.good()) {
    MS_LOG(ERROR) << "Failed to close extracted external weight: " << path;
    return false;
  }
  return true;
}

bool NnrtGraphExecutor::IsSiblingWeight(const std::string &name, const std::string &relative_dir) const {
  const std::string base = BaseName(name);
  const bool is_subgraph = base.rfind("SubGraph_", 0) == 0;
  const bool has_weight_ext =
    base.size() > kWeightExtensionLength &&
    base.compare(base.size() - kWeightExtensionLength, kWeightExtensionLength, kWeightExtension) == 0;
  return name != source_.weight_entry && DirName(name) == relative_dir && is_subgraph && has_weight_ext;
}

bool NnrtGraphExecutor::ExtractSiblingWeights(MslPackageReader *reader, const std::string &relative_dir) {
  if (!source_.extract_sibling_weights) {
    return true;
  }
  const auto &entries = reader->entries();
  return !std::any_of(entries.begin(), entries.end(), [&](const auto &item) {
    return IsSiblingWeight(item.name, relative_dir) && !ExtractWeight(item.name);
  });
}

MSLlmStatus NnrtGraphExecutor::LoadWeights() {
  if (source_.weight_entry.empty()) {
    return MSLLM_SUCCESS;
  }
  const auto &api = nnrt::NNRTWrapper::GetApi();
  if (api.HIAIExecutor_InitWeights == nullptr) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  MslPackageReader *reader = source_.resources->package_reader.get();
  // Directory-form packages keep the weights in the package; the declared
  // directory is relative to its root.
  const std::string relative_dir = DirName(source_.weight_entry);
  std::string directory = source_.resources->package_root;
  if (relative_dir != ".") {
    directory += "/" + relative_dir;
  }
  if (reader != nullptr) {
    if (source_.resources->package_root.empty() ||
        !MakeTempDir(DirName(source_.resources->package_root), ".msl_weights_", &temp_weight_dir_)) {
      return MSLLM_ERROR_MODEL_LOAD;
    }
    directory = temp_weight_dir_ + "/" + relative_dir;
    if (!EnsureDir(directory) || !ExtractWeight(source_.weight_entry) || !ExtractSiblingWeights(reader, relative_dir)) {
      return MSLLM_ERROR_MODEL_LOAD;
    }
    weight_dirs_.push_back(directory);
  }
  const std::string weight_path = directory + "/" + BaseName(source_.weight_entry);
  struct stat st {};
  if (::stat(weight_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
    return MSLLM_ERROR_MODEL_LOAD;
  }
  return api.HIAIExecutor_InitWeights(executor_, directory.c_str()) == 0 ? MSLLM_SUCCESS : MSLLM_ERROR_MODEL_LOAD;
}

// Checks the graph's input descriptor before applying a gear's shape.
MSLlmStatus CheckInputDesc(const nnrt::NNRTFunctions &api, NN_TensorDesc *tensor_desc, size_t index,
                           const std::vector<GearDesc> &gears) {
  const GearDesc &desc = gears.front();
  const int32_t declared_dtype = ToOhNnDType(desc.input_dtypes[index]);
  int32_t dtype = -1;
  if (api.TensorDesc_GetDataType(tensor_desc, &dtype) != 0 || dtype != declared_dtype) {
    MS_LOG(ERROR) << "Input " << index << " dtype " << dtype << " differs from the declared " << declared_dtype;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  // Inputs keep their semantic names on device (outputs are renamed by the
  // DDK). Older NNRT versions may not expose the input name.
  const char *reported_name = nullptr;
  if (api.TensorDesc_GetName != nullptr) {
    const bool named = api.TensorDesc_GetName(tensor_desc, &reported_name) == 0 && reported_name != nullptr &&
                       desc.input_names[index] == reported_name;
    if (!named) {
      MS_LOG(ERROR) << "Input " << index << " name \"" << (reported_name != nullptr ? reported_name : "<null>")
                    << "\" != declared \"" << desc.input_names[index] << "\"";
      return MSLLM_ERROR_INVALID_ARGS;
    }
  }
  // NNRT reports a graph-level shape and may pad its rank. When the rank
  // matches a declared gear, all fixed dimensions must agree with one gear.
  int32_t *reported = nullptr;
  size_t rank = 0;
  if (api.TensorDesc_GetShape(tensor_desc, &reported, &rank) != 0 || reported == nullptr) {
    return MSLLM_SUCCESS;
  }
  bool has_matching_rank = false;
  for (const auto &gear : gears) {
    const auto &dims = gear.input_shapes[index];
    if (dims.size() != rank) {
      continue;
    }
    has_matching_rank = true;
    if (std::equal(dims.begin(), dims.end(), reported,
                   [](int64_t dim, int32_t actual) { return actual <= 0 || actual == dim; })) {
      return MSLLM_SUCCESS;
    }
  }
  if (has_matching_rank) {
    MS_LOG(ERROR) << "Input " << index << " (" << desc.input_names[index] << ") does not match any declared gear";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::CreateInputs(size_t gear, const GearDesc &desc) {
  const auto &api = nnrt::NNRTWrapper::GetApi();
  TensorSet &set = gears_[gear];
  const TensorSet &first = gears_[0];
  set.inputs.resize(desc.input_feeds.size());
  set.input_tensors.resize(desc.input_feeds.size(), nullptr);
  for (size_t i = 0; i < desc.input_feeds.size(); ++i) {
    const bool imported = std::find(imported_inputs_.begin(), imported_inputs_.end(), i) != imported_inputs_.end();
    const bool shared = std::find(shared_inputs_.begin(), shared_inputs_.end(), i) != shared_inputs_.end();
    const bool inplace =
      std::find(desc.inplace_inputs.begin(), desc.inplace_inputs.end(), i) != desc.inplace_inputs.end();
    if (gear != 0 && (shared || inplace)) {
      set.inputs[i] = first.inputs[i];  // one tensor for every gear
      set.input_tensors[i] = first.input_tensors[i];
      continue;
    }
    const int32_t declared_dtype = ToOhNnDType(desc.input_dtypes[i]);
    const std::vector<int64_t> &shape = desc.input_shapes[i];
    if (imported) {
      // Filled by AttachInput with another node's tensor; not owned here. The
      // declared attr stays so AttachInput can match the buffer sizes.
      set.inputs[i] = ExecutorBuffer{
        TensorAttr{shape, desc.input_dtypes[i], true, declared_dtype, ShapeBytes(shape, desc.input_dtypes[i])},
        nullptr};
      continue;
    }
    std::vector<int32_t> int_shape;
    for (const int64_t dim : shape) {
      if (dim <= 0 || dim > std::numeric_limits<int32_t>::max()) {
        return MSLLM_ERROR_INVALID_ARGS;
      }
      int_shape.push_back(static_cast<int32_t>(dim));
    }
    NN_TensorDesc *tensor_desc = api.Executor_CreateInputTensorDesc(executor_, i);
    if (tensor_desc == nullptr) {
      MS_LOG(ERROR) << "CreateInputTensorDesc " << i << " failed";
      return MSLLM_ERROR_MODEL_LOAD;
    }
    if (int_shape.empty() || api.TensorDesc_SetShape(tensor_desc, int_shape.data(), int_shape.size()) != 0 ||
        api.TensorDesc_SetDataType(tensor_desc, declared_dtype) != 0) {
      MS_LOG(ERROR) << "TensorDesc config failed for input " << i;
      api.TensorDesc_Destroy(&tensor_desc);
      return MSLLM_ERROR_MODEL_LOAD;
    }
    NN_Tensor *tensor = api.Tensor_Create(device_id_, tensor_desc);
    api.TensorDesc_Destroy(&tensor_desc);
    if (tensor == nullptr) {
      MS_LOG(ERROR) << "Tensor_Create failed for input " << i;
      return MSLLM_ERROR_MODEL_LOAD;
    }
    void *data = api.Tensor_GetDataBuffer(tensor);
    if (data == nullptr) {
      MS_LOG(ERROR) << "Input " << i << " has no host buffer";
      api.Tensor_Destroy(&tensor);
      return MSLLM_ERROR_MODEL_LOAD;
    }
    set.owned_inputs.push_back(tensor);
    set.input_tensors[i] = tensor;
    set.inputs[i] = ExecutorBuffer{
      TensorAttr{shape, desc.input_dtypes[i], true, declared_dtype, ShapeBytes(shape, desc.input_dtypes[i])}, data};
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::CreateDeclaredOutput(TensorSet *set, size_t index, const std::vector<int32_t> &dims) {
  const auto &api = nnrt::NNRTWrapper::GetApi();
  NN_TensorDesc *tensor_desc = api.Executor_CreateOutputTensorDesc(executor_, index);
  if (tensor_desc == nullptr) {
    MS_LOG(ERROR) << "CreateOutputTensorDesc " << index << " failed";
    return MSLLM_ERROR_MODEL_LOAD;
  }
  if (!dims.empty() && api.TensorDesc_SetShape(tensor_desc, dims.data(), dims.size()) != 0) {
    api.TensorDesc_Destroy(&tensor_desc);
    return MSLLM_ERROR_INVALID_ARGS;
  }
  int32_t dtype = -1;
  int32_t *reported = nullptr;
  size_t rank = 0;
  size_t elements = 1;
  bool readable = api.TensorDesc_GetDataType(tensor_desc, &dtype) == 0 &&
                  api.TensorDesc_GetShape(tensor_desc, &reported, &rank) == 0 && reported != nullptr &&
                  TensorElementCount(reported, rank, &elements);
  if (!readable) {
    MS_LOG(ERROR) << "Output " << index << " shape or dtype cannot be read from the compiled graph";
    api.TensorDesc_Destroy(&tensor_desc);
    return MSLLM_ERROR_MODEL_LOAD;
  }
  bool known = false;
  const TensorDtype portable = TensorDtypeFromOhNn(dtype, &known);
  if (!known) {
    MS_LOG(ERROR) << "Output " << index << " has dtype " << dtype << " without a manifest equivalent";
    api.TensorDesc_Destroy(&tensor_desc);
    return MSLLM_ERROR_MODEL_LOAD;
  }
  std::vector<int64_t> shape(reported, reported + rank);
  size_t bytes = 0;
  if (api.TensorDesc_GetByteSize == nullptr || api.TensorDesc_GetByteSize(tensor_desc, &bytes) != 0 || bytes == 0) {
    bytes = elements * OhNnDTypeSize(dtype);
  }
  NN_Tensor *tensor = api.Tensor_Create(device_id_, tensor_desc);
  api.TensorDesc_Destroy(&tensor_desc);
  if (tensor == nullptr) {
    MS_LOG(ERROR) << "Tensor_Create failed for output " << index;
    return MSLLM_ERROR_MODEL_LOAD;
  }
  void *data = api.Tensor_GetDataBuffer(tensor);
  if (data == nullptr) {
    api.Tensor_Destroy(&tensor);
    return MSLLM_ERROR_MODEL_LOAD;
  }
  set->owned_outputs.push_back(tensor);
  set->output_tensors[index] = tensor;
  set->outputs[index] = ExecutorBuffer{TensorAttr{shape, portable, true, dtype, bytes}, data};
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::VerifyInplaceOutput(const TensorSet &set, size_t slot, size_t input) {
  const auto &api = nnrt::NNRTWrapper::GetApi();
  // Guards the slot convention: the graph's output must look like the input
  // it aliases. Dynamic dims (non-positive) are not compared.
  NN_TensorDesc *tensor_desc = api.Executor_CreateOutputTensorDesc(executor_, slot);
  if (tensor_desc == nullptr) {
    MS_LOG(ERROR) << "CreateOutputTensorDesc " << slot << " failed";
    return MSLLM_ERROR_MODEL_LOAD;
  }
  int32_t dtype = -1;
  int32_t *reported = nullptr;
  size_t rank = 0;
  const bool readable = api.TensorDesc_GetDataType(tensor_desc, &dtype) == 0 &&
                        api.TensorDesc_GetShape(tensor_desc, &reported, &rank) == 0 && reported != nullptr;
  const std::vector<int64_t> &shape = set.inputs[input].attr.shape;
  bool same = readable && dtype == set.inputs[input].attr.native_dtype && rank == shape.size();
  for (size_t d = 0; same && d < rank; ++d) {
    same = reported[d] <= 0 || reported[d] == shape[d];
  }
  api.TensorDesc_Destroy(&tensor_desc);
  if (!same) {
    MS_LOG(ERROR) << "Output " << slot << " does not match inplace input " << input
                  << ": the graph must list the declared outputs first, then the inplace inputs in input order";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::CreateOutputs(size_t gear, const GearDesc &desc) {
  TensorSet &set = gears_[gear];
  // Slots of the declared outputs, then one per inplace input.
  const size_t inplace_count = has_inplace_outputs_ ? desc.inplace_inputs.size() : 0;
  set.outputs.resize(desc.output_consumes.size() + inplace_count);
  set.output_tensors.resize(desc.output_consumes.size() + inplace_count, nullptr);
  for (size_t i = 0; i < desc.output_consumes.size(); ++i) {
    // NNRT may retain the shape pointer until Tensor_Create completes.
    std::vector<int32_t> dimensions;
    if (i < desc.output_shapes.size()) {
      for (int64_t dim : desc.output_shapes[i]) {
        if (dim <= 0 || dim > std::numeric_limits<int32_t>::max()) {
          return MSLLM_ERROR_INVALID_ARGS;
        }
        dimensions.push_back(static_cast<int32_t>(dim));
      }
    }
    const MSLlmStatus status = CreateDeclaredOutput(&set, i, dimensions);
    if (status != MSLLM_SUCCESS) {
      return status;
    }
  }
  for (size_t k = 0; k < inplace_count; ++k) {
    // The cache is updated in place: the output is the input tensor itself.
    const size_t slot = desc.output_consumes.size() + k;
    const size_t input = desc.inplace_inputs[k];
    if (gear == 0) {
      const MSLlmStatus checked = VerifyInplaceOutput(set, slot, input);
      if (checked != MSLLM_SUCCESS) {
        return checked;
      }
    }
    set.outputs[slot] = set.inputs[input];
    set.output_tensors[slot] = set.input_tensors[input];
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::ResolveModelPath(bool packaged) {
  if (!source_.weight_entry.empty() && !SafePackagePath(source_.weight_entry)) {
    MS_LOG(ERROR) << "Invalid packaged weight path: " << source_.weight_entry;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (packaged) {
    model_path_ = source_.model_entry;
  } else {
    const std::string &root = source_.resources->package_root;
    model_path_ = root.empty() ? source_.model_entry : root + "/" + source_.model_entry;
  }
  device_id_ = SelectDeviceId(source_.device_id > 0 ? static_cast<size_t>(source_.device_id) : 0);
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::ValidateGearLists(const GraphBuildPlan &plan) {
  const GearDesc &first_desc = plan.gears[0];
  const size_t declared_inputs = first_desc.input_feeds.size();
  const bool gears_disagree = std::any_of(plan.gears.begin(), plan.gears.end(), [&](const GearDesc &desc) {
    return desc.input_shapes.size() != declared_inputs || desc.input_dtypes.size() != declared_inputs ||
           desc.input_names.size() != declared_inputs || desc.input_feeds != first_desc.input_feeds ||
           desc.input_dtypes != first_desc.input_dtypes || desc.input_names != first_desc.input_names ||
           desc.output_consumes.size() != first_desc.output_consumes.size() ||
           desc.inplace_inputs != first_desc.inplace_inputs;
  });
  if (gears_disagree) {
    MS_LOG(ERROR) << "Gears disagree on the tensor lists of " << model_path_;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  inplace_inputs_ = first_desc.inplace_inputs;
  imported_inputs_ = plan.imported_inputs;
  // A slot may be both imported and inplace: the shared KV cache of speculative
  // decoding is borrowed from another graph (imported) and still written in
  // place. AttachInput re-aliases the donated tensor onto the inplace output.
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::ValidateTensorInterface(const GraphBuildPlan &plan) {
  const auto &api = nnrt::NNRTWrapper::GetApi();
  const GearDesc &first_desc = plan.gears[0];
  if (api.Executor_GetInputCount == nullptr || api.Executor_GetOutputCount == nullptr) {
    MS_LOG(ERROR) << "NNRT cannot report the tensor counts of " << model_path_;
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  size_t input_count = 0;
  size_t output_count = 0;
  const size_t declared_inputs = first_desc.input_feeds.size();
  const size_t declared_outputs = first_desc.output_consumes.size();
  const size_t inplace_outputs = declared_outputs + first_desc.inplace_inputs.size();
  if (api.Executor_GetInputCount(executor_, &input_count) != 0 ||
      api.Executor_GetOutputCount(executor_, &output_count) != 0 || input_count != declared_inputs ||
      (output_count != declared_outputs && output_count != inplace_outputs)) {
    MS_LOG(ERROR) << "Tensor count mismatch for " << model_path_ << ": graph has " << input_count << " inputs and "
                  << output_count << " outputs, declared " << declared_inputs << " and " << declared_outputs << " (+ "
                  << first_desc.inplace_inputs.size() << " inplace inputs)";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  for (size_t i = 0; i < input_count; ++i) {
    NN_TensorDesc *tensor_desc = api.Executor_CreateInputTensorDesc(executor_, i);
    if (tensor_desc == nullptr) {
      MS_LOG(ERROR) << "CreateInputTensorDesc " << i << " failed";
      return MSLLM_ERROR_MODEL_LOAD;
    }
    const MSLlmStatus checked = CheckInputDesc(api, tensor_desc, i, plan.gears);
    api.TensorDesc_Destroy(&tensor_desc);
    if (checked != MSLLM_SUCCESS) {
      return checked;
    }
  }
  declared_outputs_ = declared_outputs;
  // Ambiguous without inplace inputs, and irrelevant: both counts are equal.
  has_inplace_outputs_ = output_count == inplace_outputs;
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::ValidateStaleOutputs() {
  const auto stale = std::find_if(stale_outputs_.begin(), stale_outputs_.end(),
                                  [this](size_t index) { return index >= declared_outputs_; });
  if (stale != stale_outputs_.end()) {
    MS_LOG(ERROR) << "stale_outputs references output " << *stale << " of " << declared_outputs_;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::CreateGearTensors(const GraphBuildPlan &plan) {
  gears_.resize(plan.gears.size());
  for (size_t gear = 0; gear < plan.gears.size(); ++gear) {
    const MSLlmStatus inputs = CreateInputs(gear, plan.gears[gear]);
    if (inputs != MSLLM_SUCCESS) {
      return inputs;
    }
    const MSLlmStatus outputs = CreateOutputs(gear, plan.gears[gear]);
    if (outputs != MSLLM_SUCCESS) {
      return outputs;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::Build(const GraphBuildPlan &plan) {
  Release();
  // Loads the NNRT libraries on first use; the api table is empty before.
  if (nnrt::NNRTWrapper::GetInstance() == nullptr) {
    MS_LOG(ERROR) << "NNRTWrapper init failed";
    return MSLLM_ERROR_MODEL_LOAD;
  }
  const auto &api = nnrt::NNRTWrapper::GetApi();
  source_ = plan.source;
  const MslPackageReader *reader = source_.resources != nullptr ? source_.resources->package_reader.get() : nullptr;
  if (source_.resources == nullptr || plan.gears.empty()) {
    MS_LOG(ERROR) << "GraphBuildPlan is incomplete";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  shared_inputs_ = plan.shared_inputs;
  retry_on_stale_output_ = plan.retry_on_stale_output;
  stale_outputs_ = plan.stale_outputs;

  MSLlmStatus status = ResolveModelPath(reader != nullptr);
  if (status == MSLLM_SUCCESS) {
    status = ValidateGearLists(plan);
  }
  if (status == MSLLM_SUCCESS) {
    status = CompileGraph();
  }
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  executor_ = api.Executor_Construct(compilation_);
  if (executor_ == nullptr) {
    MS_LOG(ERROR) << "NNRT graph executor failed for " << model_path_;
    return MSLLM_ERROR_MODEL_LOAD;
  }
  status = ValidateTensorInterface(plan);
  if (status == MSLLM_SUCCESS) {
    status = LoadWeights();
    if (status != MSLLM_SUCCESS) {
      MS_LOG(ERROR) << "External weights failed for " << model_path_;
      return status;
    }
  }
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  if (reader != nullptr) {
    reader->Reclaim(model_path_);
  } else if (model_mapping_ != nullptr) {
    ::madvise(model_mapping_, model_mapping_size_, MADV_DONTNEED);
  }
  status = ValidateStaleOutputs();
  if (status == MSLLM_SUCCESS) {
    status = CreateGearTensors(plan);
  }
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  return Reset();
}

ExecutorBuffer NnrtGraphExecutor::Input(size_t gear, size_t index) {
  if (gear >= gears_.size() || index >= gears_[gear].inputs.size()) {
    return ExecutorBuffer{};
  }
  return gears_[gear].inputs[index];
}

ExecutorBuffer NnrtGraphExecutor::Output(size_t gear, size_t index) {
  if (gear >= gears_.size() || index >= declared_outputs_) {
    return ExecutorBuffer{};
  }
  return gears_[gear].outputs[index];
}

void *NnrtGraphExecutor::InputTensor(size_t gear, size_t index) {
  if (gear >= gears_.size() || index >= gears_[gear].input_tensors.size()) {
    return nullptr;
  }
  return gears_[gear].input_tensors[index];
}

MSLlmStatus NnrtGraphExecutor::AttachInput(size_t index, void *tensor, const ExecutorBuffer &buffer) {
  const bool imported = std::find(imported_inputs_.begin(), imported_inputs_.end(), index) != imported_inputs_.end();
  if (executor_ == nullptr || tensor == nullptr || buffer.data == nullptr || !imported) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  // The donor buffer must hold exactly what this slot declares; a larger
  // graph tensor would read past the donor buffer, a smaller one is never
  // filled.
  const auto mismatch = std::find_if(gears_.begin(), gears_.end(), [&](const TensorSet &set) {
    return buffer.attr.bytes != set.inputs[index].attr.bytes;
  });
  if (mismatch != gears_.end()) {
    MS_LOG(ERROR) << "Imported input " << index << " of " << model_path_ << " declares "
                  << mismatch->inputs[index].attr.bytes << " bytes, attached buffer holds " << buffer.attr.bytes;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  for (TensorSet &set : gears_) {
    set.inputs[index] = buffer;  // one shared buffer serves every gear
    set.input_tensors[index] = tensor;
  }
  // A shared KV cache (imported and inplace) writes back through its inplace
  // output: re-alias that output onto the just-attached tensor, since
  // CreateOutputs still held the null placeholder built by CreateInputs.
  if (has_inplace_outputs_) {
    for (size_t k = 0; k < inplace_inputs_.size(); ++k) {
      if (inplace_inputs_[k] != index) {
        continue;
      }
      const size_t slot = declared_outputs_ + k;
      for (TensorSet &set : gears_) {
        set.outputs[slot] = buffer;
        set.output_tensors[slot] = tensor;
      }
    }
  }
  return MSLLM_SUCCESS;
}

bool NnrtGraphExecutor::SnapshotOutputs(std::vector<uint8_t> *snapshot) const {
  snapshot->clear();
  const TensorSet &set = gears_[0];
  for (const size_t index : stale_outputs_) {
    const ExecutorBuffer &buffer = set.outputs[index];
    const auto *bytes = static_cast<const uint8_t *>(buffer.data);
    snapshot->insert(snapshot->end(), bytes, bytes + buffer.attr.bytes);
  }
  return true;
}

MSLlmStatus NnrtGraphExecutor::RunSync(size_t gear) {
  TensorSet &set = gears_[gear];
  std::vector<NN_Tensor *> inputs;
  std::vector<NN_Tensor *> outputs;
  inputs.reserve(set.inputs.size());
  outputs.reserve(set.outputs.size());
  for (size_t i = 0; i < set.inputs.size(); ++i) {
    if (set.input_tensors[i] == nullptr) {
      MS_LOG(ERROR) << "Imported input " << i << " has no attached tensor";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    inputs.push_back(static_cast<NN_Tensor *>(set.input_tensors[i]));
  }
  for (size_t i = 0; i < set.outputs.size(); ++i) {
    outputs.push_back(static_cast<NN_Tensor *>(set.output_tensors[i]));
  }
  const auto &api = nnrt::NNRTWrapper::GetApi();
  return api.Executor_RunSync(executor_, inputs.data(), inputs.size(), outputs.data(), outputs.size()) == 0
           ? MSLLM_SUCCESS
           : MSLLM_ERROR_INFERENCE;
}

MSLlmStatus NnrtGraphExecutor::Run(size_t gear) {
  if (executor_ == nullptr || gear >= gears_.size()) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  MSLlmStatus status = RunSync(gear);
  if (status != MSLLM_SUCCESS || !retry_on_stale_output_ || stale_outputs_.empty()) {
    return status;
  }
  std::vector<uint8_t> inputs;
  std::vector<uint8_t> outputs;
  for (const ExecutorBuffer &buffer : gears_[gear].inputs) {
    const auto *bytes = static_cast<const uint8_t *>(buffer.data);
    inputs.insert(inputs.end(), bytes, bytes + buffer.attr.bytes);
  }
  SnapshotOutputs(&outputs);
  if (!has_previous_ || previous_inputs_ == inputs) {
    has_previous_ = true;
    previous_inputs_.swap(inputs);
    previous_outputs_.swap(outputs);
    return MSLLM_SUCCESS;
  }
  if (outputs != previous_outputs_) {
    previous_inputs_.swap(inputs);
    previous_outputs_.swap(outputs);
    return MSLLM_SUCCESS;
  }
  // Different inputs, identical output: run once more.
  MS_LOG(WARNING) << "Output equals the previous run although the input differs, retrying";
  status = RunSync(gear);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  SnapshotOutputs(&outputs);
  if (outputs == previous_outputs_) {
    MS_LOG(ERROR) << "Output stayed stale after the retry";
    return MSLLM_ERROR_INFERENCE;
  }
  previous_inputs_.swap(inputs);
  previous_outputs_.swap(outputs);
  return MSLLM_SUCCESS;
}

MSLlmStatus NnrtGraphExecutor::Reset() {
  for (const size_t index : inplace_inputs_) {
    if (gears_.empty() || index >= gears_[0].inputs.size()) {
      continue;
    }
    const ExecutorBuffer &buffer = gears_[0].inputs[index];
    if (buffer.data != nullptr && ::memset_s(buffer.data, buffer.attr.bytes, 0, buffer.attr.bytes) != EOK) {
      return MSLLM_ERROR_INFERENCE;
    }
  }
  has_previous_ = false;
  return MSLLM_SUCCESS;
}

}  // namespace mslite_llm
