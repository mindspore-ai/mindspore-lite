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
#ifndef MSLLM_NNRT_GRAPH_H
#define MSLLM_NNRT_GRAPH_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "backend/nnrt/nnrt_wrapper.h"
#include "manifest/msl_package_reader.h"

namespace mslite {
namespace backend {
namespace nnrt {

inline bool TensorElementCount(const int32_t *shape, size_t rank, size_t *elements) {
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

struct NnrtGraphSource {
  std::shared_ptr<mslite_llm::MslPackageReader> package_reader;
  std::string model_path;    // Package entry when package_reader is set, otherwise file path.
  std::string package_root;  // Location of .msl, used for file-API and weight extraction.
  std::string weight_entry;  // Package entry or filename under weight_dir.
  std::string weight_dir;    // Existing directory for a directory model.
  size_t device_id = 0;
  bool extreme_performance = false;
  bool extract_sibling_weights = false;
};

// One compiled NNRT graph. The source mapping and package reader outlive the
// compilation because the buffer API may retain the model address.
class NnrtGraph {
 public:
  NnrtGraph() = default;
  ~NnrtGraph();
  NnrtGraph(const NnrtGraph &) = delete;
  NnrtGraph &operator=(const NnrtGraph &) = delete;

  bool Build(const NnrtGraphSource &source);
  void Reset();
  OH_NNExecutor *executor() const { return executor_; }
  size_t device_id() const { return source_.device_id; }

  NN_Tensor *CreateInputTensor(size_t index, const int32_t *shape, size_t rank, int32_t dtype,
                               size_t expected_bytes = 0);
  NN_Tensor *CreateOutputTensor(size_t index, const int32_t *fallback_shape = nullptr, size_t fallback_rank = 0,
                                int32_t fallback_dtype = kOhNnFloat16, bool force_shape = false,
                                int32_t *actual_dtype = nullptr, size_t *elements = nullptr);
  uint8_t *GetTensorBuffer(NN_Tensor *tensor, size_t bytes) const;
  bool WriteTensor(NN_Tensor *tensor, const void *data, size_t bytes) const;
  bool Run(std::vector<NN_Tensor *> &inputs, std::vector<NN_Tensor *> &outputs) const;

 private:
  bool ConstructCompilation();
  bool ConfigureAndBuild();
  bool BuildFromExtractedFile();
  bool MapModelFile();
  bool LoadWeights();
  bool ExtractWeight(const std::string &entry);
  void ReclaimModelPages() const;
  NN_Tensor *CreateTensor(NN_TensorDesc *desc);
  void OwnTensor(NN_Tensor *tensor);

  NnrtGraphSource source_;
  OH_NNCompilation *compilation_ = nullptr;
  OH_NNExecutor *executor_ = nullptr;
  void *model_mapping_ = nullptr;
  size_t model_mapping_size_ = 0;
  std::string temp_model_dir_;
  std::string temp_model_file_;
  std::string temp_weight_dir_;
  std::string temp_weight_leaf_dir_;
  std::vector<std::string> temp_weight_files_;
  std::vector<NN_Tensor *> tensors_;
  std::unordered_map<NN_Tensor *, size_t> tensor_capacities_;
};

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite
#endif  // MSLLM_NNRT_GRAPH_H
