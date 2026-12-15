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
#ifndef LITE_LLM_SRC_BACKEND_NNRT_NNRT_GRAPH_EXECUTOR_H
#define LITE_LLM_SRC_BACKEND_NNRT_NNRT_GRAPH_EXECUTOR_H

#include <memory>

#include "backend/common/graph_executor.h"
#include "backend/nnrt/nnrt_wrapper.h"

namespace mslite_llm {

/// GraphExecutor over the NNRT / HiAI foundation libraries. Registered under
/// the backend name "nnrt". A new implementation: it neither wraps nor
/// derives from the former NnrtGraph.
class NnrtGraphExecutor : public GraphExecutor {
 public:
  NnrtGraphExecutor() = default;
  ~NnrtGraphExecutor() override;

  MSLlmStatus Build(const GraphBuildPlan &plan) override;
  ExecutorBuffer Input(size_t gear, size_t index) override;
  ExecutorBuffer Output(size_t gear, size_t index) override;
  MSLlmStatus Run(size_t gear) override;
  MSLlmStatus Reset() override;
  MSLlmStatus AttachInput(size_t index, void *tensor, const ExecutorBuffer &buffer) override;
  void *InputTensor(size_t gear, size_t index) override;

 private:
  struct TensorSet {
    std::vector<ExecutorBuffer> inputs;
    std::vector<ExecutorBuffer> outputs;
    // Backend tensors in slot order; a shared slot points to the gear 0 tensor.
    // Output slots: the declared outputs, then one per inplace input (aliased
    // to the input tensor) when the graph has them.
    std::vector<void *> input_tensors;
    std::vector<void *> output_tensors;
    // Tensors created by (and destroyed with) this set.
    std::vector<void *> owned_inputs;
    std::vector<void *> owned_outputs;
  };

  MSLlmStatus CompileGraph();
  // CompileGraph steps: mmap the model file, build the compilation handle and
  // apply the device/profiling options to it.
  void MapModelFile();
  MSLlmStatus ConstructCompilation(const mslite::backend::nnrt::NNRTFunctions &api, const MslPackageReader *reader);
  bool ConfigureCompilation(const mslite::backend::nnrt::NNRTFunctions &api);
  bool ConfigureProfiling(const mslite::backend::nnrt::NNRTFunctions &api);
  // Some devices only build a packaged omc from a file.
  MSLlmStatus BuildFromExtractedFile();
  bool ExtractWeight(const std::string &entry);
  bool IsSiblingWeight(const std::string &name, const std::string &relative_dir) const;
  bool ExtractSiblingWeights(MslPackageReader *reader, const std::string &relative_dir);
  MSLlmStatus LoadWeights();
  MSLlmStatus CreateInputs(size_t gear, const GearDesc &desc);
  MSLlmStatus CreateOutputs(size_t gear, const GearDesc &desc);
  // CreateOutputs steps: one declared output slot, and the guard comparing an
  // inplace output with the input tensor it aliases.
  MSLlmStatus CreateDeclaredOutput(TensorSet *set, size_t index, const std::vector<int32_t> &dims);
  MSLlmStatus VerifyInplaceOutput(const TensorSet &set, size_t slot, size_t input);
  // Build steps.
  MSLlmStatus ResolveModelPath(bool packaged);
  MSLlmStatus ValidateGearLists(const GraphBuildPlan &plan);
  MSLlmStatus ValidateTensorInterface(const GraphBuildPlan &plan);
  MSLlmStatus ValidateStaleOutputs();
  MSLlmStatus CreateGearTensors(const GraphBuildPlan &plan);
  MSLlmStatus RunSync(size_t gear);
  void Release();
  bool SnapshotOutputs(std::vector<uint8_t> *snapshot) const;

  GraphExecutorSource source_;
  std::vector<TensorSet> gears_;
  std::vector<size_t> inplace_inputs_;  // input indices the graph writes and keeps (KV cache)
  std::vector<size_t> shared_inputs_;   // input indices shared by every gear
  // Input indices aliased to another node's tensor via AttachInput; never
  // created nor destroyed here.
  std::vector<size_t> imported_inputs_;
  size_t declared_outputs_ = 0;  // outputs listed by the msl; Output() serves these only
  // The graph has an output tensor per inplace input (after the declared
  // outputs); otherwise it writes the cache with no output tensor at all.
  bool has_inplace_outputs_ = false;
  OH_NNCompilation *compilation_ = nullptr;
  OH_NNExecutor *executor_ = nullptr;
  // Model file mapping of a directory-form package.
  void *model_mapping_ = nullptr;
  size_t model_mapping_size_ = 0;
  std::string model_path_;
  std::string temp_model_dir_;
  std::string temp_model_file_;
  std::string temp_weight_dir_;
  std::vector<std::string> temp_weight_files_;
  std::vector<std::string> weight_dirs_;
  size_t device_id_ = 0;

  bool retry_on_stale_output_ = false;
  std::vector<size_t> stale_outputs_;
  bool has_previous_ = false;
  std::vector<uint8_t> previous_inputs_;
  std::vector<uint8_t> previous_outputs_;
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_BACKEND_NNRT_NNRT_GRAPH_EXECUTOR_H
