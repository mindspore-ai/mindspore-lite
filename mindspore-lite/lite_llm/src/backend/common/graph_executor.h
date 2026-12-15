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
#ifndef LITE_LLM_SRC_BACKEND_COMMON_GRAPH_EXECUTOR_H
#define LITE_LLM_SRC_BACKEND_COMMON_GRAPH_EXECUTOR_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "../../llm_types_internal.h"
#include "../../manifest/graph_manifest.h"

namespace mslite_llm {

/// Static attributes of a tensor, reported by the backend at Build time.
struct TensorAttr {
  std::vector<int64_t> shape;
  // Portable type of the manifest. ``dtype_known`` is false when the backend
  // reports a type without a manifest equivalent (such an output fails Build).
  TensorDtype dtype = TensorDtype::kFp32;
  bool dtype_known = false;
  int32_t native_dtype = 0;  // backend specific data type code
  size_t bytes = 0;          // product of shape x dtype size
  size_t ElementCount() const;
};

/// Portable type of an OH_NN dtype code. \p known is false when there is none.
TensorDtype TensorDtypeFromOhNn(int32_t dtype, bool *known);

/// OH_NN_DataType codes (neural_network_runtime_type.h) of the dtype bridge.
enum OhNnDtypeCode : int32_t {
  kOhNnCodeInt8 = 2,
  kOhNnCodeInt32 = 4,
  kOhNnCodeUint8 = 6,
  kOhNnCodeFloat16 = 10,
  kOhNnCodeFloat32 = 11,
};

/// Input / output tensor of one gear. Nodes fetch every slot at Build time and
/// only use the cached address afterwards.
struct ExecutorBuffer {
  TensorAttr attr;
  void *data = nullptr;  // host accessible, borrowed
};

/// One enumerated dynamic-dims setting of a compiled graph.
struct GearDesc {
  int64_t seq = 0;  // seq of this gear, e.g. prefill = chunk_size, decode = 1
  // Declared by the msl, in ``inputs`` / ``outputs`` order. Input shapes are
  // resolved for this gear before Build. Optional output shapes
  // resolve dynamic gears; undeclared outputs use the compiled descriptor.
  std::vector<std::vector<int64_t>> input_shapes;
  // Feeding mechanism per input slot (from the port spec table); kv_cache
  // slots carry ``Feed::kNone`` and stay index-aligned with the shapes.
  std::vector<Feed> input_feeds;
  std::vector<TensorDtype> input_dtypes;
  // Names of the inputs (repeat already expanded); backends that can report
  // tensor names check them.
  std::vector<std::string> input_names;
  // Declared outputs, in ``outputs`` order. Inplace inputs are not listed here.
  std::vector<Consume> output_consumes;
  std::vector<std::vector<int64_t>> output_shapes;
  // Input indices marked ``inplace`` by the msl, in input order: state the
  // graph writes and keeps across calls (the KV cache). The executor shares
  // one tensor between gears, hands it to the graph as an output too, and
  // clears it in Reset.
  std::vector<size_t> inplace_inputs;
};

/// Where a graph is compiled from. Same meaning as the former NnrtGraphSource.
struct GraphExecutorSource {
  const ModelResources *resources = nullptr;
  // om inside the package (single-file) or relative to the package root (directory form)
  std::string model_entry;
  // Package-relative resource path. Empty when the graph carries its weights.
  std::string weight_entry;
  int32_t device_id = 0;
  // Both from graphs.<id>.backend_options; false when the msl does not declare them.
  bool extreme_performance = false;
  bool extract_sibling_weights = false;
};

/// Everything the executor needs to compile a graph. Only used by Build.
struct GraphBuildPlan {
  GraphExecutorSource source;
  std::vector<GearDesc> gears;
  // Input indices that hold one tensor for every gear: an uploaded constant
  // (e.g. the embedding table) or an input donated to another node through
  // pipeline sharing.
  std::vector<size_t> shared_inputs;
  // Input indices whose tensor is not created by the executor: the pipeline
  // attaches another node's buffer through AttachInput before the first Run.
  // The pipeline guarantees identical role / table / dtype / shape on both
  // sides of every shared pair.
  std::vector<size_t> imported_inputs;
  // Some hardware returns the previous output when two runs carry different
  // inputs (observed on kirin9020 for the vision graph). When set, Run
  // compares the outputs listed in ``stale_outputs`` with the previous run and
  // retries once if they are identical although the inputs differ.
  bool retry_on_stale_output = false;
  std::vector<size_t> stale_outputs;
};

/// Hardware executor of one compiled graph. Created by the node from the
/// backend registry; knows nothing about the model or the manifest.
class GraphExecutor {
 public:
  virtual ~GraphExecutor() = default;

  // warming up: compile the om, create one tensor set per gear and check
  // them against \p plan. Input count / shape / dtype must match the compiled
  // graph, otherwise Build fails. Output shape and dtype are read from the
  // compiled graph; when they cannot be read Build fails.
  virtual MSLlmStatus Build(const GraphBuildPlan &plan) = 0;

  // Tensor of gear \p gear, slot \p index. Out of range returns an empty buffer.
  virtual ExecutorBuffer Input(size_t gear, size_t index) = 0;
  virtual ExecutorBuffer Output(size_t gear, size_t index) = 0;

  // Synchronous run of gear \p gear.
  virtual MSLlmStatus Run(size_t gear) = 0;

  // Drop the state kept across calls (KV cache).
  virtual MSLlmStatus Reset() = 0;

  // Attaches another node's tensor to an imported input slot (declared in
  // ``plan.imported_inputs``). One buffer serves every gear; the executor
  // neither owns nor destroys it. Call after Build, before the first Run.
  // Executors without import support return NOT_SUPPORTED.
  virtual MSLlmStatus AttachInput(size_t index, void *tensor, const ExecutorBuffer &buffer) {
    (void)index;
    (void)tensor;
    (void)buffer;
    return MSLLM_ERROR_NOT_SUPPORTED;
  }

  // Backend handle of an input slot, to hand to another executor's
  // AttachInput; nullptr when this executor does not expose handles.
  virtual void *InputTensor(size_t gear, size_t index) {
    (void)gear;
    (void)index;
    return nullptr;
  }
};

using GraphExecutorCreator = std::function<std::unique_ptr<GraphExecutor>()>;

/// Registry of executors, key = graphs.<id>.backend.
class GraphExecutorFactory {
 public:
  static GraphExecutorFactory &Instance();
  // Returns false when \p backend is already registered.
  bool Register(const std::string &backend, GraphExecutorCreator creator);
  // nullptr when \p backend has no executor.
  std::unique_ptr<GraphExecutor> Create(const std::string &backend) const;

 private:
  GraphExecutorFactory() = default;
  mutable std::mutex mutex_;
  std::map<std::string, GraphExecutorCreator> creators_;
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_BACKEND_COMMON_GRAPH_EXECUTOR_H
