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
#include "graph/graph_node_base.h"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <limits>

#include "graph/graph_node_log.h"
#include "include/securec.h"
#include "manifest/msl_package_reader.h"

namespace mslite_llm {

MSLlmStatus GraphNodeBase::Init(const GraphDecl &graph, const ModelResources *model_resources, int32_t device_id) {
  decl_ = graph;
  resources_ = model_resources;
  device_id_ = device_id;
  return BuildPlan();
}

MSLlmStatus GraphNodeBase::BuildPlan() {
  plan_ = GraphBuildPlan{};
  GraphExecutorSource &source = plan_.source;
  source.resources = resources_;
  source.model_entry = decl_.file;
  source.weight_entry = decl_.weights;
  source.device_id = device_id_;
  source.extreme_performance = decl_.backend_options.extreme_performance;
  source.extract_sibling_weights = decl_.backend_options.extract_sibling_weights;

  std::vector<std::string> gear_names;
  if (decl_.has_gears) {
    std::transform(decl_.gears.begin(), decl_.gears.end(), std::back_inserter(gear_names),
                   [](const auto &gear) { return gear.first; });
  } else {
    gear_names.push_back("");
  }
  for (const std::string &gear_name : gear_names) {
    GearDesc desc;
    std::vector<std::vector<int64_t>> shapes;
    std::string error;
    if (!ResolveInputShapes(decl_, gear_name, &shapes, &error)) {
      GraphLogError() << "graph '" << decl_.id << "': " << error;
      return MSLLM_ERROR_INVALID_ARGS;
    }
    desc.input_shapes = shapes;
    for (size_t i = 0; i < decl_.inputs.size(); ++i) {
      const MSLlmStatus status = AppendGearInput(decl_.inputs[i], i, shapes[i], &desc);
      if (status != MSLLM_SUCCESS) {
        return status;
      }
    }
    for (const TensorDecl &output : decl_.outputs) {
      desc.output_consumes.push_back(output.consume);
    }
    plan_.gears.push_back(std::move(desc));
  }
  return OnInit();
}

MSLlmStatus GraphNodeBase::AppendGearInput(const TensorDecl &input, size_t index, const std::vector<int64_t> &shape,
                                           GearDesc *desc) {
  // The feed is resolved from the port spec table at parse time; kv_cache
  // carries Feed::kNone, driven entirely by the inplace flag.
  desc->input_feeds.push_back(input.feed);
  desc->input_dtypes.push_back(input.dtype);
  desc->input_names.push_back(input.name);
  if (input.inplace) {
    desc->inplace_inputs.push_back(index);
  }
  // The seq of a gear is the second dim of token_embeds (or of the
  // passthrough input that replaces it in a cascade); graphs without
  // one (vision) report 0.
  if ((input.role == kRoleTokenEmbeds || input.role == kRolePassthrough) && desc->seq == 0 && shape.size() > 1) {
    desc->seq = shape[1];
  }
  // One tensor across every gear: constant tables and the optional lora
  // weights (shared_inputs makes the executor create a single buffer).
  if (plan_.gears.empty() && (input.feed == Feed::kConstant || input.feed == Feed::kLora)) {
    plan_.shared_inputs.push_back(index);
  }
  if (input.feed != Feed::kLora) {
    return MSLLM_SUCCESS;
  }
  if (lora_slot_ != kNoLoraSlot && lora_slot_ != index) {
    GraphLogError() << "graph '" << decl_.id << "' declares more than one lora input";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  lora_slot_ = index;
  size_t bytes = TensorDtypeSize(input.dtype);
  for (const int64_t dim : shape) {
    if (dim <= 0) {
      GraphLogError() << "graph '" << decl_.id << "' lora input has a non-positive dim";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    const size_t factor = static_cast<size_t>(dim);
    if (bytes > std::numeric_limits<size_t>::max() / factor) {
      GraphLogError() << "graph '" << decl_.id << "' lora input byte size overflows";
      return MSLLM_ERROR_INVALID_ARGS;
    }
    bytes *= factor;
  }
  // Every gear shares the same lora tensor, so all gears must agree on
  // its byte size.
  if (lora_bytes_ != 0 && lora_bytes_ != bytes) {
    GraphLogError() << "graph '" << decl_.id << "' lora input size differs across gears";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  lora_bytes_ = bytes;
  return MSLLM_SUCCESS;
}

void GraphNodeBase::ShareInputs(const std::vector<size_t> &cross_gear, const std::vector<size_t> &imported) {
  // Appended after BuildPlan: the executor reads shared_inputs at Build time.
  plan_.shared_inputs.insert(plan_.shared_inputs.end(), cross_gear.begin(), cross_gear.end());
  plan_.imported_inputs = imported;
}

MSLlmStatus GraphNodeBase::Build() {
  if (executor_ == nullptr) {
    executor_ = GraphExecutorFactory::Instance().Create(decl_.backend);
    if (executor_ == nullptr) {
      GraphLogError() << "graph '" << decl_.id << "': no executor for backend '" << decl_.backend << "'";
      return MSLLM_ERROR_NOT_SUPPORTED;
    }
  }
  const MSLlmStatus built = executor_->Build(plan_);
  if (built != MSLLM_SUCCESS) {
    GraphLogError() << "graph '" << decl_.id << "': executor build failed";
    return built;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus GraphNodeBase::FinishBuild() {
  if (executor_ == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  const MSLlmStatus status = OnBuild();
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  if (lora_slot_ != kNoLoraSlot) {
    // Constant inputs are shared across gears: the first gear's tensor is the
    // one every gear reads.
    const ExecutorBuffer buffer = ConstInput(lora_slot_);
    if (buffer.data == nullptr || buffer.attr.bytes != lora_bytes_) {
      GraphLogError() << "graph '" << decl_.id << "' lora input does not match the manifest size";
      return MSLLM_ERROR_MODEL_LOAD;
    }
    lora_data_ = static_cast<uint8_t *>(buffer.data);
    // Zero is only the initial placeholder; its meaning is defined by the
    // exported graph (it need not equal the base model).
    if (ClearLora() != MSLLM_SUCCESS) {
      return MSLLM_ERROR_INTERNAL;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus GraphNodeBase::SetLoraData(const uint8_t *data, size_t bytes) {
  if (lora_slot_ == kNoLoraSlot) {
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  if (data == nullptr || bytes != lora_bytes_ || lora_data_ == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return memcpy_s(lora_data_, lora_bytes_, data, bytes) == EOK ? MSLLM_SUCCESS : MSLLM_ERROR_INTERNAL;
}

MSLlmStatus GraphNodeBase::WriteLoraChunk(size_t offset, const uint8_t *data, size_t bytes) {
  if (lora_slot_ == kNoLoraSlot) {
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  if (data == nullptr || lora_data_ == nullptr || offset > lora_bytes_ || bytes > lora_bytes_ - offset) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return memcpy_s(lora_data_ + offset, lora_bytes_ - offset, data, bytes) == EOK ? MSLLM_SUCCESS : MSLLM_ERROR_INTERNAL;
}

MSLlmStatus GraphNodeBase::ClearLora() {
  if (lora_slot_ == kNoLoraSlot) {
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  if (lora_data_ == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return memset_s(lora_data_, lora_bytes_, 0, lora_bytes_) == EOK ? MSLLM_SUCCESS : MSLLM_ERROR_INTERNAL;
}

MSLlmStatus GraphNodeBase::Launch(size_t gear, PipelineContext *ctx) {
  if (executor_ == nullptr || gear >= plan_.gears.size() || ctx == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  MSLlmStatus status = OnPrepareInput(ctx, gear);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  status = executor_->Run(gear);
  if (status != MSLLM_SUCCESS) {
    GraphLogError() << "graph '" << decl_.id << "' gear " << gear << " run failed";
    return status;
  }
  return OnCollectOutput(ctx, gear);
}

MSLlmStatus GraphNodeBase::Reset() { return executor_ != nullptr ? executor_->Reset() : MSLLM_SUCCESS; }

MSLlmStatus GraphNodeBase::PrepareRequest(const PipelineRequest &request) { return OnPrepareRequest(request); }

ExecutorBuffer GraphNodeBase::InputBuffer(size_t gear, size_t index) const {
  return executor_ != nullptr ? executor_->Input(gear, index) : ExecutorBuffer{};
}

ExecutorBuffer GraphNodeBase::OutputBuffer(size_t gear, size_t index) const {
  return executor_ != nullptr ? executor_->Output(gear, index) : ExecutorBuffer{};
}

ExecutorBuffer GraphNodeBase::OutputView(size_t gear, size_t index) const { return OutputBuffer(gear, index); }

bool GraphNodeBase::FindInput(const char *role, size_t *index) const {
  for (size_t i = 0; i < decl_.inputs.size(); ++i) {
    if (decl_.inputs[i].role == role) {
      *index = i;
      return true;
    }
  }
  return false;
}

bool GraphNodeBase::FindOutput(const char *role, size_t *index) const {
  for (size_t i = 0; i < decl_.outputs.size(); ++i) {
    if (decl_.outputs[i].role == role) {
      *index = i;
      return true;
    }
  }
  return false;
}

bool GraphNodeBase::InputLastDim(const char *role, int64_t *dim) const {
  size_t index = 0;
  if (!FindInput(role, &index)) {
    return false;
  }
  const std::vector<int64_t> &shape = plan_.gears[0].input_shapes[index];
  if (shape.empty()) {
    return false;
  }
  *dim = shape.back();
  return true;
}

bool GraphNodeBase::ReadResource(const std::string &entry, std::vector<uint8_t> *out) const {
  if (out == nullptr || resources_ == nullptr || entry.empty()) {
    return false;
  }
  out->clear();
  const MslPackageReader *reader = resources_->package_reader.get();
  if (reader != nullptr) {
    return const_cast<MslPackageReader *>(reader)->Read(entry, out);
  }
  std::ifstream in(resources_->package_root + "/" + entry, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    return false;
  }
  const std::streamoff size = in.tellg();
  if (size < 0) {
    return false;
  }
  in.seekg(0, std::ios::beg);
  out->resize(static_cast<size_t>(size));
  if (size > 0) {
    in.read(reinterpret_cast<char *>(out->data()), size);
    if (!in.good()) {
      out->clear();
      return false;
    }
  }
  return true;
}

bool GraphNodeBase::MapResource(const std::string &entry, const uint8_t **data, size_t *size) const {
  if (data == nullptr || size == nullptr || resources_ == nullptr || entry.empty()) {
    return false;
  }
  *data = nullptr;
  *size = 0;
  const MslPackageReader *reader = resources_->package_reader.get();
  if (reader == nullptr) {
    return false;
  }
  return const_cast<MslPackageReader *>(reader)->Mmap(entry, data, size);
}

}  // namespace mslite_llm
