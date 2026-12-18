/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "coder/session.h"
#include <set>
#include <sstream>
#include <vector>
#include <utility>
#include "coder/context.h"
#include "coder/allocator/allocator.h"
#include "coder/generator/inference/inference_generator.h"
#include "coder/generator/component/component.h"
#include "coder/opcoders/op_coder_builder.h"
#include "coder/opcoders/op_coder_register.h"
#include "coder/opcoders/kernel_registry.h"
#include "coder/utils/coder_utils.h"
#include "coder/utils/type_cast.h"
#include "coder/log.h"
#include "src/common/ops/populate/populate_register.h"
#include "src/litert/infer_manager.h"
#include "src/litert/lite_model.h"
#include "src/litert/allocator_dispatch.h"
#include "include/errorcode.h"
#include "include/model.h"
#include "src/common/file_utils.h"
#include "src/common/prim_util.h"
#include "coder/opcoders/nnacl/dequant/de_quant.h"
#include "coder/opcoders/parallel.h"

namespace mindspore::lite::micro {
namespace {
void FreeOpParameter(OpParameter *parameter) {
  if (parameter == nullptr) {
    return;
  }
  if (parameter->destroy_func_ != nullptr) {
    parameter->destroy_func_(parameter);
  }
  MSLiteFree(parameter);
}
}  // namespace

CoderSession::CoderSession() { allocator_ = MemoryAllocator::GetInstance(); }

int CoderSession::PassArgsToContext(const std::string &model_name) {
  context_->set_tensor_map(allocator_->tensors_map());
  context_->set_saved_weights(allocator_->saved_weights());
  context_->set_origin_weights(allocator_->origin_weights());
  context_->set_auxiliary_weights(allocator_->auxiliary_weights());
  size_t de_quant_max_workspace_size = nnacl::Dequant::GetInstance()->de_quant_max_workspace();
  size_t final_total_size = allocator_->total_buffer_size() > de_quant_max_workspace_size
                              ? allocator_->total_buffer_size()
                              : de_quant_max_workspace_size;
  context_->set_total_buffer_size(final_total_size);
  context_->set_graph_inputs(coder_graph_->input_tensors());
  context_->set_graph_outputs(coder_graph_->output_tensors());
  context_->set_shape_info_container(&shape_info_container_);
  context_->set_dynamic_mem_manager(&dynamic_mem_manager_);
  const Configurator *config = Configurator::GetInstance();
  if (config->target() != kRiscV && config->debug_mode()) {
    std::vector<std::string> blocks;
    blocks = AddDumpDataInfo(context_->code_blocks(), op_coders_);
    if (blocks.size() == 0) {
      MS_LOG(ERROR) << "AddDumpDataInfo failed.";
      return RET_ERROR;
    }
    context_->set_code_blocks(blocks);
  }
  context_->set_model_name(model_name);
  if (!context_->JudgeIsValid(Configurator::GetInstance()->keep_original_weight())) {
    MS_LOG(ERROR) << "Current model cannot keep-original-weight, due to existing generated tensor-data, please set "
                     "'keep_original_weight' to false.";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}

int CoderSession::Preprocess() {
  // assign memory
  int ret = AssignMemory();
  MS_CHECK_RET_CODE(ret, "assign memory failed");

  std::vector<lite::Tensor *> inputs = coder_graph_->input_tensors();
  if (Configurator::GetInstance()->code_mode() == CodeMode::Train) {
    auto labels = coder_graph_->label_tensors();
    inputs.insert(inputs.end(), labels.begin(), labels.end());
  }
  if (dynamic_) {
    const auto *config = Configurator::GetInstance();
    MS_CHECK_TRUE_MSG(config != nullptr, RET_NULL_PTR, "Config is a nullptr.");
    ret = shape_info_container_.Init(op_coders_, graph_inputs_shape_infos_);
    MS_CHECK_TRUE_MSG(ret == RET_OK, ret, "Init ShapeInfoContainer failed.");
    auto outputs = coder_graph_->output_tensors();
    ret = dynamic_mem_manager_.AllocDynamicMem(op_coders_, inputs, outputs, &shape_info_container_);
    MS_CHECK_TRUE_MSG(ret == RET_OK, ret, "DynamicMemManager AllocDynamicMem failed.");
  }
  // 2. prepare, init model parameters
  for (const auto &op_coder : op_coders_) {
    MS_CHECK_PTR(op_coder);
    MS_LOG(DEBUG) << "prepare: " << op_coder->name();
    ret = op_coder->Prepare(context_.get());
    MS_CHECK_RET_CODE(ret, "prepare coder " << op_coder->name() << " failed");
    allocator_->enable_is_next();
  }
  return RET_OK;
}

int CoderSession::AssignMemory() {
  std::vector<lite::Tensor *> inputs = coder_graph_->input_tensors();
  if (Configurator::GetInstance()->code_mode() == CodeMode::Train) {
    auto labels = coder_graph_->label_tensors();
    inputs.insert(inputs.end(), labels.begin(), labels.end());
  }
  return allocator_->Assign(inputs, coder_graph_->output_tensors(), op_coders_, coder_graph_->all_tensors(),
                            Configurator::GetInstance()->changeable_weights_name());
}

int CoderSession::DoCode() {
  int ret = RET_OK;
  for (const auto &op_coder : op_coders_) {
    MS_CHECK_PTR(op_coder);
    MS_LOG(DEBUG) << "code: " << op_coder->name();
    ret = op_coder->DoCode(this->context_.get());
    MS_CHECK_RET_CODE(ret, "do coder " << op_coder->name() << " failed");
  }
  return ret;
}
int CoderSession::Run(const std::string &model_name) {
  MS_LOG(INFO) << "start run opcoders";

  int ret = Preprocess();
  MS_CHECK_RET_CODE(ret, "preprocess failed");

  ret = DoCode();
  MS_CHECK_RET_CODE(ret, "do code failed");

  ret = PassArgsToContext(model_name);
  MS_CHECK_RET_CODE(ret, "PassArgsToContext failed");
  MS_LOG(INFO) << "run opcoders success";
  return ret;
}

int CoderSession::GenerateCode() {
  MS_LOG(INFO) << "CoderSession::GenerateCode start";
  auto generator = std::make_shared<InferenceGenerator>(std::move(context_));
  MS_CHECK_PTR(generator);

  // when use file, coder context need to remove initial parameters from tensors info
  // we use tmp_tensor_list to storage
  int ret = generator->GenerateCode();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "generate code failed";
  }
  MS_LOG(INFO) << "CoderSession::GenerateCode done";
  return ret;
}

int CoderSession::Init(const void *content, int size, const int model_index, bool end_flag, bool enable_fp16) {
  MS_LOG(INFO) << "CoderSession::Init start";
  Model *model = lite::Model::Import(static_cast<const char *>(content), size);
  MS_CHECK_PTR(model);
  coder_graph_ = std::make_unique<CoderGraph>(model);
  InitGlobalVariable(model_index);
  InitThread(model_index);
  context_ = std::make_unique<CoderContext>(model_index);
  context_->set_end_flag(end_flag);
  enable_fp16_ = enable_fp16;
  Configurator *config = Configurator::GetInstance();
  MS_CHECK_TRUE_MSG(config != nullptr, RET_NULL_PTR, "Config is a nullptr.");
  dynamic_ = !config->graph_inputs_shape_infos().empty();
  MS_LOG(INFO) << "CoderSession::Init done";
  return RET_OK;
}

int CoderSession::Build() {
  if (coder_graph_ == nullptr) {
    return RET_ERROR;
  }
  int ret = this->CompileGraph();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "CompileGraph failed: " << ret;
    return ret;
  }
  return RET_OK;
}

int CoderSession::InitOpcodersInputsAndOutputs() {
  std::map<Tensor *, OperatorCoder *> tensor_pre_coders;                // a tensor is a certain coder's output
  std::map<Tensor *, std::vector<OperatorCoder *>> tensor_post_coders;  // a tensor is many coder's input
  for (const auto &op_coder : op_coders_) {
    for (auto *in_tensor : op_coder->input_tensors()) {
      tensor_post_coders[in_tensor].emplace_back(op_coder.get());
    }
    for (auto *output_tensor : op_coder->output_tensors()) {
      tensor_pre_coders[output_tensor] = op_coder.get();
    }
  }
  for (const auto &op_coder : op_coders_) {
    op_coder->SetInputOps({});
    std::vector<Tensor *> inputs = op_coder->input_tensors();
    for (const auto &tensor : inputs) {
      auto item = tensor_pre_coders.find(tensor);
      if (item != tensor_pre_coders.end() && item->second != op_coder.get()) {
        op_coder->AddInputOp(item->second);
      }
    }

    op_coder->SetOutputOps({});
    std::vector<Tensor *> outputs = op_coder->output_tensors();
    for (const auto &tensor : outputs) {
      auto item = tensor_post_coders.find(tensor);
      if (item != tensor_post_coders.end()) {
        for (auto *find_coder : item->second) {
          if (find_coder == op_coder.get()) {
            continue;
          }
          op_coder->AddOutputOp(find_coder);
        }
      }
    }
  }
  return RET_OK;
}

int CoderSession::InitTensorsRef() {
  auto all_tensors = coder_graph_->all_tensors();
  for (auto &tensor : all_tensors) {
    size_t refcount = 0;
    for (const auto &node : this->op_coders_) {
      auto inputs = node->input_tensors();
      auto iter = std::find(inputs.begin(), inputs.end(), tensor);
      if (iter != inputs.end()) {
        refcount++;
      }
    }
    tensor->set_ref_count(refcount);
    tensor->set_init_ref_count(refcount);
  }
  return RET_OK;
}

OpParameter *CoderSession::GenParameterAndInfer(const LiteGraph::Node *node, const std::vector<lite::Tensor *> &inputs,
                                                const std::vector<lite::Tensor *> *outputs) const {
  auto primitive = node->primitive_;
  MS_CHECK_PTR_RET_NULL(primitive);
  auto parame_gen =
    PopulateRegistry::GetInstance()->GetParameterCreator(GetPrimitiveType(primitive, schema_version_), schema_version_);
  MS_CHECK_PTR_RET_NULL(parame_gen);
  auto parameter = parame_gen(primitive);
  MS_CHECK_PTR_RET_NULL(parameter);
  auto ret = KernelInferShape(inputs, *outputs, parameter);
  if (ret == RET_INFER_INVALID) {
    MS_LOG(INFO) << "InferShape shouldn't be done before runtime, name: " << node->name_
                 << ", type: " << GetPrimitiveTypeName(primitive, schema_version_) << "flag set to false.";
  } else if (ret != RET_OK) {
    MS_LOG(ERROR) << "InferShape failed, name: " << node->name_
                  << ", type: " << GetPrimitiveTypeName(primitive, schema_version_);
    FreeOpParameter(parameter);
    return nullptr;
  }
  return parameter;
}

bool CoderSession::ResolveNodeTensors(const LiteGraph::Node *node, const std::vector<lite::Tensor *> &all_tensors,
                                      NodeLowering *lowering) const {
  lowering->input_indices = node->input_indices_;
  lowering->output_indices = node->output_indices_;
  // The indices come from a flatbuffer the user may have produced elsewhere, so
  // every one of them is checked before it is used.
  for (auto index : lowering->input_indices) {
    if (index >= all_tensors.size()) {
      lowering->reason = "input tensor index out of range";
      return false;
    }
    lowering->inputs.push_back(all_tensors.at(index));
  }
  for (auto index : lowering->output_indices) {
    if (index >= all_tensors.size()) {
      lowering->reason = "output tensor index out of range";
      return false;
    }
    lowering->outputs.push_back(all_tensors.at(index));
  }
  if (lowering->inputs.empty()) {
    lowering->reason = "node has no input tensor";
    return false;
  }
  if (lowering->outputs.empty()) {
    lowering->reason = "node has no output tensor";
    return false;
  }
  return true;
}

std::unique_ptr<OperatorCoder> CoderSession::BuildNodeCoder(const LiteGraph::Node *node, NodeLowering *lowering,
                                                            OpCoderBuilder *builder) const {
  OpParameter *parameter = nullptr;
  const bool is_custom_op = IsCustomNode(node->primitive_, schema_version_);
  const bool is_built_in_custom_op = IsBuiltInCustomNode(node->primitive_, schema_version_);
  if (is_custom_op && !is_built_in_custom_op) {
    KernelRegistry::GetInstance()->RegisterKernel(schema::PrimitiveType_Custom);
  } else {
    parameter = GenParameterAndInfer(node, lowering->inputs, &lowering->outputs);  // built-in ops infer
    if (parameter == nullptr) {
      lowering->reason = "no parameter creator, or InferShape failed for this op";
      return nullptr;
    }
  }
  const Configurator *config = Configurator::GetInstance();
  if (config == nullptr) {
    lowering->reason = "micro configurator is unavailable";
    return nullptr;
  }
  const TypeId tensor_data_type = NodeInputDataType(node, lowering->inputs, lowering->outputs, schema_version_);
  auto op_coder = builder->inputs(lowering->inputs)
                    .outputs(lowering->outputs)
                    .node(node)
                    .parameter(parameter)
                    .target(config->target())
                    .support_parallel(config->support_parallel())
                    .data_type(tensor_data_type)
                    .mode(config->code_mode())
                    .input_indices(lowering->input_indices)
                    .output_indices(lowering->output_indices)
                    .is_builtin_custom(is_built_in_custom_op)
                    .is_dynamic(dynamic_)
                    .build(schema_version_);
  if (op_coder == nullptr) {
    lowering->reason = "no opcoder registered for (target=" + config->target_name() +
                       ", data_type=" + EnumNameDataType(tensor_data_type) + ")";
  }
  return op_coder;
}

void CoderSession::ReportUnsupportedNodes(const std::vector<std::string> &unsupported) const {
  std::ostringstream oss;
  oss << "==========micro codegen cannot lower " << unsupported.size() << " node(s) for target "
      << Configurator::GetInstance()->target_name() << "==========\n";
  for (const auto &item : unsupported) {
    oss << "  " << item << "\n";
  }
  oss << "No source code was generated. An opcoder must be registered for the exact"
      << " (target, data_type, op) triple; see OpCoderFactory's registry.";
  MS_LOG(ERROR) << oss.str();
}

int CoderSession::CreateOpCoders() {
  const Model *model = coder_graph_->model();
  if (model == nullptr) {
    MS_LOG(ERROR) << "Graph model is nullptr";
    return RET_ERROR;
  }
  schema_version_ = reinterpret_cast<const lite::LiteModel *>(model)->GetSchemaVersion();
  std::vector<lite::Tensor *> all_tensors = coder_graph_->all_tensors();
  MS_CHECK_TRUE_MSG(!all_tensors.empty(), RET_ERROR, "coder_graph has no any tensors");
  OpCoderBuilder builder;
  // Collect every node that cannot be lowered instead of failing on the first one:
  // the user is fixing a graph they cannot see (a .ms), so one complete list is far
  // more useful than a single node plus a full-graph dump.
  std::vector<std::string> unsupported;
  for (const auto *node : model->graph_.all_nodes_) {
    if (node == nullptr) {
      MS_LOG(ERROR) << "node is nullptr";
      return RET_ERROR;
    }
    NodeLowering lowering;
    std::unique_ptr<OperatorCoder> op_coder;
    if (ResolveNodeTensors(node, all_tensors, &lowering)) {
      op_coder = BuildNodeCoder(node, &lowering, &builder);
      builder.Reset();
    }
    if (!lowering.reason.empty()) {
      std::ostringstream oss;
      oss << node->name_ << " (op: " << GetPrimitiveTypeName(node->primitive_, schema_version_)
          << ") : " << lowering.reason;
      unsupported.emplace_back(oss.str());
      continue;
    }
    op_coders_.push_back(std::move(op_coder));
  }
  if (!unsupported.empty()) {
    ReportUnsupportedNodes(unsupported);
    return RET_ERROR;
  }
  (void)InitOpcodersInputsAndOutputs();
  return RET_OK;
}

int CoderSession::InitCodeGraph() {
  MS_CHECK_RET_CODE(coder_graph_->ConvertTensors(enable_fp16_), "convert tensors failed");
  if (!Configurator::GetInstance()->keep_original_weight()) {
    MS_CHECK_RET_CODE(coder_graph_->RemoveCast(), "Remove cast failed");
  }
  MS_CHECK_RET_CODE(coder_graph_->InitGraphInOutTensors(), "init graph inputs and outputs failed");
  return RET_OK;
}

int CoderSession::CompileGraph() {
  MS_LOG(INFO) << "CompileGraph";
  MS_CHECK_RET_CODE(InitCodeGraph(), "InitGraphInOutTensors failed");
  MS_CHECK_RET_CODE(CreateOpCoders(), "CreateOpCoders failed!");
  MS_CHECK_RET_CODE(InitTensorsRef(), "InitTensorsRefcount failed!");
  if (dynamic_) {
    Configurator::GetInstance()->set_dynamic_shape(true);
    std::vector<lite::Tensor *> inputs = coder_graph_->input_tensors();
    auto &graph_inputs_shape_infos = Configurator::GetInstance()->graph_inputs_shape_infos();
    MS_CHECK_TRUE_MSG(inputs.size() == graph_inputs_shape_infos.size(), RET_ERROR,
                      "Config graph_inputs_shape's num cannot match.");
    for (size_t i = 0; i < inputs.size(); ++i) {
      graph_inputs_shape_infos_[inputs[i]] = graph_inputs_shape_infos[i];
    }
  }
  for (auto &op_coder : op_coders_) {
    op_coder->set_shape_info_container(&shape_info_container_);
    op_coder->set_dynamic_mem_manager(&dynamic_mem_manager_);
  }
  return RET_OK;
}
CoderSession::~CoderSession() { allocator_->Free(); }
}  // namespace mindspore::lite::micro
