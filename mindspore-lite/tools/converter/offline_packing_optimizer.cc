/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include <memory>
#include <algorithm>
#include <vector>
#include <string>
#include <map>
#include "tools/common/graph_util.h"
#include "mindspore/ops/op_def/sequence_ops.h"
#include "mindspore/ops/op_def/framework_ops.h"
#include "tools/converter/offline_packing_optimizer.h"
#include "tools/converter/quantizer/quant_param_holder.h"
#include "src/common/primitive_t_utils.h"
#include "src/common/ops/anf_utils.h"
#include "src/common/file_utils.h"
#include "nnacl_c/matmul_parameter.h"
#include "src/litert/kernel/cpu/int8/matmul_dynamic_base_int8.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_i.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_m.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_r.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_t.h"
#include "mindspore/core/include/ir/graph_utils.h"

using mindspore::kernel::MatmulDynamicBaseInt8CPUKernel;

namespace mindspore::lite {
namespace {
constexpr const int kPrimIndex = 0;
constexpr const int kSingleThread = 1;
const char kAndroidArmCpuBackendOption[] = "ANDROID_ARM_CPU";
}  // namespace

mindspore::lite::InnerContext *InitInnerContextForAndroidArmCpu() {
  // if the operation use thread_pool in inner context will throw exception.
  auto inner_context = new (std::nothrow) lite::InnerContext();
  MS_CHECK_TRUE_MSG(inner_context != nullptr, nullptr, "Create InnerContext failed.");
  auto ret = inner_context->Init();
  if (ret != RET_OK) {
    delete inner_context;
    MS_LOG(ERROR) << "InnerContext init failed.";
    return nullptr;
  }

  inner_context->thread_num_ = kSingleThread;
  inner_context->instructions_ctx_.support_sdot = true;
  return inner_context;
}

schema::PrimitiveType GetSchemaPrimitiveType(const AnfNodePtr &node) {
  auto primitive_t = GetPrimitiveT(node);
  if (primitive_t == nullptr) {
    MS_LOG(ERROR) << "Failed to generate PrimitiveT.";
    return schema::PrimitiveType::PrimitiveType_NONE;
  }
  return GetSchemaPrimType(primitive_t.get());
}

STATUS CreateMatmulPackDataIntoTable(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                                     OpParameter *op_parameter, kernel::KernelKey *desc,
                                     const mindspore::lite::InnerContext *ctx) {
  if (!KernelRegistry::GetInstance()->SupportKernel(*desc)) {
    MS_LOG(ERROR) << op_parameter->name_ << " is not supported.";
    return RET_ERROR;
  }

  kernel::LiteKernel *kernel =
    KernelRegistry::GetInstance()->GetLiteKernel(in_tensors, out_tensors, ctx, desc, op_parameter);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "Anf node cannot be nullptr.";
    return RET_ERROR;
  }
  kernel->set_name(op_parameter->name_);

  if (kernel->Prepare() != RET_OK) {
    MS_LOG(ERROR) << "Failed to generate pack data for " << op_parameter->name_ << ".";
    return RET_ERROR;
  }

  PackDataWrapper::GetInstance().AddPackedKernel(op_parameter->name_, kernel);
  return RET_OK;
}

schema::QuantType GetQuantType(const CNodePtr &cnode) {
  MS_CHECK_TRUE_MSG(cnode != nullptr, schema::QuantType::QuantType_QUANT_NONE, "cnode cannot be nullptr.");
  const std::map<lite::quant::QuantType, schema::QuantType> cast_mapping{
    {lite::quant::QuantType::QUANT_NONE, schema::QuantType::QuantType_QUANT_NONE},
    {lite::quant::QuantType::QUANT_WEIGHT, schema::QuantType::QuantType_QUANT_WEIGHT},
    {lite::quant::QuantType::QUANT_ALL, schema::QuantType::QuantType_QUANT_ALL},
    {lite::quant::QuantType::QUANT_DYNAMIC, schema::QuantType::QuantType_QUANT_DYNAMIC},
  };
  lite::quant::QuantType quant_type = lite::quant::QuantType::QUANT_NONE;

  auto quant_param_holder = GetCNodeQuantHolder(cnode);
  if (quant_param_holder != nullptr) {
    quant_type = quant_param_holder->quant_type();
  }
  if (cast_mapping.find(quant_type) == cast_mapping.end()) {
    MS_LOG(WARNING) << "Cannot find quant type " << quant_type << " in supported offline packing operations' list.";
    return schema::QuantType::QuantType_QUANT_NONE;
  }
  return cast_mapping.at(quant_type);
}

TypeId GetDataType(const CNodePtr &cnode, const std::vector<Tensor *> &in_tensors,
                   const std::vector<Tensor *> &out_tensors) {
  if (in_tensors.empty()) {
    MS_LOG(ERROR) << "in tensor is empty.";
    return kTypeUnknown;
  }

  // Currently, fp16 is not a supported option.
  TypeId data_type =
    in_tensors[0]->data_type() == kObjectTypeTensorType ? kNumberTypeFloat32 : in_tensors[0]->data_type();
  // How to judge quant type?
  auto quant_type = GetQuantType(cnode);
  if (quant_type == schema::QuantType_QUANT_WEIGHT) {
    data_type =
      in_tensors.front()->data_type() == kNumberTypeBool ? TypeId::kNumberTypeBool : TypeId::kNumberTypeFloat32;
  }
  return data_type;
}

STATUS CreateInputTensors(const CNodePtr &cnode, std::vector<Tensor *> *in_tensors) {
  std::vector<int> shape(0);
  mindspore::TypeId type_id = TypeId::kTypeUnknown;
  // Get tensor data and quant params from a parameter node with a default value
  auto get_param_tensor_data = [](const ParameterPtr &param_node, void **tensor_data,
                                  std::vector<lite::LiteQuantParam> *lite_quant_params) -> bool {
    if (param_node == nullptr) {
      MS_LOG(ERROR) << "param_node is nullptr.";
      return false;
    }
    auto tensor_info = std::static_pointer_cast<tensor::Tensor>(param_node->default_param());
    if (tensor_info == nullptr || tensor_info->device_address() == nullptr) {
      return false;
    }
    *tensor_data = tensor_info->device_address()->GetMutablePtr();
    auto quantization_params = tensor_info->quant_params();
    if (!quantization_params.empty()) {
      auto quantization_param = quantization_params.front();
      auto scale_list_attr = quantization_param->GetAttr(quant::kScaleList);
      auto scales = GetValue<std::vector<double>>(scale_list_attr);
      lite_quant_params->resize(scales.size());
    }
    return true;
  };

  for (size_t i = kPrimIndex + 1; i < cnode->size(); i++) {
    auto input_node = cnode->input(i);
    MS_CHECK_TRUE_MSG(input_node != nullptr, RET_ERROR, "Input node is nullptr.");
    if (opt::GetDataTypeFromAnfNode(input_node, &type_id) != RET_OK) {
      MS_LOG(ERROR) << "Cannot get data type from " << input_node->fullname_with_scope();
      return RET_ERROR;
    }
    void *tensor_data = nullptr;
    std::vector<lite::LiteQuantParam> lite_quant_params;
    Category category = input_node->isa<Parameter>() ? lite::Category::CONST_TENSOR : lite::Category::VAR;

    MS_CHECK_TRUE_MSG(GetCNodeOrParameterShapeVec(input_node, &shape) == RET_OK, RET_ERROR,
                      "Infer shape must be done when using offline packing.");
    MS_CHECK_TRUE_MSG(!shape.empty(), RET_ERROR, "Infer shape must be done when using offline packing.");
    // Get tensor data from parameter node.
    if (input_node->isa<Parameter>()) {
      auto param_node = input_node->cast<ParameterPtr>();
      MS_CHECK_TRUE_MSG(param_node != nullptr, RET_ERROR, "Cast input node to ParameterPtr failed.");
      if (param_node->has_default()) {
        MS_CHECK_TRUE_MSG(get_param_tensor_data(param_node, &tensor_data, &lite_quant_params), RET_ERROR,
                          "Get tensor data from parameter node failed.");
      }
    }
    auto in_tensor = new (std::nothrow) Tensor(type_id, shape);
    MS_CHECK_TRUE_MSG(in_tensor != nullptr, RET_ERROR, "Create input tensor failed.");
    in_tensor->set_category(category);
    // Tensor data is managed by funcGraph.
    in_tensor->set_data(tensor_data, false);
    // Setup quant params.
    in_tensor->set_quant_params(lite_quant_params);
    (void)in_tensors->emplace_back(in_tensor);
    shape.clear();
    type_id = TypeId::kTypeUnknown;
  }
  return RET_OK;
}

STATUS CreateOutputTensors(const CNodePtr &cnode, std::vector<Tensor *> *out_tensors) {
  std::vector<int> shape(0);
  mindspore::TypeId type_id = TypeId::kTypeUnknown;

  MS_CHECK_TRUE_MSG(GetCNodeOrParameterShapeVec(cnode, &shape) == RET_OK, RET_ERROR,
                    "Infer shape must be done when using offline packing.");
  MS_CHECK_TRUE_MSG(!shape.empty(), RET_ERROR, "Infer shape must be done when using offline packing.");
  if (opt::GetDataTypeFromAnfNode(cnode, &type_id) != RET_OK) {
    MS_LOG(ERROR) << "Cannot get data type from " + cnode->fullname_with_scope() + ".";
    return RET_ERROR;
  }
  auto out_tensor = new (std::nothrow) Tensor(type_id, shape);
  MS_CHECK_TRUE_MSG(out_tensor != nullptr, RET_ERROR, "Create output tensor failed.");
  (void)out_tensors->emplace_back(out_tensor);
  return RET_OK;
}

STATUS CreateLiteTensor(const CNodePtr &cnode, std::vector<Tensor *> *in_tensors, std::vector<Tensor *> *out_tensors) {
  auto ret = CreateInputTensors(cnode, in_tensors);
  if (ret != RET_OK) {
    return ret;
  }
  ret = CreateOutputTensors(cnode, out_tensors);
  if (ret != RET_OK) {
    return ret;
  }

  if (in_tensors->size() != cnode->size() - 1 || out_tensors->empty()) {
    MS_LOG(ERROR) << "Failed to populate input tensors for " << cnode->fullname_with_scope() << ".";
    return RET_ERROR;
  }

  return RET_OK;
}

STATUS MatmulPacking(const mindspore::CNodePtr &cnode_ptr, const FuncGraphPtr &funcGraphPtr,
                     const lite::InnerContext *ctx) {
  if (cnode_ptr == nullptr) {
    MS_LOG(ERROR) << "Matmul node cannot be nullptr.";
    return RET_ERROR;
  }
  auto primT = mindspore::lite::GetPrimitiveT(cnode_ptr->input(kPrimIndex));
  if (primT == nullptr) {
    MS_LOG(ERROR) << "Failed to generate PrimitiveT for " << cnode_ptr->fullname_with_scope() << ".";
    return RET_ERROR;
  }
  OpParameter *op_parameter = GetOpParameter(primT.get());
  if (op_parameter == nullptr) {
    MS_LOG(ERROR) << "Failed to generate op parameter for " << cnode_ptr->fullname_with_scope() << ".";
    return RET_ERROR;
  }
  op_parameter->thread_num_ = kSingleThread;
  op_parameter->quant_type_ = static_cast<int>(GetQuantType(cnode_ptr));

  constexpr size_t max_name_len = 100;
  if (memcpy_s(op_parameter->name_, max_name_len, cnode_ptr->fullname_with_scope().c_str(),
               cnode_ptr->fullname_with_scope().length()) != EOK) {
    MS_LOG(ERROR) << "Set op parameter name failed.";
    return RET_ERROR;
  }

  std::vector<Tensor *> in_tensors;
  std::vector<Tensor *> out_tensors;
  if (CreateLiteTensor(cnode_ptr, &in_tensors, &out_tensors) != RET_OK) {
    MS_LOG(ERROR) << "Failed to populate input tensors for " << cnode_ptr->fullname_with_scope() << ".";
    return RET_ERROR;
  }

  TypeId data_type = GetDataType(cnode_ptr, in_tensors, out_tensors);
  MS_CHECK_TRUE_MSG(data_type != TypeId::kTypeUnknown, RET_ERROR,
                    "Can't get data type from " + cnode_ptr->fullname_with_scope() + ".");
  kernel::KernelKey desc{kernel::KERNEL_ARCH::kCPU, data_type, NHWC, op_parameter->type_};

  return CreateMatmulPackDataIntoTable(in_tensors, out_tensors, op_parameter, &desc, ctx);
}

BackendType FindBackend(const std::string &target_backend) {
  if (target_backend == std::string(kAndroidArmCpuBackendOption)) {
    return BackendType::kAndroidArmCpuBackend;
  }
  return BackendType::kUnknownBackend;
}

STATUS OfflinePackingOptimizer::Optimize(const FuncGraphPtr &func_graph, const std::string &target_backend) {
  BackendType backend = FindBackend(target_backend);
  if (backend == BackendType::kUnknownBackend ||
      this->packing_strategies_selector_.find(backend) == this->packing_strategies_selector_.end() ||
      this->ctx_creator_selector_.find(backend) == this->ctx_creator_selector_.end()) {
    MS_LOG(ERROR) << target_backend << " is not supported to do offline packing.";
    return RET_ERROR;
  }

  // Get built-in backend optimizer.
  std::map<schema::PrimitiveType, OfflinePackingFunc> selected_backend_op_cvt =
    this->packing_strategies_selector_[backend];
  mindspore::lite::InnerContext *inner_context = this->ctx_creator_selector_[backend]();
  MS_CHECK_TRUE_MSG(inner_context != nullptr, RET_ERROR, "Failed to initialize runtime context.");

  auto anf_nodes = mindspore::TopoSort(func_graph->get_return());
  for (auto &anf_node : anf_nodes) {
    if (!utils::isa<CNodePtr>(anf_node)) {
      continue;
    }
    if (mindspore::opt::CheckPrimitiveType(anf_node, prim::kPrimReturn) ||
        mindspore::opt::CheckPrimitiveType(anf_node, prim::kPrimMakeTuple) ||
        mindspore::opt::CheckPrimitiveType(anf_node, prim::kPrimTupleGetItem)) {
      continue;
    }
    auto cnode = anf_node->cast<CNodePtr>();
    schema::PrimitiveType op_type = GetSchemaPrimitiveType(cnode->input(kPrimIndex));
    if (selected_backend_op_cvt.find(op_type) != selected_backend_op_cvt.end()) {
      OfflinePackingFunc packing_func = selected_backend_op_cvt[op_type];
      if (packing_func(cnode, func_graph, inner_context) != RET_OK) {
        MS_LOG(ERROR) << "Failed to pack for " << anf_node->fullname_with_scope();
        delete inner_context;
        return RET_ERROR;
      }
    }
  }
  delete inner_context;
  return RET_OK;
}
}  // namespace mindspore::lite
