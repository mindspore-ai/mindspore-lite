/**
 * Copyright 2020-2026 Huawei Technologies Co., Ltd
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
#include "tools/converter/parser/onnx/onnx_model_parser.h"
#include <algorithm>
#include <map>
#include <memory>
#include <queue>
#include <set>
#include <unordered_map>
#include <utility>
#include <vector>
#include "include/registry/node_parser_registry.h"
#include "ir/func_graph.h"
#include "mindspore/ops/op_def/nn_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_lite_ops.h"
#include "infer/make_tuple.h"
#include "infer/return.h"
#include "infer/tuple_get_item.h"
#include "src/common/log_util.h"
#include "tools/common/graph_util.h"
#include "tools/common/protobuf_utils.h"
#include "tools/common/tensor_util.h"
#include "tools/converter/converter_context.h"
#include "tools/converter/parser/lite_model_parser_creator.h"
#include "tools/converter/parser/onnx/onnx_inputs_adjust.h"
#include "tools/converter/parser/onnx/onnx_megatron_op_adjust.h"
#include "tools/converter/parser/onnx/onnx_nonzero_adjust.h"
#include "tools/converter/parser/onnx/onnx_pad_adjust.h"
#include "tools/converter/parser/onnx/onnx_concat_adjust.h"
#include "tools/converter/parser/onnx/onnx_quantize_linear_adjust.h"
#include "tools/converter/parser/onnx/onnx_qlinear_adjust.h"
#include "tools/converter/parser/onnx/onnx_deform_conv2d_adjust.h"
#include "tools/converter/parser/onnx/onnx_custom_op_adjust.h"
#include "tools/converter/parser/onnx/onnx_shape_adjust.h"
#include "tools/converter/parser/onnx/onnx_isnan_adjust.h"
#include "tools/converter/parser/parser_utils.h"
#include "tools/converter/parser/unify_format.h"
#include "tools/converter/quantizer/quant_param_holder.h"
#include "tools/optimizer/common/fusion_trace_utils.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "tools/converter/parser/onnx/onnx_dtype_adjust.h"
#include "tools/converter/parser/einsum_adjust.h"

using mindspore::converter::kFmkTypeOnnx;
#include "ir/tensor_new.h"
namespace mindspore {
namespace lite {
namespace {
constexpr int kOnnxTensorQuantParamOpsetVersion = 19;

int Onnx2AnfAdjust(const std::set<FuncGraphPtr> &all_func_graphs, const converter::ConverterParameters &flag,
                   bool enable_micro, const std::string &micro_target) {
  for (const auto &func_graph : all_func_graphs) {
    CHECK_NULL_RETURN(func_graph);
    if (!OnnxMegatronOpAdjust::Adjust(func_graph, flag)) {
      MS_LOG(ERROR) << "onnx magatron adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    if (!OnnxInputAdjust::Adjust(func_graph, flag)) {
      MS_LOG(ERROR) << "onnx adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    if (!OnnxShapeAdjust::Adjust(func_graph)) {
      MS_LOG(ERROR) << "onnx shape adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    if (!OnnxIsNanAdjust::Adjust(func_graph)) {
      MS_LOG(ERROR) << "onnx isnan adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    if (!OnnxDtypeAdjust::Adjust(func_graph, flag)) {
      MS_LOG(ERROR) << "onnx dtype adjust failed!";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    if (!OnnxPadAdjust::Adjust(func_graph)) {
      MS_LOG(ERROR) << "onnx pad adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    if (!OnnxConcatAdjust::Adjust(func_graph)) {
      MS_LOG(ERROR) << "onnx OnnxConcatOp adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    if (!OnnxNonZeroAdjust::Adjust(func_graph)) {
      MS_LOG(ERROR) << "onnx nonzero adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    auto einsum_adjust = std::make_shared<EinsumAdjust>();
    MS_CHECK_TRUE_MSG(einsum_adjust != nullptr, RET_NULL_PTR, "einsum_adjust is nullptr.");
    if (!einsum_adjust->Adjust(func_graph)) {
      MS_LOG(ERROR) << "Adjust einsum failed!";
      return RET_ERROR;
    }
    constexpr auto kRiscvTarget = "RISCV";
    const bool is_supported_micro = enable_micro && (micro_target == kRiscvTarget || micro_target == "x86");
    if (is_supported_micro) {
      if (!OnnxQuantizeLinearAdjust::LowerToQuantDTypeCast(func_graph)) {
        MS_LOG(ERROR) << "onnx Q/DQ lowering to QuantDTypeCast failed.";
        ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
        return RET_ERROR;
      }
      if (!OnnxQLinearAdjust::Adjust(func_graph)) {
        MS_LOG(ERROR) << "onnx QLinear adjust failed.";
        ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
        return RET_ERROR;
      }
    } else {
      if (OnnxQLinearAdjust::HasOp(func_graph)) {
        MS_LOG(ERROR) << "ONNX QLinear operators are only supported for RISCV or x86 micro targets.";
        ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_NOT_SUPPORT);
        return RET_NOT_SUPPORT;
      }
      if (!OnnxQuantizeLinearAdjust::Adjust(func_graph)) {
        MS_LOG(ERROR) << "onnx quantize linear adjust failed.";
        ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
        return RET_ERROR;
      }
    }
    if (!OnnxDeformConv2dAdjust::Adjust(func_graph)) {
      MS_LOG(ERROR) << "onnx MMCVModulatedDeformConv2d adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
    if (!OnnxCustomOpAdjust::Adjust(func_graph)) {
      MS_LOG(ERROR) << "onnx OnnxCustomOp adjust failed.";
      ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
      return RET_ERROR;
    }
  }
  return RET_OK;
}

STATUS BuildReturnNode(const FuncGraphPtr &anf_graph, const std::vector<AnfNodePtr> &return_inputs) {
  MS_CHECK_TRUE_RET(anf_graph != nullptr, RET_NULL_PTR);
  auto return_prim = std::make_shared<ops::Return>();
  if (return_prim == nullptr) {
    MS_LOG(ERROR) << "new Return failed";
    return RET_NULL_PTR;
  }
  if (return_inputs.empty()) {
    MS_LOG(ERROR) << "return input is empty";
    return RET_ERROR;
  }
  auto input = return_inputs[0];
  MS_CHECK_TRUE_MSG(input != nullptr, RET_NULL_PTR, "input is nullptr");
  auto abstract = input->abstract();
  if (abstract == nullptr) {
    MS_LOG(ERROR) << "Input node abstract is null, node: " << input->fullname_with_scope();
    return RET_ERROR;
  }

  auto return_prim_c = return_prim->GetPrim();
  CHECK_NULL_RETURN(return_prim_c);
  auto return_cnode = anf_graph->NewCNode(return_prim_c, return_inputs);
  if (return_cnode == nullptr) {
    MS_LOG(ERROR) << "new cnode error";
    return RET_ERROR;
  }
  return_cnode->set_fullname_with_scope("Return");
  return_cnode->set_abstract(abstract);
  anf_graph->set_return(return_cnode);
  return RET_OK;
}

STATUS BuildParameterNode(const ParameterPtr &parameter_node, const onnx::TensorProto &tensor,
                          const std::string &model_file,
                          std::map<std::string, std::pair<size_t, uint8_t *>> *external_datas) {
  MS_CHECK_TRUE_RET(parameter_node != nullptr, RET_NULL_PTR);
  auto data_type = OnnxNodeParser::GetDataTypeFromOnnx(static_cast<onnx::TensorProto_DataType>(tensor.data_type()));
  if (data_type == kTypeUnknown) {
    MS_LOG(ERROR) << "not support onnx data type " << static_cast<onnx::TensorProto_DataType>(tensor.data_type());
    return RET_ERROR;
  }
  std::vector<int64_t> shape_vector(tensor.dims().begin(), tensor.dims().end());
  auto abstract_tensor = CreateTensorAbstract(shape_vector, data_type);
  if (abstract_tensor == nullptr) {
    MS_LOG(ERROR) << "Create tensor abstract failed";
    return RET_ERROR;
  }
  parameter_node->set_abstract(abstract_tensor);
  parameter_node->set_name(tensor.name());

  tensor::TensorPtr tensor_info;
  if (tensor.data_location() != onnx::TensorProto::EXTERNAL) {
    tensor_info = OnnxNodeParser::CopyOnnxTensorData(tensor);
    if (tensor_info == nullptr) {
      MS_LOG(ERROR) << "copy data failed.";
      return RET_ERROR;
    }
  } else {
    tensor_info = tensor::from_spec(data_type, shape_vector, device::DeviceType::kCPU);
    MS_CHECK_TRUE_MSG(tensor_info != nullptr, RET_NULL_PTR, "create tensor_info return nullptr");
    std::vector<int> shape;
    for (const auto &dim : shape_vector) {
      if (dim > static_cast<int64_t>(INT_MAX) || dim < static_cast<int64_t>(INT_MIN)) {
        MS_LOG(ERROR) << "Shape dimension " << dim << " out of int32 range";
        return RET_ERROR;
      }
      shape.push_back(static_cast<int>(dim));
    }
    auto status = OnnxNodeParser::LoadOnnxExternalTensorData(tensor, tensor_info, model_file, external_datas);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "load external data failed.";
      return status;
    }
  }
  parameter_node->set_default_param(tensor_info);
  return RET_OK;
}

STATUS BuildOpOutputs(const onnx::NodeProto &onnx_node, const FuncGraphPtr &anf_graph,
                      std::unordered_map<std::string, AnfNodePtr> *anf_nodes_map, const CNodePtr &cnode) {
  CHECK_NULL_RETURN(anf_graph);
  CHECK_NULL_RETURN(anf_nodes_map);
  if (onnx_node.output_size() == 1) {
    auto abstract_tensor = CreateTensorAbstract({}, kNumberTypeFloat32);
    if (abstract_tensor == nullptr) {
      MS_LOG(ERROR) << "Create tensor abstarct failed";
      return RET_ERROR;
    }
    cnode->set_abstract(abstract_tensor);
    anf_nodes_map->emplace(onnx_node.output(0), cnode);
  } else {
    AbstractBasePtrList abstract_list;
    int op_idx = 0;
    for (const auto &output_name : onnx_node.output()) {
      auto abstract_tensor = CreateTensorAbstract({}, kNumberTypeFloat32);
      if (abstract_tensor == nullptr) {
        MS_LOG(ERROR) << "Create tensor abstarct failed";
        return RET_ERROR;
      }
      abstract_list.emplace_back(abstract_tensor);
      auto tuple_get_item_prim_ptr = std::make_shared<ops::TupleGetItem>();
      if (tuple_get_item_prim_ptr == nullptr) {
        MS_LOG(ERROR) << "new TupleGetItem failed";
        return RET_NULL_PTR;
      }
      auto tuple_get_item_prim_c = tuple_get_item_prim_ptr->GetPrim();
      MS_CHECK_TRUE_MSG(tuple_get_item_prim_c != nullptr, RET_NULL_PTR, "create tuple_get_item_prim_c return nullptr");
      auto tuple_get_item_prim = NewValueNode(tuple_get_item_prim_c);
      MS_CHECK_TRUE_MSG(tuple_get_item_prim != nullptr, RET_NULL_PTR, "create ValueNode return nullptr");
      auto get_item_value = NewValueNode(MakeValue<int64_t>(op_idx));
      MS_CHECK_TRUE_MSG(get_item_value != nullptr, RET_NULL_PTR, "create ValueNode return nullptr");
      std::vector<AnfNodePtr> inputs{tuple_get_item_prim, cnode, get_item_value};
      CNodePtr get_item_cnode = anf_graph->NewCNode(inputs);
      if (get_item_cnode == nullptr) {
        MS_LOG(ERROR) << "new cnode error";
        return RET_ERROR;
      }
      get_item_cnode->set_fullname_with_scope(cnode->fullname_with_scope() + "_getitem_" + std::to_string(op_idx));
      auto get_item_abstract = CreateTensorAbstract({}, kNumberTypeFloat32);
      if (get_item_abstract == nullptr) {
        MS_LOG(ERROR) << "Create tensor abstarct failed";
        return RET_ERROR;
      }
      get_item_cnode->set_abstract(get_item_abstract);
      anf_nodes_map->emplace(output_name, get_item_cnode);
      op_idx++;
    }
    auto new_abstract_list = std::make_shared<abstract::AbstractTuple>(abstract_list);
    CHECK_NULL_RETURN(new_abstract_list);
    cnode->set_abstract(new_abstract_list);
  }
  return RET_OK;
}

STATUS ConvertConstTensors(const onnx::GraphProto &onnx_graph, const FuncGraphPtr &func_graph_ptr,
                           std::unordered_map<std::string, AnfNodePtr> *anf_nodes_map, const std::string &model_file) {
  CHECK_NULL_RETURN(func_graph_ptr);
  CHECK_NULL_RETURN(anf_nodes_map);
  std::map<std::string, std::pair<size_t, uint8_t *>> external_datas;
  auto free_external_data = [&external_datas]() {
    for (auto &&item : external_datas) {
      if (item.second.second) {
        delete[] item.second.second;
      }
    }
    external_datas.clear();
  };
  for (const auto &onnx_const_value : onnx_graph.initializer()) {
    auto parameter = func_graph_ptr->add_parameter();
    MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "create parameter return nullptr");
    auto status = BuildParameterNode(parameter, onnx_const_value, model_file, &external_datas);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "parameter node build failed.";
      free_external_data();
      return status;
    }
    anf_nodes_map->emplace(onnx_const_value.name(), parameter);
  }
  free_external_data();
  return RET_OK;
}

STATUS ConvertGraphInputs(const onnx::GraphProto &onnx_graph, const FuncGraphPtr &func_graph_ptr,
                          std::unordered_map<std::string, AnfNodePtr> *anf_nodes_map) {
  CHECK_NULL_RETURN(func_graph_ptr);
  CHECK_NULL_RETURN(anf_nodes_map);
  for (int i = 0; i < onnx_graph.input().size(); ++i) {
    const auto &input_value = onnx_graph.input(i);
    if (anf_nodes_map->find(input_value.name()) != anf_nodes_map->end()) {
      continue;
    }
    auto parameter = func_graph_ptr->add_parameter();
    MS_CHECK_TRUE_MSG(parameter != nullptr, RET_NULL_PTR, "create parameter return nullptr");
    auto data_type = OnnxNodeParser::GetDataTypeFromOnnx(
      static_cast<onnx::TensorProto_DataType>(input_value.type().tensor_type().elem_type()));
    if (data_type == kTypeUnknown) {
      MS_LOG(ERROR) << "not support onnx data type "
                    << static_cast<onnx::TensorProto_DataType>(input_value.type().tensor_type().elem_type());
      return RET_ERROR;
    }
    std::vector<int64_t> shape_vector =
      ConverterInnerContext::GetInstance()->GetGraphInputTensorShape(input_value.name());
    if (ConverterInnerContext::GetInstance()->GetGraphInputTensorShapeMapSize() > 0 && shape_vector.empty()) {
      MS_LOG(WARNING) << "Cannot find name in map. name is " << input_value.name();
    }
    if (shape_vector.empty()) {
      auto onnx_shape = input_value.type().tensor_type().shape().dim();
      std::transform(onnx_shape.begin(), onnx_shape.end(), std::back_inserter(shape_vector),
                     [](const onnx::TensorShapeProto_Dimension &val) { return static_cast<int64_t>(val.dim_value()); });
      std::replace(shape_vector.begin(), shape_vector.end(), 0, -1);
    }
    auto abstract_tensor = CreateTensorAbstract(shape_vector, data_type);
    if (abstract_tensor == nullptr) {
      MS_LOG(ERROR) << "Create tensor abstarct failed";
      return RET_ERROR;
    }
    parameter->set_abstract(abstract_tensor);
    parameter->set_name(input_value.name());
    anf_nodes_map->emplace(input_value.name(), parameter);
  }
  return RET_OK;
}

void ResolveStaticOutputShape(const AnfNodePtr &cnode, const onnx::ValueInfoProto &graph_out) {
  // For ops whose output shape depends on a runtime input (e.g. ConstantOfShape), shape
  // inference returns INVALID and the abstract shape stays empty/dynamic. Fall back to the
  // static shape declared in the ONNX value_info so micro codegen sees a concrete shape.
  auto out_abstract = cnode->abstract();
  if (out_abstract == nullptr || !graph_out.has_type() || !graph_out.type().has_tensor_type() ||
      !graph_out.type().tensor_type().has_shape()) {
    return;
  }
  ShapeVector out_shape;
  if (opt::FetchShapeFromAbstract(out_abstract, &out_shape) == RET_OK && !JudgeDynamicShape(out_shape)) {
    return;
  }
  std::vector<int64_t> static_shape;
  bool all_static = true;
  for (const auto &dim : graph_out.type().tensor_type().shape().dim()) {
    if (!dim.has_dim_value() || dim.dim_value() <= 0) {
      all_static = false;
      break;
    }
    static_shape.push_back(dim.dim_value());
  }
  if (!all_static || static_shape.empty()) {
    return;
  }
  auto data_type = OnnxNodeParser::GetDataTypeFromOnnx(
    static_cast<onnx::TensorProto_DataType>(graph_out.type().tensor_type().elem_type()));
  auto new_abstract = CreateTensorAbstract(static_shape, data_type);
  if (new_abstract != nullptr) {
    cnode->set_abstract(new_abstract);
  }
}

STATUS ConvertGraphOutputs(const onnx::GraphProto &onnx_graph, const FuncGraphPtr &anf_graph,
                           const std::unordered_map<std::string, AnfNodePtr> &anf_nodes_map) {
  MS_CHECK_TRUE_RET(anf_graph != nullptr, RET_NULL_PTR);
  std::vector<AnfNodePtr> return_inputs;
  if (onnx_graph.output_size() == 0) {
    MS_LOG(ERROR) << "onnx graph has no output";
    return RET_ERROR;
  }
  if (onnx_graph.output_size() > 1) {
    std::vector<AnfNodePtr> make_tuple_inputs;
    auto make_tuple_prim_ptr = std::make_shared<ops::MakeTuple>();
    AbstractBasePtrList elem;
    if (make_tuple_prim_ptr == nullptr) {
      MS_LOG(ERROR) << "new MakeTuple failed";
      return RET_NULL_PTR;
    }
    for (const auto &graph_out : onnx_graph.output()) {
      if (anf_nodes_map.find(graph_out.name()) == anf_nodes_map.end()) {
        MS_LOG(ERROR) << "graph output get failed.";
        return RET_ERROR;
      }
      auto cnode = anf_nodes_map.at(graph_out.name());
      if (cnode == nullptr) {
        MS_LOG(ERROR) << "Can't find input node.";
        return RET_NOT_FIND_OP;
      }
      ResolveStaticOutputShape(cnode, graph_out);
      elem.emplace_back(cnode->abstract());
      make_tuple_inputs.emplace_back(cnode);
    }
    auto make_tuple_prim_c = make_tuple_prim_ptr->GetPrim();
    CHECK_NULL_RETURN(make_tuple_prim_c);
    auto make_tuple_cnode = anf_graph->NewCNode(make_tuple_prim_c, make_tuple_inputs);
    if (make_tuple_cnode == nullptr) {
      MS_LOG(ERROR) << "new cnode error";
      return RET_ERROR;
    }

    make_tuple_cnode->set_fullname_with_scope("return tuple");
    make_tuple_cnode->set_abstract(std::make_shared<abstract::AbstractTuple>(elem));
    return_inputs.emplace_back(make_tuple_cnode);
  } else {
    const auto &graph_out = onnx_graph.output(0);
    if (anf_nodes_map.find(graph_out.name()) == anf_nodes_map.end()) {
      MS_LOG(ERROR) << "graph output get failed.";
      return RET_ERROR;
    }
    auto cnode = anf_nodes_map.at(graph_out.name());
    if (cnode == nullptr) {
      MS_LOG(ERROR) << "Can't find input node.";
      return RET_NOT_FIND_OP;
    }
    ResolveStaticOutputShape(cnode, graph_out);
    return_inputs.emplace_back(cnode);
  }
  if (BuildReturnNode(anf_graph, return_inputs) != RET_OK) {
    MS_LOG(ERROR) << "build return node failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

FuncGraphPtr ConvertGraph(api::FuncGraphPtr func_graph) {
  auto impl = func_graph->impl();
  return std::dynamic_pointer_cast<FuncGraph>(impl);
}

}  // namespace

namespace {
STATUS CheckOnnxModel(const onnx::GraphProto &onnx_graph) {
  // all input should in initialize
  std::set<std::string> providers;
  for (const auto &const_tensor : onnx_graph.initializer()) {
    const auto &name = const_tensor.name();
    if (providers.count(name) != 0) {
      MS_LOG(ERROR) << "const tensor repeated";
      return RET_ERROR;
    }
    providers.insert(name);
  }
  for (int i = 0; i < onnx_graph.input().size(); ++i) {
    providers.insert(onnx_graph.input(i).name());
  }
  for (const auto &onnx_node : onnx_graph.node()) {
    for (int i = 0; i < onnx_node.output_size(); i++) {
      auto &output = onnx_node.output(i);
      if (providers.count(output) != 0) {
        MS_LOG(ERROR) << "Output tensor repeated";
        return RET_ERROR;
      }
      providers.insert(output);
    }
  }
  // all output should find
  for (const auto &onnx_node : onnx_graph.node()) {
    for (int i = 0; i < onnx_node.input_size(); i++) {
      auto &input = onnx_node.input(i);
      if (providers.count(input) == 0) {
        MS_LOG(WARNING) << "Cannot find input: " << input << " of node: " << onnx_node.name();
      }
    }
  }
  return RET_OK;
}
}  // namespace

api::FuncGraphPtr OnnxModelParser::Parse(const converter::ConverterParameters &flag) {
  auto model_file = flag.model_file;
  NotSupportOp::GetInstance()->set_fmk_type("ONNX");
  auto graph = std::make_shared<FuncGraph>();
  MS_CHECK_TRUE_MSG(graph != nullptr, nullptr, "create FuncGraph failed");
  res_graph_ = api::MakeShared<api::FuncGraph>(graph);
  auto status = InitOriginModel(model_file);
  if (RET_OK != status) {
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    MS_LOG(ERROR) << "init origin model failed.";
    return nullptr;
  }
  MS_ASSERT(onnx_root_graph_ != nullptr);

  status = ConvertOnnxGraph(onnx_root_graph_, graph, &anf_nodes_map_);
  if (RET_OK != status) {
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    MS_LOG(ERROR) << "convert onnx graph failed.";
    return nullptr;
  }
  static auto root_func_manager = Manage(graph);
  graph->set_attr("graph_name", MakeValue("main_graph"));
  graph->set_attr("fmk", MakeValue(static_cast<int>(converter::kFmkTypeOnnx)));
  if ((status = CommonAnfAdjust(graph)) != RET_OK) {
    MS_LOG(ERROR) << "AdjustForAnf failed.";
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    return nullptr;
  }
  std::set<FuncGraphPtr> all_func_graphs = {};
  GetAllFuncGraph(graph, &all_func_graphs);
  if ((status = Onnx2AnfAdjust(all_func_graphs, flag, enable_micro_, micro_target_)) != RET_OK) {
    MS_LOG(ERROR) << "Onnx2AnfAdjust failed.";
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    return nullptr;
  }
  auto unify_format = std::make_shared<UnifyFormatToNHWC>(kFmkTypeOnnx, false, flag.save_type);
  MS_CHECK_TRUE_MSG(unify_format != nullptr, nullptr, "create unify_format return nullptr");
  if (!unify_format->Run(graph)) {
    MS_LOG(ERROR) << "Run insert transpose failed.";
    return nullptr;
  }
  return res_graph_;
}

STATUS OnnxModelParser::InitOriginModel(const std::string &model_file) {
  MS_CHECK_TRUE_RET(res_graph_ != nullptr, RET_NULL_PTR);
  auto res_graph = ConvertGraph(res_graph_);
  auto status = ValidateFileStr(model_file, ".onnx");
  if (status != RET_OK) {
    MS_LOG(ERROR) << "INPUT ILLEGAL: modelFile must be *.onnx";
    return status;
  }
  model_file_ = model_file;
  onnx::ModelProto parsed_model;
  status = ReadProtoFromBinaryFile(model_file, &parsed_model);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Read onnx model file failed, model path: " << model_file;
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    return status;
  }
  const auto &opset_imports = parsed_model.opset_import();
  auto opset_iter = std::find_if(opset_imports.begin(), opset_imports.end(), [](const onnx::OperatorSetIdProto &opset) {
    return opset.domain().empty() || opset.domain() == "ai.onnx";
  });
  const onnx::OperatorSetIdProto *default_opset = opset_iter == opset_imports.end() ? nullptr : &(*opset_iter);
  if (default_opset == nullptr || default_opset->version() <= 0) {
    MS_LOG(ERROR) << "ONNX model has no valid default opset import.";
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(RET_ERROR);
    return RET_ERROR;
  }
  const auto opset_version = default_opset->version();
  onnx_model_.Swap(&parsed_model);
  OnnxNodeParser::set_opset_version(opset_version);
  OnnxNodeParser::SetOnnxModelFile(model_file);
  onnx_root_graph_ = onnx_model_.graph();
  auto fmk_value_node = MakeValue(static_cast<int>(converter::kFmkTypeOnnx));
  CHECK_NULL_RETURN(fmk_value_node);
  MS_CHECK_TRUE_RET(res_graph != nullptr, RET_NULL_PTR);
  res_graph->set_attr("fmk", fmk_value_node);
  return RET_OK;
}

STATUS OnnxModelParser::ConvertOnnxGraph(const onnx::GraphProto &onnx_graph, const FuncGraphPtr &anf_graph,
                                         std::unordered_map<std::string, AnfNodePtr> *anf_nodes_map) {
  MS_ASSERT(anf_graph != nullptr && anf_nodes_map != nullptr);
  STATUS status = RET_OK;
  status = CheckOnnxModel(onnx_graph);
  if (status != RET_OK) {
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    MS_LOG(ERROR) << "input onnx model error: " << status;
    return status;
  }
  status = ConvertConstTensors(onnx_graph, anf_graph, anf_nodes_map, model_file_);
  if (RET_OK != status) {
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    MS_LOG(ERROR) << "convert const nodes failed.";
    return RET_ERROR;
  }

  status = ConvertGraphInputs(onnx_graph, anf_graph, anf_nodes_map);
  if (RET_OK != status) {
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    MS_LOG(ERROR) << "convert graph inputs failed.";
    return RET_ERROR;
  }

  status = ConvertNodes(onnx_graph, anf_graph, anf_nodes_map);
  if (RET_OK != status) {
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    MS_LOG(ERROR) << "convert nodes failed.";
    return RET_ERROR;
  }

  status = ConvertGraphOutputs(onnx_graph, anf_graph, *anf_nodes_map);
  if (RET_OK != status) {
    ReturnCode::GetSingleReturnCode()->UpdateReturnCode(status);
    MS_LOG(ERROR) << "convert graph outputs failed.";
    return RET_ERROR;
  }
  // save original output tensor names.
  std::vector<std::string> output_names;
  std::transform(onnx_graph.output().begin(), onnx_graph.output().end(), std::back_inserter(output_names),
                 [](auto &graph_output) { return graph_output.name(); });
  ConverterInnerContext::GetInstance()->SetGraphOutputTensorNames(output_names);
  return status;
}

std::vector<int> OnnxModelParser::SortOnnxNodeIndex(const onnx::GraphProto &onnx_graph) {
  std::vector<int> sorted_node_index;
  std::queue<int> onnx_nodes_queue;
  std::set<std::string> node_names;
  // for const tensor
  for (const auto &const_tensor : onnx_graph.initializer()) {
    const auto &name = const_tensor.name();
    node_names.insert(name);
  }
  // for graph input
  for (int i = 0; i < onnx_graph.input().size(); i++) {
    node_names.insert(onnx_graph.input(i).name());
  }
  for (int i = 0; i < onnx_graph.node().size(); i++) {
    auto onnx_node = onnx_graph.node(i);
    if (onnx_node.op_type() == "Constant") {
      sorted_node_index.push_back(i);
      for (auto output_name : onnx_node.output()) {
        node_names.insert(output_name);
      }
    } else {
      onnx_nodes_queue.push(i);
    }
  }
  bool find = false;
  int pre_node_index = -1;
  while (!onnx_nodes_queue.empty()) {
    auto node_index = onnx_nodes_queue.front();
    auto onnx_node = onnx_graph.node(node_index);
    if (std::any_of(onnx_node.input().begin(), onnx_node.input().end(),
                    [&](const string &name) { return node_names.count(name) == 0 && !name.empty(); })) {
      onnx_nodes_queue.pop();
      onnx_nodes_queue.push(node_index);
      if (!find && pre_node_index == node_index) {
        MS_LOG(ERROR) << "sort onnx node failed.";
        return {};
      }
      find = false;
      pre_node_index = pre_node_index == -1 ? node_index : pre_node_index;
    } else {
      find = true;
      pre_node_index = pre_node_index == node_index ? -1 : pre_node_index;
      sorted_node_index.push_back(node_index);
      onnx_nodes_queue.pop();
      for (int i = 0; i < onnx_node.output_size(); i++) {
        node_names.insert(onnx_node.output(i));
      }
    }
  }
  return sorted_node_index;
}

STATUS OnnxModelParser::ConvertNodes(const onnx::GraphProto &onnx_graph, const FuncGraphPtr &anf_graph,
                                     std::unordered_map<std::string, AnfNodePtr> *anf_nodes_map) {
  CHECK_NULL_RETURN(anf_graph);
  CHECK_NULL_RETURN(anf_nodes_map);
  auto sorted_node_index = SortOnnxNodeIndex(onnx_graph);
  if (sorted_node_index.empty()) {
    MS_LOG(ERROR) << "SortOnnxNodeIndex failed.";
    return RET_ERROR;
  }
  STATUS status = RET_OK;
  for (auto node_index : sorted_node_index) {
    const auto &onnx_node = onnx_graph.node(node_index);
    ops::PrimitiveCPtr primitive_c;
    auto node_parser = registry::NodeParserRegistry::GetNodeParser(kFmkTypeOnnx, onnx_node.op_type());
    if (node_parser != nullptr) {
      auto parsed_node = node_parser->Parse(onnx_graph, onnx_node);
      if (parsed_node == nullptr) {
        MS_LOG(ERROR) << "parse node " << onnx_node.op_type() << " failed.";
        status = RET_ERROR;
        continue;
      }
      primitive_c = parsed_node->GetPrim();
    } else {
      auto node_parser_builtin = OnnxNodeParserRegistry::GetInstance().GetNodeParser(onnx_node.op_type());
      if (node_parser_builtin == nullptr) {
        NotSupportOp::GetInstance()->InsertOp(onnx_node.op_type());
        status = status == RET_OK ? RET_NOT_FIND_OP : status;
        MS_LOG(ERROR) << "not support onnx data type " << onnx_node.op_type();
      }
      if (status != RET_OK) {
        continue;
      }
      MS_LOG(INFO) << "parse op:" << onnx_node.op_type();
      primitive_c = node_parser_builtin->Parse(onnx_graph, onnx_node);
    }

    if (primitive_c == nullptr) {
      MS_LOG(ERROR) << "parse node " << onnx_node.op_type() << " failed.";
      status = RET_ERROR;
      continue;
    }
    if (primitive_c->GetAttr(ops::kOriginalFormat) == nullptr) {
      primitive_c->AddAttr(mindspore::ops::kOriginalFormat, MakeValue<int64_t>(NCHW));
    }
    status = ConvertOpQuantParams(onnx_node, primitive_c);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "convert " << onnx_node.op_type() << " quant param failed.";
      continue;
    }
    // build CNode
    status = BuildCNode(onnx_node, anf_graph, anf_nodes_map, primitive_c);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "build cnode " << onnx_node.op_type() << " failed.";
    }
  }
  return status;
}

STATUS OnnxModelParser::BuildCNode(const onnx::NodeProto &onnx_node, const FuncGraphPtr &anf_graph,
                                   std::unordered_map<std::string, AnfNodePtr> *anf_nodes_map,
                                   PrimitiveCPtr primitive_c) {
  CHECK_NULL_RETURN(anf_graph);
  CHECK_NULL_RETURN(anf_nodes_map);
  CHECK_NULL_RETURN(primitive_c);
  std::vector<AnfNodePtr> op_inputs;
  for (int i = 0; i < onnx_node.input_size(); i++) {
    auto input_name = onnx_node.input(i);
    if (input_name.empty()) {
      std::string empty_input_index = "empty_input_index";
      primitive_c->AddAttr(empty_input_index, MakeValue<int>(i));
      continue;
    }

    if (anf_nodes_map->find(input_name) != anf_nodes_map->end()) {
      op_inputs.push_back(anf_nodes_map->at(input_name));
    } else {
      MS_LOG(ERROR) << "can not find input " << input_name << " in anf_nodes_map, node: " << onnx_node.name();
      return RET_ERROR;
    }
  }
  auto new_cnode = anf_graph->NewCNode(primitive_c, op_inputs);
  if (new_cnode == nullptr) {
    MS_LOG(ERROR) << "new cnode error";
    return RET_ERROR;
  }
  new_cnode->set_fullname_with_scope(onnx_node.name());
  // Fusion tracing: record the original model's op name / op type for per-layer quant matching.
  // onnx_node.name() is optional and often empty in third-party exports; fall back to a stable
  // op_type-index anchor so the OriginNames column is never blank (empty names can never match).
  auto origin_name = onnx_node.name();
  if (origin_name.empty() && onnx_node.output_size() > 0) {
    origin_name = onnx_node.op_type() + "_out_" + onnx_node.output(0);
  }
  opt::TraceOriginInfo(new_cnode, origin_name, onnx_node.op_type());
  auto status = BuildOpOutputs(onnx_node, anf_graph, anf_nodes_map, new_cnode);
  return status;
}

STATUS OnnxModelParser::ConvertOpQuantParams(const onnx::NodeProto &onnx_node, ops::PrimitiveCPtr primitive_c) {
  CHECK_NULL_RETURN(primitive_c);
  auto status = ParseQuantParam(onnx_node);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "parse quant param failed.";
    return RET_ERROR;
  }
  // set input tensors
  std::map<int, std::vector<schema::QuantParamT>> input_quant_params;
  size_t idx = 0;
  for (int i = 0; i < onnx_node.input_size(); ++i) {
    const auto &input_name = onnx_node.input(i);
    std::vector<schema::QuantParamT> quant_params;
    status = SetTensorQuantParam(input_name, &quant_params);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "set input tensor quant param failed.";
      return status;
    }
    if (!quant_params.empty()) {
      input_quant_params.insert({idx, quant_params});
      idx++;
    }
  }
  // set out tensors
  idx = 0;
  std::map<int, std::vector<schema::QuantParamT>> output_quant_params;
  for (int i = 0; i < onnx_node.output_size(); ++i) {
    const auto &output_name = onnx_node.output(i);
    std::vector<schema::QuantParamT> quant_params;
    status = SetTensorQuantParam(output_name, &quant_params);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "set output tensor quant param failed.";
      return status;
    }
    if (!quant_params.empty()) {
      output_quant_params.insert({idx, quant_params});
      idx++;
    }
  }
  schema::QuantParamT quant_param;
  bool has_quant = false;
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    if (onnx_node_attr.name() == "scale") {
      float scale = onnx_node_attr.f();
      quant_param.scale = scale;
      MS_LOG(INFO) << onnx_node.name() << " scale is " << quant_param.scale;
      has_quant = true;
    } else if (onnx_node_attr.name() == "offset") {
      float offset = onnx_node_attr.f();
      quant_param.zeroPoint = static_cast<int>(offset);
      MS_LOG(INFO) << onnx_node.name() << " offset is " << quant_param.zeroPoint;
      has_quant = true;
    } else if (onnx_node_attr.name() == "quant_bit") {
      int64_t quant_bit = onnx_node_attr.i();
      quant_param.numBits = static_cast<int>(quant_bit);
      MS_LOG(INFO) << onnx_node.name() << " quant_bit is " << quant_param.numBits;
      has_quant = true;
    }
  }
  if (has_quant) {
    std::vector<schema::QuantParamT> quant_params;
    quant_param.inited = true;
    quant_params.push_back(quant_param);
    input_quant_params.insert({0, quant_params});
    output_quant_params.insert({0, quant_params});
  }
  if (!input_quant_params.empty() || !output_quant_params.empty()) {
    auto quant_params_holder = std::make_shared<QuantParamHolder>(0, 0);
    CHECK_NULL_RETURN(quant_params_holder);
    for (auto &iter : input_quant_params) {
      quant_params_holder->set_input_quant_param(iter.first, iter.second);
    }
    for (auto &iter : output_quant_params) {
      quant_params_holder->set_output_quant_param(iter.first, iter.second);
    }
    primitive_c->AddAttr("quant_params", quant_params_holder);
  }
  return RET_OK;
}

STATUS OnnxModelParser::ParseQuantParam(const onnx::NodeProto &onnx_node) {
  for (const auto &onnx_node_attr : onnx_node.attribute()) {
    if (onnx_node_attr.name() == "Y_scale") {
      float scale = onnx_node_attr.f();
      if (BuildParameterNodeForQuantParam(&scale, "scale_" + onnx_node.output(0), kNumberTypeFloat32) != RET_OK) {
        MS_LOG(ERROR) << "parse quant param failed.";
        return RET_ERROR;
      }
    } else if (onnx_node_attr.name() == "Y_zero_point") {
      int64_t zero_point = onnx_node_attr.i();
      if (BuildParameterNodeForQuantParam(&zero_point, "zero_point_" + onnx_node.output(0), kNumberTypeInt64) !=
          RET_OK) {
        MS_LOG(ERROR) << "parse quant param failed.";
        return RET_ERROR;
      }
    }
  }
  return RET_OK;
}

STATUS OnnxModelParser::SetTensorQuantParam(const std::string &tensor_name, std::vector<QuantParamT> *quant_params) {
  MS_CHECK_TRUE_RET(quant_params != nullptr, RET_NULL_PTR);
  quant_params->clear();
  auto quant_param = std::make_unique<QuantParamT>();
  MS_CHECK_TRUE_MSG(quant_param != nullptr, RET_NULL_PTR, "create QuantParamT return nullptr");
  for (int i = 0; i < onnx_root_graph_.quantization_annotation_size(); ++i) {
    auto tensor_annotation = onnx_root_graph_.quantization_annotation(i);
    if (!tensor_annotation.has_tensor_name() || tensor_annotation.tensor_name() != tensor_name) {
      continue;
    }
    for (const auto &item : tensor_annotation.quant_parameter_tensor_names()) {
      if (!item.has_key() || !item.has_value()) {
        continue;
      }

      const auto &quant_tensor_name = item.value();
      if (item.key() == "SCALE_TENSOR") {
        auto status = CopyTensorQuantParam(quant_tensor_name, quant_param.get(), true);
        if (status != RET_OK) {
          MS_LOG(ERROR) << "quant param scale get failed";
          return status;
        }
      } else if (item.key() == "ZERO_POINT_TENSOR") {
        auto status = CopyTensorQuantParam(quant_tensor_name, quant_param.get(), false);
        if (status != RET_OK) {
          MS_LOG(ERROR) << "quant param zero_point get failed";
          return status;
        }
      }
    }
    break;
  }
  if (quant_param->inited) {
    quant_params->push_back(*std::move(quant_param));
    return RET_OK;
  }
  return SetTensorQuantParamFromNode(tensor_name, quant_params);
}

STATUS OnnxModelParser::SetTensorQuantParamFromNode(const std::string &tensor_name,
                                                    std::vector<QuantParamT> *quant_params) {
  MS_CHECK_TRUE_RET(quant_params != nullptr, RET_NULL_PTR);
  quant_params->clear();
  auto quant_param = std::make_unique<QuantParamT>();
  MS_CHECK_TRUE_MSG(quant_param != nullptr, RET_NULL_PTR, "create QuantParamT return nullptr");
  // Set multiplier to 0 for ONNX opset versions <= 19 (upgraded from 15 for ONNX 1.19.1)
  // This maintains backward compatibility with older quantization formats
  if (OnnxNodeParser::opset_version() <= kOnnxTensorQuantParamOpsetVersion) {
    quant_param->multiplier = 0;
  }
  std::string quant_tensor_name = "scale_" + tensor_name;
  auto status = CopyTensorQuantParam(quant_tensor_name, quant_param.get(), true);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "quant param scale get failed";
    return status;
  }
  quant_tensor_name = "zero_point_" + tensor_name;
  status = CopyTensorQuantParam(quant_tensor_name, quant_param.get(), false);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "quant param zero_point get failed";
    return status;
  }
  if (quant_param->inited) {
    quant_params->push_back(*std::move(quant_param));
  }
  return RET_OK;
}

STATUS OnnxModelParser::CopyTensorQuantParam(const std::string &tensor_name, QuantParamT *quant_param,
                                             bool scale_or_not) {
  CHECK_NULL_RETURN(quant_param);
  auto iter = anf_nodes_map_.find(tensor_name);
  if (iter == anf_nodes_map_.end()) {
    MS_LOG(DEBUG) << "has no quant param";
    return RET_OK;
  }
  if (!utils::isa<ParameterPtr>(iter->second)) {
    MS_LOG(ERROR) << "quant param get failed";
    return RET_ERROR;
  }
  auto quant_parameter_node = iter->second->cast<ParameterPtr>();
  MS_CHECK_TRUE_RET(quant_parameter_node != nullptr, RET_NULL_PTR);
  if (!quant_parameter_node->has_default()) {
    MS_LOG(ERROR) << "quant param get failed";
    return RET_ERROR;
  }
  auto tensor_info = quant_parameter_node->default_param()->cast<tensor::TensorPtr>();
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "parameterNode's default param is not tensor::TensorPtr";
    return RET_ERROR;
  }
  if (tensor_info->data_c() == nullptr) {
    MS_LOG(ERROR) << "parameterNode's default param has no data";
    return RET_ERROR;
  }
  if (scale_or_not) {
    quant_param->scale = *reinterpret_cast<float *>(tensor_info->data_c());
    quant_param->inited = true;
  } else {
    quant_param->zeroPoint = *reinterpret_cast<int64_t *>(tensor_info->data_c());
    quant_param->inited = true;
  }
  return RET_OK;
}

STATUS OnnxModelParser::BuildParameterNodeForQuantParam(const void *data, const std::string &name, TypeId type) {
  CHECK_NULL_RETURN(data);
  if (type != kNumberTypeInt64 && type != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "quant param type don't support.";
    return RET_NOT_SUPPORT;
  }
  auto res_graph = ConvertGraph(res_graph_);
  if (res_graph == nullptr) {
    MS_LOG(ERROR) << "res_graph is nullptr!";
    return RET_ERROR;
  }
  auto parameter_node = res_graph->add_parameter();
  MS_CHECK_TRUE_MSG(parameter_node != nullptr, RET_NULL_PTR, "create parameter return nullptr");
  auto abstract_tensor = CreateTensorAbstract({}, type);
  if (abstract_tensor == nullptr) {
    MS_LOG(ERROR) << "Create tensor abstarct failed";
    return RET_ERROR;
  }
  parameter_node->set_abstract(abstract_tensor);
  parameter_node->set_name(name);
  int data_size = 0;
  if (type == kNumberTypeFloat32) {
    data_size = sizeof(float);
  } else {
    data_size = sizeof(int64_t);
  }
  auto tensor_info = CreateTensorInfo(data, data_size, {1}, type);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "create tensor info failed.";
    return RET_ERROR;
  }
  parameter_node->set_default_param(tensor_info);
  anf_nodes_map_.emplace(name, parameter_node);
  return RET_OK;
}

REG_MODEL_PARSER(kFmkTypeOnnx, LiteModelParserCreator<OnnxModelParser>)
}  // namespace lite
}  // namespace mindspore
