/**
 * Copyright 2020-2021 Huawei Technologies Co., Ltd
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
#include "tools/converter/import/cast_op_adjust.h"
#include <limits>
#include <vector>
#include "mindspore/ops/op_def/array_ops.h"
#include "tools/lite_exporter/fetch_content.h"
#include "include/errorcode.h"
#include "include/securec.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/core/include/ir/graph_utils.h"

namespace mindspore::opt {
constexpr size_t kCastInputNum = 3;

bool GetInOutDataTypeValue(const CNodePtr &cast_cnode, int *output_type_value, int *input_type_value) {
  MS_ASSERT(cast_cnode != nullptr);
  auto input_node = cast_cnode->input(1);
  MS_CHECK_TRUE_RET(input_node != nullptr, false);
  auto abstract_base = input_node->abstract();
  MS_CHECK_TRUE_RET(abstract_base != nullptr, false);
  if (!utils::isa<abstract::AbstractTensorPtr>(abstract_base)) {
    MS_LOG(ERROR) << "Abstract of parameter should be abstract tensor, " << input_node->fullname_with_scope();
    return false;
  }
  auto abstract_tensor = utils::cast<abstract::AbstractTensorPtr>(abstract_base);
  MS_CHECK_TRUE_RET(abstract_tensor != nullptr && abstract_tensor->element() != nullptr, false);
  auto input_type = abstract_tensor->element()->GetTypeTrack();
  MS_CHECK_TRUE_RET(input_type != nullptr, false);
  *input_type_value = input_type->type_id();

  lite::DataInfo data_info;
  auto output_type_node = cast_cnode->input(opt::kInputIndexTwo);
  if (utils::isa<ParameterPtr>(output_type_node)) {
    if (FetchDataFromParameterNode(cast_cnode, opt::kInputIndexTwo, converter::kFmkTypeMs, &data_info, true) !=
        lite::RET_OK) {
      MS_LOG(ERROR) << "Fetch data from parameter node failed.";
      return false;
    }
  } else if (utils::isa<ValueNodePtr>(output_type_node)) {
    if (FetchDataFromValueNode(cast_cnode, opt::kInputIndexTwo, converter::kFmkTypeMs, false, &data_info, true) !=
        lite::RET_OK) {
      MS_LOG(ERROR) << "Fetch data from value node failed.";
      return false;
    }
  } else {
    MS_LOG(ERROR) << "The output data type is not a const.";
    return false;
  }
  switch (data_info.data_type_) {
    case kNumberTypeInt:
    case kNumberTypeInt32: {
      int32_t value = 0;
      if (data_info.data_.size() < sizeof(value) ||
          memcpy_s(&value, sizeof(value), data_info.data_.data(), sizeof(value)) != EOK) {
        return false;
      }
      *output_type_value = value;
      return true;
    }
    case kNumberTypeInt64: {
      int64_t value = 0;
      if (data_info.data_.size() < sizeof(value) ||
          memcpy_s(&value, sizeof(value), data_info.data_.data(), sizeof(value)) != EOK ||
          value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
        return false;
      }
      *output_type_value = static_cast<int>(value);
      return true;
    }
    default:
      MS_LOG(ERROR) << "Unsupported output data type.";
      return false;
  }
}

bool MatchRemoveCastOpRule(int input_type_value, int output_type_value, bool strict_mode_flag) {
  if (strict_mode_flag) {
    if (input_type_value == output_type_value) {
      return true;
    }
  } else {
    bool int_input = input_type_value == kNumberTypeInt || input_type_value == kNumberTypeInt32;
    bool int_output = output_type_value == kNumberTypeInt || output_type_value == kNumberTypeInt32 ||
                      output_type_value == kNumberTypeInt64;

    bool float_input = input_type_value == kNumberTypeFloat16 || input_type_value == kNumberTypeFloat32;
    bool float_output = output_type_value == kNumberTypeFloat16 || output_type_value == kNumberTypeFloat32;

    if ((int_input && int_output) || (float_input && float_output) || (input_type_value == output_type_value)) {
      return true;
    }
  }
  return false;
}

bool IsControlFlow(const std::vector<AnfNodePtr> &node_list) {
  static bool control_flow_flag = false;
  if (control_flow_flag) {
    return true;
  }
  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    for (size_t i = 0; i < cnode->size(); ++i) {
      auto in_node = cnode->input(i);
      MS_CHECK_TRUE_RET(in_node != nullptr, false);
      auto sub_func = GetValueNode<FuncGraphPtr>(in_node);
      if (sub_func != nullptr) {
        control_flow_flag = true;
        return control_flow_flag;
      }
    }
  }
  return control_flow_flag;
}

bool CastOpAdjust::Run(const FuncGraphPtr &func_graph) { return CastOpAdjust::Run(func_graph, true); }

bool CastOpAdjust::Run(const FuncGraphPtr &func_graph, bool strict_mode_flag) {
  MS_ASSERT(func_graph != nullptr);
  auto manager = func_graph->manager();
  MS_ASSERT(manager != nullptr);
  auto node_list = TopoSort(func_graph->get_return());
  if (IsControlFlow(node_list) && strict_mode_flag) {
    return false;
  }

  for (auto &node : node_list) {
    if (!utils::isa<CNodePtr>(node) || !opt::CheckPrimitiveType(node, prim::kPrimCast)) {
      continue;
    }
    auto cast_cnode = node->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(cast_cnode != nullptr, false);
    MS_CHECK_TRUE_RET(cast_cnode->size() == kCastInputNum, false);
    int input_type_value;
    int output_type_value;
    if (!GetInOutDataTypeValue(cast_cnode, &output_type_value, &input_type_value)) {
      MS_LOG(ERROR) << "Get output type failed.";
      return false;
    }
    if (MatchRemoveCastOpRule(input_type_value, output_type_value, strict_mode_flag)) {
      auto ret = manager->Replace(node, cast_cnode->input(1));
      if (!ret) {
        MS_LOG(ERROR) << "Replace node to its input failed.";
        return false;
      }
    }
  }
  return true;
}
}  // namespace mindspore::opt
