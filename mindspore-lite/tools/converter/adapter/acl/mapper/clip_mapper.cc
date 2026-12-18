/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "tools/converter/adapter/acl/mapper/clip_mapper.h"
#include <cfloat>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include "include/securec.h"
#include "tools/converter/adapter/acl/mapper/tbe_op_def.h"
#include "tools/converter/adapter/acl/mapper/primitive_mapper_register.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "ops_utils/op_utils.h"
#include "src/common/log_util.h"
#include "base/float16.h"
#include "tools/common/tensor_util.h"
#include "mindspore/ops/op_def/array_ops.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
namespace mindspore {
namespace lite {
namespace {
constexpr size_t kDataInputIndex = 1;
constexpr size_t kMinInputIndex = 2;
constexpr size_t kMaxInputIndex = 3;
constexpr size_t kInputSizeWithMin = 3;
constexpr size_t kInputSizeWithMax = 4;
constexpr int kEmptyMinInputIndex = 1;
constexpr uint16_t kFloat16MaxBits = 0x7BFF;
constexpr uint16_t kFloat16MinBits = 0xFBFF;
constexpr uint16_t kBFloat16MaxBits = 0x7F7F;
constexpr uint16_t kBFloat16MinBits = 0xFF7F;

bool FloatToHalfBits(float value, uint16_t *bits) {
  if (bits == nullptr) {
    return false;
  }
  auto half_value = static_cast<float16>(value);
  return memcpy_s(bits, sizeof(*bits), &half_value, sizeof(half_value)) == EOK;
}

bool FloatToBFloat16Bits(float value, uint16_t *bits) {
  if (bits == nullptr) {
    return false;
  }
  uint32_t value_bits = 0;
  if (memcpy_s(&value_bits, sizeof(value_bits), &value, sizeof(value)) != EOK) {
    return false;
  }
  uint32_t rounding_bias = 0x00007FFFU + ((value_bits >> 16U) & 1U);
  *bits = static_cast<uint16_t>((value_bits + rounding_bias) >> 16U);
  return true;
}

template <typename T>
T ClipBoundToInteger(float bound) {
  const double value = static_cast<double>(bound);
  const double min_value = static_cast<double>(std::numeric_limits<T>::lowest());
  const double max_value = static_cast<double>(std::numeric_limits<T>::max());
  if (value <= min_value) {
    return std::numeric_limits<T>::lowest();
  }
  if (value >= max_value) {
    return std::numeric_limits<T>::max();
  }
  return static_cast<T>(value);
}

template <typename T>
ParameterPtr BuildClipScalarParameter(const FuncGraphPtr &func_graph, const T &value, TypeId data_type,
                                      const std::string &node_name) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "FuncGraph is nullptr.";
    return nullptr;
  }
  auto param_node = func_graph->add_parameter();
  MS_CHECK_TRUE_RET(param_node != nullptr, nullptr);
  param_node->set_name(node_name);
  auto tensor_info = lite::CreateTensorInfo(&value, sizeof(T), {1}, data_type);
  if (tensor_info == nullptr) {
    MS_LOG(ERROR) << "Create tensor info failed.";
    return nullptr;
  }
  if (lite::InitParameterFromTensorInfo(param_node, tensor_info) != RET_OK) {
    MS_LOG(ERROR) << "Init parameter from tensor info failed.";
    return nullptr;
  }
  return param_node;
}

ParameterPtr BuildFloatingClipBoundParameter(const FuncGraphPtr &func_graph, TypeId data_type, float bound,
                                             const std::string &node_name) {
  switch (data_type) {
    case kNumberTypeFloat32:
      return BuildClipScalarParameter(func_graph, bound, data_type, node_name);
    case kNumberTypeFloat64: {
      double value = static_cast<double>(bound);
      if (bound >= FLT_MAX) {
        value = std::numeric_limits<double>::max();
      } else if (bound <= -FLT_MAX) {
        value = -std::numeric_limits<double>::max();
      }
      return BuildClipScalarParameter(func_graph, value, data_type, node_name);
    }
    case kNumberTypeFloat16: {
      uint16_t bits = 0;
      if (bound >= FLT_MAX) {
        bits = kFloat16MaxBits;
      } else if (bound <= -FLT_MAX) {
        bits = kFloat16MinBits;
      } else if (!FloatToHalfBits(bound, &bits)) {
        return nullptr;
      }
      return BuildClipScalarParameter(func_graph, bits, data_type, node_name);
    }
    case kNumberTypeBFloat16: {
      uint16_t bits = 0;
      if (bound >= FLT_MAX) {
        bits = kBFloat16MaxBits;
      } else if (bound <= -FLT_MAX) {
        bits = kBFloat16MinBits;
      } else if (!FloatToBFloat16Bits(bound, &bits)) {
        return nullptr;
      }
      return BuildClipScalarParameter(func_graph, bits, data_type, node_name);
    }
    default:
      return nullptr;
  }
}

ParameterPtr BuildIntegerClipBoundParameter(const FuncGraphPtr &func_graph, TypeId data_type, float bound,
                                            const std::string &node_name) {
  switch (data_type) {
    case kNumberTypeInt8:
      return BuildClipScalarParameter(func_graph, ClipBoundToInteger<int8_t>(bound), data_type, node_name);
    case kNumberTypeUInt8:
      return BuildClipScalarParameter(func_graph, ClipBoundToInteger<uint8_t>(bound), data_type, node_name);
    case kNumberTypeInt16:
      return BuildClipScalarParameter(func_graph, ClipBoundToInteger<int16_t>(bound), data_type, node_name);
    case kNumberTypeUInt16:
      return BuildClipScalarParameter(func_graph, ClipBoundToInteger<uint16_t>(bound), data_type, node_name);
    case kNumberTypeInt32:
      return BuildClipScalarParameter(func_graph, ClipBoundToInteger<int32_t>(bound), data_type, node_name);
    case kNumberTypeUInt32:
      return BuildClipScalarParameter(func_graph, ClipBoundToInteger<uint32_t>(bound), data_type, node_name);
    case kNumberTypeInt64:
      return BuildClipScalarParameter(func_graph, ClipBoundToInteger<int64_t>(bound), data_type, node_name);
    case kNumberTypeUInt64:
      return BuildClipScalarParameter(func_graph, ClipBoundToInteger<uint64_t>(bound), data_type, node_name);
    default:
      return nullptr;
  }
}

ParameterPtr BuildClipBoundParameter(const FuncGraphPtr &func_graph, TypeId data_type, float bound,
                                     const std::string &node_name) {
  switch (data_type) {
    case kNumberTypeFloat32:
    case kNumberTypeFloat64:
    case kNumberTypeFloat16:
    case kNumberTypeBFloat16:
      return BuildFloatingClipBoundParameter(func_graph, data_type, bound, node_name);
    case kNumberTypeInt8:
    case kNumberTypeUInt8:
    case kNumberTypeInt16:
    case kNumberTypeUInt16:
    case kNumberTypeInt32:
    case kNumberTypeUInt32:
    case kNumberTypeInt64:
    case kNumberTypeUInt64:
      return BuildIntegerClipBoundParameter(func_graph, data_type, bound, node_name);
    default:
      MS_LOG(ERROR) << "Unsupported Clip bound data type: " << data_type;
      return nullptr;
  }
}

STATUS ResolveClipBounds(const CNodePtr &cnode, const ops::Clip *prim, AnfNodePtr *min_input, AnfNodePtr *max_input) {
  MS_CHECK_TRUE_RET(cnode != nullptr && prim != nullptr && min_input != nullptr && max_input != nullptr, RET_NULL_PTR);
  auto inputs = cnode->inputs();
  if (inputs.size() == kInputSizeWithMax) {
    *min_input = inputs[kMinInputIndex];
    *max_input = inputs[kMaxInputIndex];
    return RET_OK;
  }
  TypeId data_type = kTypeUnknown;
  if (opt::GetDataTypeFromAnfNode(inputs[kDataInputIndex], &data_type) != RET_OK) {
    MS_LOG(ERROR) << "Get data type failed, node: " << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  auto empty_input = prim->GetAttr("empty_input_index");
  bool min_is_empty = empty_input != nullptr && GetValue<int>(empty_input) == kEmptyMinInputIndex;
  if (inputs.size() == kInputSizeWithMin) {
    if (min_is_empty) {
      *min_input =
        BuildClipBoundParameter(cnode->func_graph(), data_type, prim->get_min(), cnode->fullname_with_scope() + "_min");
      *max_input = inputs[kMinInputIndex];
    } else {
      *min_input = inputs[kMinInputIndex];
      *max_input =
        BuildClipBoundParameter(cnode->func_graph(), data_type, prim->get_max(), cnode->fullname_with_scope() + "_max");
    }
  } else {
    *min_input =
      BuildClipBoundParameter(cnode->func_graph(), data_type, prim->get_min(), cnode->fullname_with_scope() + "_min");
    *max_input =
      BuildClipBoundParameter(cnode->func_graph(), data_type, prim->get_max(), cnode->fullname_with_scope() + "_max");
  }
  if (*min_input == nullptr || *max_input == nullptr) {
    MS_LOG(ERROR) << "Build Clip bound parameter failed, node: " << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace
STATUS ClipMapper::Mapper(const CNodePtr &cnode) {
  CHECK_NULL_RETURN(cnode);
  auto func_graph = cnode->func_graph();
  CHECK_NULL_RETURN(func_graph);
  auto prim = ops::GetOperator<ops::Clip>(cnode->input(0));
  CHECK_NULL_RETURN(prim);
  auto inputs = cnode->inputs();
  if (inputs.size() < kDataInputIndex + 1 || inputs.size() > kInputSizeWithMax) {
    MS_LOG(ERROR) << "Invalid Clip input size: " << inputs.size() << ", node: " << cnode->fullname_with_scope();
    return RET_ERROR;
  }
  AnfNodePtr min_input = nullptr;
  AnfNodePtr max_input = nullptr;
  auto ret = ResolveClipBounds(cnode, prim.get(), &min_input, &max_input);
  if (ret != RET_OK) {
    return ret;
  }
  auto dst_prim = std::make_shared<acl::ClipByValue>();
  CHECK_NULL_RETURN(dst_prim);
  auto value_node = cnode->input(0)->cast<ValueNodePtr>();
  CHECK_NULL_RETURN(value_node);
  value_node->set_value(dst_prim);
  cnode->set_inputs({inputs[0], inputs[kDataInputIndex], min_input, max_input});
  return RET_OK;
}

REGISTER_PRIMITIVE_MAPPER(kNameClip, ClipMapper)
}  // namespace lite
}  // namespace mindspore
