/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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

#include "tools/converter/parser/deconv_hole_split_pass.h"
#include <memory>
#include <utility>
#include <vector>
#include "base/base.h"
#include "src/common/ops/primitive/conv2d_transpose_fusion.h"
#include "src/common/ops/primitive/pad_fusion.h"
#include "mindspore/core/include/ir/graph_utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/ops/op_def/lite_ops.h"
#include "mindspore/ops/op_def/op_name.h"
#include "nnacl_c/op_base.h"
#include "ops/primitive_c.h"
#include "ops_utils/op_utils.h"
#include "ir/tensor_new.h"
#include "src/common/log_util.h"
#include "tools/common/tensor_util.h"
#include "tools/converter/parser/parser_utils.h"
#include "tools/optimizer/common/gllo_utils.h"

namespace mindspore::lite {
namespace {
const char kDeconvHolesAttr[] = "deconv_holes";
constexpr size_t kDeconvDataInputIndex = 1;
constexpr size_t kHolesSize = 2;
constexpr size_t kPadListLen = 4;
constexpr size_t kPadListIndexU = 0;
constexpr size_t kPadListIndexD = 1;
constexpr size_t kPadListIndexL = 2;
constexpr size_t kPadListIndexR = 3;
constexpr size_t kIdxNHWC_H = 1;
constexpr size_t kIdxNHWC_W = 2;
constexpr size_t kIdxNCHW_H = 2;
constexpr size_t kIdxNCHW_W = 3;

// 单个节点的处理结果: kSkip 跳过该节点, kDone 已完成拆分, kFailed 致命错误(终止整个 pass)
enum class ProcessResult { kSkip, kDone, kFailed };

// 单个 deconv 节点的空洞拆分上下文: 属性 + 输入输出 shape + 推导出的下标与可达尺寸,
// 打包传递以避免辅助函数参数超限
struct DeconvHoleInfo {
  std::vector<int64_t> holes;
  std::vector<int64_t> stride;
  std::vector<int64_t> kernel;
  std::vector<int64_t> pad_list;
  ShapeVector in_shape;
  ShapeVector declared_shape;
  TypePtr out_type = nullptr;
  size_t idx_h = 0;
  size_t idx_w = 0;
  int64_t computed_h = 0;
  int64_t computed_w = 0;
};

bool GetTensorShapeAndType(const AnfNodePtr &node, ShapeVector *shape, TypePtr *type) {
  MS_CHECK_TRUE_RET(node != nullptr, false);
  auto abstract = node->abstract();
  MS_CHECK_TRUE_RET(abstract != nullptr, false);
  auto abs_tensor = abstract->cast<abstract::AbstractTensorPtr>();
  MS_CHECK_TRUE_RET(abs_tensor != nullptr && abs_tensor->shape() != nullptr, false);
  *shape = abs_tensor->shape()->shape();
  *type = abs_tensor->element()->BuildType();
  return true;
}

// 读取并校验 deconv_holes 属性; 返回 kDone 表示节点带有非零空洞需要拆分, kSkip 表示保持原状
ProcessResult GetDeconvHoles(const CNodePtr &cnode, const PrimitivePtr &prim, DeconvHoleInfo *info) {
  auto holes_value = prim->GetAttr(kDeconvHolesAttr);
  if (holes_value == nullptr) {
    return ProcessResult::kSkip;  // 无空洞属性 = 正常 deconv, 保持原状
  }
  (void)prim->EraseAttr(kDeconvHolesAttr);  // 用后即删, 不随模型导出

  info->holes = GetValue<std::vector<int64_t>>(holes_value);
  if (info->holes.size() != kHolesSize) {
    MS_LOG(ERROR) << "illegal deconv_holes attr size: " << info->holes.size()
                  << ", node: " << cnode->fullname_with_scope();
    return ProcessResult::kFailed;
  }
  if (info->holes[0] <= 0 && info->holes[1] <= 0) {
    return ProcessResult::kSkip;  // 无空洞
  }
  return ProcessResult::kDone;
}

// 读取 prim 参数 stride/kernel/pad_list 并校验长度
bool GetDeconvConvAttrs(const CNodePtr &cnode, const PrimitivePtr &prim, DeconvHoleInfo *info) {
  info->pad_list = std::vector<int64_t>(kPadListLen, 0);
  auto pad_attr = prim->GetAttr(ops::kPadList);
  if (pad_attr != nullptr) {
    info->pad_list = GetValue<std::vector<int64_t>>(pad_attr);
  }
  auto stride_attr = prim->GetAttr(ops::kStride);
  auto kernel_attr = prim->GetAttr(ops::kKernelSize);
  MS_CHECK_TRUE_MSG(stride_attr != nullptr && kernel_attr != nullptr, false,
                    "deconv stride/kernel attr missing, node: " << cnode->fullname_with_scope());
  info->stride = GetValue<std::vector<int64_t>>(stride_attr);
  info->kernel = GetValue<std::vector<int64_t>>(kernel_attr);
  if (info->stride.size() != kHolesSize || info->kernel.size() != kHolesSize || info->pad_list.size() != kPadListLen) {
    MS_LOG(ERROR) << "deconv attr size illegal, node: " << cnode->fullname_with_scope();
    return false;
  }
  return true;
}

// 由 format 属性确定 H/W 在 4D shape 中的下标
void GetHwIndices(const PrimitivePtr &prim, DeconvHoleInfo *info) {
  bool is_nchw = false;
  auto format_attr = prim->GetAttr(ops::kFormat);
  if (format_attr != nullptr) {
    is_nchw = static_cast<int64_t>(mindspore::Format::NCHW) == GetValue<int64_t>(format_attr);
  }
  info->idx_h = is_nchw ? kIdxNCHW_H : kIdxNHWC_H;
  info->idx_w = is_nchw ? kIdxNCHW_W : kIdxNHWC_W;
}

// 反卷积可达输出 = (in-1)*stride + kernel - pad; 校验 声明尺寸 = 可达尺寸 + 空洞
bool CheckHoleGeometry(const CNodePtr &cnode, DeconvHoleInfo *info) {
  const auto &in = info->in_shape;
  const auto &declared = info->declared_shape;
  info->computed_h = (in[info->idx_h] - 1) * info->stride[0] + info->kernel[0] - info->pad_list[kPadListIndexU] -
                     info->pad_list[kPadListIndexD];
  info->computed_w = (in[info->idx_w] - 1) * info->stride[1] + info->kernel[1] - info->pad_list[kPadListIndexL] -
                     info->pad_list[kPadListIndexR];
  if (declared[info->idx_h] != info->computed_h + info->holes[0] ||
      declared[info->idx_w] != info->computed_w + info->holes[1]) {
    MS_LOG(ERROR) << "deconv hole split geometry mismatch, node: " << cnode->fullname_with_scope() << " declared: ["
                  << declared[info->idx_h] << "," << declared[info->idx_w] << "]"
                  << " computed+holes: [" << info->computed_h + info->holes[0] << ","
                  << info->computed_w + info->holes[1] << "]";
    return false;
  }
  return true;
}

// 追加 Pad(CONSTANT 0) 节点恢复声明尺寸, 空洞只补右下(TFLite 钳位语义)
CNodePtr CreateHolePadNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, const DeconvHoleInfo &info) {
  auto pad_prim = std::make_shared<ops::PadFusion>();
  MS_CHECK_TRUE_MSG(pad_prim != nullptr, nullptr, "create PadFusion failed.");
  pad_prim->set_padding_mode(mindspore::PaddingMode::CONSTANT);
  pad_prim->set_constant_value(0.0f);
  std::vector<std::vector<int64_t>> paddings(info.declared_shape.size(), std::vector<int64_t>(kHolesSize, 0));
  paddings[info.idx_h][1] = info.holes[0];
  paddings[info.idx_w][1] = info.holes[1];
  pad_prim->set_paddings(paddings);
  // NNACL PadInferShape 从 inputs[1] 读 paddings, 需要常量输入张量; attr 同时保留供 populate 使用
  ShapeVector pad_shape{static_cast<int64_t>(paddings.size()), static_cast<int64_t>(kHolesSize)};
  auto pad_tensor = tensor::from_spec(kNumberTypeInt64, pad_shape, device::DeviceType::kCPU);
  MS_CHECK_TRUE_MSG(pad_tensor != nullptr, nullptr, "create paddings tensor failed.");
  auto pad_data = static_cast<int64_t *>(pad_tensor->data_c());
  for (size_t i = 0; i < paddings.size(); i++) {
    pad_data[kHolesSize * i] = paddings[i][0];
    pad_data[kHolesSize * i + 1] = paddings[i][1];
  }
  auto pad_param = func_graph->add_parameter();
  MS_CHECK_TRUE_MSG(pad_param != nullptr, nullptr, "create paddings parameter failed.");
  pad_param->set_name(cnode->fullname_with_scope() + "_holes_pad_paddings");
  pad_param->set_abstract(lite::CreateTensorAbstract(pad_shape, kNumberTypeInt64));
  pad_param->set_default_param(pad_tensor);
  auto pad_node = func_graph->NewCNode({NewValueNode(pad_prim->GetPrim()), cnode, pad_param});
  MS_CHECK_TRUE_MSG(pad_node != nullptr, nullptr, "create pad cnode failed.");
  pad_node->set_fullname_with_scope(cnode->fullname_with_scope() + "_holes_pad");
  pad_node->set_abstract(std::make_shared<abstract::AbstractTensor>(info.out_type, info.declared_shape));
  return pad_node;
}

// 所有后继(含 Return)改接 Pad 输出
void ReplaceDeconvUsers(const FuncGraphManagerPtr &manager, const CNodePtr &cnode, const AnfNodePtr &pad_node) {
  auto node_users = manager->node_users()[cnode];
  for (auto &user : node_users) {
    if (user.first == pad_node) {
      continue;
    }
    manager->SetEdge(user.first, SizeToInt(user.second), pad_node);
  }
}

// 处理单个带空洞的 deconv 节点: 校验几何 -> 收缩 abstract -> 追加 Pad -> 改接后继
ProcessResult ProcessDeconvHoleNode(const FuncGraphPtr &func_graph, const FuncGraphManagerPtr &manager,
                                    const CNodePtr &cnode) {
  auto prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  MS_CHECK_TRUE_MSG(prim != nullptr, ProcessResult::kFailed, "primitive of deconv cnode is nullptr.");

  DeconvHoleInfo info;
  auto holes_result = GetDeconvHoles(cnode, prim, &info);
  if (holes_result != ProcessResult::kDone) {
    return holes_result;  // kSkip: 无空洞属性或空洞为零; kFailed: 属性非法
  }
  if (cnode->size() <= kDeconvDataInputIndex) {
    MS_LOG(ERROR) << "deconv cnode input size is illegal: " << cnode->size();
    return ProcessResult::kFailed;
  }

  // 输入数据张量 shape
  TypePtr in_type = nullptr;
  if (!GetTensorShapeAndType(cnode->input(kDeconvDataInputIndex), &info.in_shape, &in_type)) {
    MS_LOG(ERROR) << "get input tensor shape failed, node: " << cnode->fullname_with_scope();
    return ProcessResult::kFailed;
  }
  if (info.in_shape.size() != DIMENSION_4D) {
    MS_LOG(ERROR) << "deconv input tensor is not 4D, node: " << cnode->fullname_with_scope();
    return ProcessResult::kFailed;
  }

  // 声明输出 shape 与 dtype
  if (!GetTensorShapeAndType(cnode, &info.declared_shape, &info.out_type)) {
    MS_LOG(ERROR) << "get deconv output shape failed, node: " << cnode->fullname_with_scope();
    return ProcessResult::kFailed;
  }
  if (info.declared_shape.size() != DIMENSION_4D) {
    MS_LOG(ERROR) << "deconv output tensor is not 4D, node: " << cnode->fullname_with_scope();
    return ProcessResult::kFailed;
  }

  // prim 参数: stride/kernel/pad_list/format
  if (!GetDeconvConvAttrs(cnode, prim, &info)) {
    return ProcessResult::kFailed;
  }
  GetHwIndices(prim, &info);

  if (!CheckHoleGeometry(cnode, &info)) {
    return ProcessResult::kFailed;
  }

  // 1) deconv 输出 abstract 收缩为可达尺寸
  ShapeVector deconv_shape = info.declared_shape;
  deconv_shape[info.idx_h] = info.computed_h;
  deconv_shape[info.idx_w] = info.computed_w;
  cnode->set_abstract(std::make_shared<abstract::AbstractTensor>(info.out_type, deconv_shape));

  // 2) 追加 Pad 节点恢复声明尺寸
  auto pad_node = CreateHolePadNode(func_graph, cnode, info);
  MS_CHECK_TRUE_MSG(pad_node != nullptr, ProcessResult::kFailed, "create hole pad node failed.");

  // 3) 所有后继(含 Return)改接 Pad 输出
  ReplaceDeconvUsers(manager, cnode, pad_node);
  MS_LOG(INFO) << "deconv hole split done, node: " << cnode->fullname_with_scope() << " deconv out [" << info.computed_h
               << "," << info.computed_w << "] + pad(holes) [" << info.holes[0] << "," << info.holes[1] << "]";
  return ProcessResult::kDone;
}
}  // namespace

bool DeconvHoleSplitPass::Run(const FuncGraphPtr &func_graph) {
  if (func_graph == nullptr) {
    MS_LOG(ERROR) << "func graph is nullptr";
    return false;
  }
  auto manager = Manage(func_graph, true);
  MS_CHECK_TRUE_MSG(manager != nullptr, false, "create manager failed.");
  auto node_list = TopoSort(func_graph->get_return());
  for (auto node : node_list) {
    if (!utils::isa<CNodePtr>(node)) {
      continue;
    }
    auto cnode = node->cast<CNodePtr>();
    MS_CHECK_TRUE_RET(cnode != nullptr, false);
    if (!opt::CheckPrimitiveType(cnode, prim::kPrimConv2dTransposeFusion)) {
      continue;
    }
    if (ProcessDeconvHoleNode(func_graph, manager, cnode) == ProcessResult::kFailed) {
      return false;
    }
  }
  return true;  // 返回值语义是"执行成功"而非"有改动": 无空洞的图直接成功返回
}
}  // namespace mindspore::lite
