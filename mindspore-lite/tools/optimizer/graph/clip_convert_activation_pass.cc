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

#define USE_DEPRECATED_API
#include "tools/optimizer/graph/clip_convert_activation_pass.h"
#include <vector>
#include <memory>
#include "mindspore/ops/op_def/lite_ops.h"
#include "infer/clip.h"
#include "src/common/ops/primitive/activation.h"
#include "ops_utils/op_utils.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "src/tensor.h"
#include "src/common/log_adapter.h"
#include "nnacl_c/op_base.h"
#include "src/common/utils.h"
#include "mindspore/ops/op_def/auto_generate/gen_ops_primitive_c.h"
#include "mindspore/core/include/ir/graph_utils.h"

namespace mindspore::opt {
namespace {
constexpr size_t kClipMinIndex = 2;
constexpr size_t kClipMaxIndex = 3;

// Clip's min/max may be exported as int64/int32/float64 scalars (e.g. pytorch onnx export);
// previously only float32 was accepted, which aborted the whole pass and left Clip un-fused.
bool GetClipScalarParam(const tensor::TensorPtr &tensor, float *value) {
  MS_CHECK_TRUE_MSG(tensor != nullptr, false, "tensor is nullptr");
  MS_CHECK_TRUE_MSG(tensor->data_c() != nullptr, false, "tensor data is nullptr");
  // Only a scalar carries a single threshold; reading element 0 of a non-scalar
  // (e.g. per-channel clip) or an empty tensor would silently take a wrong
  // value or read out of bounds, so reject it the way GetFloatParameterValue does.
  MS_CHECK_TRUE_MSG(tensor->ElementsNum() == 1, false, "clip param is not a scalar tensor");
  switch (tensor->data_type()) {
    case kNumberTypeFloat32:
      *value = *static_cast<float *>(tensor->data_c());
      return true;
    case kNumberTypeFloat64:
      *value = static_cast<float>(*static_cast<double *>(tensor->data_c()));
      return true;
    case kNumberTypeInt64:
      *value = static_cast<float>(*static_cast<int64_t *>(tensor->data_c()));
      return true;
    case kNumberTypeInt32:
      *value = static_cast<float>(*static_cast<int32_t *>(tensor->data_c()));
      return true;
    default:
      MS_LOG(WARNING) << "unsupported clip param type: " << tensor->data_type();
      return false;
  }
}
// Resolve Clip's thresholds from attributes, falling back to constant min/max inputs.
// Returns false when a min/max input exists but is not a usable constant scalar; the
// caller then skips this node only instead of aborting the whole pass.
bool GetClipMinMax(const CNodePtr &clip_cnode, const api::SharedPtr<ops::Clip> &clip_c, float *min, float *max) {
  auto clip_prim = clip_c.get();
  if (clip_prim == nullptr) {
    MS_LOG(WARNING) << "Clip primitive is nullptr, keep this node unchanged";
    return false;
  }
  *max = FLT_MAX;
  *min = -FLT_MAX;
  if (clip_prim->GetAttr(ops::kMax) != nullptr) {
    *max = clip_prim->get_max();
  }
  if (clip_prim->GetAttr(ops::kMin) != nullptr) {
    *min = clip_prim->get_min();
  }
  if (!(lite::FloatCompare(*min, -FLT_MAX) && lite::FloatCompare(*max, FLT_MAX))) {
    return true;
  }
  if (clip_cnode->size() > kClipMinIndex) {
    auto min_tensor_info = GetTensorInfo(clip_cnode->input(kClipMinIndex));
    // Dynamic (non-constant) min/max inputs must skip this node only, not
    // abort the pass — the remaining Clip nodes in the graph are still
    // convertible and used to be silently left un-fused after this point.
    if (min_tensor_info == nullptr) {
      MS_LOG(WARNING) << "Clip min param is not a constant scalar, keep this node unchanged";
      return false;
    }
    if (!GetClipScalarParam(min_tensor_info, min)) {
      MS_LOG(WARNING) << "Clip param type invalid, keep this node unchanged";
      return false;
    }
  }
  if (clip_cnode->size() > kClipMaxIndex) {
    auto max_tensor_info = GetTensorInfo(clip_cnode->input(kClipMaxIndex));
    if (max_tensor_info == nullptr) {
      MS_LOG(WARNING) << "Clip max param is not a constant scalar, keep this node unchanged";
      return false;
    }
    if (!GetClipScalarParam(max_tensor_info, max)) {
      MS_LOG(WARNING) << "Clip param type invalid, keep this node unchanged";
      return false;
    }
  }
  return true;
}
}  // namespace

bool ClipConvertActivationPass::Run(const FuncGraphPtr &graph) {
  MS_ASSERT(graph != nullptr);
  auto node_list = TopoSort(graph->get_return());
  for (auto &node : node_list) {
    MS_ASSERT(node != nullptr);
    if (!utils::isa<CNode>(node)) {
      continue;
    }
    if (!CheckPrimitiveType(node, prim::kPrimClip)) {
      continue;
    }
    auto clip_cnode = node->cast<CNodePtr>();
    MS_CHECK_TRUE_MSG(clip_cnode != nullptr, false, "clip_cnode is nullptr");
    MS_ASSERT(clip_cnode->size() >= kClipMinIndex);
    auto clip_c = ops::GetOperator<ops::Clip>(clip_cnode->input(0));
    if (clip_c == nullptr) {
      MS_LOG(WARNING) << "Clip primitive is nullptr, keep this node unchanged";
      continue;
    }
    float max = 0.0f;
    float min = 0.0f;
    if (!GetClipMinMax(clip_cnode, clip_c, &min, &max)) {
      continue;
    }
    bool is_relu6 = lite::FloatCompare(min, 0.0f) && lite::FloatCompare(max, kValueThreshold6);
    bool is_relu = lite::FloatCompare(min) && lite::FloatCompare(max, FLT_MAX);
    if (only_relu_ && !(is_relu6 || is_relu)) {
      return false;
    }
    // The fused Activation primitive only has runtime kernels for fp32/fp16
    // inputs, while Clip itself is registered for more dtypes (e.g. int32
    // label streams in KWS-style graphs). Fusing a Clip whose data input is
    // not fp32/fp16 would produce an Activation node the scheduler cannot
    // bind any kernel to, i.e. an un-runnable converted model — strictly
    // worse than leaving the Clip un-fused.
    if (clip_cnode->size() > 1) {
      auto data_input_abs = clip_cnode->input(1)->abstract();
      if (data_input_abs == nullptr || !utils::isa<abstract::AbstractTensorPtr>(data_input_abs)) {
        MS_LOG(WARNING) << "Clip data input has no tensor abstract, keep this node unchanged";
        continue;
      }
      auto type_ptr = utils::cast<abstract::AbstractTensorPtr>(data_input_abs)->element()->GetTypeTrack();
      if (type_ptr == nullptr) {
        MS_LOG(WARNING) << "Clip data input has no type track, keep this node unchanged";
        continue;
      }
      auto in_type = type_ptr->type_id();
      if (in_type != kNumberTypeFloat32 && in_type != kNumberTypeFloat16) {
        MS_LOG(WARNING) << "Clip data input dtype " << in_type << " has no Activation kernel, keep this node unchanged";
        continue;
      }
    }
    auto manager = graph->manager();
    MS_ASSERT(manager != nullptr);
    auto primitive_c = std::make_shared<mindspore::ops::Activation>();
    MS_CHECK_TRUE_MSG(primitive_c != nullptr, false, "primitive_c is nullptr");
    primitive_c->Init(0, min, max, mindspore::HARD_TANH, false, 0);
    if (is_relu6) {
      primitive_c->set_activation_type(mindspore::RELU6);
    }
    if (is_relu) {
      primitive_c->set_activation_type(mindspore::RELU);
    }
    auto primitive = primitive_c->GetPrim();
    MS_CHECK_TRUE_MSG(primitive != nullptr, false, "primitive is nullptr");
    auto value_node = NewValueNode(primitive);
    MS_CHECK_TRUE_MSG(value_node != nullptr, false, "value_node is nullptr");
    std::vector<AnfNodePtr> op_inputs = {value_node};
    op_inputs.push_back(clip_cnode->input(1));
    auto new_cnode = graph->NewCNode(op_inputs);
    MS_CHECK_TRUE_MSG(new_cnode != nullptr, false, "new_cnode is nullptr");
    new_cnode->set_fullname_with_scope(node->fullname_with_scope());
    new_cnode->set_abstract(clip_cnode->abstract()->Clone());
    manager->Replace(node, new_cnode);
  }
  return false;
}
}  // namespace mindspore::opt
