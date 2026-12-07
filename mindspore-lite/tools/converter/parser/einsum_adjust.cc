/**
 * Copyright 2024-2026 Huawei Technologies Co., Ltd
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
#include "tools/converter/parser/einsum_adjust.h"
#include <algorithm>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>
#include <memory>
#include "op_def/auto_generate/gen_lite_ops.h"
#include "ops/primitive_c.h"
#include "src/common/ops/primitive/scale_fusion.h"
#include "src/common/ops/primitive/mul_fusion.h"
#include "src/common/ops/primitive/reduce_fusion.h"
#include "src/common/ops/primitive/mat_mul_fusion.h"
#include "tools/converter/ops/ops_def.h"
#include "tools/optimizer/common/gllo_utils.h"
#include "src/common/utils.h"
#include "nnacl_c/op_base.h"
#include "infer/unsqueeze.h"
#include "ir/tensor.h"

namespace mindspore::lite {
namespace {
constexpr const char *DELIM_COMMA = ",";
constexpr const char *DELIM_ARROW = "->";
constexpr const char *DELIM_BLANK = " ";
constexpr const int kIndex0 = 0;
constexpr const int kIndex1 = 1;
constexpr const int kIndex2 = 2;
constexpr const size_t kLen1 = 1;
constexpr const size_t kLen2 = 2;

// --------------- Equation parsing utilities ---------------

// Check if a character is a valid einsum subscript: a-z or A-Z.
bool IsValidSubscriptChar(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

// Infer implicit output for equations without "->".
// Convention: output = letters that appear exactly once across all inputs, sorted alphabetically.
// If no such letter exists, output is empty (scalar, e.g. trace).
std::string InferImplicitOutput(const std::vector<std::string> &input_dims) {
  std::map<char, int> freq;
  for (const auto &dims : input_dims) {
    for (char c : dims) {
      freq[c]++;
    }
  }
  std::string result;
  for (const auto &pair : freq) {
    if (pair.second == 1) {
      result += pair.first;
    }
  }
  return result;
}

// Parse an einsum equation into input subscripts and output subscripts.
// Handles implicit output (no "->").
bool ParseEquation(const std::string &equation, std::vector<std::string> *input_dims, std::string *output_dims) {
  std::string eq = equation;
  // Remove spaces
  size_t pos = 0;
  while ((pos = eq.find(DELIM_BLANK, pos)) != std::string::npos) {
    eq.erase(pos, 1);
  }
  auto arrow_pos = eq.find(DELIM_ARROW);
  if (arrow_pos != std::string::npos) {
    *input_dims = StrSplit(eq.substr(0, arrow_pos), DELIM_COMMA);
    *output_dims = eq.substr(arrow_pos + kLen2);
  } else {
    *input_dims = StrSplit(eq, DELIM_COMMA);
    *output_dims = InferImplicitOutput(*input_dims);
  }
  return !input_dims->empty();
}

// Validate that all subscript characters are valid (a-z, A-Z).
bool ValidateSubscripts(const std::vector<std::string> &input_dims, const std::string &output_dims) {
  for (const auto &dims : input_dims) {
    for (char c : dims) {
      if (!IsValidSubscriptChar(c)) {
        MS_LOG(ERROR) << "Invalid subscript character '" << c << "' in input subscripts!";
        return false;
      }
    }
  }
  for (char c : output_dims) {
    if (!IsValidSubscriptChar(c)) {
      MS_LOG(ERROR) << "Invalid subscript character '" << c << "' in output subscripts!";
      return false;
    }
  }
  return true;
}

// Get summation indices: indices in inputs but NOT in output.
std::string GetSummationIndices(const std::vector<std::string> &input_dims, const std::string &output_dims) {
  std::set<char> output_set;
  for (char c : output_dims) {
    output_set.insert(c);
  }
  std::set<char> seen;
  std::string result;
  for (const auto &dims : input_dims) {
    for (char c : dims) {
      if (output_set.find(c) == output_set.end() && seen.find(c) == seen.end()) {
        seen.insert(c);
        result += c;
      }
    }
  }
  return result;
}

// --------------- Node creation helpers ---------------

lite::STATUS CreateUnsqueezeNode(AnfNodePtrList &&unsqueeze_inputs, std::vector<int64_t> axis,
                                 const FuncGraphPtr &func_graph, const CNodePtr &cnode, const std::string &suffix,
                                 AnfNodePtr *unsqueeze_param) {
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(unsqueeze_param != nullptr, RET_ERROR);
  auto unsqueeze_prim = std::make_shared<ops::Unsqueeze>();
  MS_CHECK_TRUE_RET(unsqueeze_prim != nullptr, RET_ERROR);
  auto unsqueeze_prim_c = unsqueeze_prim->GetPrim();
  MS_CHECK_TRUE_RET(unsqueeze_prim_c != nullptr, RET_ERROR);
  unsqueeze_prim_c->AddAttr("axis", MakeValue(axis));
  auto unsqueeze_cnode = func_graph->NewCNode(unsqueeze_prim_c, unsqueeze_inputs);
  if (unsqueeze_cnode == nullptr) {
    MS_LOG(ERROR) << "New unsqueeze cnode failed!";
    return RET_ERROR;
  }
  unsqueeze_cnode->set_fullname_with_scope(cnode->fullname_with_scope() + suffix);
  *unsqueeze_param = unsqueeze_cnode->cast<AnfNodePtr>();
  if (cnode->abstract() != nullptr) {
    unsqueeze_cnode->set_abstract(cnode->abstract()->Clone());
  }
  return RET_OK;
}

lite::STATUS CreateMulNode(AnfNodePtrList &&mul_inputs, const FuncGraphPtr &func_graph, const CNodePtr &cnode,
                           const std::string &suffix, AnfNodePtr *mul_param) {
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(mul_param != nullptr, RET_ERROR);
  auto mul_prim = std::make_shared<ops::MulFusion>();
  MS_CHECK_TRUE_RET(mul_prim != nullptr, RET_ERROR);
  auto mul_prim_c = mul_prim->GetPrim();
  MS_CHECK_TRUE_RET(mul_prim_c != nullptr, RET_ERROR);
  auto mul_cnode = func_graph->NewCNode(mul_prim_c, mul_inputs);
  if (mul_cnode == nullptr) {
    MS_LOG(ERROR) << "New mul cnode failed!";
    return RET_ERROR;
  }
  mul_cnode->set_fullname_with_scope(cnode->fullname_with_scope() + suffix);
  *mul_param = mul_cnode->cast<AnfNodePtr>();
  if (cnode->abstract() != nullptr) {
    mul_cnode->set_abstract(cnode->abstract()->Clone());
  }
  return RET_OK;
}

lite::STATUS CreateReduceSumNode(const FuncGraphPtr &func_graph, const AnfNodePtr &input_node,
                                 const std::vector<int32_t> &axes, const std::string &cnode_suffix,
                                 AnfNodePtr *result_node) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(result_node != nullptr, RET_ERROR);

  AnfNodePtr axes_param = opt::BuildIntVecParameterNode(func_graph, axes, cnode_suffix + "_axes");
  MS_CHECK_TRUE_MSG(axes_param != nullptr, RET_NULL_PTR, "axes_param is nullptr!");

  auto reduce_sum = std::make_shared<ops::ReduceFusion>();
  MS_CHECK_TRUE_RET(reduce_sum != nullptr, RET_ERROR);
  reduce_sum->set_mode(ReduceMode::Reduce_Sum);
  auto reduce_sum_prim_c = reduce_sum->GetPrim();
  MS_CHECK_TRUE_RET(reduce_sum_prim_c != nullptr, RET_ERROR);

  AnfNodePtrList inputs = {input_node, axes_param};
  auto reduce_sum_cnode = func_graph->NewCNode(reduce_sum_prim_c, inputs);
  if (reduce_sum_cnode == nullptr) {
    MS_LOG(ERROR) << "new reduce sum node failed!";
    return RET_ERROR;
  }
  reduce_sum_cnode->set_fullname_with_scope(cnode_suffix);
  if (input_node != nullptr && input_node->abstract() != nullptr) {
    reduce_sum_cnode->set_abstract(input_node->abstract()->Clone());
  }
  *result_node = reduce_sum_cnode->cast<AnfNodePtr>();
  return RET_OK;
}

// Replace old_node with new_node in the graph.
bool ReplaceNode(const FuncGraphPtr &func_graph, const AnfNodePtr &old_node, const AnfNodePtr &new_node) {
  auto manager = Manage(func_graph, true);
  if (manager == nullptr) {
    MS_LOG(ERROR) << "manager is nullptr!";
    return false;
  }
  if (!manager->Replace(old_node, new_node)) {
    MS_LOG(ERROR) << "Replace node failed!";
    return false;
  }
  return true;
}

// --------------- Single-input decomposition (diagonal / trace) ---------------

// Handles cases like: ii->i (diagonal), ii (trace), iii->i (3D diagonal)
//   1. Read input shape
//   2. Build diagonal mask (1.0 on diagonal, 0.0 elsewhere)
//   3. Mul(input, mask)
//   4. ReduceSum over repeated-index axes (keep only first occurrence)
//   5. If output is empty (trace), final ReduceSum over remaining axis

// Build map: subscript letter → axis positions where it occurs.
std::map<char, std::vector<int>> BuildIndexAxesMap(const std::string &input_dims) {
  std::map<char, std::vector<int>> index_axes;
  for (int i = 0; i < static_cast<int>(input_dims.length()); i++) {
    index_axes[input_dims[i]].push_back(i);
  }
  return index_axes;
}

// Compute row-major strides for the given shape.
std::vector<int64_t> ComputeRowMajorStrides(const ShapeVector &shape) {
  auto rank = static_cast<int>(shape.size());
  std::vector<int64_t> strides(rank, 1);
  for (int i = rank - 2; i >= 0; i--) {
    strides[i] = strides[i + 1] * shape[i + 1];
  }
  return strides;
}

// Decode a flat (row-major) index into multi-index coordinates.
std::vector<int64_t> DecodeFlatIndex(int64_t flat, const std::vector<int64_t> &strides) {
  std::vector<int64_t> coords(strides.size());
  int64_t remainder = flat;
  for (size_t i = 0; i < strides.size(); i++) {
    coords[i] = remainder / strides[i];
    remainder %= strides[i];
  }
  return coords;
}

// True if the coordinate lies on the diagonal: for every repeated subscript
// letter, all axes sharing that letter have equal coordinates.
bool IsOnDiagonal(const std::vector<int64_t> &coords, const std::map<char, std::vector<int>> &index_axes) {
  for (const auto &pair : index_axes) {
    const auto &axes = pair.second;
    if (axes.size() <= kLen1) {
      continue;
    }
    auto ref_coord = coords[axes[0]];
    for (size_t j = 1; j < axes.size(); j++) {
      if (coords[axes[j]] != ref_coord) {
        return false;
      }
    }
  }
  return true;
}

// Build diagonal mask: 1.0f where coords are on the diagonal, 0.0f elsewhere.
std::vector<float> BuildDiagonalMaskData(const ShapeVector &input_shape,
                                         const std::map<char, std::vector<int>> &index_axes) {
  int64_t total_size =
    std::accumulate(input_shape.begin(), input_shape.end(), 1LL, [](int64_t acc, int64_t d) { return acc * d; });
  std::vector<float> mask_data(total_size, 0.0f);
  auto strides = ComputeRowMajorStrides(input_shape);
  for (int64_t flat = 0; flat < total_size; flat++) {
    auto coords = DecodeFlatIndex(flat, strides);
    if (IsOnDiagonal(coords, index_axes)) {
      mask_data[flat] = 1.0f;
    }
  }
  return mask_data;
}

// Axes to reduce after diagonal masking: drop every repeated-index occurrence
// except the first.
std::vector<int32_t> GetDiagonalReduceAxes(const std::map<char, std::vector<int>> &index_axes) {
  std::vector<int32_t> axes;
  for (const auto &pair : index_axes) {
    const auto &occurrences = pair.second;
    for (size_t j = 1; j < occurrences.size(); j++) {
      axes.push_back(static_cast<int32_t>(occurrences[j]));
    }
  }
  return axes;
}

// Apply single-axis ReduceSum nodes in descending axis order so earlier
// reductions don't shift later axis indices.
int ApplyDescendingSingleAxisReduce(const FuncGraphPtr &func_graph, const std::vector<int32_t> &axes,
                                    const CNodePtr &cnode, const std::string &suffix, AnfNodePtr *result) {
  MS_CHECK_TRUE_RET(result != nullptr, RET_ERROR);
  if (axes.empty()) {
    return RET_OK;
  }
  auto sorted_axes = axes;
  std::sort(sorted_axes.rbegin(), sorted_axes.rend());
  for (auto axis : sorted_axes) {
    AnfNodePtr reduce_result = nullptr;
    auto ret = CreateReduceSumNode(func_graph, *result, {axis}, cnode->fullname_with_scope() + suffix, &reduce_result);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Create reduce sum node failed!";
      return ret;
    }
    *result = reduce_result;
  }
  return RET_OK;
}

int SingleInputEinsumDecompose(const FuncGraphPtr &func_graph, const CNodePtr &cnode, const std::string &input_dims,
                               const std::string &output_dims) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_ERROR);
  if (cnode->inputs().size() < kLen2) {
    MS_LOG(ERROR) << "Input size must be at least 2!";
    return RET_ERROR;
  }

  AnfNodePtr input_node = cnode->input(kIndex1);
  auto input_abs = opt::GetCNodeInputAbstract(cnode, kIndex1);
  if (input_abs == nullptr) {
    MS_LOG(ERROR) << "Cannot get input abstract for single-input einsum!";
    return RET_ERROR;
  }
  ShapeVector input_shape;
  if (opt::FetchShapeFromAbstract(input_abs, &input_shape) != RET_OK) {
    MS_LOG(ERROR) << "Cannot fetch shape from abstract!";
    return RET_ERROR;
  }

  if (static_cast<int>(input_shape.size()) != static_cast<int>(input_dims.length())) {
    MS_LOG(ERROR) << "Input shape rank " << input_shape.size() << " does not match subscript length "
                  << input_dims.length();
    return RET_ERROR;
  }

  auto index_axes = BuildIndexAxesMap(input_dims);
  auto mask_data = BuildDiagonalMaskData(input_shape, index_axes);
  auto mask_tensor = std::make_shared<tensor::Tensor>(kNumberTypeFloat32, input_shape);
  if (mask_tensor == nullptr) {
    MS_LOG(ERROR) << "Create mask tensor failed!";
    return RET_ERROR;
  }
  auto *mask_buf = static_cast<float *>(mask_tensor->data_c());
  for (size_t i = 0; i < mask_data.size(); i++) {
    mask_buf[i] = mask_data[i];
  }
  auto mask_param = opt::BuildParameterNode(func_graph, mask_tensor, cnode->fullname_with_scope() + "_diag_mask");
  MS_CHECK_TRUE_MSG(mask_param != nullptr, RET_ERROR, "Build mask parameter failed!");

  AnfNodePtrList mul_inputs = {input_node, mask_param};
  AnfNodePtr mul_result = nullptr;
  auto ret = CreateMulNode(std::move(mul_inputs), func_graph, cnode, "_diag_mul", &mul_result);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Create diagonal mul node failed!";
    return ret;
  }

  AnfNodePtr chain_result = nullptr;
  auto reduce_axes = GetDiagonalReduceAxes(index_axes);
  chain_result = mul_result;
  ret = ApplyDescendingSingleAxisReduce(func_graph, reduce_axes, cnode, "_diag_reduce", &chain_result);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Create diagonal reduce sum node failed!";
    return ret;
  }
  mul_result = chain_result;

  if (output_dims.empty()) {
    auto remaining_rank = static_cast<int>(index_axes.size());
    std::vector<int32_t> all_axes;
    for (int i = 0; i < remaining_rank; i++) {
      all_axes.push_back(static_cast<int32_t>(i));
    }
    if (!all_axes.empty()) {
      AnfNodePtr final_reduce = nullptr;
      ret = CreateReduceSumNode(func_graph, mul_result, all_axes, cnode->fullname_with_scope() + "_trace_reduce",
                                &final_reduce);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "Create trace reduce sum node failed!";
        return ret;
      }
      mul_result = final_reduce;
    }
  }

  if (!ReplaceNode(func_graph, cnode, mul_result)) {
    return RET_ERROR;
  }
  return RET_OK;
}

// --------------- Single-input no-repeat decomposition (transpose / reduce) ---------------

// Collect input axes whose subscript does not appear in output (to be reduced).
std::vector<int32_t> GetReduceAxes(const std::string &input_dims, const std::set<char> &output_set) {
  std::vector<int32_t> axes;
  for (size_t i = 0; i < input_dims.size(); i++) {
    if (output_set.find(input_dims[i]) == output_set.end()) {
      axes.push_back(static_cast<int32_t>(i));
    }
  }
  return axes;
}

// Compute permutation to reorder remaining input axes into output order.
std::vector<int> GetOutputPermutation(const std::string &input_dims, const std::string &output_dims,
                                      const std::set<char> &output_set) {
  // Collect input axes that survive reduction, in their original order
  std::vector<int> remaining;
  for (size_t i = 0; i < input_dims.size(); i++) {
    if (output_set.find(input_dims[i]) != output_set.end()) {
      remaining.push_back(static_cast<int>(i));
    }
  }
  // Map each output subscript to its position among remaining axes
  std::vector<int> perm;
  for (char c : output_dims) {
    for (size_t r = 0; r < remaining.size(); r++) {
      if (input_dims[remaining[r]] == c) {
        perm.push_back(static_cast<int>(r));
        break;
      }
    }
  }
  return perm;
}

// Returns true if perm is not identity (i.e., transpose is needed).
bool IsIdentityPermutation(const std::vector<int> &perm) {
  for (size_t i = 0; i < perm.size(); i++) {
    if (perm[i] != static_cast<int>(i)) {
      return false;
    }
  }
  return true;
}

// Handles single-input einsum WITHOUT repeated indices.
// e.g. "ij->ji" (transpose), "ij->i" (reduce), "nch->n" (multi-axis reduce)
int SingleInputNoRepeatDecompose(const FuncGraphPtr &func_graph, const CNodePtr &cnode, const std::string &input_dims,
                                 const std::string &output_dims) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_ERROR);
  if (cnode->inputs().size() < kLen2) {
    return RET_ERROR;
  }

  AnfNodePtr current = cnode->input(kIndex1);
  std::set<char> output_set(output_dims.begin(), output_dims.end());

  // Step 1: ReduceSum over axes missing from output (descending order)
  auto reduce_axes = GetReduceAxes(input_dims, output_set);
  std::sort(reduce_axes.rbegin(), reduce_axes.rend());
  for (auto axis : reduce_axes) {
    AnfNodePtr reduce_result = nullptr;
    auto ret = CreateReduceSumNode(func_graph, current, {axis},
                                   cnode->fullname_with_scope() + "_reduce_" + std::to_string(axis), &reduce_result);
    if (ret != RET_OK) {
      return ret;
    }
    current = reduce_result;
  }

  // Step 2: Transpose remaining axes to match output order
  if (!output_dims.empty()) {
    auto perm = GetOutputPermutation(input_dims, output_dims, output_set);
    if (!IsIdentityPermutation(perm)) {
      auto trans_node = opt::GenTransposeNode(func_graph, current, perm, cnode->fullname_with_scope() + "_trans");
      if (trans_node == nullptr) {
        MS_LOG(ERROR) << "Create transpose node failed!";
        return RET_ERROR;
      }
      current = trans_node;
    }
  }

  return ReplaceNode(func_graph, cnode, current) ? RET_OK : RET_ERROR;
}

// --------------- General multi-input decomposition ---------------

// Decomposes einsum with N >= 2 inputs into: Transpose+Unsqueeze per input, then Mul chain, then ReduceSum.
//   1. Unified index order = output_indices + summation_indices
//   2. For each input: transpose axes to match unified order, then unsqueeze missing indices
//   3. Chain Mul all aligned inputs
//   4. ReduceSum over summation axes

// Align one input to the unified index order: transpose axes into ascending
// unified-position order, then unsqueeze size-1 dims for missing indices.
int AlignEinsumInput(const FuncGraphPtr &func_graph, const CNodePtr &cnode, const AnfNodePtr &input_node,
                     const std::string &dims, const std::string &unified_order, const std::map<char, int> &index_to_pos,
                     size_t input_index, AnfNodePtr *aligned) {
  MS_CHECK_TRUE_RET(aligned != nullptr, RET_ERROR);

  std::vector<std::pair<int, int>> sorted_axes;
  for (size_t i = 0; i < dims.length(); i++) {
    auto it = index_to_pos.find(dims[i]);
    if (it == index_to_pos.end()) {
      MS_LOG(ERROR) << "Index " << dims[i] << " not found in unified order!";
      return RET_ERROR;
    }
    sorted_axes.push_back({it->second, static_cast<int>(i)});
  }
  std::sort(sorted_axes.begin(), sorted_axes.end());

  std::vector<int> perm;
  for (const auto &p : sorted_axes) {
    perm.push_back(p.second);
  }

  AnfNodePtr current = input_node;
  bool need_transpose = false;
  for (size_t i = 0; i < perm.size(); i++) {
    if (perm[i] != static_cast<int>(i)) {
      need_transpose = true;
      break;
    }
  }
  if (need_transpose) {
    auto trans_node = opt::GenTransposeNode(func_graph, current, perm,
                                            cnode->fullname_with_scope() + "_trans_" + std::to_string(input_index));
    if (trans_node == nullptr) {
      MS_LOG(ERROR) << "Create transpose node failed for input " << input_index;
      return RET_ERROR;
    }
    if (cnode->abstract() != nullptr) {
      trans_node->set_abstract(cnode->abstract()->Clone());
    }
    current = trans_node;
  }

  std::set<char> input_indices(dims.begin(), dims.end());
  std::vector<int64_t> unsqueeze_axes;
  for (int i = 0; i < static_cast<int>(unified_order.length()); i++) {
    if (input_indices.find(unified_order[i]) == input_indices.end()) {
      unsqueeze_axes.push_back(static_cast<int64_t>(i));
    }
  }
  if (!unsqueeze_axes.empty()) {
    AnfNodePtr unsqueeze_result = nullptr;
    AnfNodePtrList unsqueeze_inputs = {current};
    auto ret = CreateUnsqueezeNode(std::move(unsqueeze_inputs), unsqueeze_axes, func_graph, cnode,
                                   "_unsqueeze_" + std::to_string(input_index), &unsqueeze_result);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Create unsqueeze node failed for input " << input_index;
      return ret;
    }
    current = unsqueeze_result;
  }

  *aligned = current;
  return RET_OK;
}

// Chain-multiply aligned inputs left to right.
int ChainMulAlignedInputs(const FuncGraphPtr &func_graph, const CNodePtr &cnode,
                          const std::vector<AnfNodePtr> &aligned_inputs, AnfNodePtr *result) {
  MS_CHECK_TRUE_RET(!aligned_inputs.empty(), RET_ERROR);
  MS_CHECK_TRUE_RET(result != nullptr, RET_ERROR);
  AnfNodePtr current = aligned_inputs[0];
  for (size_t i = 1; i < aligned_inputs.size(); i++) {
    AnfNodePtrList mul_inputs = {current, aligned_inputs[i]};
    AnfNodePtr new_mul = nullptr;
    auto ret = CreateMulNode(std::move(mul_inputs), func_graph, cnode, "_mul_" + std::to_string(i), &new_mul);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Create mul node failed at step " << i;
      return ret;
    }
    current = new_mul;
  }
  *result = current;
  return RET_OK;
}

// Build the list of summation axes (last N axes of the unified order,
// where N = summation.length()).
std::vector<int32_t> BuildSummationReduceAxes(const std::string &summation, size_t output_len) {
  std::vector<int32_t> axes;
  for (int i = 0; i < static_cast<int>(summation.length()); i++) {
    axes.push_back(static_cast<int32_t>(output_len + i));
  }
  return axes;
}

int GeneralEinsumDecompose(const FuncGraphPtr &func_graph, const CNodePtr &cnode,
                           const std::vector<std::string> &input_dims, const std::string &output_dims) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_ERROR);

  auto num_inputs = input_dims.size();
  if (cnode->inputs().size() < num_inputs + 1) {
    MS_LOG(ERROR) << "Not enough inputs for einsum!";
    return RET_ERROR;
  }

  auto summation = GetSummationIndices(input_dims, output_dims);
  std::string unified_order = output_dims + summation;
  if (unified_order.empty()) {
    MS_LOG(ERROR) << "Unified order is empty for multi-input einsum!";
    return RET_ERROR;
  }

  std::map<char, int> index_to_pos;
  for (size_t i = 0; i < unified_order.length(); i++) {
    index_to_pos[unified_order[i]] = static_cast<int>(i);
  }

  std::vector<AnfNodePtr> aligned_inputs;
  for (size_t k = 0; k < num_inputs; k++) {
    AnfNodePtr aligned = nullptr;
    auto ret =
      AlignEinsumInput(func_graph, cnode, cnode->input(k + 1), input_dims[k], unified_order, index_to_pos, k, &aligned);
    if (ret != RET_OK) {
      return ret;
    }
    aligned_inputs.push_back(aligned);
  }

  AnfNodePtr mul_result = nullptr;
  auto ret = ChainMulAlignedInputs(func_graph, cnode, aligned_inputs, &mul_result);
  if (ret != RET_OK) {
    return ret;
  }

  if (!summation.empty()) {
    auto reduce_axes = BuildSummationReduceAxes(summation, output_dims.length());
    AnfNodePtr reduce_result = nullptr;
    ret = CreateReduceSumNode(func_graph, mul_result, reduce_axes, cnode->fullname_with_scope() + "_reduce",
                              &reduce_result);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Create reduce sum node failed!";
      return ret;
    }
    mul_result = reduce_result;
  }

  if (!ReplaceNode(func_graph, cnode, mul_result)) {
    return RET_ERROR;
  }
  return RET_OK;
}

// --------------- Chain MatMul fast path ---------------

// Detects if the equation is a chain matmul: each input is 2D, adjacent inputs share one index,
// output has only the first input's first index and last input's last index.
// e.g. "ij,jk,kl->il" → chain matmul

bool IsChainMatmul(const std::vector<std::string> &input_dims, const std::string &output_dims) {
  if (input_dims.size() < kLen2) {
    return false;
  }
  for (const auto &dims : input_dims) {
    if (dims.length() != kLen2) return false;
  }
  if (output_dims.length() != kLen2) {
    return false;
  }
  // Check: output_dims[0] == first input's first char, output_dims[1] == last input's last char
  if (output_dims[0] != input_dims[0][0] || output_dims[1] != input_dims.back()[1]) {
    return false;
  }

  // Check: adjacent inputs share a connecting index
  for (size_t i = 0; i + 1 < input_dims.size(); i++) {
    if (input_dims[i][1] != input_dims[i + 1][0]) {
      return false;
    }
  }
  return true;
}

int InsertChainMatmul(const FuncGraphPtr &func_graph, const CNodePtr &cnode, const std::vector<std::string> &input_dims,
                      const std::string &output_dims) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, RET_ERROR);
  MS_CHECK_TRUE_RET(cnode != nullptr, RET_ERROR);

  auto num_inputs = input_dims.size();
  // Start with first pair: MatMul(input[0], input[1])
  AnfNodePtr result = cnode->input(kIndex1);
  bool trans_a = false;

  for (size_t i = 1; i < num_inputs; i++) {
    AnfNodePtr rhs = cnode->input(static_cast<int>(i) + 1);
    bool trans_b = false;

    // Determine trans_b for the current rhs input
    // For chain "ij,jk": input[i-1]='ij', input[i]='jk' → rhs='jk', trans_b=false
    // The connection index is input[i-1][1] == input[i][0]
    // rhs's connecting index is at position 0, so no trans_b needed
    // But we need to check if rhs needs transposing
    if (input_dims[i][0] == input_dims[i - 1][1]) {
      trans_b = false;
    } else if (input_dims[i][1] == input_dims[i - 1][1]) {
      trans_b = true;
    }

    auto matmul_prim = std::make_shared<ops::MatMulFusion>();
    MS_CHECK_TRUE_RET(matmul_prim != nullptr, RET_ERROR);
    matmul_prim->set_transpose_a(trans_a);
    matmul_prim->set_transpose_b(trans_b);
    auto matmul_prim_c = matmul_prim->GetPrim();
    MS_CHECK_TRUE_RET(matmul_prim_c != nullptr, RET_ERROR);

    AnfNodePtrList inputs = {result, rhs};
    auto matmul_cnode = func_graph->NewCNode(matmul_prim_c, inputs);
    if (matmul_cnode == nullptr) {
      MS_LOG(ERROR) << "Create chain matmul node failed!";
      return RET_ERROR;
    }
    matmul_cnode->set_fullname_with_scope(cnode->fullname_with_scope() + "_matmul_" + std::to_string(i));
    if (cnode->abstract() != nullptr) {
      matmul_cnode->set_abstract(cnode->abstract()->Clone());
    }
    result = matmul_cnode;
    trans_a = false;  // After first matmul, intermediate result is in correct order
  }

  // Check if output needs transposing
  // The result of chain matmul has dims: [first_input_first, last_input_last]
  // This should match output_dims. If not, add transpose.
  if (output_dims.length() == kLen2) {
    std::string expected_output;
    expected_output += input_dims[0][0];
    expected_output += input_dims.back()[1];
    if (expected_output != output_dims) {
      std::vector<int> perm = {1, 0};
      auto trans_node = opt::GenTransposeNode(func_graph, result, perm, cnode->fullname_with_scope() + "_final_trans");
      if (trans_node == nullptr) {
        MS_LOG(ERROR) << "Create final transpose node failed!";
        return RET_ERROR;
      }
      if (cnode->abstract() != nullptr) {
        trans_node->set_abstract(cnode->abstract()->Clone());
      }
      result = trans_node;
    }
  }

  if (!ReplaceNode(func_graph, cnode, result)) {
    return RET_ERROR;
  }
  return RET_OK;
}

// --------------- Adjust dispatch helpers ---------------

// Extract and validate the einsum equation from a cnode.
// Returns false on error. Sets *applicable=false (and returns true) if the
// cnode is not an Einsum node, so the caller can skip it.
bool ParseEinsumCnode(const CNodePtr &cnode, std::vector<std::string> *input_dims, std::string *output_dims,
                      std::string *equation, bool *applicable) {
  MS_CHECK_TRUE_RET(cnode != nullptr, false);
  MS_CHECK_TRUE_RET(input_dims != nullptr, false);
  MS_CHECK_TRUE_RET(output_dims != nullptr, false);
  MS_CHECK_TRUE_RET(equation != nullptr, false);
  MS_CHECK_TRUE_RET(applicable != nullptr, false);

  *applicable = false;
  if (!opt::CheckPrimitiveType(cnode, std::make_shared<Primitive>(lite::kNameEinsum))) {
    return true;
  }
  *applicable = true;

  auto src_prim = GetValueNode<PrimitivePtr>(cnode->input(0));
  if (src_prim == nullptr) {
    return false;
  }
  auto equation_value = src_prim->GetAttr("equation");
  if (equation_value == nullptr) {
    return false;
  }
  *equation = GetValue<std::string>(equation_value);
  if (equation->empty()) {
    return false;
  }
  if (!ParseEquation(*equation, input_dims, output_dims)) {
    MS_LOG(ERROR) << "Parse einsum equation failed: " << *equation;
    return false;
  }
  if (input_dims->empty()) {
    return false;
  }
  for (const auto &dims : *input_dims) {
    if (dims.empty()) {
      MS_LOG(ERROR) << "Empty input subscript in einsum!";
      return false;
    }
  }
  if (!ValidateSubscripts(*input_dims, *output_dims)) {
    return false;
  }
  return true;
}

// True if the subscript string has any repeated letter.
bool HasRepeatedIndex(const std::string &dims) {
  std::set<char> seen;
  for (char c : dims) {
    if (!seen.insert(c).second) {
      return true;
    }
  }
  return false;
}

// Dispatch a single-input einsum to the diagonal or transpose/reduce path.
bool HandleSingleInputEinsum(const FuncGraphPtr &func_graph, const CNodePtr &cnode, const std::string &input_dims,
                             const std::string &output_dims) {
  int ret;
  if (HasRepeatedIndex(input_dims)) {
    ret = SingleInputEinsumDecompose(func_graph, cnode, input_dims, output_dims);
  } else {
    ret = SingleInputNoRepeatDecompose(func_graph, cnode, input_dims, output_dims);
  }
  return ret == RET_OK;
}

// Try the scale fast path: "bdn,d->bdn" where output == first input and the
// second input is a single-axis subset. Rewrites the primitive to ScaleFusion.
// Returns false on error. Sets *applied when the path matched.
bool TryScaleFastPath(const CNodePtr &cnode, const std::vector<std::string> &input_dims, const std::string &output_dims,
                      bool *applied) {
  MS_CHECK_TRUE_RET(applied != nullptr, false);
  *applied = false;
  if (input_dims.size() != kLen2 || output_dims != input_dims[0]) {
    return true;
  }
  if (input_dims[0].find(input_dims[1]) == std::string::npos) {
    return true;
  }
  auto value_node = cnode->input(kIndex0)->cast<ValueNodePtr>();
  if (value_node == nullptr) {
    return false;
  }
  ops::ScaleFusion scale_node;
  auto scale_prim = scale_node.GetPrim();
  if (scale_prim == nullptr) {
    MS_LOG(ERROR) << "dst_prim is nullptr.";
    return false;
  }
  auto axis = static_cast<int64_t>(input_dims[0].find(input_dims[1]));
  scale_node.set_axis(axis);
  value_node->set_value(scale_prim);
  *applied = true;
  return true;
}

// Try the outer-product fast path: "i,j->ij" with two 1-D inputs.
bool TryOuterProductFastPath(const FuncGraphPtr &func_graph, const CNodePtr &cnode,
                             const std::vector<std::string> &input_dims, const std::string &output_dims,
                             bool *applied) {
  MS_CHECK_TRUE_RET(applied != nullptr, false);
  *applied = false;
  if (input_dims.size() != kLen2 || input_dims[0].length() != kLen1 || input_dims[1].length() != kLen1 ||
      output_dims.length() != kLen2 || output_dims != input_dims[0] + input_dims[1]) {
    return true;
  }
  AnfNodePtr input1 = cnode->input(kIndex1);
  AnfNodePtr input2 = cnode->input(kIndex2);
  std::vector<int32_t> shape = {-1, 1};
  auto reshape_node = opt::GenReshapeNode(func_graph, input1, shape, cnode->fullname_with_scope() + "_reshape");
  if (reshape_node == nullptr) {
    MS_LOG(ERROR) << "Create outer reshape node failed!";
    return false;
  }
  if (cnode->abstract() != nullptr) {
    reshape_node->set_abstract(cnode->abstract()->Clone());
  }
  auto mul_node = opt::CreateMulNode(func_graph, reshape_node, input2);
  if (mul_node == nullptr) {
    MS_LOG(ERROR) << "Create outer mul node failed!";
    return false;
  }
  if (!ReplaceNode(func_graph, cnode, mul_node)) {
    return false;
  }
  *applied = true;
  return true;
}

// Check if a 2-input equation is matmul-compatible: sub-dims (everything before
// the last 2 axes) must match across both inputs and the output.
bool IsMatmulCompatible(const std::vector<std::string> &input_dims, const std::string &output_dims,
                        std::string *first_mat, std::string *second_mat, std::string *output_mat) {
  if (input_dims.size() != kLen2) {
    return false;
  }
  const auto &first_dims = input_dims[0];
  const auto &second_dims = input_dims[1];
  if (first_dims.length() < kLen2 || second_dims.length() < kLen2 || output_dims.length() < kLen2) {
    return false;
  }
  auto first_sub = first_dims.substr(0, first_dims.length() - kLen2);
  auto second_sub = second_dims.substr(0, second_dims.length() - kLen2);
  auto output_sub = output_dims.substr(0, output_dims.length() - kLen2);
  if (first_sub.length() != second_sub.length() || second_sub.length() != output_sub.length()) {
    return false;
  }
  if (first_sub != second_sub || second_sub != output_sub) {
    return false;
  }
  *first_mat = first_dims.substr(first_dims.length() - kLen2);
  *second_mat = second_dims.substr(second_dims.length() - kLen2);
  *output_mat = output_dims.substr(output_dims.length() - kLen2);
  return true;
}

// Search the 8 (trans_a, trans_b, trans_out) combinations for one matching the
// matmul equation.
bool MatchMatmulTransposeConfig(const std::string &first_mat, const std::string &second_mat,
                                const std::string &output_mat, bool *trans_a, bool *trans_b, bool *trans_out) {
  auto get_rev = [](const std::string &s) {
    std::string r = s;
    std::reverse(r.begin(), r.end());
    return r;
  };
  auto match = [](const std::string &a, const std::string &b, const std::string &o) -> bool {
    return a.length() >= kLen2 && b.length() >= kLen2 && o.length() >= kLen2 && a[1] == b[0] && a[0] == o[0] &&
           b[1] == o[1];
  };
  for (int ta = 0; ta <= 1; ta++) {
    for (int tb = 0; tb <= 1; tb++) {
      for (int to = 0; to <= 1; to++) {
        std::string da = ta ? get_rev(first_mat) : first_mat;
        std::string db = tb ? get_rev(second_mat) : second_mat;
        std::string dout = to ? get_rev(output_mat) : output_mat;
        if (match(da, db, dout)) {
          *trans_a = (ta == 1);
          *trans_b = (tb == 1);
          *trans_out = (to == 1);
          return true;
        }
      }
    }
  }
  return false;
}

// Try the 2-input matmul fast path: rewrites the primitive to MatMulFusion and
// appends a final transpose if needed.
bool TryMatmulFastPath(const FuncGraphPtr &func_graph, const CNodePtr &cnode,
                       const std::vector<std::string> &input_dims, const std::string &output_dims, bool *applied) {
  MS_CHECK_TRUE_RET(applied != nullptr, false);
  *applied = false;
  std::string first_mat;
  std::string second_mat;
  std::string output_mat;
  if (!IsMatmulCompatible(input_dims, output_dims, &first_mat, &second_mat, &output_mat)) {
    return true;
  }

  bool trans_a = false;
  bool trans_b = false;
  bool trans_out = false;
  if (!MatchMatmulTransposeConfig(first_mat, second_mat, output_mat, &trans_a, &trans_b, &trans_out)) {
    return true;
  }

  auto value_node = cnode->input(kIndex0)->cast<ValueNodePtr>();
  if (value_node == nullptr) {
    return false;
  }
  ops::MatMulFusion matmul_node;
  auto matmul_prim = matmul_node.GetPrim();
  if (matmul_prim == nullptr) {
    MS_LOG(ERROR) << "dst_prim is nullptr.";
    return false;
  }
  matmul_node.set_transpose_a(trans_a);
  matmul_node.set_transpose_b(trans_b);
  value_node->set_value(matmul_prim);

  if (trans_out) {
    auto output_rank = static_cast<int>(output_dims.size());
    std::vector<int> perm(output_rank);
    std::iota(perm.begin(), perm.end(), 0);
    std::reverse(perm.end() - kLen2, perm.end());
    auto transpose = opt::GenTransposeNode(func_graph, cnode, perm, cnode->fullname_with_scope() + "_transpose");
    if (transpose == nullptr) {
      MS_LOG(ERROR) << "create transpose failed!";
      return false;
    }
    ReplaceNode(func_graph, cnode, transpose);
  }
  *applied = true;
  return true;
}

}  // namespace

bool EinsumAdjust::Adjust(const FuncGraphPtr &func_graph) {
  MS_CHECK_TRUE_RET(func_graph != nullptr, false);
  auto cnodes = func_graph->GetOrderedCnodes();
  for (const auto &cnode : cnodes) {
    std::vector<std::string> input_dims;
    std::string output_dims;
    std::string equation;
    bool applicable = false;
    if (!ParseEinsumCnode(cnode, &input_dims, &output_dims, &equation, &applicable)) {
      return false;
    }
    if (!applicable) {
      continue;
    }

    if (input_dims.size() == 1) {
      if (!HandleSingleInputEinsum(func_graph, cnode, input_dims[0], output_dims)) {
        MS_LOG(ERROR) << "Single-input einsum decomposition failed for: " << equation;
        return false;
      }
      continue;
    }

    bool applied = false;
    if (!TryScaleFastPath(cnode, input_dims, output_dims, &applied)) {
      return false;
    }
    if (applied) {
      continue;
    }

    if (!TryOuterProductFastPath(func_graph, cnode, input_dims, output_dims, &applied)) {
      return false;
    }
    if (applied) {
      continue;
    }

    if (!TryMatmulFastPath(func_graph, cnode, input_dims, output_dims, &applied)) {
      return false;
    }
    if (applied) {
      continue;
    }

    // --- Chain MatMul fast path ---
    if (IsChainMatmul(input_dims, output_dims)) {
      if (InsertChainMatmul(func_graph, cnode, input_dims, output_dims) == RET_OK) {
        continue;
      }
      // Fall through to general decomposition
    }

    // --- General decomposition ---
    if (GeneralEinsumDecompose(func_graph, cnode, input_dims, output_dims) != RET_OK) {
      MS_LOG(ERROR) << "General einsum decomposition failed for: " << equation;
      return false;
    }
  }
  return true;
}
}  // namespace mindspore::lite
