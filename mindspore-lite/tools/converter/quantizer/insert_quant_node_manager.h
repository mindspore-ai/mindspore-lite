/**
 * Copyright 2022-2026 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_INSERT_QUANT_NODE_MANAGER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_INSERT_QUANT_NODE_MANAGER_H_
#include <array>
#include <vector>
#include <set>
#include <string>
#include <memory>
#include <limits>
#include "include/errorcode.h"
#include "ir/anf.h"
#include "ir/dtype/type_id.h"
#include "ir/func_graph.h"
#include "tools/converter/quantizer/quantize_util.h"
#include "infer/dynamic_quant.h"

namespace mindspore::lite::quant {
class InsertQuantNodeManager {
  static constexpr size_t kTransposeRank = 2;

 public:
  InsertQuantNodeManager() = default;

  ~InsertQuantNodeManager() = default;

  int InsertDynamicQuantNode(const FuncGraphPtr &graph, const std::set<PrimitivePtr> &support_dynamic_quant_ops,
                             const std::set<std::string> &skip_quant_node, bool activation_channel = false);

  int InsertDequantNode(const FuncGraphPtr &graph);

  int InsertForwardCastNode(const FuncGraphPtr &graph, const CNodePtr &cnode, TypeId cast_dtype,
                            quant::QuantType curr_quant_type);

  int InsertCastNodeForFullQuant(const FuncGraphPtr &graph, const CNodePtr &cnode, TypeId cast_dtype,
                                 quant::QuantType curr_quant_type);

  int InsertBackwardCastNode(const FuncGraphPtr &graph, const CNodePtr &cnode, TypeId cast_dtype,
                             quant::QuantType curr_quant_type);

  int InsertQuantDtypeCastFlyNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, size_t input_index,
                                  TypeId src_dtype, TypeId dst_dtype, int axis, bool is_quant_attribute = false);

  CNodePtr CreateQuantInputCastNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, const AnfNodePtr input_node,
                                    TypeId src_dtype, TypeId dst_dtype,
                                    const std::vector<schema::QuantParamT> &input_quant_params, int axis);

  int InsertFSEDecodeNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, size_t input_index, TypeId dst_dtype);

  int InsertAscendQuantNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode);

  int InsertAscendQuantNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, size_t input_index);

  int InsertAscendDeQuantNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode);

  int InsertAscendAntiQuantNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, size_t input_index,
                                TypeId src_dtype, TypeId dst_dtype, int axis, const std::string &ascend_backend);
  int InsertTransposeNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, size_t index);

  int AdjustTransposeNodeForMatMul(const FuncGraphPtr &func_graph);

  int AdjustTransposeNodeForSingleMatMulNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode);

  CNodePtr NewMulNode(const FuncGraphPtr &func_graph, const AnfNodePtr &input_1, const AnfNodePtr &input_2);

  CNodePtr NewAddNode(const FuncGraphPtr &func_graph, const AnfNodePtr &input_1, const AnfNodePtr &input_2);

 private:
  int CheckDataType(const AnfNodePtr &input_node, TypeId check_type_id) const;

  int CheckInputDataType(const CNodePtr &cnode, size_t input_index, TypeId check_type_id) const;

  int NewDynamicQuantNode(const FuncGraphPtr &graph, const CNodePtr &cnode, bool activation_channel = false);

  int MarkDynamicQuantize(const CNodePtr &cnode);

  int CalculateScaleZPNode(const FuncGraphPtr &func_graph, const CNodePtr &cnode, size_t input_index,
                           ParameterPtr *scales_node, ParameterPtr *zps_node, TypeId dst_dtype, int axis);

  int InsertDynamicQuantWithIndex(const FuncGraphPtr &graph, const CNodePtr &cnode, size_t index,
                                  bool activation_channel = true);

  int SetPreferAxes(const CNodePtr &cnode, size_t index, const std::shared_ptr<ops::DynamicQuant> &dynamic_primitive);

  int SetCastNodeAbstract(const CNodePtr &cnode, const AnfNodePtr &input_node, const CNodePtr &cast_cnode);

  int InsertForwardQuantNodeNew(const FuncGraphPtr &graph, const CNodePtr &cnode, TypeId cast_dtype, size_t index,
                                CastNodeType cast_node_type);

  int InsertForwardQuantNode(const FuncGraphPtr &graph, const CNodePtr &cnode, TypeId cast_dtype, size_t index,
                             CastNodeType cast_node_type);

  int InsertQuantDtypeCastNodeNew(const FuncGraphPtr &graph, const CNodePtr &cnode, InsertDirection insert_direction,
                                  TypeId cast_dtype, CastNodeType cast_node_type, size_t index,
                                  const AnfNodePtr &output_node);

  int TryInsertFp32InputCast(const FuncGraphPtr &graph, const CNodePtr &cnode, TypeId cast_dtype, size_t index,
                             quant::QuantType pre_quant_type);

  int InsertTupleDequantNode(const FuncGraphPtr &graph, const CNodePtr &cnode, TypeId cast_dtype, size_t index);

  int InsertBackwardDeQuantNode(const FuncGraphPtr &graph, const CNodePtr &cnode, TypeId cast_dtype, size_t index,
                                const AnfNodePtr &output_node);

  int InsertQuantDtypeCastNode(const FuncGraphPtr &graph, const CNodePtr &cnode, InsertDirection insert_direction,
                               TypeId cast_dtype, CastNodeType cast_node_type, size_t index,
                               const AnfNodePtr &output_node);

  int CreateFSEInputs(const FuncGraphPtr &func_graph, const AnfNodePtr &input_node, std::vector<AnfNodePtr> *op_inputs,
                      TypeId dst_dtype);

  ValueNodePtr NewQuantCastPrimitive(int src_type, int dst_type,
                                     const std::vector<schema::QuantParamT> &input_quant_params,
                                     const std::vector<schema::QuantParamT> &output_quant_params, int axis = 0,
                                     bool set_quant_flag = true);

  ValueNodePtr NewQuantCastPrimitive(int src_type, int dst_type, const AnfNodePtr &input_node,
                                     const std::vector<schema::QuantParamT> &output_quant_params, int axis = 0,
                                     bool set_quant_flag = true);

  ValueNodePtr NewFSEDecodePrimitive(int dst_type, uint64_t curr_chunk, int64_t curr_chunk_index,
                                     int64_t curr_bit_count, int64_t table_log);

  CNodePtr NewCastNode(const FuncGraphPtr &func_graph, const AnfNodePtr &input_node, int dst_type);

  CNodePtr NewAscendAntiQuantCNode(const FuncGraphPtr &func_graph, const AnfNodePtr &input_node, int dst_type);

  int SetParallelStrategy(const CNodePtr &cnode, const std::vector<std::vector<int64_t>> &in_strategy);

  std::vector<std::vector<int64_t>> GetAddMulNodeParallelStrategy(ShapeVector weight_shape,
                                                                  std::vector<int64_t> weight_strategy, int axis,
                                                                  bool per_channel);

  template <typename T>
  void Transpose2Dim(const T *in_data, T *out_data, const std::array<int, kTransposeRank> &strides,
                     const std::array<int, kTransposeRank> &perm, const std::array<int, kTransposeRank> &output_shape) {
    const int stride0 = strides[perm[0]];
    const int stride1 = strides[perm[1]];
    const int output0 = output_shape[0];
    const int output1 = output_shape[1];
    for (int i = 0; i < output0; ++i) {
      int out_stride0_i = i * output1;
      int stride0_i = i * 1 * stride0;
      for (int j = 0; j < output1; ++j) {
        out_data[out_stride0_i + j] = in_data[stride0_i + j * stride1];
      }
    }
  }

  template <typename T>
  int TransposeData(const ParameterPtr &param_node, const tensor::TensorPtr &tensor_info) {
    CHECK_NULL_RETURN(param_node);
    CHECK_NULL_RETURN(tensor_info);
    const auto &shape = tensor_info->shape_c();
    if (shape.size() != kTransposeRank || shape[0] <= 0 || shape[1] <= 0 ||
        shape[0] > std::numeric_limits<int>::max() / shape[1]) {
      MS_LOG(ERROR) << "Invalid shape for a two-dimensional transpose.";
      return RET_ERROR;
    }
    const auto element_count = static_cast<size_t>(shape[0] * shape[1]);
    const auto capacity = tensor_info->Size();
    if (element_count > capacity / sizeof(T) || tensor_info->DataSize() != element_count) {
      MS_LOG(ERROR) << "Transpose shape does not match tensor data.";
      return RET_ERROR;
    }
    auto abstract = param_node->abstract();
    CHECK_NULL_RETURN(abstract);
    auto *origin_data = static_cast<T *>(tensor_info->data_c());
    CHECK_NULL_RETURN(origin_data);

    auto out_data = std::make_unique<T[]>(element_count);
    const std::array<int, kTransposeRank> strides = {static_cast<int>(shape[1]), 1};
    const std::array<int, kTransposeRank> perm = {1, 0};
    const std::array<int, kTransposeRank> output_shape = {static_cast<int>(shape[1]), static_cast<int>(shape[0])};
    ShapeVector transfer_shape = {shape[1], shape[0]};
    auto new_abstract_shape = std::make_shared<abstract::Shape>(transfer_shape);
    Transpose2Dim(origin_data, out_data.get(), strides, perm, output_shape);
    if (memcpy_s(origin_data, capacity, out_data.get(), element_count * sizeof(T)) != EOK) {
      MS_LOG(ERROR) << "Copying transposed data failed.";
      return RET_ERROR;
    }
    tensor_info->set_shape(transfer_shape);
    abstract->set_shape(new_abstract_shape);
    return RET_OK;
  }

 private:
  TypeId dst_type_ = kNumberTypeInt8;
};
}  // namespace mindspore::lite::quant
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_QUANTIZER_INSERT_QUANT_NODE_MANAGER_H_
