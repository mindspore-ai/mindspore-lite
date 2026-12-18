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

#include "coder/opcoders/nnacl/fp32/where_fp32_coder.h"
#include <string>
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_fp32_serializer.h"
#include "coder/opcoders/file_collector.h"
#include "coder/utils/coder_utils.h"

using mindspore::schema::PrimitiveType_Where;

namespace mindspore::lite::micro::nnacl {
int WhereFP32Coder::Prepare(CoderContext *const context) {
  MS_CHECK_TRUE_RET(input_tensors_.size() == C3NUM, RET_ERROR);
  MS_CHECK_TRUE_RET(output_tensors_.size() == C1NUM, RET_ERROR);
  data_type_ = input_tensors_.at(1)->data_type();
  return RET_OK;
}

struct WhereArgsParam {
  int condition_num;
  int x_num;
  int y_num;
  int max_num;
  std::string cond_addr;
};

static void GenWhereArgs(NNaclFp32Serializer *code, const WhereArgsParam &param) {
  (*code) << "    struct WhereArgs where_args_;\n";
  (*code) << "    where_args_.condition_ = " << param.cond_addr << ";\n";
  (*code) << "    where_args_.condition_num_ = " << param.condition_num << ";\n";
  (*code) << "    where_args_.x_num_ = " << param.x_num << ";\n";
  (*code) << "    where_args_.y_num_ = " << param.y_num << ";\n";
  (*code) << "    where_args_.max_num_ = " << param.max_num << ";\n";
  (*code) << "    where_args_.quant_arg_ = NULL;\n";
}

// Generate multi-directional broadcast fill for the condition buffer.
// Broadcast rule: for each dimension where sizes differ, the condition size must be 1
// (NumPy broadcasting). Maps each flat output position to the corresponding condition element.
static void GenCondBroadcast(NNaclFp32Serializer *code, const std::vector<int> &cond_shape,
                             const std::vector<int> &out_shape, const std::string &cond_raw, int output_num) {
  int rank = static_cast<int>(out_shape.size());
  int cond_rank = static_cast<int>(cond_shape.size());

  // Pad cond_shape to match output rank (align to the right)
  std::vector<int> padded_cond(rank, 1);
  int offset = rank - cond_rank;
  for (int i = 0; i < cond_rank; i++) {
    padded_cond[offset + i] = cond_shape[i];
  }

  // Compute condition strides (right-to-left)
  std::vector<int> cond_strides(rank, 1);
  for (int d = rank - 2; d >= 0; d--) {
    cond_strides[d] = cond_strides[d + 1] * padded_cond[d + 1];
  }

  // Generate inline: for each output position, map to condition index
  (*code) << "    for (int _bi = 0; _bi < " << output_num << "; _bi++) {\n";
  (*code) << "      int _rem = _bi;\n";
  (*code) << "      int _ci = 0;\n";
  for (int d = rank - 1; d >= 0; d--) {
    if (padded_cond[d] != 1) {
      (*code) << "      _ci += (_rem % " << out_shape[d] << ") * " << cond_strides[d] << ";\n";
    }
    (*code) << "      _rem /= " << out_shape[d] << ";\n";
  }
  (*code) << "      cond_bc[_bi] = ((const bool *)" << cond_raw << ")[_ci];\n";
  (*code) << "    }\n";
}

// Generate multi-directional broadcast fill for a data buffer (float or int8).
// Reuses the same NumPy broadcast pattern as GenCondBroadcast but with a configurable
// destination name and source cast type.
struct DataBroadcastParam {
  std::vector<int> src_shape;
  std::vector<int> out_shape;
  std::string src_addr;
  std::string dst_name;
  std::string cast_type;
  int output_num;
};

static void GenDataBroadcast(NNaclFp32Serializer *code, const DataBroadcastParam &param) {
  const auto &src_shape = param.src_shape;
  const auto &out_shape = param.out_shape;
  int rank = static_cast<int>(out_shape.size());
  int src_rank = static_cast<int>(src_shape.size());
  if (src_rank > rank) {
    return;
  }

  // Pad src_shape to match output rank (align to the right)
  std::vector<int> padded_src(rank, 1);
  int offset = rank - src_rank;
  for (int i = 0; i < src_rank; i++) {
    padded_src[offset + i] = src_shape[i];
  }

  // Compute src strides (right-to-left)
  std::vector<int> src_strides(rank, 1);
  for (int d = rank - 2; d >= 0; d--) {
    src_strides[d] = src_strides[d + 1] * padded_src[d + 1];
  }

  // Generate inline: for each output position, map to source index
  (*code) << "    for (int _bi = 0; _bi < " << param.output_num << "; _bi++) {\n";
  (*code) << "      int _rem = _bi;\n";
  (*code) << "      int _si = 0;\n";
  for (int d = rank - 1; d >= 0; d--) {
    if (padded_src[d] != 1) {
      (*code) << "      _si += (_rem % " << out_shape[d] << ") * " << src_strides[d] << ";\n";
    }
    (*code) << "      _rem /= " << out_shape[d] << ";\n";
  }
  (*code) << "      " << param.dst_name << "[_bi] = ((" << param.cast_type << " *)" << param.src_addr << ")[_si];\n";
  (*code) << "    }\n";
}

int WhereFP32Coder::DoCode(CoderContext *const context) {
  Tensor *condition = input_tensors_.at(0);
  Tensor *x = input_tensors_.at(1);
  Tensor *y = input_tensors_.at(2);
  Tensor *output = output_tensors_.at(0);
  MS_CHECK_PTR(condition);
  MS_CHECK_PTR(x);
  MS_CHECK_PTR(y);
  MS_CHECK_PTR(output);

  int condition_num = condition->ElementsNum();
  int x_num = x->ElementsNum();
  int y_num = y->ElementsNum();
  int output_num = output->ElementsNum();
  int max_num = condition_num > x_num ? condition_num : (x_num > y_num ? x_num : y_num);

  bool need_broadcast = (condition_num != output_num || x_num != output_num || y_num != output_num);

  // Broadcast validation: each dimension either equals output, equals 1, or is
  // padded to match (NumPy-style). All three inputs (condition, x, y) support
  // multi-directional broadcast via buffer fill.
  if (need_broadcast && condition_num != output_num) {
    auto cond_shape = condition->shape();
    auto out_shape = output->shape();
    int c_rank = static_cast<int>(cond_shape.size());
    int o_rank = static_cast<int>(out_shape.size());
    MS_CHECK_TRUE_RET(c_rank <= o_rank, RET_ERROR);
    int rank_diff = o_rank - c_rank;
    // Validate: each condition dim is either 1 or matches the corresponding output dim
    for (int d = c_rank - 1; d >= 0; d--) {
      int c_dim = cond_shape[d];
      int o_dim = out_shape[d + rank_diff];
      if (c_dim != 1 && c_dim != o_dim) {
        MS_LOG(ERROR) << "Where broadcast: cond dim[" << d << "]=" << c_dim << ", output dim[" << (d + rank_diff)
                      << "]=" << o_dim;
        return RET_ERROR;
      }
    }
  }

  // Max safe VLA size — beyond this use heap
  constexpr int kMaxVlaElements = 4096;

  // Distinguish scalar broadcast (handled by inner function) from
  // multi-dimensional broadcast (needs explicit buffer fill).
  bool need_cond_multi_bc = (condition_num != output_num && condition_num != 1);
  bool need_x_multi_bc = (x_num != output_num && x_num != 1);
  bool need_y_multi_bc = (y_num != output_num && y_num != 1);
  if (need_x_multi_bc) {
    MS_CHECK_TRUE_RET(x->shape().size() <= output->shape().size(), RET_ERROR);
  }
  if (need_y_multi_bc) {
    MS_CHECK_TRUE_RET(y->shape().size() <= output->shape().size(), RET_ERROR);
  }
  bool need_multi_bc = need_cond_multi_bc || need_x_multi_bc || need_y_multi_bc;

  if (data_type_ == kNumberTypeInt8) {
    Collect(context,
            {
              "nnacl_c/int8/where_int8.h",
              "nnacl_c/kernel/where.h",
            },
            {
              "where_int8.c",
            });
    NNaclFp32Serializer code;
    std::string cond_addr = "(const bool *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(condition, true);
    std::string x_addr = "(const int8_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(x, true);
    std::string y_addr = "(const int8_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(y, true);
    std::string out_addr = "(int8_t *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(output, true);

    // Validate quant params (x, y and output each carry their own scale/zp)
    if (x->quant_params().empty() || y->quant_params().empty() || output->quant_params().empty()) {
      MS_LOG(ERROR) << "Where int8: quant params missing for input or output";
      return RET_ERROR;
    }
    float in_scale = static_cast<float>(x->quant_params().front().scale);
    int in_zp = x->quant_params().front().zeroPoint;
    float y_scale = static_cast<float>(y->quant_params().front().scale);
    int y_zp = y->quant_params().front().zeroPoint;
    float out_scale = static_cast<float>(output->quant_params().front().scale);
    int out_zp = output->quant_params().front().zeroPoint;

    code << "  {\n";
    code << "    struct WhereQuantArg where_quant_arg_;\n";
    code << "    where_quant_arg_.in_args_.scale_ = " << in_scale << "f;\n";
    code << "    where_quant_arg_.in_args_.zp_ = " << in_zp << ";\n";
    code << "    where_quant_arg_.y_args_.scale_ = " << y_scale << "f;\n";
    code << "    where_quant_arg_.y_args_.zp_ = " << y_zp << ";\n";
    code << "    where_quant_arg_.out_args_.scale_ = " << out_scale << "f;\n";
    code << "    where_quant_arg_.out_args_.zp_ = " << out_zp << ";\n";
    if (need_multi_bc) {
      int total_vla = 0;
      if (need_cond_multi_bc) total_vla += output_num;
      if (need_x_multi_bc) total_vla += output_num;
      if (need_y_multi_bc) total_vla += output_num;
      bool use_heap = (total_vla > kMaxVlaElements);

      // Declare broadcast buffers
      if (need_cond_multi_bc) {
        if (use_heap) {
          code << "    bool *cond_bc = (bool *)malloc(" << output_num << " * sizeof(bool));\n";
          code << "    if (cond_bc == NULL) {\n";
          code << "      return RET_ERROR;\n";
          code << "    }\n";
        } else {
          code << "    bool cond_bc[" << output_num << "];\n";
        }
      }
      if (need_x_multi_bc) {
        if (use_heap) {
          code << "    int8_t *x_bc = (int8_t *)malloc(" << output_num << " * sizeof(int8_t));\n";
          code << "    if (x_bc == NULL) {\n";
          code << "      return RET_ERROR;\n";
          code << "    }\n";
        } else {
          code << "    int8_t x_bc[" << output_num << "];\n";
        }
      }
      if (need_y_multi_bc) {
        if (use_heap) {
          code << "    int8_t *y_bc = (int8_t *)malloc(" << output_num << " * sizeof(int8_t));\n";
          code << "    if (y_bc == NULL) {\n";
          code << "      return RET_ERROR;\n";
          code << "    }\n";
        } else {
          code << "    int8_t y_bc[" << output_num << "];\n";
        }
      }

      // Fill broadcast buffers
      if (need_cond_multi_bc) {
        GenCondBroadcast(&code, condition->shape(), output->shape(),
                         MemoryAllocator::GetInstance()->GetRuntimeAddr(condition, true), output_num);
      }
      if (need_x_multi_bc) {
        GenDataBroadcast(&code, {x->shape(), output->shape(), MemoryAllocator::GetInstance()->GetRuntimeAddr(x, true),
                                 "x_bc", "const int8_t", output_num});
      }
      if (need_y_multi_bc) {
        GenDataBroadcast(&code, {y->shape(), output->shape(), MemoryAllocator::GetInstance()->GetRuntimeAddr(y, true),
                                 "y_bc", "const int8_t", output_num});
      }

      // Build pointers to broadcast buffers or original data
      std::string cond_ptr = need_cond_multi_bc ? "(const bool *)cond_bc" : cond_addr;
      std::string x_ptr = need_x_multi_bc ? "(const int8_t *)x_bc" : x_addr;
      std::string y_ptr = need_y_multi_bc ? "(const int8_t *)y_bc" : y_addr;

      GenWhereArgs(&code, {output_num, output_num, output_num, output_num, cond_ptr});
      code << "    where_args_.quant_arg_ = (void *)&where_quant_arg_;\n";
      code << "    WhereWithTripleInputsInt8(" << x_ptr << ", " << y_ptr << ", " << out_addr
           << ", &where_args_, 0, 1, &where_quant_arg_);\n";

      // Free heap allocations
      if (use_heap) {
        if (need_cond_multi_bc) code << "    free(cond_bc);\n";
        if (need_x_multi_bc) code << "    free(x_bc);\n";
        if (need_y_multi_bc) code << "    free(y_bc);\n";
      }
    } else {
      // Scalar-only broadcast (num==1) or no broadcast — inner function handles it
      GenWhereArgs(&code, {condition_num, x_num, y_num, max_num, cond_addr});
      code << "    where_args_.quant_arg_ = (void *)&where_quant_arg_;\n";
      code << "    WhereWithTripleInputsInt8(" << x_addr << ", " << y_addr << ", " << out_addr
           << ", &where_args_, 0, 1, &where_quant_arg_);\n";
    }
    code << "  }\n";
    context->AppendCode(code.str());
  } else {
    Collect(context,
            {
              "nnacl_c/fp32/where_fp32.h",
              "nnacl_c/kernel/where.h",
            },
            {
              "where_fp32.c",
            });
    NNaclFp32Serializer code;
    std::string cond_addr = "(const bool *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(condition, true);
    std::string x_addr = "(const float *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(x, true);
    std::string y_addr = "(const float *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(y, true);
    std::string out_addr = "(float *)" + MemoryAllocator::GetInstance()->GetRuntimeAddr(output, true);

    code << "  {\n";
    if (need_multi_bc) {
      int total_vla = 0;
      if (need_cond_multi_bc) total_vla += output_num;
      if (need_x_multi_bc) total_vla += output_num;
      if (need_y_multi_bc) total_vla += output_num;
      bool use_heap = (total_vla > kMaxVlaElements);

      // Declare broadcast buffers
      if (need_cond_multi_bc) {
        if (use_heap) {
          code << "    bool *cond_bc = (bool *)malloc(" << output_num << " * sizeof(bool));\n";
          code << "    if (cond_bc == NULL) {\n";
          code << "      return RET_ERROR;\n";
          code << "    }\n";
        } else {
          code << "    bool cond_bc[" << output_num << "];\n";
        }
      }
      if (need_x_multi_bc) {
        if (use_heap) {
          code << "    float *x_bc = (float *)malloc(" << output_num << " * sizeof(float));\n";
          code << "    if (x_bc == NULL) {\n";
          code << "      return RET_ERROR;\n";
          code << "    }\n";
        } else {
          code << "    float x_bc[" << output_num << "];\n";
        }
      }
      if (need_y_multi_bc) {
        if (use_heap) {
          code << "    float *y_bc = (float *)malloc(" << output_num << " * sizeof(float));\n";
          code << "    if (y_bc == NULL) {\n";
          code << "      return RET_ERROR;\n";
          code << "    }\n";
        } else {
          code << "    float y_bc[" << output_num << "];\n";
        }
      }

      // Fill broadcast buffers
      if (need_cond_multi_bc) {
        GenCondBroadcast(&code, condition->shape(), output->shape(),
                         MemoryAllocator::GetInstance()->GetRuntimeAddr(condition, true), output_num);
      }
      if (need_x_multi_bc) {
        GenDataBroadcast(&code, {x->shape(), output->shape(), MemoryAllocator::GetInstance()->GetRuntimeAddr(x, true),
                                 "x_bc", "const float", output_num});
      }
      if (need_y_multi_bc) {
        GenDataBroadcast(&code, {y->shape(), output->shape(), MemoryAllocator::GetInstance()->GetRuntimeAddr(y, true),
                                 "y_bc", "const float", output_num});
      }

      // Build pointers to broadcast buffers or original data
      std::string cond_ptr = need_cond_multi_bc ? "(const bool *)cond_bc" : cond_addr;
      std::string x_ptr = need_x_multi_bc ? "x_bc" : x_addr;
      std::string y_ptr = need_y_multi_bc ? "y_bc" : y_addr;

      GenWhereArgs(&code, {output_num, output_num, output_num, output_num, cond_ptr});
      code << "    WhereWithTripleInputs(" << x_ptr << ", " << y_ptr << ", " << out_addr << ", &where_args_, 0, 1);\n";

      // Free heap allocations
      if (use_heap) {
        if (need_cond_multi_bc) code << "    free(cond_bc);\n";
        if (need_x_multi_bc) code << "    free(x_bc);\n";
        if (need_y_multi_bc) code << "    free(y_bc);\n";
      }
    } else {
      // Scalar-only broadcast (num==1) or no broadcast — inner function handles it
      GenWhereArgs(&code, {condition_num, x_num, y_num, max_num, cond_addr});
      code << "    WhereWithTripleInputs(" << x_addr << ", " << y_addr << ", " << out_addr
           << ", &where_args_, 0, 1);\n";
    }
    code << "  }\n";
    context->AppendCode(code.str());
  }
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeBool, PrimitiveType_Where, CPUOpCoderCreator<WhereFP32Coder>)
}  // namespace mindspore::lite::micro::nnacl
