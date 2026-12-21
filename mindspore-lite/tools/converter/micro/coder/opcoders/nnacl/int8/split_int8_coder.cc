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

#include "coder/opcoders/nnacl/int8/split_int8_coder.h"
#include <cmath>
#include <iterator>
#include <limits>
#include "nnacl_c/int8/split_int8.h"
#include "coder/opcoders/file_collector.h"
#include "coder/log.h"
#include "coder/opcoders/parallel.h"
#include "coder/opcoders/serializers/nnacl_serializer/nnacl_int8_serializer.h"
#include "src/litert/kernel/cpu/base/split_base.h"

using mindspore::schema::PrimitiveType_Split;

namespace mindspore::lite::micro::nnacl {
namespace {
int GetSplitQuantArg(const Tensor *tensor, QuantArg *arg) {
  MS_CHECK_PTR(tensor);
  const auto params = tensor->quant_params();
  MS_CHECK_TRUE_MSG(!params.empty(), RET_ERROR, "Missing INT8 Split quantization");
  const float scale = static_cast<float>(params.front().scale);
  MS_CHECK_TRUE_MSG(std::isfinite(scale) && scale > 0, RET_ERROR, "Invalid INT8 Split scale");
  arg->scale_ = scale;
  arg->zp_ = params.front().zeroPoint;
  return RET_OK;
}
}  // namespace

int SplitInt8Coder::Prepare(CoderContext *const context) {
  MS_CHECK_PTR(input_tensor_);
  auto *param = reinterpret_cast<SplitParameter *>(parameter_);
  MS_CHECK_PTR(param);
  MS_CHECK_PTR(param->split_sizes_);
  auto &quant = param->quant_arg_;
  MS_CHECK_TRUE_MSG(param->num_split_ > 0 && static_cast<size_t>(param->num_split_) == output_tensors_.size(),
                    RET_ERROR, "INT8 Split output count does not match num_split");
  MS_CHECK_TRUE_MSG(output_tensors_.size() <= std::size(quant.out_args_), RET_ERROR, "Too many INT8 Split outputs");
  MS_CHECK_RET_CODE(kernel::SplitBaseCPUKernel::CheckAndInitSplitParam(*input_tensor_, param),
                    "CheckAndInitSplitParam failed");
  MS_CHECK_RET_CODE(GetSplitQuantArg(input_tensor_, &quant.in_args_), "Invalid INT8 Split input quantization");
  for (size_t i = 0; i < output_tensors_.size(); ++i) {
    MS_CHECK_RET_CODE(GetSplitQuantArg(output_tensors_[i], &quant.out_args_[i]), "Invalid INT8 Split output");
  }
  quant.output_activation_min_ = std::numeric_limits<int8_t>::min();
  quant.output_activation_max_ = std::numeric_limits<int8_t>::max();
  return RET_OK;
}

int SplitInt8Coder::DoCode(CoderContext *const context) {
  Collect(context, {"nnacl_c/int8/split_int8.h"}, {"split_int8.c"});
  auto param = reinterpret_cast<SplitParameter *>(parameter_);
  MS_CHECK_FALSE(INT_MUL_OVERFLOW(param->split_count_, param->num_split_), RET_ERROR);
  int num_unit = param->split_count_ * param->num_split_;

  NNaclInt8Serializer code;
  code << "    void *output_ptrs[" << output_tensors_.size() << "] = {";
  for (int i = 0; i < param->num_split_; i++) {
    code << allocator_->GetRuntimeAddr(output_tensors_.at(i)) << ",";
  }
  code << "};\n";
  code << "    int input_dim[" << input_tensor_->shape().size() << "] = {";
  for (auto &dim : input_tensor_->shape()) {
    code << dim << ",";
  }
  code << "};\n";
  code << "    int split_sizes[" << param->num_split_ << "] = {";
  for (int i = 0; i < param->num_split_; i++) {
    code << param->split_sizes_[i] << ",";
  }
  code << "};\n";
  code.CodeStruct("split_param", *param);
  code.CodeFunction("Int8DoSplit", input_tensor_, "(void *)output_ptrs", "input_dim", "0", num_unit, "&split_param");
  context->AppendCode(code.str());
  return RET_OK;
}

REG_OPERATOR_CODER(kAllTargets, kNumberTypeInt8, PrimitiveType_Split, CPUOpCoderCreator<SplitInt8Coder>)
}  // namespace mindspore::lite::micro::nnacl
