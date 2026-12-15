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

#include "src/litert/kernel/dsp/kernel/full_connection.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "armc/include/operator.h"
#include "schema/inner/model_generated.h"
#include "src/litert/kernel/cpu/nnacl_c/matmul_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_FullConnection;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kWeightIdx = 1;
constexpr size_t kBiasIdx = 2;
constexpr size_t kOutputIdx = 0;
// The activations and the weight are always there; the bias joins them when the
// layer was built with one.
constexpr size_t kMinInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kMaxInputTensorCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
// The operands every dense layer has, whatever it was built with.
constexpr size_t kRequiredTensorCount = kMinInputTensorCount + kOutputTensorCount;
// The weight is a matrix, and the device is told its two counts rather than its
// shape.
constexpr size_t kWeightRank = 2;
// The codes the device reads for the function it applies on the way out.
constexpr int kActNone = 0;
constexpr int kActRelu = 1;
constexpr int kActRelu6 = 2;
// Whether the bias is one value per output column, or a whole matrix of them.
constexpr int kBiasIsMatrix = 0;
constexpr int kBiasIsColumnVector = 1;
// The row count the device holds in an int, which is what it counts with.
constexpr int64_t kMaxCount = std::numeric_limits<int>::max();

bool IsSupportedFullConnectionDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8) {
    return true;
  }
#endif
  return false;
}

const MatMulParameter *AsMatMulParameter(const OpParameter *parameter) {
  return reinterpret_cast<const MatMulParameter *>(parameter);
}

// The product of the axes from `from` to the end of the shape.
int64_t TrailingCount(const std::vector<int> &shape, size_t from) {
  return std::accumulate(shape.begin() + static_cast<std::ptrdiff_t>(from), shape.end(), static_cast<int64_t>(1),
                         [](int64_t so_far, int axis) { return so_far * static_cast<int64_t>(axis); });
}
}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1,
// and DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes
// are final rather than trusted from creation.
int FullConnectionDSPKernel::Prepare() { return CheckSpecs(); }

int FullConnectionDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "FullConnection kernel parameter is null.";
    return RET_ERROR;
  }
  const auto *param = AsMatMulParameter(op_parameter_);
  const auto expected = param->has_bias_ ? kMaxInputTensorCount : kMinInputTensorCount;
  if (in_tensors_.size() != expected) {
    MS_LOG(ERROR) << "FullConnection expects " << expected << " inputs, got " << in_tensors_.size()
                  << "; a bias operand belongs to a layer built with one.";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "FullConnection expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kRequiredTensorCount> tensors = {in_tensors_[kInputIdx], in_tensors_[kWeightIdx],
                                                                    out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "FullConnection tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  if (expected > kMinInputTensorCount && in_tensors_[kBiasIdx] == nullptr) {
    MS_LOG(ERROR) << "FullConnection bias tensor is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedFullConnectionDtype(data_type)) {
    MS_LOG(ERROR) << "FullConnection unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device is told one dtype and reads all of the operands with it, so the
  // weight and the bias have to arrive in the width the activations are in. A
  // layer whose bias was kept at full width is served by the CPU instead.
  const std::array<const lite::Tensor *, kMaxInputTensorCount> operands = {
    in_tensors_[kInputIdx], in_tensors_[kWeightIdx],
    (expected > kMinInputTensorCount) ? in_tensors_[kBiasIdx] : nullptr};
  const auto other_width = std::find_if(operands.begin() + 1, operands.end(), [data_type](const lite::Tensor *tensor) {
    return tensor != nullptr && tensor->data_type() != data_type;
  });
  if (other_width != operands.end()) {
    MS_LOG(ERROR) << "FullConnection operand " << static_cast<size_t>(other_width - operands.begin()) << " is dtype "
                  << static_cast<int>((*other_width)->data_type()) << " against the activation dtype "
                  << static_cast<int>(data_type) << "; the device reads every operand as one type.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "FullConnection output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type)
                  << "; the device writes the sums in the width it read them with.";
    return RET_ERROR;
  }
  return RET_OK;
}

int FullConnectionDSPKernel::ResolveGeometry(int *rows, int *columns, int *depth) const {
  if (rows == nullptr || columns == nullptr || depth == nullptr) {
    MS_LOG(ERROR) << "FullConnection geometry output is null.";
    return RET_ERROR;
  }
  const auto *param = AsMatMulParameter(op_parameter_);
  const auto &weight_shape = in_tensors_[kWeightIdx]->shape();
  if (weight_shape.size() != kWeightRank) {
    MS_LOG(ERROR) << "FullConnection weight has rank " << weight_shape.size() << "; a dense layer carries a matrix.";
    return RET_ERROR;
  }
  // The layer multiplies by the transpose of the weight it is given, so the two
  // counts of that matrix are read the other way round.
  const int weight_rows = weight_shape[0];
  const int weight_columns = weight_shape[1];
  auto given_columns = weight_rows;
  auto given_depth = weight_columns;
  if (param->b_transpose_ == 0) {
    given_columns = weight_columns;
    given_depth = weight_rows;
  }
  if (given_columns <= 0 || given_depth <= 0) {
    MS_LOG(ERROR) << "FullConnection weight holds " << given_columns << " outputs of " << given_depth
                  << " inputs each.";
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  if (in_shape.empty()) {
    MS_LOG(ERROR) << "FullConnection input has no axes to read rows from.";
    return RET_ERROR;
  }
  // The axes that make up one input vector: the last one for a plain layer, and
  // everything from the axis the layer was told to fold on.
  size_t fold_from = in_shape.size() - 1;
  if (param->use_axis_) {
    if (param->axis_ < 1 || static_cast<size_t>(param->axis_) > in_shape.size()) {
      MS_LOG(ERROR) << "FullConnection folds at axis " << param->axis_ << " of an input with " << in_shape.size()
                    << " axes.";
      return RET_ERROR;
    }
    fold_from = static_cast<size_t>(param->axis_);
  }
  if (TrailingCount(in_shape, fold_from) != static_cast<int64_t>(given_depth)) {
    MS_LOG(ERROR) << "FullConnection input offers " << TrailingCount(in_shape, fold_from) << " values per row against "
                  << "the " << given_depth << " the weight takes.";
    return RET_ERROR;
  }
  const auto in_elements = in_tensors_[kInputIdx]->ElementsNum();
  if (in_elements <= 0) {
    MS_LOG(ERROR) << "FullConnection input holds " << in_elements << " elements.";
    return RET_ERROR;
  }
  const auto folded_rows = in_elements / static_cast<int64_t>(given_depth);
  if (folded_rows > kMaxCount) {
    MS_LOG(ERROR) << "FullConnection folds " << in_elements << " elements into " << folded_rows
                  << " rows, past what the device counts in an int.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->ElementsNum() != folded_rows * static_cast<int64_t>(given_columns)) {
    MS_LOG(ERROR) << "FullConnection output holds " << out_tensors_[kOutputIdx]->ElementsNum()
                  << " elements against the " << folded_rows << " rows of " << given_columns << " the operands give.";
    return RET_ERROR;
  }
  *rows = static_cast<int>(folded_rows);
  *columns = given_columns;
  *depth = given_depth;
  return RET_OK;
}

// The bias is read by the output column it belongs to, or by the position it stands under when it is a whole
// matrix. A tensor of another length would be walked past its end, so the count is settled here, where a
// refusal still leaves the operator to the CPU instead of failing the run.
int FullConnectionDSPKernel::CheckBias(int rows, int columns) const {
  const auto *param = AsMatMulParameter(op_parameter_);
  if (!param->has_bias_) {
    return RET_OK;
  }
  const auto *bias = in_tensors_[kBiasIdx];
  if (bias == nullptr) {
    MS_LOG(ERROR) << "FullConnection bias tensor is null.";
    return RET_ERROR;
  }
  const auto values = bias->ElementsNum();
  if (values == static_cast<int64_t>(columns) || values == static_cast<int64_t>(rows) * static_cast<int64_t>(columns)) {
    return RET_OK;
  }
  MS_LOG(ERROR) << "FullConnection bias carries " << values << " values for a layer of " << rows << " rows and "
                << columns << " outputs.";
  return RET_ERROR;
}

int FullConnectionDSPKernel::ResolveBias(int rows, int columns, uint64_t *bias_ptr, int *broadcast) const {
  if (bias_ptr == nullptr || broadcast == nullptr) {
    MS_LOG(ERROR) << "FullConnection bias output is null.";
    return RET_ERROR;
  }
  *bias_ptr = 0;
  *broadcast = kBiasIsMatrix;
  const auto *param = AsMatMulParameter(op_parameter_);
  if (!param->has_bias_) {
    return RET_OK;
  }
  const auto *bias = in_tensors_[kBiasIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "FullConnectionDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (bias->data() == nullptr) {
    MS_LOG(ERROR) << "FullConnectionDSPKernel bias data is null.";
    return RET_ERROR;
  }
  *bias_ptr = allocator->GetDeviceMemPtr(bias->data());
  if (*bias_ptr == 0) {
    MS_LOG(ERROR) << "FullConnectionDSPKernel bias device pointer is null.";
    return RET_ERROR;
  }
  // The device reaches a bias of one vector by the output column it belongs to,
  // and a bias of a whole matrix by the element it stands under. Anything else
  // is not a bias this layer can be given.
  const auto values = bias->ElementsNum();
  if (values == static_cast<int64_t>(columns)) {
    *broadcast = kBiasIsColumnVector;
    return RET_OK;
  }
  if (values == static_cast<int64_t>(rows) * static_cast<int64_t>(columns)) {
    *broadcast = kBiasIsMatrix;
    return RET_OK;
  }
  MS_LOG(ERROR) << "FullConnection bias carries " << values << " values for a layer of " << rows << " rows and "
                << columns << " outputs.";
  return RET_ERROR;
}

int FullConnectionDSPKernel::ResolveActCode(int *code) const {
  if (code == nullptr) {
    MS_LOG(ERROR) << "FullConnection activation output is null.";
    return RET_ERROR;
  }
  const auto *param = AsMatMulParameter(op_parameter_);
  switch (param->act_type_) {
    case ActType_No:
      *code = kActNone;
      break;
    case ActType_Relu:
      *code = kActRelu;
      break;
    case ActType_Relu6:
      *code = kActRelu6;
      break;
    default:
      MS_LOG(ERROR) << "FullConnection carries activation " << param->act_type_
                    << ", which is not one the device applies to a dense layer.";
      return RET_ERROR;
  }
  return RET_OK;
}

int FullConnectionDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  int rows = 0;
  int columns = 0;
  int depth = 0;
  if (ResolveGeometry(&rows, &columns, &depth) != RET_OK) {
    return RET_ERROR;
  }
  if (CheckBias(rows, columns) != RET_OK) {
    return RET_ERROR;
  }
  int act_code = 0;
  return ResolveActCode(&act_code);
}

int FullConnectionDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated: the counts read
  // below are only safe once CheckSpecs has agreed what the operands are.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  int rows = 0;
  int columns = 0;
  int depth = 0;
  if (ResolveGeometry(&rows, &columns, &depth) != RET_OK) {
    return RET_ERROR;
  }
  int act_code = 0;
  if (ResolveActCode(&act_code) != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "FullConnectionDSPKernel allocator is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *weight = in_tensors_[kWeightIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (input->data() == nullptr || weight->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "FullConnectionDSPKernel input, weight or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t weight_ptr = allocator->GetDeviceMemPtr(weight->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || weight_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "FullConnectionDSPKernel device pointer for "
                  << (input_ptr == 0 ? "input" : (weight_ptr == 0 ? "weight" : "output")) << " is null.";
    return RET_ERROR;
  }
  uint64_t bias_ptr = 0;
  int broadcast = kBiasIsMatrix;
  if (ResolveBias(rows, columns, &bias_ptr, &broadcast) != RET_OK) {
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto *param = AsMatMulParameter(op_parameter_);
  const int ret = full_connection_func(input_ptr, weight_ptr, output_ptr, bias_ptr, rows, columns, depth,
                                       param->a_transpose_ == 0 ? 0 : 1, param->b_transpose_ == 0 ? 0 : 1, broadcast,
                                       act_code, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "FullConnectionDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ", rows=" << rows
                  << ", columns=" << columns << ", depth=" << depth << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_FullConnection, DSPKernelCreator<FullConnectionDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_FullConnection, DSPKernelCreator<FullConnectionDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_FullConnection, DSPKernelCreator<FullConnectionDSPKernel>)
#endif
}  // namespace mindspore::kernel
