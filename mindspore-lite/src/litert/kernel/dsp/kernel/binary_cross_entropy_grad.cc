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

#include "src/litert/kernel/dsp/kernel/binary_cross_entropy_grad.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "nnacl_c/fp32_grad/binary_cross_entropy_grad.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BinaryCrossEntropyGrad;

namespace mindspore::kernel {
namespace {
constexpr size_t kPredictionsIdx = 0;
constexpr size_t kLabelsIdx = 1;
constexpr size_t kDlossIdx = 2;
constexpr size_t kWeightIdx = 3;
constexpr size_t kDxIdx = 0;
// Where each buffer sits in the array Run assembles. The graph indices above say which tensor a value comes
// from; these say which argument of the library call it belongs to, and the call does not name them in the
// order the graph holds them.
constexpr size_t kSlotPredictions = 0;
constexpr size_t kSlotLabels = 1;
constexpr size_t kSlotDloss = 2;
constexpr size_t kSlotWeight = 3;
constexpr size_t kSlotDx = 4;
// The CPU kernel of this operator takes three inputs and a fourth when a weight was given to the forward pass.
constexpr size_t kMinInputCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kMaxInputCount = INPUT_TENSOR_SIZE_4;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kMaxTensorCount = kMaxInputCount + kOutputTensorCount;
// Reduction codes the SDK expects are the numbers Lite's own ReductionType carries: Sum is 0, Mean is 1 and
// None is 2, so the parameter travels unchanged and only its range needs checking.
constexpr int kReductionSum = Reduction_Sum;
constexpr int kReductionNone = Reduction_None;
constexpr int64_t kReducedGradientElements = 1;
constexpr int kWeightAbsent = 0;
constexpr int kWeightPresent = 1;
const char *const kTensorNames[kMaxTensorCount] = {"predictions", "labels", "dloss", "weight", "dx"};

bool IsSupportedBceGradDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
  // No FT78 branch on purpose: the FT78 library takes this gradient in float32 alone, which the block above
  // already covers -- its operator_config.yaml entry lists no width the common one does not.
  return false;
}

bool IsReductionAccepted(int reduction) { return reduction >= kReductionSum && reduction <= kReductionNone; }
}  // namespace

std::vector<const lite::Tensor *> BinaryCrossEntropyGradDSPKernel::Operands() const {
  const bool has_weight = in_tensors_.size() == kMaxInputCount;
  // Without a weight the predictions tensor stands in for the absent one, so the walk below only ever looks at
  // buffers that exist and the checks it makes on them stay uniform.
  return {in_tensors_[kPredictionsIdx], in_tensors_[kLabelsIdx], in_tensors_[kDlossIdx],
          has_weight ? in_tensors_[kWeightIdx] : in_tensors_[kPredictionsIdx], out_tensors_[kDxIdx]};
}

int BinaryCrossEntropyGradDSPKernel::CheckTensors() const {
  if (in_tensors_.size() < kMinInputCount || in_tensors_.size() > kMaxInputCount) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad expects " << kMinInputCount << " or " << kMaxInputCount
                  << " inputs (predictions, labels, the gradient of the loss and an optional weight), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad expects " << kOutputTensorCount << " output, got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  const auto operands = Operands();
  const auto missing =
    std::find_if(operands.begin(), operands.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != operands.end()) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad " << kTensorNames[static_cast<size_t>(missing - operands.begin())]
                  << " is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int BinaryCrossEntropyGradDSPKernel::CheckWidths(const std::vector<const lite::Tensor *> &operands) const {
  const auto data_type = operands[kSlotPredictions]->data_type();
  if (!IsSupportedBceGradDtype(data_type)) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad unsupported predictions dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // One dtype is handed to the device for every buffer it touches, and it reads each of them in that width.
  const auto mismatched = std::find_if(operands.begin(), operands.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (mismatched != operands.end()) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad " << kTensorNames[static_cast<size_t>(mismatched - operands.begin())]
                  << " has dtype " << static_cast<int>((*mismatched)->data_type()) << " against the predictions dtype "
                  << static_cast<int>(data_type) << "; the device reads them all as one type.";
    return RET_ERROR;
  }
  return RET_OK;
}

int BinaryCrossEntropyGradDSPKernel::CheckLayout(const std::vector<const lite::Tensor *> &operands) const {
  const auto *param = reinterpret_cast<const BinaryCrossEntropyGradParameter *>(op_parameter_);
  const int reduction = param->reduction;
  if (!IsReductionAccepted(reduction)) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad unsupported reduction: " << reduction << ".";
    return RET_ERROR;
  }
  const bool has_weight = in_tensors_.size() == kMaxInputCount;
  // Predictions, labels and the optional weight are read element by element beside one another, and the gradient
  // comes back over the predictions layout.
  const auto &predictions_shape = operands[kSlotPredictions]->shape();
  const auto off_shape = [&predictions_shape](const lite::Tensor *tensor) {
    return tensor->shape() != predictions_shape;
  };
  if (off_shape(operands[kSlotLabels]) || off_shape(operands[kSlotDx]) ||
      (has_weight && off_shape(operands[kSlotWeight]))) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad operands do not all hold " << predictions_shape.size()
                  << " ranks of the predictions shape; the gradient is taken element by element.";
    return RET_ERROR;
  }
  // ElementsNum answers in int64 while the count travels as an unsigned long long, so the bound below is
  // one being set rather than a type being respected: the device is not asked to walk past an int.
  const auto elems = operands[kSlotPredictions]->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad invalid length: " << elems << ".";
    return RET_ERROR;
  }
  // An unreduced loss leaves one gradient per prediction and the device reads all of them; a reduced one is a
  // single value the device reads once and applies to the whole gradient. Further values beside those are
  // never looked at, so the extent reached is what this check is about.
  const int64_t read_dloss = reduction == kReductionNone ? elems : kReducedGradientElements;
  if (operands[kSlotDloss]->ElementsNum() < read_dloss) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad dloss holds " << operands[kSlotDloss]->ElementsNum()
                  << " values against the " << read_dloss << " reduction " << reduction << " reaches.";
    return RET_ERROR;
  }
  return RET_OK;
}

int BinaryCrossEntropyGradDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGrad kernel parameter is null.";
    return RET_ERROR;
  }
  auto ret = CheckTensors();
  if (ret != RET_OK) {
    return ret;
  }
  const auto operands = Operands();
  ret = CheckWidths(operands);
  if (ret != RET_OK) {
    return ret;
  }
  return CheckLayout(operands);
}

int BinaryCrossEntropyGradDSPKernel::CheckSpecs() { return CheckOperands(); }

int BinaryCrossEntropyGradDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and a resized graph may skip
  // Prepare, so the contract is settled again here before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const BinaryCrossEntropyGradParameter *>(op_parameter_);
  const bool has_weight = in_tensors_.size() == kMaxInputCount;

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGradDSPKernel allocator is null.";
    return RET_ERROR;
  }
  // The SDK takes the weight address whether or not there is one and only consults it once the flag says so;
  // the armc case for an absent weight hands it a buffer all the same, so the predictions stand in here rather
  // than a null, which keeps the argument what every accepted case has already been measured with.
  const std::array<const lite::Tensor *, kMaxTensorCount> tensors = {
    in_tensors_[kPredictionsIdx], in_tensors_[kLabelsIdx], in_tensors_[kDlossIdx],
    has_weight ? in_tensors_[kWeightIdx] : in_tensors_[kPredictionsIdx], out_tensors_[kDxIdx]};
  const auto without_data =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor->data() == nullptr; });
  if (without_data != tensors.end()) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGradDSPKernel "
                  << kTensorNames[static_cast<size_t>(without_data - tensors.begin())] << " has no data.";
    return RET_ERROR;
  }
  std::array<uint64_t, kMaxTensorCount> pointers = {};
  std::transform(tensors.begin(), tensors.end(), pointers.begin(),
                 [&allocator](const lite::Tensor *tensor) { return allocator->GetDeviceMemPtr(tensor->data()); });
  const auto unbacked = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (unbacked != pointers.end()) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGradDSPKernel device pointer "
                  << static_cast<size_t>(unbacked - pointers.begin()) << " is null.";
    return RET_ERROR;
  }

  const auto elems = in_tensors_[kPredictionsIdx]->ElementsNum();
  // armc takes the element count as `unsigned long long`, the same type as uint64_t on this target.
  const uint64_t length = static_cast<uint64_t>(elems);
  const int dtype = static_cast<int>(in_tensors_[kPredictionsIdx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  // The array above is laid out as the graph hands the buffers over -- predictions, labels, the gradient of the
  // loss, the weight, and the gradient out -- while the call names them in the order the library declares.
  // binary_cross_entropy_grad_func answers with the dsplib status codes; kSuccess is what its siblings check.
  const auto ret = binary_cross_entropy_grad_func(pointers[kSlotPredictions], pointers[kSlotLabels],
                                                  pointers[kSlotWeight], pointers[kSlotDloss], pointers[kSlotDx],
                                                  length, param->reduction, has_weight ? kWeightPresent : kWeightAbsent,
                                                  static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "BinaryCrossEntropyGradDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_BinaryCrossEntropyGrad,
           DSPKernelCreator<BinaryCrossEntropyGradDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16, the width FT78 has no gradient for here.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_BinaryCrossEntropyGrad,
           DSPKernelCreator<BinaryCrossEntropyGradDSPKernel>)
#endif
}  // namespace mindspore::kernel
