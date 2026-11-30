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

#include "src/litert/kernel/dsp/kernel/binary_cross_entropy.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "nnacl_c/fp32_grad/binary_cross_entropy.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BinaryCrossEntropy;

namespace mindspore::kernel {
namespace {
constexpr size_t kPredictionsIdx = 0;
constexpr size_t kLabelsIdx = 1;
constexpr size_t kWeightIdx = 2;
constexpr size_t kLossIdx = 0;
// Where each buffer sits in the array Run assembles: the graph indices above say which tensor a value comes
// from, these say which argument of the library call it belongs to.
constexpr size_t kSlotPredictions = 0;
constexpr size_t kSlotLabels = 1;
constexpr size_t kSlotWeight = 2;
constexpr size_t kSlotLoss = 3;
// The weight is optional: the CPU kernel of this operator takes two or three inputs and reads that count as the
// answer to whether a weight exists.
constexpr size_t kMinInputCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kMaxInputCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kMaxTensorCount = kMaxInputCount + kOutputTensorCount;
// The reduction travels to the device unchanged: armc's own case for this operator (tests/cases/
// test_binary_cross_entropy.c) defines BCE_REDUCE_SUM 0, BCE_REDUCE_MEAN 1 and BCE_REDUCE_NONE 2, the same
// order Lite's ReductionType carries. The assertions pin both ends of that agreement, so a renumbering on
// either side fails the build instead of writing the loss at an extent the reduction did not leave behind.
constexpr int kReductionSum = Reduction_Sum;
constexpr int kReductionMean = Reduction_Mean;
constexpr int kReductionNone = Reduction_None;
static_assert(kReductionSum == 0, "armc's binary_cross_entropy kernel reads reduction 0 as Sum.");
static_assert(kReductionMean == 1, "armc's binary_cross_entropy kernel reads reduction 1 as Mean.");
static_assert(kReductionNone == 2, "armc's binary_cross_entropy kernel reads reduction 2 as None.");
constexpr int64_t kLossElementsPerReduction = 1;
constexpr int kWeightAbsent = 0;
constexpr int kWeightPresent = 1;
const char *const kTensorNames[kMaxTensorCount] = {"predictions", "labels", "weight", "loss"};

bool IsSupportedBceDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  // FT78 raises 8-bit predictions where FT04 offers the half width instead. The width is the one its
  // operator_config.yaml entry lists beside float32, and the FT78 image carries both memory forms of the
  // kernel. Note what the 8-bit path means on the device, since the library's case spells it out: the
  // predictions are read as hundredths and the weight as tenths, with the labels staying 0 and 1, which is a
  // quantized arrangement of its own rather than the same arithmetic in a narrower cell.
  if (dtype == kNumberTypeInt8) {
    return true;
  }
#endif
  // FT78 holds no fp16 for this operator and FT04 no int8: the two blocks above are the whole of it.
  return false;
}

bool IsReductionAccepted(int reduction) { return reduction >= kReductionSum && reduction <= kReductionNone; }
}  // namespace

int BinaryCrossEntropyDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "BinaryCrossEntropy kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() < kMinInputCount || in_tensors_.size() > kMaxInputCount) {
    MS_LOG(ERROR) << "BinaryCrossEntropy expects " << kMinInputCount << " or " << kMaxInputCount
                  << " inputs (predictions, labels and an optional weight), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "BinaryCrossEntropy expects " << kOutputTensorCount << " output, got " << out_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  const bool has_weight = in_tensors_.size() == kMaxInputCount;
  // Without a weight the predictions tensor stands in for the absent one, so the walk below only ever looks at
  // buffers that exist and the checks it makes on them stay uniform.
  const std::array<lite::Tensor *, kMaxTensorCount> tensors = {
    in_tensors_[kPredictionsIdx], in_tensors_[kLabelsIdx],
    has_weight ? in_tensors_[kWeightIdx] : in_tensors_[kPredictionsIdx], out_tensors_[kLossIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "BinaryCrossEntropy " << kTensorNames[static_cast<size_t>(missing - tensors.begin())]
                  << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kPredictionsIdx]->data_type();
  if (!IsSupportedBceDtype(data_type)) {
    MS_LOG(ERROR) << "BinaryCrossEntropy unsupported predictions dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // One dtype is handed to the device for every buffer it touches: it reads the pair of operands in that width
  // and writes the loss back in it.
  const auto mismatched = std::find_if(tensors.begin(), tensors.end(), [data_type](const lite::Tensor *tensor) {
    return tensor->data_type() != data_type;
  });
  if (mismatched != tensors.end()) {
    MS_LOG(ERROR) << "BinaryCrossEntropy " << kTensorNames[static_cast<size_t>(mismatched - tensors.begin())]
                  << " has dtype " << static_cast<int>((*mismatched)->data_type()) << " against the predictions dtype "
                  << static_cast<int>(data_type) << "; the device reads them all as one type.";
    return RET_ERROR;
  }
  // The loss is elementwise: every operand carries one value per prediction, and so does the unreduced result.
  const auto &predictions_shape = in_tensors_[kPredictionsIdx]->shape();
  const auto off_shape = [&predictions_shape](const lite::Tensor *tensor) {
    return tensor->shape() != predictions_shape;
  };
  const auto *labels = in_tensors_[kLabelsIdx];
  const auto *loss = out_tensors_[kLossIdx];
  if (off_shape(labels) || (has_weight && off_shape(in_tensors_[kWeightIdx]))) {
    MS_LOG(ERROR) << "BinaryCrossEntropy operands do not all hold " << predictions_shape.size()
                  << " ranks of the predictions shape; the loss is taken element by element.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const BinaryCrossEntropyParameter *>(op_parameter_);
  const int reduction = param->reduction;
  if (!IsReductionAccepted(reduction)) {
    MS_LOG(ERROR) << "BinaryCrossEntropy unsupported reduction: " << reduction << ".";
    return RET_ERROR;
  }
  // The reduction decides how far the device writes: one value per prediction when nothing is reduced, a single
  // accumulated one otherwise. Writing past the output is a device-side fault, so the extent is settled here.
  const auto elems = in_tensors_[kPredictionsIdx]->ElementsNum();
  const int64_t loss_elems = reduction == kReductionNone ? elems : kLossElementsPerReduction;
  if (loss->ElementsNum() != loss_elems) {
    MS_LOG(ERROR) << "BinaryCrossEntropy loss holds " << loss->ElementsNum() << " values against the " << loss_elems
                  << " reduction " << reduction << " leaves behind.";
    return RET_ERROR;
  }
  // ElementsNum answers in int64 while the count travels as an unsigned long long, so the bound below is
  // one being set rather than a type being respected: the device is not asked to walk past an int.
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "BinaryCrossEntropy invalid length: " << elems << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int BinaryCrossEntropyDSPKernel::CheckSpecs() { return CheckOperands(); }

int BinaryCrossEntropyDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and a resized graph may skip
  // Prepare, so the contract is settled again here before any pointer goes over.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const BinaryCrossEntropyParameter *>(op_parameter_);
  const bool has_weight = in_tensors_.size() == kMaxInputCount;

  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "BinaryCrossEntropyDSPKernel allocator is null.";
    return RET_ERROR;
  }
  // The SDK takes the weight address whether or not there is one and only consults it once the flag says so;
  // the armc case for an absent weight hands it a buffer all the same, so the predictions stand in here rather
  // than a null, which keeps the argument what every accepted case has already been measured with.
  const std::array<const lite::Tensor *, kMaxTensorCount> tensors = {
    in_tensors_[kPredictionsIdx], in_tensors_[kLabelsIdx],
    has_weight ? in_tensors_[kWeightIdx] : in_tensors_[kPredictionsIdx], out_tensors_[kLossIdx]};
  const auto without_data =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor->data() == nullptr; });
  if (without_data != tensors.end()) {
    MS_LOG(ERROR) << "BinaryCrossEntropyDSPKernel " << kTensorNames[static_cast<size_t>(without_data - tensors.begin())]
                  << " has no data.";
    return RET_ERROR;
  }
  std::array<uint64_t, kMaxTensorCount> pointers = {};
  std::transform(tensors.begin(), tensors.end(), pointers.begin(),
                 [&allocator](const lite::Tensor *tensor) { return allocator->GetDeviceMemPtr(tensor->data()); });
  const auto unbacked = std::find(pointers.begin(), pointers.end(), static_cast<uint64_t>(0));
  if (unbacked != pointers.end()) {
    MS_LOG(ERROR) << "BinaryCrossEntropyDSPKernel device pointer " << static_cast<size_t>(unbacked - pointers.begin())
                  << " is null.";
    return RET_ERROR;
  }

  const auto elems = in_tensors_[kPredictionsIdx]->ElementsNum();
  // armc takes the element count as `unsigned long long`, the same type as uint64_t on this target.
  const uint64_t length = static_cast<uint64_t>(elems);
  const int dtype = static_cast<int>(in_tensors_[kPredictionsIdx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  // The array above is laid out in the order the call names its buffers: predictions, labels, weight, loss.
  // binary_cross_entropy_func answers with the dsplib status codes; kSuccess is what its siblings check.
  const auto ret = binary_cross_entropy_func(
    pointers[kSlotPredictions], pointers[kSlotLabels], pointers[kSlotWeight], pointers[kSlotLoss], length,
    param->reduction, has_weight ? kWeightPresent : kWeightAbsent, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "BinaryCrossEntropyDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_BinaryCrossEntropy, DSPKernelCreator<BinaryCrossEntropyDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_BinaryCrossEntropy, DSPKernelCreator<BinaryCrossEntropyDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, the width the FT04 library has no kernel for here.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_BinaryCrossEntropy, DSPKernelCreator<BinaryCrossEntropyDSPKernel>)
#endif
}  // namespace mindspore::kernel
