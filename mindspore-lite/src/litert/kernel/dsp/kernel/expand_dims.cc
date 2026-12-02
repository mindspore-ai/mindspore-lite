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

#include "src/litert/kernel/dsp/kernel/expand_dims.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_ExpandDims;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kDimsIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The axis to grow is carried as an operand, in the width Lite's own shape
// inference reads it in. Only its first element counts: the operator adds one
// axis, which is what the shape the graph compiler settled has to show.
constexpr TypeId kDimsDataType = kNumberTypeInt32;
constexpr int64_t kDimsElements = 1;
constexpr size_t kInsertedAxes = 1;
// The axis an insertion is measured against, and the size it brings with it.
constexpr int kAxisOfNothing = 1;
// The extent shape inference leaves behind when it cannot settle a dimension yet.
constexpr int kUnknownExtent = -1;

bool IsSupportedExpandDimsDtype(TypeId dtype) {
  if (dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 || dtype == kNumberTypeFloat32 ||
      dtype == kNumberTypeComplex64) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}

}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1,
// and DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes
// are final rather than trusted from creation.
int ExpandDimsDSPKernel::Prepare() {
  // A graph whose shapes are not inferred yet reaches Prepare without CheckSpecs having run, and the checks
  // below read the shapes. Returning here leaves the geometry to Run, the way avg_pool_grad does, so that an
  // open shape does not fail the whole session instead of falling back to the CPU.
  if (!ShapesAreSettled()) {
    return RET_OK;
  }
  return CheckSpecs();
}

bool ExpandDimsDSPKernel::ShapesAreSettled() const {
  if (in_tensors_.size() < kInputTensorCount || out_tensors_.size() < kOutputTensorCount) {
    return false;
  }
  const auto settled = [](const lite::Tensor *tensor) {
    const auto &shape = tensor->shape();
    return std::find(shape.begin(), shape.end(), kUnknownExtent) == shape.end();
  };
  return settled(in_tensors_[kInputIdx]) && settled(out_tensors_[kOutputIdx]);
}

int ExpandDimsDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "ExpandDims kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "ExpandDims expects " << kInputTensorCount << " inputs (x, axis), got " << in_tensors_.size()
                  << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "ExpandDims expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], in_tensors_[kDimsIdx],
                                                            out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "ExpandDims tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedExpandDimsDtype(data_type)) {
    MS_LOG(ERROR) << "ExpandDims unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device is told one dtype and copies the elements with it, so the two
  // buffers have to be of one width.
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "ExpandDims output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type)
                  << "; the device copies elements without changing their width.";
    return RET_ERROR;
  }
  if (in_tensors_[kDimsIdx]->data_type() != kDimsDataType) {
    MS_LOG(ERROR) << "ExpandDims axis operand is dtype " << static_cast<int>(in_tensors_[kDimsIdx]->data_type())
                  << "; the operator names the axis in int32, which is how the shape inference reads it.";
    return RET_ERROR;
  }
  if (in_tensors_[kDimsIdx]->ElementsNum() < kDimsElements) {
    MS_LOG(ERROR) << "ExpandDims axis operand holds " << in_tensors_[kDimsIdx]->ElementsNum() << " values.";
    return RET_ERROR;
  }
  const auto elements = in_tensors_[kInputIdx]->ElementsNum();
  if (elements <= 0) {
    MS_LOG(ERROR) << "ExpandDims input holds " << elements << " elements.";
    return RET_ERROR;
  }
  // Adding an axis of one changes nothing about how many elements there are: a
  // count the two disagree on is not this operator.
  if (out_tensors_[kOutputIdx]->ElementsNum() != elements) {
    MS_LOG(ERROR) << "ExpandDims output holds " << out_tensors_[kOutputIdx]->ElementsNum() << " elements against the "
                  << "input " << elements << "; an inserted axis holds one element.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ExpandDimsDSPKernel::ResolveAxis(size_t *axis) const {
  if (axis == nullptr) {
    MS_LOG(ERROR) << "ExpandDims axis output is null.";
    return RET_ERROR;
  }
  const auto *dims = in_tensors_[kDimsIdx];
  if (dims->data() == nullptr) {
    MS_LOG(ERROR) << "ExpandDims axis operand has no data to read the axis from.";
    return RET_ERROR;
  }
  auto position = *reinterpret_cast<const int32_t *>(dims->data());
  const auto rank = out_tensors_[kOutputIdx]->shape().size();
  // A negative axis counts back from the end of the output, which is what the
  // shape inference the output came from does before it inserts.
  if (position < 0) {
    position += static_cast<int32_t>(rank);
  }
  if (position < 0 || static_cast<size_t>(position) >= rank) {
    MS_LOG(ERROR) << "ExpandDims names axis " << position << " of an output with " << rank << " axes.";
    return RET_ERROR;
  }
  *axis = static_cast<size_t>(position);
  return RET_OK;
}

int ExpandDimsDSPKernel::CheckGeometry() const {
  const auto &input_shape = in_tensors_[kInputIdx]->shape();
  const auto &output_shape = out_tensors_[kOutputIdx]->shape();
  if (output_shape.size() != input_shape.size() + kInsertedAxes) {
    MS_LOG(ERROR) << "ExpandDims output has rank " << output_shape.size() << " against the input rank "
                  << input_shape.size() << "; the operator adds one axis.";
    return RET_ERROR;
  }
  size_t axis = 0;
  if (ResolveAxis(&axis) != RET_OK) {
    return RET_ERROR;
  }
  if (output_shape[axis] != kAxisOfNothing) {
    MS_LOG(ERROR) << "ExpandDims output axis " << axis << " holds " << output_shape[axis] << "; the axis it adds is "
                  << "one element deep.";
    return RET_ERROR;
  }
  // The output is the input with one axis inserted: the extents on either side of it have to agree. Compared
  // in two halves rather than by building the shorter shape, so a run does not allocate for this.
  const auto position = static_cast<std::ptrdiff_t>(axis);
  const bool before = std::equal(output_shape.begin(), output_shape.begin() + position, input_shape.begin());
  const bool after =
    std::equal(output_shape.begin() + position + 1, output_shape.end(), input_shape.begin() + position);
  if (!before || !after) {
    MS_LOG(ERROR) << "ExpandDims output is not the input with an axis inserted at " << axis << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int ExpandDimsDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return CheckGeometry();
}

int ExpandDimsDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated: the axis read
  // below is only safe once CheckSpecs has agreed what the shapes are.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ExpandDimsDSPKernel allocator is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "ExpandDimsDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "ExpandDimsDSPKernel device pointer for " << (input_ptr == 0 ? "input" : "output") << " is null.";
    return RET_ERROR;
  }
  // The device is told how many elements to move and nothing about where they go: an insertion of an axis of
  // one leaves the elements in the order they were, which is why the shapes above have to agree first.
  const auto length = static_cast<uint64_t>(input->ElementsNum());
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const auto ret = expand_dims_func(input_ptr, output_ptr, length, static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "ExpandDimsDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_ExpandDims, DSPKernelCreator<ExpandDimsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_ExpandDims, DSPKernelCreator<ExpandDimsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_ExpandDims, DSPKernelCreator<ExpandDimsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_ExpandDims, DSPKernelCreator<ExpandDimsDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_ExpandDims, DSPKernelCreator<ExpandDimsDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_ExpandDims, DSPKernelCreator<ExpandDimsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_ExpandDims, DSPKernelCreator<ExpandDimsDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_ExpandDims, DSPKernelCreator<ExpandDimsDSPKernel>)
#endif
}  // namespace mindspore::kernel
