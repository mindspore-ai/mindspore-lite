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

#include "src/litert/kernel/dsp/kernel/squeeze.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "armc/include/operator.h"
#include "nnacl_c/squeeze_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Squeeze;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kAxisIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kMinInputCount = 1;
constexpr size_t kMaxInputCount = 2;
constexpr int kUnitExtent = 1;
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();
constexpr size_t kMaxSqueezeAxes = sizeof(SqueezeParameter::axis_) / sizeof(SqueezeParameter::axis_[0]);

bool IsSupportedDtype(TypeId dtype) {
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

bool HasPositiveDims(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// Whether every tensor carries a shape the checks below can index; a graph still guessing hands out -1 for a
// dimension it has not worked out yet.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    return tensor == nullptr || !HasPositiveDims(tensor->shape());
  });
  return guessing == tensors.end();
}
}  // namespace

int SqueezeDSPKernel::Prepare() {
  // DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
  // DSPKernel::ReSize only re-runs Prepare, so the contract is settled here once the shapes are final. An
  // unsettled graph holds nothing to settle or refuse, and is left to the next Prepare and to Run.
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int SqueezeDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Squeeze kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() < kMinInputCount || in_tensors_.size() > kMaxInputCount) {
    MS_LOG(ERROR) << "Squeeze expects " << kMinInputCount << " or " << kMaxInputCount << " inputs (input[, axis]), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Squeeze expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "Squeeze input or output is null.";
    return RET_ERROR;
  }
  const auto data_type = input->data_type();
  if (!IsSupportedDtype(data_type)) {
    MS_LOG(ERROR) << "Squeeze unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != data_type) {
    MS_LOG(ERROR) << "Squeeze output dtype " << static_cast<int>(output->data_type()) << " against the input dtype "
                  << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (in_tensors_.size() == kMaxInputCount) {
    const auto *axis = in_tensors_[kAxisIdx];
    if (axis == nullptr) {
      MS_LOG(ERROR) << "Squeeze axis operand is null.";
      return RET_ERROR;
    }
    if (axis->data_type() != kNumberTypeInt32 && axis->data_type() != kNumberTypeInt) {
      MS_LOG(ERROR) << "Squeeze axis operand dtype " << static_cast<int>(axis->data_type()) << " is not int32.";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SqueezeDSPKernel::CheckShapeExtents() const {
  const auto &input_shape = in_tensors_[kInputIdx]->shape();
  const auto bad_input = std::find_if(input_shape.begin(), input_shape.end(), [](int dim) { return dim <= 0; });
  if (bad_input != input_shape.end()) {
    MS_LOG(ERROR) << "Squeeze input holds a non-positive extent " << *bad_input << ".";
    return RET_ERROR;
  }
  const auto &output_shape = out_tensors_[kOutputIdx]->shape();
  const auto bad_output = std::find_if(output_shape.begin(), output_shape.end(), [](int dim) { return dim <= 0; });
  if (bad_output != output_shape.end()) {
    MS_LOG(ERROR) << "Squeeze output holds a non-positive extent " << *bad_output << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int SqueezeDSPKernel::CollectAxes(std::vector<int> *axes) const {
  const auto *param = reinterpret_cast<const SqueezeParameter *>(op_parameter_);
  if (param->axis_size_ > kMaxSqueezeAxes) {
    MS_LOG(ERROR) << "Squeeze carries " << param->axis_size_ << " squeeze axes, more than the " << kMaxSqueezeAxes
                  << " the parameter holds.";
    return RET_ERROR;
  }
  const auto rank = static_cast<int>(in_tensors_[kInputIdx]->shape().size());
  axes->clear();
  axes->reserve(param->axis_size_);
  for (size_t i = 0; i < param->axis_size_; ++i) {
    int axis = param->axis_[i];
    if (axis < 0) {
      axis += rank;
    }
    if (axis < 0 || axis >= rank) {
      MS_LOG(ERROR) << "Squeeze axis " << param->axis_[i] << " is outside the input rank " << rank << ".";
      return RET_ERROR;
    }
    axes->push_back(axis);
  }
  return RET_OK;
}

int SqueezeDSPKernel::CheckSqueezedShape(const std::vector<int> &axes) const {
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  const auto rank = in_shape.size();
  // The squeezed shape has to be the input shape without the axes that name a single value. The axes name a set
  // of extents, so their order carries no meaning and a repeated axis names the same extent once.
  std::vector<bool> squeezed(rank, false);
  if (axes.empty()) {
    for (size_t dim = 0; dim < rank; ++dim) {
      squeezed[dim] = (in_shape[dim] == kUnitExtent);
    }
  } else {
    for (int axis : axes) {
      if (in_shape[static_cast<size_t>(axis)] != kUnitExtent) {
        MS_LOG(ERROR) << "Squeeze axis " << axis << " points at extent " << in_shape[static_cast<size_t>(axis)]
                      << ", which is not one.";
        return RET_ERROR;
      }
      squeezed[static_cast<size_t>(axis)] = true;
    }
  }
  std::vector<int> expected;
  for (size_t dim = 0; dim < rank; ++dim) {
    if (!squeezed[dim]) {
      expected.push_back(in_shape[dim]);
    }
  }
  if (expected.size() != out_shape.size()) {
    MS_LOG(ERROR) << "Squeeze output has rank " << out_shape.size() << " against the squeezed rank " << expected.size()
                  << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < expected.size(); ++i) {
    if (out_shape[i] != expected[i]) {
      MS_LOG(ERROR) << "Squeeze output dimension " << i << " is " << out_shape[i] << " against the squeezed "
                    << expected[i] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SqueezeDSPKernel::ResolveShape() {
  if (CheckShapeExtents() != RET_OK) {
    return RET_ERROR;
  }
  std::vector<int> axes;
  if (CollectAxes(&axes) != RET_OK) {
    return RET_ERROR;
  }
  if (CheckSqueezedShape(axes) != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  const auto elements = input->ElementsNum();
  if (elements <= 0 || elements > kMaxElements) {
    MS_LOG(ERROR) << "Squeeze input holds " << elements << " elements, which the device counts in an int.";
    return RET_ERROR;
  }
  if (output->ElementsNum() != elements) {
    MS_LOG(ERROR) << "Squeeze output holds " << output->ElementsNum() << " elements against the input " << elements
                  << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int SqueezeDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveShape();
}

int SqueezeDSPKernel::Run() {
  // Checked again: a graph whose output shape was unknown at creation never reached CheckSpecs, and a resized
  // graph may skip Prepare.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Squeeze DSP allocator is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "Squeeze input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "Squeeze device ptr is null.";
    return RET_ERROR;
  }
  const auto data_type = input->data_type();
  const int ret =
    squeeze_func(in_ptr, out_ptr, static_cast<uint64_t>(input->ElementsNum()), static_cast<unsigned int>(core_mask_),
                 static_cast<int>(data_type), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << static_cast<int>(data_type) << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Squeeze, DSPKernelCreator<SqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Squeeze, DSPKernelCreator<SqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Squeeze, DSPKernelCreator<SqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Squeeze, DSPKernelCreator<SqueezeDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Squeeze, DSPKernelCreator<SqueezeDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Squeeze, DSPKernelCreator<SqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Squeeze, DSPKernelCreator<SqueezeDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Squeeze, DSPKernelCreator<SqueezeDSPKernel>)
#endif
}  // namespace mindspore::kernel
