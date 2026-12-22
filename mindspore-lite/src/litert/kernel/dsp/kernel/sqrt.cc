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

#include "src/litert/kernel/dsp/kernel/sqrt.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Sqrt;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kOutputIdx = 0;
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();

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

// sqrt_func is keyed by the input dtype. Integer inputs produce float results on the device, while floating
// and complex inputs keep their width; a Lite graph infers the output width from the input, so the integer
// entries below are parity with the device library and a graph that asks for them falls back to the CPU kernel.
TypeId ExpectedOutDtype(TypeId in_dtype) {
  if (in_dtype == kNumberTypeInt8 || in_dtype == kNumberTypeInt16 || in_dtype == kNumberTypeInt32) {
    return kNumberTypeFloat32;
  }
  return in_dtype;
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

int SqrtDSPKernel::CheckDtypes() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Sqrt kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Sqrt expects " << INPUT_TENSOR_SIZE_1 << " input, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Sqrt expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "Sqrt input or output is null.";
    return RET_ERROR;
  }
  const auto in_dtype = input->data_type();
  if (!IsSupportedDtype(in_dtype)) {
    MS_LOG(ERROR) << "Sqrt unsupported input dtype: " << static_cast<int>(in_dtype) << ".";
    return RET_ERROR;
  }
  const auto expected_dtype = ExpectedOutDtype(in_dtype);
  if (output->data_type() != expected_dtype) {
    MS_LOG(ERROR) << "Sqrt output dtype " << static_cast<int>(output->data_type()) << " against the "
                  << static_cast<int>(expected_dtype) << " the device writes for input dtype "
                  << static_cast<int>(in_dtype) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int SqrtDSPKernel::Prepare() {
  // The width contract does not depend on the shapes, so it is settled here even while they still carry -1;
  // a width the device cannot serve then falls back to the CPU instead of failing at Run.
  if (CheckDtypes() != RET_OK) {
    return RET_ERROR;
  }
  // DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
  // DSPKernel::ReSize only re-runs Prepare, so the contract is settled here once the shapes are final. An
  // unsettled graph has no element count to settle yet, and is left to the next Prepare and to Run.
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int SqrtDSPKernel::CheckSpecs() {
  if (CheckDtypes() != RET_OK) {
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  const auto in_elements = input->ElementsNum();
  if (in_elements <= 0 || in_elements > kMaxElements) {
    MS_LOG(ERROR) << "Sqrt input holds " << in_elements << " elements, which the device counts in an int.";
    return RET_ERROR;
  }
  if (output->ElementsNum() != in_elements) {
    MS_LOG(ERROR) << "Sqrt output holds " << output->ElementsNum() << " elements against the input " << in_elements
                  << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int SqrtDSPKernel::Run() {
  // Checked again: a graph whose output shape was unknown at creation never reached CheckSpecs, and a resized
  // graph may skip Prepare.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "Sqrt DSP allocator is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto *output = out_tensors_[kOutputIdx];
  if (input->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "Sqrt input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "Sqrt device ptr is null.";
    return RET_ERROR;
  }
  const int dtype = static_cast<int>(input->data_type());
  const int ret = sqrt_func(in_ptr, out_ptr, static_cast<uint64_t>(input->ElementsNum()),
                            static_cast<unsigned int>(core_mask_), dtype, static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Sqrt, DSPKernelCreator<SqrtDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Sqrt, DSPKernelCreator<SqrtDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Sqrt, DSPKernelCreator<SqrtDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Sqrt, DSPKernelCreator<SqrtDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Sqrt, DSPKernelCreator<SqrtDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Sqrt, DSPKernelCreator<SqrtDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Sqrt, DSPKernelCreator<SqrtDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Sqrt, DSPKernelCreator<SqrtDSPKernel>)
#endif
}  // namespace mindspore::kernel
