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

#include "src/litert/kernel/dsp/kernel/erf.h"
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Erf;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;

bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeFloat64) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int ErfDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "Erf expects one input and one output.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (input == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "Erf input/output tensor is null.";
    return RET_ERROR;
  }
  const auto in_dtype = input->data_type();
  if (!IsSupportedDtype(in_dtype)) {
    MS_LOG(ERROR) << "Erf unsupported input dtype: " << static_cast<int>(in_dtype);
    return RET_ERROR;
  }
  if (output->data_type() != in_dtype) {
    MS_LOG(ERROR) << "Erf output dtype " << output->data_type() << " differs from input dtype " << in_dtype << ".";
    return RET_ERROR;
  }
  const auto in_elements = input->ElementsNum();
  if (in_elements <= 0 || output->ElementsNum() != in_elements) {
    MS_LOG(ERROR) << "Erf input/output element num mismatch.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ErfDSPKernel::CheckRunPreconditions() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1 ||
      in_tensors_[kInIdx] == nullptr || out_tensors_[kOutIdx] == nullptr) {
    MS_LOG(ERROR) << "ErfDSPKernel input/output tensor invalid.";
    return RET_ERROR;
  }
  if (in_tensors_[kInIdx]->data() == nullptr || out_tensors_[kOutIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "ErfDSPKernel input/output data is null.";
    return RET_ERROR;
  }
  // Run uses the input dtype and length to write the output; an incompatible output would overflow it.
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (output->data_type() != input->data_type() || output->ElementsNum() != input->ElementsNum()) {
    MS_LOG(ERROR) << "ErfDSPKernel input/output dtype or element num mismatch at run time.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ErfDSPKernel::Prepare() { return RET_OK; }

int ErfDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ErfDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInIdx];
  const auto *output = out_tensors_[kOutIdx];
  const uint64_t in_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (in_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "ErfDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const uint64_t length = static_cast<uint64_t>(input->ElementsNum());
  int ret =
    erf_func(in_ptr, out_ptr, length, core_mask_, static_cast<int>(input->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Erf, DSPKernelCreator<ErfDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Erf, DSPKernelCreator<ErfDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Erf, DSPKernelCreator<ErfDSPKernel>)
#endif
}  // namespace mindspore::kernel
