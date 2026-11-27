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

#include <cstdint>
#include "src/litert/kernel/dsp/kernel/uniform_real.h"
#include "src/litert/kernel_registry.h"
#include "schema/inner/model_generated.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_UniformReal;

namespace mindspore::kernel {

constexpr int kShapeIdx = 0;
constexpr int kOutIdx = 0;

int UniformRealDSPKernel::CheckSpecs() {
  // in[0] is an int32 shape tensor; the output may be fp32 or fp16.
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "uniform_real expects one input and one output.";
    return RET_ERROR;
  }
  const auto *shape_tensor = in_tensors_[kShapeIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (shape_tensor == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "uniform_real input/output tensor is null.";
    return RET_ERROR;
  }
  if (shape_tensor->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "uniform_real shape input must be int32.";
    return RET_ERROR;
  }
  auto output_dtype = output->data_type();
  if (output_dtype != kNumberTypeFloat32 && output_dtype != kNumberTypeFloat16) {
    MS_LOG(ERROR) << "uniform_real output dtype must be float32 or float16.";
    return RET_ERROR;
  }
  if (output->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "uniform_real output element num invalid.";
    return RET_ERROR;
  }
  // The CPU kernel uses rand() when either seed is zero; that path has no DSP equivalent.
  // Reject here so DSPKernelCreator returns nullptr and the scheduler falls back to CPU.
  if (seed_ <= 0 || seed2_ <= 0) {
    MS_LOG(ERROR) << "uniform_real requires positive seed and seed2, got " << seed_ << " and " << seed2_;
    return RET_ERROR;
  }
  return RET_OK;
}

int UniformRealDSPKernel::CheckRunPreconditions() {
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  if (out_tensors_[kOutIdx]->data() == nullptr) {
    MS_LOG(ERROR) << "UniformRealDSPKernel output data is null.";
    return RET_ERROR;
  }
  return RET_OK;
}

int UniformRealDSPKernel::Prepare() { return RET_OK; }

int UniformRealDSPKernel::Run() {
  if (CheckRunPreconditions() != RET_OK) {
    return RET_ERROR;
  }
  auto *output = out_tensors_[kOutIdx];
  if (dsp_runtime_ == nullptr) {
    MS_LOG(ERROR) << "UniformRealDSPKernel dsp runtime is null.";
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "UniformRealDSPKernel allocator is null.";
    return RET_ERROR;
  }
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (out_ptr == 0) {
    MS_LOG(ERROR) << "UniformRealDSPKernel output device ptr is null.";
    return RET_ERROR;
  }
  const uint64_t length = static_cast<uint64_t>(output->ElementsNum());
  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = uniform_real_func(out_ptr, length, seed_, seed2_, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_UniformReal, DSPKernelCreator<UniformRealDSPKernel>)
}  // namespace mindspore::kernel
