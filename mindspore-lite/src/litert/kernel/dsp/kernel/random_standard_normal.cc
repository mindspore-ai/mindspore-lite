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

#include "src/litert/kernel/dsp/kernel/random_standard_normal.h"
#include <climits>
#include <cmath>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_RandomStandardNormal;

namespace mindspore::kernel {

constexpr size_t kShapeIdx = 0;
constexpr size_t kOutIdx = 0;
constexpr float kMaxSeed = static_cast<float>(UINT_MAX);
constexpr unsigned int kFallbackSeed = 0;

static bool IsSupportedDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
  return false;
}

int RandomStandardNormalDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1 || out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "random_standard_normal expects one input and one output.";
    return RET_ERROR;
  }
  const auto *shape_tensor = in_tensors_[kShapeIdx];
  const auto *output = out_tensors_[kOutIdx];
  if (shape_tensor == nullptr || output == nullptr) {
    MS_LOG(ERROR) << "random_standard_normal input/output tensor is null.";
    return RET_ERROR;
  }
  if (shape_tensor->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "random_standard_normal shape input must be int32.";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(output->data_type())) {
    MS_LOG(ERROR) << "random_standard_normal unsupported output dtype: " << static_cast<int>(output->data_type());
    return RET_ERROR;
  }
  if (output->ElementsNum() <= 0) {
    MS_LOG(ERROR) << "random_standard_normal output element num invalid.";
    return RET_ERROR;
  }
  // CPU uses clock() when seed is zero, which has no DSP equivalent; reject so the scheduler falls back to CPU.
  if (param_ == nullptr || param_->seed_ <= 0.0f) {
    MS_LOG(ERROR) << "random_standard_normal requires a positive seed for the DSP path.";
    return RET_ERROR;
  }
  return RET_OK;
}

int RandomStandardNormalDSPKernel::Prepare() { return RET_OK; }

int RandomStandardNormalDSPKernel::Run() {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "RandomStandardNormalDSPKernel param is null.";
    return RET_ERROR;
  }
  auto *output = out_tensors_[kOutIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "RandomStandardNormalDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (output->data() == nullptr) {
    MS_LOG(ERROR) << "RandomStandardNormalDSPKernel output data is null.";
    return RET_ERROR;
  }
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (out_ptr == 0) {
    MS_LOG(ERROR) << "RandomStandardNormalDSPKernel output device ptr is null.";
    return RET_ERROR;
  }
  const auto elems = output->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "RandomStandardNormalDSPKernel invalid length: " << elems;
    return RET_ERROR;
  }

  unsigned int seed = kFallbackSeed;
  if (std::isfinite(param_->seed_) && param_->seed_ >= 0.0f && param_->seed_ < kMaxSeed) {
    seed = static_cast<unsigned int>(param_->seed_);
  } else {
    MS_LOG(WARNING) << "RandomStandardNormalDSPKernel invalid seed " << param_->seed_ << ", using fallback "
                    << kFallbackSeed;
  }
  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int ret = random_standard_normal_func(out_ptr, static_cast<uint64_t>(elems), seed, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

// RandomStandardNormal takes an int32 shape tensor as input; the scheduler selects a kernel by input dtype.
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_RandomStandardNormal, DSPKernelCreator<RandomStandardNormalDSPKernel>)
}  // namespace mindspore::kernel
