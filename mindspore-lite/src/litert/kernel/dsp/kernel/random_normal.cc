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

#include "src/litert/kernel/dsp/kernel/random_normal.h"
#include <climits>
#include <cmath>
#include <string>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_RandomNormal;

namespace mindspore::kernel {

constexpr int kOutIdx = 0;
constexpr int kShapeIdx = 0;
constexpr float kMaxSeed = static_cast<float>(UINT_MAX);
constexpr unsigned int kFallbackSeed = 0;

static bool IsSupportedRandomNormalDtype(TypeId dtype) {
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

int RandomNormalDSPKernel::CheckSpecs() {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "random_normal kernel input size invalid: in=" << in_tensors_.size();
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "random_normal kernel output size invalid: out=" << out_tensors_.size();
    return RET_ERROR;
  }
  auto *output = out_tensors_[kOutIdx];
  if (!IsSupportedRandomNormalDtype(output->data_type())) {
    MS_LOG(ERROR) << "random_normal unsupported dtype: " << static_cast<int>(output->data_type());
    return RET_ERROR;
  }
  // RandomNormalInferShape sets output dtype from the shape input, so they must match.
  if (in_tensors_[kShapeIdx]->data_type() != output->data_type()) {
    MS_LOG(ERROR) << "random_normal shape input dtype mismatch with output.";
    return RET_ERROR;
  }
  return RET_OK;
}

int RandomNormalDSPKernel::Prepare() { return RET_OK; }

int RandomNormalDSPKernel::Run() {
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "RandomNormalDSPKernel param is null.";
    return RET_ERROR;
  }
  auto *output = out_tensors_[kOutIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "RandomNormalDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (output->data() == nullptr) {
    MS_LOG(ERROR) << "RandomNormalDSPKernel output data is null.";
    return RET_ERROR;
  }
  uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (out_ptr == 0) {
    MS_LOG(ERROR) << "RandomNormalDSPKernel output device ptr is null.";
    return RET_ERROR;
  }

  const auto elems = output->ElementsNum();
  if (elems <= 0 || elems > INT_MAX) {
    MS_LOG(ERROR) << "RandomNormalDSPKernel invalid length: " << elems;
    return RET_ERROR;
  }

  const int dtype = static_cast<int>(output->data_type());
  const int mtype = static_cast<int>(GetMemType());
  unsigned int seed = kFallbackSeed;
  if (std::isfinite(param_->seed_) && param_->seed_ >= 0.0f && param_->seed_ <= kMaxSeed) {
    seed = static_cast<unsigned int>(param_->seed_);
  } else {
    MS_LOG(WARNING) << "RandomNormalDSPKernel invalid seed " << param_->seed_ << ", using fallback " << kFallbackSeed;
  }
  int ret = random_normal_func(out_ptr, static_cast<uint64_t>(elems), param_->mean_, param_->scale_, seed, core_mask_,
                               dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_RandomNormal, DSPKernelCreator<RandomNormalDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_RandomNormal, DSPKernelCreator<RandomNormalDSPKernel>)
#endif
}  // namespace mindspore::kernel
