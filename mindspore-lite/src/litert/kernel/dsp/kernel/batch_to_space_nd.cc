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

#include "src/litert/kernel/dsp/kernel/batch_to_space.h"
#include <array>
#include <cstdint>
#include "src/litert/kernel_registry.h"
#include "armc/include/operator.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_BatchToSpaceND;

namespace mindspore::kernel {

namespace {
constexpr size_t kInIdx = 0;
constexpr size_t kOutIdx = 0;
}  // namespace

int BatchToSpaceNDDSPKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "BatchToSpaceND DSP allocator is null.";
    return RET_ERROR;
  }
  if (CheckTensors() != RET_OK) {
    return RET_ERROR;
  }
  // Same defensive re-validation as BatchToSpace: the creator skips CheckSpecs while the output
  // shape is still unknown and ReSize only re-runs Prepare.
  if (ResolveGeometry() != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInIdx];
  auto *output = out_tensors_[kOutIdx];
  const uint64_t in_device_ptr = allocator->GetDeviceMemPtr(input->data());
  if (in_device_ptr == 0) {
    MS_LOG(ERROR) << "BatchToSpaceND input device ptr is null.";
    return RET_ERROR;
  }
  const uint64_t out_device_ptr = allocator->GetDeviceMemPtr(output->data());
  if (out_device_ptr == 0) {
    MS_LOG(ERROR) << "BatchToSpaceND output device ptr is null.";
    return RET_ERROR;
  }
  // batch_to_space_nd_func reads the three descriptor arrays from host memory and copies them to
  // the device, so stack storage is enough here.
  const auto &shape = input->shape();
  std::array<int, kRank> in_shape{};
  for (size_t dim = 0; dim < kRank; ++dim) {
    in_shape[dim] = static_cast<int>(shape[dim]);
  }
  const auto ret = batch_to_space_nd_func(in_device_ptr, out_device_ptr, in_shape.data(), block_shape_.data(),
                                          crops_.data(), static_cast<unsigned int>(core_mask_),
                                          static_cast<int>(input->data_type()), static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "BatchToSpaceND run failed, ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_BatchToSpaceND, DSPKernelCreator<BatchToSpaceNDDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_BatchToSpaceND, DSPKernelCreator<BatchToSpaceNDDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_BatchToSpaceND, DSPKernelCreator<BatchToSpaceNDDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_BatchToSpaceND, DSPKernelCreator<BatchToSpaceNDDSPKernel>)

#ifdef SUPPORT_FT04
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_BatchToSpaceND, DSPKernelCreator<BatchToSpaceNDDSPKernel>)
#endif

#ifdef SUPPORT_FT78
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_BatchToSpaceND, DSPKernelCreator<BatchToSpaceNDDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_BatchToSpaceND, DSPKernelCreator<BatchToSpaceNDDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_BatchToSpaceND, DSPKernelCreator<BatchToSpaceNDDSPKernel>)
#endif
}  // namespace mindspore::kernel
