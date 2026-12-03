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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_UNSORTED_SEGMENT_SUM_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_UNSORTED_SEGMENT_SUM_H_

#include <array>
#include <cstdint>
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {

// Three inputs: in[0]=data, in[1]=segment_ids (int32), in[2]=num_segments (int32 scalar). The SDK works on a 2D
// view of the data: dim0 = number of segment ids, dim1 = trailing elements per id, id_max = num_segments.
class UnsortedSegmentSumDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 protected:
  int CheckRunPreconditions();
  int ResolveDims();
  int GetDevicePtrs(std::array<uint64_t, INPUT_TENSOR_SIZE_2 + OUTPUT_TENSOR_SIZE_1> *device_ptrs) const;
  int64_t dim0_{0};
  int64_t dim1_{0};
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_UNSORTED_SEGMENT_SUM_H_
