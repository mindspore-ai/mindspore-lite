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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPARSE_FILL_EMPTY_ROWS_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPARSE_FILL_EMPTY_ROWS_H_

#include <cstdint>
#include <memory>
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/litert/kernel/dsp/dsp_allocator.h"

namespace mindspore::kernel {

class SparseFillEmptyRowsDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  ~SparseFillEmptyRowsDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;
  // The op's infer always returns INVALID, so the output shape must be derived here.
  int InferShape() override;

 private:
  struct DevicePtrs {
    uint64_t indices{0};
    uint64_t values{0};
    uint64_t y_indices{0};
    uint64_t y_values{0};
    uint64_t reverse_map{0};
    uint64_t default_value{0};
    uint64_t scratch{0};
    uint64_t filled_count{0};
  };

  // Pure layout computation (rows_prefix_ / out_elems_) from the current inputs.
  int ComputeLayout();
  // Materialize scratch/filled_count device buffers from rows_prefix_.
  int BuildRowLayout();
  int FillEmptyRowIndicator();
  // Validate that the output tensor shapes match the recomputed layout (Run guard).
  int CheckOutputShapes();
  // Collect and validate the device pointers the SDK consumes.
  int ResolveDevicePtrs(DevicePtrs *ptrs);

  int64_t dense_rows_{0};
  int64_t n_{0};
  int64_t rank_{0};
  int64_t out_elems_{0};
  std::vector<int32_t> rows_prefix_;
  std::shared_ptr<lite::dsp::DSPAllocator> allocator_;  // shared: keeps allocator alive across Run
  void *scratch_buffer_{nullptr};
  void *filled_count_buffer_{nullptr};
  int64_t scratch_rows_{0};  // dense_rows_ the buffers were sized for
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPARSE_FILL_EMPTY_ROWS_H_
