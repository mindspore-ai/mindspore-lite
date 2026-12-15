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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPARSE_TO_DENSE_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPARSE_TO_DENSE_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"
#include "src/litert/kernel/dsp/dsp_allocator.h"

namespace mindspore::kernel {
constexpr size_t kSparseIndicesIdx = 0;
constexpr size_t kSparseShapeIdx = 1;
constexpr size_t kSparseValuesIdx = 2;
constexpr size_t kSparseDefaultIdx = 3;

// Scatters the sparse values into an output filled with the default value. The device addresses the output through
// four-dimensional strides and reads its indices in that same layout, so the kernel repacks the index operand.
class SparseToDenseDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~SparseToDenseDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  // Shape and dtype checks only: the operands may only be filled at run time, so no tensor content is read here.
  int ResolveShapes();
  // Reads the operand contents at run time: the output shape, the default value and the index tuples.
  int ResolveGeometry();
  // Repacks the index operand into four-dimensional tuples and checks them against the output extents.
  int ResolveIndexOperands();
  // Reads the one-element default value of the operand dtype.
  int ResolveDefaultValue();
  int CheckScratch(size_t bytes);

  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{};
  // The whole index operand, padded to four coordinates per tuple.
  void *indices_buffer_ = nullptr;
  size_t indices_bytes_ = 0;
  std::vector<int32_t> indices_4d_;
  std::array<int32_t, 4> out_shape_{};
  size_t out_rank_ = 0;
  int64_t index_num_ = 0;
  int64_t tuple_width_ = 0;
  int64_t values_length_ = 0;
  float default_real_ = 0.0f;
  float default_imag_ = 0.0f;
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_SPARSE_TO_DENSE_H_
