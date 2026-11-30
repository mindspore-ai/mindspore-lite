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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_BATCH_TO_SPACE_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_BATCH_TO_SPACE_H_

#include <array>
#include <vector>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// Contract shared by BatchToSpace and BatchToSpaceND. Lite populates both primitives with the same
// BatchToSpaceParameter (two block factors plus four crops) and both armc entry points move one four
// dimensional NHWC tensor, so the two kernels only differ in the entry point they launch. Subclasses
// provide Run(); everything else lives here.
class BatchToSpaceDSPKernelBase : public DSPKernel {
 public:
  BatchToSpaceDSPKernelBase(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                            const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {}
  ~BatchToSpaceDSPKernelBase() override = default;

  int Prepare() override;
  int CheckSpecs() override;

 protected:
  // Both armc entry points walk a single four dimensional NHWC tensor.
  static constexpr size_t kRank = 4;
  static constexpr size_t kBatchDim = 0;
  static constexpr size_t kHeightDim = 1;
  static constexpr size_t kWidthDim = 2;
  static constexpr size_t kChannelDim = 3;
  // BATCH_TO_SPACE_BLOCK_SHAPE_SIZE and COMM_SHAPE_SIZE of batch_to_space_parameter.h.
  static constexpr size_t kBlockRank = 2;
  static constexpr size_t kCropCount = 4;
  static constexpr size_t kBlockHeight = 0;
  static constexpr size_t kBlockWidth = 1;
  static constexpr size_t kCropTop = 0;
  static constexpr size_t kCropBottom = 1;
  static constexpr size_t kCropLeft = 2;
  static constexpr size_t kCropRight = 3;

  // Copies block_shape_ and crops_ out of op_parameter_ and compares the shapes in hand with what
  // those block factors and crops produce. CheckSpecs calls it once at creation, Prepare calls it
  // again because DSPKernel::ReSize only re-runs Prepare, and Run calls it a third time because
  // DSPKernelCreator skips CheckSpecs while the output shape is still unknown.
  int ResolveGeometry();

  // The three entry points need the tensors to exist before anything reads them, and the creator
  // hands a kernel back without CheckSpecs having run, so the check is shared rather than repeated.
  int CheckTensors() const;

  std::array<int, kBlockRank> block_shape_{};  // block factors of the two spatial dimensions
  std::array<int, kCropCount> crops_{};        // top, bottom, left, right

 private:
  int ResolveParameter();
  int CheckShapes() const;
};

class BatchToSpaceDSPKernel : public BatchToSpaceDSPKernelBase {
 public:
  BatchToSpaceDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                        const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : BatchToSpaceDSPKernelBase(parameter, inputs, outputs, ctx) {}
  ~BatchToSpaceDSPKernel() override = default;

  int Run() override;
};

class BatchToSpaceNDDSPKernel : public BatchToSpaceDSPKernelBase {
 public:
  BatchToSpaceNDDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                          const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : BatchToSpaceDSPKernelBase(parameter, inputs, outputs, ctx) {}
  ~BatchToSpaceNDDSPKernel() override = default;

  int Run() override;
};
}  // namespace mindspore::kernel
#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_BATCH_TO_SPACE_H_
