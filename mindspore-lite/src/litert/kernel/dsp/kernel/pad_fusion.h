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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_PAD_FUSION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_PAD_FUSION_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include "nnacl_c/pad_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class PadFusionDSPKernel : public DSPKernel {
 public:
  PadFusionDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                     const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx);
  ~PadFusionDSPKernel() override;

  int CheckSpecs() override;
  int Run() override;

 private:
  struct Plan {
    std::vector<int> input_shape;
    std::vector<int> output_shape;
    std::vector<int> paddings;
  };

  struct NchwPlan {
    std::vector<int> input_shape;
    std::vector<int> output_shape;
    int paddings[DIMENSION_4D * Num2] = {0};
    // (batch, channel, plane=H*W) for the format_transpose_func calls, from the NHWC shape.
    int input_batch{0};
    int input_channel{0};
    int input_plane{0};
    int output_batch{0};
    int output_channel{0};
    int output_plane{0};
  };

  struct TempBuffers {
    void *input_host{nullptr};
    void *output_host{nullptr};
    uint64_t input_ptr{0};
    uint64_t output_ptr{0};
  };

  int ValidateContract(int *rank) const;
  int ValidateTensorMetadata(const lite::Tensor *input, const lite::Tensor *paddings, const lite::Tensor *output) const;
  int ValidateShapeContract(const lite::Tensor *input, const lite::Tensor *paddings, const lite::Tensor *output,
                            int *rank) const;
  int ReadPaddings(int rank, std::vector<int> *paddings) const;
  int BuildOutputShape(const std::vector<int> &input_shape, const std::vector<int> &paddings,
                       std::vector<int> *output_shape) const;
  int BuildPlan(Plan *plan, bool require_data) const;
  int CheckRunPreconditions(Plan *plan) const;
  int ResolveDeviceBuffers(uint64_t *input_ptr, uint64_t *output_ptr, int *dtype) const;
  int ExecuteDirect(const Plan &plan, uint64_t input_ptr, uint64_t output_ptr, int dtype);
  int PrepareNchwPlan(const Plan &plan, NchwPlan *nchw_plan) const;
  int EnsureTempBuffer(const std::shared_ptr<lite::dsp::DSPAllocator> &allocator, size_t required_bytes, void **host,
                       size_t *capacity);
  int AllocateTempBuffers(const NchwPlan &nchw_plan, int dtype, TempBuffers *buffers);
  void FreeTempBuffers();
  int RunNchwPipeline(NchwPlan *nchw_plan, const TempBuffers &buffers, uint64_t input_ptr, uint64_t output_ptr,
                      int dtype);
  int ExecuteNhwc4d(const Plan &plan, uint64_t input_ptr, uint64_t output_ptr, int dtype);

  PadParameter *param_{nullptr};
  void *temp_input_host_{nullptr};
  void *temp_output_host_{nullptr};
  size_t temp_input_bytes_{0};
  size_t temp_output_bytes_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_PAD_FUSION_H_
