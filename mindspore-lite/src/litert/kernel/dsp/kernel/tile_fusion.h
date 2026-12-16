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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TILE_FUSION_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TILE_FUSION_H_

#include <cstddef>
#include <cstdint>
#include <vector>
#include "nnacl_c/tile_parameter.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
class TileFusionDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;
  ~TileFusionDSPKernel() override = default;

  int CheckSpecs() override;
  int Run() override;

 private:
  struct DeviceBuffers {
    uint64_t input_ptr{0};
    uint64_t output_ptr{0};
    size_t element_size{0};
    TypeId dtype{kTypeUnknown};
  };

  struct TileStep {
    std::vector<int> *shape{nullptr};
    uint64_t source_ptr{0};
    int axis{0};
    int multiple{1};
    size_t element_size{0};
    int dtype{0};
    bool write_output{false};
  };

  struct StepResult {
    uint64_t destination_ptr{0};
    void *destination_host{nullptr};
  };

  int ValidateContract(const TileParameter *param, std::vector<int> *input_shape, int *rank) const;
  int BuildPlan(std::vector<int> *axes, std::vector<int> *multiple_values, std::vector<int> *input_shape,
                bool require_data) const;
  int CheckRunPreconditions(std::vector<int> *axes, std::vector<int> *multiple_values,
                            std::vector<int> *input_shape) const;
  int ResolveDeviceBuffers(DeviceBuffers *buffers) const;
  int ExecutePlan(const std::vector<int> &axes, const std::vector<int> &multiple_values, std::vector<int> input_shape,
                  const DeviceBuffers &buffers);
  int ExecuteTileStep(const TileStep &step, uint64_t output_ptr, StepResult *result);
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_TILE_FUSION_H_
