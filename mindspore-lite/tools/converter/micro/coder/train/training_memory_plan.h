/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_MEMORY_PLAN_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_MEMORY_PLAN_H_

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>
#include <vector>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/log.h"
#include "src/tensor.h"

namespace mindspore::lite::micro {

// Align train weight buffer offsets so typed runtime pointers do not point at unaligned data.
inline size_t TrainWeightAlignedOffset(size_t offset) {
  constexpr size_t kTrainWeightBufferAlignment = 4;
  return (offset + kTrainWeightBufferAlignment - 1) / kTrainWeightBufferAlignment * kTrainWeightBufferAlignment;
}

// Compute the RAM buffer size for train weights before generated files are emitted.
inline size_t TrainWeightBufferSize(const std::map<std::string, Tensor *> &saved_weights,
                                    const std::map<Tensor *, std::string> &tensors_map) {
  size_t offset = 0;
  for (const auto &item : saved_weights) {
    Tensor *tensor = item.second;
    if (tensor == nullptr || tensor->data() == nullptr) {
      continue;
    }
    auto tensor_iter = tensors_map.find(tensor);
    if (tensor_iter == tensors_map.end()) {
      continue;
    }
    if (item.first != tensor_iter->second + kWeightSuffixName) {
      continue;
    }
    offset = TrainWeightAlignedOffset(offset);
    offset += tensor->Size();
  }
  return TrainWeightAlignedOffset(offset);
}

// Backward tensor-gradient memory for one training coder.
// Size fields are fixed when the coder reports memory; the planner only fills offsets.
struct TrainingTensorMemory {
  TrainingTensorMemory() : dy_bytes(0), dx_bytes(0), dx_inplace(false) {}
  TrainingTensorMemory(size_t dy, size_t dx, bool inplace) : dy_bytes(dy), dx_bytes(dx), dx_inplace(inplace) {}

  bool NeedAlloc() const { return dy_bytes != 0 || dx_bytes != 0; }

  const size_t dy_bytes;
  const size_t dx_bytes;
  const bool dx_inplace;
  size_t dy_offset{0};
  size_t dx_offset{0};
};

// Tiling description for parameter-gradient workspace.
// Full dw/db sizes still describe the whole trainable parameter. This object only tells the planner how a temporary
// gradient buffer can be split when the kernel updates several output channels at a time.
struct TrainingParamGradTile {
  TrainingParamGradTile() = default;
  TrainingParamGradTile(size_t count, size_t dw_unit, size_t db_unit)
      : enabled(true), tile_count(count), dw_unit_bytes(dw_unit), db_unit_bytes(db_unit) {}

  bool NeedTile() const { return enabled; }
  size_t UnitBytes() const { return dw_unit_bytes + db_unit_bytes; }

  bool enabled{false};
  size_t tile_count{0};
  size_t dw_unit_bytes{0};
  size_t db_unit_bytes{0};
};

// Temporary parameter-gradient memory for one trainable operator.
// dw_bytes/db_bytes are full-gradient sizes. For tiled operators, tile_size decides the actual temp allocation.
struct TrainingParamGradMemory {
  TrainingParamGradMemory() : dw_bytes(0), db_bytes(0) {}
  TrainingParamGradMemory(size_t dw, size_t db, const TrainingParamGradTile &tile_param = TrainingParamGradTile())
      : dw_bytes(dw), db_bytes(db), tile(tile_param) {}

  bool NeedAlloc() const { return dw_bytes != 0 || db_bytes != 0; }
  bool NeedTile() const { return tile.NeedTile(); }
  size_t AllocDwBytes() const { return NeedTile() ? tile_size * tile.dw_unit_bytes : dw_bytes; }
  size_t AllocDbBytes() const { return NeedTile() ? tile_size * tile.db_unit_bytes : db_bytes; }
  size_t AllocBytes() const { return AllocDwBytes() + AllocDbBytes(); }

  const size_t dw_bytes;
  const size_t db_bytes;
  TrainingParamGradTile tile;
  size_t dw_offset{0};
  size_t db_offset{0};
  size_t tile_size{0};
};

// Temporary non-chain workspace for one operator.
// Size is fixed when reported; offset is filled by the planner.
struct TrainingScratchMemory {
  TrainingScratchMemory() : bytes(0) {}
  explicit TrainingScratchMemory(size_t scratch_bytes) : bytes(scratch_bytes) {}

  bool NeedAlloc() const { return bytes != 0; }

  const size_t bytes;
  size_t offset{0};
};

// Persistent optimizer state for one trainable operator, such as momentum buffers.
// This memory is not reported by coders. Finalize() derives it from param_grad and optimizer type.
struct TrainingOptimizerStateMemory {
  bool NeedAlloc() const { return bytes != 0; }

  size_t bytes{0};
  size_t offset{0};
};

// One operator's complete training memory object.
// base points to the shared training temp buffer and is filled after the planner allocates it.
struct TrainingMemoryInfo {
  TrainingMemoryInfo() = default;
  explicit TrainingMemoryInfo(const std::string &name) : op_name(name) {}
  TrainingMemoryInfo(const std::string &name, const TrainingTensorMemory &tensor_memory,
                     const TrainingParamGradMemory &param_grad_memory = TrainingParamGradMemory(),
                     const TrainingScratchMemory &scratch_memory = TrainingScratchMemory())
      : op_name(name), tensor(tensor_memory), param_grad(param_grad_memory), scratch(scratch_memory) {}

  std::string op_name;
  void *base{nullptr};
  TrainingTensorMemory tensor;
  TrainingParamGradMemory param_grad;
  TrainingScratchMemory scratch;
  TrainingOptimizerStateMemory optimizer_state;
};

// Collects training-only memory requirements before emitting backward code.
class TrainingMemoryPlan {
 public:
  // Record one operator's full training memory pressure.
  void RegisterMemory(const TrainingMemoryInfo &memory) { memories_.push_back(memory); }

  // Record the total bytes needed by m*_weight in generated train code.
  void SetTrainWeightBufferBytes(size_t bytes) { train_weight_buffer_bytes_ = bytes; }

  // Compute peak buffer sizes after all training coders have reported their requirements.
  int Finalize() {
    // Backward chain tensors are planned as a linear chain: current dx becomes the next op's dy. This first pass
    // computes the per-op live peak only. The planner does not run full lifetime analysis for branches,
    // multi-consumer tensors, or multiple input gradients.
    chain_buffer_bytes_ = 0;
    for (const auto &memory : memories_) {
      if (!memory.tensor.NeedAlloc()) {
        continue;
      }
      size_t required_bytes = 0;
      if (memory.tensor.dx_inplace) {
        if (memory.tensor.dy_bytes != memory.tensor.dx_bytes) {
          MS_LOG(ERROR) << "inplace training tensor requires equal dy/dx bytes, op: " << memory.op_name
                        << ", dy bytes: " << memory.tensor.dy_bytes << ", dx bytes: " << memory.tensor.dx_bytes;
          return RET_ERROR;
        }
        required_bytes = memory.tensor.dx_bytes;
      } else if (memory.tensor.dy_bytes == 0) {
        required_bytes = memory.tensor.dx_bytes;
      } else {
        required_bytes = memory.tensor.dy_bytes + memory.tensor.dx_bytes;
      }
      chain_buffer_bytes_ = std::max(chain_buffer_bytes_, required_bytes);
    }

    // Second pass assigns offsets with a head-tail ping-pong layout. Non-inplace dy and dx are placed at opposite
    // ends of the fixed chain buffer, so they cannot overlap as long as chain_buffer_bytes_ covers the largest
    // dy+dx requirement. Ordinary non-inplace ops flip the side because dx is passed to the next op as dy.
    bool dy_at_head = true;
    for (auto &memory : memories_) {
      if (!memory.tensor.NeedAlloc()) {
        continue;
      }
      if (memory.tensor.dy_bytes == 0) {
        memory.tensor.dy_offset = dy_at_head ? 0 : chain_buffer_bytes_ - memory.tensor.dx_bytes;
        memory.tensor.dx_offset = memory.tensor.dy_offset;
        continue;
      }
      if (memory.tensor.dx_inplace) {
        memory.tensor.dy_offset = dy_at_head ? 0 : chain_buffer_bytes_ - memory.tensor.dy_bytes;
        memory.tensor.dx_offset = memory.tensor.dy_offset;
      } else {
        memory.tensor.dy_offset = dy_at_head ? 0 : chain_buffer_bytes_ - memory.tensor.dy_bytes;
        memory.tensor.dx_offset = dy_at_head ? chain_buffer_bytes_ - memory.tensor.dx_bytes : 0;
        dy_at_head = !dy_at_head;
      }
    }

    // Parameter gradients are temporary per-op workspaces. Only one backward op runs at a time, so non-tiled ops
    // define the reusable [dw][db] peak. Tiled ops then fit their tile_size into that budget. If every param-grad
    // user is tiled, the budget is at least one tile from the largest tiled op, so generated code can always run.
    grad_buffer_bytes_ = 0;
    for (const auto &memory : memories_) {
      if (!memory.param_grad.NeedAlloc() || memory.param_grad.NeedTile()) {
        continue;
      }
      grad_buffer_bytes_ = std::max(grad_buffer_bytes_, memory.param_grad.dw_bytes + memory.param_grad.db_bytes);
    }
    for (const auto &memory : memories_) {
      if (!memory.param_grad.NeedAlloc() || !memory.param_grad.NeedTile()) {
        continue;
      }
      MS_CHECK_TRUE_MSG(memory.param_grad.tile.tile_count != 0, RET_ERROR,
                        "tiled param grad requires non-zero tile count.");
      MS_CHECK_TRUE_MSG(memory.param_grad.tile.UnitBytes() != 0, RET_ERROR,
                        "tiled param grad requires non-zero tile unit bytes.");
      grad_buffer_bytes_ = std::max(grad_buffer_bytes_, memory.param_grad.tile.UnitBytes());
    }
    const size_t grad_base = chain_buffer_bytes_;
    for (auto &memory : memories_) {
      if (!memory.param_grad.NeedAlloc()) {
        continue;
      }
      if (memory.param_grad.NeedTile()) {
        memory.param_grad.tile_size =
          std::min(memory.param_grad.tile.tile_count, grad_buffer_bytes_ / memory.param_grad.tile.UnitBytes());
        MS_CHECK_TRUE_MSG(memory.param_grad.tile_size != 0, RET_ERROR, "tiled param grad tile size is zero.");
      }
      memory.param_grad.dw_offset = grad_base;
      memory.param_grad.db_offset = grad_base + memory.param_grad.AllocDwBytes();
    }

    // Scratch is also temporary and operator-local, so all scratch users share one largest block after param grads.
    scratch_buffer_bytes_ = 0;
    for (const auto &memory : memories_) {
      scratch_buffer_bytes_ = std::max(scratch_buffer_bytes_, memory.scratch.bytes);
    }
    const size_t scratch_base = chain_buffer_bytes_ + grad_buffer_bytes_;
    for (auto &memory : memories_) {
      if (!memory.scratch.NeedAlloc()) {
        continue;
      }
      memory.scratch.offset = scratch_base;
    }

    // Optimizer state and train weight buffers are persistent across training steps. Optimizer state is derived from
    // optimizer type; for SGDWithMomentum, every trainable parameter needs one float momentum slot, so the state size
    // matches the float dw/db gradients. Persistent sections are placed after all reusable temp sections and assigned
    // by accumulation instead of max-reuse.
    optimizer_state_bytes_ = 0;
    const size_t optimizer_state_base = chain_buffer_bytes_ + grad_buffer_bytes_ + scratch_buffer_bytes_;
    const auto optimizer = Configurator::GetInstance()->train_param().optimizer;
    for (auto &memory : memories_) {
      memory.optimizer_state.bytes = OptimizerStateBytes(optimizer, memory.param_grad);
      if (!memory.optimizer_state.NeedAlloc()) {
        continue;
      }
      memory.optimizer_state.offset = optimizer_state_base + optimizer_state_bytes_;
      optimizer_state_bytes_ += memory.optimizer_state.bytes;
    }
    train_weight_buffer_offset_ = optimizer_state_base + optimizer_state_bytes_;
    return RET_OK;
  }

  // Attach the shared training temp buffer base to every planned operator memory object.
  void SetBase(void *base) {
    for (auto &memory : memories_) {
      memory.base = base;
    }
  }

  size_t chain_buffer_bytes() const { return chain_buffer_bytes_; }
  size_t grad_buffer_bytes() const { return grad_buffer_bytes_; }
  size_t scratch_buffer_bytes() const { return scratch_buffer_bytes_; }
  size_t optimizer_state_offset() const { return total_temp_bytes(); }
  size_t optimizer_state_bytes() const { return optimizer_state_bytes_; }
  size_t train_weight_buffer_bytes() const { return train_weight_buffer_bytes_; }
  size_t train_weight_buffer_offset() const { return train_weight_buffer_offset_; }
  size_t total_temp_bytes() const { return chain_buffer_bytes_ + grad_buffer_bytes_ + scratch_buffer_bytes_; }
  size_t total_train_bytes() const { return total_temp_bytes() + optimizer_state_bytes_ + train_weight_buffer_bytes_; }

  const std::vector<TrainingMemoryInfo> &memories() const { return memories_; }

  // Return this op's planned memory object, or nullptr if the op did not report training memory.
  const TrainingMemoryInfo *GetMemory(const std::string &op_name) const {
    auto iter = std::find_if(memories_.begin(), memories_.end(),
                             [&op_name](const TrainingMemoryInfo &memory) { return memory.op_name == op_name; });
    return iter == memories_.end() ? nullptr : &(*iter);
  }

 private:
  static size_t OptimizerStateBytes(OptimizerType optimizer, const TrainingParamGradMemory &param_grad) {
    if (!param_grad.NeedAlloc()) {
      return 0;
    }
    switch (optimizer) {
      case Optimizer_SGDWithMomentum:
        return param_grad.dw_bytes + param_grad.db_bytes;
      default:
        return 0;
    }
  }

  std::vector<TrainingMemoryInfo> memories_;
  size_t chain_buffer_bytes_{0};
  size_t grad_buffer_bytes_{0};
  size_t scratch_buffer_bytes_{0};
  size_t optimizer_state_bytes_{0};
  size_t train_weight_buffer_bytes_{0};
  size_t train_weight_buffer_offset_{0};
};
}  // namespace mindspore::lite::micro

#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_TRAINING_MEMORY_PLAN_H_
