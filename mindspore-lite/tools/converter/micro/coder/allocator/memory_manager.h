/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_ALLOCATOR_MEMORY_MANAGER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_ALLOCATOR_MEMORY_MANAGER_H_

#include <map>
#include <vector>
#include <memory>
#include <utility>
#include "src/tensor.h"
#include "tools/converter/micro/coder/train/training_memory_object.h"

namespace mindspore::lite::micro {
class OperatorCoder;

enum Status { kUnused = 0, kReused = 1 };

class Membuf {
 public:
  Membuf(Status status, size_t size, size_t offset) : status_(status), size_(size), offset_(offset) {}
  Membuf(Tensor *key, Status status, size_t size, size_t offset)
      : key_(key), status_(status), size_(size), offset_(offset) {}
  ~Membuf() = default;
  Tensor *key_ = nullptr;
  TrainingMemoryObjectId training_object_id_{static_cast<TrainingMemoryObjectId>(-1)};
  Status status_;
  size_t size_;
  size_t offset_;
};
using MembufPtr = std::shared_ptr<Membuf>;

class MemoryManager {
 public:
  MemoryManager() = default;
  ~MemoryManager() = default;

  int AssignMemory(const std::vector<std::unique_ptr<OperatorCoder>> &nodes, const std::vector<Tensor *> &inputs,
                   const std::vector<Tensor *> &outputs);
  // Training entry based on explicit TrainingGraph lifetimes. It does not use or mutate Tensor::ref_count, so the
  // existing inference allocation path remains unchanged.
  int AssignMemory(std::vector<TrainingMemoryObject> *objects, size_t *reusable_bytes, size_t *persistent_bytes);
  size_t GetAllocatedSize() const;
  std::map<Tensor *, size_t> variables_offset() { return variables_offset_; }
  // view-op outputs that alias a graph input (name-level, resolved by the allocator)
  std::map<Tensor *, Tensor *> input_view_aliases() { return input_view_aliases_; }

 private:
  bool TryAssignView(const std::unique_ptr<OperatorCoder> &node, bool is_input);
  void AssignOutputs(const std::unique_ptr<OperatorCoder> &node, bool is_input);
  void ReleaseInputs(const std::unique_ptr<OperatorCoder> &node, const std::vector<Tensor *> &outputs);

  void SplitMembuf(size_t index, size_t size);
  void MergeMembuf();
  void UpdataMembufInfo(const MembufPtr &membuf, Tensor *key);
  void AssignNewMembuf(Tensor *key, size_t size);
  void ReuseExistedMembuf(size_t index, Tensor *key, size_t size);

  std::map<size_t, size_t> GetReusableMembufMap(size_t size);

  void StoreMembufListInfo(const std::unique_ptr<OperatorCoder> &node);

 private:
  std::vector<MembufPtr> membuf_list_;
  std::vector<std::pair<size_t, std::vector<MembufPtr>>> all_membuf_list_info_;
  std::map<Tensor *, size_t> variables_offset_;
  std::map<Tensor *, Tensor *> input_view_aliases_;
};
}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_ALLOCATOR_MEMORY_MANAGER_H_
