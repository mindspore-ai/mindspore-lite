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

#include "tools/converter/micro/coder/allocator/memory_manager.h"
#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <vector>
#include "nnacl_c/op_base.h"
#include "tools/converter/micro/coder/opcoders/op_coder.h"
#include "tools/converter/micro/coder/utils/coder_utils.h"
#include "schema/inner/model_generated.h"

namespace mindspore::lite::micro {
constexpr auto kDefaultMemAlignSize = 8;
constexpr auto kDefaultMemRemainder = 32;
constexpr auto kNum2 = 2;

static const std::set<int> kViewOpTypes = {
  schema::PrimitiveType_Reshape,    schema::PrimitiveType_Squeeze, schema::PrimitiveType_Unsqueeze,
  schema::PrimitiveType_ExpandDims, schema::PrimitiveType_Flatten,
};

static size_t AlignMemorySize(size_t size) {
  return ((size + kDefaultMemAlignSize - 1) / kDefaultMemAlignSize) * kDefaultMemAlignSize;
}

int MemoryManager::AssignMemory(const std::vector<std::unique_ptr<OperatorCoder>> &nodes,
                                const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
  for (const auto &node : nodes) {
    const auto &operands = node->input_tensors();
    // Only the data operand can back a view. A graph input used as axes does not own the data.
    const bool is_input =
      !operands.empty() && std::find(inputs.begin(), inputs.end(), operands.front()) != inputs.end();
    AssignOutputs(node, is_input);
    StoreMembufListInfo(node);
    // Training backward code needs forward activations, so do not reuse their buffers.
    if (Configurator::GetInstance()->code_mode() == CodeMode::Train) {
      continue;
    }
    ReleaseInputs(node, outputs);
  }
  return RET_OK;
}

int MemoryManager::AssignMemory(std::vector<TrainingMemoryObject> *objects, size_t *reusable_bytes,
                                size_t *persistent_bytes) {
  MS_CHECK_TRUE_MSG(objects != nullptr, RET_NULL_PTR, "training memory objects are nullptr.");
  MS_CHECK_TRUE_MSG(reusable_bytes != nullptr, RET_NULL_PTR, "reusable training memory bytes are nullptr.");
  MS_CHECK_TRUE_MSG(persistent_bytes != nullptr, RET_NULL_PTR, "persistent training memory bytes are nullptr.");
  membuf_list_.clear();
  all_membuf_list_info_.clear();
  variables_offset_.clear();
  *reusable_bytes = 0;
  *persistent_bytes = 0;

  std::vector<TrainingMemoryObjectId> reusable_object_ids;
  for (size_t object_index = 0; object_index < objects->size(); ++object_index) {
    const auto &object = objects->at(object_index);
    MS_CHECK_TRUE_MSG(object.id == object_index, RET_ERROR,
                      "training memory object id does not match its stable index.");
    if (object.lifetime == TrainingMemoryLifetimeKind::kTemporary ||
        object.lifetime == TrainingMemoryLifetimeKind::kStepPersistent) {
      reusable_object_ids.emplace_back(object.id);
    } else if (object.lifetime == TrainingMemoryLifetimeKind::kModelPersistent) {
      *persistent_bytes = AlignMemorySize(*persistent_bytes);
      MS_CHECK_TRUE_MSG(AlignMemorySize(object.bytes) <= std::numeric_limits<size_t>::max() - *persistent_bytes,
                        RET_ERROR, "persistent training memory size overflows.");
      *persistent_bytes += AlignMemorySize(object.bytes);
    }
  }
  std::sort(reusable_object_ids.begin(), reusable_object_ids.end(), [objects](auto lhs, auto rhs) {
    const auto &lhs_object = objects->at(lhs);
    const auto &rhs_object = objects->at(rhs);
    return lhs_object.first_use == rhs_object.first_use ? lhs_object.id < rhs_object.id
                                                        : lhs_object.first_use < rhs_object.first_use;
  });

  const auto invalid_object_id = static_cast<TrainingMemoryObjectId>(-1);
  for (auto object_id : reusable_object_ids) {
    MS_CHECK_TRUE_MSG(object_id < objects->size(), RET_ERROR, "training memory object id is out of range.");
    auto &object = objects->at(object_id);
    MS_CHECK_TRUE_MSG(object.last_use >= object.first_use, RET_ERROR,
                      "training memory lifetime is invalid: " << object.name);
    for (auto &membuf : membuf_list_) {
      if (membuf->status_ != kReused || membuf->training_object_id_ == invalid_object_id) {
        continue;
      }
      MS_CHECK_TRUE_MSG(membuf->training_object_id_ < objects->size(), RET_ERROR,
                        "active training memory object id is out of range.");
      const auto &active_object = objects->at(membuf->training_object_id_);
      if (active_object.last_use < object.first_use) {
        membuf->status_ = kUnused;
        membuf->training_object_id_ = invalid_object_id;
      }
    }
    MergeMembuf();

    const size_t aligned_size = AlignMemorySize(object.bytes);
    auto reusable_map = GetReusableMembufMap(aligned_size);
    if (reusable_map.empty()) {
      const size_t offset = GetAllocatedSize();
      auto membuf = std::make_shared<Membuf>(kReused, aligned_size, offset);
      MS_CHECK_PTR(membuf);
      membuf->training_object_id_ = object.id;
      membuf_list_.emplace_back(std::move(membuf));
      object.offset = offset;
    } else {
      const size_t membuf_index = reusable_map.begin()->second;
      auto membuf = membuf_list_.at(membuf_index);
      membuf->status_ = kReused;
      membuf->key_ = nullptr;
      membuf->training_object_id_ = object.id;
      object.offset = membuf->offset_;
      if (membuf->size_ > aligned_size) {
        SplitMembuf(membuf_index, aligned_size);
      }
    }
  }
  *reusable_bytes = GetAllocatedSize();
  return RET_OK;
}

void MemoryManager::StoreMembufListInfo(const std::unique_ptr<OperatorCoder> &node) {
  std::vector<MembufPtr> temp;
  for (const auto &membuf : membuf_list_) {
    auto buf = std::make_shared<Membuf>(membuf->key_, membuf->status_, membuf->size_, membuf->offset_);
    buf->training_object_id_ = membuf->training_object_id_;
    temp.emplace_back(buf);
  }
  auto info = std::make_pair(node->node_index(), temp);
  all_membuf_list_info_.emplace_back(info);
}

size_t MemoryManager::GetAllocatedSize() const {
  if (membuf_list_.empty()) {
    return 0;
  }
  return membuf_list_.back()->offset_ + membuf_list_.back()->size_;
}

static bool IsNoopTranspose(const std::unique_ptr<OperatorCoder> &node) {
  if (node->type() != schema::PrimitiveType_Transpose) {
    return false;
  }
  const auto &outputs = node->output_tensors();
  return !outputs.empty() && CanSkipTranspose(node->input_tensors(), outputs.front());
}

bool MemoryManager::TryAssignView(const std::unique_ptr<OperatorCoder> &node, bool is_input) {
  if (Configurator::GetInstance()->dynamic_shape() || node->input_tensors().empty() ||
      node->output_tensors().size() != 1 || (kViewOpTypes.count(node->type()) == 0 && !IsNoopTranspose(node))) {
    return false;
  }
  auto *input = node->input_tensors().front();
  auto *output = node->output_tensors().front();
  if (input == nullptr || output == nullptr || input->ref_count() != 1 || input->Size() != output->Size()) {
    return false;
  }
  auto alias = input_view_aliases_.find(input);
  if (is_input || alias != input_view_aliases_.end()) {
    input_view_aliases_[output] = is_input ? input : alias->second;
    return true;
  }
  auto offset = variables_offset_.find(input);
  auto block = std::find_if(membuf_list_.begin(), membuf_list_.end(),
                            [input](const MembufPtr &item) { return item->key_ == input; });
  if (offset == variables_offset_.end() || block == membuf_list_.end()) {
    return false;
  }
  variables_offset_[output] = offset->second;
  (*block)->key_ = output;
  return true;
}

void MemoryManager::AssignOutputs(const std::unique_ptr<OperatorCoder> &node, bool is_input) {
  CHECK_NULL_RETURN_VOID(node);
  if (TryAssignView(node, is_input)) {
    return;
  }
  for (const auto &output : node->output_tensors()) {
    if (output == nullptr) {
      MS_LOG(ERROR) << "output tensor is nullptr";
      return;
    }
    size_t size = AlignMemorySize(output->Size());
    std::map<size_t, size_t> size_map = GetReusableMembufMap(size);
    if (size_map.empty()) {
      AssignNewMembuf(output, size);
    } else {
      size_t membuf_index = size_map.begin()->second;
      ReuseExistedMembuf(membuf_index, output, size);
    }
  }
}

void MemoryManager::ReleaseInputs(const std::unique_ptr<OperatorCoder> &node, const std::vector<Tensor *> &outputs) {
  // release node input and workspace
  for (const auto &input : node->input_tensors()) {
    if (input == nullptr) {
      MS_LOG(ERROR) << "input tensor is nullptr";
      return;
    }
    if (input->category() != Category::VAR && input->data() != nullptr) {
      continue;
    }
    bool is_output =
      std::any_of(outputs.begin(), outputs.end(), [&input](const Tensor *tensor) { return tensor == input; });
    if (is_output) {
      continue;
    }
    input->DecRefCount();
    if (input->ref_count() > 0) {
      continue;
    }
    auto item = std::find_if(membuf_list_.begin(), membuf_list_.end(),
                             [input](const MembufPtr &membuf) { return membuf->key_ == input; });
    if (item == membuf_list_.end()) {
      continue;
    }
    auto membuf = *item;
    membuf->status_ = kUnused;
  }
  MergeMembuf();
}

void MemoryManager::AssignNewMembuf(Tensor *key, size_t size) {
  MS_LOG(DEBUG) << "assign new membuf: " << size;
  size_t offset = GetAllocatedSize();
  auto membuf = std::make_shared<Membuf>(key, kReused, size, offset);
  MS_CHECK_PTR_IF_NULL(membuf);
  membuf_list_.push_back(membuf);
  variables_offset_.insert(std::make_pair(key, offset));
}

void MemoryManager::ReuseExistedMembuf(size_t index, Tensor *key, size_t size) {
  MembufPtr membuf = membuf_list_[index];
  UpdataMembufInfo(membuf, key);
  if (membuf->size_ > size) {
    SplitMembuf(index, size);
  }
}

void MemoryManager::UpdataMembufInfo(const MembufPtr &membuf, Tensor *key) {
  membuf->status_ = kReused;
  membuf->key_ = key;
  variables_offset_.insert(std::make_pair(key, membuf->offset_));
}

void MemoryManager::SplitMembuf(size_t index, size_t size) {
  if (index >= membuf_list_.size()) {
    MS_LOG(ERROR) << "Index out of vector range.";
    return;
  }
  auto membuf = membuf_list_[index];
  size_t bias = membuf->size_ - size;
  if (bias < kDefaultMemRemainder) {
    return;  // Res is too smallTensor
  }
  membuf->size_ = size;
  auto new_membuf = std::make_shared<Membuf>(kUnused, bias, membuf->offset_ + membuf->size_);
  MS_CHECK_PTR_IF_NULL(new_membuf);
  membuf_list_.insert(membuf_list_.begin() + index + 1, new_membuf);
}

void MemoryManager::MergeMembuf() {
  if (membuf_list_.empty()) {
    return;
  }
  std::vector<MembufPtr> temp;
  bool is_continue = false;
  for (const auto &membuf : membuf_list_) {
    if (membuf->status_ == kReused) {
      temp.emplace_back(membuf);
      is_continue = false;
    } else {
      if (!is_continue) {
        temp.emplace_back(membuf);
        is_continue = true;
      } else {
        temp[temp.size() - 1]->size_ = temp[temp.size() - 1]->size_ + membuf->size_;
      }
    }
  }
  membuf_list_ = temp;
}

std::map<size_t, size_t> MemoryManager::GetReusableMembufMap(size_t size) {
  std::map<size_t, size_t> size_map;
  for (size_t i = 0; i < membuf_list_.size(); ++i) {
    auto membuf = membuf_list_[i];
    if (membuf->status_ == kUnused && membuf->size_ >= size) {
      (void)size_map.insert(std::make_pair(membuf->size_, i));
    }
  }
  return size_map;
}
}  // namespace mindspore::lite::micro
