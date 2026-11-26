/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "src/litert/inner_allocator.h"
#include <utility>
#include "src/common/log_adapter.h"
#include "src/common/utils.h"

namespace mindspore {
DefaultAllocator::DefaultAllocator(size_t aligned_size) {
  aligned_size_ = aligned_size;
  max_malloc_size_ = lite::GetMaxMallocSize();
}

DefaultAllocator::~DefaultAllocator() { Clear(); }

void DefaultAllocator::SetContext(const AllocatorContext &ctx) {
  lockFlag_ = ctx.lockFlag;
  shiftFactor_ = static_cast<unsigned>(ctx.shiftFactor);
}

void DefaultAllocator::Lock() {
  if (lockFlag_) {
    lock_.lock();
  }
}

void DefaultAllocator::UnLock() {
  if (lockFlag_) {
    lock_.unlock();
  }
}

bool DefaultAllocator::ReuseMemory(size_t free_size, size_t size) const {
  return free_size >= size &&
         (free_size <= (size >= UINT32_MAX / (1ul << shiftFactor_) ? UINT32_MAX : size << shiftFactor_));
}

void *DefaultAllocator::Malloc(size_t size) {
  Lock();
  if (size > max_malloc_size_) {
    MS_LOG(ERROR) << "MallocData out of max_size, size: " << size;
    UnLock();
    return nullptr;
  }
  if (this->total_size_ >= max_malloc_size_) {
    MS_LOG(ERROR) << "Memory pool is exhausted";
    UnLock();
    return nullptr;
  }
  auto iter = freeList_.lower_bound(size);
  if (iter != freeList_.end() && ReuseMemory(iter->second->size, size)) {
    auto membuf = iter->second;
    membuf->ref_count_ = 0;
    (void)freeList_.erase(iter);
    allocatedList_[membuf->buf] = membuf;
    UnLock();
    return membuf->buf;
  }

  std::unique_ptr<MemBuf> membuf(reinterpret_cast<MemBuf *>(malloc(sizeof(MemBuf) + size + aligned_size_)));
  if (membuf == nullptr) {
    MS_LOG(ERROR) << "malloc membuf return nullptr";
    UnLock();
    return nullptr;
  }
  this->total_size_ += size;
  membuf->ref_count_ = 0;
  membuf->size = size;
  membuf->buf = reinterpret_cast<char *>(
    (reinterpret_cast<uintptr_t>(membuf.get()) + sizeof(MemBuf) + aligned_size_ - 1) & (~(aligned_size_ - 1)));
  auto bufPtr = membuf->buf;
  allocatedList_[bufPtr] = membuf.release();
  UnLock();
  return bufPtr;
}

void *DefaultAllocator::MallocAlign(size_t size, size_t aligned_size) {
  if (aligned_size <= aligned_size_) {
    // The pool already guarantees aligned_size_ alignment.
    return Malloc(size);
  }
#ifdef _WIN32
  // _aligned_malloc'd memory would need _aligned_free, which Free's not-found path cannot
  // provide; decline so the dispatch reports a clean failure instead.
  return nullptr;
#else
  // Serve stronger alignment requests straight from the system aligned allocator, bypassing
  // the pool (whose alignment is weaker). The buffer is not registered in allocatedList_;
  // Free's not-found path releases it with free(), which is valid for posix_memalign'd
  // memory. MSLiteFreeAlign routes to FreeAlign, whose base default forwards to Free — this
  // posix-memalign flavor needs no FreeAlign override.
  void *buf = nullptr;
  if (posix_memalign(&buf, aligned_size, size) != 0) {
    return nullptr;
  }
  return buf;
#endif
}

void DefaultAllocator::Free(void *buf) {
  if (buf == nullptr) {
    return;
  }
  Lock();
  auto iter = allocatedList_.find(buf);
  if (iter != allocatedList_.end()) {
    auto membuf = iter->second;
    membuf->ref_count_ = 0;
    (void)allocatedList_.erase(iter);
    (void)freeList_.insert(std::make_pair(membuf->size, membuf));
    UnLock();
    return;
  }
  UnLock();
  free(buf);
}

int DefaultAllocator::RefCount(void *buf) {
  if (buf == nullptr) {
    return -1;
  }
  Lock();
  auto iter = allocatedList_.find(buf);
  if (iter != allocatedList_.end()) {
    auto membuf = iter->second;
    int ref_count = std::atomic_load(&membuf->ref_count_);
    UnLock();
    return ref_count;
  }
  UnLock();
  return -1;
}
int DefaultAllocator::SetRefCount(void *buf, int ref_count) {
  if (buf == nullptr) {
    return -1;
  }
  Lock();
  auto iter = allocatedList_.find(buf);
  if (iter != allocatedList_.end()) {
    auto membuf = iter->second;
    std::atomic_store(&membuf->ref_count_, ref_count);
    UnLock();
    return ref_count;
  }
  UnLock();
  return -1;
}
int DefaultAllocator::IncRefCount(void *buf, int ref_count) {
  if (buf == nullptr) {
    return -1;
  }
  Lock();
  auto iter = allocatedList_.find(buf);
  if (iter != allocatedList_.end()) {
    auto membuf = iter->second;
    auto ref = std::atomic_fetch_add(&membuf->ref_count_, ref_count);
    UnLock();
    return (ref + ref_count);
  }
  UnLock();
  return -1;
}
int DefaultAllocator::DecRefCount(void *buf, int ref_count) {
  if (buf == nullptr) {
    return -1;
  }
  Lock();
  auto iter = allocatedList_.find(buf);
  if (iter != allocatedList_.end()) {
    auto membuf = iter->second;
    auto ref = std::atomic_fetch_sub(&membuf->ref_count_, ref_count);
    UnLock();
    return (ref - ref_count);
  }
  UnLock();
  return -1;
}
void DefaultAllocator::Clear() {
  Lock();

  for (auto &it : allocatedList_) {
    free(it.second);
  }
  allocatedList_.clear();

  for (auto &it : freeList_) {
    free(it.second);
  }
  freeList_.clear();
  UnLock();
}
}  // namespace mindspore
