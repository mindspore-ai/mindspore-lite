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

#include "src/litert/allocator_dispatch.h"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <atomic>
#include <mutex>
#include <memory>
#include <vector>
#if defined(_WIN32)
#include <malloc.h>  // _aligned_malloc / _aligned_free
#endif
#include "include/api/allocator.h"
#include "src/common/log_adapter.h"
#include "src/litert/inner_allocator.h"

namespace {
// Hot paths (MSLiteMalloc/MSLiteFree under ParallelLaunch) read a bare atomic pointer; the shared_ptr
// keepalive keeps it from dangling. SetGlobalAllocator swaps both under the mutex.
std::shared_ptr<mindspore::Allocator> &GlobalAllocatorKeepalive() {
  static std::shared_ptr<mindspore::Allocator> g_keepalive;
  return g_keepalive;
}

std::atomic<mindspore::Allocator *> &GlobalAllocatorRaw() {
  static std::atomic<mindspore::Allocator *> g_raw{nullptr};
  return g_raw;
}

std::mutex &GlobalMutex() {
  static std::mutex g_mutex;
  return g_mutex;
}

mindspore::Allocator *GetAllocatorFast() { return GlobalAllocatorRaw().load(std::memory_order_acquire); }

// Registry of allocators created and owned by the framework itself (for example the
// process-level DynamicMemAllocator from ModelPool). These allocators are injected into
// a Context by the framework rather than by the user, so ContextUtils::Convert must not
// mistake them for a user-injected full-takeover hook and register them as the global
// allocator. Weak references avoid extending the lifetime of the allocators.
std::mutex &FrameworkOwnedMutex() {
  static std::mutex g_mutex;
  return g_mutex;
}

std::vector<std::weak_ptr<mindspore::Allocator>> &FrameworkOwnedRegistry() {
  static std::vector<std::weak_ptr<mindspore::Allocator>> g_registry;
  return g_registry;
}
}  // namespace

extern "C" {
void *MSLiteMalloc(size_t size) {
  if (size > mindspore::MAX_MALLOC_SIZE) {
    MS_LOG(ERROR) << "The malloc size " << size << " exceeds the max limit " << mindspore::MAX_MALLOC_SIZE;
    return nullptr;
  }
  const size_t validated_size = size;  // bounded by the MAX_MALLOC_SIZE check above
  auto *allocator = GetAllocatorFast();
  if (allocator != nullptr) {
    return allocator->Malloc(validated_size);
  }
  return malloc(validated_size);
}

void MSLiteFree(void *ptr) {
  if (ptr == nullptr) {
    return;
  }
  auto *allocator = GetAllocatorFast();
  if (allocator != nullptr) {
    allocator->Free(ptr);
    return;
  }
  free(ptr);
}

int MSLiteMallocAlign(void **pointer, size_t align, size_t size) {
  if (pointer == nullptr) {
    return -1;
  }
  *pointer = nullptr;
  if (size == 0) {
    return 0;
  }
  if (align < sizeof(void *) || (align & (align - 1)) != 0) {
    align = sizeof(void *);
  }
  // Aligned consumers (packed weights, arena, 64B AVX-512/NEON) must not receive a
  // malloc-level-aligned buffer — that corrupts the heap. So the request goes to the
  // allocator's MallocAlign override only (never the one-argument Malloc); an allocator
  // without the override (nullptr) fails cleanly instead of silently mixing ownership with
  // the system path at MSLiteFreeAlign.
  auto *allocator = GetAllocatorFast();
  if (allocator != nullptr) {
    void *p = allocator->MallocAlign(size, align);
    if (p == nullptr) {
      MS_LOG(ERROR) << "The registered allocator does not serve aligned requests "
                    << "(implement MallocAlign(size, aligned_size)); size: " << size << ", align: " << align;
      return -1;
    }
    if ((reinterpret_cast<uintptr_t>(p) & (align - 1)) != 0) {
      allocator->FreeAlign(p);
      return -1;
    }
    *pointer = p;
    return 0;
  }
#ifdef _WIN32
  void *p = _aligned_malloc(size, align);
  if (p == nullptr) {
    return -1;
  }
  *pointer = p;
  return 0;
#else
  return posix_memalign(pointer, align, size);
#endif
}

void MSLiteFreeAlign(void *ptr) {
  if (ptr == nullptr) {
    return;
  }
  auto *allocator = GetAllocatorFast();
  if (allocator != nullptr) {
    allocator->FreeAlign(ptr);
    return;
  }
#ifdef _WIN32
  _aligned_free(ptr);
#else
  free(ptr);
#endif
}
}

namespace mindspore {
void SetGlobalAllocator(const std::shared_ptr<Allocator> &allocator) {
  std::lock_guard<std::mutex> lock(GlobalMutex());
  GlobalAllocatorRaw().store(allocator.get(), std::memory_order_release);
  GlobalAllocatorKeepalive() = allocator;
}

std::shared_ptr<Allocator> GetGlobalAllocator() {
  std::lock_guard<std::mutex> lock(GlobalMutex());
  return GlobalAllocatorKeepalive();
}

bool SetGlobalAllocatorIfAbsent(const std::shared_ptr<Allocator> &allocator) {
  std::lock_guard<std::mutex> lock(GlobalMutex());
  if (GlobalAllocatorKeepalive() != nullptr) {
    return false;
  }
  GlobalAllocatorRaw().store(allocator.get(), std::memory_order_release);
  GlobalAllocatorKeepalive() = allocator;
  return true;
}

void TagAllocatorAsFrameworkOwned(const std::shared_ptr<Allocator> &allocator) {
  if (allocator == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(FrameworkOwnedMutex());
  auto &registry = FrameworkOwnedRegistry();
  // Drop stale entries first so the registry cannot grow unbounded across allocator lifetimes.
  (void)registry.erase(std::remove_if(registry.begin(), registry.end(),
                                      [](const std::weak_ptr<Allocator> &entry) { return entry.expired(); }),
                       registry.end());
  auto already_tagged =
    std::any_of(registry.begin(), registry.end(),
                [&allocator](const std::weak_ptr<Allocator> &entry) { return entry.lock() == allocator; });
  if (already_tagged) {
    return;
  }
  registry.push_back(allocator);
}

bool IsAllocatorFrameworkOwned(const std::shared_ptr<Allocator> &allocator) {
  if (allocator == nullptr) {
    return false;
  }
  std::lock_guard<std::mutex> lock(FrameworkOwnedMutex());
  const auto &registry = FrameworkOwnedRegistry();
  return std::any_of(registry.begin(), registry.end(),
                     [&allocator](const std::weak_ptr<Allocator> &entry) { return entry.lock() == allocator; });
}
}  // namespace mindspore
