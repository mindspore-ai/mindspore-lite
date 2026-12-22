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

#include <sys/mman.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include "common/common_test.h"
#include "include/api/allocator.h"
#include "include/api/context.h"
#include "include/api/model.h"
#include "include/api/status.h"
#include "include/api/types.h"
#include "src/common/mmap_utils.h"
#include "src/litert/allocator_dispatch.h"
#include "src/litert/cxx_api/converters.h"
#include "src/litert/inner_allocator.h"
#include "src/litert/lite_model.h"

namespace mindspore {
namespace {

// CountingAllocator: std::malloc/std::free-backed allocator with per-buffer ref counts (the
// Tensor::FreeData ref-count protocol — stub counters caused use-after-free/double-free in an
// earlier revision) and a posix_memalign-backed aligned override counted separately. The
// misalign_on_purpose mode serves a deterministically misaligned interior pointer to verify
// the dispatch guard; its release must return to the block base (misalign_bases_).
class CountingAllocator : public mindspore::Allocator {
 public:
  CountingAllocator() = default;
  ~CountingAllocator() override = default;

  void *Malloc(size_t size) override {
    void *ptr = std::malloc(size);  // malloc(0) yields a unique freeable pointer, like the platform
    if (ptr != nullptr) {
      std::lock_guard<std::mutex> lock(mutex_);
      ++malloc_count_;
      ref_counts_[ptr] = 1;
    }
    return ptr;
  }

  // Aligned takeover override (full-takeover contract, see include/api/allocator.h).
  void *MallocAlign(size_t size, size_t aligned_size) override {
    if (!misalign_on_purpose_.load()) {
      void *ptr = nullptr;
      if (posix_memalign(&ptr, aligned_size, size) != 0) {
        return nullptr;
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++align_malloc_count_;
        last_align_ = aligned_size;
        ref_counts_[ptr] = 1;
      }
      return ptr;
    }
    void *base = std::malloc(size + aligned_size);
    if (base == nullptr) {
      return nullptr;
    }
    auto addr = reinterpret_cast<uintptr_t>(base);
    size_t delta = ((addr & (aligned_size - 1)) == 0) ? 1 : ((addr & (aligned_size - 1)) == aligned_size - 1 ? 2 : 1);
    void *p = reinterpret_cast<void *>(addr + delta);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++align_malloc_count_;
      ++misaligned_served_;
      last_align_ = aligned_size;
      misalign_bases_[p] = base;
    }
    return p;
  }

  void Free(void *ptr) override {
    if (ptr == nullptr) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++free_count_;
      (void)ref_counts_.erase(ptr);
      auto it = misalign_bases_.find(ptr);
      if (it != misalign_bases_.end()) {
        std::free(it->second);  // release the misaligned-mode block base, not the interior ptr
        misalign_bases_.erase(it);
        return;
      }
    }
    std::free(ptr);
  }

  // RefCount(nullptr) must return a non-sentinel value so the framework does not misclassify
  // this allocator as Runtime/Static/OpenCL (src/tensor.h sentinels 0x9999 / -271964 / -10000),
  // which would skip freeing.
  int RefCount(void *ptr) override {
    if (ptr == nullptr) {
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ref_counts_.find(ptr);
    return it == ref_counts_.end() ? -1 : it->second;
  }

  int SetRefCount(void *ptr, int ref_count) override {
    if (ptr == nullptr) {
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ref_counts_[ptr] = ref_count;
    return ref_count;
  }

  int IncRefCount(void *ptr, int ref_count) override {
    if (ptr == nullptr) {
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ref_counts_.find(ptr);
    if (it == ref_counts_.end()) {
      return -1;  // foreign buffer (not allocated here); owners keep own_data == false for these
    }
    it->second += ref_count;
    return it->second;
  }

  int DecRefCount(void *ptr, int ref_count) override {
    if (ptr == nullptr) {
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ref_counts_.find(ptr);
    if (it == ref_counts_.end()) {
      return 1;  // foreign buffer: positive return stops Tensor::FreeData from releasing it
    }
    it->second -= ref_count;
    return it->second;
  }

  size_t malloc_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return malloc_count_;
  }
  size_t align_malloc_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return align_malloc_count_;
  }
  size_t free_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return free_count_;
  }
  size_t last_align() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_align_;
  }
  size_t misaligned_served() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return misaligned_served_;
  }
  void set_misalign_on_purpose(bool on) { misalign_on_purpose_.store(on); }

  // Zero the counters (per-phase statistics isolation); the ref-count table is unaffected.
  void Reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    malloc_count_ = 0;
    align_malloc_count_ = 0;
    free_count_ = 0;
    last_align_ = 0;
    misaligned_served_ = 0;
  }

 private:
  mutable std::mutex mutex_;
  size_t malloc_count_ = 0;
  size_t align_malloc_count_ = 0;
  size_t free_count_ = 0;
  size_t last_align_ = 0;
  size_t misaligned_served_ = 0;
  std::atomic<bool> misalign_on_purpose_{false};
  std::unordered_map<void *, int> ref_counts_;
  std::unordered_map<void *, void *> misalign_bases_;
};

// FailAfterAllocator: lets `fail_after` framework allocations succeed, then answers nullptr for
// every later Malloc. A valid model therefore fails CompileGraph after operator parameters (and
// whatever else consumed the allowed allocations) were actually handed out, which forces the
// failed-Build teardown to release live buffers. Only the plain Malloc route is gated; aligned
// (packed-weight) requests keep succeeding. The snapshot taken when the injected failure fires
// records how many buffers had been handed out and were still live at that instant, which shows
// the failure landed on a compile stage that held framework resources, not on import.
class FailAfterAllocator : public CountingAllocator {
 public:
  void *Malloc(size_t size) override {
    int64_t remaining = fail_after_.load(std::memory_order_relaxed);
    if (remaining == 0) {
      size_t successful = successful_allocs_.load(std::memory_order_relaxed);
      int64_t live = live_allocs_.load(std::memory_order_relaxed);
      if (failed_allocs_.fetch_add(1, std::memory_order_relaxed) == 0) {
        successful_at_failure_.store(successful, std::memory_order_relaxed);
        live_at_failure_.store(live, std::memory_order_relaxed);
      }
      return nullptr;
    }
    if (remaining > 0) {
      fail_after_.store(remaining - 1, std::memory_order_relaxed);
    }
    auto ptr = CountingAllocator::Malloc(size);
    if (ptr != nullptr) {
      successful_allocs_.fetch_add(1, std::memory_order_relaxed);
      live_allocs_.fetch_add(1, std::memory_order_relaxed);
    }
    return ptr;
  }

  void *MallocAlign(size_t size, size_t aligned_size) override {
    auto ptr = CountingAllocator::MallocAlign(size, aligned_size);
    if (ptr != nullptr) {
      live_allocs_.fetch_add(1, std::memory_order_relaxed);
    }
    return ptr;
  }

  void Free(void *ptr) override {
    if (ptr != nullptr) {
      live_allocs_.fetch_sub(1, std::memory_order_relaxed);
    }
    CountingAllocator::Free(ptr);
  }

  void SetFailAfter(int64_t successful_allocs) { fail_after_.store(successful_allocs, std::memory_order_relaxed); }
  size_t failed_allocs() const { return failed_allocs_.load(std::memory_order_relaxed); }
  size_t successful_at_failure() const { return successful_at_failure_.load(std::memory_order_relaxed); }
  int64_t live_at_failure() const { return live_at_failure_.load(std::memory_order_relaxed); }

 private:
  std::atomic<int64_t> fail_after_{-1};
  std::atomic<size_t> failed_allocs_{0};
  std::atomic<size_t> successful_allocs_{0};
  std::atomic<int64_t> live_allocs_{0};
  std::atomic<size_t> successful_at_failure_{0};
  std::atomic<int64_t> live_at_failure_{0};
};

// PlainAllocator: no aligned override — aligned requests must fail cleanly, never fall back
// to the system (that would mix ownership at MSLiteFreeAlign).
class PlainAllocator : public mindspore::Allocator {
 public:
  // Keep the base Malloc overloads visible (the one-argument override would hide them); the
  // multi-dim form dispatches to the base default (nullptr). MallocAlign is not overridden —
  // the base default declines.
  using mindspore::Allocator::Malloc;

  void *Malloc(size_t size) override { return std::malloc(size); }
  void Free(void *ptr) override { std::free(ptr); }
  int RefCount(void *ptr) override { return (ptr == nullptr) ? -1 : 1; }
  int SetRefCount(void *ptr, int ref_count) override {
    (void)ptr;
    return ref_count;
  }
  int DecRefCount(void *ptr, int ref_count) override {
    (void)ptr;
    (void)ref_count;
    return 0;
  }
  int IncRefCount(void *ptr, int ref_count) override {
    (void)ptr;
    return ref_count;
  }
};

// SAL-style allocator: two distinct pointer layouts — plain malloc for the unaligned path,
// and an over-allocated block with the base pointer stashed one word before the returned
// aligned pointer (the downstream MemoryAllocAlignInter/MemoryFreeAlignInter technique). The
// layouts are NOT interchangeable (Free on an aligned buffer reads the stash slot of a plain
// chunk / FreeAlign on a plain buffer frees a chunk-header value), so the framework must pair
// MSLiteMalloc↔MSLiteFree and MSLiteMallocAlign↔MSLiteFreeAlign through Free/FreeAlign respectively.
class StashedBaseAllocator : public mindspore::Allocator {
 public:
  using mindspore::Allocator::Malloc;

  void *Malloc(size_t size) override {
    void *ptr = std::malloc(size);
    if (ptr != nullptr) {
      std::lock_guard<std::mutex> lock(mutex_);
      ++malloc_count_;
      ref_counts_[ptr] = 1;
    }
    return ptr;
  }

  void *MallocAlign(size_t size, size_t aligned_size) override {
    void **origin = static_cast<void **>(std::malloc(size + sizeof(void *) + aligned_size));
    if (origin == nullptr) {
      return nullptr;
    }
    uintptr_t addr = reinterpret_cast<uintptr_t>(origin + 1) + aligned_size - 1;
    void **aligned = reinterpret_cast<void **>(addr & ~(static_cast<uintptr_t>(aligned_size) - 1));
    aligned[-1] = origin;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++align_malloc_count_;
      align_bases_[aligned] = origin;
      ref_counts_[aligned] = 1;
    }
    return aligned;
  }

  void Free(void *ptr) override {
    if (ptr != nullptr) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        ++free_count_;
        (void)ref_counts_.erase(ptr);
      }
      std::free(ptr);
    }
  }

  // The aligned path must NOT land in Free: the stash slot of a plain buffer holds the chunk
  // size field, and freeing it would crash. Decoding the stashed base is this override's job.
  // A pointer missing from the live-aligned registry is a foreign (plain-route) buffer — the
  // SDV teardown misroute — counted and deliberately leaked instead of freed, so a pairing
  // regression fails readably instead of segfaulting the test binary.
  void FreeAlign(void *ptr) override {
    if (ptr == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++free_align_count_;
    auto it = align_bases_.find(ptr);
    if (it == align_bases_.end()) {
      ++foreign_free_align_count_;
      return;
    }
    std::free(it->second);
    (void)ref_counts_.erase(ptr);
    align_bases_.erase(it);
  }

  // Per-buffer ref counts (the Tensor::FreeData protocol; stateless stubs double-free shared
  // tensor data) and the nullptr non-sentinel / foreign-is-positive conventions follow
  // CountingAllocator, so whole models can run against this layout.
  int RefCount(void *ptr) override {
    if (ptr == nullptr) {
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ref_counts_.find(ptr);
    return it == ref_counts_.end() ? -1 : it->second;
  }
  int SetRefCount(void *ptr, int ref_count) override {
    if (ptr == nullptr) {
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ref_counts_[ptr] = ref_count;
    return ref_count;
  }
  int DecRefCount(void *ptr, int ref_count) override {
    if (ptr == nullptr) {
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ref_counts_.find(ptr);
    if (it == ref_counts_.end()) {
      return 1;  // foreign buffer: a positive return stops Tensor::FreeData from releasing it
    }
    it->second -= ref_count;
    return it->second;
  }
  int IncRefCount(void *ptr, int ref_count) override {
    if (ptr == nullptr) {
      return -1;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = ref_counts_.find(ptr);
    if (it == ref_counts_.end()) {
      return -1;
    }
    it->second += ref_count;
    return it->second;
  }

  size_t malloc_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return malloc_count_;
  }
  size_t align_malloc_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return align_malloc_count_;
  }
  size_t free_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return free_count_;
  }
  size_t free_align_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return free_align_count_;
  }
  size_t foreign_free_align_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return foreign_free_align_count_;
  }

 private:
  mutable std::mutex mutex_;
  size_t malloc_count_ = 0;
  size_t align_malloc_count_ = 0;
  size_t free_count_ = 0;
  size_t free_align_count_ = 0;
  size_t foreign_free_align_count_ = 0;
  std::unordered_map<void *, int> ref_counts_;
  std::unordered_map<void *, void *> align_bases_;  // live aligned pointer -> stashed block base
};

// Bump (arena) allocator that mirrors a production pool: Malloc hands out slices of a fixed
// heap, so Free must tell an arena slice from a foreign pointer. Under the full-takeover
// contract MSLiteFree may hand the registered allocator a buffer that predates registration
// (system-allocated). A real arena would misread such a pointer as an in-pool block (bad
// free-list write / crash); the correct behavior is to count it foreign and forward it to
// ::free — which is exactly what this allocator does.
class BumpPoolAllocator : public mindspore::Allocator {
 public:
  using mindspore::Allocator::Malloc;

  BumpPoolAllocator() : arena_(new char[kArenaSize]) {}

  void *Malloc(size_t size) override {
    std::lock_guard<std::mutex> lock(mutex_);
    const size_t align = alignof(std::max_align_t);
    const size_t need = size == 0 ? 1 : size;  // malloc(0) still yields a unique slice
    const size_t rounded = (offset_ + align - 1) & ~(align - 1);
    if (need <= kArenaSize && rounded <= kArenaSize - need) {
      void *p = arena_.get() + rounded;
      offset_ = rounded + need;
      ++malloc_count_;
      return p;
    }
    void *p = std::malloc(size);  // oversize: fall back; still released through the foreign path
    if (p != nullptr) {
      ++malloc_count_;
      ++fallback_malloc_count_;
    }
    return p;
  }

  void Free(void *ptr) override {
    if (ptr == nullptr) {
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    ++free_count_;
    if (OwnsLocked(ptr)) {
      ++pool_free_count_;  // an arena slice: reclaimed to the bump arena (nothing to unmap)
      return;
    }
    ++foreign_free_count_;  // NOT an arena slice: forward to the matching origin, never corrupt
    std::free(ptr);
  }

  bool Owns(void *ptr) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return OwnsLocked(ptr);
  }

  // Non-sentinel ref-count semantics (see CountingAllocator): not exercised by this test, but a
  // registered allocator must not look like Runtime/Static/OpenCL to Tensor::FreeData.
  int RefCount(void *ptr) override { return (ptr == nullptr) ? -1 : 1; }
  int SetRefCount(void *ptr, int ref_count) override {
    (void)ptr;
    return ref_count;
  }
  int DecRefCount(void *ptr, int ref_count) override {
    (void)ptr;
    (void)ref_count;
    return 0;
  }
  int IncRefCount(void *ptr, int ref_count) override {
    (void)ptr;
    return ref_count;
  }

  size_t malloc_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return malloc_count_;
  }
  size_t free_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return free_count_;
  }
  size_t pool_free_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pool_free_count_;
  }
  size_t foreign_free_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return foreign_free_count_;
  }

 private:
  bool OwnsLocked(void *ptr) const {
    // Compare as integers: relational comparison of pointers into unrelated objects is
    // unspecified (and flagged by -fsanitize=pointer-compare).
    const auto p = reinterpret_cast<uintptr_t>(ptr);
    const auto base = reinterpret_cast<uintptr_t>(arena_.get());
    return p >= base && p < base + kArenaSize;
  }

  static constexpr size_t kArenaSize = 64 * 1024;
  std::unique_ptr<char[]> arena_;
  size_t offset_ = 0;
  mutable std::mutex mutex_;
  size_t malloc_count_ = 0;
  size_t free_count_ = 0;
  size_t pool_free_count_ = 0;
  size_t foreign_free_count_ = 0;
  size_t fallback_malloc_count_ = 0;
};

char *ReadFile(const std::string &path, size_t *size) {
  std::ifstream ifs(path, std::ifstream::in | std::ifstream::binary);
  if (!ifs.good()) {
    return nullptr;
  }
  ifs.seekg(0, std::ios::end);
  *size = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0, std::ios::beg);
  auto buf = reinterpret_cast<char *>(std::malloc(*size));
  if (buf == nullptr) {
    return nullptr;
  }
  ifs.read(buf, *size);
  ifs.close();
  return buf;
}

}  // namespace

class AllocatorDispatchTest : public mindspore::CommonTest {
 protected:
  // A failing ASSERT_* returns from the test body without reaching its trailing unregistration,
  // so reset the process-global dispatch here to keep one test's registration from leaking into
  // the next test in this binary.
  void TearDown() override { mindspore::SetGlobalAllocator(nullptr); }
};

// Inject a custom Allocator via CPUDeviceInfo::SetAllocator, build lenet_tod_infer.ms and run
// Predict. Verifies the full-takeover hook: the allocator's Malloc/Free are called during
// Build/Predict (counts > 0, including the aligned override for packed weights) and stay
// balanced (no leak) at teardown.
TEST_F(AllocatorDispatchTest, CustomAllocatorFullTakeover) {
  // runtest.sh copies ut/src/runtime/kernel/arm/test_data/* (including the nets/ subtree) into
  // the do_test working directory; the model lives at nets/lenet_tod_infer.ms there.
  const std::string model_path = "./nets/lenet_tod_infer.ms";
  size_t size = 0;
  char *model_buf = ReadFile(model_path, &size);
  ASSERT_NE(model_buf, nullptr);
  ASSERT_GT(size, 0);

  auto allocator = std::make_shared<CountingAllocator>();
  auto context = std::make_shared<mindspore::Context>();
  auto cpu = std::make_shared<mindspore::CPUDeviceInfo>();
  cpu->SetAllocator(allocator);
  context->MutableDeviceInfo().push_back(cpu);

  auto model = std::make_shared<mindspore::Model>();
  auto build_ret = model->Build(model_buf, size, mindspore::kMindIR_Lite, context);
  std::free(model_buf);
  ASSERT_EQ(build_ret, mindspore::kSuccess);
  ASSERT_GT(allocator->malloc_count(), 0);        // Build routed unaligned allocations through the hook.
  ASSERT_GT(allocator->align_malloc_count(), 0);  // Packed weights rode the aligned override.
  ASSERT_GE(allocator->last_align(), 64);         // the framework's packed-weight alignment (kMemAlignSize)

  auto inputs = model->GetInputs();
  for (auto &tensor : inputs) {
    auto *data = static_cast<float *>(tensor.MutableData());
    for (int i = 0; i < tensor.ElementNum(); ++i) {
      data[i] = static_cast<float>((i % 4) + 1);
    }
  }

  std::vector<mindspore::MSTensor> outputs;
  auto predict_ret = model->Predict(inputs, &outputs);
  ASSERT_EQ(predict_ret, mindspore::kSuccess);
  ASSERT_GT(allocator->malloc_count() + allocator->align_malloc_count(),
            allocator->free_count());  // Predict added allocations.

  model.reset();  // tear down the model; frees should catch up.
  ASSERT_GE(allocator->free_count(), 1);
  // No leak: every Malloc'd pointer (both overloads) is eventually Freed once the model is
  // released — free_count covers both because Free is the single release path.
  EXPECT_EQ(allocator->malloc_count() + allocator->align_malloc_count(), allocator->free_count());
  // Do not leak the process-global registration into later tests of this binary.
  mindspore::SetGlobalAllocator(nullptr);
}

// Exercise the aligned dispatch directly with a registered global allocator: routing to the
// aligned override, alignment normalization, the alignment contract (including the guard
// against a misbehaving override), the clean failure for allocators without the override,
// and the system fallback after unregistration.
TEST_F(AllocatorDispatchTest, AlignedDispatchRouting) {
  auto allocator = std::make_shared<CountingAllocator>();
  mindspore::SetGlobalAllocator(allocator);

  // The aligned override serves the request and honors the alignment.
  void *p = reinterpret_cast<void *>(1);  // poisoned; MSLiteMallocAlign must overwrite it
  ASSERT_EQ(MSLiteMallocAlign(&p, 64, 1024), 0);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(allocator->last_align(), 64);
  EXPECT_EQ((reinterpret_cast<uintptr_t>(p) & 63), 0);  // really 64B aligned
  MSLiteFreeAlign(p);
  EXPECT_EQ(allocator->align_malloc_count(), 1);
  EXPECT_EQ(allocator->free_count(), 1);

  // A non-power-of-two alignment is normalized up to the pointer width, not rejected.
  ASSERT_EQ(MSLiteMallocAlign(&p, 3, 16), 0);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(allocator->last_align(), sizeof(void *));
  MSLiteFreeAlign(p);

  // size == 0 short-circuits without allocator traffic; a null out-parameter is rejected.
  p = reinterpret_cast<void *>(1);
  ASSERT_EQ(MSLiteMallocAlign(&p, 64, 0), 0);
  EXPECT_EQ(p, nullptr);
  EXPECT_EQ(allocator->align_malloc_count(), 2);
  ASSERT_EQ(MSLiteMallocAlign(nullptr, 64, 16), -1);

  // An override that "succeeds" without honoring the alignment is converted into a clean
  // failure: the dispatch releases the bad buffer through the allocator and reports allocation
  // failure instead of handing a misaligned buffer to 64B-assuming consumers.
  allocator->set_misalign_on_purpose(true);
  p = nullptr;
  ASSERT_EQ(MSLiteMallocAlign(&p, 64, 1024), -1);
  EXPECT_EQ(p, nullptr);
  EXPECT_EQ(allocator->misaligned_served(), 1);  // the override provably served a misaligned buffer
  EXPECT_EQ(allocator->free_count(), 3);         // two regular frees + the guard-released buffer
  allocator->set_misalign_on_purpose(false);

  // An allocator without the aligned override fails aligned requests cleanly (nullptr from the
  // base default), never a silent system fallback that would mix ownership at MSLiteFreeAlign.
  mindspore::SetGlobalAllocator(std::make_shared<PlainAllocator>());
  p = reinterpret_cast<void *>(1);
  ASSERT_EQ(MSLiteMallocAlign(&p, 64, 1024), -1);
  EXPECT_EQ(p, nullptr);

  // Unregistering restores the system aligned fallback (no allocator traffic).
  mindspore::SetGlobalAllocator(nullptr);
  const size_t before = allocator->align_malloc_count();
  ASSERT_EQ(MSLiteMallocAlign(&p, 64, 512), 0);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ((reinterpret_cast<uintptr_t>(p) & 63), 0);
  EXPECT_EQ(allocator->align_malloc_count(), before);  // served by the system, not the allocator
  MSLiteFreeAlign(p);
  EXPECT_EQ(allocator->free_count(), 3);  // allocator free not called for the system-served buffer
}

// Registration lifecycle: readback identity, last-wins re-registration, unregistration, and
// the keepalive guarantee (an outstanding GetGlobalAllocator reference keeps the allocator
// alive and usable across unregistration).
TEST_F(AllocatorDispatchTest, RegistrationAndReadback) {
  auto a1 = std::make_shared<CountingAllocator>();
  auto a2 = std::make_shared<CountingAllocator>();

  // Readback identity.
  mindspore::SetGlobalAllocator(a1);
  EXPECT_EQ(mindspore::GetGlobalAllocator().get(), a1.get());

  // Last registration wins: traffic switches to a2; a1 sees none.
  mindspore::SetGlobalAllocator(a2);
  EXPECT_EQ(mindspore::GetGlobalAllocator().get(), a2.get());
  void *p = MSLiteMalloc(64);
  ASSERT_NE(p, nullptr);
  MSLiteFree(p);
  EXPECT_EQ(a2->malloc_count(), 1);
  EXPECT_EQ(a2->free_count(), 1);
  EXPECT_EQ(a1->malloc_count(), 0);

  // Keepalive: hold the only surviving reference, unregister, drop the test's reference —
  // the allocator object stays alive and functional through the held shared_ptr.
  auto held = mindspore::GetGlobalAllocator();
  mindspore::SetGlobalAllocator(nullptr);  // drops the dispatch keepalive
  EXPECT_EQ(mindspore::GetGlobalAllocator(), nullptr);
  a2.reset();  // drops the local reference
  void *q = held->Malloc(32);
  ASSERT_NE(q, nullptr);
  held->Free(q);

  // Unregistered: the dispatch falls back to the system (no allocator traffic).
  auto *counting_held = static_cast<CountingAllocator *>(held.get());
  const size_t held_before = counting_held->malloc_count();
  p = MSLiteMalloc(64);
  ASSERT_NE(p, nullptr);
  MSLiteFree(p);
  EXPECT_EQ(counting_held->malloc_count(), held_before);
}

// SetGlobalAllocatorIfAbsent is the first-wins claim used by InnerContext::Init: it registers
// only when nothing is registered yet, reports the outcome, and never overrides an existing
// registration. This is the path a session build actually takes to arm the global dispatch.
TEST_F(AllocatorDispatchTest, FirstWinsRegistration) {
  auto a1 = std::make_shared<CountingAllocator>();
  auto a2 = std::make_shared<CountingAllocator>();
  mindspore::SetGlobalAllocator(nullptr);
  EXPECT_EQ(mindspore::GetGlobalAllocator(), nullptr);

  // First claim wins and reports true.
  EXPECT_TRUE(mindspore::SetGlobalAllocatorIfAbsent(a1));
  EXPECT_EQ(mindspore::GetGlobalAllocator().get(), a1.get());

  // Second claim is refused (false) and does not override the incumbent.
  EXPECT_FALSE(mindspore::SetGlobalAllocatorIfAbsent(a2));
  EXPECT_EQ(mindspore::GetGlobalAllocator().get(), a1.get());

  // Traffic goes to the incumbent only.
  void *p = MSLiteMalloc(64);
  ASSERT_NE(p, nullptr);
  MSLiteFree(p);
  EXPECT_EQ(a1->malloc_count(), 1);
  EXPECT_EQ(a1->free_count(), 1);
  EXPECT_EQ(a2->malloc_count(), 0);
  EXPECT_EQ(a2->free_count(), 0);

  mindspore::SetGlobalAllocator(nullptr);
}

// Framework-owned allocators (e.g. ModelPool's DynamicMemAllocator) are injected into a Context
// by the framework, not the user, so ContextUtils::Convert must not set
// register_global_allocator_ for them; allocators actually injected by the user still must.
TEST_F(AllocatorDispatchTest, FrameworkOwnedAllocatorExcludedFromGlobalRegistration) {
  // nullptr is ignored by tagging and never reported as framework-owned.
  TagAllocatorAsFrameworkOwned(nullptr);
  EXPECT_FALSE(IsAllocatorFrameworkOwned(nullptr));

  // Untagged allocators are user-owned; tagging is idempotent and does not affect other objects.
  auto framework_owned = std::make_shared<PlainAllocator>();
  auto user_owned = std::make_shared<PlainAllocator>();
  EXPECT_FALSE(IsAllocatorFrameworkOwned(framework_owned));
  EXPECT_FALSE(IsAllocatorFrameworkOwned(user_owned));
  TagAllocatorAsFrameworkOwned(framework_owned);
  TagAllocatorAsFrameworkOwned(framework_owned);
  EXPECT_TRUE(IsAllocatorFrameworkOwned(framework_owned));
  EXPECT_FALSE(IsAllocatorFrameworkOwned(user_owned));

  // Convert ignores a framework-owned allocator for the global registration flag.
  auto framework_context = std::make_shared<Context>();
  auto framework_cpu = std::make_shared<CPUDeviceInfo>();
  framework_cpu->SetAllocator(framework_owned);
  framework_context->MutableDeviceInfo().push_back(framework_cpu);
  auto framework_inner = ContextUtils::Convert(framework_context.get());
  ASSERT_NE(framework_inner, nullptr);
  EXPECT_FALSE(framework_inner->register_global_allocator_);

  // A user-injected allocator still arms the global registration flag.
  auto user_context = std::make_shared<Context>();
  auto user_cpu = std::make_shared<CPUDeviceInfo>();
  user_cpu->SetAllocator(user_owned);
  user_context->MutableDeviceInfo().push_back(user_cpu);
  auto user_inner = ContextUtils::Convert(user_context.get());
  ASSERT_NE(user_inner, nullptr);
  EXPECT_TRUE(user_inner->register_global_allocator_);

  // Releasing a tagged allocator leaves only an expired weak reference; a fresh allocator is
  // unaffected and can be tagged and queried after stale-entry cleanup.
  framework_context.reset();
  framework_inner.reset();
  framework_owned.reset();
  auto replacement = std::make_shared<PlainAllocator>();
  EXPECT_FALSE(IsAllocatorFrameworkOwned(replacement));
  TagAllocatorAsFrameworkOwned(replacement);
  EXPECT_TRUE(IsAllocatorFrameworkOwned(replacement));
}

// Unaligned dispatch basics: routing, size 0 (forwarded to the allocator), null free, the
// foreign-pointer tolerance contract (a system-allocated buffer released through the
// registered allocator), and per-phase count balance.
TEST_F(AllocatorDispatchTest, UnalignedDispatchBasics) {
  auto allocator = std::make_shared<CountingAllocator>();

  // Foreign pointer: allocated from the system while unregistered, released through the
  // registered allocator afterwards — its Free must tolerate non-owned buffers.
  mindspore::SetGlobalAllocator(nullptr);
  void *foreign = MSLiteMalloc(256);
  ASSERT_NE(foreign, nullptr);
  mindspore::SetGlobalAllocator(allocator);
  MSLiteFree(foreign);
  EXPECT_EQ(allocator->malloc_count(), 0);  // the malloc predates the registration
  EXPECT_EQ(allocator->free_count(), 1);    // the release went through the allocator
  allocator->Reset();

  // Routing; size 0 is forwarded (std::malloc(0) yields a unique freeable pointer).
  void *p = MSLiteMalloc(128);
  ASSERT_NE(p, nullptr);
  void *z = MSLiteMalloc(0);
  MSLiteFree(p);
  const size_t frees = allocator->free_count();
  MSLiteFree(nullptr);  // no-op
  EXPECT_EQ(allocator->free_count(), frees);
  if (z != nullptr) {
    MSLiteFree(z);
  }
  EXPECT_GE(allocator->malloc_count(), 1);
  EXPECT_EQ(allocator->malloc_count(), allocator->free_count());  // phase balance

  // The size guard rejects an oversize request before it reaches the allocator.
  const size_t count_before = allocator->malloc_count();
  EXPECT_EQ(MSLiteMalloc(static_cast<size_t>(mindspore::MAX_MALLOC_SIZE) + 1), nullptr);
  EXPECT_EQ(allocator->malloc_count(), count_before);

  mindspore::SetGlobalAllocator(nullptr);
}

// A real pool allocator (not CountingAllocator) must survive the registration-boundary free:
// a buffer allocated by the system before registration is released through MSLiteFree after a
// pool is registered. The pool must classify it as foreign (forward to ::free) instead of as an
// arena slice, while post-registration traffic still rides the arena and is reclaimed.
TEST_F(AllocatorDispatchTest, PoolAllocatorToleratesForeignFreeAtRegistration) {
  auto pool = std::make_shared<BumpPoolAllocator>();

  // Allocate while unregistered: served by the system, never touched by the pool.
  mindspore::SetGlobalAllocator(nullptr);
  void *foreign = MSLiteMalloc(256);
  ASSERT_NE(foreign, nullptr);
  std::memset(foreign, 0xAB, 256);    // a usable buffer, so a bad free would surface here
  EXPECT_FALSE(pool->Owns(foreign));  // sanity: not an arena slice

  // Register the pool, then release the pre-registration buffer through the dispatch.
  mindspore::SetGlobalAllocator(pool);
  MSLiteFree(foreign);                       // must not crash / corrupt: forwarded to ::free by the pool
  EXPECT_EQ(pool->malloc_count(), 0);        // the allocation predates registration
  EXPECT_EQ(pool->foreign_free_count(), 1);  // recognized as foreign and freed via ::free
  EXPECT_EQ(pool->pool_free_count(), 0);     // NOT misclassified as an arena member

  // Positive control: post-registration traffic rides the arena and its frees are reclaimed.
  void *owned = MSLiteMalloc(64);
  ASSERT_NE(owned, nullptr);
  EXPECT_TRUE(pool->Owns(owned));
  MSLiteFree(owned);
  EXPECT_EQ(pool->malloc_count(), 1);
  EXPECT_EQ(pool->pool_free_count(), 1);
  EXPECT_EQ(pool->foreign_free_count(), 1);  // unchanged

  // Every buffer was released exactly once through the single Free path.
  EXPECT_EQ(pool->free_count(), 2);
  mindspore::SetGlobalAllocator(nullptr);
}

// The Tensor::FreeData ref-count protocol on the session allocator (stub counters caused
// use-after-free/double-free in an earlier revision): per-buffer counting, non-sentinel
// RefCount(nullptr), foreign-pointer semantics, and the framework-unused base defaults.
TEST_F(AllocatorDispatchTest, RefCountProtocol) {
  auto allocator = std::make_shared<CountingAllocator>();
  allocator->Reset();

  // Per-buffer counting: Malloc registers 1; Set/Inc/Dec drive the release decision.
  void *p = allocator->Malloc(64);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(allocator->RefCount(p), 1);
  EXPECT_EQ(allocator->SetRefCount(p, 2), 2);
  EXPECT_EQ(allocator->IncRefCount(p, 1), 3);
  EXPECT_EQ(allocator->DecRefCount(p, 1), 2);  // > 0: Tensor::FreeData would not free yet
  EXPECT_EQ(allocator->DecRefCount(p, 2), 0);  // <= 0: Tensor::FreeData frees
  allocator->Free(p);

  // nullptr: non-sentinel returns (sentinel values would make the framework misclassify this
  // allocator as Runtime/Static/OpenCL and skip freeing).
  EXPECT_NE(allocator->RefCount(nullptr), 0x9999);
  EXPECT_NE(allocator->RefCount(nullptr), -271964);
  EXPECT_NE(allocator->RefCount(nullptr), -10000);

  // Foreign buffer: RefCount/Inc report unknown; Dec returns positive so FreeData never
  // hands a non-owned buffer to Free.
  static char foreign[16];
  EXPECT_EQ(allocator->RefCount(foreign), -1);
  EXPECT_EQ(allocator->IncRefCount(foreign, 1), -1);
  EXPECT_GT(allocator->DecRefCount(foreign, 1), 0);
  (void)foreign;

  // Framework-unused base defaults on an allocator without overrides: multi-dim Malloc
  // declines, MallocAlign declines, Prepare is the identity.
  auto plain = std::make_shared<PlainAllocator>();
  EXPECT_EQ(plain->Malloc(2, 2, mindspore::DataType::kNumberTypeFloat32), nullptr);
  EXPECT_EQ(plain->MallocAlign(64, 64), nullptr);
  char dummy = 0;
  EXPECT_EQ(plain->Prepare(&dummy), &dummy);
}

// Aligned edge cases: alignment normalization (sub-pointer-width, non-power-of-two, exact,
// large page), size 0, null out-parameter, null free, and the foreign-aligned tolerance.
TEST_F(AllocatorDispatchTest, AlignedEdgeCases) {
  auto allocator = std::make_shared<CountingAllocator>();

  // Foreign aligned buffer: served by the system while unregistered, released through the
  // registered allocator afterwards.
  mindspore::SetGlobalAllocator(nullptr);
  void *foreign = nullptr;
  ASSERT_EQ(MSLiteMallocAlign(&foreign, 64, 512), 0);
  ASSERT_NE(foreign, nullptr);
  mindspore::SetGlobalAllocator(allocator);
  const size_t align_before = allocator->align_malloc_count();
  MSLiteFreeAlign(foreign);
  EXPECT_EQ(allocator->free_count(), 1);
  EXPECT_EQ(allocator->align_malloc_count(), align_before);  // served by the system, not the override
  allocator->Reset();

  // Normalization: sub-pointer-width and non-power-of-two alignments are coerced up.
  void *p = reinterpret_cast<void *>(1);
  ASSERT_EQ(MSLiteMallocAlign(&p, 0, 64), 0);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(allocator->last_align(), sizeof(void *));
  EXPECT_EQ((reinterpret_cast<uintptr_t>(p) % sizeof(void *)), 0);
  MSLiteFreeAlign(p);

  ASSERT_EQ(MSLiteMallocAlign(&p, 3, 64), 0);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(allocator->last_align(), sizeof(void *));
  MSLiteFreeAlign(p);

  // Exact valid alignments pass through: pointer width and a large page alignment.
  ASSERT_EQ(MSLiteMallocAlign(&p, sizeof(void *), 64), 0);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(allocator->last_align(), sizeof(void *));
  MSLiteFreeAlign(p);

  ASSERT_EQ(MSLiteMallocAlign(&p, 4096, 8192), 0);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ(allocator->last_align(), 4096);
  EXPECT_EQ((reinterpret_cast<uintptr_t>(p) % 4096), 0);
  MSLiteFreeAlign(p);

  // size == 0: success with a null result, no allocator traffic.
  const size_t m = allocator->align_malloc_count();
  p = reinterpret_cast<void *>(1);
  ASSERT_EQ(MSLiteMallocAlign(&p, 64, 0), 0);
  EXPECT_EQ(p, nullptr);
  EXPECT_EQ(allocator->align_malloc_count(), m);

  // Null edges: the out-parameter is rejected; a null free is a no-op.
  ASSERT_EQ(MSLiteMallocAlign(nullptr, 64, 64), -1);
  const size_t f = allocator->free_count();
  MSLiteFreeAlign(nullptr);
  EXPECT_EQ(allocator->free_count(), f);

  EXPECT_EQ(allocator->align_malloc_count(), allocator->free_count());  // phase balance
  mindspore::SetGlobalAllocator(nullptr);
}

// Multi-model lifecycle on one allocator instance (the SAIE singleton pattern): two
// sequential models accumulate traffic on the same allocator, each teardown is balanced, and
// the allocator destructs cleanly once the last reference is dropped.
TEST_F(AllocatorDispatchTest, MultiModelLifecycle) {
  auto allocator = std::make_shared<CountingAllocator>();
  allocator->Reset();
  // Direct registration is the dispatch-level equivalent of the user-injection path taken by
  // CustomAllocatorFullTakeover (which registers through InnerContext::Init).
  mindspore::SetGlobalAllocator(allocator);

  const std::string model_path = "./nets/lenet_tod_infer.ms";
  for (int round = 0; round < 2; ++round) {
    size_t size = 0;
    char *model_buf = ReadFile(model_path, &size);
    ASSERT_NE(model_buf, nullptr);
    auto context = std::make_shared<mindspore::Context>();
    auto cpu = std::make_shared<mindspore::CPUDeviceInfo>();
    cpu->SetAllocator(allocator);
    context->MutableDeviceInfo().push_back(cpu);

    auto model = std::make_shared<mindspore::Model>();
    ASSERT_EQ(model->Build(model_buf, size, mindspore::kMindIR_Lite, context), mindspore::kSuccess);
    std::free(model_buf);

    auto inputs = model->GetInputs();
    for (auto &tensor : inputs) {
      auto *data = static_cast<float *>(tensor.MutableData());
      for (int i = 0; i < tensor.ElementNum(); ++i) {
        data[i] = static_cast<float>((i % 4) + 1);
      }
    }
    std::vector<mindspore::MSTensor> outputs;
    ASSERT_EQ(model->Predict(inputs, &outputs), mindspore::kSuccess);

    model.reset();  // teardown: every dispatch buffer is released back through the allocator
    EXPECT_EQ(allocator->malloc_count() + allocator->align_malloc_count(), allocator->free_count());
  }

  // Cumulative statistics across both rounds: both dispatch paths saw traffic.
  EXPECT_GT(allocator->malloc_count(), 0);
  EXPECT_GT(allocator->align_malloc_count(), 0);

  // Unregister only after all models are destroyed; the allocator then destructs cleanly
  // with no outstanding buffers (balance asserted above).
  mindspore::SetGlobalAllocator(nullptr);
  allocator.reset();
  SUCCEED();
}

// Two-layout (SAL stashed-base style) allocator: the dispatch must keep the alloc/free pairs
// straight — MSLiteMalloc products released through Free, MSLiteMallocAlign products through the
// FreeAlign mirror — because the two pointer layouts are not interchangeable. A mismatch is
// a hard crash (freeing a chunk-header value / an interior pointer), so survival plus exact
// per-path counts is the proof.
TEST_F(AllocatorDispatchTest, StashedBasePairing) {
  auto allocator = std::make_shared<StashedBaseAllocator>();
  mindspore::SetGlobalAllocator(allocator);

  // Unaligned pair: plain layout in, plain layout out.
  void *p = MSLiteMalloc(128);
  ASSERT_NE(p, nullptr);
  MSLiteFree(p);
  EXPECT_EQ(allocator->free_count(), 1);
  EXPECT_EQ(allocator->free_align_count(), 0);

  // Aligned pair: stashed-base layout in, stash decoded out (FreeAlign).
  void *q = reinterpret_cast<void *>(1);
  ASSERT_EQ(MSLiteMallocAlign(&q, 64, 1024), 0);
  ASSERT_NE(q, nullptr);
  EXPECT_EQ((reinterpret_cast<uintptr_t>(q) & 63), 0);  // genuinely 64B aligned
  MSLiteFreeAlign(q);
  EXPECT_EQ(allocator->align_malloc_count(), 1);
  EXPECT_EQ(allocator->free_align_count(), 1);
  EXPECT_EQ(allocator->free_count(), 1);  // the aligned release did not land in Free

  mindspore::SetGlobalAllocator(nullptr);
}

// Explicitly injecting the framework's own default allocator (Allocator::Create() returns a
// DefaultAllocator) arms the global dispatch through the same user-injection gate. This must
// not break aligned requests: DefaultAllocator's aligned override serves weak alignments from
// its pool and strong ones from the system aligned allocator (released through Free's
// not-found path via the FreeAlign default forwarding), so a Build never fails on it.
TEST_F(AllocatorDispatchTest, DefaultAllocatorInjection) {
  auto deflt = mindspore::Allocator::Create();
  ASSERT_NE(deflt, nullptr);
  mindspore::SetGlobalAllocator(deflt);

  // Strong alignment (64B > the pool's 32B): served by the system aligned allocator through
  // the aligned override, genuinely aligned, and released cleanly (FreeAlign default → Free
  // → not-found path → free(), valid for posix_memalign'd memory).
  void *p = reinterpret_cast<void *>(1);
  ASSERT_EQ(MSLiteMallocAlign(&p, 64, 1024), 0);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ((reinterpret_cast<uintptr_t>(p) & 63), 0);
  MSLiteFreeAlign(p);

  // Weak alignment (8B <= the pool's 32B): served from the pool and recycled into it.
  ASSERT_EQ(MSLiteMallocAlign(&p, 8, 256), 0);
  ASSERT_NE(p, nullptr);
  EXPECT_EQ((reinterpret_cast<uintptr_t>(p) & 7), 0);
  MSLiteFreeAlign(p);

  // The unaligned dispatch path is unaffected.
  p = MSLiteMalloc(128);
  ASSERT_NE(p, nullptr);
  MSLiteFree(p);

  mindspore::SetGlobalAllocator(nullptr);
}

// The SDV failure shape: an fp16 conv session under a stashed-base takeover allocator
// SIGSEGVs at teardown inside FreeAlign→free. fp16 conv kernels self-allocate packed_weight_
// on the plain dispatch (they never enter GetConvPackWeightData); the base destructor used to
// route those buffers into PackWeightManager::Free → MSLiteFreeAlign by flag default — an
// aligned release of a plain-layout pointer, whose stash slot holds a chunk header. The flag
// default now keeps self-allocated buffers on the plain route. Enabling fp16 on the context
// casts the fp32 lenet weights online and steers conv to the fp16 kernels; where fp16 is
// unavailable the graph stays fp32 on the (symmetric) manager path and the same invariant
// assertions still guard it.
TEST_F(AllocatorDispatchTest, Fp16ConvTakeoverTeardown) {
  const std::string model_path = "./nets/lenet_tod_infer.ms";
  size_t size = 0;
  char *model_buf = ReadFile(model_path, &size);
  ASSERT_NE(model_buf, nullptr);
  ASSERT_GT(size, 0);

  auto allocator = std::make_shared<StashedBaseAllocator>();
  auto context = std::make_shared<mindspore::Context>();
  auto cpu = std::make_shared<mindspore::CPUDeviceInfo>();
  cpu->SetAllocator(allocator);
  cpu->SetEnableFP16(true);
  context->MutableDeviceInfo().push_back(cpu);

  auto model = std::make_shared<mindspore::Model>();
  auto build_ret = model->Build(model_buf, size, mindspore::kMindIR_Lite, context);
  std::free(model_buf);
  ASSERT_EQ(build_ret, mindspore::kSuccess);
  // Non-vacuous guard: the injected allocator actually armed the process-global dispatch.
  ASSERT_EQ(mindspore::GetGlobalAllocator().get(), allocator.get());
  EXPECT_GT(allocator->malloc_count(), 0);

  auto inputs = model->GetInputs();
  ASSERT_FALSE(inputs.empty());
  bool fp16_active = inputs.front().DataType() == mindspore::DataType::kNumberTypeFloat16;
  std::cout << "[ Fp16ConvTakeoverTeardown ] fp16 cast active: " << (fp16_active ? "yes" : "no")
            << " (no = this build/device kept the fp32 manager path)" << std::endl;
  for (auto &tensor : inputs) {
    // 1.0 per element (0x3C00 in fp16): the memory pairing does not care about values.
    auto *data = static_cast<uint16_t *>(tensor.MutableData());
    for (int i = 0; i < tensor.ElementNum(); ++i) {
      data[i] = 0x3C00;
    }
  }
  std::vector<mindspore::MSTensor> outputs;
  ASSERT_EQ(model->Predict(inputs, &outputs), mindspore::kSuccess);

  model.reset();  // teardown — the SDV crash window: conv packed weights are released here
  EXPECT_EQ(allocator->foreign_free_align_count(), 0);  // no plain-route buffer reached FreeAlign
  EXPECT_EQ(allocator->malloc_count(), allocator->free_count());
  EXPECT_EQ(allocator->align_malloc_count(), allocator->free_align_count());
  // Do not leak the process-global registration into later tests of this binary.
  mindspore::SetGlobalAllocator(nullptr);
}

// Issue 43737 (CPU parallel inference): with thread_num > 1 the kernels allocate and release
// buffers from the worker threads, so every release must stay on the dispatch route the buffer
// was allocated from. The stashed-base allocator's two layouts are not interchangeable — a plain
// buffer handed to FreeAlign crashes decoding its stash slot — so survival plus exact per-path
// counts is the proof. This mirrors Fp16ConvTakeoverTeardown with the parallel path armed.
TEST_F(AllocatorDispatchTest, ParallelPredictTakeoverTeardown) {
  const std::string model_path = "./nets/lenet_tod_infer.ms";
  size_t size = 0;
  char *model_buf = ReadFile(model_path, &size);
  ASSERT_NE(model_buf, nullptr);
  ASSERT_GT(size, 0);

  auto allocator = std::make_shared<StashedBaseAllocator>();
  auto context = std::make_shared<mindspore::Context>();
  // More than one worker thread drives the intra-op parallel kernels. (Inter-op auto-parallel is
  // left off: it is a compile-time option, so enabling it would fail on minimal builds.)
  context->SetThreadNum(4);
  auto cpu = std::make_shared<mindspore::CPUDeviceInfo>();
  cpu->SetAllocator(allocator);
  context->MutableDeviceInfo().push_back(cpu);

  auto model = std::make_shared<mindspore::Model>();
  auto build_ret = model->Build(model_buf, size, mindspore::kMindIR_Lite, context);
  std::free(model_buf);
  ASSERT_EQ(build_ret, mindspore::kSuccess);
  ASSERT_GT(context->GetThreadNum(), 1);  // non-vacuous: more than one worker thread
  ASSERT_EQ(mindspore::GetGlobalAllocator().get(), allocator.get());

  auto inputs = model->GetInputs();
  ASSERT_FALSE(inputs.empty());
  for (auto &tensor : inputs) {
    auto *data = static_cast<float *>(tensor.MutableData());
    for (int i = 0; i < tensor.ElementNum(); ++i) {
      data[i] = static_cast<float>((i % 4) + 1);
    }
  }
  std::vector<mindspore::MSTensor> outputs;
  ASSERT_EQ(model->Predict(inputs, &outputs), mindspore::kSuccess);

  model.reset();                                        // join the worker threads, then release every dispatch buffer
  EXPECT_EQ(allocator->foreign_free_align_count(), 0);  // no plain-route buffer reached FreeAlign
  EXPECT_EQ(allocator->malloc_count(), allocator->free_count());
  EXPECT_EQ(allocator->align_malloc_count(), allocator->free_align_count());
  // Do not leak the process-global registration into later tests of this binary.
  mindspore::SetGlobalAllocator(nullptr);
}

// Issue 001 (Build/Predict teardown alloc/free imbalance): a compile that fails part-way must
// leave no outstanding allocator buffers, and the same model instance must still build
// afterwards on the same allocator. The failure is injected in the allocator, not the model
// bytes: a valid model imports fine and CompileGraph then fails after resources were handed
// out. A truncated buffer would fail during import verification, where the balance check could
// trivially compare zero with zero. Building by path also takes the Linux mmap route, so this
// runs the real cleanup in LoadModelAndCompileByPath (buf nulled, mmap flag still set, model
// deleted) that the LiteModelFreeToleratesCompileFailureState guard exists for.
TEST_F(AllocatorDispatchTest, FailedBuildThenRebuildStaysBalanced) {
  const std::string model_path = "./nets/lenet_tod_infer.ms";

  auto allocator = std::make_shared<FailAfterAllocator>();
  auto context = std::make_shared<mindspore::Context>();
  auto cpu = std::make_shared<mindspore::CPUDeviceInfo>();
  cpu->SetAllocator(allocator);
  context->MutableDeviceInfo().push_back(cpu);
  auto model = std::make_shared<mindspore::Model>();

  // Two framework allocations succeed, the next returns nullptr: CompileGraph fails mid-way. The
  // by-path/mmap import below does not consume dispatch buffers, so the successful allocations are
  // compile-stage resources (scheduler InferNodeShape hands out one parameter struct per node with
  // MSLiteMalloc before kernel init). The allocator snapshots the live count when the failure fires,
  // proving those resources were still outstanding at that point and are released by the teardown.
  ASSERT_EQ(mindspore::GetGlobalAllocator().get(), nullptr);  // false-pass guard: no stale registration
  allocator->SetFailAfter(2);
  auto bad_ret = model->Build(model_path, mindspore::kMindIR_Lite, context);
  EXPECT_NE(bad_ret, mindspore::kSuccess);
  EXPECT_GE(allocator->failed_allocs(), 1);          // the injected failure actually fired
  EXPECT_EQ(allocator->successful_at_failure(), 2);  // two compile-stage allocations completed first
  EXPECT_GE(allocator->live_at_failure(), 1);        // and were live when the next allocation was refused
  // Non-vacuous failure-phase proof: buffers were allocated before the failure (so this is not
  // an import-stage rejection), and the failed-Build teardown released every one of them.
  EXPECT_GT(allocator->malloc_count() + allocator->align_malloc_count(), 0);
  EXPECT_EQ(allocator->malloc_count() + allocator->align_malloc_count(), allocator->free_count());
  EXPECT_EQ(mindspore::GetGlobalAllocator().get(), allocator.get());  // injected allocator was live

  // The same model object remains usable: a valid retry succeeds on the same allocator.
  allocator->SetFailAfter(-1);
  auto good_ret = model->Build(model_path, mindspore::kMindIR_Lite, context);
  ASSERT_EQ(good_ret, mindspore::kSuccess);
  ASSERT_GT(allocator->malloc_count() + allocator->align_malloc_count(), 0);  // traffic is non-zero

  auto inputs = model->GetInputs();
  ASSERT_FALSE(inputs.empty());
  for (auto &tensor : inputs) {
    auto *data = static_cast<float *>(tensor.MutableData());
    for (int i = 0; i < tensor.ElementNum(); ++i) {
      data[i] = static_cast<float>((i % 4) + 1);
    }
  }
  std::vector<mindspore::MSTensor> outputs;
  ASSERT_EQ(model->Predict(inputs, &outputs), mindspore::kSuccess);

  model.reset();
  EXPECT_EQ(allocator->malloc_count() + allocator->align_malloc_count(), allocator->free_count());
  mindspore::SetGlobalAllocator(nullptr);
}

// Issue 008 (teardown SIGSEGV after a failed compile): a failed CompileGraph nulls model->buf
// but leaves model_buf_by_mmap_ set, so ~LiteModel used to munmap(nullptr, model_size). Free()
// and Destroy() must tolerate that {buf == nullptr, mmap flag set} state, and must remain
// idempotent across the explicit call plus the destructor's Destroy(). The non-mmap branch is
// checked as well so the guard does not accidentally skip releasing an owned buffer.
TEST_F(AllocatorDispatchTest, LiteModelFreeToleratesCompileFailureState) {
  // The return value is the only way to observe the guard: on Linux munmap(nullptr, 4096) succeeds,
  // so if the guard were removed LiteModel::Free would still look fine from the outside.
  EXPECT_FALSE(lite::UnmapMmapBuffer(nullptr, 4096));
  // Positive control: a real mapping still unmaps and reports success.
  void *mapped = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(mapped, MAP_FAILED);
  EXPECT_TRUE(lite::UnmapMmapBuffer(mapped, 4096));

  // Exact post-compile-failure state: buf already released/nulled, mmap flag still true.
  lite::LiteModel model;
  model.buf = nullptr;
  model.buf_size_ = 4096;
  model.model_buf_by_mmap_ = true;

  model.Free();  // pre-fix: UnmapMmapBuffer(nullptr, model_size)
  EXPECT_EQ(model.buf, nullptr);
  model.Destroy();  // re-entry; the destructor calls Destroy() once more below
  EXPECT_EQ(model.buf, nullptr);

  // Non-mmap branch still releases an owned buffer, and a repeated Free does not double-delete.
  lite::LiteModel owned;
  owned.buf = new char[16];
  owned.buf_size_ = 16;
  owned.model_buf_by_mmap_ = false;
  owned.Free();
  EXPECT_EQ(owned.buf, nullptr);
  owned.Free();
}

}  // namespace mindspore
