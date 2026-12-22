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

#ifndef MINDSPORE_LITE_SRC_LITERT_ALLOCATOR_DISPATCH_H_
#define MINDSPORE_LITE_SRC_LITERT_ALLOCATOR_DISPATCH_H_

#include <stddef.h>

#include "include/api/visible.h"

#ifdef __cplusplus
#include <memory>
#include "include/api/allocator.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Process-global memory dispatch: routes framework allocations that hold no Allocator
// instance (operator-populate params, kernel temps, packed weights, model buffers) to the
// globally registered allocator, falling back to the system allocators when none is
// registered (default builds keep their original behavior).

// Allocate `size` bytes through the global allocator (or system malloc). Buffers obtained
// here are released via MSLiteFree directly — the Allocator ref-count protocol (RefCount family)
// only governs tensor-data instances, so an allocator must not gate Free on ref counts.
MS_API void *MSLiteMalloc(size_t size);

// Free a pointer obtained from MSLiteMalloc through the global allocator (or system free). The
// allocator may receive foreign pointers (buffers malloc'd by the system before registration
// or from unconverted sites): its Free must tolerate them.
MS_API void MSLiteFree(void *ptr);

// Allocate `size` bytes aligned to `align` (posix_memalign out-parameter contract; `align` is
// normalized to a power of two >= sizeof(void*) first). With a global allocator registered the
// request goes to its aligned override MallocAlign(size, align); the returned buffer is
// verified to honor the alignment and a violation (or a nullptr return) is a clean failure.
// Without one, the system aligned allocator serves the request.
MS_API int MSLiteMallocAlign(void **pointer, size_t align, size_t size);

// Free a pointer obtained from MSLiteMallocAlign through the global allocator's FreeAlign mirror
// of the aligned Malloc (or the system aligned allocator when no global allocator is
// registered). Like MSLiteFree, the allocator may receive foreign pointers (aligned buffers
// served by the system before registration): its FreeAlign must tolerate them.
MS_API void MSLiteFreeAlign(void *ptr);

#ifdef __cplusplus
}
#endif

#ifdef __cplusplus
namespace mindspore {
// Register the process-global allocator used by the dispatch. Called by InnerContext::Init
// with the user-injected session allocator; unregistration (nullptr) restores the system
// fallback. Register before inference threads exist.
void SetGlobalAllocator(const std::shared_ptr<Allocator> &allocator);

// Read back the registered global allocator (nullptr if none).
std::shared_ptr<Allocator> GetGlobalAllocator();

// Atomically claim the process-global registration: registers `allocator` only when none is
// registered yet (first-wins) and returns whether this call won. The check and the store must
// share one critical section — session builds racing a check-then-set pair would both register,
// interleaving each other's allocations across two different allocators.
bool SetGlobalAllocatorIfAbsent(const std::shared_ptr<Allocator> &allocator);

// Mark `allocator` as created and owned by the framework itself (e.g. the process-level
// DynamicMemAllocator obtained from ModelPool::GetNumaAllocator) rather than injected by the
// user. ContextUtils::Convert excludes such allocators from the user-injected check so they
// are not registered as the process-global allocator. The registry holds weak references
// and ignores nullptr; tagging the same allocator twice is a no-op.
void TagAllocatorAsFrameworkOwned(const std::shared_ptr<Allocator> &allocator);

// Return whether `allocator` has been tagged by TagAllocatorAsFrameworkOwned. Returns false
// for nullptr and for untagged allocators.
bool IsAllocatorFrameworkOwned(const std::shared_ptr<Allocator> &allocator);
}  // namespace mindspore
#endif

#endif  // MINDSPORE_LITE_SRC_LITERT_ALLOCATOR_DISPATCH_H_
