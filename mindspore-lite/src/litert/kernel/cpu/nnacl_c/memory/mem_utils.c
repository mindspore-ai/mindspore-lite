/**
 * Copyright 2024 Huawei Technologies Co., Ltd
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

#include "nnacl_c/memory/mem_utils.h"
#include <stdlib.h>
#include <errno.h>

// Windows/MinGW compatibility: provide posix_memalign wrapper
#if defined(_WIN32) || defined(__MINGW32__) || defined(__MINGW64__)
#include <malloc.h>
static int nnacl_posix_memalign(void **memptr, size_t alignment, size_t size) {
  if (memptr == NULL) {
    return EINVAL;
  }
  *memptr = _aligned_malloc(size, alignment);
  return (*memptr == NULL) ? ENOMEM : 0;
}
static void nnacl_aligned_free(void *ptr) { _aligned_free(ptr); }
#define NNACL_MEMALIGN_FUNC nnacl_posix_memalign
#define NNACL_ALIGNED_FREE_FUNC nnacl_aligned_free
#else
#define NNACL_MEMALIGN_FUNC posix_memalign
#define NNACL_ALIGNED_FREE_FUNC free
#endif

static NNACLMalloc malloc_ = malloc;
static NNACLFree free_ = free;
static NNACLMallocAlign malloc_align_ = NNACL_MEMALIGN_FUNC;
static NNACLFreeAlign free_align_ = NNACL_ALIGNED_FREE_FUNC;

int RegisterNnaclAllocator(NNACLMalloc malloc_func, NNACLFree free_func, NNACLMallocAlign malloc_align_func,
                           NNACLFreeAlign free_align_func) {
  if (malloc_func != NULL) {
    malloc_ = malloc_func;
  }
  if (free_func != NULL) {
    free_ = free_func;
  }
  if (malloc_align_func != NULL) {
    malloc_align_ = malloc_align_func;
  }
  if (free_align_func != NULL) {
    free_align_ = free_align_func;
  }
  return 0;
}

void *NNACLMemMalloc(size_t size) {
  if (malloc_ == NULL) {
    malloc_ = malloc;
  }
  return malloc_(size);
}

void NNACLMemFree(void *pointer) {
  if (free_ == NULL) {
    free_ = free;
  }
  return free_(pointer);
}

int NNACLMemMallocAlign(void **pointer, size_t align_size, size_t size) {
  if (malloc_align_ == NULL) {
    malloc_align_ = NNACL_MEMALIGN_FUNC;
  }
  return malloc_align_(pointer, align_size, size);
}

void NNACLMemFreeAlign(void *pointer) {
  if (free_align_ == NULL) {
    free_align_ = free;
  }
  return free_align_(pointer);
}
