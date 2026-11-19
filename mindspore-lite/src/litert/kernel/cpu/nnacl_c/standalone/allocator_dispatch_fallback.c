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

#include <stdlib.h>
#include "litert/allocator_dispatch.h"

// Standalone nnacl builds (the nnacl_riscv ExternalProject configures this directory without the
// parent project) link no allocator_dispatch.cc — that definition lives in litert C++ and never
// enters libnnacl.a, so every converted kernel's MSLiteMalloc/MSLiteFree reference would stay
// undefined and break downstream firmware links. This file mirrors the dispatch's no-global
// fallbacks (malloc/free, normalized posix_memalign) so the standalone archive is self-contained.
// The parent build must NOT compile it (the CMake gate keeps it out): the real definitions live
// in allocator_dispatch.cc, and a duplicate exported from libnnacl.so would interpose the
// takeover dispatch with plain system calls.

void *MSLiteMalloc(size_t size) { return malloc(size); }

void MSLiteFree(void *ptr) {
  if (ptr == NULL) {
    return;
  }
  free(ptr);
}

int MSLiteMallocAlign(void **pointer, size_t align, size_t size) {
  if (pointer == NULL) {
    return -1;
  }
  *pointer = NULL;
  if (size == 0) {
    return 0;
  }
  if (align < sizeof(void *) || (align & (align - 1)) != 0) {
    align = sizeof(void *);
  }
  return posix_memalign(pointer, align, size);
}

void MSLiteFreeAlign(void *ptr) {
  if (ptr == NULL) {
    return;
  }
  free(ptr);
}
