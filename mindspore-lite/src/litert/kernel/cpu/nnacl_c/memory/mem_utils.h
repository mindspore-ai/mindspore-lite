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

#ifndef NNACL_MEMORY_MEM_UTILS_H
#define NNACL_MEMORY_MEM_UTILS_H

#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
void *NNACLMemMalloc(size_t size);
void NNACLMemFree(void *pointer);
int NNACLMemMallocAlign(void **pointer, size_t align_size, size_t size);
void NNACLMemFreeAlign(void *pointer);

typedef void *(*NNACLMalloc)(size_t);
typedef void (*NNACLFree)(void *);
typedef int (*NNACLMallocAlign)(void **, size_t, size_t);
typedef void (*NNACLFreeAlign)(void *);

int RegisterNnaclAllocator(NNACLMalloc malloc_func, NNACLFree free_func, NNACLMallocAlign malloc_align_func,
                           NNACLFreeAlign free_align_func);

#ifdef __cplusplus
}
#endif
#endif  // NNACL_MEMORY_MEM_UTILS_H
