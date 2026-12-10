/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_SRC_COMMON_MMAP_UTILS_H_
#define MINDSPORE_LITE_SRC_COMMON_MMAP_UTILS_H_

#include <string>

namespace mindspore {
namespace lite {
void *ReadFileByMmap(const std::string &file, size_t *size);
// Unmap a buffer obtained from ReadFileByMmap. A null buffer is a no-op that returns false
// (nothing was unmapped): on Linux munmap(nullptr, size) silently succeeds, so the return value
// is the only way to observe that the guard suppressed the call. Otherwise returns whether the
// munmap succeeded.
bool UnmapMmapBuffer(void *buffer, size_t size);
}  // namespace lite
}  // namespace mindspore
#endif
