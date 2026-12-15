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
#include "backend/common/graph_executor.h"

#include <mutex>

namespace mslite_llm {

size_t TensorAttr::ElementCount() const {
  size_t count = 1;
  for (const int64_t dim : shape) {
    count *= static_cast<size_t>(dim);
  }
  return count;
}

TensorDtype TensorDtypeFromOhNn(int32_t dtype, bool *known) {
  *known = true;
  switch (dtype) {
    case kOhNnCodeInt8:
      return TensorDtype::kInt8;
    case kOhNnCodeInt32:
      return TensorDtype::kInt32;
    case kOhNnCodeUint8:
      return TensorDtype::kUint8;
    case kOhNnCodeFloat16:
      return TensorDtype::kFp16;
    case kOhNnCodeFloat32:
      return TensorDtype::kFp32;
    default:
      *known = false;
      return TensorDtype::kFp32;
  }
}

GraphExecutorFactory &GraphExecutorFactory::Instance() {
  static GraphExecutorFactory instance;
  return instance;
}

bool GraphExecutorFactory::Register(const std::string &backend, GraphExecutorCreator creator) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (backend.empty() || !creator || creators_.count(backend) != 0) {
    return false;
  }
  creators_.emplace(backend, std::move(creator));
  return true;
}

std::unique_ptr<GraphExecutor> GraphExecutorFactory::Create(const std::string &backend) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto it = creators_.find(backend);
  return it == creators_.end() ? nullptr : it->second();
}

}  // namespace mslite_llm
