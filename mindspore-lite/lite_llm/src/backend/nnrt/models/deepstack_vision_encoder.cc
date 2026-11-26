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
#include "backend/nnrt/models/deepstack_vision_encoder.h"

#include <cstring>
#include <limits>
#include <iterator>

#include "backend/nnrt/nnrt_log.h"
#include "backend/nnrt/nnrt_wrapper.h"

namespace mslite {
namespace backend {
namespace nnrt {
namespace {
constexpr size_t kVisionInputCount = 1;
constexpr size_t kVisionOutputCount = 2;
}  // namespace

static bool ValidateVisionContract(OH_NNExecutor *executor) {
  const auto &api = NNRTWrapper::GetApi();
  if (api.Executor_GetInputCount != nullptr && api.Executor_GetOutputCount != nullptr) {
    size_t in_count = 0;
    size_t out_count = 0;
    if (api.Executor_GetInputCount(executor, &in_count) != 0 || in_count != kVisionInputCount ||
        api.Executor_GetOutputCount(executor, &out_count) != 0 || out_count != kVisionOutputCount) {
      MS_LOG(ERROR) << "vision I/O contract mismatch: inputs=" << in_count << " outputs=" << out_count;
      return false;
    }
  }
  if (api.TensorDesc_GetName != nullptr) {
    NN_TensorDesc *desc = api.Executor_CreateInputTensorDesc(executor, 0);
    const char *name = nullptr;
    const bool wrong_name = desc != nullptr && api.TensorDesc_GetName(desc, &name) == 0 && name != nullptr &&
                            std::strcmp(name, "pixel_values") != 0;
    if (desc != nullptr) {
      api.TensorDesc_Destroy(&desc);
    }
    if (wrong_name) {
      MS_LOG(ERROR) << "vision input 0 is not pixel_values";
      return false;
    }
  }

  return true;
}

bool DeepStackVisionEncoder::Build(const std::shared_ptr<MslPackageReader> &reader, const std::string &vision_omc_entry,
                                   const std::string &vision_weight_entry, const std::string &package_root,
                                   size_t device_id, int pixel_rows, int pixel_cols, int grid_h, int grid_w,
                                   int hidden_size, int num_deepstack) {
  if (reader == nullptr || vision_omc_entry.empty() || pixel_rows <= 0 || pixel_cols <= 0 || grid_h <= 0 ||
      grid_w <= 0 || hidden_size <= 0 || num_deepstack <= 0 || grid_h > std::numeric_limits<int>::max() / grid_w) {
    MS_LOG(ERROR) << "DeepStackVisionEncoder::Build: invalid arguments";
    return false;
  }
  NnrtGraphSource source;
  source.package_reader = reader;
  source.model_path = vision_omc_entry;
  source.package_root = package_root;
  source.weight_entry = vision_weight_entry;
  source.device_id = device_id;
  source.extract_sibling_weights = true;
  if (!graph_.Build(source)) {
    return false;
  }

  if (!ValidateVisionContract(graph_.executor())) {
    return false;
  }

  hidden_size_ = hidden_size;
  num_deepstack_ = num_deepstack;
  pixel_rows_ = pixel_rows;
  pixel_cols_ = pixel_cols;
  image_rows_ = grid_h * grid_w;
  const int32_t pixel_shape[2] = {pixel_rows_, pixel_cols_};
  pixel_tensor_ = graph_.CreateInputTensor(0, pixel_shape, std::size(pixel_shape), kOhNnFloat16);
  image_out_tensor_ = CreateOutputTensor(0);
  deepstack_out_tensor_ = CreateOutputTensor(1);
  if (pixel_tensor_ == nullptr || image_out_tensor_ == nullptr || deepstack_out_tensor_ == nullptr) {
    MS_LOG(ERROR) << "vision tensor creation failed";
    return false;
  }
  inputs_ = {pixel_tensor_};
  outputs_ = {image_out_tensor_, deepstack_out_tensor_};
  return true;
}

NN_Tensor *DeepStackVisionEncoder::CreateOutputTensor(size_t index) {
  const auto &api = NNRTWrapper::GetApi();
  NN_TensorDesc *desc = api.Executor_CreateOutputTensorDesc(graph_.executor(), index);
  if (desc == nullptr) {
    return nullptr;
  }
  int32_t dtype = kOhNnFloat16;
  if (api.TensorDesc_GetDataType != nullptr) {
    api.TensorDesc_GetDataType(desc, &dtype);
  }
  int32_t *shape = nullptr;
  size_t rank = 0;
  size_t elements = 1;
  const bool valid_shape =
    api.TensorDesc_GetShape(desc, &shape, &rank) == 0 && TensorElementCount(shape, rank, &elements);
  const size_t rows = static_cast<size_t>(image_rows_);
  const size_t width = static_cast<size_t>(hidden_size_);
  const size_t planes = index == 0 ? 1 : static_cast<size_t>(num_deepstack_);
  if (rows > std::numeric_limits<size_t>::max() / width || rows * width > std::numeric_limits<size_t>::max() / planes ||
      rows * width * planes > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
    api.TensorDesc_Destroy(&desc);
    return nullptr;
  }
  const size_t expected = rows * width * planes;
  size_t byte_size = 0;
  const bool known_bytes = api.TensorDesc_GetByteSize != nullptr && api.TensorDesc_GetByteSize(desc, &byte_size) == 0;
  api.TensorDesc_Destroy(&desc);
  if (valid_shape && dtype != kOhNnFloat16) {
    MS_LOG(ERROR) << "vision output " << index << " dtype " << dtype << " is not fp16";
    return nullptr;
  }
  if ((valid_shape && elements < expected) || (valid_shape && known_bytes && byte_size < expected * sizeof(uint16_t))) {
    MS_LOG(ERROR) << "vision output " << index << " is smaller than the expected image rows";
    return nullptr;
  }
  const int32_t image_shape[2] = {image_rows_, hidden_size_};
  const int32_t deep_shape[3] = {num_deepstack_, image_rows_, hidden_size_};
  return index == 0 ? graph_.CreateOutputTensor(index, image_shape, std::size(image_shape))
                    : graph_.CreateOutputTensor(index, deep_shape, std::size(deep_shape));
}

bool DeepStackVisionEncoder::Run(const uint16_t *pixel_values, size_t pixel_count) {
  const size_t expected = static_cast<size_t>(pixel_rows_) * static_cast<size_t>(pixel_cols_);
  if (pixel_tensor_ == nullptr || pixel_values == nullptr || pixel_count != expected) {
    MS_LOG(ERROR) << "vision Run: invalid input or executor not built";
    return false;
  }
  if (!graph_.WriteTensor(pixel_tensor_, pixel_values, expected * sizeof(uint16_t)) || !graph_.Run(inputs_, outputs_)) {
    MS_LOG(ERROR) << "vision RunSync failed";
    return false;
  }
  const auto &api = NNRTWrapper::GetApi();
  const void *image_raw = api.Tensor_GetDataBuffer(image_out_tensor_);
  const void *deep_raw = api.Tensor_GetDataBuffer(deepstack_out_tensor_);
  if (image_raw == nullptr || deep_raw == nullptr) {
    return false;
  }
  const size_t image_elems = static_cast<size_t>(image_rows_) * hidden_size_;
  const size_t deep_elems = static_cast<size_t>(num_deepstack_) * image_elems;
  image_embeds_.assign(static_cast<const uint16_t *>(image_raw),
                       static_cast<const uint16_t *>(image_raw) + image_elems);
  deepstack_.assign(static_cast<const uint16_t *>(deep_raw), static_cast<const uint16_t *>(deep_raw) + deep_elems);
  return true;
}

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite
