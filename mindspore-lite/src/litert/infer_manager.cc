/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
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
#include "src/litert/infer_manager.h"
#include <algorithm>
#include <set>
#include <string>
#include <memory>
#include "src/common/prim_util.h"
#include "src/common/tensor_util.h"
#include "src/litert/cxx_api/tensor/tensor_impl.h"
#include "schema/model_generated.h"
#include "include/errorcode.h"
#include "nnacl_c/errorcode.h"
#include "src/tensorlist.h"
#include "include/registry/register_kernel_interface.h"
#include "src/litert/kernel_registry.h"
#include "src/litert/allocator_dispatch.h"

namespace mindspore {
namespace lite {
namespace {
static const size_t kNumMaxMallocSize = GetMaxMallocSize();
}  // namespace

bool InferCheckerAll(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
  if (outputs.empty()) {
    return false;
  }
  auto out = outputs.front();
  if (out == nullptr) {
    return false;
  }
  if (!out->get_shape_changed() && std::any_of(inputs.begin(), inputs.end(), [](const lite::Tensor *input) {
        if (input == nullptr) {
          return false;
        }
        return input->get_shape_changed();
      })) {
    return false;
  }
  auto shape = out->shape();
  return !std::any_of(shape.begin(), shape.end(), [](const int dim) { return dim < 0; });
}

bool InferCheckerInput(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
  if (outputs.empty()) {
    return false;
  }
  if (outputs.front() == nullptr) {
    return false;
  }
  return std::all_of(outputs.begin(), outputs.end(),
                     [](const lite::Tensor *output) {
                       if (output == nullptr) {
                         return false;
                       }
                       return output->get_shape_changed();
                     }) ||
         std::all_of(inputs.begin(), inputs.end(), [](const lite::Tensor *input) {
           if (input == nullptr) {
             return false;
           }
           return !input->get_shape_changed();
         });
}

bool InferCheckerOutput(const std::vector<Tensor *> &inputs, const std::vector<Tensor *> &outputs) {
  if (outputs.empty()) {
    return false;
  }
  if (outputs.front() == nullptr) {
    return false;
  }
  auto shape = outputs.front()->shape();
  return !std::any_of(shape.begin(), shape.end(), [](const int dim) { return dim < 0; });
}

std::shared_ptr<kernel::KernelInterface> GetKernelInterfaceForNode(const void *primitive,
                                                                   const std::set<std::string> &providers,
                                                                   int schema_version, const kernel::Kernel *kernel) {
#ifndef CUSTOM_KERNEL_REGISTRY_CLIP
  bool is_custom_node = false;
  if (kernel == nullptr) {
    if (IsCustomNode(primitive, schema_version)) {
      is_custom_node = true;
    }
  } else if (kernel->type() == schema::PrimitiveType_Custom) {
    is_custom_node = true;
  }
  std::shared_ptr<kernel::KernelInterface> kernel_interface;
  if (is_custom_node) {
    kernel_interface = registry::RegisterKernelInterface::GetKernelInterface(
      "", static_cast<const schema::Primitive *>(primitive), kernel);
  } else {
    for (auto &&provider : providers) {
      kernel_interface = registry::RegisterKernelInterface::GetKernelInterface(
        provider, static_cast<const schema::Primitive *>(primitive), kernel);
      if (kernel_interface != nullptr) {
        break;
      }
    }
  }
  return kernel_interface;
#else
  return nullptr;
#endif
}

#ifndef CUSTOM_KERNEL_REGISTRY_CLIP
namespace {
std::vector<mindspore::MSTensor> ToMSTensorVector(const std::vector<lite::Tensor *> &tensors) {
  std::vector<mindspore::MSTensor> result;
  result.reserve(tensors.size());
  (void)std::transform(tensors.begin(), tensors.end(), std::back_inserter(result), [](lite::Tensor *tensor) {
    return mindspore::MSTensor(std::make_shared<LiteTensorImpl>(tensor));
  });
  return result;
}

int CheckInferResult(Status ret, const std::vector<lite::Tensor *> &outputs, const void *primitive,
                     int schema_version) {
  if (ret == kLiteInferInvalid) {
    for (auto output : outputs) {
      output->set_shape({-1});
    }
    return RET_INFER_INVALID;
  }
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "op_type: " << GetPrimitiveTypeName(primitive, schema_version) << " infer fail!ret: " << ret;
    return RET_ERROR;
  }
  return RET_OK;
}
}  // namespace
#endif

int KernelInferShape(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                     const void *primitive, std::set<std::string> &&providers, int schema_version,
                     const kernel::Kernel *kernel) {
#ifndef CUSTOM_KERNEL_REGISTRY_CLIP
  if (primitive == nullptr && kernel == nullptr) {
    return RET_NOT_SUPPORT;
  }
  auto kernel_interface = GetKernelInterfaceForNode(primitive, providers, schema_version, kernel);
  if (kernel_interface == nullptr) {
    return RET_NOT_SUPPORT;
  }
  auto in_tensors = ToMSTensorVector(inputs);
  auto out_tensors = ToMSTensorVector(outputs);
  auto ret =
    kernel_interface->Infer(&in_tensors, &out_tensors, static_cast<const schema::Primitive *>(primitive), kernel);
  return CheckInferResult(ret, outputs, primitive, schema_version);
#endif
  return lite::RET_NOT_SUPPORT;
}

int CheckInfershapeResult(int result, const std::vector<lite::Tensor *> &inputs,
                          const std::vector<lite::Tensor *> &outputs, OpParameter *parameter) {
  CHECK_NULL_RETURN(parameter);
  if (result == NNACL_INFER_INVALID) {
    return RET_INFER_INVALID;
  } else if (result != NNACL_OK) {
    if (result == NNACL_FORMAT_ERROR) {
      MS_LOG(WARNING) << "Unexpected input format " << inputs[0]->format();
    }
    return RET_INFER_ERR;
  }

  for (auto output : outputs) {
    auto element_num = output->ElementsNum();
    if (element_num < 0) {
      continue;
    }
    if (static_cast<size_t>(element_num) >= kNumMaxMallocSize / sizeof(int64_t)) {
      MS_LOG(ERROR) << "The size of output tensor is too big, output size: " << output->ElementsNum();
      return RET_INFER_ERR;
    }
  }

  parameter->is_zero_shape_ = true;
  size_t zero_shape_num = 0;
  for (auto tensor : outputs) {
    for (size_t i = 0; i < tensor->shape().size(); i++) {
      if (tensor->shape()[i] == 0) {
        zero_shape_num++;
        break;
      }
    }
  }
  if (zero_shape_num != outputs.size()) {
    parameter->is_zero_shape_ = false;
  }
  return RET_OK;
}

// The online phase of shape operator fusion precomputes the output data during the infer shape
// stage: CalculateOutput MSLiteMallocs the shape buffer straight into the embedded TensorC, bypassing
// the Tensor::set_data / MallocData path, so the allocator ref count was never registered and the
// tensor may not carry the allocator that served the buffer. FreeData releases own-data only when
// allocator->DecRefCount(ptr) <= 0; an unregistered pointer reads as 1 and the buffer would leak
// (and skew takeover alloc/free counting). Complete the protocol pair the same way MallocData
// does after allocating: adopt the allocator that actually served the buffer and register the
// ref count. That is the process-global dispatch target whenever one is registered — the first
// session's allocator (first-wins), not necessarily this session's: registering on a
// non-serving allocator leaks the buffer, or worse frees global-allocator memory through a
// foreign raw-free path. Without a global the buffer is system-malloc'd and the session
// allocator's not-found path (DecRefCount == -1 <= 0, then Free falls back to free) stays
// correct.
void AdoptShapeFusionOutput(lite::Tensor *output, void *data, const std::shared_ptr<Allocator> &allocator) {
  output->set_own_data(true);
  output->set_category(CONST_TENSOR);
  auto serving = mindspore::GetGlobalAllocator();
  if (serving == nullptr) {
    serving = allocator;
  }
  if (serving != nullptr && !IS_RUNTIME_ALLOCATOR(serving)) {
    output->set_allocator(serving);
    (void)serving->SetRefCount(data, 1);
  } else if (serving != nullptr) {
    // Runtime allocators make Tensor::FreeData return early, so leaving one attached leaks the
    // adopted buffer at teardown. With no global registered the buffer came from the dispatch's
    // system fallback, so detach and let FreeData release it via free() — the matching origin.
    // (serving == nullptr keeps the tensor's existing state: the null-allocator FreeData path
    // already releases fallback-origin buffers correctly.)
    output->set_allocator(nullptr);
  }
}

int KernelInferShape(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                     OpParameter *parameter, std::shared_ptr<Allocator> allocator) {
  MS_CHECK_TRUE_MSG(parameter != nullptr, RET_ERROR, "parameter is nullptr.");
  if (inputs.empty()) {
    MS_LOG(ERROR) << "No input!";
    return RET_ERROR;
  }
  if (parameter->type_ == static_cast<int>(PrimType_Inner_ThirdPartyModel)) {
    MS_LOG(INFO) << "No need infer shape for PrimType_Inner_ThirdPartyModel.";
    return RET_OK;
  }
  std::vector<TensorC *> in_tensors;
  std::vector<TensorC *> out_tensors;
  int ret = GenerateInTensorC(inputs, &in_tensors, allocator);
  if (ret != RET_OK) {
    FreeInTensorC(&in_tensors, allocator);
    return RET_ERROR;
  }
  ret = GenerateOutTensorC(parameter, outputs, &out_tensors);
  if (ret != RET_OK) {
    FreeInTensorC(&in_tensors, allocator);
    FreeOutTensorC(&out_tensors, allocator);
    return RET_ERROR;
  }
  auto infer_shape_func = GetInferFunc(parameter->type_);
  if (infer_shape_func == nullptr) {
    MS_LOG(ERROR) << "Get infershape func failed! type:" << PrimitiveCurVersionTypeName(parameter->type_);
    FreeInTensorC(&in_tensors, allocator);
    FreeOutTensorC(&out_tensors, allocator);
    return RET_ERROR;
  }
  ret = infer_shape_func(static_cast<TensorC **>(in_tensors.data()), in_tensors.size(), out_tensors.data(),
                         out_tensors.size(), parameter);
  FreeInTensorC(&in_tensors, allocator);
  for (size_t i = 0; i < out_tensors.size(); i++) {
    if (out_tensors.at(i) == nullptr) {
      continue;
    }
    if (reinterpret_cast<TensorListC *>(out_tensors.at(i))->data_type_ == TypeIdC::kObjectTypeTensorType) {
      auto *tensor_list_c = reinterpret_cast<TensorListC *>(out_tensors.at(i));
      auto tensor_list = MallocTensorListDataAccordingToTensorListC(outputs.at(i), tensor_list_c);
      if (tensor_list == nullptr) {
        MS_LOG(ERROR) << "get as tensorlist failed";
        FreeOutTensorC(&out_tensors, allocator);
        return RET_ERROR;
      }
      auto tensor_ret = TensorListC2TensorList(tensor_list_c, tensor_list);
      if (tensor_ret != RET_OK) {
        MS_LOG(ERROR) << "TensorCList2TensorList failed";
        FreeOutTensorC(&out_tensors, allocator);
        return tensor_ret;
      }
    } else {
      // During the online phase of shape operator fusion, the output data is computed in advance during the infer shape
      // stage. Therefore, the output data is not nullptr and is constant.
      if (parameter->type_ == static_cast<int>(PrimType::PrimType_Inner_ShapeFusion) &&
          out_tensors.at(i)->data_ != nullptr) {
        AdoptShapeFusionOutput(outputs.at(i), out_tensors.at(i)->data_, allocator);
      }
    }

    if (ret == NNACL_INFER_INVALID) {
      outputs.at(i)->set_shape({-1});
    }
    outputs.at(i)->set_shape_changed(true);
  }
  FreeOutTensorC(&out_tensors, allocator);

  return CheckInfershapeResult(ret, inputs, outputs, parameter);
}
}  // namespace lite
}  // namespace mindspore
