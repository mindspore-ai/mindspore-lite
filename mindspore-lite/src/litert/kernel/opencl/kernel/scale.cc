/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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

#include "src/litert/kernel/opencl/kernel/scale.h"
#include <set>
#include <vector>
#include <string>
#include "include/securec.h"
#include "schema/model_generated.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/fp32/common_func_fp32.h"
#include "src/litert/kernel/opencl/utils.h"
#include "src/litert/kernel/opencl/cl/scale.cl.inc"

using mindspore::kernel::KERNEL_ARCH::kGPU;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::lite::opencl::ImageSize;
using mindspore::lite::opencl::MemType;
using mindspore::schema::PrimitiveType_ScaleFusion;

namespace mindspore::kernel {
namespace {
const int INPUT_DATA = 0;
const int INPUT_SCALE = 1;
const int INPUT_OFFSET = 2;

void *UploadBroadcastWeight(lite::opencl::OpenCLAllocator *allocator, const lite::Tensor &weight, size_t count) {
  const auto dtype = weight.data_type();
  if (weight.data() == nullptr || (dtype != kNumberTypeFloat16 && dtype != kNumberTypeFloat32)) {
    MS_LOG(ERROR) << "Invalid Scale broadcast weight.";
    return nullptr;
  }
  const size_t element_size = dtype == kNumberTypeFloat16 ? sizeof(cl_half) : sizeof(cl_float);
  const size_t image_type = dtype == kNumberTypeFloat16 ? CL_HALF_FLOAT : CL_FLOAT;
  const ImageSize image{UP_DIV(count, C4NUM), 1, image_type};
  if (image.width > SIZE_MAX / C4NUM / element_size || weight.Size() < count * element_size) {
    MS_LOG(ERROR) << "Invalid Scale broadcast weight size.";
    return nullptr;
  }
  if (count % C4NUM == 0) {
    return allocator->Malloc(image, weight.data());
  }

  // CL_RGBA consumes all four lanes of the last pixel, even for a partial vector.
  std::vector<uint8_t> padded(image.width * C4NUM * element_size, 0);
  if (memcpy_s(padded.data(), padded.size(), weight.data(), count * element_size) != EOK) {
    MS_LOG(ERROR) << "Failed to copy Scale broadcast weight.";
    return nullptr;
  }
  return allocator->Malloc(image, padded.data());
}
}  // namespace

int ScaleOpenCLKernel::CheckSpecs() {
  auto *param = reinterpret_cast<const ScaleParameter *>(op_parameter_);
  if (param->activation_type_ != ActType_No && param->activation_type_ != ActType_Relu &&
      param->activation_type_ != ActType_Relu6) {
    MS_LOG(WARNING) << "unsupported scale activation type " << param->activation_type_;
    return RET_ERROR;
  }
  auto *scale_param = reinterpret_cast<const ScaleParameter *>(op_parameter_);
  auto in_tensor = in_tensors_.at(INPUT_DATA);
  auto in_shape = in_tensor->shape();
  auto scale_tensor = in_tensors_.at(INPUT_SCALE);
  auto scale_shape = scale_tensor->shape();
  auto axis = scale_param->axis_;
  if (axis < 0) {
    axis += in_shape.size();
  }
  bool isBroadCast = scale_shape.size() != in_shape.size();
  if (isBroadCast) {
    bool isScalar = scale_tensor->ElementsNum() == 1;
    bool isScaleC =
      (in_shape.size() == DIMENSION_4D && axis == kNHWC_C) || (in_shape.size() == DIMENSION_2D && axis == kNHWC_H);
    bool isScaleH = in_shape.size() == DIMENSION_4D && axis == kNHWC_H;
    if (isScalar || !(isScaleC || isScaleH)) {
      MS_LOG(WARNING) << "unsupported scale axis " << axis << ", in shape " << in_shape << ", scale shape"
                      << scale_shape;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

ScaleOpenCLKernel::~ScaleOpenCLKernel() {
  auto allocator = ocl_runtime_->GetAllocator();
  if (scale_ptr_ != nullptr) {
    allocator->Free(scale_ptr_);
    scale_ptr_ = nullptr;
  }
  if (offset_ptr_ != nullptr) {
    allocator->Free(offset_ptr_);
    offset_ptr_ = nullptr;
  }
}

void ScaleOpenCLKernel::Image2dGetWorkGroupSize() {
  local_size_ = {16, 16};
  auto image2d_info = GpuTensorInfo(out_tensors_[0]);
  global_size_ = {image2d_info.width, image2d_info.height};
  OpenCLKernel::AlignGlobalLocal(global_size_, local_size_);
}

int ScaleOpenCLKernel::InitWeights() {
  auto *in_tensor = in_tensors_[INPUT_DATA];
  auto *scale_tensor = in_tensors_[INPUT_SCALE];
  auto *offset_tensor = in_tensors_[INPUT_OFFSET];
  auto scale_dtype = scale_tensor->data_type();
  auto offset_dtype = offset_tensor->data_type();
  if (!weight_vector_flag_ || !scale_tensor->IsConst()) {
    return RET_OK;
  }
  auto allocator = ocl_runtime_->GetAllocator();
  if (broadcast_flag_) {
    const auto count = scale_tensor->shape()[0];
    if (count <= 0 || offset_tensor->ElementsNum() != count ||
        UP_DIV(static_cast<size_t>(count), C4NUM) > ocl_runtime_->GetMaxImage2DWidth()) {
      MS_LOG(ERROR) << "Invalid Scale broadcast weight length.";
      return RET_ERROR;
    }
    scale_ptr_ = UploadBroadcastWeight(allocator.get(), *scale_tensor, count);
    if (scale_ptr_ == nullptr) {
      MS_LOG(ERROR) << "Failed to upload scale.";
      return RET_ERROR;
    }
    offset_ptr_ = UploadBroadcastWeight(allocator.get(), *offset_tensor, count);
    if (offset_ptr_ == nullptr) {
      allocator->Free(scale_ptr_);
      scale_ptr_ = nullptr;
      MS_LOG(ERROR) << "Failed to upload offset.";
      return RET_ERROR;
    }
    return RET_OK;
  }

  auto fp16_enable = ocl_runtime_->GetFp16Enable();
  MS_ASSERT(scale_tensor->data());
  MS_ASSERT(offset_tensor->data());
  if ((scale_tensor->format() == mindspore::NHWC) && (offset_tensor->format() == mindspore::NHWC)) {
    if ((scale_dtype == kNumberTypeFloat32 || scale_dtype == kNumberTypeFloat16) &&
        (offset_dtype == kNumberTypeFloat32 || offset_dtype == kNumberTypeFloat16)) {
      size_t FLT_size = fp16_enable ? sizeof(cl_half) : sizeof(cl_float);
      size_t FLT_type = fp16_enable ? CL_HALF_FLOAT : CL_FLOAT;

      GpuTensorInfo scale_shape = GpuTensorInfo(scale_tensor);
      std::vector<char> scale_data(scale_shape.ElementsC4Num * FLT_size, 0);
      bool scale_dtype_flag = scale_tensor->data_type() == kNumberTypeFloat16;
      PackNHWCToNHWC4(scale_tensor->data(), scale_data.data(), scale_dtype_flag, fp16_enable, scale_shape);
      ImageSize scale_img_size{scale_shape.width, scale_shape.height, FLT_type};
      scale_ptr_ = allocator->Malloc(scale_img_size, scale_data.data());
      if (scale_ptr_ == nullptr) {
        MS_LOG(ERROR) << "Malloc failed.";
        return RET_ERROR;
      }

      GpuTensorInfo offset_shape = GpuTensorInfo(offset_tensor);
      std::vector<char> offset_data(offset_shape.ElementsC4Num * FLT_size, 0);
      bool offset_dtype_flag = offset_tensor->data_type() == kNumberTypeFloat16;
      PackNHWCToNHWC4(offset_tensor->data(), offset_data.data(), offset_dtype_flag, fp16_enable, offset_shape);
      ImageSize offset_img_size{offset_shape.width, offset_shape.height, FLT_type};
      offset_ptr_ = allocator->Malloc(offset_img_size, offset_data.data());
      if (offset_ptr_ == nullptr) {
        MS_LOG(ERROR) << "Malloc failed.";
        return RET_ERROR;
      }
    } else {
      MS_LOG(ERROR) << "Unsupported data type transpose from " << scale_tensor->data_type() << "to "
                    << in_tensor->data_type();
      return RET_ERROR;
    }
  } else {
    MS_LOG(ERROR) << "Unsupported format transpose from " << scale_tensor->format() << "to " << in_tensor->format();
    return RET_ERROR;
  }
  return RET_OK;
}

int ScaleOpenCLKernel::DetermineKernelName(std::string *kernel_name) {
  auto *scale_param = reinterpret_cast<const ScaleParameter *>(op_parameter_);
  auto in_tensor = in_tensors_.at(INPUT_DATA);
  auto in_shape = in_tensor->shape();
  auto scale_tensor = in_tensors_.at(INPUT_SCALE);
  auto scale_shape = scale_tensor->shape();
  axis_ = scale_param->axis_;
  if (axis_ < 0) {
    axis_ += in_shape.size();
  }
  if (scale_shape.size() != in_shape.size()) {
    if (scale_tensor->ElementsNum() == 1) {
      weight_vector_flag_ = false;
      *kernel_name = "BoardcastScale";
    } else if (scale_shape.size() == DIMENSION_1D) {
      weight_vector_flag_ = true;
      broadcast_flag_ = true;
      if ((in_shape.size() == DIMENSION_4D && axis_ == kNHWC_C) ||
          (in_shape.size() == DIMENSION_2D && axis_ == kNHWC_H)) {
        *kernel_name = "Scale_C";
      } else if (in_shape.size() == DIMENSION_4D && axis_ == kNHWC_H) {
        *kernel_name = "Scale_H";
        broadcast_H_flag_ = true;
      } else {
        MS_LOG(ERROR) << "unsupported scale axis " << axis_;
        return RET_ERROR;
      }
    } else {
      MS_LOG(ERROR) << "unsupported scale axis " << axis_ << ", in shape " << in_shape << ", scale shape"
                    << scale_shape;
      return RET_ERROR;
    }
  } else {
    weight_vector_flag_ = true;
    *kernel_name = "Scale";
  }
  if (out_mem_type_ == MemType::IMG) {
    *kernel_name += "_IMG";
  } else {
    *kernel_name += "_BUF";
  }
  return RET_OK;
}

int ScaleOpenCLKernel::Prepare() {
  std::string kernel_name;
  auto ret = DetermineKernelName(&kernel_name);
  if (ret != RET_OK) {
    return ret;
  }

  const std::string program_name = "Scale";
  std::string source = GetActDefines() + scale_source;
  if (!ocl_runtime_->LoadSource(program_name, source)) {
    MS_LOG(ERROR) << "Load source failed.";
    return RET_ERROR;
  }
  auto build_options_ext = CreateBuildOptionsExtByDType(this->registry_data_type_);
  ret = ocl_runtime_->BuildKernel(kernel_, program_name, kernel_name, build_options_ext);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Build kernel failed.";
    return ret;
  }
  Image2dGetWorkGroupSize();
  ret = InitWeights();
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "InitWeights failed.";
    return ret;
  }
  MS_LOG(DEBUG) << kernel_name << " Init Done!";
  return RET_OK;
}

int ScaleOpenCLKernel::SetScalarArgs(int *arg_idx) {
#ifdef ENABLE_FP16
  if (in_tensors_[INPUT_SCALE]->data_type() == kNumberTypeFloat32) {
    float scale = static_cast<float *>(in_tensors_[INPUT_SCALE]->data())[0];
    float offset = static_cast<float *>(in_tensors_[INPUT_OFFSET]->data())[0];
    if (ocl_runtime_->SetKernelArg(kernel_, (*arg_idx)++, scale) != CL_SUCCESS) {
      return RET_ERROR;
    }
    if (ocl_runtime_->SetKernelArg(kernel_, (*arg_idx)++, offset) != CL_SUCCESS) {
      return RET_ERROR;
    }
  } else if (in_tensors_[INPUT_SCALE]->data_type() == kNumberTypeFloat16) {
    float16_t scale = static_cast<float16_t *>(in_tensors_[INPUT_SCALE]->data())[0];
    float16_t offset = static_cast<float16_t *>(in_tensors_[INPUT_OFFSET]->data())[0];
    if (ocl_runtime_->SetKernelArg(kernel_, (*arg_idx)++, static_cast<float>(scale)) != CL_SUCCESS) {
      return RET_ERROR;
    }
    if (ocl_runtime_->SetKernelArg(kernel_, (*arg_idx)++, static_cast<float>(offset)) != CL_SUCCESS) {
      return RET_ERROR;
    }
  } else {
    MS_LOG(ERROR) << "Unsupported data type " << in_tensors_[INPUT_SCALE]->data_type();
    return RET_ERROR;
  }
#else
  if (in_tensors_[INPUT_SCALE]->data_type() == kNumberTypeFloat32) {
    float scale = static_cast<float *>(in_tensors_[INPUT_SCALE]->data())[0];
    float offset = static_cast<float *>(in_tensors_[INPUT_OFFSET]->data())[0];
    if (ocl_runtime_->SetKernelArg(kernel_, (*arg_idx)++, scale) != CL_SUCCESS) {
      return RET_ERROR;
    }
    if (ocl_runtime_->SetKernelArg(kernel_, (*arg_idx)++, offset) != CL_SUCCESS) {
      return RET_ERROR;
    }
  } else {
    MS_LOG(ERROR) << "Unsupported data type " << in_tensors_[INPUT_SCALE]->data_type();
    return RET_ERROR;
  }
#endif
  return RET_OK;
}

int ScaleOpenCLKernel::SetKernelArg(int *idx) {
  int arg_idx = 0;
  MS_CHECK_TRUE_RET(ocl_runtime_->SetKernelArg(kernel_, arg_idx++, in_tensors_[0]->data()) == CL_SUCCESS, RET_ERROR);
  if (weight_vector_flag_) {
    void *scale = scale_ptr_ == nullptr ? in_tensors_[INPUT_SCALE]->data() : scale_ptr_;
    void *offset = offset_ptr_ == nullptr ? in_tensors_[INPUT_OFFSET]->data() : offset_ptr_;
    if (ocl_runtime_->SetKernelArg(kernel_, arg_idx++, scale) != CL_SUCCESS) {
      return RET_ERROR;
    }
    if (ocl_runtime_->SetKernelArg(kernel_, arg_idx++, offset) != CL_SUCCESS) {
      return RET_ERROR;
    }
  } else {
    auto ret = SetScalarArgs(&arg_idx);
    if (ret != RET_OK) {
      return ret;
    }
  }
  if (ocl_runtime_->SetKernelArg(kernel_, arg_idx++, out_tensors_[INPUT_DATA]->data()) != CL_SUCCESS) {
    return RET_ERROR;
  }
  cl_int2 output_shape{static_cast<int>(global_size_[kNHWC_N]), static_cast<int>(global_size_[kNHWC_H])};
  if (ocl_runtime_->SetKernelArg(kernel_, arg_idx++, output_shape) != CL_SUCCESS) {
    return RET_ERROR;
  }
  *idx = arg_idx;
  return RET_OK;
}

int ScaleOpenCLKernel::Run() {
  MS_LOG(DEBUG) << this->name() << " Running!";
  auto *param = reinterpret_cast<const ScaleParameter *>(op_parameter_);
  int arg_idx = 0;

  if (SetKernelArg(&arg_idx) != RET_OK) {
    MS_LOG(ERROR) << "SetKernelArg failed.";
    return RET_ERROR;
  }

  if (weight_vector_flag_ && broadcast_flag_) {
    if (broadcast_H_flag_) {
      if (ocl_runtime_->SetKernelArg(kernel_, arg_idx++, in_tensors_[INPUT_SCALE]->shape()[0]) != CL_SUCCESS) {
        MS_LOG(ERROR) << "SetKernelArg failed.";
        return RET_ERROR;
      }
    } else {
      if (ocl_runtime_->SetKernelArg(kernel_, arg_idx++, UP_DIV(in_tensors_[INPUT_SCALE]->shape()[0], C4NUM)) !=
          CL_SUCCESS) {
        MS_LOG(ERROR) << "SetKernelArg failed.";
        return RET_ERROR;
      }
    }
  }
  if (ocl_runtime_->SetKernelArg(kernel_, arg_idx++, param->activation_type_) != CL_SUCCESS) {
    MS_LOG(ERROR) << "SetKernelArg failed.";
    return RET_ERROR;
  }
  if (ocl_runtime_->RunKernel(kernel_, global_range_, local_range_, nullptr, &event_) != RET_OK) {
    MS_LOG(ERROR) << "RunKernel failed.";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kGPU, kNumberTypeFloat32, PrimitiveType_ScaleFusion, OpenCLKernelCreator<ScaleOpenCLKernel>)
REG_KERNEL(kGPU, kNumberTypeFloat16, PrimitiveType_ScaleFusion, OpenCLKernelCreator<ScaleOpenCLKernel>)
}  // namespace mindspore::kernel
