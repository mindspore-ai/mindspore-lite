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

#include "src/litert/kernel/cpu/int8/conv3d_int8_cpu_kernel.h"
#include <algorithm>
#include <array>
#include "src/litert/kernel_registry.h"
#include "include/errorcode.h"
#include "nnacl_c/base/conv3d_base.h"
#include "nnacl_c/conv3d_parameter.h"

using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;

namespace mindspore::kernel {
namespace {
constexpr size_t kConv3dDimNum = 5;
using Conv3dShape = std::array<int, kConv3dDimNum>;

bool FillConv3dShape(const std::vector<int> &shape, Conv3dShape *out_shape) {
  if (shape.size() < kConv3dDimNum) {
    return false;
  }
  std::copy_n(shape.begin(), kConv3dDimNum, out_shape->begin());
  return true;
}
}  // namespace

int Conv3DInt8CPUKernel::Run() {
  CHECK_LESS_RETURN(in_tensors_.size(), C2NUM);
  CHECK_LESS_RETURN(out_tensors_.size(), 1);
  auto *param = reinterpret_cast<Conv3DParameter *>(op_parameter_);
  auto in = reinterpret_cast<int8_t *>(in_tensors_[0]->data());
  auto weight = reinterpret_cast<int8_t *>(in_tensors_[1]->data());
  auto bias = in_tensors_.size() > C2NUM ? reinterpret_cast<int32_t *>(in_tensors_[C2NUM]->data()) : nullptr;
  auto out = reinterpret_cast<int8_t *>(out_tensors_[0]->data());
  auto in_quant = in_tensors_[0]->quant_params();
  auto w_quant = in_tensors_[1]->quant_params();
  auto out_quant = out_tensors_[0]->quant_params();
  if (in_quant.empty() || w_quant.empty() || out_quant.empty()) {
    return RET_ERROR;
  }
  auto in_shape = in_tensors_[0]->shape();
  auto w_shape = in_tensors_[1]->shape();
  auto out_shape = out_tensors_[0]->shape();
  if (in_shape.size() != kConv3dDimNum || w_shape.size() != kConv3dDimNum || out_shape.size() != kConv3dDimNum) {
    MS_LOG(ERROR) << "Conv3D int8 requires rank-5 input, weight and output.";
    return RET_ERROR;
  }
  Conv3dShape in5;
  Conv3dShape w5;
  Conv3dShape out5;
  if (!FillConv3dShape(in_shape, &in5) || !FillConv3dShape(w_shape, &w5) || !FillConv3dShape(out_shape, &out5)) {
    MS_LOG(ERROR) << "Conv3D int8 shape rank is less than 5.";
    return RET_ERROR;
  }
  int nnacl_ret;
  if (param->format == 1) {
    nnacl_ret =
      Conv3DBaseInt8Ndhw(out, in, weight, bias, in5.data(), w5.data(), out5.data(), param->strides, param->pads,
                         in_quant.front().scale, in_quant.front().zeroPoint, w_quant.front().scale,
                         w_quant.front().zeroPoint, out_quant.front().scale, out_quant.front().zeroPoint);
  } else {
    nnacl_ret = Conv3DBaseInt8(out, in, weight, bias, in5.data(), w5.data(), out5.data(), param->strides, param->pads,
                               in_quant.front().scale, in_quant.front().zeroPoint, w_quant.front().scale,
                               w_quant.front().zeroPoint, out_quant.front().scale, out_quant.front().zeroPoint);
  }
  return nnacl_ret == NNACL_OK ? RET_OK : RET_ERROR;
}

REG_KERNEL(kCPU, kNumberTypeInt8, PrimType_Inner_Conv3D, LiteKernelCreator<Conv3DInt8CPUKernel>)
}  // namespace mindspore::kernel
