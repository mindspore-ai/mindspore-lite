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

#include "src/litert/kernel/cpu/int8/lstm_int8.h"
#include <memory>
#include <vector>
#include "schema/model_generated.h"
#include "src/litert/allocator_dispatch.h"
#include "src/litert/kernel_registry.h"
#include "include/errorcode.h"
#include "include/securec.h"
#include "nnacl_c/int8/quant_dtype_cast_int8.h"
#include "nnacl_c/memory/mem_utils.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_LSTM;

namespace mindspore::kernel {

LstmInt8CPUKernel::~LstmInt8CPUKernel() { FreeShadowBuffers(); }

void LstmInt8CPUKernel::FreeShadowBuffers() {
  // Shadow tensors own their buffers (own_data=true), so deleting the tensors
  // releases the buffers exactly once.
  for (auto *t : shadow_in_tensors_) delete t;
  for (auto *t : shadow_out_tensors_) delete t;
  shadow_in_tensors_.clear();
  shadow_out_tensors_.clear();
}

int LstmInt8CPUKernel::DequantizeInputs() {
  for (size_t i = 0; i < orig_in_tensors_.size(); ++i) {
    auto *src = orig_in_tensors_[i];
    auto *dst = shadow_in_tensors_[i];
    if (src->data_type() != kNumberTypeInt8) {
      continue;
    }
    auto quant_args = src->quant_params();
    if (quant_args.empty()) {
      MS_LOG(ERROR) << "in_tensor[" << i << "] has no quant params";
      return RET_ERROR;
    }
    float scale = quant_args.front().scale;
    int32_t zp = quant_args.front().zeroPoint;
    auto elem_count = src->ElementsNum();
    auto *int8_data = static_cast<const int8_t *>(src->data());
    auto *fp32_data = static_cast<float *>(dst->data());
    DoDequantizeInt8ToFp32(int8_data, fp32_data, scale, zp, elem_count);
  }
  return RET_OK;
}

int LstmInt8CPUKernel::QuantizeOutputs() {
  for (size_t i = 0; i < orig_out_tensors_.size(); ++i) {
    auto *dst = orig_out_tensors_[i];
    auto *src = shadow_out_tensors_[i];
    if (dst->data_type() != kNumberTypeInt8) {
      // shadow keeps the original dtype and was written in place by the fp32 kernel
      // when its dtype matches; nothing to requantize.
      continue;
    }
    auto quant_args = dst->quant_params();
    if (quant_args.empty()) {
      MS_LOG(ERROR) << "out_tensor[" << i << "] has no quant params";
      return RET_ERROR;
    }
    float scale = quant_args.front().scale;
    int32_t zp = quant_args.front().zeroPoint;
    auto elem_count = dst->ElementsNum();
    auto *fp32_data = static_cast<const float *>(src->data());
    auto *int8_data = static_cast<int8_t *>(dst->data());
    DoQuantizeFp32ToInt8(fp32_data, int8_data, scale, zp, elem_count, INT8_MIN, INT8_MAX);
  }
  return RET_OK;
}

int LstmInt8CPUKernel::PrepareShadowBuffers() {
  for (auto *t : orig_in_tensors_) {
    // int8 inputs are dequantized into a fp32 shadow; other dtypes (int32 seq_lens,
    // float/int32 bias) keep their dtype and copy the original bytes so the kernel
    // never sees uninitialized data.
    bool need_dequant = t->data_type() == kNumberTypeInt8;
    auto shadow =
      std::make_unique<lite::Tensor>(need_dequant ? kNumberTypeFloat32 : t->data_type(), t->shape(), t->format());
    auto *buf = malloc(shadow->Size());
    if (buf == nullptr) {
      MS_LOG(ERROR) << "malloc shadow buffer failed";
      return RET_ERROR;
    }
    shadow->set_data(buf);
    if (!need_dequant) {
      MS_CHECK_TRUE_RET(t->data() != nullptr && t->Size() <= shadow->Size(), RET_ERROR);
      if (memcpy_s(buf, shadow->Size(), t->data(), t->Size()) != EOK) {
        MS_LOG(ERROR) << "memcpy shadow buffer failed.";
        return RET_ERROR;
      }
    }
    shadow_in_tensors_.push_back(shadow.get());
    shadow.release();
  }
  for (auto *t : orig_out_tensors_) {
    bool need_quant = t->data_type() == kNumberTypeInt8;
    auto shadow =
      std::make_unique<lite::Tensor>(need_quant ? kNumberTypeFloat32 : t->data_type(), t->shape(), t->format());
    auto *buf = malloc(shadow->Size());
    if (buf == nullptr) {
      MS_LOG(ERROR) << "malloc shadow out buffer failed";
      return RET_ERROR;
    }
    shadow->set_data(buf);
    shadow_out_tensors_.push_back(shadow.get());
    shadow.release();
  }

  return RET_OK;
}

int LstmInt8CPUKernel::Prepare() {
  if (in_tensors_ == shadow_in_tensors_) {
    in_tensors_ = orig_in_tensors_;
  }
  if (out_tensors_ == shadow_out_tensors_) {
    out_tensors_ = orig_out_tensors_;
  }
  FreeShadowBuffers();
  orig_in_tensors_ = in_tensors_;
  orig_out_tensors_ = out_tensors_;

  auto ret = PrepareShadowBuffers();
  if (ret == RET_OK) {
    in_tensors_ = shadow_in_tensors_;
    out_tensors_ = shadow_out_tensors_;
    ret = DequantizeInputs();
    if (ret == RET_OK) {
      ret = LstmNonMindirFp32CPUKernel::Prepare();
    }
  }
  if (ret != RET_OK) {
    in_tensors_ = orig_in_tensors_;
    out_tensors_ = orig_out_tensors_;
    FreeShadowBuffers();
  }
  return ret;
}

int LstmInt8CPUKernel::Run() {
  in_tensors_ = shadow_in_tensors_;
  out_tensors_ = shadow_out_tensors_;
  auto ret = DequantizeInputs();
  if (ret != RET_OK) return ret;

  ret = LstmNonMindirFp32CPUKernel::Run();
  if (ret != RET_OK) return ret;
  return QuantizeOutputs();
}

LiteKernel *LstmInt8KernelCreator(const std::vector<lite::Tensor *> &inputs, const std::vector<lite::Tensor *> &outputs,
                                  OpParameter *parameter, const lite::InnerContext *ctx, const KernelKey &desc) {
  if (parameter == nullptr) {
    MS_LOG(ERROR) << "parameter is nullptr";
    return nullptr;
  }
  auto *kernel = new (std::nothrow) LstmInt8CPUKernel(parameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "kernel is nullptr";
    MSLiteFree(parameter);
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeInt8, PrimitiveType_LSTM, LstmInt8KernelCreator)
}  // namespace mindspore::kernel
