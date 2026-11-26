/**
 * Copyright 2019 Huawei Technologies Co., Ltd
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

#include "src/litert/kernel/cpu/fp32_grad/convolution_grad_filter.h"
#include <algorithm>
#include "src/litert/allocator_dispatch.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/pack.h"
#include "nnacl_c/fp32_grad/pack_ext.h"
#include "nnacl_c/fp32_grad/gemm.h"
#include "nnacl_c/fp32_grad/convolution_grad_filter.h"
#include "nnacl_c/errorcode.h"
#include "include/errorcode.h"

using mindspore::kernel::KERNEL_ARCH;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Conv2DBackpropFilterFusion;

namespace mindspore::kernel {
constexpr static int kDyIdx = 0;
constexpr static int kXIdx = 1;
constexpr static int kDwIdx = 0;

namespace {
bool NeedImg2Col(const ConvParameter *conv_param) {
  return !((conv_param->kernel_h_ == 1) && (conv_param->kernel_w_ == 1) && (conv_param->pad_d_ == 0) &&
           (conv_param->pad_u_ == 0) && (conv_param->pad_l_ == 0) && (conv_param->pad_r_ == 0) &&
           (conv_param->dilation_h_ == 1) && (conv_param->dilation_w_ == 1) && (conv_param->stride_h_ == 1) &&
           (conv_param->stride_w_ == 1) && (conv_param->group_ == 1));
}
}  // namespace

int ConvolutionGradFilterCPUKernel::ReSize() {
  // dy is in input 0
  // x is in input 1
  // dw is output 0

  CHECK_LESS_RETURN(in_tensors_.size(), DIMENSION_2D);
  CHECK_LESS_RETURN(out_tensors_.size(), DIMENSION_1D);
  CHECK_NULL_RETURN(out_tensors_.at(kDwIdx));
  auto *x_tensor = in_tensors_.at(kXIdx);
  CHECK_NULL_RETURN(x_tensor);
  auto *dy_tensor = in_tensors_.at(kDyIdx);
  CHECK_NULL_RETURN(dy_tensor);
  CHECK_NULL_RETURN(op_parameter_);
  auto conv_param = reinterpret_cast<ConvParameter *>(op_parameter_);
  CHECK_NULL_RETURN(conv_param);
  conv_param->output_batch_ = dy_tensor->shape().at(kNHWC_N);
  conv_param->input_batch_ = x_tensor->shape().at(kNHWC_N);
  conv_param->input_h_ = x_tensor->shape().at(kNHWC_H);
  conv_param->input_w_ = x_tensor->shape().at(kNHWC_W);
  // assume OutCh|kh|kw|InCh
  conv_param->input_channel_ = x_tensor->shape().at(kNHWC_C);
  conv_param->output_channel_ = dy_tensor->shape().at(kNHWC_C);

  conv_param->output_h_ = dy_tensor->shape()[kNHWC_H];
  conv_param->output_w_ = dy_tensor->shape()[kNHWC_W];

  NNACL_CHECK_ZERO_RETURN_ERR(conv_param->group_);
  do_img2col_ = NeedImg2Col(conv_param);
  do_dw_ = (conv_param->output_channel_ == conv_param->group_) &&
           (conv_param->input_channel_ == conv_param->output_channel_) && (conv_param->dilation_h_ == 1) &&
           (conv_param->dilation_w_ == 1);

  ws_size_ = static_cast<size_t>(chunk_ * conv_param->kernel_h_ * conv_param->kernel_w_ * conv_param->input_channel_);
  ws_size_ = do_dw_ ? ws_size_ : ws_size_ / static_cast<size_t>(conv_param->group_);
  int n = conv_param->kernel_h_ * conv_param->kernel_w_ * conv_param->input_channel_ / conv_param->group_;
  int k = conv_param->output_channel_ / conv_param->group_;
  auto thread_num = static_cast<size_t>(MSMAX(1, op_parameter_->thread_num_));
  ws_thread_num_ = thread_num;
  mat_alloc_ = static_cast<size_t>(MatSizeTotal(k, n, chunk_, 0));
  size_t gemm_region = (ws_size_ + mat_alloc_ + static_cast<size_t>(k * n)) * thread_num;
  // dW is the full filter: out_ch * k_h * k_w * in_ch / group. Each thread gets its
  // own private copy to accumulate into (lock-free), then Run() reduces them once.
  dw_size_ = static_cast<size_t>(conv_param->output_channel_) * static_cast<size_t>(conv_param->kernel_h_) *
             static_cast<size_t>(conv_param->kernel_w_) * static_cast<size_t>(conv_param->input_channel_) /
             static_cast<size_t>(conv_param->group_);
  dw_private_offset_ = gemm_region;
  // Guard: skip the private buffer for single thread or batch 1 (only one worker
  // accumulates, so there is no contention), depthwise (already lock-free, writes
  // disjoint dw slices directly into dw_addr), or when the per-thread or total
  // private buffers would exceed the memory caps; in those cases keep the original
  // locked path (bit-identical to baseline).
  constexpr size_t kMaxPrivateDwPerThreadBytes = 16 * 1024 * 1024;  // 16 MB
  constexpr size_t kMaxPrivateDwBytes = 64 * 1024 * 1024;           // 64 MB
  use_private_dw_ = (thread_num > 1) && (conv_param->output_batch_ > 1) && (!do_dw_) &&
                    (dw_size_ * sizeof(float) <= kMaxPrivateDwPerThreadBytes) &&
                    (dw_size_ * thread_num * sizeof(float) <= kMaxPrivateDwBytes);
  size_t total_workspace = gemm_region * sizeof(float);
  if (use_private_dw_) {
    total_workspace += dw_size_ * thread_num * sizeof(float);
  }
  set_workspace_size(total_workspace);
  return RET_OK;
}

int ConvolutionGradFilterCPUKernel::Prepare() { return ReSize(); }

// Accumulate one GEMM partial product into the dW target: lock-free into the
// caller's private slice, or under lock_ into the shared dw (original path).
void ConvolutionGradFilterCPUKernel::AccumulateDw(float *mat_tmp, float *mat_c, int k, int n) {
  if (use_private_dw_) {
    AddMatrix(mat_tmp, mat_c, 1, k, n, n);
    return;
  }
  std::unique_lock<std::mutex> merge_lock(lock_);
  AddMatrix(mat_tmp, mat_c, 1, k, n, n);
}

int ConvolutionGradFilterCPUKernel::DoExecute(int task_id) {
  auto conv_param = reinterpret_cast<ConvParameter *>(op_parameter_);
  CHECK_NULL_RETURN(conv_param);
  auto *input_dy = in_tensors_.at(kDyIdx);
  auto *input_x = in_tensors_.at(kXIdx);
  auto *out_dw = out_tensors_.at(kDwIdx);
  CHECK_NULL_RETURN(out_dw);
  auto x_addr = reinterpret_cast<float *>(input_x->MutableData());
  auto dy_addr = reinterpret_cast<float *>(input_dy->MutableData());
  auto dw_addr = reinterpret_cast<float *>(out_dw->MutableData());

  int in_ch = conv_param->input_channel_;
  int in_h = conv_param->input_h_;
  int in_w = conv_param->input_w_;
  int k_h = conv_param->kernel_h_;
  int k_w = conv_param->kernel_w_;
  int out_ch = conv_param->output_channel_;
  int groups = conv_param->group_;

  int m = conv_param->output_h_ * conv_param->output_w_;
  int n = k_h * k_w * in_ch / groups;
  int k = out_ch / groups;
  int thread_num = op_parameter_->thread_num_;
  auto *workspace_temp = reinterpret_cast<float *>(workspace());
  float *mat_workspace =
    workspace_temp + static_cast<int>(ws_size_) * thread_num + task_id * (static_cast<int>(mat_alloc_) + k * n);
  float *mat_tmp = mat_workspace + mat_alloc_;
  int stride = UP_DIV(conv_param->output_batch_, thread_num);
  int count = MSMIN(stride, conv_param->output_batch_ - stride * task_id);
  count = (count < 0) ? 0 : count;
  int start = stride * task_id;
  int end = start + count;
  // Accumulate into a per-thread private dW buffer (lock-free); falls back to the
  // shared dw_addr under lock_ when use_private_dw_ is false.
  float *dw_target = dw_addr;
  if (use_private_dw_) {
    dw_target = workspace_temp + static_cast<int>(dw_private_offset_) + task_id * static_cast<int>(dw_size_);
  }

  ExecuteArgs args;
  args.conv_param = conv_param;
  args.x_addr = x_addr;
  args.dy_addr = dy_addr;
  args.dw_addr = dw_addr;
  args.dw_target = dw_target;
  args.workspace_temp = workspace_temp;
  args.mat_workspace = mat_workspace;
  args.mat_tmp = mat_tmp;
  args.m = m;
  args.n = n;
  args.k = k;
  args.groups = groups;
  args.out_ch = out_ch;
  args.in_ch = in_ch;
  args.in_h = in_h;
  args.in_w = in_w;
  args.k_h = k_h;
  args.k_w = k_w;
  args.start = start;
  args.end = end;
  args.dw_elements = out_dw->ElementsNum();

  if (do_dw_) {
    return ExecuteDw(args, task_id);
  }
  if (do_img2col_) {
    return ExecuteImg2Col(args, task_id);
  }
  return ExecuteDirect(args);
}

int ConvolutionGradFilterCPUKernel::ExecuteDw(const ExecuteArgs &args, int task_id) {
  int thread_num = op_parameter_->thread_num_;
#ifdef ENABLE_ARM
  int stride = UP_DIV(args.k_h * args.k_w, thread_num);
  int count = MSMIN(stride, args.k_h * args.k_w - stride * task_id);
  count = (count < 0) ? 0 : count;
  int start = stride * task_id;
  ConvDwFilterGrad(args.x_addr, args.dy_addr, args.dw_addr, start, count, args.conv_param);
#else
  int stride = UP_DIV(args.groups, thread_num);
  int count = MSMIN(stride, args.groups - stride * task_id);
  int start = stride * task_id;
  int end = start + count;

  const int kernel_spatial = args.k_h * args.k_w;
  for (int i = 0; i < args.conv_param->output_batch_; ++i) {
    for (int ci = 0; ci < args.m; ci += chunk_) {
      int real_chunk = MSMIN(args.m - ci, chunk_);
      float *mat_b = args.workspace_temp + task_id * ws_size_;
      float *im = args.x_addr + (i * args.in_ch * args.in_h * args.in_w);
      RollingIm2ColPackDwUnitFp32(im, args.conv_param, mat_b, real_chunk, ci);
      for (int j = start; j < end; ++j) {
        float *mat_a =
          args.dy_addr + (i * args.groups) * args.m * args.k + j * (args.out_ch / args.groups) + ci * args.out_ch;
        float *mat_c = args.dw_addr + j * args.dw_elements / args.groups;
        GemmMatmul(1, 0, args.k, args.n, real_chunk, 1, mat_a, args.out_ch, mat_b + (j * kernel_spatial),
                   args.n * args.groups, 1, mat_c, args.n, args.mat_workspace);
      }
    }
  }
#endif
  return RET_OK;
}

int ConvolutionGradFilterCPUKernel::ExecuteImg2Col(const ExecuteArgs &args, int task_id) {
  if (use_private_dw_) {
    std::fill(args.dw_target, args.dw_target + dw_size_, 0.f);
  }
  for (int i = args.start; i < args.end; ++i) {
    for (int ci = 0; ci < args.m; ci += chunk_) {
      for (int j = 0; j < args.groups; ++j) {
        int real_chunk = MSMIN(args.m - ci, chunk_);
        float *mat_a =
          args.dy_addr + (i * args.groups) * args.m * args.k + j * (args.out_ch / args.groups) + ci * args.out_ch;
        float *mat_b = args.workspace_temp + task_id * static_cast<int>(ws_size_);
        float *mat_c = args.dw_target + j * static_cast<int>(dw_size_) / args.groups;
        float *im = args.x_addr + (i * args.in_ch * args.in_h * args.in_w) + j * (args.in_ch / args.groups);
        RollingIm2ColPackUnitFp32(im, args.conv_param, mat_b, real_chunk, ci);
        GemmMatmul(1, 0, args.k, args.n, real_chunk, 1, mat_a, args.out_ch, mat_b, args.n, 0, args.mat_tmp, args.n,
                   args.mat_workspace);
        AccumulateDw(args.mat_tmp, mat_c, args.k, args.n);
      }
    }
  }
  return RET_OK;
}

int ConvolutionGradFilterCPUKernel::ExecuteDirect(const ExecuteArgs &args) {
  NNACL_CHECK_ZERO_RETURN_ERR(args.conv_param->output_w_);
  if (use_private_dw_) {
    std::fill(args.dw_target, args.dw_target + dw_size_, 0.f);
  }
  float *mat_c = args.dw_target;
  auto in_plane_size = args.in_ch * args.in_h * args.in_w;
  for (int i = args.start; i < args.end; ++i) {
    for (int ci = 0; ci < args.m; ci += chunk_) {
      int real_chunk = MSMIN(args.m - ci, chunk_);
      float *mat_a = args.dy_addr + i * args.m * args.k + ci * args.out_ch;
      float *im = args.x_addr + i * in_plane_size;
      int input_h = ci / args.conv_param->output_w_ * args.conv_param->stride_h_;
      int input_w = ci % args.conv_param->output_w_ * args.conv_param->stride_w_;
      int offset = (input_h * args.in_w + input_w) * args.in_ch;
      GemmMatmul(1, 0, args.k, args.n, real_chunk, 1, mat_a, args.out_ch, im + offset, args.n, 0, args.mat_tmp, args.n,
                 args.mat_workspace);
      AccumulateDw(args.mat_tmp, mat_c, args.k, args.n);
    }
  }
  return RET_OK;
}

int ConvolutionGradFilterRun(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  auto convfilter_kernel = reinterpret_cast<ConvolutionGradFilterCPUKernel *>(cdata);
  CHECK_NULL_RETURN(convfilter_kernel);
  auto error_code = convfilter_kernel->DoExecute(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "ConvolutionGradFilterRun error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int ConvolutionGradFilterReduceRun(void *cdata, int task_id, float lhs_scale, float rhs_scale) {
  auto convfilter_kernel = reinterpret_cast<ConvolutionGradFilterCPUKernel *>(cdata);
  CHECK_NULL_RETURN(convfilter_kernel);
  auto error_code = convfilter_kernel->DoReduce(task_id);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "ConvolutionGradFilterReduceRun error task_id[" << task_id << "] error_code[" << error_code << "]";
    return RET_ERROR;
  }
  return RET_OK;
}

int ConvolutionGradFilterCPUKernel::DoReduce(int task_id) {
  int thread_num = op_parameter_->thread_num_;
  int total = static_cast<int>(dw_size_);
  int stride = UP_DIV(total, thread_num);
  int start = stride * task_id;
  int count = MSMIN(stride, total - start);
  if (count <= 0) {
    return RET_OK;
  }
  auto *out_dw = out_tensors_.at(kDwIdx);
  CHECK_NULL_RETURN(out_dw);
  auto *dw_addr = reinterpret_cast<float *>(out_dw->MutableData());
  CHECK_NULL_RETURN(dw_addr);
  auto *workspace_temp = reinterpret_cast<float *>(workspace());
  float *dw_private_base = workspace_temp + static_cast<int>(dw_private_offset_);
  // dw_addr was zeroed in Run(); sum each thread's private partial into it.
  // Disjoint write ranges per reduce-task -> no lock needed.
  for (int i = 0; i < count; i++) {
    float sum = 0.f;
    for (int t = 0; t < thread_num; t++) {
      sum += dw_private_base[t * static_cast<int>(dw_size_) + start + i];
    }
    dw_addr[start + i] = sum;
  }
  return RET_OK;
}

int ConvolutionGradFilterCPUKernel::Run() {
  // Workspace (per-thread GEMM scratch and private dW partials) was sized for the thread
  // count seen at ReSize; refuse to run if that count grew, or per-thread buffers would
  // overrun their allocation.
  const int thread_num = MSMAX(1, op_parameter_->thread_num_);
  if (static_cast<int>(ws_thread_num_) < thread_num) {
    MS_LOG(ERROR) << "ConvGradFilter workspace sized for " << ws_thread_num_ << " threads, but " << thread_num
                  << " requested.";
    return RET_ERROR;
  }
  auto *out_dw = out_tensors_.at(kDwIdx);
  CHECK_NULL_RETURN(out_dw);
  auto dw_addr = reinterpret_cast<float *>(out_dw->MutableData());
  CHECK_NULL_RETURN(dw_addr);
  memset(dw_addr, 0, out_dw->Size());
  int error_code = ParallelLaunch(this->ms_context_, ConvolutionGradFilterRun, this, op_parameter_->thread_num_);
  if (error_code != RET_OK) {
    MS_LOG(ERROR) << "conv filter function error error_code[" << error_code << "]";
    return RET_ERROR;
  }
  if (use_private_dw_) {
    error_code = ParallelLaunch(this->ms_context_, ConvolutionGradFilterReduceRun, this, op_parameter_->thread_num_);
    if (error_code != RET_OK) {
      MS_LOG(ERROR) << "conv filter reduce error error_code[" << error_code << "]";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

kernel::LiteKernel *CpuConvGradFilterFp32KernelCreator(const std::vector<lite::Tensor *> &inputs,
                                                       const std::vector<lite::Tensor *> &outputs,
                                                       OpParameter *opParameter, const lite::InnerContext *ctx,
                                                       const kernel::KernelKey &desc) {
  MS_CHECK_TRUE_MSG(opParameter != nullptr, nullptr, "Op parameter is nullptr.");
  MS_ASSERT(desc.type == schema::PrimitiveType_Conv2DBackpropFilterFusion);

  auto *kernel = new (std::nothrow) ConvolutionGradFilterCPUKernel(opParameter, inputs, outputs, ctx);
  if (kernel == nullptr) {
    MS_LOG(ERROR) << "new kernel fail!";
    MSLiteFree(opParameter);
    return nullptr;
  }
  return kernel;
}

REG_KERNEL(kCPU, kNumberTypeFloat32, PrimitiveType_Conv2DBackpropFilterFusion, CpuConvGradFilterFp32KernelCreator)
}  // namespace mindspore::kernel
