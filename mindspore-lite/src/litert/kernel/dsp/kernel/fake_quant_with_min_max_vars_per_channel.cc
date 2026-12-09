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

#include "src/litert/kernel/dsp/kernel/fake_quant_with_min_max_vars_per_channel.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_FakeQuantWithMinMaxVarsPerChannel;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kBoundIdx = 1;
constexpr size_t kOutputIdx = 0;
// MindSpore declares this operator as (x, min_max), the two per-channel vectors
// stacked into one (2, C) operand rather than passed separately as they are for
// the per-tensor form.
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The first axis of the bounds is the one that separates the two vectors.
constexpr int64_t kBoundStackHeight = 2;
constexpr size_t kBoundRank = 2;
// The device quantizes to 8 bits over [0, 255] asymmetrically, which is what
// num_bits=8 with narrow_range=false stands for. Lite carries no parameter
// struct for this operator, so those schema attributes never reach a kernel and
// it is served with the defaults the operator is defined by.
constexpr int kQuantMin = 0;
constexpr int kQuantMax = 255;
constexpr int kNotSymmetric = 0;
// The device counts the elements in an int, so a longer tensor cannot be described.
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();

bool IsSupportedFakeQuantDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
  return false;
}
}  // namespace

// DSPKernelCreator skips CheckSpecs while an output shape still carries -1, and
// DSPKernel::ReSize only re-runs Prepare, so the contract is settled here as well
// as at creation.
int FakeQuantWithMinMaxVarsPerChannelDSPKernel::Prepare() { return CheckSpecs(); }

int FakeQuantWithMinMaxVarsPerChannelDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel expects " << kInputTensorCount << " inputs (x, min_max), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel expects " << kOutputTensorCount << " output, got "
                  << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], in_tensors_[kBoundIdx],
                                                            out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel tensor " << static_cast<size_t>(missing - tensors.begin())
                  << " is null.";
    return RET_ERROR;
  }
  const auto data_type = in_tensors_[kInputIdx]->data_type();
  if (!IsSupportedFakeQuantDtype(data_type)) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel unsupported input dtype: " << static_cast<int>(data_type)
                  << ".";
    return RET_ERROR;
  }
  // The device reads the two bound vectors in the width it reads the activations
  // with, unlike the per-tensor form where the library narrows two fp32 scalars
  // itself. Bounds kept in another width would be read as the wrong numbers, so
  // a graph that hands them over as fp32 to a half width operator is refused and
  // served by the CPU instead.
  if (in_tensors_[kBoundIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel bounds dtype "
                  << static_cast<int>(in_tensors_[kBoundIdx]->data_type()) << " against the activation dtype "
                  << static_cast<int>(data_type) << "; the device reads both in one width.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel output dtype "
                  << static_cast<int>(out_tensors_[kOutputIdx]->data_type()) << " against the input dtype "
                  << static_cast<int>(data_type) << "; the device writes in the width it reads.";
    return RET_ERROR;
  }
  const auto &bound_shape = in_tensors_[kBoundIdx]->shape();
  if (bound_shape.size() != kBoundRank || static_cast<int64_t>(bound_shape[0]) != kBoundStackHeight) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel bounds carry shape of rank " << bound_shape.size() << " with "
                  << (bound_shape.empty() ? 0 : bound_shape[0]) << " in the first axis; the two vectors "
                  << "are expected as (2, channel).";
    return RET_ERROR;
  }
  return RET_OK;
}

int FakeQuantWithMinMaxVarsPerChannelDSPKernel::ResolveChannelCount(int64_t *channel_num) const {
  if (channel_num == nullptr) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel channel output is null.";
    return RET_ERROR;
  }
  const auto *input = in_tensors_[kInputIdx];
  const auto &bound_shape = in_tensors_[kBoundIdx]->shape();
  *channel_num = bound_shape[1];
  if (*channel_num <= 0) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel bounds describe " << *channel_num << " channels.";
    return RET_ERROR;
  }
  const auto elements = input->ElementsNum();
  if (elements <= 0) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel input holds " << elements << " elements.";
    return RET_ERROR;
  }
  if (elements > kMaxElements) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel input holds " << elements << " elements, past the "
                  << kMaxElements << " the device counts in an int.";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->ElementsNum() != elements) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel output holds " << out_tensors_[kOutputIdx]->ElementsNum()
                  << " elements against the input " << elements << "; quantization keeps the shape.";
    return RET_ERROR;
  }
  // The device walks the activation as channel_num blocks of equal length, so a
  // length it cannot divide leaves elements outside every block.
  if (elements % *channel_num != 0) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel input holds " << elements << " elements, which " << *channel_num
                  << " channels do not divide.";
    return RET_ERROR;
  }
  // The blocks are contiguous from the front of the buffer, which puts the
  // channel axis ahead of the elements of a channel. A channel trailing axis
  // would number the same element a different channel.
  const auto &shape = input->shape();
  if (shape.size() > 1 && static_cast<int64_t>(shape[0]) != *channel_num) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannel input has " << *channel_num << " channels along an axis of "
                  << shape[0] << "; the device takes the channel axis first, so a channel-last layout needs a "
                  << "transpose the device does not do.";
    return RET_ERROR;
  }
  return RET_OK;
}

int FakeQuantWithMinMaxVarsPerChannelDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  int64_t channel_num = 0;
  return ResolveChannelCount(&channel_num);
}

int FakeQuantWithMinMaxVarsPerChannelDSPKernel::Run() {
  // The operands are checked here rather than through CheckSpecs, which would resolve the channel count a
  // second time on a path the graph walks at every inference.
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  int64_t channel_num = 0;
  if (ResolveChannelCount(&channel_num) != RET_OK) {
    return RET_ERROR;
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannelDSPKernel allocator is null.";
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *bounds = in_tensors_[kBoundIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (input->data() == nullptr || bounds->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannelDSPKernel input, bounds or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t bound_ptr = allocator->GetDeviceMemPtr(bounds->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || bound_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannelDSPKernel device pointer for "
                  << (input_ptr == 0 ? "input" : (bound_ptr == 0 ? "bounds" : "output")) << " is null.";
    return RET_ERROR;
  }
  // The (2, channel) bounds are the two vectors the device asks for, one behind
  // the other, so the second one starts a channel's elements into the buffer.
  const uint64_t element_bytes = static_cast<uint64_t>(lite::DataTypeSize(input->data_type()));
  const uint64_t min_ptr = bound_ptr;
  const uint64_t max_ptr = bound_ptr + static_cast<uint64_t>(channel_num) * element_bytes;
  const auto length = static_cast<int>(input->ElementsNum());
  const int dtype = static_cast<int>(input->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = fake_quant_with_min_max_vars_per_channel_func(
    input_ptr, min_ptr, max_ptr, output_ptr, length, kQuantMin, kQuantMax, kNotSymmetric, static_cast<int>(channel_num),
    static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "FakeQuantWithMinMaxVarsPerChannelDSPKernel run failed, ret=" << ret << ", dtype=" << dtype
                  << ", channels=" << channel_num << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_FakeQuantWithMinMaxVarsPerChannel,
           DSPKernelCreator<FakeQuantWithMinMaxVarsPerChannelDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_FakeQuantWithMinMaxVarsPerChannel,
           DSPKernelCreator<FakeQuantWithMinMaxVarsPerChannelDSPKernel>)
#endif

// FT78 carries no width for this operator beyond the fp32 registered above, so there is nothing to add under
// a macro of its own.
}  // namespace mindspore::kernel
