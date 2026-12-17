/**
 * Copyright 2025 Huawei Technologies Co., Ltd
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
#include "src/litert/kernel/dsp/kernel/reverse_sequence.h"

#include <algorithm>
#include <array>
#include <cstdint>

#include "armc/include/operator.h"
#include "src/litert/kernel/cpu/nnacl_c/reverse_sequence_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_ReverseSequence;

namespace mindspore::kernel {
namespace {
constexpr size_t kInputIdx = 0;
constexpr size_t kSeqIdx = 1;
constexpr size_t kOutputIdx = 0;
// The operator is (input, seq_lengths) in and one tensor out, which is the arity the CPU kernel and the shape inference
// read.
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The length of every batch is carried as one int32 per batch, and the device reads the shape as at most eight axes.
constexpr TypeId kSeqDataType = kNumberTypeInt32;
constexpr size_t kSeqRank = 1;
constexpr size_t kMinRank = 1;
constexpr size_t kMaxRank = 8;
constexpr int kMinLength = 0;

bool IsSupportedReverseSequenceDtype(TypeId dtype) {
  if (dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 || dtype == kNumberTypeFloat32 ||
      dtype == kNumberTypeComplex64) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}
}  // namespace

int ReverseSequenceDSPKernel::Prepare() { return CheckSpecs(); }

int ReverseSequenceDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "ReverseSequence kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "ReverseSequence expects " << kInputTensorCount << " inputs (input, seq_lengths), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "ReverseSequence expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kInputIdx], in_tensors_[kSeqIdx],
                                                            out_tensors_[kOutputIdx]};
  const std::array<const char *, kTensorCount> names = {"input", "seq_lengths", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "ReverseSequence " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  const auto data_type = tensors[0]->data_type();
  if (!IsSupportedReverseSequenceDtype(data_type)) {
    MS_LOG(ERROR) << "ReverseSequence unsupported input dtype: " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The device is told one width and moves the elements with it, so the result has to be of that width.
  if (tensors[2]->data_type() != data_type) {
    MS_LOG(ERROR) << "ReverseSequence output dtype " << static_cast<int>(tensors[2]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (tensors[1]->data_type() != kSeqDataType) {
    MS_LOG(ERROR) << "ReverseSequence seq_lengths dtype " << static_cast<int>(tensors[1]->data_type())
                  << " against the " << static_cast<int>(kSeqDataType) << " the device reads them in.";
    return RET_ERROR;
  }
  if (tensors[1]->shape().size() != kSeqRank) {
    MS_LOG(ERROR) << "ReverseSequence seq_lengths carry rank " << tensors[1]->shape().size()
                  << "; the lengths are one vector.";
    return RET_ERROR;
  }
  return RET_OK;
}

int ReverseSequenceDSPKernel::ResolveAxes(int *batch_axis, int *seq_axis) const {
  if (batch_axis == nullptr || seq_axis == nullptr) {
    MS_LOG(ERROR) << "ReverseSequence axis output is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const ReverseSequenceParameter *>(op_parameter_);
  const auto rank = static_cast<int>(in_tensors_[kInputIdx]->shape().size());
  const std::array<int, 2> given = {param->batch_axis_, param->seq_axis_};
  std::array<int, 2> resolved = {0, 0};
  for (size_t i = 0; i < given.size(); ++i) {
    const int axis = given[i] < 0 ? given[i] + rank : given[i];
    if (axis < 0 || axis >= rank) {
      MS_LOG(ERROR) << "ReverseSequence names axis " << given[i] << " of an input with " << rank << " axes.";
      return RET_ERROR;
    }
    resolved[i] = axis;
  }
  if (resolved[0] == resolved[1]) {
    MS_LOG(ERROR) << "ReverseSequence was given one axis (" << resolved[0]
                  << ") for both the batch and the sequence; the two have to differ.";
    return RET_ERROR;
  }
  *batch_axis = resolved[0];
  *seq_axis = resolved[1];
  return RET_OK;
}

int ReverseSequenceDSPKernel::CheckGeometry() const {
  int batch_axis = 0;
  int seq_axis = 0;
  if (ResolveAxes(&batch_axis, &seq_axis) != RET_OK) {
    return RET_ERROR;
  }
  const auto &in_shape = in_tensors_[kInputIdx]->shape();
  if (in_shape.size() < kMinRank || in_shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "ReverseSequence input has rank " << in_shape.size() << "; the device reads between " << kMinRank
                  << " and " << kMaxRank << " axes.";
    return RET_ERROR;
  }
  const auto bad_extent = std::find_if(in_shape.begin(), in_shape.end(), [](int extent) { return extent <= 0; });
  if (bad_extent != in_shape.end()) {
    MS_LOG(ERROR) << "ReverseSequence input holds an extent of " << *bad_extent << ".";
    return RET_ERROR;
  }
  const auto &out_shape = out_tensors_[kOutputIdx]->shape();
  if (out_shape != in_shape) {
    MS_LOG(ERROR) << "ReverseSequence output is not the shape of its input: reversal keeps the shape.";
    return RET_ERROR;
  }
  const auto &seq_tensor = in_tensors_[kSeqIdx];
  if (seq_tensor->ElementsNum() != static_cast<int64_t>(in_shape[batch_axis])) {
    MS_LOG(ERROR) << "ReverseSequence seq_lengths holds " << seq_tensor->ElementsNum() << " lengths against the "
                  << in_shape[batch_axis] << " batches along axis " << batch_axis << ".";
    return RET_ERROR;
  }
  // The device walks the first `length` slices of every batch, so a length outside the sequence axis would either read
  // past the buffer or leave the batch unturned without saying so.
  const auto seq_extent = static_cast<int>(in_shape[seq_axis]);
  if (seq_tensor->data() != nullptr) {
    const auto *lengths = reinterpret_cast<const int32_t *>(seq_tensor->data());
    const auto count = static_cast<int>(in_shape[batch_axis]);
    for (int batch = 0; batch < count; ++batch) {
      if (lengths[batch] < kMinLength || lengths[batch] > seq_extent) {
        MS_LOG(ERROR) << "ReverseSequence batch " << batch << " asks to reverse " << lengths[batch]
                      << " slices of a sequence axis of " << seq_extent << ".";
        return RET_ERROR;
      }
    }
  }
  return RET_OK;
}

int ReverseSequenceDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return CheckGeometry();
}

int ReverseSequenceDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated: the axes read below are
  // only safe once CheckSpecs has agreed what the shapes are.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  int batch_axis = 0;
  int seq_axis = 0;
  if (ResolveAxes(&batch_axis, &seq_axis) != RET_OK) {
    return RET_ERROR;
  }
  auto *input = in_tensors_[kInputIdx];
  auto *seq_lengths = in_tensors_[kSeqIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "ReverseSequence DSP allocator is null.";
    return RET_ERROR;
  }
  if (input->data() == nullptr || seq_lengths->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "ReverseSequence input, seq_lengths or output data is null.";
    return RET_ERROR;
  }
  const uint64_t input_ptr = allocator->GetDeviceMemPtr(input->data());
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (input_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "ReverseSequence device pointer for " << (input_ptr == 0 ? "input" : "output") << " is null.";
    return RET_ERROR;
  }
  // The lengths are read on the host by the library and copied into the parameter block itself, so they go over as they
  // stand rather than as a device address.
  auto shape = input->shape();
  const int seq_count = static_cast<int>(seq_lengths->ElementsNum());
  const int ret = reverse_sequence_func(input_ptr, output_ptr, shape.data(), static_cast<int>(shape.size()),
                                        reinterpret_cast<int *>(seq_lengths->data()), seq_count, seq_axis, batch_axis,
                                        static_cast<unsigned int>(core_mask_), static_cast<int>(input->data_type()),
                                        static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "ReverseSequence run failed, ret=" << ret << ", batch_axis=" << batch_axis
                  << ", seq_axis=" << seq_axis << ", batches=" << seq_count << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_ReverseSequence, DSPKernelCreator<ReverseSequenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_ReverseSequence, DSPKernelCreator<ReverseSequenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_ReverseSequence, DSPKernelCreator<ReverseSequenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_ReverseSequence, DSPKernelCreator<ReverseSequenceDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_ReverseSequence, DSPKernelCreator<ReverseSequenceDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_ReverseSequence, DSPKernelCreator<ReverseSequenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_ReverseSequence, DSPKernelCreator<ReverseSequenceDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_ReverseSequence, DSPKernelCreator<ReverseSequenceDSPKernel>)
#endif
}  // namespace mindspore::kernel
