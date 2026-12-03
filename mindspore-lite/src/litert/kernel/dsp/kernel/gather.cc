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

#include "src/litert/kernel/dsp/kernel/gather.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_Gather;

namespace mindspore::kernel {
namespace {
constexpr size_t kParamsIdx = 0;
constexpr size_t kIndicesIdx = 1;
constexpr size_t kAxisIdx = 2;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_3;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The wrapper copies as many axes of each shape as it is handed, so nothing on the host side trims a tall
// shape; the ceiling comes from the rest of the family, where every wrapper that can be read packs eight
// axes (GATHER_MAX_DIMS, ADD_MAX_DIMS and their siblings), and the device kernel behind gather is a binary.
// A taller shape stays with the CPU kernel rather than resting on an unreadable layout.
constexpr size_t kMaxRank = 8;
// The axis arrives as a tensor holding one value, the way the operator carries it through the graph.
constexpr int64_t kAxisElements = 1;
// The operator carries no batch attribute in the graph: the schema table for Gather is empty and the CPU
// parameter struct holds an axis alone, so every gather the kernel sees is a gather over the whole operand.
// The device is told that much explicitly rather than left to guess.
constexpr int kBatchDims = 0;
const char *const kOperandNames[kTensorCount] = {"params", "indices", "axis", "output"};

// A shape spelled out the way the log reads it: two shapes can hold the same number of axes and still
// disagree about what they are.
std::string DescribeShape(const std::vector<int> &shape) {
  std::string text = "{";
  for (size_t i = 0; i < shape.size(); ++i) {
    text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
  }
  return text + "}";
}

bool AreDimsPositive(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// Whether every tensor carries a shape the checks below can index; a graph still guessing hands out -1 for a
// dimension it has not worked out yet.
bool ShapesAreSettled(const std::vector<lite::Tensor *> &tensors) {
  const auto guessing = std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) {
    return tensor == nullptr || !AreDimsPositive(tensor->shape());
  });
  return guessing == tensors.end();
}

int64_t ElementsOf(const std::vector<int> &shape) {
  return std::accumulate(shape.begin(), shape.end(), 1LL, std::multiplies<>());
}

// The shape a gather over params along axis produces: everything before the axis, then the shape of the
// indices, then everything after the axis.
std::vector<int> GatherShape(const std::vector<int> &params, const std::vector<int> &indices, int axis) {
  std::vector<int> result;
  result.reserve(params.size() + indices.size() - 1);
  result.insert(result.end(), params.begin(), params.begin() + axis);
  result.insert(result.end(), indices.begin(), indices.end());
  result.insert(result.end(), params.begin() + axis + 1, params.end());
  return result;
}

bool IsSupportedGatherDtype(TypeId dtype) {
  if (dtype == kNumberTypeFloat32 || dtype == kNumberTypeInt16 || dtype == kNumberTypeInt32 ||
      dtype == kNumberTypeComplex64) {
    return true;
  }
#ifdef SUPPORT_FT04
  if (dtype == kNumberTypeFloat16) {
    return true;
  }
#endif
#ifdef SUPPORT_FT78
  // The FT78 library runs the operator over 8-bit, 64-bit and double-complex operands as well, and has no
  // fp16 at all; the widths are the ones its operator_config.yaml lists for the operator.
  if (dtype == kNumberTypeInt8 || dtype == kNumberTypeFloat64 || dtype == kNumberTypeComplex128) {
    return true;
  }
#endif
  return false;
}
}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
// DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes are final
// rather than trusted from creation. A shape that has not arrived holds nothing to settle or refuse, so an
// unsettled graph is left to the next Prepare and to Run, which verifies the same contract again.
int GatherDSPKernel::Prepare() {
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int GatherDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "Gather kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "Gather expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "Gather expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kParamsIdx], in_tensors_[kIndicesIdx],
                                                            in_tensors_[kAxisIdx], out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "Gather " << kOperandNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  auto *params = in_tensors_[kParamsIdx];
  auto *indices = in_tensors_[kIndicesIdx];
  auto *axis_tensor = in_tensors_[kAxisIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (!IsSupportedGatherDtype(params->data_type())) {
    MS_LOG(ERROR) << "Gather cannot run on the device over params dtype " << static_cast<int>(params->data_type())
                  << ".";
    return RET_ERROR;
  }
  // The device walks the indices as 32-bit integers, so any other width is read as a different slice than
  // the graph asked for.
  if (indices->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "Gather indices must be int32, got " << static_cast<int>(indices->data_type()) << ".";
    return RET_ERROR;
  }
  if (axis_tensor->data_type() != kNumberTypeInt32 || axis_tensor->ElementsNum() != kAxisElements) {
    MS_LOG(ERROR) << "Gather axis must be an int32 scalar tensor.";
    return RET_ERROR;
  }
  if (output->data_type() != params->data_type()) {
    MS_LOG(ERROR) << "Gather output dtype " << static_cast<int>(output->data_type())
                  << " differs from the params dtype " << static_cast<int>(params->data_type()) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int GatherDSPKernel::ResolveAxis(int *axis) const {
  auto *params = in_tensors_[kParamsIdx];
  auto *axis_tensor = in_tensors_[kAxisIdx];
  if (axis_tensor->data() == nullptr) {
    MS_LOG(ERROR) << "Gather axis tensor holds no data.";
    return RET_ERROR;
  }
  const int rank = static_cast<int>(params->shape().size());
  const int given = *reinterpret_cast<const int32_t *>(axis_tensor->data());
  if (given < -rank || given >= rank) {
    MS_LOG(ERROR) << "Gather axis " << given << " is out of range for a rank of " << rank << ".";
    return RET_ERROR;
  }
  *axis = given < 0 ? given + rank : given;
  return RET_OK;
}

int GatherDSPKernel::CheckGeometry() const {
  auto *params = in_tensors_[kParamsIdx];
  auto *indices = in_tensors_[kIndicesIdx];
  auto *output = out_tensors_[kOutputIdx];
  const auto params_shape = params->shape();
  const auto indices_shape = indices->shape();
  if (!AreDimsPositive(params_shape) || !AreDimsPositive(indices_shape)) {
    MS_LOG(ERROR) << "Gather needs a non-empty params and indices with positive dims.";
    return RET_ERROR;
  }
  if (params_shape.size() > kMaxRank || indices_shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "Gather cannot carry a params rank of " << params_shape.size() << " and an indices rank of "
                  << indices_shape.size() << " to the device, which takes " << kMaxRank << " axes at most.";
    return RET_ERROR;
  }
  int axis = 0;
  const int resolved = ResolveAxis(&axis);
  if (resolved != RET_OK) {
    return resolved;
  }
  // The output is the params shape with the gathered axis replaced by the indices shape. A graph whose
  // output disagrees was inferred by something other than this contract, and the device would write the
  // slices it computed into a buffer laid out differently.
  const auto expected = GatherShape(params_shape, indices_shape, axis);
  if (output->shape() != expected) {
    MS_LOG(ERROR) << "Gather produces " << DescribeShape(expected) << " but the output holds "
                  << DescribeShape(output->shape()) << ".";
    return RET_ERROR;
  }
  if (output->ElementsNum() != ElementsOf(expected)) {
    MS_LOG(ERROR) << "Gather output holds " << output->ElementsNum() << " elements against the " << ElementsOf(expected)
                  << " the gather produces.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GatherDSPKernel::CheckSpecs() {
  const int operands = CheckOperands();
  if (operands != RET_OK) {
    return operands;
  }
  return CheckGeometry();
}

int GatherDSPKernel::Run() {
  const int specs = CheckSpecs();
  if (specs != RET_OK) {
    return specs;
  }
  auto *params = in_tensors_[kParamsIdx];
  auto *indices = in_tensors_[kIndicesIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "GatherDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (params->data() == nullptr || indices->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "GatherDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t params_ptr = allocator->GetDeviceMemPtr(params->data());
  const uint64_t indices_ptr = allocator->GetDeviceMemPtr(indices->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (params_ptr == 0 || indices_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "GatherDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  int axis = 0;
  const int resolved = ResolveAxis(&axis);
  if (resolved != RET_OK) {
    return resolved;
  }
  const auto params_shape = params->shape();
  const auto indices_shape = indices->shape();
  // An index outside the axis the gather reads would have the device walk past the operand with no error
  // coming back to the host. The CPU kernel folds a negative index into the axis and writes zeros where the
  // index still lands outside it; this kernel cannot pad an operand the graph owns without rewriting data
  // nobody asked it to touch, so it refuses the run instead. The two paths agree on every in-range index and
  // differ on the rest, where the device reports and the CPU pads. A negative index is refused for the same
  // reason: this kernel does not know how the device reads one.
  const int bound = params_shape[axis];
  const auto *index_data = reinterpret_cast<const int32_t *>(indices->data());
  const auto index_count = static_cast<size_t>(indices->ElementsNum());
  const auto bad =
    std::find_if(index_data, index_data + index_count, [bound](int32_t value) { return value < 0 || value >= bound; });
  if (bad != index_data + index_count) {
    MS_LOG(ERROR) << "Gather index " << *bad << " is out of range for an axis of " << bound << ".";
    return RET_ERROR;
  }
  // The shapes travel as mutable pointers, so they are taken off the tensors into storage this call owns.
  std::vector<int> input_shape = params_shape;
  std::vector<int> shape_of_indices = indices_shape;
  const int dtype = static_cast<int>(params->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret = gather_func(params_ptr, out_ptr, indices_ptr, input_shape.data(),
                              static_cast<int>(input_shape.size()), shape_of_indices.data(),
                              static_cast<int>(shape_of_indices.size()), axis, kBatchDims, core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "GatherDSPKernel run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_Gather, DSPKernelCreator<GatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_Gather, DSPKernelCreator<GatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_Gather, DSPKernelCreator<GatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_Gather, DSPKernelCreator<GatherDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_Gather, DSPKernelCreator<GatherDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, float64 and complex128. The three widths the FT04 library does not run this operator
// over, so they stay unregistered there rather than fall through to a device call that has nothing behind
// them.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_Gather, DSPKernelCreator<GatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_Gather, DSPKernelCreator<GatherDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_Gather, DSPKernelCreator<GatherDSPKernel>)
#endif
}  // namespace mindspore::kernel
