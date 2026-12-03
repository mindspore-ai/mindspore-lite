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

#include "src/litert/kernel/dsp/kernel/gather_nd.h"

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
using mindspore::schema::PrimitiveType_GatherNd;

namespace mindspore::kernel {
namespace {
constexpr size_t kParamsIdx = 0;
constexpr size_t kIndicesIdx = 1;
constexpr size_t kOutputIdx = 0;
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// The wrapper copies as many axes of each shape as it is handed, so nothing on the host side trims a tall
// shape; the ceiling comes from the rest of the family, where every wrapper that can be read packs eight
// axes, and the device kernel behind gather_nd is a binary. A taller shape stays with the CPU kernel rather
// than resting on an unreadable layout.
constexpr size_t kMaxRank = 8;
// The innermost axis of the indices is not a slice of the result but the coordinate that names one slice
// of the params, so it is taken off the shape rather than multiplied into it.
constexpr size_t kCoordinateAxis = 1;
const char *const kOperandNames[kTensorCount] = {"params", "indices", "output"};

bool AreDimsPositive(const std::vector<int> &shape) {
  const auto bad = std::find_if(shape.begin(), shape.end(), [](int dim) { return dim <= 0; });
  return !shape.empty() && bad == shape.end();
}

// A shape spelled out the way the log reads it: two shapes can hold the same number of axes and still
// disagree about what they are.
std::string DescribeShape(const std::vector<int> &shape) {
  std::string text = "{";
  for (size_t i = 0; i < shape.size(); ++i) {
    text += (i == 0 ? "" : ", ") + std::to_string(shape[i]);
  }
  return text + "}";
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

// The shape a gather produces: the axes the index tuples are laid out over, then whatever is left of the
// params below the coordinate the tuples name.
std::vector<int> GatherNdShape(const std::vector<int> &params, const std::vector<int> &indices) {
  const auto depth = static_cast<size_t>(indices[indices.size() - kCoordinateAxis]);
  std::vector<int> result;
  result.reserve(indices.size() - kCoordinateAxis + params.size() - depth);
  result.insert(result.end(), indices.begin(), indices.end() - kCoordinateAxis);
  result.insert(result.end(), params.begin() + depth, params.end());
  return result;
}

bool IsSupportedGatherNdDtype(TypeId dtype) {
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

// The coordinate count the indices carry: how many axes of the params one tuple walks.
int CoordinateDepth(const std::vector<int> &indices_shape) {
  return indices_shape[indices_shape.size() - kCoordinateAxis];
}
}  // namespace

// DSPKernelCreator returns a kernel without running CheckSpecs while an output shape still carries -1, and
// DSPKernel::ReSize only re-runs Prepare, so the contract has to be settled here once the shapes are final
// rather than trusted from creation. A shape that has not arrived holds nothing to settle or refuse, so an
// unsettled graph is left to the next Prepare and to Run, which verifies the same contract again.
int GatherNdDSPKernel::Prepare() {
  if (!ShapesAreSettled(in_tensors_) || !ShapesAreSettled(out_tensors_)) {
    return RET_OK;
  }
  return CheckSpecs();
}

int GatherNdDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "GatherNd kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "GatherNd expects " << kInputTensorCount << " inputs, got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "GatherNd expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kParamsIdx], in_tensors_[kIndicesIdx],
                                                            out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "GatherNd " << kOperandNames[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  auto *params = in_tensors_[kParamsIdx];
  auto *indices = in_tensors_[kIndicesIdx];
  auto *output = out_tensors_[kOutputIdx];
  if (!IsSupportedGatherNdDtype(params->data_type())) {
    MS_LOG(ERROR) << "GatherNd cannot run on the device over params dtype " << static_cast<int>(params->data_type())
                  << ".";
    return RET_ERROR;
  }
  // The device walks the indices as 32-bit coordinates, so any other width is read as a different tuple
  // than the graph asked for.
  if (indices->data_type() != kNumberTypeInt32) {
    MS_LOG(ERROR) << "GatherNd indices must be int32, got " << static_cast<int>(indices->data_type()) << ".";
    return RET_ERROR;
  }
  if (output->data_type() != params->data_type()) {
    MS_LOG(ERROR) << "GatherNd output dtype " << static_cast<int>(output->data_type())
                  << " differs from the params dtype " << static_cast<int>(params->data_type()) << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int GatherNdDSPKernel::CheckGeometry() const {
  auto *params = in_tensors_[kParamsIdx];
  auto *indices = in_tensors_[kIndicesIdx];
  auto *output = out_tensors_[kOutputIdx];
  const auto params_shape = params->shape();
  const auto indices_shape = indices->shape();
  if (!AreDimsPositive(params_shape) || !AreDimsPositive(indices_shape)) {
    MS_LOG(ERROR) << "GatherNd needs a non-empty params and indices with positive dims.";
    return RET_ERROR;
  }
  if (params_shape.size() > kMaxRank || indices_shape.size() > kMaxRank) {
    MS_LOG(ERROR) << "GatherNd cannot carry a params of rank " << params_shape.size() << " and an indices of rank "
                  << indices_shape.size() << " to the device, which keeps " << kMaxRank << " axes of each.";
    return RET_ERROR;
  }
  // A coordinate reaching past the last axis of the params names a slice that does not exist; the CPU
  // leaves the output at the shape that falls out of it, and the device has nothing to write there.
  const auto depth = static_cast<size_t>(CoordinateDepth(indices_shape));
  if (depth > params_shape.size()) {
    MS_LOG(ERROR) << "GatherNd coordinates span " << depth << " axes of a params of rank " << params_shape.size()
                  << ".";
    return RET_ERROR;
  }
  const auto expected = GatherNdShape(params_shape, indices_shape);
  // A gather stacks the axes the indices leave behind onto the axes below the coordinate, and the sum can
  // pass what the device carries even when neither operand on its own is that tall.
  if (expected.size() > kMaxRank) {
    MS_LOG(ERROR) << "GatherNd cannot carry a result of rank " << expected.size() << " to the device, which this "
                  << "family of kernels keeps to " << kMaxRank << " axes.";
    return RET_ERROR;
  }
  if (output->shape() != expected) {
    MS_LOG(ERROR) << "GatherNd produces " << DescribeShape(expected) << " but the output holds "
                  << DescribeShape(output->shape()) << ".";
    return RET_ERROR;
  }
  if (output->ElementsNum() != ElementsOf(expected)) {
    MS_LOG(ERROR) << "GatherNd output holds " << output->ElementsNum() << " elements against the "
                  << ElementsOf(expected) << " the gather produces.";
    return RET_ERROR;
  }
  return RET_OK;
}

int GatherNdDSPKernel::CheckSpecs() {
  const int operands = CheckOperands();
  if (operands != RET_OK) {
    return operands;
  }
  return CheckGeometry();
}

int GatherNdDSPKernel::Run() {
  const int specs = CheckSpecs();
  if (specs != RET_OK) {
    return specs;
  }
  auto *params = in_tensors_[kParamsIdx];
  auto *indices = in_tensors_[kIndicesIdx];
  auto *output = out_tensors_[kOutputIdx];
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "GatherNdDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (params->data() == nullptr || indices->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "GatherNdDSPKernel input or output data is null.";
    return RET_ERROR;
  }
  const uint64_t params_ptr = allocator->GetDeviceMemPtr(params->data());
  const uint64_t indices_ptr = allocator->GetDeviceMemPtr(indices->data());
  const uint64_t out_ptr = allocator->GetDeviceMemPtr(output->data());
  if (params_ptr == 0 || indices_ptr == 0 || out_ptr == 0) {
    MS_LOG(ERROR) << "GatherNdDSPKernel device ptr is null.";
    return RET_ERROR;
  }
  const auto params_shape = params->shape();
  std::vector<int> input_shape = params_shape;
  std::vector<int> shape_of_indices = indices->shape();
  // Each coordinate of a tuple names one axis of the params, in order, so the bound differs along the
  // tuple. An index outside it would have the device walk past the operand with no error coming back to
  // the host. A negative index is turned down too: this kernel does not know how the device reads one.
  const auto depth = static_cast<size_t>(CoordinateDepth(shape_of_indices));
  const auto *index_data = reinterpret_cast<const int32_t *>(indices->data());
  const auto index_count = static_cast<size_t>(indices->ElementsNum());
  for (size_t i = 0; i < index_count; ++i) {
    const size_t axis = i % depth;
    if (index_data[i] < 0 || index_data[i] >= input_shape[axis]) {
      MS_LOG(ERROR) << "GatherNd coordinate " << index_data[i] << " at axis " << axis
                    << " is out of range for an axis of " << input_shape[axis] << ".";
      return RET_ERROR;
    }
  }
  const int dtype = static_cast<int>(params->data_type());
  const int mtype = static_cast<int>(GetMemType());
  const int ret =
    gather_nd_func(params_ptr, out_ptr, indices_ptr, input_shape.data(), static_cast<int>(input_shape.size()),
                   shape_of_indices.data(), static_cast<int>(shape_of_indices.size()), core_mask_, dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "GatherNdDSPKernel run failed, dtype=" << dtype << " ret=" << ret;
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_GatherNd, DSPKernelCreator<GatherNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_GatherNd, DSPKernelCreator<GatherNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_GatherNd, DSPKernelCreator<GatherNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_GatherNd, DSPKernelCreator<GatherNdDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_GatherNd, DSPKernelCreator<GatherNdDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, float64 and complex128. The three widths the FT04 library does not run this operator
// over, so they stay unregistered there rather than fall through to a device call that has nothing behind
// them.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_GatherNd, DSPKernelCreator<GatherNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_GatherNd, DSPKernelCreator<GatherNdDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_GatherNd, DSPKernelCreator<GatherNdDSPKernel>)
#endif
}  // namespace mindspore::kernel
