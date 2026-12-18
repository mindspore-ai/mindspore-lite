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

#include "src/litert/kernel/dsp/kernel/sparse_to_dense.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "armc/include/operator.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_SparseToDense;

namespace mindspore::kernel {
namespace {
constexpr size_t kTensorCount = 5;    // indices, shape, values, default and output
constexpr size_t kMaxOutputRank = 4;  // the device addresses the output through four-dimensional strides
constexpr size_t kTupleWidth = 4;     // one tuple carries one coordinate per device dimension
constexpr int64_t kMaxElements = std::numeric_limits<int>::max();
constexpr int64_t kScalarValues = 1;
constexpr size_t kIndexRankMax = 2;
// The device's fill value is a float, so an integer default is exact only until a float loses a unit: 2^24.
constexpr int64_t kExactFloatInteger = static_cast<int64_t>(1) << 24;

bool IsIndexDtype(TypeId dtype) { return dtype == kNumberTypeInt32 || dtype == kNumberTypeInt64; }

bool IsSupportedDtype(TypeId dtype) {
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

int64_t ReadInteger(const void *data, TypeId dtype, int64_t position) {
  if (dtype == kNumberTypeInt32) {
    return reinterpret_cast<const int32_t *>(data)[position];
  }
  return reinterpret_cast<const int64_t *>(data)[position];
}

// Converts one fp16 bit pattern to float, matching the device's own half representation.
float HalfToFloat(uint16_t half) {
  const uint32_t sign = (static_cast<uint32_t>(half) & 0x8000u) << 16;
  uint32_t exponent = (static_cast<uint32_t>(half) & 0x7C00u) >> 10;
  uint32_t mantissa = static_cast<uint32_t>(half) & 0x03FFu;
  uint32_t bits = 0;
  if (exponent == 0 && mantissa != 0) {
    exponent = 1;
    while ((mantissa & 0x0400u) == 0) {
      mantissa <<= 1;
      --exponent;
    }
    mantissa &= 0x03FFu;
    bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
  } else if (exponent == 0x1Fu) {
    bits = sign | 0x7F800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
  }
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

}  // namespace

SparseToDenseDSPKernel::~SparseToDenseDSPKernel() {
  if (allocator_ != nullptr && indices_buffer_ != nullptr) {
    allocator_->Free(indices_buffer_);
    indices_buffer_ = nullptr;
  }
  indices_bytes_ = 0;
  allocator_ = nullptr;
}

int SparseToDenseDSPKernel::Prepare() {
  allocator_ = dsp_runtime_->GetAllocator();
  if (allocator_ == nullptr) {
    MS_LOG(ERROR) << "Get allocator failed!";
    return RET_ERROR;
  }
  return CheckSpecs();
}

int SparseToDenseDSPKernel::CheckOperands() const {
  if (in_tensors_.size() != INPUT_TENSOR_SIZE_4) {
    MS_LOG(ERROR) << "SparseToDense expects " << INPUT_TENSOR_SIZE_4
                  << " inputs (indices, output_shape, values, default), got " << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != OUTPUT_TENSOR_SIZE_1) {
    MS_LOG(ERROR) << "SparseToDense expects " << OUTPUT_TENSOR_SIZE_1 << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<const lite::Tensor *, kTensorCount> tensors = {
    in_tensors_[kSparseIndicesIdx], in_tensors_[kSparseShapeIdx], in_tensors_[kSparseValuesIdx],
    in_tensors_[kSparseDefaultIdx], out_tensors_[0]};
  const std::array<const char *, kTensorCount> names = {"indices", "output_shape", "values", "default", "output"};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "SparseToDense " << names[static_cast<size_t>(missing - tensors.begin())] << " is null.";
    return RET_ERROR;
  }
  if (!IsIndexDtype(tensors[0]->data_type())) {
    MS_LOG(ERROR) << "SparseToDense indices dtype " << static_cast<int>(tensors[0]->data_type())
                  << " is not int32 or int64.";
    return RET_ERROR;
  }
  if (tensors[1]->data_type() != tensors[0]->data_type() || tensors[1]->shape().size() != 1) {
    MS_LOG(ERROR) << "SparseToDense output_shape must be a " << static_cast<int>(tensors[0]->data_type())
                  << " vector, got dtype " << static_cast<int>(tensors[1]->data_type()) << " and rank "
                  << tensors[1]->shape().size() << ".";
    return RET_ERROR;
  }
  if (!IsSupportedDtype(tensors[2]->data_type())) {
    MS_LOG(ERROR) << "SparseToDense unsupported values dtype " << static_cast<int>(tensors[2]->data_type()) << ".";
    return RET_ERROR;
  }
  if (tensors[3]->data_type() != tensors[2]->data_type() || tensors[3]->ElementsNum() != kScalarValues) {
    MS_LOG(ERROR) << "SparseToDense default must be one " << static_cast<int>(tensors[2]->data_type())
                  << " value, got dtype " << static_cast<int>(tensors[3]->data_type()) << " and "
                  << tensors[3]->ElementsNum() << " elements.";
    return RET_ERROR;
  }
  if (tensors[4]->data_type() != tensors[2]->data_type()) {
    MS_LOG(ERROR) << "SparseToDense output dtype " << static_cast<int>(tensors[4]->data_type())
                  << " against the values dtype " << static_cast<int>(tensors[2]->data_type()) << ".";
    return RET_ERROR;
  }
  if (tensors[0]->shape().size() > kIndexRankMax) {
    MS_LOG(ERROR) << "SparseToDense indices have rank " << tensors[0]->shape().size() << "; the device reads a "
                  << "vector or one tuple per index.";
    return RET_ERROR;
  }
  return RET_OK;
}

int SparseToDenseDSPKernel::ResolveShapes() {
  const auto &out_shape = out_tensors_[0]->shape();
  if (out_shape.empty() || out_shape.size() > kMaxOutputRank) {
    MS_LOG(ERROR) << "SparseToDense output has rank " << out_shape.size() << "; the device reads between 1 and "
                  << kMaxOutputRank << " axes.";
    return RET_ERROR;
  }
  const auto &shape_tensor = in_tensors_[kSparseShapeIdx];
  if (shape_tensor->ElementsNum() != static_cast<int64_t>(out_shape.size())) {
    MS_LOG(ERROR) << "SparseToDense output_shape holds " << shape_tensor->ElementsNum() << " values against an output "
                  << "of rank " << out_shape.size() << ".";
    return RET_ERROR;
  }
  for (size_t i = 0; i < out_shape.size(); ++i) {
    const int64_t extent = out_shape[i];
    if (extent <= 0 || extent > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      MS_LOG(ERROR) << "SparseToDense output axis " << i << " of extent " << extent
                    << " does not fit the int32 extents the device reads.";
      return RET_ERROR;
    }
    out_shape_[i] = static_cast<int32_t>(extent);
  }
  out_rank_ = out_shape.size();

  const auto &indices_shape = in_tensors_[kSparseIndicesIdx]->shape();
  int64_t index_num = in_tensors_[kSparseIndicesIdx]->ElementsNum();
  int64_t tuple_width = 1;
  if (indices_shape.size() == 2) {
    index_num = indices_shape[0];
    tuple_width = indices_shape[1];
    if (tuple_width < 1 || tuple_width > static_cast<int64_t>(kTupleWidth)) {
      MS_LOG(ERROR) << "SparseToDense indices carry " << tuple_width << " coordinates per tuple; the device reads at "
                    << "most " << kTupleWidth << ".";
      return RET_ERROR;
    }
  }
  if (index_num <= 0) {
    MS_LOG(ERROR) << "SparseToDense indices hold no index.";
    return RET_ERROR;
  }
  if (tuple_width > static_cast<int64_t>(out_rank_)) {
    MS_LOG(ERROR) << "SparseToDense indices carry " << tuple_width
                  << " coordinates per tuple against an output of rank " << out_rank_ << ".";
    return RET_ERROR;
  }
  const auto values_length = in_tensors_[kSparseValuesIdx]->ElementsNum();
  if (values_length != kScalarValues && values_length != index_num) {
    MS_LOG(ERROR) << "SparseToDense values hold " << values_length << " elements against " << index_num
                  << " indices; the device reads one value per index or one value in total.";
    return RET_ERROR;
  }
  const auto elements = out_tensors_[0]->ElementsNum();
  if (elements <= 0 || elements > kMaxElements) {
    MS_LOG(ERROR) << "SparseToDense output holds " << elements << " elements, which the device counts in an int.";
    return RET_ERROR;
  }
  index_num_ = index_num;
  tuple_width_ = tuple_width;
  values_length_ = values_length;
  return RET_OK;
}

int SparseToDenseDSPKernel::ResolveGeometry() {
  const auto &shape_tensor = in_tensors_[kSparseShapeIdx];
  const auto *shape_data = shape_tensor->data();
  if (shape_data == nullptr) {
    MS_LOG(ERROR) << "SparseToDense output_shape data is null.";
    return RET_ERROR;
  }
  for (size_t i = 0; i < out_rank_; ++i) {
    const auto extent = ReadInteger(shape_data, shape_tensor->data_type(), static_cast<int64_t>(i));
    if (extent != out_shape_[i]) {
      MS_LOG(ERROR) << "SparseToDense output_shape names an axis of " << extent << " while the output has "
                    << out_shape_[i] << ".";
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int SparseToDenseDSPKernel::ResolveIndexOperands() {
  const auto *indices = in_tensors_[kSparseIndicesIdx];
  const auto *indices_data = indices->data();
  if (indices_data == nullptr) {
    MS_LOG(ERROR) << "SparseToDense indices data is null.";
    return RET_ERROR;
  }
  const size_t first_slot = out_rank_ - static_cast<size_t>(tuple_width_);
  indices_4d_.clear();
  indices_4d_.reserve(static_cast<size_t>(index_num_) * kTupleWidth);
  for (int64_t i = 0; i < index_num_; ++i) {
    std::array<int32_t, kTupleWidth> tuple = {0, 0, 0, 0};
    for (int64_t m = 0; m < tuple_width_; ++m) {
      const int64_t position = i * tuple_width_ + m;
      const int64_t component = ReadInteger(indices_data, indices->data_type(), position);
      const size_t slot = first_slot + static_cast<size_t>(m);
      if (component < 0 || component >= out_shape_[slot]) {
        MS_LOG(ERROR) << "SparseToDense index component " << component << " on axis " << slot << " of an output with "
                      << "extent " << out_shape_[slot] << ".";
        return RET_ERROR;
      }
      tuple[slot] = static_cast<int32_t>(component);
    }
    for (size_t j = 0; j < kTupleWidth; ++j) {
      indices_4d_.push_back(tuple[j]);
    }
  }
  return RET_OK;
}

int SparseToDenseDSPKernel::ResolveDefaultValue() {
  const auto *default_tensor = in_tensors_[kSparseDefaultIdx];
  const auto *data = default_tensor->data();
  if (data == nullptr) {
    MS_LOG(ERROR) << "SparseToDense default data is null.";
    return RET_ERROR;
  }
  const auto dtype = default_tensor->data_type();
  default_imag_ = 0.0f;
  switch (dtype) {
    case kNumberTypeFloat32:
      default_real_ = reinterpret_cast<const float *>(data)[0];
      return RET_OK;
    case kNumberTypeFloat16:
      default_real_ = HalfToFloat(reinterpret_cast<const uint16_t *>(data)[0]);
      return RET_OK;
    case kNumberTypeInt32: {
      const int64_t raw = reinterpret_cast<const int32_t *>(data)[0];
      if (raw > kExactFloatInteger || raw < -kExactFloatInteger) {
        MS_LOG(ERROR) << "SparseToDense cannot hand an int32 default of " << raw
                      << " to the DSP, whose fill value is a float and holds integers up to " << kExactFloatInteger
                      << " exactly.";
        return RET_ERROR;
      }
      default_real_ = static_cast<float>(raw);
      return RET_OK;
    }
    case kNumberTypeInt16:
      default_real_ = static_cast<float>(reinterpret_cast<const int16_t *>(data)[0]);
      return RET_OK;
    case kNumberTypeComplex64:
      default_real_ = reinterpret_cast<const float *>(data)[0];
      default_imag_ = reinterpret_cast<const float *>(data)[1];
      return RET_OK;
#ifdef SUPPORT_FT78
    case kNumberTypeInt8:
      default_real_ = static_cast<float>(reinterpret_cast<const int8_t *>(data)[0]);
      return RET_OK;
    case kNumberTypeFloat64: {
      const double raw = reinterpret_cast<const double *>(data)[0];
      if (static_cast<double>(static_cast<float>(raw)) != raw) {
        MS_LOG(ERROR) << "SparseToDense default " << raw << " cannot be handed to the DSP, whose fill value is a "
                      << "float and cannot hold it without losing bits.";
        return RET_ERROR;
      }
      default_real_ = static_cast<float>(raw);
      return RET_OK;
    }
    case kNumberTypeComplex128: {
      const double real = reinterpret_cast<const double *>(data)[0];
      const double imag = reinterpret_cast<const double *>(data)[1];
      if (static_cast<double>(static_cast<float>(real)) != real ||
          static_cast<double>(static_cast<float>(imag)) != imag) {
        MS_LOG(ERROR) << "SparseToDense default " << real << " + " << imag
                      << "i cannot be handed to the DSP, whose fill value is a float and cannot hold it without "
                      << "losing bits.";
        return RET_ERROR;
      }
      default_real_ = static_cast<float>(real);
      default_imag_ = static_cast<float>(imag);
      return RET_OK;
    }
#endif
    default:
      MS_LOG(ERROR) << "SparseToDense cannot read a default of dtype " << static_cast<int>(dtype) << ".";
      return RET_ERROR;
  }
}

int SparseToDenseDSPKernel::CheckSpecs() {
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  return ResolveShapes();
}

int SparseToDenseDSPKernel::CheckScratch(size_t bytes) {
  if (indices_buffer_ != nullptr && indices_bytes_ >= bytes) {
    return RET_OK;
  }
  if (indices_buffer_ != nullptr) {
    allocator_->Free(indices_buffer_);
    indices_buffer_ = nullptr;
    indices_bytes_ = 0;
  }
  indices_buffer_ = allocator_->Malloc(bytes);
  if (indices_buffer_ == nullptr) {
    MS_LOG(ERROR) << "SparseToDense indices buffer of " << bytes << " bytes was not allocated.";
    return RET_ERROR;
  }
  indices_bytes_ = bytes;
  return RET_OK;
}

int SparseToDenseDSPKernel::Run() {
  // Checked again, in case the kernel was created with an unknown shape and never validated.
  if (CheckSpecs() != RET_OK) {
    return RET_ERROR;
  }
  // The operand contents are read here rather than in CheckSpecs: an operand may only be filled at run time, and
  // the indices can change between inferences.
  if (ResolveGeometry() != RET_OK || ResolveIndexOperands() != RET_OK || ResolveDefaultValue() != RET_OK) {
    return RET_ERROR;
  }
  if (allocator_ == nullptr) {
    allocator_ = dsp_runtime_->GetAllocator();
    if (allocator_ == nullptr) {
      MS_LOG(ERROR) << "SparseToDense DSP allocator is null.";
      return RET_ERROR;
    }
  }
  auto *values = in_tensors_[kSparseValuesIdx];
  auto *output = out_tensors_[0];
  if (values->data() == nullptr || output->data() == nullptr) {
    MS_LOG(ERROR) << "SparseToDense values or output data is null.";
    return RET_ERROR;
  }
  const size_t bytes = indices_4d_.size() * sizeof(int32_t);
  if (CheckScratch(bytes) != RET_OK) {
    return RET_ERROR;
  }
  std::memcpy(indices_buffer_, indices_4d_.data(), bytes);
  const uint64_t indices_ptr = allocator_->GetDeviceMemPtr(indices_buffer_);
  const uint64_t values_ptr = allocator_->GetDeviceMemPtr(values->data());
  const uint64_t output_ptr = allocator_->GetDeviceMemPtr(output->data());
  if (indices_ptr == 0 || values_ptr == 0 || output_ptr == 0) {
    MS_LOG(ERROR) << "SparseToDense device pointer is null.";
    return RET_ERROR;
  }
  const auto data_type = values->data_type();
  // The device only writes the named positions, so the default has to be laid down first.
  int ret = constant_of_shape_func(output_ptr, 0, static_cast<int>(output->ElementsNum()), default_real_, default_imag_,
                                   static_cast<unsigned int>(core_mask_), static_cast<int>(data_type),
                                   static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " default fill failed, ret=" << ret << ".";
    return RET_ERROR;
  }
  ret = sparse_to_dense_func(indices_ptr, values_ptr, output_ptr, out_shape_.data(), static_cast<int>(out_rank_),
                             static_cast<int>(index_num_), static_cast<int>(values_length_),
                             static_cast<unsigned int>(core_mask_), static_cast<int>(data_type),
                             static_cast<int>(GetMemType()));
  if (ret != kSuccess) {
    MS_LOG(ERROR) << this->name() << " run failed, ret=" << ret << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_SparseToDense, DSPKernelCreator<SparseToDenseDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt16, PrimitiveType_SparseToDense, DSPKernelCreator<SparseToDenseDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeInt32, PrimitiveType_SparseToDense, DSPKernelCreator<SparseToDenseDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex64, PrimitiveType_SparseToDense, DSPKernelCreator<SparseToDenseDSPKernel>)

#ifdef SUPPORT_FT04
// FT04 only: fp16 activations.
REG_KERNEL(kDSP, kNumberTypeFloat16, PrimitiveType_SparseToDense, DSPKernelCreator<SparseToDenseDSPKernel>)
#endif

#ifdef SUPPORT_FT78
// FT78 only: int8, fp64 and the wide complex. No FT78 on-device test in this change.
REG_KERNEL(kDSP, kNumberTypeInt8, PrimitiveType_SparseToDense, DSPKernelCreator<SparseToDenseDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeFloat64, PrimitiveType_SparseToDense, DSPKernelCreator<SparseToDenseDSPKernel>)
REG_KERNEL(kDSP, kNumberTypeComplex128, PrimitiveType_SparseToDense, DSPKernelCreator<SparseToDenseDSPKernel>)
#endif
}  // namespace mindspore::kernel
