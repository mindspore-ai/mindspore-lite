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

#include "src/litert/kernel/dsp/kernel/prior_box.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include "armc/include/operator.h"
#include "nnacl_c/prior_box_parameter.h"
#include "src/litert/kernel_registry.h"

using mindspore::kernel::KERNEL_ARCH::kDSP;
using mindspore::lite::KernelRegistrar;
using mindspore::lite::RET_ERROR;
using mindspore::lite::RET_OK;
using mindspore::schema::PrimitiveType_PriorBox;

namespace mindspore::kernel {
namespace {
constexpr size_t kFeatureMapIdx = 0;
constexpr size_t kImageIdx = 1;
constexpr size_t kOutputIdx = 0;
// MindSpore declares PriorBox as (feature map, image) -> (boxes), the pair the
// CPU kernel prepares with DefaultPrepare2In1Out.
constexpr size_t kInputTensorCount = INPUT_TENSOR_SIZE_2;
constexpr size_t kOutputTensorCount = OUTPUT_TENSOR_SIZE_1;
constexpr size_t kTensorCount = kInputTensorCount + kOutputTensorCount;
// A box is [xmin, ymin, xmax, ymax], normalized against the image.
constexpr int64_t kBoxCoordinateCount = 4;
// The output holds two blocks of the same width: the coordinates, and behind
// them the variances of every box, which the infer already counts on.
constexpr int64_t kOutputBlockCount = 2;
// Feature maps and images arrive as NHWC, the layout the CPU kernel measures.
constexpr size_t kFeatureMapRank = 4;
constexpr size_t kHeightAxis = 1;
constexpr size_t kWidthAxis = 2;
// Every cell emits the square box first; the listed ratios follow it.
constexpr float kSquareRatio = 1.0f;
// The CPU kernel treats ratios closer than this as the same ratio.
constexpr float kRatioSameTolerance = 1e-6f;
// A ratio is mirrored by flip, which needs it away from zero.
constexpr float kMinRatio = 1e-5f;

// The device reads the three configuration lists as floats, which is the width
// the operator parameter carries them in, so they are handed over as they are.
std::vector<float> MakeSizes(const int32_t *values, int32_t size) { return std::vector<float>(values, values + size); }

// The CPU kernel builds the ratio list this way: the square first, then every
// ratio it has not seen yet, mirrored when flip asks for it.
void BuildAspectRatios(const PriorBoxParameter *param, std::vector<float> *ratios) {
  ratios->clear();
  ratios->push_back(kSquareRatio);
  for (int32_t index = 0; index < param->aspect_ratios_size; ++index) {
    const float ratio = param->aspect_ratios[index];
    const auto seen = std::find_if(ratios->begin(), ratios->end(),
                                   [ratio](float kept) { return std::fabs(ratio - kept) < kRatioSameTolerance; });
    if (seen != ratios->end()) {
      continue;
    }
    ratios->push_back(ratio);
    if (param->flip) {
      ratios->push_back(kSquareRatio / ratio);
    }
  }
}
}  // namespace

// DSPKernelCreator skips CheckSpecs while the output shape still carries -1, and
// DSPKernel::ReSize only re-runs Prepare, so the contract is settled here as
// well as at creation time.
int PriorBoxDSPKernel::Prepare() { return CheckSpecs(); }

int PriorBoxDSPKernel::CheckOperands() const {
  if (op_parameter_ == nullptr) {
    MS_LOG(ERROR) << "PriorBox kernel parameter is null.";
    return RET_ERROR;
  }
  if (in_tensors_.size() != kInputTensorCount) {
    MS_LOG(ERROR) << "PriorBox expects " << kInputTensorCount << " inputs (feature map, image), got "
                  << in_tensors_.size() << ".";
    return RET_ERROR;
  }
  if (out_tensors_.size() != kOutputTensorCount) {
    MS_LOG(ERROR) << "PriorBox expects " << kOutputTensorCount << " output, got " << out_tensors_.size() << ".";
    return RET_ERROR;
  }
  const std::array<lite::Tensor *, kTensorCount> tensors = {in_tensors_[kFeatureMapIdx], in_tensors_[kImageIdx],
                                                            out_tensors_[kOutputIdx]};
  const auto missing =
    std::find_if(tensors.begin(), tensors.end(), [](const lite::Tensor *tensor) { return tensor == nullptr; });
  if (missing != tensors.end()) {
    MS_LOG(ERROR) << "PriorBox tensor " << static_cast<size_t>(missing - tensors.begin()) << " is null.";
    return RET_ERROR;
  }
  // Boxes are built from the parameter alone, in the width of the box tensor.
  // Only the width the device kernel serves is registered, so a graph in another
  // one is served by the CPU rather than by boxes of another width.
  const auto data_type = in_tensors_[kFeatureMapIdx]->data_type();
  if (data_type != kNumberTypeFloat32) {
    MS_LOG(ERROR) << "PriorBox expects an fp32 tensor, got dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  if (out_tensors_[kOutputIdx]->data_type() != data_type) {
    MS_LOG(ERROR) << "PriorBox output dtype " << static_cast<int>(out_tensors_[kOutputIdx]->data_type())
                  << " against the input dtype " << static_cast<int>(data_type) << ".";
    return RET_ERROR;
  }
  // The image is read as NHWC as well: when the parameter leaves the steps at zero, its height and width are the axes
  // they are measured along, so a rank those axes do not describe is turned down here rather than read as H/W.
  if (in_tensors_[kImageIdx]->shape().size() != kFeatureMapRank) {
    MS_LOG(ERROR) << "PriorBox expects an NHWC image of rank " << kFeatureMapRank << ", got rank "
                  << in_tensors_[kImageIdx]->shape().size() << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int PriorBoxDSPKernel::CheckParameter() const {
  const auto *param = reinterpret_cast<const PriorBoxParameter *>(op_parameter_);
  if (param->min_sizes_size <= 0 || param->min_sizes_size > MAX_SHAPE_SIZE) {
    MS_LOG(ERROR) << "PriorBox describes " << param->min_sizes_size << " min sizes, out of 1.." << MAX_SHAPE_SIZE
                  << ".";
    return RET_ERROR;
  }
  // The device reads one max size per min size, so a shorter list would be read
  // past its end and a longer one would only be honoured in part.
  if (param->max_sizes_size != 0 && param->max_sizes_size != param->min_sizes_size) {
    MS_LOG(ERROR) << "PriorBox describes " << param->max_sizes_size << " max sizes against " << param->min_sizes_size
                  << " min sizes; the two lists are read as pairs and must be the same length, or max sizes empty.";
    return RET_ERROR;
  }
  if (param->aspect_ratios_size < 0 || param->aspect_ratios_size > MAX_SHAPE_SIZE) {
    MS_LOG(ERROR) << "PriorBox describes " << param->aspect_ratios_size << " aspect ratios, out of 0.."
                  << MAX_SHAPE_SIZE << ".";
    return RET_ERROR;
  }
  // The device writes the raw normalized coordinates. Clipping them is a pass
  // over the whole output that it does not do, so a graph asking for it is left
  // to the CPU rather than served with unclipped boxes.
  if (param->clip) {
    MS_LOG(ERROR) << "PriorBox clip is not supported on the device.";
    return RET_ERROR;
  }
  const auto *min_end = param->min_sizes + param->min_sizes_size;
  const auto bad_min = std::find_if(param->min_sizes, min_end, [](int32_t value) { return value <= 0; });
  if (bad_min != min_end) {
    MS_LOG(ERROR) << "PriorBox min size " << *bad_min << " is not a positive size.";
    return RET_ERROR;
  }
  const auto *max_end = param->max_sizes + param->max_sizes_size;
  const auto bad_max = std::find_if(param->max_sizes, max_end, [](int32_t value) { return value <= 0; });
  if (bad_max != max_end) {
    MS_LOG(ERROR) << "PriorBox max size " << *bad_max << " is not a positive size.";
    return RET_ERROR;
  }
  const auto *ratio_end = param->aspect_ratios + param->aspect_ratios_size;
  // A ratio at or below zero has no square root to build a box from, and flip
  // would divide by it.
  const auto bad_ratio =
    std::find_if(param->aspect_ratios, ratio_end, [](float value) { return !(value >= kMinRatio); });
  if (bad_ratio != ratio_end) {
    MS_LOG(ERROR) << "PriorBox aspect ratio " << *bad_ratio << " is not a ratio above " << kMinRatio << ".";
    return RET_ERROR;
  }
  return RET_OK;
}

int PriorBoxDSPKernel::ResolveSteps(PriorBoxGeometry *geometry) const {
  const auto *param = reinterpret_cast<const PriorBoxParameter *>(op_parameter_);
  const auto &image_shape = in_tensors_[kImageIdx]->shape();
  // The rank of the image was settled in CheckOperands, so its height and width can be read by axis here.
  const int64_t image_w = param->image_size_w > 0 ? param->image_size_w : image_shape[kWidthAxis];
  const int64_t image_h = param->image_size_h > 0 ? param->image_size_h : image_shape[kHeightAxis];
  geometry->step_w =
    param->step_w > 0.0f ? param->step_w : static_cast<float>(image_w) / static_cast<float>(geometry->fmap_w);
  geometry->step_h =
    param->step_h > 0.0f ? param->step_h : static_cast<float>(image_h) / static_cast<float>(geometry->fmap_h);
  if (!(geometry->step_w > 0.0f) || !(geometry->step_h > 0.0f)) {
    MS_LOG(ERROR) << "PriorBox resolves steps (" << geometry->step_h << ", " << geometry->step_w << "); both must be "
                  << "positive for the boxes to have a size.";
    return RET_ERROR;
  }
  return RET_OK;
}

int PriorBoxDSPKernel::ResolveGeometry(PriorBoxGeometry *geometry) const {
  if (geometry == nullptr) {
    MS_LOG(ERROR) << "PriorBox geometry output is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const PriorBoxParameter *>(op_parameter_);
  const auto &feature_map_shape = in_tensors_[kFeatureMapIdx]->shape();
  if (feature_map_shape.size() != kFeatureMapRank) {
    MS_LOG(ERROR) << "PriorBox expects an NHWC feature map of rank " << kFeatureMapRank << ", got rank "
                  << feature_map_shape.size() << ".";
    return RET_ERROR;
  }
  geometry->fmap_h = feature_map_shape[kHeightAxis];
  geometry->fmap_w = feature_map_shape[kWidthAxis];
  if (geometry->fmap_h <= 0 || geometry->fmap_w <= 0) {
    MS_LOG(ERROR) << "PriorBox feature map is " << geometry->fmap_h << " by " << geometry->fmap_w
                  << "; both axes must be positive.";
    return RET_ERROR;
  }
  if (ResolveSteps(geometry) != RET_OK) {
    return RET_ERROR;
  }
  BuildAspectRatios(param, &geometry->aspect_ratios);
  // The device emits, per cell, one square box per min size, one box per max
  // size, and one box per remaining ratio per min size.
  geometry->boxes_per_cell =
    param->min_sizes_size * static_cast<int64_t>(geometry->aspect_ratios.size()) + param->max_sizes_size;
  geometry->box_count = geometry->fmap_h * geometry->fmap_w * geometry->boxes_per_cell;
  geometry->coordinate_count = geometry->box_count * kBoxCoordinateCount;
  const auto element_count = static_cast<int64_t>(out_tensors_[kOutputIdx]->ElementsNum());
  const auto expected_count = geometry->coordinate_count * kOutputBlockCount;
  if (element_count != expected_count) {
    MS_LOG(ERROR) << "PriorBox output holds " << element_count << " elements against the " << expected_count
                  << " the boxes and their variances take.";
    return RET_ERROR;
  }
  return RET_OK;
}

int PriorBoxDSPKernel::CheckSpecs() {
  geometry_ready_ = false;
  if (CheckOperands() != RET_OK) {
    return RET_ERROR;
  }
  if (CheckParameter() != RET_OK) {
    return RET_ERROR;
  }
  if (ResolveGeometry(&geometry_) != RET_OK) {
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const PriorBoxParameter *>(op_parameter_);
  min_sizes_ = MakeSizes(param->min_sizes, param->min_sizes_size);
  max_sizes_ = MakeSizes(param->max_sizes, param->max_sizes_size);
  geometry_ready_ = true;
  return RET_OK;
}

int PriorBoxDSPKernel::WriteVariances(lite::Tensor *output, const PriorBoxGeometry &geometry) const {
  const auto *param = reinterpret_cast<const PriorBoxParameter *>(op_parameter_);
  auto *data = static_cast<float *>(output->MutableData());
  if (data == nullptr) {
    MS_LOG(ERROR) << "PriorBox output data is null.";
    return RET_ERROR;
  }
  // The device fills the coordinate block; the block behind it is the same four
  // variances for every box, laid down here the way the CPU kernel lays it down.
  for (int64_t box = 0; box < geometry.box_count; ++box) {
    for (int64_t index = 0; index < COMM_SHAPE_SIZE; ++index) {
      data[geometry.coordinate_count + box * COMM_SHAPE_SIZE + index] = param->variances[index];
    }
  }
  return RET_OK;
}

int PriorBoxDSPKernel::Run() {
  // DSPKernelCreator skips CheckSpecs while the output shape still carries -1, and ReSize goes through Prepare; a
  // kernel that reached Run without a resolved geometry settles it once here, and a shape that moved without a
  // Prepare re-settles it rather than running on a stale geometry.
  if (!geometry_ready_) {
    if (CheckSpecs() != RET_OK) {
      return RET_ERROR;
    }
  }
  auto *output = out_tensors_[kOutputIdx];
  if (output == nullptr) {
    MS_LOG(ERROR) << "PriorBoxDSPKernel output is null.";
    return RET_ERROR;
  }
  if (output->ElementsNum() != geometry_.coordinate_count * kOutputBlockCount) {
    if (CheckSpecs() != RET_OK) {
      return RET_ERROR;
    }
  }
  auto allocator = dsp_runtime_->GetAllocator();
  if (allocator == nullptr) {
    MS_LOG(ERROR) << "PriorBoxDSPKernel allocator is null.";
    return RET_ERROR;
  }
  if (output->data() == nullptr) {
    MS_LOG(ERROR) << "PriorBoxDSPKernel output data is null.";
    return RET_ERROR;
  }
  const uint64_t output_ptr = allocator->GetDeviceMemPtr(output->data());
  if (output_ptr == 0) {
    MS_LOG(ERROR) << "PriorBoxDSPKernel output device pointer is null.";
    return RET_ERROR;
  }
  const auto *param = reinterpret_cast<const PriorBoxParameter *>(op_parameter_);
  const int dtype = static_cast<int>(in_tensors_[kFeatureMapIdx]->data_type());
  const int mtype = static_cast<int>(GetMemType());
  int output_size = 0;
  const int ret = prior_box_func(output_ptr, &output_size, static_cast<int>(geometry_.fmap_h),
                                 static_cast<int>(geometry_.fmap_w), geometry_.step_h, geometry_.step_w, param->offset,
                                 min_sizes_.data(), static_cast<int>(min_sizes_.size()),
                                 max_sizes_.empty() ? nullptr : max_sizes_.data(), static_cast<int>(max_sizes_.size()),
                                 geometry_.aspect_ratios.data(), static_cast<int>(geometry_.aspect_ratios.size()),
                                 static_cast<unsigned int>(core_mask_), dtype, mtype);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "PriorBoxDSPKernel run failed, ret=" << ret << ", dtype=" << dtype << ".";
    return RET_ERROR;
  }
  // The device reports how many coordinates it wrote; a run that stops short
  // would leave the variance block describing boxes that were never generated.
  if (output_size != geometry_.coordinate_count) {
    MS_LOG(ERROR) << "PriorBox device wrote " << output_size << " coordinates, expected " << geometry_.coordinate_count
                  << ".";
    return RET_ERROR;
  }
  return WriteVariances(output, geometry_);
}

// FT04 and FT78 both serve this operator in fp32. FT04 also exposes
// hp_prior_box_{s,p}, but the image this was verified against answers 0x7FFF for
// every coordinate through it while the fp32 kernel returns the documented
// boxes, so an fp16 graph is left to the CPU instead of being served numbers
// that are not boxes.
REG_KERNEL(kDSP, kNumberTypeFloat32, PrimitiveType_PriorBox, DSPKernelCreator<PriorBoxDSPKernel>)
}  // namespace mindspore::kernel
