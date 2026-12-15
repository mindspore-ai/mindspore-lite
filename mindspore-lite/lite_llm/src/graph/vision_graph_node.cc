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
#include "graph/vision_graph_node.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>

#include "graph/graph_node_log.h"
#include "include/securec.h"

namespace mslite_llm {

MSLlmStatus VisionGraphNode::OnInit() {
  const GraphBuildPlan &plan = this->plan();
  if (plan.gears.size() != 1) {
    GraphLogError() << "graph '" << decl().id << "': the vision graph is gear-less";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  const GearDesc &gear = plan.gears[0];
  MSLlmStatus status = ResolvePixelInput(gear);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  status = ResolveImageGrid(gear);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  // The executor compares the image_embeds output of consecutive runs and
  // retries once when a different input returns the previous output.
  mutable_plan().retry_on_stale_output = true;
  return PlanOutputViews(gear);
}

MSLlmStatus VisionGraphNode::ResolvePixelInput(const GearDesc &gear) {
  bool found = false;
  for (size_t i = 0; i < decl().inputs.size(); ++i) {
    if (decl().inputs[i].has_image) {
      if (found) {
        GraphLogError() << "graph '" << decl().id << "': more than one image input";
        return MSLLM_ERROR_INVALID_ARGS;
      }
      found = true;
      pixel_slot_ = i;
    }
  }
  if (!found || gear.input_dtypes[pixel_slot_] != TensorDtype::kFp16 ||
      gear.input_feeds[pixel_slot_] != Feed::kRequest) {
    GraphLogError() << "graph '" << decl().id << "': one fp16 image input (role pixels) is required";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus VisionGraphNode::ResolveImageGrid(const GearDesc &gear) {
  // Merged grid: patches of height x width, merged spatially. Pixels are the
  // pre-merge patch rows.
  const ImageDecl &image = decl().inputs[pixel_slot_].image;
  const int64_t image_h = image.height;
  const int64_t image_w = image.width > 0 ? image.width : image_h;
  if (image_h <= 0 || image_w <= 0 || image.patch_size <= 0 || image.spatial_merge_size <= 0 ||
      image_h % image.patch_size != 0 || image_w % image.patch_size != 0 ||
      (image_h / image.patch_size) % image.spatial_merge_size != 0 ||
      (image_w / image.patch_size) % image.spatial_merge_size != 0) {
    GraphLogError() << "graph '" << decl().id << "': invalid image geometry (image " << image_h << "x" << image_w
                    << ", patch " << image.patch_size << ", merge " << image.spatial_merge_size << ")";
    return MSLLM_ERROR_INVALID_ARGS;
  }
  grid_h_ = image_h / image.patch_size / image.spatial_merge_size;
  grid_w_ = image_w / image.patch_size / image.spatial_merge_size;
  const auto &pixel_shape = gear.input_shapes[pixel_slot_];
  pixel_bytes_ = std::accumulate(pixel_shape.begin(), pixel_shape.end(), TensorDtypeSize(TensorDtype::kFp16),
                                 [](size_t bytes, int64_t dim) { return bytes * static_cast<size_t>(dim); });
  return MSLLM_SUCCESS;
}

MSLlmStatus VisionGraphNode::PlanOutputViews(const GearDesc &gear) {
  size_t first_feature = static_cast<size_t>(-1);
  for (size_t i = 0; i < gear.output_consumes.size(); ++i) {
    if (gear.output_consumes[i] == Consume::kFeature && first_feature == static_cast<size_t>(-1)) {
      first_feature = i;
    }
  }
  if (first_feature == static_cast<size_t>(-1)) {
    GraphLogError() << "graph '" << decl().id << "': no feature output";
    return MSLLM_ERROR_INVALID_ARGS;
  }

  // Declared outputs -> physical om outputs: a repeat group of feature
  // outputs (``output_group`` >= 0) comes back as ONE packed tensor and every
  // member is a plane of it. The executor only sees the physical order.
  std::map<int32_t, size_t> physical_of_group;
  std::map<int32_t, int32_t> members_of_group;
  views_.clear();
  output_planes_.clear();
  for (const TensorDecl &output : decl().outputs) {
    PlaneView view;
    if (output.output_group < 0) {
      view.physical = output_planes_.size();
      output_planes_.push_back(1);
    } else {
      const int32_t group = output.output_group;
      const auto placed = physical_of_group.find(group);
      if (placed == physical_of_group.end()) {
        view.physical = output_planes_.size();
        physical_of_group.emplace(group, view.physical);
        output_planes_.push_back(0);
      } else {
        view.physical = placed->second;
      }
      view.plane = members_of_group[group]++;
    }
    views_.push_back(view);
  }
  for (size_t i = 0; i < decl().outputs.size(); ++i) {
    if (decl().outputs[i].output_group >= 0) {
      const int32_t total = members_of_group[decl().outputs[i].output_group];
      views_[i].planes = total;
      output_planes_[views_[i].physical] = total;
    }
  }
  GraphBuildPlan &build = mutable_plan();
  build.gears[0].output_consumes.clear();
  for (size_t i = 0; i < decl().outputs.size(); ++i) {
    // The first plane of a packed output declares the physical output.
    if (decl().outputs[i].output_group < 0 || views_[i].plane == 0) {
      build.gears[0].output_consumes.push_back(decl().outputs[i].consume);
    }
  }
  build.stale_outputs = {views_[first_feature].physical};
  return MSLLM_SUCCESS;
}

MSLlmStatus VisionGraphNode::OnBuild() {
  const ExecutorBuffer pixels = ConstInput(pixel_slot_);
  if (pixels.data == nullptr || pixels.attr.bytes != pixel_bytes_) {
    GraphLogError() << "graph '" << decl().id << "': pixel input holds " << pixels.attr.bytes << " bytes, declared "
                    << pixel_bytes_;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  pixel_ptr_ = pixels.data;
  const GearDesc &gear = plan().gears[0];
  const size_t rows = static_cast<size_t>(rows_per_image());
  // gear.output_consumes is the physical order here: a packed group output
  // holds planes * rows rows, a plain one rows.
  for (size_t i = 0; i < gear.output_consumes.size(); ++i) {
    const ExecutorBuffer out = OutputBuffer(0, i);
    if (out.data == nullptr) {
      GraphLogError() << "graph '" << decl().id << "': output " << i << " has no buffer";
      return MSLLM_ERROR_MODEL_LOAD;
    }
    if (gear.output_consumes[i] != Consume::kFeature) {
      continue;
    }
    const int64_t planes = output_planes_[i];
    if (planes <= 0 || out.attr.ElementCount() % (rows * static_cast<size_t>(planes)) != 0) {
      GraphLogError() << "graph '" << decl().id << "': feature output " << i << " has " << out.attr.ElementCount()
                      << " elements, not " << planes << " planes of " << rows << " rows";
      return MSLLM_ERROR_INVALID_ARGS;
    }
  }
  return MSLLM_SUCCESS;
}

ExecutorBuffer VisionGraphNode::ViewOf(const ExecutorBuffer &out, const PlaneView &view) const {
  if (out.data == nullptr || view.planes <= 1 || out.attr.bytes % static_cast<size_t>(view.planes) != 0) {
    return ExecutorBuffer{};
  }
  const size_t plane_bytes = out.attr.bytes / static_cast<size_t>(view.planes);
  ExecutorBuffer plane = out;
  if (plane.attr.shape.size() > 1 && plane.attr.shape[0] == view.planes) {
    plane.attr.shape.erase(plane.attr.shape.begin());
  } else {
    plane.attr.shape.assign(1, static_cast<int64_t>(plane_bytes / sizeof(uint16_t)));
  }
  plane.attr.bytes = plane_bytes;
  plane.data = static_cast<uint8_t *>(out.data) + static_cast<size_t>(view.plane) * plane_bytes;
  return plane;
}

ExecutorBuffer VisionGraphNode::OutputView(size_t gear, size_t index) const {
  if (index >= views_.size()) {
    return ExecutorBuffer{};
  }
  const PlaneView &view = views_[index];
  if (view.plane == 0 && view.planes == 1) {
    return OutputBuffer(gear, view.physical);
  }
  return ViewOf(OutputBuffer(gear, view.physical), view);
}

const ImageDecl *VisionGraphNode::ImageInput() const {
  const auto &inputs = decl().inputs;
  const auto it = std::find_if(inputs.begin(), inputs.end(), [](const TensorDecl &input) { return input.has_image; });
  return it == inputs.end() ? nullptr : &it->image;
}

MSLlmStatus VisionGraphNode::OnPrepareInput(PipelineContext *ctx, size_t gear) {
  (void)gear;
  if (ctx->request->image_count == 0 || ctx->image_index >= ctx->request->image_count) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  const PipelineImage &image = ctx->request->images[ctx->image_index];
  if (image.data == nullptr || image.size != pixel_bytes_) {
    GraphLogError() << "graph '" << decl().id << "': image " << ctx->image_index << " has " << image.size
                    << " bytes of pixels, expected " << pixel_bytes_;
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return memcpy_s(pixel_ptr_, pixel_bytes_, image.data, pixel_bytes_) == EOK ? MSLLM_SUCCESS : MSLLM_ERROR_INTERNAL;
}

}  // namespace mslite_llm
