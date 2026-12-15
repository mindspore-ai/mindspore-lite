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
#ifndef LITE_LLM_SRC_GRAPH_VISION_GRAPH_NODE_H
#define LITE_LLM_SRC_GRAPH_VISION_GRAPH_NODE_H

#include <cstddef>
#include <cstdint>

#include "graph/graph_node_base.h"

namespace mslite_llm {

/// Node of kind ``vision``: one run per image. The geometry comes from the
/// ``image`` declaration of its own pixel input; its feature outputs feed
/// ``scatter_rows`` bindings. Logic of the former DeepStackVisionEncoder.
class VisionGraphNode : public GraphNodeBase {
 public:
  // Fixed by OnInit.
  int64_t grid_height() const { return grid_h_; }  // merged rows of one image
  int64_t grid_width() const { return grid_w_; }
  int64_t rows_per_image() const { return grid_h_ * grid_w_; }  // feature rows of one image
  size_t pixel_bytes() const { return pixel_bytes_; }           // uint16 pixels of one image

  // ---- GraphNodeBase capabilities ----
  bool FeatureSource() const override { return true; }
  int64_t FeatureRows() const override { return rows_per_image(); }
  const ImageDecl *ImageInput() const override;
  int64_t GridHeight() const override { return grid_h_; }
  int64_t GridWidth() const override { return grid_w_; }

 protected:
  MSLlmStatus OnInit() override;
  MSLlmStatus OnBuild() override;
  MSLlmStatus OnPrepareInput(PipelineContext *ctx, size_t gear) override;
  ExecutorBuffer OutputView(size_t gear, size_t index) const override;

 private:
  // One declared output: a whole om output, or one plane of an om output that
  // packs a repeat group of feature outputs (TensorDecl::output_group). Fixed
  // by OnInit; the plan's output roles are compacted to the physical order.
  struct PlaneView {
    size_t physical = 0;  // executor output slot
    int32_t plane = 0;    // plane inside the packed output
    int32_t planes = 1;   // planes the packed output holds
  };
  ExecutorBuffer ViewOf(const ExecutorBuffer &out, const PlaneView &view) const;

  // OnInit steps: locate and validate the pixel input, derive the merged grid,
  // then map declared outputs onto the physical om outputs.
  MSLlmStatus ResolvePixelInput(const GearDesc &gear);
  MSLlmStatus ResolveImageGrid(const GearDesc &gear);
  MSLlmStatus PlanOutputViews(const GearDesc &gear);

  size_t pixel_slot_ = 0;
  int64_t grid_h_ = 0;
  int64_t grid_w_ = 0;
  size_t pixel_bytes_ = 0;
  void *pixel_ptr_ = nullptr;
  std::vector<PlaneView> views_;        // [declared output]
  std::vector<int32_t> output_planes_;  // planes per physical output
};

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_GRAPH_VISION_GRAPH_NODE_H
