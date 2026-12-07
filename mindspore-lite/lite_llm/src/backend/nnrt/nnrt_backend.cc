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
#include "backend/nnrt/nnrt_backend.h"

#include <algorithm>
#include <iterator>
#include <vector>

#include "backend/common/backend_factory.h"
#include "backend/nnrt/nnrt_config.h"
#include "backend/nnrt/models/single_graph_decoder.h"
#include "backend/nnrt/models/qwen3_vl_embedding_model.h"
#include "manifest/model_manifest.h"

namespace mslite {
namespace backend {
namespace nnrt {

// Helpers

static void CopyVisionConfig(const mslite_llm::ModelManifest &man, NnrtConfig *nnrt) {
  nnrt->task = man.task;
  nnrt->num_deepstack = man.architecture.num_deepstack;
  std::copy(std::begin(man.architecture.mrope_section), std::end(man.architecture.mrope_section), nnrt->mrope_section);
  nnrt->has_vision = man.litert.has_vision && !man.litert.vision_path.empty();
  nnrt->vision_image_size = man.vision.image_size;
  nnrt->vision_image_width = man.vision.image_width;
  nnrt->vision_patch_size = man.vision.patch_size;
  nnrt->vision_temporal_patch_size = man.vision.temporal_patch_size;
  nnrt->vision_spatial_merge_size = man.vision.spatial_merge_size;
  nnrt->vision_in_channels = man.vision.in_channels;
}

bool NNRTBackend::BuildNnrtConfig(const BackendConfig &config, backend::nnrt::NnrtConfig *nnrt) {
  if (config.resources == nullptr || config.manifest == nullptr) {
    return false;
  }

  const auto &res = *config.resources;
  const auto &man = *config.manifest;

  // ── Architecture (from manifest) ──────────────────────────────────────
  nnrt->num_layers = man.architecture.num_layers;
  nnrt->hidden_size = man.architecture.hidden_size;
  nnrt->num_key_value_heads = man.architecture.num_kv_heads;
  nnrt->head_dim = man.architecture.head_dim;
  nnrt->vocab_size = man.architecture.vocab_size;
  nnrt->max_position_embeddings = man.architecture.max_position_embeddings;
  CopyVisionConfig(man, nnrt);

  // ── Graph paths (from resources) ──────────────────────────────────────
  nnrt->prefill_path = res.prefill_path;
  nnrt->decode_path = res.decode_path;
  nnrt->vision_path = res.vision_path;
  nnrt->vision_weight_path = res.vision_weight_path;

  // ── Asset paths (from resources) ──────────────────────────────────────
  nnrt->embedding_path = res.embedding_path;
  nnrt->embedding_fp16_path = res.embedding_fp16_path;
  nnrt->rope_sin_path = res.rope_sin_path;
  nnrt->rope_cos_path = res.rope_cos_path;
  nnrt->attention_mask_path = res.attention_mask_path;

  // ── NNRT-specific ─────────────────────────────────────────────────────
  nnrt->device_id = static_cast<size_t>(config.npu_device_id);
  nnrt->eos_id =
    man.generation.present && !man.generation.stop_token_ids.empty() ? man.generation.stop_token_ids.front() : -1;

  // ── NPU runtime params (from manifest.npu, fixed at export) ──────────
  nnrt->max_length = man.npu.max_length;
  nnrt->chunk_size = man.npu.chunk_size;
  nnrt->embedding_format = man.npu.embedding_format;
  nnrt->architecture_name = man.architecture.name;
  nnrt->embedding_quant = man.npu.embedding_quant;
  nnrt->backend_sampling = man.npu.backend_sampling;
  nnrt->q4_0_weight_layout = man.npu.q4_0_weight_layout;
  nnrt->skip_lmhead = man.npu.skip_lmhead;
  if (man.npu.scale_gp_size > 0) {
    nnrt->scale_gp_size = man.npu.scale_gp_size;
  }

  // ── Single-file .msl container ───────────────────────────────────────
  nnrt->single_file = res.single_file;
  nnrt->package_reader = res.package_reader;
  nnrt->package_root = res.package_root;

  // ── Optional external decoder weights ────────────────────────────────
  nnrt->om_weight_dir = res.om_weight_dir;
  nnrt->has_external_weights = !man.npu.om_weight_dir.empty();

  nnrt->has_lora = config.has_lora || man.lora.present;
  nnrt->lora_weight_bytes = config.lora_weight_bytes;

  return true;
}

// Construction / Destruction

NNRTBackend::NNRTBackend() = default;
NNRTBackend::~NNRTBackend() = default;

// Unified Backend Interface

MSLlmStatus NNRTBackend::Init(const BackendConfig &config) {
  if (built_) {
    return MSLLM_SUCCESS;
  }

  backend::nnrt::NnrtConfig nnrt;
  if (!BuildNnrtConfig(config, &nnrt)) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (nnrt.has_lora && nnrt.lora_weight_bytes == 0) {
    return MSLLM_ERROR_MODEL_LOAD;
  }

  if (nnrt.task == "embedding") {
    if (nnrt.architecture_name != "qwen3_vl") {
      return MSLLM_ERROR_NOT_SUPPORTED;
    }
    vl_embedding_model_ = std::make_unique<backend::nnrt::Qwen3VlEmbeddingModel>();
    if (!vl_embedding_model_->Build(nnrt)) {
      vl_embedding_model_.reset();
      return MSLLM_ERROR_MODEL_LOAD;
    }
  } else {
    text_model_ = std::make_unique<backend::nnrt::SingleGraphDecoder>();
    if (!text_model_->Build(nnrt)) {
      text_model_.reset();
      return MSLLM_ERROR_MODEL_LOAD;
    }
  }

  built_ = true;
  return MSLLM_SUCCESS;
}

MSLlmStatus NNRTBackend::Prefill(const BackendInput &input, BackendOutput *output) {
  if (!built_ || !text_model_) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (output == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }

  std::vector<int> ids(input.input_ids.begin(), input.input_ids.end());

  // Sampling (argmax or stochastic) normally happens in Pipeline::Sampler on
  // the host over the returned logits; with an in-graph fused sampler
  // (npu.backend_sampling) Prefill fills output->next_token_id.
  output->next_token_id = -1;
  if (!text_model_->Prefill(ids, &input.sampling, output)) {
    return MSLLM_ERROR_INFERENCE;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NNRTBackend::Decode(const BackendInput &input, BackendOutput *output) {
  if (!built_ || !text_model_) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (output == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (input.input_ids.empty()) {
    return MSLLM_ERROR_INVALID_ARGS;
  }

  std::vector<int> ids = {static_cast<int>(input.input_ids.back())};
  // Sampling (argmax or stochastic) normally happens in Pipeline::Sampler on
  // the host over the returned logits; with an in-graph fused sampler
  // (npu.backend_sampling) Prefill fills output->next_token_id.
  output->next_token_id = -1;
  if (!text_model_->Decode(ids, &input.sampling, output)) {
    return MSLLM_ERROR_INFERENCE;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NNRTBackend::Reset() {
  if (!text_model_ && !vl_embedding_model_) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (text_model_ ? !text_model_->Reset() : !vl_embedding_model_->Reset()) {
    return MSLLM_ERROR_INFERENCE;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NNRTBackend::BindLoraWeights(const uint8_t *data, size_t size) {
  if (!built_ || !text_model_) {
    return MSLLM_ERROR_INTERNAL;
  }
  if (!text_model_->BindLoraWeights(data, size)) {
    return MSLLM_ERROR_INTERNAL;
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus NNRTBackend::Embed(const BackendInput &input, BackendOutput *output) {
  if (!built_ || !vl_embedding_model_) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (output == nullptr) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  std::vector<int> ids(input.input_ids.begin(), input.input_ids.end());
  if (!input.image_spans.empty()) {
    if (input.pixel_values.empty()) {
      return MSLLM_ERROR_INVALID_ARGS;
    }
    if (!vl_embedding_model_->EmbedMultimodal(ids, input.image_spans, input.pixel_values.data(),
                                              input.pixel_values.size(), &output->embedding)) {
      return MSLLM_ERROR_INFERENCE;
    }
    return MSLLM_SUCCESS;
  }
  if (!vl_embedding_model_->Embed(ids, &output->embedding)) {
    return MSLLM_ERROR_INFERENCE;
  }
  return MSLLM_SUCCESS;
}

std::unique_ptr<Backend> CreateNNRTBackend() { return std::make_unique<NNRTBackend>(); }

// Static registration: the anonymous-namespace static registers the NNRT
// creator at startup, so the engine discovers this backend without a
// hard-coded switch in the pipeline.
MSLLM_REGISTER_BACKEND(MSLLM_BACKEND_NNRT, CreateNNRTBackend);

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite
