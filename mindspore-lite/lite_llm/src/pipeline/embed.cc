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
#include "llm/embed.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "graph/graph_node_log.h"
#include "pipeline/embed_pixels.h"
#include "pipeline/engine_internal.h"

namespace mslite_llm {
namespace pipeline {
namespace {

struct EmbedderState : InternalEngine {
  EmbedderState() : InternalEngine(EngineTask::kEmbedding) {}
  MSLLMEmbedConfig embed_config{true, 0};
};

EmbedderState *GetEmbedder(MSLLMEmbedderHandle handle) {
  // Both opaque engine handles carry the base pointer, so check the task before downcasting.
  auto *engine = reinterpret_cast<InternalEngine *>(handle);
  if (engine == nullptr || engine->task != EngineTask::kEmbedding) {
    return nullptr;
  }
  return static_cast<EmbedderState *>(engine);
}
}  // namespace

extern "C" MSLLMEmbedderHandle MSLLMCreateEmbedder(void) {
  InternalEngine *engine = new (std::nothrow) EmbedderState();
  return reinterpret_cast<MSLLMEmbedderHandle>(engine);
}

// Pooled embedding width of the text graph output.
int32_t EmbedHiddenSize(const InternalEngine *e) { return static_cast<int32_t>(e->pipeline->hidden_size()); }

// Instruction from the entry pipeline declaration; empty if unavailable.
const std::string &EmbedInstruction(const InternalEngine *e) {
  static const std::string kEmpty;
  const mslite_llm::PipelineDecl *entry = e->pipeline != nullptr ? e->pipeline->entry() : nullptr;
  return entry != nullptr ? entry->instruction : kEmpty;
}

// Vision parameters for preprocessing, mapped live from the pipeline's
// vision graph image input and image tokens.
VisionConfig EmbedVisionConfig(const InternalEngine *e) {
  VisionConfig vision;
  const mslite_llm::ImageDecl *image = e->pipeline->image_decl();
  if (image != nullptr) {
    vision.present = true;
    vision.image_size = static_cast<int32_t>(image->height);
    vision.image_width = static_cast<int32_t>(image->width);
    vision.patch_size = static_cast<int32_t>(image->patch_size);
    vision.temporal_patch_size = static_cast<int32_t>(image->temporal_patch_size);
    vision.spatial_merge_size = static_cast<int32_t>(image->spatial_merge_size);
    vision.in_channels = static_cast<int32_t>(image->in_channels);
  }
  const mslite_llm::ImageTokens *tokens = e->pipeline->image_tokens();
  if (tokens != nullptr) {
    vision.image_token_id = tokens->image;
    vision.vision_start_token_id = tokens->vision_start;
    vision.vision_end_token_id = tokens->vision_end;
  }
  return vision;
}

extern "C" MSLLMStatus MSLLMDestroyEmbedder(MSLLMEmbedderHandle *embedder) {
  if (embedder == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  auto *engine = GetEmbedder(*embedder);
  if (engine == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }

  std::unique_lock<std::mutex> lock(engine->engine_mutex, std::try_to_lock);
  if (!lock.owns_lock() || engine->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }
  lock.unlock();

  delete engine;
  *embedder = nullptr;
  return kMSLLM_SUCCESS;
}

extern "C" MSLLMStatus MSLLMBuildEmbedder(MSLLMEmbedderHandle embedder, const char *path) {
  auto *engine = GetEmbedder(embedder);
  if (engine == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  return BuildEngine(engine, path, EngineTask::kEmbedding, &engine->embed_config.truncate_dim);
}

extern "C" MSLLMStatus MSLLMSetEmbedConfig(MSLLMEmbedderHandle embedder, const MSLLMEmbedConfig config) {
  auto *e = GetEmbedder(embedder);
  if (e == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  std::lock_guard<std::mutex> lock(e->engine_mutex);
  if (e->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }
  if (config.truncate_dim < 0 ||
      (e->state.load() == EngineState::Value::kReady && config.truncate_dim > EmbedHiddenSize(e))) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  e->embed_config = config;
  return kMSLLM_SUCCESS;
}

extern "C" MSLLMStatus MSLLMGetEmbedConfig(MSLLMEmbedderHandle embedder, MSLLMEmbedConfig *config) {
  auto *e = GetEmbedder(embedder);
  if (e == nullptr || config == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  std::lock_guard<std::mutex> lock(e->engine_mutex);
  *config = e->embed_config;
  return kMSLLM_SUCCESS;
}

// Longest sequence the text graph accepts (max_length of its mask input).
int32_t EmbedContextLimit(const InternalEngine *e) { return static_cast<int32_t>(e->pipeline->context_limit()); }

// Qwen3-VL embedding uses system + user messages and the package's tokenizer template.
struct EnvelopeResult {
  std::string wrapped;
};
MSLLMStatus ApplyEmbeddingEnvelope(InternalEngine *e, const char *instruction, const std::string &body,
                                   EnvelopeResult *out) {
  if (!e->tokenizer || !e->tokenizer->HasChatTemplate()) {
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  const char *system = instruction != nullptr ? instruction : EmbedInstruction(e).c_str();
  const std::vector<MSLlmChatMessage> messages = {
    {MSLLM_ROLE_SYSTEM, system},
    {MSLLM_ROLE_USER, body.c_str()},
  };
  out->wrapped = e->tokenizer->ApplyChatTemplate(messages, true);
  if (out->wrapped.empty()) {
    return kMSLLM_ERROR_MODEL_LOAD;
  }
  return kMSLLM_SUCCESS;
}

MSLLMStatus RunMultimodalEmbed(InternalEngine *e, const std::string &body,
                               std::vector<std::vector<uint16_t>> pixel_values, const char *instruction,
                               std::vector<float> *pooled);

// Restore kReady under the lock after the embedding task finishes.
void ReleaseEmbedState(InternalEngine *e, std::unique_lock<std::mutex> &lock) {
  lock.lock();
  e->state.store(EngineState::Value::kReady);
}

// Run the embedding pipeline once and copy the pooled vector out of the
// borrow-backed output.
MSLlmStatus RunEmbedding(InternalEngine *e, const std::vector<int32_t> &input_ids,
                         const std::vector<mslite_llm::PipelineImage> *images, std::vector<float> *pooled) {
  if (e->pipeline == nullptr || !e->pipeline->compiled() || pooled == nullptr || input_ids.empty()) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  pooled->clear();
  mslite_llm::PipelineRequest request;
  request.input_ids = input_ids.data();
  request.input_len = input_ids.size();
  if (images != nullptr) {
    request.images = images->data();
    request.image_count = images->size();
  }
  mslite_llm::PipelineOutput output;
  const MSLlmStatus status = e->pipeline->RunPrompt(request, &output);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  if (output.embedding == nullptr || output.embedding_size == 0) {
    return MSLLM_ERROR_INFERENCE;
  }
  pooled->assign(output.embedding, output.embedding + output.embedding_size);
  return MSLLM_SUCCESS;
}

// Multimodal path: re-base the caller's images onto one flat pixel buffer
// that lives on this stack frame, outliving the pipeline run.
MSLlmStatus RunMultimodalEmbedding(InternalEngine *e, const std::vector<int32_t> &input_ids,
                                   const std::vector<mslite_llm::PipelineImage> &spans,
                                   std::vector<uint16_t> pixel_values, std::vector<float> *pooled) {
  if (input_ids.empty() || spans.empty() || pixel_values.empty()) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  std::vector<mslite_llm::PipelineImage> images(spans);
  size_t offset = 0;
  for (mslite_llm::PipelineImage &image : images) {
    if (image.size % sizeof(uint16_t) != 0) {
      return MSLLM_ERROR_INVALID_ARGS;
    }
    image.data = pixel_values.data() + offset;
    offset += image.size / sizeof(uint16_t);
  }
  if (offset != pixel_values.size()) {
    return MSLLM_ERROR_INVALID_ARGS;
  }
  return RunEmbedding(e, input_ids, &images, pooled);
}

// Text-only path for one input; the caller owns engine state on every return.
MSLLMStatus RunTextEmbed(InternalEngine *e, const std::string &body, const char *instruction,
                         std::vector<float> *pooled) {
  auto fail = [](const char *msg, MSLLMStatus status) {
    GraphLogError() << msg;
    return status;
  };
  EnvelopeResult envelope;
  const MSLLMStatus env_status = ApplyEmbeddingEnvelope(e, instruction, body, &envelope);
  if (env_status != kMSLLM_SUCCESS) {
    return env_status;
  }
  std::vector<int32_t> input_ids = e->tokenizer->Encode(envelope.wrapped);
  if (input_ids.empty()) {
    return fail("empty token sequence", kMSLLM_ERROR_INVALID_ARGS);
  }
  const int32_t limit = EmbedContextLimit(e);
  if (limit > 0 && input_ids.size() > static_cast<size_t>(limit)) {
    return kMSLLM_ERROR_CONTEXT_OVERFLOW;
  }
  const auto status = RunEmbedding(e, input_ids, nullptr, pooled);
  if (status != MSLLM_SUCCESS) {
    return fail("backend embed failed", ToPublicStatus(status));
  }
  if (pooled->empty()) {
    return fail("backend returned an empty embedding", kMSLLM_ERROR_INFERENCE);
  }
  return kMSLLM_SUCCESS;
}

// Qwen3-VL special-token wire format. The marker strings are a stable
// tokenizer convention; the corresponding token ids come from the package
// manifest (pipeline.image_tokens and the vision graph's image input).
enum class VisionMarker { kStart, kEnd, kImagePad, kCount };

constexpr const char *kVisionStartToken = "<|vision_start|>";
constexpr const char *kVisionEndToken = "<|vision_end|>";
constexpr const char *kImagePadToken = "<|image_pad|>";

static bool FitsFloatMatrix(size_t rows, size_t cols) {
  return cols > 0 && rows <= std::numeric_limits<size_t>::max() / sizeof(float) / cols;
}

static bool ReadInstructionCodepoint(const char **cursor, uint32_t *value) {
  constexpr int kUtf8TwoByteTrailing = 1;
  constexpr int kUtf8ThreeByteTrailing = 2;
  constexpr int kUtf8FourByteTrailing = 3;
  constexpr int kUtf8PayloadBits = 6;
  const auto *p = *cursor;
  uint32_t cp = static_cast<unsigned char>(*p++);
  int trailing = 0;
  uint32_t minimum = 0;
  if (cp >= 0xc2 && cp <= 0xdf) {
    trailing = kUtf8TwoByteTrailing;
    minimum = 0x80;
    cp &= 0x1f;
  } else if (cp >= 0xe0 && cp <= 0xef) {
    trailing = kUtf8ThreeByteTrailing;
    minimum = 0x800;
    cp &= 0x0f;
  } else if (cp >= 0xf0 && cp <= 0xf4) {
    trailing = kUtf8FourByteTrailing;
    minimum = 0x10000;
    cp &= 0x07;
  } else if (cp >= 0x80) {
    return false;
  }
  for (int i = 0; i < trailing; ++i) {
    if ((static_cast<unsigned char>(*p) & 0xc0) != 0x80) {
      return false;
    }
    cp = (cp << kUtf8PayloadBits) | (static_cast<unsigned char>(*p++) & 0x3f);
  }
  if (cp < minimum || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) {
    return false;
  }
  *cursor = p;
  *value = cp;
  return true;
}

static bool ValidInstruction(const char *text) {
  if (text == nullptr) {
    return true;
  }
  bool nonblank = false;
  const auto *p = text;
  while (*p) {
    uint32_t cp = 0;
    if (!ReadInstructionCodepoint(&p, &cp)) {
      return false;
    }
    const bool whitespace = (cp >= 9 && cp <= 13) || cp == 0x20 || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
                            (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f ||
                            cp == 0x205f || cp == 0x3000;
    nonblank = nonblank || !whitespace;
  }
  return nonblank;
}

static MSLLMStatus ValidateEmbedItem(const InternalEngine *engine, const MSLLMContent &item, bool *nonempty) {
  if (item.type == MSLLM_CONTENT_TEXT) {
    if (item.value.text == nullptr) {
      return kMSLLM_ERROR_INVALID_ARGS;
    }
    *nonempty = *nonempty || item.value.text[0] != 0;
    return kMSLLM_SUCCESS;
  }
  if (item.type != MSLLM_CONTENT_IMAGE || item.value.image.data == nullptr || item.value.image.size == 0) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (!engine->pipeline->has_vision() || EmbedVisionConfig(engine).ImageTokenCount() <= 0) {
    return kMSLLM_ERROR_NOT_SUPPORTED;
  }
  *nonempty = true;
  return kMSLLM_SUCCESS;
}

static MSLLMStatus ValidateEmbedInputs(const InternalEngine *e, const MSLLMEmbedInput *inputs, size_t count) {
  if (inputs == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  for (size_t i = 0; i < count; ++i) {
    const auto &input = inputs[i];
    if (input.items == nullptr || input.count == 0 || !ValidInstruction(input.instruction)) {
      return kMSLLM_ERROR_INVALID_ARGS;
    }
    bool nonempty = false;
    for (size_t j = 0; j < input.count; ++j) {
      const auto status = ValidateEmbedItem(e, input.items[j], &nonempty);
      if (status != kMSLLM_SUCCESS) {
        return status;
      }
    }
    if (!nonempty) {
      return kMSLLM_ERROR_INVALID_ARGS;
    }
  }
  return kMSLLM_SUCCESS;
}

void AssembleEmbedContent(const MSLLMEmbedInput &input, std::string *body, std::vector<MSLLMImageBytes> *images) {
  const std::string image_block = std::string(kVisionStartToken) + kImagePadToken + kVisionEndToken;
  for (size_t i = 0; i < input.count; ++i) {
    const MSLLMContent &item = input.items[i];
    if (item.type == MSLLM_CONTENT_TEXT) {
      *body += item.value.text;
    } else {
      images->push_back(item.value.image);
      *body += image_block;
    }
  }
}

MSLLMStatus EvaluateEmbedSample(InternalEngine *e, const MSLLMEmbedInput &input, std::vector<float> *pooled) {
  std::string body;
  std::vector<MSLLMImageBytes> images;
  AssembleEmbedContent(input, &body, &images);
  if (images.empty() && body.empty()) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (images.empty()) {
    return RunTextEmbed(e, body, input.instruction, pooled);
  }

  std::vector<std::vector<uint16_t>> pixels;
  const auto status = PrepareEmbedPixels(e, images, &pixels);
  if (status != kMSLLM_SUCCESS) {
    return status;
  }
  return RunMultimodalEmbed(e, body, std::move(pixels), input.instruction, pooled);
}

MSLLMStatus WriteEmbedRow(const std::vector<float> &pooled, int32_t model_dim, int32_t truncate, bool normalize,
                          float *dst) {
  const int32_t width = static_cast<int32_t>(pooled.size());
  if (truncate != 0 && (truncate < 1 || truncate > width)) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (width != model_dim) {
    return kMSLLM_ERROR_INFERENCE;
  }
  const int32_t out_dim = truncate != 0 ? truncate : width;
  double norm = 0.0;
  if (normalize) {
    double sum_sq = 0.0;
    for (int32_t i = 0; i < out_dim; ++i) {
      sum_sq += static_cast<double>(pooled[i]) * pooled[i];
    }
    norm = std::sqrt(sum_sq);
  }
  for (int32_t i = 0; i < out_dim; ++i) {
    dst[i] = norm > 0.0 ? static_cast<float>(pooled[i] / norm) : pooled[i];
  }
  return kMSLLM_SUCCESS;
}

struct EmbedBufferRequest {
  size_t input_count = 0;
  float *generated_embedding = nullptr;
  size_t output_capacity = 0;
  int *embedding_dim = nullptr;
};

static MSLLMStatus ValidateEmbedBuffer(const EmbedBufferRequest &request, int32_t model_dim, int32_t truncate,
                                       int32_t dimension) {
  const auto input_count = request.input_count;
  auto *generated_embedding = request.generated_embedding;
  const auto output_capacity = request.output_capacity;
  auto *embedding_dim = request.embedding_dim;
  if (input_count == 0 || model_dim <= 0 || truncate < 0 || truncate > model_dim ||
      !FitsFloatMatrix(input_count, dimension)) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (generated_embedding == nullptr && (output_capacity != 0 || embedding_dim == nullptr)) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (embedding_dim != nullptr) {
    *embedding_dim = dimension;
  }
  if (generated_embedding == nullptr) {
    return kMSLLM_SUCCESS;
  }
  if (output_capacity < input_count * static_cast<size_t>(dimension)) {
    return kMSLLM_ERROR_BUFFER_TOO_SMALL;
  }
  return kMSLLM_SUCCESS;
}

static MSLLMStatus RunEmbedBatch(InternalEngine *engine, const MSLLMEmbedInput *inputs,
                                 const EmbedBufferRequest &request, const MSLLMEmbedConfig &config) {
  const int32_t model_dim = EmbedHiddenSize(engine);
  const int32_t dimension = config.truncate_dim > 0 ? config.truncate_dim : model_dim;
  for (size_t row = 0; row < request.input_count; ++row) {
    std::vector<float> pooled;
    const auto status = EvaluateEmbedSample(engine, inputs[row], &pooled);
    if (status != kMSLLM_SUCCESS) {
      return status;
    }
    float *destination = request.generated_embedding + row * static_cast<size_t>(dimension);
    const auto write_status =
      WriteEmbedRow(pooled, model_dim, config.truncate_dim, config.normalize_embeddings, destination);
    if (write_status != kMSLLM_SUCCESS) {
      return write_status;
    }
  }
  return kMSLLM_SUCCESS;
}

static bool IsEmbedderReady(const InternalEngine &engine) {
  return engine.state.load() == EngineState::Value::kReady && engine.pipeline && engine.tokenizer;
}

static MSLLMStatus ExecuteEmbedBatch(InternalEngine *engine, const MSLLMEmbedInput *inputs,
                                     const EmbedBufferRequest &request, const MSLLMEmbedConfig &config,
                                     std::unique_lock<std::mutex> &lock) {
  engine->state.store(EngineState::Value::kGenerating);
  lock.unlock();
  MSLLMStatus status;
  try {
    status = RunEmbedBatch(engine, inputs, request, config);
  } catch (const std::bad_alloc &) {
    status = kMSLLM_ERROR_OOM;
  } catch (const std::length_error &) {
    status = kMSLLM_ERROR_INVALID_ARGS;
  }
  ReleaseEmbedState(engine, lock);
  return status;
}

static MSLLMStatus Embed(EmbedderState *engine, const MSLLMEmbedInput *inputs, const EmbedBufferRequest &request) {
  if (engine == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  std::unique_lock<std::mutex> lock(engine->engine_mutex);
  if (engine->state.load() == EngineState::Value::kGenerating) {
    return kMSLLM_ERROR_BUSY;
  }
  if (!IsEmbedderReady(*engine)) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  const auto config = engine->embed_config;
  const int32_t model_dim = EmbedHiddenSize(engine);
  const int32_t truncate = config.truncate_dim;
  const int32_t dimension = truncate > 0 ? truncate : model_dim;
  const auto buffer_status = ValidateEmbedBuffer(request, model_dim, truncate, dimension);
  if (request.generated_embedding != nullptr && inputs == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (buffer_status != kMSLLM_SUCCESS || request.generated_embedding == nullptr) {
    return buffer_status;
  }
  const auto validation = ValidateEmbedInputs(engine, inputs, request.input_count);
  if (validation != kMSLLM_SUCCESS) {
    return validation;
  }
  const auto status = ExecuteEmbedBatch(engine, inputs, request, config, lock);
  if (status == kMSLLM_SUCCESS && request.embedding_dim != nullptr) {
    *request.embedding_dim = dimension;
  }
  return status;
}

extern "C" MSLLMStatus MSLLMEmbed(MSLLMEmbedderHandle embedder, const MSLLMEmbedInput *inputs, size_t input_count,
                                  float *generated_embedding, size_t output_capacity, int *embedding_dim) {
  const EmbedBufferRequest request{input_count, generated_embedding, output_capacity, embedding_dim};
  return Embed(GetEmbedder(embedder), inputs, request);
}

static std::vector<double> SquaredRowNorms(const float *embeddings, size_t count, int dimension) {
  std::vector<double> norms(count, 0.0);
  for (size_t row = 0; row < count; ++row) {
    for (int column = 0; column < dimension; ++column) {
      const double value = embeddings[row * static_cast<size_t>(dimension) + column];
      norms[row] += value * value;
    }
  }
  return norms;
}

struct EmbeddingMatrixView {
  const float *data = nullptr;
  size_t rows = 0;
};

static void ComputeCosineSimilarities(const EmbeddingMatrixView &left, const EmbeddingMatrixView &right, int dim,
                                      float *similarity) {
  const auto norms1 = SquaredRowNorms(left.data, left.rows, dim);
  const auto norms2 = SquaredRowNorms(right.data, right.rows, dim);
  for (size_t i = 0; i < left.rows; ++i) {
    for (size_t j = 0; j < right.rows; ++j) {
      double dot = 0.0;
      for (int k = 0; k < dim; ++k) {
        dot += static_cast<double>(left.data[i * static_cast<size_t>(dim) + k]) *
               right.data[j * static_cast<size_t>(dim) + k];
      }
      const double denom = std::sqrt(norms1[i]) * std::sqrt(norms2[j]);
      similarity[i * right.rows + j] = denom > 0.0 ? static_cast<float>(dot / denom) : 0.0f;
    }
  }
}

static bool FitsCosineMatrices(size_t left_rows, size_t right_rows, int dim) {
  return dim > 0 && FitsFloatMatrix(left_rows, dim) && FitsFloatMatrix(right_rows, dim) &&
         FitsFloatMatrix(left_rows, right_rows);
}

static MSLLMStatus CosineSimilarity(const EmbeddingMatrixView &left, const EmbeddingMatrixView &right, int dim,
                                    float *similarity, size_t output_capacity) {
  if (left.data == nullptr || right.data == nullptr || similarity == nullptr) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (left.rows == 0 || right.rows == 0 || dim <= 0) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  if (!FitsCosineMatrices(left.rows, right.rows, dim) || output_capacity < left.rows * right.rows) {
    return kMSLLM_ERROR_BUFFER_TOO_SMALL;
  }
  try {
    ComputeCosineSimilarities(left, right, dim, similarity);
  } catch (const std::bad_alloc &) {
    return kMSLLM_ERROR_OOM;
  } catch (const std::length_error &) {
    return kMSLLM_ERROR_INVALID_ARGS;
  }
  return kMSLLM_SUCCESS;
}

extern "C" MSLLMStatus MSLLMCosineSimilarity(const float *embeddings1, size_t count1, const float *embeddings2,
                                             size_t count2, int dim, float *similarity, size_t output_capacity) {
  const EmbeddingMatrixView left{embeddings1, count1};
  const EmbeddingMatrixView right{embeddings2, count2};
  return CosineSimilarity(left, right, dim, similarity, output_capacity);
}

// ── MSLLMEmbed multimodal helpers ──────────────────────────────────────────

// Tokenize a multimodal prompt: split on the special-token markers, encode
// the text pieces with the BPE tokenizer, insert the marker ids verbatim.
// Fills image_markers with the index in ids of every <|image_pad|> marker
// (ascending). Returns false when a marker is malformed (an <|image_pad|>
// not preceded by <|vision_start|>).
bool EncodeMultimodalPrompt(mslite_llm::TokenizerBase *tokenizer, const std::string &prompt,
                            const mslite_llm::VisionConfig &vision, std::vector<int32_t> *ids,
                            std::vector<int64_t> *image_markers) {
  constexpr size_t kVisionMarkerCount = static_cast<size_t>(VisionMarker::kCount);
  size_t cursor = 0;
  const std::string markers[kVisionMarkerCount] = {kVisionStartToken, kVisionEndToken, kImagePadToken};
  const int32_t marker_ids[kVisionMarkerCount] = {vision.vision_start_token_id, vision.vision_end_token_id,
                                                  vision.image_token_id};
  while (cursor < prompt.size()) {
    size_t next = std::string::npos;
    int marker = -1;
    for (size_t m = 0; m < kVisionMarkerCount; ++m) {
      const size_t pos = prompt.find(markers[m], cursor);
      if (pos != std::string::npos && (next == std::string::npos || pos < next)) {
        next = pos;
        marker = static_cast<int>(m);
      }
    }
    if (next == std::string::npos) {
      const std::string tail = prompt.substr(cursor);
      if (!tail.empty()) {
        const std::vector<int32_t> piece = tokenizer->Encode(tail);
        ids->insert(ids->end(), piece.begin(), piece.end());
      }
      break;
    }
    if (next > cursor) {
      const std::string piece = prompt.substr(cursor, next - cursor);
      const std::vector<int32_t> encoded = tokenizer->Encode(piece);
      ids->insert(ids->end(), encoded.begin(), encoded.end());
    }
    if (marker == static_cast<int>(VisionMarker::kImagePad)) {
      if (ids->empty() || ids->back() != vision.vision_start_token_id) {
        return false;  // image marker must directly follow <|vision_start|>
      }
      image_markers->push_back(static_cast<int64_t>(ids->size()));
    }
    ids->push_back(marker_ids[marker]);
    cursor = next + markers[marker].size();
  }
  return true;
}

struct ExpandedImageTokens {
  std::vector<int32_t> ids;
  std::vector<mslite_llm::PipelineImage> spans;
};

ExpandedImageTokens ExpandImageTokens(const std::vector<int32_t> &input_ids, const std::vector<int64_t> &markers,
                                      const mslite_llm::VisionConfig &vision) {
  ExpandedImageTokens expanded;
  auto *expanded_ids = &expanded.ids;
  auto *spans = &expanded.spans;
  const int32_t image_tokens = vision.ImageTokenCount();
  // Expand every marker to its image's merged-grid tokens (span each occupies).
  expanded_ids->reserve(input_ids.size() + markers.size() * static_cast<size_t>(image_tokens));
  size_t cursor = 0;
  for (const int64_t marker : markers) {
    expanded_ids->insert(expanded_ids->end(), input_ids.begin() + static_cast<std::ptrdiff_t>(cursor),
                         input_ids.begin() + marker);
    mslite_llm::PipelineImage span;
    span.token_start = static_cast<int32_t>(expanded_ids->size());
    span.token_len = image_tokens;
    spans->push_back(span);
    expanded_ids->insert(expanded_ids->end(), static_cast<size_t>(image_tokens), vision.image_token_id);
    cursor = static_cast<size_t>(marker) + 1;  // drop the single placeholder pad
  }
  expanded_ids->insert(expanded_ids->end(), input_ids.begin() + static_cast<std::ptrdiff_t>(cursor), input_ids.end());

  return expanded;
}

// Multimodal tail of MSLLMEmbed; the caller owns engine state on every return.
MSLLMStatus RunMultimodalEmbed(InternalEngine *e, const std::string &body_in,
                               std::vector<std::vector<uint16_t>> pixel_values, const char *instruction,
                               std::vector<float> *pooled) {
  const VisionConfig vision = EmbedVisionConfig(e);
  const size_t image_count = pixel_values.size();
  auto fail = [](const char *msg, MSLLMStatus status) {
    GraphLogError() << msg;
    return status;
  };

  // ── Tokenize: envelope wrap, markers verbatim ──────────────────────────
  // The content assembly has inserted one marker block per image.
  const std::string &body = body_in;
  std::vector<int32_t> input_ids;
  EnvelopeResult envelope;
  const MSLLMStatus env_status = ApplyEmbeddingEnvelope(e, instruction, body, &envelope);
  if (env_status != kMSLLM_SUCCESS) {
    return env_status;
  }
  std::vector<int64_t> markers;
  if (!EncodeMultimodalPrompt(e->tokenizer.get(), envelope.wrapped, vision, &input_ids, &markers)) {
    return fail("image marker must directly follow <|vision_start|>", kMSLLM_ERROR_INVALID_ARGS);
  }
  if (markers.size() != image_count) {
    return fail("prompt image-marker count does not match the image count", kMSLLM_ERROR_INVALID_ARGS);
  }

  auto expanded = ExpandImageTokens(input_ids, markers, vision);
  const auto &expanded_ids = expanded.ids;
  auto &spans = expanded.spans;

  // ── Context overflow: max_length of the text graph ──
  const int32_t limit = EmbedContextLimit(e);
  if (limit > 0 && expanded_ids.size() > static_cast<size_t>(limit)) {
    return kMSLLM_ERROR_CONTEXT_OVERFLOW;
  }

  // ── Run: one vision-graph run per image + text prefill with the image
  // spans injected (pixel buffers concatenated, backend slices per image) ──
  const size_t pixel_total = std::accumulate(pixel_values.begin(), pixel_values.end(), size_t{0},
                                             [](size_t total, const auto &pixels) { return total + pixels.size(); });
  std::vector<uint16_t> flat_pixels;
  flat_pixels.reserve(pixel_total);
  for (const auto &p : pixel_values) {
    flat_pixels.insert(flat_pixels.end(), p.begin(), p.end());
  }
  // One image block in the pixel buffer per span (fp16 bits of the image input).
  const size_t image_bytes = image_count == 0 ? 0 : flat_pixels.size() / image_count * sizeof(uint16_t);
  for (auto &span : spans) {
    span.size = image_bytes;
  }
  const auto status = RunMultimodalEmbedding(e, expanded_ids, spans, std::move(flat_pixels), pooled);
  if (status != MSLLM_SUCCESS) {
    return fail("backend multimodal embed failed", ToPublicStatus(status));
  }
  if (pooled->empty()) {
    return fail("backend returned an empty embedding", kMSLLM_ERROR_INFERENCE);
  }
  return kMSLLM_SUCCESS;
}

}  // namespace pipeline
}  // namespace mslite_llm
