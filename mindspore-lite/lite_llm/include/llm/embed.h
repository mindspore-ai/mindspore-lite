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
/**
 * @file embed.h
 * @brief Experimental embedding interfaces and types.
 * @warning All interfaces and types declared in this header are experimental
 * and may change or be removed without notice. Source and ABI compatibility
 * are not guaranteed.
 */
#ifndef MSLLM_EMBED_H
#define MSLLM_EMBED_H

#include "llm/llm_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MSLLMEmbedder *MSLLMEmbedderHandle;

/** Ordered raw text or encoded image content. Caller owns referenced data. */
typedef enum {
  MSLLM_CONTENT_TEXT = 0,
  MSLLM_CONTENT_IMAGE = 1,
} MSLLMContentType;

typedef struct {
  const void *data;
  size_t size; /* Encoded byte count, not raw pixels. */
} MSLLMImageBytes;

typedef struct {
  MSLLMContentType type;
  union {
    const char *text; /* UTF-8, NUL-terminated. */
    MSLLMImageBytes image;
  } value;
} MSLLMContent;

/** One ordered sample produces one vector. Keep data valid until Embed returns. */
typedef struct {
  const MSLLMContent *items;
  size_t count;
  const char *instruction; /* NULL = package default; blank is invalid. */
} MSLLMEmbedInput;

/** Initialize ALL fields before Set, preferably using successful GetEmbedConfig.
 * Uninitialized fields are caller errors; an error code is not guaranteed. */
typedef struct {
  bool normalize_embeddings;
  int32_t truncate_dim; /* 0 = full dimension; truncate before normalization. */
} MSLLMEmbedConfig;

/** Create an embedding instance with normalize=true and truncate_dim=0. */
MSLLM_API MSLLMEmbedderHandle MSLLMCreateEmbedder(void);
/** Release resources and clear the handle on success.
 *
 * Returns kMSLLM_ERROR_BUSY without changing the handle while embedding is
 * in flight or another operation holds the engine lock. Wait for the operation
 * to return before retrying destruction.
 * Stop new calls before starting destruction. The caller must synchronize all
 * other uses of the instance, including calls through handle copies.
 */
MSLLM_API MSLLMStatus MSLLMDestroyEmbedder(MSLLMEmbedderHandle *embedder);
/** Build exactly once, accepting only embedding packages. Generation packages
 * and invalid model files return MODEL_LOAD; missing paths return INVALID_ARGS. */
MSLLM_API MSLLMStatus MSLLMBuildEmbedder(MSLLMEmbedderHandle embedder, const char *model_path);
/** Replace complete config before or after Build. Invalid config preserves the
 * previous value. BUSY during Embed. Every field must be initialized. */
MSLLM_API MSLLMStatus MSLLMSetEmbedConfig(MSLLMEmbedderHandle embedder, const MSLLMEmbedConfig config);
/** Copy config, including during Embed. */
MSLLM_API MSLLMStatus MSLLMGetEmbedConfig(MSLLMEmbedderHandle embedder, MSLLMEmbedConfig *config);

/** Synchronously encode ordered raw text/image samples to tight fp32 [count,dim].
 * Images are encoded bytes. Caller owns all buffers through return. One config
 * snapshot applies to all samples. output_capacity counts floats, not bytes.
 * NULL output with zero capacity queries dimension without reading inputs.
 * Query requires positive input_count and non-NULL embedding_dim; BUSY applies.
 * Validate config/count/size before writing embedding_dim. Then report effective
 * dimension even on capacity/sample failure. Non-NULL output requires non-NULL
 * inputs, checked before reporting insufficient capacity. Capacity is checked
 * before reading samples. All samples are validated before executing any sample.
 * Invalid encoded images return INVALID_ARGS. Parameter/capacity errors leave
 * output untouched; execution errors invalidate the whole result.
 * Extra output capacity is not written.
 */
MSLLM_API MSLLMStatus MSLLMEmbed(MSLLMEmbedderHandle embedder, const MSLLMEmbedInput *inputs, size_t input_count,
                                 float *output_embeddings, size_t output_capacity, int *embedding_dim);

/** CPU cosine matrix [count1,count2]. Capacity counts floats. Zero vectors score 0.
 * Requires non-NULL pointers, positive counts/dim and representable byte sizes.
 * Unrepresentable matrix byte sizes return BUFFER_TOO_SMALL.
 * Capacity is checked before reading arrays; output must not overlap inputs.
 * Input arrays may alias each other and must contain finite components. */
MSLLM_API MSLLMStatus MSLLMCosineSimilarity(const float *embeddings1, size_t count1, const float *embeddings2,
                                            size_t count2, int embedding_dim, float *output_scores,
                                            size_t output_capacity);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // MSLLM_EMBED_H
