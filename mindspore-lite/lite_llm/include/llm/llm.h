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
 * @file llm.h
 * @brief Public C API for MindSpore Lite LLM text generation.
 */

#ifndef MSLLM_H
#define MSLLM_H

#include "llm/llm_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Create an empty LLM model handle.
 *
 * @return LLM model handle, or NULL on allocation failure.
 */
MSLLM_API MSLLMModelHandle MSLLMCreateModel(void);

/**
 * @brief Destroy the LLM model handle and release all resources.
 *
 * Returns kMSLLM_ERROR_BUSY while generation is in-flight or another operation
 * holds the model lock. To stop generation, call MSLLMAbort, wait for the
 * generation call to return, then retry destruction. For other operations,
 * wait for them to return before retrying.
 * Stop new calls before starting destruction. The caller must synchronize all
 * other uses of the handle, including calls that do not take the model lock,
 * and must not use the handle after successful destruction.
 *
 * @param llm_model Pointer to the LLM model handle. The handle is set to NULL
 *        after successful destruction.
 * @return kMSLLM_SUCCESS, kMSLLM_ERROR_BUSY, or kMSLLM_ERROR_INVALID_ARGS.
 */
MSLLM_API MSLLMStatus MSLLMDestroyModel(MSLLMModelHandle *llm_model);

/**
 * @brief Load and build the LLM model from an .msl package.
 *
 * Accepts generation-task packages only; embedding packages return NOT_SUPPORTED.
 * Loads the model graph, tokenizer, sampler config, and chat template from
 * the given .msl package. Must be called exactly once, after Create and
 * before any Generate call: re-building in READY returns
 * kMSLLM_ERROR_NOT_SUPPORTED, and building while generating returns
 * kMSLLM_ERROR_BUSY.
 *
 * @param llm_model LLM model handle.
 * @param model_path Path to the .msl model package. A LoRA-graph base is
 *        accepted here: the runtime binds lora_weights to all zeros until
 *        MSLLMSetLora. A package with package.kind=lora is rejected.
 * @return kMSLLM_SUCCESS on success, kMSLLM_ERROR_INVALID_ARGS if llm_model
 *         or model_path is NULL, or if model_path is empty or does not exist;
 *         kMSLLM_ERROR_MODEL_LOAD if an existing package cannot be loaded, or
 *         another error code.
 */
MSLLM_API MSLLMStatus MSLLMBuildModel(MSLLMModelHandle llm_model, const char *model_path);

/**
 * @brief Bind a LoRA adapter .msl onto a built LoRA-graph base model.
 *
 * The handle must already have been built with MSLLMBuildModel from a base
 * package that contains the LoRA graph (input name lora_weights) and the
 * shared layout identity. Build binds that input to all zeros, so Generate
 * is allowed before the first Set (base model only). A later Set fully
 * replaces any previously bound adapter. The path must be a regular .msl
 * file (a directory or empty/missing path is kMSLLM_ERROR_INVALID_ARGS).
 *
 * Set, Reset, and Generate on the same handle are mutually exclusive via a
 * non-blocking try-lock; a collision returns kMSLLM_ERROR_BUSY without
 * queuing. A successful Set invalidates KVCache from the previous weights.
 * Parameter and package validation failures and BUSY leave the binding and
 * KVCache unchanged. A backend binding or KVCache cleanup failure may leave
 * partial changes. Generate and Set are then unavailable until MSLLMResetLora
 * succeeds; alternatively destroy the handle. No automatic rollback is attempted.
 *
 * @param llm_model Built generation-model handle.
 * @param lora_msl_path Path to a LoRA .msl (package.kind=lora, container 2,
 *        format 1.1) whose lora_id matches the base.
 * @return kMSLLM_SUCCESS, kMSLLM_ERROR_INVALID_ARGS, kMSLLM_ERROR_MODEL_LOAD,
 *         kMSLLM_ERROR_MISMATCHED_LORA, kMSLLM_ERROR_NOT_SUPPORTED,
 *         kMSLLM_ERROR_BUSY, kMSLLM_ERROR_IO, kMSLLM_ERROR_OOM, or
 *         kMSLLM_ERROR_INTERNAL.
 */
MSLLM_API MSLLMStatus MSLLMSetLora(MSLLMModelHandle llm_model, const char *lora_msl_path);

/**
 * @brief Restore the built LoRA-graph base to all-zero adapter weights.
 *
 * Idempotent: Reset on an already-cleared handle returns kMSLLM_SUCCESS.
 * After a backend failure, Reset writes zero weights and clears KVCache even
 * when no adapter was previously bound. If either step fails, retry Reset or
 * destroy the handle. Only a successful Reset permits Generate and Set again.
 * Mutual exclusion and BUSY follow MSLLMSetLora.
 *
 * @param llm_model Built generation-model handle.
 * @return kMSLLM_SUCCESS, kMSLLM_ERROR_INVALID_ARGS,
 *         kMSLLM_ERROR_NOT_SUPPORTED, kMSLLM_ERROR_BUSY, kMSLLM_ERROR_OOM, or
 *         kMSLLM_ERROR_INTERNAL.
 */
MSLLM_API MSLLMStatus MSLLMResetLora(MSLLMModelHandle llm_model);

/**
 * @brief Set the generation configuration.
 *
 * Unspecified fields keep the model's built-in defaults. Boundary validation:
 * max_new_tokens < 0, temperature outside [0, 2], top_k < 0, or top_p outside
 * [0, 1] returns kMSLLM_ERROR_INVALID_ARGS and preserves the previous config.
 * Returns kMSLLM_ERROR_BUSY while a generation is in-flight on this model.
 *
 * @param llm_model LLM model handle.
 * @param config Generation configuration (struct, not JSON).
 * @return kMSLLM_SUCCESS or error code.
 */
MSLLM_API MSLLMStatus MSLLMSetGenerationConfig(MSLLMModelHandle llm_model, const MSLLMGenerationConfig config);

/**
 * @brief Get the current generation configuration.
 *
 * @param llm_model LLM model handle.
 * @param config [out] Receives the current generation config (a copy).
 * @return kMSLLM_SUCCESS on success, kMSLLM_ERROR_INVALID_ARGS if
 *         llm_model or config is NULL.
 */
MSLLM_API MSLLMStatus MSLLMGetGenerationConfig(MSLLMModelHandle llm_model, MSLLMGenerationConfig *config);

/**
 * @brief Render a full prompt from role/content messages using the model's
 *        chat template (loaded from the model package).
 *
 * Pure text rendering: no tokenization is involved.
 *
 * @param llm_model LLM model handle.
 * @param messages Array of role/content messages (e.g. full multi-turn history).
 * @param num_messages Number of messages.
 * @param generated_prompt Caller-provided output buffer for the rendered text.
 * @param prompt_size Size of generated_prompt in bytes.
 * @return kMSLLM_SUCCESS on success, kMSLLM_ERROR_BUFFER_TOO_SMALL if the
 *         buffer is insufficient, kMSLLM_ERROR_NOT_SUPPORTED if the tokenizer
 *         is not initialized (e.g. before MSLLMBuildModel),
 *         kMSLLM_ERROR_MODEL_LOAD if the package has
 *         no chat template (runtime ships no builtin renderer),
 *         kMSLLM_ERROR_INVALID_ARGS if a message has an invalid role or NULL content, or
 *         another error code.
 *
 * Whether the trailing generation prompt (assistant-start marker) is appended
 * is controlled by MSLLMGenerationConfig::add_generation_prompt (default false).
 */
MSLLM_API MSLLMStatus MSLLMApplyChatTemplate(MSLLMModelHandle llm_model, const MSLLMChatMessage *messages,
                                             int num_messages, char *generated_prompt, int prompt_size);

/**
 * @brief Generate text from a prompt, blocking until finished.
 *
 * Writes the complete generated text into the caller-provided buffer.
 * Returns kMSLLM_ERROR_BUFFER_TOO_SMALL if the buffer is too small;
 * retry with a larger buffer (full re-generation).
 *
 * If MSLLMAbort stops the generation, returns kMSLLM_ERROR_ABORTED and
 * writes the text generated so far, or an empty string if none was generated.
 * The same buffer size requirement applies to partial text.
 *
 * @param llm_model LLM model handle.
 * @param prompt Input prompt text. Must not be null.
 * @param generated_text Caller-provided output buffer.
 * @param text_size Size of generated_text in bytes.
 * @return kMSLLM_SUCCESS or error code.
 */
MSLLM_API MSLLMStatus MSLLMGenerate(MSLLMModelHandle llm_model, const char *prompt, char *generated_text,
                                    int text_size);

/**
 * @brief Generate text streamly: one callback invocation per token.
 *
 * BLOCKS until generation completes. The decode loop runs on the calling
 * thread; the callback is invoked on that same thread. The function returns
 * once the last token is produced — return means completion.
 *
 * Call this from a Task/Worker on UI platforms to avoid blocking the UI.
 *
 * @param llm_model LLM model handle.
 * @param prompt Input prompt text. Must not be null.
 * @param callback Called once per generated token, and once at the end
 *        (token=NULL) with the terminal reason.
 * @param user_data Opaque pointer passed through to the callback.
 * @return kMSLLM_SUCCESS on success, or error code. Generation end
 *         reasons are reported via the callback.
 */
MSLLM_API MSLLMStatus MSLLMStreamGenerate(MSLLMModelHandle llm_model, const char *prompt, MSLLMStreamCallback callback,
                                          void *user_data);

/**
 * @brief Request early termination of an in-progress generation.
 *
 * Applies to MSLLMGenerate and MSLLMStreamGenerate. Returns kMSLLM_SUCCESS
 * even when no generation is in progress. If the generation observed by
 * this call ends before the cancellation request is applied, the request
 * has no effect. The generation loop checks for cancellation before prefill
 * and after processing each generated token. A backend call already in
 * progress runs to completion.
 * Safe to call from any thread (except from inside the streaming callback
 * itself — calling back into any MSLLM* API there is undefined, see
 * MSLLMStreamCallback). Returns without waiting for generation to finish.
 *
 * When cancellation takes effect, MSLLMGenerate returns
 * kMSLLM_ERROR_ABORTED if the partial text fits. MSLLMStreamGenerate
 * returns kMSLLM_SUCCESS after a final callback with kMSLLM_STOPPED_BY_USER.
 *
 * @param llm_model LLM model handle.
 * @return kMSLLM_SUCCESS.
 */
MSLLM_API MSLLMStatus MSLLMAbort(MSLLMModelHandle llm_model);

#ifdef __cplusplus
}
#endif

#endif  // MSLLM_H
