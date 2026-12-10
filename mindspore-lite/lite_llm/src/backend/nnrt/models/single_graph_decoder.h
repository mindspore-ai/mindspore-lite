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

#ifndef MSLLM_NNRT_MODELS_SINGLE_GRAPH_DECODER_H
#define MSLLM_NNRT_MODELS_SINGLE_GRAPH_DECODER_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "backend/common/backend.h"
#include "backend/nnrt/nnrt_config.h"
#include "backend/nnrt/nnrt_embedding.h"
#include "backend/nnrt/nnrt_graph.h"
#include "backend/nnrt/nnrt_kvcache.h"
#include "backend/nnrt/nnrt_wrapper.h"
#include "manifest/msl_package_reader.h"
#include "sampler/sampler_npu.h"

namespace mslite {
namespace backend {
namespace nnrt {

struct NnrtChunkContext {
  int chunk_size = 0;
  int hidden_size = 0;
  int head_dim = 0;
  int64_t vocab_size = 0;
  size_t device_id = 0;
  const uint16_t *cos_table = nullptr;
  const uint16_t *sin_table = nullptr;
  std::function<bool(int, uint16_t *)> embedding_row;
  std::function<bool(size_t, const uint16_t *, size_t)> write_auxiliary;
};

struct NnrtChunkPlan {
  std::function<bool(int, int, std::vector<uint16_t> *, std::vector<uint16_t> *, std::vector<uint16_t> *)> prepare_rows;
  std::function<bool(int, int, std::vector<uint16_t> *)> write_auxiliary;
};

class SingleGraphDecoder {
 public:
  SingleGraphDecoder() = default;
  ~SingleGraphDecoder();

  bool Build(const NnrtConfig &config);
  // Caller must reset generation state before starting a new sequence.
  // In the pure in-graph sampling form both executions carry the sample_*
  // knob inputs, so both entry points write them from `sampling`.
  bool Prefill(const std::vector<int> &input_ids, const mslite_llm::SamplingParams *sampling,
               mslite_llm::BackendOutput *output);
  bool Decode(const std::vector<int> &input_ids, const mslite_llm::SamplingParams *sampling,
              mslite_llm::BackendOutput *output);
  bool Reset();

  /// Rewrite the shared prefill/decode lora_weights tensor in place.
  bool BindLoraWeights(const uint8_t *data, size_t size);
  NnrtChunkContext ChunkContext();
  bool EmbedWithPlan(const std::vector<int> &input_ids, const NnrtChunkPlan &plan, std::vector<float> *embedding_out);

 private:
  bool WriteDecodeInputs(int history, int last);
  void LogDecodeInputs() const;
  bool InitConfig(const NnrtConfig &config);
  void InitDeviceId();
  bool BuildModel();
  // Read an asset either from the single-file package reader (entry name) or
  // from a filesystem path, into a raw byte buffer.
  bool ReadAsset(const std::string &path_or_entry, std::vector<uint8_t> *out) const;
  // Fail-fast contract check: compare the .omc's actual I/O against the layout
  // implied by config.num_layers and the shared embedding inputs (interleaved
  // KV). Inputs are checked by name (the device preserves them); outputs by
  // count only, because the Kirin DDK renames them (enum-shape artifact) —
  // actual output names are logged for forensics.
  bool ValidateModelContract();
  // Contract-check stages: I/O count check (skipped with a warning on NNRTs
  // too old to expose counts) and output-name forensics logging.
  std::vector<std::string> BuildBaseInputNames() const;
  bool ValidateInputNames(const NNRTFunctions &api);
  bool ValidateIoCounts(const NNRTFunctions &api, size_t expected_input_count, size_t expected_output_count,
                        size_t &actual_output_count);
  void LogOutputNames(const NNRTFunctions &api, size_t expected_output_count);
  // Read the logits width from the model output desc 0 into model_vocab_
  // (fallback: config vocab_size_); sampling uses the smaller vocabulary.
  void ReadModelVocab();
  bool LoadCpuBuffers(const NnrtConfig &config);
  // Copy an fp16 bin of count elements into dst; a missing path is not an error.
  bool LoadFp16Bin(const std::string &path, const char *what, std::vector<uint16_t> *dst, size_t count) const;
  bool CreateTensors();  // prefill/decode input groups + logits output
  bool CreateEmbeddingTensors();
  bool CreateEmbeddingOutput();
  bool CreateGenerationInputs();
  void AssembleGenerationIo(std::vector<NN_Tensor *> &in, std::vector<NN_Tensor *> &out,
                            const std::vector<NN_Tensor *> &non_kv);
  NN_Tensor *CreateInputTensor(size_t index, const int32_t *shape, size_t dim_count, int32_t dtype,
                               size_t expected_bytes = 0);
  // Copy data into a tensor's buffer. Returns false on invalid arguments, when
  // the write exceeds the recorded capacity, or when the data buffer is
  // unavailable.
  bool WriteTensor(NN_Tensor *tensor, const void *data, size_t size);
  // Write the LM head shell's skip scalar (1 = skip y, 0 = compute). No-op and
  // returns true when the graph has no skip_lmhead input.
  bool WriteSkipLmhead(const std::vector<NN_Tensor *> &inputs, int32_t skip, const char *phase);
  // Publish the final ION-backed logits buffer as a step-scoped read-only view.
  bool ReadLogits(mslite_llm::BackendOutput *output) const;
  bool ValidDecodeArgs(const std::vector<int> &input_ids, const mslite_llm::BackendOutput *output) const;
  // Read the trailing token_id output tensor into output->next_token_id.
  bool ReadTokenId(mslite_llm::BackendOutput *output) const;

  bool RunChunks(const std::vector<int> &input_ids, const NnrtChunkPlan *plan);
  // Chunked pooled-output run with fresh KV state.
  bool RunEmbedChunks(const std::vector<int> &input_ids, const NnrtChunkPlan *plan, std::vector<float> *embedding_out);
  // Write one chunk's common inputs. The optional plan prepares model-specific
  // rows and auxiliary inputs; staging buffers are reused across chunks.
  bool WriteChunkInputs(int start, int valid, const std::vector<int> &input_ids, std::vector<uint16_t> *embed_buf,
                        std::vector<uint16_t> *cos_buf, std::vector<uint16_t> *sin_buf,
                        const NnrtChunkPlan *plan = nullptr);

  // model info
  int64_t vocab_size_{0};   // tokenizer/sampling vocab (NnrtConfig.vocab_size, cropped)
  int64_t model_vocab_{0};  // logits width reported by the .omc (>= vocab_size_)
  int64_t head_dim_{0};
  int64_t max_length_{0};
  int64_t chunk_size_{0};
  int64_t eos_id_{-1};
  // Absolute position of the next token to decode. Reset at prefill, then
  // advanced one per decode step (the .omc KV scatter/rope/mask offsets are
  // absolute).
  int64_t history_{0};
  bool sequence_ready_{false};
  int hidden_size_{0};
  int num_key_value_heads_{0};
  int num_layers_{0};
  size_t device_id_{0};
  size_t non_kv_inputs_{0};       // six dynamic inputs plus the shared embedding inputs
  bool has_kv_outputs_{true};     // false for operators that mutate persistent input caches
  bool skip_lmhead_{false};       // graph carries the skip_lmhead scalar
  size_t skip_idx_{0};            // its input index: 6 + embedding input count (7 for Q4_0, 8 for S16S4)
  bool backend_sampling_{false};  // fused in-graph MsSample appends token_id
  size_t sample_base_{0};         // input index of the first sample_* tensor
  size_t token_out_idx_{0};       // output index of token_id (trailing)
  NnrtEmbedding embedding_;
  bool is_embedding_{false};  // NnrtConfig.task == "embedding": pooled-hidden output, no decode gear
  std::vector<std::string> auxiliary_input_names_;
  bool has_lora_{false};
  std::vector<uint8_t> lora_weights_;

  // NNRT handles
  OH_NNExecutor *nn_executor_{nullptr};

  // CPU-side lookup buffers
  std::vector<uint16_t> sin_buffer_;             // [max_len, head_dim]
  std::vector<uint16_t> cos_buffer_;             // [max_len, head_dim]
  std::vector<uint16_t> attention_mask_buffer_;  // [max_len, max_len]

  // ION tensors — created once in Build, reused every step.
  // input index order: 0 valid_seq_len, 1 lmhead_idx, 2 rope_cos, 3 rope_sin,
  //                    4 input_embeds, 5 attn_mask, 6 embedding_weight, optional embedding_scale,
  //                    optional skip_lmhead, optional lora_weights, then K/V and sampling inputs
  //                    (pooled-output graph: auxiliary inputs follow the mask)
  std::vector<NN_Tensor *> prefill_inputs_;  // non-KV (chunk_size shape)
  std::vector<NN_Tensor *> decode_inputs_;   // non-KV (seq=1 shape)
  NN_Tensor *logits_tensor_{nullptr};        // output [1,1,1,model_vocab] fp32
  std::vector<NN_Tensor *> sample_tensors_;  // 13 static sample_* inputs (both gears)
  NN_Tensor *token_tensor_{nullptr};         // output int32[1] token_id (rank-1, matches the ONNX declaration)
  mslite_llm::SampleGraphInputs sample_inputs_;
  // Embedding task: output 0 is the pooled hidden row instead of logits.
  NN_Tensor *embedding_tensor_{nullptr};
  int64_t embedding_dim_{0};    // element count of embedding_tensor_
  int32_t embedding_dtype_{0};  // NNRT dtype code (kOhNnFloat16 expected)

  // Assembled I/O arrays (prefill_inputs + KV / decode_inputs + KV, etc.)
  std::vector<NN_Tensor *> prefill_in_;
  std::vector<NN_Tensor *> prefill_out_;
  std::vector<NN_Tensor *> decode_in_;
  std::vector<NN_Tensor *> decode_out_;

  NnrtGraph graph_;
  KVCacheManager kv_cache_manager_;  // destroyed before graph_ releases the NNRT executor
  std::string omc_path_;

  std::string om_weight_dir_;
  std::string external_weight_entry_ = "SubGraph_0.weight";
  bool has_external_weights_{false};
  std::string package_root_;

  // Single-file .msl container support. package_reader_ owns the reader so its
  // .msl mmap stays alive for the executor's lifetime (the .omc is handed to
  // NNRT via the offline-model buffer API, which may reference the region).
  std::shared_ptr<mslite_llm::MslPackageReader> package_reader_;
  bool single_file_{false};
};

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite

#endif  // MSLLM_NNRT_MODELS_SINGLE_GRAPH_DECODER_H
