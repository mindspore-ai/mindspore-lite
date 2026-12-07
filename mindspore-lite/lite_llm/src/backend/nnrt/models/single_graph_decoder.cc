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

#include "backend/nnrt/models/single_graph_decoder.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>

#include "backend/common/backend.h"
#include "backend/nnrt/nnrt_config.h"
#include "backend/nnrt/nnrt_log.h"
#include "backend/nnrt/nnrt_wrapper.h"

#include "include/securec.h"
#include "manifest/model_manifest.h"
#include "manifest/msl_package_reader.h"
#include "backend/nnrt/nnrt_embedding.h"
namespace mslite {
namespace backend {
namespace nnrt {

SingleGraphDecoder::~SingleGraphDecoder() = default;

namespace {

// Input order: fixed inputs, optional embedding_scale, optional skip_lmhead,
// optional lora_weights, interleaved per-layer K/V caches, then sampling inputs.
constexpr size_t kIdxValidSeqLen = 0;
constexpr size_t kIdxLmhead = 1;
constexpr size_t kIdxRopeCos = 2;
constexpr size_t kIdxRopeSin = 3;
constexpr size_t kIdxInputEmbeds = 4;
constexpr size_t kIdxAttnMask = 5;
constexpr size_t kIdxEmbeddingWeight = 6;
constexpr size_t kIdxSkipLmhead = 8;

// fp16 conversion and tensor writes stay on the NNRT side of the seam.
class NnrtSamplePort : public mslite_llm::SampleTensorPort {
 public:
  NnrtSamplePort(const NnrtGraph &graph, const std::vector<NN_Tensor *> &tensors) : graph_(graph), tensors_(tensors) {}
  uint16_t Fp16Bits(float value) const override { return Fp32ToFp16Bits(value); }
  bool WriteSlot(size_t slot, const void *data, size_t bytes) override {
    return slot < tensors_.size() && graph_.WriteTensor(tensors_[slot], data, bytes);
  }

 private:
  const NnrtGraph &graph_;
  const std::vector<NN_Tensor *> &tensors_;
};

// ONNX ranks required by the on-device gear matcher.
constexpr size_t kTensorRank3 = 3;  // rope_cos/rope_sin/inputs_embeds [1, seq, *]
constexpr size_t kTensorRank4 = 4;  // attention_mask [1, 1, seq, ml] and logits [1, 1, 1, vocab]

}  // namespace

bool SingleGraphDecoder::InitConfig(const NnrtConfig &config) {
  if (config.vocab_size <= 0 || config.num_layers <= 0 || config.head_dim <= 0 || config.max_length <= 0 ||
      config.hidden_size <= 0 || config.chunk_size <= 0) {
    MS_LOG(ERROR) << "Invalid NnrtConfig";
    return false;
  }
  // Prefill copies whole chunks of [start, start+chunk_size) rows from the max_length_-row
  // rope/mask buffers, so a non-divisible max_length would read out of bounds on the last chunk.
  if (config.max_length % config.chunk_size != 0) {
    MS_LOG(ERROR) << "max_length " << config.max_length << " must be a multiple of chunk_size " << config.chunk_size;
    return false;
  }
  vocab_size_ = config.vocab_size;
  head_dim_ = config.head_dim;
  max_length_ = config.max_length;
  chunk_size_ = config.chunk_size;
  eos_id_ = config.eos_id;
  hidden_size_ = config.hidden_size;
  num_key_value_heads_ = config.num_key_value_heads;
  num_layers_ = config.num_layers;
  is_embedding_ = config.task == "embedding";
  auxiliary_input_names_ = config.auxiliary_input_names;
  has_lora_ = config.has_lora;
  lora_weights_.clear();
  if (has_lora_) {
    if (is_embedding_ || config.lora_weight_bytes == 0 ||
        config.lora_weight_bytes > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
      MS_LOG(ERROR) << "packed LoRA requires weights on the generation graph";
      return false;
    }
  }
  skip_lmhead_ = config.skip_lmhead;
  if (!embedding_.Configure(config)) {
    return false;
  }
  single_file_ = config.single_file;
  package_reader_ = config.package_reader;
  package_root_ = config.package_root;
  om_weight_dir_ = config.om_weight_dir;
  external_weight_entry_ = config.external_weight_entry.empty() ? "SubGraph_0.weight" : config.external_weight_entry;
  has_external_weights_ = config.has_external_weights;
  backend_sampling_ = config.backend_sampling;

  omc_path_ = config.prefill_path;
  if (omc_path_.empty()) {
    MS_LOG(ERROR) << "model_path empty";
    return false;
  }

  return true;
}

void SingleGraphDecoder::InitDeviceId() {
  // Preserve the default device when discovery fails or HIAI_F is unavailable.
  device_id_ = 0;
  const auto &api = NNRTWrapper::GetApi();
  if (api.NNDevice_GetAllDevicesID == nullptr || api.NNDevice_GetName == nullptr) {
    MS_LOG(ERROR) << "NNDevice_GetAllDevicesID or NNDevice_GetName is unavailable";
    return;
  }
  const size_t *device_list = nullptr;
  uint32_t device_count = 0;
  if (api.NNDevice_GetAllDevicesID(&device_list, &device_count) != 0 || device_list == nullptr || device_count == 0) {
    MS_LOG(ERROR) << "NNDevice_GetAllDevicesID failed";
    return;
  }
  MS_LOG(INFO) << "NNDevice_GetAllDevicesID returned " << device_count << " devices";
  for (uint32_t i = 0; i < device_count; ++i) {
    const size_t id = device_list[i];
    const char *name = nullptr;
    if (api.NNDevice_GetName(id, &name) == 0 && name != nullptr && std::string(name) == "HIAI_F") {
      device_id_ = id;
      MS_LOG(INFO) << "Selected device HIAI_F with ID " << device_id_;
      break;
    }
  }
}

bool SingleGraphDecoder::Build(const NnrtConfig &config) {
  auto perf_t0 = std::chrono::steady_clock::now();
  auto log_phase = [&perf_t0](const char *tag) {
    auto t1 = std::chrono::steady_clock::now();
    MS_LOG(INFO) << "[perf] " << tag << ": " << std::chrono::duration<double, std::milli>(t1 - perf_t0).count() << "ms";
    perf_t0 = t1;
  };
  if (!InitConfig(config)) {
    return false;
  }
  if (NNRTWrapper::GetInstance() == nullptr) {
    MS_LOG(ERROR) << "NNRTWrapper init failed";
    return false;
  }
  log_phase("GetInstance(dlopen)");
  InitDeviceId();

  if (!BuildModel()) {
    return false;
  }
  log_phase("BuildModel");
  if (has_lora_) {
    const auto &api = NNRTWrapper::GetApi();
    if (api.Executor_CreateInputTensorDesc == nullptr || api.TensorDesc_GetByteSize == nullptr) {
      MS_LOG(ERROR) << "NNRT cannot validate the LoRA input size";
      return false;
    }
    const size_t index = skip_idx_ + (skip_lmhead_ ? 1 : 0);
    NN_TensorDesc *desc = api.Executor_CreateInputTensorDesc(nn_executor_, index);
    if (desc == nullptr) {
      return false;
    }
    size_t graph_bytes = 0;
    const bool valid = api.TensorDesc_GetByteSize(desc, &graph_bytes) == 0 && graph_bytes == config.lora_weight_bytes;
    api.TensorDesc_Destroy(&desc);
    if (!valid) {
      MS_LOG(ERROR) << "LoRA input size does not match the compiled graph";
      return false;
    }
    lora_weights_.assign(graph_bytes, 0);
  }
  if (!LoadCpuBuffers(config)) {
    return false;
  }
  log_phase("LoadCpuBuffers");
  if (!kv_cache_manager_.Alloc(num_layers_, num_key_value_heads_, static_cast<int>(max_length_), head_dim_, device_id_,
                               nn_executor_, non_kv_inputs_)) {
    MS_LOG(ERROR) << "KV Cache allocation failed";
    return false;
  }
  log_phase("KVCacheAlloc");
  if (!CreateTensors()) {
    return false;
  }
  log_phase("CreateTensors");

  // Sampler is owned by Pipeline (see Task 5); NNRT executor only runs graphs.

  if (!kv_cache_manager_.Reset()) {
    return false;
  }
  log_phase("KVReset");
  MS_LOG(INFO) << "SingleGraphDecoder::Build succeeded";
  return true;
}

bool SingleGraphDecoder::BuildModel() {
  NnrtGraphSource source;
  source.package_reader = package_reader_;
  source.model_path = omc_path_;
  source.package_root = package_root_;
  source.weight_entry = has_external_weights_ ? external_weight_entry_ : "";
  source.weight_dir = om_weight_dir_;
  source.device_id = device_id_;
  source.extreme_performance = true;
  if (!graph_.Build(source)) {
    return false;
  }
  nn_executor_ = graph_.executor();
  if (!ValidateModelContract()) {
    return false;
  }
  // Embedding task: output 0 is the pooled hidden row, not logits — reading
  // its width as model_vocab_ would pollute the sampling vocab.
  if (!is_embedding_) {
    ReadModelVocab();
  }
  return true;
}

bool SingleGraphDecoder::ValidateModelContract() {
  const auto &api = NNRTWrapper::GetApi();
  // Expected contract, derived from config.num_layers: 7-9 non-KV inputs + interleaved
  // past_key_i/past_val_i per layer; one boundary output (logits, or token_id in the
  // sampling form — the export never leaves both as outputs), with optional cache outputs.
  // Deriving from num_layers_ (rather than a fixed model) also catches config/model mismatch.
  // Embedding task: no in-graph lm_head → no embedding_weight input; instead
  // Pooled-output graphs place their declared auxiliary inputs after the mask.
  const size_t kNonKvInputs = is_embedding_
                                ? 6 + auxiliary_input_names_.size()
                                : 6 + embedding_.InputCount() + (skip_lmhead_ ? 1 : 0) + (has_lora_ ? 1 : 0);
  non_kv_inputs_ = kNonKvInputs;
  skip_idx_ = kIdxEmbeddingWeight + embedding_.InputCount();
  const size_t kv_layers = static_cast<size_t>(num_layers_);
  constexpr size_t kKvTensorsPerLayer = 2;  // past_key_i + past_val_i per layer
  const size_t sample_inputs = backend_sampling_ ? mslite_llm::kSampleSlotCount : 0;
  const size_t expected_input_count = kNonKvInputs + kKvTensorsPerLayer * kv_layers + sample_inputs;
  // token_id replaces logits as the boundary output in the sampling form.
  size_t expected_output_count = 1 + kKvTensorsPerLayer * kv_layers;
  size_t actual_output_count = expected_output_count;
  sample_base_ = kNonKvInputs + kKvTensorsPerLayer * kv_layers;
  token_out_idx_ = 0;
  has_kv_outputs_ = true;

  if (!ValidateIoCounts(api, expected_input_count, expected_output_count, actual_output_count)) {
    return false;
  }
  if (backend_sampling_) {
    // token_id is always the trailing boundary output.
    token_out_idx_ = actual_output_count - 1;
  }

  if (api.Executor_CreateInputTensorDesc == nullptr || api.TensorDesc_GetName == nullptr ||
      api.TensorDesc_Destroy == nullptr || (!has_lora_ && api.Executor_CreateOutputTensorDesc == nullptr)) {
    if (has_lora_) {
      MS_LOG(ERROR) << "NNRT cannot validate the LoRA input name";
      return false;
    }
    MS_LOG(WARNING) << "NNRT does not expose tensor names; name contract check not performed";
    return true;
  }
  if (!ValidateInputNames(api)) {
    return false;
  }
  if (api.Executor_CreateOutputTensorDesc != nullptr) {
    LogOutputNames(api, actual_output_count);
  }
  MS_LOG(INFO) << "Model contract check passed (" << expected_input_count << " inputs / " << actual_output_count
               << " outputs, interleaved KV)";
  return true;
}

std::vector<std::string> SingleGraphDecoder::BuildBaseInputNames() const {
  static const char *kBaseNames[9] = {"valid_seq_len",    "lmhead_idx",      "rope_cos",
                                      "rope_sin",         "inputs_embeds",   "attention_mask",
                                      "embedding_weight", "embedding_scale", "skip_lmhead"};
  std::vector<std::string> names(kBaseNames,
                                 kBaseNames + (is_embedding_ ? kIdxEmbeddingWeight : kIdxEmbeddingWeight + 1));
  if (!is_embedding_) {
    if (embedding_.InputCount() > 1) {
      names.push_back(kBaseNames[kIdxEmbeddingWeight + 1]);  // embedding_scale exists only for S16S4
    }
    if (skip_lmhead_) {
      names.push_back(kBaseNames[kIdxSkipLmhead]);
    }
    if (has_lora_) {
      names.emplace_back("lora_weights");
    }
  }
  names.insert(names.end(), auxiliary_input_names_.begin(), auxiliary_input_names_.end());
  return names;
}

bool SingleGraphDecoder::ValidateInputNames(const NNRTFunctions &api) {
  constexpr size_t kKvTensorsPerLayer = 2;
  auto check_name = [&api](NN_TensorDesc *desc, const std::string &expected, const char *io, size_t index) {
    const char *name = nullptr;
    bool ok = desc != nullptr && api.TensorDesc_GetName(desc, &name) == 0 && name != nullptr && expected == name;
    if (!ok) {
      MS_LOG(ERROR) << "Contract check failed: " << io << " " << index << " name \""
                    << (name != nullptr ? name : "<null>") << "\" != expected \"" << expected << "\"";
    }
    if (desc != nullptr) {
      api.TensorDesc_Destroy(&desc);
    }
    return ok;
  };
  // Inputs keep their semantic names on device, so they are checked by name.
  // Embedding task: no in-graph lm_head → no embedding_weight input; instead
  // Auxiliary input names are supplied by the embedding model.
  const std::vector<std::string> base_names = BuildBaseInputNames();
  if (base_names.size() != non_kv_inputs_) {
    MS_LOG(ERROR) << "Contract check failed: derived " << base_names.size() << " non-KV names but expected "
                  << non_kv_inputs_;
    return false;
  }
  for (size_t i = 0; i < non_kv_inputs_; ++i) {
    if (!check_name(api.Executor_CreateInputTensorDesc(nn_executor_, i), base_names[i], "input", i)) {
      return false;
    }
  }
  for (size_t i = 0; i < kKvTensorsPerLayer * static_cast<size_t>(num_layers_); ++i) {
    std::string expected =
      std::string((i % kKvTensorsPerLayer == 0) ? "past_key_" : "past_val_") + std::to_string(i / kKvTensorsPerLayer);
    if (!check_name(api.Executor_CreateInputTensorDesc(nn_executor_, non_kv_inputs_ + i), expected, "input",
                    non_kv_inputs_ + i)) {
      return false;
    }
  }
  // check the trailing sample_* inputs by kSampleSlots name.
  if (backend_sampling_) {
    for (size_t i = 0; i < mslite_llm::kSampleSlotCount; ++i) {
      const std::string expected = mslite_llm::kSampleSlots[i].name;
      if (!check_name(api.Executor_CreateInputTensorDesc(nn_executor_, sample_base_ + i), expected, "input",
                      sample_base_ + i)) {
        return false;
      }
    }
  }
  return true;
}

bool SingleGraphDecoder::ValidateIoCounts(const NNRTFunctions &api, size_t expected_input_count,
                                          size_t expected_output_count, size_t &actual_output_count) {
  actual_output_count = expected_output_count;
  if (api.Executor_GetInputCount != nullptr && api.Executor_GetOutputCount != nullptr) {
    size_t in_count = 0;
    size_t out_count = 0;
    if (api.Executor_GetInputCount(nn_executor_, &in_count) != 0) {
      MS_LOG(ERROR) << "Could not query model input count";
      return false;
    }
    if (in_count != expected_input_count) {
      MS_LOG(ERROR) << "Contract check failed: model input count " << in_count << " != expected "
                    << expected_input_count;
      return false;
    }
    if (api.Executor_GetOutputCount(nn_executor_, &out_count) != 0 ||
        (out_count != expected_output_count && (is_embedding_ || out_count != 1))) {
      MS_LOG(ERROR) << "Contract check failed: model output count " << out_count << " does not match "
                    << expected_output_count << (is_embedding_ ? "" : " or 1");
      return false;
    }
    has_kv_outputs_ = out_count != 1;
    actual_output_count = out_count;
  } else if (has_lora_) {
    MS_LOG(ERROR) << "NNRT does not expose I/O counts; packed LoRA requires the input count check";
    return false;
  } else {
    MS_LOG(WARNING) << "NNRT does not expose I/O counts; skipping count contract check";
  }
  return true;
}

void SingleGraphDecoder::LogOutputNames(const NNRTFunctions &api, size_t expected_output_count) {
  // The Kirin DDK renames every output (enum-shape artifact, e.g.
  // "output_0_enum_shape_graph/case0_0"), so output NAME checks can never pass on device:
  // outputs are verified by count only (above) and the actual names are logged for forensics.
  for (size_t i = 0; i < expected_output_count; ++i) {
    NN_TensorDesc *desc = api.Executor_CreateOutputTensorDesc(nn_executor_, i);
    const char *name = nullptr;
    const bool has_name = desc != nullptr && api.TensorDesc_GetName(desc, &name) == 0 && name != nullptr;
    MS_LOG(INFO) << "Model output " << i << " name: " << (has_name ? name : "<unavailable>");
    if (desc != nullptr) {
      api.TensorDesc_Destroy(&desc);
    }
  }
}

void SingleGraphDecoder::ReadModelVocab() {
  // The tokenizer/sampling vocab (config) may be narrower than the model's logits width
  // (e.g. cropped-vocab models: 114300 vs 151936). Logits tensors must use the model width;
  // sampling keeps reading only the first vocab_size_ entries.
  model_vocab_ = vocab_size_;  // fallback when the shape cannot be read
  if (backend_sampling_) {
    // output 0 is token_id, not logits, don't need to read the shape.
    return;
  }
  const auto &api = NNRTWrapper::GetApi();
  if (api.Executor_CreateOutputTensorDesc == nullptr || api.TensorDesc_GetShape == nullptr) {
    MS_LOG(WARNING) << "NNRT cannot report logits shape; assuming model vocab == config vocab_size " << vocab_size_;
    return;
  }
  NN_TensorDesc *desc = api.Executor_CreateOutputTensorDesc(nn_executor_, 0);
  if (desc == nullptr) {
    MS_LOG(WARNING) << "CreateOutputTensorDesc(0) failed; assuming model vocab == config vocab_size " << vocab_size_;
    return;
  }
  int32_t *shape = nullptr;
  size_t shape_len = 0;
  if (api.TensorDesc_GetShape(desc, &shape, &shape_len) == 0 && shape != nullptr && shape_len > 0 &&
      shape[shape_len - 1] > 0) {
    model_vocab_ = shape[shape_len - 1];
  } else {
    MS_LOG(WARNING) << "Failed to read logits shape; assuming model vocab == config vocab_size " << vocab_size_;
  }
  api.TensorDesc_Destroy(&desc);
  // Config vocab may exceed on-graph logits width when the external embedding bin
  // and tokenizer are full-Qwen (151936) while the omc lm_head is cropped (e.g.
  // 114300). Embedding lookup uses vocab_size_; sampling uses model_vocab_.
  if (vocab_size_ > model_vocab_) {
    MS_LOG(WARNING) << "config vocab_size " << vocab_size_ << " > model logits width " << model_vocab_
                    << "; embedding/tokenizer use full vocab, sampling capped at model width";
  }
  MS_LOG(INFO) << "Model logits width " << model_vocab_ << ", embedding vocab " << vocab_size_ << ", sampling vocab "
               << std::min(vocab_size_, model_vocab_);
}

bool SingleGraphDecoder::ReadAsset(const std::string &path_or_entry, std::vector<uint8_t> *out) const {
  if (out == nullptr) {
    return false;
  }
  out->clear();
  if (single_file_) {
    return package_reader_ != nullptr && package_reader_->Read(path_or_entry, out);
  }
  std::ifstream ifs(path_or_entry, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    return false;
  }
  const auto size = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0, std::ios::beg);
  out->resize(size);
  if (size > 0) {
    ifs.read(reinterpret_cast<char *>(out->data()), static_cast<std::streamsize>(size));
    if (!ifs.good()) {
      return false;
    }
  }
  return true;
}

bool SingleGraphDecoder::LoadCpuBuffers(const NnrtConfig &config) {
  auto t0 = std::chrono::steady_clock::now();
  auto mark = [&](const char *tag) {
    auto t1 = std::chrono::steady_clock::now();
    MS_LOG(INFO) << "[perf] LoadCpuBuffers/" << tag << ": "
                 << std::chrono::duration<double, std::milli>(t1 - t0).count() << "ms";
    t0 = t1;
  };
  if (!embedding_.Load(
        [this](const std::string &path, std::vector<uint8_t> *bytes) { return ReadAsset(path, bytes); })) {
    return false;
  }
  mark("embedding");

  size_t rope_size = static_cast<size_t>(max_length_) * head_dim_;
  sin_buffer_.assign(rope_size, 0);
  if (!LoadFp16Bin(config.rope_sin_path, "sin bin", &sin_buffer_, rope_size)) {
    return false;
  }
  mark("rope_sin");
  cos_buffer_.assign(rope_size, 0);
  if (!LoadFp16Bin(config.rope_cos_path, "cos bin", &cos_buffer_, rope_size)) {
    return false;
  }
  mark("rope_cos");
  size_t mask_size = static_cast<size_t>(max_length_) * max_length_;
  attention_mask_buffer_.assign(mask_size, 0);
  if (!LoadFp16Bin(config.attention_mask_path, "attn mask", &attention_mask_buffer_, mask_size)) {
    return false;
  }
  mark("attention_mask");
  return true;
}

bool SingleGraphDecoder::LoadFp16Bin(const std::string &path, const char *what, std::vector<uint16_t> *dst,
                                     size_t count) const {
  if (path.empty()) {
    return true;
  }
  std::vector<uint8_t> bytes;
  if (!ReadAsset(path, &bytes)) {
    MS_LOG(ERROR) << "Failed to read " << what;
    return false;
  }
  if (bytes.size() != count * sizeof(uint16_t)) {
    MS_LOG(ERROR) << "Unexpected " << what << " size " << bytes.size() << " (expected " << count * sizeof(uint16_t)
                  << ")";
    return false;
  }
  if (memcpy_s(dst->data(), dst->size() * sizeof(uint16_t), bytes.data(), bytes.size()) != EOK) {
    MS_LOG(ERROR) << "Unexpected " << what << " copy failure";
    return false;
  }
  return true;
}

NN_Tensor *SingleGraphDecoder::CreateInputTensor(size_t index, const int32_t *shape, size_t dim_count, int32_t dtype,
                                                 size_t expected_bytes) {
  return graph_.CreateInputTensor(index, shape, dim_count, dtype, expected_bytes);
}

bool SingleGraphDecoder::CreateEmbeddingTensors() {
  const int cs = static_cast<int>(chunk_size_);
  const int hd = static_cast<int>(head_dim_);
  const int hs = hidden_size_;
  const int ml = static_cast<int>(max_length_);

  // Embedding omc keeps prefill gears only (no seq=1 decode gear), so no
  // decode tensor group is created. Non-KV order: scalars, rope, embeds,
  // mask, then declared auxiliary inputs — no embedding_weight (idx6).
  prefill_inputs_.resize(non_kv_inputs_);
  const int32_t s1[1] = {1};
  const int32_t s_rope_p[kTensorRank3] = {1, cs, hd};
  const int32_t s_embed_p[kTensorRank3] = {1, cs, hs};
  const int32_t s_mask_p[kTensorRank4] = {1, 1, cs, ml};
  prefill_inputs_[kIdxValidSeqLen] = CreateInputTensor(kIdxValidSeqLen, s1, 1, kOhNnInt32);             // valid_seq_len
  prefill_inputs_[kIdxLmhead] = CreateInputTensor(kIdxLmhead, s1, 1, kOhNnInt32);                       // lmhead_idx
  prefill_inputs_[kIdxRopeCos] = CreateInputTensor(kIdxRopeCos, s_rope_p, kTensorRank3, kOhNnFloat16);  // rope_cos
  prefill_inputs_[kIdxRopeSin] = CreateInputTensor(kIdxRopeSin, s_rope_p, kTensorRank3, kOhNnFloat16);  // rope_sin
  prefill_inputs_[kIdxInputEmbeds] =
    CreateInputTensor(kIdxInputEmbeds, s_embed_p, kTensorRank3, kOhNnFloat16);  // input_embeds
  prefill_inputs_[kIdxAttnMask] = CreateInputTensor(kIdxAttnMask, s_mask_p, kTensorRank4, kOhNnFloat16);  // attn_mask
  for (size_t k = 0; k < auxiliary_input_names_.size(); ++k) {
    prefill_inputs_[kIdxEmbeddingWeight + k] =
      CreateInputTensor(kIdxEmbeddingWeight + k, s_embed_p, kTensorRank3, kOhNnFloat16);
  }
  if (std::any_of(prefill_inputs_.begin(), prefill_inputs_.end(), [](const auto *t) { return t == nullptr; })) {
    return false;
  }

  return CreateEmbeddingOutput();
}

bool SingleGraphDecoder::CreateEmbeddingOutput() {
  constexpr size_t kTensorRank2 = 2;  // pooled embedding [1, hidden]
  const int hs = hidden_size_;
  // Output 0 is the pooled hidden row. Use the compiled shape, falling
  // back to fp16 [1, hidden] when NNRT cannot report one.
  const int32_t s_emb[kTensorRank2] = {1, hs};
  size_t embedding_elements = 0;
  embedding_tensor_ =
    graph_.CreateOutputTensor(0, s_emb, kTensorRank2, kOhNnFloat16, false, &embedding_dtype_, &embedding_elements);
  if (embedding_tensor_ == nullptr || embedding_elements != static_cast<size_t>(hs) ||
      (embedding_dtype_ != kOhNnFloat16 && embedding_dtype_ != kOhNnFloat32)) {
    MS_LOG(ERROR) << "expected a pooled fp16/fp32 embedding of " << hs << " elements";
    return false;
  }
  embedding_dim_ = static_cast<int64_t>(embedding_elements);
  MS_LOG(INFO) << "Embedding output: dim " << embedding_dim_ << ", dtype " << embedding_dtype_;

  prefill_in_ = prefill_inputs_;
  for (int i = 0; i < num_layers_; ++i) {
    prefill_in_.push_back(kv_cache_manager_.GetKeyTensor(i));
    prefill_in_.push_back(kv_cache_manager_.GetValueTensor(i));
  }
  prefill_out_.clear();
  prefill_out_.push_back(embedding_tensor_);
  for (int i = 0; i < num_layers_; ++i) {
    prefill_out_.push_back(kv_cache_manager_.GetKeyTensor(i));  // same object → in-place
    prefill_out_.push_back(kv_cache_manager_.GetValueTensor(i));
  }
  return true;
}

bool SingleGraphDecoder::CreateGenerationInputs() {
  const int cs = static_cast<int>(chunk_size_);
  const int hd = static_cast<int>(head_dim_);
  const int hs = hidden_size_;
  const int ml = static_cast<int>(max_length_);

  // On-device gear contract (kirin9020 enum-shape, seq in {1, chunk_size}): the gear
  // matcher compares input desc shapes against the ORIGINAL ONNX ranks at RunSync (proven
  // on kirin9020, 2026-07-25, rc=0 for both gears): scalars INT32 [1] (1-dim),
  // rope/inputs_embeds F16 [1,seq,*] (3-dim), attention_mask F16 [1,1,seq,max_len] (4-dim
  // IS its ONNX rank), embedding_weight INT8 [capacity] (1-dim). NNRT-padded 4-dim descs
  // are rejected by the matcher. Gear matching is shape-based, so the prefill set uses
  // seq = chunk_size and the decode set seq = 1.
  prefill_inputs_.resize(non_kv_inputs_);
  const int32_t s1[1] = {1};
  const int32_t s_rope_p[kTensorRank3] = {1, cs, hd};
  const int32_t s_embed_p[kTensorRank3] = {1, cs, hs};
  const int32_t s_mask_p[kTensorRank4] = {1, 1, cs, ml};
  prefill_inputs_[kIdxValidSeqLen] = CreateInputTensor(kIdxValidSeqLen, s1, 1, kOhNnInt32);             // valid_seq_len
  prefill_inputs_[kIdxLmhead] = CreateInputTensor(kIdxLmhead, s1, 1, kOhNnInt32);                       // lmhead_idx
  prefill_inputs_[kIdxRopeCos] = CreateInputTensor(kIdxRopeCos, s_rope_p, kTensorRank3, kOhNnFloat16);  // rope_cos
  prefill_inputs_[kIdxRopeSin] = CreateInputTensor(kIdxRopeSin, s_rope_p, kTensorRank3, kOhNnFloat16);  // rope_sin
  prefill_inputs_[kIdxInputEmbeds] =
    CreateInputTensor(kIdxInputEmbeds, s_embed_p, kTensorRank3, kOhNnFloat16);  // input_embeds
  prefill_inputs_[kIdxAttnMask] = CreateInputTensor(kIdxAttnMask, s_mask_p, kTensorRank4, kOhNnFloat16);  // attn_mask
  auto create_embedding_input = [this](size_t index, const std::vector<int32_t> &shape, int32_t dtype, size_t bytes) {
    return CreateInputTensor(index, shape.data(), shape.size(), dtype, bytes);
  };
  auto get_embedding_buffer = [this](NN_Tensor *tensor, size_t bytes) { return graph_.GetTensorBuffer(tensor, bytes); };
  if (!embedding_.CreateInputs(create_embedding_input, get_embedding_buffer, &prefill_inputs_)) {
    return false;
  }
  if (skip_lmhead_) {
    prefill_inputs_[skip_idx_] = CreateInputTensor(skip_idx_, s1, 1, kOhNnInt32);
    if (prefill_inputs_[skip_idx_] == nullptr) {
      return false;
    }
  }
  if (has_lora_) {
    const size_t lora_index = skip_idx_ + (skip_lmhead_ ? 1 : 0);
    const int32_t lora_shape[1] = {static_cast<int32_t>(lora_weights_.size())};
    prefill_inputs_[lora_index] = CreateInputTensor(lora_index, lora_shape, 1, kOhNnInt8, lora_weights_.size());
    if (prefill_inputs_[lora_index] == nullptr ||
        !WriteTensor(prefill_inputs_[lora_index], lora_weights_.data(), lora_weights_.size())) {
      MS_LOG(ERROR) << "failed to bind lora_weights";
      return false;
    }
  }
  // Decode group (seq = 1 gear). input_embeds fp16.
  decode_inputs_.resize(non_kv_inputs_);
  const int32_t s_rope_d[kTensorRank3] = {1, 1, hd};
  const int32_t s_embed_d[kTensorRank3] = {1, 1, hs};
  const int32_t s_mask_d[kTensorRank4] = {1, 1, 1, ml};
  decode_inputs_[kIdxValidSeqLen] = CreateInputTensor(kIdxValidSeqLen, s1, 1, kOhNnInt32);
  decode_inputs_[kIdxLmhead] = CreateInputTensor(kIdxLmhead, s1, 1, kOhNnInt32);
  decode_inputs_[kIdxRopeCos] = CreateInputTensor(kIdxRopeCos, s_rope_d, kTensorRank3, kOhNnFloat16);
  decode_inputs_[kIdxRopeSin] = CreateInputTensor(kIdxRopeSin, s_rope_d, kTensorRank3, kOhNnFloat16);
  decode_inputs_[kIdxInputEmbeds] =
    CreateInputTensor(kIdxInputEmbeds, s_embed_d, kTensorRank3, kOhNnFloat16);  // decode fp16
  decode_inputs_[kIdxAttnMask] = CreateInputTensor(kIdxAttnMask, s_mask_d, kTensorRank4, kOhNnFloat16);
  std::copy(prefill_inputs_.begin() + kIdxEmbeddingWeight, prefill_inputs_.end(),
            decode_inputs_.begin() + kIdxEmbeddingWeight);

  return true;
}

bool SingleGraphDecoder::BindLoraWeights(const uint8_t *data, size_t size) {
  if (!has_lora_ || data == nullptr || size != lora_weights_.size()) {
    return false;
  }
  const size_t lora_index = skip_idx_ + (skip_lmhead_ ? 1 : 0);
  if (lora_index >= prefill_inputs_.size() || prefill_inputs_[lora_index] == nullptr) {
    return false;
  }
  if (!WriteTensor(prefill_inputs_[lora_index], data, size)) {
    return false;
  }
  // Decode shares the prefill LoRA tensor (copied at CreateGenerationInputs).
  return true;
}

// KV inputs and legacy outputs are interleaved K0,V0,K1,V1,... .
// Writable-input operators return logits only and retain their cache inputs.
void SingleGraphDecoder::AssembleGenerationIo(std::vector<NN_Tensor *> &in, std::vector<NN_Tensor *> &out,
                                              const std::vector<NN_Tensor *> &non_kv) {
  in = non_kv;  // shared embedding inputs are already included
  for (int i = 0; i < num_layers_; ++i) {
    in.push_back(kv_cache_manager_.GetKeyTensor(i));    // K_i
    in.push_back(kv_cache_manager_.GetValueTensor(i));  // V_i (interleaved)
  }
  in.insert(in.end(), sample_tensors_.begin(), sample_tensors_.end());  // static sample_* knobs trail the KV inputs
  out.clear();
  if (logits_tensor_ != nullptr) {  // absent in the pure in-graph sampling form
    out.push_back(logits_tensor_);
  }
  if (has_kv_outputs_) {
    for (int i = 0; i < num_layers_; ++i) {
      out.push_back(kv_cache_manager_.GetKeyTensor(i));    // out_key_i (same object → in-place)
      out.push_back(kv_cache_manager_.GetValueTensor(i));  // out_val_i
    }
  }
  if (token_tensor_ != nullptr) {  // token_id is the trailing output
    out.push_back(token_tensor_);
  }
}

bool SingleGraphDecoder::CreateTensors() {
  if (is_embedding_) {
    return CreateEmbeddingTensors();
  }
  if (!CreateGenerationInputs()) {
    return false;
  }
  // only cpu need logits output tensor.
  if (!backend_sampling_) {
    const int32_t s_log[kTensorRank4] = {1, 1, 1, static_cast<int32_t>(model_vocab_)};
    logits_tensor_ = graph_.CreateOutputTensor(0, s_log, kTensorRank4, kOhNnFloat32, true);
    if (logits_tensor_ == nullptr) {
      MS_LOG(ERROR) << "logits Tensor_Create failed";
      return false;
    }
  }

  // if npu sampling, create tensors for all slots.
  if (backend_sampling_) {
    sample_tensors_.resize(mslite_llm::kSampleSlotCount);
    const auto slot_length = [this](mslite_llm::SampleSlotKind kind) -> int32_t {
      switch (kind) {
        case mslite_llm::SampleSlotKind::kHistory:
          return static_cast<int32_t>(max_length_);
        case mslite_llm::SampleSlotKind::kBiasI32:
        case mslite_llm::SampleSlotKind::kBiasF16:
          return mslite_llm::kSampleBiasMax;
        default:
          return 1;
      }
    };
    const auto slot_dtype = [](mslite_llm::SampleSlotKind kind) -> int32_t {
      return kind == mslite_llm::SampleSlotKind::kF16Scalar || kind == mslite_llm::SampleSlotKind::kBiasF16
               ? kOhNnFloat16
               : kOhNnInt32;
    };
    for (size_t i = 0; i < mslite_llm::kSampleSlotCount; ++i) {
      const mslite_llm::SampleSlotSpec &slot = mslite_llm::kSampleSlots[i];
      const int32_t shape[1] = {slot_length(slot.kind)};
      sample_tensors_[i] = CreateInputTensor(sample_base_ + i, shape, 1, slot_dtype(slot.kind));
    }
    if (std::any_of(sample_tensors_.begin(), sample_tensors_.end(), [](const auto *t) { return t == nullptr; })) {
      return false;
    }
    // token_id output int32 [1] at the trailing index.
    const int32_t s_tok[1] = {1};
    token_tensor_ = graph_.CreateOutputTensor(token_out_idx_, s_tok, 1, kOhNnInt32, true);
    if (token_tensor_ == nullptr) {
      MS_LOG(ERROR) << "token_id Tensor_Create failed";
      return false;
    }
  }

  if (std::any_of(prefill_inputs_.begin(), prefill_inputs_.end(), [](const auto *t) { return t == nullptr; }) ||
      std::any_of(decode_inputs_.begin(), decode_inputs_.end(), [](const auto *t) { return t == nullptr; })) {
    return false;
  }

  AssembleGenerationIo(prefill_in_, prefill_out_, prefill_inputs_);
  AssembleGenerationIo(decode_in_, decode_out_, decode_inputs_);
  return true;
}

bool SingleGraphDecoder::WriteTensor(NN_Tensor *tensor, const void *data, size_t size) {
  return graph_.WriteTensor(tensor, data, size);
}

bool SingleGraphDecoder::WriteSkipLmhead(const std::vector<NN_Tensor *> &inputs, int32_t skip, const char *phase) {
  if (!skip_lmhead_) {
    return true;
  }
  if (!WriteTensor(inputs[skip_idx_], &skip, sizeof(int32_t))) {
    MS_LOG(ERROR) << phase << ": failed to write skip_lmhead";
    return false;
  }
  return true;
}

bool SingleGraphDecoder::Reset() {
  if (nn_executor_ == nullptr) {
    MS_LOG(ERROR) << "Executor not built";
    return false;
  }
  if (!kv_cache_manager_.Reset()) {
    return false;
  }
  history_ = 0;
  sequence_ready_ = false;
  return true;
}

NnrtChunkContext SingleGraphDecoder::ChunkContext() {
  NnrtChunkContext context;
  context.chunk_size = static_cast<int>(chunk_size_);
  context.hidden_size = hidden_size_;
  context.head_dim = static_cast<int>(head_dim_);
  context.vocab_size = vocab_size_;
  context.device_id = device_id_;
  context.cos_table = cos_buffer_.data();
  context.sin_table = sin_buffer_.data();
  context.embedding_row = [this](int token, uint16_t *row) { return embedding_.Row(token, row); };
  context.write_auxiliary = [this](size_t index, const uint16_t *data, size_t elements) {
    return index < auxiliary_input_names_.size() &&
           WriteTensor(prefill_inputs_[kIdxEmbeddingWeight + index], data, elements * sizeof(uint16_t));
  };
  return context;
}

bool SingleGraphDecoder::ReadLogits(mslite_llm::BackendOutput *output) const {
  const int64_t sample_vocab = std::min(vocab_size_, model_vocab_);
  if (sample_vocab <= 0) {
    MS_LOG(ERROR) << "Invalid logits vocabulary size " << sample_vocab;
    return false;
  }
  const auto *logits = static_cast<const float *>(NNRTWrapper::GetApi().Tensor_GetDataBuffer(logits_tensor_));
  if (logits == nullptr) {
    MS_LOG(ERROR) << "NNRT returned null logits buffer";
    return false;
  }
  output->logits.clear();
  output->logits_view = logits;
  output->logits_view_size = static_cast<size_t>(sample_vocab);
  return true;
}

bool SingleGraphDecoder::ReadTokenId(mslite_llm::BackendOutput *output) const {
  const auto *token = static_cast<const int32_t *>(NNRTWrapper::GetApi().Tensor_GetDataBuffer(token_tensor_));
  if (token == nullptr) {
    MS_LOG(ERROR) << "NNRT returned null token_id buffer";
    return false;
  }
  output->next_token_id = token[0];
  return true;
}

bool SingleGraphDecoder::Prefill(const std::vector<int> &input_ids, const mslite_llm::SamplingParams *sampling,
                                 mslite_llm::BackendOutput *output) {
  if (is_embedding_ || output == nullptr || input_ids.empty() || nn_executor_ == nullptr) {
    return false;
  }
  if (backend_sampling_) {
    NnrtSamplePort port(graph_, sample_tensors_);
    const auto warn = [](const char *message) { MS_LOG(WARNING) << message; };
    if (sampling == nullptr || !sampling->present ||
        !sample_inputs_.Write(*sampling, port, vocab_size_, max_length_, warn)) {
      MS_LOG(ERROR) << "backend sampling requires SamplingParams on every step";
      return false;
    }
  }
  if (!RunChunks(input_ids, nullptr)) {
    return false;
  }
  if (logits_tensor_ != nullptr && !ReadLogits(output)) {  // no logits output in the sampling form
    return false;
  }
  history_ = static_cast<int64_t>(input_ids.size());
  if (backend_sampling_ && !ReadTokenId(output)) {
    return false;
  }
  sequence_ready_ = true;
  return true;
}

bool SingleGraphDecoder::WriteChunkInputs(int start, int valid, const std::vector<int> &input_ids,
                                          std::vector<uint16_t> *embed_buf, std::vector<uint16_t> *cos_buf,
                                          std::vector<uint16_t> *sin_buf, const NnrtChunkPlan *plan) {
  const int cs = static_cast<int>(chunk_size_);
  const int hd = static_cast<int>(head_dim_);
  const int hs = hidden_size_;
  const int ml = static_cast<int>(max_length_);

  // valid_seq_len = global write offset for MsScatterND (device: past[:,:,pos:pos+L]=state).
  // Prefill chunk k must write at start=k*chunk_size (first chunk → 0), NOT the
  // chunk-local valid count. lmhead_idx stays chunk-local: last real token in the
  // right-padded chunk buffer is at index valid-1.
  int32_t vsl = start;
  int32_t lmh = valid - 1;
  if (!WriteTensor(prefill_inputs_[kIdxValidSeqLen], &vsl, sizeof(int32_t)) ||
      !WriteTensor(prefill_inputs_[kIdxLmhead], &lmh, sizeof(int32_t))) {
    MS_LOG(ERROR) << "Prefill: failed to write scalar inputs";
    return false;
  }

  // The model-specific hook may replace text rows and positional rows before
  // they are written to the persistent input tensors.
  const uint16_t *cos_rows = cos_buffer_.data() + static_cast<size_t>(start) * hd;
  const uint16_t *sin_rows = sin_buffer_.data() + static_cast<size_t>(start) * hd;
  if (plan != nullptr && plan->prepare_rows) {
    if (!plan->prepare_rows(start, valid, embed_buf, cos_buf, sin_buf)) {
      return false;
    }
    cos_rows = cos_buf->data();
    sin_rows = sin_buf->data();
  } else {
    for (int i = 0; i < valid; ++i) {
      const int tid = input_ids[start + i];
      if (tid < 0 || tid >= vocab_size_ || !embedding_.Row(tid, embed_buf->data() + i * hs)) {
        MS_LOG(ERROR) << "EmbeddingRow failed for tid=" << tid;
        return false;
      }
    }
    std::fill(embed_buf->begin() + static_cast<size_t>(valid) * hs, embed_buf->end(), uint16_t{0});
  }
  if (!WriteTensor(prefill_inputs_[kIdxInputEmbeds], embed_buf->data(), cs * hs * sizeof(uint16_t)) ||
      !WriteTensor(prefill_inputs_[kIdxRopeCos], cos_rows, cs * hd * sizeof(uint16_t)) ||
      !WriteTensor(prefill_inputs_[kIdxRopeSin], sin_rows, cs * hd * sizeof(uint16_t))) {
    MS_LOG(ERROR) << "Prefill: failed to write embeddings or rope";
    return false;
  }
  // attn_mask [1,1,cs,ml] from attention_mask_buffer_ rows [start, start+cs)
  if (!WriteTensor(prefill_inputs_[kIdxAttnMask], attention_mask_buffer_.data() + static_cast<size_t>(start) * ml,
                   cs * ml * sizeof(uint16_t))) {
    MS_LOG(ERROR) << "Prefill: failed to write attention_mask";
    return false;
  }

  if (plan != nullptr && plan->write_auxiliary) {
    return plan->write_auxiliary(start, valid, embed_buf);
  }
  return true;
}

// Pooled-output run with fresh-sequence semantics.
bool SingleGraphDecoder::RunEmbedChunks(const std::vector<int> &input_ids, const NnrtChunkPlan *plan,
                                        std::vector<float> *embedding_out) {
  if (!kv_cache_manager_.Reset()) {
    return false;
  }
  history_ = 0;
  if (!RunChunks(input_ids, plan)) {
    return false;
  }

  // Output 0 is the pooled hidden row selected by the final lmhead_idx.
  // Convert to float; L2 normalization stays with the caller.
  const auto &api = NNRTWrapper::GetApi();
  const void *out_raw = api.Tensor_GetDataBuffer(embedding_tensor_);
  if (out_raw == nullptr || embedding_dim_ <= 0) {
    MS_LOG(ERROR) << "Embed: output buffer unavailable";
    return false;
  }
  embedding_out->resize(static_cast<size_t>(embedding_dim_));
  if (embedding_dtype_ == kOhNnFloat32) {
    const auto *out_fp32 = static_cast<const float *>(out_raw);
    for (size_t i = 0; i < embedding_out->size(); ++i) {
      (*embedding_out)[i] = out_fp32[i];
    }
  } else {
    const auto *out_fp16 = static_cast<const uint16_t *>(out_raw);
    for (size_t i = 0; i < embedding_out->size(); ++i) {
      (*embedding_out)[i] = Fp16BitsToFp32(out_fp16[i]);
    }
  }
  return true;
}

bool SingleGraphDecoder::RunChunks(const std::vector<int> &input_ids, const NnrtChunkPlan *plan) {
  const int cs = static_cast<int>(chunk_size_);
  const int hd = static_cast<int>(head_dim_);
  const int hs = hidden_size_;
  const int ml = static_cast<int>(max_length_);
  const int total_len = static_cast<int>(input_ids.size());
  if (total_len > ml) {
    MS_LOG(ERROR) << "Input length " << total_len << " exceeds max_length " << ml;
    return false;
  }
  const int num_chunks = (total_len + cs - 1) / cs;
  std::vector<uint16_t> embed_buf(cs * hs);
  std::vector<uint16_t> cos_buf;
  std::vector<uint16_t> sin_buf;
  if (plan != nullptr && plan->prepare_rows) {
    cos_buf.resize(static_cast<size_t>(cs) * hd);
    sin_buf.resize(static_cast<size_t>(cs) * hd);
  }

  for (int chunk_id = 0; chunk_id < num_chunks; ++chunk_id) {
    const int start = chunk_id * cs;
    const int valid = std::min(cs, total_len - start);
    if (!WriteChunkInputs(start, valid, input_ids, &embed_buf, &cos_buf, &sin_buf, plan)) {
      return false;
    }
    // Only the final chunk's logits are consumed; earlier chunks tell the
    // LM head shell kernel to skip y without streaming the weight.
    if (!WriteSkipLmhead(prefill_inputs_, (chunk_id == num_chunks - 1) ? 0 : 1, "Prefill")) {
      return false;
    }
    if (!graph_.Run(prefill_in_, prefill_out_)) {
      MS_LOG(ERROR) << "RunSync failed chunk " << chunk_id;
      return false;
    }
  }
  return true;
}

bool SingleGraphDecoder::EmbedWithPlan(const std::vector<int> &input_ids, const NnrtChunkPlan &plan,
                                       std::vector<float> *embedding_out) {
  if (nn_executor_ == nullptr) {
    MS_LOG(ERROR) << "Executor not built";
    return false;
  }
  if (embedding_out == nullptr || input_ids.empty()) {
    MS_LOG(ERROR) << "Embed invalid params";
    return false;
  }
  if (!is_embedding_) {
    MS_LOG(ERROR) << "Embed called on a generation-task model";
    return false;
  }
  return RunEmbedChunks(input_ids, &plan, embedding_out);
}

bool SingleGraphDecoder::WriteDecodeInputs(int history, int last) {
  const auto &api = NNRTWrapper::GetApi();
  const int hd = static_cast<int>(head_dim_);
  const int ml = static_cast<int>(max_length_);
  // MsScatterND write offset = absolute index of the new token (= history).
  // rope_cos/sin/mask are already absolute rows fed separately; valid_seq_len is
  // not used for RoPE in the .omc graph (only Scatter consumes it). Decode state
  // has seq_len=1, so past[:,:,history:history+1,:] = state.
  int32_t vsl = history;
  int32_t lmh = 0;
  if (!WriteTensor(decode_inputs_[kIdxValidSeqLen], &vsl, sizeof(int32_t)) ||
      !WriteTensor(decode_inputs_[kIdxLmhead], &lmh, sizeof(int32_t))) {
    MS_LOG(ERROR) << "Decode: failed to write scalar inputs";
    return false;
  }
  if (!WriteSkipLmhead(decode_inputs_, 0, "Decode")) {  // decode always needs logits
    return false;
  }

  // input_embeds [1,1,hs] fp16: dequantize (W4A16) or copy (fp16) this token's row
  // straight into the tensor buffer — no fp16 table lookup, no extra memcpy.
  void *embeds_buf = api.Tensor_GetDataBuffer(decode_inputs_[kIdxInputEmbeds]);
  if (embeds_buf == nullptr) {
    MS_LOG(ERROR) << "Decode: null inputs_embeds buffer";
    return false;
  }
  if (!embedding_.Row(last, static_cast<uint16_t *>(embeds_buf))) {
    MS_LOG(ERROR) << "Decode: EmbeddingRow failed for tid=" << last;
    return false;
  }

  // rope [1,1,hd] at history position
  if (!WriteTensor(decode_inputs_[kIdxRopeCos], cos_buffer_.data() + static_cast<size_t>(history) * hd,
                   hd * sizeof(uint16_t)) ||
      !WriteTensor(decode_inputs_[kIdxRopeSin], sin_buffer_.data() + static_cast<size_t>(history) * hd,
                   hd * sizeof(uint16_t))) {
    MS_LOG(ERROR) << "Decode: failed to write rope inputs";
    return false;
  }
  // attn_mask [1,1,1,ml] at history row
  if (!WriteTensor(decode_inputs_[kIdxAttnMask], attention_mask_buffer_.data() + static_cast<size_t>(history) * ml,
                   ml * sizeof(uint16_t))) {
    MS_LOG(ERROR) << "Decode: failed to write attention_mask";
    return false;
  }

  return true;
}

void SingleGraphDecoder::LogDecodeInputs() const {
  const auto &api = NNRTWrapper::GetApi();
  size_t in_count = 0;
  api.Executor_GetInputCount(nn_executor_, &in_count);
  for (size_t di = 0; di < in_count; ++di) {
    NN_TensorDesc *d = api.Executor_CreateInputTensorDesc(nn_executor_, di);
    if (d != nullptr) {
      int32_t *sh = nullptr;
      size_t sl = 0;
      api.TensorDesc_GetShape(d, &sh, &sl);
      std::string s;
      for (size_t k = 0; k < sl; ++k) {
        s += (k ? "," : "") + std::to_string(sh[k]);
      }
      MS_LOG(ERROR) << "  omc_in[" << di << "] shape=[" << s << "]";
      api.TensorDesc_Destroy(&d);
    }
  }
}

bool SingleGraphDecoder::ValidDecodeArgs(const std::vector<int> &input_ids,
                                         const mslite_llm::BackendOutput *output) const {
  return !is_embedding_ && nn_executor_ != nullptr && output != nullptr && !input_ids.empty() && sequence_ready_;
}

bool SingleGraphDecoder::Decode(const std::vector<int> &input_ids, const mslite_llm::SamplingParams *sampling,
                                mslite_llm::BackendOutput *output) {
  if (!ValidDecodeArgs(input_ids, output)) {
    MS_LOG(ERROR) << "Decode invalid params or executor not built";
    return false;
  }
  if (backend_sampling_) {
    NnrtSamplePort port(graph_, sample_tensors_);
    const auto warn = [](const char *message) { MS_LOG(WARNING) << message; };
    if (sampling == nullptr || !sampling->present ||
        !sample_inputs_.Write(*sampling, port, vocab_size_, max_length_, warn)) {
      MS_LOG(ERROR) << "backend sampling requires SamplingParams on every step";
      return false;
    }
  }
  sequence_ready_ = false;
  const int hd = static_cast<int>(head_dim_);
  const int hs = hidden_size_;
  const int ml = static_cast<int>(max_length_);
  const int history = static_cast<int>(history_);
  if (history < 0 || history >= ml) {
    MS_LOG(ERROR) << "Decode: history out of range: " << history;
    return false;
  }
  const int last = input_ids.back();
  if (last < 0 || last >= vocab_size_) {
    MS_LOG(ERROR) << "token oob tid=" << last << " vocab=" << vocab_size_;
    return false;
  }

  if (!WriteDecodeInputs(history, last)) {
    return false;
  }

  if (!graph_.Run(decode_in_, decode_out_)) {
    MS_LOG(ERROR) << "RunSync failed decode: history=" << history << " last=" << last << " chunk_size=" << chunk_size_
                  << " max_len=" << ml << " hs=" << hs << " hd=" << hd;
    LogDecodeInputs();
    return false;
  }

  history_ = history + 1;
  if (logits_tensor_ != nullptr && !ReadLogits(output)) {  // no logits output in the sampling form
    return false;
  }
  if (backend_sampling_ && !ReadTokenId(output)) {
    return false;
  }
  sequence_ready_ = true;
  return true;
}

}  // namespace nnrt
}  // namespace backend
}  // namespace mslite
