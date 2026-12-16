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
#ifndef LITE_LLM_SRC_MANIFEST_GRAPH_MANIFEST_H
#define LITE_LLM_SRC_MANIFEST_GRAPH_MANIFEST_H

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "../llm_types_internal.h"
#include "manifest/msl_package_reader.h"
#include "manifest/port_spec.h"

namespace mslite_llm {

/// Vision tower contract for multimodal packages (all fields have Qwen3-VL
/// family defaults); the manifest ``image`` input geometry overrides them per
/// graph.
struct VisionConfig {
  bool present = false;
  int32_t image_size = 448;  // input height in pixels (square H when width=0)
  int32_t image_width = 0;   // input width in pixels (0 = square, = image_size)
  int32_t patch_size = 16;
  int32_t temporal_patch_size = 2;  // frames stacked per patch (tp)
  int32_t spatial_merge_size = 2;   // 2×2 patch merge before the LLM
  int32_t in_channels = 3;
  int32_t image_token_id = 151655;         // <|image_pad|>
  int32_t vision_start_token_id = 151652;  // <|vision_start|>
  int32_t vision_end_token_id = 151653;    // <|vision_end|>

  /// Effective input width (square fallback keeps legacy packages working).
  int32_t Width() const { return image_width > 0 ? image_width : image_size; }
  /// Merged-grid rows: image height / patch_size / spatial_merge_size.
  int32_t GridH() const { return image_size / patch_size / spatial_merge_size; }
  /// Merged-grid columns: image width / patch_size / spatial_merge_size.
  int32_t GridW() const { return Width() / patch_size / spatial_merge_size; }
  /// Merged-grid token count consumed by one image (grid_h × grid_w).
  int32_t ImageTokenCount() const {
    const int32_t gh = GridH();
    const int32_t gw = GridW();
    return (gh > 0 && gw > 0) ? gh * gw : 0;
  }
};

/// Whether \p v forms a consistent, overflow-free image geometry.
bool ValidVisionGeometry(const VisionConfig &v);

/// Task-level token policy (``generation``).
struct GenerationPolicy {
  bool present = false;
  std::vector<int32_t> stop_token_ids;
  std::vector<int32_t> suppress_token_ids;
};

// S16S4 stores FP16 effective group scales.
enum class EmbeddingFormat { kUnknown, kW4A16, kS16S4, kFP16 };

inline bool IsS16S4Embedding(EmbeddingFormat format) { return format == EmbeddingFormat::kS16S4; }

enum class TensorDtype : uint8_t { kInt32, kFp16, kFp32, kUint8, kInt8 };

size_t TensorDtypeSize(TensorDtype dtype);

struct ShapeDim {
  bool is_literal = true;
  int64_t literal = 0;
  // Product of names; empty when ``is_literal``. A name is a gear variable or
  // a dim of the graph that declares the tensor.
  std::vector<std::string> terms;
};

/// Geometry of an image-batch input (``image``); its shape is derived from it.
struct ImageDecl {
  int64_t height = 0;
  // 0 means square (``width == height``).
  int64_t width = 0;
  int64_t patch_size = 16;
  int64_t temporal_patch_size = 2;
  int64_t spatial_merge_size = 2;
  int64_t in_channels = 3;
};

/// One graph I/O tensor (``repeat`` groups are already expanded).
struct TensorDecl {
  std::string name;  // graph tensor name; may be empty for outputs
  // Stable identity tag of the manifest ("pixels", "token_embeds", ...).
  std::string role;
  // Mechanism fields resolved from the static port spec table at parse time;
  // the runtime dispatches on these instead of the role string.
  Feed feed = Feed::kRequest;        // inputs only
  Consume consume = Consume::kNone;  // outputs only
  // Input only: the graph writes this tensor and keeps it across calls (the KV
  // cache). The executor clears it in Reset and offers it as a graph output.
  bool inplace = false;
  // Inputs are declared. Outputs may declare gear-dependent shapes and dtype;
  // without a shape, attributes are inferred from the compiled graph.
  TensorDtype dtype = TensorDtype::kFp16;
  // Optional for outputs; required for ordinary inputs. An image input derives
  // its shape from geometry.
  std::vector<ShapeDim> shape;
  // Resource name of the lookup table backing this input; only the table roles have one.
  std::string table;
  bool has_image = false;
  ImageDecl image;
  // Outputs only: index of the ``repeat`` group this output came from, -1 for a
  // plain output. The om returns the whole group as ONE tensor; the graph's
  // node hands out one plane view per member (see GraphNodeBase::OutputView).
  int32_t output_group = -1;

  size_t ElementSize() const { return TensorDtypeSize(dtype); }
};

/// One enumerated dynamic-dims setting of an omc.
struct GearDecl {
  std::map<std::string, int64_t> vars;
};

/// Compile options of a graph's backend (``backend_options``). They are fixed
/// at export time and only the executor of that backend consumes them.
struct BackendOptions {
  bool extreme_performance = false;
  bool extract_sibling_weights = false;
};

/// How rope rows are gathered for each token: ``default`` takes the contiguous
/// rows of the canonical tables, ``mrope`` gathers per slot from the t / h / w
/// positions according to ``mrope_section``.
enum class RopeType : uint8_t { kDefault, kMrope };

/// Options of the node implementation selected by ``kind`` (``options``). Only
/// that implementation consumes them.
struct NodeOptions {
  // Real token limit; zero uses the physical attention/KV capacity.
  int64_t logical_context_length = 0;
  int32_t mask_token_id = -1;
  RopeType rope_type = RopeType::kDefault;
  // Only read for ``mrope``: the [t, h, w] split of the head half-dimension.
  int32_t mrope_section[3] = {24, 20, 20};
  // Encoding of the host-side token embedding table (``embedding_format``):
  // fp16 (default), w4a16 or s16s4. Read by the node that looks tokens up.
  EmbeddingFormat embedding_format = EmbeddingFormat::kFP16;
  // ``embedding_activation_scale``: required by s16s4, must be absent otherwise.
  float embedding_activation_scale = 0.0f;
};

struct GraphDecl {
  std::string id;
  // Selects the GraphNode implementation through the node registry.
  std::string kind;
  NodeOptions options;
  std::string backend;
  BackendOptions backend_options;
  // Named positive integers private to this graph (``dims``). Gear values,
  // shape terms and ``repeat`` counts reference them by bare name.
  std::map<std::string, int64_t> dims;
  // Resource names inside the .msl.
  std::string file;
  std::string weights;
  bool has_gears = false;
  std::map<std::string, GearDecl> gears;
  // Array order is the in-graph tensor order.
  std::vector<TensorDecl> inputs;
  std::vector<TensorDecl> outputs;
};

enum class IterationMode : uint8_t { kOnce, kPerImage, kPerChunk, kPerStep };
enum class StageCondition : uint8_t { kNone, kHasImages };
// How a binding fills its target input: ``scatter_rows`` copies one block of
// the source output into the pipeline's feature buffer and the target stage
// scatters its rows into the input, addressed per token; ``whole`` copies the
// entire source output tensor into the target input after the source launch.
enum class BindingMode : uint8_t { kScatterRows, kWhole };

struct StageDecl {
  std::string id;
  std::string graph;
  // Gear name; empty for gear-less (static) graphs.
  std::string gear;
  IterationMode iterate = IterationMode::kOnce;
  StageCondition when = StageCondition::kNone;
};

struct BindingDecl {
  std::string id;
  std::string from_stage;
  std::string from_output;
  std::string to_stage;
  // Input name; with ``expand`` it is the ``{var}`` template.
  std::string to_input;
  BindingMode mode = BindingMode::kScatterRows;
  bool has_expand = false;
  std::string expand_var;
  // Set once the count is known: a literal, or the value of ``expand_dim``.
  int64_t expand_count = 0;
  // Name of a dim of the target graph when ``expand.count`` is not a literal.
  std::string expand_dim;
};

/// One pipeline input-sharing declaration (``sharing``): the listed inputs of
/// the target stage alias the same-role inputs of the source stage — one
/// physical buffer filled by the source graph's providers, zero copy at run
/// time. Unlike ``bindings``, sharing transports no new data between the
/// graphs; it only deduplicates inputs the package already declares with the
/// same role, table, dtype and shape on both sides.
struct SharingDecl {
  std::string id;
  std::string from_stage;
  std::vector<std::string> from_inputs;
  std::string to_stage;
  std::vector<std::string> to_inputs;
};

/// Token ids that delimit an image inside the input sequence (``image_tokens``).
struct ImageTokens {
  int32_t image = 0;
  int32_t vision_start = 0;
  int32_t vision_end = 0;
};

struct PipelineDecl {
  std::string id;
  std::vector<StageDecl> stages;
  std::vector<BindingDecl> bindings;
  // Cross-graph input buffer aliasing (zero copy); see SharingDecl.
  std::vector<SharingDecl> sharing;
  // Default instruction used when the request carries none.
  std::string instruction;
  bool has_image_tokens = false;
  ImageTokens image_tokens;
};

/// LoRA contract of a base package, read from its ``lora.*`` / ``lora_id`` KV
/// metadata. Only a model exported with a ``lora`` graph input carries it.
struct LoraConfig {
  bool present = false;
  // Name of the graph input the adapter weights are fed to.
  std::string input_name;
  // Byte length of one adapter's packed weights.
  uint64_t total_bytes = 0;
  // Rank the end-to-end LoRA layout was exported for.
  int32_t rank = 0;
};

/// Parsed + validated graph manifest (``docs/PROTOCOL.md``). Model-intrinsic
/// values are only ever read from here, never assumed by the runtime. Every
/// value that belongs to one graph lives on that graph; the top level only
/// carries what belongs to the model as a whole.
struct GraphManifest {
  std::string format_version;
  std::string model_name;
  std::string model_version;
  // "generation" or "embedding"; also selects the entry pipeline.
  std::string task;
  // Resource name; empty when the package carries no tokenizer.
  std::string tokenizer;
  GenerationPolicy generation;
  // Identity shared by the base package and every adapter that fits it
  // (``lora_id``); empty when the model has no LoRA contract.
  std::string lora_id;
  LoraConfig lora;

  // Arrays of id-tagged declarations: identity lives in the `id` field, so
  // more graphs / pipelines can be added without key-collision concerns.
  std::vector<GraphDecl> graphs;
  std::vector<PipelineDecl> pipelines;

  bool RequiresLora() const { return lora.present; }
};

/// Lookup by declaration id; nullptr when absent.
const GraphDecl *FindGraph(const GraphManifest &manifest, const std::string &id);
const PipelineDecl *FindPipeline(const GraphManifest &manifest, const std::string &id);

/// Parse and semantically validate a manifest.json. Unknown fields are
/// ignored; unknown semantic values return MSLLM_ERROR_NOT_SUPPORTED and
/// dangling references / malformed declarations MSLLM_ERROR_INVALID_ARGS.
MSLlmStatus ParseGraphManifest(const std::string &content, GraphManifest *manifest,
                               std::string *error_message = nullptr);

/// Load a graph manifest from a directory-form .msl (``manifest.json`` at the
/// package root; \p path may be the directory or the file itself) and check
/// that every referenced resource exists in the package.
MSLlmStatus LoadGraphManifest(const std::string &path, GraphManifest *manifest, std::string *error_message = nullptr);

/// Resolve the declared inputs of \p graph under gear \p gear (empty for
/// gear-less graphs) into element counts per dimension, in ``inputs`` order.
bool ResolveInputShapes(const GraphDecl &graph, const std::string &gear, std::vector<std::vector<int64_t>> *shapes,
                        std::string *error_message = nullptr);

/// Resources of one loaded package: the package root / reader plus the
/// tokenizer entry name. All graph files are resolved through the manifest's
/// graph declarations, not carried here.
struct ModelResources {
  std::string package_root;
  // Single-file .msl reader (nullptr when loaded from a directory package).
  std::shared_ptr<MslPackageReader> package_reader;
  bool single_file = false;
  // Tokenizer resource name inside the .msl (empty when absent).
  std::string tokenizer_path;
};

/// Validate that \p candidate is a relative path strictly inside \p
/// package_root (no absolute paths, no ".." traversal, no colon-based drive
/// escapes).
bool IsPackageRelativePath(const std::string &path);

/// Resolve \p candidate against \p package_root and verify it is a canonical
/// child of the package root.  Returns the resolved path on success.
bool ResolvePackagePath(const std::string &package_root, const std::string &candidate, std::string *resolved);

/// Load a package: \p path is a directory-form .msl or a single-file .msl.
/// Parses manifest.json, checks that every referenced resource exists and
/// fills \p resources with the package root / reader and the tokenizer entry.
/// A single-file package also contributes its KV metadata: the LoRA contract
/// (\p manifest ``lora`` / ``lora_id``) and ``package.kind``, which rejects
/// a LoRA adapter, since an adapter is not a model.
MSLlmStatus LoadModelResources(const std::string &path, ModelResources *resources, GraphManifest *manifest,
                               std::string *error_message = nullptr);

}  // namespace mslite_llm

#endif  // LITE_LLM_SRC_MANIFEST_GRAPH_MANIFEST_H
