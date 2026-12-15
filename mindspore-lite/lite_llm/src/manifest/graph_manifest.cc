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
//! Parser and semantic validator of the graph manifest (``docs/PROTOCOL.md``).
//! Model-intrinsic values are only read from the manifest, each one from the
//! graph that owns it; the task-level ``generation`` section is validated here
//! too.
#include "manifest/graph_manifest.h"

#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <unordered_set>
#include <utility>

#include "manifest/json_parser.h"

namespace mslite_llm {

using json::JsonValue;

namespace {

constexpr int64_t kMaxRepeatCount = 1 << 16;
// Largest integer a JSON double holds exactly.
constexpr double kMaxExactDouble = 9007199254740992.0;

// Outcome of one parsing step; the top level maps it to MSLlmStatus.
enum class Step {
  kOk,
  kInvalid,
  kUnsupported,
};

bool Fail(std::string *error, const std::string &message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

Step Unsupported(std::string *error, const std::string &message) {
  Fail(error, message);
  return Step::kUnsupported;
}

bool IsIdentifier(const std::string &text) {
  if (text.empty() || (!(std::isalpha(static_cast<unsigned char>(text[0])) != 0) && text[0] != '_')) {
    return false;
  }
  return std::all_of(text.begin() + 1, text.end(),
                     [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; });
}

void ReplaceAll(std::string *text, const std::string &from, const std::string &to) {
  for (auto pos = text->find(from); pos != std::string::npos; pos = text->find(from, pos + to.size())) {
    text->replace(pos, from.size(), to);
  }
}

// A JSON number, or a decimal string, holding an integer.
bool ReadLiteralInt(const JsonValue &value, int64_t *out) {
  if (value.IsNumber()) {
    const double number = value.number_value;
    if (!std::isfinite(number) || std::trunc(number) != number || std::fabs(number) > kMaxExactDouble) {
      return false;
    }
    *out = static_cast<int64_t>(number);
    return true;
  }
  if (!value.IsString()) {
    return false;
  }
  const std::string raw = json::Trim(value.string_value);
  if (raw.empty()) {
    return false;
  }
  const size_t digits_begin = raw[0] == '-' ? 1 : 0;
  const auto digits_begin_it = raw.cbegin() + static_cast<std::ptrdiff_t>(digits_begin);
  if (digits_begin_it == raw.cend() || !std::all_of(digits_begin_it, raw.cend(), [](char c) {
        return std::isdigit(static_cast<unsigned char>(c)) != 0;
      })) {
    return false;
  }
  try {
    *out = std::stoll(raw);
  } catch (...) {
    return false;
  }
  return true;
}

// A gear value / repeat count: integer literal, decimal string, or the bare
// name of a dim of \p graph.
Step ReadCount(const JsonValue &value, const GraphDecl &graph, int64_t *out, const std::string &what,
               std::string *error) {
  if (ReadLiteralInt(value, out)) {
    return Step::kOk;
  }
  if (value.IsString()) {
    const auto dim = graph.dims.find(json::Trim(value.string_value));
    if (dim != graph.dims.end()) {
      *out = dim->second;
      return Step::kOk;
    }
  }
  Fail(error, what + " must be an integer or a dim of the graph");
  return Step::kInvalid;
}

bool ParseTensorDtype(const JsonValue &value, TensorDtype *out) {
  if (!value.IsString()) {
    return false;
  }
  const std::string raw = json::Lower(json::Trim(value.string_value));
  if (raw == "int32") {
    *out = TensorDtype::kInt32;
  } else if (raw == "fp16") {
    *out = TensorDtype::kFp16;
  } else if (raw == "fp32") {
    *out = TensorDtype::kFp32;
  } else if (raw == "uint8") {
    *out = TensorDtype::kUint8;
  } else if (raw == "int8") {
    *out = TensorDtype::kInt8;
  } else {
    return false;
  }
  return true;
}

// Role validation lives in the static port spec table (manifest/port_spec.h):
// LookupInput / LookupOutput replace the former IsKnownRole / IsTableRole /
// IsKvRole / IsLoraRole / AllowsTable predicates.

bool GraphHasInput(const GraphDecl &graph, const std::string &name) {
  return std::any_of(graph.inputs.begin(), graph.inputs.end(),
                     [&name](const TensorDecl &tensor) { return tensor.name == name; });
}

bool GraphHasOutput(const GraphDecl &graph, const std::string &name) {
  return std::any_of(graph.outputs.begin(), graph.outputs.end(),
                     [&name](const TensorDecl &tensor) { return tensor.name == name; });
}

Step ParseDim(const JsonValue &value, const std::string &what, ShapeDim *dim, std::string *error) {
  int64_t literal = 0;
  if (ReadLiteralInt(value, &literal)) {
    if (literal <= 0) {
      Fail(error, what + " must be a positive integer");
      return Step::kInvalid;
    }
    dim->literal = literal;
    return Step::kOk;
  }
  if (!value.IsString()) {
    Fail(error, what + " must be an integer or an expression");
    return Step::kInvalid;
  }
  dim->is_literal = false;
  const std::string text = value.string_value;
  size_t start = 0;
  while (true) {
    const size_t star = text.find('*', start);
    const std::string term =
      json::Trim(text.substr(start, star == std::string::npos ? std::string::npos : star - start));
    if (term.empty()) {
      Fail(error, what + " has an empty factor");
      return Step::kInvalid;
    }
    if (!IsIdentifier(term)) {
      Fail(error, what + " has an invalid factor '" + term + "': expected an integer or a name");
      return Step::kInvalid;
    }
    dim->terms.push_back(term);
    if (star == std::string::npos) {
      return Step::kOk;
    }
    start = star + 1;
  }
}

// ``image``: the geometry of an image-batch input. The derived shape is
// [patches, in_channels * temporal_patch_size * patch_size * patch_size]; the
// divisibility rules are those of the ``architecture.vision`` geometry.
Step ParseImage(const JsonValue &value, const std::string &what, TensorDecl *tensor, std::string *error) {
  if (!value.IsObject()) {
    Fail(error, what + ": image must be an object");
    return Step::kInvalid;
  }
  ImageDecl image;
  const auto read = [&value, &what, error](const char *key, bool required, int64_t *out) {
    const JsonValue *member = json::Find(value, key);
    if (member == nullptr) {
      if (required) {
        Fail(error, what + ": image." + key + " is required");
        return false;
      }
      return true;
    }
    if (!ReadLiteralInt(*member, out) || *out <= 0 || *out > std::numeric_limits<int32_t>::max()) {
      Fail(error, what + ": image." + key + " must be a positive int32");
      return false;
    }
    return true;
  };
  if (!read("height", true, &image.height) || !read("width", false, &image.width) ||
      !read("patch_size", false, &image.patch_size) ||
      !read("temporal_patch_size", false, &image.temporal_patch_size) ||
      !read("spatial_merge_size", false, &image.spatial_merge_size) ||
      !read("in_channels", false, &image.in_channels)) {
    return Step::kInvalid;
  }
  for (const auto &member : value.object_value) {
    if (member.first != "height" && member.first != "width" && member.first != "patch_size" &&
        member.first != "temporal_patch_size" && member.first != "spatial_merge_size" &&
        member.first != "in_channels") {
      return Unsupported(error, what + " has unsupported image field '" + member.first + "'");
    }
  }
  VisionConfig geometry;
  geometry.image_size = static_cast<int32_t>(image.height);
  geometry.image_width = static_cast<int32_t>(image.width);
  geometry.patch_size = static_cast<int32_t>(image.patch_size);
  geometry.temporal_patch_size = static_cast<int32_t>(image.temporal_patch_size);
  geometry.spatial_merge_size = static_cast<int32_t>(image.spatial_merge_size);
  geometry.in_channels = static_cast<int32_t>(image.in_channels);
  if (!ValidVisionGeometry(geometry)) {
    Fail(error, what + " has inconsistent image geometry");
    return Step::kInvalid;
  }
  const int64_t rows = (image.height / image.patch_size) * (geometry.Width() / image.patch_size);
  const int64_t cols = image.in_channels * image.temporal_patch_size * image.patch_size * image.patch_size;
  tensor->image = image;
  tensor->shape = {{true, rows, {}}, {true, cols, {}}};
  return Step::kOk;
}

Step ParseTensor(const JsonValue &value, bool is_input, const std::string &what, TensorDecl *tensor,
                 std::string *error) {
  if (!value.IsObject()) {
    Fail(error, what + " must be an object");
    return Step::kInvalid;
  }
  const std::string role = json::Trim(json::GetString(value, "role"));
  if (role.empty()) {
    Fail(error, what + " is missing role");
    return Step::kInvalid;
  }
  if (role == kRoleKvCacheOut) {
    Fail(error, what +
                  ": role 'kv_cache_out' is no longer supported; mark the kv_cache input with \"inplace\": true "
                  "and drop the output");
    return Step::kInvalid;
  }
  const InputPortSpec *in_spec = nullptr;
  const OutputPortSpec *out_spec = nullptr;
  if (is_input) {
    in_spec = LookupInput(role);
  } else {
    out_spec = LookupOutput(role);
  }
  if (in_spec == nullptr && out_spec == nullptr) {
    return Unsupported(error, what + " has unknown role '" + role + "'");
  }
  bool inplace = false;
  if (json::Find(value, "inplace") != nullptr) {
    if (!is_input) {
      Fail(error, what + ": inplace is only valid for inputs");
      return Step::kInvalid;
    }
    if (!json::GetBool(value, "inplace", &inplace)) {
      Fail(error, what + ": inplace must be a boolean");
      return Step::kInvalid;
    }
  }
  if (in_spec != nullptr) {
    if (IsInplace(*in_spec) && !inplace) {
      Fail(error, what + ": role '" + role + "' requires \"inplace\": true");
      return Step::kInvalid;
    }
    if (in_spec->feed == Feed::kLora && inplace) {
      Fail(error, what + ": role 'lora' does not support inplace");
      return Step::kInvalid;
    }
  }
  tensor->inplace = inplace;
  if (in_spec != nullptr) {
    tensor->feed = in_spec->feed;
  } else {
    tensor->consume = out_spec->consume;
  }

  const JsonValue *dtype = json::Find(value, "dtype");
  if (dtype == nullptr) {
    if (is_input) {
      Fail(error, what + " is missing dtype");
      return Step::kInvalid;
    }
  } else if (!ParseTensorDtype(*dtype, &tensor->dtype)) {
    return Unsupported(error, what + " has unknown dtype '" + json::GetString(value, "dtype") + "'");
  }

  tensor->name = json::Trim(json::GetString(value, "name"));
  tensor->role = role;
  // ``table`` and ``image`` are input-only declarations.
  const JsonValue *table = json::Find(value, "table");
  const JsonValue *image = json::Find(value, "image");
  if (!is_input) {
    if (table != nullptr || image != nullptr) {
      Fail(error, what + ": table / image are only valid for inputs");
      return Step::kInvalid;
    }
    const JsonValue *output_shape = json::Find(value, "shape");
    if (output_shape != nullptr) {
      if (dtype == nullptr || !output_shape->IsArray() || output_shape->array_value.empty()) {
        Fail(error, what + " requires dtype and a non-empty output shape");
        return Step::kInvalid;
      }
      for (const auto &value_dim : output_shape->array_value) {
        ShapeDim dim;
        const Step status = ParseDim(value_dim, what, &dim, error);
        if (status != Step::kOk) return status;
        tensor->shape.push_back(std::move(dim));
      }
    }
    return Step::kOk;
  }
  if (tensor->name.empty()) {
    Fail(error, what + " is missing name");
    return Step::kInvalid;
  }
  if (in_spec != nullptr && TableAllowed(*in_spec)) {
    if (table == nullptr && NeedsTable(*in_spec)) {
      Fail(error, what + ": role '" + role + "' requires table");
      return Step::kInvalid;
    }
    if (table == nullptr) {
      // Optional table: nothing else to check for this tensor.
    } else if (!table->IsString()) {
      Fail(error, what + ": table must be a string");
      return Step::kInvalid;
    } else {
      tensor->table = json::Trim(table->string_value);
      if (!IsPackageRelativePath(tensor->table)) {
        Fail(error, what + " has an invalid table resource name");
        return Step::kInvalid;
      }
    }
  } else if (table != nullptr) {
    Fail(error, what + ": table is only valid for the table roles");
    return Step::kInvalid;
  }
  const JsonValue *shape = json::Find(value, "shape");
  if (image != nullptr) {
    if (in_spec == nullptr || !in_spec->allows_image) {
      Fail(error, what + ": image is only valid for role 'pixels'");
      return Step::kInvalid;
    }
    if (shape != nullptr) {
      Fail(error, what + " declares both shape and image");
      return Step::kInvalid;
    }
    tensor->has_image = true;
    return ParseImage(*image, what, tensor, error);
  }
  if (shape == nullptr || !shape->IsArray() || shape->array_value.empty()) {
    Fail(error, what + " requires a non-empty shape or an image");
    return Step::kInvalid;
  }
  tensor->shape.clear();
  for (size_t i = 0; i < shape->array_value.size(); ++i) {
    ShapeDim dim;
    const std::string dim_what = what + ".shape[" + std::to_string(i) + "]";
    const Step step = ParseDim(shape->array_value[i], dim_what, &dim, error);
    if (step != Step::kOk) {
      return step;
    }
    tensor->shape.push_back(std::move(dim));
  }
  return Step::kOk;
}

// One entry of ``inputs`` / ``outputs``: a tensor or a ``repeat`` group, which
// is expanded in place so the resulting order is the in-graph order. For
// outputs, \p group stamps the members of a repeat group with the same group
// index (the om packs the whole group into one tensor); -1 elsewhere.
Step ParseGroup(const JsonValue &entry, bool is_input, int32_t group, GraphDecl *graph, std::set<std::string> *names,
                std::string *error) {
  const std::string section = is_input ? "inputs" : "outputs";
  const std::string what = "graph '" + graph->id + "' " + section;
  if (!entry.IsObject()) {
    Fail(error, what + " entries must be objects");
    return Step::kInvalid;
  }
  std::string loop_var;
  int64_t count = 1;
  const JsonValue *repeat = json::Find(entry, "repeat");
  if (repeat == nullptr) {
    // A plain tensor: declared in place.
    TensorDecl tensor;
    const Step step =
      ParseTensor(entry, is_input, what + " tensor '" + json::GetString(entry, "name") + "'", &tensor, error);
    if (step != Step::kOk) {
      return step;
    }
    if (!tensor.name.empty() && !names->insert(tensor.name).second) {
      Fail(error, what + " tensor '" + tensor.name + "': duplicate tensor name");
      return Step::kInvalid;
    }
    if (!is_input && group >= 0) {
      tensor.output_group = group;
    }
    (is_input ? graph->inputs : graph->outputs).push_back(std::move(tensor));
    return Step::kOk;
  }
  if (!repeat->IsObject()) {
    Fail(error, what + ": repeat must be an object");
    return Step::kInvalid;
  }
  loop_var = json::Trim(json::GetString(*repeat, "var"));
  if (!IsIdentifier(loop_var)) {
    Fail(error, what + ": repeat.var must be an identifier");
    return Step::kInvalid;
  }
  const JsonValue *repeat_count = json::Find(*repeat, "count");
  if (repeat_count == nullptr) {
    Fail(error, what + ": repeat.count is required");
    return Step::kInvalid;
  }
  const Step step = ReadCount(*repeat_count, *graph, &count, what + ": repeat.count", error);
  if (step != Step::kOk) {
    return step;
  }
  if (count < 0 || count > kMaxRepeatCount) {
    Fail(error, what + ": repeat.count is out of range");
    return Step::kInvalid;
  }
  const JsonValue *tensors = json::Find(entry, "tensors");
  if (tensors == nullptr || !tensors->IsArray() || tensors->array_value.empty()) {
    Fail(error, what + " requires a non-empty tensors array");
    return Step::kInvalid;
  }
  for (int64_t i = 0; i < count; ++i) {
    for (const JsonValue &tensor_value : tensors->array_value) {
      const std::string tensor_what = what + " tensor '" + json::GetString(tensor_value, "name") + "'";
      TensorDecl tensor;
      const Step step = ParseTensor(tensor_value, is_input, tensor_what, &tensor, error);
      if (step != Step::kOk) {
        return step;
      }
      if (!loop_var.empty()) {
        ReplaceAll(&tensor.name, "{" + loop_var + "}", std::to_string(i));
      }
      if (tensor.name.find('{') != std::string::npos) {
        Fail(error, tensor_what + " has an unsubstituted '{var}'");
        return Step::kInvalid;
      }
      if (!tensor.name.empty() && !names->insert(tensor.name).second) {
        Fail(error, tensor_what + ": duplicate tensor name");
        return Step::kInvalid;
      }
      if (!is_input && group >= 0) {
        // A packed group holds feature planes; other outputs are per-tensor.
        if (tensor.consume != Consume::kFeature) {
          Fail(error, tensor_what + ": a repeat group of outputs must have the feature role");
          return Step::kInvalid;
        }
        tensor.output_group = group;
      }
      (is_input ? graph->inputs : graph->outputs).push_back(std::move(tensor));
    }
  }
  return Step::kOk;
}

/// ``backend_options``: the flat booleans every backend understands.
Step ParseGraphBackendOptions(const JsonValue &backend_options, GraphDecl *graph, const std::string &what,
                              std::string *error) {
  if (!backend_options.IsObject()) {
    Fail(error, what + ": backend_options must be an object");
    return Step::kInvalid;
  }
  for (const auto &option : backend_options.object_value) {
    bool *target = nullptr;
    if (option.first == "extreme_performance") {
      target = &graph->backend_options.extreme_performance;
    } else if (option.first == "extract_sibling_weights") {
      target = &graph->backend_options.extract_sibling_weights;
    } else {
      return Unsupported(error, what + " has unsupported backend option '" + option.first + "'");
    }
    if (!option.second.IsBool()) {
      Fail(error, what + ": backend option '" + option.first + "' must be a boolean");
      return Step::kInvalid;
    }
    *target = option.second.bool_value;
  }
  return Step::kOk;
}

/// ``dims``: the named integers this graph's shapes are built from.
Step ParseGraphDims(const JsonValue &dims, GraphDecl *graph, const std::string &what, std::string *error) {
  if (!dims.IsObject()) {
    Fail(error, what + ": dims must be an object");
    return Step::kInvalid;
  }
  for (const auto &dim : dims.object_value) {
    if (!IsIdentifier(dim.first)) {
      Fail(error, what + ": dim '" + dim.first + "' must be an identifier");
      return Step::kInvalid;
    }
    int64_t dim_value = 0;
    if (!ReadLiteralInt(dim.second, &dim_value) || dim_value <= 0) {
      Fail(error, what + ": dim '" + dim.first + "' must be a positive integer");
      return Step::kInvalid;
    }
    graph->dims.emplace(dim.first, dim_value);
  }
  return Step::kOk;
}

/// One ``options.mrope_section``: exactly three positive int32 axis sections.
Step ParseMropeSection(const JsonValue &value, const std::string &what, int32_t *section_out, std::string *error) {
  constexpr size_t kMropeAxisCount = 3;
  if (!value.IsArray() || value.array_value.size() != kMropeAxisCount) {
    Fail(error, what + ": options.mrope_section must be [t, h, w]");
    return Step::kInvalid;
  }
  for (size_t i = 0; i < kMropeAxisCount; ++i) {
    int64_t section = 0;
    if (!ReadLiteralInt(value.array_value[i], &section) || section <= 0 ||
        section > std::numeric_limits<int32_t>::max()) {
      Fail(error, what + ": options.mrope_section entries must be positive int32");
      return Step::kInvalid;
    }
    section_out[i] = static_cast<int32_t>(section);
  }
  return Step::kOk;
}

/// One ``options.rope_type``: ``mrope`` or ``default``.
Step ParseRopeType(const JsonValue &options, NodeOptions *node_options, const std::string &what, std::string *error) {
  const std::string rope_type = json::Trim(json::GetString(options, "rope_type"));
  if (rope_type == "mrope") {
    node_options->rope_type = RopeType::kMrope;
  } else if (rope_type == "default") {
    node_options->rope_type = RopeType::kDefault;
  } else {
    return Unsupported(error, what + " has unknown option value rope_type '" + rope_type + "'");
  }
  return Step::kOk;
}

/// One ``options.embedding_format``.
Step ParseEmbeddingFormat(const JsonValue &options, NodeOptions *node_options, const std::string &what,
                          std::string *error) {
  const std::string format = json::Lower(json::Trim(json::GetString(options, "embedding_format")));
  if (format == "fp16") {
    node_options->embedding_format = EmbeddingFormat::kFP16;
  } else if (format == "w4a16") {
    node_options->embedding_format = EmbeddingFormat::kW4A16;
  } else if (format == "s16s4") {
    node_options->embedding_format = EmbeddingFormat::kS16S4;
  } else {
    return Unsupported(error, what + " has unknown option value embedding_format '" + format + "'");
  }
  return Step::kOk;
}

/// One ``options.embedding_activation_scale``: positive, only with s16s4.
Step ParseEmbeddingActivationScale(const JsonValue &value, const JsonValue &options, NodeOptions *node_options,
                                   const std::string &what, std::string *error) {
  if (options.object_value.count("embedding_format") == 0) {
    Fail(error, what + ": options.embedding_activation_scale requires embedding_format");
    return Step::kInvalid;
  }
  if (!value.IsNumber() || !std::isfinite(value.number_value) || value.number_value <= 0.0) {
    Fail(error, what + ": options.embedding_activation_scale must be a positive number");
    return Step::kInvalid;
  }
  node_options->embedding_activation_scale = static_cast<float>(value.number_value);
  return Step::kOk;
}

/// One ``options.logical_context_length``: positive int32.
Step ParseLogicalContextLength(const JsonValue &value, NodeOptions *node_options, const std::string &what,
                               std::string *error) {
  int64_t length = 0;
  if (!ReadLiteralInt(value, &length) || length <= 0 || length > INT32_MAX) {
    Fail(error, what + ": options.logical_context_length must be a positive int32");
    return Step::kInvalid;
  }
  node_options->logical_context_length = length;
  return Step::kOk;
}

/// One ``options.mask_token_id``: non-negative int32.
Step ParseMaskTokenId(const JsonValue &value, NodeOptions *node_options, const std::string &what, std::string *error) {
  int64_t token = -1;
  if (!ReadLiteralInt(value, &token) || token < 0 || token > INT32_MAX) {
    Fail(error, what + ": options.mask_token_id must be a non-negative int32");
    return Step::kInvalid;
  }
  node_options->mask_token_id = static_cast<int32_t>(token);
  return Step::kOk;
}

/// ``s16s4`` requires the activation scale; other formats must not set it.
Step ValidateEmbeddingActivationScale(const NodeOptions &node_options, const std::string &what, std::string *error) {
  const bool needs_scale = node_options.embedding_format == EmbeddingFormat::kS16S4;
  const bool has_scale = node_options.embedding_activation_scale > 0.0f;
  if (needs_scale != has_scale) {
    Fail(error, what + (needs_scale ? ": options.embedding_activation_scale is required by embedding_format s16s4"
                                    : ": options.embedding_activation_scale is only valid for embedding_format s16s4"));
    return Step::kInvalid;
  }
  return Step::kOk;
}

/// ``options``: read by the node implementation of ``kind`` only.
Step ParseGraphOptions(const JsonValue &options, GraphDecl *graph, const std::string &what, std::string *error) {
  if (!options.IsObject()) {
    Fail(error, what + ": options must be an object");
    return Step::kInvalid;
  }
  for (const auto &option : options.object_value) {
    Step step = Step::kInvalid;
    if (option.first == "rope_type") {
      step = ParseRopeType(options, &graph->options, what, error);
    } else if (option.first == "mrope_section") {
      step = ParseMropeSection(option.second, what, graph->options.mrope_section, error);
    } else if (option.first == "embedding_format") {
      step = ParseEmbeddingFormat(options, &graph->options, what, error);
    } else if (option.first == "embedding_activation_scale") {
      step = ParseEmbeddingActivationScale(option.second, options, &graph->options, what, error);
    } else if (option.first == "logical_context_length") {
      step = ParseLogicalContextLength(option.second, &graph->options, what, error);
    } else if (option.first == "mask_token_id") {
      step = ParseMaskTokenId(option.second, &graph->options, what, error);
    } else {
      return Unsupported(error, what + " has unsupported option '" + option.first + "'");
    }
    if (step != Step::kOk) {
      return step;
    }
  }
  return ValidateEmbeddingActivationScale(graph->options, what, error);
}

/// ``gears``: the named variable sets a graph is instantiated with.
Step ParseGraphGears(const JsonValue &gears, GraphDecl *graph, const std::string &what, std::string *error) {
  if (!gears.IsObject() || gears.object_value.empty()) {
    Fail(error, what + ": gears must be a non-empty object");
    return Step::kInvalid;
  }
  for (const auto &gear_entry : gears.object_value) {
    const std::string gear_what = what + " gear '" + gear_entry.first + "'";
    if (!gear_entry.second.IsObject() || gear_entry.second.object_value.empty()) {
      Fail(error, gear_what + " must be a non-empty object");
      return Step::kInvalid;
    }
    GearDecl gear;
    for (const auto &var_entry : gear_entry.second.object_value) {
      if (!IsIdentifier(var_entry.first)) {
        Fail(error, gear_what + ": variable '" + var_entry.first + "' must be an identifier");
        return Step::kInvalid;
      }
      int64_t var_value = 0;
      const Step step = ReadCount(var_entry.second, *graph, &var_value, gear_what + "." + var_entry.first, error);
      if (step != Step::kOk) {
        return step;
      }
      if (var_value <= 0) {
        Fail(error, gear_what + "." + var_entry.first + " must be positive");
        return Step::kInvalid;
      }
      // A gear variable overrides the dims in shape terms; refuse the ambiguity.
      if (graph->dims.count(var_entry.first) != 0) {
        Fail(error, gear_what + ": variable '" + var_entry.first + "' shadows a dim of the graph");
        return Step::kInvalid;
      }
      gear.vars.emplace(var_entry.first, var_value);
    }
    graph->gears.emplace(gear_entry.first, std::move(gear));
  }
  graph->has_gears = true;
  return Step::kOk;
}

Step ParseGraph(const JsonValue &value, const std::string &id, GraphDecl *graph, std::string *error) {
  const std::string what = "graph '" + id + "'";
  if (!value.IsObject()) {
    Fail(error, what + " must be an object");
    return Step::kInvalid;
  }
  graph->id = id;
  graph->kind = json::Trim(json::GetString(value, "kind"));
  if (!IsIdentifier(graph->kind)) {
    Fail(error, what + " requires a kind identifier");
    return Step::kInvalid;
  }
  graph->backend = json::Trim(json::GetString(value, "backend"));
  if (graph->backend.empty()) {
    Fail(error, what + " is missing backend");
    return Step::kInvalid;
  }
  // The backend name is not checked here: GraphExecutorFactory decides at
  // Build time which backends exist, so new executors need no parser change.
  graph->file = json::Trim(json::GetString(value, "file"));
  if (!IsPackageRelativePath(graph->file)) {
    Fail(error, what + " has an invalid file resource name");
    return Step::kInvalid;
  }
  graph->weights = json::Trim(json::GetString(value, "weights"));
  if (!graph->weights.empty() && !IsPackageRelativePath(graph->weights)) {
    Fail(error, what + " has an invalid weights resource name");
    return Step::kInvalid;
  }
  const JsonValue *backend_options = json::Find(value, "backend_options");
  if (backend_options != nullptr) {
    const Step step = ParseGraphBackendOptions(*backend_options, graph, what, error);
    if (step != Step::kOk) {
      return step;
    }
  }

  // ``dims``: the named integers this graph's shapes are built from.
  const JsonValue *dims = json::Find(value, "dims");
  if (dims != nullptr) {
    const Step step = ParseGraphDims(*dims, graph, what, error);
    if (step != Step::kOk) {
      return step;
    }
  }

  // ``options``: read by the node implementation of ``kind`` only.
  const JsonValue *options = json::Find(value, "options");
  if (options != nullptr) {
    const Step step = ParseGraphOptions(*options, graph, what, error);
    if (step != Step::kOk) {
      return step;
    }
  }

  const JsonValue *gears = json::Find(value, "gears");
  if (gears != nullptr) {
    const Step step = ParseGraphGears(*gears, graph, what, error);
    if (step != Step::kOk) {
      return step;
    }
  }

  const JsonValue *inputs = json::Find(value, "inputs");
  if (inputs == nullptr || !inputs->IsArray() || inputs->array_value.empty()) {
    Fail(error, what + " requires a non-empty inputs array");
    return Step::kInvalid;
  }
  std::set<std::string> names;
  for (const JsonValue &entry : inputs->array_value) {
    const Step step = ParseGroup(entry, true, -1, graph, &names, error);
    if (step != Step::kOk) {
      return step;
    }
  }
  const JsonValue *outputs = json::Find(value, "outputs");
  if (outputs == nullptr || !outputs->IsArray() || outputs->array_value.empty()) {
    Fail(error, what + " requires a non-empty outputs array");
    return Step::kInvalid;
  }
  names.clear();
  // Every repeat group of outputs is one packed om tensor; stamp its members
  // with a group index so the node can hand out plane views.
  int32_t next_output_group = 0;
  for (const JsonValue &entry : outputs->array_value) {
    const bool grouped = json::Find(entry, "repeat") != nullptr;
    const Step step = ParseGroup(entry, false, grouped ? next_output_group++ : -1, graph, &names, error);
    if (step != Step::kOk) {
      return step;
    }
  }
  // A graph may carry at most one lora input: all adapters are merged into a
  // single flat tensor at export time.
  int lora_count = 0;
  for (const TensorDecl &tensor : graph->inputs) {
    if (tensor.feed == Feed::kLora) {
      ++lora_count;
    }
  }
  if (lora_count > 1) {
    Fail(error, what + " declares " + std::to_string(lora_count) +
                  " lora inputs; at most one is allowed (merge all adapters into one tensor)");
    return Step::kInvalid;
  }
  return Step::kOk;
}

Step ParseStage(const JsonValue &value, const std::string &pipeline_id, const GraphManifest &manifest, StageDecl *stage,
                std::set<std::string> *stage_ids, std::string *error) {
  const std::string what = "pipeline '" + pipeline_id + "' stage '" + json::GetString(value, "id") + "'";
  if (!value.IsObject()) {
    Fail(error, what + " must be an object");
    return Step::kInvalid;
  }
  stage->id = json::Trim(json::GetString(value, "id"));
  if (stage->id.empty() || !stage_ids->insert(stage->id).second) {
    Fail(error, what + " has a missing or duplicate id");
    return Step::kInvalid;
  }
  stage->graph = json::Trim(json::GetString(value, "graph"));
  const GraphDecl *graph = FindGraph(manifest, stage->graph);
  if (graph == nullptr) {
    Fail(error, what + " references unknown graph '" + stage->graph + "'");
    return Step::kInvalid;
  }
  stage->gear = json::Trim(json::GetString(value, "gear"));
  if (graph->has_gears) {
    if (graph->gears.count(stage->gear) == 0) {
      Fail(error, what + " references unknown gear '" + stage->gear + "'");
      return Step::kInvalid;
    }
  } else if (!stage->gear.empty()) {
    Fail(error, what + ": graph '" + stage->graph + "' has no gears");
    return Step::kInvalid;
  }

  const std::string iterate = json::Trim(json::GetString(value, "iterate"));
  if (iterate == "once") {
    stage->iterate = IterationMode::kOnce;
  } else if (iterate == "per_image") {
    stage->iterate = IterationMode::kPerImage;
  } else if (iterate == "per_chunk") {
    stage->iterate = IterationMode::kPerChunk;
  } else if (iterate == "per_step") {
    stage->iterate = IterationMode::kPerStep;
  } else {
    return Unsupported(error, what + " has unknown iterate '" + iterate + "'");
  }

  const JsonValue *when = json::Find(value, "when");
  if (when != nullptr) {
    const std::string condition = json::Trim(when->IsString() ? when->string_value : std::string());
    if (condition == "has_images") {
      stage->when = StageCondition::kHasImages;
    } else {
      return Unsupported(error, what + " has unknown when '" + condition + "'");
    }
  }
  return Step::kOk;
}

Step ParseBinding(const JsonValue &value, const std::string &pipeline_id, BindingDecl *binding,
                  std::set<std::string> *binding_ids, std::string *error) {
  const std::string what = "pipeline '" + pipeline_id + "' binding '" + json::GetString(value, "id") + "'";
  if (!value.IsObject()) {
    Fail(error, what + " must be an object");
    return Step::kInvalid;
  }
  binding->id = json::Trim(json::GetString(value, "id"));
  if (binding->id.empty() || !binding_ids->insert(binding->id).second) {
    Fail(error, what + " has a missing or duplicate id");
    return Step::kInvalid;
  }
  const JsonValue *from = json::Find(value, "from");
  if (from == nullptr || !from->IsObject()) {
    Fail(error, what + " requires a from object");
    return Step::kInvalid;
  }
  binding->from_stage = json::Trim(json::GetString(*from, "stage"));
  binding->from_output = json::Trim(json::GetString(*from, "output"));
  const JsonValue *to = json::Find(value, "to");
  if (to == nullptr || !to->IsObject()) {
    Fail(error, what + " requires a to object");
    return Step::kInvalid;
  }
  binding->to_stage = json::Trim(json::GetString(*to, "stage"));
  binding->to_input = json::Trim(json::GetString(*to, "input"));
  if (binding->from_stage.empty() || binding->from_output.empty() || binding->to_stage.empty() ||
      binding->to_input.empty()) {
    Fail(error, what + ": from.stage / from.output / to.stage / to.input are required");
    return Step::kInvalid;
  }
  const std::string mode = json::Trim(json::GetString(value, "mode"));
  if (mode.empty() || mode == "scatter_rows") {
    binding->mode = BindingMode::kScatterRows;
  } else if (mode == "whole") {
    binding->mode = BindingMode::kWhole;
  } else {
    return Unsupported(error, what + " has unknown mode '" + mode + "'");
  }

  const JsonValue *expand = json::Find(value, "expand");
  if (expand == nullptr) {
    return Step::kOk;
  }
  if (!expand->IsObject()) {
    Fail(error, what + ": expand must be an object");
    return Step::kInvalid;
  }
  binding->expand_var = json::Trim(json::GetString(*expand, "var"));
  if (!IsIdentifier(binding->expand_var)) {
    Fail(error, what + ": expand.var must be an identifier");
    return Step::kInvalid;
  }
  const JsonValue *count = json::Find(*expand, "count");
  if (count == nullptr) {
    Fail(error, what + ": expand.count is required");
    return Step::kInvalid;
  }
  // Resolved against the dims of the target graph in ValidateBinding.
  // A literal is final; a dim name is resolved against the target graph in ValidateBinding.
  if (ReadLiteralInt(*count, &binding->expand_count)) {
    binding->expand_dim.clear();
  } else if (count->IsString() && IsIdentifier(json::Trim(count->string_value))) {
    binding->expand_count = 0;
    binding->expand_dim = json::Trim(count->string_value);
  } else {
    Fail(error, what + ": expand.count must be a positive integer or a dim of the target graph");
    return Step::kInvalid;
  }
  binding->has_expand = true;
  return Step::kOk;
}

// Cross-checks a binding against the stages and graphs it references.
bool ValidateBinding(BindingDecl *binding, const PipelineDecl &pipeline, const GraphManifest &manifest,
                     std::string *error) {
  const std::string what = "pipeline '" + pipeline.id + "' binding '" + binding->id + "'";
  const auto by_from = [binding](const StageDecl &stage) { return stage.id == binding->from_stage; };
  const auto by_to = [binding](const StageDecl &stage) { return stage.id == binding->to_stage; };
  const auto from_stage = std::find_if(pipeline.stages.begin(), pipeline.stages.end(), by_from);
  if (from_stage == pipeline.stages.end()) {
    return Fail(error, what + " references an unknown stage '" + binding->from_stage + "'");
  }
  const auto to_stage = std::find_if(from_stage + 1, pipeline.stages.end(), by_to);
  if (to_stage == pipeline.stages.end()) {
    return Fail(error, what + ": target stage '" + binding->to_stage + "' is unknown or does not run after '" +
                         binding->from_stage + "'");
  }
  const GraphDecl *from_graph_ptr = FindGraph(manifest, from_stage->graph);
  const GraphDecl *to_graph_ptr = FindGraph(manifest, to_stage->graph);
  if (from_graph_ptr == nullptr || to_graph_ptr == nullptr) {
    return Fail(error, what + " references an unknown graph");
  }
  const GraphDecl &from_graph = *from_graph_ptr;
  const GraphDecl &to_graph = *to_graph_ptr;
  if (!binding->has_expand) {
    if (!GraphHasOutput(from_graph, binding->from_output)) {
      return Fail(error, what + ": graph '" + from_graph.id + "' has no output '" + binding->from_output + "'");
    }
    if (!GraphHasInput(to_graph, binding->to_input)) {
      return Fail(error, what + ": graph '" + to_graph.id + "' has no input '" + binding->to_input + "'");
    }
    return true;
  }
  // Expand duplicates the edge: the {var} of from.output and to.input is
  // substituted with the same index, so both endpoints must be templates.
  if (!binding->expand_dim.empty()) {
    const auto dim = to_graph.dims.find(binding->expand_dim);
    if (dim == to_graph.dims.end()) {
      return Fail(error, what + ": graph '" + to_graph.id + "' has no dim '" + binding->expand_dim + "'");
    }
    binding->expand_count = dim->second;
  }
  if (binding->expand_count <= 0) {
    return Fail(error, what + ": expand.count must be positive");
  }
  const std::string placeholder = "{" + binding->expand_var + "}";
  if (binding->from_output.find(placeholder) == std::string::npos) {
    return Fail(error, what + ": from.output must contain '" + placeholder + "' when expand is set");
  }
  if (binding->to_input.find(placeholder) == std::string::npos) {
    return Fail(error, what + ": to.input must contain '" + placeholder + "' when expand is set");
  }
  for (int64_t i = 0; i < binding->expand_count; ++i) {
    std::string name = binding->from_output;
    ReplaceAll(&name, placeholder, std::to_string(i));
    if (!GraphHasOutput(from_graph, name)) {
      return Fail(error, what + ": graph '" + from_graph.id + "' has no output '" + name + "'");
    }
    name = binding->to_input;
    ReplaceAll(&name, placeholder, std::to_string(i));
    if (!GraphHasInput(to_graph, name)) {
      return Fail(error, what + ": graph '" + to_graph.id + "' has no input '" + name + "'");
    }
  }
  return true;
}

// Reads one side of a sharing declaration: a non-empty array of input names.
bool ParseSharingInputs(const JsonValue &side, const std::string &field, const std::string &what,
                        std::vector<std::string> *names, std::string *error) {
  const JsonValue *array = json::Find(side, "inputs");
  if (array == nullptr || !array->IsArray() || array->array_value.empty()) {
    return Fail(error, what + ": " + field + " must be a non-empty array");
  }
  for (const JsonValue &item : array->array_value) {
    if (!item.IsString() || json::Trim(item.string_value).empty()) {
      return Fail(error, what + ": " + field + " entries must be non-empty strings");
    }
    names->push_back(json::Trim(item.string_value));
  }
  return true;
}

Step ParseSharing(const JsonValue &value, const std::string &pipeline_id, SharingDecl *sharing,
                  std::set<std::string> *sharing_ids, std::string *error) {
  const std::string what = "pipeline '" + pipeline_id + "' sharing '" + json::GetString(value, "id") + "'";
  if (!value.IsObject()) {
    Fail(error, what + " must be an object");
    return Step::kInvalid;
  }
  sharing->id = json::Trim(json::GetString(value, "id"));
  if (sharing->id.empty() || !sharing_ids->insert(sharing->id).second) {
    Fail(error, what + " has a missing or duplicate id");
    return Step::kInvalid;
  }
  const JsonValue *from = json::Find(value, "from");
  const JsonValue *to = json::Find(value, "to");
  if (from == nullptr || !from->IsObject() || to == nullptr || !to->IsObject()) {
    Fail(error, what + " requires from / to objects");
    return Step::kInvalid;
  }
  sharing->from_stage = json::Trim(json::GetString(*from, "stage"));
  sharing->to_stage = json::Trim(json::GetString(*to, "stage"));
  if (sharing->from_stage.empty() || sharing->to_stage.empty()) {
    Fail(error, what + ": from.stage / to.stage are required");
    return Step::kInvalid;
  }
  if (!ParseSharingInputs(*from, "from.inputs", what, &sharing->from_inputs, error) ||
      !ParseSharingInputs(*to, "to.inputs", what, &sharing->to_inputs, error)) {
    return Step::kInvalid;
  }
  return Step::kOk;
}

const TensorDecl *FindGraphInput(const GraphDecl &graph, const std::string &name) {
  for (const TensorDecl &input : graph.inputs) {
    if (input.name == name) {
      return &input;
    }
  }
  return nullptr;
}

// One from/to input pair of a sharing: both sides must declare the very same
// content contract, so either graph's providers can fill the aliased buffer.
/// One side of a sharing entry: a graph and the input name it references.
struct SharedInputSide {
  const GraphDecl *graph = nullptr;
  const std::string *name = nullptr;
};

/// The two sides of one sharing entry, before the inputs are resolved.
struct SharedInputSpec {
  SharedInputSide from;
  SharedInputSide to;
};

/// The resolved graph inputs of one sharing entry.
struct SharedInputPair {
  const TensorDecl *from = nullptr;
  const TensorDecl *to = nullptr;
};

/// Resolves both sides of a sharing entry to their graph inputs.
bool LookupSharedInputs(const SharedInputSpec &spec, const std::string &what, std::string *error,
                        SharedInputPair *pair) {
  pair->from = FindGraphInput(*spec.from.graph, *spec.from.name);
  if (pair->from == nullptr) {
    return Fail(error, what + ": graph '" + spec.from.graph->id + "' has no input '" + *spec.from.name + "'");
  }
  pair->to = FindGraphInput(*spec.to.graph, *spec.to.name);
  if (pair->to == nullptr) {
    return Fail(error, what + ": graph '" + spec.to.graph->id + "' has no input '" + *spec.to.name + "'");
  }
  return true;
}

/// The feed-side constraints: shared inputs must agree in role and dtype and
/// must not be a lora feed (LoRA is bound per graph, not via sharing). Inplace
/// (KV cache) and constant-table inputs may be shared across graphs.
bool ValidateSharedInputFeed(const TensorDecl &from_input, const TensorDecl &to_input, const std::string &what,
                             std::string *error) {
  if (from_input.role != to_input.role) {
    return Fail(
      error, what + ": shared inputs must have the same role ('" + from_input.role + "' vs '" + to_input.role + "')");
  }
  if (from_input.feed == Feed::kLora) {
    return Fail(error, what + ": lora inputs cannot be shared across graphs");
  }
  if (from_input.dtype != to_input.dtype) {
    return Fail(error, what + ": shared inputs must have the same dtype");
  }
  return true;
}

bool ValidateSharedInputPair(const SharedInputSpec &spec, const std::string &what, std::string *error) {
  SharedInputPair pair;
  if (!LookupSharedInputs(spec, what, error, &pair)) {
    return false;
  }
  if (!ValidateSharedInputFeed(*pair.from, *pair.to, what, error)) {
    return false;
  }
  const InputPortSpec *from_spec = LookupInput(pair.from->role);
  if (from_spec != nullptr && TableAllowed(*from_spec) &&
      (pair.from->table.empty() || pair.from->table != pair.to->table)) {
    return Fail(error, what + ": shared table inputs must reference the same table on both sides ('" +
                         pair.from->table + "' vs '" + pair.to->table + "')");
  }
  return true;
}

// Cross-checks one sharing against the stages and graphs it references. The
// per-gear resolved shape equality is checked in Pipeline::PlanSharing.
bool ValidateSharing(const SharingDecl &sharing, const PipelineDecl &pipeline, const GraphManifest &manifest,
                     std::string *error) {
  const std::string what = "pipeline '" + pipeline.id + "' sharing '" + sharing.id + "'";
  const auto by_from = [&sharing](const StageDecl &stage) { return stage.id == sharing.from_stage; };
  const auto by_to = [&sharing](const StageDecl &stage) { return stage.id == sharing.to_stage; };
  const auto from_stage = std::find_if(pipeline.stages.begin(), pipeline.stages.end(), by_from);
  if (from_stage == pipeline.stages.end()) {
    return Fail(error, what + " references an unknown stage '" + sharing.from_stage + "'");
  }
  const auto to_stage = std::find_if(from_stage + 1, pipeline.stages.end(), by_to);
  if (to_stage == pipeline.stages.end()) {
    return Fail(error, what + ": target stage '" + sharing.to_stage + "' is unknown or does not run after '" +
                         sharing.from_stage + "'");
  }
  if (from_stage->graph == to_stage->graph) {
    return Fail(error, what + ": stages of one graph already share their inputs");
  }
  const GraphDecl *from_graph = FindGraph(manifest, from_stage->graph);
  const GraphDecl *to_graph = FindGraph(manifest, to_stage->graph);
  if (from_graph == nullptr || to_graph == nullptr) {
    return Fail(error, what + " references an unknown graph");
  }
  if (sharing.from_inputs.size() != sharing.to_inputs.size()) {
    return Fail(error, what + ": from.inputs and to.inputs must have the same length");
  }
  for (size_t i = 0; i < sharing.from_inputs.size(); ++i) {
    const SharedInputSpec spec{{from_graph, &sharing.from_inputs[i]}, {to_graph, &sharing.to_inputs[i]}};
    if (!ValidateSharedInputPair(spec, what, error)) {
      return false;
    }
  }
  return true;
}

/// The manifest and pipeline a parse pass fills, plus its shared failure sink.
struct PipelineParseContext {
  const GraphManifest *manifest = nullptr;
  PipelineDecl *pipeline = nullptr;
  std::string *error = nullptr;
};

// Parses and validates one sharing entry, then appends it to the pipeline.
Step ParseOneSharing(const JsonValue &entry, const std::string &what, const std::string &id, PipelineParseContext *ctx,
                     std::set<std::string> *sharing_ids) {
  SharingDecl decl;
  const Step step = ParseSharing(entry, id, &decl, sharing_ids, ctx->error);
  if (step != Step::kOk) {
    return step;
  }
  if (!ValidateSharing(decl, *ctx->pipeline, *ctx->manifest, ctx->error)) {
    return Step::kInvalid;
  }
  ctx->pipeline->sharing.push_back(std::move(decl));
  return Step::kOk;
}

// The pipeline-level ``sharing`` list: zero-copy cross-graph input aliasing,
// one validated entry per pair of graph inputs.
Step ParseSharingList(const JsonValue &value, const std::string &what, const std::string &id,
                      PipelineParseContext *ctx) {
  if (!value.IsArray()) {
    Fail(ctx->error, what + ": sharing must be an array");
    return Step::kInvalid;
  }
  std::set<std::string> sharing_ids;
  for (const JsonValue &entry : value.array_value) {
    const Step step = ParseOneSharing(entry, what, id, ctx, &sharing_ids);
    if (step != Step::kOk) {
      return step;
    }
  }
  return Step::kOk;
}

Step ParsePipeline(const JsonValue &value, const std::string &id, const GraphManifest &manifest, PipelineDecl *pipeline,
                   std::string *error) {
  const std::string what = "pipeline '" + id + "'";
  if (!value.IsObject()) {
    Fail(error, what + " must be an object");
    return Step::kInvalid;
  }
  pipeline->id = id;
  // Request-protocol fields live in the ``request`` block; the pipeline body
  // only carries scheduling (stages) and dataflow (bindings).
  const JsonValue *request = json::Find(value, "request");
  if (request == nullptr || !request->IsObject()) {
    if (json::Find(value, "instruction") != nullptr || json::Find(value, "image_tokens") != nullptr) {
      Fail(error, what + ": instruction / image_tokens moved into a 'request' object; re-export the package");
      return Step::kInvalid;
    }
    Fail(error, what + " requires a request object");
    return Step::kInvalid;
  }
  pipeline->instruction = json::GetString(*request, "instruction");
  const JsonValue *image_tokens = json::Find(*request, "image_tokens");
  if (image_tokens != nullptr) {
    constexpr size_t kImageTokenFieldCount = 3;  // image / vision_start / vision_end
    if (!image_tokens->IsObject()) {
      Fail(error, what + ": image_tokens must be an object");
      return Step::kInvalid;
    }
    if (image_tokens->object_value.size() != kImageTokenFieldCount) {
      Fail(error, what + ": image_tokens must have exactly image / vision_start / vision_end");
      return Step::kInvalid;
    }
    const auto read = [image_tokens, &what, error](const char *key, int32_t *out) {
      const JsonValue *member = json::Find(*image_tokens, key);
      int64_t id_value = 0;
      if (member == nullptr || !ReadLiteralInt(*member, &id_value) || id_value <= 0 ||
          id_value > std::numeric_limits<int32_t>::max()) {
        Fail(error, what + ": image_tokens." + key + " must be a positive int32");
        return false;
      }
      *out = static_cast<int32_t>(id_value);
      return true;
    };
    if (!read("image", &pipeline->image_tokens.image) || !read("vision_start", &pipeline->image_tokens.vision_start) ||
        !read("vision_end", &pipeline->image_tokens.vision_end)) {
      return Step::kInvalid;
    }
    pipeline->has_image_tokens = true;
  }
  const JsonValue *stages = json::Find(value, "stages");
  if (stages == nullptr || !stages->IsArray() || stages->array_value.empty()) {
    Fail(error, what + " requires a non-empty stages array");
    return Step::kInvalid;
  }
  std::set<std::string> stage_ids;
  for (const JsonValue &entry : stages->array_value) {
    StageDecl stage;
    const Step step = ParseStage(entry, id, manifest, &stage, &stage_ids, error);
    if (step != Step::kOk) {
      return step;
    }
    pipeline->stages.push_back(std::move(stage));
  }
  const JsonValue *bindings = json::Find(value, "bindings");
  if (bindings == nullptr) {
    return Step::kOk;
  }
  if (!bindings->IsArray()) {
    Fail(error, what + ": bindings must be an array");
    return Step::kInvalid;
  }
  std::set<std::string> binding_ids;
  for (const JsonValue &entry : bindings->array_value) {
    BindingDecl binding;
    const Step step = ParseBinding(entry, id, &binding, &binding_ids, error);
    if (step != Step::kOk) {
      return step;
    }
    if (!ValidateBinding(&binding, *pipeline, manifest, error)) {
      return Step::kInvalid;
    }
    pipeline->bindings.push_back(std::move(binding));
  }
  const JsonValue *sharing = json::Find(value, "sharing");
  if (sharing != nullptr) {
    PipelineParseContext ctx{&manifest, pipeline, error};
    const Step step = ParseSharingList(*sharing, what, id, &ctx);
    if (step != Step::kOk) {
      return step;
    }
  }
  return Step::kOk;
}

bool IsRegularFile(const std::string &path) {
  struct stat st {};
  return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool HasKv(const MslPackageReader &reader, const char *key) {
  return std::any_of(reader.kv().begin(), reader.kv().end(), [key](const MslKvValue &item) { return item.key == key; });
}

// Reads the LoRA contract of a base package from its KV region. The contract
// is optional as a whole: a package without ``lora.present`` runs without
// LoRA. Once present is set every field is required, so a half-declared
// contract fails at Load instead of surfacing as NOT_SUPPORTED at
// MSLLMSetLora. The 64-hex-digit shape of lora_id is checked together with
// the adapter at Build (lora_package).
MSLlmStatus ReadLoraKv(const MslPackageReader &reader, GraphManifest *manifest, std::string *error_message) {
  bool present = false;
  if (!reader.GetKvBool(msl_format::key::kLoraPresent, &present)) {
    // Absent is the normal case for a model exported without LoRA; a value
    // stored with another type is a malformed contract.
    if (HasKv(reader, msl_format::key::kLoraPresent)) {
      Fail(error_message, "lora.present must be a bool");
      return MSLLM_ERROR_INVALID_ARGS;
    }
    return MSLLM_SUCCESS;
  }
  if (!present) {
    return MSLLM_SUCCESS;
  }
  LoraConfig lora;
  lora.present = true;
  if (!reader.GetKvString(msl_format::key::kLoraInputName, &lora.input_name) || lora.input_name.empty()) {
    Fail(error_message, "lora.input_name must be a non-empty string");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  // The exporter writes lora.total_bytes as uint32 or uint64.
  uint64_t total_bytes = 0;
  uint32_t narrow_total_bytes = 0;
  if (reader.GetKvUint64(msl_format::key::kLoraTotalBytes, &total_bytes)) {
    lora.total_bytes = total_bytes;
  } else if (reader.GetKvUint32(msl_format::key::kLoraTotalBytes, &narrow_total_bytes)) {
    lora.total_bytes = narrow_total_bytes;
  } else {
    Fail(error_message, "lora.total_bytes must be a uint32 or uint64");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (lora.total_bytes == 0) {
    Fail(error_message, "lora.total_bytes must be positive");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  uint32_t rank = 0;
  if (!reader.GetKvUint32(msl_format::key::kLoraRank, &rank) || rank == 0 ||
      rank > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
    Fail(error_message, "lora.rank must be a positive uint32");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  lora.rank = static_cast<int32_t>(rank);
  std::string lora_id;
  if (!reader.GetKvString(msl_format::key::kLoraId, &lora_id) || lora_id.empty()) {
    Fail(error_message, "lora_id must be a non-empty string");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  manifest->lora = lora;
  manifest->lora_id = lora_id;
  return MSLLM_SUCCESS;
}

}  // namespace

bool ValidVisionGeometry(const VisionConfig &v) {
  constexpr int kRgbChannels = 3;
  const int patch = v.patch_size;
  const int merge = v.spatial_merge_size;
  if (patch <= 0 || merge <= 0 || v.temporal_patch_size <= 0 || v.in_channels != kRgbChannels || v.image_size <= 0 ||
      v.image_width < 0 || v.image_size % patch != 0 || v.Width() % patch != 0) {
    return false;
  }
  const int rows = v.image_size / patch;
  const int cols = v.Width() / patch;
  const int limit = std::numeric_limits<int32_t>::max();
  // The vision graph's input shape is [rows * cols, channels * temporal * patch * patch].
  return rows % merge == 0 && cols % merge == 0 && rows <= limit / cols &&
         patch <= limit / patch / v.in_channels / v.temporal_patch_size;
}

// One ``generation.<field>`` token id array: integers, unique, non-negative.
bool ParseTokenIdArray(const JsonValue &policy, const std::string &field, std::vector<int32_t> *out,
                       std::string *error) {
  const JsonValue *value = json::Find(policy, field);
  if (value == nullptr) {
    return true;
  }
  if (!value->IsArray()) {
    if (error != nullptr) {
      *error = "generation." + field + " must be an array";
    }
    return false;
  }

  std::unordered_set<int32_t> seen;
  for (const auto &entry : value->array_value) {
    const double number = entry.number_value;
    if (!entry.IsNumber() || !std::isfinite(number) || std::trunc(number) != number || number < 0.0 ||
        number > static_cast<double>(std::numeric_limits<int32_t>::max())) {
      if (error != nullptr) {
        *error = "generation." + field + " must contain non-negative integer token IDs";
      }
      return false;
    }
    const int32_t token_id = static_cast<int32_t>(number);
    if (!seen.insert(token_id).second) {
      if (error != nullptr) {
        *error = "generation." + field + " contains duplicate token IDs";
      }
      return false;
    }
    out->push_back(token_id);
  }
  return true;
}

bool ParseGenerationPolicy(const JsonValue &root, GenerationPolicy *policy, std::string *error) {
  const JsonValue *generation = json::Find(root, "generation");
  if (generation == nullptr) {
    return true;
  }
  if (!generation->IsObject()) {
    if (error != nullptr) {
      *error = "manifest generation policy must be an object";
    }
    return false;
  }

  policy->present = true;
  if (!ParseTokenIdArray(*generation, "stop_token_ids", &policy->stop_token_ids, error) ||
      !ParseTokenIdArray(*generation, "suppress_token_ids", &policy->suppress_token_ids, error)) {
    return false;
  }

  std::unordered_set<int32_t> stop_ids(policy->stop_token_ids.begin(), policy->stop_token_ids.end());
  for (int32_t token_id : policy->suppress_token_ids) {
    if (stop_ids.find(token_id) != stop_ids.end()) {
      if (error != nullptr) {
        *error = "generation stop and suppress token IDs must not overlap";
      }
      return false;
    }
  }
  return true;
}

bool IsPackageRelativePath(const std::string &path) {
  if (path.empty() || path.front() == '/' || path.front() == '\\' || path.find(':') != std::string::npos) {
    return false;
  }
  size_t start = 0;
  while (start <= path.size()) {
    const size_t end = path.find_first_of("/\\", start);
    const std::string component = path.substr(start, end == std::string::npos ? std::string::npos : end - start);
    if (component == "..") {
      return false;
    }
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  return true;
}

bool ResolvePackagePath(const std::string &package_root, const std::string &candidate, std::string *resolved) {
  if (resolved == nullptr || package_root.empty()) {
    return false;
  }
  if (!IsPackageRelativePath(candidate)) {
    return false;
  }
  // Build a clean concatenation: package_root + "/" + candidate.
  std::string combined = package_root;
  if (combined.back() != '/' && combined.back() != '\\') {
    combined.push_back('/');
  }
  combined.append(candidate);
  // Canonicalise (realpath) to resolve symlinks and "."
  const std::unique_ptr<char, void (*)(void *)> real(::realpath(combined.c_str(), nullptr), std::free);
  if (real == nullptr) {
    return false;  // path does not exist or is inaccessible
  }
  *resolved = real.get();
  // Verify the resolved path is inside package_root.
  // Canonicalise the root separately.
  const std::unique_ptr<char, void (*)(void *)> root_real(::realpath(package_root.c_str(), nullptr), std::free);
  if (root_real != nullptr) {
    std::string root_str(root_real.get());
    if (!root_str.empty() && root_str.back() != '/') {
      root_str.push_back('/');
    }
    bool inside = resolved->size() >= root_str.size() && resolved->compare(0, root_str.size(), root_str) == 0;
    return inside;
  }
  // Fallback: prefix match against the non-canonicalised root.
  return resolved->size() >= package_root.size() && resolved->compare(0, package_root.size(), package_root) == 0;
}

// Manifest schema version accepted at load.  v1 is the baseline; unknown
// values are rejected in ParseGraphManifest (MSLLM_ERROR_NOT_SUPPORTED), so a
// package written for a different schema fails fast instead of being silently
// misread.
inline constexpr char kManifestFormatVersion[] = "1.0";
inline constexpr char kManifestEntryName[] = "manifest.json";

size_t TensorDtypeSize(TensorDtype dtype) {
  constexpr size_t kWordBytes = 4;
  constexpr size_t kHalfBytes = 2;
  constexpr size_t kByteBytes = 1;
  switch (dtype) {
    case TensorDtype::kInt32:
    case TensorDtype::kFp32:
      return kWordBytes;
    case TensorDtype::kFp16:
      return kHalfBytes;
    case TensorDtype::kUint8:
    case TensorDtype::kInt8:
      return kByteBytes;
  }
  return 0;
}

bool ResolveInputShapes(const GraphDecl &graph, const std::string &gear, std::vector<std::vector<int64_t>> *shapes,
                        std::string *error_message) {
  if (shapes == nullptr) {
    return Fail(error_message, "shape output is null");
  }
  std::map<std::string, int64_t> no_vars;
  const GearDecl *gear_decl = nullptr;
  if (graph.has_gears) {
    const auto it = graph.gears.find(gear);
    if (it == graph.gears.end()) {
      return Fail(error_message, "graph '" + graph.id + "' has no gear '" + gear + "'");
    }
    gear_decl = &it->second;
  } else if (!gear.empty()) {
    return Fail(error_message, "graph '" + graph.id + "' has no gears");
  }
  const std::map<std::string, int64_t> &vars = gear_decl != nullptr ? gear_decl->vars : no_vars;

  std::vector<std::vector<int64_t>> resolved;
  resolved.reserve(graph.inputs.size());
  for (const TensorDecl &tensor : graph.inputs) {
    std::vector<int64_t> dims;
    for (const ShapeDim &dim : tensor.shape) {
      int64_t product = 1;
      if (dim.is_literal) {
        product = dim.literal;
      } else {
        for (const std::string &term : dim.terms) {
          // A gear variable first, then a dim of the graph.
          int64_t factor = 0;
          const auto var = vars.find(term);
          if (var != vars.end()) {
            factor = var->second;
          } else {
            const auto dim_value = graph.dims.find(term);
            if (dim_value == graph.dims.end()) {
              return Fail(error_message, "graph '" + graph.id + "' input '" + tensor.name +
                                           "' references unknown name '" + term + "'");
            }
            factor = dim_value->second;
          }
          if (factor <= 0 || product > std::numeric_limits<int64_t>::max() / factor) {
            return Fail(error_message,
                        "graph '" + graph.id + "' input '" + tensor.name + "' has a non-positive or overflowing shape");
          }
          product *= factor;
        }
      }
      dims.push_back(product);
    }
    resolved.push_back(std::move(dims));
  }
  *shapes = std::move(resolved);
  return true;
}

MSLlmStatus ParseGraphManifest(const std::string &content, GraphManifest *manifest, std::string *error_message) {
  if (manifest == nullptr) {
    Fail(error_message, "manifest output is null");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  if (content.empty()) {
    Fail(error_message, "manifest content is empty");
    return MSLLM_ERROR_IO;
  }
  JsonValue root;
  std::string parse_error;
  if (!json::JsonParser(content).Parse(&root, &parse_error) || !root.IsObject()) {
    Fail(error_message, "invalid manifest JSON: " + parse_error);
    return MSLLM_ERROR_INVALID_ARGS;
  }

  GraphManifest parsed;
  parsed.format_version = json::Trim(json::GetString(root, "format_version"));
  if (parsed.format_version != kManifestFormatVersion) {
    Fail(error_message, "unsupported manifest format_version '" + parsed.format_version + "'");
    return MSLLM_ERROR_NOT_SUPPORTED;
  }

  const JsonValue *model = json::Find(root, "model");
  if (model == nullptr || !model->IsObject()) {
    Fail(error_message, "model section is required");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  parsed.model_name = json::Trim(json::GetString(*model, "name"));
  parsed.model_version = json::Trim(json::GetString(*model, "version"));
  parsed.task = json::Trim(json::GetString(*model, "task"));
  if (parsed.task != "generation" && parsed.task != "embedding") {
    Fail(error_message, "unsupported model.task '" + parsed.task + "'");
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  parsed.tokenizer = json::Trim(json::GetString(*model, "tokenizer"));
  if (!parsed.tokenizer.empty() && !IsPackageRelativePath(parsed.tokenizer)) {
    Fail(error_message, "model.tokenizer is an invalid resource name");
    return MSLLM_ERROR_INVALID_ARGS;
  }

  const JsonValue *graphs = json::Find(root, "graphs");
  if (graphs == nullptr || !graphs->IsArray() || graphs->array_value.empty()) {
    Fail(error_message, "graphs section must be a non-empty array");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  bool has_mrope = false;
  bool has_image_input = false;
  std::set<std::string> graph_ids;
  for (const JsonValue &item : graphs->array_value) {
    GraphDecl graph;
    const std::string graph_id = json::Trim(json::GetString(item, "id"));
    if (graph_id.empty() || !IsIdentifier(graph_id) || !graph_ids.insert(graph_id).second) {
      Fail(error_message, "graphs section has a missing or duplicate id '" + graph_id + "'");
      return MSLLM_ERROR_INVALID_ARGS;
    }
    const Step step = ParseGraph(item, graph_id, &graph, error_message);
    if (step != Step::kOk) {
      return step == Step::kUnsupported ? MSLLM_ERROR_NOT_SUPPORTED : MSLLM_ERROR_INVALID_ARGS;
    }
    has_mrope = has_mrope || graph.options.rope_type == RopeType::kMrope;
    // Every gear must give every declared input a concrete positive shape.
    std::vector<std::string> gear_names = {""};
    if (graph.has_gears) {
      gear_names.clear();
      for (const auto &gear : graph.gears) {
        gear_names.push_back(gear.first);
      }
    }
    std::vector<std::vector<int64_t>> shapes;
    for (const std::string &gear_name : gear_names) {
      if (!ResolveInputShapes(graph, gear_name, &shapes, error_message)) {
        return MSLLM_ERROR_INVALID_ARGS;
      }
    }
    for (const TensorDecl &tensor : graph.inputs) {
      has_image_input = has_image_input || tensor.has_image;
    }
    parsed.graphs.push_back(std::move(graph));
  }
  // The t / h / w positions of an image token come from the image geometry of a ``pixels`` input.
  if (has_mrope && !has_image_input) {
    Fail(error_message, "options.rope_type 'mrope' requires an input with image geometry");
    return MSLLM_ERROR_INVALID_ARGS;
  }

  // The task-level generation policy; its token ids must fit every vocabulary.
  std::string section_error;
  if (!ParseGenerationPolicy(root, &parsed.generation, &section_error)) {
    Fail(error_message, section_error);
    return MSLLM_ERROR_INVALID_ARGS;
  }
  for (const GraphDecl &graph : parsed.graphs) {
    const auto vocab_size = graph.dims.find("vocab_size");
    if (vocab_size == graph.dims.end()) {
      continue;
    }
    const auto out_of_range = [vocab_size](int32_t token_id) {
      return token_id < 0 || static_cast<int64_t>(token_id) >= vocab_size->second;
    };
    if (std::any_of(parsed.generation.stop_token_ids.begin(), parsed.generation.stop_token_ids.end(), out_of_range) ||
        std::any_of(parsed.generation.suppress_token_ids.begin(), parsed.generation.suppress_token_ids.end(),
                    out_of_range)) {
      Fail(error_message, "generation token ID exceeds vocab_size of graph '" + graph.id + "'");
      return MSLLM_ERROR_INVALID_ARGS;
    }
  }

  const JsonValue *pipelines = json::Find(root, "pipelines");
  if (pipelines == nullptr || !pipelines->IsArray() || pipelines->array_value.empty()) {
    Fail(error_message, "pipelines section must be a non-empty array");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  std::set<std::string> pipeline_ids;
  for (const JsonValue &item : pipelines->array_value) {
    const std::string pipeline_id = json::Trim(json::GetString(item, "id"));
    if (pipeline_id.empty() || !IsIdentifier(pipeline_id) || !pipeline_ids.insert(pipeline_id).second) {
      Fail(error_message, "pipelines section has a missing or duplicate id '" + pipeline_id + "'");
      return MSLLM_ERROR_INVALID_ARGS;
    }
    PipelineDecl pipeline;
    const Step step = ParsePipeline(item, pipeline_id, parsed, &pipeline, error_message);
    if (step != Step::kOk) {
      return step == Step::kUnsupported ? MSLLM_ERROR_NOT_SUPPORTED : MSLLM_ERROR_INVALID_ARGS;
    }
    // Image spans are located through the marker token ids.
    const bool has_per_image = std::any_of(pipeline.stages.begin(), pipeline.stages.end(), [](const StageDecl &stage) {
      return stage.iterate == IterationMode::kPerImage;
    });
    if (has_per_image && !pipeline.has_image_tokens) {
      Fail(error_message, "pipeline '" + pipeline.id + "' requires image_tokens for a per_image stage");
      return MSLLM_ERROR_INVALID_ARGS;
    }
    if (pipeline.has_image_tokens) {
      for (const GraphDecl &graph : parsed.graphs) {
        const auto vocab_size = graph.dims.find("vocab_size");
        if (vocab_size == graph.dims.end()) {
          continue;
        }
        const ImageTokens &tokens = pipeline.image_tokens;
        if (static_cast<int64_t>(tokens.image) >= vocab_size->second ||
            static_cast<int64_t>(tokens.vision_start) >= vocab_size->second ||
            static_cast<int64_t>(tokens.vision_end) >= vocab_size->second) {
          Fail(error_message,
               "pipeline '" + pipeline.id + "' image_tokens exceed vocab_size of graph '" + graph.id + "'");
          return MSLLM_ERROR_INVALID_ARGS;
        }
      }
    }
    parsed.pipelines.push_back(std::move(pipeline));
  }
  // The entry pipeline is selected by model.task.
  if (FindPipeline(parsed, parsed.task) == nullptr) {
    Fail(error_message, "no pipeline named '" + parsed.task + "' for model.task");
    return MSLLM_ERROR_INVALID_ARGS;
  }
  *manifest = std::move(parsed);
  return MSLLM_SUCCESS;
}

const GraphDecl *FindGraph(const GraphManifest &manifest, const std::string &id) {
  const auto found =
    std::find_if(manifest.graphs.begin(), manifest.graphs.end(), [&id](const GraphDecl &g) { return g.id == id; });
  return found == manifest.graphs.end() ? nullptr : &*found;
}

const PipelineDecl *FindPipeline(const GraphManifest &manifest, const std::string &id) {
  const auto found = std::find_if(manifest.pipelines.begin(), manifest.pipelines.end(),
                                  [&id](const PipelineDecl &p) { return p.id == id; });
  return found == manifest.pipelines.end() ? nullptr : &*found;
}

MSLlmStatus LoadGraphManifest(const std::string &path, GraphManifest *manifest, std::string *error_message) {
  struct stat st {};
  const bool is_directory = ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
  const std::string manifest_file = is_directory ? path + "/" + kManifestEntryName : path;
  std::ifstream input(manifest_file, std::ios::binary);
  const std::string content((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (content.empty()) {
    Fail(error_message, "manifest is missing or empty: " + manifest_file);
    return MSLLM_ERROR_IO;
  }
  const MSLlmStatus status = ParseGraphManifest(content, manifest, error_message);
  if (status != MSLLM_SUCCESS) {
    return status;
  }

  // Directory form: every referenced resource must exist inside the package.
  std::string package_root = path;
  if (!is_directory) {
    const size_t slash = manifest_file.find_last_of('/');
    package_root = slash == std::string::npos ? "." : manifest_file.substr(0, slash);
  }
  std::vector<const std::string *> resources = {&manifest->tokenizer};
  for (const GraphDecl &graph : manifest->graphs) {
    resources.push_back(&graph.file);
    if (!graph.weights.empty()) {
      resources.push_back(&graph.weights);
    }
    for (const TensorDecl &tensor : graph.inputs) {
      if (!tensor.table.empty()) {
        resources.push_back(&tensor.table);
      }
    }
  }
  for (const std::string *resource : resources) {
    if (resource->empty()) {
      continue;
    }
    std::string resolved;
    if (!ResolvePackagePath(package_root, *resource, &resolved) || !IsRegularFile(resolved)) {
      Fail(error_message, "resource not found in package: " + *resource);
      return MSLLM_ERROR_MODEL_LOAD;
    }
  }
  return MSLLM_SUCCESS;
}

MSLlmStatus LoadModelResources(const std::string &path, ModelResources *resources, GraphManifest *manifest,
                               std::string *error_message) {
  struct stat st {};
  const bool is_file = ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
  if (!is_file) {
    const MSLlmStatus status = LoadGraphManifest(path, manifest, error_message);
    if (status != MSLLM_SUCCESS) {
      return status;
    }
    resources->package_root = path;
    resources->single_file = false;
    resources->tokenizer_path = manifest->tokenizer;
    return MSLLM_SUCCESS;
  }

  std::shared_ptr<MslPackageReader> reader = std::make_shared<MslPackageReader>();
  std::string error;
  if (!reader->Open(path, &error)) {
    Fail(error_message, "open package failed: " + error);
    return MSLLM_ERROR_MODEL_LOAD;
  }
  std::string package_kind;
  if (reader->GetKvString(msl_format::key::kPackageKind, &package_kind) &&
      package_kind != msl_format::package_kind::kBase) {
    if (package_kind == msl_format::package_kind::kLora) {
      Fail(error_message, "package.kind=lora is a LoRA adapter: bind it with MSLLMSetLora, not as a model");
      return MSLLM_ERROR_MODEL_LOAD;
    }
    Fail(error_message, "unsupported package.kind: '" + package_kind + "'");
    return MSLLM_ERROR_NOT_SUPPORTED;
  }
  std::vector<uint8_t> content;
  if (!reader->Read(kManifestEntryName, &content)) {
    Fail(error_message, "manifest is missing in package: " + std::string(kManifestEntryName));
    return MSLLM_ERROR_MODEL_LOAD;
  }
  const MSLlmStatus status = ParseGraphManifest(std::string(content.begin(), content.end()), manifest, error_message);
  if (status != MSLLM_SUCCESS) {
    return status;
  }
  const MSLlmStatus lora_status = ReadLoraKv(*reader, manifest, error_message);
  if (lora_status != MSLLM_SUCCESS) {
    return lora_status;
  }

  std::vector<const std::string *> entries = {&manifest->tokenizer};
  for (const GraphDecl &graph : manifest->graphs) {
    entries.push_back(&graph.file);
    if (!graph.weights.empty()) {
      entries.push_back(&graph.weights);
    }
    for (const TensorDecl &tensor : graph.inputs) {
      if (!tensor.table.empty()) {
        entries.push_back(&tensor.table);
      }
    }
  }
  for (const std::string *entry : entries) {
    if (!entry->empty() && reader->Lookup(*entry) == nullptr) {
      Fail(error_message, "resource not found in package: " + *entry);
      return MSLLM_ERROR_MODEL_LOAD;
    }
  }
  resources->package_root = path;
  resources->package_reader = reader;
  resources->single_file = true;
  resources->tokenizer_path = manifest->tokenizer;
  return MSLLM_SUCCESS;
}

}  // namespace mslite_llm
