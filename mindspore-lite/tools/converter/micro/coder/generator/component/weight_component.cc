/**
 * Copyright 2022-2026 Huawei Technologies Co., Ltd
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

#include "coder/generator/component/weight_component.h"
#include <algorithm>
#include <memory>
#include <utility>
#include "coder/generator/component/component.h"
#include "coder/generator/component/const_blocks/license.h"
#include "tools/converter/micro/coder/train/train_weight_utils.h"
#include "coder/utils/coder_utils.h"
#include "coder/opcoders/parallel.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kMaxLineSize = 120;

std::string GenerateArrayContent(const std::vector<size_t> &contents, const std::string &prefix) {
  std::string lines;
  std::string line = prefix;
  for (auto content : contents) {
    std::string append = std::to_string(content) + ", ";
    if (line == prefix) {
      line += append;
      continue;
    }
    if (line.size() + append.size() > kMaxLineSize) {
      lines += line + "\n";
      line = prefix + append;
    } else {
      line += append;
    }
  }
  lines += line + "\n";
  return lines;
}

// Emit a writable weight pointer: the declaration goes to weight0.h and a
// NULL-initialized definition to weight0.c. Shared by VAR tensors and
// auxiliary weights, which are rebound at runtime.
void CodeWritableWeightPointer(std::ofstream &hofs, std::ofstream &cofs, const std::string &name,
                               const Tensor *tensor) {
  hofs << "extern " << GetTensorDataType(tensor->data_type()) << "*" << name << ";  // " << tensor->tensor_name()
       << std::endl;
  cofs << GetTensorDataType(tensor->data_type()) << "*" << name << " = NULL;\n";
}

// Train mode emits two symbols for each constant weight:
//   xxx_const: immutable default data compiled into weight0.c.
//   xxx: writable RAM pointer used by forward/backward code and SGD updates.
// On hosted targets the model_params copy table in weight0.c references the
// *_const default data, and the runtime name must stay a writable pointer so
// PackTrainWeight can rebind it into m*_weight.
void CodeTrainWeightSymbols(std::ofstream &hofs, std::ofstream &cofs, const std::string &name, const Tensor *tensor) {
  auto data_type = GetTensorDataType(tensor->data_type());
  hofs << "extern const " << data_type << name << kWeightSuffixName << "[];  // " << tensor->tensor_name() << std::endl
       << "extern " << data_type << "*" << name << ";  // " << tensor->tensor_name() << std::endl;
  cofs << data_type << "*" << name << " = NULL;\n";
}

// Hosted targets (x86 etc.), non-auxiliary constant weight: train mode emits
// two symbols; inference mode declares a plain extern array sized by
// ElementsNum.
void CodeHostedConstantWeight(std::ofstream &hofs, std::ofstream &cofs, const std::string &name, const Tensor *tensor,
                              const Configurator &config) {
  if (config.code_mode() == CodeMode::Train) {
    CodeTrainWeightSymbols(hofs, cofs, name, tensor);
    return;
  }
  hofs << "extern " << GetTensorDataType(tensor->data_type()) << name << "[];  // " << tensor->tensor_name()
       << std::endl;
  cofs << GetTensorDataType(tensor->data_type()) << name << "[" << tensor->ElementsNum() << "];\n";
}

// Embedded targets (Cortex-M / RISC-V / ARM32): const data is compiled into
// weight0.c, so inference mode only emits the extern declaration.
void CodeEmbeddedConstantWeight(std::ofstream &hofs, std::ofstream &cofs, const std::string &name, const Tensor *tensor,
                                const Configurator &config) {
  if (config.code_mode() == CodeMode::Train) {
    CodeTrainWeightSymbols(hofs, cofs, name, tensor);
    return;
  }
  hofs << "extern const " << GetTensorDataType(tensor->data_type()) << name << "[];  // " << tensor->tensor_name()
       << std::endl;
}
}  // namespace

void CodeWeightFileHeader(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx, const Configurator &config) {
  ofs << g_hwLicense;
  // include all operator header
  for (const auto &h_file : ctx->h_files()) {
    ofs << "#include \"" << h_file << "\"\n";
  }
  ofs << "#include \"nnacl_c/op_base.h\"\n"
      << "#include <stdlib.h>\n"
      << "#include <stdint.h>\n"
      << "#include <string.h>\n";
  ofs << "extern unsigned char *" << ctx->buffer_name() << ";\n"
      << "extern uint8_t *" << ctx->weight_name() << ";\n"
      << "extern int *" << kShapePrefixName << ";\n"
      << "extern int *" << kOffsetPrefixName << ";\n"
      << "enum STATUS {\n"
      << "  RET_OK = 0,\n"
      << "  RET_ERROR = 1,\n"
      << "};\n\n";
  // set a global var for thread_pool
  ofs << "extern int " << gThreadNum << ";\n";
  for (size_t i = 0; i < ctx->graph_inputs().size(); ++i) {
    ofs << "extern const unsigned char *" << (ctx->input_name() + std::to_string(i)) << ";\n";
  }
}

void CodeModelParamsState(std::ofstream &ofs, const std::map<std::string, Tensor *> &weights) {
  for (auto &item : weights) {
    std::string name = item.first;
    Tensor *tensor = item.second;
    if (CheckConstantTensor(tensor)) {
      if (tensor->data() == nullptr) {
        continue;
      }
      ofs << "extern const " << GetTensorDataType(tensor->data_type()) << name << "[];\n";
    }
  }
}

void CodeModelParamsData(std::ofstream &ofs, const std::map<std::string, Tensor *> &weights) {
  for (auto &item : weights) {
    std::string name = item.first;
    Tensor *tensor = item.second;
    if (CheckConstantTensor(tensor)) {
      if (tensor->data() == nullptr) {
        continue;
      }
      ofs << "const " << GetTensorDataType(tensor->data_type()) << name << "[] = ";
      PrintTensorData(tensor, ofs);
    }
  }
}

void CodeModelParamsForNet(std::ofstream &hofs, std::ofstream &cofs, const std::unique_ptr<CoderContext> &ctx,
                           const Configurator &config) {
  // reverse key and value of tensors_map
  std::map<std::string, Tensor *> address_map;
  for (const auto &item : ctx->tensors_map()) {
    address_map.insert(std::make_pair(item.second, item.first));
  }
  const bool embedded_target = (config.target() == kCortex_M || config.target() == kRiscV || config.micro_minimal());
  // Embedded inference emits constant definitions from saved_weights(). Some
  // coder-created constants do not belong to tensors_map(), so merge them here
  // to keep weight0.h declarations consistent with weight0.c definitions.
  if (config.code_mode() != CodeMode::Train && embedded_target) {
    const auto saved_weights = ctx->saved_weights();
    address_map.insert(saved_weights.begin(), saved_weights.end());
  }
  const auto train_weights = ctx->updatable_train_weights();
  const auto &saved = ctx->saved_weights();
  auto &w_auxiliary = ctx->auxiliary_weights();
  for (auto &item : address_map) {
    const std::string &name = item.first;
    Tensor *tensor = item.second;
    if (tensor->data() == nullptr) {
      continue;
    }
    if (!CheckConstantTensor(tensor)) {
      if (tensor->category() == lite::Category::VAR) {
        CodeWritableWeightPointer(hofs, cofs, name, tensor);
      }
      continue;
    }
    // Frozen weights have no LoadWeight entry. Reference their default data directly.
    const auto default_name = name + kWeightSuffixName;
    if (config.code_mode() == CodeMode::Train && saved.count(default_name) != 0 &&
        train_weights.count(default_name) == 0) {
      hofs << "extern const " << GetTensorDataType(tensor->data_type()) << default_name << "[];\n";
      hofs << "extern const " << GetTensorDataType(tensor->data_type()) << "*const " << name << ";\n";
      cofs << "const " << GetTensorDataType(tensor->data_type()) << "*const " << name << " = " << default_name << ";\n";
      continue;
    }
    if (embedded_target) {
      CodeEmbeddedConstantWeight(hofs, cofs, name, tensor, config);
    } else if (w_auxiliary.find(tensor) != w_auxiliary.end()) {
      CodeWritableWeightPointer(hofs, cofs, name, tensor);
    } else {
      CodeHostedConstantWeight(hofs, cofs, name, tensor, config);
    }
  }
  cofs << "\n";
}

void CodeInitWeightState(std::ofstream &ofs, const int model_index) {
  ofs << "/// \\brief Init model weight from buffer.\n\n"
      << "/// \\param[in] weight_buffer The address of the weight binary file.\n"
      << "/// \\param[in] weight_size The size of the weight file in bytes.\n"
      << "int Init" << model_index << "(void *weight_buffer, int weight_size);\n\n";
}

void CodeExportWeightState(std::ofstream &ofs, const int model_index) {
  ofs << "/// \\brief Export model weight to the specified path.\n\n"
      << "/// \\param[in] output_weight_file The path of the export weight file.\n\n"
      << "/// \\return 0 on success or -1 in case of error.\n"
      << "int Export" << model_index << "(const char* output_weight_file);\n\n"
      << "#ifdef MSLITE_TRAIN_BENCHMARK\n"
      << "#include \"c_api/data_type_c.h\"\n"
      << "typedef struct {\n"
      << "  const char *raw_name;\n  const char *file_name;\n  uint32_t offset;\n  uint32_t bytes;\n"
      << "  MSDataType dtype;\n  uint8_t rank;\n  int32_t shape[8];\n"
      << "} TrainWeightExportItem;\n"
      << "#endif\n\n";
}

void CodeWeightContentInit(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx,
                           const std::map<Tensor *, int> &tensors_index) {
  auto &w_auxiliary = ctx->auxiliary_weights();
  std::map<std::string, Tensor *> real_need_tensors;
  auto record_saved_tensors = ctx->saved_weights();
  for (auto &item : record_saved_tensors) {
    real_need_tensors.insert(std::make_pair(item.first, item.second));
  }
  std::string non_copy;
  std::string copy_static;
  std::string copy_dynamic;
  int copy_static_num = 0;
  int copy_dynamic_num = 0;
  auto tensors_map = ctx->tensors_map();
  MS_CHECK_TRUE_WITHOUT_RET(tensors_index.size() != 0, "tensors_index size is 0, please check!");
  for (const auto &item : real_need_tensors) {
    if (!CheckConstantTensor(item.second) || item.second->data() == nullptr) {
      continue;
    }
    auto iter = tensors_map.find(item.second);
    if (iter == tensors_map.end()) {
      TypeId data_type = item.second->data_type();
      if (tensors_index.find(item.second) == tensors_index.end()) {
        continue;
      }
      non_copy += "  " + GetTensorDataType(data_type) + "*" + item.first + " = (weight_buffer + offsets[" +
                  std::to_string(tensors_index.at(item.second)) + "]);\n";
      continue;
    }
    if (w_auxiliary.find(item.second) == w_auxiliary.end()) {
      if (tensors_index.find(item.second) == tensors_index.end()) {
        continue;
      }
      copy_static += "    {" + item.first + ", " + std::to_string(tensors_index.at(item.second)) + "},\n";
      ++copy_static_num;
    } else {
      if (tensors_index.find(item.second) == tensors_index.end()) {
        continue;
      }
      copy_dynamic += "    {&" + item.first + ", " + std::to_string(tensors_index.at(item.second)) + "},\n";
      ++copy_dynamic_num;
    }
  }
  for (const auto &item : w_auxiliary) {
    if (tensors_index.find(item.second.first) == tensors_index.end()) {
      continue;
    }
    copy_static += "    {" + item.second.second + ", " + std::to_string(tensors_index.at(item.second.first)) + "},\n";
    ++copy_static_num;
  }
  ofs << non_copy << "\n";
  if (copy_static_num > 0) {
    ofs << "  {\n  struct ModelParameter static_copy[] = {\n" << copy_static << "    };\n";
    ofs << "    for(int i = 0; i < " << copy_static_num << "; ++i) {\n"
        << "      int index = static_copy[i].index;\n"
        << "      if (offsets[index] + tensors_size[index] > weight_size) {\n"
           "        return RET_ERROR;\n"
           "      }\n"
        << "      memcpy(static_copy[i].addr, (weight_buffer + offsets[index]), tensors_size[index]);\n"
        << "    }\n  }\n\n";
  }
  ofs << "  size_t " << ctx->weight_size_name() << " = PackWeightSize" << ctx->GetCurModelIndex()
      << "() + dynamic_memory;\n";
  ofs << "  if (" << ctx->weight_size_name() << " > 0) {\n";
  ofs << "    " << ctx->weight_name() << " = malloc(" << ctx->weight_size_name() << ");\n";
  ofs << "    if (" << ctx->weight_name() << " == NULL) {\n      return RET_ERROR;\n    }\n";
  ofs << "    memset(" << ctx->weight_name() << ", 0, " << ctx->weight_size_name() << ");\n";
  ofs << "  }\n";
  ofs << "  size_t " << ctx->weight_offset_name() << " = 0;\n";
  if (copy_dynamic_num > 0) {
    ofs << "  {\n  struct ModelParameter dynamic_copy[] = {\n" << copy_dynamic << "  };\n";
    ofs << "    for(int i = 0; i < " << copy_dynamic_num << "; ++i) {\n"
        << "      int index = dynamic_copy[i].index;\n"
        << "      memcpy(" << ctx->weight_name() << " + " << ctx->weight_offset_name()
        << ", (weight_buffer + offsets[index]), tensors_size[index]);\n"
        << "      *((void **)dynamic_copy[i].addr) = " << ctx->weight_name() << " + " << ctx->weight_offset_name()
        << ";\n"
        << "      " << ctx->weight_offset_name() << " += tensors_size[index];\n"
        << "    }\n  }\n\n";
  }
}

void CodeWeightInitIfKeepWeight(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx) {
  const auto &w_origin = ctx->origin_weights();
  const auto &w_auxiliary = ctx->auxiliary_weights();
  std::vector<size_t> tensors_size;
  std::vector<size_t> online_compute_index;
  std::map<Tensor *, int> tensors_index;
  for (auto tensor : w_origin) {
    if (!(CheckConstantTensor(tensor)) || tensor->data() == nullptr) {
      continue;
    }
    auto iter = w_auxiliary.find(tensor);
    if (iter == w_auxiliary.end()) {
      tensors_index[tensor] = tensors_size.size();
      tensors_size.push_back(tensor->Size());
    } else {
      tensors_index[iter->second.first] = tensors_size.size();
      tensors_size.push_back(iter->second.first->Size());
      tensors_index[tensor] = tensors_size.size();
      online_compute_index.push_back(tensors_size.size());
      tensors_size.push_back(DataTypeSize(tensor->data_type()));
    }
  }
  std::vector<size_t> offsets{0};
  int last = online_compute_index.empty() ? tensors_size.size() - 1 : online_compute_index.front();
  MS_CHECK_TRUE_WITHOUT_RET(tensors_size.size() >= static_cast<size_t>(last + 1),
                            "The size of tensors_size is incorrect.");
  for (int i = 1; i <= last; ++i) {
    offsets.push_back(offsets[i - 1] + tensors_size[i - 1]);
  }
  ofs << "int Init" << ctx->GetCurModelIndex() << "(void *weight_buffer, int weight_size) {\n"
      << "  // Models without constant weights are built with a null weight buffer and zero size.\n"
      << "  if (weight_buffer == NULL && weight_size != 0) {\n"
      << "    return RET_ERROR;\n"
      << "  }\n";
  ofs << "  struct ModelParameter {\n"
      << "    void *addr;\n"
      << "    int index;\n"
      << "  };\n";
  ofs << "  int offsets[" << std::to_string(tensors_size.size()) << "] = {\n"
      << GenerateArrayContent(offsets, "      ") << "  };\n";
  ofs << "  size_t tensors_size[" << std::to_string(tensors_size.size()) << "] = {\n"
      << GenerateArrayContent(tensors_size, "         ") << "  };\n";
  ofs << "  size_t dynamic_memory = 0;\n";
  offsets.insert(offsets.end(), tensors_size.size() - offsets.size(), 0);
  if (!online_compute_index.empty()) {
    ofs << "  int online_compute_index[] = {\n" << GenerateArrayContent(online_compute_index, "      ") << "  };\n";
    ofs << "  for (size_t i = 0; i < " << std::to_string(online_compute_index.size()) + "; ++i) {\n";
    ofs << "    int *shape = (int *)(weight_buffer + offsets[online_compute_index[i] - 1]);\n";
    ofs << "    int dim_num = tensors_size[online_compute_index[i] - 1] / 4;\n";
    ofs << "    size_t tensor_size = tensors_size[online_compute_index[i]];\n";
    ofs << "    for (int j = 0; j < dim_num; ++j) {\n";
    ofs << "      tensor_size *= shape[j];\n";
    ofs << "    }\n";
    ofs << "    tensors_size[online_compute_index[i]] = tensor_size;\n";
    ofs << "    dynamic_memory += tensor_size;\n";
    ofs << "    int next_index = (i + 1) < " << std::to_string(online_compute_index.size())
        << " ? online_compute_index[i + 1] : " << std::to_string(tensors_size.size()) << " - 1;\n";
    ofs << "    for (int j = online_compute_index[i] + 1; j <= next_index; ++j) {\n";
    ofs << "      offsets[j] = offsets[j - 1] + tensors_size[j - 1];\n";
    ofs << "    }\n  }\n";
  }
  CodeWeightContentInit(ofs, ctx, tensors_index);
}

void CodeWeightInitIfNonKeepWeight(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx,
                                   const Configurator &config) {
  bool isStaticAlloc = (config.allocate_memory_type() == AllocateMemoryType::kStatic);
  if (isStaticAlloc) {
    ofs << "int Init" << ctx->GetCurModelIndex() << "(void *weight_buffer, int weight_size) {\n";
    ofs << "  (void)weight_buffer;\n";
    ofs << "  (void)weight_size;\n";
  } else {
    ofs << "int Init" << ctx->GetCurModelIndex() << "(void *weight_buffer, int weight_size) {\n";
  }

  if (config.target() != kRiscV) {
    ofs << "  // Models without constant weights are built with a null weight buffer and zero size.\n"
        << "  if (weight_buffer == NULL && weight_size != 0) {\n"
        << "    return RET_ERROR;\n"
        << "  }\n";

    ofs << "  struct ModelParameter {\n"
        << "    void *addr;\n"
        << "    size_t size;\n"
        << "    size_t offset;\n"
        << "  };\n";
  }

  ofs << "  size_t " << ctx->weight_size_name() << " = PackWeightSize" << ctx->GetCurModelIndex() << "();\n";
  size_t params_num = 0;
  size_t offset = 0;
  std::string params;
  std::string origins;
  for (const auto &item : ctx->saved_weights()) {
    std::string name = item.first;
    Tensor *tensor = item.second;
    if (!CheckConstantTensor(tensor)) {
      continue;
    }
    std::map<Tensor *, std::string> ctx_tensor_map = ctx->tensors_map();
    auto iter = ctx_tensor_map.find(tensor);
    if (iter != ctx_tensor_map.end()) {
      origins += "    {" + name + ", " + std::to_string(tensor->Size()) + ", " + std::to_string(offset) + "},\n";
      params_num++;
    } else {
      TypeId data_type = tensor->data_type();
      params +=
        "  " + GetTensorDataType(data_type) + "*" + name + " = (weight_buffer + " + std::to_string(offset) + ");\n";
    }
    offset += tensor->Size();
  }
  if (config.target() != kRiscV) {
    ofs << params << "\n";
    ofs << "  struct ModelParameter model_params[] = {\n" << origins << "  };\n";
    ofs << "\n";

    // copy weight_buffer to each kernel weight
    ofs << "  for(int i = 0; i < " << params_num << "; ++i) {\n"
        << "    if (model_params[i].offset + model_params[i].size > weight_size) {\n"
           "      return RET_ERROR;\n"
           "    }\n"
        << "    memcpy(model_params[i].addr, (weight_buffer + model_params[i].offset), model_params[i].size);\n"
        << "  }\n";
  }

  ofs << "  if (" << ctx->weight_size_name() << " > 0) {\n";
  ofs << "    " << ctx->weight_name() << " = malloc(" << ctx->weight_size_name() << ");\n";
  ofs << "    if (" << ctx->weight_name() << " == NULL) {\n      return RET_ERROR;\n    }\n";
  ofs << "    memset(" << ctx->weight_name() << ", 0, " << ctx->weight_size_name() << ");\n";
  ofs << "  }\n";
  ofs << "  size_t " << ctx->weight_offset_name() << " = 0;\n";
}

void CodeWeightInitFunc(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx, const Configurator &config) {
  bool isStaticAlloc = (config.allocate_memory_type() == AllocateMemoryType::kStatic);
  if (config.target() != kCortex_M && config.target() != kRiscV) {
    if (isStaticAlloc) {
      ofs << "static size_t PackWeightSize" << ctx->GetCurModelIndex() << "(void) {\n";
    } else {
      ofs << "static size_t PackWeightSize" << ctx->GetCurModelIndex() << "() {\n";
    }
    ofs << "  size_t w_size = 0;\n";
    for (const auto &block : ctx->GetInitWeightSizeCode()) {
      ofs << "  " << block;
    }
    ofs << "  return w_size;\n";
    ofs << "}\n\n";
    if (config.keep_original_weight()) {
      CodeWeightInitIfKeepWeight(ofs, ctx);
    } else {
      CodeWeightInitIfNonKeepWeight(ofs, ctx, config);
    }
  } else {
    ofs << "int Init" << ctx->GetCurModelIndex() << "(void *weight_buffer, int weight_size) {\n";
    if (config.target() == kRiscV && !isStaticAlloc && ctx->weight_buffer_size() != 0) {
      ofs << "  if (" << ctx->weight_name() << " == NULL) {\n";
      ofs << "    " << ctx->weight_name() << " = calloc(1, " << ctx->weight_buffer_size() << ");\n";
      ofs << "    if (" << ctx->weight_name() << " == NULL) {\n      return RET_ERROR;\n    }\n";
      ofs << "  }\n";
    } else if (config.target() == kCortex_M) {
      ofs << "  if (" << ctx->weight_name() << " == NULL) {\n";
      ofs << "    return RET_ERROR;\n  }\n";
    }
    ofs << "  const size_t w_size = " << ctx->weight_buffer_size() << ";\n";
    ofs << "  size_t " << ctx->weight_offset_name() << " = 0;\n";
  }
  for (const auto &block : ctx->init_contents()) {
    ofs << "\n{\n" << block << "}\n";
  }
  ofs << "  if (" << ctx->weight_size_name() << " < " << ctx->weight_offset_name()
      << ") {\n    return RET_ERROR;\n  }\n";
  ofs << "  return RET_OK;\n";
  ofs << "}\n\n";
}

void CodeWeightExportFunc(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx, const Configurator &config) {
  (void)config;
  const int model_index = ctx->GetCurModelIndex();
  ofs << R"RAW(#ifdef MSLITE_TRAIN_BENCHMARK
static const char *TrainWeightDataTypeName(MSDataType dtype) {
  switch (dtype) {
    case kMSDataTypeNumberTypeInt8:
      return "int8";
    case kMSDataTypeNumberTypeInt16:
      return "int16";
    case kMSDataTypeNumberTypeInt32:
      return "int32";
    case kMSDataTypeNumberTypeInt64:
      return "int64";
    case kMSDataTypeNumberTypeUInt8:
      return "uint8";
    case kMSDataTypeNumberTypeUInt16:
      return "uint16";
    case kMSDataTypeNumberTypeUInt32:
      return "uint32";
    case kMSDataTypeNumberTypeUInt64:
      return "uint64";
    case kMSDataTypeNumberTypeFloat16:
      return "float16";
    case kMSDataTypeNumberTypeFloat32:
      return "float32";
    case kMSDataTypeNumberTypeFloat64:
      return "float64";
    case kMSDataTypeNumberTypeBool:
      return "bool";
    default:
      return "unknown";
  }
}

static int TrainWeightWriteJsonString(FILE *fp, const char *text) {
  if (fputc('\"', fp) == EOF) {
    return RET_ERROR;
  }
  for (; *text != '\0'; ++text) {
    switch (*text) {
      case '\\':
      case '\"':
        if (fputc('\\', fp) == EOF || fputc((unsigned char)*text, fp) == EOF) {
          return RET_ERROR;
        }
        break;
      case '\n':
        if (fputs("\\n", fp) == EOF) {
          return RET_ERROR;
        }
        break;
      case '\r':
        if (fputs("\\r", fp) == EOF) {
          return RET_ERROR;
        }
        break;
      case '\t':
        if (fputs("\\t", fp) == EOF) {
          return RET_ERROR;
        }
        break;
      default:
        if (fputc((unsigned char)*text, fp) == EOF) {
          return RET_ERROR;
        }
        break;
    }
  }
  return fputc('\"', fp) == EOF ? RET_ERROR : RET_OK;
}

static int TrainWeightWriteManifest(FILE *manifest, size_t model_index) {
  if (fprintf(manifest, "{\n  \"format_version\": 1,\n") < 0 ||
      fprintf(manifest, "  \"model_index\": %zu,\n", model_index) < 0 ||
      fprintf(manifest, "  \"weight_count\": %zu,\n  \"weights\": [\n",
              train_weight_export_item_count) < 0) {
    return RET_ERROR;
  }

  for (size_t i = 0; i < train_weight_export_item_count; ++i) {
    const TrainWeightExportItem *item = &train_weight_export_items[i];
    if (fprintf(manifest, "    {\n      \"index\": %zu,\n      \"name\": ", i) < 0 ||
        TrainWeightWriteJsonString(manifest, item->raw_name) != RET_OK ||
        fprintf(manifest, ",\n      \"file\": ") < 0 ||
        TrainWeightWriteJsonString(manifest, item->file_name) != RET_OK ||
        fprintf(manifest, ",\n      \"offset\": %u,\n", item->offset) < 0 ||
        fprintf(manifest, "      \"bytes\": %u,\n      \"dtype\": ", item->bytes) < 0 ||
        TrainWeightWriteJsonString(manifest, TrainWeightDataTypeName(item->dtype)) != RET_OK ||
        fprintf(manifest, ",\n      \"shape\": [") < 0) {
      return RET_ERROR;
    }
    for (uint8_t dim = 0; dim < item->rank; ++dim) {
      if (fprintf(manifest, "%s%d", dim == 0 ? "" : ", ", item->shape[dim]) < 0) {
        return RET_ERROR;
      }
    }
    if (fprintf(manifest, "]\n    }%s\n",
                i + 1 == train_weight_export_item_count ? "" : ",") < 0) {
      return RET_ERROR;
    }
  }
  return fprintf(manifest, "  ]\n}\n") < 0 ? RET_ERROR : RET_OK;
}
#endif

)RAW";
  ofs << "int Export" << model_index << "(const char *export_dir) {\n"
      << "#ifdef MSLITE_TRAIN_BENCHMARK\n"
      << "  struct stat dir_stat;\n"
      << "  if (export_dir == NULL || stat(export_dir, &dir_stat) != 0 || !S_ISDIR(dir_stat.st_mode)) {\n"
      << "    return RET_ERROR;\n"
      << "  }\n"
      << "  const size_t model_params_num = sizeof(model_params) / sizeof(model_params[0]);\n"
      << "  if (train_weight_export_item_count != model_params_num) {\n"
      << "    return RET_ERROR;\n"
      << "  }\n\n"
      << "  for (size_t i = 0; i < train_weight_export_item_count; ++i) {\n"
      << "    const TrainWeightExportItem *item = &train_weight_export_items[i];\n"
      << "    if (i >= model_params_num || (size_t)item->offset + item->bytes > train_weight_size ||\n"
      << "        item->bytes != model_params[i].size) {\n"
      << "      return RET_ERROR;\n"
      << "    }\n"
      << "    char file_path[1024];\n"
      << "    if (snprintf(file_path, sizeof(file_path), \"%s/%s\", export_dir, item->file_name) >=\n"
      << "        (int)sizeof(file_path)) {\n"
      << "      return RET_ERROR;\n"
      << "    }\n"
      << "    FILE *fp = fopen(file_path, \"wb\");\n"
      << "    if (fp == NULL) {\n"
      << "      return RET_ERROR;\n"
      << "    }\n"
      << "    size_t written = fwrite(*model_params[i].addr, 1, model_params[i].size, fp);\n"
      << "    int close_ret = fclose(fp);\n"
      << "    if (written != model_params[i].size || close_ret != 0) {\n"
      << "      return RET_ERROR;\n"
      << "    }\n"
      << "  }\n\n"
      << "  char manifest_path[1024];\n"
      << "  if (snprintf(manifest_path, sizeof(manifest_path), \"%s/manifest.json\", export_dir) >=\n"
      << "      (int)sizeof(manifest_path)) {\n"
      << "    return RET_ERROR;\n"
      << "  }\n"
      << "  FILE *manifest = fopen(manifest_path, \"wb\");\n"
      << "  if (manifest == NULL) {\n"
      << "    return RET_ERROR;\n"
      << "  }\n"
      << "  int write_ret = TrainWeightWriteManifest(manifest, " << model_index << ");\n"
      << "  int close_ret = fclose(manifest);\n"
      << "  return write_ret == RET_OK && close_ret == 0 ? RET_OK : RET_ERROR;\n"
      << "#else\n"
      << "  (void)export_dir;\n"
      << "  return RET_ERROR;\n"
      << "#endif\n"
      << "}\n";
}

void SaveDataToNet(const std::unique_ptr<CoderContext> &ctx, const std::string &net_file, bool keep_weight,
                   size_t *weight_size, std::map<Tensor *, size_t> *file_offsets) {
  std::ofstream net(net_file, std::ios::out | std::ios::trunc | std::ios::binary);
  MS_CHECK_TRUE_WITHOUT_RET(net.is_open(), "net file open failed!");
  std::vector<Tensor *> save_tensors;
  if (keep_weight) {
    const auto &w_origin = ctx->origin_weights();
    const auto &w_auxiliary = ctx->auxiliary_weights();
    (void)std::for_each(w_origin.begin(), w_origin.end(), [&save_tensors, &w_auxiliary](Tensor *tensor) {
      auto iter = w_auxiliary.find(tensor);
      if (iter != w_auxiliary.end()) {
        save_tensors.push_back(iter->second.first);
      }
      save_tensors.push_back(tensor);
    });
  } else {
    auto recorded_saved_tensors = ctx->saved_weights();
    (void)std::transform(recorded_saved_tensors.begin(), recorded_saved_tensors.end(), std::back_inserter(save_tensors),
                         [](const std::pair<std::string, Tensor *> &item) { return item.second; });
  }
  size_t size = 0;
  for (auto tensor : save_tensors) {
    if ((CheckConstantTensor(tensor)) && tensor->data() != nullptr) {
      if (file_offsets != nullptr) {
        file_offsets->emplace(tensor, size);
      }
      net.write(reinterpret_cast<const char *>(tensor->data()), tensor->Size());
      size += tensor->Size();
    }
  }
  if (weight_size != nullptr) {
    *weight_size = size;
  }
  net.close();
}
}  // namespace mindspore::lite::micro
