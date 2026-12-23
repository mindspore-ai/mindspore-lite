/**
 * Copyright 2021 Huawei Technologies Co., Ltd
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

#include "coder/generator/component/train_component.h"
#include <algorithm>
#include <cctype>
#include <iomanip>
#include <sstream>
#include <string>
#include "coder/utils/coder_utils.h"
#include "nnacl_c/op_base.h"
#include "coder/utils/type_cast.h"
#include "tools/converter/micro/coder/train/train_weight_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kTrainWeightExportMaxRank = 8;
constexpr int kTrainWeightIndexWidth = 3;

std::string EscapeCString(const std::string &value) {
  std::string escaped;
  for (const auto ch : value) {
    if (ch == '\\' || ch == '"') {
      escaped += '\\';
    }
    escaped += ch;
  }
  return escaped;
}

std::string SafeWeightFileName(const std::string &name) {
  std::string safe_name;
  for (const auto ch : name) {
    safe_name += std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' ? ch : '_';
  }
  return safe_name.empty() ? "weight" : safe_name;
}

std::string TrainWeightDataType(TypeId type) {
  switch (type) {
    case kNumberTypeInt8:
      return "kMSDataTypeNumberTypeInt8";
    case kNumberTypeInt16:
      return "kMSDataTypeNumberTypeInt16";
    case kNumberTypeInt32:
      return "kMSDataTypeNumberTypeInt32";
    case kNumberTypeInt64:
      return "kMSDataTypeNumberTypeInt64";
    case kNumberTypeUInt8:
      return "kMSDataTypeNumberTypeUInt8";
    case kNumberTypeUInt16:
      return "kMSDataTypeNumberTypeUInt16";
    case kNumberTypeUInt32:
      return "kMSDataTypeNumberTypeUInt32";
    case kNumberTypeUInt64:
      return "kMSDataTypeNumberTypeUInt64";
    case kNumberTypeFloat16:
      return "kMSDataTypeNumberTypeFloat16";
    case kNumberTypeFloat32:
      return "kMSDataTypeNumberTypeFloat32";
    case kNumberTypeFloat64:
      return "kMSDataTypeNumberTypeFloat64";
    case kNumberTypeBool:
      return "kMSDataTypeNumberTypeBool";
    default:
      return "kMSDataTypeUnknown";
  }
}

std::string TrainWeightShape(const Tensor *tensor) {
  std::ostringstream shape;
  const auto &dims = tensor->shape();
  for (size_t i = 0; i < kTrainWeightExportMaxRank; ++i) {
    shape << (i < dims.size() ? dims[i] : 0) << ", ";
  }
  return shape.str();
}
}  // namespace

const char micro_model_run_step_state[] = R"RAW(
typedef MSStatus (*ModelRunStep)(MSModelHandle model,
                                 const MSKernelCallBackC before,
                                 const MSKernelCallBackC after);
)RAW";

void CodeMSModelSetTrainModeState(std::ofstream &ofs) {
  ofs << "typedef MSStatus (*ModelSetTrainMode)(MSModelHandle model, bool train);";
}

void CodeMSModelGetLabelsCommon(std::ofstream &ofs) {
  ofs << R"RAW(
MSTensorHandleArray MSModelGetLabels(const MSModelHandle model) {
  MicroModel *micro_model = (MicroModel *)model;
  if (micro_model == NULL) {
    MSTensorHandleArray tmp = {0, NULL};
    return tmp;
  }
  return micro_model->labels;
}

)RAW";
}

void CodeMSModelGetTrainModeCommon(std::ofstream &ofs) {
  ofs << R"RAW(
bool MSModelGetTrainMode(MSModelHandle model) {
  MicroModel *micro_model = (MicroModel *)model;
  if (micro_model == NULL) {
    return false;
  }
  return micro_model->train_mode;
}

)RAW";
}

void CodeMSModelSetTrainModeCommon(std::ofstream &ofs) {
  ofs << R"RAW(
MSStatus MSModelSetTrainMode(MSModelHandle model, bool train) {
  MicroModel *micro_model = (MicroModel *)model;
  if (micro_model == NULL) {
    return kMSStatusLiteNullptr;
  }
  if (micro_model->set_train_mode == NULL) {
    return kMSStatusLiteNullptr;
  }
  return micro_model->set_train_mode(model, train);
}
)RAW";
}

void CodeMSModelSetTrainMode(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx) {
  ofs << "MSStatus MSModelSetTrainMode" << ctx->GetCurModelIndex() << "(MSModelHandle model, bool train) {\n";
  ofs << R"RAW(
  MicroModel *micro_model = (MicroModel *)model;
  if (micro_model == NULL) {
    return kMSStatusLiteNullptr;
  }
  /* Outputs are created once during Build. Eval and train both expose graph outputs
   * followed by loss, so changing train mode only needs to update execution state.
   */
  micro_model->train_mode = train;
)RAW";
  ofs << "  return kMSStatusSuccess;\n"
         "}\n\n";
}

void CodeMSModelSetTrainModeUnsupported(std::ofstream &ofs, const int model_index) {
  ofs << "MSStatus MSModelSetTrainMode" << model_index << "(MSModelHandle model, bool train) {\n"
      << "  (void)model;\n"
      << "  (void)train;\n"
      << "  return kMSStatusLiteNotSupport;\n"
      << "}\n\n";
}

void CodeMSModelRunStepState(std::ofstream &ofs) { ofs << micro_model_run_step_state; }

void CodeMSModelRunStepCommon(std::ofstream &ofs) {
  ofs << R"RAW(
MSStatus MSModelRunStep(MSModelHandle model, const MSKernelCallBackC before, const MSKernelCallBackC after) {
  MicroModel *micro_model = (MicroModel *)model;
  if (micro_model == NULL) {
    return kMSStatusLiteNullptr;
  }
  if (micro_model->run_step == NULL) {
    return kMSStatusLiteNullptr;
  }
  return micro_model->run_step(model, before, after);
}
)RAW";
}

namespace {
void CodeLegacyRunStep(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx) {
  const auto index = ctx->GetCurModelIndex();
  const auto input_count = ctx->graph_inputs().size();
  const auto train_count = ctx->graph_train_outputs().size();
  const auto eval_count = ctx->graph_eval_outputs().size();
  ofs << "MSStatus MSModelRunStep" << index
      << "(MSModelHandle model, const MSKernelCallBackC before, const MSKernelCallBackC after) {\n"
      << "  MicroModel *micro_model = (MicroModel *)model;\n"
      << "  if (micro_model == NULL) return kMSStatusLiteNullptr;\n"
      << "  if (micro_model->inputs.handle_num != " << input_count << ") return kMSStatusLiteParamInvalid;\n"
      << "  const void *inputs_data[" << input_count << "];\n"
      << "  for (size_t i = 0; i < " << input_count << "; ++i) {\n"
      << "    inputs_data[i] = ((MicroTensor *)micro_model->inputs.handle_list[i])->data;\n"
      << "  }\n"
      << "  SetInputs" << index << "(inputs_data, " << input_count << ");\n"
      << "  if (Execute" << index << "(micro_model->train_mode) != RET_OK) return kMSStatusLiteError;\n"
      << "  size_t count = micro_model->train_mode ? " << train_count << " : " << eval_count << ";\n"
      << "  if (micro_model->outputs.handle_num != count) return kMSStatusLiteParamInvalid;\n"
      << "  void *outputs_data[" << std::max(train_count, eval_count) << "];\n"
      << "  for (size_t i = 0; i < count; ++i) {\n"
      << "    outputs_data[i] = MSTensorGetMutableData(micro_model->outputs.handle_list[i]);\n"
      << "    if (outputs_data[i] == NULL) return kMSStatusLiteNullptr;\n"
      << "  }\n"
      << "  return CopyOutputsDataWithFlag" << index << "(outputs_data, count, micro_model->train_mode) == RET_OK\n"
      << "    ? kMSStatusSuccess : kMSStatusLiteError;\n}\n";
}
}  // namespace

void CodeMSModelRunStep(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx) {
  if (Configurator::GetInstance()->uses_legacy_train_graph()) {
    CodeLegacyRunStep(ofs, ctx);
    return;
  }
  auto inputs_size = ctx->graph_inputs().size();
  auto labels_size = ctx->graph_labels().size();
  auto run_inputs_size = inputs_size + labels_size;
  size_t train_outputs_size = ctx->graph_train_outputs().size();
  size_t eval_outputs_size = ctx->graph_eval_outputs().size();
  MS_CHECK_TRUE_RET_VOID(train_outputs_size == eval_outputs_size);
  ofs << "MSStatus MSModelRunStep" << ctx->GetCurModelIndex()
      << "(MSModelHandle model, const MSKernelCallBackC before, const MSKernelCallBackC after) {\n";
  ofs << R"RAW(
  MicroModel *micro_model = (MicroModel *)model;
  if (micro_model == NULL) {
    return kMSStatusLiteNullptr;
  }
  bool train_mode = micro_model->train_mode;
)RAW";
  ofs << "  if (micro_model->inputs.handle_num != " << inputs_size << ") {\n"
      << "    return kMSStatusLiteParamInvalid;\n"
      << "  }\n"
      << "  if (micro_model->labels.handle_num != " << labels_size << ") {\n"
      << "    return kMSStatusLiteParamInvalid;\n"
      << "  }\n"
      << "  const void *inputs_data_array[" << run_inputs_size << "];\n"
      << "  for (int i = 0; i < " << inputs_size << "; i++) {\n"
      << "    inputs_data_array[i] = ((MicroTensor *)(micro_model->inputs.handle_list[i]))->data;\n"
      << "  }\n"
      << "  for (int i = 0; i < " << labels_size << "; i++) {\n"
      << "    inputs_data_array[" << inputs_size << " + i] = "
      << "((MicroTensor *)(micro_model->labels.handle_list[i]))->data;\n"
      << "  }\n"
      << "  SetInputs" << ctx->GetCurModelIndex() << "(inputs_data_array, " << run_inputs_size << ");\n"
      << "\n"
      << "  if (Execute" << ctx->GetCurModelIndex() << "(true) != RET_OK) {\n"
      << "    return kMSStatusLiteError;\n"
      << "  }\n"
      << "  if (train_mode) {\n"
      << "    if (Backward" << ctx->GetCurModelIndex() << "() != RET_OK) {\n"
      << "      return kMSStatusLiteError;\n"
      << "    }\n"
      << "  }\n\n"
      << "  // Eval and train expose the same outputs: original graph outputs followed by loss.\n"
      << "  if (micro_model->outputs.handle_num != " << train_outputs_size << ") {\n"
      << "    return kMSStatusLiteParamInvalid;\n"
      << "  }\n"
      << "  void *outputs_data_array[" << train_outputs_size << "];\n"
      << "  for (int i = 0; i < " << train_outputs_size << "; i++) {\n"
      << "    outputs_data_array[i] = MSTensorGetMutableData(micro_model->outputs.handle_list[i]);\n"
      << "    if (outputs_data_array[i] == NULL) {\n"
      << "      return kMSStatusLiteNullptr;\n"
      << "    }\n"
      << "  }\n"
      << "  if (CopyOutputsDataWithFlag" << ctx->GetCurModelIndex() << "(outputs_data_array, " << train_outputs_size
      << ", train_mode) != RET_OK) {\n"
      << "      return kMSStatusLiteError;\n"
      << "  }\n"
      << "  return kMSStatusSuccess;\n"
      << "}\n\n";
}

void CodeMSModelRunStepUnsupported(std::ofstream &ofs, const int model_index) {
  ofs << "MSStatus MSModelRunStep" << model_index
      << "(MSModelHandle model, const MSKernelCallBackC before, const MSKernelCallBackC after) {\n"
      << "  (void)model;\n"
      << "  (void)before;\n"
      << "  (void)after;\n"
      << "  return kMSStatusLiteNotSupport;\n"
      << "}\n\n";
}

void CodeMSModelExportWeightState(std::ofstream &ofs) {
  ofs << "typedef MSStatus (*ModelExportWeight)(MSModelHandle model, const char *export_path);";
}

void CodeMSModelExportWeightCommon(std::ofstream &ofs) {
  ofs << R"RAW(
MSStatus MSModelExportWeight(MSModelHandle model, const char *export_path) {
  MicroModel *micro_model = (MicroModel *)model;
  if (micro_model == NULL) {
    return kMSStatusLiteNullptr;
  }
  if (micro_model->export_weight == NULL) {
    return kMSStatusLiteNullptr;
  }
  return micro_model->export_weight(model, export_path);
}
)RAW";
}

void CodeMSModelExportWeight(std::ofstream &ofs, const int model_index) {
  ofs << "MSStatus MSModelExportWeight" << model_index << "(MSModelHandle model, const char *export_path) {\n"
      << "int ret = Export" << model_index << "(export_path);\n"
      << "return ret == RET_OK ? kMSStatusSuccess : kMSStatusLiteError;\n"
      << "}\n"
      << "\n\n";
}

void CodeMSModelExportWeightUnsupported(std::ofstream &ofs, const int model_index) {
  ofs << "MSStatus MSModelExportWeight" << model_index << "(MSModelHandle model, const char *export_path) {\n"
      << "  (void)model;\n"
      << "  (void)export_path;\n"
      << "  return kMSStatusLiteNotSupport;\n"
      << "}\n\n";
}

void CodeMSModelLoadWeightState(std::ofstream &ofs) {
  ofs << "typedef MSStatus (*ModelLoadWeight)(MSModelHandle model, const void *weight_buffer);";
}

void CodeMSModelLoadWeightCommon(std::ofstream &ofs) {
  ofs << R"RAW(
MSStatus MSModelLoadWeight(MSModelHandle model, const void *weight_buffer) {
  MicroModel *micro_model = (MicroModel *)model;
  if (micro_model == NULL) {
    return kMSStatusLiteNullptr;
  }
  if (micro_model->load_weight == NULL) {
    return kMSStatusLiteNullptr;
  }
  return micro_model->load_weight(model, weight_buffer);
}
)RAW";
}

void CodeMSModelLoadWeight(std::ofstream &ofs, const int model_index) {
  ofs << "MSStatus MSModelLoadWeight" << model_index << "(MSModelHandle model, const void *weight_buffer) {\n"
      << "  (void)model;\n"
      << "  int ret = LoadWeight" << model_index << "(weight_buffer);\n"
      << "  return ret == RET_OK ? kMSStatusSuccess : kMSStatusLiteError;\n"
      << "}\n\n";
}

void CodeMSModelLoadWeightUnsupported(std::ofstream &ofs, const int model_index) {
  ofs << "MSStatus MSModelLoadWeight" << model_index << "(MSModelHandle model, const void *weight_buffer) {\n"
      << "  (void)model;\n"
      << "  (void)weight_buffer;\n"
      << "  return kMSStatusLiteNotSupport;\n"
      << "}\n\n";
}

void CodeLoadTrainWeightState(std::ofstream &ofs, const int model_index) {
  ofs << "/// \\brief Copy train weights into runtime RAM.\n\n"
      << "/// \\param[in] weight_buffer Start address of external weights. NULL loads built-in default weights.\n\n"
      << "/// \\return 0 on success or -1 in case of error.\n"
      << "int LoadWeight" << model_index << "(const void *weight_buffer);\n\n"
      << "/// \\brief Rebuild packed/auxiliary forward weights after optimizer updates.\n"
      << "int RepackTrainWeight" << model_index << "(void);\n\n";
}

void CodeWeightInitFuncForTrain(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx,
                                const Configurator &config, const std::map<Tensor *, size_t> &file_offsets) {
  bool isStaticAlloc = (config.allocate_memory_type() == AllocateMemoryType::kStatic);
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

  ofs << "struct ModelParameter {\n"
      << "  void **addr;\n"
      << "  const void *default_addr;\n"
      << "  size_t size;\n"
      << "  size_t offset;\n"
      << "};\n\n";

  // Build the generated copy table. Each entry binds one updatable runtime pointer
  // to a segment inside m*_weight and records the immutable *_const source data.
  auto tensors_map = ctx->tensors_map();
  const auto updatable_train_weights = ctx->updatable_train_weights();
  size_t params_num = 0;
  size_t offset = 0;
  std::string origins;
  std::string net_offsets;
  std::string export_items;
  for (const auto &item : updatable_train_weights) {
    std::string name = item.first;
    Tensor *tensor = item.second;
    if (!IsTrainWeightTensor(name, tensor, tensors_map)) {
      continue;
    }
    auto tensor_iter = tensors_map.find(tensor);
    const auto &runtime_name = tensor_iter->second;
    offset = TrainWeightAlignedOffset(offset);
    if (config.uses_legacy_train_graph()) {
      // net*.bin is contiguous, while mutable weights in RAM use aligned offsets.
      const auto file_entry = file_offsets.find(tensor);
      net_offsets += file_entry == file_offsets.end() ? "SIZE_MAX, " : std::to_string(file_entry->second) + ", ";
    }
    origins += "  {(void **)&" + runtime_name + ", " + name + ", " + std::to_string(tensor->Size()) + ", " +
               std::to_string(offset) + "},\n";
    MS_CHECK_TRUE_WITHOUT_RET(tensor->shape().size() <= kTrainWeightExportMaxRank,
                              "train weight export only supports rank <= 8.");
    std::ostringstream file_name;
    file_name << std::setfill('0') << std::setw(kTrainWeightIndexWidth) << params_num << "_"
              << SafeWeightFileName(tensor->tensor_name()) << ".bin";
    export_items += "  {\"" + EscapeCString(tensor->tensor_name()) + "\", \"" + file_name.str() + "\", " +
                    std::to_string(offset) + ", " + std::to_string(tensor->Size()) + ", " +
                    TrainWeightDataType(tensor->data_type()) + ", " + std::to_string(tensor->shape().size()) + ", {" +
                    TrainWeightShape(tensor) + "}},\n";
    params_num++;
    offset += tensor->Size();
  }
  ofs << "struct ModelParameter model_params[] = {\n" << origins << "  };\n\n";
  ofs << "static const size_t train_weight_size = " << TrainWeightBufferSize(updatable_train_weights, tensors_map)
      << ";\n\n";
  ofs << "#ifdef MSLITE_TRAIN_BENCHMARK\n"
      << "static const TrainWeightExportItem train_weight_export_items[] = {\n"
      << export_items << "};\n"
      << "static const size_t train_weight_export_item_count = " << params_num << ";\n"
      << "#endif\n\n";

  ofs << "static int PackTrainWeight" << ctx->GetCurModelIndex() << "() {\n"
      << "  if (" << ctx->weight_name() << " == NULL) {\n"
      << "    return RET_ERROR;\n"
      << "  }\n"
      << "  size_t " << ctx->weight_size_name() << " = PackWeightSize" << ctx->GetCurModelIndex()
      << "() + train_weight_size;\n"
      << "  size_t " << ctx->weight_offset_name() << " = train_weight_size;\n";
  for (const auto &block : ctx->init_contents()) {
    ofs << "{\n" << block << "}\n";
  }
  ofs << "  if (" << ctx->weight_size_name() << " < " << ctx->weight_offset_name()
      << ") {\n    return RET_ERROR;\n  }\n";
  ofs << "  return RET_OK;\n"
      << "}\n\n";

  ofs << "int RepackTrainWeight" << ctx->GetCurModelIndex() << "(void) {\n"
      << "  return PackTrainWeight" << ctx->GetCurModelIndex() << "();\n"
      << "}\n\n";

  ofs << "/* Copy train weights into the RAM area used by forward/backward kernels. */\n";
  ofs << "static int LoadTrainWeights(const void *weight_buffer, const size_t *file_offsets) {\n"
      << "  if (" << ctx->weight_name() << " == NULL) {\n"
      << "    return RET_ERROR;\n"
      << "  }\n"
      << "  for (int i = 0; i < " << params_num << "; ++i) {\n"
      << "    if (model_params[i].offset + model_params[i].size > train_weight_size) {\n"
      << "      return RET_ERROR;\n"
      << "    }\n"
      << "    uint8_t *addr = " << ctx->weight_name() << " + model_params[i].offset;\n"
      << "    const void *src = model_params[i].default_addr;\n"
      << "    if (weight_buffer != NULL) {\n"
      << "      size_t offset = file_offsets == NULL ? model_params[i].offset : file_offsets[i];\n"
      << "      if (offset != SIZE_MAX) src = (const uint8_t *)weight_buffer + offset;\n"
      << "    }\n"
      << "    memcpy(addr, src, model_params[i].size);\n"
      << "    *model_params[i].addr = addr;\n"
      << "  }\n";
  if (ctx->train_optimizer_state_size() > 0) {
    MS_CHECK_TRUE_WITHOUT_RET(!ctx->train_optimizer_state_addr().empty(), "train optimizer state address is empty.");
    ofs << "  /* Loading new weights starts a new optimizer session. */\n"
        << "  memset((void *)(" << ctx->train_optimizer_state_addr() << "), 0, " << ctx->train_optimizer_state_size()
        << ");\n";
  }
  ofs << "  /* Repack auxiliary weights after every load so Flash-provided weights affect forward kernels too. */\n"
      << "  return PackTrainWeight" << ctx->GetCurModelIndex() << "();\n"
      << "}\n\n";

  ofs << "int LoadWeight" << ctx->GetCurModelIndex() << "(const void *weight_buffer) {\n"
      << "  return LoadTrainWeights(weight_buffer, NULL);\n}\n\n";
  MS_CHECK_TRUE_WITHOUT_RET(ctx->train_weight_buffer_size() == 0 || !ctx->train_weight_buffer_addr().empty(),
                            "train weight buffer address is empty.");
  const std::string train_weight_buffer_addr =
    ctx->train_weight_buffer_addr().empty() ? "NULL" : ctx->train_weight_buffer_addr();
  ofs << "int Init" << ctx->GetCurModelIndex() << "(void *weight_buffer, int weight_size) {\n"
      << "  (void)weight_buffer;\n"
      << "  (void)weight_size;\n"
      << "  size_t " << ctx->weight_size_name() << " = PackWeightSize" << ctx->GetCurModelIndex()
      << "() + train_weight_size;\n";
  ofs << "  if (" << ctx->weight_size_name() << " > " << ctx->train_weight_buffer_size() << ") {\n"
      << "    return RET_ERROR;\n"
      << "  }\n"
      << "  if (" << ctx->buffer_name() << " == NULL) {\n"
      << "    return RET_ERROR;\n"
      << "  }\n";
  ofs << "  if (" << ctx->weight_size_name() << " > 0) {\n";
  ofs << "    /* m*_weight points to the train weight area in the training buffer. */\n";
  ofs << "    " << ctx->weight_name() << " = (uint8_t *)(" << train_weight_buffer_addr << ");\n";
  ofs << "    memset(" << ctx->weight_name() << ", 0, " << ctx->weight_size_name() << ");\n";
  ofs << "  }\n";
  if (ctx->train_optimizer_state_size() > 0) {
    MS_CHECK_TRUE_WITHOUT_RET(!ctx->train_optimizer_state_addr().empty(), "train optimizer state address is empty.");
    ofs << "  /* Optimizer state persists across RunStep calls until new weights are loaded. */\n"
        << "  memset((void *)(" << ctx->train_optimizer_state_addr() << "), 0, " << ctx->train_optimizer_state_size()
        << ");\n";
  }

  if (config.uses_legacy_train_graph()) {
    ofs << "  static const size_t file_offsets[] = {" << net_offsets << "};\n"
        << "  return LoadTrainWeights(weight_buffer, file_offsets);\n";
  } else {
    ofs << "  return RET_OK;\n";
  }
  ofs << "}\n\n";
}

void CodeCopyTrainOutputsState(std::ofstream &ofs, const int model_index) {
  ofs << "int CopyOutputsDataWithFlag" << model_index << "(void **outputs, int num, bool train_mode);\n\n";
}

namespace {
int CodeModeOutputCopies(std::ofstream &ofs, const std::vector<Tensor *> &outputs,
                         const std::map<Tensor *, std::string> &addresses) {
  ofs << "    if (num != " << outputs.size() << ") return RET_ERROR;\n";
  for (size_t i = 0; i < outputs.size(); ++i) {
    auto *output = outputs[i];
    MS_CHECK_TRUE_MSG(output != nullptr, RET_NULL_PTR, "legacy training output is nullptr");
    const auto address = addresses.find(output);
    if (address == addresses.end() || address->second.empty()) {
      MS_LOG(ERROR) << "missing legacy training output address for " << output->tensor_name();
      return RET_ERROR;
    }
    ofs << "    memcpy(outputs[" << i << "], " << address->second << ", " << output->Size() << ");\n";
  }
  return RET_OK;
}
}  // namespace

int CodeCopyTrainOutputsImplement(std::ofstream &ofs, const std::unique_ptr<CoderContext> &ctx) {
  if (Configurator::GetInstance()->uses_legacy_train_graph()) {
    ofs << "int CopyOutputsDataWithFlag" << ctx->GetCurModelIndex() << "(void **outputs, int num, bool train_mode) {\n"
        << "  if (outputs == NULL) return RET_ERROR;\n  if (train_mode) {\n";
    const auto addresses = ctx->tensors_map();
    MS_CHECK_RET_CODE(CodeModeOutputCopies(ofs, ctx->graph_train_outputs(), addresses),
                      "generate legacy train outputs");
    ofs << "  } else {\n";
    MS_CHECK_RET_CODE(CodeModeOutputCopies(ofs, ctx->graph_eval_outputs(), addresses), "generate legacy eval outputs");
    ofs << "  }\n  return RET_OK;\n}\n";
    return RET_OK;
  }
  auto tensor_map = ctx->tensors_map();
  std::vector<Tensor *> train_outputs = ctx->graph_train_outputs();
  std::vector<Tensor *> eval_outputs = ctx->graph_eval_outputs();
  size_t train_outputs_size = train_outputs.size();
  size_t eval_outputs_size = eval_outputs.size();
  MS_CHECK_TRUE_MSG(train_outputs_size == eval_outputs_size, RET_ERROR, "train and eval output counts differ");

  ofs << "int CopyOutputsDataWithFlag" << ctx->GetCurModelIndex() << "(void **outputs, int num, bool train_mode) {\n"
      << "  if (outputs == NULL) {\n"
      << "    return RET_ERROR;\n"
      << "  }\n"
      << "  (void)train_mode;\n"
      << "  if (num != " << train_outputs_size << ") {\n"
      << "    return RET_ERROR;\n"
      << "  }\n";
  for (size_t i = 0; i < train_outputs_size; ++i) {
    auto *output = train_outputs[i];
    MS_CHECK_TRUE_MSG(output != nullptr, RET_NULL_PTR, "training output is nullptr");
    const auto address = tensor_map.find(output);
    MS_CHECK_TRUE_MSG(address != tensor_map.end() && !address->second.empty(), RET_ERROR,
                      "missing training output address");
    ofs << "  memcpy(outputs[" << i << "], " << address->second << ", " << output->Size() << ");\n";
  }
  ofs << "  return RET_OK;\n"
         "}\n\n";
  return RET_OK;
}
}  // namespace mindspore::lite::micro
