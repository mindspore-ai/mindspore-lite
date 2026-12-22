/**
 * Copyright 2020-2024 Huawei Technologies Co., Ltd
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

#define USE_DEPRECATED_API
#include "tools/converter/converter.h"
#include <dirent.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#define RMDIR _rmdir
#else
#include <unistd.h>
#define RMDIR rmdir
#endif
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <tuple>
#include <algorithm>
#include <numeric>
#include <utility>
#include <vector>

#include "include/api/format.h"
#include "include/api/model.h"
#include "include/registry/model_parser_registry.h"
#include "infer/dynamic_shape.h"
#include "nnacl_c/op_base.h"
#include "src/common/dynamic_library_loader.h"
#include "src/common/file_utils.h"
#include "src/common/log_adapter.h"
#include "src/common/log_util.h"
#include "src/common/prim_util.h"
#include "src/common/primitive_t_utils.h"
#include "src/common/version_manager.h"
#ifdef SUPPORT_TRAIN
#include "src/train/train_populate_parameter.h"
#endif
#include "tools/common/meta_graph_serializer.h"
#include "tools/common/parse_config_utils.h"
#include "tools/common/string_util.h"
#include "src/common/common.h"
#include "tools/common/tensor_util.h"
#include "tools/converter/config_parser/acl_option_param_parser.h"
#include "tools/converter/config_parser/cpu_option_param_parser.h"
#include "tools/converter/config_parser/graph_kernel_param_parser.h"
#include "tools/converter/config_parser/graph_split_param_parser.h"
#include "tools/converter/config_parser/micro_param_parser.h"
#include "tools/converter/micro/coder/coder.h"
#include "tools/converter/config_parser/preprocess_parser.h"
#include "tools/converter/config_parser/quant_param_parser.h"
#include "tools/converter/config_parser/train_param_parser.h"
#include "tools/converter/converter_funcgraph.h"
#include "tools/converter/converter_metagraph.h"
#include "utils/file_utils.h"
#include "tools/converter/converter_packed_node.h"
#include "tools/converter/export_model.h"
#include "tools/optimizer/common/fusion_trace_utils.h"

namespace mindspore {
std::map<std::string, Format> StrToEnumFormatMap = {{"NHWC", Format::NHWC}, {"NCHW", Format::NCHW}};
extern "C" {
void mindspore_log_init();
}
namespace lite {
#define CONVERTER_LOG_ERROR(str)   \
  do {                             \
    MS_LOG(ERROR) << str;          \
    std::cout << str << std::endl; \
  } while (0);

namespace {
constexpr size_t kMaxNum1024 = 1024;
constexpr size_t kPluginPathMaxNum = 10;
constexpr int kPathLengthUpperLimit = 1024;
constexpr size_t kMaxInputShapeLen = 1e6;
constexpr auto kFmk = "fmk";
constexpr auto kModelFile = "modelFile";
constexpr auto kOutputFile = "outputFile";
constexpr auto kWeightFile = "weightFile";
constexpr auto kFp16 = "fp16";
constexpr auto kInputshape = "inputShape";
constexpr auto kInputDataFormat = "inputDataFormat";
constexpr auto kInputDataType = "inputDataType";
constexpr auto kOutputDataType = "outputDataType";
constexpr auto kInfer = "infer";
constexpr size_t kMaxDimNum = 128;
std::map<std::string, FmkType> StrToEnumFmkTypeMap = {
  {"CAFFE", FmkType::kFmkTypeCaffe},  {"MINDIR", FmkType::kFmkTypeMs}, {"TFLITE", FmkType::kFmkTypeTflite},
  {"ONNX", FmkType::kFmkTypeOnnx},    {"TF", FmkType::kFmkTypeTf},     {"PYTORCH", FmkType::kFmkTypePytorch},
  {"MSLITE", FmkType::kFmkTypeMsLite}};
std::map<std::string, DataType> StrToEnumDataTypeMap = {{"FLOAT", DataType::kNumberTypeFloat32},
                                                        {"INT8", DataType::kNumberTypeInt8},
                                                        {"UINT8", DataType::kNumberTypeUInt8},
                                                        {"DEFAULT", DataType::kTypeUnknown}};

#if defined(_WIN32) || defined(_WIN64)
static const char kSlash[] = "\\";
#else
static const char kSlash[] = "/";
#endif

// Deal with early release of 3rd-party plugin library.
static std::vector<std::shared_ptr<DynamicLibraryLoader>> dl_loaders;
bool FileExists(const std::string &path) {
  std::ifstream file(path);
  return file.good();
}

// Parse a switch option that only accepts "on" or "off". Returns false for any other value so the
// caller can report an explicit error instead of silently treating it as disabled.
bool ParseOnOffConfigOption(const std::string &value, bool *enabled) {
  if (enabled == nullptr) {
    return false;
  }
  if (value == kEnableValue) {
    *enabled = true;
    return true;
  }
  if (value == kDisableValue) {
    *enabled = false;
    return true;
  }
  return false;
}

int InitModelFmk(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (StrToEnumFmkTypeMap.find(value) != StrToEnumFmkTypeMap.end()) {
    param->fmk_type = StrToEnumFmkTypeMap.at(value);
  } else {
    std::cerr << "INPUT ILLEGAL: fmk must be TF|TFLITE|CAFFE|MINDIR|ONNX|MSLITE" << std::endl;
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}

int InitModelFile(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (value.empty() || !FileExists(value)) {
    MS_LOG(ERROR) << "model file path is empty or invalid";
    return RET_INPUT_PARAM_INVALID;
  }
  param->model_file = value;
  return RET_OK;
}

int InitModelInputDataType(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (StrToEnumDataTypeMap.find(value) == StrToEnumDataTypeMap.end()) {
    std::cerr << "INPUT INVALID: inputDataType is invalid, supported "
                 "inputDataType: FLOAT | INT8 | UINT8 | DEFAULT"
              << std::endl;
    return RET_INPUT_PARAM_INVALID;
  }
  param->input_data_type = StrToEnumDataTypeMap.at(value);
  return RET_OK;
}

int InitModelOutputDataType(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (StrToEnumDataTypeMap.find(value) == StrToEnumDataTypeMap.end()) {
    std::cerr << "OUTPUT INVALID: outputDataType is invalid, supported "
                 "outputDataType: FLOAT | INT8 | UINT8 | DEFAULT"
              << std::endl;
    return RET_INPUT_PARAM_INVALID;
  }
  param->output_data_type = StrToEnumDataTypeMap.at(value);
  return RET_OK;
}

int InitModelSaveFP16(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (value == "on") {
    param->weight_fp16 = true;
  } else if (value.empty() || value == "off") {
    param->weight_fp16 = false;
  } else {
    std::cerr << "Init save_fp16 failed." << std::endl;
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}

int InitModelTrainMode(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (value == "true") {
    param->train_model = true;
  } else if (value.empty() || value == "false") {
    param->train_model = false;
  } else {
    std::cerr << "INPUT ILLEGAL: trainModel must be true|false " << std::endl;
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}

int InitModelInputShape(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (value.empty()) {
    return RET_OK;
  }
  std::vector<int64_t> shape;
  auto shape_strs = lite::StrSplit(value, std::string(";"));
  for (const auto &shape_str : shape_strs) {
    if (shape_str.empty()) {
      continue;
    }
    shape.clear();
    auto string_split = lite::StrSplit(shape_str, std::string(":"));
    constexpr int kMinShapeSizeInStr = 2;
    if (string_split.size() < kMinShapeSizeInStr) {
      MS_LOG(ERROR) << "shape size must not be less than " << kMinShapeSizeInStr;
      return lite::RET_INPUT_PARAM_INVALID;
    }
    auto name = string_split[0];
    for (size_t i = 1; i < string_split.size() - 1; ++i) {
      name += ":" + string_split[i];
    }
    if (name.empty()) {
      MS_LOG(ERROR) << "input tensor name is empty!";
      return lite::RET_INPUT_PARAM_INVALID;
    }
    auto dim_strs = string_split[string_split.size() - 1];
    if (dim_strs.empty()) {
      MS_LOG(ERROR) << "input tensor dim string is empty!";
      return lite::RET_INPUT_PARAM_INVALID;
    }
    auto dims = lite::StrSplit(dim_strs, std::string(","));
    if (dims.empty()) {
      MS_LOG(ERROR) << "input tensor dim is empty!";
      return lite::RET_INPUT_PARAM_INVALID;
    }
    for (const auto &dim : dims) {
      int64_t dim_value;
      try {
        dim_value = std::stoi(dim);
      } catch (const std::exception &e) {
        MS_LOG(ERROR) << "Get dim failed: " << e.what();
        return lite::RET_INPUT_PARAM_INVALID;
      }
      shape.push_back(dim_value);
    }
    param->input_shape[name] = shape;
  }
  return RET_OK;
}

int InitModelInputDataFormat(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (StrToEnumFormatMap.find(value) != StrToEnumFormatMap.end()) {
    param->input_format = StrToEnumFormatMap.at(value);
  } else if (!value.empty()) {
    MS_LOG(ERROR) << "Input format is invalid.";
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}

int InitModelInfer(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (value == "true") {
    param->pre_infer = true;
  } else if (value == "false" || value.empty()) {
    param->pre_infer = false;
  } else {
    std::cerr << "INPUT ILLEGAL: infer must be true|false " << std::endl;
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}

int InitModelNoFusion(const std::string &value, const std::shared_ptr<ConverterPara> &param) {
  if (value == "true") {
    param->no_fusion = true;
  } else if (value == "false") {
    param->no_fusion = false;
  } else if (!value.empty()) {
    std::cerr << "INPUT ILLEGAL: NoFusion must be true|false " << std::endl;
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}

std::shared_ptr<ConverterPara> CreateConvertParam(const std::map<std::string, string> &model_params) {
  auto param = std::make_shared<ConverterPara>();
  std::map<std::string, std::function<int(const std::string &, const std::shared_ptr<ConverterPara> &)>> parse_funcs = {
    {"fmk", InitModelFmk},
    {"modelFile", InitModelFile},
    {"inputDataType", InitModelInputDataType},
    {"outputDataType", InitModelOutputDataType},
    {"fp16", InitModelSaveFP16},
    {"trainModel", InitModelTrainMode},
    {"inputShape", InitModelInputShape},
    {"inputDataFormat", InitModelInputDataFormat},
    {"infer", InitModelInfer},
    {"NoFusion", InitModelNoFusion}};
  if (model_params.find("fmk") == model_params.end() || model_params.find("modelFile") == model_params.end()) {
    MS_LOG(ERROR) << "INPUT ILLEGAL: fmk and modelFile must be set in [model_param].";
    return nullptr;
  }
  for (auto &pair : model_params) {
    if (parse_funcs.find(pair.first) == parse_funcs.end()) {
      MS_LOG(ERROR) << "INPUT ILLEGAL: `" << pair.first << "` is not supported in [model_param]";
      return nullptr;
    }
    if (parse_funcs[pair.first](pair.second, param) != RET_OK) {
      MS_LOG(ERROR) << pair.first << "'value is invalid";
      return nullptr;
    }
  }
  return param;
}
}  // namespace

STATUS StoreConverterParameters(const std::shared_ptr<ConverterPara> &param) {
  if (param == nullptr) {
    MS_LOG(ERROR) << "Input param is nullptr";
    return RET_INPUT_PARAM_INVALID;
  }
  std::string param_input_shape;
  for (auto i = param->input_shape.cbegin(); i != param->input_shape.cend(); ++i) {
    std::stringstream input_shape_ss;
    string input_shape_str;
    (void)copy(i->second.begin(), i->second.end(), std::ostream_iterator<int>(input_shape_ss, ","));
    input_shape_str = input_shape_ss.str();
    input_shape_str.erase(input_shape_str.end() - 1);
    param_input_shape += i->first + ":" + input_shape_str + ";";
  }
  std::map<std::string, std::map<std::string, std::string>> conver_param_maps;
  conver_param_maps[mindspore::converter::KConverterParam][kFmk] = std::to_string(param->fmk_type);
  conver_param_maps[mindspore::converter::KConverterParam][kModelFile] = param->model_file;
  conver_param_maps[mindspore::converter::KConverterParam][kOutputFile] = param->output_file;
  conver_param_maps[mindspore::converter::KConverterParam][kWeightFile] = param->weight_file;
  std::stringstream weight_fp16_ss;
  weight_fp16_ss << std::boolalpha << param->weight_fp16;
  conver_param_maps[mindspore::converter::KConverterParam][kFp16] = weight_fp16_ss.str();
  conver_param_maps[mindspore::converter::KConverterParam][kInputshape] = param_input_shape;
  conver_param_maps[mindspore::converter::KConverterParam][kInputDataFormat] = std::to_string(param->input_format);
  conver_param_maps[mindspore::converter::KConverterParam][kInputDataType] =
    std::to_string(static_cast<int>(param->input_data_type));
  conver_param_maps[mindspore::converter::KConverterParam][kOutputDataType] =
    std::to_string(static_cast<int>(param->output_data_type));
  std::stringstream pre_infer_ss;
  pre_infer_ss << std::boolalpha << param->pre_infer;
  conver_param_maps[mindspore::converter::KConverterParam][kInfer] = pre_infer_ss.str();
  for (const auto &config_info : conver_param_maps) {
    ConverterInnerContext::GetInstance()->SetExternalUsedConfigInfos(config_info.first, config_info.second);
  }
  return RET_OK;
}

int CheckExistCustomOps(const schema::MetaGraphT *meta_graph, bool *exist_custom_nodes) {
  MS_CHECK_TRUE_MSG(meta_graph != nullptr && exist_custom_nodes != nullptr, RET_ERROR, "input params contain nullptr.");
  flatbuffers::FlatBufferBuilder fbb(kMaxNum1024);
  for (const auto &node : meta_graph->nodes) {
    MS_CHECK_TRUE_RET(node != nullptr, RET_ERROR);
    auto prim = ConvertToPrimitive(node->primitive.get(), &fbb);
    if (prim == nullptr) {
      MS_LOG(ERROR) << "get primitive failed.";
      fbb.Clear();
      return RET_ERROR;
    }
    if (IsCustomNode(prim, static_cast<int>(SCHEMA_CUR))) {
      *exist_custom_nodes = true;
      break;
    }
  }
  fbb.Clear();
  return RET_OK;
}

int PreInference(const schema::MetaGraphT &meta_graph, bool train_model) {
  if (train_model) {
    MS_LOG(WARNING) << "train model dont support pre-infer.";
    return RET_OK;
  }

  bool exist_custom_nodes = false;
  auto check_ret = CheckExistCustomOps(&meta_graph, &exist_custom_nodes);
  if (check_ret == RET_ERROR) {
    MS_LOG(ERROR) << "CheckExistCustomOps failed.";
    return RET_ERROR;
  }
  if (exist_custom_nodes) {
    MS_LOG(WARNING) << "exist custom nodes and will not be pre-infer.";
    return RET_OK;
  }
  mindspore::Model model;
  flatbuffers::FlatBufferBuilder builder(kMaxNum1024);
  auto offset = schema::MetaGraph::Pack(builder, &meta_graph);
  schema::FinishMetaGraphBuffer(builder, offset);
  int size = builder.GetSize();
  auto content = builder.GetBufferPointer();
  if (content == nullptr) {
    MS_LOG(ERROR) << "GetBufferPointer nullptr";
    return RET_ERROR;
  }
  auto context = std::make_shared<mindspore::Context>();
  if (context == nullptr) {
    MS_LOG(ERROR) << "New context failed while running ";
    std::cerr << "New context failed while running " << std::endl;
    return RET_ERROR;
  }
  std::shared_ptr<CPUDeviceInfo> device_info = std::make_shared<CPUDeviceInfo>();
  auto &device_list = context->MutableDeviceInfo();
  device_list.push_back(device_info);

  auto ret = model.Build(content, size, kMindIR_Lite, context);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Build error ";
    std::cerr << "Build error " << std::endl;
    return RET_ERROR;
  }
  for (auto &tensor : model.GetInputs()) {
    if (tensor.Shape().empty() || tensor.DataSize() == 0 ||
        std::find(tensor.Shape().begin(), tensor.Shape().end(), -1) != tensor.Shape().end()) {
      MS_LOG(WARNING) << tensor.Name() << " is dynamic shape and will not be pre-infer.";
      return RET_OK;
    }
    auto status = GenerateRandomData(&tensor);
    if (status != RET_OK) {
      MS_LOG(ERROR) << tensor.Name() << "GenerateRandomData failed.";
      return status;
    }
  }
  std::vector<MSTensor> outputs;
  ret = model.Predict(model.GetInputs(), &outputs);
  if (ret != kSuccess) {
    MS_LOG(ERROR) << "Inference error ";
    std::cerr << "Inference error " << std::endl;
    return RET_ERROR;
  }
  return RET_OK;
}

int ConverterImpl::InitConfigParam(const std::shared_ptr<ConverterPara> &param,
                                   std::map<int, std::map<std::string, std::string>> *model_param_infos) {
  model_param_infos->clear();
  lite::ConfigFileParser config_parser;
  std::map<std::string, std::map<std::string, std::string>> maps;
  auto ret = RET_OK;
  auto parse_map_ret = RET_OK;
  if (!param->config_file.empty()) {
    ret = config_parser.ParseConfigFile(param->config_file, nullptr);
    parse_map_ret = mindspore::lite::ParseConfigFile(param->config_file, &maps, model_param_infos);
  } else {
    ret = config_parser.ParseConfigParam(&param->config_param);
  }
  if (ret != RET_OK || parse_map_ret != RET_OK) {
    MS_LOG(ERROR) << "Parse config param failed!";
    return ret;
  }
  ret = ParseParam(&config_parser, param, model_param_infos, maps);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Parse param failed.";
    return ret;
  }
  return RET_OK;
}

// The trailing ParseParam steps (transform/dynamic quant, graph kernel, graph split) live here to
// keep ParseParam itself under the lizard CCN/NLOC ceilings.
int ConverterImpl::ParseRemainingParams(lite::ConfigFileParser *config_parser,
                                        const std::shared_ptr<ConverterPara> &param) {
  auto ret =
    lite::QuantParamParser::ParseTransformQuant(config_parser->GetTransformQuantString(), &param->transformQuantParam);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Parse transform quant param failed.";
    return ret;
  }
  ret = lite::QuantParamParser::ParseDynamicQuant(config_parser->GetDynamicQuantString(), &param->dynamicQuantParam);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Parse dynamic quant param failed.";
    return ret;
  }
  lite::GraphKernelParamParser graph_kernel_parser;
  ret = graph_kernel_parser.ParseGraphKernelCfg(config_parser->GetGraphKernelString(), &param->graphKernelParam);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Parse graph kernel param failed.";
    return ret;
  }
  lite::GraphSplitParamParser graph_split_parser;
  ret = graph_split_parser.ParseGraphSplitCfg(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Parse split graph param failed!";
    return ret;
  }
  return RET_OK;
}

int ConverterImpl::ParseParam(lite::ConfigFileParser *config_parser, const std::shared_ptr<ConverterPara> &param,
                              const std::map<int, std::map<std::string, std::string>> *model_param_infos,
                              const std::map<std::string, std::map<std::string, std::string>> maps) {
  param->config_infos = maps;
  // ascend_context.enable_weight_prefetch is consumed by the ACL pass. Parse and validate it here so
  // that an invalid value fails the conversion before any graph conversion happens.
  auto ascend_config = param->config_infos.find(lite::kAscendContextSection);
  if (ascend_config != param->config_infos.end()) {
    auto prefetch_config = ascend_config->second.find(lite::kEnableWeightPrefetch);
    if (prefetch_config != ascend_config->second.end()) {
      if (!ParseOnOffConfigOption(prefetch_config->second, &param->enable_weight_prefetch)) {
        MS_LOG(ERROR) << "Invalid value \"" << prefetch_config->second << "\" for \"" << lite::kEnableWeightPrefetch
                      << "\" in [" << lite::kAscendContextSection << "], only \"on\" or \"off\" is supported.";
        return RET_ERROR;
      }
    }
  }
  auto ret = RET_OK;
  if (model_param_infos->empty()) {
    ret =
      lite::PreprocessParser::ParsePreprocess(config_parser->GetDataPreProcessString(), &param->dataPreProcessParam);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Parse preprocess failed.";
      return ret;
    }
    ret = lite::QuantParamParser::ParseCommonQuant(config_parser->GetCommonQuantString(), &param->commonQuantParam);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Parse common quant param failed.";
      return ret;
    }
    ret = lite::QuantParamParser::ParseFullQuant(config_parser->GetFullQuantString(), &param->fullQuantParam);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Parse full quant param failed.";
      return ret;
    }
    ret = lite::QuantParamParser::ParseWeightQuant(config_parser->GetWeightQuantString(), &param->weightQuantParam);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Parse full quant param failed.";
      return ret;
    }
    ret = lite::QuantParamParser::ParseMixedBitWeightQuant(config_parser->GetMixedBitWeightQuantString(),
                                                           &param->mixedBitWeightQuantParam);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Parse mixed bit weight quant param failed.";
      return ret;
    }
    // Fusion tracing pays off only when a per-layer list or the decision report needs the
    // origin domain; keep plain conversions record-free.
    const auto &common_quant = param->commonQuantParam;
    const bool per_layer_active = !common_quant.quant_node.empty() || !common_quant.quant_op_type.empty() ||
                                  !common_quant.skip_quant_node.empty() || !common_quant.skip_quant_op_type.empty() ||
                                  !common_quant.layer_decision_report.empty();
    opt::SetFusionTraceEnabled(per_layer_active);
    ret = InitExtendedIntegrationInfo(param, *config_parser);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Parse extended integration info failed.";
      return ret;
    }
    std::string output_file = param->output_file;
    param->aclModelOptionCfgParam.om_file_path = output_file;
    auto dir_pos = output_file.find_last_of('/');
    param->aclModelOptionCfgParam.dump_model_name =
      dir_pos != std::string::npos ? output_file.substr(dir_pos + 1) : output_file;
    lite::AclOptionParamParser acl_param_parser;
    ret = acl_param_parser.ParseAclOptionCfg(config_parser->GetAclOptionCfgString(), &param->aclModelOptionCfgParam);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Parse acl option param failed.";
      return ret;
    }
    // parse ascend_context in config file, the priority is higher
    if (maps.find("ascend_context") != maps.end()) {
      auto map = maps.at("ascend_context");
      if (!config_parser->SetParamByConfigfile(param, map)) {
        MS_LOG(ERROR) << "Failed to parse config item ascend_context";
        return RET_ERROR;
      }
    }
    if (!param->config_file.empty()) {
      (void)CheckOfflineParallelConfig(param->config_file, &param->parallel_split_config);
    }

    lite::CpuOptionParamParser cpu_param_parser;
    ret = cpu_param_parser.ParseCpuOptionCfg(config_parser->GetCpuOptionCfgString(), &param->cpuOptionCfgParam);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Parse cpu option param failed.";
      return ret;
    }
  }
  MS_LOG(INFO) << "If there are multi models, only support micro_param and "
                  "model_param, other configure can not take effect";

  lite::MicroParamParser micro_param_parser;
  ret = micro_param_parser.ParseMicroParam(config_parser->GetMicroParamString(), &param->microParam);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Parse micro param failed.";
    return ret;
  }
  lite::TrainParamParser train_param_parser;
  ret = train_param_parser.ParseTrainParam(config_parser->GetTrainParamString(), &param->microParam.train_param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Parse train param failed.";
    return ret;
  }
  if (param->microParam.train_param.train_mode == lite::micro::TrainMode::kFp32 ||
      param->microParam.train_param.train_mode == lite::micro::TrainMode::kQasInt8) {
    param->microParam.codegen_mode = "Train";
  }
  return ParseRemainingParams(config_parser, param);
}

int ConverterImpl::InitExtendedIntegrationInfo(const std::shared_ptr<ConverterPara> &param,
                                               const lite::ConfigFileParser &config_parser) {
  auto extended_info = config_parser.GetRegistryInfoString();
  if (!extended_info.plugin_path.empty()) {
    const char delimiter = ';';
    auto relative_path = lite::SplitStringToVector(extended_info.plugin_path, delimiter);
    if (relative_path.size() > kPluginPathMaxNum) {
      MS_LOG(ERROR) << "extended plugin library's num is too big, which "
                       "shouldn't be larger than "
                    << kPluginPathMaxNum;
      return RET_INPUT_PARAM_INVALID;
    }
    for (auto &i : relative_path) {
      auto real_path = lite::RealPath(i.c_str());
      if (real_path.empty()) {
        MS_LOG(ERROR) << "Invalid plugin path: " << i;
        return RET_INPUT_PARAM_INVALID;
      }
      param->plugins_path.push_back(real_path);
    }
  }

  if (!extended_info.disable_fusion.empty()) {
    if (extended_info.disable_fusion == "on") {
      param->no_fusion = true;
    } else if (extended_info.disable_fusion == "off") {
      param->no_fusion = false;
    } else {
      std::cerr << "CONFIG SETTING ILLEGAL: disable_fusion should be on/off" << std::endl;
      return RET_INPUT_PARAM_INVALID;
    }
  }

  if (!extended_info.enable_const_fold.empty()) {
    if (extended_info.enable_const_fold == "on") {
      param->enable_const_fold = true;
    } else if (extended_info.enable_const_fold == "off") {
      param->enable_const_fold = false;
    } else {
      std::cerr << "CONFIG SETTING ILLEGAL: enable_const_fold should be on/off" << std::endl;
      return RET_INPUT_PARAM_INVALID;
    }
  }

  if (!extended_info.fusion_blacklists.empty()) {
    std::vector<std::string> fusions = SplitStringToVector(extended_info.fusion_blacklists, ",");
    for (const auto &fusion : fusions) {
      bool inserted = false;
      std::tie(std::ignore, inserted) = param->fusion_blacklists.insert(fusion);
      if (inserted) {
        MS_LOG(DEBUG) << "Value was inserted successfully.";
      }
    }
  }
  return RET_OK;
}

bool ConverterImpl::CheckOfflineParallelConfig(const std::string &file, ParallelSplitConfig *parallel_split_config) {
  // device: [device0 device1] ---> {cpu, gpu}
  // computeRate: [x: y] x >=0 && y >=0 && x/y < 10
  MS_ASSERT(parallel_split_config != nullptr);
  std::vector<std::string> config_devices = {"cpu", "gpu", "npu"};
  auto compute_rate_result = GetStrFromConfigFile(file, kComputeRate);
  if (compute_rate_result.empty()) {
    return false;
  }
  std::string device0_result = GetStrFromConfigFile(file, kSplitDevice0);
  if (device0_result.empty()) {
    return false;
  }
  std::string device1_result = GetStrFromConfigFile(file, kSplitDevice1);
  if (device1_result.empty()) {
    return false;
  }
  bool device0_flag = false;
  bool device1_flag = false;
  for (const auto &device : config_devices) {
    if (device == device0_result) {
      device0_flag = true;
    }
    if (device == device1_result) {
      device1_flag = true;
    }
  }
  if (!device0_flag || !device1_flag) {
    return false;
  }
  const char delimiter = ';';
  std::vector<std::string> device_rates = lite::SplitStringToVector(compute_rate_result, delimiter);
  const char colon = ':';
  for (const auto &device : device_rates) {
    std::vector<std::string> rate = lite::SplitStringToVector(device, colon);
    int64_t compute_rate = 0;
    try {
      compute_rate = std::stoi(rate.back());
    } catch (const std::exception &e) {
      MS_LOG(ERROR) << "Get compute rate failed: " << e.what();
      return false;
    }
    parallel_split_config->parallel_compute_rates_.push_back(compute_rate);
  }
  const size_t support_rates_num = 2;
  if (parallel_split_config->parallel_compute_rates_.size() != support_rates_num) {
    return false;
  }
  int64_t bigger_rate = INT32_MIN;
  int64_t smaller_rate = INT32_MAX;
  for (const auto &rate : parallel_split_config->parallel_compute_rates_) {
    if (rate <= 0 || rate > INT32_MAX) {
      return false;
    }
    bigger_rate = std::max(rate, bigger_rate);
    smaller_rate = std::min(rate, smaller_rate);
  }
  parallel_split_config->parallel_devices_.push_back(device0_result);
  parallel_split_config->parallel_devices_.push_back(device1_result);
  // parall_split_type will extend by other user's attr
  parallel_split_config->parallel_split_type_ = SplitByUserRatio;
  if (smaller_rate == 0) {
    MS_LOG(ERROR) << "smaller_rate is zero";
    return false;
  }
  return bigger_rate / smaller_rate <= kMaxSplitRatio;
}

std::string ConverterImpl::GetStrFromConfigFile(const std::string &file, const std::string &target_key) {
  std::string res;
  if (file.empty()) {
    MS_LOG(ERROR) << "file is nullptr";
    return res;
  }
  auto resolved_path = std::make_unique<char[]>(PATH_MAX);
  if (resolved_path == nullptr) {
    MS_LOG(ERROR) << "new resolved_path failed";
    return "";
  }

#ifdef _WIN32
  auto *real_path = _fullpath(resolved_path.get(), file.c_str(), kPathLengthUpperLimit);
#else
  char *real_path = realpath(file.c_str(), resolved_path.get());
#endif
  if (real_path == nullptr || strlen(real_path) == 0) {
    MS_LOG(ERROR) << "file path is not valid : " << file;
    return "";
  }
  std::ifstream ifs(resolved_path.get());
  if (!ifs.good()) {
    MS_LOG(ERROR) << "file: " << real_path << " is not exist";
    return res;
  }
  if (!ifs.is_open()) {
    MS_LOG(ERROR) << "file: " << real_path << "open failed";
    return res;
  }
  std::string line;
  while (std::getline(ifs, line)) {
    lite::Trim(&line);
    if (line.empty() || line.at(0) == '#' || line.at(0) == '[') {
      continue;
    }
    auto index = line.find('=');
    if (index == std::string::npos) {
      MS_LOG(ERROR) << "the config file is invalid, can not find '=', please check";
      return "";
    }
    auto key = line.substr(0, index);
    auto value = line.substr(index + 1);
    lite::Trim(&key);
    lite::Trim(&value);
    if (key == target_key) {
      return value;
    }
  }
  return res;
}

int CheckFmkType(const std::shared_ptr<ConverterPara> &param) {
  if (param != nullptr) {
    std::set valid_values = {FmkType::kFmkTypeTf,     FmkType::kFmkTypeCaffe,  FmkType::kFmkTypeOnnx,
                             FmkType::kFmkTypeMs,     FmkType::kFmkTypeTflite, FmkType::kFmkTypePytorch,
                             FmkType::kFmkTypeMsLite, FmkType::kFmkTypeOM};
    if (std::find(valid_values.begin(), valid_values.end(), param->fmk_type) == valid_values.end()) {
      MS_LOG(ERROR) << "INPUT ILLEGAL: fmk_type must be "
                       "kFmkTypeTf|kFmkTypeCaffe|kFmkTypeOnnx|kFmkTypeMs|"
                       "kFmkTypeTflite|kFmkTypeMsLite"
                    << ", but got " << param->fmk_type;
      return RET_INPUT_PARAM_INVALID;
    }
    if (param->fmk_type != converter::kFmkTypeCaffe && !param->weight_file.empty()) {
      MS_LOG(ERROR) << "INPUT ILLEGAL: weight_file is not a valid flag";
      return RET_INPUT_PARAM_INVALID;
    }
  }
  return RET_OK;
}

int CheckModelFile(const std::shared_ptr<ConverterPara> &param) {
  if (param != nullptr) {
    if (param->model_file.empty()) {
      MS_LOG(ERROR) << "INPUT MISSING: model file path is necessary";
      return RET_INPUT_PARAM_INVALID;
    }
  }
  return RET_OK;
}

int CheckOutputFile(const std::shared_ptr<ConverterPara> &param) {
  if (param != nullptr && param->aclModelOptionCfgParam.offline) {
    if (param->output_file.empty()) {
      MS_LOG(ERROR) << "INPUT MISSING: output file path is necessary";
      return RET_INPUT_PARAM_INVALID;
    }

#ifdef _WIN32
    replace(param->output_file.begin(), param->output_file.end(), '/', '\\');
#endif

    if (param->output_file.rfind('/') == param->output_file.length() - 1 ||
        param->output_file.rfind('\\') == param->output_file.length() - 1) {
      MS_LOG(ERROR) << "INPUT ILLEGAL: output file must be a valid file path";
      return RET_INPUT_PARAM_INVALID;
    }
    param->aclModelOptionCfgParam.om_file_path = param->output_file;
  }
  return RET_OK;
}

int CheckInputShape(const std::shared_ptr<ConverterPara> &param) {
  if (param != nullptr) {
    if (param->input_shape.empty()) {
      return RET_OK;
    }
    for (const auto &elem : param->input_shape) {
      std::vector<int64_t> dims = elem.second;
      if (dims.empty()) {
        MS_LOG(ERROR) << "INPUT MISSING: input tensor dim is empty";
        return lite::RET_INPUT_PARAM_INVALID;
      }
      bool has_negative_dim = std::any_of(dims.begin(), dims.end(), [](int64_t dim) { return dim < 0; });
      if (has_negative_dim) {
        MS_LOG(ERROR) << "INPUT ILLEGAL: Unsupported dim < 0.";
        return lite::RET_INPUT_PARAM_INVALID;
      }
    }
  }
  return RET_OK;
}

int CheckInputFormat(const std::shared_ptr<ConverterPara> &param) {
  if (param != nullptr) {
    std::set valid_values = {NHWC, NCHW};
    if (std::find(valid_values.begin(), valid_values.end(), param->input_format) == valid_values.end()) {
      MS_LOG(ERROR) << "INPUT ILLEGAL: input_format is not in {NHWC, NCHW}, but got " << param->input_format;
      return RET_INPUT_PARAM_INVALID;
    }
  }
  return RET_OK;
}

int CheckInputOutputDataType(const std::shared_ptr<ConverterPara> &param) {
  if (param != nullptr) {
    std::set input_valid_values = {
      DataType::kNumberTypeFloat16, DataType::kNumberTypeFloat32, DataType::kNumberTypeInt8, DataType::kNumberTypeUInt8,
      DataType::kNumberTypeInt32,   DataType::kNumberTypeInt64,   DataType::kTypeUnknown};
    if (std::find(input_valid_values.begin(), input_valid_values.end(), param->input_data_type) ==
        input_valid_values.end()) {
      MS_LOG(ERROR) << "INPUT ILLEGAL: input_data_type is not in "
                       "{kNumberTypeFloat32, kNumberTypeInt8, "
                    << "kNumberTypeUInt8, kTypeUnknown}, but got " << param->input_data_type;
      return RET_INPUT_PARAM_INVALID;
    }

    std::set output_valid_values = {DataType::kNumberTypeFloat16, DataType::kNumberTypeFloat32,
                                    DataType::kNumberTypeInt8, DataType::kNumberTypeUInt8, DataType::kTypeUnknown};
    if (std::find(output_valid_values.begin(), output_valid_values.end(), param->output_data_type) ==
        output_valid_values.end()) {
      MS_LOG(ERROR) << "INPUT ILLEGAL: output_data_type is not in "
                       "{kNumberTypeFloat32, kNumberTypeInt8, "
                    << "kNumberTypeUInt8, kTypeUnknown}, but got " << param->output_data_type;
      return RET_INPUT_PARAM_INVALID;
    }
  }
  return RET_OK;
}

int CheckSaveType(const std::shared_ptr<ConverterPara> &param) {
  if (param != nullptr) {
    std::set valid_values = {kMindIR, kMindIR_Lite};
    if (std::find(valid_values.begin(), valid_values.end(), param->save_type) == valid_values.end()) {
      MS_LOG(ERROR) << "INPUT ILLEGAL: save_type is not in {kMindIR, "
                       "kMindIR_Lite}, but got "
                    << param->save_type;
      return RET_INPUT_PARAM_INVALID;
    }
  }
  return RET_OK;
}

int CheckTrainModel(const std::shared_ptr<ConverterPara> &param) {
  if (param != nullptr) {
    if (param->train_model) {
      if (param->fmk_type != converter::FmkType::kFmkTypeMs) {
        MS_LOG(ERROR) << "INPUT ILLEGAL: train model converter supporting only "
                         "MINDIR format";
        return RET_INPUT_PARAM_INVALID;
      }
      if ((param->input_data_type != DataType::kNumberTypeFloat32) &&
          (param->input_data_type != DataType::kTypeUnknown)) {
        MS_LOG(ERROR) << "INPUT ILLEGAL: train model converter supporting only "
                         "FP32 input tensors";
        return RET_INPUT_PARAM_INVALID;
      }
      if ((param->output_data_type != DataType::kNumberTypeFloat32) &&
          (param->output_data_type != DataType::kTypeUnknown)) {
        MS_LOG(ERROR) << "INPUT ILLEGAL: train model converter supporting only "
                         "FP32 output tensors";
        return RET_INPUT_PARAM_INVALID;
      }
    }
  }
  return RET_OK;
}

int CheckDevice(const std::shared_ptr<ConverterPara> &param) {
  if (param != nullptr && !(param->device.empty())) {
    std::set valid_values = {"Ascend310", "Ascend310P", "Ascend", "GPU"};
    if (std::find(valid_values.begin(), valid_values.end(), param->device) == valid_values.end()) {
      MS_LOG(ERROR) << "INPUT ILLEGAL: device is not in {GPU, Ascend, "
                       "Ascend310, Ascend310P}, got "
                    << param->device;
      return RET_INPUT_PARAM_INVALID;
    }
  }
  return RET_OK;
}

int CheckValueParam(const std::shared_ptr<ConverterPara> &param, bool is_multi_model) {
  if (param == nullptr) {
    MS_LOG(ERROR) << "INPUT MISSING: param is nullptr.";
    return RET_INPUT_PARAM_INVALID;
  }

  auto ret = CheckFmkType(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check value of fmk_type failed.";
    return RET_INPUT_PARAM_INVALID;
  }

  ret = CheckModelFile(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check value of model_file failed.";
    return RET_INPUT_PARAM_INVALID;
  }

  if (!is_multi_model) {
    ret = CheckOutputFile(param);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Check value of output_file failed.";
      return RET_INPUT_PARAM_INVALID;
    }
  }

  ret = CheckInputShape(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check value of input_shape failed.";
    return RET_INPUT_PARAM_INVALID;
  }

  ret = CheckInputFormat(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check value of input_format failed.";
    return RET_INPUT_PARAM_INVALID;
  }

  ret = CheckInputOutputDataType(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check value of input_data_type or output_data_type failed.";
    return RET_INPUT_PARAM_INVALID;
  }

  ret = CheckSaveType(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check value of save_type failed.";
    return RET_INPUT_PARAM_INVALID;
  }

  ret = CheckTrainModel(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check value of train model failed.";
    return RET_INPUT_PARAM_INVALID;
  }

  ret = CheckDevice(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Check device failed.";
    return RET_INPUT_PARAM_INVALID;
  }

  return RET_OK;
}

int ParseStringInputShape(const std::string &input_shape_str,
                          std::map<std::string, std::vector<int64_t>> *input_shape) {
  if (input_shape_str.size() > kMaxInputShapeLen) {
    MS_LOG(ERROR) << "input shape too long! input shape size:" << input_shape_str.size();
    return RET_ERROR;
  }
  std::istringstream input_shape_stream(input_shape_str);
  std::string token;
  while (std::getline(input_shape_stream, token, ';')) {
    size_t pos = token.find_last_of(':');
    if (pos != std::string::npos) {
      std::string name = token.substr(0, pos);
      std::string numbers = token.substr(pos + 1);
      // Remove '[' and ']' characters from numbers
      numbers.erase(std::remove(numbers.begin(), numbers.end(), '['), numbers.end());
      numbers.erase(std::remove(numbers.begin(), numbers.end(), ']'), numbers.end());

      std::istringstream numStream(numbers);
      std::string numStr;
      while (std::getline(numStream, numStr, ',')) {
        (*input_shape)[name].push_back(std::stoi(numStr));
      }
    }
  }
  return RET_OK;
}

bool CompareInputShape(const std::map<std::string, std::vector<int64_t>> &input_shape_param,
                       const std::map<std::string, std::vector<int64_t>> &input_shape_config) {
  if (input_shape_param.size() != input_shape_config.size()) {
    return false;
  }
  // Iterate through map1 and compare with map2
  for (auto it1 = input_shape_param.begin(), it2 = input_shape_config.begin(); it1 != input_shape_param.end();
       ++it1, ++it2) {
    // Compare keys
    if (it1->first != it2->first) {
      return false;
    }
    if (it1->second.size() != it2->second.size()) {
      return false;
    }
    // Compare value vectors using std::equal
    if (!std::equal(it1->second.begin(), it1->second.end(), it2->second.begin())) {
      return false;
    }
  }
  return true;
}

bool ShapeMapIsDynamicShape(std::map<std::string, std::vector<int64_t>> input_shape) {
  for (auto it : input_shape) {
    if (any_of(it.second.begin(), it.second.end(), [](int i) { return i == -1; })) {
      return true;
    }
  }
  return false;
}

int ConverterImpl::UnifyInputShape(const std::shared_ptr<ConverterPara> &param) {
  if (param->device.find("Ascend") == std::string::npos) {
    return RET_OK;
  }
  auto input_shape_param = param->input_shape;
  std::string input_shape_config_str = "";
  auto config_infos = param->config_infos;
  bool has_dynamic_dims = false;
  if (config_infos.find(kAclBuildOptionParam) != config_infos.end()) {
    auto acl_build_options_section = config_infos.at(kAclBuildOptionParam);
    if (acl_build_options_section.find(kInputShapeKey) != acl_build_options_section.end()) {
      input_shape_config_str = acl_build_options_section.at(kInputShapeKey);
    }
    if (acl_build_options_section.find(kDynamicDimsSearchKey) != acl_build_options_section.end()) {
      has_dynamic_dims = true;
    }
  }
  std::map<std::string, std::vector<int64_t>> input_shape_config;
  auto ret = ParseStringInputShape(input_shape_config_str, &input_shape_config);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "ParseStringInputShape failed! ret:" << ret << "!";
    return ret;
  }
  if (ShapeMapIsDynamicShape(input_shape_config) && has_dynamic_dims) {
    size_t dim_num = 0;
    for (auto &shape : input_shape_config) {
      dim_num += shape.second.size();
    }
    if (dim_num > kMaxDimNum) {
      MS_LOG(ERROR) << "The dynamic dim model supports a maximum total winput "
                       "shape of 128! Current num:"
                    << dim_num << "!";
      return RET_ERROR;
    }
  }
  if (!input_shape_param.empty() && !input_shape_config.empty()) {
    bool compare_res = CompareInputShape(input_shape_param, input_shape_config);
    if (compare_res == false) {
      MS_LOG(ERROR) << "Input shape of input param not equal to input shape of config!";
      return RET_INPUT_PARAM_INVALID;
    }
  } else if (input_shape_param.size() == 0 && input_shape_config.size() > 0 &&
             !ShapeMapIsDynamicShape(input_shape_config)) {
    param->input_shape = input_shape_config;
    for (auto &it : input_shape_config) {
      lite::ConverterInnerContext::GetInstance()->UpdateGraphInputTensorShape(it.first, it.second);
    }
  }
  return RET_OK;
}
std::string ConvertMapToString(const std::map<std::string, std::vector<int64_t>> &mapData) {
  std::stringstream ss;
  bool first = true;
  for (const auto &entry : mapData) {
    if (!first) {
      ss << ";";  // Add ';' separator except before the first entry
    }
    first = false;
    const std::string &key = entry.first;
    const std::vector<int64_t> &vec = entry.second;
    ss << key << ":";
    bool firstNum = true;
    for (const auto &num : vec) {
      if (!firstNum) {
        ss << ",";
      }
      firstNum = false;
      ss << num;
    }
  }
  return ss.str();
}

int ConverterImpl::RecordSupportedDynamicDims(const std::shared_ptr<ConverterPara> &param, FuncGraphPtr func_graph) {
  if (param->device.find("Ascend") == std::string::npos) {
    return RET_OK;
  }
  std::string input_shape_config_str = "";
  auto config_infos = param->config_infos;
  if (config_infos.find(kAclBuildOptionParam) != config_infos.end()) {
    auto acl_build_section = config_infos.at(kAclBuildOptionParam);
    if (acl_build_section.find(kInputShapeKey) != acl_build_section.end()) {
      input_shape_config_str = acl_build_section.at(kInputShapeKey);
    }
  }
  std::string dynamic_dim_str = "";
  if (config_infos.find(kAclBuildOptionParam) != config_infos.end()) {
    auto acl_build_section = config_infos.at(kAclBuildOptionParam);
    if (acl_build_section.find(kDynamicDimsSearchKey) != acl_build_section.end()) {
      dynamic_dim_str = acl_build_section.at(kDynamicDimsSearchKey);
    }
  }
  if (input_shape_config_str != "") {
    func_graph->set_attr(kInputShapeKey, MakeValue(input_shape_config_str));
  } else {
    auto input_shape_param = param->input_shape;
    if (input_shape_param.size() > 0) {
      auto input_shape_param_str = ConvertMapToString(input_shape_param);
      func_graph->set_attr(kInputShapeKey, MakeValue(input_shape_param_str));
    }
  }
  if (dynamic_dim_str != "") {
    func_graph->set_attr(kDynamicDimsKey, MakeValue(dynamic_dim_str));
  }
  return RET_OK;
}

int ConverterImpl::LoadPluginLib(const std::shared_ptr<ConverterPara> &param) {
  if (!param->plugins_path.empty()) {
    for (auto &path : param->plugins_path) {
      auto dl_loader = std::make_shared<DynamicLibraryLoader>();
      MS_CHECK_TRUE_RET(dl_loader != nullptr, RET_ERROR);
      auto status = dl_loader->Open(path);
      if (status != RET_OK) {
        MS_LOG(ERROR) << "open dynamic library failed. " << path;
        return RET_ERROR;
      }
      dl_loaders.emplace_back(dl_loader);
    }
  }
  return RET_OK;
}

namespace {
bool IsDirectoryPath(const std::string &path) {
  struct stat st = {};
  if (stat(path.c_str(), &st) != 0) {
    return false;
  }
  return S_ISDIR(st.st_mode);
}

constexpr const char *kOnnxSuffix = ".onnx";
constexpr const char *kRankDirPrefix = "rank";
// Every mindir of the batch is graph-only (the weights live in the batch-wide shared file), so it
// gets the same "_graph" suffix the single-model SplitSave path uses for a graph-only mindir.
constexpr const char *kGraphOnlySuffix = "_graph";

// Multi-model directory conversion is only supported for ONNX -> MindIR with --optimize=none. Every
// model of the batch brings its own shape, and a config file describes a single model, so neither
// inputShape nor a config file is accepted together with a directory either.
int CheckDirectoryConvertParam(const std::shared_ptr<ConverterPara> &param) {
  if (param->fmk_type != FmkType::kFmkTypeOnnx || param->save_type != kMindIR || !param->no_fusion) {
    MS_LOG(ERROR) << "Directory modelFile only supports ONNX to MindIR conversion with --optimize=none currently.";
    return RET_INPUT_PARAM_INVALID;
  }
  if (!param->input_shape.empty()) {
    MS_LOG(ERROR) << "inputShape is not supported when modelFile is a directory.";
    return RET_INPUT_PARAM_INVALID;
  }
  if (!param->config_file.empty() || !param->config_param.empty()) {
    MS_LOG(ERROR) << "configFile is not supported when modelFile is a directory.";
    return RET_INPUT_PARAM_INVALID;
  }
  return RET_OK;
}

bool HasOnnxSuffix(const char *name) {
  auto name_len = strlen(name);
  auto suffix_len = strlen(kOnnxSuffix);
  return name_len > suffix_len && strcmp(name + name_len - suffix_len, kOnnxSuffix) == 0;
}

// Parse "rank<N>", where N is a plain non-negative integer without leading zeros.
bool ParseRankIndex(const std::string &name, int *rank_index) {
  size_t prefix_len = strlen(kRankDirPrefix);
  if (name.size() <= prefix_len || name.compare(0, prefix_len, kRankDirPrefix) != 0) {
    return false;
  }
  auto digits = name.substr(prefix_len);
  if (digits.size() > 1 && digits.front() == '0') {
    return false;
  }
  if (!std::all_of(digits.begin(), digits.end(), [](char digit) { return digit >= '0' && digit <= '9'; })) {
    return false;
  }
  try {
    *rank_index = std::stoi(digits);
  } catch (const std::exception &) {
    return false;
  }
  return true;
}

// Collect the direct child directories named rank0..rankn; they have to be consecutive.
int CollectRankDirs(const std::string &input_dir, std::vector<std::pair<int, std::string>> *rank_dirs) {
  DIR *dir = opendir(input_dir.c_str());
  if (dir == nullptr) {
    MS_LOG(ERROR) << "Open dir " << input_dir << " failed.";
    return RET_ERROR;
  }
  std::vector<std::string> ignored_entries;
  dirent *entry = nullptr;
  while ((entry = readdir(dir)) != nullptr) {
    if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
      continue;
    }
    auto entry_path = input_dir + "/" + entry->d_name;
    struct stat st = {};
    if (stat(entry_path.c_str(), &st) != 0) {
      continue;
    }
    int rank_index = 0;
    if (ParseRankIndex(entry->d_name, &rank_index) && S_ISDIR(st.st_mode)) {
      rank_dirs->emplace_back(rank_index, entry_path);
      continue;
    }
    // Everything that is not a rankN directory is ignored. Report the entries that could be models
    // (a directory, or a stray *.onnx) so that a naming mistake does not silently drop models.
    if (S_ISDIR(st.st_mode) || (S_ISREG(st.st_mode) && HasOnnxSuffix(entry->d_name))) {
      ignored_entries.emplace_back(entry->d_name);
    }
  }
  (void)closedir(dir);
  if (!ignored_entries.empty()) {
    std::sort(ignored_entries.begin(), ignored_entries.end());
    auto ignored =
      std::accumulate(ignored_entries.begin(), ignored_entries.end(), std::string(),
                      [](const std::string &names, const std::string &name) { return names + name + " "; });
    MS_LOG(WARNING) << "Entries under " << input_dir << " that are not rankN directories are ignored: " << ignored;
  }
  if (rank_dirs->empty()) {
    MS_LOG(ERROR) << "No rank directory named rankN found under " << input_dir;
    return RET_INPUT_PARAM_INVALID;
  }
  std::sort(rank_dirs->begin(), rank_dirs->end());
  for (size_t i = 0; i < rank_dirs->size(); ++i) {
    if (rank_dirs->at(i).first != static_cast<int>(i)) {
      MS_LOG(ERROR) << "Rank directories under " << input_dir << " must be named rank0..rankn consecutively, but got "
                    << rank_dirs->at(i).second;
      return RET_INPUT_PARAM_INVALID;
    }
  }
  return RET_OK;
}

// Remove the files produced by a failed batch and the directories that became empty, so the output
// tree is left as it was. rmdir() refuses non-empty directories, so pre-existing content is kept.
void RemoveProducedOutput(const std::string &output_root, const std::vector<std::string> &files) {
  std::vector<std::string> dirs;
  for (const auto &file : files) {
    (void)std::remove(file.c_str());
    auto sep = file.find_last_of('/');
    if (sep != std::string::npos) {
      dirs.push_back(file.substr(0, sep));
    }
  }
  // A child path is always longer than its ancestors, so removing by descending length handles the
  // deepest directory first and lets its parents become empty.
  std::sort(dirs.begin(), dirs.end(),
            [](const std::string &lhs, const std::string &rhs) { return lhs.size() > rhs.size(); });
  const std::string root_prefix = output_root + "/";
  for (const auto &dir : dirs) {
    auto current = dir;
    while (current == output_root || current.compare(0, root_prefix.size(), root_prefix) == 0) {
      if (RMDIR(current.c_str()) != 0) {
        break;
      }
      auto sep = current.find_last_of('/');
      if (sep == std::string::npos) {
        break;
      }
      current = current.substr(0, sep);
    }
  }
}

}  // namespace

int ConverterImpl::CollectOnnxFiles(const std::string &input_dir, std::vector<std::string> *onnx_files) {
  MS_CHECK_TRUE_MSG(onnx_files != nullptr, RET_ERROR, "onnx_files is nullptr.");
  DIR *dir = opendir(input_dir.c_str());
  MS_CHECK_TRUE_MSG(dir != nullptr, RET_ERROR, "Open dir " + input_dir + " failed.");
  dirent *entry = nullptr;
  while ((entry = readdir(dir)) != nullptr) {
    if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
      continue;
    }
    auto file_path = input_dir + "/" + entry->d_name;
    struct stat st = {};
    if (stat(file_path.c_str(), &st) != 0) {
      continue;
    }
    if (S_ISDIR(st.st_mode)) {
      auto ret = CollectOnnxFiles(file_path, onnx_files);
      if (ret != RET_OK) {
        (void)closedir(dir);
        return ret;
      }
      continue;
    }
    if (S_ISREG(st.st_mode) && HasOnnxSuffix(entry->d_name)) {
      onnx_files->push_back(file_path);
    }
  }
  (void)closedir(dir);
  return RET_OK;
}

int ConverterImpl::ConvertSharedWeightDir(const std::shared_ptr<ConverterPara> &param, void **model_data,
                                          size_t *data_size, bool not_save) {
  MS_CHECK_TRUE_MSG(!not_save, RET_INPUT_PARAM_INVALID, "Directory modelFile does not support buffer output.");
  auto ret = CheckDirectoryConvertParam(param);
  if (ret != RET_OK) {
    return ret;
  }
  auto input_dir = RealPath(param->model_file.c_str());
  MS_CHECK_TRUE_MSG(!input_dir.empty(), RET_INPUT_PARAM_INVALID, "Get real path of " + param->model_file + " failed.");

  // Only the models under the consecutive rank0..rankn directories are converted, everything else
  // under input_dir (e.g. a stray *.onnx or a non rankN directory) is ignored.
  std::vector<std::pair<int, std::string>> rank_dirs;
  ret = CollectRankDirs(input_dir, &rank_dirs);
  if (ret != RET_OK) {
    return ret;
  }
  std::vector<std::string> onnx_files;
  std::vector<std::string> output_relative_stems;
  for (const auto &rank_dir : rank_dirs) {
    std::vector<std::string> rank_onnx_files;
    ret = CollectOnnxFiles(rank_dir.second, &rank_onnx_files);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Collect onnx files under " << rank_dir.second << " failed.";
      return ret;
    }
    // A rank without any model is a broken batch (the deployment would silently miss a rank),
    // so reject it instead of skipping it.
    if (rank_onnx_files.empty()) {
      MS_LOG(ERROR) << "No onnx model found under rank directory " << rank_dir.second
                    << ", every rank0..rankn directory must contain at least one onnx model.";
      return RET_INPUT_PARAM_INVALID;
    }
    std::sort(rank_onnx_files.begin(), rank_onnx_files.end());
    for (const auto &onnx_file : rank_onnx_files) {
      // Keep the layout under rankN, so the mindir mirrors the input tree.
      auto relative_stem = onnx_file.substr(rank_dir.second.size() + 1);
      relative_stem = relative_stem.substr(0, relative_stem.size() - strlen(kOnnxSuffix));
      onnx_files.push_back(onnx_file);
      output_relative_stems.push_back("rank" + std::to_string(rank_dir.first) + "/" + relative_stem);
    }
  }
  if (onnx_files.empty()) {
    MS_LOG(ERROR) << "No onnx model found under the rank directories of " << input_dir;
    return RET_INPUT_PARAM_INVALID;
  }
  MS_LOG(INFO) << "Shared-weight conversion: " << onnx_files.size() << " onnx models under " << input_dir;

  // Accept both "a/b/c" and "a/b/c/": building the output tree, the weight path and the failure
  // cleanup all concatenate and prefix-match on the root, which requires it without a trailing
  // separator. The filesystem root "/" stays rejected below (writing "<root>/variables/data_0"
  // there is not a valid deployment layout).
  auto output_root = param->output_file;
  while (output_root.size() > 1 && output_root.back() == '/') {
    output_root.pop_back();
  }
  MS_CHECK_TRUE_MSG(!output_root.empty() && output_root.back() != '/', RET_INPUT_PARAM_INVALID,
                    "outputFile should be the output root directory path in shared-weight conversion.");

  // Every mindir is written to the output tree as soon as its model converts, so a failure only
  // has to delete what this batch produced. The weight store keeps the tensors in memory and writes
  // the single shared weight file after the last model, so no weight data is on disk before that.
  auto shared_store = std::make_shared<lite::SharedWeightStore>(output_root);
  std::vector<std::string> produced_files;
  auto clean_failed_output = [](const std::string &root, const std::vector<std::string> &files) {
    RemoveProducedOutput(root, files);
  };

  for (size_t i = 0; i < onnx_files.size(); ++i) {
    const auto &onnx_file = onnx_files[i];
    auto output_file = output_root + "/" + output_relative_stems[i] + kGraphOnlySuffix;
    produced_files.push_back(output_file + ".mindir");
    // The serializer requires the output directory to exist before it derives the model path.
    auto parent_dir = output_file.substr(0, output_file.find_last_of('/'));
    if (!FileUtils::CreateNotExistDirs(parent_dir, true).has_value()) {
      MS_LOG(ERROR) << "Create output directory " << parent_dir << " failed.";
      clean_failed_output(output_root, produced_files);
      return RET_ERROR;
    }

    auto convert_param = std::make_shared<ConverterPara>(*param);
    convert_param->model_file = onnx_file;
    convert_param->output_file = output_file;
    convert_param->shared_weight_store = shared_store;
    ret = CheckValueParam(convert_param, true);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Check parameters for " << onnx_file << " failed.";
      clean_failed_output(output_root, produced_files);
      return ret;
    }
    // Every model is converted by its own ConverterImpl, so no converter state is carried over from
    // one model to the next; the weight store is the only thing shared on purpose.
    ConverterImpl model_converter;
    ret = model_converter.HandleGraphCommon(convert_param, model_data, data_size, not_save, false);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Convert " << onnx_file << " failed, [" << (i + 1) << "/" << onnx_files.size() << "]";
      clean_failed_output(output_root, produced_files);
      return ret;
    }
    MS_LOG(INFO) << "Converted [" << (i + 1) << "/" << onnx_files.size() << "] " << onnx_file << " -> " << output_file
                 << ".mindir";
  }

  // Every model is on disk now: write the shared weight file that all of them reference.
  auto weight_dst = output_root + "/" + lite::SharedWeightStore::kSharedWeightLocation;
  if (shared_store->Save(weight_dst) != RET_OK) {
    MS_LOG(ERROR) << "Save the shared weight file " << weight_dst << " failed.";
    produced_files.push_back(weight_dst);
    clean_failed_output(output_root, produced_files);
    return RET_ERROR;
  }
  return RET_OK;
}

int ConverterImpl::Convert(const std::shared_ptr<ConverterPara> &param, void **model_data, size_t *data_size,
                           bool not_save) {
  if (param == nullptr) {
    MS_LOG(ERROR) << "Input param is nullptr";
    return RET_ERROR;
  }
  std::map<int, std::map<std::string, std::string>> model_param_infos;  // {model_index, {param_key:param_value}}
  auto ret = InitConfigParam(param, &model_param_infos);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Init config file failed: " << ret << " " << GetErrorInfo(ret);
    return ret;
  }
  ret = UnifyInputShape(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "UnifyinputShape failed! ret:" << ret << "!";
    return ret;
  }
  ret = StoreConverterParameters(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Get converter parameter failed: " << ret << " " << GetErrorInfo(ret);
    return ret;
  }

  ret = LoadPluginLib(param);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Load plugin lib failed: " << ret << " " << GetErrorInfo(ret);
    return ret;
  }

  // Multi-model directory conversion: every onnx under the directory is converted to one mindir,
  // and all models share one deduplicated external weight file (issue #483).
  // Currently only enabled for ONNX->MindIR with --optimize=none.
  if (IsDirectoryPath(param->model_file)) {
    return ConvertSharedWeightDir(param, model_data, data_size, not_save);
  }

  if (model_param_infos.empty()) {
    ret = CheckValueParam(param, false);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Converter input parameters check valid failed";
      return ret;
    }
    ret = HandleGraphCommon(param, model_data, data_size, not_save, false);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Handle graph failed: " << ret << " " << GetErrorInfo(ret);
      return ret;
    }
  } else {
    size_t model_index = 0;
    for (auto pair : model_param_infos) {
      auto convert_param = CreateConvertParam(pair.second);
      MS_CHECK_TRUE_MSG(convert_param != nullptr, RET_ERROR, "convert_param is a nullptr.");
      convert_param->microParam = param->microParam;
      ret = CheckValueParam(convert_param, true);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "For model" << pair.first << ", converter input parameters check valid failed";
        return ret;
      }
      if (model_index == model_param_infos.size() - 1) {
        convert_param->microParam.is_last_model = true;
      }
      ret = HandleGraphCommon(convert_param, model_data, data_size, not_save, true);
      if (ret != RET_OK) {
        MS_LOG(ERROR) << "Handle graph failed: " << ret << " " << GetErrorInfo(ret);
        return ret;
      }
      model_index++;
    }
  }

  return RET_OK;
}

int ConverterImpl::HandleGraphCommon(const std::shared_ptr<ConverterPara> &param, void **model_data, size_t *data_size,
                                     bool not_save, bool is_multi_model) {
  if (param->fmk_type == converter::kFmkTypeMsLite) {
    if (!param->microParam.enable_micro) {
      MS_LOG(ERROR) << "When fmk is set to MSLITE, only support micronization.";
      return RET_NOT_SUPPORT;
    }
    auto ret = ExecuteMicro(nullptr, param, is_multi_model);
    if (ret != RET_OK) {
      MS_LOG(ERROR) << "Micronize msLite-model failed.";
      return ret;
    }
    return ret;
  }
  auto graph = ConverterFuncGraph::Build(param);
  if (graph == nullptr) {
    MS_LOG(ERROR) << "Build func graph failed";
    return RET_ERROR;
  }

  int ret = ConverterFuncGraph::Optimize(param, graph);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Optimize func graph failed: " << ret << " " << GetErrorInfo(ret);
    return ret;
  }
  ret = RecordSupportedDynamicDims(param, graph);
  if (ret != RET_OK) {
    MS_LOG(WARNING) << "RecordSupportedDynamicDims failed! ret:" << ret << ".";
  }

  ret = SaveGraph(graph, param, model_data, data_size, not_save, is_multi_model);
  if (ret != RET_OK) {
    MS_LOG(ERROR) << "Save graph failed: " << ret << " " << GetErrorInfo(ret);
    return ret;
  }

  return RET_OK;
}

int ConverterImpl::ExecuteMicro(const schema::MetaGraphT *meta_graph, const std::shared_ptr<ConverterPara> &param,
                                bool is_multi_model) {
  std::string output_path = param->output_file;
  if (!is_multi_model) {
    param->microParam.is_last_model = true;
  } else {
    if (param->microParam.save_path.empty() || param->microParam.project_name.empty()) {
      MS_LOG(ERROR) << "Micro param for invalid: save_path or project name is needed";
      return RET_ERROR;
    }
    output_path = param->microParam.save_path + param->microParam.project_name;
    if (param->microParam.save_path[param->microParam.save_path.size() - 1] != '/' ||
        param->microParam.save_path[param->microParam.save_path.size() - 1] != '\\') {
      output_path = param->microParam.save_path + kSlash + param->microParam.project_name;
    }
  }
  auto status =
    meta_graph != nullptr
      ? micro::Coder::MicroSourceCodeGeneration(*meta_graph, output_path, &param->microParam, param->weight_fp16)
      : micro::Coder::MicroSourceCodeGeneration(param->model_file, output_path, &param->microParam, param->weight_fp16);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Execute Micro failed.";
  }
  return status;
}

int ConverterImpl::SaveGraph(FuncGraphPtr graph, const std::shared_ptr<ConverterPara> &param, void **model_data,
                             size_t *data_size, bool not_save, bool is_multi_model) {
  int status = RET_ERROR;
  if (param->save_type == kMindIR) {
    status = SaveMindIRModel(graph, param, model_data, data_size);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Save mindir model failed :" << status << " " << GetErrorInfo(status);
      return RET_ERROR;
    }
    return RET_OK;
  }

  auto meta_graph = ConverterToMetaGraph::Build(param, graph);
  if (meta_graph == nullptr) {
    MS_LOG(ERROR) << "Convert to meta graph failed";
    return RET_ERROR;
  }

  if (!param->cpuOptionCfgParam.architecture.empty()) {
    std::string cpu_option = param->cpuOptionCfgParam.architecture + param->cpuOptionCfgParam.instruction;
    status = ConverterPackedNode(meta_graph, cpu_option);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "save pack info failed.";
      delete meta_graph;
      return status;
    }
  }

  meta_graph->version = Version();

  if (param->pre_infer) {
    status = PreInference(*meta_graph, param->train_model);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "Preinference failed: " << status << " " << GetErrorInfo(status);
      delete meta_graph;
      return status;
    }
  }

  if (param->microParam.enable_micro) {
    status = ExecuteMicro(meta_graph, param, is_multi_model);
  } else {
    status = ConverterToMetaGraph::Save(meta_graph, param, model_data, data_size, not_save);
  }
  delete meta_graph;
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Save failed:" << status << " " << GetErrorInfo(status);
    return status;
  }

  return RET_OK;
}

int ConverterImpl::SaveMindIRModel(FuncGraphPtr graph, const std::shared_ptr<ConverterPara> &param, void **model_data,
                                   size_t *data_size) {
  int status = RET_OK;
  if (param->pre_infer) {
    auto new_param = std::make_shared<ConverterPara>();
    new_param->fmk_type = converter::kFmkTypeMs;
    new_param->save_type = kMindIR;

    std::map<FuncGraphPtr, FuncGraphPtr> cloned_func_graph;
    auto mirror_graph = lite::CloneFuncGraph(graph, new_param, &cloned_func_graph);
    if (mirror_graph == nullptr) {
      MS_LOG(ERROR) << "Mirror graph is nullptr";
      return RET_ERROR;
    }
    std::unique_ptr<schema::MetaGraphT> meta_graph(lite::ConverterToMetaGraph::Build(new_param, mirror_graph));
    if (meta_graph == nullptr) {
      MS_LOG(ERROR) << "FuncGraph convert to meta graph failed";
      return RET_ERROR;
    }
    status = PreInference(*meta_graph, param->train_model);
    if (status != RET_OK) {
      MS_LOG(ERROR) << "PreInferenceMindIR failed: " << status << " " << GetErrorInfo(status);
      return status;
    }
  }
  status = ConverterFuncGraph::Save(param, graph, model_data, data_size);
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Export to mindir failed: " << status << " " << GetErrorInfo(status);
    return RET_ERROR;
  }
  return RET_OK;
}

int RunConverter(const std::shared_ptr<ConverterPara> &param, void **model_data, size_t *data_size, bool not_save) {
  mindspore::mindspore_log_init();

  param->aclModelOptionCfgParam.offline = !not_save;
  int status = RET_OK;
  ConverterImpl converter_impl;
  try {
    status = converter_impl.Convert(param, model_data, data_size, not_save);
  } catch (const std::exception &e) {
    MS_LOG(ERROR) << "Exception occurred: " << e.what();
    status = RET_ERROR;
  }
  if (status != RET_OK) {
    MS_LOG(ERROR) << "Convert model failed";
    NotSupportOp::GetInstance()->PrintOps();
    return status;
  }

  MS_LOG(INFO) << "CONVERT RESULT SUCCESS:" << status;
  std::cout << "CONVERT RESULT SUCCESS:" << status << std::endl;
  return status;
}
}  // namespace lite
}  // namespace mindspore
