/**
 * Copyright 2022 Huawei Technologies Co., Ltd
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

#include "tools/converter/micro/coder/opcoders/synthetic/synthetic_loss_base_coder.h"
#include <algorithm>
#include <string>
#include <vector>
#include "include/errorcode.h"
#include "schema/inner/model_generated.h"
#include "tools/converter/micro/coder/config.h"
#include "tools/converter/micro/coder/opcoders/synthetic/bce_with_logits_synthetic_loss_coder.h"
#include "tools/converter/micro/coder/opcoders/synthetic/cross_entropy_synthetic_loss_coder.h"
#include "tools/converter/micro/coder/opcoders/synthetic/mean_squared_error_synthetic_loss_coder.h"
#include "tools/converter/micro/coder/opcoders/synthetic/nll_loss_synthetic_loss_coder.h"
#include "tools/converter/micro/coder/opcoders/synthetic/softmax_cross_entropy_synthetic_loss_coder.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kLossInputIndex = 0;
constexpr size_t kLabelIndex = 1;
constexpr int kSyntheticNodeIndex = 0;
constexpr int kSupportedBatchSize = 1;
constexpr int kLossElementCount = 1;
constexpr size_t kLossInputCount = 2;
constexpr size_t kLossOutputCount = 1;

/*
 * Synthetic loss node is not created from the source model or the exported IR.
 * CoderTrainSession inserts it during micro training codegen to bridge a pure
 * inference graph output to the training backward/update code path. It also
 * creates the extra label graph input required by the generated loss code.
 */
Tensor *FindTensorByName(const std::vector<Tensor *> &tensors, const std::string &tensor_name) {
  auto iter = std::find_if(tensors.begin(), tensors.end(), [&tensor_name](const Tensor *tensor) {
    return tensor != nullptr && tensor->tensor_name() == tensor_name;
  });
  return iter == tensors.end() ? nullptr : *iter;
}

Tensor *CreateLabelInput(CoderGraph *coder_graph, const MicroTrainParam &train_param, const Tensor *loss_input) {
  // Training label is a synthetic graph input owned by micro codegen,
  // an existing input with the same name is a conflict.
  if (FindTensorByName(coder_graph->input_tensors(), train_param.label_tensor_name) != nullptr) {
    MS_LOG(ERROR) << "train label tensor already exists in graph inputs: " << train_param.label_tensor_name;
    return nullptr;
  }
  MS_CHECK_TRUE_MSG(loss_input != nullptr, nullptr, "loss input tensor is nullptr.");
  TypeId label_type = kTypeUnknown;
  std::vector<int> label_shape;
  switch (train_param.loss) {
    case LossType::kSoftmaxCrossEntropy:
    case LossType::kNLLLoss:
      label_type = kNumberTypeInt32;
      label_shape = {train_param.batch_size};
      break;
    case LossType::kMeanSquaredError:
    case LossType::kCrossEntropy:
    case LossType::kBCEWithLogits:
      label_type = kNumberTypeFloat32;
      label_shape = loss_input->shape();
      break;
    default:
      MS_LOG(ERROR) << "unsupported train loss for label creation: " << static_cast<int>(train_param.loss);
      return nullptr;
  }
  auto *label = new (std::nothrow) Tensor(label_type, label_shape, mindspore::NHWC, Category::GRAPH_INPUT);
  MS_CHECK_TRUE_MSG(label != nullptr, nullptr, "new train label tensor failed.");
  label->set_tensor_name(train_param.label_tensor_name);
  coder_graph->AddLabelTensor(label);
  return label;
}

Tensor *CreateLossOutput(CoderGraph *coder_graph) {
  constexpr auto kLossTensorName = "loss";
  // Loss is a synthetic train/eval output. It is not part of the source graph, so micro codegen owns it.
  if (FindTensorByName(coder_graph->all_tensors(), kLossTensorName) != nullptr) {
    MS_LOG(ERROR) << "train loss tensor already exists in graph tensors: " << kLossTensorName;
    return nullptr;
  }
  auto *loss = new (std::nothrow) Tensor(kNumberTypeFloat32, {kLossElementCount}, mindspore::NHWC, Category::VAR);
  MS_CHECK_TRUE_MSG(loss != nullptr, nullptr, "new train loss tensor failed.");
  loss->set_tensor_name(kLossTensorName);
  coder_graph->SetAllTensors({loss});
  return loss;
}

std::string LossTypeName(LossType loss) {
  switch (loss) {
    case LossType::kSoftmaxCrossEntropy:
      return "SoftmaxCrossEntropy";
    case LossType::kMeanSquaredError:
      return "MeanSquaredError";
    case LossType::kCrossEntropy:
      return "CrossEntropy";
    case LossType::kNLLLoss:
      return "NLLLoss";
    case LossType::kBCEWithLogits:
      return "BCEWithLogits";
    default:
      return "Unknown";
  }
}

std::unique_ptr<OperatorCoder> CreateSyntheticLossCoder(const MicroTrainParam &train_param,
                                                        const std::vector<Tensor *> &inputs,
                                                        const std::vector<Tensor *> &outputs,
                                                        const LiteGraph::Node *node, Target target) {
  switch (train_param.loss) {
    case LossType::kSoftmaxCrossEntropy:
      return std::make_unique<SoftmaxCrossEntropySyntheticLossCoder>(inputs, outputs, node, kSyntheticNodeIndex,
                                                                     target);
    case LossType::kMeanSquaredError:
      return std::make_unique<MeanSquaredErrorSyntheticLossCoder>(inputs, outputs, node, kSyntheticNodeIndex, target);
    case LossType::kCrossEntropy:
      return std::make_unique<CrossEntropySyntheticLossCoder>(inputs, outputs, node, kSyntheticNodeIndex, target);
    case LossType::kNLLLoss:
      return std::make_unique<NllLossSyntheticLossCoder>(inputs, outputs, node, kSyntheticNodeIndex, target);
    case LossType::kBCEWithLogits:
      return std::make_unique<BceWithLogitsSyntheticLossCoder>(inputs, outputs, node, kSyntheticNodeIndex, target);
    default:
      MS_LOG(ERROR) << "unsupported train loss: " << static_cast<int>(train_param.loss);
      return nullptr;
  }
}
}  // namespace

int SyntheticLossBaseCoder::Prepare(CoderContext *const context) {
  (void)context;
  return RET_OK;
}

int SyntheticLossBaseCoder::DoCode(CoderContext *const context) {
  (void)context;
  return RET_OK;
}

int SyntheticLossBaseCoder::PrepareCommonLossCodegenInfo(const MicroTrainParam &train_param,
                                                         LossCodegenInfo *info) const {
  MS_CHECK_TRUE_MSG(info != nullptr, RET_NULL_PTR, "loss codegen info is nullptr.");
  MS_CHECK_TRUE_MSG(train_param.batch_size == kSupportedBatchSize, RET_NOT_SUPPORT,
                    "only batch_size=1 is supported now.");
  MS_CHECK_TRUE_MSG(input_tensors_.size() == kLossInputCount, RET_ERROR, "loss requires prediction and label inputs.");
  MS_CHECK_TRUE_MSG(output_tensors_.size() == kLossOutputCount, RET_ERROR, "loss requires exactly one output.");

  info->loss_input = input_tensors_.at(kLossInputIndex);
  info->label = input_tensors_.at(kLabelIndex);
  info->loss_output = output_tensors_.at(kOutputIndex);
  MS_CHECK_TRUE_MSG(info->loss_input != nullptr, RET_NULL_PTR, "loss input tensor is nullptr.");
  MS_CHECK_TRUE_MSG(info->label != nullptr, RET_NULL_PTR, "label tensor is nullptr.");
  MS_CHECK_TRUE_MSG(info->loss_output != nullptr, RET_NULL_PTR, "loss output tensor is nullptr.");
  MS_CHECK_TRUE_MSG(info->loss_input->data_type() == kNumberTypeFloat32, RET_NOT_SUPPORT,
                    "loss only supports FP32 prediction.");
  MS_CHECK_TRUE_MSG(info->loss_output->data_type() == kNumberTypeFloat32, RET_NOT_SUPPORT,
                    "only fp32 loss output is supported now.");
  MS_CHECK_TRUE_MSG(info->loss_output->ElementsNum() == kLossElementCount, RET_ERROR,
                    "loss output must contain one FP32 element.");
  info->element_num = info->loss_input->ElementsNum();
  MS_CHECK_TRUE_MSG(info->element_num > 0, RET_NOT_SUPPORT, "loss requires a static non-empty prediction.");
  return RET_OK;
}

int SyntheticLossBaseCoder::PrepareSoftmaxLossCodegenInfo(const MicroTrainParam &train_param,
                                                          LossCodegenInfo *info) const {
  MS_CHECK_RET_CODE(PrepareCommonLossCodegenInfo(train_param, info), "prepare common loss codegen info failed.");
  MS_CHECK_TRUE_MSG(info->label->data_type() == kNumberTypeInt32, RET_NOT_SUPPORT,
                    "SoftmaxCrossEntropy requires an INT32 sparse label.");
  auto loss_input_shape = info->loss_input->shape();
  MS_CHECK_TRUE_MSG(!loss_input_shape.empty() && loss_input_shape.size() <= kInputShapeSize, RET_NOT_SUPPORT,
                    "SoftmaxCrossEntropy expects prediction rank in [1, 5].");
  info->n_dim = static_cast<int>(loss_input_shape.size());
  info->axis = info->n_dim - 1;
  info->class_num = loss_input_shape.back();
  MS_CHECK_TRUE_MSG(info->class_num > 0 && info->element_num > 0 && info->element_num % info->class_num == 0, RET_ERROR,
                    "invalid SoftmaxCrossEntropy prediction shape.");
  info->batch_size = info->element_num / info->class_num;
  MS_CHECK_TRUE_MSG(info->batch_size == train_param.batch_size, RET_ERROR,
                    "batch_size does not match SoftmaxCrossEntropy prediction shape.");
  MS_CHECK_TRUE_MSG(info->label->ElementsNum() == info->batch_size, RET_ERROR,
                    "SoftmaxCrossEntropy label size does not match batch size.");

  for (size_t i = 0; i < loss_input_shape.size(); ++i) {
    info->input_shape[i] = loss_input_shape[i];
  }
  return RET_OK;
}

int SyntheticLossBaseCoder::PrepareCrossEntropyLossCodegenInfo(const MicroTrainParam &train_param,
                                                               LossCodegenInfo *info) const {
  MS_CHECK_RET_CODE(PrepareCommonLossCodegenInfo(train_param, info), "prepare common loss codegen info failed.");
  MS_CHECK_TRUE_MSG(info->label->data_type() == kNumberTypeFloat32, RET_NOT_SUPPORT,
                    "CrossEntropy requires an FP32 dense label.");
  auto loss_input_shape = info->loss_input->shape();
  MS_CHECK_TRUE_MSG(!loss_input_shape.empty() && loss_input_shape.size() <= kInputShapeSize, RET_NOT_SUPPORT,
                    "CrossEntropy expects prediction rank in [1, 5].");
  MS_CHECK_TRUE_MSG(info->label->shape() == loss_input_shape, RET_NOT_SUPPORT,
                    "CrossEntropy requires prediction and label with the same shape.");
  info->n_dim = static_cast<int>(loss_input_shape.size());
  info->axis = info->n_dim - 1;
  info->class_num = loss_input_shape.back();
  MS_CHECK_TRUE_MSG(info->class_num > 0 && info->element_num > 0 && info->element_num % info->class_num == 0, RET_ERROR,
                    "invalid CrossEntropy prediction shape.");
  info->batch_size = info->element_num / info->class_num;
  MS_CHECK_TRUE_MSG(info->batch_size == train_param.batch_size, RET_ERROR,
                    "batch_size does not match CrossEntropy prediction shape.");
  MS_CHECK_TRUE_MSG(info->label->ElementsNum() == info->element_num, RET_ERROR,
                    "CrossEntropy label size does not match prediction size.");

  for (size_t i = 0; i < loss_input_shape.size(); ++i) {
    info->input_shape[i] = loss_input_shape[i];
  }
  return RET_OK;
}

int SyntheticLossBaseCoder::PrepareNllLossCodegenInfo(const MicroTrainParam &train_param, LossCodegenInfo *info) const {
  MS_CHECK_RET_CODE(PrepareCommonLossCodegenInfo(train_param, info), "prepare common loss codegen info failed.");
  MS_CHECK_TRUE_MSG(info->label->data_type() == kNumberTypeInt32, RET_NOT_SUPPORT,
                    "NLLLoss requires an INT32 sparse label.");
  auto loss_input_shape = info->loss_input->shape();
  MS_CHECK_TRUE_MSG(!loss_input_shape.empty() && loss_input_shape.size() <= kInputShapeSize, RET_NOT_SUPPORT,
                    "NLLLoss expects prediction rank in [1, 5].");
  info->n_dim = static_cast<int>(loss_input_shape.size());
  info->axis = info->n_dim - 1;
  info->class_num = loss_input_shape.back();
  MS_CHECK_TRUE_MSG(info->class_num > 0 && info->element_num > 0 && info->element_num % info->class_num == 0, RET_ERROR,
                    "invalid NLLLoss prediction shape.");
  info->batch_size = info->element_num / info->class_num;
  MS_CHECK_TRUE_MSG(info->batch_size == train_param.batch_size, RET_ERROR,
                    "batch_size does not match NLLLoss prediction shape.");
  MS_CHECK_TRUE_MSG(info->label->ElementsNum() == info->batch_size, RET_ERROR,
                    "NLLLoss label size does not match batch size.");

  for (size_t i = 0; i < loss_input_shape.size(); ++i) {
    info->input_shape[i] = loss_input_shape[i];
  }
  return RET_OK;
}

int SyntheticLossBaseCoder::PrepareBceWithLogitsCodegenInfo(const MicroTrainParam &train_param,
                                                            LossCodegenInfo *info) const {
  MS_CHECK_RET_CODE(PrepareCommonLossCodegenInfo(train_param, info), "prepare common loss codegen info failed.");
  MS_CHECK_TRUE_MSG(info->label->data_type() == kNumberTypeFloat32, RET_NOT_SUPPORT,
                    "BCEWithLogits requires an FP32 target.");
  const auto &prediction_shape = info->loss_input->shape();
  MS_CHECK_TRUE_MSG(!prediction_shape.empty() && prediction_shape.size() <= kInputShapeSize, RET_NOT_SUPPORT,
                    "BCEWithLogits expects prediction rank in [1, 5].");
  MS_CHECK_TRUE_MSG(prediction_shape == info->label->shape(), RET_NOT_SUPPORT,
                    "BCEWithLogits requires prediction and target with the same shape.");
  for (auto dimension : prediction_shape) {
    MS_CHECK_TRUE_MSG(dimension > 0, RET_NOT_SUPPORT, "BCEWithLogits requires a static non-empty prediction shape.");
  }
  return RET_OK;
}

int SyntheticLossBaseCoder::PrepareMseLossCodegenInfo(const MicroTrainParam &train_param, LossCodegenInfo *info) const {
  MS_CHECK_RET_CODE(PrepareCommonLossCodegenInfo(train_param, info), "prepare common loss codegen info failed.");
  MS_CHECK_TRUE_MSG(info->label->data_type() == kNumberTypeFloat32, RET_NOT_SUPPORT,
                    "MeanSquaredError requires an FP32 target.");
  const auto &prediction_shape = info->loss_input->shape();
  MS_CHECK_TRUE_MSG(prediction_shape.size() <= kInputShapeSize, RET_NOT_SUPPORT,
                    "MeanSquaredError only supports prediction rank in [0, 5].");
  MS_CHECK_TRUE_MSG(prediction_shape == info->label->shape(), RET_NOT_SUPPORT,
                    "MeanSquaredError requires prediction and target with the same shape.");
  for (auto dimension : prediction_shape) {
    MS_CHECK_TRUE_MSG(dimension > 0, RET_NOT_SUPPORT, "MeanSquaredError requires a static non-empty prediction shape.");
  }
  return RET_OK;
}

int CreateSyntheticLossNode(CoderGraph *coder_graph, OperatorCoder *loss_input_coder, Target target,
                            SyntheticLossNode *loss_node) {
  MS_CHECK_TRUE_MSG(coder_graph != nullptr, RET_NULL_PTR, "coder graph is nullptr.");
  MS_CHECK_TRUE_MSG(loss_input_coder != nullptr, RET_NULL_PTR, "loss input coder is nullptr.");
  MS_CHECK_TRUE_MSG(loss_node != nullptr, RET_NULL_PTR, "loss node is nullptr.");

  const auto &train_param = Configurator::GetInstance()->train_param();
  auto graph_outputs = coder_graph->output_tensors();
  if (!(graph_outputs.size() == kLossOutputCount)) {
    MS_LOG(ERROR) << "FP32 training requires exactly one graph output, but got " << graph_outputs.size() << ".";
    return RET_NOT_SUPPORT;
  }
  Tensor *loss_input = graph_outputs.front();
  MS_CHECK_TRUE_MSG(loss_input != nullptr, RET_NULL_PTR, "loss input tensor is nullptr.");
  Tensor *label = CreateLabelInput(coder_graph, train_param, loss_input);
  MS_CHECK_TRUE_MSG(label != nullptr, RET_ERROR, "can't create label tensor.");
  Tensor *loss_output = CreateLossOutput(coder_graph);
  MS_CHECK_TRUE_MSG(loss_output != nullptr, RET_ERROR, "can't create loss output tensor.");

  loss_node->node = std::make_unique<LiteGraph::Node>();
  MS_CHECK_TRUE_MSG(loss_node->node != nullptr, RET_NULL_PTR, "new loss node failed.");
  loss_node->node->name_ = "loss_fct";
  loss_node->node->op_type_ = LossTypeName(train_param.loss);
  loss_node->node->node_type_ = schema::PrimitiveType_NONE;
  loss_node->node->quant_type_ = schema::QuantType_QUANT_NONE;

  std::vector<Tensor *> inputs = {loss_input, label};
  std::vector<Tensor *> outputs = {loss_output};
  loss_node->coder = CreateSyntheticLossCoder(train_param, inputs, outputs, loss_node->node.get(), target);
  MS_CHECK_TRUE_MSG(loss_node->coder != nullptr, RET_NULL_PTR, "new loss coder failed.");
  loss_node->coder->SetInputOps({loss_input_coder});
  loss_input_coder->AddOutputOp(loss_node->coder.get());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
