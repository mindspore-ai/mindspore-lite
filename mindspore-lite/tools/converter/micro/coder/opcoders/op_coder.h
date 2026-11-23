/**
 * Copyright 2021-2023 Huawei Technologies Co., Ltd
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
#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_OP_CODER_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_OP_CODER_H_

#include <vector>
#include <set>
#include <string>
#include <memory>
#include "tools/converter/micro/coder/context.h"
#include "tools/converter/micro/coder/allocator/allocator.h"
#include "include/errorcode.h"
#include "src/executor/kernel_exec.h"
#include "src/common/version_manager.h"
#include "include/securec.h"
#include "tools/converter/micro/coder/opcoders/op_coder_register.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/shape_info_container.h"
#include "tools/converter/micro/coder/dynamic_mem_manager.h"
#include "tools/converter/micro/coder/train/training_memory_plan.h"

namespace mindspore::lite::micro {
constexpr int kPrecision = 19;

class OperatorCoder {
 public:
  OperatorCoder(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                const LiteGraph::Node *node, size_t node_index, Target target)
      : input_tensors_(in_tensors),
        output_tensors_(out_tensors),
        target_(target),
        node_(node),
        node_index_(node_index) {
    allocator_ = MemoryAllocator::GetInstance();
    input_tensor_ = input_tensors_.at(kInputIndex);
    output_tensor_ = output_tensors_.at(kOutputIndex);
  }

  std::string name() const { return node_->name_; }

  void set_input_tensor_indices(const std::vector<uint32_t> &input_indices);
  void set_output_tensor_indices(const std::vector<uint32_t> &output_indices);

  const std::vector<uint32_t> input_tensor_indices() const;
  const std::vector<uint32_t> output_tensor_indices() const;

  const std::vector<Tensor *> input_tensors() const;
  const std::vector<Tensor *> output_tensors() const;

  void SetInputOps(const std::vector<OperatorCoder *> &input_ops) { input_ops_ = input_ops; }
  void SetOutputOps(const std::vector<OperatorCoder *> &output_ops) { output_ops_ = output_ops; }
  void AddInputOp(OperatorCoder *op) { input_ops_.push_back(op); }
  void AddOutputOp(OperatorCoder *op) { output_ops_.push_back(op); }
  const std::vector<OperatorCoder *> input_ops() const { return input_ops_; }
  const std::vector<OperatorCoder *> output_ops() const { return output_ops_; }

  void set_type(int type) { type_ = type; }
  const int type() const { return type_; }

  size_t node_index() const;

  void set_parameter(OpParameter *parameter);

  OpParameter *get_parameter() { return parameter_; }

  const LiteGraph::Node *node() const { return this->node_; }

  void AddInitialParameters(Tensor *parameter) { initial_parameters_.push_back(parameter); }

  const std::vector<Tensor *> initial_parameters() const { return initial_parameters_; }

  void SetSchemaVersion(int schema_version) { schema_version_ = schema_version; }

  // context
  virtual int Prepare(CoderContext *const context) = 0;

  virtual int DoCode(CoderContext *const context) = 0;

  // Emit training-only code for this coder. CoderTrainSession calls this in backward order.
  virtual int DoTrainingCode(CoderContext *const context) {
    (void)context;
    return RET_OK;
  }

  // Report training memory requirements before DoTrainingCode emits code.
  // The default is no training-only memory, so inference-only coders do not need to override it.
  virtual int CollectTrainingInfo(TrainingMemoryPlan *plan) {
    (void)plan;
    return RET_OK;
  }

  // Called immediately before DoTrainingCode to pass this coder's planned training memory object.
  // The pointed object is owned by CoderTrainSession's local TrainingMemoryPlan.
  virtual void SetTrainingMemory(const TrainingMemoryInfo *memory) { training_memory_ = memory; }

  virtual ~OperatorCoder();

  void set_thread_num(int thread_num);

  void set_shape_info_container(ShapeInfoContainer *shape_info_container) {
    shape_info_container_ = shape_info_container;
  }

  void set_dynamic_mem_manager(DynamicMemManager *dynamic_mem_manager) { dynamic_mem_manager_ = dynamic_mem_manager; }

 protected:
  std::vector<Tensor *> input_tensors_;
  std::vector<Tensor *> output_tensors_;
  Target target_{kTargetUnknown};
  const LiteGraph::Node *node_{nullptr};
  Tensor *input_tensor_{nullptr};
  Tensor *output_tensor_{nullptr};

  OpParameter *parameter_{nullptr};

  MemoryAllocator *allocator_{nullptr};

  bool support_parallel_{false};
  int thread_num_{1};
  int schema_version_ = lite::SCHEMA_VERSION::SCHEMA_CUR;
  ShapeInfoContainer *shape_info_container_{nullptr};
  DynamicMemManager *dynamic_mem_manager_{nullptr};
  // Per-op training memory object used only while emitting backward code.
  const TrainingMemoryInfo *training_memory_{nullptr};

  // Build a generated C address for a byte offset inside the training temp buffer.
  std::string TrainingBufferAddr(size_t offset, const std::string &c_type) const {
    if (training_memory_ == nullptr || training_memory_->base == nullptr) {
      return "";
    }
    const auto base_addr = allocator_->GetRuntimeAddr(training_memory_->base);
    if (base_addr.empty()) {
      return "";
    }
    return "((" + c_type + " *)((uint8_t *)(" + base_addr + ") + " + std::to_string(offset) + "))";
  }

  // Return generated C addresses for this coder's planned backward-chain tensors.
  // The offsets are assigned by TrainingMemoryPlan before DoTrainingCode is called.
  std::string TrainingDyAddr(const std::string &c_type) const {
    return training_memory_ == nullptr ? "" : TrainingBufferAddr(training_memory_->tensor.dy_offset, c_type);
  }

  std::string TrainingDxAddr(const std::string &c_type) const {
    return training_memory_ == nullptr ? "" : TrainingBufferAddr(training_memory_->tensor.dx_offset, c_type);
  }

  // Return generated C addresses for temporary parameter-gradient workspace.
  std::string TrainingDwAddr(const std::string &c_type) const {
    return training_memory_ == nullptr ? "" : TrainingBufferAddr(training_memory_->param_grad.dw_offset, c_type);
  }

  std::string TrainingDbAddr(const std::string &c_type) const {
    return training_memory_ == nullptr ? "" : TrainingBufferAddr(training_memory_->param_grad.db_offset, c_type);
  }

  // Return generated C address for operator-local scratch workspace.
  std::string TrainingScratchAddr(const std::string &c_type) const {
    return training_memory_ == nullptr ? "" : TrainingBufferAddr(training_memory_->scratch.offset, c_type);
  }

  // Return generated C address for persistent optimizer state, such as SGD momentum.
  std::string TrainingOptimizerStateAddr(const std::string &c_type) const {
    return training_memory_ == nullptr ? "" : TrainingBufferAddr(training_memory_->optimizer_state.offset, c_type);
  }

  // Append the planned training buffers into one generated micro source block.
  // Callers append their placeholder or kernel code to the same string before AppendCode().
  int BuildTrainingMemoryPlanCode(std::string *code) const {
    MS_CHECK_TRUE_MSG(code != nullptr, RET_NULL_PTR, "code is nullptr.");
    if (training_memory_ == nullptr) {
      *code += "    /* training memory: " + name() + " has no planned gradient buffers */\n";
      return RET_OK;
    }

    *code += "    /* training memory: " + name() + " */\n";
    auto append_item = [code](const std::string &item_name, size_t bytes, const std::string &addr) {
      *code += "    /*   " + item_name + ": bytes=" + std::to_string(bytes) + ", addr=";
      *code += bytes == 0 ? "NULL" : addr;
      *code += " */\n";
    };

    const auto dy_addr = TrainingDyAddr("float");
    const auto dx_addr = TrainingDxAddr("float");
    const auto dw_addr = TrainingDwAddr("float");
    const auto db_addr = TrainingDbAddr("float");
    const auto optimizer_state_addr = TrainingOptimizerStateAddr("float");
    MS_CHECK_TRUE_MSG(training_memory_->tensor.dy_bytes == 0 || !dy_addr.empty(), RET_ERROR,
                      "training dy address is empty.");
    MS_CHECK_TRUE_MSG(training_memory_->tensor.dx_bytes == 0 || !dx_addr.empty(), RET_ERROR,
                      "training dx address is empty.");
    MS_CHECK_TRUE_MSG(training_memory_->param_grad.dw_bytes == 0 || !dw_addr.empty(), RET_ERROR,
                      "training dw address is empty.");
    MS_CHECK_TRUE_MSG(training_memory_->param_grad.db_bytes == 0 || !db_addr.empty(), RET_ERROR,
                      "training db address is empty.");
    MS_CHECK_TRUE_MSG(training_memory_->optimizer_state.bytes == 0 || !optimizer_state_addr.empty(), RET_ERROR,
                      "training optimizer state address is empty.");

    append_item("dy", training_memory_->tensor.dy_bytes, dy_addr);
    append_item("dx", training_memory_->tensor.dx_bytes, dx_addr);
    append_item("dw", training_memory_->param_grad.AllocDwBytes(), dw_addr);
    append_item("db", training_memory_->param_grad.AllocDbBytes(), db_addr);
    if (training_memory_->param_grad.NeedTile()) {
      *code += "    /*   tile_size=" + std::to_string(training_memory_->param_grad.tile_size) + " */\n";
    }
    append_item("optimizer_state", training_memory_->optimizer_state.bytes, optimizer_state_addr);
    return RET_OK;
  }

 private:
  size_t node_index_{0};
  std::vector<uint32_t> input_tensor_indices_;
  std::vector<uint32_t> output_tensor_indices_;

  std::vector<OperatorCoder *> input_ops_;
  std::vector<OperatorCoder *> output_ops_;
  std::vector<Tensor *> initial_parameters_;
  int type_{schema::PrimitiveType_NONE};
};

// a template func for normal op_coder creator
template <typename T>
std::unique_ptr<OperatorCoder> CPUOpCoderCreator(const std::vector<Tensor *> &in_tensors,
                                                 const std::vector<Tensor *> &out_tensors, const LiteGraph::Node *node,
                                                 size_t node_index, Target target, int schema_version) {
  if (node == nullptr) {
    MS_LOG(ERROR) << "node is null";
    return nullptr;
  }
  std::unique_ptr<T> coder = std::make_unique<T>(in_tensors, out_tensors, node, node_index, target);
  if (coder == nullptr) {
    return nullptr;
  }
  coder->SetSchemaVersion(schema_version);
  return coder;
}
}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_OPCODERS_OP_CODER_H_
