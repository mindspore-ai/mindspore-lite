/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#include "tools/converter/micro/coder/train/opcoders/grad_accum_train_node_coder.h"
#include <sstream>
#include "include/errorcode.h"
#include "tools/converter/micro/coder/log.h"
#include "tools/converter/micro/coder/opcoders/file_collector.h"
#include "tools/converter/micro/coder/opcoders/serializers/serializer.h"
#include "tools/converter/micro/coder/train/opcoders/train_node_coder_utils.h"

namespace mindspore::lite::micro {
namespace {
constexpr size_t kMinimumGradAccumInputCount = 2;
}  // namespace

int GradAccumTrainNodeCoder::Prepare(const TrainNodeCodegenContext &context) const {
  MS_CHECK_TRUE_MSG(
    context.node.input_grad_ids.size() >= kMinimumGradAccumInputCount && context.node.output_grad_ids.size() == 1,
    RET_ERROR, "GradAccum requires at least two inputs and one output.");
  const auto *output = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(output != nullptr && output->bytes > 0, RET_ERROR, "GradAccum output object must be non-empty.");
  if (!(output->bytes % sizeof(float) == 0)) {
    MS_LOG(ERROR) << "GradAccum output byte size is not aligned to float: " << context.node.name;
    return RET_ERROR;
  }
  for (auto input_id : context.node.input_grad_ids) {
    const auto *input = context.memory_plan.GetGradObject(input_id);
    if (!(input != nullptr && input->bytes == output->bytes)) {
      MS_LOG(ERROR) << "GradAccum input/output byte sizes do not match: " << context.node.name;
      return RET_ERROR;
    }
  }
  return RET_OK;
}

int GradAccumTrainNodeCoder::DoCode(const TrainNodeCodegenContext &context, CoderContext *coder_context) const {
  const auto *output = context.memory_plan.GetGradObject(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(output != nullptr && output->bytes > 0, RET_ERROR, "GradAccum output object must be non-empty.");
  const size_t elements = output->bytes / sizeof(float);
  const auto output_addr = context.addresses.GradAddr(context.node.output_grad_ids.front());
  MS_CHECK_TRUE_MSG(!output_addr.empty(), RET_ERROR, "GradAccum output address is empty.");
  Collect(coder_context, {"nnacl_c/fp32_grad/grad_accum_fp32.h"}, {"grad_accum_fp32.c"});
  std::ostringstream input_array;
  const auto input_array_name = "train_grad_inputs_" + std::to_string(context.node.id);
  input_array << "    const float *" << input_array_name << "[] = {";
  for (size_t input_index = 0; input_index < context.node.input_grad_ids.size(); ++input_index) {
    const auto input_addr = context.addresses.GradAddr(context.node.input_grad_ids.at(input_index));
    MS_CHECK_TRUE_MSG(!input_addr.empty(), RET_ERROR, "GradAccum input address is empty.");
    input_array << (input_index == 0 ? "" : ", ") << input_addr;
  }
  input_array << "};\n";
  Serializer code;
  code << TrainNodeTag(context.node) << input_array.str();
  code.CodeFunction("GradAccumFp32", input_array_name, context.node.input_grad_ids.size(), output_addr, elements);
  coder_context->AppendCode(code.str());
  return RET_OK;
}
}  // namespace mindspore::lite::micro
