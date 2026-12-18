/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 * Licensed under the Apache License, Version 2.0 (the "License");
 */
#ifndef TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_INT8_INSTANCE_NORM_INT8_CODER_H
#define TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_INT8_INSTANCE_NORM_INT8_CODER_H

#include <vector>
#include "coder/opcoders/op_coder.h"
#include "nnacl_c/instance_norm_parameter.h"

namespace mindspore::lite::micro::nnacl {
class InstanceNormInt8Coder final : public OperatorCoder {
 public:
  InstanceNormInt8Coder(const std::vector<Tensor *> &in_tensors, const std::vector<Tensor *> &out_tensors,
                        const LiteGraph::Node *node, size_t node_index, Target target)
      : OperatorCoder(in_tensors, out_tensors, node, node_index, target) {}
  int Prepare(CoderContext *const context) override;
  int DoCode(CoderContext *const context) override;

 private:
  InstanceNormParameter *param_{nullptr};
  int nhwc_{0};
};
}  // namespace mindspore::lite::micro::nnacl
#endif  // TOOLS_CONVERTER_MICRO_CODER_OPCODERS_NNACL_INT8_INSTANCE_NORM_INT8_CODER_H
