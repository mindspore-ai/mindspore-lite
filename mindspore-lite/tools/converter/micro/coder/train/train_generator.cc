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

#include "coder/train/train_generator.h"
#include <string>
#include "coder/generator/component/train_component.h"
#include "coder/opcoders/parallel.h"
#include "coder/generator/component/component.h"

namespace mindspore::lite::micro {
namespace {
constexpr auto kComputeLossParamName = "compute_loss";
}

void TrainGenerator::CodeNetExecuteFunc(std::ofstream &ofs) {
  ofs << "int Execute" << ctx_->GetCurModelIndex() << "(bool " << kComputeLossParamName << ") {\n";
  if (config_->support_parallel()) {
    ofs << "  " << gThreadNum << " = GetCurrentThreadNum();\n";
    ofs << "  SetSpinCountMaxValue();\n";
  }

  for (const auto &item : forward_code_blocks_) {
    if (item.second) {
      ofs << "  if (" << kComputeLossParamName << ") {\n"
          << "    {\n"
          << item.first << "    }\n"
          << "  }\n";
    } else {
      ofs << "  {\n" << item.first << "  }\n";
    }
  }

  if (config_->support_parallel()) {
    ofs << "  SetSpinCountMinValue();\n";
  }

  if (config_->uses_legacy_train_graph()) {
    // The embedded optimizer updates raw weights. Refresh packed copies for the next forward pass.
    ofs << "  if (compute_loss) return RepackTrainWeight" << ctx_->GetCurModelIndex() << "();\n";
  }
  ofs << "  return RET_OK;\n";
  ofs << "}\n\n";

  // backward function
  ofs << "int Backward" << ctx_->GetCurModelIndex() << "() {\n";
  if (config_->support_parallel()) {
    ofs << "  " << gThreadNum << " = GetCurrentThreadNum();\n";
    ofs << "  SetSpinCountMaxValue();\n";
  }
  for (const auto &block : backward_code_blocks_) {
    ofs << "  {\n" << block << "  }\n";
  }
  if (config_->support_parallel()) {
    ofs << "  SetSpinCountMinValue();\n";
  }
  ofs << "  return RET_OK;\n";
  ofs << "}\n\n";
}

int TrainGenerator::CodeNetHFile() {
  std::string net_include_file = model_dir_ + net_inc_hfile_;
  std::ofstream ofs(net_include_file);
  MS_CHECK_TRUE(!ofs.bad(), "filed to open file");
  MS_LOG(INFO) << "write " << net_include_file;
  CodeCommonNetH(ofs, kComputeLossParamName);
  ofs << "int Backward" << ctx_->GetCurModelIndex() << "();\n";
  CodeCopyTrainOutputsState(ofs, ctx_->GetCurModelIndex());
  ofs << kEndExternCpp;
  ofs.close();
  return RET_OK;
}

int TrainGenerator::CodeNetCFile() {
  std::string net_impl_file = model_dir_ + net_src_cfile_;
  std::ofstream ofs(net_impl_file);
  MS_CHECK_TRUE(!ofs.bad(), "filed to open file");
  MS_LOG(INFO) << "write " << net_impl_file;
  CodeCommonNetC(ofs);
  MS_CHECK_RET_CODE(CodeCopyTrainOutputsImplement(ofs, ctx_), "generate training output copies failed");
  CodeNetExecuteFunc(ofs);
  ofs.close();
  return RET_OK;
}
}  // namespace mindspore::lite::micro
