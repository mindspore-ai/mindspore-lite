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
#include <gtest/gtest.h>
#include <cmath>
#include <cstring>
#include <vector>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/deconv_fp32.h"
#include "nnacl_c/conv_parameter.h"
#include "nnacl_c/op_base.h"

#include "ut/nnacl/hispark_compare.h"
namespace mindspore {
namespace hispark {
namespace {
class HiSparkDeConvFp32Test : public ::testing::Test {
 public:
  HiSparkDeConvFp32Test() {}

 protected:
  // Builds a 1x1-kernel ConvParameter with the given geometry and stride 1,
  // zero padding and unit dilation (caller may override).
  static void SetupConvParam(ConvParameter *param, int input_h, int input_w, int input_channel, int output_h,
                             int output_w, int output_channel, int input_batch = 1, int act_type = 0) {
    *param = {};
    param->kernel_h_ = 1;
    param->kernel_w_ = 1;
    param->stride_h_ = 1;
    param->stride_w_ = 1;
    param->dilation_h_ = 1;
    param->dilation_w_ = 1;
    param->pad_u_ = 0;
    param->pad_l_ = 0;
    param->input_batch_ = input_batch;
    param->input_h_ = input_h;
    param->input_w_ = input_w;
    param->input_channel_ = input_channel;
    param->output_h_ = output_h;
    param->output_w_ = output_w;
    param->output_channel_ = output_channel;
    param->act_type_ = static_cast<ActType>(act_type);
  }
};

TEST_F(HiSparkDeConvFp32Test, PackWeightIcNotMultipleOf4) {
  // input_channel = 3 (ic_up4 = 4), output_channel = 5, plane = 2.
  constexpr int ic = 3;
  constexpr int oc = 5;
  constexpr int plane = 2;
  std::vector<float> weight(ic * plane * oc);
  for (int i = 0; i < static_cast<int>(weight.size()); ++i) {
    weight[i] = static_cast<float>(i + 1);
  }
  std::vector<float> dst(UP_ROUND(oc, C4NUM) * UP_ROUND(ic, C4NUM) * plane * C4NUM, -1.0f);
  PackDeConvWeightFp32(weight.data(), dst.data(), ic, oc, plane);

  const int ic_up4 = 4;
  for (int o = 0; o < oc; ++o) {
    int oc4div = o / C4NUM;
    int oc4mod = o % C4NUM;
    for (int i = 0; i < ic; ++i) {
      for (int hw = 0; hw < plane; ++hw) {
        int src_index = i * plane * oc + hw * oc + o;
        int dst_index = oc4div * ic_up4 * plane * C4NUM + hw * ic_up4 * C4NUM + i * C4NUM + oc4mod;
        ASSERT_EQ(dst[dst_index], weight[src_index]) << "oc " << o << " ic " << i << " hw " << hw;
      }
    }
  }
  // Padding (oc4div=1 block) slots: hw=0, ic=3 is beyond real ic (0..2) and
  // oc4mod=1..3 beyond real oc (only oc=4 maps here) -> must stay untouched.
  ASSERT_EQ(dst[44], -1.0f) << "padding ic slot untouched";
  ASSERT_EQ(dst[33], -1.0f) << "padding oc4mod slot untouched";
}

TEST_F(HiSparkDeConvFp32Test, PackWeightIcMultipleOf4) {
  constexpr int ic = 8;
  constexpr int oc = 8;
  constexpr int plane = 3;
  std::vector<float> weight(ic * plane * oc);
  for (int i = 0; i < static_cast<int>(weight.size()); ++i) {
    weight[i] = static_cast<float>(i + 1);
  }
  std::vector<float> dst(ic * plane * oc, 0.0f);
  PackDeConvWeightFp32(weight.data(), dst.data(), ic, oc, plane);
  // ic_up4 = 8, oc4div = 0..1. Verify a few points by brute force.
  const int ic_up4 = 8;
  int errors = 0;
  for (int o = 0; o < oc; ++o) {
    int oc4div = o / C4NUM;
    int oc4mod = o % C4NUM;
    for (int i = 0; i < ic; ++i) {
      for (int hw = 0; hw < plane; ++hw) {
        int src_index = i * plane * oc + hw * oc + o;
        int dst_index = oc4div * ic_up4 * plane * C4NUM + hw * ic_up4 * C4NUM + i * C4NUM + oc4mod;
        if (dst[dst_index] != weight[src_index]) {
          ++errors;
        }
      }
    }
  }
  ASSERT_EQ(errors, 0);
}

TEST_F(HiSparkDeConvFp32Test, Post1x1KernelCopyBiasChannelwise) {
  // kernel 1x1, stride 1, pad 0, dilation 1: output == input position-wise.
  // output_channel = 8 -> single C8 block; plane = 2x2 = 4.
  ConvParameter param;
  SetupConvParam(&param, 2, 2, 8, 2, 2, 8);
  const int input_plane = 4;
  const int in_plane_round = UP_ROUND(input_plane, 12);
  std::vector<float> src(/* oc8div*x in_plane_round*kernel_plane x 8 */ in_plane_round * 8, 0.0f);
  // Fill src with per-plane, per-channel values: src[iw + ih*2][c] at (hw*8 + c)
  for (int hw = 0; hw < input_plane; ++hw) {
    for (int c = 0; c < 8; ++c) {
      src[hw * 8 + c] = static_cast<float>(hw * 8 + c + 1);
    }
  }
  std::vector<float> tmp(in_plane_round * 8, 0.0f);
  std::vector<float> bias(8);
  for (int c = 0; c < 8; ++c) {
    bias[c] = static_cast<float>(c);
  }
  std::vector<float> dst(4 * 8, 0.0f);
  DeConvPostFp32C8(src.data(), tmp.data(), bias.data(), dst.data(), 8, &param);
  for (int hw = 0; hw < 4; ++hw) {
    for (int c = 0; c < 8; ++c) {
      ASSERT_EQ(dst[hw * 8 + c], src[hw * 8 + c] + bias[c]) << "hw " << hw << " c " << c;
    }
  }
}

TEST_F(HiSparkDeConvFp32Test, PostWithReluClampsNegative) {
  ConvParameter param;
  SetupConvParam(&param, 1, 1, 8, 1, 1, 8, 1, /*act_type=*/1);  // Relu
  const int in_plane_round = UP_ROUND(1, 12);
  std::vector<float> src(in_plane_round * 8, 0.0f);
  src[0] = -5.0f;
  src[1] = 3.0f;
  std::vector<float> tmp(in_plane_round * 8, 0.0f);
  std::vector<float> bias(8, 0.0f);
  std::vector<float> dst(8, 0.0f);
  DeConvPostFp32C8(src.data(), tmp.data(), bias.data(), dst.data(), 8, &param);
  ASSERT_EQ(dst[0], 0.0f);
  ASSERT_EQ(dst[1], 3.0f);
}

TEST_F(HiSparkDeConvFp32Test, PostZeroDilationEarlyReturn) {
  ConvParameter param;
  SetupConvParam(&param, 2, 2, 8, 2, 2, 8);
  param.dilation_h_ = 0;
  param.dilation_w_ = 0;
  const int in_plane_round = UP_ROUND(4, 12);
  std::vector<float> src(in_plane_round * 8, 1.0f);
  std::vector<float> tmp(in_plane_round * 8, 0.0f);
  std::vector<float> bias(8, 0.0f);
  std::vector<float> dst(4 * 8, -1.0f);
  DeConvPostFp32C8(src.data(), tmp.data(), bias.data(), dst.data(), 8, &param);
  // Early-return before any write: tmp stays at 0 and dst untouched.
  for (size_t i = 0; i < dst.size(); ++i) {
    ASSERT_EQ(dst[i], -1.0f);
  }
}

TEST_F(HiSparkDeConvFp32Test, PostSmallChannelCount) {
  // output_channel = 4 (< C8NUM) still processed by the C8 path with the
  // first block only actually written by PostConvFunc.
  ConvParameter param;
  SetupConvParam(&param, 1, 1, 4, 1, 1, 4);
  const int in_plane_round = UP_ROUND(1, 12);
  std::vector<float> src(in_plane_round * 8, 0.0f);
  for (int c = 0; c < 4; ++c) {
    src[c] = static_cast<float>(c + 1);
  }
  std::vector<float> tmp(in_plane_round * 8, 0.0f);
  std::vector<float> bias(8);
  for (int c = 0; c < 8; ++c) {
    bias[c] = static_cast<float>(c) * 0.1f;
  }
  std::vector<float> dst(4, -1.0f);
  DeConvPostFp32C8(src.data(), tmp.data(), bias.data(), dst.data(), 4, &param);
  for (int c = 0; c < 4; ++c) {
    ASSERT_NEAR(dst[c], src[c] + bias[c], 1e-5f);
  }
}
}  // namespace
}  // namespace hispark
}  // namespace mindspore
