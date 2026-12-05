/**
 * Copyright 2026 Huawei Technologies Co., Ltd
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

#ifndef MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_CONV3D_TRAIN_GEOM_H_
#define MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_CONV3D_TRAIN_GEOM_H_

#include <string>
#include <vector>

#include "include/errorcode.h"
#include "nnacl_c/conv3d_parameter.h"
#include "tools/converter/micro/coder/log.h"

namespace mindspore::lite::micro {
constexpr size_t kConv3DTensorRank = 5;
constexpr size_t kConv3DStrideNum = 3;
constexpr size_t kConv3DPadNum = 6;
constexpr int kConv3DFormatNcdhw = 0;
constexpr int kConv3DFormatNdhwc = 1;

// NCDHW layout in[N,C,D,H,W] w[OC,C,KD,KH,KW] out[N,OC,OD,OH,OW]
constexpr size_t kNcdhwDepth = 2;
constexpr size_t kNcdhwHeight = 3;
constexpr size_t kNcdhwWidth = 4;
// NDHWC layout in[N,D,H,W,C] w[KD,KH,KW,IC,OC] out[N,OD,OH,OW,OC]
constexpr size_t kNdhwcHeight = 2;
constexpr size_t kNdhwcWidth = 3;
constexpr size_t kNdhwcChannel = 4;
constexpr size_t kNdhwcKernelWidth = 2;
constexpr size_t kNdhwcIc = 3;

// Semantic geometry derived from Conv3DParameter::format. The two layouts only change which
// shape position each dimension is read from; the semantic names
// (N/IC/OC/D/H/W/KD/KH/KW/OD/OH/OW) and the index formulas stay identical.
struct Conv3DGeom {
  int n{0};
  int ic{0};
  int oc{0};
  int d{0};
  int h{0};
  int w{0};
  int kd{0};
  int kh{0};
  int kw{0};
  int od{0};
  int oh{0};
  int ow{0};
};

inline int DeriveConv3DGeom(const Conv3DParameter &param, const std::vector<int> &x_shape,
                            const std::vector<int> &w_shape, const std::vector<int> &y_shape, const std::string &owner,
                            Conv3DGeom *geom) {
  if (!(geom != nullptr)) {
    MS_LOG(ERROR) << "Conv3D geometry output is nullptr.";
    return RET_NULL_PTR;
  }
  geom->n = x_shape.at(0);
  if (param.format == kConv3DFormatNcdhw) {
    // in[N,C,D,H,W]  w[OC,C,KD,KH,KW]  out[N,OC,OD,OH,OW]
    geom->ic = x_shape.at(1);
    geom->d = x_shape.at(kNcdhwDepth);
    geom->h = x_shape.at(kNcdhwHeight);
    geom->w = x_shape.at(kNcdhwWidth);
    geom->oc = w_shape.at(0);
    geom->kd = w_shape.at(kNcdhwDepth);
    geom->kh = w_shape.at(kNcdhwHeight);
    geom->kw = w_shape.at(kNcdhwWidth);
    geom->od = y_shape.at(kNcdhwDepth);
    geom->oh = y_shape.at(kNcdhwHeight);
    geom->ow = y_shape.at(kNcdhwWidth);
    // Channel consistency check, same source as the forward Conv3DBaseCheckShapes.
    if (!(x_shape.at(1) == w_shape.at(1) && y_shape.at(0) == x_shape.at(0) && y_shape.at(1) == w_shape.at(0))) {
      MS_LOG(ERROR) << "FP32 Conv3D backward NCDHW shapes are inconsistent: node=" << owner << ", x=" << x_shape.at(1)
                    << ", w=" << w_shape.at(1);
      return RET_NOT_SUPPORT;
    }
  } else {
    // in[N,D,H,W,C]  w[KD,KH,KW,IC,OC]  out[N,OD,OH,OW,OC]
    geom->d = x_shape.at(1);
    geom->h = x_shape.at(kNdhwcHeight);
    geom->w = x_shape.at(kNdhwcWidth);
    geom->ic = x_shape.at(kNdhwcChannel);
    geom->kd = w_shape.at(0);
    geom->kh = w_shape.at(1);
    geom->kw = w_shape.at(kNdhwcKernelWidth);
    geom->oc = w_shape.at(kNdhwcChannel);
    geom->od = y_shape.at(1);
    geom->oh = y_shape.at(kNdhwcHeight);
    geom->ow = y_shape.at(kNdhwcWidth);
    if (!(x_shape.at(kNdhwcChannel) == w_shape.at(kNdhwcIc) && y_shape.at(kNdhwcChannel) == w_shape.at(kNdhwcChannel) &&
          y_shape.at(0) == x_shape.at(0))) {
      MS_LOG(ERROR) << "FP32 Conv3D backward NDHWC shapes are inconsistent: node=" << owner
                    << ", x_c=" << x_shape.at(kNdhwcChannel) << ", w_ic=" << w_shape.at(kNdhwcIc)
                    << ", w_oc=" << w_shape.at(kNdhwcChannel) << ", y_c=" << y_shape.at(kNdhwcChannel);
      return RET_NOT_SUPPORT;
    }
  }

  if (!(geom->ic > 0 && geom->oc > 0 && geom->kd > 0 && geom->kh > 0 && geom->kw > 0 && geom->d > 0 && geom->h > 0 &&
        geom->w > 0)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward requires positive dimensions: node=" << owner;
    return RET_NOT_SUPPORT;
  }

  // Attributes must be consistent with the declared output shape (dilation = 1).
  const int expected_od = (geom->d + param.pads[0] + param.pads[3] - geom->kd) / param.strides[0] + 1;
  const int expected_oh = (geom->h + param.pads[1] + param.pads[4] - geom->kh) / param.strides[1] + 1;
  const int expected_ow = (geom->w + param.pads[2] + param.pads[5] - geom->kw) / param.strides[2] + 1;
  if (!(expected_od == geom->od && expected_oh == geom->oh && expected_ow == geom->ow)) {
    MS_LOG(ERROR) << "FP32 Conv3D backward attributes do not produce the declared output shape: node=" << owner
                  << ", expected=[" << expected_od << "," << expected_oh << "," << expected_ow << "], actual=["
                  << geom->od << "," << geom->oh << "," << geom->ow << "]";
    return RET_NOT_SUPPORT;
  }
  return RET_OK;
}
}  // namespace mindspore::lite::micro
#endif  // MINDSPORE_LITE_TOOLS_CONVERTER_MICRO_CODER_TRAIN_OPCODERS_CONV3D_TRAIN_GEOM_H_
