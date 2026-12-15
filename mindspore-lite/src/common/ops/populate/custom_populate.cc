/**
 * Copyright 2021-2022 Huawei Technologies Co., Ltd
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

#include <cstddef>
#include <limits>
#include <unordered_map>
#include <vector>
#include <string>
#include "include/securec.h"
#include "src/common/ops/populate/populate_register.h"
#include "src/common/log_adapter.h"
#include "src/tensor.h"
#include "nnacl_c/custom_parameter.h"
#include "nnacl_c/split_parameter.h"
#include "nnacl_c/custom_gru_parameter.h"
#include "nnacl_c/custom_masked_fill_parameter.h"
#include "nnacl_c/custom_is_inf_parameter.h"
#include "nnacl_c/scatter_nd_parameter.h"
#include "nnacl_c/conv3d_parameter.h"
#include "nnacl_c/grid_sampler_parameter.h"
#include "nnacl_c/op_base.h"
#include "src/litert/allocator_dispatch.h"

using mindspore::schema::PrimitiveType_Custom;

namespace mindspore {
namespace lite {
namespace {
constexpr size_t kSplitParamAttrIndex = 0;
constexpr size_t kSplitSizesAttrIndex = 1;
constexpr size_t kSplitReduceConcatAttrNum = 2;

// These custom variants keep the immutable primitive pointer in the attr_data slot and never
// write through it; copying the pointer value avoids casting the const qualifier away.
bool StorePrimPointer(void *slot, size_t slot_bytes, const void *prim) {
  if (slot == nullptr || slot_bytes < sizeof(void *)) {
    return false;
  }
  errno_t ret = memcpy_s(slot, slot_bytes, &prim, sizeof(void *));
  if (ret != EOK) {
    return false;
  }
  return true;
}
}  // namespace

bool GetDataFromPrim(void *dst, size_t len, const schema::Custom *custom_prim, size_t index) {
  if (custom_prim == nullptr || custom_prim->attr() == nullptr) {
    return false;
  }
  if (index >= custom_prim->attr()->size()) {
    return false;
  }
  auto attr = custom_prim->attr()->Get(index);
  if (attr == nullptr || attr->data() == nullptr) {
    return false;
  }
  auto data_bytes = attr->data();
  auto data_size = data_bytes->size();
  if (len < data_size) {
    return false;
  }
  std::vector<uint8_t> buf(data_size, 0);
  for (size_t i = 0; i < data_size; ++i) {
    buf[i] = static_cast<char>(data_bytes->Get(i));
  }
  (void)memcpy(dst, buf.data(), data_size);
  return true;
}

void DestroySplitReduceConcatParam(OpParameter *parameter) {
  MS_CHECK_PTR_IF_NULL(parameter);
  auto param = reinterpret_cast<SplitParameter *>(parameter);
  if (param->split_sizes_ != nullptr) {
    MSLiteFree(param->split_sizes_);
    param->split_sizes_ = nullptr;
  }
}

OpParameter *PopulateSplitReduceConcatFusionParam(const schema::Custom *value) {
  MS_CHECK_TRUE_RET(value != nullptr && value->attr() != nullptr, nullptr);
  if (value->attr()->size() < kSplitReduceConcatAttrNum) {
    return nullptr;
  }
  SplitParameter *param = static_cast<SplitParameter *>(MSLiteMalloc(sizeof(SplitParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc SplitParameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(SplitParameter), 0, sizeof(SplitParameter));
  MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");
  if (!GetDataFromPrim(param, sizeof(SplitParameter), value, kSplitParamAttrIndex)) {
    MS_LOG(ERROR) << "Get SplitParameter value From prim fail.";
    MSLiteFree(param);
    param = nullptr;
    return nullptr;
  }

  // attr[0].data is attacker-controlled raw bytes copied over the whole struct;
  // the OpParameter header (including the destroy_func_ function pointer) must
  // never survive the copy.
  param->op_parameter_.destroy_func_ = DestroySplitReduceConcatParam;
  param->op_parameter_.is_train_session_ = false;
  param->op_parameter_.is_zero_shape_ = false;
  param->op_parameter_.name_[0] = '\0';
  param->op_parameter_.thread_num_ = 0;
  param->op_parameter_.quant_type_ = 0;
  if (param->num_split_ <= 0 || param->num_split_ > std::numeric_limits<int>::max() / static_cast<int>(sizeof(int))) {
    MS_LOG(ERROR) << "The value of param->num_split_ is not correct";
    MSLiteFree(param);
    param = nullptr;
    return nullptr;
  }

  MS_CHECK_INT_MUL_NOT_OVERFLOW(param->num_split_, static_cast<int>(sizeof(int)), nullptr);
  auto split_sizes_size = static_cast<size_t>(param->num_split_) * sizeof(int);
  MS_CHECK_TRUE_RET(split_sizes_size < MAX_MALLOC_SIZE, nullptr);
  // A partial attr[1] payload would leave the tail of the malloc'd split_sizes_
  // uninitialized for the fused kernel; require an exact-size match. (The
  // online fusion pass always serializes exactly num_split_ * sizeof(int).)
  auto sizes_attr = value->attr()->Get(kSplitSizesAttrIndex);
  if (sizes_attr == nullptr || sizes_attr->data() == nullptr ||
      static_cast<size_t>(sizes_attr->data()->size()) != split_sizes_size) {
    MS_LOG(ERROR) << "Get split value From prim fail.";
    MSLiteFree(param);
    param = nullptr;
    return nullptr;
  }
  param->split_sizes_ = static_cast<int *>(MSLiteMalloc(split_sizes_size));
  if (param->split_sizes_ == nullptr) {
    MS_LOG(ERROR) << "malloc split_sizes_ failed.";
    MSLiteFree(param);
    param = nullptr;
    return nullptr;
  }
  if (!GetDataFromPrim(param->split_sizes_, split_sizes_size, value, kSplitSizesAttrIndex)) {
    MS_LOG(ERROR) << "Get split value From prim fail.";
    DestroySplitReduceConcatParam(reinterpret_cast<OpParameter *>(param));
    MSLiteFree(param);
    param = nullptr;
    return nullptr;
  }

  param->op_parameter_.type_ = PrimType_Inner_SplitReduceConcatFusion;
  return reinterpret_cast<OpParameter *>(param);
}

OpParameter *CreateCustomIsInfParameter() {
  auto *param = static_cast<CustomIsInfParameter *>(MSLiteMalloc(sizeof(CustomIsInfParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc CustomIsInfParameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(CustomIsInfParameter), 0, sizeof(CustomIsInfParameter));
  MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");
  param->op_parameter_.type_ = PrimType_Inner_CustomIsInf;
  return reinterpret_cast<OpParameter *>(param);
}

OpParameter *CreateCustomTensorScatterMaxParameter() {
  auto *param = static_cast<ScatterNDParameter *>(MSLiteMalloc(sizeof(ScatterNDParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc ScatterNDParameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(ScatterNDParameter), 0, sizeof(ScatterNDParameter));
  MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");
  param->op_parameter.type_ = PrimType_Inner_CustomTensorScatterMax;
  return reinterpret_cast<OpParameter *>(param);
}

OpParameter *CreateCustomMaskedFillParameter() {
  auto *param = static_cast<CustomMaskedFillParameter *>(MSLiteMalloc(sizeof(CustomMaskedFillParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc CustomMaskedFillParameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(CustomMaskedFillParameter), 0, sizeof(CustomMaskedFillParameter));
  MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");
  param->op_parameter_.type_ = PrimType_Inner_CustomMaskedFill;
  return reinterpret_cast<OpParameter *>(param);
}

OpParameter *CreateParam(PrimType param_type) {
  auto *param = static_cast<OpParameter *>(MSLiteMalloc(sizeof(OpParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc DecoderLayer failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(OpParameter), 0, sizeof(OpParameter));
  MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");
  param->type_ = param_type;
  return reinterpret_cast<OpParameter *>(param);
}

OpParameter *CreateCustomGruParameter() {
  auto *param = static_cast<CustomGruParameter *>(MSLiteMalloc(sizeof(CustomGruParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc CustomGruParameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(CustomGruParameter), 0, sizeof(CustomGruParameter));
  MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");
  param->op_parameter_.type_ = PrimType_Inner_CustomGru;
  return reinterpret_cast<OpParameter *>(param);
}

OpParameter *CreateCustomConv3DParameter(const schema::Custom *value) {
  auto *param = static_cast<Conv3DParameter *>(MSLiteMalloc(sizeof(Conv3DParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc Conv3DParameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(Conv3DParameter), 0, sizeof(Conv3DParameter));
  MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");

  constexpr size_t kStrideDimNum = 3;  // spatial: D, H, W
  constexpr size_t kPadDimNum = 6;     // begin + end for D, H, W
  for (size_t i = 0; i < kStrideDimNum; ++i) {
    param->strides[i] = 1;
  }
  auto read_attr = [&value](const std::string &key, void *dst, size_t len) {
    // Custom.attr is an optional flatbuffers vector: a well-formed model may
    // omit it, and the accessor then returns nullptr. Dereferencing it here
    // was a deterministic SIGSEGV on crafted .ms files; fall back to the
    // defaults below exactly like a present-but-mismatched attr.
    if (value == nullptr || value->attr() == nullptr) {
      return false;
    }
    for (auto *attr : *value->attr()) {
      if (attr != nullptr && attr->name() != nullptr && attr->name()->str() == key && attr->data() != nullptr &&
          attr->data()->size() == len) {
        if (memcpy_s(dst, len, attr->data()->data(), len) != EOK) {
          return false;
        }
        return true;
      }
    }
    return false;
  };
  int64_t stride[kStrideDimNum] = {1, 1, 1};
  if (read_attr("stride", stride, sizeof(stride))) {
    for (size_t i = 0; i < kStrideDimNum; ++i) {
      param->strides[i] = static_cast<int>(stride[i]);
    }
  }
  int64_t pads[kPadDimNum] = {0};
  if (read_attr("pad", pads, sizeof(pads))) {
    for (size_t i = 0; i < kPadDimNum; ++i) {
      param->pads[i] = static_cast<int>(pads[i]);
    }
  }
  int64_t format = 0;
  if (read_attr("format", &format, sizeof(format))) {
    param->format = static_cast<int>(format);
  }
  param->op_parameter_.type_ = PrimType_Inner_Conv3D;
  return reinterpret_cast<OpParameter *>(param);
}

OpParameter *CreateGridSamplerParameter(const schema::Custom *value) {
  auto *param = static_cast<GridSamplerParameter *>(MSLiteMalloc(sizeof(GridSamplerParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc GridSamplerParameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(GridSamplerParameter), 0, sizeof(GridSamplerParameter));
  MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");
  if (!GetDataFromPrim(&param->interpolation_mode_, sizeof(int64_t), value, 0)) {
    MS_LOG(ERROR) << "Get interpolation_mode from prim failed.";
    MSLiteFree(param);
    return nullptr;
  }
  if (!GetDataFromPrim(&param->padding_mode_, sizeof(int64_t), value, 1)) {
    MS_LOG(ERROR) << "Get padding_mode from prim failed.";
    MSLiteFree(param);
    return nullptr;
  }
  if (!GetDataFromPrim(&param->align_corners_, sizeof(bool), value, Index2)) {
    MS_LOG(ERROR) << "Get interpolation_mode from prim failed.";
    MSLiteFree(param);
    return nullptr;
  }
  param->op_parameter_.type_ = PrimType_Inner_GridSampler;
  return reinterpret_cast<OpParameter *>(param);
}

OpParameter *CreateNpuOfflineModelParameter(const void *prim) {
  auto *param = static_cast<CustomParameter *>(MSLiteMalloc(sizeof(CustomParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "Malloc NpuOfflineModel Parameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(CustomParameter), 0, sizeof(CustomParameter));
  MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");
  param->op_parameter_.type_ = PrimType_Inner_ThirdPartyModel;
  // The offline model only uses the attr_data [0] field, and other fields do not need to be assigned values.
  if (!StorePrimPointer(&param->attr_data[0], sizeof(param->attr_data[0]), prim)) {
    MS_LOG(ERROR) << "store primitive pointer failed.";
    MSLiteFree(param);
    return nullptr;
  }
  return reinterpret_cast<OpParameter *>(param);
}

OpParameter *AllocOpParameter(std::string type) {
  static std::unordered_map<std::string, PrimType> str_to_prim_type_map = {
    {"ShapeFusion", PrimType_Inner_ShapeFusion},
    {"ReduceConcatFusion", PrimType_Inner_ReduceConcatFusion},
    {"EncoderLayer", PrimType_Inner_EncoderLayer},
    {"DecoderLayer", PrimType_Inner_DecoderLayer},
    {"UsePastEmbedding", PrimType_Inner_UsePastEmbedding},
    {"FSEDecode", PrimType_Inner_FseDecode},
    {"CastGatherReduceFusion", PrimType_Inner_CastGatherReduceFusion},
  };
  auto it = str_to_prim_type_map.find(type);
  if (it != str_to_prim_type_map.end()) {
    return CreateParam(str_to_prim_type_map[type]);
  }
  return nullptr;
}

OpParameter *PopulateCustomParameter(const void *prim) {
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  static const std::string prefix_line = "Custom_FT_";
  auto primitive = static_cast<const schema::Primitive *>(prim);
  auto value = primitive->value_as_Custom();
  if (value == nullptr) {
    MS_LOG(ERROR) << "the value is nullptr.";
    return nullptr;
  }
  MS_CHECK_TRUE_RET(value->type() != nullptr, nullptr);
  std::string type = value->type()->c_str();
  if (type == "GraphKernel") {
    auto *param = static_cast<CustomParameter *>(MSLiteMalloc(sizeof(CustomParameter)));
    if (param == nullptr) {
      MS_LOG(ERROR) << "malloc CustomParameter failed.";
      return nullptr;
    }
    auto ret = memset_s(param, sizeof(CustomParameter), 0, sizeof(CustomParameter));
    MS_CHECK_TRUE_MSG(ret == EOK, nullptr, "memset_s failed");
    param->op_parameter_.type_ = static_cast<int>(PrimType_Inner_GraphKernel);
    // Just use the attr_data pointer to save the prim directly, the inner value is parsed as necessary.
    if (!StorePrimPointer(&param->attr_data[0], sizeof(param->attr_data[0]), prim)) {
      MS_LOG(ERROR) << "store primitive pointer failed.";
      MSLiteFree(param);
      return nullptr;
    }
    return reinterpret_cast<OpParameter *>(param);
  } else if (type == "SplitReduceConcatFusion") {
    return PopulateSplitReduceConcatFusionParam(value);
  } else if (type == "CustomGRU") {
    return CreateCustomGruParameter();
  } else if (type == "MaskedFill") {
    return CreateCustomMaskedFillParameter();
  } else if (type == "TensorScatterMax") {
    return CreateCustomTensorScatterMaxParameter();
  } else if (type == "IsInf") {
    return CreateCustomIsInfParameter();
  } else if (type == "Conv3D") {
    return CreateCustomConv3DParameter(value);
  } else if (type == "GridSampler") {
    return CreateGridSamplerParameter(value);
  } else if (type.length() >= prefix_line.length() && type.compare(0, prefix_line.length(), prefix_line) == 0) {
    return CreateParam(PrimType_Custom);
  } else if (type == "ThirdPartyModel") {
    return CreateNpuOfflineModelParameter(prim);
  } else {
    auto param = AllocOpParameter(type);
    if (param == nullptr) {
      MS_LOG(WARNING) << "Unsupported custom type: " << type;
      return nullptr;
    } else {
      return param;
    }
  }
}

REG_POPULATE(PrimType_Custom, PopulateCustomParameter, SCHEMA_CUR)
}  // namespace lite
}  // namespace mindspore
