/**
 * Copyright 2019-2021 Huawei Technologies Co., Ltd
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
#include "src/litert/allocator_dispatch.h"
#include "src/common/ops/populate/populate_register.h"
#include "src/common/log_adapter.h"
#include "src/tensor.h"
#include "nnacl_c/shape_parameter.h"
#include "include/securec.h"
using mindspore::schema::PrimitiveType_Shape;

namespace mindspore {
namespace lite {
OpParameter *PopulateShapeParameter(const void *prim) {
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  auto primitive = static_cast<const schema::Primitive *>(prim);

  auto *param = reinterpret_cast<ShapeParameter *>(MSLiteMalloc(sizeof(ShapeParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc ShapeParameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(ShapeParameter), 0, sizeof(ShapeParameter));
  MS_CHECK_TRUE_RET(ret == EOK, nullptr);

  param->op_parameter_.type_ = primitive->value_type();
  auto attr = primitive->value_as_Shape();
  if (attr != nullptr) {
    param->start_ = attr->start();
    param->end_ = attr->end();
    param->has_end_ = attr->has_end();
  } else {
    param->start_ = 0;
    param->end_ = 0;
    param->has_end_ = false;
  }
  return reinterpret_cast<OpParameter *>(param);
}

REG_POPULATE(PrimitiveType_Shape, PopulateShapeParameter, SCHEMA_CUR)
}  // namespace lite
}  // namespace mindspore
