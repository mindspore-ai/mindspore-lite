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

#include <cstdlib>
#include <cstring>
#include "src/common/ops/populate/populate_register.h"
#include "nnacl_c/mat_mul_integer_parameter.h"
#include "include/securec.h"

using mindspore::schema::PrimitiveType_MatMulInteger;

namespace mindspore {
namespace lite {
OpParameter *PopulateMatMulIntegerParameter(const void *prim) {
  MS_CHECK_TRUE_RET(prim != nullptr, nullptr);
  auto primitive = static_cast<const schema::Primitive *>(prim);
  auto value = primitive->value_as_MatMulInteger();
  MS_CHECK_TRUE_RET(value != nullptr, nullptr);

  auto *param = reinterpret_cast<MatMulIntegerParameter *>(malloc(sizeof(MatMulIntegerParameter)));
  if (param == nullptr) {
    MS_LOG(ERROR) << "malloc MatMulIntegerParameter failed.";
    return nullptr;
  }
  auto ret = memset_s(param, sizeof(MatMulIntegerParameter), 0, sizeof(MatMulIntegerParameter));
  if (ret != EOK) {
    MS_LOG(ERROR) << "memset_s MatMulIntegerParameter failed.";
    free(param);
    return nullptr;
  }
  param->op_parameter_.type_ = primitive->value_type();
  param->has_a_zero_point_ = value->has_a_zero_point();
  param->has_b_zero_point_ = value->has_b_zero_point();
  return reinterpret_cast<OpParameter *>(param);
}

REG_POPULATE(PrimitiveType_MatMulInteger, PopulateMatMulIntegerParameter, SCHEMA_CUR)
}  // namespace lite
}  // namespace mindspore
