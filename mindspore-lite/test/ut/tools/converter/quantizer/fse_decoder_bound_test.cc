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
#include <cstdint>
#include <vector>
#include "gtest/gtest.h"
#include "include/errorcode.h"
#include "tools/converter/quantizer/fse_decoder.h"

namespace mindspore::lite {
TEST(FSEDecoderBoundTest, RejectsTruncatedHeaderFields) {
  for (size_t length : {sizeof(uint8_t), sizeof(uint16_t), sizeof(uint32_t)}) {
    SCOPED_TRACE(length);
    flatbuffers::FlatBufferBuilder builder;
    auto bytes = builder.CreateVector(std::vector<uint8_t>(length));
    schema::TensorBuilder tensor_builder(builder);
    tensor_builder.add_data(bytes);
    builder.Finish(tensor_builder.Finish());

    SchemaTensorWrapper source;
    ASSERT_TRUE(source.Init(*flatbuffers::GetRoot<schema::Tensor>(builder.GetBufferPointer()), SCHEMA_CUR, ""));
    Tensor destination(kNumberTypeFloat32, {1});
    auto *data = static_cast<float *>(destination.MutableData());
    ASSERT_NE(data, nullptr);
    *data = 7.0f;
    EXPECT_EQ(quant::FSEDecoder::DeCompress(source, &destination, schema::WeightQuantCompressType_FSE), RET_ERROR);
    EXPECT_FLOAT_EQ(*data, 7.0f);
  }
}
}  // namespace mindspore::lite
