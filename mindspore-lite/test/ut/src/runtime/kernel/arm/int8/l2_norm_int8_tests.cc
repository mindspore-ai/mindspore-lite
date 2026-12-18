/**
 * Copyright 2020 Huawei Technologies Co., Ltd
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
#include <iostream>
#include <memory>
#include "schema/inner/model_generated.h"
#include "common/common_test.h"
#include "src/litert/kernel_registry.h"
#include "nnacl_c/l2_norm_parameter.h"
#include "nnacl_c/int8/l2_norm_int8.h"

namespace mindspore {
class TestL2NormInt8 : public mindspore::CommonTest {
 public:
  TestL2NormInt8() {}
};

TEST_F(TestL2NormInt8, norm) {
  lite::Tensor in_tensor(kNumberTypeInt8, {2, 1, 1, 5});
  lite::Tensor out_tensor(kNumberTypeInt8, {2, 1, 1, 5});
  // -6.0 -4.5 -3.0 -1.5 0 1.0 2.5 3.5 4.0 6.0
  int8_t input_data[] = {-128, -96, -64, -32, 0, 21, 53, 74, 85, 127};
  int8_t output_data[10] = {0};
  in_tensor.set_data(input_data);
  out_tensor.set_data(output_data);

  const lite::LiteQuantParam quant_in = {0.0470588244497776f, 0};
  const lite::LiteQuantParam quant_out = {0.0078125f, 0};
  in_tensor.AddQuantParam(quant_in);
  out_tensor.AddQuantParam(quant_out);

  std::vector<lite::Tensor *> inputs = {&in_tensor};
  std::vector<lite::Tensor *> outputs = {&out_tensor};

  // LiteKernel's destructor free()s op_parameter_, so it must be heap-allocated
  auto param_ = new (std::nothrow) L2NormParameter();
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "New param fails.";
    return;
  }
  param_->op_parameter_.type_ = schema::PrimitiveType_L2NormalizeFusion;
  param_->axis_num_ = 1;
  param_->axis_[0] = -1;
  param_->epsilon_ = 1e-6;
  param_->act_type_ = ActType_No;
  param_->shape_ = nullptr;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeInt8, NHWC, schema::PrimitiveType_L2NormalizeFusion};

  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  ASSERT_NE(creator, nullptr);

  auto ctx = std::make_shared<lite::InnerContext>();
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  param_->op_parameter_.thread_num_ = ctx->thread_num_;
  auto kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param_), ctx.get(), desc);
  ASSERT_NE(kernel, nullptr);

  auto ret = kernel->Prepare();
  EXPECT_EQ(0, ret);
  ret = kernel->Run();
  EXPECT_EQ(0, ret);
  int8_t expect[10] = {-93, -70, -47, -23, 0, 15, 38, 53, 61, 91};
  // the quantized kernel differs from the float reference by at most 1 LSB on rounding
  for (int i = 0; i < 10; ++i) {
    EXPECT_NEAR(output_data[i], expect[i], 1);
  }
  in_tensor.set_data(nullptr);
  out_tensor.set_data(nullptr);
  delete kernel;
}

TEST_F(TestL2NormInt8, norm2) {
  lite::Tensor in_tensor(kNumberTypeInt8, {1, 1, 1, 51});
  lite::Tensor out_tensor(kNumberTypeInt8, {1, 1, 1, 51});
  int8_t input_data[] = {65, 83, 90, 0, 58, 0,  60, 0, 52, 58, 10, 0,  0,  54, 53, 0,  0,
                         0,  99, 45, 0, 59, 66, 0,  0, 44, 48, 68, 88, 0,  16, 55, 60, 0,
                         0,  52, 0,  0, 66, 33, 0,  0, 81, 0,  0,  74, 57, 0,  0,  0,  26};
  int8_t output_data[51] = {0};
  in_tensor.set_data(input_data);
  out_tensor.set_data(output_data);

  const lite::LiteQuantParam quant_in = {0.0470588244f, 0};
  const lite::LiteQuantParam quant_out = {0.0078125f, 0};
  in_tensor.AddQuantParam(quant_in);
  out_tensor.AddQuantParam(quant_out);

  std::vector<lite::Tensor *> inputs = {&in_tensor};
  std::vector<lite::Tensor *> outputs = {&out_tensor};

  // LiteKernel's destructor free()s op_parameter_, so it must be heap-allocated
  auto param_ = new (std::nothrow) L2NormParameter();
  if (param_ == nullptr) {
    MS_LOG(ERROR) << "New param fails.";
    return;
  }
  param_->op_parameter_.type_ = schema::PrimitiveType_L2NormalizeFusion;
  param_->axis_num_ = 1;
  param_->axis_[0] = -1;
  param_->epsilon_ = 1e-6;
  param_->act_type_ = ActType_No;
  param_->shape_ = nullptr;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeInt8, NHWC, schema::PrimitiveType_L2NormalizeFusion};

  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  ASSERT_NE(creator, nullptr);

  auto ctx = std::make_shared<lite::InnerContext>();
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  param_->op_parameter_.thread_num_ = ctx->thread_num_;
  auto kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param_), ctx.get(), desc);
  ASSERT_NE(kernel, nullptr);

  // Run() requires Prepare() first: it initializes the quant args used by the kernel
  auto ret = kernel->Prepare();
  EXPECT_EQ(0, ret);
  ret = kernel->Run();
  EXPECT_EQ(0, ret);
  int8_t expect[] = {26, 33, 36, 0, 23, 0,  24, 0, 21, 23, 4, 0, 0,  21, 21, 0, 0,  0, 39, 18, 0,  23, 26, 0, 0, 17,
                     19, 27, 35, 0, 6,  22, 24, 0, 0,  21, 0, 0, 26, 13, 0,  0, 32, 0, 0,  29, 22, 0,  0,  0, 10};
  for (size_t i = 0; i < sizeof(expect); ++i) {
    EXPECT_NEAR(output_data[i], expect[i], 1);
  }
  in_tensor.set_data(nullptr);
  out_tensor.set_data(nullptr);
  delete kernel;
}

TEST_F(TestL2NormInt8, rejectsAccumulatorOverflow) {
  constexpr int kOverflowLength = 150000;
  std::vector<int8_t> input_data(kOverflowLength, 127);
  std::vector<int8_t> output_data(kOverflowLength, 0x5a);
  lite::Tensor in_tensor(kNumberTypeInt8, {1, 1, 1, kOverflowLength});
  lite::Tensor out_tensor(kNumberTypeInt8, {1, 1, 1, kOverflowLength});
  in_tensor.set_data(input_data.data());
  out_tensor.set_data(output_data.data());
  in_tensor.AddQuantParam({1.0f / 127.0f, 0});
  out_tensor.AddQuantParam({1.0f / 127.0f, 0});
  std::vector<lite::Tensor *> inputs = {&in_tensor};
  std::vector<lite::Tensor *> outputs = {&out_tensor};
  auto *param = new (std::nothrow) L2NormParameter();
  ASSERT_NE(param, nullptr);
  param->op_parameter_.type_ = schema::PrimitiveType_L2NormalizeFusion;
  param->axis_num_ = 1;
  param->axis_[0] = -1;
  param->epsilon_ = 1e-6;
  param->shape_ = nullptr;
  kernel::KernelKey desc = {kernel::KERNEL_ARCH::kCPU, kNumberTypeInt8, NHWC, schema::PrimitiveType_L2NormalizeFusion};
  auto creator = lite::KernelRegistry::GetInstance()->GetCreator(desc);
  ASSERT_NE(creator, nullptr);
  auto ctx = std::make_shared<lite::InnerContext>();
  ASSERT_EQ(lite::RET_OK, ctx->Init());
  auto *kernel = creator(inputs, outputs, reinterpret_cast<OpParameter *>(param), ctx.get(), desc);
  ASSERT_NE(kernel, nullptr);
  EXPECT_EQ(lite::RET_ERROR, kernel->Prepare());
  for (int8_t value : output_data) {
    EXPECT_EQ(0x5a, value);
  }
  in_tensor.set_data(nullptr);
  out_tensor.set_data(nullptr);
  delete kernel;
}

TEST_F(TestL2NormInt8, DefaultPZeroUsesSquaredNormAndZeroSizeIsNoOp) {
  int32_t shape[] = {1, 4};
  L2NormQuantArg quant{};
  quant.in_.scale_ = 1.0f / 127.0f;
  quant.in_.zp_ = 0;
  quant.out_.scale_ = 1.0f / 127.0f;
  quant.out_.zp_ = 0;
  quant.out_shift_ = 15;
  quant.out_multiplier_ = 32513;
  int8_t input[] = {127, 127, 127, 127};
  int8_t out_p_zero[4] = {0, 0, 0, 0};
  int8_t out_p_two[4] = {0, 0, 0, 0};
  L2NormParameter param{};
  param.shape_ = shape;
  param.shape_num_ = 2;
  param.axis_num_ = 1;
  param.axis_[0] = 1;
  param.p_ = 0;
  EXPECT_EQ(NNACL_OK, L2NormalizationInt8(input, out_p_zero, &param, &quant, 0, 1));
  param.p_ = Num2;
  EXPECT_EQ(NNACL_OK, L2NormalizationInt8(input, out_p_two, &param, &quant, 0, 1));
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(out_p_two[i], out_p_zero[i]);
  }
  int8_t sentinel = 0x5a;
  L2NormParameter zero_param{};
  int32_t zero_shape[] = {1, 0};
  zero_param.shape_ = zero_shape;
  zero_param.shape_num_ = 2;
  zero_param.axis_num_ = 1;
  zero_param.axis_[0] = 1;
  zero_param.p_ = 0;
  EXPECT_EQ(NNACL_OK, L2NormalizationWithAxisInt8(&sentinel, &sentinel, &zero_param, &quant, 1, 0, 1, 1, 0, 1));
  EXPECT_EQ(0x5a, sentinel);
}
}  // namespace mindspore
