/**
 * Copyright 2023 Huawei Technologies Co., Ltd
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

#include "tools/converter/quantizer/gptq.h"
#include <memory>
#include <cmath>
#include "tools/converter/quantizer/eigen_util.h"
#include "tools/common/statistic_utils.h"
#include "src/common/quant_utils.h"
#include "src/litert/inner_allocator.h"

namespace mindspore::lite::quant {
int Gptq::Init() {
  // find_params
  if (FindQuantParams(weight_data_, weight_tensor_->shape(), weight_tensor_->ElementsNum(), prefer_dim_,
                      quant_params_) != RET_OK) {
    MS_LOG(ERROR) << "find quant params failed.";
    return RET_ERROR;
  }

  // initialize data
  CHECK_NULL_RETURN(hessian_data_);
  for (int32_t i = 0; i < hessian_length_; i++) {
    // dead = torch.diag(H) == 0
    if (*(hessian_data_ + i * hessian_length_ + i) == 0) {
      // H[dead, dead] = 1
      *(hessian_data_ + i * hessian_length_ + i) = 1;
      for (int32_t k = 0; k < rows_; k++) {
        // W[:, dead] = 0
        *(weight_data_ + k * deep_ + i) = 0;
      }
    }
  }
  return RET_OK;
}

int Gptq::FindQuantParams(const float *weight_data, std::vector<int> dims, int element_count, int prefer_dim,
                          std::vector<schema::QuantParamT> *quant_params) {
  CHECK_NULL_RETURN(weight_data);
  if (dims.size() != 2) {
    MS_LOG(ERROR) << "Invalid shape.";
    return RET_ERROR;
  }

  std::map<int, MinMax> perchannel_min_max;
  for (int i = 0; i < dims[prefer_dim]; i++) {
    perchannel_min_max.insert({i, {FLT_MAX, -FLT_MAX}});
  }
  if (prefer_dim == 0) {
    auto bucket_size = element_count / dims[prefer_dim];
    for (int i = 0; i < dims[prefer_dim]; ++i) {
      if (weight_data == nullptr) {
        return RET_ERROR;
      }
      auto mim_max = GetFloatMinMaxValue(weight_data + i * bucket_size, bucket_size);
      auto iter = perchannel_min_max.find(i);
      MS_CHECK_TRUE_RET(iter != perchannel_min_max.end(), RET_ERROR);
      iter->second.min = mim_max.first;
      iter->second.max = mim_max.second;
    }
  } else {
    for (int i = 0; i < element_count; ++i) {
      auto bucket_index = GetBucketIndex(dims, prefer_dim, i);
      auto iter = perchannel_min_max.find(bucket_index);
      MS_CHECK_TRUE_RET(iter != perchannel_min_max.end(), RET_ERROR);
      iter->second.min = std::min(iter->second.min, weight_data[i]);
      iter->second.max = std::max(iter->second.max, weight_data[i]);
    }
  }
  for (auto min_max_map : perchannel_min_max) {
    float min = min_max_map.second.min;
    float max = min_max_map.second.max;
    schema::QuantParamT quant_param;
    if (CalQuantizationParams(&quant_param, min, max, bit_num_, quant_min_, quant_max_, symmetric_, narrow_range_) !=
        RET_OK) {
      MS_LOG(ERROR) << "Cal quantization params failed.";
      return RET_ERROR;
    }
    quant_params->emplace_back(quant_param);
  }
  return RET_OK;
}

/**
 * damp = percdamp * torch.mean(torch.diag(H))
 * diag = torch.arange(self.columns, device=self.dev)
 * H[diag, diag] += damp
 * H = torch.linalg.cholesky(H)
 * H = torch.cholesky_inverse(H)
 * H = torch.linalg.cholesky(H, upper=True)
 * Hinv = H
 * */
int Gptq::CalculateHessianInv(float *hessian_data, float *hessian_inv_data, int hessian_length, float percdamp) {
  CHECK_NULL_RETURN(hessian_inv_data);
  float mean = 0.0;
  for (int32_t i = 0; i < hessian_length; i++) {
    for (int32_t j = 0; j < hessian_length; j++) {
      mean += *(hessian_data + i * hessian_length + j);
    }
  }
  MS_CHECK_TRUE_RET(hessian_length > 0, RET_PARAM_INVALID);
  mean = mean / (hessian_length * hessian_length);
  float damp = percdamp * mean;
  for (int32_t i = 0; i < hessian_length; i++) {
    *(hessian_data + i * hessian_length + i) += damp;
  }
  float *hessian_data_tmp = reinterpret_cast<float *>(malloc(hessian_length * hessian_length * sizeof(float)));
  MS_CHECK_TRUE_MSG(hessian_data_tmp != nullptr, RET_ERROR, "Malloc hessian data failed.");
  std::vector<int64_t> dims{hessian_length, hessian_length};
  if (quant::CalculateCholesky<float>(hessian_data, hessian_data_tmp, dims) != RET_OK) {
    MS_LOG(ERROR) << "Calculate Hessian matrix cholesky failed";
    free(hessian_data_tmp);
    return RET_ERROR;
  }
  if (quant::CalculateCholeskyInverse<float>(hessian_data_tmp, hessian_data, hessian_length) != RET_OK) {
    MS_LOG(ERROR) << "Calculate Hessian matrix cholesky inverse failed.";
    free(hessian_data_tmp);
    return RET_ERROR;
  }
  if (quant::CalculateCholesky<float>(hessian_data, hessian_inv_data, dims, true) != RET_OK) {
    MS_LOG(ERROR) << "Calculate Hessian matrix cholesky failed.";
    free(hessian_data_tmp);
    return RET_ERROR;
  }
  free(hessian_data_tmp);
  return RET_OK;
}

// Clone matrix, src[i1:i2, j1:j2] -> dest[r, c]
int Gptq::CloneMatrix(float *dest, int dst_rows, int dst_columns, const float *src, int src_rows, int src_columns,
                      int i1, int i2, int j1, int j2) {
  CHECK_NULL_RETURN(dest);
  CHECK_NULL_RETURN(src);
  MS_CHECK_TRUE_MSG(i1 >= 0 && i1 < src_rows, RET_ERROR, "Index i1 out-of-range.");
  MS_CHECK_TRUE_MSG(i2 >= 0 && i2 <= src_rows, RET_ERROR, "Index i2 out-of-range.");
  MS_CHECK_TRUE_MSG(j1 >= 0 && j1 < src_columns, RET_ERROR, "Index j1 out-of-range.");
  MS_CHECK_TRUE_MSG(j2 >= 0 && j2 <= src_columns, RET_ERROR, "Index j2 out-of-range.");
  int r = i2 - i1;
  int c = j2 - j1;
  MS_CHECK_TRUE_MSG(r >= 0 && r <= dst_rows, RET_ERROR, "Index (i2 - i1) out-of-range.");
  MS_CHECK_TRUE_MSG(c >= 0 && c <= dst_columns, RET_ERROR, "Index (j2 - j1) out-of-range.");
  for (int i = i1; i < i2; i++) {
    for (int j = j1; j < j2; j++) {
      *(dest + (i - i1) * c + (j - j1)) = *(src + i * src_columns + j);
    }
  }
  return RET_OK;
}

int Gptq::QuantizePerBlock(std::vector<float> *weight_data, std::vector<int> *quant_data, std::vector<float> *error,
                           std::vector<float> *loss, const std::vector<float> *hinv, int count) {
  CHECK_NULL_RETURN(weight_data);
  CHECK_NULL_RETURN(quant_data);
  CHECK_NULL_RETURN(error);
  CHECK_NULL_RETURN(loss);
  CHECK_NULL_RETURN(hinv);
  for (int i = 0; i < count; i++) {
    float d = hinv->at(i * count + i);
    // formula: Q1[:, i] = q
    for (int r = 0; r < rows_; r++) {
      float raw_data = weight_data->at(r * count + i);
      MS_CHECK_GT(static_cast<int>(quant_params_->size()), r, RET_ERROR);
      auto quant_param = quant_params_->at(r);
      auto data = QuantizeData<int8_t>(raw_data, &quant_param, quant_max_, quant_min_);
      quant_data->at(r * count + i) = data;
      float dequant_data = quant_param.scale * (data - quant_param.zeroPoint);
      // formula: err1 = (w - q) / d
      error->at(r * count + i) = (raw_data - dequant_data) / d;
      // formula: Losses1[:, i] = (w - q) ** 2 / d ** 2
      loss->at(r * count + i) = std::pow((raw_data - dequant_data), 2.0) / std::pow(d, 2.0);
    }
    // formula: W1[:,i:] -= Err1[:,i] * Hinv1[i, i:]
    for (int j = i; j < count; j++) {
      float hinv_data = hinv->at(i * count + j);
      for (int r = 0; r < rows_; r++) {
        weight_data->at(r * count + j) -= error->at(r * count + i) * hinv_data;
      }
    }
  }
  return RET_OK;
}

/**
 * 1 calculate inverse Hessian
 * 2 quantize per block
 * 3 calculate error
 * 4 update weights unquantized
 * */
bool Gptq::HasValidDimensions(int64_t weight_count) const {
  constexpr int64_t kMaxFloatCount = MAX_MALLOC_SIZE / static_cast<int64_t>(sizeof(float));
  return weight_count > 0 && weight_count <= kMaxFloatCount && rows_ > 0 && columns_ > 0 &&
         static_cast<int64_t>(rows_) * columns_ == weight_count && hessian_length_ == columns_ &&
         hessian_length_ <= kMaxFloatCount / hessian_length_;
}

void Gptq::ApplyBlockError(int start, int end, const std::vector<float> &error, const std::vector<float> &hinv) {
  const int count = end - start;
  for (int r = 0; r < rows_; ++r) {
    for (int c = end; c < columns_; ++c) {
      float delta = 0;
      for (int i = 0; i < count; ++i) {
        delta += error[r * count + i] * hinv[(start + i) * hessian_length_ + c];
      }
      weight_data_[r * columns_ + c] -= delta;
    }
  }
}

int Gptq::QuantizeBlock(int start, int end, const std::vector<float> &hinv, std::vector<float> *loss) {
  int count = end - start;

  const auto elements_num = static_cast<size_t>(rows_) * count;
  std::vector<float> local_weight_data(elements_num, 0);
  std::vector<int> local_quant_data(elements_num, 0);
  std::vector<float> local_error(elements_num, 0);
  std::vector<float> local_loss(elements_num, 0);
  std::vector<float> local_hinv(count * count, 0);
  if (CloneMatrix(local_weight_data.data(), rows_, count, weight_data_, rows_, columns_, 0, rows_, start, end) !=
      RET_OK) {
    MS_LOG(ERROR) << "Clone weight data failed.";
    return RET_ERROR;
  }
  if (CloneMatrix(local_hinv.data(), count, count, hinv.data(), hessian_length_, hessian_length_, start, end, start,
                  end) != RET_OK) {
    MS_LOG(ERROR) << "Clone hessian inv data failed.";
    return RET_ERROR;
  }
  if (QuantizePerBlock(&local_weight_data, &local_quant_data, &local_error, &local_loss, &local_hinv, count) !=
      RET_OK) {
    MS_LOG(ERROR) << "QuantizePerBlock failed.";
    return RET_ERROR;
  }

  // Update the quantized weights and loss.
  for (int i = start; i < end; i++) {
    for (int r = 0; r < rows_; r++) {
      // formula: Q[:, start:end] = Q1
      *(quant_data_ + r * columns_ + i) = local_quant_data[r * count + (i - start)];
      // formula: Losses[:, start:end] = Losses1 / 2
      (*loss)[r * columns_ + i] = local_loss[r * count + (i - start)] / 2;
    }
  }
  ApplyBlockError(start, end, local_error, hinv);
  return RET_OK;
}

int Gptq::DoQuantize() {
  CHECK_NULL_RETURN(weight_tensor_);
  const auto weight_count = weight_tensor_->ElementsNum();
  if (!HasValidDimensions(weight_count)) {
    MS_LOG(ERROR) << "Invalid GPTQ weight or Hessian dimensions.";
    return RET_ERROR;
  }
  if (Init() != RET_OK) {
    MS_LOG(ERROR) << "Initialize weight data failed.";
    return RET_ERROR;
  }
  std::vector<float> loss(static_cast<size_t>(weight_count), 0);
  const auto hessian_count = static_cast<size_t>(hessian_length_) * hessian_length_;
  std::vector<float> hinv(hessian_count, 0);
  if (CalculateHessianInv(hessian_data_, hinv.data(), hessian_length_, percdamp_) != RET_OK) {
    MS_LOG(ERROR) << "Calculate hessian inverse failed, tensor: " << weight_tensor_->tensor_name();
    return RET_ERROR;
  }
  for (int start = 0; start < columns_; start += block_size_) {
    const int end = MSMIN(start + block_size_, columns_);
    if (QuantizeBlock(start, end, hinv, &loss) != RET_OK) {
      return RET_ERROR;
    }
  }
  float loss_tmp = 0;
  for (int r = 0; r < rows_; r++) {
    for (int c = 0; c < columns_; c++) {
      loss_tmp += loss[r * columns_ + c];
    }
  }
  MS_LOG(WARNING) << weight_tensor_->tensor_name() << " gptq quant error: " << loss_tmp;
  return RET_OK;
}
}  // namespace mindspore::lite::quant
