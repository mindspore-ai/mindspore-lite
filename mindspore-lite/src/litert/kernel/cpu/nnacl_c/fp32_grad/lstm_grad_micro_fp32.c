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

#include "nnacl_c/fp32_grad/lstm_grad_micro_fp32.h"
#include <string.h>
#include "nnacl_c/errorcode.h"
#include "nnacl_c/fp32/activation_fp32.h"
#include "nnacl_c/fp32/add_fp32.h"
#include "nnacl_c/fp32/mul_fp32.h"
#include "nnacl_c/fp32_grad/gemm.h"

static const int kMicroLstmNumGates = 4;

// Workspace floats needed by the two recompute gemms, both writing a
// [batch, 4H] gate block with ldc = 4H (beta=1 on the second one, so the
// incremental output panel is included via the stride argument).
static int MicroLstmRecomputeGemmWorkspace(int batch, int input_size, int hidden_size) {
  const int gate_size = kMicroLstmNumGates * hidden_size;
  const int lhs = MatSizeTotal(batch, gate_size, input_size, gate_size);
  const int rhs = MatSizeTotal(batch, gate_size, hidden_size, gate_size);
  return (lhs > rhs) ? lhs : rhs;
}

int LstmBackwardWorkspaceFloats(int seq_len, int batch, int input_size, int hidden_size) {
  if (seq_len <= 0 || batch <= 0 || input_size <= 0 || hidden_size <= 0) {
    return 0;
  }
  // Guard the signed intermediate products used by MatSizeTotal and GetRunWorkspaceSize.
  int64_t width = (int64_t)batch + input_size + hidden_size + 32;
  if (width > INT_MAX || width * width > INT_MAX / 16 ||
      (int64_t)batch * seq_len > INT_MAX / ((int64_t)input_size + 6LL * hidden_size)) {
    return 0;
  }
  LstmGradParameter param;
  (void)memset(&param, 0, sizeof(param));
  param.seq_len_ = seq_len;
  param.batch_ = batch;
  param.input_size_ = input_size;
  param.hidden_size_ = hidden_size;
  const int step_state = batch * hidden_size;
  size_t total = (size_t)kMicroLstmNumGates + 2;  // h,c,i,o,f,g
  total = total * (size_t)seq_len * step_state;
  total += (size_t)seq_len * batch * input_size;  // dX sink
  total += (size_t)2 * step_state;                // running dH/dC
  total += (size_t)MicroLstmRecomputeGemmWorkspace(batch, input_size, hidden_size);
  total += (size_t)batch * kMicroLstmNumGates * hidden_size;  // gate pre-activation
  total += (size_t)GetRunWorkspaceSize(&param);               // input-step scratch (hosts dA)
  return total > INT_MAX / sizeof(float) ? 0 : (int)total;
}

static void MicroLstmActivateRow(const float *gate_row, int hidden, float *saved_i, float *saved_o, float *saved_f,
                                 float *saved_g) {
  (void)Sigmoid(gate_row, hidden, saved_i);
  (void)Sigmoid(gate_row + hidden, hidden, saved_o);
  (void)Sigmoid(gate_row + 2 * hidden, hidden, saved_f);
  (void)Tanh(gate_row + 3 * hidden, hidden, saved_g);
}

// Accumulates dW_i/dW_h/dB for one step. dA holds the IOFG gate gradients as
// four consecutive [batch, hidden] blocks (the layout LstmGradDoInputStep
// leaves in its scratch temps). This is deliberately a plain accumulation
// loop instead of LstmGradDoWeightStep: the legacy weight step drives
// GemmMatmul through its transposed-A (ta=1) packing path, which stalls on
// the RISCV libnnacl build for odd hidden sizes (observed with H=5), and
// batch is small enough that the direct loop is also the cheaper form.
static void MicroLstmWeightStep(const float *x_t, const float *prev_hidden, const float *dA, float *dw_i, float *dw_h,
                                float *db, int batch, int input_size, int hidden) {
  if (dw_i == NULL && dw_h == NULL && db == NULL) {
    return;
  }
  const int step_state = batch * hidden;
  for (int g = 0; g < kMicroLstmNumGates; ++g) {
    const float *da_g = dA + (size_t)g * step_state;
    float *dwi_g = (dw_i != NULL) ? dw_i + (size_t)g * hidden * input_size : NULL;
    float *dwh_g = (dw_h != NULL) ? dw_h + (size_t)g * hidden * hidden : NULL;
    float *dbg_g = (db != NULL) ? db + g * hidden : NULL;
    for (int b = 0; b < batch; ++b) {
      const float *da_row = da_g + (size_t)b * hidden;
      const float *x_row = x_t + (size_t)b * input_size;
      const float *h_row = prev_hidden + (size_t)b * hidden;
      for (int h = 0; h < hidden; ++h) {
        const float da = da_row[h];
        if (dwi_g != NULL) {
          float *dwi_row = dwi_g + (size_t)h * input_size;
          for (int i = 0; i < input_size; ++i) {
            dwi_row[i] += da * x_row[i];
          }
        }
        if (dwh_g != NULL) {
          float *dwh_row = dwh_g + (size_t)h * hidden;
          for (int j = 0; j < hidden; ++j) {
            dwh_row[j] += da * h_row[j];
          }
        }
        if (dbg_g != NULL) {
          dbg_g[h] += da;
        }
      }
    }
  }
}

static int ValidateLstmWorkspace(const LstmGradParameter *lstm_param, const float *workspace, size_t workspace_floats) {
  if (lstm_param == NULL || workspace == NULL) {
    return NNACL_ERR;
  }
  const int required_workspace = LstmBackwardWorkspaceFloats(lstm_param->seq_len_, lstm_param->batch_,
                                                             lstm_param->input_size_, lstm_param->hidden_size_);
  if (required_workspace <= 0 || workspace_floats < (size_t)required_workspace) {
    return NNACL_ERR;
  }
  return NNACL_OK;
}

static int ValidateLstmInputs(const float *x, const float *w_i, const float *w_h, const float *init_h,
                              const float *init_c) {
  return x != NULL && w_i != NULL && w_h != NULL && init_h != NULL && init_c != NULL;
}

int LstmBackwardFp32(const float *x, const float *w_i, const float *w_h, const float *bias, const float *init_h,
                     const float *init_c, const float *dy, const float *dh, const float *dc, float *dx, float *dw_i,
                     float *dw_h, float *db, float *workspace, size_t workspace_floats,
                     const LstmGradParameter *lstm_param) {
  if (!ValidateLstmInputs(x, w_i, w_h, init_h, init_c) ||
      ValidateLstmWorkspace(lstm_param, workspace, workspace_floats) != NNACL_OK) {
    return NNACL_ERR;
  }
  const int seq_len = lstm_param->seq_len_;
  const int batch = lstm_param->batch_;
  const int input_size = lstm_param->input_size_;
  const int hidden = lstm_param->hidden_size_;
  const int gate_size = kMicroLstmNumGates * hidden;
  const int step_state = batch * hidden;
  const int total_state = seq_len * step_state;

  float *saved_h = workspace;
  float *saved_c = saved_h + total_state;
  float *saved_i = saved_c + total_state;
  float *saved_o = saved_i + total_state;
  float *saved_f = saved_o + total_state;
  float *saved_g = saved_f + total_state;
  float *dx_sink = saved_g + total_state;
  float *dh_run = dx_sink + seq_len * batch * input_size;
  float *dc_run = dh_run + step_state;
  float *recompute_ws = dc_run + step_state;
  float *gate_raw = recompute_ws + MicroLstmRecomputeGemmWorkspace(batch, input_size, hidden);
  float *input_step_ws = gate_raw + batch * gate_size;

  LstmGradParameter step_param = *lstm_param;
  step_param.bidirectional_ = false;
  step_param.output_step_ = step_state;
  step_param.has_bias_ = db != NULL;

  // Forward recompute from the retained inputs; saved activations follow the
  // legacy intermediate order h, c, i, o, f, g (each [T, B, H]).
  for (int t = 0; t < seq_len; ++t) {
    const float *xt = x + (size_t)t * batch * input_size;
    const float *hp = (t == 0) ? init_h : saved_h + (size_t)(t - 1) * step_state;
    // gate_raw = xt * w_i^T + hp * w_h^T (+ bias halves)
    (void)GemmMatmul(0, 1, batch, gate_size, input_size, 1.0f, xt, input_size, w_i, input_size, 0.0f, gate_raw,
                     gate_size, recompute_ws);
    (void)GemmMatmul(0, 1, batch, gate_size, hidden, 1.0f, hp, hidden, w_h, hidden, 1.0f, gate_raw, gate_size,
                     recompute_ws);
    if (bias != NULL) {
      for (int b = 0; b < batch; ++b) {
        float *row = gate_raw + (size_t)b * gate_size;
        for (int j = 0; j < gate_size; ++j) {
          row[j] += bias[j] + bias[gate_size + j];
        }
      }
    }
    for (int b = 0; b < batch; ++b) {
      MicroLstmActivateRow(gate_raw + (size_t)b * gate_size, hidden, saved_i + (size_t)t * step_state + b * hidden,
                           saved_o + (size_t)t * step_state + b * hidden, saved_f + (size_t)t * step_state + b * hidden,
                           saved_g + (size_t)t * step_state + b * hidden);
    }
    float *ct = saved_c + (size_t)t * step_state;
    const float *prev_cell = (t == 0) ? init_c : saved_c + (size_t)(t - 1) * step_state;
    float *temp_mul = gate_raw;  // gate_raw is reusable after activation
    float *temp_add = gate_raw + step_state;
    (void)ElementMul(saved_f + (size_t)t * step_state, prev_cell, temp_mul, step_state);
    (void)ElementMul(saved_i + (size_t)t * step_state, saved_g + (size_t)t * step_state, temp_add, step_state);
    (void)ElementAdd(temp_mul, temp_add, ct, step_state);
    (void)Tanh(ct, step_state, temp_mul);
    (void)ElementMul(saved_o + (size_t)t * step_state, temp_mul, saved_h + (size_t)t * step_state, step_state);
  }

  memset(dh_run, 0, (size_t)step_state * sizeof(float));
  memset(dc_run, 0, (size_t)step_state * sizeof(float));
  if (dh != NULL) {
    memcpy(dh_run, dh, (size_t)step_state * sizeof(float));
  }
  if (dc != NULL) {
    memcpy(dc_run, dc, (size_t)step_state * sizeof(float));
  }
  float *dx_target = (dx != NULL) ? dx : dx_sink;
  memset(dx_target, 0, (size_t)seq_len * batch * input_size * sizeof(float));

  // Backward recurrence. LstmGradDoInputStep accumulates dY into dH in place,
  // recomputes dH/dC for the previous step and leaves the IOFG gate gradients
  // dA inside step_ws; the weight step consumes them immediately. When the y
  // output is off the loss path dy is NULL and a zero block feeds the step.
  float *dy_zero = NULL;
  if (dy == NULL) {
    dy_zero = gate_raw;  // gate_raw is dead after the recompute pass
    memset(dy_zero, 0, (size_t)step_state * sizeof(float));
  }
  for (int t = seq_len - 1; t >= 0; --t) {
    float *dA = NULL;
    const float *prev_cell = (t == 0) ? init_c : saved_c + (size_t)(t - 1) * step_state;
    const float *prev_hidden = (t == 0) ? init_h : saved_h + (size_t)(t - 1) * step_state;
    const float *dy_step = (dy != NULL) ? dy + (size_t)t * step_state : dy_zero;
    LstmGradDoInputStep(saved_o + (size_t)t * step_state, saved_c + (size_t)t * step_state, (float *)prev_cell,
                        saved_g + (size_t)t * step_state, saved_i + (size_t)t * step_state,
                        saved_f + (size_t)t * step_state, (float *)dy_step, dc_run, dh_run, &dA,
                        dx_target + (size_t)t * batch * input_size, (float *)w_i, (float *)w_h, input_step_ws,
                        &step_param);
    MicroLstmWeightStep(x + (size_t)t * batch * input_size, prev_hidden, dA, dw_i, dw_h, db, batch, input_size, hidden);
  }
  if (db != NULL) {
    // The bias tensor packs [input bias, state bias]; both halves enter the
    // same gate pre-activation, so both receive the summed dA gradient.
    memcpy(db + gate_size, db, (size_t)gate_size * sizeof(float));
  }
  return NNACL_OK;
}
