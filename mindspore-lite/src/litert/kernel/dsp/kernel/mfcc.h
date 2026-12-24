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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_MFCC_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_MFCC_H_

#include <cstdint>
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {
// MFCC computes Mel-frequency cepstral coefficients from a time-domain waveform: in[0] carries the
// waveform, out[0] holds [num_frames, n_mfcc] with
//   num_frames = (input_len + 2*pad - n_fft) / hop_length + 1 (pad == 0 here).
// MfccParameter only carries dct_coeff_num_ (the coefficient count, n_mfcc); every other device setting
// is a fixed 16 kHz speech-style profile (512-point STFT, 160-sample hop, 40 mel channels). The graph
// settles the output shape through infer; this kernel checks the settled shape against the frame count
// that profile produces.
class MfccDSPKernel : public DSPKernel {
 public:
  using DSPKernel::DSPKernel;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 private:
  int CheckOperands() const;
  int CheckShapeContract();

  int64_t input_len_{0};
  int64_t num_frames_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_MFCC_H_
