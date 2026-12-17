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

#ifndef MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_HASHTABLE_LOOKUP_H_
#define MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_HASHTABLE_LOOKUP_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>
#include "src/common/string_utils.h"
#include "src/litert/kernel/dsp/dsp_kernel.h"

namespace mindspore::kernel {

// HashtableLookup: in[0]=lookup keys (int32), in[1]=sorted key table (int32),
// in[2]=values string tensor (one string per key); out[0]=matched strings,
// out[1]=uint8 hit flags. The device walks a table of device pointers to the
// value strings rather than the Lite string-tensor layout, so the host stages
// the strings in device memory and translates the returned pointers back.
class HashtableLookupDSPKernel : public DSPKernel {
 public:
  HashtableLookupDSPKernel(OpParameter *parameter, const std::vector<lite::Tensor *> &inputs,
                           const std::vector<lite::Tensor *> &outputs, const lite::InnerContext *ctx)
      : DSPKernel(parameter, inputs, outputs, ctx) {}
  ~HashtableLookupDSPKernel() override;

  int Prepare() override;
  int CheckSpecs() override;
  int Run() override;

 protected:
  struct Staging {
    std::vector<lite::StringPack> values;
    std::vector<size_t> offsets;
    // Device pointer of each non-empty value string -> its index in values.
    std::unordered_map<uint64_t, size_t> by_pointer;
    size_t bytes{0};
  };

  // Run-time guards for invariants Run() directly indexes/dereferences; CheckSpecs may be skipped for dynamic shape.
  int CheckRunPreconditions();
  int CheckContract(bool require_data);
  int CheckOperands(bool require_data) const;
  int CheckDtypes() const;
  int CheckElementCounts() const;
  int CheckKeysSorted() const;
  int PrepareStaging(Staging *staging);
  int InvokeDevice();
  int CollectOutput(const Staging &staging);
  int EnsureBuffers(size_t string_bytes, size_t num_keys, size_t input_len);
  int EnsureBuffer(void **buffer, size_t *capacity, size_t required);
  int StageValues(const std::vector<lite::StringPack> &sources, Staging *staging) const;
  void FreeBuffers();

 private:
  std::shared_ptr<lite::dsp::DSPAllocator> allocator_{nullptr};
  // Device staging buffers; the host virtual address maps the same device memory.
  void *string_buffer_{nullptr};
  size_t string_buffer_size_{0};
  void *value_table_buffer_{nullptr};
  size_t value_table_size_{0};
  void *out_table_buffer_{nullptr};
  size_t out_table_size_{0};
};
}  // namespace mindspore::kernel

#endif  // MINDSPORE_LITE_SRC_RUNTIME_KERNEL_DSP_KERNEL_HASHTABLE_LOOKUP_H_
