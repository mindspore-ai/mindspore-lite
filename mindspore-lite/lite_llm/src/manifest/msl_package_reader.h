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
#ifndef MSLLM_MSL_PACKAGE_READER_H
#define MSLLM_MSL_PACKAGE_READER_H

#include <cstdint>
#include <string>
#include <vector>

#include "../llm_types_internal.h"
#include "manifest/msl_format.h"

namespace mslite_llm {

/// One entry in a single-file .msl container.
struct MslEntry {
  std::string name;     // relative path, e.g. "npu_offline/x.omc"
  uint64_t offset = 0;  // byte offset into the data region
  uint64_t size = 0;    // byte length
  uint32_t access = 1;  // 0 = mmap, 1 = read
};

/// One metadata key in the KV region (raw value bytes + type tag).
struct MslKvValue {
  std::string key;
  uint32_t type = 0;
  std::vector<uint8_t> value;
};

/// Read a single-file .msl container:
/// ``.MSL header(24B) + KV region + MslResourceEntry[N](88B) + data``.
///
/// Open maps the file; Mmap returns a pointer valid until destruction.
/// OpenForRead instead uses checked positional reads on the opened file.
/// Unknown KV value types and unknown container versions are rejected.
class MslPackageReader {
 public:
  MslPackageReader() = default;
  ~MslPackageReader();
  MslPackageReader(const MslPackageReader &) = delete;
  MslPackageReader &operator=(const MslPackageReader &) = delete;

  bool Open(const std::string &path, std::string *error_message = nullptr);
  bool OpenForRead(const std::string &path, std::string *error_message = nullptr);
  /// Read an entire resource from the opened file, distinguishing short reads
  /// (MODEL_LOAD) from I/O failures (IO).
  MSLlmStatus ReadEntry(const std::string &name, std::vector<uint8_t> *out, std::string *error_message = nullptr) const;
  /// Read a byte range of a resource into ``buf`` (access=1 semantics), for
  /// streaming a resource too large to stage whole. ``offset``/``size`` must
  /// lie within the entry: an out-of-range read reports MODEL_LOAD, while an
  /// I/O failure reports IO.
  MSLlmStatus ReadEntryRange(const std::string &name, size_t offset, size_t size, void *buf,
                             std::string *error_message = nullptr) const;
  MSLlmStatus OpenStatus() const { return open_status_; }
  bool IsOpen() const { return fd_ >= 0 && open_status_ == MSLLM_SUCCESS; }

  const MslEntry *Lookup(const std::string &name) const;

  /// Copy an entry's bytes into ``out`` (access=1 semantics). Returns false on
  /// miss.
  bool Read(const std::string &name, std::vector<uint8_t> *out) const;

  /// Point at an entry's bytes inside the mapping (access=0 semantics). Returns
  /// false on miss.
  bool Mmap(const std::string &name, const uint8_t **data, size_t *size) const;

  /// Discard the caller's resident pages for an entry that has been fully
  /// consumed. The entry remains addressable and pages fault back in on a later
  /// access.
  bool Reclaim(const std::string &name) const;

  /// Discard only complete pages within a consumed byte range of an entry.
  /// Boundary pages shared with bytes outside the range remain resident.
  bool Reclaim(const std::string &name, size_t offset, size_t size) const;

  size_t entry_count() const { return entries_.size(); }

  /// Read-only access to the entry table (msl package content listing).
  const std::vector<MslEntry> &entries() const { return entries_; }

  // ── KV metadata ───────────────────────────────────────────────────────
  size_t kv_count() const { return kv_.size(); }
  const std::vector<MslKvValue> &kv() const { return kv_; }

  /// Typed KV getters; return false when the key is absent or the stored
  /// type does not match.  Unknown keys are simply absent (skipped).
  bool GetKvString(const std::string &key, std::string *out) const;
  bool GetKvFloat32(const std::string &key, float *out) const;
  bool GetKvUint32(const std::string &key, uint32_t *out) const;
  bool GetKvUint64(const std::string &key, uint64_t *out) const;
  bool GetKvBool(const std::string &key, bool *out) const;
  bool GetKvStringArray(const std::string &key, std::vector<std::string> *out) const;

  uint32_t container_version() const { return container_version_; }

 private:
  // Open() pipeline stages, in call order: map the file, validate the fixed
  // header, walk the KV region, then the resource table. Each stage reports
  // its own error message and advances the shared byte cursor via *pos.
  bool OpenImpl(const std::string &path, bool map_file, std::string *error_message);
  MSLlmStatus ReadBytes(size_t offset, void *data, size_t size) const;
  bool MapFile(const std::string &path, bool map_file, std::string *error_message);
  bool ParseHeader(const std::string &path, uint32_t *kv_entry_count, uint32_t *resource_count, uint32_t *alignment,
                   std::string *error_message);
  bool ParseKvRegion(uint32_t count, size_t *pos, std::string *error_message);
  bool ParseResourceTable(uint32_t resource_count, uint32_t alignment, size_t *pos, std::string *error_message);
  bool ValidateResourceEntry(const MslEntry &entry, uint32_t alignment, uint32_t index, std::string *error_message);

  MSLlmStatus open_status_ = MSLLM_SUCCESS;
  int fd_ = -1;
  uint8_t *mapped_ = nullptr;  // nullptr == not mapped
  size_t mapped_size_ = 0;
  uint32_t container_version_ = 0;
  std::vector<MslEntry> entries_;
  std::vector<MslKvValue> kv_;
};

}  // namespace mslite_llm

#endif  // MSLLM_MSL_PACKAGE_READER_H
