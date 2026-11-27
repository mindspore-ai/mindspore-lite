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
#include "manifest/msl_package_reader.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

#include "include/securec.h"
namespace mslite_llm {

namespace {

uint32_t ReadU32(const uint8_t *p) {
  uint32_t v = 0;
  if (memcpy_s(&v, sizeof(v), p, sizeof(v)) != EOK) {
    return 0;
  }
  return v;
}

uint64_t ReadU64(const uint8_t *p) {
  uint64_t v = 0;
  if (memcpy_s(&v, sizeof(v), p, sizeof(v)) != EOK) {
    return 0;
  }
  return v;
}

// Decode a KV value of `type` from `raw`. Unknown types are rejected.
bool DecodeKv(const msl_format::KvType type, const uint8_t *raw, size_t len, MslKvValue *out) {
  switch (type) {
    case msl_format::kTypeBool:
      out->value.assign(raw, raw + len);
      return len == 1;
    case msl_format::kTypeUint32:
      if (len != msl_format::kU32Size) {
        return false;
      }
      out->value.assign(raw, raw + len);
      return true;
    case msl_format::kTypeUint64:
      if (len != msl_format::kU64Size) {
        return false;
      }
      out->value.assign(raw, raw + len);
      return true;
    case msl_format::kTypeFloat32:
      if (len != msl_format::kU32Size) {
        return false;
      }
      out->value.assign(raw, raw + len);
      return true;
    case msl_format::kTypeString:
      out->value.assign(raw, raw + len);
      return true;
    case msl_format::kTypeStringArray: {
      if (len < msl_format::kU32Size) {
        return false;
      }
      const uint32_t count = ReadU32(raw);
      size_t pos = msl_format::kU32Size;
      for (uint32_t i = 0; i < count; ++i) {
        if (pos + msl_format::kU32Size > len) {
          return false;
        }
        const uint32_t item_len = ReadU32(raw + pos);
        pos += msl_format::kU32Size;
        if (pos + item_len > len) {
          return false;
        }
        pos += item_len;
      }
      if (pos != len) {
        return false;
      }
      out->value.assign(raw, raw + len);
      return true;
    }
    default:
      return false;
  }
}

}  // namespace

MslPackageReader::~MslPackageReader() {
  if (mapped_ != nullptr) {
    ::munmap(mapped_, mapped_size_);
    mapped_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool MslPackageReader::Open(const std::string &path, std::string *error_message) {
  if (!MapFile(path, error_message)) {
    return false;
  }

  uint32_t count = 0;
  uint32_t resource_count = 0;
  uint32_t alignment = 0;
  if (!ParseHeader(path, &count, &resource_count, &alignment, error_message)) {
    return false;
  }

  // ── KV region: unknown keys are skipped, unknown types rejected ───────
  size_t pos = msl_format::kHeaderSize;
  if (!ParseKvRegion(count, &pos, error_message)) {
    return false;
  }

  // ── Resource table ─────────────────────────────────────────────────────
  return ParseResourceTable(resource_count, alignment, &pos, error_message);
}

bool MslPackageReader::MapFile(const std::string &path, std::string *error_message) {
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0) {
    if (error_message != nullptr) {
      *error_message = "cannot open .msl file: " + path;
    }
    return false;
  }

  struct stat st {};
  if (::fstat(fd_, &st) != 0 || st.st_size < static_cast<off_t>(msl_format::kHeaderSize)) {
    if (error_message != nullptr) {
      *error_message = "invalid .msl file (too small): " + path;
    }
    return false;
  }

  mapped_size_ = static_cast<size_t>(st.st_size);
  void *mapped = ::mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
  if (mapped == MAP_FAILED) {
    if (error_message != nullptr) {
      *error_message = "mmap .msl failed: " + path;
    }
    return false;
  }
  mapped_ = static_cast<uint8_t *>(mapped);
  return true;
}

bool MslPackageReader::ParseHeader(const std::string &path, uint32_t *kv_count, uint32_t *resource_count,
                                   uint32_t *alignment, std::string *error_message) {
  if (std::memcmp(mapped_, msl_format::kMagic, sizeof(msl_format::kMagic)) != 0) {
    if (error_message != nullptr) {
      *error_message = "bad .msl magic (expected .MSL): " + path;
    }
    return false;
  }
  const uint32_t version = ReadU32(mapped_ + msl_format::kHeaderVersionPos);
  if (version != msl_format::kVersion) {
    if (error_message != nullptr) {
      *error_message = "unsupported .msl version: " + std::to_string(version);
    }
    return false;
  }
  *kv_count = ReadU32(mapped_ + msl_format::kHeaderKvCountPos);
  *resource_count = ReadU32(mapped_ + msl_format::kHeaderResourceCountPos);
  *alignment = ReadU32(mapped_ + msl_format::kHeaderAlignmentPos);
  if (*alignment == 0) {
    if (error_message != nullptr) {
      *error_message = "invalid .msl alignment: 0";
    }
    return false;
  }
  return true;
}

bool MslPackageReader::ParseKvRegion(uint32_t count, size_t *pos, std::string *error_message) {
  kv_.clear();
  if (count > mapped_size_ / msl_format::kHeaderSize) {
    if (error_message != nullptr) {
      *error_message = "KV count exceeds file size";
    }
    return false;
  }
  kv_.reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    if (*pos + msl_format::kU32Size > mapped_size_) {
      if (error_message != nullptr) {
        *error_message = "KV region truncated at entry " + std::to_string(i);
      }
      return false;
    }
    const uint32_t key_len = ReadU32(mapped_ + *pos);
    *pos += msl_format::kU32Size;
    if (*pos + key_len + msl_format::kKvTypeAndValueLenSize > mapped_size_) {
      if (error_message != nullptr) {
        *error_message = "KV key truncated at entry " + std::to_string(i);
      }
      return false;
    }
    std::string key(reinterpret_cast<const char *>(mapped_ + *pos), key_len);
    *pos += key_len;
    const uint32_t type = ReadU32(mapped_ + *pos);
    const uint32_t value_len = ReadU32(mapped_ + *pos + msl_format::kU32Size);
    *pos += msl_format::kKvTypeAndValueLenSize;
    if (*pos + value_len > mapped_size_) {
      if (error_message != nullptr) {
        *error_message = "KV value truncated for key \"" + key + "\"";
      }
      return false;
    }
    MslKvValue kv_item;
    kv_item.key = std::move(key);
    kv_item.type = type;
    if (!DecodeKv(static_cast<msl_format::KvType>(type), mapped_ + *pos, value_len, &kv_item)) {
      if (error_message != nullptr) {
        *error_message =
          "unknown or malformed KV value type " + std::to_string(type) + " for key \"" + kv_item.key + "\"";
      }
      return false;
    }
    kv_.push_back(std::move(kv_item));
    *pos += value_len;
  }
  return true;
}

bool MslPackageReader::ParseResourceTable(uint32_t resource_count, uint32_t alignment, size_t *pos,
                                          std::string *error_message) {
  entries_.clear();
  if (resource_count > mapped_size_ / msl_format::kEntrySize) {
    if (error_message != nullptr) {
      *error_message = "resource count exceeds file size";
    }
    return false;
  }
  entries_.reserve(resource_count);
  for (uint32_t i = 0; i < resource_count; ++i) {
    if (*pos + msl_format::kEntrySize > mapped_size_) {
      if (error_message != nullptr) {
        *error_message = "resource table overflow";
      }
      return false;
    }
    const uint8_t *raw = mapped_ + *pos;

    MslEntry entry;
    size_t name_len = 0;
    while (name_len < msl_format::kNameSize && raw[name_len] != '\0') {
      ++name_len;
    }
    entry.name.assign(reinterpret_cast<const char *>(raw), name_len);
    entry.offset = ReadU64(raw + msl_format::kEntryOffsetPos);
    entry.size = ReadU64(raw + msl_format::kEntrySizePos);
    entry.access = ReadU32(raw + msl_format::kEntryAccessPos);

    if (!ValidateResourceEntry(entry, alignment, i, error_message)) {
      return false;
    }
    entries_.push_back(std::move(entry));
    *pos += msl_format::kEntrySize;
  }
  return true;
}

// Per-entry field checks: non-empty name, known access mode, payload aligned
// to the header alignment and inside the mapping.
bool MslPackageReader::ValidateResourceEntry(const MslEntry &entry, uint32_t alignment, uint32_t index,
                                             std::string *error_message) {
  if (entry.name.empty()) {
    if (error_message != nullptr) {
      *error_message = "empty resource name at index " + std::to_string(index);
    }
    return false;
  }
  if (entry.access != msl_format::kAccessMmap && entry.access != msl_format::kAccessRead) {
    if (error_message != nullptr) {
      *error_message = "invalid access mode " + std::to_string(entry.access) + " for " + entry.name;
    }
    return false;
  }
  if (entry.offset % alignment != 0) {
    if (error_message != nullptr) {
      *error_message = "resource payload not aligned (" + std::to_string(entry.offset) + " % " +
                       std::to_string(alignment) + "): " + entry.name;
    }
    return false;
  }
  if (entry.offset > mapped_size_ || entry.size > mapped_size_ - entry.offset) {
    if (error_message != nullptr) {
      *error_message = "resource range overflow: " + entry.name;
    }
    return false;
  }
  return true;
}

const MslEntry *MslPackageReader::Lookup(const std::string &name) const {
  auto it = std::find_if(entries_.begin(), entries_.end(), [&name](const auto &entry) { return entry.name == name; });
  return it == entries_.end() ? nullptr : &*it;
}

bool MslPackageReader::Read(const std::string &name, std::vector<uint8_t> *out) const {
  if (out == nullptr || mapped_ == nullptr) {
    return false;
  }
  const MslEntry *entry = Lookup(name);
  if (entry == nullptr) {
    return false;
  }
  out->assign(mapped_ + entry->offset, mapped_ + entry->offset + entry->size);
  return true;
}

bool MslPackageReader::Mmap(const std::string &name, const uint8_t **data, size_t *size) const {
  if (data == nullptr || size == nullptr || mapped_ == nullptr) {
    return false;
  }
  const MslEntry *entry = Lookup(name);
  if (entry == nullptr) {
    return false;
  }
  *data = mapped_ + entry->offset;
  *size = entry->size;
  return true;
}

bool MslPackageReader::Reclaim(const std::string &name) const {
  if (mapped_ == nullptr) {
    return false;
  }
  const MslEntry *entry = Lookup(name);
  if (entry == nullptr || entry->size == 0) {
    return entry != nullptr;
  }
  const int64_t page_size = static_cast<int64_t>(::sysconf(_SC_PAGESIZE));
  if (page_size <= 0 || entry->offset % static_cast<uint64_t>(page_size) != 0) {
    return false;
  }
  return ::madvise(mapped_ + entry->offset, entry->size, MADV_DONTNEED) == 0;
}

bool MslPackageReader::Reclaim(const std::string &name, size_t offset, size_t size) const {
  const MslEntry *entry = Lookup(name);
  if (mapped_ == nullptr || entry == nullptr || offset > entry->size || size > entry->size - offset) {
    return false;
  }
  const int64_t page_size = static_cast<int64_t>(::sysconf(_SC_PAGESIZE));
  if (page_size <= 0) {
    return false;
  }
  const uint64_t begin = entry->offset + offset;
  const uint64_t end = begin + size;
  const uint64_t first_page = begin / page_size + (begin % page_size != 0);
  const uint64_t last_page = end / page_size;
  if (first_page >= last_page) {
    return true;
  }
  return ::madvise(mapped_ + first_page * page_size, (last_page - first_page) * page_size, MADV_DONTNEED) == 0;
}

// ─── KV typed getters ─────────────────────────────────────────────────────

const MslKvValue *FindKv(const MslPackageReader *reader, const std::string &key) {
  const auto &kvs = reader->kv();
  auto it = std::find_if(kvs.begin(), kvs.end(), [&key](const auto &kv) { return kv.key == key; });
  return it == kvs.end() ? nullptr : &*it;
}

bool MslPackageReader::GetKvString(const std::string &key, std::string *out) const {
  if (out == nullptr) {
    return false;
  }
  const MslKvValue *kv_item = FindKv(this, key);
  if (kv_item == nullptr || kv_item->type != msl_format::kTypeString) {
    return false;
  }
  out->assign(reinterpret_cast<const char *>(kv_item->value.data()), kv_item->value.size());
  return true;
}

bool MslPackageReader::GetKvUint32(const std::string &key, uint32_t *out) const {
  if (out == nullptr) {
    return false;
  }
  const MslKvValue *kv_item = FindKv(this, key);
  if (kv_item == nullptr || kv_item->type != msl_format::kTypeUint32 || kv_item->value.size() != sizeof(uint32_t)) {
    return false;
  }
  *out = ReadU32(kv_item->value.data());
  return true;
}

bool MslPackageReader::GetKvUint64(const std::string &key, uint64_t *out) const {
  if (out == nullptr) {
    return false;
  }
  const MslKvValue *kv_item = FindKv(this, key);
  if (kv_item == nullptr || kv_item->type != msl_format::kTypeUint64 || kv_item->value.size() != sizeof(uint64_t)) {
    return false;
  }
  *out = ReadU64(kv_item->value.data());
  return true;
}

bool MslPackageReader::GetKvFloat32(const std::string &key, float *out) const {
  if (out == nullptr) {
    return false;
  }
  const MslKvValue *kv_item = FindKv(this, key);
  if (kv_item == nullptr || kv_item->type != msl_format::kTypeFloat32 || kv_item->value.size() != sizeof(float)) {
    return false;
  }
  if (memcpy_s(out, sizeof(float), kv_item->value.data(), sizeof(float)) != EOK) {
    return false;
  }
  return true;
}

bool MslPackageReader::GetKvBool(const std::string &key, bool *out) const {
  if (out == nullptr) {
    return false;
  }
  const MslKvValue *kv_item = FindKv(this, key);
  if (kv_item == nullptr || kv_item->type != msl_format::kTypeBool || kv_item->value.size() != 1) {
    return false;
  }
  *out = (kv_item->value[0] != 0);
  return true;
}

bool MslPackageReader::GetKvStringArray(const std::string &key, std::vector<std::string> *out) const {
  if (out == nullptr) {
    return false;
  }
  const MslKvValue *kv_item = FindKv(this, key);
  if (kv_item == nullptr || kv_item->type != msl_format::kTypeStringArray) {
    return false;
  }
  const uint8_t *raw = kv_item->value.data();
  const size_t len = kv_item->value.size();
  const uint32_t count = ReadU32(raw);
  size_t pos = msl_format::kU32Size;
  out->clear();
  out->reserve(count);
  for (uint32_t i = 0; i < count; ++i) {
    if (pos + msl_format::kU32Size > len) {
      return false;
    }
    const uint32_t item_len = ReadU32(raw + pos);
    pos += msl_format::kU32Size;
    if (pos + item_len > len) {
      return false;
    }
    out->push_back(std::string(reinterpret_cast<const char *>(raw + pos), item_len));
    pos += item_len;
  }
  return true;
}

}  // namespace mslite_llm
