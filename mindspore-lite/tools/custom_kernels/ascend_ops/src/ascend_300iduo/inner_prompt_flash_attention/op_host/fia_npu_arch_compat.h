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

/*!
 * \file fia_npu_arch_compat.h
 * \brief CANN 8.x/9.x NpuArch compatibility shim.
 *
 * Two independent facts are gated separately, because they do not share a
 * release cadence:
 *   - the global enum class NpuArch, supplied by platform/soc_spec.h;
 *   - the PlatformAscendC::GetCurNpuArch() accessor.
 * On 9.x both exist; on 8.3 (e.g. 8.3.RC2) neither does. The enum is gated on
 * the header's presence; the accessor is detected directly on the type (not
 * inferred from the header), so a toolkit that ships soc_spec.h without the
 * accessor still compiles and falls back to the SocVersion mapping. The
 * numeric NpuArch values match the platform_config/*.ini keys (Ascend310P3 ->
 * NpuArch=2002).
 */

#ifndef FIA_NPU_ARCH_COMPAT_H
#define FIA_NPU_ARCH_COMPAT_H

#include <tiling/platform/platform_ascendc.h>

#include <cstdint>
#include <type_traits>

#if defined(__has_include)
#if __has_include("platform/soc_spec.h")
#include "platform/soc_spec.h"
#endif
#endif

// Build with -DFIA_HAS_GET_CUR_NPU_ARCH=0 to force the SocVersion mapping even
// where the accessor is available.

namespace optiling {

// Fallback when platform/soc_spec.h is not available (CANN 8.x).
#if !defined(__SOC_SPEC_H__)
enum class NpuArch : uint32_t {
  DAV_1001 = 1001,
  DAV_1002 = 1002,
  DAV_1003 = 1003,
  DAV_1004 = 1004,
  DAV_1999 = 1999,
  DAV_2002 = 2002,
  DAV_2003 = 2003,
  DAV_2004 = 2004,
  DAV_2006 = 2006,
  DAV_2102 = 2102,
  DAV_2103 = 2103,
  DAV_2104 = 2104,
  DAV_2201 = 2201,
  DAV_3002 = 3002,
  DAV_3003 = 3003,
  DAV_3004 = 3004,
  DAV_3102 = 3102,
  DAV_3103 = 3103,
  DAV_3113 = 3113,
  DAV_3502 = 3502,
  DAV_3505 = 3505,
  DAV_3510 = 3510,
  DAV_3801 = 3801,
  DAV_5101 = 5101,
  DAV_5102 = 5102,
  DAV_5161 = 5161,
  DAV_9201 = 9201,
  DAV_9202 = 9202,
  DAV_9301 = 9301,
  DAV_RESV = 0xFFFF
};
#endif

// Detects PlatformAscendC::GetCurNpuArch() itself rather than inferring it
// from soc_spec.h, since the two symbols are not guaranteed to land together.
template <typename T>
auto HasGetCurNpuArchTest(int) -> decltype(static_cast<void>(&T::GetCurNpuArch), std::true_type{});
template <typename T>
std::false_type HasGetCurNpuArchTest(...);

inline int32_t GetNpuArchFromSocVersion(const platform_ascendc::PlatformAscendC &platform) {
  switch (platform.GetSocVersion()) {
    case platform_ascendc::SocVersion::ASCEND310P:
      return static_cast<int32_t>(NpuArch::DAV_2002);
    case platform_ascendc::SocVersion::ASCEND910B:
    case platform_ascendc::SocVersion::ASCEND910_93:
      return static_cast<int32_t>(NpuArch::DAV_2201);
    case platform_ascendc::SocVersion::ASCEND310B:
      return static_cast<int32_t>(NpuArch::DAV_3002);
    default:
      return static_cast<int32_t>(NpuArch::DAV_RESV);
  }
}

template <typename T>
inline int32_t GetCurNpuArchDispatch(const T &platform, std::true_type) {
  return static_cast<int32_t>(platform.GetCurNpuArch());
}

template <typename T>
inline int32_t GetCurNpuArchDispatch(const T &platform, std::false_type) {
  return GetNpuArchFromSocVersion(platform);
}

inline int32_t GetCurNpuArchCompat(const platform_ascendc::PlatformAscendC &platform) {
#ifdef FIA_HAS_GET_CUR_NPU_ARCH
  constexpr bool hasArchApi =
    (FIA_HAS_GET_CUR_NPU_ARCH != 0) && decltype(HasGetCurNpuArchTest<platform_ascendc::PlatformAscendC>(0))::value;
#else
  constexpr bool hasArchApi = decltype(HasGetCurNpuArchTest<platform_ascendc::PlatformAscendC>(0))::value;
#endif
  return GetCurNpuArchDispatch(platform, std::integral_constant<bool, hasArchApi>{});
}

}  // namespace optiling

#endif  // FIA_NPU_ARCH_COMPAT_H
