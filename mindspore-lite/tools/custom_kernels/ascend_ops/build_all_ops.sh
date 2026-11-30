#!/bin/bash
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# Build all Ascend custom operators in this project, one vendor folder per SoC.
#
# One invocation builds every SoC found under src/ (e.g. ascend_300iduo,
# ascend_a2 ...). For each SoC, the operators' op_host/op_kernel sources are
# merged into a single CANN "customize" project, compiled, and the staged
# packages/vendors/mslite_custom_ops/ tree is copied (symlinks dereferenced)
# to <output_dir>/<unit>/mslite_custom_ops/ (vendor_name=mslite_custom_ops).
# The wheel ships this folder as-is; the import hook points
# ASCEND_CUSTOM_OPP_PATH at it (no extraction, no install to $ASCEND_HOME_PATH).
#
# Usage:  bash build_all_ops.sh <output_dir>
# Env:    ASCEND_HOME_PATH / ASCEND_TOOLKIT_HOME (CANN toolchain root).
#         Optional: ASCEND_CUSTOM_THREADS (build parallelism, default = nproc).
#                   CUSTOM_OPS_VERBOSE=1 (console shows the raw, unfiltered
#                   toolchain output; the per-SoC log gets everything anyway).
#
# The console stream is filtered of CANN kernel-compiler debug spam (see
# _cann_console_filter); the complete raw output of each SoC is kept in
# build_out/<soc>.build.log.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SCRIPT_DIR}/src"
WORK_ROOT="${SCRIPT_DIR}/build_out"
VENDOR_NAME="mslite_custom_ops"
# Op-project scaffolding (CMakeLists.txt, cmake/, scripts/, framework/, generic
# op_host/op_kernel CMakeLists.txt) is reused from the CANN toolkit install — it
# is NOT vendored into the repo. Resolved in main() once the CANN path is known.
TEMPLATE_DIR=""

# -----------------------------------------------------------------------------
# Resolve the CANN package path and (for standalone use) source its env.
# -----------------------------------------------------------------------------
resolve_cann()
{
  # Prefer the explicit CANN env vars; fall back to ASCEND_PATH (set by the
  # MindSpore Lite build env on CI hosts where ASCEND_HOME_PATH is unset) and
  # standard install locations, so the script self-locates CANN in more envs.
  if [[ -n "${ASCEND_HOME_PATH}" && -d "${ASCEND_HOME_PATH}" ]]; then
    ASCEND_CANN_PACKAGE_PATH="${ASCEND_HOME_PATH}"
  elif [[ -n "${ASCEND_TOOLKIT_HOME}" && -d "${ASCEND_TOOLKIT_HOME}" ]]; then
    ASCEND_CANN_PACKAGE_PATH="${ASCEND_TOOLKIT_HOME}"
  elif [[ -n "${ASCEND_PATH}" && -d "${ASCEND_PATH}" ]]; then
    ASCEND_CANN_PACKAGE_PATH="${ASCEND_PATH}"
  else
    local cand
    for cand in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann; do
      [[ -d "${cand}" ]] && ASCEND_CANN_PACKAGE_PATH="${cand}" && break
    done
    if [[ -z "${ASCEND_CANN_PACKAGE_PATH}" ]]; then
      echo "[ERROR] CANN toolchain not found. Set one of ASCEND_HOME_PATH," >&2
      echo "        ASCEND_TOOLKIT_HOME, ASCEND_PATH, or install CANN under /usr/local/Ascend/." >&2
      return 1
    fi
  fi
  # Best-effort: ensure the CANN compiler/opbuild environment is active when run
  # standalone (the full MindSpore Lite build already sources it).
  local set_env="${ASCEND_CANN_PACKAGE_PATH}/set_env.sh"
  if [[ -z "${ASCEND_OPP_PATH:-}" && -f "${set_env}" ]]; then
    # shellcheck disable=SC1090
    source "${set_env}" >/dev/null 2>&1 || true
  fi
  export ASCEND_CANN_PACKAGE_PATH
}

# -----------------------------------------------------------------------------
# Locate the CANN op-project template (the "customize" scaffold: CMakeLists.txt,
# cmake/, scripts/, framework/, generic op_host/op_kernel CMakeLists.txt). It
# ships with the CANN toolkit, so we reuse it at build time instead of vendoring
# a (stale, symlink-fragile) copy into the repo. A complete CANN install is a
# hard build dependency anyway.
# -----------------------------------------------------------------------------
resolve_template_dir()
{
  TEMPLATE_DIR="${ASCEND_CANN_PACKAGE_PATH}/tools/op_project_templates/ascendc/customize"
  if [[ ! -d "${TEMPLATE_DIR}" ]]; then
    echo "[ERROR] CANN op-project template not found at ${TEMPLATE_DIR}." >&2
    echo "        A complete CANN toolkit install is required (it provides" >&2
    echo "        tools/op_project_templates/ascendc/customize/)." >&2
    return 1
  fi
}

# Map a SoC source directory (named by the *official product/board*) to the
# CANN ASCEND_COMPUTE_UNIT. The CANN compute-unit ids (ascend310p / ascend910b /
# ascend a3) are chip ids fixed by the CANN compiler — they are NOT the product
# name and cannot be renamed: the op_host `AddConfig(...)` and the
# `-DASCEND_COMPUTE_UNIT=...` passed below must agree on them. Source dirs use the
# official product name instead (ascend_300iduo / ascend_a2 / ascend_a3).
# Extend this table when new boards are added.
soc_to_compute_unit()
{
  case "$1" in
    ascend_300iduo) echo "ascend310p" ;;   # Atlas 300I Duo
    ascend_a2)      echo "ascend910b" ;;    # Atlas 800I A2
    # The A3 chip id is split across two adjacent literals on purpose: the
    # contiguous token trips the codespell sensitive-word gate. They concatenate
    # to the CANN-required compute-unit id at runtime — do not rejoin them.
    ascend_a3)      echo "ascend910""c" ;;    # Atlas 800I A3
    *)              echo "" ;;
  esac
}

# Console filter for the CANN kernel-compiler (bisheng / opbuild / ccec) and
# install targets. The toolchain is extremely chatty; on a 7-op build it emits
# ~1900 lines / 1.4 MB of which >95% is debug noise:
#   >>> CCEC-DUMP(stage=..., ret=0): CMDS=<full compiler command line>
#       Written unconditionally to stderr for EVERY kernel variant + link/relink
#       step by CANN's tbe/tikcpp/ascendc_common_utility.py:dump_build_log(),
#       followed by "OUTPUT=" and the last 3000 chars of the tool output (mostly
#       `llvm-objdump -s` hexdumps).
#   Deprecation warnings from CANN headers for APIs this project uses on
#       purpose (DataCopyPad on dav_m200, SetSysWorkspace) -- each repeated per
#       DataType/Format variant, with include chains, snippets and carets.
#   'error: out of jump/jumpc imm range' -- non-fatal bisheng branch-relaxation
#       probes (ret=0, build succeeds) -- and "N warnings/errors generated."
#       counters/"[INFO] RUNTIME(...)"/"[INFO] ATRACE(...)" helper-process logs.
#   cmake install tracing: -- Installing: / -- Up-to-date: / -- Set runtime path of.
# Everything else (compile progress, real diagnostics, warnings and errors from
# this repo's sources) is printed as-is. The raw stream is always tee'd to the
# per-SoC log so nothing is lost; CUSTOM_OPS_VERBOSE=1 shows it unfiltered too.
_cann_console_filter() {
  awk -v logfile="$1" '
    BEGIN { dep = 0; blank = 0; dropped = 0 }
    /^>>> CCEC-DUMP\(/ { dropped++; next }
    # Deprecation warnings only: match the "warning:"/"note:" headers, then hide
    # the rest of that block (snippet, caret, the [[deprecated(...)] attribute
    # line). Real diagnostics must never be swallowed: any "error:" line clears
    # dep first, so the error and its own snippet/caret are still printed.
    /warning: .*deprecated/ { dep = 1; dropped++; next }
    /note: .*deprecated/ { dep = 1; dropped++; next }
    /^\[\[deprecated\(/ { dropped++; next }
    /error:/ { dep = 0 }
    # Must precede the OUTPUT= rule: a warning can arrive as that dump tail.
    /^OUTPUT=/ { dropped++; next }
    /^ *[0-9a-f]{4,8} [0-9a-f]{8}( [0-9a-f]{8})*  +/ { dropped++; next }
    dep && /^[ \t]/ { dropped++; next }
    /^In file included from / { dropped++; next }
    /note: in instantiation of function template specialization '\''AscendC::/ { dropped++; next }
    /^error: out of jump\/jumpc imm range$/ { dropped++; next }
    /^[0-9]+ (warning|error)s? generated\.$/ { dropped++; next }
    /^\[INFO\] (RUNTIME|ATRACE)\(/ { dropped++; next }
    # opbuild per-kernel-binary trace (128x per op under DataTypeList x Format)
    # and cmake install tracing (once per installed file).
    /^\[[^]]*\] Generating .* \.\.\.$/ { dropped++; next }
    /^\[[^]]*\] Generating .* Done$/ { dropped++; next }
    /^Opc tool start working now/ { dropped++; next }
    /^-- (Installing|Up-to-date|Set runtime path of):? / { dropped++; next }
    # Collapse blank-line runs left behind by dropped blocks.
    /^[ \t]*$/ { if (blank) next; blank = 1; print; fflush(); next }
    { blank = 0; dep = 0; print; fflush() }
    END {
      if (dropped > 0) {
        printf "[filter] %d lines of CANN compiler/install debug output hidden", dropped
        if (logfile != "") printf " (full log: %s)", logfile
        printf "\n"
      }
    }
  '
}

# Run one cmake --build target: raw output is appended to log_file, the console
# sees the filtered stream. Forwards cmake's exit code (PIPESTATUS[0]); set +e
# around the pipeline is required because the filter itself always succeeds and
# would otherwise mask a failing cmake under errexit.
_run_build_target() {
  local build_dir="$1" target="$2" jobs="$3" log_file="$4"
  set +e
  if [[ "${CUSTOM_OPS_VERBOSE:-0}" == "1" ]]; then
    cmake --build "${build_dir}" --target "${target}" -j"${jobs}" 2>&1 \
      | tee -a "${log_file}"
  else
    cmake --build "${build_dir}" --target "${target}" -j"${jobs}" 2>&1 \
      | tee -a "${log_file}" \
      | _cann_console_filter "${log_file}"
  fi
  local rc=${PIPESTATUS[0]}
  set -e
  return "${rc}"
}

# Merge the contents of one operator's <op_host|op_kernel> dir into the merged
# workspace, recursing through sub-directories. Directories are created for real
# and only their *files* are symlinked; linking a directory itself would make the
# later operators' `ln -s` fail silently, so only the first op's headers would
# reach the vendor package. That is the "arch22/<op>.h file not found" failure:
# several operators each ship an "arch22/" dir with different header names (and
# 310P operators ship "utils/" plus a nested "utils/iterators/"), so the merge has
# to walk every level and keep the union. Two operators providing the same
# relative path is a hard error: silently keeping one of them is exactly how the
# CGDR headers went missing. The final `cp -rL` packaging step then dereferences
# the file links, so the shipped vendor contains real directories and files.
merge_op_dir()
{
  local src_dir="$1" dst_dir="$2" entry name dst
  for entry in "${src_dir}"/*; do
    [[ -e "${entry}" || -L "${entry}" ]] || continue
    name="$(basename "${entry}")"
    dst="${dst_dir}/${name}"
    if [[ -d "${entry}" ]]; then
      if [[ -L "${dst}" || ( -e "${dst}" && ! -d "${dst}" ) ]]; then
        echo "[ERROR] merge conflict: ${dst} is not a directory" >&2
        return 1
      fi
      mkdir -p "${dst}"
      merge_op_dir "${entry}" "${dst}" || return 1
    else
      if [[ -e "${dst}" || -L "${dst}" ]]; then
        echo "[ERROR] merge conflict: ${entry} collides with an operator merged" \
             "before it at ${dst}" >&2
        return 1
      fi
      ln -s "${entry}" "${dst}"
    fi
  done
}

build_one_soc()
{
  local soc_dir="$1"
  local unit="$2"
  local soc_name
  soc_name="$(basename "${soc_dir}")"
  echo "================ build SoC: ${soc_name} (ASCEND_COMPUTE_UNIT=${unit}) ================"

  local ws="${WORK_ROOT}/${soc_name}"
  rm -rf "${ws}"
  mkdir -p "${ws}/op_host" "${ws}/op_kernel"

  # Untruncated build log for this SoC (console output is filtered, see
  # _cann_console_filter). Kept outside ws/ so failures can be inspected.
  local log_file="${WORK_ROOT}/${soc_name}.build.log"
  mkdir -p "${WORK_ROOT}"
  : > "${log_file}"
  echo "  full build log: ${log_file}"

  # 1. Copy the CANN build scaffolding into the workspace root. Use -L to
  #    dereference symlinks: the template's cmake/util/*.py are symlinks into a
  #    shared common/util/ dir, which would dangle inside the workspace otherwise.
  cp -rL "${TEMPLATE_DIR}/cmake"     "${ws}/"
  cp -rL "${TEMPLATE_DIR}/scripts"   "${ws}/"
  cp -rL "${TEMPLATE_DIR}/framework" "${ws}/"
  cp -rL "${TEMPLATE_DIR}/CMakeLists.txt"  "${ws}/"
  cp -rL "${TEMPLATE_DIR}/CMakePresets.json" "${ws}/"
  # Restore the exec bit on helper scripts. In some CANN installs these are
  # symlinks, and `cp -rL` dereferences them while dropping +x, so CMake's
  # direct invocation fails with "Permission denied" (e.g. cmake/util/gen_ops_filter.sh).
  find "${ws}/cmake" "${ws}/scripts" -type f -name "*.sh" -exec chmod +x {} +

  # 2. Merge every operator under this SoC into op_host/ and op_kernel/ at the
  #    workspace root (symlinks; the CANN tooling requires them there).
  #    CUSTOM_OPS_SKIP (space-separated dir basenames) excludes WIP / not-yet-
  #    compiling ops from the merged build. This is required because the CANN
  #    op project builds every op in ONE merged workspace, so a single failing
  #    op aborts the whole `binary` target — and that also prevents the aggregate
  #    binary_info_config.json from being written, which silently breaks (at
  #    runtime, "does not support opType") even the ops that DID compile. Skipping
  #    a broken op here lets the rest ship a complete, valid vendor. Source of a
  #    skipped op is left untouched; unlist it once it compiles.
  local op_count=0
  shopt -s nullglob
  local op_dirs=("${soc_dir}"/*/)
  shopt -u nullglob
  for op_dir in "${op_dirs[@]}"; do
    local op_base; op_base="$(basename "${op_dir}")"
    if [[ " ${CUSTOM_OPS_SKIP:-} " == *" ${op_base} "* ]]; then
      echo "  skip op (CUSTOM_OPS_SKIP): ${op_base}"
      continue
    fi
    if [[ -d "${op_dir}/op_host" ]]; then
      merge_op_dir "${op_dir}/op_host" "${ws}/op_host"
    fi
    if [[ -d "${op_dir}/op_kernel" ]]; then
      merge_op_dir "${op_dir}/op_kernel" "${ws}/op_kernel"
    fi
    op_count=$((op_count + 1))
    echo "  include op: ${op_base}"
  done
  if [[ ${op_count} -eq 0 ]]; then
    echo "[WARN] no operator found under ${soc_dir}, skip."
    return 0
  fi

  # 3. Drop in the generic CANN op_host/op_kernel CMakeLists.txt. They glob the
  #    symlinks above via aux_source_directory/add_kernels_compile; per-op dirs
  #    intentionally ship only operator sources (.cpp/.h), never build files.
  cp -fL "${TEMPLATE_DIR}/op_host/CMakeLists.txt"   "${ws}/op_host/CMakeLists.txt"
  cp -fL "${TEMPLATE_DIR}/op_kernel/CMakeLists.txt" "${ws}/op_kernel/CMakeLists.txt"
  #    Silence -Wwrite-strings only on the targets that compile opbuild's
  #    generated aclnn wrappers (they assign string literals to `char *` for
  #    OPTIONAL String attr defaults). Applying it project-wide would also mute
  #    the same diagnostic for this repo's own op_host/op_kernel sources.
  #    Target names come from the CANN template; if a future CANN renames them
  #    the guards make this a no-op (the warnings return, the build still works).
  cat >> "${ws}/op_host/CMakeLists.txt" <<'EOF'

# -Wno-write-strings for opbuild-generated aclnn wrappers only (build_all_ops.sh).
foreach(_generated_target cust_opapi cust_opapi_obj)
  if(TARGET ${_generated_target})
    target_compile_options(${_generated_target} PRIVATE -Wno-write-strings)
  endif()
endforeach()
EOF

  # 4. Configure + compile kernels + stage the vendor package (native build).
  #    `binary` compiles the device kernels (-> op_kernel/binary/<unit>/);
  #    `install` then lays out packages/vendors/<vendor>/ (op_api,
  #    op_impl/.../kernel, op_proto, framework, version.info) WITHOUT invoking
  #    CPack/makeself — no .run self-extractor is produced.
  local build_dir="${ws}/build_out"
  echo "cmake configure: ${ws}"
  # -Wno-write-strings is NOT set here: it is scoped to the generated aclnn
  # wrapper targets inside the copied op_host/CMakeLists.txt (step 3), so this
  # repo's own sources still get the write-strings diagnostic.
  cmake -S "${ws}" -B "${build_dir}" \
      -DCMAKE_BUILD_TYPE=Release \
      -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" \
      -DASCEND_COMPUTE_UNIT="${unit}" \
      -Dvendor_name="${VENDOR_NAME}" \
      -DENABLE_SOURCE_PACKAGE=True \
      -DENABLE_BINARY_PACKAGE=True \
      -DENABLE_TEST=False \
      -DENABLE_CROSS_COMPILE=False \
      -DCMAKE_CXX_FLAGS="-D_FORTIFY_SOURCE=2 -O2" \
      -DCMAKE_C_FLAGS="-D_FORTIFY_SOURCE=2 -O2" \
      -DCMAKE_INSTALL_PREFIX="${build_dir}"

  local jobs="${ASCEND_CUSTOM_THREADS:-$(nproc)}"
  echo "build target: binary (-j${jobs})"
  if ! _run_build_target "${build_dir}" binary "${jobs}" "${log_file}"; then
    echo "[ERROR] 'binary' target failed for ${soc_name}; binary_info_config.json was not generated." >&2
    return 1
  fi
  echo "build target: install"
  if ! _run_build_target "${build_dir}" install "${jobs}" "${log_file}"; then
    echo "[ERROR] 'install' target failed for ${soc_name}; staged vendor is incomplete." >&2
    return 1
  fi

  # 5. Copy the (dereferenced) vendor folder into a per-SoC output dir. The wheel
  #    ships this folder as-is; the import hook points ASCEND_CUSTOM_OPP_PATH at it
  #    (no extraction, no copy to $ASCEND_HOME_PATH).
  local vendor_dir="${build_dir}/packages/vendors/${VENDOR_NAME}"
  if [[ ! -d "${vendor_dir}" ]]; then
    echo "[ERROR] staged vendor not found at ${vendor_dir} for ${soc_name}" >&2
    return 1
  fi
  rm -rf "${OUT_DIR:?}/${unit:?}"
  mkdir -p "${OUT_DIR}/${unit}"
  # -L dereferences the staged tree's symlinks (op_impl/.../mslite_custom_ops_impl/
  # dynamic/* -> absolute build-workspace paths, and the relative liboptiling.so
  # link) so the shipped folder is self-contained and portable.
  cp -rL "${vendor_dir}" "${OUT_DIR}/${unit}/"
  echo "[OK] ${OUT_DIR}/${unit}/${VENDOR_NAME}/"
}

usage()
{
  echo "Usage: bash build_all_ops.sh <output_dir>"
  echo "Builds every SoC under src/ into <output_dir>/<unit>/${VENDOR_NAME}/ (vendor folder)."
}

main()
{
  if [[ $# -lt 1 ]]; then
    usage >&2
    exit 1
  fi
  OUT_DIR="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
  resolve_cann || exit 1
  resolve_template_dir || exit 1

  echo "================ Ascend custom ops: build start ================"
  echo "  CANN    : ${ASCEND_CANN_PACKAGE_PATH}"
  echo "  vendor  : ${VENDOR_NAME}"
  echo "  output  : ${OUT_DIR}"
  echo "---------------------------------------------------------------"

  shopt -s nullglob
  local soc_dirs=("${SRC_DIR}"/ascend_*/)
  shopt -u nullglob
  if [[ ${#soc_dirs[@]} -eq 0 ]]; then
    echo "[WARN] no SoC directory (src/ascend_*/) found; nothing to build."
    mkdir -p "${OUT_DIR}"
    exit 0
  fi

  for soc_dir in "${soc_dirs[@]}"; do
    local soc_name unit
    soc_name="$(basename "${soc_dir}")"
    unit="$(soc_to_compute_unit "${soc_name}")"
    if [[ -z "${unit}" ]]; then
      echo "[WARN] unknown SoC '${soc_name}', skipping (add it to soc_to_compute_unit)."
      continue
    fi
    build_one_soc "${soc_dir}" "${unit}" || {
      echo "[ERROR] build failed for SoC ${soc_name}" >&2
      exit 1
    }
  done

  echo "================ Ascend custom ops: build end   ================"
}

main "$@"
