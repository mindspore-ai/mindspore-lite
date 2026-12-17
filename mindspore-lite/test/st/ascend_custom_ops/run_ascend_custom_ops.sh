#!/bin/bash
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================

# CI runner for the Ascend custom single-operator unit cases (no MindSpore /
# MindSpore Lite / torch dependency, pure numpy + ctypes against the CANN aclnn
# interface). run_benchmark_nets.sh calls this for the ascend_300iduo backend
# (arm_ascend310p_cloud) and the ascend_a2 backend
# (mslite_large_model_inference_arm_ascend910B) AFTER run_ascend.sh has
# extracted the release package under
# /home/$USER/benchmark_test/<device_id>; this script installs the prebuilt
# mslite_custom_ops vendor shipped in that package (built by the CI build
# stage) via the package's tools/custom_kernels/install.sh, runs the test_*.py
# operator cases of the SoC directory, and propagates the pass/fail exit code
# (0 = all pass). Scratch files (vendor install + per-op logs) live under
# .ci_tmp/ next to this script; the CI job cleans its workspace between runs,
# so this script performs no cleanup itself.
#
# Example: bash run_ascend_custom_ops.sh -p <pkg_dir> -d 0 -e arm_ascend310p_cloud
#          bash run_ascend_custom_ops.sh -p <pkg_dir> -d 0 -e mslite_large_model_inference_arm_ascend910B
#
# Operator scope is NOT configured here: common/run.py discovers every
# test_*.py module of the SoC directory (see the backend -> SoC mapping in
# soc_dir_of below).

while getopts "p:d:e:" opt; do
    case ${opt} in
        p)
            pkg_dir=${OPTARG}
            ;;
        d)
            device_id=${OPTARG}
            ;;
        e)
            env_name=${OPTARG}
            ;;
        ?)
            echo "unknown para"
            exit 1;;
    esac
done

# -d accepts both "N" and "ip:N" (run_benchmark_nets.sh passes "ip:N").
device_id="${device_id:-0}"
device_id="${device_id##*:}"
env_name="${env_name:-arm_ascend310p_cloud}"

# Robustly resolve this script's dir, independent of the caller's cwd.
basepath="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
common_dir="${basepath}/common"

# Backend -> SoC case directory. Extend the case list when new SoCs land.
soc_dir_of() {
    case "${1}" in
        arm_ascend310p_cloud) echo "ascend_300iduo" ;;
        mslite_large_model_inference_arm_ascend910B) echo "ascend_a2" ;;
        *) return 1 ;;
    esac
}
soc_name="$(soc_dir_of "${env_name}")"
if [[ -z "${soc_name}" ]]; then
    echo "no custom-op SoC directory maps to backend ${env_name}" >&2
    exit 1
fi
soc_path="${basepath}/${soc_name}"

# A newly wired SoC directory can be missing (git does not track empty dirs) or
# empty until its operator PRs land; an empty suite is not a failure. Checked
# before the CANN/package discovery so an unwired SoC needs no release package.
if [[ ! -d "${soc_path}" ]] || ! compgen -G "${soc_path}/test_*.py" > /dev/null; then
    echo "no custom-op cases under ${soc_path}; nothing to run"
    exit 0
fi

# Scratch dir for the vendor install and the per-op logs; the CI job cleans
# its workspace between runs, so no cleanup is done here.
ci_tmp="${basepath}/.ci_tmp"
log_dir="${ci_tmp}/logs"
vendor="${ci_tmp}/mslite_custom_ops"
mkdir -p "${log_dir}"

# Locate CANN (the runtime requires ASCEND_HOME_PATH).
if [[ -z "${ASCEND_HOME_PATH:-}" && -n "${ASCEND_TOOLKIT_HOME:-}" ]]; then
    export ASCEND_HOME_PATH="${ASCEND_TOOLKIT_HOME}"
fi
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    for cand in /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann; do
        [[ -d "${cand}" ]] && export ASCEND_HOME_PATH="${cand}" && break
    done
fi
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "ASCEND_HOME_PATH not set and CANN not found" >&2
    exit 1
fi
if [[ -z "${ASCEND_OPP_PATH:-}" && -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
    source "${ASCEND_HOME_PATH}/set_env.sh" >/dev/null 2>&1 || true
fi

# Locate the release package: -p overrides (manual runs), else reuse the
# package run_ascend.sh extracted under /home/$USER/benchmark_test/<device_id>
# (run_benchmark_nets.sh invokes this AFTER the ascend backend has prepared it).
if [[ -z "${pkg_dir:-}" ]]; then
    benchmark_root="/home/$(id -un)/benchmark_test/${device_id}"
    for cand in "${benchmark_root}"/mindspore-lite-*-linux-*/; do
        [[ -d "${cand}" ]] && pkg_dir="${cand%/}" && break
    done
    if [[ -z "${pkg_dir}" ]]; then
        echo "release package not found under ${benchmark_root} (run_ascend.sh extracts it there); pass -p <pkg_dir> to point at one" >&2
        exit 1
    fi
fi
install_sh="${pkg_dir}/tools/custom_kernels/install.sh"
if [[ ! -f "${install_sh}" ]]; then
    echo "install.sh not found in release package: ${install_sh}" >&2
    exit 1
fi

# Install the vendor shipped in the release package into the scratch dir via
# the release package's install.sh. install.sh copies
#   tools/custom_kernels/<soc>/mslite_custom_ops
# to
#   ${ci_tmp}/mslite_custom_ops
# and writes bin/set_env.bash (ASCEND_CUSTOM_OPP_PATH + LD_LIBRARY_PATH).
bash "${install_sh}" --install-path "${ci_tmp}"
install_ret=$?
if [[ ${install_ret} -ne 0 ]]; then
    echo "install.sh failed (ret=${install_ret})" >&2
    exit ${install_ret}
fi

if [[ ! -d "${vendor}" ]]; then
    echo "installed vendor not found: ${vendor}" >&2
    exit 1
fi

# Source the vendor's set_env.bash BEFORE launching python3 so that
# ASCEND_CUSTOM_OPP_PATH + LD_LIBRARY_PATH are already set in the process
# environment when the runtime dlopens libNNopbase.so / libascendcl.so and
# calls aclInit. nnopbase scans ASCEND_CUSTOM_OPP_PATH (registering each op's
# AddConfig from op_proto.so) at first init, so setting it later (e.g. inside
# the Python runtime) is too late and yields EZ1009, e.g. "SoC version
# ascend310p verification failed" on the 300I Duo backend (on A2 the same check
# reports ascend910b). install.sh writes this file; source it once per shell
# (its own doc).
set_env_sh="${vendor}/bin/set_env.bash"
if [[ ! -f "${set_env_sh}" ]]; then
    echo "vendor set_env.bash not found: ${set_env_sh}" >&2
    exit 1
fi
source "${set_env_sh}"

echo "Run ${soc_name} custom ops unit cases"
# Fresh data per gate run strengthens the guard; every run's seed salt is
# printed in its log header, and a failed case dumps its seed, so any failure
# is exactly replayable (run.py --seed-salt <salt>). Set
# CUSTOM_OPS_SEED_MODE=fixed to fall back to the historical fixed seeds.
seed_mode="${CUSTOM_OPS_SEED_MODE:-random}"
python3 "${common_dir}/run.py" --case-dir "${soc_path}" --vendor "${vendor}" \
    --device "${device_id}" --env "${env_name}" --log-dir "${log_dir}" \
    --seed-mode "${seed_mode}"
ret=$?
# run.py already prints the full log of every failed op. A ret beyond 0/1
# means the process itself died (e.g. a signal from a CANN segfault) with
# the buffered logs undumped: dump everything as a last resort.
if [[ ${ret} -ne 0 && ${ret} -ne 1 ]]; then
    echo "run.py exited with ${ret}; dumping all buffered op logs:"
    cat "${log_dir}"/*.log 2>/dev/null || true
fi
if [[ ${ret} -ne 0 ]]; then
    echo "run ascend custom ops failed (ret=${ret})."
    exit ${ret}
fi
echo "ascend custom ops success"
