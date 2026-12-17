/**
 * Copyright 2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file inner_kv_rms_norm_rope_cache.cpp
 * @brief Kernel entry — input/output order matches the op def:
 *          qkv, gamma, cos, sin, index, k_cache, v_cache (inputs)
 *          k_cache_out, v_cache_out (outputs)
 *          workspace, tiling (runtime)
 *
 *        Argument contract:
 *          qkv         bf16 [.., q + 2*H*D] — qkv linear output, k block at kvOffset
 *          gamma       bf16 [D] — raw RMSNorm scale weight (no +1)
 *          cos         bf16 [.., D] — duplicated-half full-length cos (first D/2 used)
 *          sin         bf16 [.., D] — duplicated-half full-length sin (first D/2 used)
 *          index       int32/int64 [1] — write position
 *          k_cache     bf16 [1, H, L, D] — previous k cache
 *          v_cache     bf16 [1, H, L, D] — previous v cache
 *          k_cache_out bf16 [1, H, L, D] — k cache copy with row [h, pos] replaced
 *          v_cache_out bf16 [1, H, L, D] — v cache copy with row [h, pos] replaced
 *          workspace   unused
 *          tiling      InnerKv::InnerKvRmsNormRopeCacheTilingData
 *
 *        Launch-path note (log-verified): with a pure-vector kernel this stack
 *        builds an AIVEC binary that rts submits as task_type=66(KERNEL_AIVEC) —
 *        a task type the 910B3 STARS queue never executes. The only executing
 *        shape is a two-image MIX binary (taskRation "1:2", task_type=0),
 *        matching every working vendor op. But an UNBRANCHED body leaks into
 *        BOTH images: the AIC image keeps the scalar half of the vector body
 *        (cube-side TPipe alloc + GM descriptor setup + control flow), and the
 *        AIC core stalls on it forever (busy-spin: 80% AIC / 40% AIV util during
 *        the hang — the AIV partners then spin at the group-exit barrier). Hence
 *        the explicit image branch: the whole kernel runs on AIV only; the AIC
 *        image stays the bare wrapper (entry + matmul::clearWorkspace + exit)
 *        like chunk's idle cube paths. g_coreType is fixed per image compile, so
 *        the dead side is eliminated at compile time. Raw GetBlockIdx() keeps
 *        full row coverage under any 1:2 id mapping (ids >= core count clamp to
 *        idle in Process).
 */

#include "kernel_operator.h"  // NOLINT(build/include_subdir)
// The tbe MIX-kernel wrapper (compile_op.py) unconditionally emits
// matmul::clearWorkspace(workspace) into the generated entry for is_mix
// kernels; a pure-vector TU must pull in the matmul API for that symbol to
// resolve. chunk_gated_delta_rule includes the same header.
#include "lib/matmul_intf.h"
#include "inner_kv_rms_norm_rope_cache_kernel.h"  // NOLINT(build/include_subdir)

// The entry lives in an anonymous namespace so it is not treated as an
// exported global. The prebuilt tiling-key TU #includes this file and calls
// the entry unqualified; the unnamed namespace's implicit using-directive
// makes that lookup succeed, and the only exported symbol stays the generated
// `InnerKvRmsNormRopeCache_<hash>_<key>` wrapper.
namespace {

__aicore__ inline void RunInnerKvRmsNormRopeCache(const InnerKv::InnerKvInitParams &params,
                                                  const InnerKv::InnerKvRmsNormRopeCacheTilingData &td,
                                                  AscendC::TPipe &pipe) {
  InnerKv::InnerKvRmsNormRopeCacheKernel op(&pipe, &td);
  op.Init(params);
  op.Process();
}

constexpr size_t kEntryArgCount = 11;

// Entry arguments in CANN ABI order. The CANN-generated wrapper calls the entry
// with the fixed argument list (qkv, gamma, cos, sin, index, k_cache, v_cache,
// k_cache_out, v_cache_out, workspace, tiling) by position, so the signature
// cannot be replaced by a parameter object at the call site. Accept the pack
// here, bind it to these names and check its arity so op-def / wrapper drift
// fails to compile instead of shifting arguments.
struct InnerKvEntryArgs {
  GM_ADDR qkv;
  GM_ADDR gamma;
  GM_ADDR cos;
  GM_ADDR sin;
  GM_ADDR index;
  GM_ADDR kCache;
  GM_ADDR vCache;
  GM_ADDR kCacheOut;
  GM_ADDR vCacheOut;
  GM_ADDR workspace;
  GM_ADDR tiling;
};

template <typename... Args>
__aicore__ inline void inner_kv_rms_norm_rope_cache(Args... args) {
  static_assert(sizeof...(Args) == kEntryArgCount,
                "inner_kv_rms_norm_rope_cache expects 9 operands plus workspace and tiling");
  const InnerKvEntryArgs entryArgs{args...};
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
  REGISTER_TILING_DEFAULT(InnerKv::InnerKvRmsNormRopeCacheTilingData);
  GM_ADDR tiling = entryArgs.tiling;
  GET_TILING_DATA(td, tiling);
  AscendC::TPipe pipe;
  // Parenthesized form of ASCEND_IS_AIV (the macro only expands to
  // `if constexpr (g_coreType == AscendC::AIV)`); the explicit comparison also
  // parses under the cppcheck gate, which runs without the CCE headers. Same
  // idiom as kernel_data_copy_transpose.h.
  if (g_coreType == AscendC::AIV) {
    const InnerKv::InnerKvInitParams params{entryArgs.qkv,    entryArgs.gamma,     entryArgs.cos,
                                            entryArgs.sin,    entryArgs.index,     entryArgs.kCache,
                                            entryArgs.vCache, entryArgs.kCacheOut, entryArgs.vCacheOut};
    RunInnerKvRmsNormRopeCache(params, td, pipe);
  }
}

}  // namespace
