# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper SM90a (NVIDIA H100) prefill fused-MoE v3 kernels for Gemma 4 26B-A4B
v3 upgrades over v2 (41cca833..., 100% 0-ULP bit-exact, 7 kernel instantiations):
  - Hopper PDL (launch_pdl + griddepcontrol) across moe_align -> w13 -> w2 -> post_ffn
  - Pre-wait 4/5-stage tma_w2_256 weight prefetch (128-160 KB before griddepcontrol.wait)
  - Non-volatile vectorized gelu_tanh_mul_exact2 + __float22bfloat162_rn + hoisted w2 dst_b[4]
  - L2-resident WB_OUT on w2 for M <= 1536 + branchless x_vmask + paired-tuned BM=128 dispatch
Base: Hopper SM90a (NVIDIA H100) prefill fused-MoE v2 kernels for Gemma 4 26B-A4B
(E=128, H=2816, I=704, W1=1408, topk=8, exact gelu_tanh_and_mul, M >= 97).

Upgrades over v1 (`_gemma4_26b_moe_prefill_sm90.py`, 100% 0-ULP bit-exact!):
  1. Exact `pid_n == 5` tail `wgmma.m64n128k64` + `tma_w1_64` (16 KB vs 32 KB)
     on both BM=64 and BM=128 — eliminates the +9.1% wasted Tensor Core FLOPs &
     `w1` TMA traffic on `704 = 5*128 + 64`.
  2. Persistent 132-SM `w13` (`BM=64` 2-WG p5 + `BM=128` 3-WG WS p4) with
     separate `s_out` (cross-tile K-loop overlap!) and lock-free self-resetting
     `atomicAdd` work-stealing (`p == total_tiles + gridDim.x - 1 -> *ctr = 0`,
     zero `cudaMemsetAsync`, 100% `CUDAGraph`-replay-safe).
  3. Decoupled intra-warpgroup epilogue (`bar.sync 2/3, 128`, ZERO cross-WG
     `bar_sync_256()`) on both `w13` and `w2`, plus `w2` double-buffered
     `s_sl/s_wt` overlapped under `wgmma_wait<0>()`, `TAIL_LAST` scheduling for
     `M <= 12288`, `st.global.cs` on `c2_sort` for `M >= 6145`, and static
     persistent `w2` for `M >= 6145`.
  4. Byte-range `_tensors_overlap(a, b)` guard against `intermediate_cache3` &
     `hidden_states` (safe even if caller passes aliased `c1 == c3`; when caller
     passes disjoint `workspace13`, uses 0 B extra VRAM for M >= 340 BM=64 /
     M >= 678 BM=128!).
  5. Optional automatic `moe_align_block_size_128_sm90` dispatch when present.

Disable fallback toggle: `VLLM_GEMMA4_26B_MOE_PREFILL_SM90=0`.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import sys
import torch

_E = 128
_H = 2816
_N_HALF = 704
_W1_N = 1408
_TOPK = 8
_FIXED_C2_ROWS = 24576  # ~34.6 MB: covers all M < 678 (BM=64/128) outside capture

_EXT = None
_EXT_FAILED = False
_C2_SORT_BUFS: dict[int, torch.Tensor] = {}
_TILE_CTRS: dict[int, torch.Tensor] = {}
_ALIGN_SM90_FN = None
_ALIGN_SM90_PROBED = False


def _gen_wgmma_helpers() -> str:
    o256 = ",".join(f"%{i}" for i in range(128))
    c256 = ", ".join(f'"+f"(d[{i}])' for i in range(128))
    o128 = ",".join(f"%{i}" for i in range(64))
    c128 = ", ".join(f'"+f"(d[{i}])' for i in range(64))

    o144 = ",".join(f"%{i}" for i in range(72))
    c144 = ", ".join(f'"+f"(d[{i}])' for i in range(72))
    o176 = ",".join(f"%{i}" for i in range(88))
    c176 = ", ".join(f'"+f"(d[{i}])' for i in range(88))
    return f"""
__device__ __forceinline__ void wgmma_fence_acc256(float (&d)[128]) {{
    asm volatile("" : {c256} :: "memory");
}}
__device__ __forceinline__ void wgmma_fence_acc128(float (&d)[64]) {{
    asm volatile("" : {c128} :: "memory");
}}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n256k64_ss(
    float (&d)[128], uint32_t da_lo, uint32_t db_lo) {{
    wgmma_fence_acc256(d);
    asm volatile(
        "{{\\n.reg .u32 a0, b0, hi;\\n.reg .u64 ta, tb;\\n"
        "mov.u32 hi, 0x40000040;\\nmov.u32 a0, %128;\\nmov.u32 b0, %129;\\n"
        "wgmma.fence.sync.aligned;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {{{o256}}}, ta, tb, %130, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {{{o256}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {{{o256}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {{{o256}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "wgmma.commit_group.sync.aligned;\\n}}\\n"
        : {c256} : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc256(d);
}}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n128k64_ss(
    float (&d)[64], uint32_t da_lo, uint32_t db_lo) {{
    wgmma_fence_acc128(d);
    asm volatile(
        "{{\\n.reg .u32 a0, b0, hi;\\n.reg .u64 ta, tb;\\n"
        "mov.u32 hi, 0x40000040;\\nmov.u32 a0, %64;\\nmov.u32 b0, %65;\\n"
        "wgmma.fence.sync.aligned;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{o128}}}, ta, tb, %66, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{o128}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{o128}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {{{o128}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "wgmma.commit_group.sync.aligned;\\n}}\\n"
        : {c128} : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc128(d);
}}

__device__ __forceinline__ void wgmma_fence_acc144(float (&d)[72]) {{
    asm volatile("" : {c144} :: "memory");
}}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n144k64_ss_nocommit(
    float (&d)[72], uint32_t da_lo, uint32_t db_lo) {{
    wgmma_fence_acc144(d);
    asm volatile(
        "{{\\n.reg .u32 a0, b0, hi;\\n.reg .u64 ta, tb;\\n"
        "mov.u32 hi, 0x40000040;\\nmov.u32 a0, %72;\\nmov.u32 b0, %73;\\n"
        "wgmma.fence.sync.aligned;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {{{o144}}}, ta, tb, %74, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {{{o144}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {{{o144}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {{{o144}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "}}\\n"
        : {c144} : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc144(d);
}}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n144k64_ss_commit(
    float (&d)[72], uint32_t da_lo, uint32_t db_lo) {{
    wgmma_fence_acc144(d);
    asm volatile(
        "{{\\n.reg .u32 a0, b0, hi;\\n.reg .u64 ta, tb;\\n"
        "mov.u32 hi, 0x40000040;\\nmov.u32 a0, %72;\\nmov.u32 b0, %73;\\n"
        "wgmma.fence.sync.aligned;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {{{o144}}}, ta, tb, %74, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {{{o144}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {{{o144}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {{{o144}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "wgmma.commit_group.sync.aligned;\\n}}\\n"
        : {c144} : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc144(d);
}}

__device__ __forceinline__ void wgmma_fence_acc176(float (&d)[88]) {{
    asm volatile("" : {c176} :: "memory");
}}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n176k64_ss_nocommit(
    float (&d)[88], uint32_t da_lo, uint32_t db_lo) {{
    wgmma_fence_acc176(d);
    asm volatile(
        "{{\\n.reg .u32 a0, b0, hi;\\n.reg .u64 ta, tb;\\n"
        "mov.u32 hi, 0x40000040;\\nmov.u32 a0, %88;\\nmov.u32 b0, %89;\\n"
        "wgmma.fence.sync.aligned;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {{{o176}}}, ta, tb, %90, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {{{o176}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {{{o176}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {{{o176}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "}}\\n"
        : {c176} : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc176(d);
}}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n176k64_ss_commit(
    float (&d)[88], uint32_t da_lo, uint32_t db_lo) {{
    wgmma_fence_acc176(d);
    asm volatile(
        "{{\\n.reg .u32 a0, b0, hi;\\n.reg .u64 ta, tb;\\n"
        "mov.u32 hi, 0x40000040;\\nmov.u32 a0, %88;\\nmov.u32 b0, %89;\\n"
        "wgmma.fence.sync.aligned;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {{{o176}}}, ta, tb, %90, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {{{o176}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {{{o176}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\\n"
        "mov.b64 ta, {{a0, hi}}; mov.b64 tb, {{b0, hi}};\\n"
        "wgmma.mma_async.sync.aligned.m64n176k16.f32.bf16.bf16 {{{o176}}}, ta, tb, 1, 1, 1, 0, 0;\\n"
        "wgmma.commit_group.sync.aligned;\\n}}\\n"
        : {c176} : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc176(d);
}}
"""


_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <unordered_map>

namespace gemma4_moe_prefill_sm90_v2 {

constexpr int kE = 128;
constexpr int kH = 2816;
constexpr int kI = 704;
constexpr int kW1 = 1408;
constexpr int kStageElems = (128 + 256) * 64;     // 49,152 B
constexpr uint32_t kStageStep = 49152u >> 4;      // 3,072
constexpr int kStageElems64 = (64 + 256) * 64;    // 40,960 B
constexpr uint32_t kStageStep64 = 40960u >> 4;    // 2,560

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int swz128_off(int r, int c_v8) {
    return (r * 8 + (c_v8 ^ (r & 7))) * 8;
}
__device__ __forceinline__ void cp_cg_zero(void* dst, const void* src, int valid) {
    int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(sz));
}
__device__ __forceinline__ void st_cs_int4(int4* p, const int4& v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ __nv_bfloat16 gelu_tanh_mul_exact(float g_f, float u_f) {
    constexpr float kBeta = 0.7978845834732056f;
    constexpr float kKappa = 0.044714998453855515f;
    float gb = __bfloat162float(__float2bfloat16_rn(g_f));
    float ub = __bfloat162float(__float2bfloat16_rn(u_f));
    float g3 = gb * gb * gb;
    float inner = kBeta * (gb + kKappa * g3);
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(inner));
    float act_b = __bfloat162float(__float2bfloat16_rn(0.5f * gb * (1.0f + th)));
    return __float2bfloat16_rn(act_b * ub);
}
__device__ __forceinline__ __nv_bfloat162 gelu_tanh_mul_exact2(float g0, float g1, float u0, float u1) {
    constexpr float kBeta = 0.7978845834732056f;
    constexpr float kKappa = 0.044714998453855515f;
    __nv_bfloat162 g_bf = __float22bfloat162_rn(make_float2(g0, g1));
    __nv_bfloat162 u_bf = __float22bfloat162_rn(make_float2(u0, u1));
    float2 gf = __bfloat1622float2(g_bf);
    float2 uf = __bfloat1622float2(u_bf);
    float in0 = kBeta * (gf.x + kKappa * (gf.x * gf.x * gf.x));
    float in1 = kBeta * (gf.y + kKappa * (gf.y * gf.y * gf.y));
    float th0, th1;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th0) : "f"(in0));
    asm("tanh.approx.f32 %0, %1;" : "=f"(th1) : "f"(in1));
    __nv_bfloat162 a_bf = __float22bfloat162_rn(make_float2(0.5f * gf.x * (1.0f + th0), 0.5f * gf.y * (1.0f + th1)));
    float2 af = __bfloat1622float2(a_bf);
    return __float22bfloat162_rn(make_float2(af.x * uf.x, af.y * uf.y));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(m)), "r"(cnt));
}
__device__ __forceinline__ void mbar_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(smem_u32(m)) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(smem_u32(m)), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void mbar_cp_async_arrive(uint64_t* m) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n"
                 :: "r"(smem_u32(m)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t phase) {
    uint32_t a = smem_u32(m);
    asm volatile("{\n.reg .pred P1;\nL_W:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra L_W;\n}\n"
                 :: "r"(a), "r"(phase) : "memory");
}
template <int REG_N>
__device__ __forceinline__ void wg_reg_alloc() {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(REG_N));
}
template <int REG_N>
__device__ __forceinline__ void wg_reg_dealloc() {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(REG_N));
}
__device__ __forceinline__ void tma_3d(
    void* dst, const CUtensorMap* desc, uint64_t* mbar, int32_t c0, int32_t c1, int32_t c2) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4, %5}], [%2];\n"
        :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(desc)), "r"(smem_u32(mbar)),
           "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void tma_2d(
    void* dst, const CUtensorMap* desc, uint64_t* mbar, int32_t c0, int32_t c1) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(desc)), "r"(smem_u32(mbar)),
           "r"(c0), "r"(c1) : "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void bar_sync_wg(int wg) {
    if (wg == 0) asm volatile("bar.sync 2, 128;\n" ::: "memory");
    else asm volatile("bar.sync 3, 128;\n" ::: "memory");
}
__device__ __forceinline__ void bar_sync_prod() { asm volatile("bar.sync 4, 128;\n" ::: "memory"); }
__WGMMA_HELPERS__
#endif

__device__ __forceinline__ void decode_pid(
    int pid, int npm, int npn, int gm, int& pid_m, int& pid_n) {
    int npig = gm * npn;
    int gid = pid / npig;
    int fpm = gid * gm;
    int gsm = min(npm - fpm, gm);
    pid_m = fpm + ((pid % npig) % gsm);
    pid_n = (pid % npig) / gsm;
}

template <bool TAIL_LAST>
__device__ __forceinline__ void decode_w13_pid(
    int pid, int npm, int gm, int& pid_m, int& pid_n) {
    if constexpr (TAIL_LAST) {
        int main_tiles = npm * 5;
        if (pid < main_tiles) {
            decode_pid(pid, npm, 5, gm, pid_m, pid_n);
        } else {
            pid_m = pid - main_tiles;
            pid_n = 5;
        }
    } else {
        decode_pid(pid, npm, 6, gm, pid_m, pid_n);
    }
}

// ============================================================================
// Kernel 1: Persistent 132-SM BM=64 2-WG STAGES=5 w13 (tail64 + dyn sched)
// ============================================================================

__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_wait_all() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}
template <typename KernelT, typename... Args>
static inline void launch_pdl(
    KernelT kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

__global__ __launch_bounds__(256, 1)
void w13_bm64_2wg_p5_tail64_dyn_kernel(
    __nv_bfloat16* __restrict__ c2_sort,
    const __nv_bfloat16* __restrict__ x,
    const __grid_constant__ CUtensorMap tma_w1_128,
    const __grid_constant__ CUtensorMap tma_w1_64,
    const int32_t* __restrict__ stids,
    const int32_t* __restrict__ eids,
    const int32_t* __restrict__ npp,
    int32_t* __restrict__ tile_ctr,
    int EM, int num_valid, int gm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 5, npn = 6, K_ITERS = kH / 64, OUT_STRIDE = 136;
    const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;

    __shared__ alignas(8) uint64_t full_tma[STAGES], full_a[STAGES], empty_m[STAGES];
    __shared__ int32_t s_pid[16];
    __shared__ alignas(8) uint64_t pid_ready[16], pid_free[16];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full_tma[s], 1); mbar_init(&full_a[s], 128); mbar_init(&empty_m[s], 1); }
        #pragma unroll
        for (int q = 0; q < 16; ++q) { mbar_init(&pid_ready[q], 1); mbar_init(&pid_free[q], 1); }
        mbar_fence_init();
    }
    pdl_wait_all();
    __syncthreads();
    const int valid_npm = min((EM + 63) >> 6, (*npp + 63) >> 6);
    const int total_tiles = valid_npm * npn;

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    __nv_bfloat16* s_out = s_base + STAGES * kStageElems64;

    if (wg == 1) {
        const int c_v8 = wtid & 7, r0 = wtid >> 3;
        int st = 0, ph_e = 0, p_cnt = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            if (t >= 16) mbar_wait(&pid_free[qi], ((t - 16) >> 4) & 1);
            if (wtid == 0) {
                int p = atomicAdd(tile_ctr, 1);
                if (p == total_tiles + static_cast<int>(gridDim.x) - 1) *tile_ctr = 0;
                s_pid[qi] = p;
            }
            bar_sync_prod();
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_ready[qi]);
            if (pid >= total_tiles) { if (wtid == 0) pdl_launch(); break; }
            int pid_m, pid_n;
            decode_pid(pid, valid_npm, npn, gm, pid_m, pid_n);
            int e = eids[pid_m];
            if (e < 0) continue;
            int n_base = pid_n * 128;
            bool is_tail = (n_base + 64 >= kI);
            int32_t x_off[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int rg = pid_m * 64 + r0 + i * 16;
                int32_t sl = (rg < EM) ? stids[rg] : num_valid;
                x_off[i] = (sl < num_valid) ? ((sl >> 3) * kH + c_v8 * 8) : -1;
            }
            #pragma unroll 1
            for (int ki = 0; ki < K_ITERS; ++ki) {
                if (p_cnt >= STAGES) mbar_wait(&empty_m[st], ph_e);
                int k0 = ki * 64;
                __nv_bfloat16* sa = s_base + st * kStageElems64;
                __nv_bfloat16* sb = sa + 64 * 64;
                if (wtid == 0) {
                    if (is_tail) {
                        mbar_expect_tx(&full_tma[st], 16384u);
                        tma_3d(sb, &tma_w1_64, &full_tma[st], k0, n_base, e);
                        tma_3d(sb + 4096, &tma_w1_64, &full_tma[st], k0, n_base + kI, e);
                    } else {
                        mbar_expect_tx(&full_tma[st], 32768u);
                        tma_3d(sb, &tma_w1_128, &full_tma[st], k0, n_base, e);
                        tma_3d(sb + 8192, &tma_w1_128, &full_tma[st], k0, n_base + kI, e);
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int off = x_off[i];
                    cp_cg_zero(sa + swz128_off(r0 + i * 16, c_v8), &x[off >= 0 ? (off + k0) : 0], off >= 0);
                }
                mbar_cp_async_arrive(&full_a[st]);
                p_cnt++;
                if (++st == STAGES) { st = 0; if (p_cnt > STAGES) ph_e ^= 1; }
            }
        }
    } else {
        const uint32_t s_base_u32 = smem_u32(s_base);
        const uint32_t da0 = (s_base_u32 >> 4) & 0x3FFFu;
        const uint32_t db0 = ((s_base_u32 + static_cast<uint32_t>(64 * 64 * 2)) >> 4) & 0x3FFFu;
        const int warp = wtid >> 5, lane = wtid & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
        int st = 0, sp = 0, ph = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            mbar_wait(&pid_ready[qi], (t >> 4) & 1);
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_free[qi]);
            if (pid >= total_tiles) break;
            int pid_m, pid_n;
            decode_pid(pid, valid_npm, npn, gm, pid_m, pid_n);
            int e = eids[pid_m];
            int n_base = pid_n * 128;
            bool is_tail = (n_base + 64 >= kI);
            if (e < 0) {
                int n_v8 = is_tail ? 8 : 16;
                for (int i = wtid; i < 64 * n_v8; i += 128) {
                    int r = i / n_v8, c8 = (i % n_v8) << 3;
                    st_cs_int4(reinterpret_cast<int4*>(&c2_sort[static_cast<int64_t>(pid_m * 64 + r) * kI + n_base + c8]), make_int4(0, 0, 0, 0));
                }
                continue;
            }
            if (is_tail) {
                float acc[64];
                mbar_wait(&full_tma[st], ph); mbar_wait(&full_a[st], ph);
                { uint32_t off = static_cast<uint32_t>(st) * kStageStep64; wgmma_m64n128k64_ss<0>(acc, da0 + off, db0 + off); }
                sp = st; if (++st == STAGES) { st = 0; ph ^= 1; }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    mbar_wait(&full_tma[st], ph); mbar_wait(&full_a[st], ph);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep64;
                    wgmma_m64n128k64_ss<1>(acc, da0 + off, db0 + off);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[sp]);
                    sp = st; if (++st == STAGES) { st = 0; ph ^= 1; }
                }
                wgmma_wait<0>(); wgmma_fence_acc128(acc);
                if (wtid == 0) mbar_arrive(&empty_m[sp]);
                bar_sync_wg(0);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c = j * 8 + (lane & 3) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[32+4*j+0], acc[32+4*j+1]);
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[32+4*j+2], acc[32+4*j+3]);
                }
                bar_sync_wg(0);
                const int col_v8 = wtid & 7, row_base = wtid >> 3;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = row_base + i * 16;
                    *reinterpret_cast<int4*>(&c2_sort[static_cast<int64_t>(pid_m * 64 + r) * kI + n_base + col_v8 * 8]) = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + col_v8 * 8]);
                }
            } else {
                float acc[128];
                mbar_wait(&full_tma[st], ph); mbar_wait(&full_a[st], ph);
                { uint32_t off = static_cast<uint32_t>(st) * kStageStep64; wgmma_m64n256k64_ss<0>(acc, da0 + off, db0 + off); }
                sp = st; if (++st == STAGES) { st = 0; ph ^= 1; }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    mbar_wait(&full_tma[st], ph); mbar_wait(&full_a[st], ph);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep64;
                    wgmma_m64n256k64_ss<1>(acc, da0 + off, db0 + off);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[sp]);
                    sp = st; if (++st == STAGES) { st = 0; ph ^= 1; }
                }
                wgmma_wait<0>(); wgmma_fence_acc256(acc);
                if (wtid == 0) mbar_arrive(&empty_m[sp]);
                bar_sync_wg(0);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    int c = j * 8 + (lane & 3) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[64+4*j+0], acc[64+4*j+1]);
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[64+4*j+2], acc[64+4*j+3]);
                }
                bar_sync_wg(0);
                const int col_v8 = wtid & 15, row_base = wtid >> 4;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int r = row_base + i * 8;
                    *reinterpret_cast<int4*>(&c2_sort[static_cast<int64_t>(pid_m * 64 + r) * kI + n_base + col_v8 * 8]) = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + col_v8 * 8]);
                }
            }
        }
    }
#endif
}

// ============================================================================
// Kernel 2: Persistent 132-SM BM=64 2-WG STAGES=5 w2 (ovl meta + dyn sched)
// ============================================================================
__global__ __launch_bounds__(256, 1)
void w2_bm64_2wg_p5_ovl_dyn_kernel(
    __nv_bfloat16* __restrict__ cache3,
    const __grid_constant__ CUtensorMap tma_a_64,
    const __grid_constant__ CUtensorMap tma_w2_256,
    const float* __restrict__ wts,
    const int32_t* __restrict__ stids,
    const int32_t* __restrict__ eids,
    const int32_t* __restrict__ npp,
    int32_t* __restrict__ tile_ctr,
    int EM, int num_valid, int gm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 5, npn = 11, K_ITERS = kI / 64, OUT_STRIDE = 72;
    const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
    const int valid_npm = min((EM + 63) >> 6, (*npp + 63) >> 6);
    const int total_tiles = valid_npm * npn;

    __shared__ int32_t s_sl[2][64];
    __shared__ float s_wt[2][64];
    __shared__ alignas(8) uint64_t full_m[STAGES], empty_m[STAGES];
    __shared__ int32_t s_pid[16];
    __shared__ alignas(8) uint64_t pid_ready[16], pid_free[16];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full_m[s], 1); mbar_init(&empty_m[s], 1); }
        #pragma unroll
        for (int q = 0; q < 16; ++q) { mbar_init(&pid_ready[q], 1); mbar_init(&pid_free[q], 1); }
        mbar_fence_init();
    }
    __syncthreads();

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    __nv_bfloat16* s_out = s_base + STAGES * kStageElems64;

    if (wg == 1) {
        if (wtid == 0) {
            int p_st = 0, p_ph_e = 0, p_cnt = 0;
            bool waited = false;
            for (int t = 0; ; ++t) {
                int qi = t & 15;
                if (t >= 16) mbar_wait(&pid_free[qi], ((t - 16) >> 4) & 1);
                int pid = atomicAdd(tile_ctr, 1);
                if (pid == total_tiles + static_cast<int>(gridDim.x) - 1) *tile_ctr = 0;
                s_pid[qi] = pid;
                mbar_arrive(&pid_ready[qi]);
                if (pid >= total_tiles) { if (!waited) pdl_wait_all(); pdl_launch(); break; }
                int pid_m, pid_n;
                decode_pid(pid, valid_npm, npn, gm, pid_m, pid_n);
                int e = eids[pid_m];
                if (e < 0) continue;
                int n_base = pid_n * 256;
                int ki0 = 0;
                if (!waited) {
                    #pragma unroll
                    for (int s = 0; s < STAGES; ++s) {
                        __nv_bfloat16* sa = s_base + s * kStageElems64;
                        mbar_expect_tx(&full_m[s], 40960u);
                        tma_3d(sa + 64 * 64, &tma_w2_256, &full_m[s], s * 64, n_base, e);
                    }
                    pdl_wait_all();
                    waited = true;
                    #pragma unroll
                    for (int s = 0; s < STAGES; ++s) {
                        __nv_bfloat16* sa = s_base + s * kStageElems64;
                        tma_2d(sa, &tma_a_64, &full_m[s], s * 64, pid_m * 64);
                    }
                    p_cnt = STAGES; p_st = 0; p_ph_e = 0; ki0 = STAGES;
                }
                #pragma unroll 1
                for (int ki = ki0; ki < K_ITERS; ++ki) {
                    if (p_cnt >= STAGES) mbar_wait(&empty_m[p_st], p_ph_e);
                    __nv_bfloat16* sa = s_base + p_st * kStageElems64;
                    int k0 = ki * 64;
                    mbar_expect_tx(&full_m[p_st], 40960u);
                    tma_2d(sa, &tma_a_64, &full_m[p_st], k0, pid_m * 64);
                    tma_3d(sa + 64 * 64, &tma_w2_256, &full_m[p_st], k0, n_base, e);
                    p_cnt++;
                    if (++p_st == STAGES) { p_st = 0; if (p_cnt > STAGES) p_ph_e ^= 1; }
                }
            }
        }
    } else {
        const uint32_t s_base_u32 = smem_u32(s_base);
        const uint32_t da0 = (s_base_u32 >> 4) & 0x3FFFu;
        const uint32_t db0 = ((s_base_u32 + static_cast<uint32_t>(64 * 64 * 2)) >> 4) & 0x3FFFu;
        const int warp = wtid >> 5, lane = wtid & 31, r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
        const int col_v8 = wtid & 7, row_base = wtid >> 3;
        int c_st = 0, c_ph = 0, c_sp = 0;
        float acc[128];
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            mbar_wait(&pid_ready[qi], (t >> 4) & 1);
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_free[qi]);
            if (pid >= total_tiles) break;
            int pid_m, pid_n;
            decode_pid(pid, valid_npm, npn, gm, pid_m, pid_n);
            int e = eids[pid_m];
            int n_base = pid_n * 256;
            int tb = t & 1;
            if (e < 0) {
                pdl_wait_all();
                bar_sync_wg(0);
                if (wtid < 64) { int rg = pid_m * 64 + wtid; s_sl[tb][wtid] = (rg < EM) ? stids[rg] : num_valid; }
                bar_sync_wg(0);
                for (int i = wtid; i < 64 * 32; i += 128) {
                    int r = i >> 5, c8 = (i & 31) << 3, sl = s_sl[tb][r];
                    if (sl < num_valid) *reinterpret_cast<int4*>(&cache3[static_cast<int64_t>(sl) * kH + n_base + c8]) = make_int4(0, 0, 0, 0);
                }
                continue;
            }
            mbar_wait(&full_m[c_st], c_ph);
            { uint32_t off = static_cast<uint32_t>(c_st) * kStageStep64; wgmma_m64n256k64_ss<0>(acc, da0 + off, db0 + off); }
            c_sp = c_st; if (++c_st == STAGES) { c_st = 0; c_ph ^= 1; }
            for (int ki = 1; ki < K_ITERS; ++ki) {
                mbar_wait(&full_m[c_st], c_ph);
                uint32_t off = static_cast<uint32_t>(c_st) * kStageStep64;
                wgmma_m64n256k64_ss<1>(acc, da0 + off, db0 + off);
                wgmma_wait<1>();
                if (wtid == 0) mbar_arrive(&empty_m[c_sp]);
                c_sp = c_st; if (++c_st == STAGES) { c_st = 0; c_ph ^= 1; }
            }
            if (wtid < 64) {
                int rg = pid_m * 64 + wtid;
                int32_t sl = (rg < EM) ? stids[rg] : num_valid;
                s_sl[tb][wtid] = sl; s_wt[tb][wtid] = (sl < num_valid) ? wts[sl] : 0.0f;
            }
            wgmma_wait<0>(); wgmma_fence_acc256(acc);
            if (wtid == 0) mbar_arrive(&empty_m[c_sp]);
            bar_sync_wg(0);
            const float w0 = s_wt[tb][r0], w1v = s_wt[tb][r1];
            __nv_bfloat16* dst_b[4];
            uint32_t vmask = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int sl = s_sl[tb][row_base + i * 16];
                bool ok = (sl < num_valid);
                dst_b[i] = ok ? (&cache3[static_cast<int64_t>(sl) * kH + n_base + col_v8 * 8]) : nullptr;
                if (ok) vmask |= (1u << i);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q > 0) bar_sync_wg(0);
                #pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    int j = q * 8 + jj, c = jj * 8 + (lane & 3) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = __float22bfloat162_rn(make_float2(acc[4*j+0] * w0, acc[4*j+1] * w0));
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = __float22bfloat162_rn(make_float2(acc[4*j+2] * w1v, acc[4*j+3] * w1v));
                }
                bar_sync_wg(0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if ((vmask >> i) & 1u) {
                        *reinterpret_cast<int4*>(dst_b[i] + q * 64) = *reinterpret_cast<const int4*>(&s_out[(row_base + i * 16) * OUT_STRIDE + col_v8 * 8]);
                    }
                }
            }
        }
    }
#endif
}

// ============================================================================
// Kernels 3-5: Persistent 132-SM BM=128 3-WG WS w13 (tail64, dyn, 0 bar256)
// ============================================================================
template <bool TAIL_LAST, bool CS_OUT>
__global__ __launch_bounds__(384, 1)
void w13_bm128_3wg_p4_nob256_kernel(
    __nv_bfloat16* __restrict__ c2_sort,
    const __nv_bfloat16* __restrict__ x,
    const __grid_constant__ CUtensorMap tma_w1_128,
    const __grid_constant__ CUtensorMap tma_w1_64,
    const int32_t* __restrict__ stids,
    const int32_t* __restrict__ eids,
    const int32_t* __restrict__ npp,
    int32_t* __restrict__ tile_ctr,
    int EM, int num_valid, int gm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 4, npn = 6, K_ITERS = kH / 64, OUT_STRIDE = 72;
    const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;

    __shared__ alignas(8) uint64_t full_tma[STAGES], empty_m[STAGES];
    __shared__ int32_t s_pid[16];
    __shared__ alignas(8) uint64_t pid_ready[16], pid_free[16];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full_tma[s], 129); mbar_init(&empty_m[s], 2); }
        #pragma unroll
        for (int q = 0; q < 16; ++q) { mbar_init(&pid_ready[q], 1); mbar_init(&pid_free[q], 2); }
        mbar_fence_init();
    }
    pdl_wait_all();
    __syncthreads();
    const int valid_npm = min((EM + 127) >> 7, (*npp + 127) >> 7);
    const int total_tiles = valid_npm * npn;

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    __nv_bfloat16* s_out = s_base + STAGES * kStageElems;
    const uint32_t s_base_u32 = smem_u32(s_base);

    if (wg == 2) {
        wg_reg_dealloc<40>();
        const int c_v8 = wtid & 7, r0 = wtid >> 3;
        int p_step = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            if (t >= 16) mbar_wait(&pid_free[qi], ((t - 16) >> 4) & 1);
            if (wtid == 0) {
                int p = atomicAdd(tile_ctr, 1);
                if (p == total_tiles + static_cast<int>(gridDim.x) - 1) *tile_ctr = 0;
                s_pid[qi] = p;
            }
            bar_sync_prod();
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_ready[qi]);
            if (pid >= total_tiles) { if (wtid == 0) pdl_launch(); break; }
            int pid_m, pid_n;
            decode_w13_pid<TAIL_LAST>(pid, valid_npm, gm, pid_m, pid_n);
            int e = eids[pid_m];
            if (e < 0) continue;
            int n_base = pid_n * 128;
            bool is_tail = (n_base + 64 >= kI);
            int rg64 = pid_m * 128 + 64;
            bool wg1_empty = (rg64 >= EM) || (stids[rg64] >= num_valid);
            if (wg1_empty) {
                int32_t x_off[4];
                uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int rg = pid_m * 128 + r0 + i * 16;
                    int32_t sl = (rg < EM) ? stids[rg] : num_valid;
                    bool ok = (sl < num_valid);
                    x_off[i] = ok ? ((sl >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    int st = p_step & 3;
                    if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + st * kStageElems;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        if (is_tail) {
                            mbar_expect_tx(&full_tma[st], 16384u);
                            tma_3d(sb, &tma_w1_64, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 4096, &tma_w1_64, &full_tma[st], k0, n_base + kI, e);
                        } else {
                            mbar_expect_tx(&full_tma[st], 32768u);
                            tma_3d(sb, &tma_w1_128, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 8192, &tma_w1_128, &full_tma[st], k0, n_base + kI, e);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        cp_cg_zero(sa + swz128_off(r0 + i * 16, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[st]);
                    p_step++;
                }
            } else {
                int32_t x_off[8];
                uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int rg = pid_m * 128 + r0 + i * 16;
                    int32_t sl = (rg < EM) ? stids[rg] : num_valid;
                    bool ok = (sl < num_valid);
                    x_off[i] = ok ? ((sl >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    int st = p_step & 3;
                    if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + st * kStageElems;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        if (is_tail) {
                            mbar_expect_tx(&full_tma[st], 16384u);
                            tma_3d(sb, &tma_w1_64, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 4096, &tma_w1_64, &full_tma[st], k0, n_base + kI, e);
                        } else {
                            mbar_expect_tx(&full_tma[st], 32768u);
                            tma_3d(sb, &tma_w1_128, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 8192, &tma_w1_128, &full_tma[st], k0, n_base + kI, e);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int r = r0 + i * 16;
                        cp_cg_zero(sa + (r >> 6) * 4096 + swz128_off(r & 63, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[st]);
                    p_step++;
                }
            }
        }
    } else {
        wg_reg_alloc<232>();
        const uint32_t da0 = ((s_base_u32 + static_cast<uint32_t>(wg * 4096 * 2)) >> 4) & 0x3FFFu;
        const uint32_t db0 = ((s_base_u32 + static_cast<uint32_t>(128 * 64 * 2)) >> 4) & 0x3FFFu;
        const int warp = wtid >> 5, lane = wtid & 31, r0 = wg * 64 + warp * 16 + (lane >> 2), r1 = r0 + 8;
        const int col_v8 = wtid & 7, row_base = wg * 64 + (wtid >> 3);
        int c_step = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            mbar_wait(&pid_ready[qi], (t >> 4) & 1);
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_free[qi]);
            if (pid >= total_tiles) break;
            int pid_m, pid_n;
            decode_w13_pid<TAIL_LAST>(pid, valid_npm, gm, pid_m, pid_n);
            int e = eids[pid_m];
            int n_base = pid_n * 128;
            bool is_tail = (n_base + 64 >= kI);
            if (e < 0) {
                int n_v8 = is_tail ? 8 : 16;
                for (int i = wtid; i < 64 * n_v8; i += 128) {
                    int r = wg * 64 + (i / n_v8), c8 = (i % n_v8) << 3;
                    st_cs_int4(reinterpret_cast<int4*>(&c2_sort[static_cast<int64_t>(pid_m * 128 + r) * kI + n_base + c8]), make_int4(0, 0, 0, 0));
                }
                continue;
            }
            if (wg == 1) {
                int rg64 = pid_m * 128 + 64;
                if ((rg64 >= EM) || (stids[rg64] >= num_valid)) {
                    if (wtid == 0) {
                        #pragma unroll 1
                        for (int ki = 0; ki < K_ITERS; ++ki) {
                            int st = (c_step + ki) & 3;
                            uint32_t ph = ((c_step + ki) >> 2) & 1;
                            mbar_wait(&full_tma[st], ph);
                            mbar_arrive(&empty_m[st]);
                        }
                    }
                    c_step += K_ITERS;
                    bar_sync_wg(1);
                    continue;
                }
            }
            if (is_tail) {
                float acc[64];
                {
                    int st = c_step & 3; uint32_t ph = (c_step >> 2) & 1;
                    mbar_wait(&full_tma[st], ph);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                    wgmma_m64n128k64_ss<0>(acc, da0 + off, db0 + off);
                    c_step++;
                }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    int st = c_step & 3; uint32_t ph = (c_step >> 2) & 1;
                    mbar_wait(&full_tma[st], ph);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                    wgmma_m64n128k64_ss<1>(acc, da0 + off, db0 + off);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                    c_step++;
                }
                wgmma_wait<0>(); wgmma_fence_acc128(acc);
                if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                bar_sync_wg(wg);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c = j * 8 + (lane & 3) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[32+4*j+0], acc[32+4*j+1]);
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[32+4*j+2], acc[32+4*j+3]);
                }
                bar_sync_wg(wg);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = row_base + i * 16;
                    int4* dst = reinterpret_cast<int4*>(&c2_sort[static_cast<int64_t>(pid_m * 128 + r) * kI + n_base + col_v8 * 8]);
                    int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + col_v8 * 8]);
                    if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                }
            } else {
                float acc[128];
                {
                    int st = c_step & 3; uint32_t ph = (c_step >> 2) & 1;
                    mbar_wait(&full_tma[st], ph);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                    wgmma_m64n256k64_ss<0>(acc, da0 + off, db0 + off);
                    c_step++;
                }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    int st = c_step & 3; uint32_t ph = (c_step >> 2) & 1;
                    mbar_wait(&full_tma[st], ph);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                    wgmma_m64n256k64_ss<1>(acc, da0 + off, db0 + off);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                    c_step++;
                }
                wgmma_wait<0>(); wgmma_fence_acc256(acc);
                if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    bar_sync_wg(wg);
                    #pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        int j = q * 8 + jj, c = jj * 8 + (lane & 3) * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[64+4*j+0], acc[64+4*j+1]);
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[64+4*j+2], acc[64+4*j+3]);
                    }
                    bar_sync_wg(wg);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int r = row_base + i * 16;
                        int4* dst = reinterpret_cast<int4*>(&c2_sort[static_cast<int64_t>(pid_m * 128 + r) * kI + n_base + q * 64 + col_v8 * 8]);
                        int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + col_v8 * 8]);
                        if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                    }
                }
            }
        }
    }
#endif
}

// ============================================================================
// Kernels 6-7: Persistent 132-SM BM=128 3-WG WS w2 (ovl meta, 0 bar256)
// ============================================================================
template <bool WB_OUT>
__global__ __launch_bounds__(384, 1)
void w2_bm128_3wg_p4_ovl_nob256_kernel(
    __nv_bfloat16* __restrict__ cache3,
    const __grid_constant__ CUtensorMap tma_a_128,
    const __grid_constant__ CUtensorMap tma_a_64,
    const __grid_constant__ CUtensorMap tma_w2_256,
    const float* __restrict__ wts,
    const int32_t* __restrict__ stids,
    const int32_t* __restrict__ eids,
    const int32_t* __restrict__ npp,
    int32_t* __restrict__ tile_ctr,
    int EM, int num_valid, int gm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 4, npn = 11, K_ITERS = kI / 64, OUT_STRIDE = 72;
    const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;
    const int valid_npm = min((EM + 127) >> 7, (*npp + 127) >> 7);
    const int total_tiles = valid_npm * npn;

    __shared__ int32_t s_sl[128];
    __shared__ float s_wt[128];
    __shared__ alignas(8) uint64_t full_m[STAGES], empty_m[STAGES];
    __shared__ int32_t s_pid[16];
    __shared__ alignas(8) uint64_t pid_ready[16], pid_free[16];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full_m[s], 1); mbar_init(&empty_m[s], 2); }
        #pragma unroll
        for (int q = 0; q < 16; ++q) { mbar_init(&pid_ready[q], 1); mbar_init(&pid_free[q], 2); }
        mbar_fence_init();
    }
    __syncthreads();

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    __nv_bfloat16* s_out = s_base + STAGES * kStageElems;
    const uint32_t s_base_u32 = smem_u32(s_base);

    if (wg == 2) {
        wg_reg_dealloc<24>();
        if (wtid == 0) {
            int p_step = 0;
            bool waited = false;
            for (int t = 0; ; ++t) {
                int qi = t & 15;
                if (t >= 16) mbar_wait(&pid_free[qi], ((t - 16) >> 4) & 1);
                int pid = atomicAdd(tile_ctr, 1);
                if (pid == total_tiles + static_cast<int>(gridDim.x) - 1) *tile_ctr = 0;
                s_pid[qi] = pid;
                mbar_arrive(&pid_ready[qi]);
                if (pid >= total_tiles) { if (!waited) pdl_wait_all(); pdl_launch(); break; }
                int pid_m, pid_n;
                decode_pid(pid, valid_npm, npn, gm, pid_m, pid_n);
                int e = eids[pid_m];
                if (e < 0) continue;
                int rg64 = pid_m * 128 + 64;
                bool wg1_empty = (rg64 >= EM) || (stids[rg64] >= num_valid);
                int n_base = pid_n * 256;
                int ki0 = 0;
                if (!waited) {
                    uint32_t tx_b = wg1_empty ? 40960u : 49152u;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        __nv_bfloat16* sa = s_base + s * kStageElems;
                        mbar_expect_tx(&full_m[s], tx_b);
                        tma_3d(sa + 128 * 64, &tma_w2_256, &full_m[s], s * 64, n_base, e);
                    }
                    pdl_wait_all();
                    waited = true;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        __nv_bfloat16* sa = s_base + s * kStageElems;
                        if (wg1_empty) tma_2d(sa, &tma_a_64, &full_m[s], s * 64, pid_m * 128);
                        else tma_2d(sa, &tma_a_128, &full_m[s], s * 64, pid_m * 128);
                    }
                    p_step = 4; ki0 = 4;
                }
                if (wg1_empty) {
                    #pragma unroll 1
                    for (int ki = ki0; ki < K_ITERS; ++ki) {
                        int st = p_step & 3;
                        if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                        __nv_bfloat16* sa = s_base + st * kStageElems;
                        int k0 = ki * 64;
                        mbar_expect_tx(&full_m[st], 40960u);
                        tma_2d(sa, &tma_a_64, &full_m[st], k0, pid_m * 128);
                        tma_3d(sa + 128 * 64, &tma_w2_256, &full_m[st], k0, n_base, e);
                        p_step++;
                    }
                } else {
                    #pragma unroll 1
                    for (int ki = ki0; ki < K_ITERS; ++ki) {
                        int st = p_step & 3;
                        if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                        __nv_bfloat16* sa = s_base + st * kStageElems;
                        int k0 = ki * 64;
                        mbar_expect_tx(&full_m[st], 49152u);
                        tma_2d(sa, &tma_a_128, &full_m[st], k0, pid_m * 128);
                        tma_3d(sa + 128 * 64, &tma_w2_256, &full_m[st], k0, n_base, e);
                        p_step++;
                    }
                }
            }
        }
    } else {
        wg_reg_alloc<240>();
        const int warp = wtid >> 5, lane = wtid & 31, r0 = wg * 64 + warp * 16 + (lane >> 2), r1 = r0 + 8;
        const uint32_t da0 = ((s_base_u32 + static_cast<uint32_t>(wg * 4096 * 2)) >> 4) & 0x3FFFu;
        const uint32_t db0 = ((s_base_u32 + static_cast<uint32_t>(128 * 64 * 2)) >> 4) & 0x3FFFu;
        const int col_v8 = wtid & 7, row_base = wg * 64 + (wtid >> 3);
        int c_step = 0;
        float acc[128];
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            mbar_wait(&pid_ready[qi], (t >> 4) & 1);
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_free[qi]);
            if (pid >= total_tiles) break;
            int pid_m, pid_n;
            decode_pid(pid, valid_npm, npn, gm, pid_m, pid_n);
            int e = eids[pid_m];
            int n_base = pid_n * 256;
            if (e < 0) {
                pdl_wait_all();
                bar_sync_wg(wg);
                if (wtid < 64) { int r = wg * 64 + wtid; int rg = pid_m * 128 + r; s_sl[r] = (rg < EM) ? stids[rg] : num_valid; }
                bar_sync_wg(wg);
                for (int i = wtid; i < 64 * 32; i += 128) {
                    int r = wg * 64 + (i >> 5), c8 = (i & 31) << 3, sl = s_sl[r];
                    if (sl < num_valid) {
                        int4* d = reinterpret_cast<int4*>(&cache3[static_cast<int64_t>(sl) * kH + n_base + c8]);
                        if constexpr (WB_OUT) *d = make_int4(0, 0, 0, 0); else st_cs_int4(d, make_int4(0, 0, 0, 0));
                    }
                }
                continue;
            }
            if (wg == 1) {
                int rg64 = pid_m * 128 + 64;
                if ((rg64 >= EM) || (stids[rg64] >= num_valid)) {
                    if (wtid == 0) {
                        #pragma unroll 1
                        for (int ki = 0; ki < K_ITERS; ++ki) {
                            int st = (c_step + ki) & 3;
                            uint32_t ph = ((c_step + ki) >> 2) & 1;
                            mbar_wait(&full_m[st], ph);
                            mbar_arrive(&empty_m[st]);
                        }
                    }
                    c_step += K_ITERS;
                    bar_sync_wg(1);
                    continue;
                }
            }
            {
                int st = c_step & 3;
                mbar_wait(&full_m[st], (c_step >> 2) & 1);
                uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                wgmma_m64n256k64_ss<0>(acc, da0 + off, db0 + off);
                c_step++;
            }
            for (int ki = 1; ki < K_ITERS; ++ki) {
                int st = c_step & 3;
                mbar_wait(&full_m[st], (c_step >> 2) & 1);
                uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                wgmma_m64n256k64_ss<1>(acc, da0 + off, db0 + off);
                wgmma_wait<1>();
                if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                c_step++;
            }
            if (wtid < 64) {
                int r = wg * 64 + wtid;
                int rg = pid_m * 128 + r;
                int32_t sl = (rg < EM) ? stids[rg] : num_valid;
                s_sl[r] = sl; s_wt[r] = (sl < num_valid) ? wts[sl] : 0.0f;
            }
            wgmma_wait<0>(); wgmma_fence_acc256(acc);
            if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
            bar_sync_wg(wg);
            const float w0 = s_wt[r0], w1v = s_wt[r1];
            __nv_bfloat16* dst_b[4];
            uint32_t vmask = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int sl = s_sl[row_base + i * 16];
                bool ok = (sl < num_valid);
                dst_b[i] = ok ? (&cache3[static_cast<int64_t>(sl) * kH + n_base + col_v8 * 8]) : nullptr;
                if (ok) vmask |= (1u << i);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q > 0) bar_sync_wg(wg);
                #pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    int j = q * 8 + jj, c = jj * 8 + (lane & 3) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = __float22bfloat162_rn(make_float2(acc[4*j+0] * w0, acc[4*j+1] * w0));
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = __float22bfloat162_rn(make_float2(acc[4*j+2] * w1v, acc[4*j+3] * w1v));
                }
                bar_sync_wg(wg);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if ((vmask >> i) & 1u) {
                        int4* d = reinterpret_cast<int4*>(dst_b[i] + q * 64);
                        int4 v = *reinterpret_cast<const int4*>(&s_out[(row_base + i * 16) * OUT_STRIDE + col_v8 * 8]);
                        if constexpr (WB_OUT) *d = v; else st_cs_int4(d, v);
                    }
                }
            }
        }
    }
#endif
}

static std::unordered_map<uint64_t, CUtensorMap> g_tma3, g_tma2;

static CUtensorMap get_tma_3d(const void* ptr, uint64_t dk, uint64_t dn, uint64_t de, uint32_t bn, bool promo_256b = true) {
    uint64_t key = reinterpret_cast<uint64_t>(ptr) ^ (dn << 1) ^ (dk << 17) ^ (uint64_t(bn) << 33) ^ (uint64_t(promo_256b) << 49);
    auto it = g_tma3.find(key);
    if (it != g_tma3.end()) return it->second;
    CUtensorMap map{};
    cuuint64_t gdim[3] = {dk, dn, de}, gstr[2] = {dk * 2ULL, dn * dk * 2ULL};
    cuuint32_t bdim[3] = {64u, bn, 1u}, estr[3] = {1u, 1u, 1u};
    CUtensorMapL2promotion promo = promo_256b
        ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
        : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    TORCH_CHECK(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr),
                gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    return g_tma3.emplace(key, map).first->second;
}

static CUtensorMap get_tma_2d(const void* ptr, uint64_t dk, uint64_t dm, uint32_t bm) {
    uint64_t key = reinterpret_cast<uint64_t>(ptr) ^ (dm << 3) ^ (dk << 25) ^ (uint64_t(bm) << 41);
    auto it = g_tma2.find(key);
    if (it != g_tma2.end()) return it->second;
    CUtensorMap map{};
    cuuint64_t gdim[2] = {dk, dm}, gstr[1] = {dk * 2ULL};
    cuuint32_t bdim[2] = {64u, bm}, estr[2] = {1u, 1u};
    TORCH_CHECK(cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr),
                gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS);
    return g_tma2.emplace(key, map).first->second;
}

constexpr int kSmem64W13 = 5 * 40960 + 64 * 136 * 2 + 1024;  // 223,232 B
constexpr int kSmem64W2 = 5 * 40960 + 64 * 72 * 2 + 1024;    // 215,040 B
constexpr int kSmem128 = 4 * 49152 + 128 * 72 * 2 + 1024;    // 216,064 B


// ============================================================================
// v6 Hybrid Prefill: unpadded align_varlen_128_sm90 + exact-tanhf
// w13_bm128_compact_kernel (pairs with quack pp_128x176_c1x2_s8 w2,
// 2816 = 16 * 176 = 8 * (1x2) exact clusters, RoundingMode.RN, zero tanh).
// ============================================================================
template <int PARTS>
__global__ __launch_bounds__(256)
void align_varlen_128_p1_kernel(
    uint32_t* __restrict__ part_hist,
    const int32_t* __restrict__ topk_ids,
    int numel) {
    __shared__ uint32_t s_hist[128];
    const int tid = threadIdx.x;
    const int pid = blockIdx.x;
    if (tid < 128) s_hist[tid] = 0u;
    __syncthreads();

    pdl_wait_all();
    const int chunk = ((numel + PARTS - 1) / PARTS + 3) & ~3;
    const int start = pid * chunk;
    const int end = min(start + chunk, numel);

    for (int i = start + tid * 4; i + 3 < end; i += 256 * 4) {
        int4 v = *reinterpret_cast<const int4*>(topk_ids + i);
        if (static_cast<uint32_t>(v.x) < 128u) atomicAdd(&s_hist[v.x], 1u);
        if (static_cast<uint32_t>(v.y) < 128u) atomicAdd(&s_hist[v.y], 1u);
        if (static_cast<uint32_t>(v.z) < 128u) atomicAdd(&s_hist[v.z], 1u);
        if (static_cast<uint32_t>(v.w) < 128u) atomicAdd(&s_hist[v.w], 1u);
    }
    int tail_base = end & ~3;
    if (tail_base >= start && tail_base + tid < end) {
        int e = topk_ids[tail_base + tid];
        if (static_cast<uint32_t>(e) < 128u) atomicAdd(&s_hist[e], 1u);
    }
    __syncthreads();
    if (tid < 128) part_hist[pid * 128 + tid] = s_hist[tid];
    pdl_launch();
}

template <int PARTS>
__global__ __launch_bounds__(256)
void align_varlen_128_p2_kernel(
    int32_t* __restrict__ cu_seqlens,
    int32_t* __restrict__ stids_compact,
    int32_t* __restrict__ rev_idx,
    int32_t* __restrict__ tile_e,
    int32_t* __restrict__ tile_row0,
    int32_t* __restrict__ num_tiles,
    const uint32_t* __restrict__ part_hist,
    const int32_t* __restrict__ topk_ids,
    int numel) {
    __shared__ uint32_t s_base[128], s_my_off[128], s_tot[128], s_tbase[128], s_tiles[128];
    __shared__ uint32_t s_warp_tot[4], s_twarp[4];
    const int tid = threadIdx.x;
    const int pid = blockIdx.x;

    pdl_wait_all();
    if (tid < 128) {
        uint32_t pre = 0u, tot = 0u;
        #pragma unroll 8
        for (int p = 0; p < PARTS; ++p) {
            uint32_t c = __ldg(part_hist + p * 128 + tid);
            if (p < pid) pre += c;
            tot += c;
        }
        s_tot[tid] = tot;
        uint32_t tiles = (tot + 127u) >> 7;
        s_tiles[tid] = tiles;
        int lane = tid & 31, wid = tid >> 5;
        uint32_t x = tot, xt = tiles;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t nx = __shfl_up_sync(0xffffffffu, x, off);
            uint32_t nt = __shfl_up_sync(0xffffffffu, xt, off);
            if (lane >= off) { x += nx; xt += nt; }
        }
        if (lane == 31) { s_warp_tot[wid] = x; s_twarp[wid] = xt; }
        s_base[tid] = x - tot;
        s_tbase[tid] = xt - tiles;
        s_my_off[tid] = pre;
    }
    __syncthreads();

    if (tid < 128) {
        int wid = tid >> 5;
        uint32_t wpre = 0u, twpre = 0u;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wid) { wpre += s_warp_tot[w]; twpre += s_twarp[w]; }
        }
        uint32_t exp_base = s_base[tid] + wpre;
        uint32_t t_base = s_tbase[tid] + twpre;
        s_my_off[tid] = exp_base + s_my_off[tid];
        if (pid == 0) {
            cu_seqlens[tid] = static_cast<int32_t>(exp_base);
            uint32_t tot = s_tot[tid];
            uint32_t tiles = s_tiles[tid];
            if (tid == 127) {
                cu_seqlens[128] = static_cast<int32_t>(exp_base + tot);
                num_tiles[0] = static_cast<int32_t>(t_base + tiles);
            }
            for (uint32_t b = 0u; b < tiles; ++b) {
                tile_e[t_base + b] = tid;
                tile_row0[t_base + b] = static_cast<int32_t>(exp_base + (b << 7));
            }
        }
    }
    __syncthreads();

    const int chunk = ((numel + PARTS - 1) / PARTS + 3) & ~3;
    const int start = pid * chunk;
    const int end = min(start + chunk, numel);
    for (int i = start + tid; i < end; i += 256) {
        int32_t e = topk_ids[i];
        if (static_cast<uint32_t>(e) < 128u) {
            uint32_t pos = atomicAdd(&s_my_off[e], 1u);
            stids_compact[pos] = i;
            rev_idx[i] = static_cast<int32_t>(pos);
        } else {
            rev_idx[i] = -1;
        }
    }
    pdl_launch();
}

template <bool TAIL_LAST, bool CS_OUT>
__global__ __launch_bounds__(384, 1)
void w13_bm128_compact_kernel(
    __nv_bfloat16* __restrict__ c2_compact,
    const __nv_bfloat16* __restrict__ x,
    const __grid_constant__ CUtensorMap tma_w1_128,
    const __grid_constant__ CUtensorMap tma_w1_64,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ stids_compact,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_row0,
    const int32_t* __restrict__ num_tiles,
    int32_t* __restrict__ tile_ctr,
    int gm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 4, npn = 6, K_ITERS = kH / 64, OUT_STRIDE = 72;
    const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;

    __shared__ alignas(8) uint64_t full_tma[STAGES], empty_m[STAGES];
    __shared__ int32_t s_pid[16];
    __shared__ alignas(8) uint64_t pid_ready[16], pid_free[16];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full_tma[s], 129); mbar_init(&empty_m[s], 2); }
        #pragma unroll
        for (int q = 0; q < 16; ++q) { mbar_init(&pid_ready[q], 1); mbar_init(&pid_free[q], 2); }
        mbar_fence_init();
    }
    pdl_wait_all();
    __syncthreads();
    const int valid_npm = *num_tiles;
    const int total_tiles = valid_npm * npn;

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    __nv_bfloat16* s_out = s_base + STAGES * kStageElems;
    const uint32_t s_base_u32 = smem_u32(s_base);

    if (wg == 2) {
        wg_reg_dealloc<40>();
        const int c_v8 = wtid & 7, r0 = wtid >> 3;
        int p_step = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            if (t >= 16) mbar_wait(&pid_free[qi], ((t - 16) >> 4) & 1);
            if (wtid == 0) {
                int p = atomicAdd(tile_ctr, 1);
                if (p == total_tiles + static_cast<int>(gridDim.x) - 1) *tile_ctr = 0;
                s_pid[qi] = p;
            }
            bar_sync_prod();
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_ready[qi]);
            if (pid >= total_tiles) { if (wtid == 0) pdl_launch(); break; }
            int pid_m, pid_n;
            decode_w13_pid<TAIL_LAST>(pid, valid_npm, gm, pid_m, pid_n);
            int e = tile_e[pid_m];
            int row0 = tile_row0[pid_m];
            int row_end = cu_seqlens[e + 1];
            int n_base = pid_n * 128;
            bool is_tail = (n_base + 64 >= kI);
            bool wg1_empty = (row0 + 64 >= row_end);
            if (wg1_empty) {
                int32_t x_off[4];
                uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int rg = row0 + r0 + i * 16;
                    bool ok = (rg < row_end);
                    x_off[i] = ok ? ((stids_compact[rg] >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    int st = p_step & 3;
                    if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + st * kStageElems;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        if (is_tail) {
                            mbar_expect_tx(&full_tma[st], 16384u);
                            tma_3d(sb, &tma_w1_64, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 4096, &tma_w1_64, &full_tma[st], k0, n_base + kI, e);
                        } else {
                            mbar_expect_tx(&full_tma[st], 32768u);
                            tma_3d(sb, &tma_w1_128, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 8192, &tma_w1_128, &full_tma[st], k0, n_base + kI, e);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        cp_cg_zero(sa + swz128_off(r0 + i * 16, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[st]);
                    p_step++;
                }
            } else {
                int32_t x_off[8];
                uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int rg = row0 + r0 + i * 16;
                    bool ok = (rg < row_end);
                    x_off[i] = ok ? ((stids_compact[rg] >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    int st = p_step & 3;
                    if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + st * kStageElems;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        if (is_tail) {
                            mbar_expect_tx(&full_tma[st], 16384u);
                            tma_3d(sb, &tma_w1_64, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 4096, &tma_w1_64, &full_tma[st], k0, n_base + kI, e);
                        } else {
                            mbar_expect_tx(&full_tma[st], 32768u);
                            tma_3d(sb, &tma_w1_128, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 8192, &tma_w1_128, &full_tma[st], k0, n_base + kI, e);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int r = r0 + i * 16;
                        cp_cg_zero(sa + (r >> 6) * 4096 + swz128_off(r & 63, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[st]);
                    p_step++;
                }
            }
        }
    } else {
        wg_reg_alloc<232>();
        const uint32_t da0 = ((s_base_u32 + static_cast<uint32_t>(wg * 4096 * 2)) >> 4) & 0x3FFFu;
        const uint32_t db0 = ((s_base_u32 + static_cast<uint32_t>(128 * 64 * 2)) >> 4) & 0x3FFFu;
        const int warp = wtid >> 5, lane = wtid & 31, r0 = wg * 64 + warp * 16 + (lane >> 2), r1 = r0 + 8;
        const int col_v8 = wtid & 7, row_base = wg * 64 + (wtid >> 3);
        int c_step = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            mbar_wait(&pid_ready[qi], (t >> 4) & 1);
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_free[qi]);
            if (pid >= total_tiles) break;
            int pid_m, pid_n;
            decode_w13_pid<TAIL_LAST>(pid, valid_npm, gm, pid_m, pid_n);
            int e = tile_e[pid_m];
            int row0 = tile_row0[pid_m];
            int row_end = cu_seqlens[e + 1];
            int n_base = pid_n * 128;
            bool is_tail = (n_base + 64 >= kI);
            if (wg == 1 && row0 + 64 >= row_end) {
                if (wtid == 0) {
                    #pragma unroll 1
                    for (int ki = 0; ki < K_ITERS; ++ki) {
                        int st = (c_step + ki) & 3;
                        mbar_wait(&full_tma[st], ((c_step + ki) >> 2) & 1);
                        mbar_arrive(&empty_m[st]);
                    }
                }
                c_step += K_ITERS;
                bar_sync_wg(1);
                continue;
            }
            if (is_tail) {
                float acc[64];
                {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                    wgmma_m64n128k64_ss<0>(acc, da0 + off, db0 + off);
                    c_step++;
                }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                    wgmma_m64n128k64_ss<1>(acc, da0 + off, db0 + off);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                    c_step++;
                }
                wgmma_wait<0>(); wgmma_fence_acc128(acc);
                if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                bar_sync_wg(wg);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c = j * 8 + (lane & 3) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[32+4*j+0], acc[32+4*j+1]);
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[32+4*j+2], acc[32+4*j+3]);
                }
                bar_sync_wg(wg);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = row_base + i * 16;
                    int rg = row0 + r;
                    if (rg < row_end) {
                        int4* dst = reinterpret_cast<int4*>(&c2_compact[static_cast<int64_t>(rg) * kI + n_base + col_v8 * 8]);
                        int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + col_v8 * 8]);
                        if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                    }
                }
            } else {
                float acc[128];
                {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                    wgmma_m64n256k64_ss<0>(acc, da0 + off, db0 + off);
                    c_step++;
                }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep;
                    wgmma_m64n256k64_ss<1>(acc, da0 + off, db0 + off);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                    c_step++;
                }
                wgmma_wait<0>(); wgmma_fence_acc256(acc);
                if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    bar_sync_wg(wg);
                    #pragma unroll
                    for (int jj = 0; jj < 8; ++jj) {
                        int j = q * 8 + jj, c = jj * 8 + (lane & 3) * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[64+4*j+0], acc[64+4*j+1]);
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[64+4*j+2], acc[64+4*j+3]);
                    }
                    bar_sync_wg(wg);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int r = row_base + i * 16;
                        int rg = row0 + r;
                        if (rg < row_end) {
                            int4* dst = reinterpret_cast<int4*>(&c2_compact[static_cast<int64_t>(rg) * kI + n_base + q * 64 + col_v8 * 8]);
                            int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + col_v8 * 8]);
                            if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                        }
                    }
                }
            }
        }
    }
#endif
}


// v7 Hybrid Prefill: BN=144 (npn=5: 4x144 + 1x128 = 704, STAGES=4, -16.7% x gathers,
// strict IEEE FP32 tanhf, REG=168, STACK=0, LOCAL=0, LDL=0, STL=0).
constexpr int kStageElems144 = (128 + 288) * 64;             // 26,624 bf16 = 53,248 B (52 KB)
constexpr uint32_t kStageStep144 = (kStageElems144 * 2u) >> 4;
constexpr uint32_t kUpOff144 = (144u * 64u * 2u) >> 4;       // 1,152
constexpr int kSmem144 = 4 * (kStageElems144 * 2) + 128 * 56 * 2 + 1024;  // 228,352 B <= 231,424 B

template <bool CS_OUT>
__global__ __launch_bounds__(384, 1)
void w13_bm128_bn144_compact_kernel(
    __nv_bfloat16* __restrict__ c2_compact,
    const __nv_bfloat16* __restrict__ x,
    const __grid_constant__ CUtensorMap tma_w1_144,
    const __grid_constant__ CUtensorMap tma_w1_128,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ stids_compact,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_row0,
    const int32_t* __restrict__ num_tiles,
    int32_t* __restrict__ tile_ctr,
    int gm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 4, npn = 5, K_ITERS = kH / 64, OUT_STRIDE = 56;
    const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;

    __shared__ alignas(8) uint64_t full_tma[STAGES], empty_m[STAGES];
    __shared__ int32_t s_pid[16];
    __shared__ alignas(8) uint64_t pid_ready[16], pid_free[16];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full_tma[s], 129); mbar_init(&empty_m[s], 2); }
        #pragma unroll
        for (int q = 0; q < 16; ++q) { mbar_init(&pid_ready[q], 1); mbar_init(&pid_free[q], 2); }
        mbar_fence_init();
    }
    pdl_wait_all();
    __syncthreads();
    const int valid_npm = *num_tiles;
    const int total_tiles = valid_npm * npn;

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    __nv_bfloat16* s_out = s_base + STAGES * kStageElems144;
    const uint32_t s_base_u32 = smem_u32(s_base);

    if (wg == 2) {
        wg_reg_dealloc<40>();
        const int c_v8 = wtid & 7, r0 = wtid >> 3;
        int p_step = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            if (t >= 16) mbar_wait(&pid_free[qi], ((t - 16) >> 4) & 1);
            if (wtid == 0) {
                int p = atomicAdd(tile_ctr, 1);
                if (p == total_tiles + static_cast<int>(gridDim.x) - 1) *tile_ctr = 0;
                s_pid[qi] = p;
            }
            bar_sync_prod();
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_ready[qi]);
            if (pid >= total_tiles) { if (wtid == 0) pdl_launch(); break; }
            int num_in_grp = gm * npn;
            int gid = pid / num_in_grp;
            int fm = gid * gm;
            int gsz = min(valid_npm - fm, gm);
            int rem = pid - gid * num_in_grp;
            int pid_m = fm + rem % gsz;
            int pid_n = rem / gsz;
            int e = tile_e[pid_m];
            int row0 = tile_row0[pid_m];
            int row_end = cu_seqlens[e + 1];
            int n_base = pid_n * 144;
            bool is_tail = (pid_n == 4);
            bool wg1_empty = (row0 + 64 >= row_end);
            if (wg1_empty) {
                int32_t x_off[4];
                uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int rg = row0 + r0 + i * 16;
                    bool ok = (rg < row_end);
                    x_off[i] = ok ? ((stids_compact[rg] >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    int st = p_step & 3;
                    if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + st * kStageElems144;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        if (is_tail) {
                            mbar_expect_tx(&full_tma[st], 32768u);
                            tma_3d(sb, &tma_w1_128, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 8192, &tma_w1_128, &full_tma[st], k0, n_base + kI, e);
                        } else {
                            mbar_expect_tx(&full_tma[st], 36864u);
                            tma_3d(sb, &tma_w1_144, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 144 * 64, &tma_w1_144, &full_tma[st], k0, n_base + kI, e);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        cp_cg_zero(sa + swz128_off(r0 + i * 16, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[st]);
                    p_step++;
                }
            } else {
                int32_t x_off[8];
                uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int rg = row0 + r0 + i * 16;
                    bool ok = (rg < row_end);
                    x_off[i] = ok ? ((stids_compact[rg] >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    int st = p_step & 3;
                    if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + st * kStageElems144;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        if (is_tail) {
                            mbar_expect_tx(&full_tma[st], 32768u);
                            tma_3d(sb, &tma_w1_128, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 8192, &tma_w1_128, &full_tma[st], k0, n_base + kI, e);
                        } else {
                            mbar_expect_tx(&full_tma[st], 36864u);
                            tma_3d(sb, &tma_w1_144, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 144 * 64, &tma_w1_144, &full_tma[st], k0, n_base + kI, e);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int r = r0 + i * 16;
                        cp_cg_zero(sa + (r >> 6) * 4096 + swz128_off(r & 63, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[st]);
                    p_step++;
                }
            }
        }
    } else {
        wg_reg_alloc<232>();
        const uint32_t da0 = ((s_base_u32 + static_cast<uint32_t>(wg * 4096 * 2)) >> 4) & 0x3FFFu;
        const uint32_t db0 = ((s_base_u32 + static_cast<uint32_t>(128 * 64 * 2)) >> 4) & 0x3FFFu;
        const int warp = wtid >> 5, lane = wtid & 31, r0 = wg * 64 + warp * 16 + (lane >> 2), r1 = r0 + 8;
        const int r6 = wtid / 6, c6 = wtid - r6 * 6, row_base6 = wg * 64 + r6;
        const int col_v4 = wtid & 3, row_base4 = wg * 64 + (wtid >> 2);
        int c_step = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            mbar_wait(&pid_ready[qi], (t >> 4) & 1);
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_free[qi]);
            if (pid >= total_tiles) break;
            int num_in_grp = gm * npn;
            int gid = pid / num_in_grp;
            int fm = gid * gm;
            int gsz = min(valid_npm - fm, gm);
            int rem = pid - gid * num_in_grp;
            int pid_m = fm + rem % gsz;
            int pid_n = rem / gsz;
            int e = tile_e[pid_m];
            int row0 = tile_row0[pid_m];
            int row_end = cu_seqlens[e + 1];
            int n_base = pid_n * 144;
            bool is_tail = (pid_n == 4);
            if (wg == 1 && row0 + 64 >= row_end) {
                if (wtid == 0) {
                    #pragma unroll 1
                    for (int ki = 0; ki < K_ITERS; ++ki) {
                        int st = (c_step + ki) & 3;
                        mbar_wait(&full_tma[st], ((c_step + ki) >> 2) & 1);
                        mbar_arrive(&empty_m[st]);
                    }
                }
                c_step += K_ITERS;
                bar_sync_wg(1);
                continue;
            }
            if (is_tail) {
                float acc[128];
                {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep144;
                    wgmma_m64n256k64_ss<0>(acc, da0 + off, db0 + off);
                    c_step++;
                }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep144;
                    wgmma_m64n256k64_ss<1>(acc, da0 + off, db0 + off);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                    c_step++;
                }
                wgmma_wait<0>(); wgmma_fence_acc256(acc);
                if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                // Flush 128 cols in 3 passes (48 + 48 + 32) instead of 4x32
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    bar_sync_wg(wg);
                    #pragma unroll
                    for (int jj = 0; jj < 6; ++jj) {
                        int j = q * 6 + jj, c = jj * 8 + (lane & 3) * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[64+4*j+0], acc[64+4*j+1]);
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[64+4*j+2], acc[64+4*j+3]);
                    }
                    bar_sync_wg(wg);
                    if (wtid < 96) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int r = row_base6 + i * 16;
                            int rg = row0 + r;
                            if (rg < row_end) {
                                int4* dst = reinterpret_cast<int4*>(&c2_compact[static_cast<int64_t>(rg) * kI + n_base + q * 48 + c6 * 8]);
                                int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + c6 * 8]);
                                if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                            }
                        }
                    }
                }
                bar_sync_wg(wg);
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    int j = 12 + jj, c = jj * 8 + (lane & 3) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[64+4*j+0], acc[64+4*j+1]);
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[64+4*j+2], acc[64+4*j+3]);
                }
                bar_sync_wg(wg);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int r = row_base4 + i * 32;
                    int rg = row0 + r;
                    if (rg < row_end) {
                        int4* dst = reinterpret_cast<int4*>(&c2_compact[static_cast<int64_t>(rg) * kI + n_base + 96 + col_v4 * 8]);
                        int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + col_v4 * 8]);
                        if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                    }
                }
            } else {
                float acc_g[72], acc_u[72];
                {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep144;
                    wgmma_m64n144k64_ss_nocommit<0>(acc_g, da0 + off, db0 + off);
                    wgmma_m64n144k64_ss_commit<0>(acc_u, da0 + off, db0 + off + kUpOff144);
                    c_step++;
                }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep144;
                    wgmma_m64n144k64_ss_nocommit<1>(acc_g, da0 + off, db0 + off);
                    wgmma_m64n144k64_ss_commit<1>(acc_u, da0 + off, db0 + off + kUpOff144);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                    c_step++;
                }
                wgmma_wait<0>(); wgmma_fence_acc144(acc_g); wgmma_fence_acc144(acc_u);
                if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                #pragma unroll
                for (int q = 0; q < 3; ++q) {
                    bar_sync_wg(wg);
                    #pragma unroll
                    for (int jj = 0; jj < 6; ++jj) {
                        int j = q * 6 + jj, c = jj * 8 + (lane & 3) * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc_g[4*j+0], acc_g[4*j+1], acc_u[4*j+0], acc_u[4*j+1]);
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc_g[4*j+2], acc_g[4*j+3], acc_u[4*j+2], acc_u[4*j+3]);
                    }
                    bar_sync_wg(wg);
                    if (wtid < 96) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int r = row_base6 + i * 16;
                            int rg = row0 + r;
                            if (rg < row_end) {
                                int4* dst = reinterpret_cast<int4*>(&c2_compact[static_cast<int64_t>(rg) * kI + n_base + q * 48 + c6 * 8]);
                                int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + c6 * 8]);
                                if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                            }
                        }
                    }
                }
            }
        }
    }
#endif
}


template <bool CS_OUT = true>
__global__ __launch_bounds__(384, 1)
void w13_bm128_bn144_noncompact_kernel(
    __nv_bfloat16* __restrict__ c2_sort,
    const __nv_bfloat16* __restrict__ x,
    const __grid_constant__ CUtensorMap tma_w1_144,
    const __grid_constant__ CUtensorMap tma_w1_128,
    const int32_t* __restrict__ stids,
    const int32_t* __restrict__ eids,
    const int32_t* __restrict__ npp,
    int32_t* __restrict__ tile_ctr,
    int EM, int num_valid, int gm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 4, npn = 5, K_ITERS = kH / 64, OUT_STRIDE = 56;
    const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;

    __shared__ alignas(8) uint64_t full_tma[STAGES], empty_m[STAGES];
    __shared__ int32_t s_pid[16];
    __shared__ alignas(8) uint64_t pid_ready[16], pid_free[16];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full_tma[s], 129); mbar_init(&empty_m[s], 2); }
        #pragma unroll
        for (int q = 0; q < 16; ++q) { mbar_init(&pid_ready[q], 1); mbar_init(&pid_free[q], 2); }
        mbar_fence_init();
    }
    pdl_wait_all();
    __syncthreads();
    const int valid_npm = min((EM + 127) >> 7, (*npp + 127) >> 7);
    const int total_tiles = valid_npm * npn;

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    __nv_bfloat16* s_out = s_base + STAGES * kStageElems144;
    const uint32_t s_base_u32 = smem_u32(s_base);

    if (wg == 2) {
        wg_reg_dealloc<40>();
        const int c_v8 = wtid & 7, r0 = wtid >> 3;
        int p_step = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            if (t >= 16) mbar_wait(&pid_free[qi], ((t - 16) >> 4) & 1);
            if (wtid == 0) {
                int p = atomicAdd(tile_ctr, 1);
                if (p == total_tiles + static_cast<int>(gridDim.x) - 1) *tile_ctr = 0;
                s_pid[qi] = p;
            }
            bar_sync_prod();
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_ready[qi]);
            if (pid >= total_tiles) { if (wtid == 0) pdl_launch(); break; }
            int num_in_grp = gm * npn;
            int gid = pid / num_in_grp;
            int fm = gid * gm;
            int gsz = min(valid_npm - fm, gm);
            int rem = pid - gid * num_in_grp;
            int pid_m = fm + rem % gsz;
            int pid_n = rem / gsz;
            int e = eids[pid_m];
            int n_base = pid_n * 144;
            bool is_tail = (pid_n == 4);
            bool wg1_empty = (stids[pid_m * 128 + 64] >= num_valid);
            if (wg1_empty) {
                int32_t x_off[4];
                uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int st_id = stids[pid_m * 128 + r0 + i * 16];
                    bool ok = (st_id < num_valid);
                    x_off[i] = ok ? ((st_id >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    int st = p_step & 3;
                    if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + st * kStageElems144;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        if (is_tail) {
                            mbar_expect_tx(&full_tma[st], 32768u);
                            tma_3d(sb, &tma_w1_128, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 8192, &tma_w1_128, &full_tma[st], k0, n_base + kI, e);
                        } else {
                            mbar_expect_tx(&full_tma[st], 36864u);
                            tma_3d(sb, &tma_w1_144, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 144 * 64, &tma_w1_144, &full_tma[st], k0, n_base + kI, e);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        cp_cg_zero(sa + swz128_off(r0 + i * 16, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[st]);
                    p_step++;
                }
            } else {
                int32_t x_off[8];
                uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int st_id = stids[pid_m * 128 + r0 + i * 16];
                    bool ok = (st_id < num_valid);
                    x_off[i] = ok ? ((st_id >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    int st = p_step & 3;
                    if (p_step >= 4) mbar_wait(&empty_m[st], ((p_step - 4) >> 2) & 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + st * kStageElems144;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        if (is_tail) {
                            mbar_expect_tx(&full_tma[st], 32768u);
                            tma_3d(sb, &tma_w1_128, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 8192, &tma_w1_128, &full_tma[st], k0, n_base + kI, e);
                        } else {
                            mbar_expect_tx(&full_tma[st], 36864u);
                            tma_3d(sb, &tma_w1_144, &full_tma[st], k0, n_base, e);
                            tma_3d(sb + 144 * 64, &tma_w1_144, &full_tma[st], k0, n_base + kI, e);
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int r = r0 + i * 16;
                        cp_cg_zero(sa + (r >> 6) * 4096 + swz128_off(r & 63, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[st]);
                    p_step++;
                }
            }
        }
    } else {
        wg_reg_alloc<232>();
        const uint32_t da0 = ((s_base_u32 + static_cast<uint32_t>(wg * 4096 * 2)) >> 4) & 0x3FFFu;
        const uint32_t db0 = ((s_base_u32 + static_cast<uint32_t>(128 * 64 * 2)) >> 4) & 0x3FFFu;
        const int warp = wtid >> 5, lane = wtid & 31, r0 = wg * 64 + warp * 16 + (lane >> 2), r1 = r0 + 8;
        const int r6 = wtid / 6, c6 = wtid - r6 * 6, row_base6 = wg * 64 + r6;
        const int col_v4 = wtid & 3, row_base4 = wg * 64 + (wtid >> 2);
        int c_step = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            mbar_wait(&pid_ready[qi], (t >> 4) & 1);
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_free[qi]);
            if (pid >= total_tiles) break;
            int num_in_grp = gm * npn;
            int gid = pid / num_in_grp;
            int fm = gid * gm;
            int gsz = min(valid_npm - fm, gm);
            int rem = pid - gid * num_in_grp;
            int pid_m = fm + rem % gsz;
            int pid_n = rem / gsz;
            int row0 = pid_m * 128;
            int n_base = pid_n * 144;
            bool is_tail = (pid_n == 4);
            if (wg == 1 && stids[row0 + 64] >= num_valid) {
                if (wtid == 0) {
                    #pragma unroll 1
                    for (int ki = 0; ki < K_ITERS; ++ki) {
                        int st = (c_step + ki) & 3;
                        mbar_wait(&full_tma[st], ((c_step + ki) >> 2) & 1);
                        mbar_arrive(&empty_m[st]);
                    }
                }
                c_step += K_ITERS;
                bar_sync_wg(1);
                continue;
            }
            if (is_tail) {
                float acc[128];
                {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep144;
                    wgmma_m64n256k64_ss<0>(acc, da0 + off, db0 + off);
                    c_step++;
                }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep144;
                    wgmma_m64n256k64_ss<1>(acc, da0 + off, db0 + off);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                    c_step++;
                }
                wgmma_wait<0>(); wgmma_fence_acc256(acc);
                if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    bar_sync_wg(wg);
                    #pragma unroll
                    for (int jj = 0; jj < 6; ++jj) {
                        int j = q * 6 + jj, c = jj * 8 + (lane & 3) * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[64+4*j+0], acc[64+4*j+1]);
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[64+4*j+2], acc[64+4*j+3]);
                    }
                    bar_sync_wg(wg);
                    if (wtid < 96) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int r = row_base6 + i * 16;
                            int rg = row0 + r;
                            if (rg < EM) {
                                int4* dst = reinterpret_cast<int4*>(&c2_sort[static_cast<int64_t>(rg) * kI + n_base + q * 48 + c6 * 8]);
                                int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + c6 * 8]);
                                if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                            }
                        }
                    }
                }
                bar_sync_wg(wg);
                #pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    int j = 12 + jj, c = jj * 8 + (lane & 3) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+0], acc[4*j+1], acc[64+4*j+0], acc[64+4*j+1]);
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc[4*j+2], acc[4*j+3], acc[64+4*j+2], acc[64+4*j+3]);
                }
                bar_sync_wg(wg);
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int r = row_base4 + i * 32;
                    int rg = row0 + r;
                    if (rg < EM) {
                        int4* dst = reinterpret_cast<int4*>(&c2_sort[static_cast<int64_t>(rg) * kI + n_base + 96 + col_v4 * 8]);
                        int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + col_v4 * 8]);
                        if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                    }
                }
            } else {
                float acc_g[72], acc_u[72];
                {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep144;
                    wgmma_m64n144k64_ss_nocommit<0>(acc_g, da0 + off, db0 + off);
                    wgmma_m64n144k64_ss_commit<0>(acc_u, da0 + off, db0 + off + kUpOff144);
                    c_step++;
                }
                for (int ki = 1; ki < K_ITERS; ++ki) {
                    int st = c_step & 3;
                    mbar_wait(&full_tma[st], (c_step >> 2) & 1);
                    uint32_t off = static_cast<uint32_t>(st) * kStageStep144;
                    wgmma_m64n144k64_ss_nocommit<1>(acc_g, da0 + off, db0 + off);
                    wgmma_m64n144k64_ss_commit<1>(acc_u, da0 + off, db0 + off + kUpOff144);
                    wgmma_wait<1>();
                    if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                    c_step++;
                }
                wgmma_wait<0>(); wgmma_fence_acc144(acc_g); wgmma_fence_acc144(acc_u);
                if (wtid == 0) mbar_arrive(&empty_m[(c_step - 1) & 3]);
                #pragma unroll
                for (int q = 0; q < 3; ++q) {
                    bar_sync_wg(wg);
                    #pragma unroll
                    for (int jj = 0; jj < 6; ++jj) {
                        int j = q * 6 + jj, c = jj * 8 + (lane & 3) * 2;
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc_g[4*j+0], acc_g[4*j+1], acc_u[4*j+0], acc_u[4*j+1]);
                        *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc_g[4*j+2], acc_g[4*j+3], acc_u[4*j+2], acc_u[4*j+3]);
                    }
                    bar_sync_wg(wg);
                    if (wtid < 96) {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int r = row_base6 + i * 16;
                            int rg = row0 + r;
                            if (rg < EM) {
                                int4* dst = reinterpret_cast<int4*>(&c2_sort[static_cast<int64_t>(rg) * kI + n_base + q * 48 + c6 * 8]);
                                int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + c6 * 8]);
                                if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                            }
                        }
                    }
                }
            }
        }
    }
#endif
}


static constexpr int kStageElems176 = 128 * 64 + 2 * 176 * 64;
static constexpr uint32_t kStageStep176 = (kStageElems176 * 2) >> 4;
static constexpr uint32_t kUpOff176 = (176 * 64 * 2) >> 4;
static constexpr int kSmem176 = 1024 + 3 * kStageElems176 * 2 + 128 * 56 * 2;

template <bool CS_OUT = true>
__global__ __launch_bounds__(384, 1)
void w13_bm128_bn176_s3_compact_kernel(
    __nv_bfloat16* __restrict__ c2_compact,
    const __nv_bfloat16* __restrict__ x,
    const __grid_constant__ CUtensorMap tma_w1_176,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ stids_compact,
    const int32_t* __restrict__ tile_e,
    const int32_t* __restrict__ tile_row0,
    const int32_t* __restrict__ num_tiles,
    int32_t* __restrict__ tile_ctr,
    int gm) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 3, npn = 4, K_ITERS = kH / 64, OUT_STRIDE = 56;
    const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127;

    __shared__ alignas(8) uint64_t full_tma[STAGES], empty_m[STAGES];
    __shared__ int32_t s_pid[16];
    __shared__ alignas(8) uint64_t pid_ready[16], pid_free[16];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) { mbar_init(&full_tma[s], 129); mbar_init(&empty_m[s], 2); }
        #pragma unroll
        for (int q = 0; q < 16; ++q) { mbar_init(&pid_ready[q], 1); mbar_init(&pid_free[q], 2); }
        mbar_fence_init();
    }
    pdl_wait_all();
    __syncthreads();
    const int valid_npm = *num_tiles;
    const int total_tiles = valid_npm * npn;

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    __nv_bfloat16* s_out = s_base + STAGES * kStageElems176;
    const uint32_t s_base_u32 = smem_u32(s_base);

    if (wg == 2) {
        wg_reg_dealloc<40>();
        const int c_v8 = wtid & 7, r0 = wtid >> 3;
        int p_st = 0, p_ph = 0, p_started = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            if (t >= 16) mbar_wait(&pid_free[qi], ((t - 16) >> 4) & 1);
            if (wtid == 0) {
                int p = atomicAdd(tile_ctr, 1);
                if (p == total_tiles + static_cast<int>(gridDim.x) - 1) *tile_ctr = 0;
                s_pid[qi] = p;
            }
            bar_sync_prod();
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_ready[qi]);
            if (pid >= total_tiles) { if (wtid == 0) pdl_launch(); break; }
            int num_in_grp = gm * npn;
            int gid = pid / num_in_grp;
            int fm = gid * gm;
            int gsz = min(valid_npm - fm, gm);
            int rem = pid - gid * num_in_grp;
            int pid_m = fm + rem % gsz;
            int pid_n = rem / gsz;
            int e = tile_e[pid_m];
            int row0 = tile_row0[pid_m];
            int row_end = cu_seqlens[e + 1];
            int n_base = pid_n * 176;
            bool wg1_empty = (row0 + 64 >= row_end);
            if (wg1_empty) {
                int32_t x_off[4]; uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int rg = row0 + r0 + i * 16;
                    bool ok = (rg < row_end);
                    x_off[i] = ok ? ((stids_compact[rg] >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    if (p_started >= STAGES) mbar_wait(&empty_m[p_st], p_ph ^ 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + p_st * kStageElems176;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        mbar_expect_tx(&full_tma[p_st], 45056u);
                        tma_3d(sb, &tma_w1_176, &full_tma[p_st], k0, n_base, e);
                        tma_3d(sb + 176 * 64, &tma_w1_176, &full_tma[p_st], k0, n_base + kI, e);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        cp_cg_zero(sa + swz128_off(r0 + i * 16, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[p_st]);
                    p_started++;
                    if (++p_st == STAGES) { p_st = 0; p_ph ^= 1; }
                }
            } else {
                int32_t x_off[8]; uint32_t x_vmask = 0u;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int rg = row0 + r0 + i * 16;
                    bool ok = (rg < row_end);
                    x_off[i] = ok ? ((stids_compact[rg] >> 3) * kH + c_v8 * 8) : 0;
                    if (ok) x_vmask |= (1u << i);
                }
                #pragma unroll 1
                for (int ki = 0; ki < K_ITERS; ++ki) {
                    if (p_started >= STAGES) mbar_wait(&empty_m[p_st], p_ph ^ 1);
                    int k0 = ki * 64;
                    __nv_bfloat16* sa = s_base + p_st * kStageElems176;
                    __nv_bfloat16* sb = sa + 128 * 64;
                    if (wtid == 0) {
                        mbar_expect_tx(&full_tma[p_st], 45056u);
                        tma_3d(sb, &tma_w1_176, &full_tma[p_st], k0, n_base, e);
                        tma_3d(sb + 176 * 64, &tma_w1_176, &full_tma[p_st], k0, n_base + kI, e);
                    }
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int r = r0 + i * 16;
                        cp_cg_zero(sa + (r >> 6) * 4096 + swz128_off(r & 63, c_v8), &x[x_off[i] + k0], (x_vmask >> i) & 1u);
                    }
                    mbar_cp_async_arrive(&full_tma[p_st]);
                    p_started++;
                    if (++p_st == STAGES) { p_st = 0; p_ph ^= 1; }
                }
            }
        }
    } else {
        wg_reg_alloc<232>();
        const uint32_t da0 = ((s_base_u32 + static_cast<uint32_t>(wg * 4096 * 2)) >> 4) & 0x3FFFu;
        const uint32_t db0 = ((s_base_u32 + static_cast<uint32_t>(128 * 64 * 2)) >> 4) & 0x3FFFu;
        const int warp = wtid >> 5, lane = wtid & 31, r0 = wg * 64 + warp * 16 + (lane >> 2), r1 = r0 + 8;
        const int r6 = wtid / 6, c6 = wtid - r6 * 6, row_base6 = wg * 64 + r6;
        const int col_v4 = wtid & 3, row_base4 = wg * 64 + (wtid >> 2);
        int c_st = 0, c_ph = 0;
        for (int t = 0; ; ++t) {
            int qi = t & 15;
            mbar_wait(&pid_ready[qi], (t >> 4) & 1);
            int pid = s_pid[qi];
            if (wtid == 0) mbar_arrive(&pid_free[qi]);
            if (pid >= total_tiles) break;
            int num_in_grp = gm * npn;
            int gid = pid / num_in_grp;
            int fm = gid * gm;
            int gsz = min(valid_npm - fm, gm);
            int rem = pid - gid * num_in_grp;
            int pid_m = fm + rem % gsz;
            int pid_n = rem / gsz;
            int e = tile_e[pid_m];
            int row0 = tile_row0[pid_m];
            int row_end = cu_seqlens[e + 1];
            int n_base = pid_n * 176;
            if (wg == 1 && row0 + 64 >= row_end) {
                if (wtid == 0) {
                    int s = c_st, p = c_ph;
                    #pragma unroll 1
                    for (int ki = 0; ki < K_ITERS; ++ki) {
                        mbar_wait(&full_tma[s], p);
                        mbar_arrive(&empty_m[s]);
                        if (++s == STAGES) { s = 0; p ^= 1; }
                    }
                }
                c_st += 2;
                if (c_st >= STAGES) { c_st -= STAGES; c_ph ^= 1; }
                bar_sync_wg(1);
                continue;
            }
            float acc_g[88], acc_u[88];
            int prev_st = c_st;
            {
                mbar_wait(&full_tma[c_st], c_ph);
                uint32_t off = static_cast<uint32_t>(c_st) * kStageStep176;
                wgmma_m64n176k64_ss_nocommit<0>(acc_g, da0 + off, db0 + off);
                wgmma_m64n176k64_ss_commit<0>(acc_u, da0 + off, db0 + off + kUpOff176);
                prev_st = c_st;
                if (++c_st == STAGES) { c_st = 0; c_ph ^= 1; }
            }
            for (int ki = 1; ki < K_ITERS; ++ki) {
                mbar_wait(&full_tma[c_st], c_ph);
                uint32_t off = static_cast<uint32_t>(c_st) * kStageStep176;
                wgmma_m64n176k64_ss_nocommit<1>(acc_g, da0 + off, db0 + off);
                wgmma_m64n176k64_ss_commit<1>(acc_u, da0 + off, db0 + off + kUpOff176);
                wgmma_wait<1>();
                if (wtid == 0) mbar_arrive(&empty_m[prev_st]);
                prev_st = c_st;
                if (++c_st == STAGES) { c_st = 0; c_ph ^= 1; }
            }
            wgmma_wait<0>(); wgmma_fence_acc176(acc_g); wgmma_fence_acc176(acc_u);
            if (wtid == 0) mbar_arrive(&empty_m[prev_st]);
            #pragma unroll
            for (int q = 0; q < 3; ++q) {
                bar_sync_wg(wg);
                #pragma unroll
                for (int jj = 0; jj < 6; ++jj) {
                    int j = q * 6 + jj, c = jj * 8 + (lane & 3) * 2;
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc_g[4*j+0], acc_g[4*j+1], acc_u[4*j+0], acc_u[4*j+1]);
                    *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc_g[4*j+2], acc_g[4*j+3], acc_u[4*j+2], acc_u[4*j+3]);
                }
                bar_sync_wg(wg);
                if (wtid < 96) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int r = row_base6 + i * 16;
                        int rg = row0 + r;
                        if (rg < row_end) {
                            int4* dst = reinterpret_cast<int4*>(&c2_compact[static_cast<int64_t>(rg) * kI + n_base + q * 48 + c6 * 8]);
                            int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + c6 * 8]);
                            if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                        }
                    }
                }
            }
            bar_sync_wg(wg);
            #pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                int j = 18 + jj, c = jj * 8 + (lane & 3) * 2;
                *reinterpret_cast<__nv_bfloat162*>(&s_out[r0 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc_g[4*j+0], acc_g[4*j+1], acc_u[4*j+0], acc_u[4*j+1]);
                *reinterpret_cast<__nv_bfloat162*>(&s_out[r1 * OUT_STRIDE + c]) = gelu_tanh_mul_exact2(acc_g[4*j+2], acc_g[4*j+3], acc_u[4*j+2], acc_u[4*j+3]);
            }
            bar_sync_wg(wg);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int r = row_base4 + i * 32;
                int rg = row0 + r;
                if (rg < row_end) {
                    int4* dst = reinterpret_cast<int4*>(&c2_compact[static_cast<int64_t>(rg) * kI + n_base + 144 + col_v4 * 8]);
                    int4 v = *reinterpret_cast<const int4*>(&s_out[r * OUT_STRIDE + col_v4 * 8]);
                    if constexpr (CS_OUT) st_cs_int4(dst, v); else *dst = v;
                }
            }
        }
    }
#endif
}

void launch_align_and_w13_compact(
    torch::Tensor c2_compact,
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor topk_ids,
    torch::Tensor part_hist,
    torch::Tensor cu_seqlens,
    torch::Tensor stids_compact,
    torch::Tensor rev_idx,
    torch::Tensor tile_e,
    torch::Tensor tile_row0,
    torch::Tensor num_tiles,
    torch::Tensor tile_ctr,
    int gm,
    bool tail_last,
    bool use_bn144 = false,
    bool use_bn176 = false) {
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    int numel = static_cast<int>(topk_ids.numel());
    if (numel <= 0) return;
    launch_pdl(align_varlen_128_p1_kernel<64>, dim3(64), dim3(256), 0, st,
               reinterpret_cast<uint32_t*>(part_hist.data_ptr()),
               topk_ids.data_ptr<int32_t>(), numel);
    launch_pdl(align_varlen_128_p2_kernel<64>, dim3(64), dim3(256), 0, st,
               cu_seqlens.data_ptr<int32_t>(), stids_compact.data_ptr<int32_t>(),
               rev_idx.data_ptr<int32_t>(), tile_e.data_ptr<int32_t>(),
               tile_row0.data_ptr<int32_t>(), num_tiles.data_ptr<int32_t>(),
               reinterpret_cast<const uint32_t*>(part_hist.data_ptr()),
               topk_ids.data_ptr<int32_t>(), numel);
    CUtensorMap m128 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 128u);
    auto* c2p = reinterpret_cast<__nv_bfloat16*>(c2_compact.data_ptr());
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    if (use_bn176) {
        CUtensorMap m176 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 176u);
        launch_pdl(w13_bm128_bn176_s3_compact_kernel<true>, dim3(132), dim3(384), kSmem176, st,
                   c2p, xp, m176, cu_seqlens.data_ptr<int32_t>(),
                   stids_compact.data_ptr<int32_t>(), tile_e.data_ptr<int32_t>(),
                   tile_row0.data_ptr<int32_t>(), num_tiles.data_ptr<int32_t>(),
                   tile_ctr.data_ptr<int32_t>(), gm);
    } else if (use_bn144) {
        CUtensorMap m144 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 144u);
        launch_pdl(w13_bm128_bn144_compact_kernel<true>, dim3(132), dim3(384), kSmem144, st,
                   c2p, xp, m144, m128, cu_seqlens.data_ptr<int32_t>(),
                   stids_compact.data_ptr<int32_t>(), tile_e.data_ptr<int32_t>(),
                   tile_row0.data_ptr<int32_t>(), num_tiles.data_ptr<int32_t>(),
                   tile_ctr.data_ptr<int32_t>(), gm);
    } else if (tail_last) {
        CUtensorMap m64 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 64u);
        launch_pdl(w13_bm128_compact_kernel<true, false>, dim3(132), dim3(384), kSmem128, st,
                   c2p, xp, m128, m64, cu_seqlens.data_ptr<int32_t>(),
                   stids_compact.data_ptr<int32_t>(), tile_e.data_ptr<int32_t>(),
                   tile_row0.data_ptr<int32_t>(), num_tiles.data_ptr<int32_t>(),
                   tile_ctr.data_ptr<int32_t>(), gm);
    } else {
        CUtensorMap m64 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 64u);
        launch_pdl(w13_bm128_compact_kernel<false, true>, dim3(132), dim3(384), kSmem128, st,
                   c2p, xp, m128, m64, cu_seqlens.data_ptr<int32_t>(),
                   stids_compact.data_ptr<int32_t>(), tile_e.data_ptr<int32_t>(),
                   tile_row0.data_ptr<int32_t>(), num_tiles.data_ptr<int32_t>(),
                   tile_ctr.data_ptr<int32_t>(), gm);
    }
}

void init_attrs() {
    auto s = [](const void* fn, int b) {
        TORCH_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, b) == cudaSuccess);
    };
    s((const void*)w13_bm64_2wg_p5_tail64_dyn_kernel, kSmem64W13);
    s((const void*)w2_bm64_2wg_p5_ovl_dyn_kernel, kSmem64W2);
    s((const void*)w13_bm128_3wg_p4_nob256_kernel<true, false>, kSmem128);
    s((const void*)w13_bm128_3wg_p4_nob256_kernel<false, true>, kSmem128);
    s((const void*)w2_bm128_3wg_p4_ovl_nob256_kernel<true>, kSmem128);
    s((const void*)w2_bm128_3wg_p4_ovl_nob256_kernel<false>, kSmem128);
    s((const void*)w13_bm128_compact_kernel<true, false>, kSmem128);
    s((const void*)w13_bm128_compact_kernel<false, true>, kSmem128);
    s((const void*)w13_bm128_bn144_compact_kernel<true>, kSmem144);
    s((const void*)w13_bm128_bn144_noncompact_kernel<true>, kSmem144);
    s((const void*)w13_bm128_bn176_s3_compact_kernel<true>, kSmem176);
}

void launch_bm64(
    torch::Tensor cache3,
    torch::Tensor c2_sort,
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor wts,
    torch::Tensor stids,
    torch::Tensor eids,
    torch::Tensor npp,
    torch::Tensor tile_ctr,
    int num_valid,
    int gm) {
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    int EM = static_cast<int>(stids.size(0));
    int npm = (EM + 63) >> 6;
    if (npm <= 0) return;
    CUtensorMap m128 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 128u);
    CUtensorMap m64 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 64u);
    CUtensorMap ma = get_tma_2d(c2_sort.data_ptr(), kI, static_cast<uint64_t>(c2_sort.size(0)), 64u);
    CUtensorMap m2 = get_tma_3d(w2.data_ptr(), kI, kH, kE, 256u);
    auto* c2p = reinterpret_cast<__nv_bfloat16*>(c2_sort.data_ptr());
    auto* c3p = reinterpret_cast<__nv_bfloat16*>(cache3.data_ptr());
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    int32_t* ctr = tile_ctr.data_ptr<int32_t>();
    launch_pdl(w13_bm64_2wg_p5_tail64_dyn_kernel, dim3(min(132, npm * 6)), dim3(256), kSmem64W13, st,
        c2p, xp, m128, m64, stids.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        npp.data_ptr<int32_t>(), ctr, EM, num_valid, gm);
    launch_pdl(w2_bm64_2wg_p5_ovl_dyn_kernel, dim3(min(132, npm * 11)), dim3(256), kSmem64W2, st,
        c3p, ma, m2, wts.data_ptr<float>(), stids.data_ptr<int32_t>(),
        eids.data_ptr<int32_t>(), npp.data_ptr<int32_t>(), ctr + 1, EM, num_valid, gm);
}

void launch_bm128(
    int w13_mode,
    int w2_dyn,
    torch::Tensor cache3,
    torch::Tensor c2_sort,
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor wts,
    torch::Tensor stids,
    torch::Tensor eids,
    torch::Tensor npp,
    torch::Tensor tile_ctr,
    int num_valid,
    int gm_w13,
    int gm_w2) {
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    int EM = static_cast<int>(stids.size(0));
    int npm = (EM + 127) >> 7;
    if (npm <= 0) return;
    CUtensorMap m128 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 128u);
    CUtensorMap m64 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 64u);
    CUtensorMap ma = get_tma_2d(c2_sort.data_ptr(), kI, static_cast<uint64_t>(c2_sort.size(0)), 128u);
    CUtensorMap ma64 = get_tma_2d(c2_sort.data_ptr(), kI, static_cast<uint64_t>(c2_sort.size(0)), 64u);
    CUtensorMap m2 = get_tma_3d(w2.data_ptr(), kI, kH, kE, 256u, false);
    auto* c2p = reinterpret_cast<__nv_bfloat16*>(c2_sort.data_ptr());
    auto* c3p = reinterpret_cast<__nv_bfloat16*>(cache3.data_ptr());
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    int32_t* ctr = tile_ctr.data_ptr<int32_t>();
    int g13 = min(132, npm * 6);
    int g2 = min(132, npm * 11);
    if (w13_mode == 3) {
        CUtensorMap m144 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 144u);
        int g13_144 = min(132, npm * 5);
        launch_pdl(w13_bm128_bn144_noncompact_kernel<true>, dim3(g13_144), dim3(384), kSmem144, st,
            c2p, xp, m144, m128, stids.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
            npp.data_ptr<int32_t>(), ctr, EM, num_valid, gm_w13);
    } else if (w13_mode == 0) {
        launch_pdl(w13_bm128_3wg_p4_nob256_kernel<true, false>, dim3(g13), dim3(384), kSmem128, st,
            c2p, xp, m128, m64, stids.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
            npp.data_ptr<int32_t>(), ctr, EM, num_valid, gm_w13);
    } else {
        launch_pdl(w13_bm128_3wg_p4_nob256_kernel<false, true>, dim3(g13), dim3(384), kSmem128, st,
            c2p, xp, m128, m64, stids.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
            npp.data_ptr<int32_t>(), ctr, EM, num_valid, gm_w13);
    }
    if (w2_dyn == 2) {
        launch_pdl(w2_bm128_3wg_p4_ovl_nob256_kernel<true>, dim3(g2), dim3(384), kSmem128, st,
            c3p, ma, ma64, m2, wts.data_ptr<float>(), stids.data_ptr<int32_t>(),
            eids.data_ptr<int32_t>(), npp.data_ptr<int32_t>(), ctr + 1, EM, num_valid, gm_w2);
    } else {
        launch_pdl(w2_bm128_3wg_p4_ovl_nob256_kernel<false>, dim3(g2), dim3(384), kSmem128, st,
            c3p, ma, ma64, m2, wts.data_ptr<float>(), stids.data_ptr<int32_t>(),
            eids.data_ptr<int32_t>(), npp.data_ptr<int32_t>(), ctr + 1, EM, num_valid, gm_w2);
    }
}

}  // namespace gemma4_moe_prefill_sm90_v2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_attrs", &gemma4_moe_prefill_sm90_v2::init_attrs);
    m.def("launch_bm64", &gemma4_moe_prefill_sm90_v2::launch_bm64);
    m.def("launch_bm128", &gemma4_moe_prefill_sm90_v2::launch_bm128);
    m.def("launch_align_and_w13_compact", &gemma4_moe_prefill_sm90_v2::launch_align_and_w13_compact,
          py::arg("c2_compact"), py::arg("x"), py::arg("w1"), py::arg("topk_ids"),
          py::arg("part_hist"), py::arg("cu_seqlens"), py::arg("stids_compact"),
          py::arg("rev_idx"), py::arg("tile_e"), py::arg("tile_row0"),
          py::arg("num_tiles"), py::arg("tile_ctr"), py::arg("gm"),
          py::arg("tail_last"), py::arg("use_bn144") = false, py::arg("use_bn176") = false);
}
""".replace("__WGMMA_HELPERS__", _gen_wgmma_helpers())

_SRC_HASH = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def _ensure_c2_buf(dev: torch.device, rows: int = _FIXED_C2_ROWS) -> torch.Tensor:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    buf = _C2_SORT_BUFS.get(idx)
    if buf is None or buf.size(0) < rows:
        alloc_rows = max(rows, _FIXED_C2_ROWS)
        buf = torch.empty((alloc_rows, _N_HALF), dtype=torch.bfloat16, device=dev)
        _C2_SORT_BUFS[idx] = buf
    return buf


def _ensure_tile_ctr(dev: torch.device) -> torch.Tensor:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ctr = _TILE_CTRS.get(idx)
    if ctr is None:
        ctr = torch.zeros((2,), dtype=torch.int32, device=dev)
        _TILE_CTRS[idx] = ctr
    return ctr


def _get_c2_sort_buf(
    scratch: torch.Tensor | None,
    intermediate_cache3: torch.Tensor,
    hidden_states: torch.Tensor,
    em_pad: int,
) -> torch.Tensor:
    if (
        scratch is not None
        and scratch.is_contiguous()
        and scratch.dtype == torch.bfloat16
        and em_pad * _N_HALF <= scratch.numel()
        and not _tensors_overlap(scratch, intermediate_cache3)
        and not _tensors_overlap(scratch, hidden_states)
    ):
        return scratch.view(-1)[: em_pad * _N_HALF].view(em_pad, _N_HALF)
    return _ensure_c2_buf(intermediate_cache3.device, em_pad)[:em_pad]


def _get_align_fn():
    global _ALIGN_SM90_FN, _ALIGN_SM90_PROBED
    if not _ALIGN_SM90_PROBED:
        _ALIGN_SM90_PROBED = True
        try:
            from vllm._gemma4_26b_router_sm90 import moe_align_block_size_128_sm90
            _ALIGN_SM90_FN = moe_align_block_size_128_sm90
        except Exception:
            _ALIGN_SM90_FN = None
    return _ALIGN_SM90_FN


_ALIGN_EXT_CACHE = None
_ALIGN_EXT_PROBED = False
_ALIGN_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_ALIGN_DEFAULT_STIDS = 16384 * _TOPK + _E * 128


def _run_align_sm90_fast(
    topk_ids: torch.Tensor, bm: int, dev: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Zero-allocation wrapper over launch_moe_align_128_sm90 (-0.32 ms/30L eager enqueue)."""
    global _ALIGN_EXT_CACHE, _ALIGN_EXT_PROBED
    if bm not in (64, 128) or topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        return None
    numel = topk_ids.numel()
    if numel < 128:
        return None
    if not _ALIGN_EXT_PROBED:
        _ALIGN_EXT_PROBED = True
        try:
            from vllm._gemma4_26b_router_sm90 import get_router_sm90_ext
            _ALIGN_EXT_CACHE = get_router_sm90_ext()
        except Exception:
            _ALIGN_EXT_CACHE = None
    rext = _ALIGN_EXT_CACHE
    if rext is None:
        try:
            from vllm._gemma4_26b_router_sm90 import get_router_sm90_ext
            rext = get_router_sm90_ext()
            _ALIGN_EXT_CACHE = rext
        except Exception:
            rext = None
    if rext is None:
        return None
    max_pad = numel + _E * (bm - 1)
    max_blks = (max_pad + bm - 1) // bm
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    entry = _ALIGN_SCRATCH.get(idx)
    if entry is None or entry[1].numel() < max_pad or entry[2].numel() < max_blks:
        if torch.cuda.is_current_stream_capturing():
            align_sm90 = _get_align_fn()
            return align_sm90(topk_ids, bm) if align_sm90 is not None else None
        alloc_st = max(max_pad, _ALIGN_DEFAULT_STIDS)
        alloc_ei = max(max_blks, (alloc_st + 63) // 64)
        ph = torch.empty((64, _E), dtype=torch.int32, device=dev)
        sb = torch.empty((alloc_st,), dtype=torch.int32, device=dev)
        eb = torch.empty((alloc_ei,), dtype=torch.int32, device=dev)
        nb = torch.empty((1,), dtype=torch.int32, device=dev)
        entry = (ph, sb, eb, nb)
        _ALIGN_SCRATCH[idx] = entry
    ph, sb, eb, nb = entry
    stids = sb[:max_pad]
    eids = eb[:max_blks]
    rext.launch_moe_align_128_sm90(stids, eids, nb, ph, topk_ids, bm)
    return stids, eids, nb


def get_moe_prefill_sm90_ext():
    global _EXT, _EXT_FAILED
    if _EXT is not None:
        return _EXT
    if _EXT_FAILED:
        return None
    if os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_SM90", "1") == "0":
        return None
    if not torch.cuda.is_available():
        _EXT_FAILED = True
        return None
    major, minor = torch.cuda.get_device_capability()
    if major != 9:
        _EXT_FAILED = True
        return None
    name = f"gemma4_26b_moe_prefill_sm90_v2_{_SRC_HASH}"
    cache_root = os.environ.get(
        "VLLM_CACHE_ROOT",
        os.path.join(os.path.expanduser("~"), ".cache", "vllm"),
    )
    build_dir = os.path.join(cache_root, "torch_extensions", name)
    os.makedirs(build_dir, exist_ok=True)
    lock_path = os.path.join(build_dir, ".build.flock")
    so_path = os.path.join(build_dir, f"{name}.so")
    try:
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if os.path.isfile(so_path):
                spec = importlib.util.spec_from_file_location(name, so_path)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
            else:
                from torch.utils.cpp_extension import load_inline
                mod = load_inline(
                    name=name,
                    cpp_sources="",
                    cuda_sources=_CUDA_SRC,
                    extra_cuda_cflags=["-O3", "-arch=sm_90a", "--expt-relaxed-constexpr"],
                    extra_ldflags=["-lcuda"],
                    build_directory=build_dir,
                    verbose=False,
                )
        mod.init_attrs()
        _EXT = mod
        if not torch.cuda.is_current_stream_capturing():
            dev = torch.device("cuda", torch.cuda.current_device())
            _ensure_c2_buf(dev)
            _ensure_tile_ctr(dev)
            _ensure_varlen_scratch(dev, _VARLEN_DEFAULT_NV)
        return _EXT
    except Exception:
        _EXT_FAILED = True
        return None


_PREFILL_DISABLED = os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_SM90", "1") == "0"

_VARLEN_DEFAULT_NV = 16384 * _TOPK
_VARLEN_SCRATCH: dict[int, tuple[torch.Tensor, ...]] = {}
_QUACK_W2_STATE: dict[int, tuple] = {}
_QUACK_W2_FAILED = False
_QUACK_GEMM_EXEC = None
_ATTACH_GATHER_OP = None
_ATTACH_GATHER_PROBED = False
_ENVS_MOD = None


def _is_hybrid_v6_enabled() -> bool:
    if os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_HYBRID_V6", "1") == "0":
        return False
    if os.environ.get("VLLM_GEMMA4_DISABLE_QUACK_SM90", "0") == "1":
        return False
    global _ENVS_MOD
    if _ENVS_MOD is None:
        try:
            import vllm.envs as _e
            _ENVS_MOD = _e
        except Exception:
            _ENVS_MOD = False
    if _ENVS_MOD and bool(getattr(_ENVS_MOD, "VLLM_BATCH_INVARIANT", False)):
        return False
    return True


def _hybrid_min_m() -> int:
    v = os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_HYBRID_MIN_M", "").strip()
    if v:
        try:
            return int(v)
        except ValueError:
            pass
    return 2560


def _get_attach_gather_op():
    global _ATTACH_GATHER_OP, _ATTACH_GATHER_PROBED
    if not _ATTACH_GATHER_PROBED:
        _ATTACH_GATHER_PROBED = True
        op = getattr(torch.ops.vllm, "gemma4_26b_attach_deferred_gather", None)
        _ATTACH_GATHER_OP = op
    elif _ATTACH_GATHER_OP is None:
        op = getattr(torch.ops.vllm, "gemma4_26b_attach_deferred_gather", None)
        if op is not None:
            _ATTACH_GATHER_OP = op
    return _ATTACH_GATHER_OP


def _ensure_varlen_scratch(dev: torch.device, nv: int) -> tuple[torch.Tensor, ...] | None:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    max_t = (nv + 127) // 128 + _E + 4
    entry = _VARLEN_SCRATCH.get(idx)
    if entry is None or entry[2].numel() < nv or entry[4].numel() < max_t:
        if torch.cuda.is_current_stream_capturing():
            return None
        alloc_nv = max(nv, _VARLEN_DEFAULT_NV)
        alloc_t = (alloc_nv + 127) // 128 + _E + 4
        ph = torch.empty((64, _E), dtype=torch.int32, device=dev)
        cu = torch.empty((_E + 1,), dtype=torch.int32, device=dev)
        stids = torch.empty((alloc_nv,), dtype=torch.int32, device=dev)
        rev = torch.empty((alloc_nv,), dtype=torch.int32, device=dev)
        te = torch.empty((alloc_t,), dtype=torch.int32, device=dev)
        tr0 = torch.empty((alloc_t,), dtype=torch.int32, device=dev)
        nt = torch.empty((1,), dtype=torch.int32, device=dev)
        entry = (ph, cu, stids, rev, te, tr0, nt)
        _VARLEN_SCRATCH[idx] = entry
    return entry


def _ensure_quack_w2_plan(dev: torch.device, w2: torch.Tensor):
    """Compile/load the single M-polymorphic static-persistent quack w2 plan:
    pp_128x176_c1x2_s8 (2816 = 16 * 176 = 8 * (1x2) exact clusters -> 100% A
    multicast hit rate regardless of expert skew/M, RoundingMode.RN, zero tanh,
    zero -use_fast_math). Never lazily compiles inside CUDAGraph capture."""
    global _QUACK_W2_FAILED, _QUACK_GEMM_EXEC
    if _QUACK_W2_FAILED:
        return None
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    st = _QUACK_W2_STATE.get(idx)
    if st is not None:
        return st
    if torch.cuda.is_current_stream_capturing():
        return None
    try:
        if "QUACK_CACHE_DIR" not in os.environ:
            vc = os.environ.get("VLLM_CACHE_ROOT", "").strip()
            qc = os.path.join(vc, "quack") if vc else os.path.expanduser("~/.cache/vllm/quack")
            os.makedirs(qc, exist_ok=True)
            os.environ["QUACK_CACHE_DIR"] = qc
        from quack.gemm_config import GemmConfig
        from quack import gemm_interface

        cfg = GemmConfig(
            tile_m=128,
            tile_n=176,
            pingpong=True,
            is_dynamic_persistent=False,
            cluster_m=1,
            cluster_n=2,
            max_swizzle_size=8,
        )
        c2_d = torch.empty((1024, _N_HALF), dtype=torch.bfloat16, device=dev)
        c3_d = torch.empty((1024, _H), dtype=torch.bfloat16, device=dev)
        cu_d = torch.zeros((_E + 1,), dtype=torch.int32, device=dev)
        dp = gemm_interface._gemm_execute(
            c2_d,
            w2.mT,
            c3_d,
            None,
            bias=None,
            alpha=1.0,
            beta=0.0,
            cu_seqlens_m=cu_d,
            cu_seqlens_k=None,
            A_idx=None,
            batch_idx_permute=None,
            add_to_output=False,
            dynamic_scheduler=False,
            config=cfg,
            rounding_mode=0,
            sr_seed=0,
            concat_layout=None,
            SFA=None,
            SFB=None,
            split_k=1,
            split_k_mode=0,
        )
        _QUACK_GEMM_EXEC = gemm_interface._gemm_execute
        st = (cfg, dp)
        _QUACK_W2_STATE[idx] = st
        return st
    except Exception:
        _QUACK_W2_FAILED = True
        return None



def try_gemma4_26b_moe_prefill_sm90(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    intermediate_cache1: torch.Tensor | None,
    intermediate_cache3: torch.Tensor,
    skip_sum: bool = False,
    expert_map: torch.Tensor | None = None,
) -> bool:
    if expert_map is not None or _PREFILL_DISABLED:
        return False
    M = int(hidden_states.shape[0])
    if M <= 96:
        return False
    if (
        hidden_states.dtype != torch.bfloat16
        or w1.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or intermediate_cache3.dtype != torch.bfloat16
        or topk_weights.dtype != torch.float32
        or hidden_states.shape[1] != _H
        or w1.shape != (_E, _W1_N, _H)
        or w2.shape != (_E, _H, _N_HALF)
        or topk_ids.shape != (M, _TOPK)
        or topk_weights.shape != (M, _TOPK)
        or not hidden_states.is_contiguous()
        or not w1.is_contiguous()
        or not w2.is_contiguous()
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
        or not intermediate_cache3.is_contiguous()
    ):
        return False
    ext = get_moe_prefill_sm90_ext()
    if ext is None:
        return False

    total = M * _TOPK
    dev = hidden_states.device
    ctr = _ensure_tile_ctr(dev)
    align_sm90 = _get_align_fn()

    if (
        skip_sum
        and M >= _hybrid_min_m()
        and topk_ids.dtype == torch.int32
        and _is_hybrid_v6_enabled()
    ):
        attach_op = _get_attach_gather_op()
        if attach_op is not None:
            vscr = _ensure_varlen_scratch(dev, total)
            qst = _ensure_quack_w2_plan(dev, w2) if vscr is not None else None
            if vscr is not None and qst is not None:
                ph, cu, stids_s, rev_s, te, tr0, nt = vscr
                rev_view = rev_s[:total]
                if attach_op(rev_view, topk_weights):
                    c2_compact = _get_c2_sort_buf(
                        intermediate_cache1, intermediate_cache3, hidden_states, total
                    )
                    use_bn176 = (
                        os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_W13_BN176", "1") != "0"
                        and (
                            M >= int(os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_W13_BN176_MIN_M", "9216"))
                            or (3584 < M <= 5120)
                        )
                    )
                    use_bn144 = (
                        not use_bn176
                        and os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_W13_BN144", "1") != "0"
                        and M >= int(os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_W13_BN144_MIN_M", "6144"))
                    )
                    tail_last = (not use_bn176) and (not use_bn144) and (3584 < M <= 5120)
                    gm_w13 = 2 if M <= 2560 else (4 if (tail_last or use_bn144 or use_bn176) else 8)
                    ext.launch_align_and_w13_compact(
                        c2_compact,
                        hidden_states,
                        w1,
                        topk_ids,
                        ph,
                        cu,
                        stids_s[:total],
                        rev_view,
                        te,
                        tr0,
                        nt,
                        ctr,
                        gm_w13,
                        tail_last,
                        use_bn144,
                        use_bn176,
                    )
                    cfg_q, dp_q = qst
                    _QUACK_GEMM_EXEC(
                        c2_compact,
                        w2.mT,
                        intermediate_cache3.view(total, _H),
                        None,
                        bias=None,
                        alpha=1.0,
                        beta=0.0,
                        cu_seqlens_m=cu,
                        cu_seqlens_k=None,
                        A_idx=None,
                        batch_idx_permute=None,
                        add_to_output=False,
                        dynamic_scheduler=False,
                        config=cfg_q,
                        rounding_mode=0,
                        sr_seed=0,
                        concat_layout=None,
                        SFA=None,
                        SFB=None,
                        split_k=1,
                        split_k_mode=0,
                        dispatch_plan=dp_q,
                    )
                    return True

    if M <= 160:  # v5_r2: BM=128 (w/ wg1_empty) beats BM=64 24/24 (475/480) on M=161..240 (eval-310876c80ba1)
        bm = 64
        res = _run_align_sm90_fast(topk_ids, bm, dev)
        if res is None and align_sm90 is not None:
            res = align_sm90(topk_ids, bm)
        if res is not None:
            stids, eids, npp = res
        else:
            from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
            stids, eids, npp = moe_align_block_size(topk_ids, bm, _E)
        em_pad = ((int(stids.numel()) + 63) // 64) * 64
        c2_sort = _get_c2_sort_buf(intermediate_cache1, intermediate_cache3, hidden_states, em_pad)
        ext.launch_bm64(
            intermediate_cache3,
            c2_sort,
            hidden_states,
            w1,
            w2,
            topk_weights,
            stids,
            eids,
            npp,
            ctr,
            total,
            4,
        )
    else:
        bm = 128
        res = _run_align_sm90_fast(topk_ids, bm, dev)
        if res is None and align_sm90 is not None:
            res = align_sm90(topk_ids, bm)
        if res is not None:
            stids, eids, npp = res
        else:
            from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
            stids, eids, npp = moe_align_block_size(topk_ids, bm, _E)
        em_pad = ((int(stids.numel()) + 127) // 128) * 128
        c2_sort = _get_c2_sort_buf(intermediate_cache1, intermediate_cache3, hidden_states, em_pad)
        use_bn144_nc = (
            os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_W13_BN144_NC", "1") != "0"
            and M >= int(os.environ.get("VLLM_GEMMA4_26B_MOE_PREFILL_W13_BN144_NC_MIN_M", "512"))
        )
        if M <= 1536:
            w13_mode = 3 if use_bn144_nc else 2  # v8: BN=144 non-compact (npn=5, CS_OUT=true, 0-ULP)
            w2_dyn = 2     # DYN_SCHED=true, WB_OUT=true (c3 L2-resident for post_ffn)
            gm_w13 = 2
            gm_w2 = 2
        elif M <= 2560:
            w13_mode = 3 if use_bn144_nc else 2  # v8: BN=144 non-compact (npn=5, CS_OUT=true, 0-ULP)
            w2_dyn = 1     # DYN_SCHED=true, WB_OUT=false
            gm_w13 = 2
            gm_w2 = 2
        elif M <= 3584:
            w13_mode = 2   # TAIL_LAST=false, CS_OUT=true
            w2_dyn = 1     # DYN_SCHED=true, WB_OUT=false
            gm_w13 = 8
            gm_w2 = 8
        elif M <= 5120:
            w13_mode = 0   # TAIL_LAST=true, CS_OUT=false
            w2_dyn = 1     # DYN_SCHED=true, WB_OUT=false
            gm_w13 = 4
            gm_w2 = 8
        elif M <= 12288:
            w13_mode = 2   # TAIL_LAST=false, CS_OUT=true
            w2_dyn = 1     # DYN_SCHED=true, WB_OUT=false (balances wg1_empty tiles!)
            gm_w13 = 8
            gm_w2 = 8
        else:
            w13_mode = 2   # TAIL_LAST=false, CS_OUT=true
            w2_dyn = 1     # DYN_SCHED=true, WB_OUT=false (balances wg1_empty tiles!)
            gm_w13 = 8
            gm_w2 = 16
        ext.launch_bm128(
            w13_mode,
            w2_dyn,
            intermediate_cache3,
            c2_sort,
            hidden_states,
            w1,
            w2,
            topk_weights,
            stids,
            eids,
            npp,
            ctr,
            total,
            gm_w13,
            gm_w2,
        )

    if not skip_sum:
        from vllm import _custom_ops as ops
        ops.moe_sum(intermediate_cache3, output)
    return True
