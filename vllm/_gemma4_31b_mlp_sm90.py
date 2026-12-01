# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a (NVIDIA H100) specialized lossless Dense MLP kernels for Gemma 4 31B.

Covers `google/gemma-4-31B-it` (`bf16`, `H=5376`, `I=21504`, `2*I=43008`) across
all batch sizes `M=1..16384+`:
  1. Decode `M=1..3`: Hopper PDL streaming GEMVs using `L2::evict_first` +
     `L2::256B`/`128B` loads and `st.global.wb` outputs (2.93-2.99 TB/s on
     `gate_up+GeGLU`, 2.76-2.83 TB/s on `down_proj`).
  2. Decode `M=4..16`:
     - `gate_up+GeGLU`: Hopper PDL `gu_ksplit_mma` (`KS=6, TN=1, STAGES=4`,
       `M=5..12`) and `gu_ksplit_nt1_mma` (`KS=12, STAGES=3`, `M=13..16`, single
       `ldmatrix_x4` loading both gate & up) with 2-stage weight-first `cp.async`
       prefetch before `griddepcontrol.wait`.
     - `down_proj` (`M=4..32`): Hopper TMA 2D (`cp.async.bulk.tensor.2d` with
       `L2::evict_first` + `L2_256B`) + WGMMA (`m64n16k64` / `m64n32k64`)
       split-K (`GRID_KS=3`, 252 CTAs = 1 wave @ 2 CTAs/SM) + PDL deterministic
       FP32 reduce (`2.06 MB` static per-device workspace, CUDAGraph-safe).
  3. Prefill `M>=17`:
     - Pre-compiled, M-polymorphic `quack` CuTe DSL Hopper TMA/WGMMA fused
       `gate_up + GeGLU(tanh)` (`concat_layout=("B",)`, `store_preact=False`,
       FP32 accumulators) eliminating the `[M, 43008]` BF16 intermediate
       (`704.6 MB` @ `M=8192`, `1.31 GiB` @ `M=16384`).
     - Pre-compiled `quack` WGMMA `down_proj` overrides at verified kTable
       winners (`4096..4112` and `8192`).
     - Streaming `gelu_tanh_and_mul_d21504_2d_kernel` (`21 x 128 = 2688` exact)
       for narrow unaligned small-`M` gaps (`129..144`, `257..320`, `385..448`,
       `513..640`, `769..896`, `1025..1408`) or when `quack` is disabled.
     - 2-way chunking for `M >= 10240` (e.g. `16384 -> 2 x 8192`), halving the
       `[M, 21504]` activation buffer (`672 -> 336 MiB` during `profile_run`)
       while also improving `M=16384` latency.

Safety & compliance:
  - Strictly lossless: `bf16` weights/activations, standard `tanhf` (no
    `tanh.approx.f32`, no `--use_fast_math`), deterministic reduction order.
  - All `cp.async` omit `L2::cache_hint` (avoids CUDA 12.8 `sm_90a` odd-UR
    `ptxas` crash); `pdl_wait_ptr` guards activation reads across
    `griddepcontrol.wait`.
  - Kill-switches:
      `VLLM_GEMMA4_31B_MLP_SM90=0` disables the entire module.
      `VLLM_GEMMA4_31B_QUACK_SM90=0` disables only `quack` prefill dispatch.
"""

from __future__ import annotations

import hashlib
import os
import sys
import threading
from typing import Any

import torch

_MLP_K = 5376
_MLP_NH = 21504
_MLP_N = 43008
_DN_MAX_M = 32
_DN_GRID_KS = 3

_DISABLED = os.environ.get("VLLM_GEMMA4_31B_MLP_SM90", "1") == "0"
_QUACK_DISABLED = (
    _DISABLED or os.environ.get("VLLM_GEMMA4_31B_QUACK_SM90", "1") == "0"
)

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <mutex>
#include <unordered_map>

namespace gemma4_31b_mlp_sm90 {

struct alignas(16) bf16x8 {
    __nv_bfloat16 v[8];
};
static_assert(sizeof(bf16x8) == 16, "bf16x8 must be 16 bytes");

__device__ __forceinline__ uint64_t make_ev1() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t h;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(h));
    return h;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ int4 ld_cs_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_cs_256b_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_cs_128b_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_nc_noa_ev1_128b(const int4* ptr, uint64_t hint) {
    int4 ret;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
        : "l"(ptr), "l"(hint));
#else
    (void)hint;
    ret = ld_cs_int4(ptr);
#endif
    return ret;
}

__device__ __forceinline__ int4 ld_nc_noa_ev1_256b(const int4* ptr, uint64_t hint) {
    int4 ret;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
        : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
        : "l"(ptr), "l"(hint));
#else
    (void)hint;
    ret = ld_cs_256b_int4(ptr);
#endif
    return ret;
}

__device__ __forceinline__ int4 ld_ca_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ void st_cs_int4(int4* ptr, const int4& v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_wb_int4(int4* ptr, const int4& v) {
    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_wb_bf16(__nv_bfloat16* p, __nv_bfloat16 vb) {
    unsigned short raw16 = __bfloat16_as_ushort(vb);
    asm volatile("st.global.wb.b16 [%0], %1;\n" :: "l"(p), "h"(raw16) : "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename T>
__device__ __forceinline__ const T* pdl_wait_ptr(const T* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" : "+l"(ptr) :: "memory");
#endif
    return ptr;
}

template <typename KernelT, typename... Args>
static inline void launch_pdl(
    KernelT kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
    cudaLaunchConfig_t cfg = {};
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

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Plain cp.async (NO L2::cache_hint — avoids CUDA 12.8 sm_90a odd-UR ptxas crash)
__device__ __forceinline__ void cp_async_ca_zero(void* smem_dst, const void* glob_src, int valid) {
    uint32_t s = smem_u32(smem_dst);
    int sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(glob_src), "r"(sz));
}

__device__ __forceinline__ void cp_async_cg_uncond(void* smem_dst, const void* glob_src) {
    uint32_t s = smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(s), "l"(glob_src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void cp_wait_rt(int n) {
    switch (n) {
        case 0: cp_async_wait<0>(); break;
        case 1: cp_async_wait<1>(); break;
        case 2: cp_async_wait<2>(); break;
        case 3: cp_async_wait<3>(); break;
        case 4: cp_async_wait<4>(); break;
        case 5: cp_async_wait<5>(); break;
        case 6: cp_async_wait<6>(); break;
        case 7: cp_async_wait<7>(); break;
        case 8: cp_async_wait<8>(); break;
        default: cp_async_wait<0>(); break;
    }
}

__device__ __forceinline__ int swz64_col(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ int swz128_off(int r, int c_v8) {
    return (r * 8 + (c_v8 ^ (r & 7))) * 8;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t s = smem_u32(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(mbar)), "r"(cnt));
}

__device__ __forceinline__ void mbar_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(smem_u32(mbar)), "r"(tx_bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
    uint32_t a = smem_u32(mbar);
    asm volatile("{\n.reg .pred P1;\nL_W:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra L_W;\n}\n"
                 :: "r"(a), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_2d_ev1(
    void* dst, const CUtensorMap* desc, uint64_t* mbar,
    int32_t c0, int32_t c1, uint64_t hint) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%3, %4}], [%2], %5;\n"
        :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(desc)), "r"(smem_u32(mbar)),
           "r"(c0), "r"(c1), "l"(hint) : "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void wgmma_fence_acc8(float (&d)[8]) {
    asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                      "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) :: "memory");
}

__device__ __forceinline__ void wgmma_fence_acc16(float (&d)[16]) {
    asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                      "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
                      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) :: "memory");
}

template <int SD0>
__device__ __forceinline__ void wgmma_m64n16k64_ss(float (&d)[8], uint32_t da_lo, uint32_t db_lo) {
    wgmma_fence_acc8(d);
    asm volatile(
        "{\n.reg .u32 a0, b0, hi;\n.reg .u64 ta, tb;\n"
        "mov.u32 hi, 0x40000040;\nmov.u32 a0, %8;\nmov.u32 b0, %9;\n"
        "wgmma.fence.sync.aligned;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, ta, tb, %10, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, ta, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, ta, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, ta, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc8(d);
}

template <int SD0>
__device__ __forceinline__ void wgmma_m64n32k64_ss(float (&d)[16], uint32_t da_lo, uint32_t db_lo) {
    wgmma_fence_acc16(d);
    asm volatile(
        "{\n.reg .u32 a0, b0, hi;\n.reg .u64 ta, tb;\n"
        "mov.u32 hi, 0x40000040;\nmov.u32 a0, %16;\nmov.u32 b0, %17;\n"
        "wgmma.fence.sync.aligned;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, ta, tb, %18, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, ta, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, ta, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, ta, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc16(d);
}
#endif

__device__ __forceinline__ __nv_bfloat16 exact_vllm_gelu_tanh_mul(float g_in, float u_in) {
    float g = __bfloat162float(__float2bfloat16_rn(g_in));
    float u = __bfloat162float(__float2bfloat16_rn(u_in));
    constexpr float kBeta = 0.7978845608028654f;
    constexpr float kKappa = 0.044715f;
    float inner = kBeta * (g + kKappa * g * g * g);
    float act = 0.5f * g * (1.0f + tanhf(inner));
    return __float2bfloat16_rn(act * u);
}

// =========================================================================
// 1. M=1..4 Fused gate_up + GeGLU streaming GEMV (K=5376, K8=672) + PDL
// =========================================================================
template <int M_VAL, int ROWS, int TPR, int UNROLL, int LD_MODE>
__global__ void gu_gemv_k5376_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    int nh) {
    constexpr int K = 5376, K8 = 672, STEP = TPR * UNROLL;
    constexpr int N_IT = (K8 + STEP - 1) / STEP;
    constexpr bool EXACT = (K8 % STEP == 0);
    constexpr int WPR = TPR / 32;

    const int tid = threadIdx.x;
    const int row_in_cta = tid / TPR;
    const int lane_in_row = tid % TPR;
    const int row = blockIdx.x * ROWS + row_in_cta;
    if (row >= nh) return;

    const uint64_t hint = make_ev1();
    const int4* wg8 = reinterpret_cast<const int4*>(w_gate + static_cast<int64_t>(row) * K);
    const int4* wu8 = reinterpret_cast<const int4*>(w_up + static_cast<int64_t>(row) * K);
    auto ld_w = [&](const int4* p) -> int4 {
        if constexpr (LD_MODE == 0) return ld_cs_256b_int4(p);
        else if constexpr (LD_MODE == 1) return ld_nc_noa_ev1_128b(p, hint);
        else if constexpr (LD_MODE == 3) return ld_cs_128b_int4(p);
        else return ld_nc_noa_ev1_256b(p, hint);
    };

    int4 vg0[UNROLL], vu0[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        int idx = lane_in_row + u * TPR;
        if (EXACT || idx < K8) {
            vg0[u] = ld_w(wg8 + idx);
            vu0[u] = ld_w(wu8 + idx);
        }
    }

    const __nv_bfloat16* x_ready = pdl_wait_ptr(x);

    float g[M_VAL], uv[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) { g[m] = 0.f; uv[m] = 0.f; }

    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int base = lane_in_row + it * STEP;
        int4 vg[UNROLL], vu[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                vg[u] = (it == 0) ? vg0[u] : ld_w(wg8 + idx);
                vu[u] = (it == 0) ? vu0[u] : ld_w(wu8 + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                const __nv_bfloat162* wg2 = reinterpret_cast<const __nv_bfloat162*>(&vg[u]);
                const __nv_bfloat162* wu2 = reinterpret_cast<const __nv_bfloat162*>(&vu[u]);
                float2 fg[4], fu[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    fg[c] = __bfloat1622float2(wg2[c]);
                    fu[c] = __bfloat1622float2(wu2[c]);
                }
                #pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    int4 vx = ld_ca_int4(reinterpret_cast<const int4*>(x_ready + m * K) + idx);
                    const __nv_bfloat162* ax = reinterpret_cast<const __nv_bfloat162*>(&vx);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float2 fx = __bfloat1622float2(ax[c]);
                        g[m]  = fmaf(fx.x, fg[c].x, fmaf(fx.y, fg[c].y, g[m]));
                        uv[m] = fmaf(fx.x, fu[c].x, fmaf(fx.y, fu[c].y, uv[m]));
                    }
                }
            }
        }
    }

    pdl_launch_dependents();

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            g[m]  += __shfl_xor_sync(0xffffffffu, g[m], off, 32);
            uv[m] += __shfl_xor_sync(0xffffffffu, uv[m], off, 32);
        }
    }

    if constexpr (WPR == 1) {
        if (lane_in_row == 0) {
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                st_wb_bf16(&out[static_cast<int64_t>(m) * nh + row],
                           exact_vllm_gelu_tanh_mul(g[m], uv[m]));
            }
        }
    } else {
        __shared__ float sm_g[ROWS][M_VAL][WPR];
        __shared__ float sm_u[ROWS][M_VAL][WPR];
        const int w = lane_in_row >> 5, l = lane_in_row & 31;
        if (l == 0) {
            #pragma unroll
            for (int m = 0; m < M_VAL; ++m) {
                sm_g[row_in_cta][m][w] = g[m];
                sm_u[row_in_cta][m][w] = uv[m];
            }
        }
        __syncthreads();
        if (w == 0 && l < M_VAL) {
            float sg = 0.f, su = 0.f;
            #pragma unroll
            for (int i = 0; i < WPR; ++i) {
                sg += sm_g[row_in_cta][l][i];
                su += sm_u[row_in_cta][l][i];
            }
            st_wb_bf16(&out[static_cast<int64_t>(l) * nh + row],
                       exact_vllm_gelu_tanh_mul(sg, su));
        }
    }
}

// Zero-loop 1-shot 672-thread (21 exact warps, 1 int4/thread) M=1..2 gate_up GEMV.
// LD_MODE: 0=cs.256B, 1=nc.ev1.128B, 2=nc.ev1.256B, 3=cs.128B.
// Prefetches 100% of gate & up weights before pdl_wait_ptr(x).
template <int M_VAL, int LD_MODE>
__global__ __launch_bounds__(672)
void gu_gemv_k5376_1shot672_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    int nh) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    if (row >= nh) return;
    const int4* wg8 = reinterpret_cast<const int4*>(w_gate + static_cast<int64_t>(row) * 5376);
    const int4* wu8 = reinterpret_cast<const int4*>(w_up + static_cast<int64_t>(row) * 5376);
    auto ld_w = [&](const int4* p) -> int4 {
        if constexpr (LD_MODE == 0) return ld_cs_256b_int4(p);
        else if constexpr (LD_MODE == 3) return ld_cs_128b_int4(p);
        else if constexpr (LD_MODE == 1) return ld_nc_noa_ev1_128b(p, make_ev1());
        else return ld_nc_noa_ev1_256b(p, make_ev1());
    };
    int4 vg = ld_w(wg8 + lane);
    int4 vu = ld_w(wu8 + lane);
    const __nv_bfloat16* xr = pdl_wait_ptr(x);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&vg);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&vu);
    float2 fg[4], fu[4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        fg[c] = __bfloat1622float2(g2[c]);
        fu[c] = __bfloat1622float2(u2[c]);
    }
    float ag[M_VAL], au[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        int4 vx = ld_ca_int4(reinterpret_cast<const int4*>(xr + m * 5376) + lane);
        const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&vx);
        float g = 0.f, u = 0.f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float2 fa = __bfloat1622float2(a2[c]);
            g = fmaf(fa.x, fg[c].x, fmaf(fa.y, fg[c].y, g));
            u = fmaf(fa.x, fu[c].x, fmaf(fa.y, fu[c].y, u));
        }
        ag[m] = g;
        au[m] = u;
    }
    pdl_launch_dependents();
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            ag[m] += __shfl_xor_sync(0xffffffffu, ag[m], off, 32);
            au[m] += __shfl_xor_sync(0xffffffffu, au[m], off, 32);
        }
    }
    __shared__ float smg[M_VAL][21], smu[M_VAL][21];
    const int wid = lane >> 5, l = lane & 31;
    if (l == 0) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            smg[m][wid] = ag[m];
            smu[m][wid] = au[m];
        }
    }
    __syncthreads();
    if (wid == 0 && l < M_VAL) {
        float sg = 0.f, su = 0.f;
        #pragma unroll
        for (int i = 0; i < 21; ++i) {
            sg += smg[l][i];
            su += smu[l][i];
        }
        st_wb_bf16(&out[static_cast<int64_t>(l) * nh + row], exact_vllm_gelu_tanh_mul(sg, su));
    }
}

// =========================================================================
// 2. M=4..12 gu_ksplit_mma (K=5376, KS=6, TN=1, STAGES=4) + PDL
// =========================================================================
template <int K_DIM, int K_SPLITS, int TILES_N, int STAGES>
__global__ void gu_ksplit_mma_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    int M, int nh) {
    constexpr int BK = 64, A_ELEMS = 16 * BK, B_ROWS = 2 * TILES_N * 16, B_ELEMS = B_ROWS * BK;
    constexpr int HALF_B = TILES_N * 16, HALF_CH = (HALF_B * 8) / 32, NT = TILES_N * 2;
    const int tid = threadIdx.x, ks = tid >> 5, lane = tid & 31, n_base = blockIdx.x * HALF_B;
    if (n_base >= nh) return;

    extern __shared__ char dyn_smem[];
    __nv_bfloat16* smem_a = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __nv_bfloat16* smem_b = reinterpret_cast<__nv_bfloat16*>(
        dyn_smem + static_cast<size_t>(K_SPLITS) * STAGES * A_ELEMS * sizeof(__nv_bfloat16));
    __nv_bfloat16* wa = smem_a + (ks * STAGES) * A_ELEMS;
    __nv_bfloat16* wb = smem_b + (ks * STAGES) * B_ELEMS;

    constexpr int chunks_total = K_DIM / BK;
    constexpr int chunks_per = (chunks_total + K_SPLITS - 1) / K_SPLITS;
    const int ch_start = ks * chunks_per;
    const int ch_end = min(chunks_total, ch_start + chunks_per);
    const int n_ch = max(0, ch_end - ch_start);

    const int r0_ld = lane >> 3, c8_ld = (lane & 7) << 3;
    const __nv_bfloat16* wg_cur = w_gate + static_cast<int64_t>(n_base + r0_ld) * K_DIM + ch_start * BK + c8_ld;
    const __nv_bfloat16* wu_cur = w_up   + static_cast<int64_t>(n_base + r0_ld) * K_DIM + ch_start * BK + c8_ld;

    uint32_t x_mask = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if ((r0_ld + i * 4) < M) x_mask |= (1u << i);

    float acc_g[NT][4], acc_u[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) { acc_g[t][i] = 0.0f; acc_u[t][i] = 0.0f; }

    const int w_pref = min(2, min(STAGES - 1, n_ch));
    for (int wp = 0; wp < w_pref; ++wp) {
        __nv_bfloat16* sb0 = wb + wp * B_ELEMS;
        #pragma unroll
        for (int i = 0; i < HALF_CH; ++i) {
            int r = r0_ld + i * 4, ru = HALF_B + r;
            cp_async_cg_uncond(&sb0[r * BK + swz64_col(r, c8_ld)], wg_cur + static_cast<int64_t>(i * 4) * K_DIM);
            cp_async_cg_uncond(&sb0[ru * BK + swz64_col(ru, c8_ld)], wu_cur + static_cast<int64_t>(i * 4) * K_DIM);
        }
        wg_cur += BK; wu_cur += BK;
    }

    const __nv_bfloat16* x = pdl_wait_ptr(x_in);
    const __nv_bfloat16* x_cur = x + static_cast<int64_t>(r0_ld) * K_DIM + ch_start * BK + c8_ld;

    for (int wp = 0; wp < w_pref; ++wp) {
        __nv_bfloat16* sa0 = wa + wp * A_ELEMS;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r0_ld + i * 4, valid = ((x_mask >> i) & 1u) ? 1 : 0;
            cp_async_ca_zero(&sa0[r * BK + swz64_col(r, c8_ld)],
                             valid ? (x_cur + static_cast<int64_t>(i * 4) * K_DIM) : x, valid);
        }
        x_cur += BK;
        cp_async_commit();
    }

    auto issue_stage = [&](int stage) {
        __nv_bfloat16* sa = wa + stage * A_ELEMS;
        __nv_bfloat16* sb = wb + stage * B_ELEMS;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r0_ld + i * 4, valid = ((x_mask >> i) & 1u) ? 1 : 0;
            cp_async_ca_zero(&sa[r * BK + swz64_col(r, c8_ld)],
                             valid ? (x_cur + static_cast<int64_t>(i * 4) * K_DIM) : x, valid);
        }
        x_cur += BK;
        #pragma unroll
        for (int i = 0; i < HALF_CH; ++i) {
            int r = r0_ld + i * 4, ru = HALF_B + r;
            cp_async_cg_uncond(&sb[r * BK + swz64_col(r, c8_ld)], wg_cur + static_cast<int64_t>(i * 4) * K_DIM);
            cp_async_cg_uncond(&sb[ru * BK + swz64_col(ru, c8_ld)], wu_cur + static_cast<int64_t>(i * 4) * K_DIM);
        }
        wg_cur += BK; wu_cur += BK;
        cp_async_commit();
    };

    int preload = min(STAGES - 1, n_ch);
    for (int p = w_pref; p < preload; ++p) issue_stage(p);
    const int a_r = lane & 15, a_c = ((lane >> 4) & 1) << 3;
    const int b_off_row = (((lane >> 4) & 1) << 3) + (lane & 7);
    const int b_off_col = (((lane >> 3) & 1) << 3);

    for (int c = 0; c < n_ch; ++c) {
        int st = c % STAGES;
        int next_c = c + STAGES - 1;
        if (next_c < n_ch) {
            issue_stage(next_c % STAGES);
            cp_async_wait<STAGES - 1>();
        } else {
            int rem = n_ch - 1 - c;
            if (rem >= 3) cp_async_wait<3>();
            else if (rem == 2) cp_async_wait<2>();
            else if (rem == 1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncwarp();
        __nv_bfloat16* sa = wa + st * A_ELEMS;
        __nv_bfloat16* sb = wb + st * B_ELEMS;

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t ra[4];
            ldmatrix_x4(ra, &sa[a_r * BK + swz64_col(a_r, kk + a_c)]);
            #pragma unroll
            for (int tn = 0; tn < TILES_N; ++tn) {
                uint32_t rbg[4], rbu[4];
                int rg = tn * 16 + b_off_row, ru = HALF_B + rg;
                ldmatrix_x4(rbg, &sb[rg * BK + swz64_col(rg, kk + b_off_col)]);
                ldmatrix_x4(rbu, &sb[ru * BK + swz64_col(ru, kk + b_off_col)]);
                uint32_t bg0[2] = {rbg[0], rbg[1]}, bg1[2] = {rbg[2], rbg[3]};
                uint32_t bu0[2] = {rbu[0], rbu[1]}, bu1[2] = {rbu[2], rbu[3]};
                mma_m16n8k16_bf16(acc_g[tn * 2 + 0], ra, bg0);
                mma_m16n8k16_bf16(acc_g[tn * 2 + 1], ra, bg1);
                mma_m16n8k16_bf16(acc_u[tn * 2 + 0], ra, bu0);
                mma_m16n8k16_bf16(acc_u[tn * 2 + 1], ra, bu1);
            }
        }
    }

    pdl_launch_dependents();
    __syncthreads();
    float* red_g = reinterpret_cast<float*>(dyn_smem);
    constexpr int PER_KS = NT * 128;
    float* red_u = red_g + K_SPLITS * PER_KS;
    #pragma unroll
    for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            red_g[ks * PER_KS + t * 128 + lane * 4 + i] = acc_g[t][i];
            red_u[ks * PER_KS + t * 128 + lane * 4 + i] = acc_u[t][i];
        }
    __syncthreads();

    constexpr int NTHR = K_SPLITS * 32;
    constexpr int TOT_PAIRS = NT * 64;
    #pragma unroll
    for (int p = threadIdx.x; p < TOT_PAIRS; p += NTHR) {
        int idx = p * 2;
        int t = idx >> 7;
        int ln = (idx >> 2) & 31;
        int hi = p & 1;
        int r = (ln >> 2) + (hi ? 8 : 0);
        int c = n_base + t * 8 + (ln & 3) * 2;
        if (r < M && c + 1 < nh) {
            float sg0 = 0.f, sg1 = 0.f, su0 = 0.f, su1 = 0.f;
            #pragma unroll
            for (int k = 0; k < K_SPLITS; ++k) {
                float2 vg = *reinterpret_cast<const float2*>(&red_g[k * PER_KS + idx]);
                float2 vu = *reinterpret_cast<const float2*>(&red_u[k * PER_KS + idx]);
                sg0 += vg.x; sg1 += vg.y;
                su0 += vu.x; su1 += vu.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(r) * nh + c]) =
                __halves2bfloat162(exact_vllm_gelu_tanh_mul(sg0, su0),
                                   exact_vllm_gelu_tanh_mul(sg1, su1));
        }
    }
}

// =========================================================================
// 2b. M=13..16 gu_ksplit_nt1_mma (HALF_B=8, KS=12, STAGES=3, single ldmatrix_x4)
// =========================================================================
template <int K_DIM, int K_SPLITS, int STAGES>
__global__ void gu_ksplit_nt1_mma_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    int M, int nh) {
    constexpr int BK = 64, A_ELEMS = 16 * BK, HALF_B = 8, B_ROWS = 16, B_ELEMS = B_ROWS * BK;
    const int tid = threadIdx.x, ks = tid >> 5, lane = tid & 31, n_base = blockIdx.x * HALF_B;
    if (n_base >= nh) return;

    extern __shared__ char dyn_smem[];
    __nv_bfloat16* smem_a = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __nv_bfloat16* smem_b = reinterpret_cast<__nv_bfloat16*>(
        dyn_smem + static_cast<size_t>(K_SPLITS) * STAGES * A_ELEMS * sizeof(__nv_bfloat16));
    __nv_bfloat16* wa = smem_a + (ks * STAGES) * A_ELEMS;
    __nv_bfloat16* wb = smem_b + (ks * STAGES) * B_ELEMS;

    constexpr int chunks_total = K_DIM / BK;
    constexpr int chunks_per = (chunks_total + K_SPLITS - 1) / K_SPLITS;
    const int ch_start = ks * chunks_per;
    const int ch_end = min(chunks_total, ch_start + chunks_per);
    const int n_ch = max(0, ch_end - ch_start);

    const int r0_ld = lane >> 3, c8_ld = (lane & 7) << 3;
    const __nv_bfloat16* wg_cur = w_gate + static_cast<int64_t>(n_base + r0_ld) * K_DIM + ch_start * BK + c8_ld;
    const __nv_bfloat16* wu_cur = w_up   + static_cast<int64_t>(n_base + r0_ld) * K_DIM + ch_start * BK + c8_ld;

    uint32_t x_mask = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        if ((r0_ld + i * 4) < M) x_mask |= (1u << i);

    float acc_g[4] = {0.f, 0.f, 0.f, 0.f};
    float acc_u[4] = {0.f, 0.f, 0.f, 0.f};

    const int w_pref = min(2, min(STAGES - 1, n_ch));
    for (int wp = 0; wp < w_pref; ++wp) {
        __nv_bfloat16* sb0 = wb + wp * B_ELEMS;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = r0_ld + i * 4, ru = HALF_B + r;
            cp_async_cg_uncond(&sb0[r * BK + swz64_col(r, c8_ld)], wg_cur + static_cast<int64_t>(i * 4) * K_DIM);
            cp_async_cg_uncond(&sb0[ru * BK + swz64_col(ru, c8_ld)], wu_cur + static_cast<int64_t>(i * 4) * K_DIM);
        }
        wg_cur += BK; wu_cur += BK;
    }

    const __nv_bfloat16* x = pdl_wait_ptr(x_in);
    const __nv_bfloat16* x_cur = x + static_cast<int64_t>(r0_ld) * K_DIM + ch_start * BK + c8_ld;

    for (int wp = 0; wp < w_pref; ++wp) {
        __nv_bfloat16* sa0 = wa + wp * A_ELEMS;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r0_ld + i * 4, valid = ((x_mask >> i) & 1u) ? 1 : 0;
            cp_async_ca_zero(&sa0[r * BK + swz64_col(r, c8_ld)],
                             valid ? (x_cur + static_cast<int64_t>(i * 4) * K_DIM) : x, valid);
        }
        x_cur += BK;
        cp_async_commit();
    }

    auto issue_stage = [&](int stage) {
        __nv_bfloat16* sa = wa + stage * A_ELEMS;
        __nv_bfloat16* sb = wb + stage * B_ELEMS;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r0_ld + i * 4, valid = ((x_mask >> i) & 1u) ? 1 : 0;
            cp_async_ca_zero(&sa[r * BK + swz64_col(r, c8_ld)],
                             valid ? (x_cur + static_cast<int64_t>(i * 4) * K_DIM) : x, valid);
        }
        x_cur += BK;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = r0_ld + i * 4, ru = HALF_B + r;
            cp_async_cg_uncond(&sb[r * BK + swz64_col(r, c8_ld)], wg_cur + static_cast<int64_t>(i * 4) * K_DIM);
            cp_async_cg_uncond(&sb[ru * BK + swz64_col(ru, c8_ld)], wu_cur + static_cast<int64_t>(i * 4) * K_DIM);
        }
        wg_cur += BK; wu_cur += BK;
        cp_async_commit();
    };

    int preload = min(STAGES - 1, n_ch);
    for (int p = w_pref; p < preload; ++p) issue_stage(p);
    const int a_r = lane & 15, a_c = ((lane >> 4) & 1) << 3;
    const int b_row = (((lane >> 4) & 1) << 3) + (lane & 7);
    const int b_col = (((lane >> 3) & 1) << 3);

    for (int c = 0; c < n_ch; ++c) {
        if (n_ch >= 2 && c == n_ch - 2) pdl_launch_dependents();
        int st = c % STAGES;
        int next_c = c + STAGES - 1;
        if (next_c < n_ch) {
            issue_stage(next_c % STAGES);
            cp_async_wait<STAGES - 1>();
        } else {
            int rem = n_ch - 1 - c;
            if (rem >= 3) cp_async_wait<3>();
            else if (rem == 2) cp_async_wait<2>();
            else if (rem == 1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncwarp();
        __nv_bfloat16* sa = wa + st * A_ELEMS;
        __nv_bfloat16* sb = wb + st * B_ELEMS;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t ra[4], rb[4];
            ldmatrix_x4(ra, &sa[a_r * BK + swz64_col(a_r, kk + a_c)]);
            ldmatrix_x4(rb, &sb[b_row * BK + swz64_col(b_row, kk + b_col)]);
            uint32_t bg[2] = {rb[0], rb[1]}, bu[2] = {rb[2], rb[3]};
            mma_m16n8k16_bf16(acc_g, ra, bg);
            mma_m16n8k16_bf16(acc_u, ra, bu);
        }
    }

    if (n_ch < 2) pdl_launch_dependents();
    __syncthreads();
    float* red_g = reinterpret_cast<float*>(dyn_smem);
    float* red_u = red_g + K_SPLITS * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        red_g[ks * 128 + lane * 4 + i] = acc_g[i];
        red_u[ks * 128 + lane * 4 + i] = acc_u[i];
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        int p = threadIdx.x;
        int idx = p * 2;
        int ln = (idx >> 2) & 31;
        int hi = p & 1;
        int r = (ln >> 2) + (hi ? 8 : 0);
        int c = n_base + (ln & 3) * 2;
        if (r < M && c + 1 < nh) {
            float sg0 = 0.f, sg1 = 0.f, su0 = 0.f, su1 = 0.f;
            #pragma unroll
            for (int k = 0; k < K_SPLITS; ++k) {
                float2 vg = *reinterpret_cast<const float2*>(&red_g[k * 128 + idx]);
                float2 vu = *reinterpret_cast<const float2*>(&red_u[k * 128 + idx]);
                sg0 += vg.x; sg1 += vg.y;
                su0 += vu.x; su1 += vu.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(r) * nh + c]) =
                __halves2bfloat162(exact_vllm_gelu_tanh_mul(sg0, su0),
                                   exact_vllm_gelu_tanh_mul(sg1, su1));
        }
    }
}

// 2b. M=4..16 Hopper TMA 2D (evict_first + L2_256B) + WGMMA m64n16k64 fused
// gate_up + exact GeGLU (bdim={64,32}: 32 gate + 32 up packed into one 64x64
// SWIZZLE_128B SMEM tile -> 1 WGMMA/stage, zero workspace, zero split-K reduce,
// 82.9 KB SMEM -> 2 CTAs/SM (leaves 62 KB free for post_attn_pre_ffn_norm PDL), PREF=4, FREE_SLOTS=4, early PDL.
template <int STAGES, int FREE_SLOTS, bool EARLY_PDL>
__global__ void __launch_bounds__(128)
gu_tma32_wgmma_k5376_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __grid_constant__ CUtensorMap tma_wg,
    const __grid_constant__ CUtensorMap tma_wu,
    int M, int nh) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int kK = 5376, BN = 64, HALF_N = 32, MN = 16, BK = 64, TOTAL_KI = kK / BK;  // 84
    constexpr int PREF = STAGES - FREE_SLOTS;
    constexpr int SE = (BN + MN) * 64;
    constexpr uint32_t SS = (SE * 2) >> 4;
    constexpr int OUT_STRIDE = BN + 4;

    const int n_base = blockIdx.x * HALF_N;
    if (n_base >= nh) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    const uint32_t s_u32 = smem_u32(s_base);
    const uint32_t dw0 = (s_u32 >> 4) & 0x3FFFu;
    const uint32_t dx0 = ((s_u32 + static_cast<uint32_t>(BN) * 64u * 2u) >> 4) & 0x3FFFu;
    const uint64_t hint = make_ev1();

    __shared__ alignas(8) uint64_t mbar[STAGES];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) mbar_init(&mbar[s], 1);
        mbar_fence_init();
        #pragma unroll
        for (int s = 0; s < PREF; ++s) {
            mbar_expect_tx(&mbar[s], static_cast<uint32_t>(BN * 64 * 2));
            tma_2d_ev1(s_base + s * SE,               &tma_wg, &mbar[s], s * BK, n_base, hint);
            tma_2d_ev1(s_base + s * SE + HALF_N * 64, &tma_wu, &mbar[s], s * BK, n_base, hint);
        }
    }
    __syncthreads();
    const __nv_bfloat16* x = pdl_wait_ptr(x_in);
    if constexpr (EARLY_PDL) pdl_launch_dependents();
    const int c_v8 = tid & 7, r_base = tid >> 3;
    const int x_valid = (r_base < M) ? 1 : 0;

    auto load_x = [&](__nv_bfloat16* sx, int k0) {
        cp_async_ca_zero(sx + swz128_off(r_base, c_v8),
                         x_valid ? &x[static_cast<int64_t>(r_base) * kK + k0 + c_v8 * 8] : x, x_valid);
        cp_async_commit();
    };
    #pragma unroll
    for (int s = 0; s < PREF; ++s) load_x(s_base + s * SE + BN * 64, s * BK);

    float acc[8];
    int st = 0, nst = PREF;
    uint32_t ph = 0u;
    for (int ki = 0; ki < TOTAL_KI - PREF; ++ki) {
        mbar_wait(&mbar[st], ph);
        cp_async_wait<PREF - 1>();
        __syncthreads();
        uint32_t dof = static_cast<uint32_t>(st) * SS;
        if (ki == 0) wgmma_m64n16k64_ss<0>(acc, dw0 + dof, dx0 + dof);
        else wgmma_m64n16k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        if (ki >= FREE_SLOTS) {
            wgmma_wait<FREE_SLOTS>();
            __syncthreads();
        }
        int nki = ki + PREF;
        if (tid == 0) {
            mbar_expect_tx(&mbar[nst], static_cast<uint32_t>(BN * 64 * 2));
            tma_2d_ev1(s_base + nst * SE,               &tma_wg, &mbar[nst], nki * BK, n_base, hint);
            tma_2d_ev1(s_base + nst * SE + HALF_N * 64, &tma_wu, &mbar[nst], nki * BK, n_base, hint);
        }
        load_x(s_base + nst * SE + BN * 64, nki * BK);
        if (++nst == STAGES) nst = 0;
        if (++st == STAGES) { st = 0; ph ^= 1u; }
    }
    if constexpr (!EARLY_PDL) pdl_launch_dependents();
    #pragma unroll
    for (int t = 0; t < PREF; ++t) {
        mbar_wait(&mbar[st], ph);
        cp_wait_rt(PREF - 1 - t);
        __syncthreads();
        uint32_t dof = static_cast<uint32_t>(st) * SS;
        wgmma_m64n16k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        if (++st == STAGES) { st = 0; ph ^= 1u; }
    }
    wgmma_wait<0>();
    wgmma_fence_acc8(acc);
    __syncthreads();

    float* s_out = reinterpret_cast<float*>(s_base);
    const int row0 = warp * 16 + (lane >> 2), row1 = row0 + 8;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int c = j * 8 + (lane & 3) * 2;
        s_out[(c + 0) * OUT_STRIDE + row0] = acc[4 * j + 0];
        s_out[(c + 1) * OUT_STRIDE + row0] = acc[4 * j + 1];
        s_out[(c + 0) * OUT_STRIDE + row1] = acc[4 * j + 2];
        s_out[(c + 1) * OUT_STRIDE + row1] = acc[4 * j + 3];
    }
    __syncthreads();
    const int c2 = tid & 15, rr0 = tid >> 4;
    #pragma unroll
    for (int rr = rr0; rr < 16; rr += 8) {
        if (rr < M) {
            int col = c2 * 2;
            float g0 = s_out[rr * OUT_STRIDE + col + 0];
            float g1 = s_out[rr * OUT_STRIDE + col + 1];
            float u0 = s_out[rr * OUT_STRIDE + HALF_N + col + 0];
            float u1 = s_out[rr * OUT_STRIDE + HALF_N + col + 1];
            *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(rr) * nh + n_base + col]) =
                __halves2bfloat162(exact_vllm_gelu_tanh_mul(g0, u0),
                                   exact_vllm_gelu_tanh_mul(g1, u1));
        }
    }
#endif
}

// =========================================================================
// 3. M=1..3 down_proj streaming GEMV (K=21504, K8=2688) + PDL + evict_first
// =========================================================================
template <int M_VAL, int TPR, int UNROLL, int LD_MODE>
__global__ void dn_gemv_k21504_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int N) {
    constexpr int K = 21504, K8 = 2688, STEP = TPR * UNROLL;
    constexpr int N_IT = (K8 + STEP - 1) / STEP;
    constexpr bool EXACT = (K8 % STEP == 0);
    constexpr int WPR = TPR / 32;
    const int tid = threadIdx.x, row = blockIdx.x;
    if (row >= N) return;

    const uint64_t hint = make_ev1();
    const int4* w8 = reinterpret_cast<const int4*>(w + static_cast<int64_t>(row) * K);
    auto ld_w = [&](const int4* p) -> int4 {
        if constexpr (LD_MODE == 0) return ld_cs_256b_int4(p);
        else if constexpr (LD_MODE == 1) return ld_nc_noa_ev1_128b(p, hint);
        else if constexpr (LD_MODE == 3) return ld_cs_128b_int4(p);
        else return ld_nc_noa_ev1_256b(p, hint);
    };

    int4 vw0[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        int idx = tid + u * TPR;
        if (EXACT || idx < K8) vw0[u] = ld_w(w8 + idx);
    }

    const __nv_bfloat16* x_ready = pdl_wait_ptr(x);

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.f;

    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int base = tid + it * STEP;
        int4 vw[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) vw[u] = (it == 0) ? vw0[u] : ld_w(w8 + idx);
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&vw[u]);
                float2 fw[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) fw[c] = __bfloat1622float2(w2[c]);
                #pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    int4 vx = ld_ca_int4(reinterpret_cast<const int4*>(x_ready + m * K) + idx);
                    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&vx);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float2 fa = __bfloat1622float2(a2[c]);
                        acc[m] = fmaf(fa.x, fw[c].x, fmaf(fa.y, fw[c].y, acc[m]));
                    }
                }
            }
        }
    }

    pdl_launch_dependents();

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1)
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m)
            acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], off, 32);

    __shared__ float sm[M_VAL][WPR];
    const int wid = tid >> 5, l = tid & 31;
    if (l == 0) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) sm[m][wid] = acc[m];
    }
    __syncthreads();
    if (wid == 0 && l < M_VAL) {
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < WPR; ++i) s += sm[l][i];
        st_wb_bf16(&out[static_cast<int64_t>(l) * N + row], __float2bfloat16_rn(s));
    }
}

// =========================================================================
// 4. M=4..32 Hopper TMA 2D (evict_first + L2_256B) + WGMMA down_proj split-K
// =========================================================================
template <int MN, int STAGES, int GRID_KS, int FREE_SLOTS = 3>
__global__ void __launch_bounds__(128)
dn_tma_wgmma_k21504_kernel(
    float* __restrict__ ws,
    const __nv_bfloat16* __restrict__ x_in,
    const __grid_constant__ CUtensorMap tma_w,
    int M, int N) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int kK = 21504, BN = 64, BK = 64, TOTAL_KI = kK / BK;  // 336
    constexpr int KI_PER = TOTAL_KI / GRID_KS;
    constexpr int PREF = STAGES - FREE_SLOTS;
    constexpr int SE = (BN + MN) * 64;
    constexpr uint32_t SS = (SE * 2) >> 4;
    constexpr int OUT_STRIDE = BN + 4;
    const int n_base = blockIdx.x * BN;
    const int gks = blockIdx.y;
    const int ki_base = gks * KI_PER;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    const uint32_t s_u32 = smem_u32(s_base);
    const uint32_t dw0 = (s_u32 >> 4) & 0x3FFFu;
    const uint32_t dx0 = ((s_u32 + static_cast<uint32_t>(BN) * 64u * 2u) >> 4) & 0x3FFFu;
    const uint64_t hint = make_ev1();

    __shared__ alignas(8) uint64_t mbar[STAGES];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) mbar_init(&mbar[s], 1);
        mbar_fence_init();
        #pragma unroll
        for (int s = 0; s < PREF; ++s) {
            mbar_expect_tx(&mbar[s], static_cast<uint32_t>(BN * 64 * 2));
            tma_2d_ev1(s_base + s * SE, &tma_w, &mbar[s], (ki_base + s) * BK, n_base, hint);
        }
    }
    __syncthreads();
    const __nv_bfloat16* x = pdl_wait_ptr(x_in);
    const int c_v8 = tid & 7, r_base = tid >> 3;

    auto load_x = [&](__nv_bfloat16* sx, int k0) {
        if constexpr (MN == 16) {
            int v = (r_base < M) ? 1 : 0;
            cp_async_ca_zero(sx + swz128_off(r_base, c_v8),
                             v ? &x[static_cast<int64_t>(r_base) * kK + k0 + c_v8 * 8] : x, v);
        } else {
            int r0 = r_base, r1 = r_base + 16;
            int v0 = (r0 < M) ? 1 : 0, v1 = (r1 < M) ? 1 : 0;
            cp_async_ca_zero(sx + swz128_off(r0, c_v8),
                             v0 ? &x[static_cast<int64_t>(r0) * kK + k0 + c_v8 * 8] : x, v0);
            cp_async_ca_zero(sx + swz128_off(r1, c_v8),
                             v1 ? &x[static_cast<int64_t>(r1) * kK + k0 + c_v8 * 8] : x, v1);
        }
        cp_async_commit();
    };
    #pragma unroll
    for (int s = 0; s < PREF; ++s) load_x(s_base + s * SE + BN * 64, (ki_base + s) * BK);

    float acc[MN == 16 ? 8 : 16];
    int st = 0, nst = PREF;
    uint32_t ph = 0u;
    for (int ki = 0; ki < KI_PER - PREF; ++ki) {
        mbar_wait(&mbar[st], ph);
        cp_async_wait<PREF - 1>();
        __syncthreads();
        uint32_t dof = static_cast<uint32_t>(st) * SS;
        if constexpr (MN == 16) {
            if (ki == 0) wgmma_m64n16k64_ss<0>(acc, dw0 + dof, dx0 + dof);
            else wgmma_m64n16k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        } else {
            if (ki == 0) wgmma_m64n32k64_ss<0>(acc, dw0 + dof, dx0 + dof);
            else wgmma_m64n32k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        }
        if (ki >= FREE_SLOTS) {
            wgmma_wait<FREE_SLOTS>();
            __syncthreads();
        }
        int nki = ki_base + ki + PREF;
        if (tid == 0) {
            mbar_expect_tx(&mbar[nst], static_cast<uint32_t>(BN * 64 * 2));
            tma_2d_ev1(s_base + nst * SE, &tma_w, &mbar[nst], nki * BK, n_base, hint);
        }
        load_x(s_base + nst * SE + BN * 64, nki * BK);
        if (++nst == STAGES) nst = 0;
        if (++st == STAGES) { st = 0; ph ^= 1u; }
    }
    pdl_launch_dependents();
    #pragma unroll
    for (int t = 0; t < PREF; ++t) {
        mbar_wait(&mbar[st], ph);
        cp_wait_rt(PREF - 1 - t);
        __syncthreads();
        uint32_t dof = static_cast<uint32_t>(st) * SS;
        if constexpr (MN == 16) wgmma_m64n16k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        else wgmma_m64n32k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        if (++st == STAGES) { st = 0; ph ^= 1u; }
    }
    wgmma_wait<0>();
    if constexpr (MN == 16) wgmma_fence_acc8(acc);
    else wgmma_fence_acc16(acc);
    __syncthreads();

    float* s_out = reinterpret_cast<float*>(s_base);
    const int row0 = warp * 16 + (lane >> 2), row1 = row0 + 8;
    constexpr int NJ = MN / 8;
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        int c = j * 8 + (lane & 3) * 2;
        s_out[(c + 0) * OUT_STRIDE + row0] = acc[4 * j + 0];
        s_out[(c + 1) * OUT_STRIDE + row0] = acc[4 * j + 1];
        s_out[(c + 0) * OUT_STRIDE + row1] = acc[4 * j + 2];
        s_out[(c + 1) * OUT_STRIDE + row1] = acc[4 * j + 3];
    }
    __syncthreads();
    const size_t slice = static_cast<size_t>(M) * N;
    float* dst = ws + gks * slice;
    const int c4 = tid & 15, rr0 = tid >> 4;
    for (int rr = rr0; rr < MN; rr += 8) {
        if (rr < M) {
            float4 v = *reinterpret_cast<const float4*>(&s_out[rr * OUT_STRIDE + c4 * 4]);
            *reinterpret_cast<float4*>(&dst[static_cast<size_t>(rr) * N + n_base + c4 * 4]) = v;
        }
    }
#endif
}

template <int GRID_KS>
__global__ void dn_splitk_reduce_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ ws_in,
    int M, int N) {
    const float* ws = pdl_wait_ptr(ws_in);
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int total = M * N;
    if (idx + 3 >= total) return;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int g = 0; g < GRID_KS; ++g) {
        float4 v = *reinterpret_cast<const float4*>(&ws[g * total + idx]);
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    pdl_launch_dependents();
    *reinterpret_cast<__nv_bfloat162*>(&out[idx + 0]) = __floats2bfloat162_rn(s.x, s.y);
    *reinterpret_cast<__nv_bfloat162*>(&out[idx + 2]) = __floats2bfloat162_rn(s.z, s.w);
}

// =========================================================================
// 5. Streaming gelu_tanh_and_mul for D=21504 (D8 = 2688 = 21 * 128 exact)
// =========================================================================
template <bool STREAM_IN, bool STREAM_OUT>
__global__ void gelu_tanh_and_mul_d21504_2d_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ input,
    int M) {
    constexpr int D = 21504, D8 = 2688;
    int col8 = blockIdx.x * 128 + threadIdx.x;
    int row = blockIdx.y;
    if (col8 >= D8 || row >= M) return;
    const int4* in8 = reinterpret_cast<const int4*>(input + static_cast<int64_t>(row) * (2 * D));
    int4* out8 = reinterpret_cast<int4*>(out + static_cast<int64_t>(row) * D);
    int4 g_raw = STREAM_IN ? ld_cs_int4(in8 + col8) : in8[col8];
    int4 u_raw = STREAM_IN ? ld_cs_int4(in8 + D8 + col8) : in8[D8 + col8];
    const bf16x8* gv = reinterpret_cast<const bf16x8*>(&g_raw);
    const bf16x8* uv = reinterpret_cast<const bf16x8*>(&u_raw);
    bf16x8 ov;
    constexpr float kBeta = 0.7978845608028654f;
    constexpr float kKappa = 0.044715f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = __bfloat162float(gv->v[j]);
        float u = __bfloat162float(uv->v[j]);
        float inner = kBeta * (g + kKappa * g * g * g);
        float act = 0.5f * g * (1.0f + tanhf(inner));
        ov.v[j] = __float2bfloat16_rn(act * u);
    }
    int4 raw = *reinterpret_cast<const int4*>(&ov);
    if constexpr (STREAM_OUT) st_cs_int4(out8 + col8, raw);
    else out8[col8] = raw;
}

__global__ void gelu_tanh_and_mul_bf16x8_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ input,
    int64_t M, int64_t d) {
    int64_t d8 = d >> 3;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * d8) return;
    int64_t row = idx / d8;
    int64_t col8 = idx - row * d8;
    const int4* in8 = reinterpret_cast<const int4*>(input + row * (2 * d));
    int4* out8 = reinterpret_cast<int4*>(out + row * d);
    int4 g_raw = ld_cs_int4(in8 + col8);
    int4 u_raw = ld_cs_int4(in8 + d8 + col8);
    const bf16x8* gv = reinterpret_cast<const bf16x8*>(&g_raw);
    const bf16x8* uv = reinterpret_cast<const bf16x8*>(&u_raw);
    bf16x8 ov;
    constexpr float kBeta = 0.7978845608028654f;
    constexpr float kKappa = 0.044715f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = __bfloat162float(gv->v[j]);
        float u = __bfloat162float(uv->v[j]);
        float inner = kBeta * (g + kKappa * g * g * g);
        float act = 0.5f * g * (1.0f + tanhf(inner));
        ov.v[j] = __float2bfloat16_rn(act * u);
    }
    st_cs_int4(out8 + col8, *reinterpret_cast<const int4*>(&ov));
}

// =========================================================================
// TMA descriptor cache & kernel attribute initialization
// =========================================================================
static std::mutex g_tma_mu;
static std::unordered_map<uint64_t, CUtensorMap> g_tma_cache;

static CUtensorMap get_tma_dn(const void* ptr, uint64_t N) {
    uint64_t key = reinterpret_cast<uint64_t>(ptr) ^ (N << 3);
    std::lock_guard<std::mutex> lk(g_tma_mu);
    auto it = g_tma_cache.find(key);
    if (it != g_tma_cache.end()) return it->second;
    CUtensorMap map{};
    cuuint64_t gdim[2] = {21504ULL, N};
    cuuint64_t gstr[1] = {21504ULL * 2ULL};
    cuuint32_t bdim[2] = {64u, 64u};
    cuuint32_t estr[2] = {1u, 1u};
    CUresult r = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr),
        gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
    g_tma_cache.emplace(key, map);
    return map;
}


static CUtensorMap get_tma_gu32(const void* ptr, uint64_t N) {
    uint64_t key = reinterpret_cast<uint64_t>(ptr) ^ (N << 3) ^ (1ULL << 62);
    std::lock_guard<std::mutex> lk(g_tma_mu);
    auto it = g_tma_cache.find(key);
    if (it != g_tma_cache.end()) return it->second;
    CUtensorMap map{};
    cuuint64_t gdim[2] = {5376ULL, N};
    cuuint64_t gstr[1] = {5376ULL * 2ULL};
    cuuint32_t bdim[2] = {64u, 32u};
    cuuint32_t estr[2] = {1u, 1u};
    CUresult r = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr),
        gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled gu32 failed: ", static_cast<int>(r));
    g_tma_cache.emplace(key, map);
    return map;
}

constexpr size_t kSmemGuMma6 = 6 * 4 * (16 * 64 + 32 * 64) * 2;
constexpr size_t kSmemGuTma32 = 16 * (64 + 16) * 64 * 2 + 1024;
constexpr size_t kSmemGuNt12 = 12 * 3 * (16 * 64 + 16 * 64) * 2;
constexpr size_t kSmemDnTma16 = 10 * (64 + 16) * 64 * 2 + 1024;
constexpr size_t kSmemDnTma32 = 7 * (64 + 32) * 64 * 2 + 1024;

void init_attrs() {
    auto set_s = [](const void* fn, size_t bytes, const char* nm) {
        cudaError_t e = cudaFuncSetAttribute(
            fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
        TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed for ", nm, ": ", cudaGetErrorString(e));
    };
    set_s((const void*)gu_ksplit_mma_kernel<5376, 6, 1, 4>, kSmemGuMma6, "gu_mma_ks6_s4");
    set_s((const void*)gu_ksplit_nt1_mma_kernel<5376, 12, 3>, kSmemGuNt12, "gu_nt1_ks12_s3");
    set_s((const void*)gu_tma32_wgmma_k5376_kernel<16, 3, true>, kSmemGuTma32, "gu_tma32_s16_f3");
    set_s((const void*)dn_tma_wgmma_k21504_kernel<16, 10, 3, 2>, kSmemDnTma16, "dn_tma16_s10_g3_f2");
    set_s((const void*)dn_tma_wgmma_k21504_kernel<32, 7, 3>, kSmemDnTma32, "dn_tma32_s7_g3");
}

void launch_gu_decode(torch::Tensor out, torch::Tensor x, torch::Tensor w) {
    int M = static_cast<int>(x.size(0));
    int nh = static_cast<int>(w.size(0) / 2);
    auto st = at::cuda::getCurrentCUDAStream();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    auto* wgp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
    auto* wup = wgp + static_cast<int64_t>(nh) * 5376;
    if (M == 1) {
        launch_pdl(gu_gemv_k5376_1shot672_kernel<1, 3>, dim3(nh), dim3(672), 0, st, op, xp, wgp, wup, nh);
    } else if (M == 2) {
        launch_pdl(gu_gemv_k5376_1shot672_kernel<2, 3>, dim3(nh), dim3(672), 0, st, op, xp, wgp, wup, nh);
    } else if (M == 3) {
        launch_pdl(gu_gemv_k5376_kernel<3, 2, 96, 1, 0>, dim3(nh / 2), dim3(192), 0, st, op, xp, wgp, wup, nh);
    } else if ((nh & 31) == 0) {
        CUtensorMap dg = get_tma_gu32(wgp, static_cast<uint64_t>(nh));
        CUtensorMap du = get_tma_gu32(wup, static_cast<uint64_t>(nh));
        launch_pdl(gu_tma32_wgmma_k5376_kernel<16, 3, true>, dim3(nh / 32), dim3(128), kSmemGuTma32, st,
                   op, xp, dg, du, M, nh);
    } else if (M <= 12) {
        launch_pdl(gu_ksplit_mma_kernel<5376, 6, 1, 4>, dim3(nh / 16), dim3(6 * 32), kSmemGuMma6, st, op, xp, wgp, wup, M, nh);
    } else {
        launch_pdl(gu_ksplit_nt1_mma_kernel<5376, 12, 3>, dim3(nh / 8), dim3(12 * 32), kSmemGuNt12, st, op, xp, wgp, wup, M, nh);
    }
}

void launch_dn_decode(torch::Tensor out, torch::Tensor ws, torch::Tensor x, torch::Tensor w) {
    int M = static_cast<int>(x.size(0));
    int N = static_cast<int>(w.size(0));
    auto st = at::cuda::getCurrentCUDAStream();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
    if (M == 1) {
        launch_pdl(dn_gemv_k21504_kernel<1, 672, 2, 3>, dim3(N), dim3(672), 0, st, op, xp, wp, N);
    } else if (M == 2) {
        launch_pdl(dn_gemv_k21504_kernel<2, 512, 2, 2>, dim3(N), dim3(512), 0, st, op, xp, wp, N);
    } else if (M == 3) {
        launch_pdl(dn_gemv_k21504_kernel<3, 512, 2, 2>, dim3(N), dim3(512), 0, st, op, xp, wp, N);
    } else if (M <= 16) {
        CUtensorMap desc = get_tma_dn(wp, static_cast<uint64_t>(N));
        launch_pdl(dn_tma_wgmma_k21504_kernel<16, 10, 3, 2>, dim3(N / 64, 3), dim3(128), kSmemDnTma16, st,
                   ws.data_ptr<float>(), xp, desc, M, N);
        int n4 = (M * N) / 4;
        launch_pdl(dn_splitk_reduce_kernel<3>, dim3((n4 + 255) / 256), dim3(256), 0, st,
                   op, ws.data_ptr<float>(), M, N);
    } else {
        CUtensorMap desc = get_tma_dn(wp, static_cast<uint64_t>(N));
        launch_pdl(dn_tma_wgmma_k21504_kernel<32, 7, 3>, dim3(N / 64, 3), dim3(128), kSmemDnTma32, st,
                   ws.data_ptr<float>(), xp, desc, M, N);
        int n4 = (M * N) / 4;
        launch_pdl(dn_splitk_reduce_kernel<3>, dim3((n4 + 255) / 256), dim3(256), 0, st,
                   op, ws.data_ptr<float>(), M, N);
    }
}

void launch_mlp_decode_pair(
    torch::Tensor out, torch::Tensor mid, torch::Tensor ws,
    torch::Tensor x, torch::Tensor w_gu, torch::Tensor w_dn) {
    launch_gu_decode(mid, x, w_gu);
    launch_dn_decode(out, ws, mid, w_dn);
}

void launch_gelu_d21504(torch::Tensor out, torch::Tensor gu) {
    int64_t M = gu.size(0);
    int64_t d = gu.size(1) / 2;
    if (M == 0) return;
    auto st = at::cuda::getCurrentCUDAStream();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    auto* ip = reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr<at::BFloat16>());
    if (d == 21504 && M <= 65535) {
        dim3 grid(21, static_cast<unsigned int>(M));
        if (M <= 256) {
            gelu_tanh_and_mul_d21504_2d_kernel<false, false><<<grid, 128, 0, st>>>(op, ip, static_cast<int>(M));
        } else if (M <= 768) {
            gelu_tanh_and_mul_d21504_2d_kernel<true, false><<<grid, 128, 0, st>>>(op, ip, static_cast<int>(M));
        } else {
            gelu_tanh_and_mul_d21504_2d_kernel<true, true><<<grid, 128, 0, st>>>(op, ip, static_cast<int>(M));
        }
        return;
    }
    int64_t total = M * (d >> 3);
    int blocks = static_cast<int>((total + 255) / 256);
    gelu_tanh_and_mul_bf16x8_kernel<<<blocks, 256, 0, st>>>(op, ip, M, d);
}


struct alignas(16) bf16x8_cn {
    __nv_bfloat16 v[8];
};
static_assert(sizeof(bf16x8_cn) == 16, "bf16x8_cn must be 16 bytes");

__device__ __forceinline__ float block_sum_21_cn(float v, float (&sw)[21]) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) sw[wid] = v;
    __syncthreads();
    float tot = (lane < 21) ? sw[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off, 32);
    }
    return tot;
}

// Strictly 0-ULP fused dn_splitk_reduce_kernel<3> + post_ffn_cross_norm_5376_kernel.
// Eliminates 60 kernel launches/step and 60x out[M, 5376] bf16 global round-trips for M=4..16.
__global__ __launch_bounds__(672, 3)
void post_ffn_cross_norm_5376_ws3_kernel(
    __nv_bfloat16* h_res_out,
    __nv_bfloat16* h_next_out,
    const float* __restrict__ ws_in,
    const __nv_bfloat16* residual_in,
    const __nv_bfloat16* __restrict__ w_post_ffn,
    const __nv_bfloat16* __restrict__ layer_scalar,
    const __nv_bfloat16* __restrict__ w_next_in,
    float eps,
    int M) {
    constexpr int D = 5376;
    constexpr float INV_D = 1.0f / 5376.0f;

    __shared__ float sw1[21];
    __shared__ float sw2[21];
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    // Prefetch residual and BOTH norm weights BEFORE PDL wait on ws_in.
    bf16x8_cn r0 = reinterpret_cast<const bf16x8_cn*>(residual_in + static_cast<size_t>(row) * D)[tid];
    bf16x8_cn wpf = reinterpret_cast<const bf16x8_cn*>(w_post_ffn)[tid];
    bf16x8_cn wni = reinterpret_cast<const bf16x8_cn*>(w_next_in)[tid];

    const float* ws = pdl_wait_ptr(ws_in);
    pdl_launch_dependents();

    const size_t total = static_cast<size_t>(M) * D;
    const size_t idx0 = static_cast<size_t>(row) * D + static_cast<size_t>(tid) * 8;
    bf16x8_cn m0;
    {
        float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float4 v0 = *reinterpret_cast<const float4*>(ws + static_cast<size_t>(g) * total + idx0);
            s0.x = __fadd_rn(s0.x, v0.x); s0.y = __fadd_rn(s0.y, v0.y);
            s0.z = __fadd_rn(s0.z, v0.z); s0.w = __fadd_rn(s0.w, v0.w);
        }
        *reinterpret_cast<__nv_bfloat162*>(&m0.v[0]) = __floats2bfloat162_rn(s0.x, s0.y);
        *reinterpret_cast<__nv_bfloat162*>(&m0.v[2]) = __floats2bfloat162_rn(s0.z, s0.w);
    }
    {
        float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float4 v1 = *reinterpret_cast<const float4*>(ws + static_cast<size_t>(g) * total + idx0 + 4);
            s1.x = __fadd_rn(s1.x, v1.x); s1.y = __fadd_rn(s1.y, v1.y);
            s1.z = __fadd_rn(s1.z, v1.z); s1.w = __fadd_rn(s1.w, v1.w);
        }
        *reinterpret_cast<__nv_bfloat162*>(&m0.v[4]) = __floats2bfloat162_rn(s1.x, s1.y);
        *reinterpret_cast<__nv_bfloat162*>(&m0.v[6]) = __floats2bfloat162_rn(s1.z, s1.w);
    }

    float sq_m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(m0.v[j]);
        sq_m = __fmaf_rn(x, x, sq_m);
    }
    float inv_rms_m = rsqrtf(__fmaf_rn(block_sum_21_cn(sq_m, sw1), INV_D, eps));

    const float sc = __bfloat162float(layer_scalar[0]);
    bf16x8_cn h0;
    float sq_h = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(m0.v[j]);
        __nv_bfloat16 xn = __float2bfloat16_rn(__fmul_rn(x, inv_rms_m));
        __nv_bfloat16 normed = __float2bfloat16_rn(__fmul_rn(__bfloat162float(xn), __bfloat162float(wpf.v[j])));
        float added_f = __fadd_rn(__bfloat162float(normed), __bfloat162float(r0.v[j]));
        __nv_bfloat16 scaled = __float2bfloat16_rn(__fmul_rn(added_f, sc));
        h0.v[j] = scaled;
        float hf = __bfloat162float(scaled);
        sq_h = __fmaf_rn(hf, hf, sq_h);
    }
    float inv_rms_h = rsqrtf(__fmaf_rn(block_sum_21_cn(sq_h, sw2), INV_D, eps));

    reinterpret_cast<bf16x8_cn*>(h_res_out + static_cast<size_t>(row) * D)[tid] = h0;
    bf16x8_cn o0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 hn = __float2bfloat16_rn(__fmul_rn(__bfloat162float(h0.v[j]), inv_rms_h));
        o0.v[j] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(hn), __bfloat162float(wni.v[j])));
    }
    reinterpret_cast<bf16x8_cn*>(h_next_out + static_cast<size_t>(row) * D)[tid] = o0;
}

void launch_mlp_decode_cross_norm(
    torch::Tensor h_ffn, torch::Tensor h_res, torch::Tensor mid, torch::Tensor ws,
    torch::Tensor w_gu, torch::Tensor w_dn,
    torch::Tensor w_post_ffn, torch::Tensor layer_scalar, torch::Tensor w_next_in,
    double eps) {
    int M = static_cast<int>(h_ffn.size(0));
    constexpr int N = 5376;
    auto st = at::cuda::getCurrentCUDAStream();
    launch_gu_decode(mid, h_ffn, w_gu);
    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(mid.data_ptr<at::BFloat16>());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w_dn.data_ptr<at::BFloat16>());
    CUtensorMap desc = get_tma_dn(wp, static_cast<uint64_t>(N));
    if (M <= 16) {
        launch_pdl(dn_tma_wgmma_k21504_kernel<16, 10, 3, 2>, dim3(N / 64, 3), dim3(128), kSmemDnTma16, st,
                   ws.data_ptr<float>(), xp, desc, M, N);
    } else {
        launch_pdl(dn_tma_wgmma_k21504_kernel<32, 7, 3>, dim3(N / 64, 3), dim3(128), kSmemDnTma32, st,
                   ws.data_ptr<float>(), xp, desc, M, N);
    }
    auto* p_m = reinterpret_cast<__nv_bfloat16*>(h_ffn.data_ptr<at::BFloat16>());
    auto* p_r = reinterpret_cast<__nv_bfloat16*>(h_res.data_ptr<at::BFloat16>());
    const auto* p_wpf = reinterpret_cast<const __nv_bfloat16*>(w_post_ffn.data_ptr<at::BFloat16>());
    const auto* p_sc = reinterpret_cast<const __nv_bfloat16*>(layer_scalar.data_ptr<at::BFloat16>());
    const auto* p_wni = reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr<at::BFloat16>());
    launch_pdl(
        post_ffn_cross_norm_5376_ws3_kernel,
        dim3(static_cast<unsigned int>(M)),
        dim3(672),
        0,
        st,
        p_r, p_m, ws.data_ptr<float>(), p_r, p_wpf, p_sc, p_wni, static_cast<float>(eps), M);
}

} // namespace gemma4_31b_mlp_sm90

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_attrs", &gemma4_31b_mlp_sm90::init_attrs);
    m.def("launch_gu_decode", &gemma4_31b_mlp_sm90::launch_gu_decode);
    m.def("launch_dn_decode", &gemma4_31b_mlp_sm90::launch_dn_decode);
    m.def("launch_mlp_decode_pair", &gemma4_31b_mlp_sm90::launch_mlp_decode_pair);
    m.def("launch_gelu_d21504", &gemma4_31b_mlp_sm90::launch_gelu_d21504);
    m.def("launch_mlp_decode_cross_norm", &gemma4_31b_mlp_sm90::launch_mlp_decode_cross_norm);
}
"""

_INIT_LOCK = threading.Lock()
_CACHED_EXT: Any = None
_DN_WORKSPACES: dict[int, torch.Tensor] = {}
_OPS_REGISTERED = False
_OPS_LIB: Any = None

# QuACK prefill EpiPlan caches (per device)
_QUACK_FAILED = False
_QUACK_WARMED_DEVS: set[int] = set()
_RUN_GEMM_EPI_PLAN: Any = None
# (pp_64x128_11, pp_128x192_12, pp_192x128_12, co_128x256_12, pp_128x192_21)
_GEGLU_PLANS: dict[int, tuple] = {}
# (pp_128x192_12, co_256x192_21)
_DN_PLAIN_PLANS: dict[int, tuple] = {}


def _resolve_cache_root() -> str:
    vllm_cache = os.environ.get("VLLM_CACHE_ROOT", "").strip()
    return vllm_cache if vllm_cache else os.path.expanduser("~/.cache/vllm")


def get_gemma4_31b_mlp_sm90_ext() -> Any:
    global _CACHED_EXT
    if _CACHED_EXT is not None:
        return _CACHED_EXT
    with _INIT_LOCK:
        if _CACHED_EXT is not None:
            return _CACHED_EXT
        src_hash = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
        ext_name = f"gemma4_31b_mlp_sm90_{src_hash}"
        build_dir = os.path.join(
            _resolve_cache_root(), "gemma4_31b_mlp_sm90", ext_name
        )
        os.makedirs(build_dir, exist_ok=True)
        py_bin = os.path.dirname(sys.executable)
        cur_path = os.environ.get("PATH", "")
        parts = cur_path.split(":") if cur_path else []
        for p in ("/usr/local/cuda-12.8/bin", "/usr/local/cuda/bin", py_bin):
            if p and os.path.isdir(p) and p not in parts:
                parts.insert(0, p)
        os.environ["PATH"] = ":".join(parts)
        if os.path.isdir("/usr/local/cuda-12.8"):
            os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")
        elif os.path.isdir("/usr/local/cuda"):
            os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")

        from torch.utils.cpp_extension import load_inline

        mod = load_inline(
            name=ext_name,
            cpp_sources="",
            cuda_sources=_CUDA_SRC,
            extra_cuda_cflags=[
                "-O3",
                "--std=c++17",
                "-gencode=arch=compute_90a,code=sm_90a",
                "--expt-relaxed-constexpr",
            ],
            extra_ldflags=["-lcuda"],
            build_directory=build_dir,
            verbose=False,
        )
        mod.init_attrs()
        _CACHED_EXT = mod
        return _CACHED_EXT


def _get_dn_workspace(dev_idx: int) -> torch.Tensor:
    ws = _DN_WORKSPACES.get(dev_idx)
    if ws is None:
        ws = torch.empty(
            (_DN_GRID_KS * _DN_MAX_M * _MLP_K,),
            dtype=torch.float32,
            device=torch.device("cuda", dev_idx),
        )
        _DN_WORKSPACES[dev_idx] = ws
    return ws


def _build_geglu_plan(mod_geglu, xd, wd_nk, od, cfg):
    from quack.epilogue.frontend import EpiPlan
    from quack.rounding import RoundingMode

    ctx = dict(
        A=xd,
        A_bundle=None,
        B_d=wd_nk,
        C=None,
        D=None,
        out={"mAuxOut": od},
        operands={},
        n=wd_nk.shape[0],
        lead=mod_geglu._lead_shape(xd, None, None),
        b_kn=False,
        cu_seqlens_m=None,
        A_idx=None,
        SFA=None,
        SFB=None,
        bs_format_a=None,
        bs_format_b=None,
        rounding_mode=RoundingMode.RN,
        epi_key_overrides=None,
        concat_layout=("B",),
        transform_a=None,
        transform_sf=None,
        add_to_output=False,
    )
    _, _, gemm_plan, sink_bufs = mod_geglu._iface_execute(
        cfg, False, ctx, _launch=False
    )
    return EpiPlan(
        gemm_plan=gemm_plan,
        config=cfg,
        out_names=tuple(mod_geglu.outputs),
        b_kn=False,
        swapped=cfg.swap_ab,
        scratch=dict(sink_bufs),
    )


def _warmup_quack(
    dev_idx: int,
    w_gu: torch.Tensor | None = None,
    w_dn: torch.Tensor | None = None,
) -> bool:
    global _QUACK_FAILED, _RUN_GEMM_EPI_PLAN
    if _QUACK_DISABLED or _QUACK_FAILED:
        return False
    if dev_idx in _QUACK_WARMED_DEVS:
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    with _INIT_LOCK:
        if dev_idx in _QUACK_WARMED_DEVS:
            return True
        if _QUACK_FAILED:
            return False
        if "QUACK_CACHE_DIR" not in os.environ:
            qcache = os.path.join(_resolve_cache_root(), "quack")
            os.makedirs(qcache, exist_ok=True)
            os.environ["QUACK_CACHE_DIR"] = qcache
        try:
            import cutlass.cute as cute
            from cutlass import BFloat16, Float32
            from cutlass.cutlass_dsl import dsl_user_op
            from quack.epilogue.frontend import gemm_epilogue, run_gemm_epi_plan
            from quack.epilogue.library import linear_act_mod
            from quack.epilogue.math import pack, unpack
            from quack.gemm_config import GemmConfig

            @dsl_user_op
            def _exact_bf16_round_f32(x, *, loc=None, ip=None):
                return Float32(BFloat16(x, loc=loc, ip=ip), loc=loc, ip=ip)

            @dsl_user_op
            def _exact_tanh_f32(z, *, loc=None, ip=None):
                return cute.math.tanh(z, fastmath=False, loc=loc, ip=ip)

            @dsl_user_op
            def _geglu_exact_bf16_pair(g, u, *, loc=None, ip=None):
                k_beta = 0.7978845608028654
                k_kappa = 0.044715
                if isinstance(g, tuple):
                    g0 = _exact_bf16_round_f32(g[0], loc=loc, ip=ip)
                    g1 = _exact_bf16_round_f32(g[1], loc=loc, ip=ip)
                    u0 = _exact_bf16_round_f32(u[0], loc=loc, ip=ip)
                    u1 = _exact_bf16_round_f32(u[1], loc=loc, ip=ip)
                    z0 = k_beta * (g0 + k_kappa * g0 * g0 * g0)
                    z1 = k_beta * (g1 + k_kappa * g1 * g1 * g1)
                    t0 = _exact_tanh_f32(z0, loc=loc, ip=ip)
                    t1 = _exact_tanh_f32(z1, loc=loc, ip=ip)
                    return (
                        0.5 * g0 * (1.0 + t0) * u0,
                        0.5 * g1 * (1.0 + t1) * u1,
                    )
                gf = _exact_bf16_round_f32(g, loc=loc, ip=ip)
                uf = _exact_bf16_round_f32(u, loc=loc, ip=ip)
                z = k_beta * (gf + k_kappa * gf * gf * gf)
                t = _exact_tanh_f32(z, loc=loc, ip=ip)
                return 0.5 * gf * (1.0 + t) * uf

            @gemm_epilogue(outputs=("mAuxOut",), mode="acc_pair")
            def mod_geglu(acc):
                g, u = unpack(acc)
                return {"D": pack(g, u), "mAuxOut": _geglu_exact_bf16_pair(g, u)}

            _RUN_GEMM_EPI_PLAN = run_gemm_epi_plan
            dev = torch.device("cuda", dev_idx)
            with torch.cuda.device(dev_idx):
                cfg_64x128_11 = GemmConfig(
                    tile_m=64,
                    tile_n=128,
                    pingpong=True,
                    is_dynamic_persistent=False,
                    cluster_m=1,
                    cluster_n=1,
                    device_capacity=9,
                )
                cfg_128x192_12 = GemmConfig(
                    tile_m=128,
                    tile_n=192,
                    pingpong=True,
                    is_dynamic_persistent=False,
                    cluster_m=1,
                    cluster_n=2,
                    device_capacity=9,
                )
                cfg_192x128_12 = GemmConfig(
                    tile_m=192,
                    tile_n=128,
                    pingpong=True,
                    is_dynamic_persistent=False,
                    cluster_m=1,
                    cluster_n=2,
                    device_capacity=9,
                )
                cfg_co_128x256_12 = GemmConfig(
                    tile_m=128,
                    tile_n=256,
                    pingpong=False,
                    is_dynamic_persistent=False,
                    cluster_m=1,
                    cluster_n=2,
                    device_capacity=9,
                )
                cfg_128x192_21 = GemmConfig(
                    tile_m=128,
                    tile_n=192,
                    pingpong=True,
                    is_dynamic_persistent=False,
                    cluster_m=2,
                    cluster_n=1,
                    device_capacity=9,
                )
                cfg_128x192_21_s16 = GemmConfig(
                    tile_m=128,
                    tile_n=192,
                    pingpong=True,
                    is_dynamic_persistent=False,
                    cluster_m=2,
                    cluster_n=1,
                    max_swizzle_size=16,
                    device_capacity=9,
                )
                cfg_192x128_12_s16 = GemmConfig(
                    tile_m=192,
                    tile_n=128,
                    pingpong=True,
                    is_dynamic_persistent=False,
                    cluster_m=1,
                    cluster_n=2,
                    max_swizzle_size=16,
                    device_capacity=9,
                )
                cfg_192x128_12_s32 = GemmConfig(
                    tile_m=192,
                    tile_n=128,
                    pingpong=True,
                    is_dynamic_persistent=False,
                    cluster_m=1,
                    cluster_n=2,
                    max_swizzle_size=32,
                    device_capacity=9,
                )
                cfg_128x192_12_s64 = GemmConfig(
                    tile_m=128,
                    tile_n=192,
                    pingpong=True,
                    is_dynamic_persistent=False,
                    cluster_m=1,
                    cluster_n=2,
                    max_swizzle_size=64,
                    device_capacity=9,
                )
                cfg_128x208_21 = GemmConfig(
                    tile_m=128,
                    tile_n=208,
                    pingpong=True,
                    is_dynamic_persistent=False,
                    cluster_m=2,
                    cluster_n=1,
                    device_capacity=9,
                )

                xd = torch.empty((256, _MLP_K), dtype=torch.bfloat16, device=dev)
                od = torch.empty((256, _MLP_NH), dtype=torch.bfloat16, device=dev)
                own_wgu = w_gu is None
                wd = (
                    torch.empty((_MLP_N, _MLP_K), dtype=torch.bfloat16, device=dev)
                    if own_wgu
                    else w_gu
                )
                _GEGLU_PLANS[dev_idx] = (
                    _build_geglu_plan(mod_geglu, xd, wd, od, cfg_64x128_11),
                    _build_geglu_plan(mod_geglu, xd, wd, od, cfg_128x192_12),
                    _build_geglu_plan(mod_geglu, xd, wd, od, cfg_192x128_12),
                    _build_geglu_plan(mod_geglu, xd, wd, od, cfg_co_128x256_12),
                    _build_geglu_plan(mod_geglu, xd, wd, od, cfg_128x192_21),
                    _build_geglu_plan(mod_geglu, xd, wd, od, cfg_128x192_21_s16),
                    _build_geglu_plan(mod_geglu, xd, wd, od, cfg_192x128_12_s16),
                    _build_geglu_plan(mod_geglu, xd, wd, od, cfg_192x128_12_s32),
                    _build_geglu_plan(mod_geglu, xd, wd, od, cfg_128x192_12_s64),
                )
                if own_wgu:
                    del wd

                mod_plain = linear_act_mod(
                    None,
                    gated=False,
                    has_c=False,
                    has_rowvec=False,
                    has_colvec=False,
                    sr=False,
                    has_alpha=False,
                )
                own_wdn = w_dn is None
                wp = (
                    torch.empty((_MLP_K, _MLP_NH), dtype=torch.bfloat16, device=dev)
                    if own_wdn
                    else w_dn
                )
                wpt = wp.t()
                _DN_PLAIN_PLANS[dev_idx] = (
                    mod_plain.plan(
                        od, wpt, out={"mAuxOut": xd}, config=cfg_128x192_12
                    ),
                    mod_plain.plan(
                        od, wpt, out={"mAuxOut": xd}, config=cfg_128x208_21
                    ),
                    mod_plain.plan(
                        od, wpt, out={"mAuxOut": xd}, config=cfg_128x192_21_s16
                    ),
                )
                if own_wdn:
                    del wp
                del xd, od, wpt
                torch.cuda.empty_cache()
            _QUACK_WARMED_DEVS.add(dev_idx)
            return True
        except Exception:
            _QUACK_FAILED = True
            return False


def _launch_plan(plan, x: torch.Tensor, w_nk: torch.Tensor, out: torch.Tensor) -> None:
    if _RUN_GEMM_EPI_PLAN is not None and not plan.swapped and not plan.scratch:
        b_arg = w_nk.t() if plan.b_kn else w_nk
        _RUN_GEMM_EPI_PLAN(plan.gemm_plan, x, b_arg, None, None, {"mAuxOut": out})
    else:
        plan.run(x, w_nk.t(), out={"mAuxOut": out})


def _select_geglu_plan(plans: tuple, m: int):
    (
        p_64x128_11,
        p_128x192_12,
        p_192x128_12,
        p_co_128x256_12,
        p_128x192_21,
        p_128x192_21_s16,
        p_192x128_12_s16,
        p_192x128_12_s32,
        p_128x192_12_s64,
    ) = plans
    if m <= 64:
        return p_64x128_11
    if m <= 128:
        return p_128x192_12
    if m <= 144:
        return None
    if m <= 192:
        return p_192x128_12
    if m <= 256:
        return p_128x192_21
    if m <= 320:
        return None
    if m <= 384:
        return p_co_128x256_12
    if m <= 448:
        return None
    if m <= 512:
        return p_128x192_21
    if m <= 640:
        return None
    if m <= 768:
        return p_128x192_21
    if m <= 896:
        return None
    if m <= 1024:
        return p_128x192_21
    if m <= 1408:
        return None
    # For ALL M >= 1409 (incl. profile_run M=8192/12800/16384), ALWAYS use quack
    # so the [M, 43008] BF16 intermediate (705 MiB..1.31 GiB) is never allocated.
    # Avoid cluster_m=2 256-row rounding on unaligned & odd-128 M (eval-5203cacdc35f, eval-516207b94ebf).
    if 4097 <= m <= 4224:
        return p_192x128_12_s32
    if 4480 <= m <= 4544:
        return p_128x192_12_s64
    if 8193 <= m <= 8256:
        return p_192x128_12_s16
    if m == 12288:
        return p_192x128_12_s32
    if 2049 <= m <= 2060:
        return p_192x128_12_s32  # 10..12/14 -0.15..-0.32 ms/60L vs s8
    if (2061 <= m <= 2112) or (2881 <= m <= 3072) or (12289 <= m <= 12480):
        return p_192x128_12
    if (3073 <= m <= 3200) or (6145 <= m <= 6208) or (4225 <= m <= 8320 and (m & 255) == 128):
        return p_128x192_12_s64
    if m > 4096 and (0 < (m & 255) <= 64):
        return p_192x128_12_s16
    return p_128x192_21


def _run_gu_prefill_into(
    x: torch.Tensor, w_gu: torch.Tensor, out: torch.Tensor
) -> None:
    m = x.shape[0]
    dev_idx = x.device.index
    if (
        not _QUACK_DISABLED
        and not _QUACK_FAILED
        and (x.data_ptr() & 15) == 0
        and (w_gu.data_ptr() & 15) == 0
        and (out.data_ptr() & 15) == 0
    ):
        plans = _GEGLU_PLANS.get(dev_idx)
        if plans is None and _warmup_quack(dev_idx, w_gu=w_gu):
            plans = _GEGLU_PLANS.get(dev_idx)
        if plans is not None:
            plan = _select_geglu_plan(plans, m)
            if plan is not None:
                _launch_plan(plan, x, w_gu, out)
                return
    gu_buf = torch.mm(x, w_gu.t())
    get_gemma4_31b_mlp_sm90_ext().launch_gelu_d21504(out, gu_buf)


def _run_dn_prefill_into(
    mid: torch.Tensor, w_dn: torch.Tensor, out: torch.Tensor
) -> None:
    m = mid.shape[0]
    dev_idx = mid.device.index
    if m <= _DN_MAX_M:
        ext = get_gemma4_31b_mlp_sm90_ext()
        ext.launch_dn_decode(out, _get_dn_workspace(dev_idx), mid, w_dn)
        return
    if (
        (
            4096 <= m <= 4128
            or 5120 <= m <= 5136
            or m in (4224, 5248, 7168, 7296, 8192, 8320, 9216, 10240, 12288, 12304)
        )
        and not _QUACK_DISABLED
        and not _QUACK_FAILED
        and (mid.data_ptr() & 15) == 0
        and (w_dn.data_ptr() & 15) == 0
        and (out.data_ptr() & 15) == 0
    ):
        pplans = _DN_PLAIN_PLANS.get(dev_idx)
        if pplans is not None:
            if m in (5120, 12288):
                _launch_plan(pplans[1], mid, w_dn, out)  # 5120: 12/12 -4.58..-4.89 ms/60L (0-ULP)
            elif m in (7168, 7296, 8192, 9216, 10240):
                _launch_plan(pplans[2], mid, w_dn, out)  # 7296: 14/14 -5.66..-7.46 ms/60L (0-ULP)
            else:
                _launch_plan(pplans[0], mid, w_dn, out)  # 4113..4128/5121..5136/5248/8320/12304 (10/10)
            return
    torch.mm(mid, w_dn.t(), out=out)


def _mlp_forward_impl(
    x: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor
) -> torch.Tensor:
    m = x.shape[0]
    if m == 0:
        return x.new_empty((0, _MLP_K))
    if not x.is_contiguous():
        x = x.contiguous()
    dev_idx = x.device.index
    if m <= 16:
        ext = get_gemma4_31b_mlp_sm90_ext()
        mid = torch.empty((m, _MLP_NH), dtype=torch.bfloat16, device=x.device)
        out = torch.empty((m, _MLP_K), dtype=torch.bfloat16, device=x.device)
        ext.launch_mlp_decode_pair(out, mid, _get_dn_workspace(dev_idx), x, w_gu, w_dn)
        return out
    if m > 12288:
        # Out-of-place fallback (L0 only): residual(168)+x(168)+out(168)+mid(168)=672 MiB < 760 MiB.
        chunk = 4096
        out = torch.empty((m, _MLP_K), dtype=torch.bfloat16, device=x.device)
        mid_buf = torch.empty((chunk, _MLP_NH), dtype=torch.bfloat16, device=x.device)
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            cur_mid = mid_buf if (end - start) == chunk else mid_buf[: end - start]
            _run_gu_prefill_into(x[start:end], w_gu, cur_mid)
            _run_dn_prefill_into(cur_mid, w_dn, out[start:end])
        return out
    mid = torch.empty((m, _MLP_NH), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((m, _MLP_K), dtype=torch.bfloat16, device=x.device)
    _run_gu_prefill_into(x, w_gu, mid)
    _run_dn_prefill_into(mid, w_dn, out)
    return out


def _mlp_forward_inplace_chunk(
    x: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor, large_chunk: int
) -> None:
    m = x.shape[0]
    if m == 0:
        return
    if not x.is_contiguous():
        out = _mlp_forward_impl(x, w_gu, w_dn)
        x.copy_(out)
        return
    dev_idx = x.device.index
    if m <= 16:
        ext = get_gemma4_31b_mlp_sm90_ext()
        mid = torch.empty((m, _MLP_NH), dtype=torch.bfloat16, device=x.device)
        # All gu kernels complete their CTA exit before dn passes griddepcontrol.wait
        # and writes out, so out == x is strictly race-free and bit-identical.
        ext.launch_mlp_decode_pair(x, mid, _get_dn_workspace(dev_idx), x, w_gu, w_dn)
        return
    if m > 12288:
        # In-place layers (L1..L59): sliding attn_out (256 MiB) is released in gemma4_31b_oproj_consume_into
        # for M>12288, so residual(168)+x(168)+mid(420)=756 MiB (0.74 GiB, -67 MiB below 823 MiB).
        # Head-to-head AB/BA on MLP v3.7 plans beats chunk=5632 on 8/8 shapes (98/112 pairs, -1.91..-5.62 ms/60L).
        chunk = large_chunk
        mid_buf = torch.empty((chunk, _MLP_NH), dtype=torch.bfloat16, device=x.device)
        for start in range(0, m, chunk):
            end = min(start + chunk, m)
            cur_mid = mid_buf if (end - start) == chunk else mid_buf[: end - start]
            _run_gu_prefill_into(x[start:end], w_gu, cur_mid)
            _run_dn_prefill_into(cur_mid, w_dn, x[start:end])
        return
    mid = torch.empty((m, _MLP_NH), dtype=torch.bfloat16, device=x.device)
    _run_gu_prefill_into(x, w_gu, mid)
    _run_dn_prefill_into(mid, w_dn, x)


def _mlp_forward_inplace_impl(
    x: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor
) -> None:
    _mlp_forward_inplace_chunk(x, w_gu, w_dn, 5632)


def _mlp_forward_inplace_10k_impl(
    x: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor
) -> None:
    # At M==16384, 11264+5120 routes the 5120 tail to DN QuACK pplans[1] (-3.55 ms/59L, 11/14)
    # while keeping peak VRAM at 336+462=798 MiB < 866 MiB (6,128 KV blocks unchanged).
    _mlp_forward_inplace_chunk(x, w_gu, w_dn, 11264 if x.shape[0] == 16384 else 10240)



_DISABLE_WS3_FUSE = os.environ.get("VLLM_GEMMA4_31B_MLP_WS3_FUSE", "1") == "0"


def _mlp_cross_norm_inplace_chunk(
    x: torch.Tensor,
    residual_in: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    w_post_ffn: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next_in: torch.Tensor,
    eps: float,
    large_chunk: int,
) -> None:
    m = x.shape[0]
    if m == 0:
        return
    if (
        not _DISABLE_WS3_FUSE
        and 4 <= m <= 16
        and x.is_contiguous()
        and residual_in.is_contiguous()
    ):
        ext = get_gemma4_31b_mlp_sm90_ext()
        mid = torch.empty((m, _MLP_NH), dtype=torch.bfloat16, device=x.device)
        ext.launch_mlp_decode_cross_norm(
            x,
            residual_in,
            mid,
            _get_dn_workspace(x.device.index),
            w_gu,
            w_dn,
            w_post_ffn,
            layer_scalar,
            w_next_in,
            float(eps),
        )
        return
    _mlp_forward_inplace_chunk(x, w_gu, w_dn, large_chunk)
    torch.ops.vllm.gemma4_31b_post_ffn_cross_norm_(
        x, residual_in, w_post_ffn, layer_scalar, w_next_in, eps
    )


def _mlp_cross_norm_inplace_impl(
    x: torch.Tensor,
    residual_in: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    w_post_ffn: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next_in: torch.Tensor,
    eps: float,
) -> None:
    _mlp_cross_norm_inplace_chunk(
        x, residual_in, w_gu, w_dn, w_post_ffn, layer_scalar, w_next_in, eps, 5632
    )


def _mlp_cross_norm_inplace_10k_impl(
    x: torch.Tensor,
    residual_in: torch.Tensor,
    w_gu: torch.Tensor,
    w_dn: torch.Tensor,
    w_post_ffn: torch.Tensor,
    layer_scalar: torch.Tensor,
    w_next_in: torch.Tensor,
    eps: float,
) -> None:
    _mlp_cross_norm_inplace_chunk(
        x,
        residual_in,
        w_gu,
        w_dn,
        w_post_ffn,
        layer_scalar,
        w_next_in,
        eps,
        11264 if x.shape[0] == 16384 else 10240,
    )


def _register_ops() -> None:
    global _OPS_REGISTERED, _OPS_LIB
    if _OPS_REGISTERED:
        return
    with _INIT_LOCK:
        if _OPS_REGISTERED:
            return
        lib = torch.library.Library("vllm", "FRAGMENT")
        lib.define(
            "gemma4_31b_mlp_forward(Tensor x, Tensor w_gu, Tensor w_dn) -> Tensor"
        )
        lib.impl("gemma4_31b_mlp_forward", _mlp_forward_impl, "CUDA")

        @torch.library.register_fake("vllm::gemma4_31b_mlp_forward")
        def _mlp_forward_fake(
            x: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor
        ) -> torch.Tensor:
            return x.new_empty((x.shape[0], w_dn.shape[0]))

        lib.define(
            "gemma4_31b_mlp_forward_inplace(Tensor(a!) x, Tensor w_gu, Tensor w_dn) -> ()"
        )
        lib.impl("gemma4_31b_mlp_forward_inplace", _mlp_forward_inplace_impl, "CUDA")

        @torch.library.register_fake("vllm::gemma4_31b_mlp_forward_inplace")
        def _mlp_forward_inplace_fake(
            x: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor
        ) -> None:
            return None

        lib.define(
            "gemma4_31b_mlp_forward_inplace_10k(Tensor(a!) x, Tensor w_gu, Tensor w_dn) -> ()"
        )
        lib.impl(
            "gemma4_31b_mlp_forward_inplace_10k",
            _mlp_forward_inplace_10k_impl,
            "CUDA",
        )

        @torch.library.register_fake("vllm::gemma4_31b_mlp_forward_inplace_10k")
        def _mlp_forward_inplace_10k_fake(
            x: torch.Tensor, w_gu: torch.Tensor, w_dn: torch.Tensor
        ) -> None:
            return None

        lib.define(
            "gemma4_31b_mlp_cross_norm_inplace(Tensor(a!) x, Tensor(b!) residual_in, Tensor w_gu, Tensor w_dn, Tensor w_post_ffn, Tensor layer_scalar, Tensor w_next_in, float eps) -> ()"
        )
        lib.impl(
            "gemma4_31b_mlp_cross_norm_inplace",
            _mlp_cross_norm_inplace_impl,
            "CUDA",
        )

        @torch.library.register_fake("vllm::gemma4_31b_mlp_cross_norm_inplace")
        def _mlp_cross_norm_inplace_fake(
            x: torch.Tensor,
            residual_in: torch.Tensor,
            w_gu: torch.Tensor,
            w_dn: torch.Tensor,
            w_post_ffn: torch.Tensor,
            layer_scalar: torch.Tensor,
            w_next_in: torch.Tensor,
            eps: float,
        ) -> None:
            return None

        lib.define(
            "gemma4_31b_mlp_cross_norm_inplace_10k(Tensor(a!) x, Tensor(b!) residual_in, Tensor w_gu, Tensor w_dn, Tensor w_post_ffn, Tensor layer_scalar, Tensor w_next_in, float eps) -> ()"
        )
        lib.impl(
            "gemma4_31b_mlp_cross_norm_inplace_10k",
            _mlp_cross_norm_inplace_10k_impl,
            "CUDA",
        )

        @torch.library.register_fake("vllm::gemma4_31b_mlp_cross_norm_inplace_10k")
        def _mlp_cross_norm_inplace_10k_fake(
            x: torch.Tensor,
            residual_in: torch.Tensor,
            w_gu: torch.Tensor,
            w_dn: torch.Tensor,
            w_post_ffn: torch.Tensor,
            layer_scalar: torch.Tensor,
            w_next_in: torch.Tensor,
            eps: float,
        ) -> None:
            return None

        _OPS_LIB = lib
        _OPS_REGISTERED = True


def warmup_gemma4_31b_mlp_sm90(
    device: int | torch.device | None = None,
    w_gu: torch.Tensor | None = None,
    w_dn: torch.Tensor | None = None,
) -> bool:
    """Compile C++ extension + QuACK EpiPlans and allocate static workspace."""
    if _DISABLED or not torch.cuda.is_available():
        return False
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        dev_idx = 0 if device.index is None else int(device.index)
    else:
        dev_idx = int(device)
    if torch.cuda.get_device_capability(dev_idx) != (9, 0):
        return False
    _register_ops()
    get_gemma4_31b_mlp_sm90_ext()
    _get_dn_workspace(dev_idx)
    _warmup_quack(dev_idx, w_gu=w_gu, w_dn=w_dn)
    return True


_register_ops()
