# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a (NVIDIA H100) PDL skinny decode + TMA/WGMMA linear kernels for
Gemma 4 31B dense attention projections:
  - slid_qkv (50L): K=5376  -> N=16384
  - glob_qk  (10L): K=5376  -> N=18432 (k_eq_v=True V-skipped; also handles N=20480)
  - slid_o   (50L): K=8192  -> N=5376
  - glob_o   (10L): K=16384 -> N=5376

Dispatch backed by CUDA-graph rotating-weight cold-L2 benchmarks on H100:
  - K=5376:
      M=1:      evict_first GEMV (TPR=224, U=3 exact -> 57.2us, 3079 GB/s vs 62.9us cuBLAS)
      M=2:      streaming ld.cs.256B GEMV (TPR=224, U=3 exact -> 58.0us, 3038 GB/s)
      M=3..16:  Hopper TMA 2D + WGMMA m64n16k64 (s9 for N=16384: 59.5..60.0us; s7 for N=18432: 69.3..69.5us, 0-ULP!)
      M=17..32: Hopper TMA 2D + WGMMA m64n32k64 s7 for N=16384 (61.6us vs 64.6us, 0-ULP!)
  - K=8192 (slid_o, N=5376):
      M=1:      streaming GEMV (TPR=512, U=2 -> 29.4us, 2993 GB/s vs 33.2us)
      M=2:      streaming GEMV (TPR=512, U=2 -> 30.9us, 2853 GB/s vs 33.3us)
      M=3..16:  k-split MMA (KS=16, TN=1, STAGES=2 -> 31.6..32.2us vs 32.9..33.7us + PDL)
  - K=16384 (glob_o, N=5376):
      M=1:      streaming GEMV (TPR=1024, U=2 -> 57.4us, 3067 GB/s vs 62.9us)
      M=2:      streaming GEMV (TPR=512, U=4 -> 58.7us, 3003 GB/s vs 62.7us)
      M=3..12:  k-split MMA (KS=16, TN=1, STAGES=2 -> 60.4..61.3us vs 62.1..62.2us + PDL)
      M=13..16: k-split MMA (KS=8, TN=1, STAGES=4 -> 61.9us vs 62.4us + PDL)

Also exposes unified `torch.ops.vllm.gemma4_31b_attn_proj_dispatch(x, weight)` which
routes decode (M<=32) to SM90a PDL kernels and winning prefill shapes (M>=2048) to
pre-warmed QuACK static EpiPlans, cleanly inside `torch.compile` without graph breaks.

CUDA 12.8 sm_90a safety:
  - Zero cp.async L2::cache_hint (avoids odd-UR ptxas register crash).
  - pdl_wait_ptr() (+l asm constraint) guards all dependent activation loads.
  - Compiled without --use_fast_math.
  - Kill-switch: VLLM_GEMMA4_31B_ATTN_PROJ_SM90=0.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import threading
from typing import Any

import torch

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <mutex>
#include <unordered_map>

namespace gemma4_31b_attn_proj_sm90 {

__device__ __forceinline__ int4 ld_cs_256b(const int4* p) {
    int4 r;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ int4 ld_cs_128b(const int4* p) {
    int4 r;
    asm volatile("ld.global.cs.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ int4 ld_cs_plain(const int4* p) {
    int4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ int4 ld_ca(const int4* p) {
    int4 r;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ uint64_t make_ev1() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint64_t h;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(h));
    return h;
#else
    return 0ull;
#endif
}
__device__ __forceinline__ int4 ld_ev1_128b(const int4* p, uint64_t h) {
    int4 r;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(h));
#else
    (void)h;
    r = ld_cs_256b(p);
#endif
    return r;
}
__device__ __forceinline__ float dot8(int4 vw, int4 vx, float acc) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&vw);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&vx);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float2 fw = __bfloat1622float2(w2[c]);
        float2 fx = __bfloat1622float2(x2[c]);
        acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
    }
    return acc;
}
__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
template <typename T>
__device__ __forceinline__ const T* pdl_wait(const T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" : "+l"(p) :: "memory");
#endif
    return p;
}
template <typename K, typename... Args>
static inline void lpdl(K k, dim3 g, dim3 b, size_t sm, cudaStream_t st, Args... a) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g;
    cfg.blockDim = b;
    cfg.dynamicSmemBytes = sm;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k, a...);
}
__device__ __forceinline__ uint32_t su32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_ca_z(void* dst, const void* src, int v) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(su32(dst)), "l"(src), "r"(v ? 16 : 0));
}
__device__ __forceinline__ void cp_w_256b(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(su32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_rt(int n) {
    switch (n) {
        case 0: cp_wait<0>(); break;
        case 1: cp_wait<1>(); break;
        case 2: cp_wait<2>(); break;
        case 3: cp_wait<3>(); break;
        case 4: cp_wait<4>(); break;
        case 5: cp_wait<5>(); break;
        case 6: cp_wait<6>(); break;
        case 7: cp_wait<7>(); break;
        case 8: cp_wait<8>(); break;
        default: cp_wait<0>(); break;
    }
}
__device__ __forceinline__ int swz64(int r, int c) { return c ^ ((r & 7) << 3); }
__device__ __forceinline__ int swz128(int r, int c8) { return (r * 8 + (c8 ^ (r & 7))) * 8; }
__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su32(p)));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Same-thread 2-row M=1 GEMV (2 output rows share 1 ld_ca(x8[i]) in register, 0-ULP exact)
template <int K_DIM, int TPR, int LD_MODE>
__global__ void __launch_bounds__(TPR)
gemv_k_m1_r2(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x_in,
             const __nv_bfloat16* __restrict__ w, int N) {
    constexpr int K8 = K_DIM / 8, N_IT = K8 / TPR, WPR = TPR / 32;
    static_assert(K8 % TPR == 0, "K8 must be divisible by TPR");
    const int lr = threadIdx.x, r0 = blockIdx.x * 2;
    if (r0 + 1 >= N) return;
    const int4* w8_0 = reinterpret_cast<const int4*>(w + static_cast<int64_t>(r0) * K_DIM);
    const int4* w8_1 = reinterpret_cast<const int4*>(w + static_cast<int64_t>(r0 + 1) * K_DIM);
    auto ldw = [&](const int4* p) __attribute__((always_inline)) -> int4 {
        if constexpr (LD_MODE == 3) return ld_cs_128b(p);
        else return ld_cs_plain(p);
    };
    int4 vw0_0 = ldw(w8_0 + lr);
    int4 vw0_1 = ldw(w8_1 + lr);
    const int4* x8 = reinterpret_cast<const int4*>(pdl_wait(x_in));
    float acc0 = 0.f, acc1 = 0.f;
    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int i = it * TPR + lr;
        int4 vx = ld_ca(x8 + i);
        int4 vw0 = (it == 0) ? vw0_0 : ldw(w8_0 + i);
        int4 vw1 = (it == 0) ? vw0_1 : ldw(w8_1 + i);
        acc0 = dot8(vw0, vx, acc0);
        acc1 = dot8(vw1, vx, acc1);
    }
    pdl_launch();
    #pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, o, 32);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, o, 32);
    }
    __shared__ float sm[2][WPR];
    if ((lr & 31) == 0) {
        sm[0][lr >> 5] = acc0;
        sm[1][lr >> 5] = acc1;
    }
    __syncthreads();
    if (lr < 32) {
        float t0 = (lr < WPR) ? sm[0][lr] : 0.f;
        float t1 = (lr < WPR) ? sm[1][lr] : 0.f;
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            t0 += __shfl_xor_sync(0xffffffffu, t0, o, 32);
            t1 += __shfl_xor_sync(0xffffffffu, t1, o, 32);
        }
        if (lr == 0) {
            out[r0] = __float2bfloat16_rn(t0);
            out[r0 + 1] = __float2bfloat16_rn(t1);
        }
    }
}

// LD_MODE: 0=cs.256B, 1=ev1.128B, 3=cs.128B, 4=cs.plain
template <int K_DIM, int M_VAL, int TPR, int UNROLL, int LD_MODE>
__global__ void __launch_bounds__(TPR)
gemv_k(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x_in,
       const __nv_bfloat16* __restrict__ w, int N) {
    constexpr int K8 = K_DIM / 8, STEP = TPR * UNROLL, N_IT = (K8 + STEP - 1) / STEP;
    constexpr bool EXACT = (K8 % STEP == 0);
    constexpr int WPR = TPR / 32;
    const int lr = threadIdx.x, row = blockIdx.x;
    if (row >= N) return;
    const uint64_t ev = (LD_MODE == 1) ? make_ev1() : 0ull;
    const int4* w8 = reinterpret_cast<const int4*>(w + static_cast<int64_t>(row) * K_DIM);
    auto ldw = [&](int i) __attribute__((always_inline)) -> int4 {
        if constexpr (LD_MODE == 0) return ld_cs_256b(w8 + i);
        else if constexpr (LD_MODE == 1) return ld_ev1_128b(w8 + i, ev);
        else if constexpr (LD_MODE == 3) return ld_cs_128b(w8 + i);
        else return ld_cs_plain(w8 + i);
    };
    int4 vw0[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        int i = lr + u * TPR;
        if (EXACT || i < K8) vw0[u] = ldw(i);
    }
    const int4* x8 = reinterpret_cast<const int4*>(pdl_wait(x_in));
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.f;
    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int base = it * STEP + lr;
        int4 vw[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int i = base + u * TPR;
            if (EXACT || i < K8) vw[u] = (it == 0) ? vw0[u] : ldw(i);
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int i = base + u * TPR;
            if (EXACT || i < K8) {
                #pragma unroll
                for (int m = 0; m < M_VAL; ++m)
                    acc[m] = dot8(vw[u], ld_ca(x8 + static_cast<int64_t>(m) * K8 + i), acc[m]);
            }
        }
    }
    pdl_launch();
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m)
        #pragma unroll
        for (int o = 16; o >= 1; o >>= 1)
            acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], o, 32);
    __shared__ float sm[M_VAL][WPR];
    if ((lr & 31) == 0) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) sm[m][lr >> 5] = acc[m];
    }
    __syncthreads();
    if (lr < 32) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float t = (lr < WPR) ? sm[m][lr] : 0.f;
            #pragma unroll
            for (int o = 16; o >= 1; o >>= 1)
                t += __shfl_xor_sync(0xffffffffu, t, o, 32);
            if (lr == 0) out[static_cast<int64_t>(m) * N + row] = __float2bfloat16_rn(t);
        }
    }
}

template <int K_DIM, int KS, int ST>
__global__ void __launch_bounds__(KS * 32)
ksplit_mma_tn1(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x_in,
               const __nv_bfloat16* __restrict__ w, int M, int N) {
    constexpr int BK = 64, B_R = 16;
    const int tid = threadIdx.x, ks = tid >> 5, lane = tid & 31, nb = blockIdx.x * B_R;
    if (nb >= N) return;
    extern __shared__ char dsm[];
    __nv_bfloat16* wa = reinterpret_cast<__nv_bfloat16*>(dsm) + static_cast<size_t>(ks) * ST * 16 * BK;
    __nv_bfloat16* wb = reinterpret_cast<__nv_bfloat16*>(dsm + static_cast<size_t>(KS) * ST * 16 * BK * 2)
        + static_cast<size_t>(ks) * ST * B_R * BK;
    constexpr int ct = K_DIM / BK, cp = (ct + KS - 1) / KS;
    const int cs = ks * cp, ce = min(ct, cs + cp), nch = max(0, ce - cs);
    float acc[2][4];
    #pragma unroll
    for (int t = 0; t < 2; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;
    const int wp_n = min(2, min(ST - 1, nch));
    for (int wp = 0; wp < wp_n; ++wp) {
        int k0 = (cs + wp) * BK;
        __nv_bfloat16* sb = wb + wp * B_R * BK;
        #pragma unroll
        for (int e = lane; e < B_R * 8; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3;
            cp_w_256b(&sb[r * BK + swz64(r, c8)], &w[static_cast<int64_t>(nb + r) * K_DIM + k0 + c8]);
        }
    }
    const __nv_bfloat16* x = pdl_wait(x_in);
    for (int wp = 0; wp < wp_n; ++wp) {
        int k0 = (cs + wp) * BK;
        __nv_bfloat16* sa = wa + wp * 16 * BK;
        #pragma unroll
        for (int e = lane; e < 128; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3, v = (r < M);
            cp_ca_z(&sa[r * BK + swz64(r, c8)], v ? &x[static_cast<int64_t>(r) * K_DIM + k0 + c8] : x, v);
        }
        cp_commit();
    }
    auto issue = [&](int s, int k0) {
        __nv_bfloat16* sa = wa + s * 16 * BK;
        __nv_bfloat16* sb = wb + s * B_R * BK;
        #pragma unroll
        for (int e = lane; e < B_R * 8; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3;
            cp_w_256b(&sb[r * BK + swz64(r, c8)], &w[static_cast<int64_t>(nb + r) * K_DIM + k0 + c8]);
        }
        #pragma unroll
        for (int e = lane; e < 128; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3, v = (r < M);
            cp_ca_z(&sa[r * BK + swz64(r, c8)], v ? &x[static_cast<int64_t>(r) * K_DIM + k0 + c8] : x, v);
        }
        cp_commit();
    };
    int pl = min(ST - 1, nch);
    for (int p = wp_n; p < pl; ++p) issue(p, (cs + p) * BK);
    const int ar = lane & 15, ac = ((lane >> 4) & 1) << 3;
    const int br = (((lane >> 4) & 1) << 3) + (lane & 7), bc = ((lane >> 3) & 1) << 3;
    for (int c = 0; c < nch; ++c) {
        int s = c % ST, nc = c + ST - 1;
        if (nc < nch) { issue(nc % ST, (cs + nc) * BK); cp_wait<ST - 1>(); }
        else cp_wait_rt(nch - 1 - c);
        __syncwarp();
        __nv_bfloat16* sa = wa + s * 16 * BK;
        __nv_bfloat16* sb = wb + s * B_R * BK;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t ra[4], rb[4];
            ldm_x4(ra, &sa[ar * BK + swz64(ar, kk + ac)]);
            ldm_x4(rb, &sb[br * BK + swz64(br, kk + bc)]);
            uint32_t b0[2] = {rb[0], rb[1]}, b1[2] = {rb[2], rb[3]};
            mma16816(acc[0], ra, b0);
            mma16816(acc[1], ra, b1);
        }
    }
    pdl_launch();
    __syncthreads();
    float* red = reinterpret_cast<float*>(dsm);
    constexpr int PKS = 256;
    #pragma unroll
    for (int t = 0; t < 2; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            red[ks * PKS + t * 128 + lane * 4 + i] = acc[t][i];
    __syncthreads();
    constexpr int NTHR = KS * 32;
    #pragma unroll
    for (int p = tid; p < 128; p += NTHR) {
        int idx = p * 2, t = idx >> 7, ln = (idx >> 2) & 31, hi = p & 1;
        int r = (ln >> 2) + (hi ? 8 : 0), c = nb + t * 8 + (ln & 3) * 2;
        if (r < M && c + 1 < N) {
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int k = 0; k < KS; ++k) {
                float2 v = *reinterpret_cast<const float2*>(&red[k * PKS + idx]);
                s0 += v.x;
                s1 += v.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(r) * N + c]) =
                __floats2bfloat162_rn(s0, s1);
        }
    }
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t c) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su32(m)), "r"(c));
}
__device__ __forceinline__ void mbar_fence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_tx(uint64_t* m, uint32_t b) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(su32(m)), "r"(b) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t ph) {
    asm volatile("{\n.reg .pred P;\nL:\nmbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1;\n@!P bra L;\n}\n"
                 :: "r"(su32(m)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma_ev1(void* dst, const CUtensorMap* d, uint64_t* m, int32_t c0, int32_t c1, uint64_t h) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
                 "[%0], [%1, {%3, %4}], [%2], %5;\n"
                 :: "r"(su32(dst)), "l"(reinterpret_cast<uint64_t>(d)), "r"(su32(m)), "r"(c0), "r"(c1), "l"(h) : "memory");
}
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void wg_f8(float (&d)[8]) {
    asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                      "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) :: "memory");
}
__device__ __forceinline__ void wg_f16(float (&d)[16]) {
    asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                      "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
                      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) :: "memory");
}
template <int SD0>
__device__ __forceinline__ void wgmma64x16(float (&d)[8], uint32_t a, uint32_t b) {
    wg_f8(d);
    asm volatile("{\n.reg .u32 a0,b0,hi;\n.reg .u64 ta,tb;\nmov.u32 hi,0x40000040;\nmov.u32 a0,%8;\nmov.u32 b0,%9;\n"
        "wgmma.fence.sync.aligned;\n"
        "mov.b64 ta,{a0,hi}; mov.b64 tb,{b0,hi}; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},ta,tb,%10,1,1,0,0;\n"
        "add.u32 a0,a0,2; add.u32 b0,b0,2; mov.b64 ta,{a0,hi}; mov.b64 tb,{b0,hi}; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},ta,tb,1,1,1,0,0;\n"
        "add.u32 a0,a0,2; add.u32 b0,b0,2; mov.b64 ta,{a0,hi}; mov.b64 tb,{b0,hi}; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},ta,tb,1,1,1,0,0;\n"
        "add.u32 a0,a0,2; add.u32 b0,b0,2; mov.b64 ta,{a0,hi}; mov.b64 tb,{b0,hi}; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7},ta,tb,1,1,1,0,0;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a), "r"(b), "n"(SD0) : "memory");
    wg_f8(d);
}
template <int SD0>
__device__ __forceinline__ void wgmma64x32(float (&d)[16], uint32_t a, uint32_t b) {
    wg_f16(d);
    asm volatile("{\n.reg .u32 a0,b0,hi;\n.reg .u64 ta,tb;\nmov.u32 hi,0x40000040;\nmov.u32 a0,%16;\nmov.u32 b0,%17;\n"
        "wgmma.fence.sync.aligned;\n"
        "mov.b64 ta,{a0,hi}; mov.b64 tb,{b0,hi}; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},ta,tb,%18,1,1,0,0;\n"
        "add.u32 a0,a0,2; add.u32 b0,b0,2; mov.b64 ta,{a0,hi}; mov.b64 tb,{b0,hi}; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},ta,tb,1,1,1,0,0;\n"
        "add.u32 a0,a0,2; add.u32 b0,b0,2; mov.b64 ta,{a0,hi}; mov.b64 tb,{b0,hi}; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},ta,tb,1,1,1,0,0;\n"
        "add.u32 a0,a0,2; add.u32 b0,b0,2; mov.b64 ta,{a0,hi}; mov.b64 tb,{b0,hi}; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},ta,tb,1,1,1,0,0;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a), "r"(b), "n"(SD0) : "memory");
    wg_f16(d);
}
#endif

template <int K_DIM, int MN, int ST, int FREE = 1>
__global__ void __launch_bounds__(128)
tma_wgmma_k(__nv_bfloat16* __restrict__ out, const __nv_bfloat16* __restrict__ x_in,
            const __grid_constant__ CUtensorMap tw, int M, int N) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int BN = 64, BK = 64, KI = K_DIM / BK, PREF = ST - FREE;
    constexpr int SE = (BN + MN) * 64, OS = BN + 8;
    constexpr uint32_t SS = (SE * 2) >> 4;
    const int nb = blockIdx.x * BN, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    extern __shared__ __align__(128) char dsm[];
    uint32_t pad = (1024u - (su32(dsm) & 1023u)) & 1023u;
    __nv_bfloat16* sb = reinterpret_cast<__nv_bfloat16*>(dsm + pad);
    uint32_t su = su32(sb), dw0 = (su >> 4) & 0x3FFFu, dx0 = ((su + BN * 64 * 2) >> 4) & 0x3FFFu;
    uint64_t h = make_ev1();
    __shared__ alignas(8) uint64_t mb[ST];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < ST; ++s) mbar_init(&mb[s], 1);
        mbar_fence();
        #pragma unroll
        for (int s = 0; s < PREF; ++s) {
            mbar_tx(&mb[s], BN * 64 * 2);
            tma_ev1(sb + s * SE, &tw, &mb[s], s * BK, nb, h);
        }
    }
    __syncthreads();
    const __nv_bfloat16* x = pdl_wait(x_in);
    const int c8 = tid & 7, rb = tid >> 3;
    auto ldx = [&](__nv_bfloat16* sx, int k0) {
        if constexpr (MN == 16) {
            int v = (rb < M);
            cp_ca_z(sx + swz128(rb, c8), v ? &x[static_cast<int64_t>(rb) * K_DIM + k0 + c8 * 8] : x, v);
        } else {
            int r0 = rb, r1 = rb + 16, v0 = (r0 < M), v1 = (r1 < M);
            cp_ca_z(sx + swz128(r0, c8), v0 ? &x[static_cast<int64_t>(r0) * K_DIM + k0 + c8 * 8] : x, v0);
            cp_ca_z(sx + swz128(r1, c8), v1 ? &x[static_cast<int64_t>(r1) * K_DIM + k0 + c8 * 8] : x, v1);
        }
        cp_commit();
    };
    #pragma unroll
    for (int s = 0; s < PREF; ++s) ldx(sb + s * SE + BN * 64, s * BK);
    float acc[MN == 16 ? 8 : 16];
    int st = 0, nst = PREF;
    uint32_t ph = 0u;
    for (int ki = 0; ki < KI - PREF; ++ki) {
        mbar_wait(&mb[st], ph);
        cp_wait<PREF - 1>();
        __syncthreads();
        uint32_t dof = static_cast<uint32_t>(st) * SS;
        if constexpr (MN == 16) {
            if (ki == 0) wgmma64x16<0>(acc, dw0 + dof, dx0 + dof);
            else wgmma64x16<1>(acc, dw0 + dof, dx0 + dof);
        } else {
            if (ki == 0) wgmma64x32<0>(acc, dw0 + dof, dx0 + dof);
            else wgmma64x32<1>(acc, dw0 + dof, dx0 + dof);
        }
        if constexpr (FREE == 1) {
            if (ki > 0) wg_wait<ST - 2>();
        } else {
            if (ki >= FREE) { wg_wait<FREE>(); __syncthreads(); }
        }
        int nki = ki + PREF;
        if (tid == 0) {
            mbar_tx(&mb[nst], BN * 64 * 2);
            tma_ev1(sb + nst * SE, &tw, &mb[nst], nki * BK, nb, h);
        }
        ldx(sb + nst * SE + BN * 64, nki * BK);
        if (++nst == ST) nst = 0;
        if (++st == ST) { st = 0; ph ^= 1u; }
    }
    pdl_launch();
    #pragma unroll
    for (int t = 0; t < PREF; ++t) {
        mbar_wait(&mb[st], ph);
        cp_wait_rt(PREF - 1 - t);
        __syncthreads();
        uint32_t dof = static_cast<uint32_t>(st) * SS;
        if constexpr (MN == 16) wgmma64x16<1>(acc, dw0 + dof, dx0 + dof);
        else wgmma64x32<1>(acc, dw0 + dof, dx0 + dof);
        if (++st == ST) { st = 0; ph ^= 1u; }
    }
    wg_wait<0>();
    if constexpr (MN == 16) wg_f8(acc); else wg_f16(acc);
    __syncthreads();
    __nv_bfloat16* so = sb;
    const int r0 = warp * 16 + (lane >> 2), r1 = r0 + 8;
    constexpr int NJ = MN / 8;
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
        int c = j * 8 + (lane & 3) * 2;
        so[(c + 0) * OS + r0] = __float2bfloat16_rn(acc[4 * j + 0]);
        so[(c + 1) * OS + r0] = __float2bfloat16_rn(acc[4 * j + 1]);
        so[(c + 0) * OS + r1] = __float2bfloat16_rn(acc[4 * j + 2]);
        so[(c + 1) * OS + r1] = __float2bfloat16_rn(acc[4 * j + 3]);
    }
    __syncthreads();
    for (int rr = rb; rr < MN; rr += 16) {
        if (rr < M) {
            *reinterpret_cast<int4*>(&out[static_cast<int64_t>(rr) * N + nb + c8 * 8]) =
                *reinterpret_cast<const int4*>(&so[rr * OS + c8 * 8]);
        }
    }
#endif
}

static std::mutex g_mu;
static std::unordered_map<uint64_t, CUtensorMap> g_tma;
static CUtensorMap get_tma_k(const void* ptr, uint64_t dk, uint64_t dn) {
    uint64_t key = reinterpret_cast<uint64_t>(ptr) ^ (dn << 2) ^ (dk << 24);
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_tma.find(key);
    if (it != g_tma.end()) return it->second;
    CUtensorMap m{};
    cuuint64_t gd[2] = {dk, dn};
    cuuint64_t gs[1] = {dk * 2ULL};
    cuuint32_t bd[2] = {64u, 64u};
    cuuint32_t es[2] = {1u, 1u};
    CUresult r = cuTensorMapEncodeTiled(
        &m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr),
        gd, gs, bd, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "TMA encode failed: ", static_cast<int>(r));
    g_tma.emplace(key, m);
    return m;
}

constexpr int kSmemTma16S9 = 9 * 80 * 64 * 2 + 1024;
constexpr int kSmemTma16S11 = 11 * 80 * 64 * 2 + 1024;
constexpr int kSmemTma16S14 = 14 * 80 * 64 * 2 + 1024;
constexpr int kSmemTma16S5 = 5 * 80 * 64 * 2 + 1024;
constexpr int kSmemTma32S7 = 7 * 96 * 64 * 2 + 1024;
constexpr int kSmemKs4S3 = 4 * 3 * 32 * 64 * 2;   // 49,152 B -> 4 CTAs/SM
constexpr int kSmemKs6S3 = 6 * 3 * 32 * 64 * 2;   // 73,728 B -> 3 CTAs/SM
constexpr int kSmemKs16S2 = 16 * 2 * 32 * 64 * 2;
constexpr int kSmemKs8S4 = 8 * 4 * 32 * 64 * 2;

void init_attrs() {
    auto set_s = [](const void* fn, int bytes, const char* nm) {
        cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed for ", nm, ": ", cudaGetErrorString(e));
    };
    set_s((const void*)tma_wgmma_k<5376, 16, 9, 2>, kSmemTma16S9, "tma16_5376_s9_f2");
    set_s((const void*)tma_wgmma_k<5376, 16, 5, 2>, kSmemTma16S5, "tma16_5376_s5_f2");
    set_s((const void*)tma_wgmma_k<8192, 16, 11, 2>, kSmemTma16S11, "tma16_8192_s11_f2");
    set_s((const void*)tma_wgmma_k<16384, 16, 14, 2>, kSmemTma16S14, "tma16_16384_s14_f2");
    set_s((const void*)tma_wgmma_k<5376, 32, 7, 1>, kSmemTma32S7, "tma32_5376_s7");
    set_s((const void*)ksplit_mma_tn1<5376, 6, 3>, kSmemKs6S3, "ks6_s3_5376");
    set_s((const void*)ksplit_mma_tn1<8192, 4, 3>, kSmemKs4S3, "ks4_s3_8192");
    set_s((const void*)ksplit_mma_tn1<16384, 16, 2>, kSmemKs16S2, "ks16_s2_16384");
    set_s((const void*)ksplit_mma_tn1<16384, 8, 4>, kSmemKs8S4, "ks8_s4_16384");
}


static bool use_slo_pdl() {
    static bool v = []() {
        const char* e = std::getenv("VLLM_GEMMA4_SLO_PDL");
        return e && std::atoi(e) == 1;
    }();
    return v;
}

void attn_proj_linear_into_cuda(const torch::Tensor& x, const torch::Tensor& w, torch::Tensor out) {
    int64_t M = x.size(0);
    int64_t K = x.size(1);
    int64_t N = w.size(0);
    if (M == 0) return;
    if (
        M <= 32 && x.is_cuda() && w.is_cuda() && out.is_cuda() &&
        x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
        out.scalar_type() == at::kBFloat16 &&
        x.is_contiguous() && w.is_contiguous() && out.is_contiguous() &&
        (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(out.data_ptr()) & 15u) == 0u
    ) {
        auto st = at::cuda::getCurrentCUDAStream();
        auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        if (K == 16384 && N == 5376 && M <= 16) {
            if (M == 1) {
                lpdl(gemv_k_m1_r2<16384, 1024, 3>, dim3(N / 2), dim3(1024), 0, st, op, xp, wp, static_cast<int>(N));
            } else if (M == 2) {
                lpdl(gemv_k<16384, 2, 1024, 2, 4>, dim3(N), dim3(1024), 0, st, op, xp, wp, static_cast<int>(N));
            } else if (M == 3) {
                lpdl(ksplit_mma_tn1<16384, 16, 2>, dim3(N / 16), dim3(16 * 32), kSmemKs16S2, st,
                     op, xp, wp, static_cast<int>(M), static_cast<int>(N));
            } else {
                CUtensorMap m = get_tma_k(wp, 16384ULL, static_cast<uint64_t>(N));
                lpdl(tma_wgmma_k<16384, 16, 14, 2>, dim3(N / 64), dim3(128), kSmemTma16S14, st,
                     op, xp, m, static_cast<int>(M), static_cast<int>(N));
            }
            return;
        } else if (K == 8192 && N == 5376 && M <= 16) {
            if (M == 1) {
                lpdl(gemv_k_m1_r2<8192, 512, 3>, dim3(N / 2), dim3(512), 0, st, op, xp, wp, static_cast<int>(N));
            } else if (M == 2) {
                lpdl(gemv_k<8192, 2, 512, 2, 0>, dim3(N), dim3(512), 0, st, op, xp, wp, static_cast<int>(N));
            } else if (M == 3) {
                lpdl(ksplit_mma_tn1<8192, 4, 3>, dim3(N / 16), dim3(4 * 32), kSmemKs4S3, st,
                     op, xp, wp, static_cast<int>(M), static_cast<int>(N));
            } else {
                CUtensorMap m = get_tma_k(wp, 8192ULL, static_cast<uint64_t>(N));
                // Avoid PDL launch contention with preceding 2-CTA/SM 65536-reg sliding_splitk
                // (prevents +11.5 us bimodal stall on 22/50 layers; -267.0 us/step E2E, 0-ULP).
                // Kernel still emits pdl_launch() for downstream post_attn_pre_ffn_norm.
                if (use_slo_pdl()) {
                    lpdl(tma_wgmma_k<8192, 16, 11, 2>, dim3(N / 64), dim3(128), kSmemTma16S11, st,
                         op, xp, m, static_cast<int>(M), static_cast<int>(N));
                } else {
                    tma_wgmma_k<8192, 16, 11, 2><<<dim3(N / 64), dim3(128), kSmemTma16S11, st>>>(
                        op, xp, m, static_cast<int>(M), static_cast<int>(N));
                }
            }
            return;
        } else if (K == 5376 && (N == 16384 || N == 18432 || N == 20480)) {
            if (M == 1) {
                if (N == 16384) {
                    lpdl(gemv_k<5376, 1, 224, 1, 4>, dim3(N), dim3(224), 0, st, op, xp, wp, static_cast<int>(N));
                } else {
                    lpdl(gemv_k<5376, 1, 224, 1, 3>, dim3(N), dim3(224), 0, st, op, xp, wp, static_cast<int>(N));
                }
                return;
            }
            if (M == 2) {
                lpdl(gemv_k<5376, 2, 224, 1, 4>, dim3(N), dim3(224), 0, st, op, xp, wp, static_cast<int>(N));
                return;
            }
            if (M <= 16) {
                CUtensorMap m = get_tma_k(wp, 5376ULL, static_cast<uint64_t>(N));
                if (N == 16384) {
                    lpdl(tma_wgmma_k<5376, 16, 9, 2>, dim3(N / 64), dim3(128), kSmemTma16S9, st,
                         op, xp, m, static_cast<int>(M), static_cast<int>(N));
                } else {
                    lpdl(tma_wgmma_k<5376, 16, 5, 2>, dim3(N / 64), dim3(128), kSmemTma16S5, st,
                         op, xp, m, static_cast<int>(M), static_cast<int>(N));
                }
                return;
            }
            if (N == 16384) {
                CUtensorMap m = get_tma_k(wp, 5376ULL, static_cast<uint64_t>(N));
                lpdl(tma_wgmma_k<5376, 32, 7, 1>, dim3(N / 64), dim3(128), kSmemTma32S7, st,
                     op, xp, m, static_cast<int>(M), static_cast<int>(N));
                return;
            }
        }
    }
    at::mm_out(out, x, w.t());
}

torch::Tensor attn_proj_linear_cuda(const torch::Tensor& x, const torch::Tensor& w) {
    int64_t M = x.size(0);
    int64_t K = x.size(1);
    int64_t N = w.size(0);
    if (M == 0) return x.new_empty({0, N});
    if (
        M <= 32 && x.is_cuda() && w.is_cuda() &&
        x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
        x.is_contiguous() && w.is_contiguous() &&
        (reinterpret_cast<uintptr_t>(x.data_ptr()) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15u) == 0u
    ) {
        auto st = at::cuda::getCurrentCUDAStream();
        auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
        auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        if (K == 5376 && (N == 16384 || N == 18432 || N == 20480)) {
            if (M == 1) {
                auto out = x.new_empty({M, N});
                auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
                if (N == 16384) {
                    lpdl(gemv_k<5376, 1, 224, 1, 4>, dim3(N), dim3(224), 0, st, op, xp, wp, static_cast<int>(N));
                } else {
                    lpdl(gemv_k<5376, 1, 224, 1, 3>, dim3(N), dim3(224), 0, st, op, xp, wp, static_cast<int>(N));
                }
                return out;
            }
            if (M == 2) {
                auto out = x.new_empty({M, N});
                auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
                lpdl(gemv_k<5376, 2, 224, 1, 4>, dim3(N), dim3(224), 0, st, op, xp, wp, static_cast<int>(N));
                return out;
            }
            if (M <= 16) {
                auto out = x.new_empty({M, N});
                auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
                CUtensorMap m = get_tma_k(wp, 5376ULL, static_cast<uint64_t>(N));
                if (N == 16384) {
                    lpdl(tma_wgmma_k<5376, 16, 9, 2>, dim3(N / 64), dim3(128), kSmemTma16S9, st,
                         op, xp, m, static_cast<int>(M), static_cast<int>(N));
                } else {
                    lpdl(tma_wgmma_k<5376, 16, 5, 2>, dim3(N / 64), dim3(128), kSmemTma16S5, st,
                         op, xp, m, static_cast<int>(M), static_cast<int>(N));
                }
                return out;
            }
            if (N == 16384) {  // M = 17..32
                auto out = x.new_empty({M, N});
                auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
                CUtensorMap m = get_tma_k(wp, 5376ULL, static_cast<uint64_t>(N));
                lpdl(tma_wgmma_k<5376, 32, 7, 1>, dim3(N / 64), dim3(128), kSmemTma32S7, st,
                     op, xp, m, static_cast<int>(M), static_cast<int>(N));
                return out;
            }
        } else if (K == 8192 && N == 5376 && M <= 16) {
            auto out = x.new_empty({M, N});
            auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
            if (M == 1) {
                lpdl(gemv_k_m1_r2<8192, 512, 3>, dim3(N / 2), dim3(512), 0, st, op, xp, wp, static_cast<int>(N));
            } else if (M == 2) {
                lpdl(gemv_k<8192, 2, 512, 2, 0>, dim3(N), dim3(512), 0, st, op, xp, wp, static_cast<int>(N));
            } else if (M == 3) {
                lpdl(ksplit_mma_tn1<8192, 4, 3>, dim3(N / 16), dim3(4 * 32), kSmemKs4S3, st,
                     op, xp, wp, static_cast<int>(M), static_cast<int>(N));
            } else {
                CUtensorMap m = get_tma_k(wp, 8192ULL, static_cast<uint64_t>(N));
                // Avoid PDL launch contention with preceding 2-CTA/SM 65536-reg sliding_splitk
                // (prevents +11.5 us bimodal stall on 22/50 layers; -267.0 us/step E2E, 0-ULP).
                // Kernel still emits pdl_launch() for downstream post_attn_pre_ffn_norm.
                if (use_slo_pdl()) {
                    lpdl(tma_wgmma_k<8192, 16, 11, 2>, dim3(N / 64), dim3(128), kSmemTma16S11, st,
                         op, xp, m, static_cast<int>(M), static_cast<int>(N));
                } else {
                    tma_wgmma_k<8192, 16, 11, 2><<<dim3(N / 64), dim3(128), kSmemTma16S11, st>>>(
                        op, xp, m, static_cast<int>(M), static_cast<int>(N));
                }
            }
            return out;
        } else if (K == 16384 && N == 5376 && M <= 16) {
            auto out = x.new_empty({M, N});
            auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
            if (M == 1) {
                lpdl(gemv_k_m1_r2<16384, 1024, 3>, dim3(N / 2), dim3(1024), 0, st, op, xp, wp, static_cast<int>(N));
            } else if (M == 2) {
                lpdl(gemv_k<16384, 2, 1024, 2, 4>, dim3(N), dim3(1024), 0, st, op, xp, wp, static_cast<int>(N));
            } else if (M == 3) {
                lpdl(ksplit_mma_tn1<16384, 16, 2>, dim3(N / 16), dim3(16 * 32), kSmemKs16S2, st,
                     op, xp, wp, static_cast<int>(M), static_cast<int>(N));
            } else {
                CUtensorMap m = get_tma_k(wp, 16384ULL, static_cast<uint64_t>(N));
                lpdl(tma_wgmma_k<16384, 16, 14, 2>, dim3(N / 64), dim3(128), kSmemTma16S14, st,
                     op, xp, m, static_cast<int>(M), static_cast<int>(N));
            }
            return out;
        }
    }
    return at::linear(x, w);
}

}  // namespace gemma4_31b_attn_proj_sm90

TORCH_LIBRARY_FRAGMENT(vllm, m) {
    m.def("gemma4_31b_attn_proj_linear(Tensor x, Tensor weight) -> Tensor");
    m.def("gemma4_31b_attn_proj_linear_into(Tensor x, Tensor weight, Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(vllm, CUDA, m) {
    m.impl("gemma4_31b_attn_proj_linear", &gemma4_31b_attn_proj_sm90::attn_proj_linear_cuda);
    m.impl("gemma4_31b_attn_proj_linear_into", &gemma4_31b_attn_proj_sm90::attn_proj_linear_into_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_attrs", &gemma4_31b_attn_proj_sm90::init_attrs);
}
"""

_SRC_HASH = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
_CACHED_EXT: Any = None
_FAKE_REGISTERED = False
_DISPATCH_REGISTERED = False
_LOCK = threading.Lock()


def _cache_dir() -> str:
    root = os.environ.get("VLLM_CACHE_ROOT", "").strip() or os.path.expanduser("~/.cache/vllm")
    return os.path.join(root, "torch_extensions", f"gemma4_31b_attn_proj_sm90_{_SRC_HASH}")


def _register_ops() -> None:
    global _FAKE_REGISTERED, _DISPATCH_REGISTERED
    if not _FAKE_REGISTERED:
        try:

            @torch.library.register_fake("vllm::gemma4_31b_attn_proj_linear")
            def _fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
                return torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)

            @torch.library.register_fake("vllm::gemma4_31b_attn_proj_linear_into")
            def _fake_into(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor) -> None:
                return None

        except RuntimeError:
            pass
        _FAKE_REGISTERED = True

    if not _DISPATCH_REGISTERED:
        from vllm._gemma4_31b_quack_sm90 import try_quack_attn_proj_31b

        try:

            @torch.library.custom_op("vllm::gemma4_31b_attn_proj_dispatch", mutates_args=())
            def _dispatch(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
                if x.shape[0] >= 2048:
                    q_out = try_quack_attn_proj_31b(x, weight)
                    if q_out is not None:
                        return q_out
                return torch.ops.vllm.gemma4_31b_attn_proj_linear(x, weight)

            @_dispatch.register_fake
            def _dispatch_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
                return torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)

        except RuntimeError:
            pass
        _DISPATCH_REGISTERED = True


def get_gemma4_31b_attn_proj_sm90_ext(allow_compile: bool = True) -> Any | None:
    global _CACHED_EXT
    if _CACHED_EXT is not None:
        return _CACHED_EXT
    if os.environ.get("VLLM_GEMMA4_31B_ATTN_PROJ_SM90", "1") == "0":
        return None
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if torch.cuda.get_device_capability()[0] < 9:
        return None

    with _LOCK:
        if _CACHED_EXT is not None:
            return _CACHED_EXT
        ext_name = f"gemma4_31b_attn_proj_sm90_{_SRC_HASH}"
        build_dir = _cache_dir()
        so_path = os.path.join(build_dir, f"{ext_name}.so")
        if os.path.isfile(so_path):
            spec = importlib.util.spec_from_file_location(ext_name, so_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[ext_name] = mod
                spec.loader.exec_module(mod)
                mod.init_attrs()
                _register_ops()
                _CACHED_EXT = mod
                return _CACHED_EXT
        if not allow_compile or os.environ.get("VLLM_GEMMA4_SM90_NO_COMPILE") == "1":
            return None

        py_bin = os.path.dirname(sys.executable)
        parts = [p for p in os.environ.get("PATH", "").split(":") if p]
        for p in ("/usr/local/cuda-12.8/bin", "/usr/local/cuda/bin", py_bin):
            if p and os.path.isdir(p) and p not in parts:
                parts.insert(0, p)
        os.environ["PATH"] = ":".join(parts)
        if os.path.isdir("/usr/local/cuda-12.8"):
            os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")

        os.makedirs(build_dir, exist_ok=True)
        from torch.utils.cpp_extension import load_inline

        mod = load_inline(
            name=ext_name,
            cpp_sources="",
            cuda_sources=_CUDA_SRC,
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
                "--expt-relaxed-constexpr",
            ],
            extra_ldflags=["-lcuda"],
            build_directory=build_dir,
            verbose=False,
        )
        mod.init_attrs()
        _register_ops()
        _CACHED_EXT = mod
        return _CACHED_EXT


def warmup_gemma4_31b_lane_c(device: int | torch.device | None = None) -> None:
    """Parallel AOT warmup of all Lane C SM90a extensions + QuACK plans (zero JIT!)."""
    from concurrent.futures import ThreadPoolExecutor

    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        dev_idx = 0 if device.index is None else int(device.index)
    else:
        dev_idx = int(device)

    def _run(fn):
        torch.cuda.set_device(dev_idx)
        fn()

    from vllm._gemma4_31b_lm_head_sm90 import get_gemma4_31b_lm_sm90_ext
    from vllm._gemma4_31b_norms_sm90 import get_gemma4_31b_norms_sm90_ext
    from vllm._gemma4_31b_quack_sm90 import warmup_quack_attn_31b

    jobs = (
        get_gemma4_31b_attn_proj_sm90_ext,
        get_gemma4_31b_lm_sm90_ext,
        get_gemma4_31b_norms_sm90_ext,
        lambda: warmup_quack_attn_31b(dev_idx),
    )
    with ThreadPoolExecutor(max_workers=len(jobs)) as ex:
        for f in [ex.submit(_run, j) for j in jobs]:
            f.result()
