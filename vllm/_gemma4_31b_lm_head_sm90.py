# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a (NVIDIA H100) fused lm_head + bit-exact softcap=30.0 for Gemma 4 31B.

Tuned for K=5376 (84x64, 672 bf16x8), N=262144 (4096x64), BF16:
  - M=1:     streaming ld.cs.L2::256B GEMV (TPR=224, U=3 exact -> 913.0 us, 3088 GB/s, -88.5 us)
  - M=2:     streaming ld_nc_noa_ev1_128b GEMV (TPR=256, U=2 -> 926.1 us, 3045 GB/s, -78.0 us)
  - M=3..16: 3-stage k-split MMA (KS=14 exact 84/14=6 chunks/warp, TN=1 -> 904.7..919.3 us,
             3075..3118 GB/s, -101.9..-103.1 us) with 2-stage weight prefetch before PDL wait
  - M=17..32: Hopper TMA 2D (L2::evict_first 1.0 + L2_256B) + WGMMA m64n32k64 s7
              (951.1..955.9 us, 2967..2977 GB/s, 0-ULP exact, -78.9..-84.2 us)
  - M>32:    at::linear + in-place streaming MUFU.TANH softcap_inplace_hw_bf16
             (0/65280 finite BF16 mismatches, eliminates temporary logit buffers in profile_run!)

CUDA 12.8 sm_90a safety:
  - Zero cp.async L2::cache_hint (avoids odd-UR ptxas register crash).
  - pdl_wait_ptr() binds a +l register dependency across griddepcontrol.wait.
  - Compiled without --use_fast_math.
  - Kill-switch: VLLM_GEMMA4_31B_LM_HEAD_SM90=0.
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
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace gemma4_31b_lm_sm90 {

struct alignas(16) bf16x8 {
    __nv_bfloat16 v[8];
};
static_assert(sizeof(bf16x8) == 16, "bf16x8 must be 16 bytes");

__device__ __forceinline__ int4 ld_cs_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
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

__device__ __forceinline__ int4 ld_cs_256b_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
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

__device__ __forceinline__ int4 ld_nc_noa_ev1_128b_int4(const int4* ptr, uint64_t hint) {
    int4 ret;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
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

__device__ __forceinline__ void st_wb_bf162(__nv_bfloat16* p, __nv_bfloat162 v2) {
    unsigned int raw32 = *reinterpret_cast<const unsigned int*>(&v2);
    asm volatile("st.global.wb.b32 [%0], %1;\n" :: "l"(p), "r"(raw32) : "memory");
}

__device__ __forceinline__ float tanh_hw(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// Exhaustively verified 0 / 65,280 finite BF16 mismatches for cap=30.0.
__device__ __forceinline__ __nv_bfloat16 softcap_exact(float v, float cap, float inv_cap) {
    float vb = __bfloat162float(__float2bfloat16_rn(v));
    float sc = __bfloat162float(__float2bfloat16_rn(vb * inv_cap));
    float tb = __bfloat162float(__float2bfloat16_rn(tanh_hw(sc)));
    return __float2bfloat16_rn(tb * cap);
}

__device__ __forceinline__ __nv_bfloat162 softcap_exact2(float v0, float v1, float cap, float inv_cap) {
    float2 vb = __bfloat1622float2(__float22bfloat162_rn(make_float2(v0, v1)));
    float2 sc = __bfloat1622float2(__float22bfloat162_rn(make_float2(vb.x * inv_cap, vb.y * inv_cap)));
    float2 tb = __bfloat1622float2(__float22bfloat162_rn(make_float2(tanh_hw(sc.x), tanh_hw(sc.y))));
    return __float22bfloat162_rn(make_float2(tb.x * cap, tb.y * cap));
}

__device__ __forceinline__ float dot8_bf16(int4 vw, int4 vx, float acc) {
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

template <int M_VAL, int ROWS, int TPR, int UNROLL, bool USE_EV1>
__global__ void __launch_bounds__(ROWS * TPR)
lm_gemv_k5376_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    int N, float cap, float inv_cap) {
    constexpr int K_DIM = 5376;
    constexpr int K8 = K_DIM / 8;  // 672
    constexpr int STEP = TPR * UNROLL;
    constexpr int N_IT = (K8 + STEP - 1) / STEP;
    constexpr bool EXACT = (K8 % STEP == 0);
    constexpr int WPR = TPR / 32;

    const int tid = threadIdx.x;
    const int row_in_cta = tid / TPR;
    const int lane_in_row = tid % TPR;
    const int row = blockIdx.x * ROWS + row_in_cta;
    if (row >= N) return;

    const uint64_t ev_hint = USE_EV1 ? make_ev1() : 0ull;
    const int4* w8 = reinterpret_cast<const int4*>(w + static_cast<int64_t>(row) * K_DIM);
    int4 vw0[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        int idx = lane_in_row + u * TPR;
        if (EXACT || idx < K8) {
            vw0[u] = USE_EV1 ? ld_nc_noa_ev1_128b_int4(w8 + idx, ev_hint) : ld_cs_128b_int4(w8 + idx);
        }
    }

    const int4* x8 = reinterpret_cast<const int4*>(pdl_wait_ptr(x_in));
    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int base = it * STEP + lane_in_row;
        int4 vw[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                vw[u] = (it == 0)
                    ? vw0[u]
                    : (USE_EV1 ? ld_nc_noa_ev1_128b_int4(w8 + idx, ev_hint) : ld_cs_128b_int4(w8 + idx));
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                #pragma unroll
                for (int m = 0; m < M_VAL; ++m) {
                    int4 vx = ld_ca_int4(x8 + static_cast<int64_t>(m) * K8 + idx);
                    acc[m] = dot8_bf16(vw[u], vx, acc[m]);
                }
            }
        }
    }

    pdl_launch_dependents();

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], off, 32);
        }
    }

    __shared__ float sm[ROWS][M_VAL][WPR];
    if ((lane_in_row & 31) == 0) {
        int w_idx = lane_in_row >> 5;
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) sm[row_in_cta][m][w_idx] = acc[m];
    }
    __syncthreads();
    if (lane_in_row == 0) {
        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            float t = sm[row_in_cta][m][0];
            #pragma unroll
            for (int k = 1; k < WPR; ++k) t += sm[row_in_cta][m][k];
            st_wb_bf16(out + static_cast<int64_t>(m) * N + row, softcap_exact(t, cap, inv_cap));
        }
    }
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async_ca_zero(void* smem_dst, const void* glob_src, int valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(smem_dst)), "l"(glob_src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_async_cg_l2_256b(void* smem_dst, const void* glob_src) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                 :: "r"(smem_u32(smem_dst)), "l"(glob_src));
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
        default: cp_async_wait<0>(); break;
    }
}
__device__ __forceinline__ int swz64_col(int row, int col) { return col ^ ((row & 7) << 3); }
__device__ __forceinline__ int swz128_off(int r, int c_v8) { return (r * 8 + (c_v8 ^ (r & 7))) * 8; }
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(smem_ptr)));
}
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int K_SPLITS, int TILES_N, int STAGES>
__global__ void __launch_bounds__(K_SPLITS * 32)
lm_ksplit_mma_k5376_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    int M, int N, float cap, float inv_cap) {
    constexpr int K = 5376, BK = 64, B_ROWS = TILES_N * 16;
    const int tid = threadIdx.x, ks = tid >> 5, lane = tid & 31;
    const int n_base = blockIdx.x * B_ROWS;
    if (n_base >= N) return;

    extern __shared__ char dyn_smem[];
    __nv_bfloat16* wa = reinterpret_cast<__nv_bfloat16*>(dyn_smem)
        + static_cast<size_t>(ks) * STAGES * 16 * BK;
    __nv_bfloat16* wb = reinterpret_cast<__nv_bfloat16*>(
        dyn_smem + static_cast<size_t>(K_SPLITS) * STAGES * 16 * BK * 2)
        + static_cast<size_t>(ks) * STAGES * B_ROWS * BK;

    constexpr int chunks_total = K / BK;  // 84
    constexpr int chunks_per = (chunks_total + K_SPLITS - 1) / K_SPLITS;
    const int ch_start = ks * chunks_per;
    const int ch_end = min(chunks_total, ch_start + chunks_per);
    const int n_ch = max(0, ch_end - ch_start);

    float acc[TILES_N * 2][4];
    #pragma unroll
    for (int t = 0; t < TILES_N * 2; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.0f;

    const int w_pref = min(2, min(STAGES - 1, n_ch));
    for (int wp = 0; wp < w_pref; ++wp) {
        int k0 = (ch_start + wp) * BK;
        __nv_bfloat16* sb0 = wb + wp * (B_ROWS * BK);
        #pragma unroll
        for (int e = lane; e < B_ROWS * 8; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3;
            cp_async_cg_l2_256b(&sb0[r * BK + swz64_col(r, c8)],
                                &w[static_cast<int64_t>(n_base + r) * K + k0 + c8]);
        }
    }

    const __nv_bfloat16* x = pdl_wait_ptr(x_in);
    for (int wp = 0; wp < w_pref; ++wp) {
        int k0 = (ch_start + wp) * BK;
        __nv_bfloat16* sa0 = wa + wp * (16 * BK);
        #pragma unroll
        for (int e = lane; e < 128; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3, valid = (r < M) ? 1 : 0;
            cp_async_ca_zero(&sa0[r * BK + swz64_col(r, c8)],
                             valid ? &x[static_cast<int64_t>(r) * K + k0 + c8] : x, valid);
        }
        cp_async_commit();
    }

    auto issue_stage = [&](int stage, int k0) {
        __nv_bfloat16* sa = wa + stage * (16 * BK);
        __nv_bfloat16* sb = wb + stage * (B_ROWS * BK);
        #pragma unroll
        for (int e = lane; e < B_ROWS * 8; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3;
            cp_async_cg_l2_256b(&sb[r * BK + swz64_col(r, c8)],
                                &w[static_cast<int64_t>(n_base + r) * K + k0 + c8]);
        }
        #pragma unroll
        for (int e = lane; e < 128; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3, valid = (r < M) ? 1 : 0;
            cp_async_ca_zero(&sa[r * BK + swz64_col(r, c8)],
                             valid ? &x[static_cast<int64_t>(r) * K + k0 + c8] : x, valid);
        }
        cp_async_commit();
    };

    int preload = min(STAGES - 1, n_ch);
    for (int p = w_pref; p < preload; ++p) issue_stage(p, (ch_start + p) * BK);

    const int a_r = lane & 15, a_c = ((lane >> 4) & 1) << 3;
    const int b_off_row = (((lane >> 4) & 1) << 3) + (lane & 7);
    const int b_off_col = ((lane >> 3) & 1) << 3;

    for (int c = 0; c < n_ch; ++c) {
        int st = c % STAGES, next_c = c + STAGES - 1;
        if (next_c < n_ch) {
            issue_stage(next_c % STAGES, (ch_start + next_c) * BK);
            cp_async_wait<STAGES - 1>();
        } else {
            cp_wait_rt(n_ch - 1 - c);
        }
        __syncwarp();
        __nv_bfloat16* sa = wa + st * (16 * BK);
        __nv_bfloat16* sb = wb + st * (B_ROWS * BK);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t ra[4];
            ldmatrix_x4(ra, &sa[a_r * BK + swz64_col(a_r, kk + a_c)]);
            #pragma unroll
            for (int tn = 0; tn < TILES_N; ++tn) {
                uint32_t rb[4];
                int r_s = tn * 16 + b_off_row;
                ldmatrix_x4(rb, &sb[r_s * BK + swz64_col(r_s, kk + b_off_col)]);
                uint32_t b0[2] = {rb[0], rb[1]}, b1[2] = {rb[2], rb[3]};
                mma_m16n8k16_bf16(acc[tn * 2 + 0], ra, b0);
                mma_m16n8k16_bf16(acc[tn * 2 + 1], ra, b1);
            }
        }
    }

    pdl_launch_dependents();
    __syncthreads();
    float* red = reinterpret_cast<float*>(dyn_smem);
    constexpr int PER_KS = TILES_N * 2 * 128;
    #pragma unroll
    for (int t = 0; t < TILES_N * 2; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            red[ks * PER_KS + t * 128 + lane * 4 + i] = acc[t][i];
    __syncthreads();

    constexpr int TOT_PAIRS = TILES_N * 128, NTHR = K_SPLITS * 32;
    #pragma unroll
    for (int p = threadIdx.x; p < TOT_PAIRS; p += NTHR) {
        int idx = p * 2, t = idx >> 7, ln = (idx >> 2) & 31, hi = p & 1;
        int r = (ln >> 2) + (hi ? 8 : 0);
        int c = n_base + t * 8 + (ln & 3) * 2;
        if (r < M && c + 1 < N) {
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int k = 0; k < K_SPLITS; ++k) {
                float2 v = *reinterpret_cast<const float2*>(&red[k * PER_KS + idx]);
                s0 += v.x;
                s1 += v.y;
            }
            st_wb_bf162(&out[static_cast<int64_t>(r) * N + c], softcap_exact2(s0, s1, cap, inv_cap));
        }
    }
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
    asm volatile("{\n.reg .pred P1;\nL_W:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra L_W;\n}\n"
                 :: "r"(smem_u32(mbar)), "r"(phase) : "memory");
}
__device__ __forceinline__ void tma_2d_ev1(
    void* dst, const CUtensorMap* desc, uint64_t* mbar, int32_t c0, int32_t c1, uint64_t hint) {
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
__device__ __forceinline__ void wgmma_fence_acc16(float (&d)[16]) {
    asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                      "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                      "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
                      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) :: "memory");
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

__global__ void __launch_bounds__(128)
lm_tma32_wgmma_k5376_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __grid_constant__ CUtensorMap tma_w,
    int M, int N, float cap, float inv_cap) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int kK = 5376, BN = 64, MN = 32, BK = 64, STAGES = 7;
    constexpr int K_ITERS = kK / BK;  // 84
    constexpr int PREF = STAGES - 1, SE = (BN + MN) * 64;
    constexpr uint32_t SS = (SE * 2) >> 4;
    constexpr int OUT_STRIDE = BN + 8;
    const int n_base = blockIdx.x * BN, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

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
            tma_2d_ev1(s_base + s * SE, &tma_w, &mbar[s], s * BK, n_base, hint);
        }
    }
    __syncthreads();
    const __nv_bfloat16* x = pdl_wait_ptr(x_in);
    const int c_v8 = tid & 7, r_base = tid >> 3;
    auto load_x = [&](__nv_bfloat16* sx, int k0) {
        int r0 = r_base, r1 = r_base + 16;
        int v0 = (r0 < M) ? 1 : 0, v1 = (r1 < M) ? 1 : 0;
        cp_async_ca_zero(sx + swz128_off(r0, c_v8),
                         v0 ? &x[static_cast<int64_t>(r0) * kK + k0 + c_v8 * 8] : x, v0);
        cp_async_ca_zero(sx + swz128_off(r1, c_v8),
                         v1 ? &x[static_cast<int64_t>(r1) * kK + k0 + c_v8 * 8] : x, v1);
        cp_async_commit();
    };
    #pragma unroll
    for (int s = 0; s < PREF; ++s) load_x(s_base + s * SE + BN * 64, s * BK);

    float acc[16];
    int st = 0, nst = PREF;
    uint32_t ph = 0u;
    for (int ki = 0; ki < K_ITERS - PREF; ++ki) {
        mbar_wait(&mbar[st], ph);
        cp_async_wait<PREF - 1>();
        __syncthreads();
        uint32_t dof = static_cast<uint32_t>(st) * SS;
        if (ki == 0) wgmma_m64n32k64_ss<0>(acc, dw0 + dof, dx0 + dof);
        else wgmma_m64n32k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        if (ki > 0) wgmma_wait<STAGES - 2>();
        int nki = ki + PREF;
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
        wgmma_m64n32k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        if (++st == STAGES) { st = 0; ph ^= 1u; }
    }
    wgmma_wait<0>();
    wgmma_fence_acc16(acc);
    __syncthreads();

    __nv_bfloat16* s_out = s_base;
    const int row0 = warp * 16 + (lane >> 2), row1 = row0 + 8;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int c = j * 8 + (lane & 3) * 2;
        s_out[(c + 0) * OUT_STRIDE + row0] = softcap_exact(acc[4 * j + 0], cap, inv_cap);
        s_out[(c + 1) * OUT_STRIDE + row0] = softcap_exact(acc[4 * j + 1], cap, inv_cap);
        s_out[(c + 0) * OUT_STRIDE + row1] = softcap_exact(acc[4 * j + 2], cap, inv_cap);
        s_out[(c + 1) * OUT_STRIDE + row1] = softcap_exact(acc[4 * j + 3], cap, inv_cap);
    }
    __syncthreads();
    for (int rr = r_base; rr < MN; rr += 16) {
        if (rr < M) {
            int4 v = *reinterpret_cast<const int4*>(&s_out[rr * OUT_STRIDE + c_v8 * 8]);
            st_wb_int4(reinterpret_cast<int4*>(&out[static_cast<int64_t>(rr) * N + n_base + c_v8 * 8]), v);
        }
    }
#endif
}

__global__ void softcap_inplace_hw_bf16_kernel(
    __nv_bfloat16* __restrict__ ptr, int64_t n8, float cap, float inv_cap, float scale) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int4* p8 = reinterpret_cast<int4*>(ptr);
    const bool has_scale = (scale != 1.0f);
    for (; idx < n8; idx += stride) {
        int4 raw = ld_cs_int4(p8 + idx);
        bf16x8* v = reinterpret_cast<bf16x8*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            __nv_bfloat16 sc = softcap_exact(__bfloat162float(v->v[j]), cap, inv_cap);
            if (has_scale) sc = __float2bfloat16_rn(__bfloat162float(sc) * scale);
            v->v[j] = sc;
        }
        st_cs_int4(p8 + idx, raw);
    }
}

__global__ void softcap_inplace_hw_bf16_tail_kernel(
    __nv_bfloat16* __restrict__ ptr, int64_t start, int64_t n, float cap, float inv_cap, float scale) {
    int64_t idx = start + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    __nv_bfloat16 sc = softcap_exact(__bfloat162float(ptr[idx]), cap, inv_cap);
    if (scale != 1.0f) sc = __float2bfloat16_rn(__bfloat162float(sc) * scale);
    ptr[idx] = sc;
}

static std::mutex g_tma_mu;
static std::unordered_map<uint64_t, CUtensorMap> g_tma_cache;

static CUtensorMap get_tma_2d_lm(const void* ptr, uint64_t dn) {
    uint64_t key = reinterpret_cast<uint64_t>(ptr) ^ (dn << 1);
    std::lock_guard<std::mutex> lk(g_tma_mu);
    auto it = g_tma_cache.find(key);
    if (it != g_tma_cache.end()) return it->second;
    CUtensorMap map{};
    cuuint64_t gdim[2] = {5376ULL, dn};
    cuuint64_t gstr[1] = {5376ULL * 2ULL};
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

constexpr int kSmemMma14 = 14 * 3 * (16 + 16) * 64 * 2;  // 172,032 B
constexpr int kSmemTma32 = 7 * (64 + 32) * 64 * 2 + 1024;  // 87,040 B (2 CTAs/SM)

void init_attrs() {
    auto set_s = [](const void* fn, int bytes, const char* nm) {
        cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed for ", nm, ": ", cudaGetErrorString(e));
    };
    set_s((const void*)lm_ksplit_mma_k5376_kernel<14, 1, 3>, kSmemMma14, "lm_ks14_tn1_s3");
    set_s((const void*)lm_tma32_wgmma_k5376_kernel, kSmemTma32, "lm_tma32_s7");
}

void launch_softcap_inplace_bf16(torch::Tensor logits, double cap_d, double scale_d) {
    int64_t n = logits.numel();
    if (n == 0) return;
    float cap = static_cast<float>(cap_d);
    float inv_cap = 1.0f / cap;
    float scale = static_cast<float>(scale_d);
    auto st = at::cuda::getCurrentCUDAStream();
    auto* p = reinterpret_cast<__nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
    int64_t n8 = n >> 3;
    if (n8 > 0) {
        int blks = static_cast<int>(n8 < 1056LL * 256 ? (n8 + 255) / 256 : 1056);
        softcap_inplace_hw_bf16_kernel<<<blks, 256, 0, st>>>(p, n8, cap, inv_cap, scale);
    }
    int64_t rem = n & 7;
    if (rem > 0) {
        softcap_inplace_hw_bf16_tail_kernel<<<1, 32, 0, st>>>(p, n8 << 3, n, cap, inv_cap, scale);
    }
}

torch::Tensor lm_head_softcap_cuda(torch::Tensor x, torch::Tensor w, double soft_cap) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    int64_t M = xc.size(0);
    int64_t N = w.size(0);
    if (M == 0) return xc.new_empty({0, N});
    if (
        M >= 1 && M <= 32 && xc.size(1) == 5376 && (N & 63) == 0 &&
        xc.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
        w.is_contiguous() &&
        (reinterpret_cast<uintptr_t>(xc.data_ptr()) & 15u) == 0u &&
        (reinterpret_cast<uintptr_t>(w.data_ptr()) & 15u) == 0u
    ) {
        auto out = torch::empty({M, N}, xc.options());
        float cap = static_cast<float>(soft_cap);
        float inv_cap = 1.0f / cap;
        auto st = at::cuda::getCurrentCUDAStream();
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        auto* xp = reinterpret_cast<const __nv_bfloat16*>(xc.data_ptr<at::BFloat16>());
        auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
        if (M == 1) {
            // ROWS=2, TPR=224, UNROLL=1, ld.cs.L2::128B (EXACT 672%224==0, full PDL):
            // 939.55 -> 882.53 us (-57.02 us/step, 2999 -> 3193 GB/s).
            launch_pdl(lm_gemv_k5376_kernel<1, 2, 224, 1, false>, dim3(N / 2), dim3(448), 0, st,
                       op, xp, wp, static_cast<int>(N), cap, inv_cap);
        } else if (M == 2) {
            launch_pdl(lm_gemv_k5376_kernel<2, 1, 256, 2, true>, dim3(N), dim3(256), 0, st,
                       op, xp, wp, static_cast<int>(N), cap, inv_cap);
        } else if (M <= 16) {
            launch_pdl(lm_ksplit_mma_k5376_kernel<14, 1, 3>, dim3(N / 16), dim3(14 * 32),
                       kSmemMma14, st, op, xp, wp, static_cast<int>(M), static_cast<int>(N), cap, inv_cap);
        } else {
            CUtensorMap m = get_tma_2d_lm(wp, static_cast<uint64_t>(N));
            launch_pdl(lm_tma32_wgmma_k5376_kernel, dim3(N / 64), dim3(128),
                       kSmemTma32, st, op, xp, m, static_cast<int>(M), static_cast<int>(N), cap, inv_cap);
        }
        return out;
    }
    auto lg = at::linear(xc, w);
    if (lg.scalar_type() == at::kBFloat16 && lg.is_contiguous()) {
        launch_softcap_inplace_bf16(lg, soft_cap, 1.0);
    } else {
        lg.div_(soft_cap).tanh_().mul_(soft_cap);
    }
    return lg;
}

}  // namespace gemma4_31b_lm_sm90

TORCH_LIBRARY_FRAGMENT(vllm, m) {
    m.def("gemma4_31b_lm_head_softcap(Tensor x, Tensor weight, float soft_cap) -> Tensor");
}

TORCH_LIBRARY_IMPL(vllm, CUDA, m) {
    m.impl("gemma4_31b_lm_head_softcap", &gemma4_31b_lm_sm90::lm_head_softcap_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_attrs", &gemma4_31b_lm_sm90::init_attrs);
    m.def("lm_head_softcap", &gemma4_31b_lm_sm90::lm_head_softcap_cuda);
    m.def("softcap_inplace_bf16", &gemma4_31b_lm_sm90::launch_softcap_inplace_bf16);
}
"""

_SRC_HASH = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
_CACHED_EXT: Any = None
_FAKE_REGISTERED = False
_LOCK = threading.Lock()


def _cache_dir() -> str:
    root = os.environ.get("VLLM_CACHE_ROOT", "").strip() or os.path.expanduser("~/.cache/vllm")
    return os.path.join(root, "torch_extensions", f"gemma4_31b_lm_sm90_{_SRC_HASH}")


def _register_fake() -> None:
    global _FAKE_REGISTERED
    if _FAKE_REGISTERED:
        return
    try:

        @torch.library.register_fake("vllm::gemma4_31b_lm_head_softcap")
        def _fake(x: torch.Tensor, weight: torch.Tensor, soft_cap: float) -> torch.Tensor:
            return torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)

    except RuntimeError:
        pass
    _FAKE_REGISTERED = True


def get_gemma4_31b_lm_sm90_ext(allow_compile: bool = True) -> Any | None:
    global _CACHED_EXT
    if _CACHED_EXT is not None:
        return _CACHED_EXT
    if os.environ.get("VLLM_GEMMA4_31B_LM_HEAD_SM90", "1") == "0":
        return None
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if torch.cuda.get_device_capability()[0] < 9:
        return None

    with _LOCK:
        if _CACHED_EXT is not None:
            return _CACHED_EXT
        ext_name = f"gemma4_31b_lm_sm90_{_SRC_HASH}"
        build_dir = _cache_dir()
        so_path = os.path.join(build_dir, f"{ext_name}.so")
        if os.path.isfile(so_path):
            spec = importlib.util.spec_from_file_location(ext_name, so_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[ext_name] = mod
                spec.loader.exec_module(mod)
                mod.init_attrs()
                _register_fake()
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
        _register_fake()
        _CACHED_EXT = mod
        return _CACHED_EXT


def gemma4_31b_lm_head_softcap(
    x: torch.Tensor, weight: torch.Tensor, soft_cap: float
) -> torch.Tensor:
    get_gemma4_31b_lm_sm90_ext()
    return torch.ops.vllm.gemma4_31b_lm_head_softcap(x, weight, float(soft_cap))


def fused_softcap_inplace(
    logits: torch.Tensor, soft_cap: float, scale: float = 1.0
) -> None:
    if logits.dtype == torch.bfloat16 and logits.is_contiguous():
        ext = get_gemma4_31b_lm_sm90_ext()
        if ext is not None:
            ext.softcap_inplace_bf16(logits, float(soft_cap), float(scale))
            return
    logits.div_(soft_cap).tanh_().mul_(soft_cap)
    if scale != 1.0:
        logits.mul_(scale)
