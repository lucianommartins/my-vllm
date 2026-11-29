# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone SM90a (NVIDIA H100) PDL skinny linear kernels (M=1..16) for
Gemma 4 26B-A4B attention projections:
  - Sliding qkv_proj (25L): K=2816 -> N=8192
  - Global  qkv_proj (5L, k_eq_v V-skipped): K=2816 -> N=9216
  - Sliding o_proj   (25L): K=4096 -> N=2816
  - Global  o_proj   (5L):  K=8192 -> N=2816

Strictly lossless BF16 inputs/outputs with FP32 accumulation:
  - NO --use_fast_math
  - NO cp.async L2::cache_hint (avoids CUDA 12.8 sm_90a odd-UR ptxas crash)
  - Full Hopper PDL (griddepcontrol.wait + early launch_dependents) chaining
    seamlessly with qkv_norm_rope_cache_sm90_kernel, sliding_decode_sm90, and
    global hd=512 split-K reduce.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys

import torch

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace gemma4_attn_proj_sm90 {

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

__device__ __forceinline__ int4 ld_ca_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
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

// Plain cp.async (NO L2::cache_hint — safe on CUDA 12.8 sm_90a!)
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

__device__ __forceinline__ int swz64_col(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}

__device__ __forceinline__ void cp_async_cg_zero(void* smem_ptr, const void* gmem_ptr, int valid) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

// Prefetch size modifiers ONLY (NOT .L2::cache_hint -> zero odd-UR ptxas crash on sm_90a!)
template <int CP_MODE>
__device__ __forceinline__ void cp_async_w_uncond(void* smem_dst, const void* glob_src) {
    uint32_t s = smem_u32(smem_dst);
    if constexpr (CP_MODE == 1) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(s), "l"(glob_src));
    } else if constexpr (CP_MODE == 2) {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(s), "l"(glob_src));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(glob_src));
    }
}

template <int CP_MODE>
__device__ __forceinline__ void cp_async_w_zero(void* smem_dst, const void* glob_src, int valid) {
    uint32_t s = smem_u32(smem_dst);
    int sz = valid ? 16 : 0;
    if constexpr (CP_MODE == 1) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob_src), "r"(sz));
    } else if constexpr (CP_MODE == 2) {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob_src), "r"(sz));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob_src), "r"(sz));
    }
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
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

template <int K_CONST, int ROWS, int TPR, int UNROLL, int USE_CS, int EARLY_PDL = 0>
__global__ void lin_m1_kconst_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int N) {
    constexpr int K8 = K_CONST / 8;
    constexpr int STEP = TPR * UNROLL;
    constexpr int N_IT = (K8 + STEP - 1) / STEP;
    constexpr bool EXACT = (K8 % STEP == 0);
    constexpr int WPR = TPR / 32;

    const int tid = threadIdx.x;
    const int row_in_cta = tid / TPR;
    const int lane_in_row = tid % TPR;
    const int row = blockIdx.x * ROWS + row_in_cta;
    if (row >= N) return;

    const int4* w8 = reinterpret_cast<const int4*>(w + static_cast<int64_t>(row) * K_CONST);
    int4 vw0[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        int idx = lane_in_row + u * TPR;
        if (EXACT || idx < K8) {
            vw0[u] = (USE_CS == 3) ? ld_cs_128b_int4(w8 + idx) : ((USE_CS == 2) ? ld_cs_256b_int4(w8 + idx) : (USE_CS ? ld_cs_int4(w8 + idx) : __ldg(w8 + idx)));
        }
    }
    const int4* x8 = reinterpret_cast<const int4*>(pdl_wait_ptr(x));
    if constexpr (EARLY_PDL == 1) pdl_launch_dependents();

    float acc = 0.f;
    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int base = it * STEP + lane_in_row;
        int4 vw[UNROLL], vx[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                vw[u] = (it == 0) ? vw0[u]
                    : ((USE_CS == 3) ? ld_cs_128b_int4(w8 + idx) : ((USE_CS == 2) ? ld_cs_256b_int4(w8 + idx) : (USE_CS ? ld_cs_int4(w8 + idx) : __ldg(w8 + idx))));
                vx[u] = ld_ca_int4(x8 + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&vw[u]);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&vx[u]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float2 fw = __bfloat1622float2(w2[c]);
                    float2 fx = __bfloat1622float2(x2[c]);
                    acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, acc));
                }
            }
        }
    }

    if constexpr (EARLY_PDL == 0) pdl_launch_dependents();

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off, 32);
    }
    if constexpr (WPR == 1) {
        if (lane_in_row == 0) out[row] = __float2bfloat16_rn(acc);
    } else {
        __shared__ float sm[ROWS][WPR];
        if ((lane_in_row & 31) == 0) sm[row_in_cta][lane_in_row >> 5] = acc;
        __syncthreads();
        if (lane_in_row == 0) {
            float t = sm[row_in_cta][0];
            #pragma unroll
            for (int k = 1; k < WPR; ++k) t += sm[row_in_cta][k];
            out[row] = __float2bfloat16_rn(t);
        }
    }
}

template <int K_CONST, int ROWS, int TPR, int UNROLL, int USE_CS, int EARLY_PDL = 0>
__global__ void lin_m2_kconst_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int N) {
    constexpr int K8 = K_CONST / 8;
    constexpr int STEP = TPR * UNROLL;
    constexpr int N_IT = (K8 + STEP - 1) / STEP;
    constexpr bool EXACT = (K8 % STEP == 0);
    constexpr int WPR = TPR / 32;

    const int tid = threadIdx.x;
    const int row_in_cta = tid / TPR;
    const int lane_in_row = tid % TPR;
    const int row = blockIdx.x * ROWS + row_in_cta;
    if (row >= N) return;

    const int4* w8 = reinterpret_cast<const int4*>(w + static_cast<int64_t>(row) * K_CONST);
    int4 vw0[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        int idx = lane_in_row + u * TPR;
        if (EXACT || idx < K8) {
            vw0[u] = (USE_CS == 3) ? ld_cs_128b_int4(w8 + idx) : ((USE_CS == 2) ? ld_cs_256b_int4(w8 + idx) : (USE_CS ? ld_cs_int4(w8 + idx) : __ldg(w8 + idx)));
        }
    }
    const __nv_bfloat16* xr = pdl_wait_ptr(x);
    if constexpr (EARLY_PDL == 1) pdl_launch_dependents();
    const int4* x8_0 = reinterpret_cast<const int4*>(xr);
    const int4* x8_1 = reinterpret_cast<const int4*>(xr + K_CONST);

    float a0 = 0.f, a1 = 0.f;
    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int base = it * STEP + lane_in_row;
        int4 vw[UNROLL], vx0[UNROLL], vx1[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                vw[u] = (it == 0) ? vw0[u]
                    : ((USE_CS == 3) ? ld_cs_128b_int4(w8 + idx) : ((USE_CS == 2) ? ld_cs_256b_int4(w8 + idx) : (USE_CS ? ld_cs_int4(w8 + idx) : __ldg(w8 + idx))));
                vx0[u] = ld_ca_int4(x8_0 + idx);
                vx1[u] = ld_ca_int4(x8_1 + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&vw[u]);
                const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&vx0[u]);
                const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&vx1[u]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float2 fw = __bfloat1622float2(w2[c]);
                    float2 f0 = __bfloat1622float2(x2_0[c]);
                    float2 f1 = __bfloat1622float2(x2_1[c]);
                    a0 = fmaf(f0.x, fw.x, fmaf(f0.y, fw.y, a0));
                    a1 = fmaf(f1.x, fw.x, fmaf(f1.y, fw.y, a1));
                }
            }
        }
    }

    if constexpr (EARLY_PDL == 0) pdl_launch_dependents();

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        a0 += __shfl_xor_sync(0xffffffffu, a0, off, 32);
        a1 += __shfl_xor_sync(0xffffffffu, a1, off, 32);
    }
    if constexpr (WPR == 1) {
        if (lane_in_row == 0) {
            out[row] = __float2bfloat16_rn(a0);
            out[static_cast<int64_t>(N) + row] = __float2bfloat16_rn(a1);
        }
    } else {
        __shared__ float sm[ROWS][WPR][2];
        if ((lane_in_row & 31) == 0) {
            sm[row_in_cta][lane_in_row >> 5][0] = a0;
            sm[row_in_cta][lane_in_row >> 5][1] = a1;
        }
        __syncthreads();
        if (lane_in_row == 0) {
            float t0 = sm[row_in_cta][0][0], t1 = sm[row_in_cta][0][1];
            #pragma unroll
            for (int k = 1; k < WPR; ++k) {
                t0 += sm[row_in_cta][k][0];
                t1 += sm[row_in_cta][k][1];
            }
            out[row] = __float2bfloat16_rn(t0);
            out[static_cast<int64_t>(N) + row] = __float2bfloat16_rn(t1);
        }
    }
}

template <int K_SPLITS, int TILES_N, int STAGES, bool PAR_EPI, int TAIL_PDL = 0, int CP_MODE = 0, bool W_FIRST = false>
__global__ void lin_ksplit_mma_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    int M, int N, int K) {
    constexpr int BK = 64, B_ROWS = TILES_N * 16;
    const int tid = threadIdx.x, ks = tid >> 5, lane = tid & 31;
    const int n_base = blockIdx.x * B_ROWS;
    if (n_base >= N) return;

    extern __shared__ char dyn_smem[];
    __nv_bfloat16* smem_a = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    const size_t a_bytes = static_cast<size_t>(K_SPLITS) * STAGES * 16 * BK * sizeof(__nv_bfloat16);
    __nv_bfloat16* smem_b = reinterpret_cast<__nv_bfloat16*>(dyn_smem + a_bytes);

    __nv_bfloat16* wa = smem_a + static_cast<size_t>(ks) * STAGES * 16 * BK;
    __nv_bfloat16* wb = smem_b + static_cast<size_t>(ks) * STAGES * B_ROWS * BK;

    const int chunks_total = K / BK;
    const int chunks_per = (chunks_total + K_SPLITS - 1) / K_SPLITS;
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
            cp_async_w_uncond<CP_MODE>(&sb0[r * BK + swz64_col(r, c8)],
                                       &w[static_cast<int64_t>(n_base + r) * K + k0 + c8]);
        }
    }

    const __nv_bfloat16* x = pdl_wait_ptr(x_in);
    if constexpr (TAIL_PDL == 99) pdl_launch_dependents();

    for (int wp = 0; wp < w_pref; ++wp) {
        int k0 = (ch_start + wp) * BK;
        __nv_bfloat16* sa0 = wa + wp * (16 * BK);
        #pragma unroll
        for (int e = lane; e < 128; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3;
            int valid = (r < M) ? 1 : 0;
            cp_async_ca_zero(&sa0[r * BK + swz64_col(r, c8)],
                             valid ? &x[static_cast<int64_t>(r) * K + k0 + c8] : x, valid);
        }
        cp_async_commit();
    }

    auto issue_stage = [&](int stage, int k0) {
        __nv_bfloat16* sa = wa + stage * (16 * BK);
        __nv_bfloat16* sb = wb + stage * (B_ROWS * BK);
        auto do_x = [&]() __attribute__((always_inline)) {
            #pragma unroll
            for (int e = lane; e < 128; e += 32) {
                int r = e >> 3, c8 = (e & 7) << 3;
                int valid = (r < M) ? 1 : 0;
                cp_async_ca_zero(&sa[r * BK + swz64_col(r, c8)],
                                 valid ? &x[static_cast<int64_t>(r) * K + k0 + c8] : x, valid);
            }
        };
        auto do_w = [&]() __attribute__((always_inline)) {
            #pragma unroll
            for (int e = lane; e < B_ROWS * 8; e += 32) {
                int r = e >> 3, c8 = (e & 7) << 3;
                cp_async_w_uncond<CP_MODE>(&sb[r * BK + swz64_col(r, c8)],
                                           &w[static_cast<int64_t>(n_base + r) * K + k0 + c8]);
            }
        };
        if constexpr (W_FIRST) { do_w(); do_x(); } else { do_x(); do_w(); }
        cp_async_commit();
    };

    int preload = min(STAGES - 1, n_ch);
    for (int p = w_pref; p < preload; ++p) issue_stage(p, (ch_start + p) * BK);

    const int a_r = lane & 15, a_c = ((lane >> 4) & 1) << 3;
    const int b_off_row = (((lane >> 4) & 1) << 3) + (lane & 7);
    const int b_off_col = (((lane >> 3) & 1) << 3);

    for (int c = 0; c < n_ch; ++c) {
        if constexpr (TAIL_PDL > 0 && TAIL_PDL < 99) { if (c == max(0, n_ch - TAIL_PDL)) pdl_launch_dependents(); }
        int st = c % STAGES;
        int next_c = c + STAGES - 1;
        if (next_c < n_ch) {
            issue_stage(next_c % STAGES, (ch_start + next_c) * BK);
            cp_async_wait<STAGES - 1>();
        } else {
            int rem = n_ch - 1 - c;
            if (rem >= 3) cp_async_wait<3>();
            else if (rem == 2) cp_async_wait<2>();
            else if (rem == 1) cp_async_wait<1>();
            else cp_async_wait<0>();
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

    if constexpr (TAIL_PDL == 0) pdl_launch_dependents();
    else if constexpr (TAIL_PDL < 99) { if (n_ch <= 0) pdl_launch_dependents(); }
    __syncthreads();
    float* red = reinterpret_cast<float*>(dyn_smem);
    constexpr int PER_KS = TILES_N * 2 * 128;
    #pragma unroll
    for (int t = 0; t < TILES_N * 2; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) red[ks * PER_KS + t * 128 + lane * 4 + i] = acc[t][i];
    __syncthreads();

    if constexpr (PAR_EPI) {
        constexpr int TOT_PAIRS = TILES_N * 128;
        constexpr int NTHR = K_SPLITS * 32;
        #pragma unroll
        for (int p = threadIdx.x; p < TOT_PAIRS; p += NTHR) {
            int idx = p * 2;
            int t = idx >> 7;
            int ln = (idx >> 2) & 31;
            int hi = p & 1;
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
                *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(r) * N + c]) =
                    __floats2bfloat162_rn(s0, s1);
            }
        }
    } else {
        int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) * 2;
        #pragma unroll
        for (int t = 0; t < TILES_N * 2; ++t) {
            if ((t % K_SPLITS) == ks) {
                int n_col = n_base + t * 8 + c0;
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                #pragma unroll
                for (int k = 0; k < K_SPLITS; ++k) {
                    s0 += red[k * PER_KS + t * 128 + lane * 4 + 0];
                    s1 += red[k * PER_KS + t * 128 + lane * 4 + 1];
                    s2 += red[k * PER_KS + t * 128 + lane * 4 + 2];
                    s3 += red[k * PER_KS + t * 128 + lane * 4 + 3];
                }
                if (r0 < M) *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(r0) * N + n_col]) = __floats2bfloat162_rn(s0, s1);
                if (r1 < M) *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(r1) * N + n_col]) = __floats2bfloat162_rn(s2, s3);
            }
        }
    }
}

template <int K_SPLITS, int TILES_N, int STAGES, bool PAR_EPI, int TAIL_PDL = 0, int CP_MODE = 0, bool W_FIRST = false>
static inline void launch_lin_ksplit(
    __nv_bfloat16* op, const __nv_bfloat16* xp, const __nv_bfloat16* wp,
    int M, int N, int K, cudaStream_t stream) {
    constexpr int B_ROWS = TILES_N * 16;
    size_t smem_ab = (static_cast<size_t>(K_SPLITS) * STAGES * (16 * 64 + B_ROWS * 64)) * sizeof(__nv_bfloat16);
    size_t smem_red = static_cast<size_t>(K_SPLITS) * (TILES_N * 2) * 128 * sizeof(float);
    size_t smem = smem_ab > smem_red ? smem_ab : smem_red;
    auto k = lin_ksplit_mma_kernel<K_SPLITS, TILES_N, STAGES, PAR_EPI, TAIL_PDL, CP_MODE, W_FIRST>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        attr_set = true;
    }
    launch_pdl(k, dim3((N + B_ROWS - 1) / B_ROWS), dim3(K_SPLITS * 32), smem, stream, op, xp, wp, M, N, K);
}


// 1-wave B_ROWS=24 (NT=3) ksplit MMA kernel for N=2816 (118 CTAs <= 132 H100 SMs!)
// and glob_qkv N=9216 (384 CTAs, K_SPLITS=11 -> 44/11=4 even chunks/warp!).
// Verified cold-L2 rotating weights (eval-1eedf26d1975, M=3..16):
//   slid_o (25L): -13.6..-17.6 us (120/120 wins), glob_o (5L): -4.7..-5.2 us (120/120 wins),
//   glob_qkv (5L): -8.5..-0.4 us (96/96 wins M=3..12).
template <int K_SPLITS, int STAGES, int TAIL_PDL = 0, int CP_MODE = 0, bool W_FIRST = false>
__global__ void lin_ksplit_nt3_mma_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    int M, int N, int K) {
    constexpr int BK = 64, NT = 3, B_ROWS = 24, B_CH = 6;
    const int tid = threadIdx.x, ks = tid >> 5, lane = tid & 31;
    const int n_base = blockIdx.x * B_ROWS;
    if (n_base >= N) return;

    extern __shared__ char dyn_smem[];
    __nv_bfloat16* smem_a = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    const size_t a_bytes = static_cast<size_t>(K_SPLITS) * STAGES * 16 * BK * sizeof(__nv_bfloat16);
    __nv_bfloat16* smem_b = reinterpret_cast<__nv_bfloat16*>(dyn_smem + a_bytes);

    __nv_bfloat16* wa = smem_a + static_cast<size_t>(ks) * STAGES * 16 * BK;
    __nv_bfloat16* wb = smem_b + static_cast<size_t>(ks) * STAGES * B_ROWS * BK;

    const int chunks_total = K / BK;
    const int chunks_per = (chunks_total + K_SPLITS - 1) / K_SPLITS;
    const int ch_start = ks * chunks_per;
    const int ch_end = min(chunks_total, ch_start + chunks_per);
    const int n_ch = max(0, ch_end - ch_start);

    const int r0_ld = lane >> 3, c8_ld = (lane & 7) << 3;
    const bool full_n = (n_base + B_ROWS <= N);
    uint32_t w_mask = 0;
    if (!full_n) {
        #pragma unroll
        for (int i = 0; i < B_CH; ++i)
            if (n_base + r0_ld + i * 4 < N) w_mask |= (1u << i);
    }

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.0f;

    const int w_pref = min(2, min(STAGES - 1, n_ch));
    for (int wp = 0; wp < w_pref; ++wp) {
        int k0 = (ch_start + wp) * BK;
        __nv_bfloat16* sb0 = wb + wp * (B_ROWS * BK);
        if (full_n) {
            #pragma unroll
            for (int i = 0; i < B_CH; ++i) {
                int r = r0_ld + i * 4;
                cp_async_w_uncond<CP_MODE>(&sb0[r * BK + swz64_col(r, c8_ld)],
                                           &w[static_cast<int64_t>(n_base + r) * K + k0 + c8_ld]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < B_CH; ++i) {
                int r = r0_ld + i * 4, valid = ((w_mask >> i) & 1u) ? 1 : 0;
                cp_async_w_zero<CP_MODE>(&sb0[r * BK + swz64_col(r, c8_ld)],
                                         valid ? &w[static_cast<int64_t>(n_base + r) * K + k0 + c8_ld] : w, valid);
            }
        }
    }

    const __nv_bfloat16* x = pdl_wait_ptr(x_in);
    if constexpr (TAIL_PDL == 99) pdl_launch_dependents();

    for (int wp = 0; wp < w_pref; ++wp) {
        int k0 = (ch_start + wp) * BK;
        __nv_bfloat16* sa0 = wa + wp * (16 * BK);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r0_ld + i * 4, valid = (r < M) ? 1 : 0;
            cp_async_ca_zero(&sa0[r * BK + swz64_col(r, c8_ld)],
                             valid ? &x[static_cast<int64_t>(r) * K + k0 + c8_ld] : x, valid);
        }
        cp_async_commit();
    }

    auto issue_stage = [&](int stage, int k0) {
        __nv_bfloat16* sa = wa + stage * (16 * BK);
        __nv_bfloat16* sb = wb + stage * (B_ROWS * BK);
        auto do_x = [&]() __attribute__((always_inline)) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = r0_ld + i * 4, valid = (r < M) ? 1 : 0;
                cp_async_ca_zero(&sa[r * BK + swz64_col(r, c8_ld)],
                                 valid ? &x[static_cast<int64_t>(r) * K + k0 + c8_ld] : x, valid);
            }
        };
        auto do_w = [&]() __attribute__((always_inline)) {
            if (full_n) {
                #pragma unroll
                for (int i = 0; i < B_CH; ++i) {
                    int r = r0_ld + i * 4;
                    cp_async_w_uncond<CP_MODE>(&sb[r * BK + swz64_col(r, c8_ld)],
                                               &w[static_cast<int64_t>(n_base + r) * K + k0 + c8_ld]);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < B_CH; ++i) {
                    int r = r0_ld + i * 4, valid = ((w_mask >> i) & 1u) ? 1 : 0;
                    cp_async_w_zero<CP_MODE>(&sb[r * BK + swz64_col(r, c8_ld)],
                                             valid ? &w[static_cast<int64_t>(n_base + r) * K + k0 + c8_ld] : w, valid);
                }
            }
        };
        if constexpr (W_FIRST) { do_w(); do_x(); } else { do_x(); do_w(); }
        cp_async_commit();
    };

    int preload = min(STAGES - 1, n_ch);
    for (int p = w_pref; p < preload; ++p) issue_stage(p, (ch_start + p) * BK);

    const int a_r = lane & 15, a_c = ((lane >> 4) & 1) << 3;
    const int b_off_row = (((lane >> 4) & 1) << 3) + (lane & 7);
    const int b_off_col = (((lane >> 3) & 1) << 3);
    const int b_r8 = lane & 7;

    for (int c = 0; c < n_ch; ++c) {
        if constexpr (TAIL_PDL > 0 && TAIL_PDL < 99) {
            if (c == max(0, n_ch - TAIL_PDL)) pdl_launch_dependents();
        }
        int st = c % STAGES;
        int next_c = c + STAGES - 1;
        if (next_c < n_ch) {
            issue_stage(next_c % STAGES, (ch_start + next_c) * BK);
            cp_async_wait<STAGES - 1>();
        } else {
            int rem = n_ch - 1 - c;
            if (rem >= 3) cp_async_wait<3>();
            else if (rem == 2) cp_async_wait<2>();
            else if (rem == 1) cp_async_wait<1>();
            else cp_async_wait<0>();
        }
        __syncwarp();
        __nv_bfloat16* sa = wa + st * (16 * BK);
        __nv_bfloat16* sb = wb + st * (B_ROWS * BK);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t ra[4];
            ldmatrix_x4(ra, &sa[a_r * BK + swz64_col(a_r, kk + a_c)]);
            uint32_t rb[4];
            ldmatrix_x4(rb, &sb[b_off_row * BK + swz64_col(b_off_row, kk + b_off_col)]);
            uint32_t b0[2] = {rb[0], rb[1]}, b1[2] = {rb[2], rb[3]};
            mma_m16n8k16_bf16(acc[0], ra, b0);
            mma_m16n8k16_bf16(acc[1], ra, b1);
            uint32_t b2[2];
            int r2 = 16 + b_r8;
            ldmatrix_x2(b2, &sb[r2 * BK + swz64_col(r2, kk + b_off_col)]);
            mma_m16n8k16_bf16(acc[2], ra, b2);
        }
    }

    if constexpr (TAIL_PDL == 0) pdl_launch_dependents();
    else if constexpr (TAIL_PDL < 99) { if (n_ch <= 0) pdl_launch_dependents(); }
    __syncthreads();
    float* red = reinterpret_cast<float*>(dyn_smem);
    constexpr int PER_KS = NT * 128;
    #pragma unroll
    for (int t = 0; t < NT; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) red[ks * PER_KS + t * 128 + lane * 4 + i] = acc[t][i];
    __syncthreads();

    constexpr int TOT_PAIRS = NT * 64;
    constexpr int NTHR = K_SPLITS * 32;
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
            *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(r) * N + c]) =
                __floats2bfloat162_rn(s0, s1);
        }
    }
}

template <int K_SPLITS, int STAGES, int TAIL_PDL = 0, int CP_MODE = 0, bool W_FIRST = false>
static inline void launch_lin_ksplit_nt3(
    __nv_bfloat16* op, const __nv_bfloat16* xp, const __nv_bfloat16* wp,
    int M, int N, int K, cudaStream_t stream) {
    constexpr int B_ROWS = 24;
    size_t smem_ab = (static_cast<size_t>(K_SPLITS) * STAGES * (16 * 64 + B_ROWS * 64)) * sizeof(__nv_bfloat16);
    size_t smem_red = static_cast<size_t>(K_SPLITS) * 3 * 128 * sizeof(float);
    size_t smem = smem_ab > smem_red ? smem_ab : smem_red;
    auto k = lin_ksplit_nt3_mma_kernel<K_SPLITS, STAGES, TAIL_PDL, CP_MODE, W_FIRST>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        attr_set = true;
    }
    launch_pdl(k, dim3((N + B_ROWS - 1) / B_ROWS), dim3(K_SPLITS * 32), smem, stream, op, xp, wp, M, N, K);
}

}  // namespace gemma4_attn_proj_sm90

void launch_attn_proj_sm90_cfg(
    torch::Tensor out, torch::Tensor x, torch::Tensor w, int cfg_id) {
    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    int N = static_cast<int>(w.size(0));
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    using namespace gemma4_attn_proj_sm90;

    if (M == 1) {
        if (K == 2816) {
            if (cfg_id == 0) launch_pdl(lin_m1_kconst_kernel<2816, 2, 128, 2, 1>, dim3((N + 1) / 2), dim3(256), 0, stream, op, xp, wp, N);
            else if (cfg_id == 1) launch_pdl(lin_m1_kconst_kernel<2816, 2, 64, 3, 1, 1>, dim3((N + 1) / 2), dim3(128), 0, stream, op, xp, wp, N);
            else if (cfg_id == 2) launch_pdl(lin_m1_kconst_kernel<2816, 8, 32, 2, 1>, dim3((N + 7) / 8), dim3(256), 0, stream, op, xp, wp, N);
            else if (cfg_id == 3) launch_pdl(lin_m1_kconst_kernel<2816, 2, 128, 2, 2>, dim3((N + 1) / 2), dim3(256), 0, stream, op, xp, wp, N);
            else launch_pdl(lin_m1_kconst_kernel<2816, 1, 352, 1, 1>, dim3(N), dim3(352), 0, stream, op, xp, wp, N);
        } else if (K == 4096) {
            if (cfg_id == 0) launch_pdl(lin_m1_kconst_kernel<4096, 2, 128, 2, 3, 1>, dim3((N + 1) / 2), dim3(256), 0, stream, op, xp, wp, N);
            else if (cfg_id == 1) launch_pdl(lin_m1_kconst_kernel<4096, 1, 256, 2, 1>, dim3(N), dim3(256), 0, stream, op, xp, wp, N);
            else if (cfg_id == 2) launch_pdl(lin_m1_kconst_kernel<4096, 2, 128, 2, 2>, dim3((N + 1) / 2), dim3(256), 0, stream, op, xp, wp, N);
            else launch_pdl(lin_m1_kconst_kernel<4096, 4, 64, 4, 1>, dim3((N + 3) / 4), dim3(256), 0, stream, op, xp, wp, N);
        } else if (K == 8192) {
            if (cfg_id == 0) launch_pdl(lin_m1_kconst_kernel<8192, 1, 256, 2, 3>, dim3(N), dim3(256), 0, stream, op, xp, wp, N);
            else if (cfg_id == 1) launch_pdl(lin_m1_kconst_kernel<8192, 1, 256, 4, 1>, dim3(N), dim3(256), 0, stream, op, xp, wp, N);
            else if (cfg_id == 2) launch_pdl(lin_m1_kconst_kernel<8192, 1, 256, 2, 2>, dim3(N), dim3(256), 0, stream, op, xp, wp, N);
            else launch_pdl(lin_m1_kconst_kernel<8192, 1, 512, 2, 1>, dim3(N), dim3(512), 0, stream, op, xp, wp, N);
        }
        return;
    }
    if (M == 2) {
        if (K == 2816) {
            if (cfg_id == 0) launch_pdl(lin_m2_kconst_kernel<2816, 2, 128, 2, 1>, dim3((N + 1) / 2), dim3(256), 0, stream, op, xp, wp, N);
            else if (cfg_id == 1) launch_pdl(lin_m2_kconst_kernel<2816, 4, 64, 2, 1, 1>, dim3((N + 3) / 4), dim3(256), 0, stream, op, xp, wp, N);
            else launch_pdl(lin_m2_kconst_kernel<2816, 8, 32, 2, 1, 1>, dim3((N + 7) / 8), dim3(256), 0, stream, op, xp, wp, N);
        } else if (K == 4096) {
            if (cfg_id == 0) launch_pdl(lin_m2_kconst_kernel<4096, 1, 256, 2, 1>, dim3(N), dim3(256), 0, stream, op, xp, wp, N);
            else launch_pdl(lin_m2_kconst_kernel<4096, 2, 128, 2, 3>, dim3((N + 1) / 2), dim3(256), 0, stream, op, xp, wp, N);
        } else if (K == 8192) {
            if (cfg_id == 0) launch_pdl(lin_m2_kconst_kernel<8192, 1, 256, 2, 3>, dim3(N), dim3(256), 0, stream, op, xp, wp, N);
            else launch_pdl(lin_m2_kconst_kernel<8192, 2, 128, 4, 1>, dim3((N + 1) / 2), dim3(256), 0, stream, op, xp, wp, N);
        }
        return;
    }
    // M = 3..16: ksplit MMA
    if (cfg_id == 0) launch_lin_ksplit<11, 1, 3, true>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 1) launch_lin_ksplit<11, 2, 2, true>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 2) launch_lin_ksplit<8, 1, 3, false, 99>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 3) launch_lin_ksplit<8, 2, 2, false, 2, 1, true>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 4) launch_lin_ksplit<12, 2, 2, false>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 5) launch_lin_ksplit<16, 1, 2, true>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 7) launch_lin_ksplit_nt3<11, 3, 0, 0, true>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 8) launch_lin_ksplit_nt3<11, 2, 2, 1, true>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 9) launch_lin_ksplit_nt3<12, 3, 0, 2, true>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 10) launch_lin_ksplit<8, 2, 2, false, 1, 1, true>(op, xp, wp, M, N, K, stream);
    else if (cfg_id == 11) launch_lin_ksplit<11, 1, 2, false, 1, 2, true>(op, xp, wp, M, N, K, stream);
    else launch_lin_ksplit<6, 2, 2, false>(op, xp, wp, M, N, K, stream);
}

void launch_attn_proj_sm90(torch::Tensor out, torch::Tensor x, torch::Tensor w) {
    int M = static_cast<int>(x.size(0));
    int K = static_cast<int>(x.size(1));
    int N = static_cast<int>(w.size(0));
    if (M <= 0 || M > 16) {
        TORCH_CHECK(false, "launch_attn_proj_sm90 supports 1 <= M <= 16, got ", M);
    }
    if (K == 2816) {
        if (M == 1) launch_attn_proj_sm90_cfg(out, x, w, 1);
        else if (M == 2) launch_attn_proj_sm90_cfg(out, x, w, (N == 8192) ? 2 : 1);
        else if (M >= 12) launch_attn_proj_sm90_cfg(out, x, w, (N == 8192) ? 10 : 11);
        else launch_attn_proj_sm90_cfg(out, x, w, (N == 8192) ? 3 : 8);
    } else if (K == 4096) {
        if (M == 1) launch_attn_proj_sm90_cfg(out, x, w, 0);
        else if (M == 2) launch_attn_proj_sm90_cfg(out, x, w, 1);
        else launch_attn_proj_sm90_cfg(out, x, w, 7);
    } else if (K == 8192) {
        if (M == 1) launch_attn_proj_sm90_cfg(out, x, w, 0);
        else if (M == 2) launch_attn_proj_sm90_cfg(out, x, w, 0);
        else launch_attn_proj_sm90_cfg(out, x, w, 9);
    } else {
        TORCH_CHECK(false, "Unsupported K=", K, " N=", N);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_attn_proj_sm90", &launch_attn_proj_sm90);
    m.def("launch_attn_proj_sm90_cfg", &launch_attn_proj_sm90_cfg);
}
"""

_MOD = None


def get_attn_proj_sm90_ext():
    global _MOD
    if _MOD is not None:
        return _MOD
    h = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    name = f"gemma4_attn_proj_sm90_{h}"
    cache_root = os.environ.get(
        "VLLM_CACHE_ROOT",
        os.path.join(os.path.expanduser("~"), ".cache", "vllm"),
    )
    build_dir = os.path.join(cache_root, "torch_extensions", name)
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, f"{name}.so")
    if os.path.exists(so_path):
        spec = importlib.util.spec_from_file_location(name, so_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _MOD = mod
        return _MOD
    from torch.utils.cpp_extension import load_inline

    _MOD = load_inline(
        name=name,
        cpp_sources="",
        cuda_sources=_CUDA_SRC,
        extra_cuda_cflags=["-O3", "-arch=sm_90a", "--expt-relaxed-constexpr"],
        build_directory=build_dir,
        with_cuda=True,
        verbose=False,
    )
    return _MOD
