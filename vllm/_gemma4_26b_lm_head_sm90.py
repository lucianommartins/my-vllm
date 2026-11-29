# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a (NVIDIA H100) fused lm_head + bit-exact softcap for Gemma 4 26B-A4B.

Tuned for K=2816, N=262144, BF16, final_logit_softcapping=30.0:
  - M=1:     streaming evict_first ld_nc_noa_ev1_128b GEMV (0-ULP bit-exact, -6.5 us)
  - M=2:     streaming evict_first ld_nc_noa_ev1_128b GEMV (0-ULP bit-exact, -7.3 us)
  - M=3..12: 3,084-3,116 GB/s (KS=11, TN=1, STAGES=4 MMA, untouched 0-ULP)
  - M=13..16: Hopper TMA 2D (L2::evict_first 1.0 + L2_256B) + WGMMA 64x16 s9 (-8.9..-10.5 us)
  - M=17..32: Hopper TMA 2D (L2::evict_first 1.0 + L2_256B) + WGMMA 64x32 s7 (-13.3..-16.7 us)
  - Kill-switch: VLLM_GEMMA4_26B_LM_HEAD_V11=0 restores exact v10 paths (0-ULP).
  - M>32:    cuBLAS linear + streaming MUFU.TANH softcap_inplace (2.93 TB/s, 3.3x faster)

Safety invariants (CUDA 12.8 sm_90a):
  - Zero cp.async L2::cache_hint (avoids odd-UR ptxas register crash).
  - pdl_wait_ptr() binds a +l register dependency across griddepcontrol.wait so
    ptxas cannot hoist activation loads above the PDL barrier.
  - Exhaustively verified 0 / 65,280 finite BF16 mismatches on softcap=30.0 vs
    PyTorch torch.tanh(x / 30.0) * 30.0. Compiled without --use_fast_math.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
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

namespace gemma4_26b_lm_sm90 {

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

__device__ __forceinline__ int4 ld_cs_256b_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_nc_128b_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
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
    ret = ld_nc_128b_int4(ptr);
#endif
    return ret;
}

__device__ __forceinline__ void st_wb_int4(int4* ptr, const int4& v) {
    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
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

// Exact PyTorch BF16 softcap: 0/65280 finite BF16 mismatches for cap=30.0.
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
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename T>
__device__ __forceinline__ const T* pdl_wait_ptr(const T* ptr) {
#if __CUDA_ARCH__ >= 900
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

template <int M_VAL, int ROWS, int TPR, int UNROLL, bool USE_EV1 = true>
__global__ void __launch_bounds__(ROWS * TPR)
lm_gemv_k2816_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    int N, float cap, float inv_cap) {
    constexpr int K_DIM = 2816;
    constexpr int K8 = K_DIM / 8; // 352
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
            vw0[u] = USE_EV1 ? ld_nc_noa_ev1_128b_int4(w8 + idx, ev_hint) : ld_nc_128b_int4(w8 + idx);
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
                vw[u] = (it == 0) ? vw0[u] : (USE_EV1 ? ld_nc_noa_ev1_128b_int4(w8 + idx, ev_hint) : ld_nc_128b_int4(w8 + idx));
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
    uint32_t s = smem_u32(smem_dst);
    int sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(glob_src), "r"(sz));
}

template <bool USE_CA>
__device__ __forceinline__ void cp_async_w_l2_256b(void* smem_dst, const void* glob_src) {
    uint32_t s = smem_u32(smem_dst);
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global.L2::256B [%0], [%1], 16;\n"
                     :: "r"(s), "l"(glob_src));
    } else {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                     :: "r"(s), "l"(glob_src));
    }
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

template <int MT, int K_SPLITS, int TILES_N, int STAGES, bool W_CA = false>
__global__ void __launch_bounds__(K_SPLITS * 32)
lm_ksplit_mma_k2816_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    int M, int N, float cap, float inv_cap) {
    constexpr int K = 2816;
    constexpr int BK = 64;
    constexpr int A_ROWS = MT * 16;
    constexpr int B_ROWS = TILES_N * 16;
    const int tid = threadIdx.x, ks = tid >> 5, lane = tid & 31;
    const int n_base = blockIdx.x * B_ROWS;
    if (n_base >= N) return;

    extern __shared__ char dyn_smem[];
    __nv_bfloat16* smem_a = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    const size_t a_bytes = static_cast<size_t>(K_SPLITS) * STAGES * A_ROWS * BK * sizeof(__nv_bfloat16);
    __nv_bfloat16* smem_b = reinterpret_cast<__nv_bfloat16*>(dyn_smem + a_bytes);

    __nv_bfloat16* wa = smem_a + static_cast<size_t>(ks) * STAGES * A_ROWS * BK;
    __nv_bfloat16* wb = smem_b + static_cast<size_t>(ks) * STAGES * B_ROWS * BK;

    constexpr int chunks_total = K / BK; // 44
    constexpr int chunks_per = (chunks_total + K_SPLITS - 1) / K_SPLITS;
    const int ch_start = ks * chunks_per;
    const int ch_end = min(chunks_total, ch_start + chunks_per);
    const int n_ch = max(0, ch_end - ch_start);

    float acc[MT][TILES_N * 2][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int t = 0; t < TILES_N * 2; ++t)
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][t][i] = 0.0f;

    const int w_pref = min(2, min(STAGES - 1, n_ch));
    for (int wp = 0; wp < w_pref; ++wp) {
        int k0 = (ch_start + wp) * BK;
        __nv_bfloat16* sb0 = wb + wp * (B_ROWS * BK);
        #pragma unroll
        for (int e = lane; e < B_ROWS * 8; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3;
            cp_async_w_l2_256b<W_CA>(&sb0[r * BK + swz64_col(r, c8)],
                               &w[static_cast<int64_t>(n_base + r) * K + k0 + c8]);
        }
    }

    const __nv_bfloat16* x = pdl_wait_ptr(x_in);

    for (int wp = 0; wp < w_pref; ++wp) {
        int k0 = (ch_start + wp) * BK;
        __nv_bfloat16* sa0 = wa + wp * (A_ROWS * BK);
        #pragma unroll
        for (int e = lane; e < A_ROWS * 8; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3;
            int valid = (r < M) ? 1 : 0;
            cp_async_ca_zero(&sa0[r * BK + swz64_col(r, c8)],
                             valid ? &x[static_cast<int64_t>(r) * K + k0 + c8] : x, valid);
        }
        cp_async_commit();
    }

    auto issue_stage = [&](int stage, int k0) {
        __nv_bfloat16* sa = wa + stage * (A_ROWS * BK);
        __nv_bfloat16* sb = wb + stage * (B_ROWS * BK);
        #pragma unroll
        for (int e = lane; e < B_ROWS * 8; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3;
            cp_async_w_l2_256b<W_CA>(&sb[r * BK + swz64_col(r, c8)],
                               &w[static_cast<int64_t>(n_base + r) * K + k0 + c8]);
        }
        #pragma unroll
        for (int e = lane; e < A_ROWS * 8; e += 32) {
            int r = e >> 3, c8 = (e & 7) << 3;
            int valid = (r < M) ? 1 : 0;
            cp_async_ca_zero(&sa[r * BK + swz64_col(r, c8)],
                             valid ? &x[static_cast<int64_t>(r) * K + k0 + c8] : x, valid);
        }
        cp_async_commit();
    };

    int preload = min(STAGES - 1, n_ch);
    for (int p = w_pref; p < preload; ++p) issue_stage(p, (ch_start + p) * BK);

    const int a_r = lane & 15, a_c = ((lane >> 4) & 1) << 3;
    const int b_off_row = (((lane >> 4) & 1) << 3) + (lane & 7);
    const int b_off_col = (((lane >> 3) & 1) << 3);

    for (int c = 0; c < n_ch; ++c) {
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
        __nv_bfloat16* sa = wa + st * (A_ROWS * BK);
        __nv_bfloat16* sb = wb + st * (B_ROWS * BK);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t ra[MT][4];
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int r_a = mt * 16 + a_r;
                ldmatrix_x4(ra[mt], &sa[r_a * BK + swz64_col(r_a, kk + a_c)]);
            }
            #pragma unroll
            for (int tn = 0; tn < TILES_N; ++tn) {
                uint32_t rb[4];
                int r_s = tn * 16 + b_off_row;
                ldmatrix_x4(rb, &sb[r_s * BK + swz64_col(r_s, kk + b_off_col)]);
                uint32_t b0[2] = {rb[0], rb[1]}, b1[2] = {rb[2], rb[3]};
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_m16n8k16_bf16(acc[mt][tn * 2 + 0], ra[mt], b0);
                    mma_m16n8k16_bf16(acc[mt][tn * 2 + 1], ra[mt], b1);
                }
            }
        }
    }

    pdl_launch_dependents();
    __syncthreads();
    float* red = reinterpret_cast<float*>(dyn_smem);
    constexpr int PER_MT = TILES_N * 2 * 128;
    constexpr int PER_KS = MT * PER_MT;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int t = 0; t < TILES_N * 2; ++t)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                red[ks * PER_KS + mt * PER_MT + t * 128 + lane * 4 + i] = acc[mt][t][i];
    __syncthreads();

    constexpr int TOT_PAIRS = MT * TILES_N * 128;
    constexpr int NTHR = K_SPLITS * 32;
    #pragma unroll
    for (int p = threadIdx.x; p < TOT_PAIRS; p += NTHR) {
        int idx = p * 2;
        int mt = idx / PER_MT;
        int rem = idx - mt * PER_MT;
        int t = rem >> 7;
        int ln = (rem >> 2) & 31;
        int hi = p & 1;
        int r = mt * 16 + (ln >> 2) + (hi ? 8 : 0);
        int c = n_base + t * 8 + (ln & 3) * 2;
        if (r < M && c + 1 < N) {
            float s0 = 0.f, s1 = 0.f;
            #pragma unroll
            for (int k = 0; k < K_SPLITS; ++k) {
                float2 v = *reinterpret_cast<const float2*>(&red[k * PER_KS + idx]);
                s0 += v.x;
                s1 += v.y;
            }
            __nv_bfloat162 packed = softcap_exact2(s0, s1, cap, inv_cap);
            st_wb_bf162(&out[static_cast<int64_t>(r) * N + c], packed);
        }
    }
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
            if (has_scale) {
                sc = __float2bfloat16_rn(__bfloat162float(sc) * scale);
            }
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
    if (scale != 1.0f) {
        sc = __float2bfloat16_rn(__bfloat162float(sc) * scale);
    }
    ptr[idx] = sc;
}


#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ int swz128_off(int r, int c_v8) {
    return (r * 8 + (c_v8 ^ (r & 7))) * 8;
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

// 1-WG Hopper TMA 2D (L2::evict_first 1.0 + L2_256B) + WGMMA fused lm_head + exact softcap.
// Keeps streaming 1.48 GB vocab weights out of L2 so activations & output logits stay L2-resident
// for downstream _greedy_argmax_fused_kernel (MN=16 STAGES=9 -> 93,184 B; MN=32 STAGES=7 -> 87,040 B; 2 CTAs/SM).
template <int MN, int STAGES, bool USE_ST_WB>
__global__ void __launch_bounds__(128)
lm_tma_wgmma_k2816_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __grid_constant__ CUtensorMap tma_w,
    int M, int N, float cap, float inv_cap) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int kK = 2816, BN = 64, BK = 64, K_ITERS = kK / BK;
    constexpr int PREF = STAGES - 1;
    constexpr int SE = (BN + MN) * 64;
    constexpr uint32_t SS = (SE * 2) >> 4;
    constexpr int OUT_STRIDE = BN + 8;
    const int n_base = blockIdx.x * BN;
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
            tma_2d_ev1(s_base + s * SE, &tma_w, &mbar[s], s * BK, n_base, hint);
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
    for (int s = 0; s < PREF; ++s) load_x(s_base + s * SE + BN * 64, s * BK);

    float acc[MN == 16 ? 8 : 16];
    int st = 0, nst = PREF;
    uint32_t ph = 0u;
    for (int ki = 0; ki < K_ITERS - PREF; ++ki) {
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
        if constexpr (MN == 16) wgmma_m64n16k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        else wgmma_m64n32k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        if (++st == STAGES) { st = 0; ph ^= 1u; }
    }
    wgmma_wait<0>();
    if constexpr (MN == 16) wgmma_fence_acc8(acc);
    else wgmma_fence_acc16(acc);
    __syncthreads();

    __nv_bfloat16* s_out = s_base;
    const int row0 = warp * 16 + (lane >> 2), row1 = row0 + 8;
    constexpr int NJ = MN / 8;
    #pragma unroll
    for (int j = 0; j < NJ; ++j) {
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
            int4* dst = reinterpret_cast<int4*>(&out[static_cast<int64_t>(rr) * N + n_base + c_v8 * 8]);
            if constexpr (USE_ST_WB) st_wb_int4(dst, v);
            else *dst = v;
        }
    }
#endif
}

static std::mutex g_tma_mu;
static std::unordered_map<uint64_t, CUtensorMap> g_tma_cache;

static CUtensorMap get_tma_2d_lm(const void* ptr, uint64_t dn) {
    uint64_t key = reinterpret_cast<uint64_t>(ptr) ^ (dn << 1);
    std::lock_guard<std::mutex> lk(g_tma_mu);
    auto it = g_tma_cache.find(key);
    if (it != g_tma_cache.end()) return it->second;
    CUtensorMap map{};
    cuuint64_t gdim[2] = {2816ULL, dn};
    cuuint64_t gstr[1] = {2816ULL * 2ULL};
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

constexpr int kSmemTma16 = 9 * (64 + 16) * 64 * 2 + 1024;  // 93,184 B (2 CTAs/SM)
constexpr int kSmemTma32 = 7 * (64 + 32) * 64 * 2 + 1024;  // 87,040 B (2 CTAs/SM)

static bool lm_head_v11_enabled() {
    static const bool enabled = []() {
        const char* s = std::getenv("VLLM_GEMMA4_26B_LM_HEAD_V11");
        return !(s != nullptr && s[0] == '0' && s[1] == '\0');
    }();
    return enabled;
}

void init_attrs() {
    auto set_s = [](const void* fn, int bytes, const char* nm) {
        cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed for ", nm, ": ", cudaGetErrorString(e));
    };
    set_s((const void*)lm_tma_wgmma_k2816_kernel<16, 9, false>, kSmemTma16, "lm_tma16_s9");
    set_s((const void*)lm_tma_wgmma_k2816_kernel<32, 7, true>,  kSmemTma32, "lm_tma32_s7");
}

template <int MT, int KS, int TN, int STAGES, bool W_CA = false>
static inline void launch_mma(
    __nv_bfloat16* op, const __nv_bfloat16* xp, const __nv_bfloat16* wp,
    int M, int N, float cap, float inv_cap, cudaStream_t st) {
    constexpr int A_ROWS = MT * 16, B_ROWS = TN * 16, BK = 64;
    size_t smem_ab = static_cast<size_t>(KS) * STAGES * (A_ROWS * BK + B_ROWS * BK) * sizeof(__nv_bfloat16);
    size_t smem_red = static_cast<size_t>(KS) * MT * (TN * 2) * 128 * sizeof(float);
    size_t smem = smem_ab > smem_red ? smem_ab : smem_red;
    auto k = lm_ksplit_mma_k2816_kernel<MT, KS, TN, STAGES, W_CA>;
    static bool attr_set = false;
    if (!attr_set && smem > 49152) {
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        attr_set = true;
    }
    launch_pdl(k, dim3((N + B_ROWS - 1) / B_ROWS), dim3(KS * 32), smem, st,
               op, xp, wp, M, N, cap, inv_cap);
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

void launch_lm_head_softcap(torch::Tensor out, torch::Tensor x, torch::Tensor w, double cap_d) {
    int M = static_cast<int>(x.size(0));
    int N = static_cast<int>(w.size(0));
    float cap = static_cast<float>(cap_d);
    float inv_cap = 1.0f / cap;
    auto st = at::cuda::getCurrentCUDAStream();
    auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>());
    auto* wp = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr<at::BFloat16>());
    const bool v11_ok = lm_head_v11_enabled();
    const bool tma_ok = v11_ok && ((N & 63) == 0) && ((reinterpret_cast<uintptr_t>(wp) & 15u) == 0u);
    if (M == 1) {
        if (v11_ok) {
            launch_pdl(lm_gemv_k2816_kernel<1, 1, 256, 2, true>, dim3(N), dim3(256), 0, st,
                       op, xp, wp, N, cap, inv_cap);
        } else {
            launch_pdl(lm_gemv_k2816_kernel<1, 1, 256, 2, false>, dim3(N), dim3(256), 0, st,
                       op, xp, wp, N, cap, inv_cap);
        }
    } else if (M == 2) {
        if (v11_ok) {
            launch_pdl(lm_gemv_k2816_kernel<2, 2, 128, 2, true>, dim3((N + 1) / 2), dim3(256), 0, st,
                       op, xp, wp, N, cap, inv_cap);
        } else {
            launch_pdl(lm_gemv_k2816_kernel<2, 2, 128, 2, false>, dim3((N + 1) / 2), dim3(256), 0, st,
                       op, xp, wp, N, cap, inv_cap);
        }
    } else if (M <= 12) {
        launch_mma<1, 11, 1, 4>(op, xp, wp, M, N, cap, inv_cap, st);
    } else if (M <= 16) {
        if (tma_ok) {
            CUtensorMap m = get_tma_2d_lm(wp, static_cast<uint64_t>(N));
            launch_pdl(lm_tma_wgmma_k2816_kernel<16, 9, false>, dim3(N / 64), dim3(128),
                       kSmemTma16, st, op, xp, m, M, N, cap, inv_cap);
        } else {
            launch_mma<1, 8, 2, 3, true>(op, xp, wp, M, N, cap, inv_cap, st);
        }
    } else {
        if (tma_ok) {
            CUtensorMap m = get_tma_2d_lm(wp, static_cast<uint64_t>(N));
            launch_pdl(lm_tma_wgmma_k2816_kernel<32, 7, true>, dim3(N / 64), dim3(128),
                       kSmemTma32, st, op, xp, m, M, N, cap, inv_cap);
        } else {
            launch_mma<2, 11, 2, 2>(op, xp, wp, M, N, cap, inv_cap, st);
        }
    }
}

torch::Tensor lm_head_softcap_cuda(torch::Tensor x, torch::Tensor w, double soft_cap) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    int64_t M = xc.size(0);
    int64_t N = w.size(0);
    if (M >= 1 && M <= 32 && xc.size(1) == 2816 && (N & 31) == 0 && w.is_contiguous()) {
        auto out = torch::empty({M, N}, xc.options());
        launch_lm_head_softcap(out, xc, w, soft_cap);
        return out;
    }
    auto lg = at::linear(xc, w);
    launch_softcap_inplace_bf16(lg, soft_cap, 1.0);
    return lg;
}

} // namespace gemma4_26b_lm_sm90

TORCH_LIBRARY_FRAGMENT(vllm, m) {
    m.def("gemma4_26b_lm_head_softcap(Tensor x, Tensor weight, float soft_cap) -> Tensor");
}

TORCH_LIBRARY_IMPL(vllm, CUDA, m) {
    m.impl("gemma4_26b_lm_head_softcap", &gemma4_26b_lm_sm90::lm_head_softcap_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_attrs", &gemma4_26b_lm_sm90::init_attrs);
    m.def("lm_head_softcap", &gemma4_26b_lm_sm90::lm_head_softcap_cuda);
    m.def("softcap_inplace_bf16", &gemma4_26b_lm_sm90::launch_softcap_inplace_bf16);
}
"""

_SRC_HASH = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
_CACHED_EXT: Any = None
_FAKE_REGISTERED = False


def _candidate_ext_dirs() -> list[str]:
    dirs: list[str] = []
    for env_key in ("VLLM_GEMMA4_SM90_EXT_DIR", "VLLM_GEMMA4_26B_EXT_DIR"):
        if d := os.environ.get(env_key):
            if d not in dirs:
                dirs.append(d)
    if c := os.environ.get("VLLM_CACHE_ROOT"):
        sub = os.path.join(c, "v1_sm90_ext")
        if sub not in dirs:
            dirs.append(sub)
    if t := os.environ.get("TORCH_EXTENSIONS_DIR"):
        if t not in dirs:
            dirs.append(t)
    fallback = os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
        "vllm_gemma4_26b_sm90",
    )
    if fallback not in dirs:
        dirs.append(fallback)
    return dirs


def _register_fake() -> None:
    global _FAKE_REGISTERED
    if _FAKE_REGISTERED:
        return
    try:

        @torch.library.register_fake("vllm::gemma4_26b_lm_head_softcap")
        def _lm_head_fake(
            x: torch.Tensor, weight: torch.Tensor, soft_cap: float
        ) -> torch.Tensor:
            return torch.empty((x.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)

    except RuntimeError:
        pass
    _FAKE_REGISTERED = True


def get_gemma4_26b_lm_sm90_ext(allow_compile: bool = True) -> Any | None:
    """Load (or compile once into cache) the SM90a 26B lm_head+softcap extension."""
    global _CACHED_EXT
    if _CACHED_EXT is not None:
        return _CACHED_EXT
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major < 9:
        return None

    ext_name = f"gemma4_26b_lm_sm90_{_SRC_HASH}"
    so_name = f"{ext_name}.so"
    for d in _candidate_ext_dirs():
        candidate = os.path.join(d, so_name)
        if os.path.isfile(candidate):
            spec = importlib.util.spec_from_file_location(ext_name, candidate)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                mod.init_attrs()
                _register_fake()
                _CACHED_EXT = mod
                return _CACHED_EXT

    if not allow_compile or os.environ.get("VLLM_GEMMA4_SM90_NO_COMPILE") == "1":
        return None

    py_bin = os.path.dirname(sys.executable)
    cur_path = os.environ.get("PATH", "")
    parts = cur_path.split(":") if cur_path else []
    for p in ("/usr/local/cuda-12.8/bin", "/usr/local/cuda/bin", py_bin):
        if p and os.path.isdir(p) and p not in parts:
            parts.insert(0, p)
    os.environ["PATH"] = ":".join(parts)
    if os.path.isdir("/usr/local/cuda-12.8"):
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")
    else:
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")

    build_dir = _candidate_ext_dirs()[0]
    os.makedirs(build_dir, exist_ok=True)
    from torch.utils.cpp_extension import load_inline

    _CACHED_EXT = load_inline(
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
    _CACHED_EXT.init_attrs()
    _register_fake()
    return _CACHED_EXT


def gemma4_26b_lm_head_softcap(
    x: torch.Tensor, weight: torch.Tensor, soft_cap: float
) -> torch.Tensor:
    get_gemma4_26b_lm_sm90_ext()
    return torch.ops.vllm.gemma4_26b_lm_head_softcap(x, weight, float(soft_cap))


def fused_softcap_inplace(
    logits: torch.Tensor, soft_cap: float, scale: float = 1.0
) -> None:
    if logits.dtype == torch.bfloat16:
        ext = get_gemma4_26b_lm_sm90_ext()
        if ext is not None:
            ext.softcap_inplace_bf16(logits, float(soft_cap), float(scale))
            return
    logits.div_(soft_cap).tanh_().mul_(soft_cap)
    if scale != 1.0:
        logits.mul_(scale)
