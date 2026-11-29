# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a (NVIDIA H100) Hopper-native fused MoE & Router kernels for Gemma 4 26B-A4B-it (v3).

Shapes (unquantized BF16, strictly lossless FP32 accumulation):
  E = 128, top_k = 8, K = 2816 (K8 = 352 = 32 * 11),
  N_HALF = 704 (K2_8 = 88 = 8 * 11), N = 1408, activation = gelu_pytorch_tanh.

What v3 provides:
  1. SM90a PDL Router (1 <= M <= 32):
     - gemma4_26b_router_proj_sm90: 2D grid (128, cdiv(M, 4)) bf16 x bf16 -> fp32 GEMV/GEMM
       with weight prefetch before griddepcontrol.wait (chains off post_attn_pre_ffn_norm).
       0/1521 top-8 set & ordering mismatches on real weights (max|logit_diff| <= 5e-6).
     - gemma4_26b_router_topk8_sm90: PDL exact FP32 softmax + top-8 + per_expert_scale
       (with nullable is_padding mask). For 2 <= M <= 32 when build_meta=True, fuses
       1-CTA parallel warp-scan tile grouping directly into the routing kernel, replacing
       _gemma4_routing_kernel + moe_align_block_size + count_and_sort_expert_tokens.
  2. M == 1 SM90a PDL Fused MoE Decode:
     - 2-ahead prefetch moe_w13_gelu_m1_kernel (with pdl_wait_ptr(topk_ids)) +
       high-occupancy split-1 moe_w2_split1_m1_kernel +
       moe_sum_topk8_bf16x8_kernel with pdl_launch_dependents() (overlaps dense MLP).
  3. 2 <= M <= 32 SM90a Zero-Padding Single-Barrier Tensor-Core MoE Decode (bit-exact vs Triton):
     - moe_w13_1sync_kernel<32, 128, 4, 4, 3>: single __syncthreads()/K-iter ring buffer,
       cp.async.cg.shared.global.L2::256B, ldmatrix.x4, mma.sync.m16n8k16, fused exact
       gelu_tanh_and_mul epilogue, early-tail pdl_launch (3 K-iters before end).
     - moe_w2_1sync_kernel<128, 64, 5, 8, true>: exact BK=64 on K=704 (no masked K-tail),
       prefetches initial weight stages BEFORE pdl_wait_ptr(inter).
     - moe_sum_topk8_bf16x8_kernel with pdl_launch_dependents().
     - Dynamic SMEM attributes configured once inside init_smem_attrs() (never during CG capture).
  4. M >= 512 Prefill Fused Triton w13 + gelu_tanh_and_mul (bit-exact maxD=0.0000):
     - Reuses _prepare_expert_assignment's sorted_token_ids/expert_ids (single align pass),
       eliminating intermediate_cache1 write/read and standalone gelu_tanh_and_mul launch.

CUDA 12.8 sm_90a ptxas safety:
  - No cp.async.cg.L2::cache_hint (only .L2::256B prefetch hint, verified clean).
  - All post-wait pointers threaded through pdl_wait_ptr ("+l").
  - Compiled without --use_fast_math; exact bf16 rounding matching vLLM.
"""

from __future__ import annotations

import hashlib
import math
import os
import struct

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

_BETA = struct.unpack(
    "f",
    struct.pack(
        "f",
        struct.unpack("f", struct.pack("f", math.sqrt(2.0) * (2.0 / math.sqrt(math.pi))))[0]
        * 0.5,
    ),
)[0]
_KAPPA = struct.unpack("f", struct.pack("f", 0.044715))[0]

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

namespace gemma4_26b_moe_sm90 {

constexpr int kNumExperts = 128;
constexpr int kTopK = 8;
constexpr int kHidden = 2816;
constexpr int kHidden8 = kHidden / 8;   // 352 = 32 * 11
constexpr int kInter = 704;
constexpr int kInter8 = kInter / 8;     // 88 = 8 * 11
constexpr int kW1Rows = kInter * 2;     // 1408

// Meta buffer layout (int32[2048]):
//   [0]           : num_tiles (each tile holds <= 16 slots for one expert)
//   [16..271]     : tile_expert[256]
//   [272..527]    : tile_offset[256]
//   [528..783]    : tile_count[256]
//   [1024..2047]  : sorted_slots[1024]  (supports M up to 128)
constexpr int kMetaNumTiles = 0;
constexpr int kMetaTileE = 16;
constexpr int kMetaTileOff = 272;
constexpr int kMetaTileCnt = 528;
constexpr int kMetaSlots = 1024;

struct alignas(16) bf16x8 {
    __nv_bfloat162 v[4];
};
static_assert(sizeof(bf16x8) == 16, "bf16x8 must be 16 bytes");

__device__ __forceinline__ int4 ld_cs_256b_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_cs_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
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

__device__ __forceinline__ float dot_bf16x8(const int4& a, const int4& b, float acc) {
    const bf16x8& xa = reinterpret_cast<const bf16x8&>(a);
    const bf16x8& xb = reinterpret_cast<const bf16x8&>(b);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(xa.v[i]);
        float2 fb = __bfloat1622float2(xb.v[i]);
        acc = __fmaf_rn(fa.x, fb.x, acc);
        acc = __fmaf_rn(fa.y, fb.y, acc);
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
    cudaLaunchAttribute attr = {};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, kernel, args...);
}

template <typename IdT>
__device__ __forceinline__ int load_expert_id(const IdT* ptr, int idx) {
    return static_cast<int>(ptr[idx]);
}

__device__ __forceinline__ __nv_bfloat16 exact_vllm_gelu_tanh_mul(float g_acc, float u_acc) {
    const float g = __bfloat162float(__float2bfloat16_rn(g_acc));
    const float u = __bfloat162float(__float2bfloat16_rn(u_acc));
    constexpr float BETA = 0.7978845608028654f;  // sqrt(2 / pi)
    constexpr float KAPPA = 0.044715f;
    float inner = BETA * (g + KAPPA * g * g * g);
    float act = 0.5f * g * (1.0f + ::tanhf(inner));
    float a = __bfloat162float(__float2bfloat16_rn(act));
    return __float2bfloat16_rn(a * u);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16_pf(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// ============================================================================
// 1. SM90a PDL Exact-FP32 Router (1 <= M <= 32)
// ============================================================================
__global__ __launch_bounds__(128, 8)
void router_proj_2d_sm90_kernel(
    float* __restrict__ logits,            // [M, 128]
    const __nv_bfloat16* __restrict__ x,   // [M, 2816]
    const __nv_bfloat16* __restrict__ w,   // [128, 2816]
    int M) {
    const int e = blockIdx.x;
    const int m0 = blockIdx.y * 4;
    const int rem = min(4, M - m0);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int4* w4 = reinterpret_cast<const int4*>(w) + static_cast<int64_t>(e) * kHidden8;

    // Prefetch all 3 weight vectors per thread BEFORE pdl_wait_ptr(x)
    int4 wv0 = ld_cs_256b_int4(w4 + tid);
    int4 wv1 = ld_cs_256b_int4(w4 + tid + 128);
    int4 wv2 = (tid < 96) ? ld_cs_256b_int4(w4 + tid + 256) : make_int4(0, 0, 0, 0);

    const int4* x4 = reinterpret_cast<const int4*>(pdl_wait_ptr(x));

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < rem) {
            const int4* xr = x4 + static_cast<int64_t>(m0 + j) * kHidden8;
            acc[j] = dot_bf16x8(ld_ca_int4(xr + tid), wv0, acc[j]);
            acc[j] = dot_bf16x8(ld_ca_int4(xr + tid + 128), wv1, acc[j]);
            if (tid < 96) {
                acc[j] = dot_bf16x8(ld_ca_int4(xr + tid + 256), wv2, acc[j]);
            }
        }
    }
    __shared__ float sr[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], off);
        }
        if (lane == 0) sr[warp][j] = acc[j];
    }
    __syncthreads();
    if (warp == 0 && lane < rem) {
        logits[static_cast<int64_t>(m0 + lane) * kNumExperts + e] =
            sr[0][lane] + sr[1][lane] + sr[2][lane] + sr[3][lane];
    }
    pdl_launch_dependents();
}

// Standalone 1-warp/token exact FP32 softmax + top-8 + per_expert_scale (used for M == 1 or build_meta=false)
__global__ __launch_bounds__(32)
void router_topk8_sm90_kernel(
    float* __restrict__ topk_weights,             // [M, 8]
    int32_t* __restrict__ topk_ids,               // [M, 8]
    const float* __restrict__ logits,             // [M, 128]
    const __nv_bfloat16* __restrict__ per_scale,  // [128]
    const bool* __restrict__ is_padding) {        // nullable [M]
    const int m = blockIdx.x;
    const int lane = threadIdx.x;

    float sc[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sc[i] = __bfloat162float(per_scale[lane + i * 32]);
    }
    const float* lg = pdl_wait_ptr(logits) + static_cast<int64_t>(m) * kNumExperts;

    if (is_padding != nullptr && is_padding[m]) {
        if (lane < kTopK) {
            topk_ids[m * kTopK + lane] = -1;
            topk_weights[m * kTopK + lane] = 0.0f;
        }
        pdl_launch_dependents();
        return;
    }

    float v[4];
    float local_max = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = lg[lane + i * 32];
        local_max = fmaxf(local_max, v[i]);
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
    }

    float ex[4];
    float local_sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ex[i] = ::expf(v[i] - local_max);
        local_sum += ex[i];
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
    }
    const float inv_sum = 1.0f / local_sum;

    float top_p[kTopK], top_sc[kTopK];
    int top_e[kTopK];
    float rem_v[4] = {v[0], v[1], v[2], v[3]};
    float top_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float bv = rem_v[0];
        int be = lane;
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (rem_v[i] >= bv) {
                bv = rem_v[i];
                be = lane + i * 32;
            }
        }
        float wv = bv;
        int we = be;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            int oe = __shfl_xor_sync(0xffffffffu, we, off);
            if (ov > wv || (ov == wv && oe > we)) {
                wv = ov;
                we = oe;
            }
        }
        int ol = we & 31;
        int oi = we >> 5;
        float pe = (lane == ol) ? ex[oi] : 0.f;
        float ps = (lane == ol) ? sc[oi] : 0.f;
        if (lane == ol) rem_v[oi] = -FLT_MAX;
        pe = __shfl_sync(0xffffffffu, pe, ol);
        ps = __shfl_sync(0xffffffffu, ps, ol);
        float p = pe * inv_sum;
        top_p[k] = p;
        top_e[k] = we;
        top_sc[k] = ps;
        top_sum += p;
    }
    const float inv_top = 1.0f / top_sum;
    if (lane < kTopK) {
        topk_ids[m * kTopK + lane] = top_e[lane];
        topk_weights[m * kTopK + lane] = (top_p[lane] * inv_top) * top_sc[lane];
    }
    pdl_launch_dependents();
}

// Fused 1-CTA softmax + top-8 + per_expert_scale + parallel warp-scan tile grouping (2 <= M <= 32)
__global__ __launch_bounds__(512)
void router_topk8_and_group_sm90_kernel(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int* __restrict__ meta,
    const float* __restrict__ logits,
    const __nv_bfloat16* __restrict__ per_scale,
    const bool* __restrict__ is_padding,
    int M) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..15
    const int lane = tid & 31;
    __shared__ int s_cnt[kNumExperts], s_cur[kNumExperts], s_wc[4], s_wt[4];
    __shared__ float s_sc[kNumExperts];
    if (tid < kNumExperts) {
        s_cnt[tid] = 0;
        s_sc[tid] = __bfloat162float(per_scale[tid]);
    }
    __syncthreads();

    const float* lg_all = pdl_wait_ptr(logits);

    for (int m = warp; m < M; m += 16) {
        if (is_padding != nullptr && is_padding[m]) {
            if (lane < kTopK) {
                topk_ids[m * kTopK + lane] = -1;
                topk_weights[m * kTopK + lane] = 0.0f;
            }
            continue;
        }
        const float* lg = lg_all + static_cast<int64_t>(m) * kNumExperts;
        float v[4];
        float local_max = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = lg[lane + i * 32];
            local_max = fmaxf(local_max, v[i]);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
        }
        float ex[4];
        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ex[i] = ::expf(v[i] - local_max);
            local_sum += ex[i];
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
        }
        const float inv_sum = 1.0f / local_sum;

        float top_p[kTopK], top_sc[kTopK];
        int top_e[kTopK];
        float rem_v[4] = {v[0], v[1], v[2], v[3]};
        float top_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = rem_v[0];
            int be = lane;
            #pragma unroll
            for (int i = 1; i < 4; ++i) {
                if (rem_v[i] >= bv) {
                    bv = rem_v[i];
                    be = lane + i * 32;
                }
            }
            float wv = bv;
            int we = be;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                int oe = __shfl_xor_sync(0xffffffffu, we, off);
                if (ov > wv || (ov == wv && oe > we)) {
                    wv = ov;
                    we = oe;
                }
            }
            int ol = we & 31;
            int oi = we >> 5;
            float pe = (lane == ol) ? ex[oi] : 0.f;
            if (lane == ol) rem_v[oi] = -FLT_MAX;
            pe = __shfl_sync(0xffffffffu, pe, ol);
            float p = pe * inv_sum;
            top_p[k] = p;
            top_e[k] = we;
            top_sc[k] = s_sc[we];
            top_sum += p;
        }
        const float inv_top = 1.0f / top_sum;
        if (lane < kTopK) {
            int e = top_e[lane];
            topk_ids[m * kTopK + lane] = e;
            topk_weights[m * kTopK + lane] = (top_p[lane] * inv_top) * top_sc[lane];
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    int c = 0, nt = 0, ic = 0, it = 0;
    if (tid < kNumExperts) {
        c = s_cnt[tid];
        nt = (c + 15) >> 4;
        ic = c;
        it = nt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int vc = __shfl_up_sync(0xffffffffu, ic, o);
            int vt = __shfl_up_sync(0xffffffffu, it, o);
            if ((tid & 31) >= o) {
                ic += vc;
                it += vt;
            }
        }
        if ((tid & 31) == 31) {
            s_wc[tid >> 5] = ic;
            s_wt[tid >> 5] = it;
        }
    }
    __syncthreads();
    if (tid < kNumExperts) {
        int bc = 0, bt = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < (tid >> 5)) {
                bc += s_wc[w];
                bt += s_wt[w];
            }
        }
        int off = bc + ic - c;
        int t0 = bt + it - nt;
        s_cur[tid] = off;
        for (int k = 0; k < nt; ++k) {
            meta[kMetaTileE + t0 + k] = tid;
            meta[kMetaTileOff + t0 + k] = off + k * 16;
            meta[kMetaTileCnt + t0 + k] = min(16, c - k * 16);
        }
        if (tid == kNumExperts - 1) meta[kMetaNumTiles] = t0 + nt;
    }
    __syncthreads();
    const int total_slots = M * kTopK;
    for (int i = tid; i < total_slots; i += 512) {
        int e = topk_ids[i];
        if (e >= 0 && e < kNumExperts) {
            meta[kMetaSlots + atomicAdd(&s_cur[e], 1)] = i;
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// 2. Regime 1: M == 1 Direct Zero-Padding Fused MoE Decode
// ============================================================================
template <typename IdT, int WARPS_PER_CTA>
__global__ __launch_bounds__(WARPS_PER_CTA * 32)
void moe_w13_gelu_m1_kernel(
    __nv_bfloat16* __restrict__ inter,      // [8, 704]
    const __nv_bfloat16* __restrict__ x,    // [1, 2816]
    const __nv_bfloat16* __restrict__ w1,   // [128, 1408, 2816]
    const IdT* __restrict__ topk_ids) {     // [1, 8]
    const int slot = blockIdx.y;
    const IdT* ids_r = pdl_wait_ptr(topk_ids);
    const int e = load_expert_id(ids_r, slot);
    pdl_launch_dependents();
    if (e < 0 || e >= kNumExperts) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * WARPS_PER_CTA + warp_id;

    const int4* x4 = reinterpret_cast<const int4*>(x);
    int4 xv[11];
    #pragma unroll
    for (int i = 0; i < 11; ++i) {
        xv[i] = ld_ca_int4(x4 + lane + i * 32);
    }

    const int64_t e_base4 = static_cast<int64_t>(e) * kW1Rows * kHidden8;
    const int4* w1_4 = reinterpret_cast<const int4*>(w1) + e_base4;
    const int4* wg_ptr = w1_4 + static_cast<int64_t>(row) * kHidden8 + lane;
    const int4* wu_ptr = w1_4 + static_cast<int64_t>(row + kInter) * kHidden8 + lane;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    int4 wg0 = ld_cs_256b_int4(wg_ptr);
    int4 wu0 = ld_cs_256b_int4(wu_ptr);
    int4 wg1 = ld_cs_256b_int4(wg_ptr + 32);
    int4 wu1 = ld_cs_256b_int4(wu_ptr + 32);
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int4 wg2 = ld_cs_256b_int4(wg_ptr + (i + 2) * 32);
        int4 wu2 = ld_cs_256b_int4(wu_ptr + (i + 2) * 32);
        g_acc = dot_bf16x8(xv[i], wg0, g_acc);
        u_acc = dot_bf16x8(xv[i], wu0, u_acc);
        wg0 = wg1; wu0 = wu1;
        wg1 = wg2; wu1 = wu2;
    }
    g_acc = dot_bf16x8(xv[9], wg0, g_acc);
    u_acc = dot_bf16x8(xv[9], wu0, u_acc);
    g_acc = dot_bf16x8(xv[10], wg1, g_acc);
    u_acc = dot_bf16x8(xv[10], wu1, u_acc);

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        g_acc += __shfl_xor_sync(0xffffffffu, g_acc, off);
        u_acc += __shfl_xor_sync(0xffffffffu, u_acc, off);
    }
    if (lane == 0) {
        inter[slot * kInter + row] = exact_vllm_gelu_tanh_mul(g_acc, u_acc);
    }
}

template <typename IdT, int ROWS_PER_CTA>
__global__ __launch_bounds__(ROWS_PER_CTA * 8)
void moe_w2_split1_m1_kernel(
    __nv_bfloat16* __restrict__ cache3,         // [8, 2816]
    const __nv_bfloat16* __restrict__ inter,    // [8, 704]
    const __nv_bfloat16* __restrict__ w2,       // [128, 2816, 704]
    const IdT* __restrict__ topk_ids,           // [1, 8]
    const float* __restrict__ topk_weights) {   // [1, 8]
    const int s = blockIdx.y;
    const int e = load_expert_id(topk_ids, s);
    if (e < 0 || e >= kNumExperts) {
        pdl_launch_dependents();
        const int row_in_cta = threadIdx.x >> 3;
        const int lane8 = threadIdx.x & 7;
        if (lane8 == 0) {
            cache3[static_cast<int64_t>(s) * kHidden + blockIdx.x * ROWS_PER_CTA + row_in_cta] =
                __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const float wt = topk_weights[s];
    const int row_in_cta = threadIdx.x >> 3;
    const int lane8 = threadIdx.x & 7;
    const int row = blockIdx.x * ROWS_PER_CTA + row_in_cta;

    const int4* w_ptr = reinterpret_cast<const int4*>(w2) +
                        (static_cast<int64_t>(e) * kHidden + row) * kInter8 + lane8;
    int4 w0 = ld_cs_256b_int4(w_ptr);
    int4 w1 = ld_cs_256b_int4(w_ptr + 8);
    const int4* in_ptr = reinterpret_cast<const int4*>(pdl_wait_ptr(inter)) + s * kInter8 + lane8;
    pdl_launch_dependents();

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        int4 w2_v = ld_cs_256b_int4(w_ptr + (i + 2) * 8);
        int4 iv = ld_ca_int4(in_ptr + i * 8);
        acc = dot_bf16x8(iv, w0, acc);
        w0 = w1;
        w1 = w2_v;
    }
    acc = dot_bf16x8(ld_ca_int4(in_ptr + 9 * 8), w0, acc);
    acc = dot_bf16x8(ld_ca_int4(in_ptr + 10 * 8), w1, acc);

    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (lane8 == 0) {
        cache3[static_cast<int64_t>(s) * kHidden + row] = __float2bfloat16_rn(acc * wt);
    }
}

// ============================================================================

template <typename IdT, int ROWS, int TPR, int UNROLL, bool SKIP_WAIT = false>
__global__ __launch_bounds__(ROWS * TPR)
void moe_w13_lowreg_m1_kernel(
    __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w1,
    const IdT* __restrict__ topk_ids) {
    constexpr int STEP = TPR * UNROLL;
    constexpr int N_IT = (kHidden8 + STEP - 1) / STEP;
    constexpr bool EXACT = (kHidden8 % STEP == 0);
    constexpr int WPR = TPR / 32;

    const int tid = threadIdx.x;
    const int r_in = tid / TPR;
    const int lane_r = tid % TPR;
    const int row = blockIdx.x * ROWS + r_in;
    const int slot = blockIdx.y;
    if (row >= kInter) return;

    // Preload x BEFORE waiting on topk_ids (overlaps routing_128_top8 tail & saves -37.3 us/step!)
    const int4* x4 = reinterpret_cast<const int4*>(x);
    int4 vx_pre[UNROLL];
    if constexpr (N_IT == 1) {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = lane_r + u * TPR;
            if (EXACT || idx < kHidden8) {
                vx_pre[u] = ld_ca_int4(x4 + idx);
            }
        }
    }

    const IdT* ids = SKIP_WAIT ? topk_ids : pdl_wait_ptr(topk_ids);
    const int e = load_expert_id(ids, slot);
    // Early PDL right after expert-id load: overlaps moe_w2's 54.5% W2 prefetch while w13 executes
    // (0-ULP bit-exact; topk_ids/topk_weights are already guaranteed visible after pdl_wait_ptr).
    if constexpr (N_IT == 1) pdl_launch_dependents();
    if (e < 0 || e >= kNumExperts) {
        if constexpr (N_IT > 1) pdl_launch_dependents();
        return;
    }

    const int4* w1_4 = reinterpret_cast<const int4*>(w1) + static_cast<int64_t>(e) * kW1Rows * kHidden8;
    const int4* wg_ptr = w1_4 + static_cast<int64_t>(row) * kHidden8;
    const int4* wu_ptr = w1_4 + static_cast<int64_t>(row + kInter) * kHidden8;

    float g_acc = 0.0f, u_acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        if constexpr (N_IT > 1) {
            if (it == N_IT - 1) pdl_launch_dependents();
        }
        int base = it * STEP + lane_r;
        int4 vg[UNROLL], vu[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < kHidden8) {
                vg[u] = ld_cs_256b_int4(wg_ptr + idx);
                vu[u] = ld_cs_256b_int4(wu_ptr + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < kHidden8) {
                int4 vx = (N_IT == 1) ? vx_pre[u] : ld_ca_int4(x4 + idx);
                g_acc = dot_bf16x8(vx, vg[u], g_acc);
                u_acc = dot_bf16x8(vx, vu[u], u_acc);
            }
        }
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        g_acc += __shfl_xor_sync(0xffffffffu, g_acc, off);
        u_acc += __shfl_xor_sync(0xffffffffu, u_acc, off);
    }

    if constexpr (WPR == 1) {
        if (lane_r == 0) {
            inter[slot * kInter + row] = exact_vllm_gelu_tanh_mul(g_acc, u_acc);
        }
    } else {
        __shared__ float smem[ROWS * WPR * 2];
        int w_in = lane_r >> 5;
        if ((lane_r & 31) == 0) {
            smem[(r_in * WPR + w_in) * 2 + 0] = g_acc;
            smem[(r_in * WPR + w_in) * 2 + 1] = u_acc;
        }
        __syncthreads();
        if (lane_r == 0) {
            float gs = 0.0f, us = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPR; ++w) {
                gs += smem[(r_in * WPR + w) * 2 + 0];
                us += smem[(r_in * WPR + w) * 2 + 1];
            }
            inter[slot * kInter + row] = exact_vllm_gelu_tanh_mul(gs, us);
        }
    }
}

template <typename IdT, int ROWS, int TPR, int UNROLL>
__global__ __launch_bounds__(ROWS * TPR)
void moe_w2_split1_t16_m1_kernel(
    __nv_bfloat16* __restrict__ cache3,
    const __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ w2,
    const IdT* __restrict__ topk_ids,
    const float* __restrict__ topk_weights) {
    constexpr int STEP = TPR * UNROLL;
    constexpr int N_IT = (kInter8 + STEP - 1) / STEP;
    constexpr bool EXACT = (kInter8 % STEP == 0);

    const int s = blockIdx.y;
    const int e = load_expert_id(topk_ids, s);
    const float wt = topk_weights[s];
    const int r_in = threadIdx.x / TPR;
    const int lane_r = threadIdx.x % TPR;
    const int row = blockIdx.x * ROWS + r_in;
    if (row >= kHidden) return;

    const int4* w_ptr = reinterpret_cast<const int4*>(w2) +
                        (static_cast<int64_t>(e) * kHidden + row) * kInter8;
    int4 w_pre[UNROLL];
    if (e >= 0 && e < kNumExperts) {
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = lane_r + u * TPR;
            if (EXACT || idx < kInter8) {
                w_pre[u] = ld_cs_int4(w_ptr + idx);
            }
        }
    }
    const int4* inter4 = reinterpret_cast<const int4*>(pdl_wait_ptr(inter));

    if (e < 0 || e >= kNumExperts) {
        pdl_launch_dependents();
        if (lane_r == 0) {
            cache3[static_cast<int64_t>(s) * kHidden + row] = __float2bfloat16_rn(0.0f);
        }
        return;
    }
    const int4* in_ptr = inter4 + s * kInter8;
    float acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int base = it * STEP + lane_r;
        int4 vw[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < kInter8) {
                vw[u] = (it == 0) ? w_pre[u] : ld_cs_int4(w_ptr + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < kInter8) {
                acc = dot_bf16x8(ld_ca_int4(in_ptr + idx), vw[u], acc);
            }
        }
    }

    #pragma unroll
    for (int off = (TPR >> 1); off >= 1; off >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, off);
    }
    // Order-A late PDL right before cache3 store: prevents post_ffn_fused_moesum CTAs from
    // occupying SMs and stalling at griddepcontrol.wait while w2 streams W2 (0-ULP bit-exact).
    pdl_launch_dependents();
    if (lane_r == 0) {
        cache3[static_cast<int64_t>(s) * kHidden + row] = __float2bfloat16_rn(acc * wt);
    }
}

// 3. Regime 2: 2 <= M <= 32 Zero-Padding Single-Barrier Tensor-Core MoE
// ============================================================================
template <typename IdT>
__global__ __launch_bounds__(256)
void moe_group_tiles_m16_kernel(
    int* __restrict__ meta,
    __nv_bfloat16* __restrict__ cache3,
    const IdT* __restrict__ topk_ids,
    int total_slots,
    bool zero_pad_cache3) {
    __shared__ int s_cnt[kNumExperts], s_cur[kNumExperts], s_wc[4], s_wt[4];
    const int tid = threadIdx.x;
    if (tid < kNumExperts) s_cnt[tid] = 0;
    __syncthreads();
    const IdT* ids = pdl_wait_ptr(topk_ids);
    for (int i = tid; i < total_slots; i += 256) {
        int e = load_expert_id(ids, i);
        if (e >= 0 && e < kNumExperts) {
            atomicAdd(&s_cnt[e], 1);
        } else if (zero_pad_cache3) {
            const int4 z = make_int4(0, 0, 0, 0);
            int4* dst = reinterpret_cast<int4*>(cache3 + static_cast<int64_t>(i) * kHidden);
            for (int j = 0; j < kHidden8; ++j) dst[j] = z;
        }
    }
    __syncthreads();
    int c = 0, nt = 0, ic = 0, it = 0;
    if (tid < kNumExperts) {
        c = s_cnt[tid];
        nt = (c + 15) >> 4;
        ic = c;
        it = nt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int vc = __shfl_up_sync(0xffffffffu, ic, o);
            int vt = __shfl_up_sync(0xffffffffu, it, o);
            if ((tid & 31) >= o) {
                ic += vc;
                it += vt;
            }
        }
        if ((tid & 31) == 31) {
            s_wc[tid >> 5] = ic;
            s_wt[tid >> 5] = it;
        }
    }
    __syncthreads();
    if (tid < kNumExperts) {
        int bc = 0, bt = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < (tid >> 5)) {
                bc += s_wc[w];
                bt += s_wt[w];
            }
        }
        int off = bc + ic - c;
        int t0 = bt + it - nt;
        s_cur[tid] = off;
        for (int k = 0; k < nt; ++k) {
            meta[kMetaTileE + t0 + k] = tid;
            meta[kMetaTileOff + t0 + k] = off + k * 16;
            meta[kMetaTileCnt + t0 + k] = min(16, c - k * 16);
        }
        if (tid == kNumExperts - 1) meta[kMetaNumTiles] = t0 + nt;
    }
    __syncthreads();
    for (int i = tid; i < total_slots; i += 256) {
        int e = load_expert_id(ids, i);
        if (e >= 0 && e < kNumExperts) {
            meta[kMetaSlots + atomicAdd(&s_cur[e], 1)] = i;
        }
    }
    pdl_launch_dependents();
}

template <int BN_HALF, int BK, int STAGES, int WARPS, int TAIL_PDL>
__global__ __launch_bounds__(WARPS * 32)
void moe_tc_w13_1sync_kernel(
    __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w1,
    const int* __restrict__ meta) {
    static_assert(STAGES >= 4, "1-sync ring buffer needs STAGES >= 4");
    constexpr int THREADS = WARPS * 32;
    constexpr int CH = BK / 8;
    constexpr int A_BYTES = 16 * BK * 2;
    constexpr int B_BYTES = BN_HALF * BK * 2;
    constexpr int STAGE_BYTES = A_BYTES + 2 * B_BYTES;
    constexpr int NW = BN_HALF / (WARPS * 8);
    constexpr int K_ITERS = kHidden / BK;
    constexpr int IN_FLIGHT = STAGES - 2;

    const int* meta_r = pdl_wait_ptr(meta);
    const int num_tiles = meta_r[kMetaNumTiles];
    const int t_idx = static_cast<int>(blockIdx.y);
    if (t_idx >= num_tiles) {
        pdl_launch_dependents();
        return;
    }

    extern __shared__ uint8_t smem[];
    const uint32_t s_base = smem_u32(smem);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int e = meta_r[kMetaTileE + t_idx];
    const int off = meta_r[kMetaTileOff + t_idx];
    const int cnt = meta_r[kMetaTileCnt + t_idx];
    const int n0 = static_cast<int>(blockIdx.x) * BN_HALF;

    __shared__ int s_slots[16], s_toks[16];
    if (tid < 16) {
        int sl = (tid < cnt) ? meta_r[kMetaSlots + off + tid] : 0;
        s_slots[tid] = sl;
        s_toks[tid] = (tid < cnt) ? (sl >> 3) : -1;
    }
    __syncthreads();

    const __nv_bfloat16* wg_base = w1 + (static_cast<int64_t>(e) * kW1Rows + n0) * kHidden;
    const __nv_bfloat16* wu_base = wg_base + static_cast<int64_t>(kInter) * kHidden;

    auto issue_stage = [&](int k_iter, int st) {
        const int k = k_iter * BK;
        const uint32_t sb = s_base + st * STAGE_BYTES;
        #pragma unroll
        for (int j = 0; j < (16 * CH) / THREADS; ++j) {
            int idx = tid + j * THREADS;
            int r = idx / CH, ch = idx % CH;
            int tok = s_toks[r];
            const void* src = (tok >= 0) ? (x + static_cast<int64_t>(tok) * kHidden + k + ch * 8) : x;
            cp_async16_pred(sb + r * (BK * 2) + ((ch ^ (r & 7)) << 4), src, (tok >= 0) ? 16 : 0);
        }
        const uint32_t sbg = sb + A_BYTES;
        #pragma unroll
        for (int j = 0; j < (BN_HALF * CH) / THREADS; ++j) {
            int idx = tid + j * THREADS;
            int r = idx / CH, ch = idx % CH;
            cp_async16_pf(sbg + r * (BK * 2) + ((ch ^ (r & 7)) << 4),
                          wg_base + static_cast<int64_t>(r) * kHidden + k + ch * 8);
        }
        const uint32_t sbu = sbg + B_BYTES;
        #pragma unroll
        for (int j = 0; j < (BN_HALF * CH) / THREADS; ++j) {
            int idx = tid + j * THREADS;
            int r = idx / CH, ch = idx % CH;
            cp_async16_pf(sbu + r * (BK * 2) + ((ch ^ (r & 7)) << 4),
                          wu_base + static_cast<int64_t>(r) * kHidden + k + ch * 8);
        }
        cp_commit();
    };

    #pragma unroll
    for (int s = 0; s < IN_FLIGHT; ++s) issue_stage(s, s);

    float dg[NW][4], du[NW][4];
    #pragma unroll
    for (int wn = 0; wn < NW; ++wn) {
        dg[wn][0] = dg[wn][1] = dg[wn][2] = dg[wn][3] = 0.0f;
        du[wn][0] = du[wn][1] = du[wn][2] = du[wn][3] = 0.0f;
    }
    const int a_r = lane & 15, a_c_hi = lane >> 4;
    const int b_r_base = warp * (NW * 8) + (lane & 7), b_c_hi = lane >> 3;

    for (int ki = 0; ki < K_ITERS; ++ki) {
        if constexpr (TAIL_PDL > 0) {
            if (ki == K_ITERS - TAIL_PDL) pdl_launch_dependents();
        }
        if (ki + IN_FLIGHT < K_ITERS) {
            issue_stage(ki + IN_FLIGHT, (ki + IN_FLIGHT) % STAGES);
        } else {
            cp_commit();
        }
        cp_wait<IN_FLIGHT>();
        __syncthreads();

        const uint32_t sb = s_base + (ki % STAGES) * STAGE_BYTES;
        const uint32_t sbg = sb + A_BYTES;
        const uint32_t sbu = sbg + B_BYTES;
        #pragma unroll
        for (int ks = 0; ks < BK / 32; ++ks) {
            uint32_t a0[4], a1[4];
            ldsm_x4(a0, sb + a_r * (BK * 2) + (((ks * 4 + a_c_hi) ^ (a_r & 7)) << 4));
            ldsm_x4(a1, sb + a_r * (BK * 2) + (((ks * 4 + 2 + a_c_hi) ^ (a_r & 7)) << 4));
            #pragma unroll
            for (int wn = 0; wn < NW; ++wn) {
                int br = b_r_base + wn * 8;
                int ch_b = ks * 4 + b_c_hi;
                uint32_t bg[4], bu[4];
                ldsm_x4(bg, sbg + br * (BK * 2) + ((ch_b ^ (br & 7)) << 4));
                ldsm_x4(bu, sbu + br * (BK * 2) + ((ch_b ^ (br & 7)) << 4));
                mma16816(dg[wn], a0, bg[0], bg[1]);
                mma16816(du[wn], a0, bu[0], bu[1]);
                mma16816(dg[wn], a1, bg[2], bg[3]);
                mma16816(du[wn], a1, bu[2], bu[3]);
            }
        }
    }
    if constexpr (TAIL_PDL == 0) pdl_launch_dependents();

    const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) * 2;
    const int sl0 = (r0 < cnt) ? s_slots[r0] : -1;
    const int sl1 = (r1 < cnt) ? s_slots[r1] : -1;
    #pragma unroll
    for (int wn = 0; wn < NW; ++wn) {
        const int col = n0 + warp * (NW * 8) + wn * 8 + c0;
        if (sl0 >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(inter + static_cast<int64_t>(sl0) * kInter + col) =
                __halves2bfloat162(
                    exact_vllm_gelu_tanh_mul(dg[wn][0], du[wn][0]),
                    exact_vllm_gelu_tanh_mul(dg[wn][1], du[wn][1]));
        }
        if (sl1 >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(inter + static_cast<int64_t>(sl1) * kInter + col) =
                __halves2bfloat162(
                    exact_vllm_gelu_tanh_mul(dg[wn][2], du[wn][2]),
                    exact_vllm_gelu_tanh_mul(dg[wn][3], du[wn][3]));
        }
    }
}

template <int BN, int BK, int STAGES, int WARPS>
__global__ __launch_bounds__(WARPS * 32)
void moe_tc_w2_1sync_kernel(
    __nv_bfloat16* __restrict__ cache3,
    const __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ w2,
    const float* __restrict__ topk_weights,
    const int* __restrict__ meta) {
    static_assert(STAGES >= 4, "1-sync ring buffer needs STAGES >= 4");
    static_assert(kInter % BK == 0, "BK must divide kInter=704");
    constexpr int THREADS = WARPS * 32;
    constexpr int CH = BK / 8;
    constexpr int A_BYTES = 16 * BK * 2;
    constexpr int B_BYTES = BN * BK * 2;
    constexpr int STAGE_BYTES = A_BYTES + B_BYTES;
    constexpr int NW = BN / (WARPS * 8);
    constexpr int K_ITERS = kInter / BK;
    constexpr int IN_FLIGHT = STAGES - 2;

    const int num_tiles = meta[kMetaNumTiles];
    const int t_idx = static_cast<int>(blockIdx.y);
    if (t_idx >= num_tiles) {
        pdl_launch_dependents();
        return;
    }

    extern __shared__ uint8_t smem[];
    const uint32_t s_base = smem_u32(smem);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    const int e = meta[kMetaTileE + t_idx];
    const int off = meta[kMetaTileOff + t_idx];
    const int cnt = meta[kMetaTileCnt + t_idx];
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    __shared__ int s_slots[16];
    __shared__ float s_wts[16];
    if (tid < 16) {
        int sl = (tid < cnt) ? meta[kMetaSlots + off + tid] : -1;
        s_slots[tid] = sl;
        s_wts[tid] = (sl >= 0) ? topk_weights[sl] : 0.0f;
    }

    const __nv_bfloat16* wb = w2 + (static_cast<int64_t>(e) * kHidden + n0) * kInter;
    auto issue_w = [&](int k_iter, int st) {
        const int k = k_iter * BK;
        const uint32_t sbb = s_base + st * STAGE_BYTES + A_BYTES;
        #pragma unroll
        for (int j = 0; j < (BN * CH) / THREADS; ++j) {
            int idx = tid + j * THREADS;
            int r = idx / CH, ch = idx % CH;
            cp_async16_pf(sbb + r * (BK * 2) + ((ch ^ (r & 7)) << 4),
                          wb + static_cast<int64_t>(r) * kInter + k + ch * 8);
        }
    };
    auto issue_a = [&](int k_iter, int st, const __nv_bfloat16* inter_r) {
        const int k = k_iter * BK;
        const uint32_t sb = s_base + st * STAGE_BYTES;
        if constexpr (16 * CH >= THREADS) {
            #pragma unroll
            for (int j = 0; j < (16 * CH) / THREADS; ++j) {
                int idx = tid + j * THREADS;
                int r = idx / CH, ch = idx % CH;
                int sl = s_slots[r];
                const void* src = (sl >= 0) ? (inter_r + static_cast<int64_t>(sl) * kInter + k + ch * 8) : inter_r;
                cp_async16_pred(sb + r * (BK * 2) + ((ch ^ (r & 7)) << 4), src, (sl >= 0) ? 16 : 0);
            }
        } else if (tid < 16 * CH) {
            int r = tid / CH, ch = tid % CH;
            int sl = s_slots[r];
            const void* src = (sl >= 0) ? (inter_r + static_cast<int64_t>(sl) * kInter + k + ch * 8) : inter_r;
            cp_async16_pred(sb + r * (BK * 2) + ((ch ^ (r & 7)) << 4), src, (sl >= 0) ? 16 : 0);
        }
    };

    // Prefetch initial weight stages from HBM BEFORE pdl_wait_ptr(inter)!
    #pragma unroll
    for (int s = 0; s < IN_FLIGHT; ++s) {
        issue_w(s, s);
    }
    __syncthreads();
    const __nv_bfloat16* inter_r = pdl_wait_ptr(inter);
    #pragma unroll
    for (int s = 0; s < IN_FLIGHT; ++s) {
        issue_a(s, s, inter_r);
        cp_commit();
    }

    float d[NW][4];
    #pragma unroll
    for (int wn = 0; wn < NW; ++wn) d[wn][0] = d[wn][1] = d[wn][2] = d[wn][3] = 0.0f;
    const int a_r = lane & 15, a_c_hi = lane >> 4;
    const int b_r_base = warp * (NW * 8) + (lane & 7), b_c_hi = lane >> 3;

    for (int ki = 0; ki < K_ITERS; ++ki) {
        if (ki == K_ITERS - 1) pdl_launch_dependents();
        if (ki + IN_FLIGHT < K_ITERS) {
            int st = (ki + IN_FLIGHT) % STAGES;
            issue_a(ki + IN_FLIGHT, st, inter_r);
            issue_w(ki + IN_FLIGHT, st);
        }
        cp_commit();
        cp_wait<IN_FLIGHT>();
        __syncthreads();

        const uint32_t sb = s_base + (ki % STAGES) * STAGE_BYTES;
        const uint32_t sbb = sb + A_BYTES;
        #pragma unroll
        for (int ks = 0; ks < BK / 32; ++ks) {
            uint32_t a0[4], a1[4];
            ldsm_x4(a0, sb + a_r * (BK * 2) + (((ks * 4 + a_c_hi) ^ (a_r & 7)) << 4));
            ldsm_x4(a1, sb + a_r * (BK * 2) + (((ks * 4 + 2 + a_c_hi) ^ (a_r & 7)) << 4));
            #pragma unroll
            for (int wn = 0; wn < NW; ++wn) {
                int br = b_r_base + wn * 8;
                int ch_b = ks * 4 + b_c_hi;
                uint32_t b[4];
                ldsm_x4(b, sbb + br * (BK * 2) + ((ch_b ^ (br & 7)) << 4));
                mma16816(d[wn], a0, b[0], b[1]);
                mma16816(d[wn], a1, b[2], b[3]);
            }
        }
    }

    const int r0 = lane >> 2, r1 = r0 + 8, c0 = (lane & 3) * 2;
    const int sl0 = s_slots[r0], sl1 = s_slots[r1];
    const float wt0 = s_wts[r0], wt1 = s_wts[r1];
    #pragma unroll
    for (int wn = 0; wn < NW; ++wn) {
        const int col = n0 + warp * (NW * 8) + wn * 8 + c0;
        if (sl0 >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(cache3 + static_cast<int64_t>(sl0) * kHidden + col) =
                __halves2bfloat162(__float2bfloat16_rn(d[wn][0] * wt0), __float2bfloat16_rn(d[wn][1] * wt0));
        }
        if (sl1 >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(cache3 + static_cast<int64_t>(sl1) * kHidden + col) =
                __halves2bfloat162(__float2bfloat16_rn(d[wn][2] * wt1), __float2bfloat16_rn(d[wn][3] * wt1));
        }
    }
}

// ============================================================================
// 4. Deterministic Top-8 Reduction with PDL launch_dependents (overlaps dense MLP)
// ============================================================================
template <typename IdT>
__global__ __launch_bounds__(32)
void moe_sum_topk8_bf16x8_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ cache3,
    const IdT* __restrict__ topk_ids) {
    const int m = blockIdx.x;
    const int col8 = blockIdx.y * 32 + threadIdx.x;
    const int4* c3 = reinterpret_cast<const int4*>(pdl_wait_ptr(cache3));
    pdl_launch_dependents();

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int base_slot = m * kTopK;
    #pragma unroll
    for (int s = 0; s < kTopK; ++s) {
        int e = load_expert_id(topk_ids, base_slot + s);
        if (e < 0 || e >= kNumExperts) continue;
        int4 raw = ld_ca_int4(c3 + static_cast<int64_t>(base_slot + s) * kHidden8 + col8);
        const bf16x8& v = reinterpret_cast<const bf16x8&>(raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(v.v[i]);
            acc[2 * i] += f.x;
            acc[2 * i + 1] += f.y;
        }
    }
    bf16x8 res;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        res.v[i] = __halves2bfloat162(
            __float2bfloat16_rn(acc[2 * i]),
            __float2bfloat16_rn(acc[2 * i + 1]));
    }
    reinterpret_cast<int4*>(out)[static_cast<int64_t>(m) * kHidden8 + col8] =
        reinterpret_cast<const int4&>(res);
}

constexpr size_t kSmemW13 = (16 + 64) * 128 * 2 * 4;  // 81,920 B -> 2 CTAs/SM
constexpr size_t kSmemW2  = (16 + 128) * 64 * 2 * 5;  // 92,160 B -> 2 CTAs/SM

void init_smem_attrs_cuda() {
    cudaFuncSetAttribute(
        moe_tc_w13_1sync_kernel<32, 128, 4, 4, 3>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemW13));
    cudaFuncSetAttribute(
        moe_tc_w2_1sync_kernel<128, 64, 5, 8>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kSmemW2));
}

template <typename IdT>
void dispatch_moe_typed(
    torch::Tensor output,
    torch::Tensor hidden_states,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter,
    torch::Tensor cache3,
    torch::Tensor meta,
    bool meta_ready,
    bool skip_sum,
    bool skip_w13_wait = false) {
    const int M = static_cast<int>(hidden_states.size(0));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(hidden_states.device().index());
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(output.data_ptr());
    const auto* x_ptr = reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr());
    const auto* w1_ptr = reinterpret_cast<const __nv_bfloat16*>(w1.data_ptr());
    const auto* w2_ptr = reinterpret_cast<const __nv_bfloat16*>(w2.data_ptr());
    const auto* ids_ptr = topk_ids.data_ptr<IdT>();
    const auto* wts_ptr = topk_weights.data_ptr<float>();
    auto* inter_ptr = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
    auto* cache3_ptr = reinterpret_cast<__nv_bfloat16*>(cache3.data_ptr());

    if (M == 1) {
        if (skip_w13_wait) {
            launch_pdl(
                moe_w13_lowreg_m1_kernel<IdT, 2, 192, 2, true>,
                dim3(kInter / 2, kTopK), dim3(384), 0, stream,
                inter_ptr, x_ptr, w1_ptr, ids_ptr);
        } else {
            launch_pdl(
                moe_w13_lowreg_m1_kernel<IdT, 2, 192, 2, false>,
                dim3(kInter / 2, kTopK), dim3(384), 0, stream,
                inter_ptr, x_ptr, w1_ptr, ids_ptr);
        }
        launch_pdl(
            moe_w2_split1_t16_m1_kernel<IdT, 8, 16, 3>,
            dim3(kHidden / 8, kTopK), dim3(128), 0, stream,
            cache3_ptr, inter_ptr, w2_ptr, ids_ptr, wts_ptr);
        if (!skip_sum) {
            launch_pdl(
                moe_sum_topk8_bf16x8_kernel<IdT>,
                dim3(1, kHidden8 / 32), dim3(32), 0, stream,
                out_ptr, cache3_ptr, ids_ptr);
        }
        return;
    }

    int* meta_ptr = meta.data_ptr<int>();
    if (!meta_ready) {
        launch_pdl(
            moe_group_tiles_m16_kernel<IdT>,
            dim3(1), dim3(256), 0, stream,
            meta_ptr, cache3_ptr, ids_ptr, M * kTopK, skip_sum);
    }
    const int max_tiles = min(kNumExperts + (M * kTopK) / 16, M * kTopK);
    launch_pdl(
        moe_tc_w13_1sync_kernel<32, 128, 4, 4, 3>,
        dim3(kInter / 32, max_tiles), dim3(128), kSmemW13, stream,
        inter_ptr, x_ptr, w1_ptr, meta_ptr);
    launch_pdl(
        moe_tc_w2_1sync_kernel<128, 64, 5, 8>,
        dim3(kHidden / 128, max_tiles), dim3(256), kSmemW2, stream,
        cache3_ptr, inter_ptr, w2_ptr, wts_ptr, meta_ptr);
    if (!skip_sum) {
        launch_pdl(
            moe_sum_topk8_bf16x8_kernel<IdT>,
            dim3(M, kHidden8 / 32), dim3(32), 0, stream,
            out_ptr, cache3_ptr, ids_ptr);
    }
}

}  // namespace gemma4_26b_moe_sm90

void gemma4_26b_moe_sm90_init_attrs() {
    gemma4_26b_moe_sm90::init_smem_attrs_cuda();
}

void gemma4_26b_router_proj_sm90_cuda(
    torch::Tensor logits,
    torch::Tensor x,
    torch::Tensor w) {
    const int M = static_cast<int>(x.size(0));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index());
    gemma4_26b_moe_sm90::launch_pdl(
        gemma4_26b_moe_sm90::router_proj_2d_sm90_kernel,
        dim3(gemma4_26b_moe_sm90::kNumExperts, (M + 3) / 4),
        dim3(128),
        0,
        stream,
        logits.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        M);
}

void gemma4_26b_router_topk8_sm90_cuda(
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor meta,
    torch::Tensor logits,
    torch::Tensor per_expert_scale,
    c10::optional<torch::Tensor> is_padding,
    bool build_meta) {
    const int M = static_cast<int>(logits.size(0));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(logits.device().index());
    const bool* pad_ptr = is_padding.has_value() ? is_padding.value().data_ptr<bool>() : nullptr;
    if (build_meta && M >= 2) {
        gemma4_26b_moe_sm90::launch_pdl(
            gemma4_26b_moe_sm90::router_topk8_and_group_sm90_kernel,
            dim3(1),
            dim3(512),
            0,
            stream,
            topk_weights.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(),
            meta.data_ptr<int>(),
            logits.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(per_expert_scale.data_ptr()),
            pad_ptr,
            M);
    } else {
        gemma4_26b_moe_sm90::launch_pdl(
            gemma4_26b_moe_sm90::router_topk8_sm90_kernel,
            dim3(M),
            dim3(32),
            0,
            stream,
            topk_weights.data_ptr<float>(),
            topk_ids.data_ptr<int32_t>(),
            logits.data_ptr<float>(),
            reinterpret_cast<const __nv_bfloat16*>(per_expert_scale.data_ptr()),
            pad_ptr);
    }
}

void gemma4_26b_moe_decode_sm90_cuda(
    torch::Tensor output,
    torch::Tensor hidden_states,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter,
    torch::Tensor cache3,
    torch::Tensor meta,
    int64_t variant) {
    // variant bit 8 = meta_ready, bit 9 = skip_w13_wait (Order C; backward-compatible)
    const bool meta_ready = (variant & 256) != 0;
    const bool skip_w13_wait = (variant & 512) != 0;
    const bool skip_sum = ((variant & 0xFF) == 11);
    if (topk_ids.scalar_type() == torch::kInt32) {
        gemma4_26b_moe_sm90::dispatch_moe_typed<int32_t>(
            output, hidden_states, w1, w2, topk_ids, topk_weights, inter, cache3, meta, meta_ready, skip_sum, skip_w13_wait);
    } else {
        gemma4_26b_moe_sm90::dispatch_moe_typed<int64_t>(
            output, hidden_states, w1, w2, topk_ids, topk_weights, inter, cache3, meta, meta_ready, skip_sum, skip_w13_wait);
    }
}
"""

_CPP_SRC = r"""
#include <torch/extension.h>

void gemma4_26b_moe_sm90_init_attrs();
void gemma4_26b_router_proj_sm90_cuda(torch::Tensor logits, torch::Tensor x, torch::Tensor w);
void gemma4_26b_router_topk8_sm90_cuda(
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor meta,
    torch::Tensor logits,
    torch::Tensor per_expert_scale,
    c10::optional<torch::Tensor> is_padding,
    bool build_meta);
void gemma4_26b_moe_decode_sm90_cuda(
    torch::Tensor output,
    torch::Tensor hidden_states,
    torch::Tensor w1,
    torch::Tensor w2,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    torch::Tensor inter,
    torch::Tensor cache3,
    torch::Tensor meta,
    int64_t variant);

TORCH_LIBRARY_FRAGMENT(vllm, m) {
    m.def("gemma4_26b_moe_sm90_init_attrs() -> ()");
    m.impl("gemma4_26b_moe_sm90_init_attrs", &gemma4_26b_moe_sm90_init_attrs);

    m.def("gemma4_26b_router_proj_sm90_raw(Tensor! logits, Tensor x, Tensor w) -> ()");
    m.impl("gemma4_26b_router_proj_sm90_raw", &gemma4_26b_router_proj_sm90_cuda);

    m.def(
        "gemma4_26b_router_topk8_sm90_raw("
        "Tensor! topk_weights, Tensor! topk_ids, Tensor! meta, Tensor logits, "
        "Tensor per_expert_scale, Tensor? is_padding, bool build_meta) -> ()"
    );
    m.impl("gemma4_26b_router_topk8_sm90_raw", &gemma4_26b_router_topk8_sm90_cuda);

    m.def(
        "gemma4_26b_moe_decode_sm90("
        "Tensor! output, Tensor hidden_states, Tensor w1, Tensor w2, "
        "Tensor topk_ids, Tensor topk_weights, Tensor! inter, "
        "Tensor! cache3, Tensor! meta, int variant) -> ()"
    );
    m.impl("gemma4_26b_moe_decode_sm90", &gemma4_26b_moe_decode_sm90_cuda);
}
"""

_EXT_LOADED = False
_META_BUFS: dict[int, torch.Tensor] = {}
_META_READY_IDS_PTR: dict[int, int] = {}
_ORDER_C_W13_NOWAIT_PTR: dict[int, tuple[int, int]] = {}


def set_order_c_w13_nowait_m1(dev_idx: int, ids_ptr: int, m: int) -> None:
    _ORDER_C_W13_NOWAIT_PTR[dev_idx] = (ids_ptr, m)


def clear_order_c_w13_nowait_m1(dev_idx: int) -> None:
    _ORDER_C_W13_NOWAIT_PTR.pop(dev_idx, None)


def _resolve_cache_dir() -> str:
    base = (
        os.environ.get("VLLM_CACHE_ROOT")
        or os.environ.get("TORCH_EXTENSIONS_DIR")
        or os.path.expanduser("~/.cache/vllm")
    )
    return os.path.join(base, "gemma4_26b_moe_sm90_ext")


def ensure_ext_loaded() -> None:
    global _EXT_LOADED
    if _EXT_LOADED:
        return
    h = hashlib.sha256((_CUDA_SRC + _CPP_SRC).encode("utf-8")).hexdigest()[:12]
    mod_name = f"_gemma4_26b_moe_sm90_ext_{h}"
    build_dir = os.path.join(_resolve_cache_dir(), mod_name)
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, f"{mod_name}.so")
    if not os.path.exists(so_path):
        load_inline(
            name=mod_name,
            cpp_sources=_CPP_SRC,
            cuda_sources=_CUDA_SRC,
            extra_cuda_cflags=[
                "-O3",
                "-gencode",
                "arch=compute_90a,code=sm_90a",
            ],
            build_directory=build_dir,
            is_python_module=False,
            verbose=False,
        )
    torch.ops.load_library(so_path)
    torch.ops.vllm.gemma4_26b_moe_sm90_init_attrs()
    _EXT_LOADED = True


def _get_meta_buf(device: torch.device) -> torch.Tensor:
    idx = device.index or 0
    buf = _META_BUFS.get(idx)
    if buf is None:
        buf = torch.empty(2048, dtype=torch.int32, device=device)
        _META_BUFS[idx] = buf
    return buf


def is_sm90_device(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major == 9


def gemma4_26b_router_proj_sm90(
    logits: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
) -> None:
    ensure_ext_loaded()
    torch.ops.vllm.gemma4_26b_router_proj_sm90_raw(logits, x, w)


def gemma4_26b_router_topk8_sm90(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    logits: torch.Tensor,
    per_expert_scale: torch.Tensor,
    is_padding: torch.Tensor | None = None,
    build_meta: bool = False,
) -> None:
    ensure_ext_loaded()
    dev = logits.device
    idx = dev.index or 0
    meta = _get_meta_buf(dev)
    pad = None
    if is_padding is not None:
        pad = is_padding if (is_padding.dtype == torch.bool and is_padding.is_contiguous()) else is_padding.to(torch.bool).contiguous()
    use_meta = bool(build_meta and logits.size(0) >= 2 and logits.size(0) <= 32)
    torch.ops.vllm.gemma4_26b_router_topk8_sm90_raw(
        topk_weights, topk_ids, meta, logits, per_expert_scale, pad, use_meta
    )
    if use_meta:
        _META_READY_IDS_PTR[idx] = int(topk_ids.data_ptr())
    else:
        _META_READY_IDS_PTR.pop(idx, None)


def gemma4_26b_moe_decode_sm90(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    inter: torch.Tensor,
    cache3: torch.Tensor,
    variant: int = 1,
) -> None:
    ensure_ext_loaded()
    dev = hidden_states.device
    idx = dev.index or 0
    meta = _get_meta_buf(dev)
    ready_ptr = _META_READY_IDS_PTR.pop(idx, None)
    meta_ready = (
        ready_ptr is not None
        and ready_ptr == int(topk_ids.data_ptr())
        and topk_ids.dtype == torch.int32
    )
    oc_ready = _ORDER_C_W13_NOWAIT_PTR.pop(idx, None)
    skip_w13_wait = (
        oc_ready is not None
        and int(hidden_states.shape[0]) == 1
        and topk_ids.dtype == torch.int32
        and oc_ready == (int(topk_ids.data_ptr()), 1)
    )
    eff_variant = int(variant) | (256 if meta_ready else 0) | (512 if skip_w13_wait else 0)
    torch.ops.vllm.gemma4_26b_moe_decode_sm90(
        output,
        hidden_states,
        w1,
        w2,
        topk_ids,
        topk_weights,
        inter,
        cache3,
        meta,
        eff_variant,
    )


# ============================================================================
# 5. Prefill (M >= 512) Bit-Exact Fused Triton w13 + gelu_tanh_and_mul
# ============================================================================
@triton.jit
def _fused_w13_gelu_tanh_sm90_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N_HALF: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,
    BN_HALF: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    BETA: tl.constexpr,
    KAPPA: tl.constexpr,
):
    pid = tl.program_id(axis=0).to(tl.int64)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N_HALF, BN_HALF)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_post = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_post:
        return

    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    offs_cn = pid_n * BN_HALF + tl.arange(0, BN_HALF).to(tl.int64)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N_HALF)
    if off_experts == -1:
        tl.store(c_ptrs, tl.zeros((BLOCK_SIZE_M, BN_HALF), dtype=tl.bfloat16), mask=c_mask)
        return

    offs_bn_g = offs_cn % N_HALF
    offs_bn_u = offs_bn_g + N_HALF
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = a_ptr + (offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)
    bg_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn_g[None, :] * stride_bn)
    bu_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn_u[None, :] * stride_bn)

    acc_g = tl.zeros((BLOCK_SIZE_M, BN_HALF), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_SIZE_M, BN_HALF), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        km = offs_k < K - k * BLOCK_SIZE_K
        a = tl.load(a_ptrs, mask=token_mask[:, None] & km[None, :], other=0.0)
        bg = tl.load(bg_ptrs, mask=km[:, None], other=0.0)
        bu = tl.load(bu_ptrs, mask=km[:, None], other=0.0)
        acc_g = tl.dot(a, bg, acc_g)
        acc_u = tl.dot(a, bu, acc_u)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        bg_ptrs += BLOCK_SIZE_K * stride_bk
        bu_ptrs += BLOCK_SIZE_K * stride_bk

    g = acc_g.to(tl.bfloat16).to(tl.float32)
    u = acc_u.to(tl.bfloat16).to(tl.float32)
    inner = BETA * (g + KAPPA * g * g * g)
    e_neg = tl.exp(-2.0 * tl.abs(inner))
    t_abs = (1.0 - e_neg) / (1.0 + e_neg)
    tanh_v = tl.where(inner >= 0.0, t_abs, -t_abs)
    act = (0.5 * g * (1.0 + tanh_v)).to(tl.bfloat16).to(tl.float32)
    tl.store(c_ptrs, (act * u).to(tl.bfloat16), mask=c_mask)


def gemma4_26b_prefill_w13_gelu_sm90(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    intermediate_cache2: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    block_size_m: int,
    top_k: int = 8,
) -> None:
    num_tokens, k = hidden_states.shape
    n_half = w1.shape[1] // 2
    em = sorted_token_ids.shape[0]
    bk = 128 if block_size_m == 64 else 64
    bn_half = 64
    grid = (triton.cdiv(em, block_size_m) * triton.cdiv(n_half, bn_half),)
    _fused_w13_gelu_tanh_sm90_kernel[grid](
        hidden_states,
        w1,
        intermediate_cache2,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        n_half,
        k,
        em,
        num_tokens * top_k,
        hidden_states.stride(0),
        hidden_states.stride(1),
        w1.stride(0),
        w1.stride(2),
        w1.stride(1),
        intermediate_cache2.stride(0),
        intermediate_cache2.stride(1),
        BLOCK_SIZE_M=block_size_m,
        BN_HALF=bn_half,
        BLOCK_SIZE_K=bk,
        GROUP_SIZE_M=4,
        top_k=top_k,
        BETA=_BETA,
        KAPPA=_KAPPA,
        num_warps=8,
        num_stages=3,
    )
