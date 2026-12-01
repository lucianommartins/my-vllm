# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a (NVIDIA H100) zero-spill Hopper PDL paged sliding-window decode attention
for Gemma 4 12B (40x sliding layers: hd=256, nq=16, nkv=8, GQA=2, window=1024).

Covers BOTH:
  - bs >= 12: Zero-spill 32-warp/CTA single-pass kernel (128 CTAs @ bs=16, 0 split-K,
    early griddepcontrol.launch_dependents before final reduction -> overlaps with o_proj).
  - bs = 1..11: Zero-spill PDL split-K kernel with historical-KV-first HBM3 prefetch
    BEFORE griddepcontrol.wait (all tokens pos < seq_len - 1 are immutable!) +
    zero-barrier 1-warp PDL reduce kernel (eliminating all 80 non-PDL Triton/FA3
    boundaries per bs=1 decode step).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <cstdlib>

namespace gemma4_sliding_sm90 {

static constexpr int MAX_SPLITK_BS = 16;
static constexpr int MAX_NQ = 32;
static constexpr int MAX_NKV = 16;
static constexpr int MAX_SPLITK_SPLITS = 16;
static constexpr float LOG2E_F = 1.4426950408889634074f;
static constexpr float NEG_INF_SENTINEL = -1e30f;

static torch::Tensor g_segm_o;
static torch::Tensor g_segm_m;
static torch::Tensor g_segm_l;
static bool g_scratch_init = false;

static inline void ensure_scratch() {
    if (g_scratch_init) return;
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    g_segm_o = torch::empty({MAX_SPLITK_BS, MAX_NQ, MAX_SPLITK_SPLITS, 256}, opts);
    g_segm_m = torch::empty({MAX_SPLITK_BS, MAX_NQ, MAX_SPLITK_SPLITS}, opts);
    g_segm_l = torch::empty({MAX_SPLITK_BS, MAX_NQ, MAX_SPLITK_SPLITS}, opts);
    g_scratch_init = true;
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename P0, typename P1, typename P2>
__device__ __forceinline__ void pdl_wait_3ptrs(P0& p0, P1& p1, P2& p2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" : "+l"(p0), "+l"(p1), "+l"(p2) :: "memory");
#endif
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

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 ret;
    asm volatile("ld.global.cs.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ uint4 ld_ca_u4(const void* ptr) {
    uint4 ret;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ uint4 ld_ev1_u4(const void* ptr) {
    uint4 ret;
    asm volatile("ld.global.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ void prefetch_l1(const void* ptr) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(ptr));
}

__device__ __forceinline__ void st_u4(void* ptr, uint4 val) {
    *reinterpret_cast<uint4*>(ptr) = val;
}

__device__ __forceinline__ float dot_bf16x8(uint4 a, uint4 b) {
    float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.x));
    float2 b0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
    float s = fmaf(a0.x, b0.x, a0.y * b0.y);
    float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.y));
    float2 b1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
    s = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, s));
    float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.z));
    float2 b2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.z));
    s = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, s));
    float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a.w));
    float2 b3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.w));
    s = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, s));
    return s;
}

__device__ __forceinline__ void acc_bf16x8(float o[8], float alpha, float p, uint4 v) {
    float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    o[0] = fmaf(o[0], alpha, p * v0.x);
    o[1] = fmaf(o[1], alpha, p * v0.y);
    float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    o[2] = fmaf(o[2], alpha, p * v1.x);
    o[3] = fmaf(o[3], alpha, p * v1.y);
    float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
    o[4] = fmaf(o[4], alpha, p * v2.x);
    o[5] = fmaf(o[5], alpha, p * v2.y);
    float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
    o[6] = fmaf(o[6], alpha, p * v3.x);
    o[7] = fmaf(o[7], alpha, p * v3.y);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 raw;
    __nv_bfloat162 v0 = __floats2bfloat162_rn(in[0], in[1]);
    __nv_bfloat162 v1 = __floats2bfloat162_rn(in[2], in[3]);
    __nv_bfloat162 v2 = __floats2bfloat162_rn(in[4], in[5]);
    __nv_bfloat162 v3 = __floats2bfloat162_rn(in[6], in[7]);
    raw.x = *reinterpret_cast<const uint32_t*>(&v0);
    raw.y = *reinterpret_cast<const uint32_t*>(&v1);
    raw.z = *reinterpret_cast<const uint32_t*>(&v2);
    raw.w = *reinterpret_cast<const uint32_t*>(&v3);
    return raw;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

// =========================================================================
// 1. Single-pass 32-warp/CTA zero-spill PDL kernel (bs >= 12)
// =========================================================================
__device__ __forceinline__ float sm90_ex2_approx_ftz(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r;
#else
    return exp2f(x);
#endif
}

template <int NWARPS, bool INTERL_V = false>
__global__ void __launch_bounds__(NWARPS * 32, 1)
sliding_single_32w_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    __nv_bfloat16* __restrict__ Out,
    int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t kv_stride0, int64_t kv_stride1, int64_t kv_stride2,
    int64_t bt_stride0,
    int block_size,
    int window_left,
    float scale_log2e)
{
    extern __shared__ float smem[];
    float* sm_o = smem;
    float* sm_m = sm_o + 2 * NWARPS * 256;
    float* sm_l = sm_m + 2 * NWARPS;

    const int seq_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid = warp_id * 32 + lane;

    const int seq_len = seq_lens[seq_idx];
    const int q_head0 = kv_head * 2;

    if (seq_len <= 0) {
        pdl_launch_dependents();
        if (warp_id == 0) {
            uint4 z = {0, 0, 0, 0};
            st_u4(Out + seq_idx * o_stride0 + q_head0 * o_stride1 + lane * 8, z);
            st_u4(Out + seq_idx * o_stride0 + (q_head0 + 1) * o_stride1 + lane * 8, z);
        }
        return;
    }

    int start_pos = 0;
    if (window_left >= 0) {
        int s = seq_len - 1 - window_left;
        if (s > 0) start_pos = s;
    }

    const int32_t* bt_row = block_table + seq_idx * bt_stride0;
    const int64_t head_lane_off = kv_head * kv_stride2 + lane * 8;
    const int blk_mask = block_size - 1;
    const int blk_shift = __ffs(block_size) - 1;
    const int base_blk = start_pos >> blk_shift;
    const int num_pages = ((seq_len - 1) >> blk_shift) - base_blk + 1;

    // Pre-multiplied page-offset cache loaded BEFORE pdl_wait_3ptrs (0-ULP bit-exact, 0 spills):
    // eliminates global bt_row[..] loads, *kv_stride0, and (pos & blk_mask)*kv_stride1 inside the loop.
    __shared__ int64_t s_bt_off[128];
    const bool fast_slot = (num_pages <= 128) && (block_size <= 2 * NWARPS);
    if (fast_slot && tid < num_pages) {
        s_bt_off[tid] = static_cast<int64_t>(bt_row[base_blk + tid]) * kv_stride0;
    }

    // Historical-K L1 prefetch BEFORE waiting on qkv_norm_rope_cache!
    {
        const int p0 = start_pos + warp_id;
        const int p1 = p0 + NWARPS;
        if (p0 < seq_len - 1) {
            const int64_t o0 = static_cast<int64_t>(bt_row[p0 >> blk_shift]) * kv_stride0 + (p0 & blk_mask) * kv_stride1;
            prefetch_l1(K_cache + head_lane_off + o0);
        }
        if (p1 < seq_len - 1) {
            const int64_t o1 = static_cast<int64_t>(bt_row[p1 >> blk_shift]) * kv_stride0 + (p1 & blk_mask) * kv_stride1;
            prefetch_l1(K_cache + head_lane_off + o1);
        }
    }

    __shared__ uint4 sm_q[2][32];
    pdl_wait_3ptrs(Q, K_cache, V_cache);
    if (warp_id == 0) {
        sm_q[0][lane] = ld_ca_u4(Q + seq_idx * q_stride0 + q_head0 * q_stride1 + lane * 8);
        sm_q[1][lane] = ld_ca_u4(Q + seq_idx * q_stride0 + (q_head0 + 1) * q_stride1 + lane * 8);
    }
    __syncthreads();

    const __nv_bfloat16* k_base = K_cache + head_lane_off;
    const __nv_bfloat16* v_base = V_cache + head_lane_off;

    float m0 = NEG_INF_SENTINEL, l0 = 0.0f;
    float m1 = NEG_INF_SENTINEL, l1 = 0.0f;
    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int pos = start_pos + warp_id;
    const int64_t slot_off1 = static_cast<int64_t>(pos & blk_mask) * kv_stride1;
    const int64_t slot_off2 = static_cast<int64_t>((pos + NWARPS) & blk_mask) * kv_stride1;

    for (; pos + NWARPS < seq_len; pos += 2 * NWARPS) {
        const int pos2 = pos + NWARPS;
        const int64_t off1 = fast_slot
            ? (s_bt_off[(pos >> blk_shift) - base_blk] + slot_off1)
            : (static_cast<int64_t>(bt_row[pos >> blk_shift]) * kv_stride0 + (pos & blk_mask) * kv_stride1);
        const int64_t off2 = fast_slot
            ? (s_bt_off[(pos2 >> blk_shift) - base_blk] + slot_off2)
            : (static_cast<int64_t>(bt_row[pos2 >> blk_shift]) * kv_stride0 + (pos2 & blk_mask) * kv_stride1);

        const __nv_bfloat16* kp1 = k_base + off1;
        const __nv_bfloat16* kp2 = k_base + off2;
        uint4 k1 = ld_cs_u4(kp1);
        uint4 k2 = ld_cs_u4(kp2);
        uint4 v1 = ld_cs_u4(INTERL_V ? (kp1 + 256) : (v_base + off1));
        uint4 v2 = ld_cs_u4(INTERL_V ? (kp2 + 256) : (v_base + off2));

        float s0_a = warp_reduce_sum(dot_bf16x8(sm_q[0][lane], k1)) * scale_log2e;
        float s1_a = warp_reduce_sum(dot_bf16x8(sm_q[1][lane], k1)) * scale_log2e;
        float s0_b = warp_reduce_sum(dot_bf16x8(sm_q[0][lane], k2)) * scale_log2e;
        float s1_b = warp_reduce_sum(dot_bf16x8(sm_q[1][lane], k2)) * scale_log2e;

        float m0_new = fmaxf(m0, fmaxf(s0_a, s0_b));
        float a0 = (m0 > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(m0 - m0_new) : 0.0f;
        float p0_a = sm90_ex2_approx_ftz(s0_a - m0_new);
        float p0_b = sm90_ex2_approx_ftz(s0_b - m0_new);
        l0 = fmaf(l0, a0, p0_a + p0_b);
        m0 = m0_new;

        float m1_new = fmaxf(m1, fmaxf(s1_a, s1_b));
        float a1 = (m1 > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(m1 - m1_new) : 0.0f;
        float p1_a = sm90_ex2_approx_ftz(s1_a - m1_new);
        float p1_b = sm90_ex2_approx_ftz(s1_b - m1_new);
        l1 = fmaf(l1, a1, p1_a + p1_b);
        m1 = m1_new;

        acc_bf16x8(o0, a0, p0_a, v1);
        acc_bf16x8(o0, 1.0f, p0_b, v2);
        acc_bf16x8(o1, a1, p1_a, v1);
        acc_bf16x8(o1, 1.0f, p1_b, v2);
    }

    if (pos < seq_len) {
        const int64_t off1 = fast_slot
            ? (s_bt_off[(pos >> blk_shift) - base_blk] + slot_off1)
            : (static_cast<int64_t>(bt_row[pos >> blk_shift]) * kv_stride0 + (pos & blk_mask) * kv_stride1);
        const __nv_bfloat16* kp1 = k_base + off1;
        uint4 k1 = ld_cs_u4(kp1);
        uint4 v1 = ld_cs_u4(INTERL_V ? (kp1 + 256) : (v_base + off1));
        float s0 = warp_reduce_sum(dot_bf16x8(sm_q[0][lane], k1)) * scale_log2e;
        float s1 = warp_reduce_sum(dot_bf16x8(sm_q[1][lane], k1)) * scale_log2e;

        float m0_new = fmaxf(m0, s0);
        float a0 = (m0 > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(m0 - m0_new) : 0.0f;
        float p0 = sm90_ex2_approx_ftz(s0 - m0_new);
        l0 = fmaf(l0, a0, p0);
        m0 = m0_new;

        float m1_new = fmaxf(m1, s1);
        float a1 = (m1 > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(m1 - m1_new) : 0.0f;
        float p1 = sm90_ex2_approx_ftz(s1 - m1_new);
        l1 = fmaf(l1, a1, p1);
        m1 = m1_new;

        acc_bf16x8(o0, a0, p0, v1);
        acc_bf16x8(o1, a1, p1, v1);
    }

    pdl_launch_dependents();
    float* dst0 = sm_o + (0 * NWARPS + warp_id) * 256 + lane * 8;
    float* dst1 = sm_o + (1 * NWARPS + warp_id) * 256 + lane * 8;
    *reinterpret_cast<float4*>(dst0)     = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(dst0 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
    *reinterpret_cast<float4*>(dst1)     = make_float4(o1[0], o1[1], o1[2], o1[3]);
    *reinterpret_cast<float4*>(dst1 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
    if (lane == 0) {
        sm_m[0 * NWARPS + warp_id] = m0;
        sm_l[0 * NWARPS + warp_id] = l0;
        sm_m[1 * NWARPS + warp_id] = m1;
        sm_l[1 * NWARPS + warp_id] = l1;
    }
    __syncthreads();

    // 1-barrier 8-warp float2 parallel reduce (v7 h1_ev1_smq_r8, eval-2453c79df0c9:
    // 0-ULP bit-exact vs 4-warp float4, beats 4-warp on 5/6 shapes by -3.4..-10.5 us/25L!)
    if (warp_id < 8) {
        const int g = warp_id >> 2;
        const int ch = warp_id & 3;
        const int d = ch * 64 + lane * 2;
        float mw = (lane < NWARPS) ? sm_m[g * NWARPS + lane] : NEG_INF_SENTINEL;
        float m_max = mw;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, mask));
        float scw = (lane < NWARPS && mw > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(mw - m_max) : 0.0f;
        float lw = (scw > 0.0f) ? (sm_l[g * NWARPS + lane] * scw) : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) lw += __shfl_xor_sync(0xffffffff, lw, mask);
        float inv_l = (lw > 0.0f) ? (1.0f / lw) : 0.0f;
        float a0 = 0.0f, a1 = 0.0f;
        if (m_max > NEG_INF_SENTINEL * 0.5f) {
            const float* base_s = sm_o + (g * NWARPS) * 256 + d;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                float sc = __shfl_sync(0xffffffff, scw, w);
                if (sc > 0.0f) {
                    float2 v = *reinterpret_cast<const float2*>(base_s + w * 256);
                    a0 = fmaf(v.x, sc, a0);
                    a1 = fmaf(v.y, sc, a1);
                }
            }
        }
        __nv_bfloat16* od = Out + seq_idx * o_stride0 + (q_head0 + g) * o_stride1 + d;
        *reinterpret_cast<__nv_bfloat162*>(od) = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
    }
}

// =========================================================================
// 2. Zero-spill PDL Split-K kernel with historical-KV-first prefetch (bs=1..11)
//    All tokens pos < seq_len - 1 are immutable in KV cache from prior steps!
// =========================================================================
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32)
sliding_splitk_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ segm_o,
    float* __restrict__ segm_m,
    float* __restrict__ segm_l,
    int64_t q_stride0, int64_t q_stride1,
    int64_t kv_stride0, int64_t kv_stride1, int64_t kv_stride2,
    int64_t bt_stride0,
    int block_size,
    int window_left,
    int num_splits,
    float scale_log2e)
{
    const int seq_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;

    const int seq_len = seq_lens[seq_idx];
    if (seq_len <= 0) return;

    int start_pos = 0;
    if (window_left >= 0) {
        int s = seq_len - 1 - window_left;
        if (s > 0) start_pos = s;
    }
    const int total_toks = seq_len - start_pos;
    if (total_toks <= 0) return;

    const int tok_per = total_toks / num_splits;
    const int tok_rem = total_toks - tok_per * num_splits;
    const int my_toks = tok_per + (split_idx < tok_rem ? 1 : 0);
    if (my_toks <= 0) return;
    const int my_start = start_pos + split_idx * tok_per + min(split_idx, tok_rem);
    const int my_end = my_start + my_toks;

    const int q_head0 = kv_head * 2;
    const int32_t* bt_row = block_table + seq_idx * bt_stride0;
    const int64_t head_lane_off = kv_head * kv_stride2 + lane * 8;
    const int blk_mask = block_size - 1;
    const int blk_shift = __ffs(block_size) - 1;

    // Historical-KV-first HBM3 prefetch BEFORE waiting on qkv_norm_rope_cache!
    // Tokens strictly before (seq_len - 1) were written in previous steps and never change.
    const int pos0 = my_start + warp_id;
    const int pos1 = pos0 + NWARPS;
    const bool has0 = (pos0 < my_end);
    const bool has1 = (pos1 < my_end);
    const bool pre0 = has0 && (pos0 < seq_len - 1);
    const bool pre1 = has1 && (pos1 < seq_len - 1);
    int64_t off0 = 0, off1 = 0;
    uint4 k0_pre = {0, 0, 0, 0}, k1_pre = {0, 0, 0, 0};
    if (has0) {
        off0 = static_cast<int64_t>(bt_row[pos0 >> blk_shift]) * kv_stride0 + (pos0 & blk_mask) * kv_stride1;
        if (pre0) {
            k0_pre = ld_cs_u4(K_cache + head_lane_off + off0);
            prefetch_l1(V_cache + head_lane_off + off0);
        }
    }
    if (has1) {
        off1 = static_cast<int64_t>(bt_row[pos1 >> blk_shift]) * kv_stride0 + (pos1 & blk_mask) * kv_stride1;
        if (pre1) {
            k1_pre = ld_cs_u4(K_cache + head_lane_off + off1);
            prefetch_l1(V_cache + head_lane_off + off1);
        }
    }

    __shared__ uint4 sm_q[2][32];
    __shared__ float sm_o[2 * NWARPS * 256];
    __shared__ float sm_m[2 * NWARPS];
    __shared__ float sm_l[2 * NWARPS];

    pdl_wait_3ptrs(Q, K_cache, V_cache);
    if (warp_id == 0) {
        sm_q[0][lane] = ld_ca_u4(Q + seq_idx * q_stride0 + q_head0 * q_stride1 + lane * 8);
        sm_q[1][lane] = ld_ca_u4(Q + seq_idx * q_stride0 + (q_head0 + 1) * q_stride1 + lane * 8);
    }
    __syncthreads();

    const uint4 q0_v = sm_q[0][lane];
    const uint4 q1_v = sm_q[1][lane];
    const __nv_bfloat16* k_base = K_cache + head_lane_off;
    const __nv_bfloat16* v_base = V_cache + head_lane_off;

    float m0 = NEG_INF_SENTINEL, l0 = 0.0f;
    float m1 = NEG_INF_SENTINEL, l1 = 0.0f;
    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (has1) {
        uint4 k1 = pre0 ? k0_pre : ld_cs_u4(k_base + off0);
        uint4 k2 = pre1 ? k1_pre : ld_cs_u4(k_base + off1);
        uint4 v1 = ld_cs_u4(v_base + off0);
        uint4 v2 = ld_cs_u4(v_base + off1);
        float s0_a = warp_reduce_sum(dot_bf16x8(q0_v, k1)) * scale_log2e;
        float s1_a = warp_reduce_sum(dot_bf16x8(q1_v, k1)) * scale_log2e;
        float s0_b = warp_reduce_sum(dot_bf16x8(q0_v, k2)) * scale_log2e;
        float s1_b = warp_reduce_sum(dot_bf16x8(q1_v, k2)) * scale_log2e;

        m0 = fmaxf(s0_a, s0_b);
        float p0_a = exp2f(s0_a - m0);
        float p0_b = exp2f(s0_b - m0);
        l0 = p0_a + p0_b;

        m1 = fmaxf(s1_a, s1_b);
        float p1_a = exp2f(s1_a - m1);
        float p1_b = exp2f(s1_b - m1);
        l1 = p1_a + p1_b;

        acc_bf16x8(o0, 0.0f, p0_a, v1);
        acc_bf16x8(o0, 1.0f, p0_b, v2);
        acc_bf16x8(o1, 0.0f, p1_a, v1);
        acc_bf16x8(o1, 1.0f, p1_b, v2);

        int pos = pos0 + 2 * NWARPS;
        for (; pos + NWARPS < my_end; pos += 2 * NWARPS) {
            const int pos2 = pos + NWARPS;
            const int64_t oa = static_cast<int64_t>(bt_row[pos >> blk_shift]) * kv_stride0 + (pos & blk_mask) * kv_stride1;
            const int64_t ob = static_cast<int64_t>(bt_row[pos2 >> blk_shift]) * kv_stride0 + (pos2 & blk_mask) * kv_stride1;

            uint4 ka = ld_cs_u4(k_base + oa);
            uint4 kb = ld_cs_u4(k_base + ob);
            uint4 va = ld_cs_u4(v_base + oa);
            uint4 vb = ld_cs_u4(v_base + ob);

            float r0_a = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
            float r1_a = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
            float r0_b = warp_reduce_sum(dot_bf16x8(q0_v, kb)) * scale_log2e;
            float r1_b = warp_reduce_sum(dot_bf16x8(q1_v, kb)) * scale_log2e;

            float m0_new = fmaxf(m0, fmaxf(r0_a, r0_b));
            float a0 = exp2f(m0 - m0_new);
            float q0_a = exp2f(r0_a - m0_new);
            float q0_b = exp2f(r0_b - m0_new);
            l0 = fmaf(l0, a0, q0_a + q0_b);
            m0 = m0_new;

            float m1_new = fmaxf(m1, fmaxf(r1_a, r1_b));
            float a1 = exp2f(m1 - m1_new);
            float q1_a = exp2f(r1_a - m1_new);
            float q1_b = exp2f(r1_b - m1_new);
            l1 = fmaf(l1, a1, q1_a + q1_b);
            m1 = m1_new;

            acc_bf16x8(o0, a0, q0_a, va);
            acc_bf16x8(o0, 1.0f, q0_b, vb);
            acc_bf16x8(o1, a1, q1_a, va);
            acc_bf16x8(o1, 1.0f, q1_b, vb);
        }

        if (pos < my_end) {
            const int64_t oa = static_cast<int64_t>(bt_row[pos >> blk_shift]) * kv_stride0 + (pos & blk_mask) * kv_stride1;
            uint4 ka = ld_cs_u4(k_base + oa);
            uint4 va = ld_cs_u4(v_base + oa);
            float s0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
            float s1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;

            float m0_new = fmaxf(m0, s0);
            float a0 = exp2f(m0 - m0_new);
            float p0 = exp2f(s0 - m0_new);
            l0 = fmaf(l0, a0, p0);
            m0 = m0_new;

            float m1_new = fmaxf(m1, s1);
            float a1 = exp2f(m1 - m1_new);
            float p1 = exp2f(s1 - m1_new);
            l1 = fmaf(l1, a1, p1);
            m1 = m1_new;

            acc_bf16x8(o0, a0, p0, va);
            acc_bf16x8(o1, a1, p1, va);
        }
    } else if (has0) {
        uint4 k1 = pre0 ? k0_pre : ld_cs_u4(k_base + off0);
        uint4 v1 = ld_cs_u4(v_base + off0);
        float s0 = warp_reduce_sum(dot_bf16x8(q0_v, k1)) * scale_log2e;
        float s1 = warp_reduce_sum(dot_bf16x8(q1_v, k1)) * scale_log2e;
        m0 = s0; l0 = 1.0f;
        m1 = s1; l1 = 1.0f;
        acc_bf16x8(o0, 0.0f, 1.0f, v1);
        acc_bf16x8(o1, 0.0f, 1.0f, v1);
    }

    float* dst0 = sm_o + (0 * NWARPS + warp_id) * 256 + lane * 8;
    float* dst1 = sm_o + (1 * NWARPS + warp_id) * 256 + lane * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst0[i] = o0[i];
        dst1[i] = o1[i];
    }
    if (lane == 0) {
        sm_m[0 * NWARPS + warp_id] = m0;
        sm_l[0 * NWARPS + warp_id] = l0;
        sm_m[1 * NWARPS + warp_id] = m1;
        sm_l[1 * NWARPS + warp_id] = l1;
    }
    __syncthreads();

    // Wake 1-warp reduce kernel early!
    pdl_launch_dependents();

    if (warp_id < 2) {
        const int g = warp_id;
        float m_max = NEG_INF_SENTINEL;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) m_max = fmaxf(m_max, sm_m[g * NWARPS + w]);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float l_sum = 0.0f;
        if (m_max > NEG_INF_SENTINEL * 0.5f) {
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                float mw = sm_m[g * NWARPS + w];
                if (mw > NEG_INF_SENTINEL * 0.5f) {
                    float sc = exp2f(mw - m_max);
                    l_sum += sm_l[g * NWARPS + w] * sc;
                    const float* src = sm_o + (g * NWARPS + w) * 256 + lane * 8;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) acc[i] = fmaf(src[i], sc, acc[i]);
                }
            }
        }
        const int64_t ml_idx = ((static_cast<int64_t>(seq_idx) * (static_cast<int64_t>(gridDim.y) * 2) + (q_head0 + g)) * MAX_SPLITK_SPLITS) + split_idx;
        if (lane == 0) {
            segm_m[ml_idx] = m_max;
            segm_l[ml_idx] = l_sum;
        }
        float* so_dst = segm_o + ml_idx * 256 + lane * 8;
        *reinterpret_cast<float4*>(so_dst)     = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(so_dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
}

// =========================================================================
// 3. Zero-barrier 1-warp PDL reduce kernel (0 SMEM, 0 __syncthreads)
// =========================================================================
template <int D_CHUNK, int VEC>
__global__ void __launch_bounds__(32)
sliding_reduce_hd256_1w_kernel(
    __nv_bfloat16* __restrict__ Out,
    const float* __restrict__ segm_o,
    const float* __restrict__ segm_m,
    const float* __restrict__ segm_l,
    const int32_t* __restrict__ seq_lens,
    int64_t o_stride0, int64_t o_stride1,
    int window_left,
    int num_splits)
{
    static_assert(D_CHUNK == 32 * VEC, "D_CHUNK == 32 * VEC");
    const int seq_idx = blockIdx.x;
    const int qh = blockIdx.y;
    const int lane = threadIdx.x;

    const int seq_len = seq_lens[seq_idx];
    int start_pos = 0;
    if (window_left >= 0 && seq_len > 0) {
        int s = seq_len - 1 - window_left;
        if (s > 0) start_pos = s;
    }
    const int total_toks = (seq_len > start_pos) ? (seq_len - start_pos) : 0;
    const int active_splits = min(num_splits, total_toks);

    const int d_out = blockIdx.z * D_CHUNK + lane * VEC;
    __nv_bfloat16* out_dst = Out + static_cast<int64_t>(seq_idx) * o_stride0 + static_cast<int64_t>(qh) * o_stride1 + d_out;

    auto write_zero = [&]() {
        if constexpr (VEC == 4) {
            *reinterpret_cast<uint2*>(out_dst) = make_uint2(0u, 0u);
        } else if constexpr (VEC == 2) {
            *reinterpret_cast<uint32_t*>(out_dst) = 0u;
        } else {
            *out_dst = __float2bfloat16_rn(0.0f);
        }
    };

    if (active_splits <= 0) {
        pdl_launch_dependents();
        write_zero();
        return;
    }

    const int64_t ml_base = (static_cast<int64_t>(seq_idx) * static_cast<int64_t>(gridDim.y) + qh) * MAX_SPLITK_SPLITS;
    pdl_wait_3ptrs(segm_o, segm_m, segm_l);
    // Wake o_proj immediately after waiting so its weights prefetch during the split-K reduce!
    pdl_launch_dependents();

    float ms = (lane < active_splits) ? segm_m[ml_base + lane] : NEG_INF_SENTINEL;
    float gm = ms;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, mask));
    }
    if (gm <= NEG_INF_SENTINEL * 0.5f) {
        write_zero();
        return;
    }

    float ws = (lane < active_splits && ms > NEG_INF_SENTINEL * 0.5f) ? exp2f(ms - gm) : 0.0f;
    float ls = (ws > 0.0f) ? (segm_l[ml_base + lane] * ws) : 0.0f;
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        ls += __shfl_xor_sync(0xffffffff, ls, mask);
    }
    if (ls <= 0.0f) {
        write_zero();
        return;
    }
    const float inv_l = 1.0f / ls;

    const float* src_base = segm_o + ml_base * 256 + d_out;
    float acc[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.0f;

    for (int s = 0; s < active_splits; ++s) {
        float w = __shfl_sync(0xffffffff, ws, s);
        if (w > 0.0f) {
            const float* src = src_base + static_cast<int64_t>(s) * 256;
            if constexpr (VEC == 4) {
                float4 val = *reinterpret_cast<const float4*>(src);
                acc[0] = fmaf(val.x, w, acc[0]);
                acc[1] = fmaf(val.y, w, acc[1]);
                acc[2] = fmaf(val.z, w, acc[2]);
                acc[3] = fmaf(val.w, w, acc[3]);
            } else if constexpr (VEC == 2) {
                float2 val = *reinterpret_cast<const float2*>(src);
                acc[0] = fmaf(val.x, w, acc[0]);
                acc[1] = fmaf(val.y, w, acc[1]);
            } else {
                acc[0] = fmaf(*src, w, acc[0]);
            }
        }
    }


    if constexpr (VEC == 4) {
        __nv_bfloat162 b01 = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
        __nv_bfloat162 b23 = __floats2bfloat162_rn(acc[2] * inv_l, acc[3] * inv_l);
        *reinterpret_cast<uint2*>(out_dst) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&b01),
            *reinterpret_cast<const uint32_t*>(&b23));
    } else if constexpr (VEC == 2) {
        __nv_bfloat162 b01 = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
        *reinterpret_cast<uint32_t*>(out_dst) = *reinterpret_cast<const uint32_t*>(&b01);
    } else {
        *out_dst = __float2bfloat16_rn(acc[0] * inv_l);
    }
}

// Zero-spill software-pipelined 32-warp/CTA BS=32 sliding decode (0-ULP exact vs sliding_single_32w_kernel):
//   - Overlaps token `a` dot/softmax/V-accum with L1::evict_first HBM3 load of token `b` (`REG:63, STACK:0`)
//   - PF_K=0, KPRE_REG=true  (bs=11..12): register-prefetches historical k0 before pdl_wait_3ptrs
//   - PF_K=1, KPRE_REG=false (bs>=13):    issues prefetch.global.L1 for k(pos+64) inside main loop
template <int BLK_SHIFT, bool PF_K, bool KPRE_REG, bool INTERL_V>
__global__ void __launch_bounds__(1024, 1)
sliding_32w_swpipe_bs_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    __nv_bfloat16* __restrict__ Out,
    int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t kv_stride0, int64_t kv_stride1, int64_t kv_stride2,
    int64_t bt_stride0,
    int window_left,
    float scale_log2e)
{
    constexpr int NWARPS = 32;
    constexpr int BLK_MASK = (1 << BLK_SHIFT) - 1;
    extern __shared__ float smem[];
    float* sm_o = smem;
    float* sm_m = sm_o + 2 * NWARPS * 256;
    float* sm_l = sm_m + 2 * NWARPS;
    __shared__ int64_t s_bt_off[128];
    __shared__ uint4 sm_q[2][32];

    const int seq_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid = warp_id * 32 + lane;
    const int seq_len = seq_lens[seq_idx];
    const int q_head0 = kv_head * 2;

    if (seq_len <= 0) {
        pdl_launch_dependents();
        if (warp_id == 0) {
            uint4 z = {0, 0, 0, 0};
            st_u4(Out + static_cast<int64_t>(seq_idx) * o_stride0 + static_cast<int64_t>(q_head0) * o_stride1 + lane * 8, z);
            st_u4(Out + static_cast<int64_t>(seq_idx) * o_stride0 + static_cast<int64_t>(q_head0 + 1) * o_stride1 + lane * 8, z);
        }
        return;
    }

    int start_pos = 0;
    if (window_left >= 0) {
        int s = seq_len - 1 - window_left;
        if (s > 0) start_pos = s;
    }

    const int32_t* bt_row = block_table + static_cast<int64_t>(seq_idx) * bt_stride0;
    const int64_t head_lane_off = static_cast<int64_t>(kv_head) * kv_stride2 + lane * 8;
    const int base_blk = start_pos >> BLK_SHIFT;
    const int num_pages = ((seq_len - 1) >> BLK_SHIFT) - base_blk + 1;
    if (tid < num_pages) {
        s_bt_off[tid] = static_cast<int64_t>(bt_row[base_blk + tid]) * kv_stride0;
    }

    const int pos = start_pos + warp_id;
    const int64_t slot_off = static_cast<int64_t>(pos & BLK_MASK) * kv_stride1;
    const bool pre0 = (pos < seq_len - 1);
    uint4 k0_pre = {0, 0, 0, 0};
    if (pre0) {
        const int64_t o0 = static_cast<int64_t>(bt_row[pos >> BLK_SHIFT]) * kv_stride0 + slot_off;
        if constexpr (KPRE_REG) {
            k0_pre = ld_ev1_u4(K_cache + head_lane_off + o0);
            if constexpr (!INTERL_V) prefetch_l1(V_cache + head_lane_off + o0); else prefetch_l1(K_cache + head_lane_off + o0 + 256);
        } else {
            prefetch_l1(K_cache + head_lane_off + o0);
        }
    }
    if (pos + 32 < seq_len - 1) {
        const int64_t o1 = static_cast<int64_t>(bt_row[(pos + 32) >> BLK_SHIFT]) * kv_stride0 + slot_off;
        prefetch_l1(K_cache + head_lane_off + o1);
    }

    pdl_wait_3ptrs(Q, K_cache, V_cache);
    if (warp_id == 0) {
        sm_q[0][lane] = ld_ca_u4(Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0) * q_stride1 + lane * 8);
        sm_q[1][lane] = ld_ca_u4(Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0 + 1) * q_stride1 + lane * 8);
    }
    __syncthreads();

    const __nv_bfloat16* k_base = K_cache + head_lane_off;
    const __nv_bfloat16* v_base = INTERL_V ? (k_base + 256) : (V_cache + head_lane_off);
    float m0 = NEG_INF_SENTINEL, l0 = 0.0f;
    float m1 = NEG_INF_SENTINEL, l1 = 0.0f;
    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (pos < seq_len) {
        const int64_t off_cur = s_bt_off[(pos >> BLK_SHIFT) - base_blk] + slot_off;
        uint4 ka = (KPRE_REG && pre0) ? k0_pre : ld_ev1_u4(k_base + off_cur);
        uint4 va = ld_ev1_u4(INTERL_V ? (k_base + off_cur + 256) : (v_base + off_cur));
        int pn = pos + 32;
        while (pn < seq_len) {
            const int64_t off_nxt = s_bt_off[(pn >> BLK_SHIFT) - base_blk] + slot_off;
            uint4 kb = ld_ev1_u4(k_base + off_nxt);
            uint4 vb = ld_ev1_u4(INTERL_V ? (k_base + off_nxt + 256) : (v_base + off_nxt));
            if constexpr (PF_K) {
                const int pnn = pn + 32;
                if (pnn < seq_len) {
                    prefetch_l1(k_base + s_bt_off[(pnn >> BLK_SHIFT) - base_blk] + slot_off);
                }
            }
            float s0 = warp_reduce_sum(dot_bf16x8(sm_q[0][lane], ka)) * scale_log2e;
            float s1 = warp_reduce_sum(dot_bf16x8(sm_q[1][lane], ka)) * scale_log2e;
            float m0_new = fmaxf(m0, s0);
            float a0 = (m0 > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(m0 - m0_new) : 0.0f;
            float p0 = sm90_ex2_approx_ftz(s0 - m0_new);
            l0 = fmaf(l0, a0, p0);
            m0 = m0_new;
            float m1_new = fmaxf(m1, s1);
            float a1 = (m1 > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(m1 - m1_new) : 0.0f;
            float p1 = sm90_ex2_approx_ftz(s1 - m1_new);
            l1 = fmaf(l1, a1, p1);
            m1 = m1_new;
            acc_bf16x8(o0, a0, p0, va);
            acc_bf16x8(o1, a1, p1, va);
            ka = kb;
            va = vb;
            pn += 32;
        }
        float s0 = warp_reduce_sum(dot_bf16x8(sm_q[0][lane], ka)) * scale_log2e;
        float s1 = warp_reduce_sum(dot_bf16x8(sm_q[1][lane], ka)) * scale_log2e;
        float m0_new = fmaxf(m0, s0);
        float a0 = (m0 > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(m0 - m0_new) : 0.0f;
        float p0 = sm90_ex2_approx_ftz(s0 - m0_new);
        l0 = fmaf(l0, a0, p0);
        m0 = m0_new;
        float m1_new = fmaxf(m1, s1);
        float a1 = (m1 > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(m1 - m1_new) : 0.0f;
        float p1 = sm90_ex2_approx_ftz(s1 - m1_new);
        l1 = fmaf(l1, a1, p1);
        m1 = m1_new;
        acc_bf16x8(o0, a0, p0, va);
        acc_bf16x8(o1, a1, p1, va);
    }

    pdl_launch_dependents();
    float* dst0 = sm_o + (0 * NWARPS + warp_id) * 256 + lane * 8;
    float* dst1 = sm_o + (1 * NWARPS + warp_id) * 256 + lane * 8;
    *reinterpret_cast<float4*>(dst0)     = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(dst0 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
    *reinterpret_cast<float4*>(dst1)     = make_float4(o1[0], o1[1], o1[2], o1[3]);
    *reinterpret_cast<float4*>(dst1 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
    if (lane == 0) {
        sm_m[0 * NWARPS + warp_id] = m0;
        sm_l[0 * NWARPS + warp_id] = l0;
        sm_m[1 * NWARPS + warp_id] = m1;
        sm_l[1 * NWARPS + warp_id] = l1;
    }
    __syncthreads();

    if (warp_id < 8) {
        const int g = warp_id >> 2;
        const int ch = warp_id & 3;
        const int d = ch * 64 + lane * 2;
        float mw = sm_m[g * NWARPS + lane];
        float m_max = mw;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, mask));
        float scw = (mw > NEG_INF_SENTINEL * 0.5f) ? sm90_ex2_approx_ftz(mw - m_max) : 0.0f;
        float lw = (scw > 0.0f) ? (sm_l[g * NWARPS + lane] * scw) : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) lw += __shfl_xor_sync(0xffffffff, lw, mask);
        float inv_l = (lw > 0.0f) ? (1.0f / lw) : 0.0f;
        float a0 = 0.0f, a1 = 0.0f;
        if (m_max > NEG_INF_SENTINEL * 0.5f) {
            const float* base_s = sm_o + (g * NWARPS) * 256 + d;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                float sc = __shfl_sync(0xffffffff, scw, w);
                if (sc > 0.0f) {
                    float2 v = *reinterpret_cast<const float2*>(base_s + w * 256);
                    a0 = fmaf(v.x, sc, a0);
                    a1 = fmaf(v.y, sc, a1);
                }
            }
        }
        __nv_bfloat16* od = Out + static_cast<int64_t>(seq_idx) * o_stride0
                                + static_cast<int64_t>(q_head0 + g) * o_stride1 + d;
        *reinterpret_cast<__nv_bfloat162*>(od) = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
    }
}

static void ensure_done_cnt();

void init_sliding_32w() {
    const size_t smem_bytes = (2 * 32 * 256 + 4 * 32) * sizeof(float);
    cudaFuncSetAttribute(sliding_single_32w_kernel<32, false>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cudaFuncSetAttribute(sliding_single_32w_kernel<32, true>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cudaFuncSetAttribute(sliding_32w_swpipe_bs_kernel<4, false, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cudaFuncSetAttribute(sliding_32w_swpipe_bs_kernel<4, true,  true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cudaFuncSetAttribute(sliding_32w_swpipe_bs_kernel<4, false, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cudaFuncSetAttribute(sliding_32w_swpipe_bs_kernel<4, true,  true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cudaFuncSetAttribute(sliding_32w_swpipe_bs_kernel<5, false, true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cudaFuncSetAttribute(sliding_32w_swpipe_bs_kernel<5, true,  true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cudaFuncSetAttribute(sliding_32w_swpipe_bs_kernel<5, false, true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    cudaFuncSetAttribute(sliding_32w_swpipe_bs_kernel<5, true,  true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    ensure_scratch();
    ensure_done_cnt();
}

void sliding_decode_hd256_gqa2_32w(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor bt, torch::Tensor seq_lens, torch::Tensor Out,
    int64_t win_left, double scale)
{
    const size_t smem_bytes = (2 * 32 * 256 + 4 * 32) * sizeof(float);
    const bool interl_v =
        (reinterpret_cast<const uint8_t*>(V.data_ptr()) -
         reinterpret_cast<const uint8_t*>(K.data_ptr()) ==
         static_cast<ptrdiff_t>(256 * sizeof(__nv_bfloat16))) &&
        (K.stride(0) == V.stride(0)) &&
        (K.stride(1) == V.stride(1)) &&
        (K.stride(2) == V.stride(2));
    const int bs = static_cast<int>(seq_lens.size(0));
    const int64_t blk_sz = K.size(1);
    const int nkv = static_cast<int>(K.size(2));
    const int total_kv_ctas = bs * nkv;
    const bool ok_bs16 = (blk_sz == 16 && win_left >= 0 && win_left <= 2016 && total_kv_ctas >= 64);
    const bool ok_bs32 = (blk_sz == 32 && win_left >= 0 && win_left <= 4032 && total_kv_ctas >= 64);
    if (ok_bs16 || ok_bs32) {
        const bool use_hi = (nkv == 16) ? (bs <= 8) : (total_kv_ctas > 96);
        auto swp_fn = (blk_sz == 16)
            ? (interl_v
                ? (use_hi ? sliding_32w_swpipe_bs_kernel<4, true,  true,  true>
                          : sliding_32w_swpipe_bs_kernel<4, false, true,  true>)
                : (use_hi ? sliding_32w_swpipe_bs_kernel<4, true,  true,  false>
                          : sliding_32w_swpipe_bs_kernel<4, false, true,  false>))
            : (interl_v
                ? (use_hi ? sliding_32w_swpipe_bs_kernel<5, true,  true,  true>
                          : sliding_32w_swpipe_bs_kernel<5, false, true,  true>)
                : (use_hi ? sliding_32w_swpipe_bs_kernel<5, true,  true,  false>
                          : sliding_32w_swpipe_bs_kernel<5, false, true,  false>));
        launch_pdl(
            swp_fn,
            dim3(bs, nkv),
            dim3(32, 32),
            smem_bytes,
            at::cuda::getCurrentCUDAStream(),
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()),
            bt.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
            Q.stride(0), Q.stride(1), Out.stride(0), Out.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0), static_cast<int>(win_left),
            static_cast<float>(scale) * LOG2E_F);
        return;
    }
    auto kfn = interl_v ? sliding_single_32w_kernel<32, true>
                        : sliding_single_32w_kernel<32, false>;
    launch_pdl(
        kfn,
        dim3(seq_lens.size(0), nkv),
        dim3(32, 32),
        smem_bytes,
        at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()),
        bt.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
        Q.stride(0), Q.stride(1), Out.stride(0), Out.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        bt.stride(0), static_cast<int>(K.size(1)), static_cast<int>(win_left),
        static_cast<float>(scale) * LOG2E_F);
}

void sliding_decode_hd256_gqa2_splitk_cfg(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor bt, torch::Tensor seq_lens, torch::Tensor Out,
    int64_t win_left, double scale,
    int64_t num_splits_in, int64_t nwarps_in, int64_t d_chunk_in)
{
    ensure_scratch();
    const int bs = static_cast<int>(seq_lens.size(0));
    const int num_splits = static_cast<int>(num_splits_in);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* qp = reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr());
    auto* kp = reinterpret_cast<const __nv_bfloat16*>(K.data_ptr());
    auto* vp = reinterpret_cast<const __nv_bfloat16*>(V.data_ptr());
    auto* btp = bt.data_ptr<int32_t>();
    auto* sqp = seq_lens.data_ptr<int32_t>();
    auto* op = reinterpret_cast<__nv_bfloat16*>(Out.data_ptr());
    float* sop = g_segm_o.data_ptr<float>();
    float* smp = g_segm_m.data_ptr<float>();
    float* slp = g_segm_l.data_ptr<float>();
    const float sc_log2 = static_cast<float>(scale) * LOG2E_F;
    const int blk_sz = static_cast<int>(K.size(1));
    const int nkv = static_cast<int>(K.size(2));
    const int nq = nkv * 2;
    const int wl = static_cast<int>(win_left);

    if (nwarps_in == 4) {
        launch_pdl(
            sliding_splitk_kernel<4>,
            dim3(bs, static_cast<int>(K.size(2)), num_splits), dim3(32, 4), 0, stream,
            qp, kp, vp, btp, sqp, sop, smp, slp,
            Q.stride(0), Q.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0), blk_sz, wl, num_splits, sc_log2);
    } else if (nwarps_in == 16) {
        launch_pdl(
            sliding_splitk_kernel<16>,
            dim3(bs, static_cast<int>(K.size(2)), num_splits), dim3(32, 16), 0, stream,
            qp, kp, vp, btp, sqp, sop, smp, slp,
            Q.stride(0), Q.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0), blk_sz, wl, num_splits, sc_log2);
    } else {
        launch_pdl(
            sliding_splitk_kernel<8>,
            dim3(bs, static_cast<int>(K.size(2)), num_splits), dim3(32, 8), 0, stream,
            qp, kp, vp, btp, sqp, sop, smp, slp,
            Q.stride(0), Q.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0), blk_sz, wl, num_splits, sc_log2);
    }

    if (d_chunk_in == 32) {
        launch_pdl(
            sliding_reduce_hd256_1w_kernel<32, 1>,
            dim3(bs, nq, 8), dim3(32), 0, stream,
            op, sop, smp, slp, sqp, Out.stride(0), Out.stride(1), wl, num_splits);
    } else if (d_chunk_in == 128) {
        launch_pdl(
            sliding_reduce_hd256_1w_kernel<128, 4>,
            dim3(bs, nq, 2), dim3(32), 0, stream,
            op, sop, smp, slp, sqp, Out.stride(0), Out.stride(1), wl, num_splits);
    } else {
        launch_pdl(
            sliding_reduce_hd256_1w_kernel<64, 2>,
            dim3(bs, nq, 4), dim3(32), 0, stream,
            op, sop, smp, slp, sqp, Out.stride(0), Out.stride(1), wl, num_splits);
    }
}


static torch::Tensor g_done_cnt;

static void ensure_done_cnt() {
    if (!g_done_cnt.defined()) {
        g_done_cnt = torch::zeros(
            {MAX_SPLITK_BS * MAX_NKV},
            torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    }
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float r;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(r) : "l"(p));
    return r;
}

template <int NWARPS, int MODE = 2, int PDL_POS = 0>
__global__ void __launch_bounds__(32 * NWARPS)
sliding_splitk_1kern_r8w_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ segm_o,
    float* __restrict__ segm_m,
    float* __restrict__ segm_l,
    int32_t* __restrict__ done_cnt,
    int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t kv_stride0, int64_t kv_stride1, int64_t kv_stride2,
    int64_t bt_stride0,
    int block_size,
    int window_left,
    int num_splits,
    float scale_log2e)
{
    static_assert(NWARPS >= 8, "NWARPS >= 8 required for 8-warp final reduce");
    const int seq_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int q_head0 = kv_head * 2;

    const int seq_len = seq_lens[seq_idx];
    int start_pos = 0;
    if (window_left >= 0 && seq_len > 0) {
        int s = seq_len - 1 - window_left;
        if (s > 0) start_pos = s;
    }
    const int total_toks = (seq_len > start_pos) ? (seq_len - start_pos) : 0;
    if (total_toks <= 0) {
        if (split_idx == 0) {
            pdl_launch_dependents();
            if (warp_id < 2) {
                __nv_bfloat16* od = Out + static_cast<int64_t>(seq_idx) * o_stride0
                                        + static_cast<int64_t>(q_head0 + warp_id) * o_stride1 + lane * 8;
                *reinterpret_cast<uint4*>(od) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }
    const int active_splits = min(num_splits, total_toks);
    if (split_idx >= active_splits) return;

    const int tok_per = total_toks / num_splits;
    const int tok_rem = total_toks - tok_per * num_splits;
    const int my_toks = tok_per + (split_idx < tok_rem ? 1 : 0);
    const int my_start = start_pos + split_idx * tok_per + min(split_idx, tok_rem);
    const int my_end = my_start + my_toks;

    const int32_t* bt_row = block_table + seq_idx * bt_stride0;
    const int64_t head_lane_off = kv_head * kv_stride2 + lane * 8;
    const int blk_mask = block_size - 1;
    const int blk_shift = __ffs(block_size) - 1;

    const int pos0 = my_start + warp_id;
    const int pos1 = pos0 + NWARPS;
    const bool has0 = (pos0 < my_end);
    const bool has1 = (pos1 < my_end);
    const bool pre0 = has0 && (pos0 < seq_len - 1);
    const bool pre1 = has1 && (pos1 < seq_len - 1);
    int64_t off0 = 0, off1 = 0;
    uint4 k0_pre = {0, 0, 0, 0}, k1_pre = {0, 0, 0, 0};
    if (has0) {
        off0 = static_cast<int64_t>(bt_row[pos0 >> blk_shift]) * kv_stride0 + (pos0 & blk_mask) * kv_stride1;
        if (pre0) {
            k0_pre = ld_cs_u4(K_cache + head_lane_off + off0);
            prefetch_l1(V_cache + head_lane_off + off0);
        }
    }
    if (has1) {
        off1 = static_cast<int64_t>(bt_row[pos1 >> blk_shift]) * kv_stride0 + (pos1 & blk_mask) * kv_stride1;
        if (pre1) {
            k1_pre = ld_cs_u4(K_cache + head_lane_off + off1);
            prefetch_l1(V_cache + head_lane_off + off1);
        }
    }

    pdl_wait_3ptrs(Q, K_cache, V_cache);

    const __nv_bfloat16* k_base = K_cache + head_lane_off;
    const __nv_bfloat16* v_base = V_cache + head_lane_off;
    const uint4 q0_v = *reinterpret_cast<const uint4*>(
        Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0) * q_stride1 + lane * 8);
    const uint4 q1_v = *reinterpret_cast<const uint4*>(
        Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0 + 1) * q_stride1 + lane * 8);

    __shared__ float sm_o[2 * NWARPS * 256];
    __shared__ float sm_m[2 * NWARPS];
    __shared__ float sm_l[2 * NWARPS];
    __shared__ int s_is_last;

    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m0 = NEG_INF_SENTINEL, l0 = 0.0f;
    float m1 = NEG_INF_SENTINEL, l1 = 0.0f;

    if (has1) {
        uint4 ka = pre0 ? k0_pre : ld_cs_u4(k_base + off0);
        uint4 va = ld_cs_u4(v_base + off0);
        uint4 kb = pre1 ? k1_pre : ld_cs_u4(k_base + off1);
        uint4 vb = ld_cs_u4(v_base + off1);
        int p_next = pos1 + NWARPS;
        if (p_next < my_end) {
            int64_t offn = static_cast<int64_t>(bt_row[p_next >> blk_shift]) * kv_stride0 + (p_next & blk_mask) * kv_stride1;
            prefetch_l1(k_base + offn);
            prefetch_l1(v_base + offn);
        }
        float s0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
        float s1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
        m0 = s0; l0 = 1.0f; m1 = s1; l1 = 1.0f;
        acc_bf16x8(o0, 0.0f, 1.0f, va);
        acc_bf16x8(o1, 0.0f, 1.0f, va);

        int p_cur = pos1;
        while (true) {
            ka = kb; va = vb;
            int pn = p_cur + NWARPS;
            if (pn >= my_end) break;
            int64_t offn = static_cast<int64_t>(bt_row[pn >> blk_shift]) * kv_stride0 + (pn & blk_mask) * kv_stride1;
            kb = ld_cs_u4(k_base + offn);
            vb = ld_cs_u4(v_base + offn);
            float sc0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
            float sc1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
            float nm0 = fmaxf(m0, sc0); float nm1 = fmaxf(m1, sc1);
            float a0 = exp2f(m0 - nm0); float b0 = exp2f(sc0 - nm0);
            float a1 = exp2f(m1 - nm1); float b1 = exp2f(sc1 - nm1);
            l0 = l0 * a0 + b0; m0 = nm0;
            l1 = l1 * a1 + b1; m1 = nm1;
            acc_bf16x8(o0, a0, b0, va);
            acc_bf16x8(o1, a1, b1, va);
            p_cur = pn;
        }
        {
            float sc0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
            float sc1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
            float nm0 = fmaxf(m0, sc0); float nm1 = fmaxf(m1, sc1);
            float a0 = exp2f(m0 - nm0); float b0 = exp2f(sc0 - nm0);
            float a1 = exp2f(m1 - nm1); float b1 = exp2f(sc1 - nm1);
            l0 = l0 * a0 + b0; m0 = nm0;
            l1 = l1 * a1 + b1; m1 = nm1;
            acc_bf16x8(o0, a0, b0, va);
            acc_bf16x8(o1, a1, b1, va);
        }
    } else if (has0) {
        uint4 k1 = pre0 ? k0_pre : ld_cs_u4(k_base + off0);
        uint4 v1 = ld_cs_u4(v_base + off0);
        float s0 = warp_reduce_sum(dot_bf16x8(q0_v, k1)) * scale_log2e;
        float s1 = warp_reduce_sum(dot_bf16x8(q1_v, k1)) * scale_log2e;
        m0 = s0; l0 = 1.0f; m1 = s1; l1 = 1.0f;
        acc_bf16x8(o0, 0.0f, 1.0f, v1);
        acc_bf16x8(o1, 0.0f, 1.0f, v1);
    }

    // Verified 0/0 bit-exact parallel intra-CTA sm_o reduce + fence.acq_rel.gpu (eval-8dca48b81465):
    //   bs=1 (MODE=2, PDL_POS=0): -8.3/-15.8/-16.1 us/25L @ ctx=128/1024/2048
    //   bs=2,4 (MODE=1, PDL_POS=1): -17.9/-16.2/-17.7 us (bs=2), -21.4/-14.3/-15.4 us (bs=4)
    if constexpr (PDL_POS == 1) pdl_launch_dependents();
    float* dst0 = sm_o + (0 * NWARPS + warp_id) * 256 + lane * 8;
    float* dst1 = sm_o + (1 * NWARPS + warp_id) * 256 + lane * 8;
    *reinterpret_cast<float4*>(dst0)     = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(dst0 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
    *reinterpret_cast<float4*>(dst1)     = make_float4(o1[0], o1[1], o1[2], o1[3]);
    *reinterpret_cast<float4*>(dst1 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
    if (lane == 0) {
        sm_m[0 * NWARPS + warp_id] = m0;
        sm_l[0 * NWARPS + warp_id] = l0;
        sm_m[1 * NWARPS + warp_id] = m1;
        sm_l[1 * NWARPS + warp_id] = l1;
    }
    __syncthreads();
    if constexpr (PDL_POS == 0) pdl_launch_dependents();

    if constexpr (MODE == 1) {
        if (warp_id < 8) {
            const int g = warp_id >> 2;
            const int chunk = warp_id & 3;
            const int d_out = chunk * 64 + lane * 2;
            float mw = (lane < NWARPS) ? sm_m[g * NWARPS + lane] : NEG_INF_SENTINEL;
            float m_max = mw;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, mask));
            float ws = (lane < NWARPS && mw > NEG_INF_SENTINEL * 0.5f) ? exp2f(mw - m_max) : 0.0f;
            float l_sum = (ws > 0.0f) ? (sm_l[g * NWARPS + lane] * ws) : 0.0f;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) l_sum += __shfl_xor_sync(0xffffffff, l_sum, mask);
            float a0 = 0.0f, a1 = 0.0f;
            if (m_max > NEG_INF_SENTINEL * 0.5f) {
                const float* base_s = sm_o + (g * NWARPS) * 256 + d_out;
                #pragma unroll
                for (int w = 0; w < NWARPS; ++w) {
                    float sc = __shfl_sync(0xffffffff, ws, w);
                    if (sc > 0.0f) {
                        float2 v = *reinterpret_cast<const float2*>(base_s + w * 256);
                        a0 = fmaf(v.x, sc, a0);
                        a1 = fmaf(v.y, sc, a1);
                    }
                }
            }
            if (active_splits == 1) {
                float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                __nv_bfloat162 b = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
                *reinterpret_cast<uint32_t*>(Out + static_cast<int64_t>(seq_idx)*o_stride0 + static_cast<int64_t>(q_head0+g)*o_stride1 + d_out) = *reinterpret_cast<uint32_t*>(&b);
            } else {
                const int64_t ml_idx = ((static_cast<int64_t>(seq_idx) * (static_cast<int64_t>(gridDim.y) * 2) + (q_head0 + g)) * MAX_SPLITK_SPLITS) + split_idx;
                if (chunk == 0 && lane == 0) { segm_m[ml_idx] = m_max; segm_l[ml_idx] = l_sum; }
                *reinterpret_cast<float2*>(segm_o + ml_idx * 256 + d_out) = make_float2(a0, a1);
                asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
            }
        }
        if (active_splits == 1) return;
    } else {
        const int g = warp_id >> 3;
        const int chunk = warp_id & 7;
        const int d_out = chunk * 32 + lane;
        float mw = (lane < NWARPS) ? sm_m[g * NWARPS + lane] : NEG_INF_SENTINEL;
        float m_max = mw;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, mask));
        float ws = (lane < NWARPS && mw > NEG_INF_SENTINEL * 0.5f) ? exp2f(mw - m_max) : 0.0f;
        float l_sum = (ws > 0.0f) ? (sm_l[g * NWARPS + lane] * ws) : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) l_sum += __shfl_xor_sync(0xffffffff, l_sum, mask);
        float a0 = 0.0f;
        if (m_max > NEG_INF_SENTINEL * 0.5f) {
            const float* base_s = sm_o + (g * NWARPS) * 256 + d_out;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                float sc = __shfl_sync(0xffffffff, ws, w);
                if (sc > 0.0f) a0 = fmaf(base_s[w * 256], sc, a0);
            }
        }
        if (active_splits == 1) {
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            Out[static_cast<int64_t>(seq_idx)*o_stride0 + static_cast<int64_t>(q_head0+g)*o_stride1 + d_out] = __float2bfloat16_rn(a0 * inv_l);
            return;
        }
        const int64_t ml_idx = ((static_cast<int64_t>(seq_idx) * (static_cast<int64_t>(gridDim.y) * 2) + (q_head0 + g)) * MAX_SPLITK_SPLITS) + split_idx;
        if (chunk == 0 && lane == 0) { segm_m[ml_idx] = m_max; segm_l[ml_idx] = l_sum; }
        segm_o[ml_idx * 256 + d_out] = a0;
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    }
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        int prev = atomicAdd(&done_cnt[seq_idx * static_cast<int>(gridDim.y) + kv_head], 1);
        int last = (prev == active_splits - 1) ? 1 : 0;
        if (last) done_cnt[seq_idx * static_cast<int>(gridDim.y) + kv_head] = 0;
        s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (warp_id < 8) {
        const int g = warp_id >> 2;
        const int chunk = warp_id & 3;
        const int d_out = chunk * 64 + lane * 2;
        const int64_t ml_base = (static_cast<int64_t>(seq_idx) * (static_cast<int64_t>(gridDim.y) * 2) + (q_head0 + g)) * MAX_SPLITK_SPLITS;
        float ms = (lane < active_splits) ? ld_cg_f32(segm_m + ml_base + lane) : NEG_INF_SENTINEL;
        float gm = ms;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, mask));
        __nv_bfloat16* od = Out + static_cast<int64_t>(seq_idx) * o_stride0
                                + static_cast<int64_t>(q_head0 + g) * o_stride1 + d_out;
        if (gm <= NEG_INF_SENTINEL * 0.5f) { *reinterpret_cast<uint32_t*>(od) = 0u; return; }
        float ws = (lane < active_splits && ms > NEG_INF_SENTINEL * 0.5f) ? exp2f(ms - gm) : 0.0f;
        float ls = (ws > 0.0f) ? (ld_cg_f32(segm_l + ml_base + lane) * ws) : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, mask);
        if (ls <= 0.0f) { *reinterpret_cast<uint32_t*>(od) = 0u; return; }
        const float inv_l = 1.0f / ls;
        const float* src_base = segm_o + ml_base * 256 + d_out;
        float a0 = 0.0f, a1 = 0.0f;
        for (int s = 0; s < active_splits; ++s) {
            float w = __shfl_sync(0xffffffff, ws, s);
            if (w > 0.0f) {
                const float* sp = src_base + static_cast<int64_t>(s) * 256;
                float2 v;
                asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(sp));
                a0 = fmaf(v.x, w, a0);
                a1 = fmaf(v.y, w, a1);
            }
        }
        __nv_bfloat162 b = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
        *reinterpret_cast<uint32_t*>(od) = *reinterpret_cast<uint32_t*>(&b);
    }
}


// SM90a Hopper DSMEM parallel-push cluster-reduce sliding decode for bs=1,2:
// Eliminates global segm_o/m/l stores, fence.acq_rel.gpu, atomicAdd(done_cnt),
// and last-CTA ld.global.cg readback by pushing intra-CTA warp reductions directly
// into rank-0 SMEM via st.shared::cluster + hardware barrier.cluster.{arrive,wait}.aligned.
//   - bs=1: NWARPS=16, CLUSTER_Z=8 (portable cluster size <= 8, 64 CTAs, 2-bar compliant)
//   - bs=2: NWARPS=8,  CLUSTER_Z=16 (non-portable cluster attr enabled, 256 CTAs, 2-bar compliant)
__device__ __forceinline__ void dsmem_cluster_arrive() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void dsmem_cluster_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void st_dsmem_f32(float* local_smem_ptr, uint32_t peer_rank, float v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(local_smem_ptr));
    uint32_t paddr;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(paddr) : "r"(saddr), "r"(peer_rank));
    asm volatile("st.shared::cluster.f32 [%0], %1;\n" :: "r"(paddr), "f"(v) : "memory");
#endif
}

__device__ __forceinline__ void st_dsmem_f32x2(float* local_smem_ptr, uint32_t peer_rank, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(local_smem_ptr));
    uint32_t paddr;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(paddr) : "r"(saddr), "r"(peer_rank));
    asm volatile("st.shared::cluster.v2.f32 [%0], {%1,%2};\n" :: "r"(paddr), "f"(v0), "f"(v1) : "memory");
#endif
}

template <int BLK_SHIFT, bool INTERL_V, int NWARPS, int CLUSTER_Z>
__global__ void __launch_bounds__(32 * NWARPS, 1)
sliding_dsmem_gqa2_push_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    __nv_bfloat16* __restrict__ Out,
    int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t kv_stride0, int64_t kv_stride1, int64_t kv_stride2,
    int64_t bt_stride0,
    int window_left,
    float scale_log2e)
{
    constexpr int BLK_MASK = (1 << BLK_SHIFT) - 1;
    const int seq_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int q_head0 = kv_head * 2;

    extern __shared__ float sm_dyn[];
    float* sm_o = sm_dyn;                        // 2 * NWARPS * 256
    float* s_recv_o = sm_o + 2 * NWARPS * 256;   // 2 * CLUSTER_Z * 256
    __shared__ float sm_m[2 * NWARPS];
    __shared__ float sm_l[2 * NWARPS];
    __shared__ float s_recv_m[2 * CLUSTER_Z];
    __shared__ float s_recv_l[2 * CLUSTER_Z];

    const int seq_len = seq_lens[seq_idx];
    int start_pos = 0;
    if (window_left >= 0 && seq_len > 0) {
        int s = seq_len - 1 - window_left;
        if (s > 0) start_pos = s;
    }
    const int total_toks = (seq_len > start_pos) ? (seq_len - start_pos) : 0;
    const int tok_per = total_toks / CLUSTER_Z;
    const int tok_rem = total_toks - tok_per * CLUSTER_Z;
    const int my_toks = tok_per + (split_idx < tok_rem ? 1 : 0);
    const int my_start = start_pos + split_idx * tok_per + min(split_idx, tok_rem);
    const int my_end = my_start + my_toks;

    const int32_t* bt_row = block_table + seq_idx * bt_stride0;
    const int64_t head_lane_off = kv_head * kv_stride2 + lane * 8;

    const int pos0 = my_start + warp_id;
    const int pos1 = pos0 + NWARPS;
    const bool has0 = (pos0 < my_end);
    const bool has1 = (pos1 < my_end);
    const bool pre0 = has0 && (pos0 < seq_len - 1);
    const bool pre1 = has1 && (pos1 < seq_len - 1);
    int64_t off0 = 0, off1 = 0;
    uint4 k0_pre = {0, 0, 0, 0}, k1_pre = {0, 0, 0, 0};
    if (has0) {
        off0 = static_cast<int64_t>(bt_row[pos0 >> BLK_SHIFT]) * kv_stride0 + (pos0 & BLK_MASK) * kv_stride1;
        if (pre0) {
            const __nv_bfloat16* kp0 = K_cache + head_lane_off + off0;
            k0_pre = ld_cs_u4(kp0);
            prefetch_l1(INTERL_V ? (kp0 + 256) : (V_cache + head_lane_off + off0));
        }
    }
    if (has1) {
        off1 = static_cast<int64_t>(bt_row[pos1 >> BLK_SHIFT]) * kv_stride0 + (pos1 & BLK_MASK) * kv_stride1;
        if (pre1) {
            const __nv_bfloat16* kp1 = K_cache + head_lane_off + off1;
            k1_pre = ld_cs_u4(kp1);
            prefetch_l1(INTERL_V ? (kp1 + 256) : (V_cache + head_lane_off + off1));
        }
    }

    pdl_wait_3ptrs(Q, K_cache, V_cache);

    const __nv_bfloat16* k_base = K_cache + head_lane_off;
    const __nv_bfloat16* v_base = INTERL_V ? (k_base + 256) : (V_cache + head_lane_off);

    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m0 = NEG_INF_SENTINEL, l0 = 0.0f;
    float m1 = NEG_INF_SENTINEL, l1 = 0.0f;

    if (has1) {
        const uint4 q0_v = *reinterpret_cast<const uint4*>(
            Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0) * q_stride1 + lane * 8);
        const uint4 q1_v = *reinterpret_cast<const uint4*>(
            Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0 + 1) * q_stride1 + lane * 8);
        uint4 ka = pre0 ? k0_pre : ld_cs_u4(k_base + off0);
        uint4 va = ld_cs_u4(v_base + off0);
        uint4 kb = pre1 ? k1_pre : ld_cs_u4(k_base + off1);
        uint4 vb = ld_cs_u4(v_base + off1);
        int p_next = pos1 + NWARPS;
        if (p_next < my_end) {
            int64_t offn = static_cast<int64_t>(bt_row[p_next >> BLK_SHIFT]) * kv_stride0 + (p_next & BLK_MASK) * kv_stride1;
            prefetch_l1(k_base + offn);
            prefetch_l1(v_base + offn);
        }
        float s0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
        float s1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
        m0 = s0; l0 = 1.0f; m1 = s1; l1 = 1.0f;
        acc_bf16x8(o0, 0.0f, 1.0f, va);
        acc_bf16x8(o1, 0.0f, 1.0f, va);

        int p_cur = pos1;
        while (true) {
            ka = kb; va = vb;
            int pn = p_cur + NWARPS;
            if (pn >= my_end) break;
            int64_t offn = static_cast<int64_t>(bt_row[pn >> BLK_SHIFT]) * kv_stride0 + (pn & BLK_MASK) * kv_stride1;
            kb = ld_cs_u4(k_base + offn);
            vb = ld_cs_u4(v_base + offn);
            float sc0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
            float sc1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
            float nm0 = fmaxf(m0, sc0); float nm1 = fmaxf(m1, sc1);
            float a0 = exp2f(m0 - nm0); float b0 = exp2f(sc0 - nm0);
            float a1 = exp2f(m1 - nm1); float b1 = exp2f(sc1 - nm1);
            l0 = l0 * a0 + b0; m0 = nm0;
            l1 = l1 * a1 + b1; m1 = nm1;
            acc_bf16x8(o0, a0, b0, va);
            acc_bf16x8(o1, a1, b1, va);
            p_cur = pn;
        }
        float sc0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
        float sc1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
        float nm0 = fmaxf(m0, sc0); float nm1 = fmaxf(m1, sc1);
        float a0 = exp2f(m0 - nm0); float b0 = exp2f(sc0 - nm0);
        float a1 = exp2f(m1 - nm1); float b1 = exp2f(sc1 - nm1);
        l0 = l0 * a0 + b0; m0 = nm0;
        l1 = l1 * a1 + b1; m1 = nm1;
        acc_bf16x8(o0, a0, b0, va);
        acc_bf16x8(o1, a1, b1, va);
    } else if (has0) {
        const uint4 q0_v = *reinterpret_cast<const uint4*>(
            Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0) * q_stride1 + lane * 8);
        const uint4 q1_v = *reinterpret_cast<const uint4*>(
            Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0 + 1) * q_stride1 + lane * 8);
        uint4 k1 = pre0 ? k0_pre : ld_cs_u4(k_base + off0);
        uint4 v1 = ld_cs_u4(v_base + off0);
        float s0 = warp_reduce_sum(dot_bf16x8(q0_v, k1)) * scale_log2e;
        float s1 = warp_reduce_sum(dot_bf16x8(q1_v, k1)) * scale_log2e;
        m0 = s0; l0 = 1.0f; m1 = s1; l1 = 1.0f;
        acc_bf16x8(o0, 0.0f, 1.0f, v1);
        acc_bf16x8(o1, 0.0f, 1.0f, v1);
    }

    pdl_launch_dependents();
    float* dst0 = sm_o + (0 * NWARPS + warp_id) * 256 + lane * 8;
    float* dst1 = sm_o + (1 * NWARPS + warp_id) * 256 + lane * 8;
    *reinterpret_cast<float4*>(dst0)     = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(dst0 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
    *reinterpret_cast<float4*>(dst1)     = make_float4(o1[0], o1[1], o1[2], o1[3]);
    *reinterpret_cast<float4*>(dst1 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
    if (lane == 0) {
        sm_m[0 * NWARPS + warp_id] = m0;
        sm_l[0 * NWARPS + warp_id] = l0;
        sm_m[1 * NWARPS + warp_id] = m1;
        sm_l[1 * NWARPS + warp_id] = l1;
    }
    __syncthreads();

    if constexpr (NWARPS >= 16) {
        const int g = warp_id >> 3;
        const int chunk = warp_id & 7;
        const int d_out = chunk * 32 + lane;
        float mw = (lane < NWARPS) ? sm_m[g * NWARPS + lane] : NEG_INF_SENTINEL;
        float m_max = mw;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, m));
        float ws = (lane < NWARPS && mw > NEG_INF_SENTINEL * 0.5f) ? exp2f(mw - m_max) : 0.0f;
        float l_sum = (ws > 0.0f) ? (sm_l[g * NWARPS + lane] * ws) : 0.0f;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) l_sum += __shfl_xor_sync(0xffffffff, l_sum, m);
        float a0 = 0.0f;
        if (m_max > NEG_INF_SENTINEL * 0.5f) {
            const float* base_s = sm_o + (g * NWARPS) * 256 + d_out;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                float sc = __shfl_sync(0xffffffff, ws, w);
                if (sc > 0.0f) a0 = fmaf(base_s[w * 256], sc, a0);
            }
        }
        float* ro = s_recv_o + (g * CLUSTER_Z + split_idx) * 256 + d_out;
        if (split_idx == 0) {
            if (chunk == 0 && lane == 0) { s_recv_m[g * CLUSTER_Z] = m_max; s_recv_l[g * CLUSTER_Z] = l_sum; }
            *ro = a0;
        } else {
            if (chunk == 0 && lane == 0) {
                st_dsmem_f32(&s_recv_m[g * CLUSTER_Z + split_idx], 0u, m_max);
                st_dsmem_f32(&s_recv_l[g * CLUSTER_Z + split_idx], 0u, l_sum);
            }
            st_dsmem_f32(ro, 0u, a0);
        }
    } else {
        const int g = warp_id >> 2;
        const int chunk = warp_id & 3;
        const int d_out = chunk * 64 + lane * 2;
        float mw = (lane < NWARPS) ? sm_m[g * NWARPS + lane] : NEG_INF_SENTINEL;
        float m_max = mw;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, m));
        float ws = (lane < NWARPS && mw > NEG_INF_SENTINEL * 0.5f) ? exp2f(mw - m_max) : 0.0f;
        float l_sum = (ws > 0.0f) ? (sm_l[g * NWARPS + lane] * ws) : 0.0f;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) l_sum += __shfl_xor_sync(0xffffffff, l_sum, m);
        float a0 = 0.0f, a1 = 0.0f;
        if (m_max > NEG_INF_SENTINEL * 0.5f) {
            const float* base_s = sm_o + (g * NWARPS) * 256 + d_out;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                float sc = __shfl_sync(0xffffffff, ws, w);
                if (sc > 0.0f) {
                    float2 v = *reinterpret_cast<const float2*>(base_s + w * 256);
                    a0 = fmaf(v.x, sc, a0);
                    a1 = fmaf(v.y, sc, a1);
                }
            }
        }
        float* ro = s_recv_o + (g * CLUSTER_Z + split_idx) * 256 + d_out;
        if (split_idx == 0) {
            if (chunk == 0 && lane == 0) { s_recv_m[g * CLUSTER_Z] = m_max; s_recv_l[g * CLUSTER_Z] = l_sum; }
            *reinterpret_cast<float2*>(ro) = make_float2(a0, a1);
        } else {
            if (chunk == 0 && lane == 0) {
                st_dsmem_f32(&s_recv_m[g * CLUSTER_Z + split_idx], 0u, m_max);
                st_dsmem_f32(&s_recv_l[g * CLUSTER_Z + split_idx], 0u, l_sum);
            }
            st_dsmem_f32x2(ro, 0u, a0, a1);
        }
    }

    dsmem_cluster_arrive();
    dsmem_cluster_wait();

    if (split_idx == 0) {
        if constexpr (NWARPS >= 16) {
            const int g = warp_id >> 3;
            const int chunk = warp_id & 7;
            const int d_out = chunk * 32 + lane;
            float ms = (lane < CLUSTER_Z) ? s_recv_m[g * CLUSTER_Z + lane] : NEG_INF_SENTINEL;
            float gm = ms;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, m));
            __nv_bfloat16* od = Out + static_cast<int64_t>(seq_idx) * o_stride0
                                    + static_cast<int64_t>(q_head0 + g) * o_stride1 + d_out;
            if (gm <= NEG_INF_SENTINEL * 0.5f) {
                *od = __float2bfloat16_rn(0.0f);
            } else {
                float ws = (lane < CLUSTER_Z && ms > NEG_INF_SENTINEL * 0.5f) ? exp2f(ms - gm) : 0.0f;
                float ls = (ws > 0.0f) ? (s_recv_l[g * CLUSTER_Z + lane] * ws) : 0.0f;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, m);
                if (ls <= 0.0f) {
                    *od = __float2bfloat16_rn(0.0f);
                } else {
                    const float inv_l = 1.0f / ls;
                    float acc = 0.0f;
                    const float* base_r = s_recv_o + (g * CLUSTER_Z) * 256 + d_out;
                    #pragma unroll
                    for (int s = 0; s < CLUSTER_Z; ++s) {
                        float w = __shfl_sync(0xffffffff, ws, s);
                        if (w > 0.0f) acc = fmaf(base_r[s * 256], w, acc);
                    }
                    *od = __float2bfloat16_rn(acc * inv_l);
                }
            }
        } else {
            const int g = warp_id >> 2;
            const int chunk = warp_id & 3;
            const int d_out = chunk * 64 + lane * 2;
            float ms = (lane < CLUSTER_Z) ? s_recv_m[g * CLUSTER_Z + lane] : NEG_INF_SENTINEL;
            float gm = ms;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, m));
            __nv_bfloat16* od = Out + static_cast<int64_t>(seq_idx) * o_stride0
                                    + static_cast<int64_t>(q_head0 + g) * o_stride1 + d_out;
            if (gm <= NEG_INF_SENTINEL * 0.5f) {
                *reinterpret_cast<uint32_t*>(od) = 0u;
            } else {
                float ws = (lane < CLUSTER_Z && ms > NEG_INF_SENTINEL * 0.5f) ? exp2f(ms - gm) : 0.0f;
                float ls = (ws > 0.0f) ? (s_recv_l[g * CLUSTER_Z + lane] * ws) : 0.0f;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, m);
                if (ls <= 0.0f) {
                    *reinterpret_cast<uint32_t*>(od) = 0u;
                } else {
                    const float inv_l = 1.0f / ls;
                    float a0 = 0.0f, a1 = 0.0f;
                    const float* base_r = s_recv_o + (g * CLUSTER_Z) * 256 + d_out;
                    #pragma unroll
                    for (int s = 0; s < CLUSTER_Z; ++s) {
                        float w = __shfl_sync(0xffffffff, ws, s);
                        if (w > 0.0f) {
                            float2 v = *reinterpret_cast<const float2*>(base_r + s * 256);
                            a0 = fmaf(v.x, w, a0);
                            a1 = fmaf(v.y, w, a1);
                        }
                    }
                    __nv_bfloat162 b = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
                    *reinterpret_cast<uint32_t*>(od) = *reinterpret_cast<uint32_t*>(&b);
                }
            }
        }
    }
}

template <int BLK_SHIFT, bool INTERL_V, int NWARPS, int CLUSTER_Z>
static inline void launch_sliding_dsmem_push(
    int bs,
    const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V,
    const torch::Tensor& bt, const torch::Tensor& seq_lens, torch::Tensor& Out,
    int64_t win_left, double scale)
{
    auto k = sliding_dsmem_gqa2_push_kernel<BLK_SHIFT, INTERL_V, NWARPS, CLUSTER_Z>;
    constexpr size_t smem = static_cast<size_t>(2 * (NWARPS + CLUSTER_Z) * 256) * sizeof(float);
    static bool attr_init = false;
    if (!attr_init) {
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        if constexpr (CLUSTER_Z > 8) {
            cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        }
        attr_init = true;
    }
    cudaLaunchConfig_t cfg = {};
    const int nkv_d = static_cast<int>(K.size(2));
    cfg.gridDim = dim3(bs, nkv_d, CLUSTER_Z);
    cfg.blockDim = dim3(32, NWARPS);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    attrs[1].id = cudaLaunchAttributeClusterDimension;
    attrs[1].val.clusterDim.x = 1u;
    attrs[1].val.clusterDim.y = 1u;
    attrs[1].val.clusterDim.z = static_cast<unsigned>(CLUSTER_Z);
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    cudaLaunchKernelEx(
        &cfg, k,
        reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()),
        bt.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
        Q.stride(0), Q.stride(1),
        Out.stride(0), Out.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        bt.stride(0),
        static_cast<int>(win_left),
        static_cast<float>(scale) * LOG2E_F);
}

static inline bool dsmem_enabled() {
    static const bool en = []() {
        const char* v = std::getenv("VLLM_GEMMA4_DISABLE_SLIDING_DSMEM");
        return !(v != nullptr && v[0] == '1');
    }();
    return en;
}


// Rank-sharded 8-warp DSMEM push sliding decode (blk_sz=16, interleaved V, exact exp2f, 0 stack/spill):
// Eliminates the (CLUSTER_Z-1)->1 rank-0 DSMEM ingress funnel by distributing the 512 output floats
// evenly across ranks [0, SHARD) (SHARD in {2, 4}, RECV_STRIDE = 512 / SHARD floats/split).
// Preserves exact s=0..CLUSTER_Z-1 FMA reduction order -> 0-ULP torch.equal vs rank-0 push for same CLUSTER_Z.
// WIDE_RED=true uses RECV_STRIDE/32 warps (1 float/lane) to eliminate 2-way float2 SMEM bank conflicts.
template <int CLUSTER_Z, int SHARD, int MIN_BLKS, bool WIDE_RED>
__global__ void __launch_bounds__(256, MIN_BLKS)
sliding_dsmem_gqa2_sharded_8w_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    __nv_bfloat16* __restrict__ Out,
    int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t kv_stride0, int64_t kv_stride1, int64_t kv_stride2,
    int64_t bt_stride0,
    int window_left,
    float scale_log2e)
{
    constexpr int NWARPS = 8;
    constexpr int BLK_SHIFT = 4;
    constexpr int BLK_MASK = 15;
    constexpr int WARPS_PER_RANK = NWARPS / SHARD;
    constexpr int RECV_STRIDE = 512 / SHARD;
    static_assert(SHARD >= 2 && SHARD <= CLUSTER_Z && (NWARPS % SHARD) == 0);

    const int seq_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int q_head0 = kv_head * 2;

    extern __shared__ float sm_dyn[];
    float* sm_o = sm_dyn;                      // 2 * 8 * 256 = 4096 floats (16 KB)
    float* s_recv_o = sm_o + 4096;             // CLUSTER_Z * RECV_STRIDE floats (2..8 KB)
    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float s_recv_m[CLUSTER_Z];
    __shared__ float s_recv_l[CLUSTER_Z];

    const int seq_len = seq_lens[seq_idx];
    int start_pos = 0;
    if (window_left >= 0 && seq_len > 0) {
        int s = seq_len - 1 - window_left;
        if (s > 0) start_pos = s;
    }
    const int total_toks = (seq_len > start_pos) ? (seq_len - start_pos) : 0;
    const int tok_per = total_toks / CLUSTER_Z;
    const int tok_rem = total_toks - tok_per * CLUSTER_Z;
    const int my_toks = tok_per + (split_idx < tok_rem ? 1 : 0);
    const int my_start = start_pos + split_idx * tok_per + min(split_idx, tok_rem);
    const int my_end = my_start + my_toks;

    const int32_t* bt_row = block_table + seq_idx * bt_stride0;
    const int64_t head_lane_off = kv_head * kv_stride2 + lane * 8;

    const int pos0 = my_start + warp_id;
    const int pos1 = pos0 + NWARPS;
    const bool has0 = (pos0 < my_end);
    const bool has1 = (pos1 < my_end);
    const bool pre0 = has0 && (pos0 < seq_len - 1);
    const bool pre1 = has1 && (pos1 < seq_len - 1);
    int64_t off0 = 0, off1 = 0;
    uint4 k0_pre = {0, 0, 0, 0}, k1_pre = {0, 0, 0, 0};
    if (has0) {
        off0 = static_cast<int64_t>(bt_row[pos0 >> BLK_SHIFT]) * kv_stride0 + (pos0 & BLK_MASK) * kv_stride1;
        if (pre0) {
            const __nv_bfloat16* kp0 = K_cache + head_lane_off + off0;
            k0_pre = ld_cs_u4(kp0);
            prefetch_l1(kp0 + 256);
        }
    }
    if (has1) {
        off1 = static_cast<int64_t>(bt_row[pos1 >> BLK_SHIFT]) * kv_stride0 + (pos1 & BLK_MASK) * kv_stride1;
        if (pre1) {
            const __nv_bfloat16* kp1 = K_cache + head_lane_off + off1;
            k1_pre = ld_cs_u4(kp1);
            prefetch_l1(kp1 + 256);
        }
    }

    pdl_wait_3ptrs(Q, K_cache, V_cache);

    const __nv_bfloat16* k_base = K_cache + head_lane_off;
    const __nv_bfloat16* v_base = k_base + 256;

    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m0 = NEG_INF_SENTINEL, l0 = 0.0f;
    float m1 = NEG_INF_SENTINEL, l1 = 0.0f;

    if (has1) {
        const uint4 q0_v = *reinterpret_cast<const uint4*>(
            Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0) * q_stride1 + lane * 8);
        const uint4 q1_v = *reinterpret_cast<const uint4*>(
            Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0 + 1) * q_stride1 + lane * 8);
        uint4 ka = pre0 ? k0_pre : ld_cs_u4(k_base + off0);
        uint4 va = ld_cs_u4(v_base + off0);
        uint4 kb = pre1 ? k1_pre : ld_cs_u4(k_base + off1);
        uint4 vb = ld_cs_u4(v_base + off1);
        int p_next = pos1 + NWARPS;
        if (p_next < my_end) {
            int64_t offn = static_cast<int64_t>(bt_row[p_next >> BLK_SHIFT]) * kv_stride0 + (p_next & BLK_MASK) * kv_stride1;
            prefetch_l1(k_base + offn);
            prefetch_l1(v_base + offn);
        }
        float s0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
        float s1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
        m0 = s0; l0 = 1.0f; m1 = s1; l1 = 1.0f;
        acc_bf16x8(o0, 0.0f, 1.0f, va);
        acc_bf16x8(o1, 0.0f, 1.0f, va);

        int p_cur = pos1;
        while (true) {
            ka = kb; va = vb;
            int pn = p_cur + NWARPS;
            if (pn >= my_end) break;
            int64_t offn = static_cast<int64_t>(bt_row[pn >> BLK_SHIFT]) * kv_stride0 + (pn & BLK_MASK) * kv_stride1;
            kb = ld_cs_u4(k_base + offn);
            vb = ld_cs_u4(v_base + offn);
            float sc0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
            float sc1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
            float nm0 = fmaxf(m0, sc0); float nm1 = fmaxf(m1, sc1);
            float a0 = exp2f(m0 - nm0); float b0 = exp2f(sc0 - nm0);
            float a1 = exp2f(m1 - nm1); float b1 = exp2f(sc1 - nm1);
            l0 = l0 * a0 + b0; m0 = nm0;
            l1 = l1 * a1 + b1; m1 = nm1;
            acc_bf16x8(o0, a0, b0, va);
            acc_bf16x8(o1, a1, b1, va);
            p_cur = pn;
        }
        float sc0 = warp_reduce_sum(dot_bf16x8(q0_v, ka)) * scale_log2e;
        float sc1 = warp_reduce_sum(dot_bf16x8(q1_v, ka)) * scale_log2e;
        float nm0 = fmaxf(m0, sc0); float nm1 = fmaxf(m1, sc1);
        float a0 = exp2f(m0 - nm0); float b0 = exp2f(sc0 - nm0);
        float a1 = exp2f(m1 - nm1); float b1 = exp2f(sc1 - nm1);
        l0 = l0 * a0 + b0; m0 = nm0;
        l1 = l1 * a1 + b1; m1 = nm1;
        acc_bf16x8(o0, a0, b0, va);
        acc_bf16x8(o1, a1, b1, va);
    } else if (has0) {
        const uint4 q0_v = *reinterpret_cast<const uint4*>(
            Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0) * q_stride1 + lane * 8);
        const uint4 q1_v = *reinterpret_cast<const uint4*>(
            Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0 + 1) * q_stride1 + lane * 8);
        uint4 k1 = pre0 ? k0_pre : ld_cs_u4(k_base + off0);
        uint4 v1 = ld_cs_u4(v_base + off0);
        float s0 = warp_reduce_sum(dot_bf16x8(q0_v, k1)) * scale_log2e;
        float s1 = warp_reduce_sum(dot_bf16x8(q1_v, k1)) * scale_log2e;
        m0 = s0; l0 = 1.0f; m1 = s1; l1 = 1.0f;
        acc_bf16x8(o0, 0.0f, 1.0f, v1);
        acc_bf16x8(o1, 0.0f, 1.0f, v1);
    }

    pdl_launch_dependents();
    float* dst0 = sm_o + warp_id * 256 + lane * 8;
    float* dst1 = sm_o + (8 + warp_id) * 256 + lane * 8;
    *reinterpret_cast<float4*>(dst0)     = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(dst0 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
    *reinterpret_cast<float4*>(dst1)     = make_float4(o1[0], o1[1], o1[2], o1[3]);
    *reinterpret_cast<float4*>(dst1 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
    if (lane == 0) {
        sm_m[warp_id] = m0;
        sm_l[warp_id] = l0;
        sm_m[8 + warp_id] = m1;
        sm_l[8 + warp_id] = l1;
    }
    __syncthreads();

    const int g = warp_id >> 2;
    const int chunk = warp_id & 3;
    const int d_out = chunk * 64 + lane * 2;
    float mw = (lane < 8) ? sm_m[g * 8 + lane] : NEG_INF_SENTINEL;
    float m_max = mw;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, m));
    float ws = (lane < 8 && mw > NEG_INF_SENTINEL * 0.5f) ? exp2f(mw - m_max) : 0.0f;
    float l_sum = (ws > 0.0f) ? (sm_l[g * 8 + lane] * ws) : 0.0f;
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) l_sum += __shfl_xor_sync(0xffffffff, l_sum, m);
    float a0 = 0.0f, a1 = 0.0f;
    if (m_max > NEG_INF_SENTINEL * 0.5f) {
        const float* base_s = sm_o + (g * 8) * 256 + d_out;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = __shfl_sync(0xffffffff, ws, w);
            if (sc > 0.0f) {
                float2 v = *reinterpret_cast<const float2*>(base_s + w * 256);
                a0 = fmaf(v.x, sc, a0);
                a1 = fmaf(v.y, sc, a1);
            }
        }
    }

    const int dst_rank = warp_id / WARPS_PER_RANK;
    const int local_w = warp_id - dst_rank * WARPS_PER_RANK;
    float* ro = s_recv_o + split_idx * RECV_STRIDE + local_w * 64 + lane * 2;
    const bool send_ml = (local_w == 0 && lane == 0);
    if (split_idx == dst_rank) {
        if (send_ml) { s_recv_m[split_idx] = m_max; s_recv_l[split_idx] = l_sum; }
        *reinterpret_cast<float2*>(ro) = make_float2(a0, a1);
    } else {
        if (send_ml) {
            st_dsmem_f32(&s_recv_m[split_idx], static_cast<uint32_t>(dst_rank), m_max);
            st_dsmem_f32(&s_recv_l[split_idx], static_cast<uint32_t>(dst_rank), l_sum);
        }
        st_dsmem_f32x2(ro, static_cast<uint32_t>(dst_rank), a0, a1);
    }

    dsmem_cluster_arrive();
    dsmem_cluster_wait();

    if (split_idx < SHARD) {
        if constexpr (WIDE_RED) {
            constexpr int RED_WARPS = RECV_STRIDE / 32;
            if (warp_id < RED_WARPS) {
                const int rg = split_idx / (SHARD / 2);
                const int rank_in_g = split_idx - rg * (SHARD / 2);
                const int d_elem = rank_in_g * RECV_STRIDE + warp_id * 32 + lane;
                float ms = (lane < CLUSTER_Z) ? s_recv_m[lane] : NEG_INF_SENTINEL;
                float gm = ms;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, m));
                __nv_bfloat16* od = Out + static_cast<int64_t>(seq_idx) * o_stride0
                                        + static_cast<int64_t>(q_head0 + rg) * o_stride1 + d_elem;
                if (gm <= NEG_INF_SENTINEL * 0.5f) {
                    *od = __float2bfloat16_rn(0.0f);
                } else {
                    float rws = (lane < CLUSTER_Z && ms > NEG_INF_SENTINEL * 0.5f) ? exp2f(ms - gm) : 0.0f;
                    float ls = (rws > 0.0f) ? (s_recv_l[lane] * rws) : 0.0f;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, m);
                    if (ls <= 0.0f) {
                        *od = __float2bfloat16_rn(0.0f);
                    } else {
                        const float inv_l = 1.0f / ls;
                        float acc = 0.0f;
                        const float* base_r = s_recv_o + warp_id * 32 + lane;
                        #pragma unroll
                        for (int s = 0; s < CLUSTER_Z; ++s) {
                            float w = __shfl_sync(0xffffffff, rws, s);
                            if (w > 0.0f) acc = fmaf(base_r[s * RECV_STRIDE], w, acc);
                        }
                        *od = __float2bfloat16_rn(acc * inv_l);
                    }
                }
            }
        } else {
            if (warp_id < WARPS_PER_RANK) {
                const int orig_w = split_idx * WARPS_PER_RANK + warp_id;
                const int rg = orig_w >> 2;
                const int rchunk = orig_w & 3;
                const int rd_out = rchunk * 64 + lane * 2;
                float ms = (lane < CLUSTER_Z) ? s_recv_m[lane] : NEG_INF_SENTINEL;
                float gm = ms;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, m));
                __nv_bfloat16* od = Out + static_cast<int64_t>(seq_idx) * o_stride0
                                        + static_cast<int64_t>(q_head0 + rg) * o_stride1 + rd_out;
                if (gm <= NEG_INF_SENTINEL * 0.5f) {
                    *reinterpret_cast<uint32_t*>(od) = 0u;
                } else {
                    float rws = (lane < CLUSTER_Z && ms > NEG_INF_SENTINEL * 0.5f) ? exp2f(ms - gm) : 0.0f;
                    float ls = (rws > 0.0f) ? (s_recv_l[lane] * rws) : 0.0f;
                    #pragma unroll
                    for (int m = 16; m > 0; m >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, m);
                    if (ls <= 0.0f) {
                        *reinterpret_cast<uint32_t*>(od) = 0u;
                    } else {
                        const float inv_l = 1.0f / ls;
                        float ra0 = 0.0f, ra1 = 0.0f;
                        const float* base_r = s_recv_o + warp_id * 64 + lane * 2;
                        #pragma unroll
                        for (int s = 0; s < CLUSTER_Z; ++s) {
                            float w = __shfl_sync(0xffffffff, rws, s);
                            if (w > 0.0f) {
                                float2 v = *reinterpret_cast<const float2*>(base_r + s * RECV_STRIDE);
                                ra0 = fmaf(v.x, w, ra0);
                                ra1 = fmaf(v.y, w, ra1);
                            }
                        }
                        __nv_bfloat162 b = __floats2bfloat162_rn(ra0 * inv_l, ra1 * inv_l);
                        *reinterpret_cast<uint32_t*>(od) = *reinterpret_cast<uint32_t*>(&b);
                    }
                }
            }
        }
    }
}

template <int CLUSTER_Z, int SHARD, int MIN_BLKS, bool WIDE_RED>
static inline void launch_sliding_dsmem_sharded(
    int bs,
    const torch::Tensor& Q, const torch::Tensor& K, const torch::Tensor& V,
    const torch::Tensor& bt, const torch::Tensor& seq_lens, torch::Tensor& Out,
    int64_t win_left, double scale)
{
    auto k = sliding_dsmem_gqa2_sharded_8w_kernel<CLUSTER_Z, SHARD, MIN_BLKS, WIDE_RED>;
    constexpr size_t smem = static_cast<size_t>(4096 + CLUSTER_Z * (512 / SHARD)) * sizeof(float);
    cudaLaunchConfig_t cfg = {};
    const int nkv_d = static_cast<int>(K.size(2));
    cfg.gridDim = dim3(bs, nkv_d, CLUSTER_Z);
    cfg.blockDim = dim3(32, 8);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    attrs[1].id = cudaLaunchAttributeClusterDimension;
    attrs[1].val.clusterDim.x = 1u;
    attrs[1].val.clusterDim.y = 1u;
    attrs[1].val.clusterDim.z = static_cast<unsigned>(CLUSTER_Z);
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    cudaLaunchKernelEx(
        &cfg, k,
        reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()),
        bt.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
        Q.stride(0), Q.stride(1),
        Out.stride(0), Out.stride(1),
        K.stride(0), K.stride(1), K.stride(2),
        bt.stride(0),
        static_cast<int>(win_left),
        static_cast<float>(scale) * LOG2E_F);
}

static inline bool dsmem_shard_enabled() {
    static const bool en = []() {
        const char* v = std::getenv("VLLM_GEMMA4_SLIDING_SHARD_DSMEM");
        return !(v != nullptr && v[0] == '0');
    }();
    return en;
}

void init_sliding_dsmem_attrs() {
    constexpr size_t smem_8w16 = static_cast<size_t>(2 * (8 + 16) * 256) * sizeof(float);
    auto k = sliding_dsmem_gqa2_push_kernel<4, true, 8, 16>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_8w16));
    cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);

    auto ks1 = sliding_dsmem_gqa2_sharded_8w_kernel<16, 4, 1, true>;
    cudaFuncSetAttribute(ks1, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>((4096 + 16 * 128) * sizeof(float)));
    cudaFuncSetAttribute(ks1, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);

    auto ks2 = sliding_dsmem_gqa2_sharded_8w_kernel<8, 2, 1, false>;
    cudaFuncSetAttribute(ks2, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>((4096 + 8 * 256) * sizeof(float)));

    auto ks5 = sliding_dsmem_gqa2_sharded_8w_kernel<4, 4, 1, true>;
    cudaFuncSetAttribute(ks5, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>((4096 + 4 * 128) * sizeof(float)));

    auto ks9 = sliding_dsmem_gqa2_sharded_8w_kernel<2, 2, 2, false>;
    cudaFuncSetAttribute(ks9, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>((4096 + 2 * 256) * sizeof(float)));
}

// High-occupancy 1-kernel split-K BS=32 sliding decode (NWARPS=16, MIN_BLKS=2, REG:64, STACK:0):
//   - Keeps sm_q in SMEM so 2 CTAs/SM (32 warps/SM) co-reside on H100 (2x MLP vs 82-reg r8w!)
//   - Exact exp2f + ld.global.cg inter-CTA coherence + pre-multiplied s_bt_off[64] + L1::evict_first
template <int BLK_SHIFT, bool INTERL_V>
__global__ void __launch_bounds__(512, 2)
sliding_splitk_1kern_w16x2_bs_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_cache,
    const __nv_bfloat16* __restrict__ V_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ segm_o,
    float* __restrict__ segm_m,
    float* __restrict__ segm_l,
    int32_t* __restrict__ done_cnt,
    int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t kv_stride0, int64_t kv_stride1, int64_t kv_stride2,
    int64_t bt_stride0,
    int window_left,
    int num_splits,
    float scale_log2e)
{
    constexpr int NWARPS = 16;
    constexpr int BLK_MASK = (1 << BLK_SHIFT) - 1;
    extern __shared__ float smem[];
    float* sm_o = smem;
    float* sm_m = sm_o + 2 * NWARPS * 256;
    float* sm_l = sm_m + 2 * NWARPS;
    __shared__ uint4 sm_q[2][32];
    __shared__ int64_t s_bt_off[128];
    __shared__ int s_is_last;

    const int seq_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int lane = threadIdx.x;
    const int warp_id = threadIdx.y;
    const int tid = warp_id * 32 + lane;
    const int q_head0 = kv_head * 2;
    const int seq_len = seq_lens[seq_idx];

    int start_pos = 0;
    if (window_left >= 0 && seq_len > 0) {
        int s = seq_len - 1 - window_left;
        if (s > 0) start_pos = s;
    }
    const int total_toks = (seq_len > start_pos) ? (seq_len - start_pos) : 0;
    if (total_toks <= 0) {
        if (split_idx == 0) {
            pdl_launch_dependents();
            if (warp_id < 2) {
                __nv_bfloat16* od = Out + static_cast<int64_t>(seq_idx) * o_stride0
                                        + static_cast<int64_t>(q_head0 + warp_id) * o_stride1 + lane * 8;
                *reinterpret_cast<uint4*>(od) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }
    const int active_splits = min(num_splits, total_toks);
    if (split_idx >= active_splits) return;

    const int tok_per = total_toks / num_splits;
    const int tok_rem = total_toks - tok_per * num_splits;
    const int my_toks = tok_per + (split_idx < tok_rem ? 1 : 0);
    const int my_start = start_pos + split_idx * tok_per + min(split_idx, tok_rem);
    const int my_end = my_start + my_toks;

    const int32_t* bt_row = block_table + static_cast<int64_t>(seq_idx) * bt_stride0;
    const int64_t head_lane_off = static_cast<int64_t>(kv_head) * kv_stride2 + lane * 8;
    const int base_blk = my_start >> BLK_SHIFT;
    const int num_pages = ((my_end - 1) >> BLK_SHIFT) - base_blk + 1;
    if (tid < num_pages && tid < 128) {
        s_bt_off[tid] = static_cast<int64_t>(bt_row[base_blk + tid]) * kv_stride0;
    }

    const int pos0 = my_start + warp_id;
    const int pos1 = pos0 + NWARPS;
    if (pos0 < my_end && pos0 < seq_len - 1) {
        const int64_t o0 = static_cast<int64_t>(bt_row[pos0 >> BLK_SHIFT]) * kv_stride0 + (pos0 & BLK_MASK) * kv_stride1;
        prefetch_l1(K_cache + head_lane_off + o0);
        if constexpr (!INTERL_V) prefetch_l1(V_cache + head_lane_off + o0); else prefetch_l1(K_cache + head_lane_off + o0 + 256);
    }
    if (pos1 < my_end && pos1 < seq_len - 1) {
        const int64_t o1 = static_cast<int64_t>(bt_row[pos1 >> BLK_SHIFT]) * kv_stride0 + (pos1 & BLK_MASK) * kv_stride1;
        prefetch_l1(K_cache + head_lane_off + o1);
        if constexpr (!INTERL_V) prefetch_l1(V_cache + head_lane_off + o1); else prefetch_l1(K_cache + head_lane_off + o1 + 256);
    }

    pdl_wait_3ptrs(Q, K_cache, V_cache);
    if (warp_id == 0) {
        sm_q[0][lane] = ld_ca_u4(Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0) * q_stride1 + lane * 8);
        sm_q[1][lane] = ld_ca_u4(Q + static_cast<int64_t>(seq_idx) * q_stride0 + static_cast<int64_t>(q_head0 + 1) * q_stride1 + lane * 8);
    }
    __syncthreads();

    const int64_t slot_off_const = (BLK_SHIFT == 4) ? (static_cast<int64_t>(pos0 & BLK_MASK) * kv_stride1) : 0;
    const __nv_bfloat16* k_base = K_cache + head_lane_off + slot_off_const;
    const __nv_bfloat16* v_base = INTERL_V ? (k_base + 256) : (V_cache + head_lane_off + slot_off_const);
    float o0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float o1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m0 = NEG_INF_SENTINEL, l0 = 0.0f;
    float m1 = NEG_INF_SENTINEL, l1 = 0.0f;

    if (pos0 < my_end) {
        int pidx = (pos0 >> BLK_SHIFT) - base_blk;
        const int64_t off_a = (BLK_SHIFT == 4) ? s_bt_off[pidx] : (s_bt_off[pidx] + (pos0 & BLK_MASK) * kv_stride1);
        uint4 ka = ld_ev1_u4(k_base + off_a);
        uint4 va = ld_ev1_u4(INTERL_V ? (k_base + off_a + 256) : (v_base + off_a));
        int pn = pos1;
        while (pn < my_end) {
            int64_t off_b;
            if constexpr (BLK_SHIFT == 4) {
                ++pidx;
                off_b = s_bt_off[pidx];
            } else {
                off_b = s_bt_off[(pn >> BLK_SHIFT) - base_blk] + (pn & BLK_MASK) * kv_stride1;
            }
            uint4 kb = ld_ev1_u4(k_base + off_b);
            uint4 vb = ld_ev1_u4(INTERL_V ? (k_base + off_b + 256) : (v_base + off_b));
            float sc0 = warp_reduce_sum(dot_bf16x8(sm_q[0][lane], ka)) * scale_log2e;
            float sc1 = warp_reduce_sum(dot_bf16x8(sm_q[1][lane], ka)) * scale_log2e;
            float nm0 = fmaxf(m0, sc0);
            float nm1 = fmaxf(m1, sc1);
            float a0 = (m0 > NEG_INF_SENTINEL * 0.5f) ? exp2f(m0 - nm0) : 0.0f;
            float b0 = exp2f(sc0 - nm0);
            float a1 = (m1 > NEG_INF_SENTINEL * 0.5f) ? exp2f(m1 - nm1) : 0.0f;
            float b1 = exp2f(sc1 - nm1);
            l0 = l0 * a0 + b0;
            m0 = nm0;
            l1 = l1 * a1 + b1;
            m1 = nm1;
            acc_bf16x8(o0, a0, b0, va);
            acc_bf16x8(o1, a1, b1, va);
            ka = kb;
            va = vb;
            pn += NWARPS;
        }
        float sc0 = warp_reduce_sum(dot_bf16x8(sm_q[0][lane], ka)) * scale_log2e;
        float sc1 = warp_reduce_sum(dot_bf16x8(sm_q[1][lane], ka)) * scale_log2e;
        float nm0 = fmaxf(m0, sc0);
        float nm1 = fmaxf(m1, sc1);
        float a0 = (m0 > NEG_INF_SENTINEL * 0.5f) ? exp2f(m0 - nm0) : 0.0f;
        float b0 = exp2f(sc0 - nm0);
        float a1 = (m1 > NEG_INF_SENTINEL * 0.5f) ? exp2f(m1 - nm1) : 0.0f;
        float b1 = exp2f(sc1 - nm1);
        l0 = l0 * a0 + b0;
        m0 = nm0;
        l1 = l1 * a1 + b1;
        m1 = nm1;
        acc_bf16x8(o0, a0, b0, va);
        acc_bf16x8(o1, a1, b1, va);
    }

    pdl_launch_dependents();
    float* dst0 = sm_o + (0 * NWARPS + warp_id) * 256 + lane * 8;
    float* dst1 = sm_o + (1 * NWARPS + warp_id) * 256 + lane * 8;
    *reinterpret_cast<float4*>(dst0)     = make_float4(o0[0], o0[1], o0[2], o0[3]);
    *reinterpret_cast<float4*>(dst0 + 4) = make_float4(o0[4], o0[5], o0[6], o0[7]);
    *reinterpret_cast<float4*>(dst1)     = make_float4(o1[0], o1[1], o1[2], o1[3]);
    *reinterpret_cast<float4*>(dst1 + 4) = make_float4(o1[4], o1[5], o1[6], o1[7]);
    if (lane == 0) {
        sm_m[0 * NWARPS + warp_id] = m0;
        sm_l[0 * NWARPS + warp_id] = l0;
        sm_m[1 * NWARPS + warp_id] = m1;
        sm_l[1 * NWARPS + warp_id] = l1;
    }
    __syncthreads();

    if (warp_id < 8) {
        const int g = warp_id >> 2;
        const int chunk = warp_id & 3;
        const int d_out = chunk * 64 + lane * 2;
        float mw = (lane < NWARPS) ? sm_m[g * NWARPS + lane] : NEG_INF_SENTINEL;
        float m_max = mw;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) m_max = fmaxf(m_max, __shfl_xor_sync(0xffffffff, m_max, mask));
        float ws = (lane < NWARPS && mw > NEG_INF_SENTINEL * 0.5f) ? exp2f(mw - m_max) : 0.0f;
        float l_sum = (ws > 0.0f) ? (sm_l[g * NWARPS + lane] * ws) : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) l_sum += __shfl_xor_sync(0xffffffff, l_sum, mask);
        float a0 = 0.0f, a1 = 0.0f;
        if (m_max > NEG_INF_SENTINEL * 0.5f) {
            const float* base_s = sm_o + (g * NWARPS) * 256 + d_out;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                float sc = __shfl_sync(0xffffffff, ws, w);
                if (sc > 0.0f) {
                    float2 v = *reinterpret_cast<const float2*>(base_s + w * 256);
                    a0 = fmaf(v.x, sc, a0);
                    a1 = fmaf(v.y, sc, a1);
                }
            }
        }
        if (active_splits == 1) {
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            __nv_bfloat162 b = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
            *reinterpret_cast<uint32_t*>(Out + static_cast<int64_t>(seq_idx) * o_stride0 + static_cast<int64_t>(q_head0 + g) * o_stride1 + d_out) = *reinterpret_cast<uint32_t*>(&b);
        } else {
            const int64_t ml_idx = ((static_cast<int64_t>(seq_idx) * (static_cast<int64_t>(gridDim.y) * 2) + (q_head0 + g)) * MAX_SPLITK_SPLITS) + split_idx;
            if (chunk == 0 && lane == 0) {
                segm_m[ml_idx] = m_max;
                segm_l[ml_idx] = l_sum;
            }
            *reinterpret_cast<float2*>(segm_o + ml_idx * 256 + d_out) = make_float2(a0, a1);
            asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        }
    }
    if (active_splits == 1) return;
    __syncthreads();
    if (warp_id == 0 && lane == 0) {
        int prev = atomicAdd(&done_cnt[seq_idx * static_cast<int>(gridDim.y) + kv_head], 1);
        int last = (prev == active_splits - 1) ? 1 : 0;
        if (last) done_cnt[seq_idx * static_cast<int>(gridDim.y) + kv_head] = 0;
        s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) return;

    if (warp_id < 8) {
        const int g = warp_id >> 2;
        const int chunk = warp_id & 3;
        const int d_out = chunk * 64 + lane * 2;
        const int64_t ml_base = (static_cast<int64_t>(seq_idx) * (static_cast<int64_t>(gridDim.y) * 2) + (q_head0 + g)) * MAX_SPLITK_SPLITS;
        float ms = (lane < active_splits) ? ld_cg_f32(segm_m + ml_base + lane) : NEG_INF_SENTINEL;
        float gm = ms;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, mask));
        __nv_bfloat16* od = Out + static_cast<int64_t>(seq_idx) * o_stride0
                                + static_cast<int64_t>(q_head0 + g) * o_stride1 + d_out;
        if (gm <= NEG_INF_SENTINEL * 0.5f) {
            *reinterpret_cast<uint32_t*>(od) = 0u;
            return;
        }
        float ws = (lane < active_splits && ms > NEG_INF_SENTINEL * 0.5f) ? exp2f(ms - gm) : 0.0f;
        float ls = (ws > 0.0f) ? (ld_cg_f32(segm_l + ml_base + lane) * ws) : 0.0f;
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) ls += __shfl_xor_sync(0xffffffff, ls, mask);
        if (ls <= 0.0f) {
            *reinterpret_cast<uint32_t*>(od) = 0u;
            return;
        }
        const float inv_l = 1.0f / ls;
        const float* src_base = segm_o + ml_base * 256 + d_out;
        float a0 = 0.0f, a1 = 0.0f;
        for (int s = 0; s < active_splits; ++s) {
            float w = __shfl_sync(0xffffffff, ws, s);
            if (w > 0.0f) {
                const float* sp = src_base + static_cast<int64_t>(s) * 256;
                float2 v;
                asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(sp));
                a0 = fmaf(v.x, w, a0);
                a1 = fmaf(v.y, w, a1);
            }
        }
        __nv_bfloat162 b = __floats2bfloat162_rn(a0 * inv_l, a1 * inv_l);
        *reinterpret_cast<uint32_t*>(od) = *reinterpret_cast<uint32_t*>(&b);
    }
}

void sliding_decode_hd256_gqa2_splitk(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor bt, torch::Tensor seq_lens, torch::Tensor Out,
    int64_t win_left, double scale)
{
    const int bs = static_cast<int>(seq_lens.size(0));
    const int64_t blk_sz = K.size(1);
    const int nkv = static_cast<int>(K.size(2));
    if (nkv == 16 && (blk_sz == 16 || blk_sz == 32)) {
        if (blk_sz == 16 && dsmem_enabled() &&
            (bs == 1 || bs == 2 || bs == 5 || (bs >= 9 && bs <= 12))) {
            const bool interl_v =
                (reinterpret_cast<const uint8_t*>(V.data_ptr()) -
                 reinterpret_cast<const uint8_t*>(K.data_ptr()) ==
                 static_cast<ptrdiff_t>(256 * sizeof(__nv_bfloat16))) &&
                (K.stride(0) == V.stride(0)) &&
                (K.stride(1) == V.stride(1)) &&
                (K.stride(2) == V.stride(2));
            if (interl_v) {
                if (bs == 1) {
                    static const bool use_bs1_dsmem = []() {
                        const char* v = std::getenv("VLLM_GEMMA4_SLIDING_BS1_DSMEM");
                        return !(v != nullptr && v[0] == '0');
                    }();
                    if (use_bs1_dsmem) {
                        if (dsmem_shard_enabled()) {
                            launch_sliding_dsmem_sharded<16, 4, 1, true>(1, Q, K, V, bt, seq_lens, Out, win_left, scale);
                        } else {
                            launch_sliding_dsmem_push<4, true, 8, 16>(1, Q, K, V, bt, seq_lens, Out, win_left, scale);
                        }
                        return;
                    }
                } else if (dsmem_shard_enabled()) {
                    if (bs == 2) {
                        launch_sliding_dsmem_sharded<8, 2, 1, false>(2, Q, K, V, bt, seq_lens, Out, win_left, scale);
                        return;
                    } else if (bs == 5) {
                        launch_sliding_dsmem_sharded<4, 4, 1, true>(5, Q, K, V, bt, seq_lens, Out, win_left, scale);
                        return;
                    } else if (bs >= 9 && bs <= 12) {
                        launch_sliding_dsmem_sharded<2, 2, 2, false>(bs, Q, K, V, bt, seq_lens, Out, win_left, scale);
                        return;
                    }
                }
            }
        }
        if (bs >= 5 && bs <= 8) {
            sliding_decode_hd256_gqa2_32w(Q, K, V, bt, seq_lens, Out, win_left, scale);
            return;
        }
        auto stream = at::cuda::getCurrentCUDAStream();
        const float sc_log2 = static_cast<float>(scale) * LOG2E_F;
        if (bs == 1 || bs == 2) {
            ensure_scratch();
            ensure_done_cnt();
            const int num_splits = (bs == 1) ? 8 : 4;
            auto k1_fn = (bs == 1) ? sliding_splitk_1kern_r8w_kernel<16, 2, 0>
                                   : sliding_splitk_1kern_r8w_kernel<16, 1, 1>;
            launch_pdl(
                k1_fn, dim3(bs, 16, num_splits), dim3(32, 16), 0, stream,
                reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()),
                bt.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
                g_segm_o.data_ptr<float>(), g_segm_m.data_ptr<float>(), g_segm_l.data_ptr<float>(),
                g_done_cnt.data_ptr<int32_t>(),
                Q.stride(0), Q.stride(1), Out.stride(0), Out.stride(1),
                K.stride(0), K.stride(1), K.stride(2),
                bt.stride(0), static_cast<int>(blk_sz), static_cast<int>(win_left), num_splits, sc_log2);
            return;
        }
        if ((bs == 3 || bs == 4 || (bs >= 9 && bs <= MAX_SPLITK_BS)) && win_left >= 0 && win_left <= 2016) {
            ensure_scratch();
            ensure_done_cnt();
            const int num_splits = (bs == 3) ? 5 : ((bs == 4 || bs == 12) ? 4 : 3);
            const bool interl_v =
                (reinterpret_cast<const uint8_t*>(V.data_ptr()) -
                 reinterpret_cast<const uint8_t*>(K.data_ptr()) ==
                 static_cast<ptrdiff_t>(256 * sizeof(__nv_bfloat16))) &&
                (K.stride(0) == V.stride(0)) &&
                (K.stride(1) == V.stride(1)) &&
                (K.stride(2) == V.stride(2));
            const size_t smem_bytes = (2 * 16 * 256 + 4 * 16) * sizeof(float);
            auto w16_fn = (blk_sz == 16)
                ? (interl_v ? sliding_splitk_1kern_w16x2_bs_kernel<4, true>
                            : sliding_splitk_1kern_w16x2_bs_kernel<4, false>)
                : (interl_v ? sliding_splitk_1kern_w16x2_bs_kernel<5, true>
                            : sliding_splitk_1kern_w16x2_bs_kernel<5, false>);
            launch_pdl(
                w16_fn, dim3(bs, 16, num_splits), dim3(32, 16), smem_bytes, stream,
                reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()),
                bt.data_ptr<int32_t>(), seq_lens.data_ptr<int32_t>(),
                reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
                g_segm_o.data_ptr<float>(), g_segm_m.data_ptr<float>(), g_segm_l.data_ptr<float>(),
                g_done_cnt.data_ptr<int32_t>(),
                Q.stride(0), Q.stride(1), Out.stride(0), Out.stride(1),
                K.stride(0), K.stride(1), K.stride(2),
                bt.stride(0), static_cast<int>(win_left), num_splits, sc_log2);
            return;
        }
    }
    const bool ok_w16 = (bs >= 3 && bs <= 8 && win_left >= 0) &&
                        ((blk_sz == 16 && win_left <= 2016) || (blk_sz == 32 && win_left <= 4032));
    if (ok_w16) {
        const bool interl_v =
            (reinterpret_cast<const uint8_t*>(V.data_ptr()) -
             reinterpret_cast<const uint8_t*>(K.data_ptr()) ==
             static_cast<ptrdiff_t>(256 * sizeof(__nv_bfloat16))) &&
            (K.stride(0) == V.stride(0)) &&
            (K.stride(1) == V.stride(1)) &&
            (K.stride(2) == V.stride(2));
        ensure_scratch();
        ensure_done_cnt();
        static constexpr int kSplits[6] = {10, 8, 6, 5, 4, 4};  // bs = 3,4,5,6,7,8 -> 224..256 CTAs (2 CTAs/SM)
        const int num_splits = kSplits[bs - 3];
        const size_t smem_bytes = (2 * 16 * 256 + 4 * 16) * sizeof(float);
        auto w16_fn = (blk_sz == 16)
            ? (interl_v ? sliding_splitk_1kern_w16x2_bs_kernel<4, true>
                        : sliding_splitk_1kern_w16x2_bs_kernel<4, false>)
            : (interl_v ? sliding_splitk_1kern_w16x2_bs_kernel<5, true>
                        : sliding_splitk_1kern_w16x2_bs_kernel<5, false>);
        launch_pdl(
            w16_fn,
            dim3(bs, static_cast<int>(K.size(2)), num_splits), dim3(32, 16), smem_bytes,
            at::cuda::getCurrentCUDAStream(),
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()),
            bt.data_ptr<int32_t>(),
            seq_lens.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
            g_segm_o.data_ptr<float>(),
            g_segm_m.data_ptr<float>(),
            g_segm_l.data_ptr<float>(),
            g_done_cnt.data_ptr<int32_t>(),
            Q.stride(0), Q.stride(1),
            Out.stride(0), Out.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0),
            static_cast<int>(win_left),
            num_splits,
            static_cast<float>(scale) * LOG2E_F);
        return;
    }
    if ((bs == 1 || bs == 2) && (blk_sz == 16 || blk_sz == 32) && dsmem_enabled()) {
        const bool interl_v =
            (reinterpret_cast<const uint8_t*>(V.data_ptr()) -
             reinterpret_cast<const uint8_t*>(K.data_ptr()) ==
             static_cast<ptrdiff_t>(256 * sizeof(__nv_bfloat16))) &&
            (K.stride(0) == V.stride(0)) &&
            (K.stride(1) == V.stride(1)) &&
            (K.stride(2) == V.stride(2));
        if (bs == 1) {
            if (blk_sz == 16) {
                if (interl_v) launch_sliding_dsmem_push<4, true,  16, 8>(1, Q, K, V, bt, seq_lens, Out, win_left, scale);
                else          launch_sliding_dsmem_push<4, false, 16, 8>(1, Q, K, V, bt, seq_lens, Out, win_left, scale);
            } else {
                if (interl_v) launch_sliding_dsmem_push<5, true,  16, 8>(1, Q, K, V, bt, seq_lens, Out, win_left, scale);
                else          launch_sliding_dsmem_push<5, false, 16, 8>(1, Q, K, V, bt, seq_lens, Out, win_left, scale);
            }
        } else {
            if (blk_sz == 16) {
                if (interl_v) launch_sliding_dsmem_push<4, true,  8, 16>(2, Q, K, V, bt, seq_lens, Out, win_left, scale);
                else          launch_sliding_dsmem_push<4, false, 8, 16>(2, Q, K, V, bt, seq_lens, Out, win_left, scale);
            } else {
                if (interl_v) launch_sliding_dsmem_push<5, true,  8, 16>(2, Q, K, V, bt, seq_lens, Out, win_left, scale);
                else          launch_sliding_dsmem_push<5, false, 8, 16>(2, Q, K, V, bt, seq_lens, Out, win_left, scale);
            }
        }
        return;
    }
    if (bs == 1 || bs == 2 || bs == 4) {
        ensure_scratch();
        ensure_done_cnt();
        const int num_splits = (bs == 1) ? 16 : ((bs == 2) ? 8 : 4);
        auto stream = at::cuda::getCurrentCUDAStream();
        auto k1_fn = (bs == 1) ? sliding_splitk_1kern_r8w_kernel<16, 2, 0> : sliding_splitk_1kern_r8w_kernel<16, 1, 1>;
        launch_pdl(
            k1_fn,
            dim3(bs, static_cast<int>(K.size(2)), num_splits), dim3(32, 16), 0, stream,
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(K.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(V.data_ptr()),
            bt.data_ptr<int32_t>(),
            seq_lens.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
            g_segm_o.data_ptr<float>(),
            g_segm_m.data_ptr<float>(),
            g_segm_l.data_ptr<float>(),
            g_done_cnt.data_ptr<int32_t>(),
            Q.stride(0), Q.stride(1),
            Out.stride(0), Out.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0),
            static_cast<int>(K.size(1)),
            static_cast<int>(win_left),
            num_splits,
            static_cast<float>(scale) * LOG2E_F);
        return;
    }
    int num_splits = 2;
    int nwarps = 8;
    int d_chunk = 64;
    if (bs == 1) {
        num_splits = 16; nwarps = 16; d_chunk = 32;
    } else if (bs == 2) {
        num_splits = 8; nwarps = 16; d_chunk = 64;
    } else if (bs == 3) {
        num_splits = 5; nwarps = 16; d_chunk = 64;
    } else if (bs == 4) {
        num_splits = 8; nwarps = 8; d_chunk = 64;
    } else if (bs == 5) {
        num_splits = 6; nwarps = 8; d_chunk = 64;
    } else if (bs == 6) {
        num_splits = 4; nwarps = 8; d_chunk = 128;
    } else {
        num_splits = 2; nwarps = 16; d_chunk = 128;
    }
    sliding_decode_hd256_gqa2_splitk_cfg(
        Q, K, V, bt, seq_lens, Out, win_left, scale, num_splits, nwarps, d_chunk);
}


void sliding_bench_variant(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V,
    torch::Tensor bt, torch::Tensor seq_lens, torch::Tensor Out,
    int64_t win_left, double scale,
    const std::string& variant, int64_t num_splits_in)
{
    const int bs = static_cast<int>(seq_lens.size(0));
    const int nkv = static_cast<int>(K.size(2));
    const int blk_sz = static_cast<int>(K.size(1));
    const int num_splits = static_cast<int>(num_splits_in);
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool interl_v =
        (reinterpret_cast<const uint8_t*>(V.data_ptr()) -
         reinterpret_cast<const uint8_t*>(K.data_ptr()) ==
         static_cast<ptrdiff_t>(256 * sizeof(__nv_bfloat16))) &&
        (K.stride(0) == V.stride(0)) &&
        (K.stride(1) == V.stride(1)) &&
        (K.stride(2) == V.stride(2));
    auto* qp = reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr());
    auto* kp = reinterpret_cast<const __nv_bfloat16*>(K.data_ptr());
    auto* vp = reinterpret_cast<const __nv_bfloat16*>(V.data_ptr());
    auto* btp = bt.data_ptr<int32_t>();
    auto* sqp = seq_lens.data_ptr<int32_t>();
    auto* op = reinterpret_cast<__nv_bfloat16*>(Out.data_ptr());
    const float sc_log2 = static_cast<float>(scale) * LOG2E_F;

    if (variant == "32w_single") {
        const size_t smem_bytes = (2 * 32 * 256 + 4 * 32) * sizeof(float);
        auto kfn = interl_v ? sliding_single_32w_kernel<32, true>
                            : sliding_single_32w_kernel<32, false>;
        launch_pdl(kfn, dim3(bs, nkv), dim3(32, 32), smem_bytes, stream,
            qp, kp, vp, btp, sqp, op,
            Q.stride(0), Q.stride(1), Out.stride(0), Out.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0), blk_sz, static_cast<int>(win_left), sc_log2);
    } else if (variant == "32w_swpipe_lo" || variant == "32w_swpipe_hi") {
        const size_t smem_bytes = (2 * 32 * 256 + 4 * 32) * sizeof(float);
        bool hi = (variant == "32w_swpipe_hi");
        auto kfn = (blk_sz == 16)
            ? (hi ? sliding_32w_swpipe_bs_kernel<4, true, true, true>
                  : sliding_32w_swpipe_bs_kernel<4, false, true, true>)
            : (hi ? sliding_32w_swpipe_bs_kernel<5, true, true, true>
                  : sliding_32w_swpipe_bs_kernel<5, false, true, true>);
        launch_pdl(kfn, dim3(bs, nkv), dim3(32, 32), smem_bytes, stream,
            qp, kp, vp, btp, sqp, op,
            Q.stride(0), Q.stride(1), Out.stride(0), Out.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0), static_cast<int>(win_left), sc_log2);
    } else if (variant == "1kern_w16x2") {
        ensure_scratch();
        ensure_done_cnt();
        const size_t smem_bytes = (2 * 16 * 256 + 4 * 16) * sizeof(float);
        auto kfn = (blk_sz == 16)
            ? (interl_v ? sliding_splitk_1kern_w16x2_bs_kernel<4, true>
                        : sliding_splitk_1kern_w16x2_bs_kernel<4, false>)
            : (interl_v ? sliding_splitk_1kern_w16x2_bs_kernel<5, true>
                        : sliding_splitk_1kern_w16x2_bs_kernel<5, false>);
        launch_pdl(kfn, dim3(bs, nkv, num_splits), dim3(32, 16), smem_bytes, stream,
            qp, kp, vp, btp, sqp, op,
            g_segm_o.data_ptr<float>(), g_segm_m.data_ptr<float>(), g_segm_l.data_ptr<float>(),
            g_done_cnt.data_ptr<int32_t>(),
            Q.stride(0), Q.stride(1), Out.stride(0), Out.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0), static_cast<int>(win_left), num_splits, sc_log2);
    } else if (variant == "1kern_r8w") {
        ensure_scratch();
        ensure_done_cnt();
        auto kfn = (bs == 1) ? sliding_splitk_1kern_r8w_kernel<16, 2, 0>
                             : sliding_splitk_1kern_r8w_kernel<16, 1, 1>;
        launch_pdl(kfn, dim3(bs, nkv, num_splits), dim3(32, 16), 0, stream,
            qp, kp, vp, btp, sqp, op,
            g_segm_o.data_ptr<float>(), g_segm_m.data_ptr<float>(), g_segm_l.data_ptr<float>(),
            g_done_cnt.data_ptr<int32_t>(),
            Q.stride(0), Q.stride(1), Out.stride(0), Out.stride(1),
            K.stride(0), K.stride(1), K.stride(2),
            bt.stride(0), blk_sz, static_cast<int>(win_left), num_splits, sc_log2);
    } else if (variant == "dsmem_16w_cz8") {
        launch_sliding_dsmem_push<4, true, 16, 8>(bs, Q, K, V, bt, seq_lens, Out, win_left, scale);
    } else if (variant == "dsmem_8w_cz8") {
        if (dsmem_shard_enabled() && blk_sz == 16 && interl_v) {
            launch_sliding_dsmem_sharded<8, 2, 1, false>(bs, Q, K, V, bt, seq_lens, Out, win_left, scale);
        } else {
            launch_sliding_dsmem_push<4, true, 8, 8>(bs, Q, K, V, bt, seq_lens, Out, win_left, scale);
        }
    } else if (variant == "dsmem_8w_cz16") {
        if (dsmem_shard_enabled() && blk_sz == 16 && interl_v) {
            launch_sliding_dsmem_sharded<16, 4, 1, true>(bs, Q, K, V, bt, seq_lens, Out, win_left, scale);
        } else {
            launch_sliding_dsmem_push<4, true, 8, 16>(bs, Q, K, V, bt, seq_lens, Out, win_left, scale);
        }
    } else if (variant == "dsmem_8w_cz16_unsharded") {
        launch_sliding_dsmem_push<4, true, 8, 16>(bs, Q, K, V, bt, seq_lens, Out, win_left, scale);
    } else if (variant == "dsmem_8w_cz8_unsharded") {
        launch_sliding_dsmem_push<4, true, 8, 8>(bs, Q, K, V, bt, seq_lens, Out, win_left, scale);
    } else if (variant == "dsmem_16w_cz4") {
        launch_sliding_dsmem_push<4, true, 16, 4>(bs, Q, K, V, bt, seq_lens, Out, win_left, scale);
    } else if (variant == "splitk_2k_16w") {
        sliding_decode_hd256_gqa2_splitk_cfg(Q, K, V, bt, seq_lens, Out, win_left, scale, num_splits, 16, 64);
    } else if (variant == "splitk_2k_8w") {
        sliding_decode_hd256_gqa2_splitk_cfg(Q, K, V, bt, seq_lens, Out, win_left, scale, num_splits, 8, 64);
    } else {
        TORCH_CHECK(false, "Unknown variant: ", variant);
    }
}

} // namespace gemma4_sliding_sm90

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_sliding_32w", &gemma4_sliding_sm90::init_sliding_32w);
    m.def("init_sliding_dsmem_attrs", &gemma4_sliding_sm90::init_sliding_dsmem_attrs);
    m.def("sliding_decode_hd256_gqa2_32w", &gemma4_sliding_sm90::sliding_decode_hd256_gqa2_32w);
    m.def("sliding_decode_hd256_gqa2_splitk", &gemma4_sliding_sm90::sliding_decode_hd256_gqa2_splitk);
    m.def("sliding_decode_hd256_gqa2_splitk_cfg", &gemma4_sliding_sm90::sliding_decode_hd256_gqa2_splitk_cfg);
    m.def("sliding_bench_variant", &gemma4_sliding_sm90::sliding_bench_variant);
}
"""

_MOD = None


def _get_mod():
    global _MOD
    if _MOD is not None:
        return _MOD
    h = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    name = f"gemma4_sliding_decode_sm90_pdl_{h}"
    cache_root = os.environ.get(
        "VLLM_CACHE_ROOT",
        os.path.join(os.path.expanduser("~"), ".cache", "vllm"),
    )
    build_dir = os.path.join(cache_root, "torch_extensions", name)
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, f"{name}.so")
    if os.path.exists(so_path):
        spec = importlib.util.spec_from_file_location(name, so_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        mod.init_sliding_32w()
        mod.init_sliding_dsmem_attrs()
        _MOD = mod
        return _MOD
    _MOD = load_inline(
        name=name,
        cpp_sources="",
        cuda_sources=_CUDA_SRC,
        extra_cuda_cflags=["-O3", "-arch=sm_90a", "--expt-relaxed-constexpr"],
        build_directory=build_dir,
        with_cuda=True,
        verbose=False,
    )
    _MOD.init_sliding_32w()
    _MOD.init_sliding_dsmem_attrs()
    return _MOD


def sliding_decode_hd256_gqa2_32w(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    window_left: int,
    scale: float,
) -> None:
    _get_mod().sliding_decode_hd256_gqa2_32w(
        q, key_cache, value_cache, block_table, seq_lens, out, window_left, float(scale)
    )


def sliding_decode_hd256_gqa2_splitk(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    window_left: int,
    scale: float,
) -> None:
    _get_mod().sliding_decode_hd256_gqa2_splitk(
        q, key_cache, value_cache, block_table, seq_lens, out, window_left, float(scale)
    )
