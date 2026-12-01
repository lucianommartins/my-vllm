# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone SM90a (NVIDIA H100) fused QKV-RMSNorm + RoPE + LBNHC KV-cache write op.

Adapted from lucianommartins/gemma4-12b-h100 (`qkv_norm_rope_cache_sm90_kernel`):
  - 1 warp per head, 0 SMEM, 0 __syncthreads()
  - Supports HD=256 (sliding) and HD=512 (global), and both full QKV and
    k_eq_v=True (qkv.size(1) == (num_q + num_kv) * head_dim)
  - Prefetches slot_mapping, positions, norm weights & cos/sin BEFORE
    griddepcontrol.wait (pdl_wait_ptr(qkv)) for decode (num_tokens < 256)
  - Uses streaming ld.global.cs / st.global.cs for prefill (num_tokens >= 256)
  - Compiled without --use_fast_math, no cp.async L2::cache_hint.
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
#include <math.h>

namespace gemma4_qkv_sm90 {

struct alignas(16) bf16x8 {
    __nv_bfloat16 v[8];
};
static_assert(sizeof(bf16x8) == 16, "bf16x8 must be 16 bytes");

struct alignas(8) bf16x4 {
    __nv_bfloat16 v[4];
};
static_assert(sizeof(bf16x4) == 8, "bf16x4 must be 8 bytes");

__device__ __forceinline__ int4 ld_cs_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ void st_cs_int4(int4* ptr, const int4& v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint2 ld_cs_u64(const uint2* ptr) {
    uint2 ret;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(ret.x), "=r"(ret.y)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ void st_cs_u64(uint2* ptr, const uint2& v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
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

template <int HD, bool STREAM>
__global__ void qkv_norm_rope_cache_sm90_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const __nv_bfloat16* __restrict__ cos_sin,
    const int64_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kv_cache,
    int64_t qkv_stride_t,
    int64_t pos_stride_t,
    int64_t slot_stride_t,
    int64_t q_out_stride_t,
    int64_t cos_sin_stride_t,
    int64_t kv_stride_blk,
    int64_t kv_stride_h,
    int64_t kv_stride_slot,
    int num_tokens,
    int num_slots,
    int num_q,
    int num_kv,
    int block_size,
    int k_eq_v,
    float eps) {
    constexpr int HALF = HD / 2;
    constexpr int VEC = HALF / 32;  // 4 for HD=256, 8 for HD=512
    constexpr float INV_HD = 1.0f / static_cast<float>(HD);

    const int warps_per_blk = blockDim.x >> 5;
    const int global_warp = blockIdx.x * warps_per_blk + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_heads = num_q + 2 * num_kv;
    const int total_work = num_tokens * total_heads;
    if (global_warp >= total_work) return;

    const int tok_idx = global_warp / total_heads;
    const int head_id = global_warp - tok_idx * total_heads;

    const bool is_q = (head_id < num_q);
    const bool is_k = (!is_q && head_id < num_q + num_kv);
    int64_t slot = -1;
    if (!is_q) {
        if (tok_idx >= num_slots) return;
        slot = slot_mapping[tok_idx * slot_stride_t];
        if (slot < 0) return;
    }

    // Prefetch norm weights + cos/sin + compute dst pointers BEFORE waiting on qkv!
    __nv_bfloat16* dst1 = nullptr;
    __nv_bfloat16* dst2 = nullptr;
    uint2 uw1_256, uw2_256, ucs1_256, ucs2_256;
    int4 uw1_512, uw2_512, ucs1_512, ucs2_512;
    if (is_q || is_k) {
        const __nv_bfloat16* w_ptr = is_q ? q_weight : k_weight;
        const int64_t pos = positions[tok_idx * pos_stride_t];
        const __nv_bfloat16* cs_base = cos_sin + pos * cos_sin_stride_t;
        if (is_q) {
            dst1 = q_out + static_cast<int64_t>(tok_idx) * q_out_stride_t + head_id * HD;
        } else {
            const int kh = head_id - num_q;
            const int64_t blk = slot / block_size;
            const int64_t boff = slot - blk * block_size;
            dst1 = kv_cache + blk * kv_stride_blk + kh * kv_stride_h + boff * kv_stride_slot;
        }
        dst2 = dst1 + HALF;
        if constexpr (HD == 256) {
            uw1_256 = __ldg(reinterpret_cast<const uint2*>(w_ptr) + lane);
            uw2_256 = __ldg(reinterpret_cast<const uint2*>(w_ptr + HALF) + lane);
            ucs1_256 = __ldg(reinterpret_cast<const uint2*>(cs_base) + lane);
            ucs2_256 = __ldg(reinterpret_cast<const uint2*>(cs_base + HALF) + lane);
        } else {
            uw1_512 = __ldg(reinterpret_cast<const int4*>(w_ptr) + lane);
            uw2_512 = __ldg(reinterpret_cast<const int4*>(w_ptr + HALF) + lane);
            ucs1_512 = __ldg(reinterpret_cast<const int4*>(cs_base) + lane);
            ucs2_512 = __ldg(reinterpret_cast<const int4*>(cs_base + HALF) + lane);
        }
    } else {
        const int vh = head_id - (num_q + num_kv);
        const int64_t blk = slot / block_size;
        const int64_t boff = slot - blk * block_size;
        dst1 = kv_cache + blk * kv_stride_blk + vh * kv_stride_h + boff * kv_stride_slot + HD;
        dst2 = dst1 + HALF;
    }

    const __nv_bfloat16* qkv_ready = STREAM ? qkv : pdl_wait_ptr(qkv);
    if constexpr (!STREAM) pdl_launch_dependents();
    const int src_head = (!is_q && !is_k && k_eq_v) ? (head_id - num_kv) : head_id;
    const __nv_bfloat16* base_in = qkv_ready + static_cast<int64_t>(tok_idx) * qkv_stride_t + src_head * HD;

    float x1f[VEC], x2f[VEC];
    float sq = 0.f;
    if constexpr (HD == 256) {
        const uint2* p1 = reinterpret_cast<const uint2*>(base_in) + lane;
        const uint2* p2 = reinterpret_cast<const uint2*>(base_in + HALF) + lane;
        uint2 u1 = STREAM ? ld_cs_u64(p1) : *p1;
        uint2 u2 = STREAM ? ld_cs_u64(p2) : *p2;
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x1f[j] = __bfloat162float(b1[j]);
            x2f[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1f[j], x1f[j], sq);
            sq = fmaf(x2f[j], x2f[j], sq);
        }
    } else {
        const int4* p1 = reinterpret_cast<const int4*>(base_in) + lane;
        const int4* p2 = reinterpret_cast<const int4*>(base_in + HALF) + lane;
        int4 u1 = STREAM ? ld_cs_int4(p1) : *p1;
        int4 u2 = STREAM ? ld_cs_int4(p2) : *p2;
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x1f[j] = __bfloat162float(b1[j]);
            x2f[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1f[j], x1f[j], sq);
            sq = fmaf(x2f[j], x2f[j], sq);
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
    }
    const float inv_rms = rsqrtf(fmaf(sq, INV_HD, eps));

    if (is_q || is_k) {
        if constexpr (HD == 256) {
            const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1_256);
            const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2_256);
            const __nv_bfloat16* bc  = reinterpret_cast<const __nv_bfloat16*>(&ucs1_256);
            const __nv_bfloat16* bs  = reinterpret_cast<const __nv_bfloat16*>(&ucs2_256);
            bf16x4 o1, o2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float n1 = x1f[j] * inv_rms * __bfloat162float(bw1[j]);
                float n2 = x2f[j] * inv_rms * __bfloat162float(bw2[j]);
                float c  = __bfloat162float(bc[j]);
                float s  = __bfloat162float(bs[j]);
                o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
                o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            }
            if constexpr (STREAM) {
                st_cs_u64(reinterpret_cast<uint2*>(dst1) + lane, *reinterpret_cast<const uint2*>(&o1));
                st_cs_u64(reinterpret_cast<uint2*>(dst2) + lane, *reinterpret_cast<const uint2*>(&o2));
            } else {
                reinterpret_cast<uint2*>(dst1)[lane] = *reinterpret_cast<const uint2*>(&o1);
                reinterpret_cast<uint2*>(dst2)[lane] = *reinterpret_cast<const uint2*>(&o2);
            }
        } else {
            const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1_512);
            const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2_512);
            const __nv_bfloat16* bc  = reinterpret_cast<const __nv_bfloat16*>(&ucs1_512);
            const __nv_bfloat16* bs  = reinterpret_cast<const __nv_bfloat16*>(&ucs2_512);
            bf16x8 o1, o2;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float n1 = x1f[j] * inv_rms * __bfloat162float(bw1[j]);
                float n2 = x2f[j] * inv_rms * __bfloat162float(bw2[j]);
                float c  = __bfloat162float(bc[j]);
                float s  = __bfloat162float(bs[j]);
                o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
                o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            }
            if constexpr (STREAM) {
                st_cs_int4(reinterpret_cast<int4*>(dst1) + lane, *reinterpret_cast<const int4*>(&o1));
                st_cs_int4(reinterpret_cast<int4*>(dst2) + lane, *reinterpret_cast<const int4*>(&o2));
            } else {
                reinterpret_cast<int4*>(dst1)[lane] = *reinterpret_cast<const int4*>(&o1);
                reinterpret_cast<int4*>(dst2)[lane] = *reinterpret_cast<const int4*>(&o2);
            }
        }
    } else {
        if constexpr (HD == 256) {
            bf16x4 o1, o2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o1.v[j] = __float2bfloat16_rn(x1f[j] * inv_rms);
                o2.v[j] = __float2bfloat16_rn(x2f[j] * inv_rms);
            }
            if constexpr (STREAM) {
                st_cs_u64(reinterpret_cast<uint2*>(dst1) + lane, *reinterpret_cast<const uint2*>(&o1));
                st_cs_u64(reinterpret_cast<uint2*>(dst2) + lane, *reinterpret_cast<const uint2*>(&o2));
            } else {
                reinterpret_cast<uint2*>(dst1)[lane] = *reinterpret_cast<const uint2*>(&o1);
                reinterpret_cast<uint2*>(dst2)[lane] = *reinterpret_cast<const uint2*>(&o2);
            }
        } else {
            bf16x8 o1, o2;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o1.v[j] = __float2bfloat16_rn(x1f[j] * inv_rms);
                o2.v[j] = __float2bfloat16_rn(x2f[j] * inv_rms);
            }
            if constexpr (STREAM) {
                st_cs_int4(reinterpret_cast<int4*>(dst1) + lane, *reinterpret_cast<const int4*>(&o1));
                st_cs_int4(reinterpret_cast<int4*>(dst2) + lane, *reinterpret_cast<const int4*>(&o2));
            } else {
                reinterpret_cast<int4*>(dst1)[lane] = *reinterpret_cast<const int4*>(&o1);
                reinterpret_cast<int4*>(dst2)[lane] = *reinterpret_cast<const int4*>(&o2);
            }
        }
    }
}


template <int HD, int WARPS>
__global__ __launch_bounds__(WARPS * 32)
void qkv_norm_rope_cache_sm90_stream_fast_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const __nv_bfloat16* __restrict__ cos_sin,
    const int64_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kv_cache,
    int64_t qkv_stride_t,
    int64_t pos_stride_t,
    int64_t slot_stride_t,
    int64_t q_out_stride_t,
    int64_t cos_sin_stride_t,
    int64_t kv_stride_blk,
    int64_t kv_stride_h,
    int64_t kv_stride_slot,
    int num_tokens,
    int num_slots,
    int num_q,
    int num_kv,
    int blk_shift,
    int blk_mask,
    int k_eq_v,
    float eps) {
    constexpr int HALF = HD / 2;
    constexpr int VEC = HALF / 32;
    constexpr float INV_HD = 1.0f / static_cast<float>(HD);

    const int global_warp = blockIdx.x * WARPS + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int total_heads = num_q + 2 * num_kv;
    if (global_warp >= num_tokens * total_heads) return;

    int tok_idx, head_id;
    if (total_heads == 32) {
        tok_idx = global_warp >> 5;
        head_id = global_warp & 31;
    } else {
        tok_idx = global_warp / total_heads;
        head_id = global_warp - tok_idx * total_heads;
    }

    const bool is_q = (head_id < num_q);
    const bool is_k = (!is_q && head_id < num_q + num_kv);
    int64_t slot = -1;
    if (!is_q) {
        if (tok_idx >= num_slots) return;
        slot = slot_mapping[tok_idx * slot_stride_t];
        if (slot < 0) return;
    }

    __nv_bfloat16* dst1 = nullptr;
    if (is_q) {
        dst1 = q_out + static_cast<int64_t>(tok_idx) * q_out_stride_t + head_id * HD;
    } else if (is_k) {
        const int kh = head_id - num_q;
        const int64_t blk = slot >> blk_shift;
        const int64_t boff = slot & blk_mask;
        dst1 = kv_cache + blk * kv_stride_blk + kh * kv_stride_h + boff * kv_stride_slot;
    } else {
        const int vh = head_id - (num_q + num_kv);
        const int64_t blk = slot >> blk_shift;
        const int64_t boff = slot & blk_mask;
        dst1 = kv_cache + blk * kv_stride_blk + vh * kv_stride_h + boff * kv_stride_slot + HD;
    }
    __nv_bfloat16* dst2 = dst1 + HALF;

    const int src_head = (!is_q && !is_k && k_eq_v) ? (head_id - num_kv) : head_id;
    const __nv_bfloat16* base_in = qkv + static_cast<int64_t>(tok_idx) * qkv_stride_t + src_head * HD;

    float x1f[VEC], x2f[VEC];
    float sq = 0.f;
    if constexpr (HD == 256) {
        uint2 u1 = ld_cs_u64(reinterpret_cast<const uint2*>(base_in) + lane);
        uint2 u2 = ld_cs_u64(reinterpret_cast<const uint2*>(base_in + HALF) + lane);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x1f[j] = __bfloat162float(b1[j]);
            x2f[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1f[j], x1f[j], sq);
            sq = fmaf(x2f[j], x2f[j], sq);
        }
    } else {
        int4 u1 = ld_cs_int4(reinterpret_cast<const int4*>(base_in) + lane);
        int4 u2 = ld_cs_int4(reinterpret_cast<const int4*>(base_in + HALF) + lane);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x1f[j] = __bfloat162float(b1[j]);
            x2f[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1f[j], x1f[j], sq);
            sq = fmaf(x2f[j], x2f[j], sq);
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
    }
    const float inv_rms = rsqrtf(fmaf(sq, INV_HD, eps));

    if (is_q || is_k) {
        const __nv_bfloat16* w_ptr = is_q ? q_weight : k_weight;
        const int64_t pos = positions[tok_idx * pos_stride_t];
        const __nv_bfloat16* cs_base = cos_sin + pos * cos_sin_stride_t;
        if constexpr (HD == 256) {
            uint2 uw1_256 = __ldg(reinterpret_cast<const uint2*>(w_ptr) + lane);
            uint2 uw2_256 = __ldg(reinterpret_cast<const uint2*>(w_ptr + HALF) + lane);
            uint2 ucs1_256 = __ldg(reinterpret_cast<const uint2*>(cs_base) + lane);
            uint2 ucs2_256 = __ldg(reinterpret_cast<const uint2*>(cs_base + HALF) + lane);
            const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1_256);
            const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2_256);
            const __nv_bfloat16* bc  = reinterpret_cast<const __nv_bfloat16*>(&ucs1_256);
            const __nv_bfloat16* bs  = reinterpret_cast<const __nv_bfloat16*>(&ucs2_256);
            bf16x4 o1, o2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float n1 = x1f[j] * inv_rms * __bfloat162float(bw1[j]);
                float n2 = x2f[j] * inv_rms * __bfloat162float(bw2[j]);
                float c  = __bfloat162float(bc[j]);
                float s  = __bfloat162float(bs[j]);
                o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
                o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            }
            st_cs_u64(reinterpret_cast<uint2*>(dst1) + lane, *reinterpret_cast<const uint2*>(&o1));
            st_cs_u64(reinterpret_cast<uint2*>(dst2) + lane, *reinterpret_cast<const uint2*>(&o2));
        } else {
            int4 uw1_512 = __ldg(reinterpret_cast<const int4*>(w_ptr) + lane);
            int4 uw2_512 = __ldg(reinterpret_cast<const int4*>(w_ptr + HALF) + lane);
            int4 ucs1_512 = __ldg(reinterpret_cast<const int4*>(cs_base) + lane);
            int4 ucs2_512 = __ldg(reinterpret_cast<const int4*>(cs_base + HALF) + lane);
            const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1_512);
            const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2_512);
            const __nv_bfloat16* bc  = reinterpret_cast<const __nv_bfloat16*>(&ucs1_512);
            const __nv_bfloat16* bs  = reinterpret_cast<const __nv_bfloat16*>(&ucs2_512);
            bf16x8 o1, o2;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float n1 = x1f[j] * inv_rms * __bfloat162float(bw1[j]);
                float n2 = x2f[j] * inv_rms * __bfloat162float(bw2[j]);
                float c  = __bfloat162float(bc[j]);
                float s  = __bfloat162float(bs[j]);
                o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
                o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            }
            st_cs_int4(reinterpret_cast<int4*>(dst1) + lane, *reinterpret_cast<const int4*>(&o1));
            st_cs_int4(reinterpret_cast<int4*>(dst2) + lane, *reinterpret_cast<const int4*>(&o2));
        }
    } else {
        if constexpr (HD == 256) {
            bf16x4 o1, o2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o1.v[j] = __float2bfloat16_rn(x1f[j] * inv_rms);
                o2.v[j] = __float2bfloat16_rn(x2f[j] * inv_rms);
            }
            st_cs_u64(reinterpret_cast<uint2*>(dst1) + lane, *reinterpret_cast<const uint2*>(&o1));
            st_cs_u64(reinterpret_cast<uint2*>(dst2) + lane, *reinterpret_cast<const uint2*>(&o2));
        } else {
            bf16x8 o1, o2;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                o1.v[j] = __float2bfloat16_rn(x1f[j] * inv_rms);
                o2.v[j] = __float2bfloat16_rn(x2f[j] * inv_rms);
            }
            st_cs_int4(reinterpret_cast<int4*>(dst1) + lane, *reinterpret_cast<const int4*>(&o1));
            st_cs_int4(reinterpret_cast<int4*>(dst2) + lane, *reinterpret_cast<const int4*>(&o2));
        }
    }
}


__device__ __forceinline__ void st_wb_u64(uint2* ptr, const uint2& v) {
    asm volatile("st.global.wb.v2.u32 [%0], {%1,%2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void st_wt_int4(int4* ptr, const int4& v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_wb_int4(int4* ptr, const int4& v) {
    asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <bool USE_CS>
__device__ __forceinline__ void st_u64_mode(uint2* ptr, const uint2& v) {
    if constexpr (USE_CS) st_cs_u64(ptr, v);
    else st_wb_u64(ptr, v);
}

template <bool USE_CS>
__device__ __forceinline__ void st_i4_mode(int4* ptr, const int4& v) {
    if constexpr (USE_CS) st_cs_int4(ptr, v);
    else st_wb_int4(ptr, v);
}

// Prefill Sliding HD=256 (nq=16, nkv=8, k_eq_v=0): 1 warp processes (Q[h8], Q[h8+8], K[h8], V[h8])
// Low-reg uint2 weights pinned in regs, pos/slot/cos_sin loaded ONCE per 4 heads, st.global.wb.
// Strictly 0-ULP bit-exact vs qkv_norm_rope_cache_sm90_stream_fast_kernel<256, 4>.
template <int WARPS, bool USE_CS = false, int NKV_SHIFT = 3>
__global__ __launch_bounds__(WARPS * 32)
void qkv_norm_rope_cache_hd256_4h_wb_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const __nv_bfloat16* __restrict__ cos_sin,
    const int64_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kv_cache,
    int64_t qkv_st, int64_t pos_st, int64_t slot_st, int64_t qo_st, int64_t cs_st,
    int64_t kv_sblk, int64_t kv_sh, int64_t kv_ss,
    int num_tokens, int num_slots, int blk_shift, int blk_mask, float eps)
{
    constexpr int HD = 256, HALF = 128;
    constexpr float INV_HD = 1.0f / 256.0f;
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * WARPS + (threadIdx.x >> 5);
    constexpr int NKV = 1 << NKV_SHIFT;
    const int tok = gw >> NKV_SHIFT;
    if (tok >= num_tokens) return;
    const int h8 = gw & (NKV - 1);

    const __nv_bfloat16* in_t = qkv + static_cast<int64_t>(tok) * qkv_st;
    __nv_bfloat16* qo_t = q_out + static_cast<int64_t>(tok) * qo_st;

    const __nv_bfloat16* p_q0 = in_t + h8 * HD;
    const __nv_bfloat16* p_q1 = in_t + (h8 + NKV) * HD;
    uint2 q0_1 = ld_cs_u64(reinterpret_cast<const uint2*>(p_q0) + lane);
    uint2 q0_2 = ld_cs_u64(reinterpret_cast<const uint2*>(p_q0 + HALF) + lane);
    uint2 q1_1 = ld_cs_u64(reinterpret_cast<const uint2*>(p_q1) + lane);
    uint2 q1_2 = ld_cs_u64(reinterpret_cast<const uint2*>(p_q1 + HALF) + lane);

    uint2 uqw1 = __ldg(reinterpret_cast<const uint2*>(q_weight) + lane);
    uint2 uqw2 = __ldg(reinterpret_cast<const uint2*>(q_weight + HALF) + lane);
    uint2 ukw1 = __ldg(reinterpret_cast<const uint2*>(k_weight) + lane);
    uint2 ukw2 = __ldg(reinterpret_cast<const uint2*>(k_weight + HALF) + lane);

    const int64_t pos = __ldg(positions + tok * pos_st);
    const __nv_bfloat16* cs_base = cos_sin + pos * cs_st;
    uint2 ucs1 = __ldg(reinterpret_cast<const uint2*>(cs_base) + lane);
    uint2 ucs2 = __ldg(reinterpret_cast<const uint2*>(cs_base + HALF) + lane);
    const int64_t slot = (tok < num_slots) ? __ldg(slot_mapping + tok * slot_st) : -1;

    const __nv_bfloat16* bc = reinterpret_cast<const __nv_bfloat16*>(&ucs1);
    const __nv_bfloat16* bs = reinterpret_cast<const __nv_bfloat16*>(&ucs2);
    const __nv_bfloat16* bqw1 = reinterpret_cast<const __nv_bfloat16*>(&uqw1);
    const __nv_bfloat16* bqw2 = reinterpret_cast<const __nv_bfloat16*>(&uqw2);
    const __nv_bfloat16* bkw1 = reinterpret_cast<const __nv_bfloat16*>(&ukw1);
    const __nv_bfloat16* bkw2 = reinterpret_cast<const __nv_bfloat16*>(&ukw2);

    {
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&q0_1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&q0_2);
        float x1[4], x2[4], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x4 o1, o2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bqw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bqw2[j]);
            float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
        }
        __nv_bfloat16* d = qo_t + h8 * HD;
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(d) + lane, *reinterpret_cast<const uint2*>(&o1));
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(d + HALF) + lane, *reinterpret_cast<const uint2*>(&o2));
    }

    uint2 k_1, k_2, v_1, v_2;
    if (slot >= 0) {
        const __nv_bfloat16* p_k = in_t + (2 * NKV + h8) * HD;
        const __nv_bfloat16* p_v = in_t + (3 * NKV + h8) * HD;
        k_1 = ld_cs_u64(reinterpret_cast<const uint2*>(p_k) + lane);
        k_2 = ld_cs_u64(reinterpret_cast<const uint2*>(p_k + HALF) + lane);
        v_1 = ld_cs_u64(reinterpret_cast<const uint2*>(p_v) + lane);
        v_2 = ld_cs_u64(reinterpret_cast<const uint2*>(p_v + HALF) + lane);
    }

    {
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&q1_1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&q1_2);
        float x1[4], x2[4], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x4 o1, o2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bqw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bqw2[j]);
            float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
        }
        __nv_bfloat16* d = qo_t + (h8 + NKV) * HD;
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(d) + lane, *reinterpret_cast<const uint2*>(&o1));
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(d + HALF) + lane, *reinterpret_cast<const uint2*>(&o2));
    }

    if (slot >= 0) {
        const int64_t blk = slot >> blk_shift;
        const int64_t boff = slot & blk_mask;
        __nv_bfloat16* dk = kv_cache + blk * kv_sblk + h8 * kv_sh + boff * kv_ss;
        {
            const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&k_1);
            const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&k_2);
            float x1[4], x2[4], sq = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
                sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
            float ir = rsqrtf(fmaf(sq, INV_HD, eps));
            bf16x4 o1, o2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float n1 = x1[j] * ir * __bfloat162float(bkw1[j]);
                float n2 = x2[j] * ir * __bfloat162float(bkw2[j]);
                float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
                o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
                o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            }
            st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(dk) + lane, *reinterpret_cast<const uint2*>(&o1));
            st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(dk + HALF) + lane, *reinterpret_cast<const uint2*>(&o2));
        }
        {
            const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&v_1);
            const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&v_2);
            float x1[4], x2[4], sq = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
                sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
            float ir = rsqrtf(fmaf(sq, INV_HD, eps));
            bf16x4 o1, o2;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o1.v[j] = __float2bfloat16_rn(x1[j] * ir);
                o2.v[j] = __float2bfloat16_rn(x2[j] * ir);
            }
            __nv_bfloat16* dv = dk + HD;
            st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(dv) + lane, *reinterpret_cast<const uint2*>(&o1));
            st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(dv + HALF) + lane, *reinterpret_cast<const uint2*>(&o2));
        }
    }
}


// Prefill Sliding HD=256 (nq=16, nkv=8, k_eq_v=0) pure-prefill lossless tail-only KV cache:
// Writes Q, K, V in-place into qkv[0..num_actual_tokens-1, :8192] (eliminating q_out traffic)
// and writes only the final win_keep (= window_left + 1 = 1024) tokens of each request to
// paged LBNHC kv_cache (tokens outside [req_end - win_keep, req_end) are mathematically outside
// the causal sliding window for every future step when prefix caching is disabled).
// Strictly 0-ULP bit-exact on both prefill (contiguous FA3 page_table=None) and subsequent decode/chunk steps.
template <int WARPS, bool USE_CS = false, int NKV_SHIFT = 3>
__global__ __launch_bounds__(WARPS * 32)
void qkv_norm_rope_cache_hd256_4h_tail_inplace_kernel(
    __nv_bfloat16* __restrict__ qkv,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const __nv_bfloat16* __restrict__ cos_sin,
    const int64_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ kv_cache,
    const int32_t* __restrict__ cu_seqlens_q,
    int num_reqs,
    int win_keep,
    int64_t qkv_st,
    int64_t pos_st,
    int64_t slot_st,
    int64_t cs_st,
    int64_t kv_sblk,
    int64_t kv_sh,
    int64_t kv_ss,
    int num_actual_tokens,
    int num_slots,
    int blk_shift,
    int blk_mask,
    float eps)
{
    constexpr int HD = 256, HALF = 128;
    constexpr float INV_HD = 1.0f / 256.0f;
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * WARPS + (threadIdx.x >> 5);
    constexpr int NKV = 1 << NKV_SHIFT;
    const int tok = gw >> NKV_SHIFT;
    if (tok >= num_actual_tokens) return;
    const int h8 = gw & (NKV - 1);

    __nv_bfloat16* in_t = qkv + static_cast<int64_t>(tok) * qkv_st;
    __nv_bfloat16* p_q0 = in_t + h8 * HD;
    __nv_bfloat16* p_q1 = in_t + (h8 + NKV) * HD;
    __nv_bfloat16* p_k  = in_t + (2 * NKV + h8) * HD;
    __nv_bfloat16* p_v  = in_t + (3 * NKV + h8) * HD;

    uint2 q0_1 = ld_cs_u64(reinterpret_cast<const uint2*>(p_q0) + lane);
    uint2 q0_2 = ld_cs_u64(reinterpret_cast<const uint2*>(p_q0 + HALF) + lane);
    uint2 q1_1 = ld_cs_u64(reinterpret_cast<const uint2*>(p_q1) + lane);
    uint2 q1_2 = ld_cs_u64(reinterpret_cast<const uint2*>(p_q1 + HALF) + lane);

    uint2 uqw1 = __ldg(reinterpret_cast<const uint2*>(q_weight) + lane);
    uint2 uqw2 = __ldg(reinterpret_cast<const uint2*>(q_weight + HALF) + lane);
    uint2 ukw1 = __ldg(reinterpret_cast<const uint2*>(k_weight) + lane);
    uint2 ukw2 = __ldg(reinterpret_cast<const uint2*>(k_weight + HALF) + lane);

    const int64_t pos = __ldg(positions + tok * pos_st);
    const __nv_bfloat16* cs_base = cos_sin + pos * cs_st;
    uint2 ucs1 = __ldg(reinterpret_cast<const uint2*>(cs_base) + lane);
    uint2 ucs2 = __ldg(reinterpret_cast<const uint2*>(cs_base + HALF) + lane);

    int req_end = num_actual_tokens;
    for (int r = 0; r < num_reqs; ++r) {
        int e = __ldg(cu_seqlens_q + r + 1);
        if (tok < e) {
            req_end = e;
            break;
        }
    }
    const bool in_tail = (tok >= req_end - win_keep) && (tok < num_slots);
    const int64_t slot = in_tail ? __ldg(slot_mapping + tok * slot_st) : -1;

    const __nv_bfloat16* bc = reinterpret_cast<const __nv_bfloat16*>(&ucs1);
    const __nv_bfloat16* bs = reinterpret_cast<const __nv_bfloat16*>(&ucs2);
    const __nv_bfloat16* bqw1 = reinterpret_cast<const __nv_bfloat16*>(&uqw1);
    const __nv_bfloat16* bqw2 = reinterpret_cast<const __nv_bfloat16*>(&uqw2);
    const __nv_bfloat16* bkw1 = reinterpret_cast<const __nv_bfloat16*>(&ukw1);
    const __nv_bfloat16* bkw2 = reinterpret_cast<const __nv_bfloat16*>(&ukw2);

    {
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&q0_1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&q0_2);
        float x1[4], x2[4], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x4 o1, o2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bqw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bqw2[j]);
            float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
        }
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(p_q0) + lane, *reinterpret_cast<const uint2*>(&o1));
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(p_q0 + HALF) + lane, *reinterpret_cast<const uint2*>(&o2));
    }

    uint2 k_1 = ld_cs_u64(reinterpret_cast<const uint2*>(p_k) + lane);
    uint2 k_2 = ld_cs_u64(reinterpret_cast<const uint2*>(p_k + HALF) + lane);
    uint2 v_1 = ld_cs_u64(reinterpret_cast<const uint2*>(p_v) + lane);
    uint2 v_2 = ld_cs_u64(reinterpret_cast<const uint2*>(p_v + HALF) + lane);

    {
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&q1_1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&q1_2);
        float x1[4], x2[4], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x4 o1, o2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bqw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bqw2[j]);
            float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
        }
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(p_q1) + lane, *reinterpret_cast<const uint2*>(&o1));
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(p_q1 + HALF) + lane, *reinterpret_cast<const uint2*>(&o2));
    }

    __nv_bfloat16* dk = nullptr;
    if (slot >= 0) {
        const int64_t blk = slot >> blk_shift;
        const int64_t boff = slot & blk_mask;
        dk = kv_cache + blk * kv_sblk + h8 * kv_sh + boff * kv_ss;
    }

    {
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&k_1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&k_2);
        float x1[4], x2[4], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x4 o1, o2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bkw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bkw2[j]);
            float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
        }
        uint2 vu1 = *reinterpret_cast<const uint2*>(&o1);
        uint2 vu2 = *reinterpret_cast<const uint2*>(&o2);
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(p_k) + lane, vu1);
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(p_k + HALF) + lane, vu2);
        if (dk) {
            st_cs_u64(reinterpret_cast<uint2*>(dk) + lane, vu1);
            st_cs_u64(reinterpret_cast<uint2*>(dk + HALF) + lane, vu2);
        }
    }

    {
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&v_1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&v_2);
        float x1[4], x2[4], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x4 o1, o2;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            o1.v[j] = __float2bfloat16_rn(x1[j] * ir);
            o2.v[j] = __float2bfloat16_rn(x2[j] * ir);
        }
        uint2 vu1 = *reinterpret_cast<const uint2*>(&o1);
        uint2 vu2 = *reinterpret_cast<const uint2*>(&o2);
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(p_v) + lane, vu1);
        st_u64_mode<USE_CS>(reinterpret_cast<uint2*>(p_v + HALF) + lane, vu2);
        if (dk) {
            __nv_bfloat16* dv = dk + HD;
            st_cs_u64(reinterpret_cast<uint2*>(dv) + lane, vu1);
            st_cs_u64(reinterpret_cast<uint2*>(dv + HALF) + lane, vu2);
        }
    }
}

// Prefill Global HD=512 (nq=16, nkv=2, k_eq_v=1): 1 CTA = 1 token = 9 warps (0 integer div!).
// Warps 0..7 process (Q[w], Q[w+8]); warp 8 fuses (K[0]+V[0], K[1]+V[1]) reading K once.
// Strictly 0-ULP bit-exact vs qkv_norm_rope_cache_sm90_stream_fast_kernel<512, 4>.
// Balanced 10-warps/token power-of-2 CTA Prefill Global HD=512 (nq=16, nkv=2, k_eq_v=1):
// Warps 0..7 process (Q[w], Q[w+8]); warp 8 processes (K[0]+V[0]); warp 9 processes (K[1]+V[1]).
// Strictly 0-ULP bit-exact vs qkv_norm_rope_cache_hd512_9w2h_wt_kernel (`eval-56cebacb6761`).
template <int WARPS, bool USE_CS, int NQ_HALF = 8, int NKV = 2>
__global__ __launch_bounds__(WARPS * 32)
void qkv_norm_rope_cache_hd512_10wpt_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const __nv_bfloat16* __restrict__ cos_sin,
    const int64_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kv_cache,
    int64_t qkv_st, int64_t pos_st, int64_t slot_st, int64_t qo_st, int64_t cs_st,
    int64_t kv_sblk, int64_t kv_sh, int64_t kv_ss,
    int num_tokens, int num_slots, int blk_shift, int blk_mask, float eps)
{
    constexpr int HD = 512, HALF = 256;
    constexpr float INV_HD = 1.0f / 512.0f;
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * WARPS + (threadIdx.x >> 5);
    constexpr int WPT = NQ_HALF + NKV;
    const int tok = gw / WPT;
    if (tok >= num_tokens) return;
    const int w = gw - tok * WPT;

    const __nv_bfloat16* in_t = qkv + static_cast<int64_t>(tok) * qkv_st;
    const int64_t pos = __ldg(positions + tok * pos_st);
    const __nv_bfloat16* csb = cos_sin + pos * cs_st;
    int4 ucs1 = __ldg(reinterpret_cast<const int4*>(csb) + lane);
    int4 ucs2 = __ldg(reinterpret_cast<const int4*>(csb + HALF) + lane);
    const __nv_bfloat16* bc = reinterpret_cast<const __nv_bfloat16*>(&ucs1);
    const __nv_bfloat16* bs = reinterpret_cast<const __nv_bfloat16*>(&ucs2);

    if (w < NQ_HALF) {
        int4 uw1 = __ldg(reinterpret_cast<const int4*>(q_weight) + lane);
        int4 uw2 = __ldg(reinterpret_cast<const int4*>(q_weight + HALF) + lane);
        const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1);
        const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int hid = w + k * NQ_HALF;
            const __nv_bfloat16* bi = in_t + hid * HD;
            int4 u1 = ld_cs_int4(reinterpret_cast<const int4*>(bi) + lane);
            int4 u2 = ld_cs_int4(reinterpret_cast<const int4*>(bi + HALF) + lane);
            const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
            const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
            float x1[8], x2[8], sq = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
                sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
            float ir = rsqrtf(fmaf(sq, INV_HD, eps));
            bf16x8 o1, o2;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float n1 = x1[j] * ir * __bfloat162float(bw1[j]);
                float n2 = x2[j] * ir * __bfloat162float(bw2[j]);
                float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
                o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
                o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            }
            __nv_bfloat16* dst = q_out + static_cast<int64_t>(tok) * qo_st + hid * HD;
            st_i4_mode<USE_CS>(reinterpret_cast<int4*>(dst) + lane, *reinterpret_cast<const int4*>(&o1));
            st_i4_mode<USE_CS>(reinterpret_cast<int4*>(dst + HALF) + lane, *reinterpret_cast<const int4*>(&o2));
        }
    } else {
        if (tok >= num_slots) return;
        int64_t slot = __ldg(slot_mapping + tok * slot_st);
        if (slot < 0) return;
        int4 uw1 = __ldg(reinterpret_cast<const int4*>(k_weight) + lane);
        int4 uw2 = __ldg(reinterpret_cast<const int4*>(k_weight + HALF) + lane);
        const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1);
        const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2);
        int64_t blk = slot >> blk_shift, boff = slot & blk_mask;
        int kh = w - NQ_HALF;
        const __nv_bfloat16* bi = in_t + (2 * NQ_HALF + kh) * HD;
        int4 u1 = ld_cs_int4(reinterpret_cast<const int4*>(bi) + lane);
        int4 u2 = ld_cs_int4(reinterpret_cast<const int4*>(bi + HALF) + lane);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        float x1[8], x2[8], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x8 o1, o2, v1, v2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bw2[j]);
            float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            v1.v[j] = __float2bfloat16_rn(x1[j] * ir);
            v2.v[j] = __float2bfloat16_rn(x2[j] * ir);
        }
        __nv_bfloat16* dk = kv_cache + blk * kv_sblk + kh * kv_sh + boff * kv_ss;
        st_i4_mode<USE_CS>(reinterpret_cast<int4*>(dk) + lane, *reinterpret_cast<const int4*>(&o1));
        st_i4_mode<USE_CS>(reinterpret_cast<int4*>(dk + HALF) + lane, *reinterpret_cast<const int4*>(&o2));
        st_i4_mode<USE_CS>(reinterpret_cast<int4*>(dk + HD) + lane, *reinterpret_cast<const int4*>(&v1));
        st_i4_mode<USE_CS>(reinterpret_cast<int4*>(dk + HD + HALF) + lane, *reinterpret_cast<const int4*>(&v2));
    }
}

__global__ __launch_bounds__(288)
void qkv_norm_rope_cache_hd512_9w2h_wt_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const __nv_bfloat16* __restrict__ cos_sin,
    const int64_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kv_cache,
    int64_t qkv_st, int64_t pos_st, int64_t slot_st, int64_t qo_st, int64_t cs_st,
    int64_t kv_sblk, int64_t kv_sh, int64_t kv_ss,
    int num_tokens, int num_slots, int blk_shift, int blk_mask, float eps)
{
    constexpr int HD = 512, HALF = 256;
    constexpr float INV_HD = 1.0f / 512.0f;
    const int tok = blockIdx.x;
    const int w = threadIdx.x >> 5;  // 0..8
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* in_t = qkv + static_cast<int64_t>(tok) * qkv_st;
    const int64_t pos = __ldg(positions + tok * pos_st);
    const __nv_bfloat16* csb = cos_sin + pos * cs_st;
    int4 ucs1 = __ldg(reinterpret_cast<const int4*>(csb) + lane);
    int4 ucs2 = __ldg(reinterpret_cast<const int4*>(csb + HALF) + lane);
    const __nv_bfloat16* bc = reinterpret_cast<const __nv_bfloat16*>(&ucs1);
    const __nv_bfloat16* bs = reinterpret_cast<const __nv_bfloat16*>(&ucs2);

    if (w < 8) {
        int4 uw1 = __ldg(reinterpret_cast<const int4*>(q_weight) + lane);
        int4 uw2 = __ldg(reinterpret_cast<const int4*>(q_weight + HALF) + lane);
        const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1);
        const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int hid = w + k * 8;
            const __nv_bfloat16* bi = in_t + hid * HD;
            int4 u1 = ld_cs_int4(reinterpret_cast<const int4*>(bi) + lane);
            int4 u2 = ld_cs_int4(reinterpret_cast<const int4*>(bi + HALF) + lane);
            const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
            const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
            float x1[8], x2[8], sq = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
                sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
            float ir = rsqrtf(fmaf(sq, INV_HD, eps));
            bf16x8 o1, o2;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float n1 = x1[j] * ir * __bfloat162float(bw1[j]);
                float n2 = x2[j] * ir * __bfloat162float(bw2[j]);
                float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
                o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
                o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            }
            __nv_bfloat16* dst = q_out + static_cast<int64_t>(tok) * qo_st + hid * HD;
            st_wt_int4(reinterpret_cast<int4*>(dst) + lane, *reinterpret_cast<const int4*>(&o1));
            st_wt_int4(reinterpret_cast<int4*>(dst + HALF) + lane, *reinterpret_cast<const int4*>(&o2));
        }
    } else {
        if (tok >= num_slots) return;
        int64_t slot = __ldg(slot_mapping + tok * slot_st);
        if (slot < 0) return;
        int4 uw1 = __ldg(reinterpret_cast<const int4*>(k_weight) + lane);
        int4 uw2 = __ldg(reinterpret_cast<const int4*>(k_weight + HALF) + lane);
        const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1);
        const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2);
        int64_t blk = slot >> blk_shift, boff = slot & blk_mask;
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const __nv_bfloat16* bi = in_t + (16 + kh) * HD;
            int4 u1 = ld_cs_int4(reinterpret_cast<const int4*>(bi) + lane);
            int4 u2 = ld_cs_int4(reinterpret_cast<const int4*>(bi + HALF) + lane);
            const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
            const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
            float x1[8], x2[8], sq = 0.f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
                sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
            }
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
            float ir = rsqrtf(fmaf(sq, INV_HD, eps));
            bf16x8 o1, o2, v1, v2;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float n1 = x1[j] * ir * __bfloat162float(bw1[j]);
                float n2 = x2[j] * ir * __bfloat162float(bw2[j]);
                float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
                o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
                o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
                v1.v[j] = __float2bfloat16_rn(x1[j] * ir);
                v2.v[j] = __float2bfloat16_rn(x2[j] * ir);
            }
            __nv_bfloat16* dk = kv_cache + blk * kv_sblk + kh * kv_sh + boff * kv_ss;
            st_wt_int4(reinterpret_cast<int4*>(dk) + lane, *reinterpret_cast<const int4*>(&o1));
            st_wt_int4(reinterpret_cast<int4*>(dk + HALF) + lane, *reinterpret_cast<const int4*>(&o2));
            st_wt_int4(reinterpret_cast<int4*>(dk + HD) + lane, *reinterpret_cast<const int4*>(&v1));
            st_wt_int4(reinterpret_cast<int4*>(dk + HD + HALF) + lane, *reinterpret_cast<const int4*>(&v2));
        }
    }
}


// Lossless 0-ULP K-only (k_eq_v: writes K + V from K source) hd=512, nkv=2 kernel
// Exact math copy of warp 8 in qkv_norm_rope_cache_hd512_9w2h_wt_kernel (4 warps/CTA = 4 toks/CTA).
__global__ __launch_bounds__(128)
void k_only_norm_rope_cache_hd512_keqv_kernel(
    const __nv_bfloat16* __restrict__ k_raw,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ k_weight,
    const __nv_bfloat16* __restrict__ cos_sin,
    const int64_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ kv_cache,
    int64_t k_st, int64_t pos_st, int64_t slot_st, int64_t cs_st,
    int64_t kv_sblk, int64_t kv_sh, int64_t kv_ss,
    int num_tokens, int num_slots, int blk_shift, int blk_mask, float eps)
{
    constexpr int HD = 512, HALF = 256;
    constexpr float INV_HD = 1.0f / 512.0f;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x * 4 + w;
    if (tok >= num_tokens || tok >= num_slots) return;
    int64_t slot = __ldg(slot_mapping + tok * slot_st);
    if (slot < 0) return;

    const int64_t pos = __ldg(positions + tok * pos_st);
    const __nv_bfloat16* csb = cos_sin + pos * cs_st;
    int4 ucs1 = __ldg(reinterpret_cast<const int4*>(csb) + lane);
    int4 ucs2 = __ldg(reinterpret_cast<const int4*>(csb + HALF) + lane);
    const __nv_bfloat16* bc = reinterpret_cast<const __nv_bfloat16*>(&ucs1);
    const __nv_bfloat16* bs = reinterpret_cast<const __nv_bfloat16*>(&ucs2);

    int4 uw1 = __ldg(reinterpret_cast<const int4*>(k_weight) + lane);
    int4 uw2 = __ldg(reinterpret_cast<const int4*>(k_weight + HALF) + lane);
    const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1);
    const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2);

    const __nv_bfloat16* in_t = k_raw + static_cast<int64_t>(tok) * k_st;
    int64_t blk = slot >> blk_shift, boff = slot & blk_mask;
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const __nv_bfloat16* bi = in_t + kh * HD;
        int4 u1 = ld_cs_int4(reinterpret_cast<const int4*>(bi) + lane);
        int4 u2 = ld_cs_int4(reinterpret_cast<const int4*>(bi + HALF) + lane);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        float x1[8], x2[8], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x8 o1, o2, v1, v2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bw2[j]);
            float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            v1.v[j] = __float2bfloat16_rn(x1[j] * ir);
            v2.v[j] = __float2bfloat16_rn(x2[j] * ir);
        }
        __nv_bfloat16* dk = kv_cache + blk * kv_sblk + kh * kv_sh + boff * kv_ss;
        st_wt_int4(reinterpret_cast<int4*>(dk) + lane, *reinterpret_cast<const int4*>(&o1));
        st_wt_int4(reinterpret_cast<int4*>(dk + HALF) + lane, *reinterpret_cast<const int4*>(&o2));
        st_wt_int4(reinterpret_cast<int4*>(dk + HD) + lane, *reinterpret_cast<const int4*>(&v1));
        st_wt_int4(reinterpret_cast<int4*>(dk + HD + HALF) + lane, *reinterpret_cast<const int4*>(&v2));
    }
}

// Lossless 0-ULP Q-only hd=512, nq=16 kernel (exact math copy of warps 0..7 in 9w2h_wt).
__global__ __launch_bounds__(256)
void q_only_norm_rope_hd512_kernel(
    const __nv_bfloat16* __restrict__ q_raw,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ cos_sin,
    __nv_bfloat16* __restrict__ q_out,
    int64_t q_st, int64_t pos_st, int64_t qo_st, int64_t cs_st,
    float eps)
{
    constexpr int HD = 512, HALF = 256;
    constexpr float INV_HD = 1.0f / 512.0f;
    const int tok = blockIdx.x;
    const int w = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* in_t = q_raw + static_cast<int64_t>(tok) * q_st;
    const int64_t pos = __ldg(positions + tok * pos_st);
    const __nv_bfloat16* csb = cos_sin + pos * cs_st;
    int4 ucs1 = __ldg(reinterpret_cast<const int4*>(csb) + lane);
    int4 ucs2 = __ldg(reinterpret_cast<const int4*>(csb + HALF) + lane);
    const __nv_bfloat16* bc = reinterpret_cast<const __nv_bfloat16*>(&ucs1);
    const __nv_bfloat16* bs = reinterpret_cast<const __nv_bfloat16*>(&ucs2);
    int4 uw1 = __ldg(reinterpret_cast<const int4*>(q_weight) + lane);
    int4 uw2 = __ldg(reinterpret_cast<const int4*>(q_weight + HALF) + lane);
    const __nv_bfloat16* bw1 = reinterpret_cast<const __nv_bfloat16*>(&uw1);
    const __nv_bfloat16* bw2 = reinterpret_cast<const __nv_bfloat16*>(&uw2);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        int hid = w + k * 8;
        const __nv_bfloat16* bi = in_t + hid * HD;
        int4 u1 = ld_cs_int4(reinterpret_cast<const int4*>(bi) + lane);
        int4 u2 = ld_cs_int4(reinterpret_cast<const int4*>(bi + HALF) + lane);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        float x1[8], x2[8], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x1[j] = __bfloat162float(b1[j]); x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq); sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x8 o1, o2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bw2[j]);
            float c = __bfloat162float(bc[j]), s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
        }
        __nv_bfloat16* dst = q_out + static_cast<int64_t>(tok) * qo_st + hid * HD;
        st_wt_int4(reinterpret_cast<int4*>(dst) + lane, *reinterpret_cast<const int4*>(&o1));
        st_wt_int4(reinterpret_cast<int4*>(dst + HALF) + lane, *reinterpret_cast<const int4*>(&o2));
    }
}

}  // namespace gemma4_qkv_sm90

void launch_qkv_norm_rope_cache_sm90(
    torch::Tensor qkv,
    torch::Tensor positions,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor cos_sin,
    torch::Tensor slot_mapping,
    torch::Tensor q_out,
    torch::Tensor kv_cache,
    double eps) {
    int num_tokens = static_cast<int>(qkv.size(0));
    if (num_tokens == 0) return;
    int64_t num_q = q_out.size(1);
    int64_t head_dim = q_out.size(2);
    int64_t num_kv = kv_cache.size(1);
    int64_t block_size = kv_cache.size(2);
    int64_t k_eq_v = (qkv.size(1) == (num_q + num_kv) * head_dim) ? 1 : 0;
    int num_slots = static_cast<int>(slot_mapping.size(0));
    int total_work = num_tokens * static_cast<int>(num_q + 2 * num_kv);
    int warps_per_blk = (num_tokens <= 4) ? 2 : 4;
    int threads = warps_per_blk * 32;
    int blocks = (total_work + warps_per_blk - 1) / warps_per_blk;
    auto stream = at::cuda::getCurrentCUDAStream();

    auto* qkv_p = reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr<at::BFloat16>());
    auto* pos_p = positions.data_ptr<int64_t>();
    auto* qw_p  = reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr<at::BFloat16>());
    auto* kw_p  = reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr<at::BFloat16>());
    auto* cs_p  = reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr<at::BFloat16>());
    auto* sm_p  = slot_mapping.data_ptr<int64_t>();
    auto* qo_p  = reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr<at::BFloat16>());
    auto* kv_p  = reinterpret_cast<__nv_bfloat16*>(kv_cache.data_ptr<at::BFloat16>());

    int64_t qkv_st = qkv.stride(0);
    int64_t pos_st = positions.stride(0);
    int64_t slot_st = slot_mapping.stride(0);
    int64_t qo_st = q_out.stride(0);
    int64_t cs_st = cos_sin.stride(0);
    int64_t kv_sblk = kv_cache.stride(0);
    int64_t kv_sh = kv_cache.stride(1);
    int64_t kv_ss = kv_cache.stride(2);
    float eps_f = static_cast<float>(eps);

    const int bs_i = static_cast<int>(block_size);
    const bool bs_pow2 = (bs_i > 0) && ((bs_i & (bs_i - 1)) == 0);
    const int blk_shift = bs_pow2 ? __builtin_ctz(static_cast<unsigned>(bs_i)) : 0;
    const int blk_mask = bs_i - 1;
    if (head_dim == 256) {
        if (num_tokens >= 4096 && bs_pow2 && num_q == 32 && num_kv == 16 && k_eq_v == 0) {
            int blks_4h = (num_tokens * 16 + 3) / 4;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd256_4h_wb_kernel<4, true, 4><<<blks_4h, 128, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, blk_shift, blk_mask, eps_f);
        } else if (num_tokens >= 256 && bs_pow2 && num_q == 32 && num_kv == 16 && k_eq_v == 0) {
            int blks_4h = (num_tokens * 16 + 1) / 2;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd256_4h_wb_kernel<2, false, 4><<<blks_4h, 64, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, blk_shift, blk_mask, eps_f);
        } else if (num_tokens >= 4096 && bs_pow2 && num_q == 16 && num_kv == 8 && k_eq_v == 0) {
            int blks_4h = (num_tokens * 8 + 3) / 4;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd256_4h_wb_kernel<4, true><<<blks_4h, 128, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, blk_shift, blk_mask, eps_f);
        } else if (num_tokens >= 256 && bs_pow2 && num_q == 16 && num_kv == 8 && k_eq_v == 0) {
            int blks_4h = (num_tokens * 8 + 1) / 2;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd256_4h_wb_kernel<2, false><<<blks_4h, 64, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, blk_shift, blk_mask, eps_f);
        } else if (num_tokens >= 256 && bs_pow2 && warps_per_blk == 4) {
            gemma4_qkv_sm90::qkv_norm_rope_cache_sm90_stream_fast_kernel<256, 4><<<blocks, 128, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, static_cast<int>(num_q), static_cast<int>(num_kv),
                blk_shift, blk_mask, static_cast<int>(k_eq_v), eps_f);
        } else if (num_tokens >= 256) {
            gemma4_qkv_sm90::qkv_norm_rope_cache_sm90_kernel<256, true><<<blocks, threads, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, static_cast<int>(num_q), static_cast<int>(num_kv),
                static_cast<int>(block_size), static_cast<int>(k_eq_v), eps_f);
        } else {
            gemma4_qkv_sm90::launch_pdl(
                gemma4_qkv_sm90::qkv_norm_rope_cache_sm90_kernel<256, false>,
                dim3(blocks), dim3(threads), 0, stream,
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, static_cast<int>(num_q), static_cast<int>(num_kv),
                static_cast<int>(block_size), static_cast<int>(k_eq_v), eps_f);
        }
    } else if (head_dim == 512) {
        if (num_tokens >= 4096 && bs_pow2 && num_q == 32 && num_kv == 4 && k_eq_v == 1) {
            int blks_20w = (num_tokens * 20 + 3) / 4;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd512_10wpt_kernel<4, true, 16, 4><<<blks_20w, 128, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, blk_shift, blk_mask, eps_f);
        } else if (num_tokens >= 256 && bs_pow2 && num_q == 32 && num_kv == 4 && k_eq_v == 1) {
            int blks_20w = (num_tokens * 20 + 3) / 4;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd512_10wpt_kernel<4, false, 16, 4><<<blks_20w, 128, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, blk_shift, blk_mask, eps_f);
        } else if (num_tokens >= 4096 && bs_pow2 && num_q == 16 && num_kv == 2 && k_eq_v == 1) {
            int blks_10w = (num_tokens * 10 + 3) / 4;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd512_10wpt_kernel<4, true><<<blks_10w, 128, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, blk_shift, blk_mask, eps_f);
        } else if (num_tokens >= 256 && bs_pow2 && num_q == 16 && num_kv == 2 && k_eq_v == 1) {
            int blks_10w = (num_tokens * 10 + 3) / 4;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd512_10wpt_kernel<4, false><<<blks_10w, 128, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, blk_shift, blk_mask, eps_f);
        } else if (num_tokens >= 256 && bs_pow2 && warps_per_blk == 4) {
            gemma4_qkv_sm90::qkv_norm_rope_cache_sm90_stream_fast_kernel<512, 4><<<blocks, 128, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, static_cast<int>(num_q), static_cast<int>(num_kv),
                blk_shift, blk_mask, static_cast<int>(k_eq_v), eps_f);
        } else if (num_tokens >= 256) {
            gemma4_qkv_sm90::qkv_norm_rope_cache_sm90_kernel<512, true><<<blocks, threads, 0, stream>>>(
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, static_cast<int>(num_q), static_cast<int>(num_kv),
                static_cast<int>(block_size), static_cast<int>(k_eq_v), eps_f);
        } else {
            gemma4_qkv_sm90::launch_pdl(
                gemma4_qkv_sm90::qkv_norm_rope_cache_sm90_kernel<512, false>,
                dim3(blocks), dim3(threads), 0, stream,
                qkv_p, pos_p, qw_p, kw_p, cs_p, sm_p, qo_p, kv_p,
                qkv_st, pos_st, slot_st, qo_st, cs_st, kv_sblk, kv_sh, kv_ss,
                num_tokens, num_slots, static_cast<int>(num_q), static_cast<int>(num_kv),
                static_cast<int>(block_size), static_cast<int>(k_eq_v), eps_f);
        }
    } else {
        TORCH_CHECK(false, "launch_qkv_norm_rope_cache_sm90: unsupported head_dim=", head_dim);
    }
}


void launch_qkv_norm_rope_tail_inplace_sm90(
    torch::Tensor qkv,
    torch::Tensor positions,
    torch::Tensor q_weight,
    torch::Tensor k_weight,
    torch::Tensor cos_sin,
    torch::Tensor slot_mapping,
    torch::Tensor kv_cache,
    torch::Tensor cu_seqlens_q,
    int64_t num_reqs,
    int64_t win_keep,
    int64_t num_actual_tokens,
    double eps)
{
    if (num_actual_tokens <= 0) return;
    const int64_t nkv_ti = kv_cache.size(1);
    TORCH_CHECK((nkv_ti == 8 || nkv_ti == 16) && qkv.size(1) == nkv_ti * 4 * 256 && qkv.stride(1) == 1, "tail_inplace: expected [T, nkv*1024] row-contiguous");
    TORCH_CHECK(kv_cache.size(3) == 512 && kv_cache.stride(3) == 1, "tail_inplace: expected LBNHC hd=256");
    const int bs_i = static_cast<int>(kv_cache.size(2));
    TORCH_CHECK(bs_i > 0 && ((bs_i & (bs_i - 1)) == 0), "tail_inplace: block_size must be pow2");
    const int blk_shift = __builtin_ctz(static_cast<unsigned>(bs_i));
    const int blk_mask = bs_i - 1;
    const int n_act = static_cast<int>(num_actual_tokens);
    const int n_slots = static_cast<int>(slot_mapping.size(0));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (nkv_ti == 16) {
        if (n_act >= 4096) {
            const int blks = (n_act * 16 + 3) / 4;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd256_4h_tail_inplace_kernel<4, true, 4><<<blks, 128, 0, stream>>>(
                reinterpret_cast<__nv_bfloat16*>(qkv.data_ptr()),
                positions.data_ptr<int64_t>(),
                reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr()),
                slot_mapping.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(kv_cache.data_ptr()),
                cu_seqlens_q.data_ptr<int32_t>(),
                static_cast<int>(num_reqs),
                static_cast<int>(win_keep),
                qkv.stride(0), positions.stride(0), slot_mapping.stride(0), cos_sin.stride(0),
                kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
                n_act, n_slots, blk_shift, blk_mask, static_cast<float>(eps));
        } else {
            const int blks = (n_act * 16 + 1) / 2;
            gemma4_qkv_sm90::qkv_norm_rope_cache_hd256_4h_tail_inplace_kernel<2, false, 4><<<blks, 64, 0, stream>>>(
                reinterpret_cast<__nv_bfloat16*>(qkv.data_ptr()),
                positions.data_ptr<int64_t>(),
                reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr()),
                slot_mapping.data_ptr<int64_t>(),
                reinterpret_cast<__nv_bfloat16*>(kv_cache.data_ptr()),
                cu_seqlens_q.data_ptr<int32_t>(),
                static_cast<int>(num_reqs),
                static_cast<int>(win_keep),
                qkv.stride(0), positions.stride(0), slot_mapping.stride(0), cos_sin.stride(0),
                kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
                n_act, n_slots, blk_shift, blk_mask, static_cast<float>(eps));
        }
        return;
    }
    if (n_act >= 4096) {
        gemma4_qkv_sm90::qkv_norm_rope_cache_hd256_4h_tail_inplace_kernel<8, true><<<n_act, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(qkv.data_ptr()),
            positions.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr()),
            slot_mapping.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(kv_cache.data_ptr()),
            cu_seqlens_q.data_ptr<int32_t>(),
            static_cast<int>(num_reqs),
            static_cast<int>(win_keep),
            qkv.stride(0),
            positions.stride(0),
            slot_mapping.stride(0),
            cos_sin.stride(0),
            kv_cache.stride(0),
            kv_cache.stride(1),
            kv_cache.stride(2),
            n_act,
            n_slots,
            blk_shift,
            blk_mask,
            static_cast<float>(eps));
        return;
    }
    const int blks = (n_act * 8 + 1) / 2;
    gemma4_qkv_sm90::qkv_norm_rope_cache_hd256_4h_tail_inplace_kernel<2, false><<<blks, 64, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(qkv.data_ptr()),
        positions.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr()),
        slot_mapping.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(kv_cache.data_ptr()),
        cu_seqlens_q.data_ptr<int32_t>(),
        static_cast<int>(num_reqs),
        static_cast<int>(win_keep),
        qkv.stride(0),
        positions.stride(0),
        slot_mapping.stride(0),
        cos_sin.stride(0),
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        n_act,
        n_slots,
        blk_shift,
        blk_mask,
        static_cast<float>(eps));
}


void launch_k_only_norm_rope_cache_hd512_keqv_sm90(
    torch::Tensor k_raw,
    torch::Tensor positions,
    torch::Tensor k_weight,
    torch::Tensor cos_sin,
    torch::Tensor slot_mapping,
    torch::Tensor kv_cache,
    int64_t num_actual_tokens,
    double eps) {
    TORCH_CHECK(k_raw.size(1) == 1024 && k_raw.stride(1) == 1, "k_only: expected [T, 1024] row-contiguous");
    TORCH_CHECK(kv_cache.size(1) == 2 && kv_cache.size(3) == 1024 && kv_cache.stride(3) == 1, "k_only: expected LBNHC hd=512 nkv=2");
    const int bs_i = static_cast<int>(kv_cache.size(2));
    TORCH_CHECK(bs_i > 0 && ((bs_i & (bs_i - 1)) == 0), "k_only: block_size must be pow2");
    const int blk_shift = __builtin_ctz(bs_i);
    const int blk_mask = bs_i - 1;
    const int n_act = static_cast<int>(num_actual_tokens);
    const int n_slots = static_cast<int>(slot_mapping.size(0));
    if (n_act <= 0) return;
    const int blks = (n_act + 3) >> 2;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    gemma4_qkv_sm90::k_only_norm_rope_cache_hd512_keqv_kernel<<<blks, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k_raw.data_ptr()),
        positions.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr()),
        slot_mapping.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(kv_cache.data_ptr()),
        k_raw.stride(0), positions.stride(0), slot_mapping.stride(0), cos_sin.stride(0),
        kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
        n_act, n_slots, blk_shift, blk_mask, static_cast<float>(eps));
}

void launch_q_only_norm_rope_hd512_sm90(
    torch::Tensor q_raw,
    torch::Tensor positions,
    torch::Tensor q_weight,
    torch::Tensor cos_sin,
    torch::Tensor q_out,
    double eps) {
    TORCH_CHECK(q_raw.size(1) == 8192 && q_raw.stride(1) == 1, "q_only: expected [L, 8192]");
    TORCH_CHECK(q_out.is_contiguous() && q_out.size(1) == 16 && q_out.size(2) == 512, "q_only: expected [L, 16, 512]");
    const int n_tok = static_cast<int>(q_raw.size(0));
    if (n_tok <= 0) return;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    gemma4_qkv_sm90::q_only_norm_rope_hd512_kernel<<<n_tok, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_raw.data_ptr()),
        positions.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        q_raw.stride(0), positions.stride(0), q_out.stride(0), cos_sin.stride(0),
        static_cast<float>(eps));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("launch_qkv_norm_rope_cache_sm90", &launch_qkv_norm_rope_cache_sm90);
    m.def("launch_qkv_norm_rope_tail_inplace_sm90", &launch_qkv_norm_rope_tail_inplace_sm90);
    m.def("launch_k_only_norm_rope_cache_hd512_keqv_sm90", &launch_k_only_norm_rope_cache_hd512_keqv_sm90);
    m.def("launch_q_only_norm_rope_hd512_sm90", &launch_q_only_norm_rope_hd512_sm90);
}
"""

_MOD = None


def get_qkv_sm90_ext():
    global _MOD
    if _MOD is not None:
        return _MOD
    h = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    name = f"gemma4_qkv_sm90_{h}"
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

_PENDING_CONTIG_QKV: dict[tuple[int, int], torch.Tensor] = {}


def set_pending_contig_qkv(kv_ptr: int, q_ptr: int, qkv: torch.Tensor) -> None:
    _PENDING_CONTIG_QKV[(kv_ptr, q_ptr)] = qkv


def pop_pending_contig_qkv(kv_ptr: int, q_ptr: int) -> torch.Tensor | None:
    return _PENDING_CONTIG_QKV.pop((kv_ptr, q_ptr), None)


def clear_pending_contig_qkv() -> None:
    _PENDING_CONTIG_QKV.clear()
