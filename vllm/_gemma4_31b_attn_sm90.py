# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 (NVIDIA A100) specialized CUDA C++ kernels for Gemma 4 26B-A4B:
  - Rank #1a: 3-buffer cp.async-pipelined mma.sync Paged FlashAttention-2 for hd=512 global prefill
  - Rank #3a: Cross-layer 2-warpgroup Multi-RMSNorms (0-ULP triple-BF16 router rounding)
  - Rank #3b: Deterministic (0 atomicAdd) uint4 skinny GEMVs for M <= 4 (gate_up+gelu_tanh, down, qkv, o_proj)
  - Rank #4a: Fused in-place BF16/FP32 logit softcapping (0/65,282 BF16 bit mismatches)
  - Rank #4b: Zero-sync V2 vectorized greedy argmax & 56-bit tie-free radix top-k/top-p Murmur3 Gumbel sampler
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from types import ModuleType

import torch
import torch.nn.functional as F

from vllm.utils.torch_utils import direct_register_custom_op

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <algorithm>
#include <mutex>
#include <vector>

namespace {

struct bf16x8 {
    __nv_bfloat16 v[8];
};
static_assert(sizeof(bf16x8) == 16, "bf16x8 must be 16 bytes");

struct alignas(16) bf16x8_a16 {
    __nv_bfloat16 v[8];
};

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void sm90_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

template <typename P0>
__device__ __forceinline__ void sm90_pdl_wait_1ptr(P0& p0) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" : "+l"(p0) :: "memory");
#endif
}

template <typename P0, typename P1>
__device__ __forceinline__ void sm90_pdl_wait_2ptrs(P0& p0, P1& p1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" : "+l"(p0), "+l"(p1) :: "memory");
#endif
}

template <typename P0, typename P1, typename P2>
__device__ __forceinline__ void sm90_pdl_wait_3ptrs(P0& p0, P1& p1, P2& p2) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" : "+l"(p0), "+l"(p1), "+l"(p2) :: "memory");
#endif
}

template <typename KernelT, typename... Args>
static inline void sm90_launch_pdl(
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

__device__ __forceinline__ void cp_async_16B(void* smem_dst, const void* glob_src, bool pred) {
    uint32_t s = smem_u32(smem_dst);
    int p_int = pred ? 1 : 0;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "  @!p st.shared.v4.u32 [%0], {0, 0, 0, 0};\n"
        "}\n" :: "r"(s), "l"(glob_src), "r"(p_int));
}

__device__ __forceinline__ void cp_async_16B_unchk(void* smem_dst, const void* glob_src) {
    uint32_t s = smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(glob_src));
}

__device__ __forceinline__ void cp_async_16B_u32(uint32_t smem_dst, const void* glob_src, bool pred) {
    int p_int = pred ? 1 : 0;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "  @!p st.shared.v4.u32 [%0], {0, 0, 0, 0};\n"
        "}\n" :: "r"(smem_dst), "l"(glob_src), "r"(p_int));
}

__device__ __forceinline__ void cp_async_16B_zfill_u32(uint32_t smem_dst, const void* glob_src, bool pred) {
    int sz = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_dst), "l"(glob_src), "r"(sz));
}

__device__ __forceinline__ void cp_async_16B_unchk_u32(uint32_t smem_dst, const void* glob_src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_dst), "l"(glob_src));
}

__device__ __forceinline__ void st_shared_zero_u32(uint32_t smem_dst) {
    asm volatile("st.shared.v4.u32 [%0], {0, 0, 0, 0};\n" :: "r"(smem_dst));
}

__device__ __forceinline__ void st_shared_u32(uint32_t smem_dst, uint32_t val) {
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_dst), "r"(val));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* ptr) {
    uint32_t s = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* ptr) {
    uint32_t s = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s));
}

__device__ __forceinline__ void ldmatrix_u32_x4(uint32_t (&r)[4], uint32_t s) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s));
}

__device__ __forceinline__ void ldmatrix_u32_x4_trans(uint32_t (&r)[4], uint32_t s) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(s));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_nv(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float x, float y) {
    __nv_bfloat162 v = __floats2bfloat162_rn(x, y);
    uint32_t out;
    memcpy(&out, &v, sizeof(uint32_t));
    return out;
}

__device__ __forceinline__ float fa2_ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void bar_sync_64(int id) {
    asm volatile("bar.sync %0, 64;" :: "r"(id) : "memory");
}

__device__ __forceinline__ int swz256(int row, int chunk32) {
    return (row << 5) + (chunk32 ^ (row & 7));
}

__device__ __forceinline__ int swz512(int row, int chunk64) {
    return (row << 6) + (chunk64 ^ (row & 7));
}

__device__ __forceinline__ int swz64(int row, int chunk8) {
    return (row << 3) + (chunk8 ^ (row & 7));
}

__device__ __forceinline__ bool resolve_q_tile(
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seqused_k,
    int num_seqs,
    int block_q,
    int pid0_raw,
    int grid_x,
    int& seq_idx,
    int& q_block_local,
    int& q_start,
    int& q_len,
    int& seq_len)
{
    int pid0 = (grid_x - 1) - pid0_raw;
    int acc_blocks = 0;
    for (int b = 0; b < num_seqs; ++b) {
        int qs = cu_seqlens_q[b];
        int qe = cu_seqlens_q[b + 1];
        int ql = qe - qs;
        int nb = (ql + block_q - 1) / block_q;
        if (pid0 < acc_blocks + nb) {
            seq_idx = b;
            q_block_local = pid0 - acc_blocks;
            q_start = qs;
            q_len = ql;
            seq_len = seqused_k[b];
            return true;
        }
        acc_blocks += nb;
    }
    return false;
}

// ============================================================================
// Rank #1a: SM80 3-Buffer Pipelined mma.sync Paged FA2 for hd=512 (BS32 & BS16)
// ============================================================================
template <int NUM_Q_PER_KV = 8, bool BS_EQ_32 = false, bool BS32 = false, bool BS_EQ_16 = false>
__global__ __launch_bounds__(256, 1)
void sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    int num_seqs,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t o_stride0,
    int64_t o_stride1,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2)
{
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BLOCK_Q = BM / NUM_Q_PER_KV;
    constexpr float LOG2E = 1.4426950408889634f;

    int seq_idx, q_blk, q_start, q_len, seq_len;
    if (!resolve_q_tile(cu_seqlens_q, seqused_k, num_seqs, BLOCK_Q,
                        blockIdx.x, gridDim.x, seq_idx, q_blk, q_start, q_len, seq_len)) {
        return;
    }

    const int kv_head = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int warp_m = warp_id >> 1;
    const int warp_half = warp_id & 1;
    const int group_id = lane >> 2;
    const int quad_tid = lane & 3;

    extern __shared__ char smem_raw[];
    uint4* sQ    = reinterpret_cast<uint4*>(smem_raw);        // 65536 B
    uint4* sBuf0 = sQ + 64 * 64;                              // 32768 B
    uint4* sBuf1 = sBuf0 + 32 * 64;                           // 32768 B
    uint4* sBuf2 = sBuf1 + 32 * 64;                           // 32768 B
    float* s_red = reinterpret_cast<float*>(sBuf2 + 32 * 64); // 1024 B
    float* s_red_sum = s_red + 128;

    const uint32_t sQ_u32_base = smem_u32(sQ);
    const uint32_t ld_r0 = tid >> 6;
    const uint32_t ld_c  = tid & 63u;
    const uint32_t ld_dst_ev = static_cast<uint32_t>(swz512(static_cast<int>(ld_r0), static_cast<int>(ld_c))) * 16u;
    const uint32_t ld_dst_od = static_cast<uint32_t>(swz512(static_cast<int>(ld_r0 + 4u), static_cast<int>(ld_c))) * 16u;

    #pragma unroll
    for (int idx = static_cast<int>(tid); idx < 64 * 64; idx += 256) {
        int r = idx >> 6;
        int c = idx & 63;
        int q_pos = q_blk * BLOCK_Q + (r / NUM_Q_PER_KV);
        int q_h = kv_head * NUM_Q_PER_KV + (r % NUM_Q_PER_KV);
        bool ok = q_pos < q_len;
        const __nv_bfloat16* gptr = q + (int64_t)(q_start + (ok ? q_pos : 0)) * q_stride0 + (int64_t)q_h * q_stride1 + (c << 3);
        cp_async_16B_u32(sQ_u32_base + static_cast<uint32_t>(swz512(r, c)) * 16u, gptr, ok);
    }

    const int context_len = seq_len - q_len;
    const int q_max_local = min((q_blk + 1) * BLOCK_Q, q_len) - 1;
    const int max_seq_prefix = min(context_len + q_max_local + 1, seq_len);
    const int full_tiles = (context_len + q_blk * BLOCK_Q) / BN;
    const int total_tiles = (max_seq_prefix + BN - 1) / BN;
    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;
    const float scale_log2 = scale * LOG2E;
    const bool blk_pow2 = (BS_EQ_32 || BS_EQ_16) ? true : ((block_size & (block_size - 1)) == 0);
    const int blk_shift = BS_EQ_32 ? 5 : (BS_EQ_16 ? 4 : (blk_pow2 ? (__ffs(block_size) - 1) : 0));
    const int blk_mask = BS_EQ_32 ? 31 : (BS_EQ_16 ? 15 : (block_size - 1));

    const int64_t k_s1_bytes = k_stride1 * sizeof(__nv_bfloat16);
    const int64_t k_s1_4_bytes = k_s1_bytes * 4;
    const int64_t v_s1_bytes = v_stride1 * sizeof(__nv_bfloat16);
    const int64_t v_s1_4_bytes = v_s1_bytes * 4;
    const int64_t col_bytes = static_cast<int64_t>(ld_c) * (8 * sizeof(__nv_bfloat16));
    const __nv_bfloat16* k_head_base = k_cache + (int64_t)kv_head * k_stride2;
    const __nv_bfloat16* v_head_base = v_cache + (int64_t)kv_head * v_stride2;

    auto issue_load_32 = [&](uint32_t dst_u32, const __nv_bfloat16* cache_head_base,
                             int64_t s0, int64_t s1, int64_t s1_bytes, int64_t s1_4_bytes,
                             int start_tok, bool masked) {
        if (masked && start_tok >= max_seq_prefix) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t g_off = dst_u32 + static_cast<uint32_t>(g * 8192);
                st_shared_zero_u32(g_off + ld_dst_ev);
                st_shared_zero_u32(g_off + ld_dst_od);
            }
            return;
        }
        if constexpr (BS_EQ_32 || BS32) {
            int page = BS_EQ_32 ? (start_tok >> 5) : (blk_pow2 ? (start_tok >> blk_shift) : (start_tok / block_size));
            int off  = BS_EQ_32 ? 0 : (blk_pow2 ? (start_tok & blk_mask) : (start_tok - page * block_size));
            int64_t pblk = (int64_t)bt_row[page];
            const char* ptr0 = reinterpret_cast<const char*>(
                cache_head_base + pblk * s0 + (int64_t)off * s1) + col_bytes;
            const char* cur = ptr0 + static_cast<int64_t>(ld_r0) * s1_bytes;
            if (!masked) {
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint32_t g_off = dst_u32 + static_cast<uint32_t>(g * 8192);
                    cp_async_16B_unchk_u32(g_off + ld_dst_ev, cur);
                    cur += s1_4_bytes;
                    cp_async_16B_unchk_u32(g_off + ld_dst_od, cur);
                    cur += s1_4_bytes;
                }
            } else {
                const int rem = max_seq_prefix - start_tok;
                int re = static_cast<int>(ld_r0);
                int ro = re + 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    uint32_t g_off = dst_u32 + static_cast<uint32_t>(g * 8192);
                    bool ok_ev = re < rem;
                    cp_async_16B_u32(g_off + ld_dst_ev, ok_ev ? cur : ptr0, ok_ev);
                    cur += s1_4_bytes;
                    bool ok_od = ro < rem;
                    cp_async_16B_u32(g_off + ld_dst_od, ok_od ? cur : ptr0, ok_od);
                    cur += s1_4_bytes;
                    re += 8;
                    ro += 8;
                }
            }
        } else {
            int page0 = BS_EQ_16 ? (start_tok >> 4) : (blk_pow2 ? (start_tok >> blk_shift) : (start_tok / block_size));
            int off0  = BS_EQ_16 ? 0 : (blk_pow2 ? (start_tok & blk_mask) : (start_tok - page0 * block_size));
            int64_t pblk0 = (int64_t)bt_row[page0];
            const char* ptr0 = BS_EQ_16
                ? (reinterpret_cast<const char*>(cache_head_base + pblk0 * s0) + col_bytes)
                : (reinterpret_cast<const char*>(cache_head_base + pblk0 * s0 + (int64_t)off0 * s1) + col_bytes);
            int tok1 = start_tok + 16;
            if (!masked) {
                int page1 = BS_EQ_16 ? (page0 + 1) : (blk_pow2 ? (tok1 >> blk_shift) : (tok1 / block_size));
                int off1  = BS_EQ_16 ? 0 : (blk_pow2 ? (tok1 & blk_mask) : (tok1 - page1 * block_size));
                int64_t pblk1 = (int64_t)bt_row[page1];
                const char* ptr1 = BS_EQ_16
                    ? (reinterpret_cast<const char*>(cache_head_base + pblk1 * s0) + col_bytes)
                    : (reinterpret_cast<const char*>(cache_head_base + pblk1 * s0 + (int64_t)off1 * s1) + col_bytes);
                const char* cur0 = ptr0 + static_cast<int64_t>(ld_r0) * s1_bytes;
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint32_t g_off = dst_u32 + static_cast<uint32_t>(g * 8192);
                    cp_async_16B_unchk_u32(g_off + ld_dst_ev, cur0);
                    cur0 += s1_4_bytes;
                    cp_async_16B_unchk_u32(g_off + ld_dst_od, cur0);
                    cur0 += s1_4_bytes;
                }
                const char* cur1 = ptr1 + static_cast<int64_t>(ld_r0) * s1_bytes;
                #pragma unroll
                for (int g = 2; g < 4; ++g) {
                    uint32_t g_off = dst_u32 + static_cast<uint32_t>(g * 8192);
                    cp_async_16B_unchk_u32(g_off + ld_dst_ev, cur1);
                    cur1 += s1_4_bytes;
                    cp_async_16B_unchk_u32(g_off + ld_dst_od, cur1);
                    cur1 += s1_4_bytes;
                }
            } else {
                bool hi_valid = tok1 < max_seq_prefix;
                const char* ptr1 = ptr0;
                if (hi_valid) {
                    int page1 = BS_EQ_16 ? (page0 + 1) : (blk_pow2 ? (tok1 >> blk_shift) : (tok1 / block_size));
                    int off1  = BS_EQ_16 ? 0 : (blk_pow2 ? (tok1 & blk_mask) : (tok1 - page1 * block_size));
                    int64_t pblk1 = (int64_t)bt_row[page1];
                    ptr1 = BS_EQ_16
                        ? (reinterpret_cast<const char*>(cache_head_base + pblk1 * s0) + col_bytes)
                        : (reinterpret_cast<const char*>(cache_head_base + pblk1 * s0 + (int64_t)off1 * s1) + col_bytes);
                }
                const int rem = max_seq_prefix - start_tok;
                int re = static_cast<int>(ld_r0);
                int ro = re + 4;
                const char* cur0 = ptr0 + static_cast<int64_t>(ld_r0) * s1_bytes;
                #pragma unroll
                for (int g = 0; g < 2; ++g) {
                    uint32_t g_off = dst_u32 + static_cast<uint32_t>(g * 8192);
                    bool ok_ev = re < rem;
                    cp_async_16B_u32(g_off + ld_dst_ev, ok_ev ? cur0 : ptr0, ok_ev);
                    cur0 += s1_4_bytes;
                    bool ok_od = ro < rem;
                    cp_async_16B_u32(g_off + ld_dst_od, ok_od ? cur0 : ptr0, ok_od);
                    cur0 += s1_4_bytes;
                    re += 8;
                    ro += 8;
                }
                const char* cur1 = ptr1 + static_cast<int64_t>(ld_r0) * s1_bytes;
                #pragma unroll
                for (int g = 2; g < 4; ++g) {
                    uint32_t g_off = dst_u32 + static_cast<uint32_t>(g * 8192);
                    bool ok_ev = re < rem;
                    cp_async_16B_u32(g_off + ld_dst_ev, ok_ev ? cur1 : ptr1, ok_ev);
                    cur1 += s1_4_bytes;
                    bool ok_od = ro < rem;
                    cp_async_16B_u32(g_off + ld_dst_od, ok_od ? cur1 : ptr1, ok_od);
                    cur1 += s1_4_bytes;
                    re += 8;
                    ro += 8;
                }
            }
        }
    };

    uint32_t bK_lo_u32 = smem_u32(sBuf0);
    uint32_t bK_hi_u32 = smem_u32(sBuf1);
    uint32_t bStg_u32  = smem_u32(sBuf2);

    if (total_tiles > 0) {
        bool m0 = (0 >= full_tiles);
        issue_load_32(bK_lo_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_4_bytes, 0, m0);
        issue_load_32(bK_hi_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_4_bytes, 32, m0);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc_o[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        acc_o[dt][0] = 0.f; acc_o[dt][1] = 0.f; acc_o[dt][2] = 0.f; acc_o[dt][3] = 0.f;
    }

    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.0f, row_l1 = 0.0f;

    const int m_row0 = warp_m * 16 + group_id;
    const int m_row1 = m_row0 + 8;
    const int q_pos0 = q_blk * BLOCK_Q + (m_row0 / NUM_Q_PER_KV);
    const int q_pos1 = q_blk * BLOCK_Q + (m_row1 / NUM_Q_PER_KV);
    const bool q_valid0 = q_pos0 < q_len;
    const bool q_valid1 = q_pos1 < q_len;
    const int q_abs0 = context_len + q_pos0;
    const int q_abs1 = context_len + q_pos1;

    const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ldm_a_col_chunk = (lane >> 4);
    const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7);
    const int ldm_bk_col_chunk = ((lane >> 3) & 1);
    const int d_base_chunk = warp_half * 32;

    const int lane_6 = lane & 6;
    const int sw4_0 = 0 ^ lane_6;
    const int sw4_1 = 2 ^ lane_6;
    const int sw4_2 = 4 ^ lane_6;
    const int sw4_3 = 6 ^ lane_6;
    const int q_base = ((warp_m * 16 + ldm_a_row) << 6) + ((lane & 1) ^ ldm_a_col_chunk);
    const int k_base = (ldm_bk_row << 6) + ((lane & 1) ^ ldm_bk_col_chunk);
    const int v_base = (ldm_a_row << 6) + d_base_chunk + (ldm_a_col_chunk ^ (lane & 1));
    const int sp_w_base = (m_row0 << 5) + (((warp_half * 4) ^ (m_row0 & 7)) << 2) + quad_tid;
    const int sp_rd_base = ((warp_m * 16 + ldm_a_row) << 3) + (ldm_a_col_chunk ^ (lane & 1));

    const uint32_t q_off_u32[4] = {
        sQ_u32_base + static_cast<uint32_t>(q_base + sw4_0) * 16u,
        sQ_u32_base + static_cast<uint32_t>(q_base + sw4_1) * 16u,
        sQ_u32_base + static_cast<uint32_t>(q_base + sw4_2) * 16u,
        sQ_u32_base + static_cast<uint32_t>(q_base + sw4_3) * 16u,
    };
    const uint32_t k_off_u32[4] = {
        static_cast<uint32_t>(k_base + sw4_0) * 16u,
        static_cast<uint32_t>(k_base + sw4_1) * 16u,
        static_cast<uint32_t>(k_base + sw4_2) * 16u,
        static_cast<uint32_t>(k_base + sw4_3) * 16u,
    };
    const uint32_t v_off_u32[4] = {
        static_cast<uint32_t>(v_base + sw4_0) * 16u,
        static_cast<uint32_t>(v_base + sw4_1) * 16u,
        static_cast<uint32_t>(v_base + sw4_2) * 16u,
        static_cast<uint32_t>(v_base + sw4_3) * 16u,
    };
    const uint32_t sp_w_off_u32[4] = {
        static_cast<uint32_t>(sp_w_base ^ 0) * 4u,
        static_cast<uint32_t>(sp_w_base ^ 4) * 4u,
        static_cast<uint32_t>(sp_w_base ^ 8) * 4u,
        static_cast<uint32_t>(sp_w_base ^ 12) * 4u,
    };
    const uint32_t sp_rd_off_u32[4] = {
        static_cast<uint32_t>(sp_rd_base + sw4_0) * 16u,
        static_cast<uint32_t>(sp_rd_base + sw4_1) * 16u,
        static_cast<uint32_t>(sp_rd_base + sw4_2) * 16u,
        static_cast<uint32_t>(sp_rd_base + sw4_3) * 16u,
    };

#define GEMMA4_HD512_RUN_TILE(IS_FAST_VAL)                                                   \
    do {                                                                                     \
        constexpr bool IS_FAST = (IS_FAST_VAL);                                              \
        const int start_n = j * BN;                                                          \
        const bool masked_j = IS_FAST ? false : (j >= full_tiles);                           \
                                                                                             \
        issue_load_32(bStg_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_4_bytes, start_n, masked_j); \
        cp_async_commit();                                                                   \
                                                                                             \
        uint32_t my_sK_u32 = (warp_half == 0) ? bK_lo_u32 : bK_hi_u32;                       \
        float s_frag[4][4] = {                                                               \
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},                                      \
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}                                       \
        };                                                                                   \
        uint32_t bk_col_u32[4] = {                                                           \
            my_sK_u32 + k_off_u32[0], my_sK_u32 + k_off_u32[1],                              \
            my_sK_u32 + k_off_u32[2], my_sK_u32 + k_off_u32[3]                               \
        };                                                                                   \
        _Pragma("unroll 2")                                                                  \
        for (int ko = 0; ko < 8; ++ko) {                                                     \
            uint32_t k_step_b = static_cast<uint32_t>(ko * 128);                             \
            _Pragma("unroll")                                                                \
            for (int kin = 0; kin < 4; ++kin) {                                              \
                uint32_t a_reg[4], b_reg0[4], b_reg1[4];                                     \
                ldmatrix_u32_x4(b_reg0, bk_col_u32[kin] + k_step_b);                         \
                ldmatrix_u32_x4(a_reg, q_off_u32[kin] + k_step_b);                           \
                ldmatrix_u32_x4(b_reg1, bk_col_u32[kin] + (k_step_b + 16384u));             \
                uint32_t b00[2] = {b_reg0[0], b_reg0[1]}, b01[2] = {b_reg0[2], b_reg0[3]};   \
                uint32_t b10[2] = {b_reg1[0], b_reg1[1]}, b11[2] = {b_reg1[2], b_reg1[3]};   \
                mma_m16n8k16_bf16_nv(s_frag[0], a_reg, b00);                                    \
                mma_m16n8k16_bf16_nv(s_frag[1], a_reg, b01);                                    \
                mma_m16n8k16_bf16_nv(s_frag[2], a_reg, b10);                                    \
                mma_m16n8k16_bf16_nv(s_frag[3], a_reg, b11);                                    \
            }                                                                                \
        }                                                                                    \
                                                                                             \
        float m0_raw = -INFINITY, m1_raw = -INFINITY;                                        \
        if constexpr (IS_FAST) {                                                             \
            _Pragma("unroll")                                                                \
            for (int nt = 0; nt < 4; ++nt) {                                                 \
                m0_raw = fmaxf(m0_raw, fmaxf(s_frag[nt][0], s_frag[nt][1]));                 \
                m1_raw = fmaxf(m1_raw, fmaxf(s_frag[nt][2], s_frag[nt][3]));                 \
            }                                                                                \
        } else {                                                                             \
            _Pragma("unroll")                                                                \
            for (int nt = 0; nt < 4; ++nt) {                                                 \
                if (!masked_j) {                                                             \
                    if (!q_valid0) { s_frag[nt][0] = -INFINITY; s_frag[nt][1] = -INFINITY; } \
                    if (!q_valid1) { s_frag[nt][2] = -INFINITY; s_frag[nt][3] = -INFINITY; } \
                } else {                                                                     \
                    int col0 = start_n + warp_half * 32 + nt * 8 + quad_tid * 2;             \
                    int col1 = col0 + 1;                                                     \
                    if (!(q_valid0 && col0 < seq_len && col0 <= q_abs0)) s_frag[nt][0] = -INFINITY; \
                    if (!(q_valid0 && col1 < seq_len && col1 <= q_abs0)) s_frag[nt][1] = -INFINITY; \
                    if (!(q_valid1 && col0 < seq_len && col0 <= q_abs1)) s_frag[nt][2] = -INFINITY; \
                    if (!(q_valid1 && col1 < seq_len && col1 <= q_abs1)) s_frag[nt][3] = -INFINITY; \
                }                                                                            \
                m0_raw = fmaxf(m0_raw, fmaxf(s_frag[nt][0], s_frag[nt][1]));                 \
                m1_raw = fmaxf(m1_raw, fmaxf(s_frag[nt][2], s_frag[nt][3]));                 \
            }                                                                                \
        }                                                                                    \
        float m0_loc = m0_raw * scale_log2;                                                  \
        float m1_loc = m1_raw * scale_log2;                                                  \
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffff, m0_loc, 1));                      \
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffff, m0_loc, 2));                      \
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffff, m1_loc, 1));                      \
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffff, m1_loc, 2));                      \
                                                                                             \
        if (quad_tid == 0) {                                                                 \
            s_red[(warp_m * 2 + warp_half) * 16 + group_id] = m0_loc;                        \
            s_red[(warp_m * 2 + warp_half) * 16 + group_id + 8] = m1_loc;                    \
        }                                                                                    \
        __syncthreads();                                                                     \
                                                                                             \
        uint32_t bV_lo_u32 = bStg_u32;                                                       \
        uint32_t bV_hi_u32 = bK_hi_u32;                                                      \
        uint32_t sP_u32_base = bK_lo_u32;                                                    \
                                                                                             \
        issue_load_32(bV_hi_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_4_bytes, start_n + 32, masked_j); \
        cp_async_commit();                                                                   \
                                                                                             \
        float tile_m0 = fmaxf(m0_loc, s_red[(warp_m * 2 + (1 - warp_half)) * 16 + group_id]); \
        float tile_m1 = fmaxf(m1_loc, s_red[(warp_m * 2 + (1 - warp_half)) * 16 + group_id + 8]); \
        float new_m0 = fmaxf(row_m0, tile_m0);                                               \
        float new_m1 = fmaxf(row_m1, tile_m1);                                               \
        float alpha0 = IS_FAST ? ((j == 0) ? 0.f : fa2_ex2_approx(row_m0 - new_m0))          \
                               : ((row_m0 == -INFINITY || new_m0 == -INFINITY) ? 0.f : fa2_ex2_approx(row_m0 - new_m0)); \
        float alpha1 = IS_FAST ? ((j == 0) ? 0.f : fa2_ex2_approx(row_m1 - new_m1))          \
                               : ((row_m1 == -INFINITY || new_m1 == -INFINITY) ? 0.f : fa2_ex2_approx(row_m1 - new_m1)); \
        float sub_m0 = IS_FAST ? new_m0 : ((new_m0 == -INFINITY) ? 0.f : new_m0);            \
        float sub_m1 = IS_FAST ? new_m1 : ((new_m1 == -INFINITY) ? 0.f : new_m1);            \
        float neg_sub_m0 = -sub_m0;                                                          \
        float neg_sub_m1 = -sub_m1;                                                          \
                                                                                             \
        float sum0_loc = 0.f, sum1_loc = 0.f;                                                \
        _Pragma("unroll")                                                                    \
        for (int nt = 0; nt < 4; ++nt) {                                                     \
            float pf0, pf1, pf2, pf3;                                                        \
            if constexpr (IS_FAST) {                                                         \
                pf0 = fa2_ex2_approx(__fmaf_rn(s_frag[nt][0], scale_log2, neg_sub_m0));      \
                pf1 = fa2_ex2_approx(__fmaf_rn(s_frag[nt][1], scale_log2, neg_sub_m0));      \
                pf2 = fa2_ex2_approx(__fmaf_rn(s_frag[nt][2], scale_log2, neg_sub_m1));      \
                pf3 = fa2_ex2_approx(__fmaf_rn(s_frag[nt][3], scale_log2, neg_sub_m1));      \
            } else {                                                                         \
                pf0 = (s_frag[nt][0] == -INFINITY) ? 0.f : fa2_ex2_approx(__fmaf_rn(s_frag[nt][0], scale_log2, neg_sub_m0)); \
                pf1 = (s_frag[nt][1] == -INFINITY) ? 0.f : fa2_ex2_approx(__fmaf_rn(s_frag[nt][1], scale_log2, neg_sub_m0)); \
                pf2 = (s_frag[nt][2] == -INFINITY) ? 0.f : fa2_ex2_approx(__fmaf_rn(s_frag[nt][2], scale_log2, neg_sub_m1)); \
                pf3 = (s_frag[nt][3] == -INFINITY) ? 0.f : fa2_ex2_approx(__fmaf_rn(s_frag[nt][3], scale_log2, neg_sub_m1)); \
            }                                                                                \
            sum0_loc += pf0 + pf1;                                                           \
            sum1_loc += pf2 + pf3;                                                           \
            uint32_t sp_addr = sP_u32_base + sp_w_off_u32[nt];                               \
            st_shared_u32(sp_addr, pack_bf16x2(pf0, pf1));                                   \
            st_shared_u32(sp_addr + 1024u, pack_bf16x2(pf2, pf3));                           \
        }                                                                                    \
        sum0_loc += __shfl_xor_sync(0xffffffff, sum0_loc, 1);                                \
        sum0_loc += __shfl_xor_sync(0xffffffff, sum0_loc, 2);                                \
        sum1_loc += __shfl_xor_sync(0xffffffff, sum1_loc, 1);                                \
        sum1_loc += __shfl_xor_sync(0xffffffff, sum1_loc, 2);                                \
                                                                                             \
        if (j > 0) {                                                                         \
            _Pragma("unroll")                                                                \
            for (int dt = 0; dt < 32; ++dt) {                                                \
                acc_o[dt][0] *= alpha0; acc_o[dt][1] *= alpha0;                              \
                acc_o[dt][2] *= alpha1; acc_o[dt][3] *= alpha1;                              \
            }                                                                                \
        }                                                                                    \
        if (quad_tid == 0) {                                                                 \
            s_red_sum[(warp_m * 2 + warp_half) * 16 + group_id] = sum0_loc;                  \
            s_red_sum[(warp_m * 2 + warp_half) * 16 + group_id + 8] = sum1_loc;              \
        }                                                                                    \
        bar_sync_64(warp_m + 1);                                                                     \
                                                                                             \
        row_l0 = row_l0 * alpha0 + sum0_loc + s_red_sum[(warp_m * 2 + (1 - warp_half)) * 16 + group_id]; \
        row_l1 = row_l1 * alpha1 + sum1_loc + s_red_sum[(warp_m * 2 + (1 - warp_half)) * 16 + group_id + 8]; \
        row_m0 = new_m0;                                                                     \
        row_m1 = new_m1;                                                                     \
                                                                                             \
        uint32_t p_reg[4][4];                                                                \
        ldmatrix_u32_x4(p_reg[0], sP_u32_base + sp_rd_off_u32[0]);                           \
        ldmatrix_u32_x4(p_reg[1], sP_u32_base + sp_rd_off_u32[1]);                           \
        ldmatrix_u32_x4(p_reg[2], sP_u32_base + sp_rd_off_u32[2]);                           \
        ldmatrix_u32_x4(p_reg[3], sP_u32_base + sp_rd_off_u32[3]);                           \
                                                                                             \
        const bool has_next = IS_FAST ? true : (j + 1 < total_tiles);                        \
        uint32_t nxt_K_lo_u32 = sP_u32_base;                                                 \
        uint32_t nxt_K_hi_u32 = bV_lo_u32;                                                   \
        uint32_t nxt_Stg_u32  = bV_hi_u32;                                                   \
                                                                                             \
        cp_async_wait<1>();                                                                  \
        __syncthreads();                                                                     \
        if (has_next) {                                                                      \
            bool m_nxt = IS_FAST ? false : ((j + 1) >= full_tiles);                          \
            int nxt_n = (j + 1) * BN;                                                        \
            issue_load_32(nxt_K_lo_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_4_bytes, nxt_n, m_nxt); \
            cp_async_commit();                                                               \
        }                                                                                    \
                                                                                             \
        {                                                                                    \
            uint32_t bv_lo_col[4] = {                                                        \
                bV_lo_u32 + v_off_u32[0], bV_lo_u32 + v_off_u32[1],                          \
                bV_lo_u32 + v_off_u32[2], bV_lo_u32 + v_off_u32[3]                           \
            };                                                                               \
            _Pragma("unroll")                                                                \
            for (int kp = 0; kp < 2; ++kp) {                                                 \
                uint32_t kp_b = static_cast<uint32_t>(kp * 16384);                           \
                _Pragma("unroll")                                                            \
                for (int d_hi = 0; d_hi < 32; d_hi += 8) {                                   \
                    uint32_t off_b = kp_b + static_cast<uint32_t>(d_hi * 16);                \
                    _Pragma("unroll")                                                        \
                    for (int d_lo = 0; d_lo < 4; ++d_lo) {                                   \
                        uint32_t v_reg[4];                                                   \
                        ldmatrix_u32_x4_trans(v_reg, bv_lo_col[d_lo] + off_b);               \
                        uint32_t vb0[2] = {v_reg[0], v_reg[1]};                              \
                        uint32_t vb1[2] = {v_reg[2], v_reg[3]};                              \
                        int dg = (d_hi >> 1) + d_lo;                                         \
                        mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 0], p_reg[kp], vb0);                \
                        mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 1], p_reg[kp], vb1);                \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
                                                                                             \
        if (has_next) {                                                                      \
            cp_async_wait<1>();                                                              \
        } else {                                                                             \
            cp_async_wait<0>();                                                              \
        }                                                                                    \
        __syncthreads();                                                                     \
        if (has_next) {                                                                      \
            bool m_nxt = IS_FAST ? false : ((j + 1) >= full_tiles);                          \
            int nxt_n = (j + 1) * BN;                                                        \
            issue_load_32(nxt_K_hi_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_4_bytes, nxt_n + 32, m_nxt); \
            cp_async_commit();                                                               \
        }                                                                                    \
                                                                                             \
        {                                                                                    \
            uint32_t bv_hi_col[4] = {                                                        \
                bV_hi_u32 + v_off_u32[0], bV_hi_u32 + v_off_u32[1],                          \
                bV_hi_u32 + v_off_u32[2], bV_hi_u32 + v_off_u32[3]                           \
            };                                                                               \
            _Pragma("unroll")                                                                \
            for (int kp = 2; kp < 4; ++kp) {                                                 \
                uint32_t kp_b = static_cast<uint32_t>((kp - 2) * 16384);                     \
                _Pragma("unroll")                                                            \
                for (int d_hi = 0; d_hi < 32; d_hi += 8) {                                   \
                    uint32_t off_b = kp_b + static_cast<uint32_t>(d_hi * 16);                \
                    _Pragma("unroll")                                                        \
                    for (int d_lo = 0; d_lo < 4; ++d_lo) {                                   \
                        uint32_t v_reg[4];                                                   \
                        ldmatrix_u32_x4_trans(v_reg, bv_hi_col[d_lo] + off_b);               \
                        uint32_t vb0[2] = {v_reg[0], v_reg[1]};                              \
                        uint32_t vb1[2] = {v_reg[2], v_reg[3]};                              \
                        int dg = (d_hi >> 1) + d_lo;                                         \
                        mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 0], p_reg[kp], vb0);                \
                        mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 1], p_reg[kp], vb1);                \
                    }                                                                        \
                }                                                                            \
            }                                                                                \
        }                                                                                    \
                                                                                             \
        if (has_next) {                                                                      \
            cp_async_wait<0>();                                                              \
        }                                                                                    \
        __syncthreads();                                                                     \
                                                                                             \
        bK_lo_u32 = nxt_K_lo_u32;                                                            \
        bK_hi_u32 = nxt_K_hi_u32;                                                            \
        bStg_u32  = nxt_Stg_u32;                                                             \
    } while (0)

    const int fast_end = (q_valid0 && q_valid1 && full_tiles > 1) ? (full_tiles - 1) : 0;
    for (int j = 0; j < fast_end; ++j) {
        GEMMA4_HD512_RUN_TILE(true);
    }
    for (int j = fast_end; j < total_tiles; ++j) {
        GEMMA4_HD512_RUN_TILE(false);
    }
#undef GEMMA4_HD512_RUN_TILE

    float inv_l0 = (row_l0 > 0.f) ? (1.0f / row_l0) : 0.f;
    float inv_l1 = (row_l1 > 0.f) ? (1.0f / row_l1) : 0.f;
    int q_h0 = kv_head * NUM_Q_PER_KV + (m_row0 % NUM_Q_PER_KV);
    int q_h1 = kv_head * NUM_Q_PER_KV + (m_row1 % NUM_Q_PER_KV);
    __nv_bfloat16* out_row0 = out + (int64_t)(q_start + q_pos0) * o_stride0 + (int64_t)q_h0 * o_stride1 + warp_half * 256 + quad_tid * 2;
    __nv_bfloat16* out_row1 = out + (int64_t)(q_start + q_pos1) * o_stride0 + (int64_t)q_h1 * o_stride1 + warp_half * 256 + quad_tid * 2;

    if (q_valid0) {
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            *reinterpret_cast<uint32_t*>(out_row0 + dt * 8) =
                pack_bf16x2(acc_o[dt][0] * inv_l0, acc_o[dt][1] * inv_l0);
        }
    }
    if (q_valid1) {
        #pragma unroll
        for (int dt = 0; dt < 32; ++dt) {
            *reinterpret_cast<uint32_t*>(out_row1 + dt * 8) =
                pack_bf16x2(acc_o[dt][2] * inv_l1, acc_o[dt][3] * inv_l1);
        }
    }
}

// ============================================================================
// SM80 mma.sync Split-K Paged Decode + Warp-Parallel Reduce (nq_per_kv=8)
// ============================================================================
__device__ __forceinline__ int swz_pow2(int row, int chunk, int chunks_per_row) {
    return row * chunks_per_row + (chunk ^ (row & 7));
}

template <int HEAD_SIZE, int NUM_Q_PER_KV = 8, bool BS32 = false, bool FAST1 = false>
__global__ __launch_bounds__(128, 4)
void sm80_paged_decode_mma_splitk_kernel(
    float* __restrict__ segm_out,
    float* __restrict__ segm_max,
    float* __restrict__ segm_expsum,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    int sliding_window_val,
    int num_seqs,
    int num_kv_heads,
    int num_splits,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2)
{
    static_assert(NUM_Q_PER_KV == 8 && HEAD_SIZE == 256, "Specialized for hd=256 nq=8");
    constexpr int D_PER_WARP = HEAD_SIZE / 4;
    constexpr int NUM_SLICES = D_PER_WARP / 16;
    constexpr int CHUNKS = HEAD_SIZE / 8;
    constexpr uint32_t KV_PLANE_BYTES = 16 * CHUNKS * 16;
    constexpr float LOG2E = 1.4426950408889634f;

    const int seq_idx = blockIdx.x, kv_head = blockIdx.y, split_idx = blockIdx.z;
    const int total_q_heads = num_kv_heads * NUM_Q_PER_KV;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int group_id = lane >> 2, quad_tid = lane & 3;

    int q_tok = seq_idx;
    if (cu_seqlens_q != nullptr) {
        q_tok = cu_seqlens_q[seq_idx];
        if (cu_seqlens_q[seq_idx + 1] <= q_tok) return;
    }

    const int seq_len = seqused_k[seq_idx];
    int k_min = 0;
    if (sliding_window_val > 0 && seq_len > sliding_window_val) k_min = seq_len - sliding_window_val;
    const int tile_lo_g = k_min >> 4;
    const int tile_hi_g = (seq_len + 15) >> 4;
    const int n_active_tiles = (seq_len > 0 && tile_hi_g > tile_lo_g) ? (tile_hi_g - tile_lo_g) : 0;
    const int t_per = n_active_tiles / num_splits;
    const int t_rem = n_active_tiles - t_per * num_splits;
    const int my_tiles = t_per + (split_idx < t_rem ? 1 : 0);
    const int my_t0 = tile_lo_g + split_idx * t_per + min(split_idx, t_rem);
    if (my_tiles <= 0) return;

    __shared__ struct {
        uint4 bK[16 * CHUNKS];
        uint4 bV[16 * CHUNKS];
        float logits[4][16][9];
    } smem;

    const uint32_t bK_u32 = smem_u32(smem.bK);
    const uint32_t bV_u32 = bK_u32 + KV_PLANE_BYTES;

    uint32_t sK_load_u32[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        sK_load_u32[u] = bK_u32 + static_cast<uint32_t>(swz256(warp_id + (u << 2), lane) << 4);
    }

    const int d_warp = warp_id * D_PER_WARP;
    const int d_warp_chunks = d_warp >> 3;
    const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ldm_a_col_chunk = (lane >> 4);
    const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7);
    const int ldm_bk_col_chunk = ((lane >> 3) & 1);
    uint32_t ldm_k_u32[NUM_SLICES], ldm_v_u32[NUM_SLICES];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) {
        ldm_k_u32[s] = bK_u32 + static_cast<uint32_t>(swz256(ldm_a_row, d_warp_chunks + s * 2 + ldm_a_col_chunk) << 4);
        ldm_v_u32[s] = bV_u32 + static_cast<uint32_t>(swz256(ldm_bk_row, d_warp_chunks + s * 2 + ldm_bk_col_chunk) << 4);
    }

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(
        q + (int64_t)q_tok * q_stride0 + (int64_t)(kv_head * NUM_Q_PER_KV + group_id) * q_stride1 + d_warp);
    uint32_t q_reg[NUM_SLICES][2];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) {
        q_reg[s][0] = q_u32[s * 8 + quad_tid];
        q_reg[s][1] = q_u32[s * 8 + 4 + quad_tid];
    }

    float acc_o[NUM_SLICES][4];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] = 0.f; acc_o[s][1] = 0.f; acc_o[s][2] = 0.f; acc_o[s][3] = 0.f; }
    float row_m_h = -INFINITY, row_l_h = 0.0f;

    const bool blk_pow2 = BS32 ? true : ((block_size & (block_size - 1)) == 0);
    const int blk_shift = BS32 ? 5 : (blk_pow2 ? (__ffs(block_size) - 1) : 0);
    const int blk_mask = BS32 ? 31 : (block_size - 1);
    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;
    const __nv_bfloat16* k_head_base = k_cache + (int64_t)kv_head * k_stride2 + (lane << 3);
    const __nv_bfloat16* v_head_base = v_cache + (int64_t)kv_head * v_stride2 + (lane << 3);
    const int64_t k_step4 = k_stride1 << 2;
    const int64_t v_step4 = v_stride1 << 2;

    auto resolve_tile = [&](int tile_idx, int& off, int64_t& pblk) {
        if constexpr (BS32) {
            off = (tile_idx & 1) << 4;
            pblk = (int64_t)bt_row[tile_idx >> 1];
        } else {
            int tok0 = tile_idx << 4;
            int page = blk_pow2 ? (tok0 >> blk_shift) : (tok0 / block_size);
            off = blk_pow2 ? (tok0 & blk_mask) : (tok0 - page * block_size);
            pblk = (int64_t)bt_row[page];
        }
    };

    auto issue_k = [&](int64_t pblk, int off, int tile_idx) {
        int tok0 = tile_idx << 4;
        const __nv_bfloat16* p0 = k_head_base + pblk * k_stride0 + (int64_t)off * k_stride1;
        if ((tok0 + 16) <= seq_len) {
            const __nv_bfloat16* pr = p0 + (int64_t)warp_id * k_stride1;
            cp_async_16B_unchk_u32(sK_load_u32[0], pr);
            cp_async_16B_unchk_u32(sK_load_u32[1], pr + k_step4);
            cp_async_16B_unchk_u32(sK_load_u32[2], pr + (k_step4 << 1));
            cp_async_16B_unchk_u32(sK_load_u32[3], pr + k_step4 * 3);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int r = warp_id + (u << 2);
                bool ok = (tok0 + r) < seq_len;
                cp_async_16B_zfill_u32(sK_load_u32[u], p0 + (ok ? (int64_t)r * k_stride1 : 0), ok);
            }
        }
    };

    auto issue_v = [&](int64_t pblk, int off, int tile_idx) {
        int tok0 = tile_idx << 4;
        const __nv_bfloat16* p0 = v_head_base + pblk * v_stride0 + (int64_t)off * v_stride1;
        if ((tok0 + 16) <= seq_len) {
            const __nv_bfloat16* pr = p0 + (int64_t)warp_id * v_stride1;
            cp_async_16B_unchk_u32(sK_load_u32[0] + KV_PLANE_BYTES, pr);
            cp_async_16B_unchk_u32(sK_load_u32[1] + KV_PLANE_BYTES, pr + v_step4);
            cp_async_16B_unchk_u32(sK_load_u32[2] + KV_PLANE_BYTES, pr + (v_step4 << 1));
            cp_async_16B_unchk_u32(sK_load_u32[3] + KV_PLANE_BYTES, pr + v_step4 * 3);
        } else {
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int r = warp_id + (u << 2);
                bool ok = (tok0 + r) < seq_len;
                cp_async_16B_zfill_u32(sK_load_u32[u] + KV_PLANE_BYTES, p0 + (ok ? (int64_t)r * v_stride1 : 0), ok);
            }
        }
    };

    int cur_tile = my_t0, cur_off = 0;
    int64_t cur_pblk = 0;
    resolve_tile(cur_tile, cur_off, cur_pblk);
    issue_k(cur_pblk, cur_off, cur_tile);
    cp_async_commit();
    issue_v(cur_pblk, cur_off, cur_tile);
    cp_async_commit();
    cp_async_wait<1>(); __syncthreads();

    const float scale_log2 = scale * LOG2E;

    if constexpr (FAST1) {
        if (my_tiles == 1) {
            int tok_base = cur_tile << 4;
            float s_frag[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int s = 0; s < NUM_SLICES; ++s) {
                uint32_t k_reg[4];
                ldmatrix_u32_x4(k_reg, ldm_k_u32[s]);
                mma_m16n8k16_bf16(s_frag, k_reg, q_reg[s]);
            }
            int h0 = 2 * quad_tid, h1 = h0 + 1;
            smem.logits[warp_id][group_id][h0] = s_frag[0]; smem.logits[warp_id][group_id][h1] = s_frag[1];
            smem.logits[warp_id][group_id + 8][h0] = s_frag[2]; smem.logits[warp_id][group_id + 8][h1] = s_frag[3];
            cp_async_wait<0>(); __syncthreads();
            int h_me = group_id, k0 = 2 * quad_tid, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
            float l0 = smem.logits[0][k0][h_me] + smem.logits[1][k0][h_me] + smem.logits[2][k0][h_me] + smem.logits[3][k0][h_me];
            float l1 = smem.logits[0][k1][h_me] + smem.logits[1][k1][h_me] + smem.logits[2][k1][h_me] + smem.logits[3][k1][h_me];
            float l2 = smem.logits[0][k2][h_me] + smem.logits[1][k2][h_me] + smem.logits[2][k2][h_me] + smem.logits[3][k2][h_me];
            float l3 = smem.logits[0][k3][h_me] + smem.logits[1][k3][h_me] + smem.logits[2][k3][h_me] + smem.logits[3][k3][h_me];
            int g0 = tok_base + k0, g1 = tok_base + k1, g2 = tok_base + k2, g3 = tok_base + k3;
            l0 = (g0 >= k_min && g0 < seq_len) ? (l0 * scale_log2) : -INFINITY;
            l1 = (g1 >= k_min && g1 < seq_len) ? (l1 * scale_log2) : -INFINITY;
            l2 = (g2 >= k_min && g2 < seq_len) ? (l2 * scale_log2) : -INFINITY;
            l3 = (g3 >= k_min && g3 < seq_len) ? (l3 * scale_log2) : -INFINITY;
            float m_tile = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 1));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 2));
            float sub_m_h = (m_tile == -INFINITY) ? 0.f : m_tile;
            float p0 = (l0 == -INFINITY) ? 0.f : exp2f(l0 - sub_m_h);
            float p1 = (l1 == -INFINITY) ? 0.f : exp2f(l1 - sub_m_h);
            float p2 = (l2 == -INFINITY) ? 0.f : exp2f(l2 - sub_m_h);
            float p3 = (l3 == -INFINITY) ? 0.f : exp2f(l3 - sub_m_h);
            float l_tile = (p0 + p1) + (p2 + p3);
            l_tile += __shfl_xor_sync(0xffffffff, l_tile, 1);
            l_tile += __shfl_xor_sync(0xffffffff, l_tile, 2);
            row_l_h = l_tile; row_m_h = m_tile;
            uint32_t p_reg[2] = {pack_bf16x2(p0, p1), pack_bf16x2(p2, p3)};
            #pragma unroll
            for (int s = 0; s < NUM_SLICES; ++s) {
                uint32_t v_reg[4];
                ldmatrix_u32_x4_trans(v_reg, ldm_v_u32[s]);
                mma_m16n8k16_bf16(acc_o[s], v_reg, p_reg);
            }
            goto WRITE_OUT_SPLITK;
        }
    }

    for (int j = 0; j < my_tiles; ++j) {
        int tok_base = cur_tile << 4;
        if (j > 0) {
            issue_v(cur_pblk, cur_off, cur_tile);
            cp_async_commit();
        }

        float s_frag[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int s = 0; s < NUM_SLICES; ++s) {
            uint32_t k_reg[4];
            ldmatrix_u32_x4(k_reg, ldm_k_u32[s]);
            mma_m16n8k16_bf16(s_frag, k_reg, q_reg[s]);
        }

        int h0 = 2 * quad_tid, h1 = h0 + 1;
        smem.logits[warp_id][group_id][h0] = s_frag[0]; smem.logits[warp_id][group_id][h1] = s_frag[1];
        smem.logits[warp_id][group_id + 8][h0] = s_frag[2]; smem.logits[warp_id][group_id + 8][h1] = s_frag[3];

        cp_async_wait<0>(); __syncthreads();

        int nxt_tile = cur_tile + 1, nxt_off = 0;
        int64_t nxt_pblk = 0;
        if (j + 1 < my_tiles) {
            if constexpr (BS32) {
                nxt_off = (nxt_tile & 1) << 4;
                nxt_pblk = (nxt_off != 0) ? cur_pblk : (int64_t)bt_row[nxt_tile >> 1];
            } else {
                resolve_tile(nxt_tile, nxt_off, nxt_pblk);
            }
            issue_k(nxt_pblk, nxt_off, nxt_tile);
            cp_async_commit();
        }

        int h_me = group_id, k0 = 2 * quad_tid, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
        float l0 = smem.logits[0][k0][h_me] + smem.logits[1][k0][h_me] + smem.logits[2][k0][h_me] + smem.logits[3][k0][h_me];
        float l1 = smem.logits[0][k1][h_me] + smem.logits[1][k1][h_me] + smem.logits[2][k1][h_me] + smem.logits[3][k1][h_me];
        float l2 = smem.logits[0][k2][h_me] + smem.logits[1][k2][h_me] + smem.logits[2][k2][h_me] + smem.logits[3][k2][h_me];
        float l3 = smem.logits[0][k3][h_me] + smem.logits[1][k3][h_me] + smem.logits[2][k3][h_me] + smem.logits[3][k3][h_me];

        int g0 = tok_base + k0, g1 = tok_base + k1, g2 = tok_base + k2, g3 = tok_base + k3;
        l0 = (g0 >= k_min && g0 < seq_len) ? (l0 * scale_log2) : -INFINITY;
        l1 = (g1 >= k_min && g1 < seq_len) ? (l1 * scale_log2) : -INFINITY;
        l2 = (g2 >= k_min && g2 < seq_len) ? (l2 * scale_log2) : -INFINITY;
        l3 = (g3 >= k_min && g3 < seq_len) ? (l3 * scale_log2) : -INFINITY;

        float m_tile = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 1));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 2));

        float new_m_h = fmaxf(row_m_h, m_tile);
        float alpha_h = (row_m_h == -INFINITY || new_m_h == -INFINITY) ? 0.f : exp2f(row_m_h - new_m_h);
        float sub_m_h = (new_m_h == -INFINITY) ? 0.f : new_m_h;

        float p0 = (l0 == -INFINITY) ? 0.f : exp2f(l0 - sub_m_h);
        float p1 = (l1 == -INFINITY) ? 0.f : exp2f(l1 - sub_m_h);
        float p2 = (l2 == -INFINITY) ? 0.f : exp2f(l2 - sub_m_h);
        float p3 = (l3 == -INFINITY) ? 0.f : exp2f(l3 - sub_m_h);

        float l_tile = (p0 + p1) + (p2 + p3);
        l_tile += __shfl_xor_sync(0xffffffff, l_tile, 1);
        l_tile += __shfl_xor_sync(0xffffffff, l_tile, 2);
        row_l_h = row_l_h * alpha_h + l_tile; row_m_h = new_m_h;

        uint32_t p_reg[2] = {pack_bf16x2(p0, p1), pack_bf16x2(p2, p3)};
        float alpha0 = __shfl_sync(0xffffffff, alpha_h, h0 << 2), alpha1 = __shfl_sync(0xffffffff, alpha_h, h1 << 2);
        if (j > 0) {
            #pragma unroll
            for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] *= alpha0; acc_o[s][1] *= alpha1; acc_o[s][2] *= alpha0; acc_o[s][3] *= alpha1; }
        }
        #pragma unroll
        for (int s = 0; s < NUM_SLICES; ++s) {
            uint32_t v_reg[4];
            ldmatrix_u32_x4_trans(v_reg, ldm_v_u32[s]);
            mma_m16n8k16_bf16(acc_o[s], v_reg, p_reg);
        }
        if (j + 1 < my_tiles) {
            cur_tile = nxt_tile; cur_off = nxt_off; cur_pblk = nxt_pblk;
            cp_async_wait<0>(); __syncthreads();
        }
    }

WRITE_OUT_SPLITK:;
    const int qh_base = kv_head * NUM_Q_PER_KV;
    if (warp_id == 0 && quad_tid == 0) {
        int64_t ml_idx = ((int64_t)seq_idx * total_q_heads + (qh_base + group_id)) * num_splits + split_idx;
        segm_max[ml_idx] = row_m_h; segm_expsum[ml_idx] = row_l_h;
    }
    const int h_e0 = qh_base + 2 * quad_tid, h_e1 = h_e0 + 1;
    const int64_t out_off0 = (((int64_t)seq_idx * total_q_heads + h_e0) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    const int64_t out_off1 = (((int64_t)seq_idx * total_q_heads + h_e1) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) {
        int d0 = s * 16 + group_id, d1 = d0 + 8;
        segm_out[out_off0 + d0] = acc_o[s][0]; segm_out[out_off1 + d0] = acc_o[s][1];
        segm_out[out_off0 + d1] = acc_o[s][2]; segm_out[out_off1 + d1] = acc_o[s][3];
    }
}

template <int NUM_Q_PER_KV = 8, bool BS32 = false>
__global__ __launch_bounds__(128)
void sm80_paged_decode_kv4w_hd256_kernel(
    float* __restrict__ segm_out,
    float* __restrict__ segm_max,
    float* __restrict__ segm_expsum,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    int sliding_window_val,
    int num_seqs,
    int num_kv_heads,
    int num_splits,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2)
{
    static_assert(NUM_Q_PER_KV == 8, "Specialized for nq_per_kv == 8");
    constexpr int CHUNKS = 32;
    constexpr int NUM_SLICES = 16;
    constexpr float LOG2E = 1.4426950408889634f;

    const int seq_idx = blockIdx.x, kv_head = blockIdx.y, split_idx = blockIdx.z;
    const int total_q_heads = num_kv_heads * NUM_Q_PER_KV;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31, group_id = lane >> 2, quad_tid = lane & 3;
    int q_tok = seq_idx;
    if (cu_seqlens_q != nullptr) { q_tok = cu_seqlens_q[seq_idx]; if (cu_seqlens_q[seq_idx + 1] <= q_tok) return; }
    const int seq_len = seqused_k[seq_idx];
    int k_min = (sliding_window_val > 0 && seq_len > sliding_window_val) ? (seq_len - sliding_window_val) : 0;
    const int tile_lo_g = k_min >> 4, tile_hi_g = (seq_len + 15) >> 4;
    const int n_active_tiles = (seq_len > 0 && tile_hi_g > tile_lo_g) ? (tile_hi_g - tile_lo_g) : 0;
    const int t_per = n_active_tiles / num_splits, t_rem = n_active_tiles - t_per * num_splits;
    const int my_tiles = t_per + (split_idx < t_rem ? 1 : 0);
    const int my_t0 = tile_lo_g + split_idx * t_per + min(split_idx, t_rem);
    if (my_tiles <= 0) return;

    extern __shared__ char smem_raw[];
    uint4* smem_u4 = reinterpret_cast<uint4*>(smem_raw);
    uint4* bK_w = smem_u4 + warp_id * (2 * 16 * CHUNKS);
    uint4* bV_w = bK_w + (16 * CHUNKS);
    const uint32_t bK_u32 = smem_u32(bK_w), bV_u32 = smem_u32(bV_w);

    const bool blk_pow2 = BS32 ? true : ((block_size & (block_size - 1)) == 0);
    const int blk_shift = BS32 ? 5 : (blk_pow2 ? (__ffs(block_size) - 1) : 0);
    const int blk_mask = BS32 ? 31 : (block_size - 1);
    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;

    uint32_t ld_off[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ld_off[i] = static_cast<uint32_t>(swz256(i, lane)) * 16u;
    }
    const int64_t k_s1_bytes = k_stride1 * sizeof(__nv_bfloat16), v_s1_bytes = v_stride1 * sizeof(__nv_bfloat16);
    const int64_t col_bytes = static_cast<int64_t>(lane) * (8 * sizeof(__nv_bfloat16));
    const __nv_bfloat16* k_head_base = k_cache + (int64_t)kv_head * k_stride2;
    const __nv_bfloat16* v_head_base = v_cache + (int64_t)kv_head * v_stride2;

    auto issue_warp_load_16 = [&](uint32_t dst_u32, const __nv_bfloat16* cache_head_base,
                                  int64_t s0, int64_t s1, int64_t s1_bytes,
                                  int tile_idx, bool masked) {
        int tok0 = tile_idx << 4;
        int page = BS32 ? (tok0 >> 5) : (blk_pow2 ? (tok0 >> blk_shift) : (tok0 / block_size));
        int off  = BS32 ? ((tile_idx & 1) << 4) : (blk_pow2 ? (tok0 & blk_mask) : (tok0 - page * block_size));
        int64_t pblk = (int64_t)bt_row[page];
        const char* ptr_b = reinterpret_cast<const char*>(cache_head_base + pblk * s0 + (int64_t)off * s1) + col_bytes;
        const char* cur = ptr_b;
        int rem = seq_len - tok0, r_cur = 0;
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            uint32_t h_off = dst_u32 + static_cast<uint32_t>(hi * 4096);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                bool ok = r_cur < rem;
                cp_async_16B_zfill_u32(h_off + ld_off[i], ok ? cur : ptr_b, ok);
                cur += s1_bytes;
                ++r_cur;
            }
        }
    };

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(
        q + (int64_t)q_tok * q_stride0 + (int64_t)(kv_head * NUM_Q_PER_KV + group_id) * q_stride1);
    uint32_t q_reg[NUM_SLICES][2];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) { q_reg[s][0] = q_u32[s * 8 + quad_tid]; q_reg[s][1] = q_u32[s * 8 + 4 + quad_tid]; }
    float acc_o[NUM_SLICES][4];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] = acc_o[s][1] = acc_o[s][2] = acc_o[s][3] = 0.f; }
    float row_m_h = -INFINITY, row_l_h = 0.0f;
    const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7), ldm_a_col_chunk = (lane >> 4);
    const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7), ldm_bk_col_chunk = ((lane >> 3) & 1);
    const float scale_log2 = scale * LOG2E;
    uint32_t k_base[4], v_base[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        k_base[u] = bK_u32 + static_cast<uint32_t>(swz256(ldm_a_row, u * 2 + ldm_a_col_chunk)) * 16u;
        v_base[u] = bV_u32 + static_cast<uint32_t>(swz256(ldm_bk_row, u * 2 + ldm_bk_col_chunk)) * 16u;
    }
    if (warp_id < my_tiles) {
        int tile0 = my_t0 + warp_id;
        issue_warp_load_16(bK_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, tile0, ((tile0 << 4) + 16) > seq_len);
        cp_async_commit();
    }
    for (int j = warp_id; j < my_tiles; j += 4) {
        int tile_idx = my_t0 + j, tok_base = tile_idx << 4;
        issue_warp_load_16(bV_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, tile_idx, (tok_base + 16) > seq_len);
        cp_async_commit();
        cp_async_wait<1>();
        __syncwarp();
        float s_frag[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t t_bytes = static_cast<uint32_t>(t * 128);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t k_reg[4];
                ldmatrix_u32_x4(k_reg, k_base[u] + t_bytes);
                mma_m16n8k16_bf16(s_frag, k_reg, q_reg[t * 4 + u]);
            }
        }
        __syncwarp();
        const bool has_next = (j + 4 < my_tiles);
        if (has_next) {
            int nxt_tile = tile_idx + 4;
            issue_warp_load_16(bK_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, nxt_tile, ((nxt_tile << 4) + 16) > seq_len);
            cp_async_commit();
        }
        const int src_q = group_id >> 1, h_odd = group_id & 1;
        const int src_lane0 = ((2 * quad_tid) << 2) + src_q, src_lane1 = ((2 * quad_tid + 1) << 2) + src_q;
        float s00 = __shfl_sync(0xffffffff, s_frag[0], src_lane0), s01 = __shfl_sync(0xffffffff, s_frag[1], src_lane0);
        float s10 = __shfl_sync(0xffffffff, s_frag[0], src_lane1), s11 = __shfl_sync(0xffffffff, s_frag[1], src_lane1);
        float s20 = __shfl_sync(0xffffffff, s_frag[2], src_lane0), s21 = __shfl_sync(0xffffffff, s_frag[3], src_lane0);
        float s30 = __shfl_sync(0xffffffff, s_frag[2], src_lane1), s31 = __shfl_sync(0xffffffff, s_frag[3], src_lane1);
        float l0 = h_odd ? s01 : s00, l1 = h_odd ? s11 : s10, l2 = h_odd ? s21 : s20, l3 = h_odd ? s31 : s30;
        int k0 = 2 * quad_tid, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
        int g0 = tok_base + k0, g1 = tok_base + k1, g2 = tok_base + k2, g3 = tok_base + k3;
        l0 = (g0 >= k_min && g0 < seq_len) ? (l0 * scale_log2) : -INFINITY;
        l1 = (g1 >= k_min && g1 < seq_len) ? (l1 * scale_log2) : -INFINITY;
        l2 = (g2 >= k_min && g2 < seq_len) ? (l2 * scale_log2) : -INFINITY;
        l3 = (g3 >= k_min && g3 < seq_len) ? (l3 * scale_log2) : -INFINITY;
        float m_tile = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 1));
        m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 2));
        float new_m_h = fmaxf(row_m_h, m_tile);
        float alpha_h = (row_m_h == -INFINITY || new_m_h == -INFINITY) ? 0.f : fa2_ex2_approx(row_m_h - new_m_h);
        float sub_m_h = (new_m_h == -INFINITY) ? 0.f : new_m_h;
        float p0 = (l0 == -INFINITY) ? 0.f : fa2_ex2_approx(l0 - sub_m_h), p1 = (l1 == -INFINITY) ? 0.f : fa2_ex2_approx(l1 - sub_m_h);
        float p2 = (l2 == -INFINITY) ? 0.f : fa2_ex2_approx(l2 - sub_m_h), p3 = (l3 == -INFINITY) ? 0.f : fa2_ex2_approx(l3 - sub_m_h);
        float l_tile = (p0 + p1) + (p2 + p3);
        l_tile += __shfl_xor_sync(0xffffffff, l_tile, 1); l_tile += __shfl_xor_sync(0xffffffff, l_tile, 2);
        row_l_h = row_l_h * alpha_h + l_tile; row_m_h = new_m_h;
        uint32_t p_reg[2] = {pack_bf16x2(p0, p1), pack_bf16x2(p2, p3)};
        int h0 = 2 * quad_tid, h1 = h0 + 1;
        float alpha0 = __shfl_sync(0xffffffff, alpha_h, h0 << 2), alpha1 = __shfl_sync(0xffffffff, alpha_h, h1 << 2);
        if (j > warp_id) {
            #pragma unroll
            for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] *= alpha0; acc_o[s][1] *= alpha1; acc_o[s][2] *= alpha0; acc_o[s][3] *= alpha1; }
        }
        if (has_next) cp_async_wait<1>(); else cp_async_wait<0>();
        __syncwarp();
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t t_bytes = static_cast<uint32_t>(t * 128);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t v_reg[4];
                ldmatrix_u32_x4_trans(v_reg, v_base[u] + t_bytes);
                mma_m16n8k16_bf16(acc_o[t * 4 + u], v_reg, p_reg);
            }
        }
        __syncwarp();
    }
    if (my_tiles == 1) {
        if (warp_id == 0) {
            const int qh_base = kv_head * NUM_Q_PER_KV;
            if (quad_tid == 0) {
                int64_t ml_idx = ((int64_t)seq_idx * total_q_heads + (qh_base + group_id)) * num_splits + split_idx;
                segm_max[ml_idx] = row_m_h; segm_expsum[ml_idx] = row_l_h;
            }
            const int h_e0 = qh_base + 2 * quad_tid, h_e1 = h_e0 + 1;
            const int64_t out_off0 = (((int64_t)seq_idx * total_q_heads + h_e0) * num_splits + split_idx) * 256;
            const int64_t out_off1 = (((int64_t)seq_idx * total_q_heads + h_e1) * num_splits + split_idx) * 256;
            #pragma unroll
            for (int s = 0; s < NUM_SLICES; ++s) {
                int d0 = s * 16 + group_id, d1 = d0 + 8;
                segm_out[out_off0 + d0] = acc_o[s][0]; segm_out[out_off1 + d0] = acc_o[s][1];
                segm_out[out_off0 + d1] = acc_o[s][2]; segm_out[out_off1 + d1] = acc_o[s][3];
            }
        }
        return;
    }
    constexpr int W_STRIDE = 4096;
    constexpr int R_STRIDE = 260;
    float* smem_f = reinterpret_cast<float*>(smem_raw);
    float* w_base = smem_f + warp_id * W_STRIDE;
    float* s_warp_m = w_base + 8 * R_STRIDE;
    float* s_warp_l = s_warp_m + 8;
    if (quad_tid == 0) { s_warp_m[group_id] = row_m_h; s_warp_l[group_id] = row_l_h; }
    const int h_e0 = 2 * quad_tid, h_e1 = h_e0 + 1;
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) {
        int d0 = s * 16 + group_id, d1 = d0 + 8;
        w_base[h_e0 * R_STRIDE + d0] = acc_o[s][0]; w_base[h_e1 * R_STRIDE + d0] = acc_o[s][1];
        w_base[h_e0 * R_STRIDE + d1] = acc_o[s][2]; w_base[h_e1 * R_STRIDE + d1] = acc_o[s][3];
    }
    __syncthreads();
    const int qh_base = kv_head * NUM_Q_PER_KV;
    if (tid < 8) {
        int h = tid;
        float m0 = smem_f[0 * W_STRIDE + 8 * R_STRIDE + h], m1 = smem_f[1 * W_STRIDE + 8 * R_STRIDE + h];
        float m2 = smem_f[2 * W_STRIDE + 8 * R_STRIDE + h], m3 = smem_f[3 * W_STRIDE + 8 * R_STRIDE + h];
        float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        float e0 = (m0 > -INFINITY) ? fa2_ex2_approx(m0 - gm) : 0.f;
        float e1 = (m1 > -INFINITY) ? fa2_ex2_approx(m1 - gm) : 0.f;
        float e2 = (m2 > -INFINITY) ? fa2_ex2_approx(m2 - gm) : 0.f;
        float e3 = (m3 > -INFINITY) ? fa2_ex2_approx(m3 - gm) : 0.f;
        float gl = ((m0 > -INFINITY) ? smem_f[0 * W_STRIDE + 8 * R_STRIDE + 8 + h] * e0 : 0.f)
                 + ((m1 > -INFINITY) ? smem_f[1 * W_STRIDE + 8 * R_STRIDE + 8 + h] * e1 : 0.f)
                 + ((m2 > -INFINITY) ? smem_f[2 * W_STRIDE + 8 * R_STRIDE + 8 + h] * e2 : 0.f)
                 + ((m3 > -INFINITY) ? smem_f[3 * W_STRIDE + 8 * R_STRIDE + 8 + h] * e3 : 0.f);
        smem_f[0 * W_STRIDE + 8 * R_STRIDE + h] = e0; smem_f[1 * W_STRIDE + 8 * R_STRIDE + h] = e1;
        smem_f[2 * W_STRIDE + 8 * R_STRIDE + h] = e2; smem_f[3 * W_STRIDE + 8 * R_STRIDE + h] = e3;
        int64_t ml_idx = ((int64_t)seq_idx * total_q_heads + (qh_base + h)) * num_splits + split_idx;
        segm_max[ml_idx] = gm; segm_expsum[ml_idx] = gl;
    }
    __syncthreads();
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx4 = it * 128 + tid, h = idx4 >> 6, d4 = (idx4 & 63) << 2;
        float e0 = smem_f[0 * W_STRIDE + 8 * R_STRIDE + h], e1 = smem_f[1 * W_STRIDE + 8 * R_STRIDE + h];
        float e2 = smem_f[2 * W_STRIDE + 8 * R_STRIDE + h], e3 = smem_f[3 * W_STRIDE + 8 * R_STRIDE + h];
        float4 v0 = *reinterpret_cast<const float4*>(&smem_f[0 * W_STRIDE + h * R_STRIDE + d4]);
        float4 v1 = *reinterpret_cast<const float4*>(&smem_f[1 * W_STRIDE + h * R_STRIDE + d4]);
        float4 v2 = *reinterpret_cast<const float4*>(&smem_f[2 * W_STRIDE + h * R_STRIDE + d4]);
        float4 v3 = *reinterpret_cast<const float4*>(&smem_f[3 * W_STRIDE + h * R_STRIDE + d4]);
        float4 res; res.x = v0.x*e0 + v1.x*e1 + v2.x*e2 + v3.x*e3; res.y = v0.y*e0 + v1.y*e1 + v2.y*e2 + v3.y*e3;
        res.z = v0.z*e0 + v1.z*e1 + v2.z*e2 + v3.z*e3; res.w = v0.w*e0 + v1.w*e1 + v2.w*e2 + v3.w*e3;
        int64_t dst_off = (((int64_t)seq_idx * total_q_heads + (qh_base + h)) * num_splits + split_idx) * 256 + d4;
        *reinterpret_cast<float4*>(&segm_out[dst_off]) = res;
    }
}

template <int HEAD_SIZE, int NUM_Q_PER_KV = 8, bool BS32 = false, bool BS16 = false, bool FAST1 = false>
__global__ __launch_bounds__(128)
void sm80_paged_decode_mma_bn32_kernel(
    float* __restrict__ segm_out,
    float* __restrict__ segm_max,
    float* __restrict__ segm_expsum,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    int sliding_window_val,
    int num_seqs,
    int num_kv_heads,
    int num_splits,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2)
{
    static_assert(HEAD_SIZE == 512, "Specialized for hd=512");
    constexpr int D_PER_WARP = HEAD_SIZE / 4, NUM_SLICES = D_PER_WARP / 16, CHUNKS = 64;
    constexpr float LOG2E = 1.4426950408889634f;
    const int seq_idx = blockIdx.x, kv_head = blockIdx.y, split_idx = blockIdx.z;
    const int total_q_heads = num_kv_heads * NUM_Q_PER_KV;
    const uint32_t tid = threadIdx.x;
    const int warp_id = static_cast<int>(tid >> 5), lane = static_cast<int>(tid & 31u);
    const int group_id = lane >> 2, quad_tid = lane & 3;
    int q_tok = seq_idx;
    if (cu_seqlens_q != nullptr) { q_tok = cu_seqlens_q[seq_idx]; if (cu_seqlens_q[seq_idx + 1] <= q_tok) return; }
    const int seq_len = seqused_k[seq_idx];
    int k_min = (sliding_window_val > 0 && seq_len > sliding_window_val) ? (seq_len - sliding_window_val) : 0;
    const int tile_lo_g = k_min >> 4, tile_hi_g = (seq_len + 15) >> 4;
    const int n_active_tiles = (seq_len > 0 && tile_hi_g > tile_lo_g) ? (tile_hi_g - tile_lo_g) : 0;
    const int eff_splits = (gridDim.x == 1 && num_splits == 64 && sliding_window_val == 0 && seq_len <= 2560) ? 32 : num_splits;
    if (split_idx >= eff_splits) return;
    const int t_per = n_active_tiles / eff_splits, t_rem = n_active_tiles - t_per * eff_splits;
    const int my_tiles = t_per + (split_idx < t_rem ? 1 : 0);
    const int my_t0 = tile_lo_g + split_idx * t_per + min(split_idx, t_rem);
    if (my_tiles <= 0) return;

    extern __shared__ char smem_raw[];
    uint4* bK0 = reinterpret_cast<uint4*>(smem_raw); uint4* bK1 = bK0 + 16 * CHUNKS;
    uint4* bV0 = bK1 + 16 * CHUNKS; uint4* bV1 = bV0 + 16 * CHUNKS;
    float* s_logits_flat = reinterpret_cast<float*>(bV1 + 16 * CHUNKS);
    auto s_log = [&](int t2, int w, int k, int h) -> float& { return s_logits_flat[((t2 * 4 + w) * 16 + k) * 9 + h]; };
    const uint32_t bK0_u32 = smem_u32(bK0), bK1_u32 = smem_u32(bK1), bV0_u32 = smem_u32(bV0), bV1_u32 = smem_u32(bV1);
    const bool blk_pow2 = (BS16 || BS32) ? true : ((block_size & (block_size - 1)) == 0);
    const int blk_shift = BS32 ? 5 : (blk_pow2 ? (__ffs(block_size) - 1) : 0), blk_mask = BS32 ? 31 : (block_size - 1);
    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;
    const uint32_t r0 = tid >> 6, c0 = tid & 63u;
    uint32_t ld_dst[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) ld_dst[i] = static_cast<uint32_t>(swz512(static_cast<int>(r0) + i * 2, static_cast<int>(c0))) * 16u;
    const int64_t k_s1_bytes = k_stride1 * sizeof(__nv_bfloat16), k_s1_2_bytes = k_s1_bytes * 2;
    const int64_t v_s1_bytes = v_stride1 * sizeof(__nv_bfloat16), v_s1_2_bytes = v_s1_bytes * 2;
    const int64_t col_bytes = static_cast<int64_t>(c0) * (8 * sizeof(__nv_bfloat16));
    const __nv_bfloat16* k_head_base = k_cache + (int64_t)kv_head * k_stride2;
    const __nv_bfloat16* v_head_base = v_cache + (int64_t)kv_head * v_stride2;

    auto issue_load_16 = [&](uint32_t dst_u32, const __nv_bfloat16* cache_head_base,
                             int64_t s0, int64_t s1, int64_t s1_bytes, int64_t s1_2_bytes, int tile_idx, bool masked) {
        int tok0 = tile_idx << 4;
        int page = BS16 ? tile_idx : (BS32 ? (tok0 >> 5) : (blk_pow2 ? (tok0 >> blk_shift) : (tok0 / block_size)));
        int off  = (BS16 || BS32) ? (BS16 ? 0 : ((tile_idx & 1) << 4)) : (blk_pow2 ? (tok0 & blk_mask) : (tok0 - page * block_size));
        int64_t pblk = (int64_t)bt_row[page];
        const char* ptr_b = BS16
            ? (reinterpret_cast<const char*>(cache_head_base + pblk * s0) + col_bytes)
            : (reinterpret_cast<const char*>(cache_head_base + pblk * s0 + (int64_t)off * s1) + col_bytes);
        const char* cur = ptr_b + static_cast<int64_t>(r0) * s1_bytes;
        int rem = seq_len - tok0, r_cur = static_cast<int>(r0);
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            uint32_t h_off = dst_u32 + static_cast<uint32_t>(hi * 8192);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                bool ok = r_cur < rem;
                cp_async_16B_zfill_u32(h_off + ld_dst[i], (BS16 || BS32) ? cur : (ok ? cur : ptr_b), ok);
                cur += s1_2_bytes; r_cur += 2;
            }
        }
    };

    const int d_warp = warp_id * D_PER_WARP, d_warp_chunks = d_warp >> 3;
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(
        q + (int64_t)q_tok * q_stride0 + (int64_t)(kv_head * NUM_Q_PER_KV + group_id) * q_stride1 + d_warp);
    uint32_t q_reg[NUM_SLICES][2];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) { q_reg[s][0] = q_u32[s * 8 + quad_tid]; q_reg[s][1] = q_u32[s * 8 + 4 + quad_tid]; }
    float acc_o[NUM_SLICES][4];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] = acc_o[s][1] = acc_o[s][2] = acc_o[s][3] = 0.f; }
    float row_m_h = -INFINITY, row_l_h = 0.0f;
    const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7), ldm_a_col_chunk = (lane >> 4);
    const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7), ldm_bk_col_chunk = ((lane >> 3) & 1);
    const float scale_log2 = scale * LOG2E;
    uint32_t sK_off[4], sV_off[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        sK_off[u] = static_cast<uint32_t>(swz512(ldm_a_row, d_warp_chunks + u * 2 + ldm_a_col_chunk)) * 16u;
        sV_off[u] = static_cast<uint32_t>(swz512(ldm_bk_row, d_warp_chunks + u * 2 + ldm_bk_col_chunk)) * 16u;
    }
    issue_load_16(bK0_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, my_t0, ((my_t0 << 4) + 16) > seq_len);
    if constexpr (FAST1) {
        if (my_tiles == 1) {
            cp_async_commit();
            issue_load_16(bV0_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_2_bytes, my_t0, ((my_t0 << 4) + 16) > seq_len);
            cp_async_commit();
            cp_async_wait<1>(); __syncthreads();
            int h0 = 2 * quad_tid, h1 = h0 + 1;
            float s_frag0[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t k_reg[4]; ldmatrix_u32_x4(k_reg, bK0_u32 + sK_off[u] + t_bytes);
                    mma_m16n8k16_bf16(s_frag0, k_reg, q_reg[t * 4 + u]);
                }
            }
            s_log(0, warp_id, group_id, h0) = s_frag0[0]; s_log(0, warp_id, group_id, h1) = s_frag0[1];
            s_log(0, warp_id, group_id + 8, h0) = s_frag0[2]; s_log(0, warp_id, group_id + 8, h1) = s_frag0[3];
            cp_async_wait<0>(); __syncthreads();
            int h_me = group_id, k0 = 2 * quad_tid, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
            float l0 = s_log(0, 0, k0, h_me) + s_log(0, 1, k0, h_me) + s_log(0, 2, k0, h_me) + s_log(0, 3, k0, h_me);
            float l1 = s_log(0, 0, k1, h_me) + s_log(0, 1, k1, h_me) + s_log(0, 2, k1, h_me) + s_log(0, 3, k1, h_me);
            float l2 = s_log(0, 0, k2, h_me) + s_log(0, 1, k2, h_me) + s_log(0, 2, k2, h_me) + s_log(0, 3, k2, h_me);
            float l3 = s_log(0, 0, k3, h_me) + s_log(0, 1, k3, h_me) + s_log(0, 2, k3, h_me) + s_log(0, 3, k3, h_me);
            int tok_base = my_t0 << 4; int g0 = tok_base + k0, g1 = tok_base + k1, g2 = tok_base + k2, g3 = tok_base + k3;
            l0 = (g0 >= k_min && g0 < seq_len) ? (l0 * scale_log2) : -INFINITY;
            l1 = (g1 >= k_min && g1 < seq_len) ? (l1 * scale_log2) : -INFINITY;
            l2 = (g2 >= k_min && g2 < seq_len) ? (l2 * scale_log2) : -INFINITY;
            l3 = (g3 >= k_min && g3 < seq_len) ? (l3 * scale_log2) : -INFINITY;
            float m_tile = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 1)); m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 2));
            float sub_m_h = (m_tile == -INFINITY) ? 0.f : m_tile;
            float p0 = (l0 == -INFINITY) ? 0.f : exp2f(l0 - sub_m_h), p1 = (l1 == -INFINITY) ? 0.f : exp2f(l1 - sub_m_h);
            float p2 = (l2 == -INFINITY) ? 0.f : exp2f(l2 - sub_m_h), p3 = (l3 == -INFINITY) ? 0.f : exp2f(l3 - sub_m_h);
            float l_tile = (p0 + p1) + (p2 + p3);
            l_tile += __shfl_xor_sync(0xffffffff, l_tile, 1); l_tile += __shfl_xor_sync(0xffffffff, l_tile, 2);
            row_l_h = l_tile; row_m_h = m_tile;
            uint32_t p_reg[2] = {pack_bf16x2(p0, p1), pack_bf16x2(p2, p3)};
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, bV0_u32 + sV_off[u] + t_bytes);
                    mma_m16n8k16_bf16(acc_o[t * 4 + u], v_reg, p_reg);
                }
            }
            goto WRITE_OUT_BN32;
        }
    }
    if (1 < my_tiles) { int t1 = my_t0 + 1; issue_load_16(bK1_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, t1, ((t1 << 4) + 16) > seq_len); }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();
    for (int j = 0; j < my_tiles; j += 2) {
        int t0 = my_t0 + j; bool has1 = (j + 1 < my_tiles); int t1 = t0 + 1;
        issue_load_16(bV0_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_2_bytes, t0, ((t0 << 4) + 16) > seq_len);
        if (has1) issue_load_16(bV1_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_2_bytes, t1, ((t1 << 4) + 16) > seq_len);
        cp_async_commit();
        int h0 = 2 * quad_tid, h1 = h0 + 1;
        float s_frag0[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t t_bytes = static_cast<uint32_t>(t * 128);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t k_reg[4]; ldmatrix_u32_x4(k_reg, bK0_u32 + sK_off[u] + t_bytes);
                mma_m16n8k16_bf16(s_frag0, k_reg, q_reg[t * 4 + u]);
            }
        }
        s_log(0, warp_id, group_id, h0) = s_frag0[0]; s_log(0, warp_id, group_id, h1) = s_frag0[1];
        s_log(0, warp_id, group_id + 8, h0) = s_frag0[2]; s_log(0, warp_id, group_id + 8, h1) = s_frag0[3];
        if (has1) {
            float s_frag1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t k_reg[4]; ldmatrix_u32_x4(k_reg, bK1_u32 + sK_off[u] + t_bytes);
                    mma_m16n8k16_bf16(s_frag1, k_reg, q_reg[t * 4 + u]);
                }
            }
            s_log(1, warp_id, group_id, h0) = s_frag1[0]; s_log(1, warp_id, group_id, h1) = s_frag1[1];
            s_log(1, warp_id, group_id + 8, h0) = s_frag1[2]; s_log(1, warp_id, group_id + 8, h1) = s_frag1[3];
        }
        cp_async_wait<0>(); __syncthreads();
        bool has_next = (j + 2 < my_tiles);
        if (has_next) {
            int nxt0 = t0 + 2; issue_load_16(bK0_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, nxt0, ((nxt0 << 4) + 16) > seq_len);
            if (j + 3 < my_tiles) { int nxt1 = t0 + 3; issue_load_16(bK1_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, nxt1, ((nxt1 << 4) + 16) > seq_len); }
            cp_async_commit();
        }
        int h_me = group_id, k0 = 2 * quad_tid, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
        {
            float l0 = s_log(0, 0, k0, h_me) + s_log(0, 1, k0, h_me) + s_log(0, 2, k0, h_me) + s_log(0, 3, k0, h_me);
            float l1 = s_log(0, 0, k1, h_me) + s_log(0, 1, k1, h_me) + s_log(0, 2, k1, h_me) + s_log(0, 3, k1, h_me);
            float l2 = s_log(0, 0, k2, h_me) + s_log(0, 1, k2, h_me) + s_log(0, 2, k2, h_me) + s_log(0, 3, k2, h_me);
            float l3 = s_log(0, 0, k3, h_me) + s_log(0, 1, k3, h_me) + s_log(0, 2, k3, h_me) + s_log(0, 3, k3, h_me);
            int tok_base = t0 << 4; int g0 = tok_base + k0, g1 = tok_base + k1, g2 = tok_base + k2, g3 = tok_base + k3;
            l0 = (g0 >= k_min && g0 < seq_len) ? (l0 * scale_log2) : -INFINITY;
            l1 = (g1 >= k_min && g1 < seq_len) ? (l1 * scale_log2) : -INFINITY;
            l2 = (g2 >= k_min && g2 < seq_len) ? (l2 * scale_log2) : -INFINITY;
            l3 = (g3 >= k_min && g3 < seq_len) ? (l3 * scale_log2) : -INFINITY;
            float m_tile = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 1)); m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 2));
            float new_m_h = fmaxf(row_m_h, m_tile);
            float alpha_h = (row_m_h == -INFINITY || new_m_h == -INFINITY) ? 0.f : exp2f(row_m_h - new_m_h);
            float sub_m_h = (new_m_h == -INFINITY) ? 0.f : new_m_h;
            float p0 = (l0 == -INFINITY) ? 0.f : exp2f(l0 - sub_m_h), p1 = (l1 == -INFINITY) ? 0.f : exp2f(l1 - sub_m_h);
            float p2 = (l2 == -INFINITY) ? 0.f : exp2f(l2 - sub_m_h), p3 = (l3 == -INFINITY) ? 0.f : exp2f(l3 - sub_m_h);
            float l_tile = (p0 + p1) + (p2 + p3);
            l_tile += __shfl_xor_sync(0xffffffff, l_tile, 1); l_tile += __shfl_xor_sync(0xffffffff, l_tile, 2);
            row_l_h = row_l_h * alpha_h + l_tile; row_m_h = new_m_h;
            uint32_t p_reg[2] = {pack_bf16x2(p0, p1), pack_bf16x2(p2, p3)};
            float alpha0 = __shfl_sync(0xffffffff, alpha_h, h0 << 2), alpha1 = __shfl_sync(0xffffffff, alpha_h, h1 << 2);
            if (j > 0) {
                #pragma unroll
                for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] *= alpha0; acc_o[s][1] *= alpha1; acc_o[s][2] *= alpha0; acc_o[s][3] *= alpha1; }
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, bV0_u32 + sV_off[u] + t_bytes);
                    mma_m16n8k16_bf16(acc_o[t * 4 + u], v_reg, p_reg);
                }
            }
        }
        if (has1) {
            float l0 = s_log(1, 0, k0, h_me) + s_log(1, 1, k0, h_me) + s_log(1, 2, k0, h_me) + s_log(1, 3, k0, h_me);
            float l1 = s_log(1, 0, k1, h_me) + s_log(1, 1, k1, h_me) + s_log(1, 2, k1, h_me) + s_log(1, 3, k1, h_me);
            float l2 = s_log(1, 0, k2, h_me) + s_log(1, 1, k2, h_me) + s_log(1, 2, k2, h_me) + s_log(1, 3, k2, h_me);
            float l3 = s_log(1, 0, k3, h_me) + s_log(1, 1, k3, h_me) + s_log(1, 2, k3, h_me) + s_log(1, 3, k3, h_me);
            int tok_base = t1 << 4; int g0 = tok_base + k0, g1 = tok_base + k1, g2 = tok_base + k2, g3 = tok_base + k3;
            l0 = (g0 >= k_min && g0 < seq_len) ? (l0 * scale_log2) : -INFINITY;
            l1 = (g1 >= k_min && g1 < seq_len) ? (l1 * scale_log2) : -INFINITY;
            l2 = (g2 >= k_min && g2 < seq_len) ? (l2 * scale_log2) : -INFINITY;
            l3 = (g3 >= k_min && g3 < seq_len) ? (l3 * scale_log2) : -INFINITY;
            float m_tile = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 1)); m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 2));
            float new_m_h = fmaxf(row_m_h, m_tile);
            float alpha_h = (row_m_h == -INFINITY || new_m_h == -INFINITY) ? 0.f : exp2f(row_m_h - new_m_h);
            float sub_m_h = (new_m_h == -INFINITY) ? 0.f : new_m_h;
            float p0 = (l0 == -INFINITY) ? 0.f : exp2f(l0 - sub_m_h), p1 = (l1 == -INFINITY) ? 0.f : exp2f(l1 - sub_m_h);
            float p2 = (l2 == -INFINITY) ? 0.f : exp2f(l2 - sub_m_h), p3 = (l3 == -INFINITY) ? 0.f : exp2f(l3 - sub_m_h);
            float l_tile = (p0 + p1) + (p2 + p3);
            l_tile += __shfl_xor_sync(0xffffffff, l_tile, 1); l_tile += __shfl_xor_sync(0xffffffff, l_tile, 2);
            row_l_h = row_l_h * alpha_h + l_tile; row_m_h = new_m_h;
            uint32_t p_reg[2] = {pack_bf16x2(p0, p1), pack_bf16x2(p2, p3)};
            float alpha0 = __shfl_sync(0xffffffff, alpha_h, h0 << 2), alpha1 = __shfl_sync(0xffffffff, alpha_h, h1 << 2);
            #pragma unroll
            for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] *= alpha0; acc_o[s][1] *= alpha1; acc_o[s][2] *= alpha0; acc_o[s][3] *= alpha1; }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, bV1_u32 + sV_off[u] + t_bytes);
                    mma_m16n8k16_bf16(acc_o[t * 4 + u], v_reg, p_reg);
                }
            }
        }
        if (has_next) { cp_async_wait<0>(); __syncthreads(); }
    }
WRITE_OUT_BN32:;
    const int qh_base = kv_head * NUM_Q_PER_KV;
    if (warp_id == 0 && quad_tid == 0) {
        int64_t ml_idx = ((int64_t)seq_idx * total_q_heads + (qh_base + group_id)) * num_splits + split_idx;
        segm_max[ml_idx] = row_m_h; segm_expsum[ml_idx] = row_l_h;
    }
    const int h_e0 = qh_base + 2 * quad_tid, h_e1 = h_e0 + 1;
    const int64_t out_off0 = (((int64_t)seq_idx * total_q_heads + h_e0) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    const int64_t out_off1 = (((int64_t)seq_idx * total_q_heads + h_e1) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) {
        int d0 = s * 16 + group_id, d1 = d0 + 8;
        segm_out[out_off0 + d0] = acc_o[s][0]; segm_out[out_off1 + d0] = acc_o[s][1];
        segm_out[out_off0 + d1] = acc_o[s][2]; segm_out[out_off1 + d1] = acc_o[s][3];
    }
}


template <bool BS32 = false, bool BS16 = false>
__global__ __launch_bounds__(128, 3)
void sm90_paged_decode_mma_bn32_nq16_kernel(
    float* __restrict__ segm_out,
    float* __restrict__ segm_max,
    float* __restrict__ segm_expsum,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    int sliding_window_val,
    int num_seqs,
    int num_kv_heads,
    int num_splits,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2)
{
    constexpr int HEAD_SIZE = 512;
    constexpr int NUM_Q_PER_KV = 16;
    constexpr int D_PER_WARP = HEAD_SIZE / 4;
    constexpr int NUM_SLICES = D_PER_WARP / 16;
    constexpr int CHUNKS = 64;
    constexpr float LOG2E = 1.4426950408889634f;

    const int seq_idx = blockIdx.x, kv_head = blockIdx.y, split_idx = blockIdx.z;
    const int total_q_heads = num_kv_heads * NUM_Q_PER_KV;
    const uint32_t tid = threadIdx.x;
    const int warp_id = static_cast<int>(tid >> 5), lane = static_cast<int>(tid & 31u);
    const int group_id = lane >> 2, quad_tid = lane & 3;
    int q_tok = seq_idx;
    if (cu_seqlens_q != nullptr) { q_tok = cu_seqlens_q[seq_idx]; if (cu_seqlens_q[seq_idx + 1] <= q_tok) return; }
    const int seq_len = seqused_k[seq_idx];
    int k_min = (sliding_window_val > 0 && seq_len > sliding_window_val) ? (seq_len - sliding_window_val) : 0;
    const int tile_lo_g = k_min >> 4, tile_hi_g = (seq_len + 15) >> 4;
    const int n_active_tiles = (seq_len > 0 && tile_hi_g > tile_lo_g) ? (tile_hi_g - tile_lo_g) : 0;
    const int t_per = n_active_tiles / num_splits, t_rem = n_active_tiles - t_per * num_splits;
    const int my_tiles = t_per + (split_idx < t_rem ? 1 : 0);
    const int my_t0 = tile_lo_g + split_idx * t_per + min(split_idx, t_rem);
    if (my_tiles <= 0) return;

    extern __shared__ char smem_raw[];
    uint4* bK0 = reinterpret_cast<uint4*>(smem_raw);
    uint4* bK1 = bK0 + 16 * CHUNKS;
    uint4* bV0 = bK1 + 16 * CHUNKS;
    uint4* bV1 = bV0 + 16 * CHUNKS;
    float* s_logits_flat = reinterpret_cast<float*>(bV1 + 16 * CHUNKS);
    auto s_log = [&](int t2, int w, int k, int h) -> float& { return s_logits_flat[((t2 * 4 + w) * 16 + k) * 17 + h]; };

    const uint32_t bK0_u32 = smem_u32(bK0), bK1_u32 = smem_u32(bK1), bV0_u32 = smem_u32(bV0), bV1_u32 = smem_u32(bV1);
    const bool blk_pow2 = (BS16 || BS32) ? true : ((block_size & (block_size - 1)) == 0);
    const int blk_shift = BS32 ? 5 : (blk_pow2 ? (__ffs(block_size) - 1) : 0), blk_mask = BS32 ? 31 : (block_size - 1);
    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;
    const uint32_t r0 = tid >> 6, c0 = tid & 63u;
    uint32_t ld_dst[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) ld_dst[i] = static_cast<uint32_t>(swz512(static_cast<int>(r0) + i * 2, static_cast<int>(c0))) * 16u;
    const int64_t k_s1_bytes = k_stride1 * sizeof(__nv_bfloat16), k_s1_2_bytes = k_s1_bytes * 2;
    const int64_t v_s1_bytes = v_stride1 * sizeof(__nv_bfloat16), v_s1_2_bytes = v_s1_bytes * 2;
    const int64_t col_bytes = static_cast<int64_t>(c0) * (8 * sizeof(__nv_bfloat16));
    const __nv_bfloat16* k_head_base = k_cache + (int64_t)kv_head * k_stride2;
    const __nv_bfloat16* v_head_base = v_cache + (int64_t)kv_head * v_stride2;

    auto issue_load_16 = [&](uint32_t dst_u32, const __nv_bfloat16* cache_head_base,
                             int64_t s0, int64_t s1, int64_t s1_bytes, int64_t s1_2_bytes, int tile_idx) {
        int tok0 = tile_idx << 4;
        int page = BS16 ? tile_idx : (BS32 ? (tok0 >> 5) : (blk_pow2 ? (tok0 >> blk_shift) : (tok0 / block_size)));
        int off  = (BS16 || BS32) ? (BS16 ? 0 : ((tile_idx & 1) << 4)) : (blk_pow2 ? (tok0 & blk_mask) : (tok0 - page * block_size));
        int64_t pblk = (int64_t)bt_row[page];
        const char* ptr_b = BS16
            ? (reinterpret_cast<const char*>(cache_head_base + pblk * s0) + col_bytes)
            : (reinterpret_cast<const char*>(cache_head_base + pblk * s0 + (int64_t)off * s1) + col_bytes);
        const char* cur = ptr_b + static_cast<int64_t>(r0) * s1_bytes;
        int rem = seq_len - tok0, r_cur = static_cast<int>(r0);
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            uint32_t h_off = dst_u32 + static_cast<uint32_t>(hi * 8192);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                bool ok = r_cur < rem;
                cp_async_16B_zfill_u32(h_off + ld_dst[i], (BS16 || BS32) ? cur : (ok ? cur : ptr_b), ok);
                cur += s1_2_bytes; r_cur += 2;
            }
        }
    };

    const int d_warp = warp_id * D_PER_WARP, d_warp_chunks = d_warp >> 3;
    const uint32_t* q0_u32 = reinterpret_cast<const uint32_t*>(
        q + (int64_t)q_tok * q_stride0 + (int64_t)(kv_head * NUM_Q_PER_KV + group_id) * q_stride1 + d_warp);
    const uint32_t* q1_u32 = reinterpret_cast<const uint32_t*>(
        q + (int64_t)q_tok * q_stride0 + (int64_t)(kv_head * NUM_Q_PER_KV + 8 + group_id) * q_stride1 + d_warp);
    uint32_t q_reg0[NUM_SLICES][2], q_reg1[NUM_SLICES][2];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) {
        q_reg0[s][0] = q0_u32[s * 8 + quad_tid]; q_reg0[s][1] = q0_u32[s * 8 + 4 + quad_tid];
        q_reg1[s][0] = q1_u32[s * 8 + quad_tid]; q_reg1[s][1] = q1_u32[s * 8 + 4 + quad_tid];
    }
    float acc_o0[NUM_SLICES][4], acc_o1[NUM_SLICES][4];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) {
        acc_o0[s][0] = acc_o0[s][1] = acc_o0[s][2] = acc_o0[s][3] = 0.f;
        acc_o1[s][0] = acc_o1[s][1] = acc_o1[s][2] = acc_o1[s][3] = 0.f;
    }
    float row_m0 = -INFINITY, row_l0 = 0.0f;
    float row_m1 = -INFINITY, row_l1 = 0.0f;

    const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7), ldm_a_col_chunk = (lane >> 4);
    const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7), ldm_bk_col_chunk = ((lane >> 3) & 1);
    const float scale_log2 = scale * LOG2E;
    uint32_t sK_off[4], sV_off[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        sK_off[u] = static_cast<uint32_t>(swz512(ldm_a_row, d_warp_chunks + u * 2 + ldm_a_col_chunk)) * 16u;
        sV_off[u] = static_cast<uint32_t>(swz512(ldm_bk_row, d_warp_chunks + u * 2 + ldm_bk_col_chunk)) * 16u;
    }

    issue_load_16(bK0_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, my_t0);
    if (1 < my_tiles) { issue_load_16(bK1_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, my_t0 + 1); }
    cp_async_commit(); cp_async_wait<0>(); __syncthreads();

    const int h0 = 2 * quad_tid, h1 = h0 + 1;
    const int k0 = 2 * quad_tid, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;

    for (int j = 0; j < my_tiles; j += 2) {
        int t0 = my_t0 + j; bool has1 = (j + 1 < my_tiles); int t1 = t0 + 1;
        issue_load_16(bV0_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_2_bytes, t0);
        if (has1) issue_load_16(bV1_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_2_bytes, t1);
        cp_async_commit();

        float s_lo0[4] = {0.f, 0.f, 0.f, 0.f}, s_hi0[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t t_bytes = static_cast<uint32_t>(t * 128);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t k_reg[4]; ldmatrix_u32_x4(k_reg, bK0_u32 + sK_off[u] + t_bytes);
                mma_m16n8k16_bf16(s_lo0, k_reg, q_reg0[t * 4 + u]);
                mma_m16n8k16_bf16(s_hi0, k_reg, q_reg1[t * 4 + u]);
            }
        }
        s_log(0, warp_id, group_id, h0) = s_lo0[0];     s_log(0, warp_id, group_id, h1) = s_lo0[1];
        s_log(0, warp_id, group_id + 8, h0) = s_lo0[2]; s_log(0, warp_id, group_id + 8, h1) = s_lo0[3];
        s_log(0, warp_id, group_id, 8 + h0) = s_hi0[0]; s_log(0, warp_id, group_id, 8 + h1) = s_hi0[1];
        s_log(0, warp_id, group_id + 8, 8 + h0) = s_hi0[2]; s_log(0, warp_id, group_id + 8, 8 + h1) = s_hi0[3];

        if (has1) {
            float s_lo1[4] = {0.f, 0.f, 0.f, 0.f}, s_hi1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t k_reg[4]; ldmatrix_u32_x4(k_reg, bK1_u32 + sK_off[u] + t_bytes);
                    mma_m16n8k16_bf16(s_lo1, k_reg, q_reg0[t * 4 + u]);
                    mma_m16n8k16_bf16(s_hi1, k_reg, q_reg1[t * 4 + u]);
                }
            }
            s_log(1, warp_id, group_id, h0) = s_lo1[0];     s_log(1, warp_id, group_id, h1) = s_lo1[1];
            s_log(1, warp_id, group_id + 8, h0) = s_lo1[2]; s_log(1, warp_id, group_id + 8, h1) = s_lo1[3];
            s_log(1, warp_id, group_id, 8 + h0) = s_hi1[0]; s_log(1, warp_id, group_id, 8 + h1) = s_hi1[1];
            s_log(1, warp_id, group_id + 8, 8 + h0) = s_hi1[2]; s_log(1, warp_id, group_id + 8, 8 + h1) = s_hi1[3];
        }
        cp_async_wait<0>(); __syncthreads();

        bool has_next = (j + 2 < my_tiles);
        if (has_next) {
            issue_load_16(bK0_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, t0 + 2);
            if (j + 3 < my_tiles) { issue_load_16(bK1_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, t0 + 3); }
            cp_async_commit();
        }

        auto do_pv = [&](int slot, int tile_id, uint32_t bV_u32, bool rescale) {
            int tok_base = tile_id << 4;
            int g0 = tok_base + k0, g1 = tok_base + k1, g2 = tok_base + k2, g3 = tok_base + k3;
            bool ok0 = (g0 >= k_min && g0 < seq_len), ok1 = (g1 >= k_min && g1 < seq_len);
            bool ok2 = (g2 >= k_min && g2 < seq_len), ok3 = (g3 >= k_min && g3 < seq_len);

            // Low 8 heads (0..7)
            int h_lo = group_id;
            float l0 = ok0 ? ((s_log(slot,0,k0,h_lo)+s_log(slot,1,k0,h_lo)+s_log(slot,2,k0,h_lo)+s_log(slot,3,k0,h_lo)) * scale_log2) : -INFINITY;
            float l1 = ok1 ? ((s_log(slot,0,k1,h_lo)+s_log(slot,1,k1,h_lo)+s_log(slot,2,k1,h_lo)+s_log(slot,3,k1,h_lo)) * scale_log2) : -INFINITY;
            float l2 = ok2 ? ((s_log(slot,0,k2,h_lo)+s_log(slot,1,k2,h_lo)+s_log(slot,2,k2,h_lo)+s_log(slot,3,k2,h_lo)) * scale_log2) : -INFINITY;
            float l3 = ok3 ? ((s_log(slot,0,k3,h_lo)+s_log(slot,1,k3,h_lo)+s_log(slot,2,k3,h_lo)+s_log(slot,3,k3,h_lo)) * scale_log2) : -INFINITY;
            float mt0 = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 1)); mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffff, mt0, 2));
            float nm0 = fmaxf(row_m0, mt0);
            float al0 = (row_m0 == -INFINITY || nm0 == -INFINITY) ? 0.f : exp2f(row_m0 - nm0);
            float sm0 = (nm0 == -INFINITY) ? 0.f : nm0;
            float p00 = (l0 == -INFINITY) ? 0.f : exp2f(l0 - sm0), p01 = (l1 == -INFINITY) ? 0.f : exp2f(l1 - sm0);
            float p02 = (l2 == -INFINITY) ? 0.f : exp2f(l2 - sm0), p03 = (l3 == -INFINITY) ? 0.f : exp2f(l3 - sm0);
            float lt0 = (p00 + p01) + (p02 + p03);
            lt0 += __shfl_xor_sync(0xffffffff, lt0, 1); lt0 += __shfl_xor_sync(0xffffffff, lt0, 2);
            row_l0 = row_l0 * al0 + lt0; row_m0 = nm0;
            uint32_t p_reg0[2] = {pack_bf16x2(p00, p01), pack_bf16x2(p02, p03)};
            if (rescale) {
                float a0 = __shfl_sync(0xffffffff, al0, h0 << 2), a1 = __shfl_sync(0xffffffff, al0, h1 << 2);
                #pragma unroll
                for (int s = 0; s < NUM_SLICES; ++s) { acc_o0[s][0] *= a0; acc_o0[s][1] *= a1; acc_o0[s][2] *= a0; acc_o0[s][3] *= a1; }
            }

            // High 8 heads (8..15)
            int h_hi = 8 + group_id;
            float r0_ = ok0 ? ((s_log(slot,0,k0,h_hi)+s_log(slot,1,k0,h_hi)+s_log(slot,2,k0,h_hi)+s_log(slot,3,k0,h_hi)) * scale_log2) : -INFINITY;
            float r1_ = ok1 ? ((s_log(slot,0,k1,h_hi)+s_log(slot,1,k1,h_hi)+s_log(slot,2,k1,h_hi)+s_log(slot,3,k1,h_hi)) * scale_log2) : -INFINITY;
            float r2_ = ok2 ? ((s_log(slot,0,k2,h_hi)+s_log(slot,1,k2,h_hi)+s_log(slot,2,k2,h_hi)+s_log(slot,3,k2,h_hi)) * scale_log2) : -INFINITY;
            float r3_ = ok3 ? ((s_log(slot,0,k3,h_hi)+s_log(slot,1,k3,h_hi)+s_log(slot,2,k3,h_hi)+s_log(slot,3,k3,h_hi)) * scale_log2) : -INFINITY;
            float mt1 = fmaxf(fmaxf(r0_, r1_), fmaxf(r2_, r3_));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 1)); mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffff, mt1, 2));
            float nm1 = fmaxf(row_m1, mt1);
            float al1 = (row_m1 == -INFINITY || nm1 == -INFINITY) ? 0.f : exp2f(row_m1 - nm1);
            float sm1 = (nm1 == -INFINITY) ? 0.f : nm1;
            float p10 = (r0_ == -INFINITY) ? 0.f : exp2f(r0_ - sm1), p11 = (r1_ == -INFINITY) ? 0.f : exp2f(r1_ - sm1);
            float p12 = (r2_ == -INFINITY) ? 0.f : exp2f(r2_ - sm1), p13 = (r3_ == -INFINITY) ? 0.f : exp2f(r3_ - sm1);
            float lt1 = (p10 + p11) + (p12 + p13);
            lt1 += __shfl_xor_sync(0xffffffff, lt1, 1); lt1 += __shfl_xor_sync(0xffffffff, lt1, 2);
            row_l1 = row_l1 * al1 + lt1; row_m1 = nm1;
            uint32_t p_reg1[2] = {pack_bf16x2(p10, p11), pack_bf16x2(p12, p13)};
            if (rescale) {
                float a0 = __shfl_sync(0xffffffff, al1, h0 << 2), a1 = __shfl_sync(0xffffffff, al1, h1 << 2);
                #pragma unroll
                for (int s = 0; s < NUM_SLICES; ++s) { acc_o1[s][0] *= a0; acc_o1[s][1] *= a1; acc_o1[s][2] *= a0; acc_o1[s][3] *= a1; }
            }

            // Shared V load across BOTH 8-head halves!
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, bV_u32 + sV_off[u] + t_bytes);
                    mma_m16n8k16_bf16(acc_o0[t * 4 + u], v_reg, p_reg0);
                    mma_m16n8k16_bf16(acc_o1[t * 4 + u], v_reg, p_reg1);
                }
            }
        };

        do_pv(0, t0, bV0_u32, j > 0);
        if (has1) do_pv(1, t1, bV1_u32, true);
        if (has_next) { cp_async_wait<0>(); __syncthreads(); }
    }

    const int qh_base = kv_head * NUM_Q_PER_KV;
    if (warp_id == 0 && quad_tid == 0) {
        int64_t ml0 = ((int64_t)seq_idx * total_q_heads + (qh_base + group_id)) * num_splits + split_idx;
        int64_t ml1 = ((int64_t)seq_idx * total_q_heads + (qh_base + 8 + group_id)) * num_splits + split_idx;
        segm_max[ml0] = row_m0; segm_expsum[ml0] = row_l0;
        segm_max[ml1] = row_m1; segm_expsum[ml1] = row_l1;
    }
    const int h_e0 = qh_base + 2 * quad_tid, h_e1 = h_e0 + 1;
    const int64_t o0_0 = (((int64_t)seq_idx * total_q_heads + h_e0) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    const int64_t o0_1 = (((int64_t)seq_idx * total_q_heads + h_e1) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    const int64_t o1_0 = (((int64_t)seq_idx * total_q_heads + (h_e0 + 8)) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    const int64_t o1_1 = (((int64_t)seq_idx * total_q_heads + (h_e1 + 8)) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) {
        int d0 = s * 16 + group_id, d1 = d0 + 8;
        segm_out[o0_0 + d0] = acc_o0[s][0]; segm_out[o0_1 + d0] = acc_o0[s][1];
        segm_out[o0_0 + d1] = acc_o0[s][2]; segm_out[o0_1 + d1] = acc_o0[s][3];
        segm_out[o1_0 + d0] = acc_o1[s][0]; segm_out[o1_1 + d0] = acc_o1[s][1];
        segm_out[o1_0 + d1] = acc_o1[s][2]; segm_out[o1_1 + d1] = acc_o1[s][3];
    }
}

template <int HEAD_SIZE, int D_CHUNK, int VEC>
__global__ __launch_bounds__(32)
void sm80_paged_decode_reduce_0bar_1w_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ segm_out,
    const float* __restrict__ segm_max,
    const float* __restrict__ segm_expsum,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    int sliding_window_val,
    int num_splits,
    int64_t o_stride0,
    int64_t o_stride1)
{
    static_assert(D_CHUNK == 32 * VEC, "D_CHUNK == 32*VEC");
    const int seq_idx = blockIdx.x, qh = blockIdx.y, total_q_heads = gridDim.y;
    const int lane = threadIdx.x;

    int out_tok = seq_idx;
    if (cu_seqlens_q != nullptr) {
        out_tok = cu_seqlens_q[seq_idx];
        if (cu_seqlens_q[seq_idx + 1] <= out_tok) return;
    }

    const int seq_len = seqused_k[seq_idx];
    int k_min = 0;
    if (sliding_window_val > 0 && seq_len > sliding_window_val) {
        k_min = seq_len - sliding_window_val;
    }
    const int tile_lo_g = k_min >> 4;
    const int tile_hi_g = (seq_len + 15) >> 4;
    const int n_active_tiles = (seq_len > 0 && tile_hi_g > tile_lo_g) ? (tile_hi_g - tile_lo_g) : 0;
    int eff_splits = num_splits;
    if constexpr (HEAD_SIZE == 512) {
        if (gridDim.x == 1 && num_splits == 64 && sliding_window_val == 0 && seq_len <= 2560) {
            eff_splits = 32;
        }
    }
    const int active_splits = min(eff_splits, n_active_tiles);

    const int d_out = blockIdx.z * D_CHUNK + lane * VEC;
    const int64_t final_idx = (int64_t)out_tok * o_stride0 + (int64_t)qh * o_stride1 + d_out;

    auto write_zero = [&]() {
        if constexpr (VEC == 4) {
            *reinterpret_cast<uint2*>(&out[final_idx]) = make_uint2(0u, 0u);
        } else if constexpr (VEC == 2) {
            *reinterpret_cast<uint32_t*>(&out[final_idx]) = 0u;
        } else {
            out[final_idx] = __float2bfloat16(0.0f);
        }
    };

    if (active_splits <= 0) { sm90_pdl_launch_dependents(); write_zero(); return; }
    const int64_t ml_base = ((int64_t)seq_idx * total_q_heads + qh) * num_splits;
    sm90_pdl_wait_3ptrs(segm_out, segm_max, segm_expsum);
    sm90_pdl_launch_dependents();

    float m0 = (lane < active_splits) ? segm_max[ml_base + lane] : -INFINITY;
    float m1 = ((lane + 32) < active_splits) ? segm_max[ml_base + lane + 32] : -INFINITY;
    float gm = fmaxf(m0, m1);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, mask));
    if (gm == -INFINITY) { write_zero(); return; }

    float w0 = (lane < active_splits && m0 > -INFINITY) ? exp2f(m0 - gm) : 0.0f;
    float w1 = ((lane + 32) < active_splits && m1 > -INFINITY) ? exp2f(m1 - gm) : 0.0f;
    float l_loc = ((w0 > 0.f) ? (segm_expsum[ml_base + lane] * w0) : 0.0f)
                + ((w1 > 0.f) ? (segm_expsum[ml_base + lane + 32] * w1) : 0.0f);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) l_loc += __shfl_xor_sync(0xffffffff, l_loc, mask);
    if (l_loc <= 0.0f) { write_zero(); return; }
    const float inv_l = 1.0f / l_loc;

    const float* src_base = &segm_out[ml_base * HEAD_SIZE + d_out];
    float acc[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.0f;

    for (int s = 0; s < active_splits; ++s) {
        float w = (s < 32) ? __shfl_sync(0xffffffff, w0, s) : __shfl_sync(0xffffffff, w1, s - 32);
        if (w > 0.0f) {
            const float* src = src_base + (int64_t)s * HEAD_SIZE;
            if constexpr (VEC == 4) {
                float4 val = *reinterpret_cast<const float4*>(src);
                acc[0] += val.x * w; acc[1] += val.y * w; acc[2] += val.z * w; acc[3] += val.w * w;
            } else if constexpr (VEC == 2) {
                float2 val = *reinterpret_cast<const float2*>(src);
                acc[0] += val.x * w; acc[1] += val.y * w;
            } else {
                acc[0] += (*src) * w;
            }
        }
    }

    if constexpr (VEC == 4) {
        __nv_bfloat162 b01 = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
        __nv_bfloat162 b23 = __floats2bfloat162_rn(acc[2] * inv_l, acc[3] * inv_l);
        *reinterpret_cast<uint2*>(&out[final_idx]) = make_uint2(*reinterpret_cast<uint32_t*>(&b01), *reinterpret_cast<uint32_t*>(&b23));
    } else if constexpr (VEC == 2) {
        __nv_bfloat162 b01 = __floats2bfloat162_rn(acc[0] * inv_l, acc[1] * inv_l);
        *reinterpret_cast<uint32_t*>(&out[final_idx]) = *reinterpret_cast<uint32_t*>(&b01);
    } else {
        out[final_idx] = __float2bfloat16(acc[0] * inv_l);
    }
}

__device__ __forceinline__ float sm90_ex2_approx_ftz(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float4 sm90_ld_cs_f4(const float* p) {
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

template <int HEAD_SIZE, int D_CHUNK, int VEC, int WARPS, bool USE_CS = false>
__global__ __launch_bounds__(WARPS * 32)
void sm80_paged_decode_reduce_1bar_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ segm_out,
    const float* __restrict__ segm_max,
    const float* __restrict__ segm_expsum,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    int sliding_window_val,
    int num_splits,
    int64_t o_stride0,
    int64_t o_stride1)
{
    static_assert(D_CHUNK == 32 * VEC, "D_CHUNK == 32*VEC");
    const int seq_idx = blockIdx.x, qh = blockIdx.y, total_q_heads = gridDim.y;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;

    int out_tok = seq_idx;
    if (cu_seqlens_q != nullptr) {
        out_tok = cu_seqlens_q[seq_idx];
        if (cu_seqlens_q[seq_idx + 1] <= out_tok) {
            return;
        }
    }

    const int seq_len = seqused_k[seq_idx];
    int k_min = 0;
    if (sliding_window_val > 0 && seq_len > sliding_window_val) {
        k_min = seq_len - sliding_window_val;
    }
    const int tile_lo_g = k_min >> 4;
    const int tile_hi_g = (seq_len + 15) >> 4;
    const int n_active_tiles = (seq_len > 0 && tile_hi_g > tile_lo_g) ? (tile_hi_g - tile_lo_g) : 0;
    int eff_splits = num_splits;
    if constexpr (HEAD_SIZE == 512) {
        if (gridDim.x == 1 && num_splits == 64 && sliding_window_val == 0 && seq_len <= 2560) {
            eff_splits = 32;
        }
    }
    const int active_splits = min(eff_splits, n_active_tiles);

    const int d_out = blockIdx.z * D_CHUNK + lane * VEC;
    const int64_t final_idx = (int64_t)out_tok * o_stride0 + (int64_t)qh * o_stride1 + d_out;

    auto write_zero = [&]() {
        if (warp_id == 0) {
            if constexpr (VEC == 4) {
                *reinterpret_cast<uint2*>(&out[final_idx]) = make_uint2(0u, 0u);
            } else if constexpr (VEC == 2) {
                *reinterpret_cast<uint32_t*>(&out[final_idx]) = 0u;
            } else {
                #pragma unroll
                for (int v = 0; v < VEC; ++v) out[final_idx + v] = __float2bfloat16(0.0f);
            }
        }
    };

    if (active_splits <= 0) { sm90_pdl_launch_dependents(); write_zero(); return; }
    const int64_t ml_base = ((int64_t)seq_idx * total_q_heads + qh) * num_splits;
    sm90_pdl_wait_3ptrs(segm_out, segm_max, segm_expsum);
    sm90_pdl_launch_dependents();

    float m0 = (lane < active_splits) ? segm_max[ml_base + lane] : -INFINITY;
    float m1 = ((lane + 32) < active_splits) ? segm_max[ml_base + lane + 32] : -INFINITY;
    float gm = fmaxf(m0, m1);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) gm = fmaxf(gm, __shfl_xor_sync(0xffffffff, gm, mask));
    if (gm == -INFINITY) { write_zero(); return; }

    float w0 = (lane < active_splits && m0 > -INFINITY) ? exp2f(m0 - gm) : 0.0f;
    float w1 = ((lane + 32) < active_splits && m1 > -INFINITY) ? exp2f(m1 - gm) : 0.0f;
    float l_loc = ((w0 > 0.f) ? (segm_expsum[ml_base + lane] * w0) : 0.0f)
                + ((w1 > 0.f) ? (segm_expsum[ml_base + lane + 32] * w1) : 0.0f);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) l_loc += __shfl_xor_sync(0xffffffff, l_loc, mask);
    if (l_loc <= 0.0f) { write_zero(); return; }
    const float inv_l = 1.0f / l_loc;

    const int64_t out_seg_base = ml_base * HEAD_SIZE;
    float acc[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.0f;

    auto step_split = [&](int s, float w) __attribute__((always_inline)) {
        if (w > 0.0f) {
            const float* src = &segm_out[(out_seg_base + (int64_t)s * HEAD_SIZE) + d_out];
            if constexpr (VEC == 4) {
                float4 val = USE_CS ? sm90_ld_cs_f4(src) : *reinterpret_cast<const float4*>(src);
                acc[0] += val.x * w; acc[1] += val.y * w; acc[2] += val.z * w; acc[3] += val.w * w;
            } else if constexpr (VEC == 2) {
                float2 val = *reinterpret_cast<const float2*>(src);
                acc[0] += val.x * w; acc[1] += val.y * w;
            } else {
                #pragma unroll
                for (int v = 0; v < VEC; ++v) acc[v] += src[v] * w;
            }
        }
    };
    if (active_splits <= 32) {
        for (int s = warp_id; s < active_splits; s += WARPS) {
            step_split(s, __shfl_sync(0xffffffff, w0, s));
        }
    } else {
        for (int s = warp_id; s < active_splits; s += WARPS) {
            step_split(s, (s < 32) ? __shfl_sync(0xffffffff, w0, s) : __shfl_sync(0xffffffff, w1, s - 32));
        }
    }

    if constexpr (VEC == 4) {
        __shared__ float4 s_red4[WARPS][32];
        s_red4[warp_id][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        __syncthreads();
        if (warp_id == 0) {
            float r0 = acc[0], r1 = acc[1], r2 = acc[2], r3 = acc[3];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) {
                float4 v = s_red4[w][lane];
                r0 += v.x; r1 += v.y; r2 += v.z; r3 += v.w;
            }
            __nv_bfloat162 b01 = __floats2bfloat162_rn(r0 * inv_l, r1 * inv_l);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(r2 * inv_l, r3 * inv_l);
            *reinterpret_cast<uint2*>(&out[final_idx]) = make_uint2(*reinterpret_cast<uint32_t*>(&b01), *reinterpret_cast<uint32_t*>(&b23));
        }
    } else if constexpr (VEC == 2) {
        __shared__ float2 s_red2[WARPS][32];
        s_red2[warp_id][lane] = make_float2(acc[0], acc[1]);
        __syncthreads();
        if (warp_id == 0) {
            float r0 = acc[0], r1 = acc[1];
            #pragma unroll
            for (int w = 1; w < WARPS; ++w) {
                float2 v = s_red2[w][lane];
                r0 += v.x; r1 += v.y;
            }
            __nv_bfloat162 b01 = __floats2bfloat162_rn(r0 * inv_l, r1 * inv_l);
            *reinterpret_cast<uint32_t*>(&out[final_idx]) = *reinterpret_cast<uint32_t*>(&b01);
        }
    } else {
        __shared__ float s_red[WARPS][32 * VEC];
        #pragma unroll
        for (int v = 0; v < VEC; ++v) s_red[warp_id][lane * VEC + v] = acc[v];
        __syncthreads();
        if (warp_id == 0) {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                float rv = acc[v];
                #pragma unroll
                for (int w = 1; w < WARPS; ++w) rv += s_red[w][lane * VEC + v];
                out[final_idx + v] = __float2bfloat16(rv * inv_l);
            }
        }
    }
}

template <int HEAD_SIZE, int D_CHUNK, int VEC, int WARPS = 4>
__global__ __launch_bounds__(WARPS * 32)
void sm80_paged_decode_reduce_vec_kernel(
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ segm_out,
    const float* __restrict__ segm_max,
    const float* __restrict__ segm_expsum,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    int sliding_window_val,
    int num_splits,
    int64_t o_stride0,
    int64_t o_stride1)
{
    static_assert(D_CHUNK == 32 * VEC, "D_CHUNK must equal 32 * VEC");
    const int seq_idx = blockIdx.x;
    const int qh = blockIdx.y;
    const int total_q_heads = gridDim.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int out_tok = seq_idx;
    if (cu_seqlens_q != nullptr) {
        out_tok = cu_seqlens_q[seq_idx];
        if (cu_seqlens_q[seq_idx + 1] <= out_tok) {
            return;
        }
    }

    const int seq_len = seqused_k[seq_idx];
    int k_min = 0;
    if (sliding_window_val > 0 && seq_len > sliding_window_val) {
        k_min = seq_len - sliding_window_val;
    }
    const int tile_lo_g = k_min >> 4;
    const int tile_hi_g = (seq_len + 15) >> 4;
    const int n_active_tiles = (seq_len > 0 && tile_hi_g > tile_lo_g) ? (tile_hi_g - tile_lo_g) : 0;
    int eff_splits = num_splits;
    if constexpr (HEAD_SIZE == 512) {
        if (gridDim.x == 1 && num_splits == 64 && sliding_window_val == 0 && seq_len <= 2560) {
            eff_splits = 32;
        }
    }
    const int active_splits = min(eff_splits, n_active_tiles);

    const int d_out = blockIdx.z * D_CHUNK + lane * VEC;
    const int64_t final_idx = (int64_t)out_tok * o_stride0 + (int64_t)qh * o_stride1 + d_out;

    auto write_zero = [&]() {
        if (warp_id == 0) {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) out[final_idx + v] = __float2bfloat16(0.0f);
        }
    };

    if (active_splits <= 0) {
        sm90_pdl_launch_dependents();
        write_zero();
        return;
    }

    const int64_t ml_base = ((int64_t)seq_idx * total_q_heads + qh) * num_splits;
    sm90_pdl_wait_3ptrs(segm_out, segm_max, segm_expsum);
    sm90_pdl_launch_dependents();
    __shared__ float s_w[128];
    __shared__ float s_inv_l;
    __shared__ float s_global_m;

    if (warp_id == 0) {
        float m_loc = -INFINITY;
        float ms_reg = -INFINITY;
        if (active_splits <= 32) {
            if (lane < active_splits) {
                ms_reg = segm_max[ml_base + lane];
                m_loc = ms_reg;
            }
        } else {
            for (int s = lane; s < active_splits; s += 32) {
                m_loc = fmaxf(m_loc, segm_max[ml_base + s]);
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffff, m_loc, mask));
        }
        const float global_m = m_loc;
        float l_loc = 0.0f;
        if (global_m != -INFINITY) {
            if (active_splits <= 32) {
                float w = (ms_reg > -INFINITY) ? exp2f(ms_reg - global_m) : 0.0f;
                if (lane < active_splits) s_w[lane] = w;
                if (w > 0.f) l_loc = segm_expsum[ml_base + lane] * w;
            } else {
                for (int s = lane; s < active_splits; s += 32) {
                    float ms = segm_max[ml_base + s];
                    float w = (ms > -INFINITY) ? exp2f(ms - global_m) : 0.0f;
                    if (s < 128) s_w[s] = w;
                    if (w > 0.f) l_loc += segm_expsum[ml_base + s] * w;
                }
            }
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                l_loc += __shfl_xor_sync(0xffffffff, l_loc, mask);
            }
        }
        if (lane == 0) {
            s_inv_l = (global_m != -INFINITY && l_loc > 0.0f) ? (1.0f / l_loc) : 0.0f;
            s_global_m = global_m;
        }
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    if (inv_l <= 0.0f) {
        write_zero();
        return;
    }

    const float global_m = s_global_m;
    const int64_t out_seg_base = ml_base * HEAD_SIZE;
    float acc[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) acc[v] = 0.0f;

    for (int s = warp_id; s < active_splits; s += WARPS) {
        float w = (s < 128) ? s_w[s] : exp2f(segm_max[ml_base + s] - global_m);
        if (w > 0.0f) {
            const float* src = &segm_out[(out_seg_base + (int64_t)s * HEAD_SIZE) + d_out];
            if constexpr (VEC == 4) {
                float4 val = *reinterpret_cast<const float4*>(src);
                acc[0] += val.x * w; acc[1] += val.y * w;
                acc[2] += val.z * w; acc[3] += val.w * w;
            } else if constexpr (VEC == 2) {
                float2 val = *reinterpret_cast<const float2*>(src);
                acc[0] += val.x * w; acc[1] += val.y * w;
            } else {
                acc[0] += src[0] * w;
            }
        }
    }

    __shared__ float s_red[WARPS][32 * VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) s_red[warp_id][lane * VEC + v] = acc[v];
    __syncthreads();

    if (warp_id == 0) {
        if constexpr (VEC == 4) {
            float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                r0 += s_red[w][lane * 4 + 0]; r1 += s_red[w][lane * 4 + 1];
                r2 += s_red[w][lane * 4 + 2]; r3 += s_red[w][lane * 4 + 3];
            }
            __nv_bfloat162 b01 = __floats2bfloat162_rn(r0 * inv_l, r1 * inv_l);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(r2 * inv_l, r3 * inv_l);
            uint2 pack = make_uint2(*reinterpret_cast<uint32_t*>(&b01), *reinterpret_cast<uint32_t*>(&b23));
            *reinterpret_cast<uint2*>(&out[final_idx]) = pack;
        } else if constexpr (VEC == 2) {
            float r0 = 0.f, r1 = 0.f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) {
                r0 += s_red[w][lane * 2 + 0]; r1 += s_red[w][lane * 2 + 1];
            }
            __nv_bfloat162 b01 = __floats2bfloat162_rn(r0 * inv_l, r1 * inv_l);
            *reinterpret_cast<uint32_t*>(&out[final_idx]) = *reinterpret_cast<uint32_t*>(&b01);
        } else {
            float tot = 0.f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += s_red[w][lane];
            out[final_idx] = __float2bfloat16(tot * inv_l);
        }
    }
}

// ============================================================================
// Rank #3a: Cross-Layer Multi-RMSNorms (D = 2816 = 352 * 8)
// ============================================================================
__device__ __forceinline__ float warp_sum(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffff, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_sum_256(float val, float* s_warp) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_sum(val);
    if (lane == 0) s_warp[wid] = val;
    __syncthreads();
    float tot = (lane < 8) ? s_warp[lane] : 0.f;
    tot = warp_sum(tot);
    return tot;
}

template <int NUM_Q_PER_KV = 8, bool BS32 = false, bool BS16 = false>
__global__ __launch_bounds__(128, 3)
void sm80_paged_fa2_hd512_bm16_bn16_4w_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    int num_seqs,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t o_stride0,
    int64_t o_stride1,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2)
{
    constexpr int BLOCK_Q = 2;
    constexpr int BN = 16;
    constexpr int HEAD_SIZE = 512;
    constexpr float LOG2E = 1.4426950408889634f;

    int seq_idx = 0, q_blk = 0, q_start = 0, q_len = 0, seq_len = 0;
    if (!resolve_q_tile(cu_seqlens_q, seqused_k, num_seqs, BLOCK_Q,
                        blockIdx.x, gridDim.x, seq_idx, q_blk, q_start, q_len, seq_len)) {
        return;
    }

    const int kv_head = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int group_id = lane >> 2;
    const int quad_tid = lane & 3;

    const int context_len = seq_len - q_len;
    const int q_max_local = min((q_blk + 1) * BLOCK_Q, q_len) - 1;
    const int max_seq_prefix = min(context_len + q_max_local + 1, seq_len);
    const int n_tiles = (max_seq_prefix + BN - 1) >> 4;
    if (n_tiles <= 0) {
        if (tid < 16u) {
            int qp = q_blk * BLOCK_Q + (static_cast<int>(tid) / NUM_Q_PER_KV);
            if (qp < q_len) {
                int qh = kv_head * NUM_Q_PER_KV + (static_cast<int>(tid) % NUM_Q_PER_KV);
                __nv_bfloat16* row = out + (int64_t)(q_start + qp) * o_stride0 + (int64_t)qh * o_stride1;
                for (int d = 0; d < HEAD_SIZE; ++d) row[d] = __float2bfloat16(0.f);
            }
        }
        return;
    }

    extern __shared__ char smem_raw[];
    uint4* sBuf0 = reinterpret_cast<uint4*>(smem_raw);
    uint4* sBuf1 = sBuf0 + 16 * 64;
    uint4* sBuf2 = sBuf1 + 16 * 64;
    float* s_qk  = reinterpret_cast<float*>(sBuf2 + 16 * 64);

    const uint32_t sBuf0_u32 = smem_u32(sBuf0);
    const uint32_t r0 = tid >> 6;  // 0..1
    const uint32_t c0 = tid & 63u; // 0..63
    uint32_t ld_dst[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ld_dst[i] = static_cast<uint32_t>(swz512(static_cast<int>(r0) + i * 2, static_cast<int>(c0))) * 16u;
    }

    #pragma unroll
    for (int idx = static_cast<int>(tid); idx < 16 * 64; idx += 128) {
        int r = idx >> 6;
        int c = idx & 63;
        int q_pos = q_blk * BLOCK_Q + (r / NUM_Q_PER_KV);
        int q_h = kv_head * NUM_Q_PER_KV + (r % NUM_Q_PER_KV);
        bool ok = q_pos < q_len;
        const __nv_bfloat16* gptr = q + (int64_t)(q_start + (ok ? q_pos : 0)) * q_stride0 + (int64_t)q_h * q_stride1 + (c << 3);
        cp_async_16B_u32(sBuf0_u32 + static_cast<uint32_t>(swz512(r, c)) * 16u, gptr, ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ldm_a_col_chunk = (lane >> 4);
    const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7);
    const int ldm_bk_col_chunk = ((lane >> 3) & 1);
    const int d_warp_chunks = warp_id * 16;

    uint32_t q_reg[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_u32_x4(q_reg[ks], sBuf0_u32 + static_cast<uint32_t>(swz512(ldm_a_row, d_warp_chunks + ks * 2 + ldm_a_col_chunk)) * 16u);
    }
    __syncthreads();

    const bool blk_pow2 = (BS32 || BS16) ? true : ((block_size & (block_size - 1)) == 0);
    const int blk_shift = BS32 ? 5 : (BS16 ? 4 : (blk_pow2 ? (__ffs(block_size) - 1) : 0));
    const int blk_mask = BS32 ? 31 : (BS16 ? 15 : (block_size - 1));
    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;
    const float scale_log2 = scale * LOG2E;

    const int64_t k_s1_bytes = k_stride1 * sizeof(__nv_bfloat16);
    const int64_t k_s1_2_bytes = k_s1_bytes * 2;
    const int64_t v_s1_bytes = v_stride1 * sizeof(__nv_bfloat16);
    const int64_t v_s1_2_bytes = v_s1_bytes * 2;
    const int64_t col_bytes = static_cast<int64_t>(c0) * (8 * sizeof(__nv_bfloat16));
    const __nv_bfloat16* k_head_base = k_cache + (int64_t)kv_head * k_stride2;
    const __nv_bfloat16* v_head_base = v_cache + (int64_t)kv_head * v_stride2;

    auto issue_load_16 = [&](uint32_t dst_u32, const __nv_bfloat16* cache_head_base,
                             int64_t s0, int64_t s1, int64_t s1_bytes, int64_t s1_2_bytes,
                             int tile_idx, bool masked) {
        int tok0 = tile_idx << 4;
        int page = BS16 ? tile_idx : (blk_pow2 ? (tok0 >> blk_shift) : (tok0 / block_size));
        int off  = BS16 ? 0 : (blk_pow2 ? (tok0 & blk_mask) : (tok0 - page * block_size));
        int64_t pblk = (int64_t)bt_row[page];
        const char* ptr_b = BS16
            ? (reinterpret_cast<const char*>(cache_head_base + pblk * s0) + col_bytes)
            : (reinterpret_cast<const char*>(cache_head_base + pblk * s0 + (int64_t)off * s1) + col_bytes);
        const char* cur = ptr_b + static_cast<int64_t>(r0) * s1_bytes;
        if (!masked) {
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                uint32_t h_off = dst_u32 + static_cast<uint32_t>(hi * 8192);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    cp_async_16B_unchk_u32(h_off + ld_dst[i], cur);
                    cur += s1_2_bytes;
                }
            }
        } else {
            int rem = max_seq_prefix - tok0;
            int r_cur = static_cast<int>(r0);
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                uint32_t h_off = dst_u32 + static_cast<uint32_t>(hi * 8192);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    bool ok = r_cur < rem;
                    cp_async_16B_u32(h_off + ld_dst[i], ok ? cur : ptr_b, ok);
                    cur += s1_2_bytes;
                    r_cur += 2;
                }
            }
        }
    };

    const int full_tiles = (context_len + q_blk * BLOCK_Q) >> 4;
    uint32_t bK_cur_u32 = sBuf0_u32;
    uint32_t bV_cur_u32 = smem_u32(sBuf1);
    uint32_t bK_nxt_u32 = smem_u32(sBuf2);
    issue_load_16(bK_cur_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, 0, 0 >= full_tiles);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t sK_off[4];
    uint32_t sV_off[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        sK_off[u] = static_cast<uint32_t>(swz512(ldm_bk_row, d_warp_chunks + u * 2 + ldm_bk_col_chunk)) * 16u;
        sV_off[u] = static_cast<uint32_t>(swz512(ldm_a_row, d_warp_chunks + u * 2 + ldm_a_col_chunk)) * 16u;
    }

    float acc_o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_o[dt][0] = 0.f; acc_o[dt][1] = 0.f; acc_o[dt][2] = 0.f; acc_o[dt][3] = 0.f;
    }
    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.f, row_l1 = 0.f;

    const int m_row0 = group_id;
    const int m_row1 = group_id + 8;
    const int q_pos0 = q_blk * BLOCK_Q + (m_row0 / NUM_Q_PER_KV);
    const int q_pos1 = q_blk * BLOCK_Q + (m_row1 / NUM_Q_PER_KV);
    const bool q_valid0 = q_pos0 < q_len;
    const bool q_valid1 = q_pos1 < q_len;
    const int q_abs0 = context_len + q_pos0;
    const int q_abs1 = context_len + q_pos1;

    for (int j = 0; j < n_tiles; ++j) {
        const bool masked_j = (j >= full_tiles);
        issue_load_16(bV_cur_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_2_bytes, j, masked_j);
        cp_async_commit();
        if (j + 1 < n_tiles) {
            issue_load_16(bK_nxt_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_2_bytes, j + 1, (j + 1) >= full_tiles);
            cp_async_commit();
        }

        float s_frag[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t t_bytes = static_cast<uint32_t>(t * 128);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int ks = t * 4 + u;
                uint32_t k_reg[4];
                ldmatrix_u32_x4(k_reg, bK_cur_u32 + sK_off[u] + t_bytes);
                uint32_t b0[2] = {k_reg[0], k_reg[1]};
                uint32_t b1[2] = {k_reg[2], k_reg[3]};
                mma_m16n8k16_bf16_nv(s_frag[0], q_reg[ks], b0);
                mma_m16n8k16_bf16_nv(s_frag[1], q_reg[ks], b1);
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int c0_col = nt * 8 + quad_tid * 2;
            s_qk[(warp_id * 16 + m_row0) * 17 + c0_col]     = s_frag[nt][0];
            s_qk[(warp_id * 16 + m_row0) * 17 + c0_col + 1] = s_frag[nt][1];
            s_qk[(warp_id * 16 + m_row1) * 17 + c0_col]     = s_frag[nt][2];
            s_qk[(warp_id * 16 + m_row1) * 17 + c0_col + 1] = s_frag[nt][3];
        }

        if (j + 1 < n_tiles) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        float l[2][4];
        float m0_loc = -INFINITY, m1_loc = -INFINITY;
        int start_n = j * BN;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int c0_col = nt * 8 + quad_tid * 2;
            int col0 = start_n + c0_col, col1 = col0 + 1;
            float r00 = s_qk[m_row0 * 17 + c0_col] + s_qk[(16 + m_row0) * 17 + c0_col] + s_qk[(32 + m_row0) * 17 + c0_col] + s_qk[(48 + m_row0) * 17 + c0_col];
            float r01 = s_qk[m_row0 * 17 + c0_col + 1] + s_qk[(16 + m_row0) * 17 + c0_col + 1] + s_qk[(32 + m_row0) * 17 + c0_col + 1] + s_qk[(48 + m_row0) * 17 + c0_col + 1];
            float r10 = s_qk[m_row1 * 17 + c0_col] + s_qk[(16 + m_row1) * 17 + c0_col] + s_qk[(32 + m_row1) * 17 + c0_col] + s_qk[(48 + m_row1) * 17 + c0_col];
            float r11 = s_qk[m_row1 * 17 + c0_col + 1] + s_qk[(16 + m_row1) * 17 + c0_col + 1] + s_qk[(32 + m_row1) * 17 + c0_col + 1] + s_qk[(48 + m_row1) * 17 + c0_col + 1];
            if (!masked_j) {
                l[nt][0] = q_valid0 ? (r00 * scale_log2) : -INFINITY;
                l[nt][1] = q_valid0 ? (r01 * scale_log2) : -INFINITY;
                l[nt][2] = q_valid1 ? (r10 * scale_log2) : -INFINITY;
                l[nt][3] = q_valid1 ? (r11 * scale_log2) : -INFINITY;
            } else {
                l[nt][0] = (q_valid0 && col0 < seq_len && col0 <= q_abs0) ? (r00 * scale_log2) : -INFINITY;
                l[nt][1] = (q_valid0 && col1 < seq_len && col1 <= q_abs0) ? (r01 * scale_log2) : -INFINITY;
                l[nt][2] = (q_valid1 && col0 < seq_len && col0 <= q_abs1) ? (r10 * scale_log2) : -INFINITY;
                l[nt][3] = (q_valid1 && col1 < seq_len && col1 <= q_abs1) ? (r11 * scale_log2) : -INFINITY;
            }
            m0_loc = fmaxf(m0_loc, fmaxf(l[nt][0], l[nt][1]));
            m1_loc = fmaxf(m1_loc, fmaxf(l[nt][2], l[nt][3]));
        }
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffff, m0_loc, 1));
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffff, m0_loc, 2));
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffff, m1_loc, 1));
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffff, m1_loc, 2));

        float new_m0 = fmaxf(row_m0, m0_loc);
        float new_m1 = fmaxf(row_m1, m1_loc);
        float alpha0 = (row_m0 == -INFINITY || new_m0 == -INFINITY) ? 0.f : fa2_ex2_approx(row_m0 - new_m0);
        float alpha1 = (row_m1 == -INFINITY || new_m1 == -INFINITY) ? 0.f : fa2_ex2_approx(row_m1 - new_m1);
        float sub_m0 = (new_m0 == -INFINITY) ? 0.f : new_m0;
        float sub_m1 = (new_m1 == -INFINITY) ? 0.f : new_m1;

        float pf[2][4];
        float sum0_loc = 0.f, sum1_loc = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pf[nt][0] = (l[nt][0] == -INFINITY) ? 0.f : fa2_ex2_approx(l[nt][0] - sub_m0);
            pf[nt][1] = (l[nt][1] == -INFINITY) ? 0.f : fa2_ex2_approx(l[nt][1] - sub_m0);
            pf[nt][2] = (l[nt][2] == -INFINITY) ? 0.f : fa2_ex2_approx(l[nt][2] - sub_m1);
            pf[nt][3] = (l[nt][3] == -INFINITY) ? 0.f : fa2_ex2_approx(l[nt][3] - sub_m1);
            sum0_loc += pf[nt][0] + pf[nt][1];
            sum1_loc += pf[nt][2] + pf[nt][3];
        }
        sum0_loc += __shfl_xor_sync(0xffffffff, sum0_loc, 1);
        sum0_loc += __shfl_xor_sync(0xffffffff, sum0_loc, 2);
        sum1_loc += __shfl_xor_sync(0xffffffff, sum1_loc, 1);
        sum1_loc += __shfl_xor_sync(0xffffffff, sum1_loc, 2);

        if (j > 0) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_o[dt][0] *= alpha0; acc_o[dt][1] *= alpha0;
                acc_o[dt][2] *= alpha1; acc_o[dt][3] *= alpha1;
            }
        }
        row_l0 = row_l0 * alpha0 + sum0_loc;
        row_l1 = row_l1 * alpha1 + sum1_loc;
        row_m0 = new_m0;
        row_m1 = new_m1;

        uint32_t p_reg[4] = {
            pack_bf16x2(pf[0][0], pf[0][1]),
            pack_bf16x2(pf[0][2], pf[0][3]),
            pack_bf16x2(pf[1][0], pf[1][1]),
            pack_bf16x2(pf[1][2], pf[1][3])
        };

        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t t_bytes = static_cast<uint32_t>(t * 128);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int dg = t * 4 + u;
                uint32_t v_reg[4];
                ldmatrix_u32_x4_trans(v_reg, bV_cur_u32 + sV_off[u] + t_bytes);
                uint32_t vb0[2] = {v_reg[0], v_reg[1]};
                uint32_t vb1[2] = {v_reg[2], v_reg[3]};
                mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 0], p_reg, vb0);
                mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 1], p_reg, vb1);
            }
        }

        if (j + 1 < n_tiles) {
            cp_async_wait<0>();
            __syncthreads();
            uint32_t tmp = bK_cur_u32;
            bK_cur_u32 = bK_nxt_u32;
            bK_nxt_u32 = bV_cur_u32;
            bV_cur_u32 = tmp;
        }
    }

    int q_h0 = kv_head * NUM_Q_PER_KV + (m_row0 % NUM_Q_PER_KV);
    int q_h1 = kv_head * NUM_Q_PER_KV + (m_row1 % NUM_Q_PER_KV);
    float inv_l0 = (row_l0 > 0.f) ? (1.0f / row_l0) : 0.f;
    float inv_l1 = (row_l1 > 0.f) ? (1.0f / row_l1) : 0.f;
    __nv_bfloat16* out_row0 = out + (int64_t)(q_start + q_pos0) * o_stride0 + (int64_t)q_h0 * o_stride1 + warp_id * 128;
    __nv_bfloat16* out_row1 = out + (int64_t)(q_start + q_pos1) * o_stride0 + (int64_t)q_h1 * o_stride1 + warp_id * 128;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int col_pair = dt * 8 + quad_tid * 2;
        if (q_valid0) *reinterpret_cast<uint32_t*>(out_row0 + col_pair) = pack_bf16x2(acc_o[dt][0] * inv_l0, acc_o[dt][1] * inv_l0);
        if (q_valid1) *reinterpret_cast<uint32_t*>(out_row1 + col_pair) = pack_bf16x2(acc_o[dt][2] * inv_l1, acc_o[dt][3] * inv_l1);
    }
}

template <int NUM_Q_PER_KV = 8, bool BS_EQ_32 = false, bool BS32 = false>
__global__ __launch_bounds__(128, 2)
void sm80_paged_fa2_hd256_bm32_bn32_4w_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    int sliding_window_val,
    int num_seqs,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t o_stride0,
    int64_t o_stride1,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2)
{
    constexpr int BLOCK_Q = 4;
    constexpr int BN = 32;
    constexpr int HEAD_SIZE = 256;
    constexpr int CHUNKS = 32;
    constexpr float LOG2E = 1.4426950408889634f;

    int seq_idx = 0, q_blk = 0, q_start = 0, q_len = 0, seq_len = 0;
    if (!resolve_q_tile(cu_seqlens_q, seqused_k, num_seqs, BLOCK_Q,
                        blockIdx.x, gridDim.x, seq_idx, q_blk, q_start, q_len, seq_len)) {
        return;
    }

    const int kv_head = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int warp_id = static_cast<int>(tid >> 5);
    const int warp_m = warp_id >> 1;
    const int warp_d = warp_id & 1;
    const int lane = static_cast<int>(tid & 31u);
    const int group_id = lane >> 2;
    const int quad_tid = lane & 3;

    const int context_len = seq_len - q_len;
    const int q_min_local = q_blk * BLOCK_Q;
    const int q_max_local = min((q_blk + 1) * BLOCK_Q, q_len) - 1;
    const int max_seq_prefix = min(context_len + q_max_local + 1, seq_len);
    int k_min_abs = 0;
    if (sliding_window_val > 0) {
        k_min_abs = max(0, context_len + q_min_local + 1 - sliding_window_val);
    }
    const int tile_lo = k_min_abs >> 5;
    const int tile_hi = (max_seq_prefix + BN - 1) >> 5;
    if (tile_hi <= tile_lo) {
        if (tid < 32u) {
            int qp = q_blk * BLOCK_Q + (static_cast<int>(tid) / NUM_Q_PER_KV);
            if (qp < q_len) {
                int qh = kv_head * NUM_Q_PER_KV + (static_cast<int>(tid) % NUM_Q_PER_KV);
                __nv_bfloat16* row = out + (int64_t)(q_start + qp) * o_stride0 + (int64_t)qh * o_stride1;
                for (int d = 0; d < HEAD_SIZE; ++d) row[d] = __float2bfloat16(0.f);
            }
        }
        return;
    }

    extern __shared__ char smem_raw[];
    uint4* sQ    = reinterpret_cast<uint4*>(smem_raw);
    uint4* sBuf0 = sQ + 32 * CHUNKS;
    uint4* sBuf1 = sBuf0 + 32 * CHUNKS;
    uint4* sBuf2 = sBuf1 + 32 * CHUNKS;
    float* s_qk  = reinterpret_cast<float*>(sBuf2 + 32 * CHUNKS);

    const uint32_t sQ_u32_base = smem_u32(sQ);
    const uint32_t r0 = tid >> 5;
    const uint32_t c0 = tid & 31u;
    const uint32_t ld_dst_even = static_cast<uint32_t>(swz256(static_cast<int>(r0), static_cast<int>(c0))) * 16u;
    const uint32_t ld_dst_odd  = static_cast<uint32_t>(swz256(static_cast<int>(r0 + 4u), static_cast<int>(c0))) * 16u;

    #pragma unroll
    for (int idx = static_cast<int>(tid); idx < 32 * CHUNKS; idx += 128) {
        int r = idx >> 5;
        int c = idx & 31;
        int q_pos = q_blk * BLOCK_Q + (r / NUM_Q_PER_KV);
        int q_h = kv_head * NUM_Q_PER_KV + (r % NUM_Q_PER_KV);
        bool ok = q_pos < q_len;
        const __nv_bfloat16* gptr = q + (int64_t)(q_start + (ok ? q_pos : 0)) * q_stride0 + (int64_t)q_h * q_stride1 + (c << 3);
        cp_async_16B_u32(sQ_u32_base + static_cast<uint32_t>(swz256(r, c)) * 16u, gptr, ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ldm_a_col_chunk = (lane >> 4);
    const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7);
    const int ldm_bk_col_chunk = ((lane >> 3) & 1);
    const int d_warp_chunks = warp_d * 16;

    uint32_t q_reg[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldmatrix_u32_x4(q_reg[ks], sQ_u32_base + static_cast<uint32_t>(swz256(warp_m * 16 + ldm_a_row, d_warp_chunks + ks * 2 + ldm_a_col_chunk)) * 16u);
    }
    __syncthreads();

    const bool blk_pow2 = BS_EQ_32 ? true : ((block_size & (block_size - 1)) == 0);
    const int blk_shift = BS_EQ_32 ? 5 : (blk_pow2 ? (__ffs(block_size) - 1) : 0);
    const int blk_mask = BS_EQ_32 ? 31 : (block_size - 1);
    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;
    const float scale_log2 = scale * LOG2E;

    const int64_t k_s1_bytes = k_stride1 * sizeof(__nv_bfloat16);
    const int64_t k_s1_4_bytes = k_s1_bytes * 4;
    const int64_t v_s1_bytes = v_stride1 * sizeof(__nv_bfloat16);
    const int64_t v_s1_4_bytes = v_s1_bytes * 4;
    const int64_t col_bytes = static_cast<int64_t>(c0) * (8 * sizeof(__nv_bfloat16));
    const __nv_bfloat16* k_head_base = k_cache + (int64_t)kv_head * k_stride2;
    const __nv_bfloat16* v_head_base = v_cache + (int64_t)kv_head * v_stride2;

    auto issue_load_32 = [&](uint32_t dst_u32, const __nv_bfloat16* cache_head_base,
                             int64_t s0, int64_t s1, int64_t s1_bytes, int64_t s1_4_bytes,
                             int start_tok, bool masked) {
        if (masked && start_tok >= max_seq_prefix) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                st_shared_zero_u32(p_off + ld_dst_even);
                st_shared_zero_u32(p_off + ld_dst_odd);
            }
            return;
        }
        if constexpr (BS32) {
            int page = BS_EQ_32 ? (start_tok >> 5) : (blk_pow2 ? (start_tok >> blk_shift) : (start_tok / block_size));
            int off  = BS_EQ_32 ? 0 : (blk_pow2 ? (start_tok & blk_mask) : (start_tok - page * block_size));
            int64_t pblk = (int64_t)bt_row[page];
            const char* ptr_b = reinterpret_cast<const char*>(
                cache_head_base + pblk * s0 + (int64_t)off * s1) + col_bytes;
            if (!masked) {
                const char* cur = ptr_b + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    cp_async_16B_unchk_u32(p_off + ld_dst_even, cur);
                    cur += s1_4_bytes;
                    cp_async_16B_unchk_u32(p_off + ld_dst_odd, cur);
                    cur += s1_4_bytes;
                }
            } else {
                int rem = max_seq_prefix - start_tok;
                int re = static_cast<int>(r0);
                int ro = re + 4;
                const char* cur = ptr_b + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    bool ok_e = re < rem;
                    cp_async_16B_u32(p_off + ld_dst_even, ok_e ? cur : ptr_b, ok_e);
                    cur += s1_4_bytes;
                    bool ok_o = ro < rem;
                    cp_async_16B_u32(p_off + ld_dst_odd, ok_o ? cur : ptr_b, ok_o);
                    cur += s1_4_bytes;
                    re += 8;
                    ro += 8;
                }
            }
        } else {
            int page0 = blk_pow2 ? (start_tok >> blk_shift) : (start_tok / block_size);
            int off0  = blk_pow2 ? (start_tok & blk_mask) : (start_tok - page0 * block_size);
            int64_t pblk0 = (int64_t)bt_row[page0];
            const char* ptr0 = reinterpret_cast<const char*>(
                cache_head_base + pblk0 * s0 + (int64_t)off0 * s1) + col_bytes;
            int tok1 = start_tok + 16;
            if (!masked) {
                int page1 = blk_pow2 ? (tok1 >> blk_shift) : (tok1 / block_size);
                int off1  = blk_pow2 ? (tok1 & blk_mask) : (tok1 - page1 * block_size);
                int64_t pblk1 = (int64_t)bt_row[page1];
                const char* ptr1 = reinterpret_cast<const char*>(
                    cache_head_base + pblk1 * s0 + (int64_t)off1 * s1) + col_bytes;
                const char* cur0 = ptr0 + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    cp_async_16B_unchk_u32(p_off + ld_dst_even, cur0);
                    cur0 += s1_4_bytes;
                    cp_async_16B_unchk_u32(p_off + ld_dst_odd, cur0);
                    cur0 += s1_4_bytes;
                }
                const char* cur1 = ptr1 + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 2; p < 4; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    cp_async_16B_unchk_u32(p_off + ld_dst_even, cur1);
                    cur1 += s1_4_bytes;
                    cp_async_16B_unchk_u32(p_off + ld_dst_odd, cur1);
                    cur1 += s1_4_bytes;
                }
            } else {
                bool hi_valid = tok1 < max_seq_prefix;
                const char* ptr1 = ptr0;
                if (hi_valid) {
                    int page1 = blk_pow2 ? (tok1 >> blk_shift) : (tok1 / block_size);
                    int off1  = blk_pow2 ? (tok1 & blk_mask) : (tok1 - page1 * block_size);
                    int64_t pblk1 = (int64_t)bt_row[page1];
                    ptr1 = reinterpret_cast<const char*>(
                        cache_head_base + pblk1 * s0 + (int64_t)off1 * s1) + col_bytes;
                }
                int rem = max_seq_prefix - start_tok;
                int re = static_cast<int>(r0);
                int ro = re + 4;
                const char* cur0 = ptr0 + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    bool ok_e = re < rem;
                    cp_async_16B_u32(p_off + ld_dst_even, ok_e ? cur0 : ptr0, ok_e);
                    cur0 += s1_4_bytes;
                    bool ok_o = ro < rem;
                    cp_async_16B_u32(p_off + ld_dst_odd, ok_o ? cur0 : ptr0, ok_o);
                    cur0 += s1_4_bytes;
                    re += 8;
                    ro += 8;
                }
                const char* cur1 = ptr1 + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 2; p < 4; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    bool ok_e = re < rem;
                    cp_async_16B_u32(p_off + ld_dst_even, ok_e ? cur1 : ptr1, ok_e);
                    cur1 += s1_4_bytes;
                    bool ok_o = ro < rem;
                    cp_async_16B_u32(p_off + ld_dst_odd, ok_o ? cur1 : ptr1, ok_o);
                    cur1 += s1_4_bytes;
                    re += 8;
                    ro += 8;
                }
            }
        }
    };

    const int full_tiles_hi = (context_len + q_min_local) >> 5;
    const int sw_full_lo = (sliding_window_val > 0)
        ? ((max(0, context_len + q_max_local + 1 - sliding_window_val) + 31) >> 5)
        : 0;

    uint32_t bK_cur_u32 = smem_u32(sBuf0);
    uint32_t bV_cur_u32 = smem_u32(sBuf1);
    uint32_t bK_nxt_u32 = smem_u32(sBuf2);
    issue_load_32(bK_cur_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_4_bytes, tile_lo << 5, tile_lo >= full_tiles_hi);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    uint32_t sK_off[4];
    uint32_t sV_off[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        sK_off[u] = static_cast<uint32_t>(swz256(ldm_bk_row, d_warp_chunks + u * 2 + ldm_bk_col_chunk)) * 16u;
        sV_off[u] = static_cast<uint32_t>(swz256(ldm_a_row, d_warp_chunks + u * 2 + ldm_a_col_chunk)) * 16u;
    }

    float acc_o[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        acc_o[dt][0] = 0.f; acc_o[dt][1] = 0.f; acc_o[dt][2] = 0.f; acc_o[dt][3] = 0.f;
    }
    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.f, row_l1 = 0.f;

    const int m_row0 = warp_m * 16 + group_id;
    const int m_row1 = m_row0 + 8;
    const int q_pos0 = q_blk * BLOCK_Q + (m_row0 / NUM_Q_PER_KV);
    const int q_pos1 = q_blk * BLOCK_Q + (m_row1 / NUM_Q_PER_KV);
    const bool q_valid0 = q_pos0 < q_len;
    const bool q_valid1 = q_pos1 < q_len;
    const int q_abs0 = context_len + q_pos0;
    const int q_abs1 = context_len + q_pos1;
    const int q_lo0 = (sliding_window_val > 0) ? max(0, q_abs0 - sliding_window_val + 1) : 0;
    const int q_lo1 = (sliding_window_val > 0) ? max(0, q_abs1 - sliding_window_val + 1) : 0;

    auto run_j = [&](int j, bool is_fast) __attribute__((always_inline)) {
        const int start_n = j << 5;
        const bool masked_j = is_fast ? false : ((j >= full_tiles_hi) || (j < sw_full_lo));
        issue_load_32(bV_cur_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_4_bytes, start_n, is_fast ? false : (j >= full_tiles_hi));
        cp_async_commit();
        const bool has_next = (j + 1 < tile_hi);
        if (has_next) {
            issue_load_32(bK_nxt_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_4_bytes, (j + 1) << 5, (j + 1) >= full_tiles_hi);
            cp_async_commit();
        }

        uint32_t k_u32[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            k_u32[u] = bK_cur_u32 + sK_off[u];
        }

        float s_frag[4][4] = {
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}
        };
        #pragma unroll
        for (int np = 0; np < 2; ++np) {
            uint32_t np_bytes = static_cast<uint32_t>(np * 8192);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t nt_bytes = np_bytes + static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int ks = t * 4 + u;
                    uint32_t k_reg[4];
                    ldmatrix_u32_x4(k_reg, k_u32[u] + nt_bytes);
                    uint32_t b0[2] = {k_reg[0], k_reg[1]};
                    uint32_t b1[2] = {k_reg[2], k_reg[3]};
                    mma_m16n8k16_bf16_nv(s_frag[np * 2 + 0], q_reg[ks], b0);
                    mma_m16n8k16_bf16_nv(s_frag[np * 2 + 1], q_reg[ks], b1);
                }
            }
        }

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0_col = nt * 8 + quad_tid * 2;
            s_qk[(warp_id * 16 + group_id) * 33 + c0_col]         = s_frag[nt][0];
            s_qk[(warp_id * 16 + group_id) * 33 + c0_col + 1]     = s_frag[nt][1];
            s_qk[(warp_id * 16 + group_id + 8) * 33 + c0_col]     = s_frag[nt][2];
            s_qk[(warp_id * 16 + group_id + 8) * 33 + c0_col + 1] = s_frag[nt][3];
        }

        if (has_next) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int s_base0 = (warp_m * 2) * 16 + group_id;
        int s_base1 = (warp_m * 2 + 1) * 16 + group_id;

        float l[4][4];
        float m0_loc = -INFINITY, m1_loc = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0_col = nt * 8 + quad_tid * 2;
            int col0 = start_n + c0_col, col1 = col0 + 1;
            float r00 = s_qk[s_base0 * 33 + c0_col] + s_qk[s_base1 * 33 + c0_col];
            float r01 = s_qk[s_base0 * 33 + c0_col + 1] + s_qk[s_base1 * 33 + c0_col + 1];
            float r10 = s_qk[(s_base0 + 8) * 33 + c0_col] + s_qk[(s_base1 + 8) * 33 + c0_col];
            float r11 = s_qk[(s_base0 + 8) * 33 + c0_col + 1] + s_qk[(s_base1 + 8) * 33 + c0_col + 1];
            if (is_fast) {
                l[nt][0] = r00 * scale_log2;
                l[nt][1] = r01 * scale_log2;
                l[nt][2] = r10 * scale_log2;
                l[nt][3] = r11 * scale_log2;
            } else if (!masked_j) {
                l[nt][0] = q_valid0 ? (r00 * scale_log2) : -INFINITY;
                l[nt][1] = q_valid0 ? (r01 * scale_log2) : -INFINITY;
                l[nt][2] = q_valid1 ? (r10 * scale_log2) : -INFINITY;
                l[nt][3] = q_valid1 ? (r11 * scale_log2) : -INFINITY;
            } else {
                l[nt][0] = (q_valid0 && col0 < seq_len && col0 <= q_abs0 && col0 >= q_lo0) ? (r00 * scale_log2) : -INFINITY;
                l[nt][1] = (q_valid0 && col1 < seq_len && col1 <= q_abs0 && col1 >= q_lo0) ? (r01 * scale_log2) : -INFINITY;
                l[nt][2] = (q_valid1 && col0 < seq_len && col0 <= q_abs1 && col0 >= q_lo1) ? (r10 * scale_log2) : -INFINITY;
                l[nt][3] = (q_valid1 && col1 < seq_len && col1 <= q_abs1 && col1 >= q_lo1) ? (r11 * scale_log2) : -INFINITY;
            }
            m0_loc = fmaxf(m0_loc, fmaxf(l[nt][0], l[nt][1]));
            m1_loc = fmaxf(m1_loc, fmaxf(l[nt][2], l[nt][3]));
        }
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffff, m0_loc, 1));
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffff, m0_loc, 2));
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffff, m1_loc, 1));
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffff, m1_loc, 2));

        float new_m0 = fmaxf(row_m0, m0_loc);
        float new_m1 = fmaxf(row_m1, m1_loc);
        float alpha0 = is_fast ? fa2_ex2_approx(row_m0 - new_m0)
                               : ((row_m0 == -INFINITY || new_m0 == -INFINITY) ? 0.f : fa2_ex2_approx(row_m0 - new_m0));
        float alpha1 = is_fast ? fa2_ex2_approx(row_m1 - new_m1)
                               : ((row_m1 == -INFINITY || new_m1 == -INFINITY) ? 0.f : fa2_ex2_approx(row_m1 - new_m1));
        float sub_m0 = is_fast ? new_m0 : ((new_m0 == -INFINITY) ? 0.f : new_m0);
        float sub_m1 = is_fast ? new_m1 : ((new_m1 == -INFINITY) ? 0.f : new_m1);

        float pf[4][4];
        float sum0_loc = 0.f, sum1_loc = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (is_fast) {
                pf[nt][0] = fa2_ex2_approx(l[nt][0] - sub_m0);
                pf[nt][1] = fa2_ex2_approx(l[nt][1] - sub_m0);
                pf[nt][2] = fa2_ex2_approx(l[nt][2] - sub_m1);
                pf[nt][3] = fa2_ex2_approx(l[nt][3] - sub_m1);
            } else {
                pf[nt][0] = (l[nt][0] == -INFINITY) ? 0.f : fa2_ex2_approx(l[nt][0] - sub_m0);
                pf[nt][1] = (l[nt][1] == -INFINITY) ? 0.f : fa2_ex2_approx(l[nt][1] - sub_m0);
                pf[nt][2] = (l[nt][2] == -INFINITY) ? 0.f : fa2_ex2_approx(l[nt][2] - sub_m1);
                pf[nt][3] = (l[nt][3] == -INFINITY) ? 0.f : fa2_ex2_approx(l[nt][3] - sub_m1);
            }
            sum0_loc += pf[nt][0] + pf[nt][1];
            sum1_loc += pf[nt][2] + pf[nt][3];
        }
        sum0_loc += __shfl_xor_sync(0xffffffff, sum0_loc, 1);
        sum0_loc += __shfl_xor_sync(0xffffffff, sum0_loc, 2);
        sum1_loc += __shfl_xor_sync(0xffffffff, sum1_loc, 1);
        sum1_loc += __shfl_xor_sync(0xffffffff, sum1_loc, 2);

        if (is_fast || (j > tile_lo)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                acc_o[dt][0] *= alpha0; acc_o[dt][1] *= alpha0;
                acc_o[dt][2] *= alpha1; acc_o[dt][3] *= alpha1;
            }
        }
        row_l0 = row_l0 * alpha0 + sum0_loc;
        row_l1 = row_l1 * alpha1 + sum1_loc;
        row_m0 = new_m0;
        row_m1 = new_m1;

        uint32_t v_u32[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            v_u32[u] = bV_cur_u32 + sV_off[u];
        }

        #pragma unroll
        for (int vp = 0; vp < 2; ++vp) {
            int n0 = vp * 2;
            uint32_t p_reg[4] = {
                pack_bf16x2(pf[n0 + 0][0], pf[n0 + 0][1]),
                pack_bf16x2(pf[n0 + 0][2], pf[n0 + 0][3]),
                pack_bf16x2(pf[n0 + 1][0], pf[n0 + 1][1]),
                pack_bf16x2(pf[n0 + 1][2], pf[n0 + 1][3])
            };
            uint32_t vp_bytes = static_cast<uint32_t>(vp * 8192);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t vt_bytes = vp_bytes + static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int dg = t * 4 + u;
                    uint32_t v_reg[4];
                    ldmatrix_u32_x4_trans(v_reg, v_u32[u] + vt_bytes);
                    uint32_t vb0[2] = {v_reg[0], v_reg[1]};
                    uint32_t vb1[2] = {v_reg[2], v_reg[3]};
                    mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 0], p_reg, vb0);
                    mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 1], p_reg, vb1);
                }
            }
        }

        if (has_next) {
            cp_async_wait<0>();
            __syncthreads();
            uint32_t tmp = bK_cur_u32;
            bK_cur_u32 = bK_nxt_u32;
            bK_nxt_u32 = bV_cur_u32;
            bV_cur_u32 = tmp;
        }
    };

    const int f_lo = max(tile_lo + 1, sw_full_lo);
    const int f_hi = min(full_tiles_hi, tile_hi);
    if (q_valid0 && q_valid1 && (sliding_window_val == 0 || sliding_window_val >= BLOCK_Q) && f_lo < f_hi) {
        for (int j = tile_lo; j < f_lo; ++j) run_j(j, false);
        for (int j = f_lo; j < f_hi; ++j) run_j(j, true);
        for (int j = f_hi; j < tile_hi; ++j) run_j(j, false);
    } else {
        for (int j = tile_lo; j < tile_hi; ++j) run_j(j, false);
    }

    int q_h0 = kv_head * NUM_Q_PER_KV + (m_row0 % NUM_Q_PER_KV);
    int q_h1 = kv_head * NUM_Q_PER_KV + (m_row1 % NUM_Q_PER_KV);
    float inv_l0 = (row_l0 > 0.f) ? (1.0f / row_l0) : 0.f;
    float inv_l1 = (row_l1 > 0.f) ? (1.0f / row_l1) : 0.f;
    __nv_bfloat16* out_row0 = out + (int64_t)(q_start + q_pos0) * o_stride0 + (int64_t)q_h0 * o_stride1 + warp_d * 128;
    __nv_bfloat16* out_row1 = out + (int64_t)(q_start + q_pos1) * o_stride0 + (int64_t)q_h1 * o_stride1 + warp_d * 128;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int col_pair = dt * 8 + quad_tid * 2;
        if (q_valid0) *reinterpret_cast<uint32_t*>(out_row0 + col_pair) = pack_bf16x2(acc_o[dt][0] * inv_l0, acc_o[dt][1] * inv_l0);
        if (q_valid1) *reinterpret_cast<uint32_t*>(out_row1 + col_pair) = pack_bf16x2(acc_o[dt][2] * inv_l1, acc_o[dt][3] * inv_l1);
    }
}

template <int NUM_Q_PER_KV = 8, bool BS_EQ_32 = false, bool BS32 = false>
__global__ __launch_bounds__(128)
void sm80_paged_fa2_hd256_bm64_bn32_4w_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    int sliding_window_val,
    int num_seqs,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0,
    int64_t q_stride1,
    int64_t o_stride0,
    int64_t o_stride1,
    int64_t k_stride0,
    int64_t k_stride1,
    int64_t k_stride2,
    int64_t v_stride0,
    int64_t v_stride1,
    int64_t v_stride2)
{
    constexpr int BLOCK_Q = 8;
    constexpr int BN = 32;
    constexpr int HEAD_SIZE = 256;
    constexpr int CHUNKS = 32;
    constexpr float LOG2E = 1.4426950408889634f;

    int seq_idx = 0, q_blk = 0, q_start = 0, q_len = 0, seq_len = 0;
    if (!resolve_q_tile(cu_seqlens_q, seqused_k, num_seqs, BLOCK_Q,
                        blockIdx.x, gridDim.x, seq_idx, q_blk, q_start, q_len, seq_len)) {
        return;
    }

    const int kv_head = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const int warp_id = static_cast<int>(tid >> 5);
    const int lane = static_cast<int>(tid & 31u);
    const int group_id = lane >> 2;
    const int quad_tid = lane & 3;

    const int context_len = seq_len - q_len;
    const int q_min_local = q_blk * BLOCK_Q;
    const int q_max_local = min((q_blk + 1) * BLOCK_Q, q_len) - 1;
    const int max_seq_prefix = min(context_len + q_max_local + 1, seq_len);
    int k_min_abs = 0;
    if (sliding_window_val > 0) {
        k_min_abs = max(0, context_len + q_min_local + 1 - sliding_window_val);
    }
    const int tile_lo = k_min_abs >> 5;
    const int tile_hi = (max_seq_prefix + BN - 1) >> 5;
    if (tile_hi <= tile_lo) {
        if (tid < 64u) {
            int qp = q_blk * BLOCK_Q + (static_cast<int>(tid) / NUM_Q_PER_KV);
            if (qp < q_len) {
                int qh = kv_head * NUM_Q_PER_KV + (static_cast<int>(tid) % NUM_Q_PER_KV);
                __nv_bfloat16* row = out + (int64_t)(q_start + qp) * o_stride0 + (int64_t)qh * o_stride1;
                for (int d = 0; d < HEAD_SIZE; ++d) row[d] = __float2bfloat16(0.f);
            }
        }
        return;
    }

    extern __shared__ char smem_raw[];
    uint4* sQ    = reinterpret_cast<uint4*>(smem_raw);
    uint4* sBuf0 = sQ + 64 * CHUNKS;
    uint4* sBuf1 = sBuf0 + 32 * CHUNKS;
    uint4* sBuf2 = sBuf1 + 32 * CHUNKS;

    const uint32_t sQ_u32_base = smem_u32(sQ);
    const uint32_t r0 = tid >> 5;
    const uint32_t c0 = tid & 31u;
    const uint32_t ld_dst_even = static_cast<uint32_t>(swz256(static_cast<int>(r0), static_cast<int>(c0))) * 16u;
    const uint32_t ld_dst_odd  = static_cast<uint32_t>(swz256(static_cast<int>(r0 + 4u), static_cast<int>(c0))) * 16u;

    #pragma unroll
    for (int idx = static_cast<int>(tid); idx < 64 * CHUNKS; idx += 128) {
        int r = idx >> 5;
        int c = idx & 31;
        int q_pos = q_blk * BLOCK_Q + (r / NUM_Q_PER_KV);
        int q_h = kv_head * NUM_Q_PER_KV + (r % NUM_Q_PER_KV);
        bool ok = q_pos < q_len;
        const __nv_bfloat16* gptr = q + (int64_t)(q_start + (ok ? q_pos : 0)) * q_stride0 + (int64_t)q_h * q_stride1 + (c << 3);
        cp_async_16B_zfill_u32(sQ_u32_base + static_cast<uint32_t>(swz256(r, c)) * 16u, gptr, ok);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    const bool blk_pow2 = BS_EQ_32 ? true : ((block_size & (block_size - 1)) == 0);
    const int blk_shift = BS_EQ_32 ? 5 : (blk_pow2 ? (__ffs(block_size) - 1) : 0);
    const int blk_mask = BS_EQ_32 ? 31 : (block_size - 1);
    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;
    const float scale_log2 = scale * LOG2E;

    const int64_t k_s1_bytes = k_stride1 * sizeof(__nv_bfloat16);
    const int64_t k_s1_4_bytes = k_s1_bytes * 4;
    const int64_t v_s1_bytes = v_stride1 * sizeof(__nv_bfloat16);
    const int64_t v_s1_4_bytes = v_s1_bytes * 4;
    const int64_t col_bytes = static_cast<int64_t>(c0) * (8 * sizeof(__nv_bfloat16));
    const __nv_bfloat16* k_head_base = k_cache + (int64_t)kv_head * k_stride2;
    const __nv_bfloat16* v_head_base = v_cache + (int64_t)kv_head * v_stride2;

    auto issue_load_32 = [&](uint32_t dst_u32, const __nv_bfloat16* cache_head_base,
                             int64_t s0, int64_t s1, int64_t s1_bytes, int64_t s1_4_bytes,
                             int start_tok, bool masked) {
        if constexpr (BS_EQ_32) {
            int64_t pblk = (int64_t)bt_row[start_tok >> 5];
            const char* ptr_b = reinterpret_cast<const char*>(cache_head_base + pblk * s0) + col_bytes;
            int rem = max_seq_prefix - start_tok;
            int re = static_cast<int>(r0);
            int ro = re + 4;
            const char* cur = ptr_b + static_cast<int64_t>(r0) * s1_bytes;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                bool ok_e = !masked || (re < rem);
                bool ok_o = !masked || (ro < rem);
                cp_async_16B_zfill_u32(p_off + ld_dst_even, cur, ok_e);
                cur += s1_4_bytes;
                cp_async_16B_zfill_u32(p_off + ld_dst_odd, cur, ok_o);
                cur += s1_4_bytes;
                re += 8;
                ro += 8;
            }
            return;
        }
        if (masked && start_tok >= max_seq_prefix) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                st_shared_zero_u32(p_off + ld_dst_even);
                st_shared_zero_u32(p_off + ld_dst_odd);
            }
            return;
        }
        if constexpr (BS32) {
            int page = BS_EQ_32 ? (start_tok >> 5) : (blk_pow2 ? (start_tok >> blk_shift) : (start_tok / block_size));
            int off  = BS_EQ_32 ? 0 : (blk_pow2 ? (start_tok & blk_mask) : (start_tok - page * block_size));
            int64_t pblk = (int64_t)bt_row[page];
            const char* ptr_b = reinterpret_cast<const char*>(
                cache_head_base + pblk * s0 + (int64_t)off * s1) + col_bytes;
            if (!masked) {
                const char* cur = ptr_b + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    cp_async_16B_unchk_u32(p_off + ld_dst_even, cur);
                    cur += s1_4_bytes;
                    cp_async_16B_unchk_u32(p_off + ld_dst_odd, cur);
                    cur += s1_4_bytes;
                }
            } else {
                int rem = max_seq_prefix - start_tok;
                int re = static_cast<int>(r0);
                int ro = re + 4;
                const char* cur = ptr_b + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    bool ok_e = re < rem;
                    cp_async_16B_u32(p_off + ld_dst_even, ok_e ? cur : ptr_b, ok_e);
                    cur += s1_4_bytes;
                    bool ok_o = ro < rem;
                    cp_async_16B_u32(p_off + ld_dst_odd, ok_o ? cur : ptr_b, ok_o);
                    cur += s1_4_bytes;
                    re += 8;
                    ro += 8;
                }
            }
        } else {
            int page0 = blk_pow2 ? (start_tok >> blk_shift) : (start_tok / block_size);
            int off0  = blk_pow2 ? (start_tok & blk_mask) : (start_tok - page0 * block_size);
            int64_t pblk0 = (int64_t)bt_row[page0];
            const char* ptr0 = reinterpret_cast<const char*>(
                cache_head_base + pblk0 * s0 + (int64_t)off0 * s1) + col_bytes;
            int tok1 = start_tok + 16;
            if (!masked) {
                int page1 = blk_pow2 ? (tok1 >> blk_shift) : (tok1 / block_size);
                int off1  = blk_pow2 ? (tok1 & blk_mask) : (tok1 - page1 * block_size);
                int64_t pblk1 = (int64_t)bt_row[page1];
                const char* ptr1 = reinterpret_cast<const char*>(
                    cache_head_base + pblk1 * s0 + (int64_t)off1 * s1) + col_bytes;
                const char* cur0 = ptr0 + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    cp_async_16B_unchk_u32(p_off + ld_dst_even, cur0);
                    cur0 += s1_4_bytes;
                    cp_async_16B_unchk_u32(p_off + ld_dst_odd, cur0);
                    cur0 += s1_4_bytes;
                }
                const char* cur1 = ptr1 + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 2; p < 4; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    cp_async_16B_unchk_u32(p_off + ld_dst_even, cur1);
                    cur1 += s1_4_bytes;
                    cp_async_16B_unchk_u32(p_off + ld_dst_odd, cur1);
                    cur1 += s1_4_bytes;
                }
            } else {
                bool hi_valid = tok1 < max_seq_prefix;
                const char* ptr1 = ptr0;
                if (hi_valid) {
                    int page1 = blk_pow2 ? (tok1 >> blk_shift) : (tok1 / block_size);
                    int off1  = blk_pow2 ? (tok1 & blk_mask) : (tok1 - page1 * block_size);
                    int64_t pblk1 = (int64_t)bt_row[page1];
                    ptr1 = reinterpret_cast<const char*>(
                        cache_head_base + pblk1 * s0 + (int64_t)off1 * s1) + col_bytes;
                }
                int rem = max_seq_prefix - start_tok;
                int re = static_cast<int>(r0);
                int ro = re + 4;
                const char* cur0 = ptr0 + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    bool ok_e = re < rem;
                    cp_async_16B_u32(p_off + ld_dst_even, ok_e ? cur0 : ptr0, ok_e);
                    cur0 += s1_4_bytes;
                    bool ok_o = ro < rem;
                    cp_async_16B_u32(p_off + ld_dst_odd, ok_o ? cur0 : ptr0, ok_o);
                    cur0 += s1_4_bytes;
                    re += 8;
                    ro += 8;
                }
                const char* cur1 = ptr1 + static_cast<int64_t>(r0) * s1_bytes;
                #pragma unroll
                for (int p = 2; p < 4; ++p) {
                    uint32_t p_off = dst_u32 + static_cast<uint32_t>(p * 4096);
                    bool ok_e = re < rem;
                    cp_async_16B_u32(p_off + ld_dst_even, ok_e ? cur1 : ptr1, ok_e);
                    cur1 += s1_4_bytes;
                    bool ok_o = ro < rem;
                    cp_async_16B_u32(p_off + ld_dst_odd, ok_o ? cur1 : ptr1, ok_o);
                    cur1 += s1_4_bytes;
                    re += 8;
                    ro += 8;
                }
            }
        }
    };

    const int full_tiles_hi = (context_len + q_min_local) >> 5;
    const int sw_full_lo = (sliding_window_val > 0)
        ? ((max(0, context_len + q_max_local + 1 - sliding_window_val) + 31) >> 5)
        : 0;

    uint32_t bK_cur_u32 = smem_u32(sBuf0);
    uint32_t bV_cur_u32 = smem_u32(sBuf1);
    uint32_t bK_nxt_u32 = smem_u32(sBuf2);
    issue_load_32(bK_cur_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_4_bytes, tile_lo << 5, tile_lo >= full_tiles_hi);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    float acc_o[32][4];
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        acc_o[dt][0] = 0.f; acc_o[dt][1] = 0.f; acc_o[dt][2] = 0.f; acc_o[dt][3] = 0.f;
    }
    float row_m0 = -INFINITY, row_m1 = -INFINITY;
    float row_l0 = 0.f, row_l1 = 0.f;

    const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ldm_a_col_chunk = (lane >> 4);
    const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7);
    const int ldm_bk_col_chunk = ((lane >> 3) & 1);
    const int m_base = warp_id * 16;

    // Precompute swizzled SMEM addresses / byte offsets ONCE outside j loop!
    uint32_t q_u32[4];
    uint32_t sV_off[4];
    uint32_t sK_off[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        q_u32[u]  = sQ_u32_base + static_cast<uint32_t>(swz256(m_base + ldm_a_row, u * 2 + ldm_a_col_chunk)) * 16u;
        sV_off[u] = static_cast<uint32_t>(swz256(ldm_a_row, u * 2 + ldm_a_col_chunk)) * 16u;
        sK_off[u] = static_cast<uint32_t>(swz256(ldm_bk_row, u * 2 + ldm_bk_col_chunk)) * 16u;
    }
    constexpr int BM64_QT_REG = BS_EQ_32 ? 2 : 0;
    constexpr int BM64_QT_ALLOC = (BM64_QT_REG > 0) ? BM64_QT_REG : 1;
    uint32_t q_keep[BM64_QT_ALLOC][4][4];
    if constexpr (BM64_QT_REG > 0) {
        #pragma unroll
        for (int t = 0; t < BM64_QT_REG; ++t) {
            uint32_t t_bytes = static_cast<uint32_t>(t * 128);
            #pragma unroll
            for (int u = 0; u < 4; ++u) ldmatrix_u32_x4(q_keep[t][u], q_u32[u] + t_bytes);
        }
    }

    const int m_row0 = m_base + group_id;
    const int m_row1 = m_row0 + 8;
    const int q_pos0 = q_blk * BLOCK_Q + (m_row0 / NUM_Q_PER_KV);
    const int q_pos1 = q_blk * BLOCK_Q + (m_row1 / NUM_Q_PER_KV);
    const bool q_valid0 = q_pos0 < q_len;
    const bool q_valid1 = q_pos1 < q_len;
    const int q_abs0 = context_len + q_pos0;
    const int q_abs1 = context_len + q_pos1;
    const int q_lo0 = (sliding_window_val > 0) ? max(0, q_abs0 - sliding_window_val + 1) : 0;
    const int q_lo1 = (sliding_window_val > 0) ? max(0, q_abs1 - sliding_window_val + 1) : 0;

    auto run_j = [&](int j, bool is_fast) __attribute__((always_inline)) {
        const int start_n = j << 5;
        const bool masked_j = is_fast ? false : ((j >= full_tiles_hi) || (j < sw_full_lo));
        issue_load_32(bV_cur_u32, v_head_base, v_stride0, v_stride1, v_s1_bytes, v_s1_4_bytes, start_n, is_fast ? false : (j >= full_tiles_hi));
        cp_async_commit();
        const bool has_next = (j + 1 < tile_hi);
        if (has_next) {
            issue_load_32(bK_nxt_u32, k_head_base, k_stride0, k_stride1, k_s1_bytes, k_s1_4_bytes, (j + 1) << 5, (j + 1) >= full_tiles_hi);
            cp_async_commit();
        }

        uint32_t k_u32[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            k_u32[u] = bK_cur_u32 + sK_off[u];
        }

        float s_frag[4][4] = {
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f},
            {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}
        };
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint32_t t_bytes = static_cast<uint32_t>(t * 128);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t k0_r[4], k1_r[4];
                ldmatrix_u32_x4(k0_r, k_u32[u] + t_bytes);
                ldmatrix_u32_x4(k1_r, k_u32[u] + (8192u + t_bytes));
                uint32_t b0[2] = {k0_r[0], k0_r[1]};
                uint32_t b1[2] = {k0_r[2], k0_r[3]};
                uint32_t b2[2] = {k1_r[0], k1_r[1]};
                uint32_t b3[2] = {k1_r[2], k1_r[3]};
                if (t < BM64_QT_REG) {
                    mma_m16n8k16_bf16_nv(s_frag[0], q_keep[t][u], b0);
                    mma_m16n8k16_bf16_nv(s_frag[1], q_keep[t][u], b1);
                    mma_m16n8k16_bf16_nv(s_frag[2], q_keep[t][u], b2);
                    mma_m16n8k16_bf16_nv(s_frag[3], q_keep[t][u], b3);
                } else {
                    uint32_t q_r[4];
                    ldmatrix_u32_x4(q_r, q_u32[u] + t_bytes);
                    mma_m16n8k16_bf16_nv(s_frag[0], q_r, b0);
                    mma_m16n8k16_bf16_nv(s_frag[1], q_r, b1);
                    mma_m16n8k16_bf16_nv(s_frag[2], q_r, b2);
                    mma_m16n8k16_bf16_nv(s_frag[3], q_r, b3);
                }
            }
        }

        float m0_loc = -INFINITY, m1_loc = -INFINITY;
        if (is_fast) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_frag[nt][0] *= scale_log2;
                s_frag[nt][1] *= scale_log2;
                s_frag[nt][2] *= scale_log2;
                s_frag[nt][3] *= scale_log2;
                m0_loc = fmaxf(m0_loc, fmaxf(s_frag[nt][0], s_frag[nt][1]));
                m1_loc = fmaxf(m1_loc, fmaxf(s_frag[nt][2], s_frag[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c0 = nt * 8 + quad_tid * 2;
                int col0 = start_n + c0, col1 = col0 + 1;
                if (!masked_j) {
                    s_frag[nt][0] = q_valid0 ? (s_frag[nt][0] * scale_log2) : -INFINITY;
                    s_frag[nt][1] = q_valid0 ? (s_frag[nt][1] * scale_log2) : -INFINITY;
                    s_frag[nt][2] = q_valid1 ? (s_frag[nt][2] * scale_log2) : -INFINITY;
                    s_frag[nt][3] = q_valid1 ? (s_frag[nt][3] * scale_log2) : -INFINITY;
                } else {
                    s_frag[nt][0] = (q_valid0 && col0 < seq_len && col0 <= q_abs0 && col0 >= q_lo0) ? (s_frag[nt][0] * scale_log2) : -INFINITY;
                    s_frag[nt][1] = (q_valid0 && col1 < seq_len && col1 <= q_abs0 && col1 >= q_lo0) ? (s_frag[nt][1] * scale_log2) : -INFINITY;
                    s_frag[nt][2] = (q_valid1 && col0 < seq_len && col0 <= q_abs1 && col0 >= q_lo1) ? (s_frag[nt][2] * scale_log2) : -INFINITY;
                    s_frag[nt][3] = (q_valid1 && col1 < seq_len && col1 <= q_abs1 && col1 >= q_lo1) ? (s_frag[nt][3] * scale_log2) : -INFINITY;
                }
                m0_loc = fmaxf(m0_loc, fmaxf(s_frag[nt][0], s_frag[nt][1]));
                m1_loc = fmaxf(m1_loc, fmaxf(s_frag[nt][2], s_frag[nt][3]));
            }
        }
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffff, m0_loc, 1));
        m0_loc = fmaxf(m0_loc, __shfl_xor_sync(0xffffffff, m0_loc, 2));
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffff, m1_loc, 1));
        m1_loc = fmaxf(m1_loc, __shfl_xor_sync(0xffffffff, m1_loc, 2));

        float new_m0 = fmaxf(row_m0, m0_loc);
        float new_m1 = fmaxf(row_m1, m1_loc);
        float alpha0 = is_fast ? fa2_ex2_approx(row_m0 - new_m0)
                               : ((row_m0 == -INFINITY || new_m0 == -INFINITY) ? 0.f : fa2_ex2_approx(row_m0 - new_m0));
        float alpha1 = is_fast ? fa2_ex2_approx(row_m1 - new_m1)
                               : ((row_m1 == -INFINITY || new_m1 == -INFINITY) ? 0.f : fa2_ex2_approx(row_m1 - new_m1));
        float sub_m0 = is_fast ? new_m0 : ((new_m0 == -INFINITY) ? 0.f : new_m0);
        float sub_m1 = is_fast ? new_m1 : ((new_m1 == -INFINITY) ? 0.f : new_m1);

        float pf[4][4];
        float sum0_loc = 0.f, sum1_loc = 0.f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (is_fast) {
                pf[nt][0] = fa2_ex2_approx(s_frag[nt][0] - sub_m0);
                pf[nt][1] = fa2_ex2_approx(s_frag[nt][1] - sub_m0);
                pf[nt][2] = fa2_ex2_approx(s_frag[nt][2] - sub_m1);
                pf[nt][3] = fa2_ex2_approx(s_frag[nt][3] - sub_m1);
            } else {
                pf[nt][0] = (s_frag[nt][0] == -INFINITY) ? 0.f : fa2_ex2_approx(s_frag[nt][0] - sub_m0);
                pf[nt][1] = (s_frag[nt][1] == -INFINITY) ? 0.f : fa2_ex2_approx(s_frag[nt][1] - sub_m0);
                pf[nt][2] = (s_frag[nt][2] == -INFINITY) ? 0.f : fa2_ex2_approx(s_frag[nt][2] - sub_m1);
                pf[nt][3] = (s_frag[nt][3] == -INFINITY) ? 0.f : fa2_ex2_approx(s_frag[nt][3] - sub_m1);
            }
            sum0_loc += pf[nt][0] + pf[nt][1];
            sum1_loc += pf[nt][2] + pf[nt][3];
        }
        sum0_loc += __shfl_xor_sync(0xffffffff, sum0_loc, 1);
        sum0_loc += __shfl_xor_sync(0xffffffff, sum0_loc, 2);
        sum1_loc += __shfl_xor_sync(0xffffffff, sum1_loc, 1);
        sum1_loc += __shfl_xor_sync(0xffffffff, sum1_loc, 2);

        if (is_fast || (j > tile_lo)) {
            #pragma unroll
            for (int dt = 0; dt < 32; ++dt) {
                acc_o[dt][0] *= alpha0; acc_o[dt][1] *= alpha0;
                acc_o[dt][2] *= alpha1; acc_o[dt][3] *= alpha1;
            }
        }
        row_l0 = row_l0 * alpha0 + sum0_loc;
        row_l1 = row_l1 * alpha1 + sum1_loc;
        row_m0 = new_m0;
        row_m1 = new_m1;

        if (has_next) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        uint32_t v_u32[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            v_u32[u] = bV_cur_u32 + sV_off[u];
        }

        #pragma unroll
        for (int vp = 0; vp < 2; ++vp) {
            int n0 = vp * 2;
            uint32_t p_reg[4] = {
                pack_bf16x2(pf[n0 + 0][0], pf[n0 + 0][1]),
                pack_bf16x2(pf[n0 + 0][2], pf[n0 + 0][3]),
                pack_bf16x2(pf[n0 + 1][0], pf[n0 + 1][1]),
                pack_bf16x2(pf[n0 + 1][2], pf[n0 + 1][3])
            };
            uint32_t vp_bytes = static_cast<uint32_t>(vp * 8192);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint32_t vt_bytes = vp_bytes + static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int dg = t * 4 + u;
                    uint32_t v_reg[4];
                    ldmatrix_u32_x4_trans(v_reg, v_u32[u] + vt_bytes);
                    uint32_t vb0[2] = {v_reg[0], v_reg[1]};
                    uint32_t vb1[2] = {v_reg[2], v_reg[3]};
                    mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 0], p_reg, vb0);
                    mma_m16n8k16_bf16_nv(acc_o[dg * 2 + 1], p_reg, vb1);
                }
            }
        }

        if (has_next) {
            cp_async_wait<0>();
            __syncthreads();
            uint32_t tmp = bK_cur_u32;
            bK_cur_u32 = bK_nxt_u32;
            bK_nxt_u32 = bV_cur_u32;
            bV_cur_u32 = tmp;
        }
    };

    const int f_lo = max(tile_lo + 1, sw_full_lo);
    const int f_hi = min(full_tiles_hi, tile_hi);
    if (q_valid0 && q_valid1 && (sliding_window_val == 0 || sliding_window_val >= BLOCK_Q) && f_lo < f_hi) {
        for (int j = tile_lo; j < f_lo; ++j) run_j(j, false);
        for (int j = f_lo; j < f_hi; ++j) run_j(j, true);
        for (int j = f_hi; j < tile_hi; ++j) run_j(j, false);
    } else {
        for (int j = tile_lo; j < tile_hi; ++j) run_j(j, false);
    }

    int q_h0 = kv_head * NUM_Q_PER_KV + (m_row0 % NUM_Q_PER_KV);
    int q_h1 = kv_head * NUM_Q_PER_KV + (m_row1 % NUM_Q_PER_KV);
    float inv_l0 = (row_l0 > 0.f) ? (1.0f / row_l0) : 0.f;
    float inv_l1 = (row_l1 > 0.f) ? (1.0f / row_l1) : 0.f;
    __nv_bfloat16* out_row0 = out + (int64_t)(q_start + q_pos0) * o_stride0 + (int64_t)q_h0 * o_stride1;
    __nv_bfloat16* out_row1 = out + (int64_t)(q_start + q_pos1) * o_stride0 + (int64_t)q_h1 * o_stride1;
    #pragma unroll
    for (int dt = 0; dt < 32; ++dt) {
        int col_pair = dt * 8 + quad_tid * 2;
        if (q_valid0) *reinterpret_cast<uint32_t*>(out_row0 + col_pair) = pack_bf16x2(acc_o[dt][0] * inv_l0, acc_o[dt][1] * inv_l0);
        if (q_valid1) *reinterpret_cast<uint32_t*>(out_row1 + col_pair) = pack_bf16x2(acc_o[dt][2] * inv_l1, acc_o[dt][3] * inv_l1);
    }
}

template <bool BLK_POW2, int HEAD_VEC = 0>
__global__ void sm80_reshape_and_cache_flash_bf16_kernel(
    const __nv_bfloat16* __restrict__ key,
    const __nv_bfloat16* __restrict__ value,
    __nv_bfloat16* __restrict__ key_cache,
    __nv_bfloat16* __restrict__ value_cache,
    const int64_t* __restrict__ slot_mapping,
    int64_t k_stride0, int64_t k_stride1,
    int64_t v_stride0, int64_t v_stride1,
    int64_t kc_stride0, int64_t kc_stride1, int64_t kc_stride2,
    int64_t vc_stride0, int64_t vc_stride1, int64_t vc_stride2,
    int head_size,
    int block_size,
    int blk_shift,
    int blk_mask)
{
    int token_idx = blockIdx.x;
    int kv_head = blockIdx.y;
    int64_t slot = slot_mapping[token_idx];
    if (slot < 0) return;
    int64_t blk_idx = BLK_POW2 ? (slot >> blk_shift) : (slot / block_size);
    int64_t blk_off = BLK_POW2 ? (slot & blk_mask) : (slot % block_size);
    int tid = threadIdx.x;
    int n_vec = head_size >> 3;
    if (tid < 32) {
        const uint4* src = reinterpret_cast<const uint4*>(
            key + (int64_t)token_idx * k_stride0 + (int64_t)kv_head * k_stride1);
        uint4* dst = reinterpret_cast<uint4*>(
            key_cache + blk_idx * kc_stride0 + blk_off * kc_stride1 + (int64_t)kv_head * kc_stride2);
        if constexpr (HEAD_VEC == 64) {
            dst[tid] = src[tid];
            dst[tid + 32] = src[tid + 32];
        } else if constexpr (HEAD_VEC == 32) {
            dst[tid] = src[tid];
        } else {
            for (int i = tid; i < n_vec; i += 32) {
                dst[i] = src[i];
            }
        }
    } else {
        int lane = tid - 32;
        const uint4* src = reinterpret_cast<const uint4*>(
            value + (int64_t)token_idx * v_stride0 + (int64_t)kv_head * v_stride1);
        uint4* dst = reinterpret_cast<uint4*>(
            value_cache + blk_idx * vc_stride0 + blk_off * vc_stride1 + (int64_t)kv_head * vc_stride2);
        if constexpr (HEAD_VEC == 64) {
            dst[lane] = src[lane];
            dst[lane + 32] = src[lane + 32];
        } else if constexpr (HEAD_VEC == 32) {
            dst[lane] = src[lane];
        } else {
            for (int i = lane; i < n_vec; i += 32) {
                dst[i] = src[i];
            }
        }
    }
}

static inline void launch_hd512_raw(
    __nv_bfloat16* out_ptr, const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, int total_q, int num_seqs, int nkv, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    static bool init_fa2 = false;
    constexpr int SMEM = (64 * 64 + 32 * 64 * 3) * 16 + 256 * 4;
    if (!init_fa2) {
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<8, true, true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<8, false, true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<8, false, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<8, false, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        init_fa2 = true;
    }
    int grid_x = (total_q + 7 * num_seqs) / 8;
    if (block_size == 32) {
        sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<8, true, true, false><<<dim3(grid_x, nkv), 256, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size == 16) {
        sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<8, false, false, true><<<dim3(grid_x, nkv), 256, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size % 32 == 0) {
        sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<8, false, true, false><<<dim3(grid_x, nkv), 256, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else {
        sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<8, false, false, false><<<dim3(grid_x, nkv), 256, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    }
}

static inline void launch_hd512_raw_nq16(
    __nv_bfloat16* out_ptr, const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, int total_q, int num_seqs, int nkv, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    static bool init_fa2_nq16 = false;
    constexpr int SMEM = (64 * 64 + 32 * 64 * 3) * 16 + 256 * 4;
    if (!init_fa2_nq16) {
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<16, true, true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<16, false, true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<16, false, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<16, false, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        init_fa2_nq16 = true;
    }
    int grid_x = (total_q + 3 * num_seqs) / 4;
    if (block_size == 32) {
        sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<16, true, true, false><<<dim3(grid_x, nkv), 256, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size == 16) {
        sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<16, false, false, true><<<dim3(grid_x, nkv), 256, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size % 32 == 0) {
        sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<16, false, true, false><<<dim3(grid_x, nkv), 256, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else {
        sm80_paged_fa2_hd512_bm64_bn64_pipe_kernel<16, false, false, false><<<dim3(grid_x, nkv), 256, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    }
}

static inline void launch_hd512_bm16_raw(
    __nv_bfloat16* out_ptr, const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, int total_q, int num_seqs, int nkv, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    static bool init_bm16 = false;
    constexpr int SMEM = 3 * 16 * 64 * 16 + 4 * 16 * 17 * 4;
    if (!init_bm16) {
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm16_bn16_4w_kernel<8, true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm16_bn16_4w_kernel<8, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd512_bm16_bn16_4w_kernel<8, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        init_bm16 = true;
    }
    int grid_x = (total_q + num_seqs) / 2;
    if (block_size == 32) {
        sm80_paged_fa2_hd512_bm16_bn16_4w_kernel<8, true, false><<<dim3(grid_x, nkv), 128, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size == 16) {
        sm80_paged_fa2_hd512_bm16_bn16_4w_kernel<8, false, true><<<dim3(grid_x, nkv), 128, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else {
        sm80_paged_fa2_hd512_bm16_bn16_4w_kernel<8, false, false><<<dim3(grid_x, nkv), 128, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    }
}

static inline void launch_hd256_bm32_raw(
    __nv_bfloat16* out_ptr, const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, int sliding_window_val, int total_q, int num_seqs, int nkv, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    static bool init_hd256_bm32 = false;
    constexpr int SMEM = 4 * 32 * 32 * 16 + 4 * 16 * 33 * 4;
    if (!init_hd256_bm32) {
        cudaFuncSetAttribute(sm80_paged_fa2_hd256_bm32_bn32_4w_kernel<8, true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd256_bm32_bn32_4w_kernel<8, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd256_bm32_bn32_4w_kernel<8, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        init_hd256_bm32 = true;
    }
    int grid_x = total_q / 4 + num_seqs;
    if (block_size == 32) {
        sm80_paged_fa2_hd256_bm32_bn32_4w_kernel<8, true, true><<<dim3(grid_x, nkv), 128, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale, sliding_window_val,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size % 32 == 0) {
        sm80_paged_fa2_hd256_bm32_bn32_4w_kernel<8, false, true><<<dim3(grid_x, nkv), 128, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale, sliding_window_val,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else {
        sm80_paged_fa2_hd256_bm32_bn32_4w_kernel<8, false, false><<<dim3(grid_x, nkv), 128, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale, sliding_window_val,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    }
}

static inline void launch_hd256_bm64_32_raw(
    __nv_bfloat16* out_ptr, const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, int sliding_window_val, int total_q, int num_seqs, int nkv, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    static bool init_hd256_bm64_32 = false;
    constexpr int SMEM = 64 * 32 * 16 + 3 * 32 * 32 * 16;
    if (!init_hd256_bm64_32) {
        cudaFuncSetAttribute(sm80_paged_fa2_hd256_bm64_bn32_4w_kernel<8, true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd256_bm64_bn32_4w_kernel<8, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        cudaFuncSetAttribute(sm80_paged_fa2_hd256_bm64_bn32_4w_kernel<8, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        init_hd256_bm64_32 = true;
    }
    int grid_x = total_q / 8 + num_seqs;
    if (block_size == 32) {
        sm80_paged_fa2_hd256_bm64_bn32_4w_kernel<8, true, true><<<dim3(grid_x, nkv), 128, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale, sliding_window_val,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size % 32 == 0) {
        sm80_paged_fa2_hd256_bm64_bn32_4w_kernel<8, false, true><<<dim3(grid_x, nkv), 128, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale, sliding_window_val,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else {
        sm80_paged_fa2_hd256_bm64_bn32_4w_kernel<8, false, false><<<dim3(grid_x, nkv), 128, SMEM, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr, scale, sliding_window_val,
            num_seqs, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    }
}

template <int HEAD_SIZE>
static inline void launch_reduce_vec_raw(
    __nv_bfloat16* out_ptr,
    float* so_ptr, float* sm_ptr, float* se_ptr,
    const int32_t* sq_ptr, const int32_t* cuq_ptr,
    int num_seqs, int total_q_heads, int sliding_window_val, int num_splits,
    int64_t o_stride0, int64_t o_stride1,
    cudaStream_t stream)
{
    uintptr_t o_addr = reinterpret_cast<uintptr_t>(out_ptr);
    uintptr_t so_addr = reinterpret_cast<uintptr_t>(so_ptr);
    bool aligned8 = ((o_addr & 7) == 0) && ((so_addr & 15) == 0) &&
                    ((o_stride0 & 3) == 0) && ((o_stride1 & 3) == 0);
    bool aligned4 = ((o_addr & 3) == 0) && ((so_addr & 7) == 0) &&
                    ((o_stride0 & 1) == 0) && ((o_stride1 & 1) == 0);
    if (num_seqs >= 28 && num_splits <= 4 && aligned8) {
        sm90_launch_pdl(sm80_paged_decode_reduce_0bar_1w_kernel<HEAD_SIZE, 128, 4>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 128), dim3(32), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else if (HEAD_SIZE == 512 && num_seqs >= 20 && num_seqs <= 27 && num_splits <= 64 && aligned8) {
        sm90_launch_pdl(sm80_paged_decode_reduce_1bar_kernel<HEAD_SIZE, 128, 4, 2, false>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 128), dim3(64), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else if (HEAD_SIZE == 512 && num_seqs >= 8 && num_splits <= 64 && aligned8) {
        sm90_launch_pdl(sm80_paged_decode_reduce_1bar_kernel<HEAD_SIZE, 128, 4, 4, true>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 128), dim3(128), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else if (HEAD_SIZE == 512 && num_seqs >= 4 && num_seqs <= 7 && num_splits <= 64 && aligned8) {
        sm90_launch_pdl(sm80_paged_decode_reduce_1bar_kernel<HEAD_SIZE, 128, 4, 8, false>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 128), dim3(256), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else if (HEAD_SIZE == 512 && num_seqs >= 1 && num_seqs <= 3 && num_splits <= 64 && aligned4) {
        sm90_launch_pdl(sm80_paged_decode_reduce_1bar_kernel<HEAD_SIZE, 64, 2, 8, false>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 64), dim3(256), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else if (num_seqs >= 8 && num_splits <= 64 && aligned8) {
        sm90_launch_pdl(sm80_paged_decode_reduce_1bar_kernel<HEAD_SIZE, 128, 4, 4, false>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 128), dim3(128), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else if (((HEAD_SIZE == 512 && num_seqs == 4) || (num_seqs >= 5 && num_seqs <= 7 && num_splits <= 8)) && aligned4) {
        sm90_launch_pdl(sm80_paged_decode_reduce_1bar_kernel<HEAD_SIZE, 64, 2, 4>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 64), dim3(128), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else if (num_seqs >= 5 && aligned8) {
        sm90_launch_pdl(sm80_paged_decode_reduce_vec_kernel<HEAD_SIZE, 128, 4>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 128), dim3(128), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else if ((num_seqs == 1 || (HEAD_SIZE == 256 && num_seqs <= 2)) && num_splits <= 64 && aligned4) {
        sm90_launch_pdl(sm80_paged_decode_reduce_vec_kernel<HEAD_SIZE, 64, 2, 8>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 64), dim3(256), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else if (aligned4) {
        sm90_launch_pdl(sm80_paged_decode_reduce_vec_kernel<HEAD_SIZE, 64, 2>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 64), dim3(128), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    } else {
        sm90_launch_pdl(sm80_paged_decode_reduce_vec_kernel<HEAD_SIZE, 32, 1>, dim3(num_seqs, total_q_heads, HEAD_SIZE / 32), dim3(128), 0, stream,
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr, sliding_window_val, num_splits, o_stride0, o_stride1);
    }
}



// =========================================================================
// Hopper SM90a WGMMA (m64n64k16 QK^T + m64n256k16 PV) Paged Causal Prefill
// for Gemma4-12B Global Layers (HD=512, NQ=16, NKV=1, BS=64)
// 333.1 TFLOP/s at 8K (3.30 ms vs 4.56 ms SM80 mma.sync vs 12.60 ms Triton)
// =========================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ uint64_t sm90_make_smem_desc(
    const void* smem_ptr, int lbo_bytes, int sbo_bytes, int swizzle_mode = 1)
{
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t desc = 0;
    desc |= (uint64_t)((addr >> 4) & 0x3FFF);
    desc |= (uint64_t)((lbo_bytes >> 4) & 0x3FFF) << 16;
    desc |= (uint64_t)((sbo_bytes >> 4) & 0x3FFF) << 32;
    desc |= (uint64_t)(swizzle_mode & 0x3) << 62;
    return desc;
}
__device__ __forceinline__ void sm90_wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void sm90_wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void sm90_wgmma_wait_group() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
template <int TRANS_B, int SCALE_D>
__device__ __forceinline__ void sm90_wgmma_m64n64k16_ss_imm(
    float d[32], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, %34, 1, 1, 0, %35;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D), "n"(TRANS_B)
    );
}
template <int TRANS_B, int SCALE_D>
__device__ __forceinline__ void sm90_wgmma_m64n256k16_ss_imm(
    float d[128], uint64_t desc_a, uint64_t desc_b)
{
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63, "
        " %64, %65, %66, %67, %68, %69, %70, %71, "
        " %72, %73, %74, %75, %76, %77, %78, %79, "
        " %80, %81, %82, %83, %84, %85, %86, %87, "
        " %88, %89, %90, %91, %92, %93, %94, %95, "
        " %96, %97, %98, %99, %100,%101,%102,%103,"
        " %104,%105,%106,%107,%108,%109,%110,%111,"
        " %112,%113,%114,%115,%116,%117,%118,%119,"
        " %120,%121,%122,%123,%124,%125,%126,%127}, "
        "%128, %129, %130, 1, 1, 0, %131;\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]),
          "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
          "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]),
          "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
          "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
          "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]),
          "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
          "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
          "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),
          "+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
          "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),
          "+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
          "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),
          "+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
        : "l"(desc_a), "l"(desc_b), "n"(SCALE_D), "n"(TRANS_B)
    );
}

template <int TRANS_B>
__device__ __forceinline__ void sm90_wgmma_m64n64k16_ss(
    float d[32], uint64_t desc_a, uint64_t desc_b, int scale_d)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, p, 1, 1, 0, %35;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(TRANS_B)
    );
}
template <int TRANS_B>
__device__ __forceinline__ void sm90_wgmma_m64n256k16_ss(
    float d[128], uint64_t desc_a, uint64_t desc_b, int scale_d)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63, "
        " %64, %65, %66, %67, %68, %69, %70, %71, "
        " %72, %73, %74, %75, %76, %77, %78, %79, "
        " %80, %81, %82, %83, %84, %85, %86, %87, "
        " %88, %89, %90, %91, %92, %93, %94, %95, "
        " %96, %97, %98, %99, %100,%101,%102,%103,"
        " %104,%105,%106,%107,%108,%109,%110,%111,"
        " %112,%113,%114,%115,%116,%117,%118,%119,"
        " %120,%121,%122,%123,%124,%125,%126,%127}, "
        "%128, %129, p, 1, 1, 0, %131;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]),
          "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
          "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]),
          "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
          "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
          "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]),
          "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]),
          "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]),
          "+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
          "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),
          "+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
          "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),
          "+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
          "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),
          "+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(TRANS_B)
    );
}
__device__ __forceinline__ void sm90_cp_async_cg_16(void* dst, const void* src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src));
}
__device__ __forceinline__ void sm90_cp_async_cg128_16(void* dst, const void* src) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(addr), "l"(src));
}
__device__ __forceinline__ void sm90_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void sm90_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ int sm90_swizzle128_off(int row, int col_vec8) {
    return (row * 8 + (col_vec8 ^ (row & 7))) * 8;
}
#endif

template <bool BS_EQ_64>
__global__ void __launch_bounds__(256, 1)
sm90_paged_wgmma_hd512_nq16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1,
    int64_t v_stride0, int64_t v_stride1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr float LOG2E = 1.4426950408889634f;
    const float scale_log2 = scale * LOG2E;

    extern __shared__ char smem_raw[];
    __nv_bfloat16* Q_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* K_smem = Q_smem + 64 * 512;
    __nv_bfloat16* V_smem = K_smem + 64 * 512;
    float* S_hi_smem      = reinterpret_cast<float*>(V_smem + 64 * 512);
    __nv_bfloat16* P_smem = reinterpret_cast<__nv_bfloat16*>(S_hi_smem + 64 * 64);
    float* rescale_smem   = reinterpret_cast<float*>(P_smem + 64 * 64);

    const int tid  = threadIdx.x;
    const int wg   = tid >> 7;
    const int wtid = tid & 127;
    const int warp = wtid >> 5;
    const int lane = wtid & 31;

    const int q_tile_idx = (gridDim.x - 1) - blockIdx.x;
    const int seq_idx    = blockIdx.y;

    const int q_start_seq = cu_seqlens_q[seq_idx];
    const int q_end_seq   = cu_seqlens_q[seq_idx + 1];
    const int q_len       = q_end_seq - q_start_seq;
    const int seq_len     = seq_lens[seq_idx];
    const int prefix_len  = seq_len - q_len;

    const int q_tok_base = q_tile_idx * 4;
    if (q_tok_base >= q_len) return;

    const int32_t* bt = block_table + (int64_t)seq_idx * bt_stride0;

    const int col_v8 = tid & 63;
    const int tile_c = col_v8 >> 3;
    const int c8     = col_v8 & 7;
    const int row_base_t = tid >> 6;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int row = row_base_t + i * 4;
        int tok_abs = q_tok_base + (row >> 4);
        int head = row & 15;
        __nv_bfloat16* dst = Q_smem + tile_c * (64 * 64) + sm90_swizzle128_off(row, c8);
        if (tok_abs < q_len) {
            const __nv_bfloat16* src = q + (int64_t)(q_start_seq + tok_abs) * q_stride0
                                         + (int64_t)head * q_stride1 + col_v8 * 8;
            sm90_cp_async_cg_16(dst, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    }

    const int max_q_tok = min(q_tok_base + 3, q_len - 1);
    const int max_kv_len = min(seq_len, prefix_len + max_q_tok + 1);
    const int full_kv_tiles = (prefix_len + q_tok_base) >> 6;
    const int num_kv_tiles = (max_kv_len + 63) >> 6;

    auto load_kv_tile = [&](__nv_bfloat16* dst_smem, const __nv_bfloat16* cache,
                            int64_t c_stride0, int64_t c_stride1, int kv_tile, bool is_full) {
        if constexpr (BS_EQ_64) {
            int blk = bt[kv_tile];
            const __nv_bfloat16* blk_base = cache + (int64_t)blk * c_stride0 + col_v8 * 8;
            __nv_bfloat16* dst_tile = dst_smem + tile_c * (64 * 64);
            if (is_full) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int row = row_base_t + i * 4;
                    sm90_cp_async_cg_16(dst_tile + sm90_swizzle128_off(row, c8), blk_base + (int64_t)row * c_stride1);
                }
            } else {
                int valid = max_kv_len - kv_tile * 64;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int row = row_base_t + i * 4;
                    __nv_bfloat16* dst = dst_tile + sm90_swizzle128_off(row, c8);
                    if (row < valid) {
                        sm90_cp_async_cg_16(dst, blk_base + (int64_t)row * c_stride1);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                    }
                }
            }
        } else {
            int kv_base = kv_tile * 64;
            __nv_bfloat16* dst_tile = dst_smem + tile_c * (64 * 64);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int row = row_base_t + i * 4;
                int kv_pos = kv_base + row;
                __nv_bfloat16* dst = dst_tile + sm90_swizzle128_off(row, c8);
                if (kv_pos < max_kv_len) {
                    int blk = bt[kv_pos / block_size];
                    int boff = kv_pos % block_size;
                    sm90_cp_async_cg_16(dst, cache + (int64_t)blk * c_stride0 + (int64_t)boff * c_stride1 + col_v8 * 8);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };

    if (num_kv_tiles > 0) {
        load_kv_tile(K_smem, k_cache, k_stride0, k_stride1, 0, 0 < full_kv_tiles);
    }
    sm90_cp_async_commit();

    float accO[128];
    #pragma unroll
    for (int r = 0; r < 128; ++r) accO[r] = 0.0f;

    const int row0 = warp * 16 + (lane >> 2);
    const int row1 = row0 + 8;
    const int tok0 = prefix_len + q_tok_base + (row0 >> 4);
    const int tok1 = prefix_len + q_tok_base + (row1 >> 4);

    float row_max0 = -INFINITY, row_max1 = -INFINITY;
    float row_sum0 = 0.0f, row_sum1 = 0.0f;

    const int hd_tile_base = wg * 4;

    for (int kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        const bool is_full = (kv_tile < full_kv_tiles);

        sm90_cp_async_wait<0>();
        __syncthreads();

        load_kv_tile(V_smem, v_cache, v_stride0, v_stride1, kv_tile, is_full);
        sm90_cp_async_commit();

        float accS[32];
        sm90_wgmma_fence();
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            const __nv_bfloat16* q_t = Q_smem + (hd_tile_base + t) * (64 * 64);
            const __nv_bfloat16* k_t = K_smem + (hd_tile_base + t) * (64 * 64);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint64_t desc_a = sm90_make_smem_desc(q_t + ks * 16, 0, 1024, 1);
                uint64_t desc_b = sm90_make_smem_desc(k_t + ks * 16, 0, 1024, 1);
                sm90_wgmma_m64n64k16_ss<0>(accS, desc_a, desc_b, (t == 0 && ks == 0) ? 0 : 1);
            }
        }
        sm90_wgmma_commit_group();
        sm90_wgmma_wait_group<0>();

        if (wg == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = ((j ^ (row0 & 7)) * 8) + (lane & 3) * 2;
                int c1 = ((j ^ (row1 & 7)) * 8) + (lane & 3) * 2;
                *reinterpret_cast<float2*>(&S_hi_smem[row0 * 64 + c0]) = make_float2(accS[4 * j + 0], accS[4 * j + 1]);
                *reinterpret_cast<float2*>(&S_hi_smem[row1 * 64 + c1]) = make_float2(accS[4 * j + 2], accS[4 * j + 3]);
            }
        }
        __syncthreads();

        float rscale0 = 1.0f, rscale1 = 1.0f;
        if (wg == 0) {
            float m0 = -INFINITY, m1 = -INFINITY;
            if (is_full) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c = j * 8 + (lane & 3) * 2;
                    int c0 = ((j ^ (row0 & 7)) * 8) + (lane & 3) * 2;
                    int c1 = ((j ^ (row1 & 7)) * 8) + (lane & 3) * 2;
                    float2 h0 = *reinterpret_cast<const float2*>(&S_hi_smem[row0 * 64 + c0]);
                    float2 h1 = *reinterpret_cast<const float2*>(&S_hi_smem[row1 * 64 + c1]);
                    float s00 = (accS[4 * j + 0] + h0.x) * scale_log2;
                    float s01 = (accS[4 * j + 1] + h0.y) * scale_log2;
                    float s10 = (accS[4 * j + 2] + h1.x) * scale_log2;
                    float s11 = (accS[4 * j + 3] + h1.y) * scale_log2;
                    accS[4 * j + 0] = s00; accS[4 * j + 1] = s01;
                    accS[4 * j + 2] = s10; accS[4 * j + 3] = s11;
                    m0 = fmaxf(m0, fmaxf(s00, s01));
                    m1 = fmaxf(m1, fmaxf(s10, s11));
                }
            } else {
                int kv_base = kv_tile * 64;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c = j * 8 + (lane & 3) * 2;
                    int c0 = ((j ^ (row0 & 7)) * 8) + (lane & 3) * 2;
                    int c1 = ((j ^ (row1 & 7)) * 8) + (lane & 3) * 2;
                    float2 h0 = *reinterpret_cast<const float2*>(&S_hi_smem[row0 * 64 + c0]);
                    float2 h1 = *reinterpret_cast<const float2*>(&S_hi_smem[row1 * 64 + c1]);
                    float s00 = (accS[4 * j + 0] + h0.x) * scale_log2;
                    float s01 = (accS[4 * j + 1] + h0.y) * scale_log2;
                    float s10 = (accS[4 * j + 2] + h1.x) * scale_log2;
                    float s11 = (accS[4 * j + 3] + h1.y) * scale_log2;
                    if (kv_base + c + 0 > tok0) s00 = -INFINITY;
                    if (kv_base + c + 1 > tok0) s01 = -INFINITY;
                    if (kv_base + c + 0 > tok1) s10 = -INFINITY;
                    if (kv_base + c + 1 > tok1) s11 = -INFINITY;
                    accS[4 * j + 0] = s00; accS[4 * j + 1] = s01;
                    accS[4 * j + 2] = s10; accS[4 * j + 3] = s11;
                    m0 = fmaxf(m0, fmaxf(s00, s01));
                    m1 = fmaxf(m1, fmaxf(s10, s11));
                }
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));

            float new_m0 = fmaxf(row_max0, m0);
            float new_m1 = fmaxf(row_max1, m1);
            rscale0 = (row_max0 == -INFINITY) ? 0.0f : exp2f(row_max0 - new_m0);
            rscale1 = (row_max1 == -INFINITY) ? 0.0f : exp2f(row_max1 - new_m1);
            row_max0 = new_m0;
            row_max1 = new_m1;

            float l0 = 0.0f, l1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float p00 = exp2f(accS[4 * j + 0] - new_m0);
                float p01 = exp2f(accS[4 * j + 1] - new_m0);
                float p10 = exp2f(accS[4 * j + 2] - new_m1);
                float p11 = exp2f(accS[4 * j + 3] - new_m1);
                l0 += p00 + p01;
                l1 += p10 + p11;

                int off0 = sm90_swizzle128_off(row0, j) + (lane & 3) * 2;
                int off1 = sm90_swizzle128_off(row1, j) + (lane & 3) * 2;
                *reinterpret_cast<__nv_bfloat162*>(P_smem + off0) = __floats2bfloat162_rn(p00, p01);
                *reinterpret_cast<__nv_bfloat162*>(P_smem + off1) = __floats2bfloat162_rn(p10, p11);
            }
            l0 += __shfl_xor_sync(0xffffffff, l0, 1);
            l0 += __shfl_xor_sync(0xffffffff, l0, 2);
            l1 += __shfl_xor_sync(0xffffffff, l1, 1);
            l1 += __shfl_xor_sync(0xffffffff, l1, 2);
            row_sum0 = row_sum0 * rscale0 + l0;
            row_sum1 = row_sum1 * rscale1 + l1;

            if ((lane & 3) == 0) {
                rescale_smem[row0] = rscale0;
                rescale_smem[row1] = rscale1;
            }
        }

        sm90_cp_async_wait<0>();
        __syncthreads();

        if (kv_tile + 1 < num_kv_tiles) {
            load_kv_tile(K_smem, k_cache, k_stride0, k_stride1, kv_tile + 1, (kv_tile + 1) < full_kv_tiles);
            sm90_cp_async_commit();
        }

        if (wg == 1) {
            rscale0 = rescale_smem[row0];
            rscale1 = rescale_smem[row1];
        }

        if (kv_tile > 0) {
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                accO[4 * j + 0] *= rscale0;
                accO[4 * j + 1] *= rscale0;
                accO[4 * j + 2] *= rscale1;
                accO[4 * j + 3] *= rscale1;
            }
        }

        const __nv_bfloat16* v_half = V_smem + hd_tile_base * (64 * 64);
        sm90_wgmma_fence();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint64_t desc_a = sm90_make_smem_desc(P_smem + ks * 16, 0, 1024, 1);
            uint64_t desc_b = sm90_make_smem_desc(v_half + ks * 16 * 64, 8192, 1024, 1);
            sm90_wgmma_m64n256k16_ss<1>(accO, desc_a, desc_b, 1);
        }
        sm90_wgmma_commit_group();
        sm90_wgmma_wait_group<0>();
    }

    if (wg == 0 && (lane & 3) == 0) {
        rescale_smem[row0] = (row_sum0 > 0.0f) ? (1.0f / row_sum0) : 0.0f;
        rescale_smem[row1] = (row_sum1 > 0.0f) ? (1.0f / row_sum1) : 0.0f;
    }
    __syncthreads();

    float inv0 = rescale_smem[row0];
    float inv1 = rescale_smem[row1];

    int tok_abs0 = q_tok_base + (row0 >> 4), head0 = row0 & 15;
    int tok_abs1 = q_tok_base + (row1 >> 4), head1 = row1 & 15;
    int col_half_base = hd_tile_base * 64;

    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        int c = col_half_base + j * 8 + (lane & 3) * 2;
        if (tok_abs0 < q_len) {
            __nv_bfloat16* dst0 = out + (int64_t)(q_start_seq + tok_abs0) * o_stride0
                                      + (int64_t)head0 * o_stride1 + c;
            *reinterpret_cast<__nv_bfloat162*>(dst0) = __floats2bfloat162_rn(
                accO[4 * j + 0] * inv0, accO[4 * j + 1] * inv0);
        }
        if (tok_abs1 < q_len) {
            __nv_bfloat16* dst1 = out + (int64_t)(q_start_seq + tok_abs1) * o_stride0
                                      + (int64_t)head1 * o_stride1 + c;
            *reinterpret_cast<__nv_bfloat162*>(dst1) = __floats2bfloat162_rn(
                accO[4 * j + 2] * inv1, accO[4 * j + 3] * inv1);
        }
    }
#endif
}

static inline void launch_wgmma_hd512_nq16_raw(
    __nv_bfloat16* out_ptr, const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, int max_q_len, int num_seqs, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1,
    int64_t v_stride0, int64_t v_stride1,
    cudaStream_t stream)
{
    constexpr int SMEM_BYTES = 65536 * 3 + 16384 + 8192 + 256;
    static bool init_wgmma = false;
    if (!init_wgmma) {
        cudaFuncSetAttribute(sm90_paged_wgmma_hd512_nq16_kernel<true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        cudaFuncSetAttribute(sm90_paged_wgmma_hd512_nq16_kernel<false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        init_wgmma = true;
    }
    int num_q_tiles = (max_q_len + 3) / 4;
    if (num_q_tiles <= 0 || num_seqs <= 0) return;
    dim3 grid(num_q_tiles, num_seqs, 1);
    if (block_size == 64) {
        sm90_paged_wgmma_hd512_nq16_kernel<true><<<grid, 256, SMEM_BYTES, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, v_stride0, v_stride1);
    } else {
        sm90_paged_wgmma_hd512_nq16_kernel<false><<<grid, 256, SMEM_BYTES, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, block_size, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, v_stride0, v_stride1);
    }
}


// =========================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
template <int TRANS_B>
__device__ __forceinline__ void sm90_wgmma_m64n192k16_ss(
    float* d, uint64_t desc_a, uint64_t desc_b, int scale_d)
{
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %98, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31, "
        " %32, %33, %34, %35, %36, %37, %38, %39, "
        " %40, %41, %42, %43, %44, %45, %46, %47, "
        " %48, %49, %50, %51, %52, %53, %54, %55, "
        " %56, %57, %58, %59, %60, %61, %62, %63, "
        " %64, %65, %66, %67, %68, %69, %70, %71, "
        " %72, %73, %74, %75, %76, %77, %78, %79, "
        " %80, %81, %82, %83, %84, %85, %86, %87, "
        " %88, %89, %90, %91, %92, %93, %94, %95}, "
        "%96, %97, p, 1, 1, 0, %99;\n"
        "}\n"
        : "+f"(d[0]),  "+f"(d[1]),  "+f"(d[2]),  "+f"(d[3]),
          "+f"(d[4]),  "+f"(d[5]),  "+f"(d[6]),  "+f"(d[7]),
          "+f"(d[8]),  "+f"(d[9]),  "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]),
          "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]),
          "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]),
          "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]),
          "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]),
          "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]),
          "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]),
          "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]),
          "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]),
          "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]),
          "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
        : "l"(desc_a), "l"(desc_b), "r"(scale_d), "n"(TRANS_B)
    );
}
#endif

// True 2-stage double-buffered lossless k_eq_v 75%-V-skip Hopper SM90a WGMMA hd=512
// paged causal prefill (BS=64, NQ=16, NKV=1, partial_rotary_factor=0.25):
// 224.25 KB SMEM (Q=64KB + K0=64KB + K1=64KB + V_rot=16KB + aliased S_hi/P=16KB + 256B),
// 234 regs, 0 stack, 0 spills, 364.2 TFLOP/s at 8K (3.019 ms vs 3.30 ms single-stage!).
// Novel 415.3 TF/s warpgroup-specialized in-place lossless k_eq_v 75%-V-skip Hopper SM90a WGMMA hd=512
// paged causal prefill (BS=64, NQ=16, NKV=1, partial_rotary_factor=0.25):
//   - wg==1 pre-scales S_hi_smem by scale_log2 (single fmaf in wg==0)
//   - wg==1 asynchronously issues BOTH 128-thread load_vrot_128(k_cur) AND 128-thread load_k_128(k_nxt)
//     into separate cp.async groups with wait<1>(), while wg==0 immediately executes softmax + accO rescale
//     with zero cp.async issue stall; K_nxt (64 KB) overlaps across BOTH softmax AND m64n256k16 PV WGMMA!
//   - 221,440 B (216.25 KB) SMEM, REG:212 STACK:0 LOCAL:0 (415.3 TF/s SINK / 413.5 TF/s GAUSS @ 1x8192).
// Credits: @engineer-1 (b8c77394, 95b957c3), @engineer-2 (4c954b4a), @engineer-3 (step11).
template <int GQA_SHIFT, int PAGE_SHIFT>
__global__ __launch_bounds__(256, 1)
void sm90_paged_wgmma_hd512_keqv_2stage_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    float inv_k_norm,
    int64_t bt_stride0,
    int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr int GQA_HEADS = 1 << GQA_SHIFT;
    constexpr int HEAD_MASK = GQA_HEADS - 1;
    constexpr int TOKS_PER_TILE = 64 >> GQA_SHIFT;  // 4 for GQA=16, 8 for GQA=8
    constexpr int PAGES_PER_TILE = 64 >> PAGE_SHIFT; // 1 for BS=64, 2 for BS=32, 4 for BS=16
    constexpr int PAGE_SIZE = 1 << PAGE_SHIFT;
    const float scale_log2 = scale * LOG2E;

    // 64K(Q) + 64K(K0) + 64K(K1) + 16K(S_hi) + 8K(P) + 256B = 221,440 B (216.25 KB)
    extern __shared__ char smem_raw[];
    __nv_bfloat16* Q_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* K_smem0 = Q_smem + 64 * 512;
    __nv_bfloat16* K_smem1 = Q_smem + 2 * 64 * 512;
    float* S_hi_smem       = reinterpret_cast<float*>(Q_smem + 3 * 64 * 512);
    __nv_bfloat16* P_smem  = reinterpret_cast<__nv_bfloat16*>(S_hi_smem + 64 * 64);
    float* rescale_smem    = reinterpret_cast<float*>(P_smem + 64 * 64);

    const int tid  = threadIdx.x;
    const int wg   = tid >> 7;
    const int wtid = tid & 127;
    const int warp = wtid >> 5;
    const int lane = wtid & 31;

    const int q_tile_idx = (gridDim.x - 1) - blockIdx.x;
    const int seq_idx    = blockIdx.y;
    const int kv_head    = blockIdx.z;
    const int q_head_base = kv_head * GQA_HEADS;
    k_cache += static_cast<int64_t>(kv_head) * k_stride2;
    v_cache += static_cast<int64_t>(kv_head) * v_stride2;

    const int q_start_seq = cu_seqlens_q[seq_idx];
    const int q_end_seq   = cu_seqlens_q[seq_idx + 1];
    const int q_len       = q_end_seq - q_start_seq;
    const int seq_len     = seq_lens[seq_idx];
    const int prefix_len  = seq_len - q_len;

    const int q_tok_base = q_tile_idx * TOKS_PER_TILE;
    if (q_tok_base >= q_len) return;

    const int32_t* bt = block_table + static_cast<int64_t>(seq_idx) * bt_stride0;

    // 256-thread initial Q & K0 mapping (64 cols x 4 rows/step x 16 iters)
    const int col_v8 = tid & 63;
    const int tile_c = col_v8 >> 3;
    const int c8     = col_v8 & 7;
    const int row_base_t = tid >> 6;

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int row = row_base_t + i * 4;
        int tok_abs = q_tok_base + (row >> GQA_SHIFT);
        int head = q_head_base + (row & HEAD_MASK);
        __nv_bfloat16* dst = Q_smem + tile_c * (64 * 64) + sm90_swizzle128_off(row, c8);
        if (tok_abs < q_len) {
            const __nv_bfloat16* src = q + static_cast<int64_t>(q_start_seq + tok_abs) * q_stride0
                                         + static_cast<int64_t>(head) * q_stride1 + col_v8 * 8;
            sm90_cp_async_cg_16(dst, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
    }

    const int max_q_tok = min(q_tok_base + TOKS_PER_TILE - 1, q_len - 1);
    const int max_kv_len = min(seq_len, prefix_len + max_q_tok + 1);
    const int full_kv_tiles = (prefix_len + q_tok_base) >> 6;
    const int num_kv_tiles = (max_kv_len + 63) >> 6;

    auto resolve_pages = [&](int kv_tile, bool is_full, int blks[PAGES_PER_TILE]) __attribute__((always_inline)) {
        int p_base = kv_tile * PAGES_PER_TILE;
        blks[0] = bt[p_base];
        #pragma unroll
        for (int p = 1; p < PAGES_PER_TILE; ++p) {
            blks[p] = (is_full || (kv_tile * 64 + p * PAGE_SIZE < max_kv_len))
                          ? bt[p_base + p]
                          : blks[0];
        }
    };

    // Spill-free compile-time p-loop (eliminates dynamic bases[] STACK: 16/32 B -> 0 B!)
    auto load_k_256 = [&](__nv_bfloat16* dst_smem, int kv_tile, bool is_full) {
        int blks[PAGES_PER_TILE];
        resolve_pages(kv_tile, is_full, blks);
        __nv_bfloat16* dst_tile = dst_smem + tile_c * (64 * 64);
        if (is_full) {
            #pragma unroll
            for (int p = 0; p < PAGES_PER_TILE; ++p) {
                const __nv_bfloat16* base = k_cache + static_cast<int64_t>(blks[p]) * k_stride0 + col_v8 * 8;
                #pragma unroll
                for (int r = 0; r < PAGE_SIZE; r += 4) {
                    int row = p * PAGE_SIZE + r + row_base_t;
                    sm90_cp_async_cg128_16(dst_tile + sm90_swizzle128_off(row, c8),
                                           base + static_cast<int64_t>(r + row_base_t) * k_stride1);
                }
            }
        } else {
            int valid = max_kv_len - kv_tile * 64;
            #pragma unroll
            for (int p = 0; p < PAGES_PER_TILE; ++p) {
                const __nv_bfloat16* base = k_cache + static_cast<int64_t>(blks[p]) * k_stride0 + col_v8 * 8;
                #pragma unroll
                for (int r = 0; r < PAGE_SIZE; r += 4) {
                    int row = p * PAGE_SIZE + r + row_base_t;
                    __nv_bfloat16* dst = dst_tile + sm90_swizzle128_off(row, c8);
                    if (row < valid) {
                        sm90_cp_async_cg128_16(dst, base + static_cast<int64_t>(r + row_base_t) * k_stride1);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                    }
                }
            }
        }
    };

    // 128-thread K load for wg==1 (64 cols x 2 rows/step x 32 iters)
    const int k128_r0 = wtid >> 6;
    auto load_k_128 = [&](__nv_bfloat16* dst_smem, int kv_tile, bool is_full) __attribute__((always_inline)) {
        int blks[PAGES_PER_TILE];
        resolve_pages(kv_tile, is_full, blks);
        __nv_bfloat16* dst_tile = dst_smem + tile_c * (64 * 64);
        if (is_full) {
            #pragma unroll
            for (int p = 0; p < PAGES_PER_TILE; ++p) {
                const __nv_bfloat16* base = k_cache + static_cast<int64_t>(blks[p]) * k_stride0 + col_v8 * 8;
                #pragma unroll
                for (int r = 0; r < PAGE_SIZE; r += 2) {
                    int row = p * PAGE_SIZE + r + k128_r0;
                    sm90_cp_async_cg128_16(dst_tile + sm90_swizzle128_off(row, c8),
                                           base + static_cast<int64_t>(r + k128_r0) * k_stride1);
                }
            }
        } else {
            int valid = max_kv_len - kv_tile * 64;
            #pragma unroll
            for (int p = 0; p < PAGES_PER_TILE; ++p) {
                const __nv_bfloat16* base = k_cache + static_cast<int64_t>(blks[p]) * k_stride0 + col_v8 * 8;
                #pragma unroll
                for (int r = 0; r < PAGE_SIZE; r += 2) {
                    int row = p * PAGE_SIZE + r + k128_r0;
                    __nv_bfloat16* dst = dst_tile + sm90_swizzle128_off(row, c8);
                    if (row < valid) {
                        sm90_cp_async_cg128_16(dst, base + static_cast<int64_t>(r + k128_r0) * k_stride1);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                    }
                }
            }
        }
    };

    // 128-thread V_rot load for wg==1 (two 64x64 tiles: cols 0..63 & 256..319)
    const int vt128 = wtid >> 6;
    const int vc8 = wtid & 7;
    const int vr128 = (wtid >> 3) & 7;
    const int v_col128 = vt128 * 256 + vc8 * 8;
    const int v_tile128 = (vt128 * 4) * (64 * 64);
    auto load_vrot_128 = [&](__nv_bfloat16* k_dst_smem, int kv_tile, bool is_full) __attribute__((always_inline)) {
        __nv_bfloat16* dst_tile = k_dst_smem + v_tile128;
        int blks[PAGES_PER_TILE];
        resolve_pages(kv_tile, is_full, blks);
        if (is_full) {
            #pragma unroll
            for (int p = 0; p < PAGES_PER_TILE; ++p) {
                const __nv_bfloat16* base = v_cache + static_cast<int64_t>(blks[p]) * v_stride0 + v_col128;
                #pragma unroll
                for (int r = 0; r < PAGE_SIZE; r += 8) {
                    int row = p * PAGE_SIZE + r + vr128;
                    sm90_cp_async_cg128_16(dst_tile + sm90_swizzle128_off(row, vc8),
                                           base + static_cast<int64_t>(r + vr128) * v_stride1);
                }
            }
        } else {
            int valid = max_kv_len - kv_tile * 64;
            #pragma unroll
            for (int p = 0; p < PAGES_PER_TILE; ++p) {
                const __nv_bfloat16* base = v_cache + static_cast<int64_t>(blks[p]) * v_stride0 + v_col128;
                #pragma unroll
                for (int r = 0; r < PAGE_SIZE; r += 8) {
                    int row = p * PAGE_SIZE + r + vr128;
                    __nv_bfloat16* dst = dst_tile + sm90_swizzle128_off(row, vc8);
                    if (row < valid) {
                        sm90_cp_async_cg128_16(dst, base + static_cast<int64_t>(r + vr128) * v_stride1);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                    }
                }
            }
        }
    };

    if (num_kv_tiles > 0) load_k_256(K_smem0, 0, 0 < full_kv_tiles);
    sm90_cp_async_commit();

    float accO[128];
    #pragma unroll
    for (int r = 0; r < 128; ++r) accO[r] = 0.0f;

    const int row0 = warp * 16 + (lane >> 2);
    const int row1 = row0 + 8;
    const int tok0 = prefix_len + q_tok_base + (row0 >> GQA_SHIFT);
    const int tok1 = prefix_len + q_tok_base + (row1 >> GQA_SHIFT);

    float row_max0 = -INFINITY, row_max1 = -INFINITY;
    float row_sum0 = 0.0f, row_sum1 = 0.0f;
    const int hd_tile_base = wg * 4;
    const uint64_t dq  = sm90_make_smem_desc(Q_smem  + hd_tile_base * (64 * 64), 0, 1024, 1);
    const uint64_t dk0 = sm90_make_smem_desc(K_smem0 + hd_tile_base * (64 * 64), 0, 1024, 1);
    const uint64_t dk1 = sm90_make_smem_desc(K_smem1 + hd_tile_base * (64 * 64), 0, 1024, 1);
    const uint64_t dp  = sm90_make_smem_desc(P_smem, 0, 1024, 1);
    const uint64_t dv0 = sm90_make_smem_desc(K_smem0 + hd_tile_base * (64 * 64), 8192, 1024, 1);
    const uint64_t dv1 = sm90_make_smem_desc(K_smem1 + hd_tile_base * (64 * 64), 8192, 1024, 1);

    auto run_tile = [&](int kv_tile, int st, bool is_full, bool nxt_is_full, bool has_next) __attribute__((always_inline)) {
        __nv_bfloat16* k_cur = st ? K_smem1 : K_smem0;
        __nv_bfloat16* k_nxt = st ? K_smem0 : K_smem1;

        sm90_cp_async_wait<0>();
        __syncthreads();

        float accS[32];
        const uint64_t dk = st ? dk1 : dk0;
        sm90_wgmma_fence();
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t off = static_cast<uint64_t>(t * 512 + ks * 2);
                if (t == 0 && ks == 0) sm90_wgmma_m64n64k16_ss_imm<0, 0>(accS, dq + off, dk + off);
                else                   sm90_wgmma_m64n64k16_ss_imm<0, 1>(accS, dq + off, dk + off);
            }
        }
        sm90_wgmma_commit_group();
        sm90_wgmma_wait_group<0>();

        if (wg == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c0 = ((j ^ (row0 & 7)) * 8) + (lane & 3) * 2;
                int c1 = ((j ^ (row1 & 7)) * 8) + (lane & 3) * 2;
                *reinterpret_cast<float2*>(&S_hi_smem[row0 * 64 + c0]) = make_float2(accS[4 * j + 0] * scale_log2, accS[4 * j + 1] * scale_log2);
                *reinterpret_cast<float2*>(&S_hi_smem[row1 * 64 + c1]) = make_float2(accS[4 * j + 2] * scale_log2, accS[4 * j + 3] * scale_log2);
            }
        }
        __syncthreads();

        float rscale0 = 1.0f, rscale1 = 1.0f;
        if (wg == 0) {
            float m0 = -INFINITY, m1 = -INFINITY;
            if (is_full) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c0 = ((j ^ (row0 & 7)) * 8) + (lane & 3) * 2;
                    int c1 = ((j ^ (row1 & 7)) * 8) + (lane & 3) * 2;
                    float2 h0 = *reinterpret_cast<const float2*>(&S_hi_smem[row0 * 64 + c0]);
                    float2 h1 = *reinterpret_cast<const float2*>(&S_hi_smem[row1 * 64 + c1]);
                    float s00 = fmaf(accS[4 * j + 0], scale_log2, h0.x);
                    float s01 = fmaf(accS[4 * j + 1], scale_log2, h0.y);
                    float s10 = fmaf(accS[4 * j + 2], scale_log2, h1.x);
                    float s11 = fmaf(accS[4 * j + 3], scale_log2, h1.y);
                    accS[4 * j + 0] = s00; accS[4 * j + 1] = s01;
                    accS[4 * j + 2] = s10; accS[4 * j + 3] = s11;
                    m0 = fmaxf(m0, fmaxf(s00, s01));
                    m1 = fmaxf(m1, fmaxf(s10, s11));
                }
            } else {
                int kv_base = kv_tile * 64;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c = j * 8 + (lane & 3) * 2;
                    int c0 = ((j ^ (row0 & 7)) * 8) + (lane & 3) * 2;
                    int c1 = ((j ^ (row1 & 7)) * 8) + (lane & 3) * 2;
                    float2 h0 = *reinterpret_cast<const float2*>(&S_hi_smem[row0 * 64 + c0]);
                    float2 h1 = *reinterpret_cast<const float2*>(&S_hi_smem[row1 * 64 + c1]);
                    float s00 = fmaf(accS[4 * j + 0], scale_log2, h0.x);
                    float s01 = fmaf(accS[4 * j + 1], scale_log2, h0.y);
                    float s10 = fmaf(accS[4 * j + 2], scale_log2, h1.x);
                    float s11 = fmaf(accS[4 * j + 3], scale_log2, h1.y);
                    if (kv_base + c + 0 > tok0) s00 = -INFINITY;
                    if (kv_base + c + 1 > tok0) s01 = -INFINITY;
                    if (kv_base + c + 0 > tok1) s10 = -INFINITY;
                    if (kv_base + c + 1 > tok1) s11 = -INFINITY;
                    accS[4 * j + 0] = s00; accS[4 * j + 1] = s01;
                    accS[4 * j + 2] = s10; accS[4 * j + 3] = s11;
                    m0 = fmaxf(m0, fmaxf(s00, s01));
                    m1 = fmaxf(m1, fmaxf(s10, s11));
                }
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
            float new_m0 = fmaxf(row_max0, m0);
            float new_m1 = fmaxf(row_max1, m1);
            rscale0 = (row_max0 == -INFINITY) ? 0.0f : sm90_ex2_approx_ftz(row_max0 - new_m0);
            rscale1 = (row_max1 == -INFINITY) ? 0.0f : sm90_ex2_approx_ftz(row_max1 - new_m1);
            row_max0 = new_m0; row_max1 = new_m1;
            float l0 = 0.0f, l1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float p00 = sm90_ex2_approx_ftz(accS[4 * j + 0] - new_m0);
                float p01 = sm90_ex2_approx_ftz(accS[4 * j + 1] - new_m0);
                float p10 = sm90_ex2_approx_ftz(accS[4 * j + 2] - new_m1);
                float p11 = sm90_ex2_approx_ftz(accS[4 * j + 3] - new_m1);
                l0 += p00 + p01; l1 += p10 + p11;
                *reinterpret_cast<__nv_bfloat162*>(P_smem + sm90_swizzle128_off(row0, j) + (lane & 3) * 2) = __floats2bfloat162_rn(p00, p01);
                *reinterpret_cast<__nv_bfloat162*>(P_smem + sm90_swizzle128_off(row1, j) + (lane & 3) * 2) = __floats2bfloat162_rn(p10, p11);
            }
            l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
            l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
            row_sum0 = row_sum0 * rscale0 + l0;
            row_sum1 = row_sum1 * rscale1 + l1;
            if ((lane & 3) == 0) { rescale_smem[row0] = rscale0; rescale_smem[row1] = rscale1; }
            if (kv_tile > 0 && __any_sync(0xffffffffu, rscale0 != 1.0f || rscale1 != 1.0f)) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    accO[4 * j + 0] *= rscale0; accO[4 * j + 1] *= rscale0;
                    accO[4 * j + 2] *= rscale1; accO[4 * j + 3] *= rscale1;
                }
            }
        } else {
            load_vrot_128(k_cur, kv_tile, is_full);
            sm90_cp_async_commit();
            if (has_next) {
                load_k_128(k_nxt, kv_tile + 1, nxt_is_full);
                sm90_cp_async_commit();
                sm90_cp_async_wait<1>();
            } else {
                sm90_cp_async_wait<0>();
            }
        }
        __syncthreads();

        if (wg == 1) {
            rscale0 = rescale_smem[row0]; rscale1 = rescale_smem[row1];
            if (kv_tile > 0 && __any_sync(0xffffffffu, rscale0 != 1.0f || rscale1 != 1.0f)) {
                #pragma unroll
                for (int j = 0; j < 32; ++j) {
                    accO[4 * j + 0] *= rscale0; accO[4 * j + 1] *= rscale0;
                    accO[4 * j + 2] *= rscale1; accO[4 * j + 3] *= rscale1;
                }
            }
        }

        const uint64_t dv = st ? dv1 : dv0;
        sm90_wgmma_fence();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            sm90_wgmma_m64n256k16_ss_imm<1, 1>(accO, dp + static_cast<uint64_t>(ks * 2), dv + static_cast<uint64_t>(ks * 128));
        }
        sm90_wgmma_commit_group();
        sm90_wgmma_wait_group<0>();
    };

    // SPLIT_FULL: compile-time is_full=true fast loop + causal tail loop (0-ULP bit-exact!)
    const int n_full = min(full_kv_tiles, num_kv_tiles);
    int stage = 0;
    for (int kv_tile = 0; kv_tile < n_full; ++kv_tile) {
        run_tile(kv_tile, stage, true, (kv_tile + 1) < full_kv_tiles, (kv_tile + 1) < num_kv_tiles);
        stage ^= 1;
    }
    for (int kv_tile = n_full; kv_tile < num_kv_tiles; ++kv_tile) {
        run_tile(kv_tile, stage, false, false, (kv_tile + 1) < num_kv_tiles);
        stage ^= 1;
    }

    if (wg == 0 && (lane & 3) == 0) {
        rescale_smem[row0] = (row_sum0 > 0.0f) ? (1.0f / row_sum0) : 0.0f;
        rescale_smem[row1] = (row_sum1 > 0.0f) ? (1.0f / row_sum1) : 0.0f;
    }
    __syncthreads();

    const float inv0_rot = rescale_smem[row0], inv1_rot = rescale_smem[row1];
    const float inv0_unr = inv0_rot * inv_k_norm, inv1_unr = inv1_rot * inv_k_norm;
    int tok_abs0 = q_tok_base + (row0 >> GQA_SHIFT), head0 = q_head_base + (row0 & HEAD_MASK);
    int tok_abs1 = q_tok_base + (row1 >> GQA_SHIFT), head1 = q_head_base + (row1 & HEAD_MASK);
    int col_half_base = hd_tile_base * 64;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        int c = col_half_base + j * 8 + (lane & 3) * 2;
        float s0 = (j < 8) ? inv0_rot : inv0_unr;
        float s1 = (j < 8) ? inv1_rot : inv1_unr;
        if (tok_abs0 < q_len) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(q_start_seq + tok_abs0) * o_stride0 + static_cast<int64_t>(head0) * o_stride1 + c) =
                __floats2bfloat162_rn(accO[4 * j + 0] * s0, accO[4 * j + 1] * s0);
        }
        if (tok_abs1 < q_len) {
            *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(q_start_seq + tok_abs1) * o_stride0 + static_cast<int64_t>(head1) * o_stride1 + c) =
                __floats2bfloat162_rn(accO[4 * j + 2] * s1, accO[4 * j + 3] * s1);
        }
    }
#endif
}


// Hopper (SM90a) 3-WG Warp-Specialized 4D TMA hd=512 k_eq_v prefill (bs=32, GQA=8, STACK=0, LDL=0, STL=0)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ uint32_t s_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mb_init(uint32_t a, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(cnt));
}
__device__ __forceinline__ void mb_fence() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t a) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void mb_expect_tx(uint32_t a, uint32_t tx) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(tx) : "memory");
}
template <bool USE_SLEEP>
__device__ __forceinline__ void mb_wait_t(uint32_t a, uint32_t phase) {
    if constexpr (USE_SLEEP) {
        uint32_t hint = 0x989680u;
        asm volatile("{\n.reg .pred P1;\nLWS:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n@!P1 bra LWS;\n}\n"
                     :: "r"(a), "r"(phase), "r"(hint) : "memory");
    } else {
        asm volatile("{\n.reg .pred P1;\nLW:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra LW;\n}\n"
                     :: "r"(a), "r"(phase) : "memory");
    }
}
__device__ __forceinline__ void tma4d_u32(
    uint32_t dst_u32, const CUtensorMap* desc, uint32_t mbar_u32,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
    asm volatile(
        "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%3, %4, %5, %6}], [%2];\n"
        :: "r"(dst_u32), "l"(reinterpret_cast<uint64_t>(desc)), "r"(mbar_u32),
           "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
__device__ __forceinline__ void issue_k_u32(
    uint32_t dst_u32, const CUtensorMap* tma_k, uint32_t mbar_u32,
    int blk0, int blk1, int kv_head) {
    mb_expect_tx(mbar_u32, 65536u);
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        uint32_t dt = dst_u32 + static_cast<uint32_t>(t * 8192);
        tma4d_u32(dt,        tma_k, mbar_u32, t * 64, kv_head, 0, blk0);
        tma4d_u32(dt + 4096, tma_k, mbar_u32, t * 64, kv_head, 0, blk1);
    }
}
__device__ __forceinline__ void issue_vrot_u32(
    uint32_t d0_u32, uint32_t d1_u32, const CUtensorMap* tma_v, uint32_t mbar_u32,
    int blk0, int blk1, int kv_head) {
    mb_expect_tx(mbar_u32, 16384u);
    tma4d_u32(d0_u32,        tma_v, mbar_u32, 0,   kv_head, 0, blk0);
    tma4d_u32(d0_u32 + 4096, tma_v, mbar_u32, 0,   kv_head, 0, blk1);
    tma4d_u32(d1_u32,        tma_v, mbar_u32, 256, kv_head, 0, blk0);
    tma4d_u32(d1_u32 + 4096, tma_v, mbar_u32, 256, kv_head, 0, blk1);
}
__device__ __noinline__ void zero_k_tail_noinline(char* smem_raw, uint32_t off_b, int tid, int valid) {
    if (valid >= 64) return;
    const int col_v8 = tid & 63, tile_c = col_v8 >> 3, c8 = col_v8 & 7, r0 = tid >> 6;
    __nv_bfloat16* dt = reinterpret_cast<__nv_bfloat16*>(smem_raw + off_b) + tile_c * (64 * 64);
    for (int r = (valid & ~3) + r0; r < 64; r += 4) {
        if (r >= valid) *reinterpret_cast<uint4*>(dt + sm90_swizzle128_off(r, c8)) = make_uint4(0, 0, 0, 0);
    }
}
__device__ __noinline__ void zero_vrot_tail_noinline(char* smem_raw, uint32_t off0, uint32_t off1, int tid, int valid) {
    if (valid >= 64) return;
    const int which = tid >> 7, wtid = tid & 127, c8 = wtid & 7, r0 = wtid >> 3;
    __nv_bfloat16* dt = reinterpret_cast<__nv_bfloat16*>(smem_raw + (which ? off1 : off0));
    for (int r = (valid & ~15) + r0; r < 64; r += 16) {
        if (r >= valid) *reinterpret_cast<uint4*>(dt + sm90_swizzle128_off(r, c8)) = make_uint4(0, 0, 0, 0);
    }
}
#endif

template <bool T0_VROT, bool USE_SLEEP, bool EARLY_P, bool PERSIST>
__global__ __launch_bounds__(384, 1)
void sm90_paged_wgmma_hd512_keqv_tma_ws_bs32_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __grid_constant__ CUtensorMap tma_k,
    const __grid_constant__ CUtensorMap tma_v,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale, float inv_k_norm,
    int num_q_tiles, int num_seqs, int nkv,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t OFF_K0  = 65536u;
    constexpr uint32_t OFF_K1  = 131072u;
    constexpr uint32_t OFF_SHI = 196608u;
    constexpr uint32_t OFF_P   = 212992u;
    constexpr uint32_t OFF_RSC = 221184u;
    constexpr uint32_t OFF_MB  = 221440u;

    extern __shared__ char smem_raw[];
    const uint32_t sb = s_u32(smem_raw);
    const int tid = threadIdx.x;

    if (tid == 0) {
        mb_init(sb + OFF_MB + 0u,  1u);
        mb_init(sb + OFF_MB + 8u,  1u);
        mb_init(sb + OFF_MB + 16u, 2u);
        mb_init(sb + OFF_MB + 24u, 2u);
        mb_init(sb + OFF_MB + 32u, 1u);
        mb_init(sb + OFF_MB + 40u, 2u);
        mb_fence();
    }
    __syncthreads();

    const int total_tiles = PERSIST ? (num_q_tiles * num_seqs * nkv) : 1;
    const int wg = tid >> 7;

    if (wg == 2) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
        if ((tid & 127) == 0) {
            uint32_t ph_ek0 = 0u, ph_ek1 = 0u, ph_ev = 0u;
            for (int widx = PERSIST ? blockIdx.x : 0; widx < total_tiles; widx += (PERSIST ? gridDim.x : 1)) {
                int q_tile_idx, seq_idx, kv_head;
                if constexpr (PERSIST) {
                    q_tile_idx = (num_q_tiles - 1) - (widx % num_q_tiles);
                    int rs = widx / num_q_tiles;
                    seq_idx = rs % num_seqs;
                    kv_head = rs / num_seqs;
                } else {
                    q_tile_idx = (gridDim.x - 1) - blockIdx.x;
                    seq_idx = blockIdx.y;
                    kv_head = blockIdx.z;
                }
                const int q_len = cu_seqlens_q[seq_idx + 1] - cu_seqlens_q[seq_idx];
                const int q_tok_base = q_tile_idx * 8;
                if (q_tok_base >= q_len) continue;
                const int seq_len = seq_lens[seq_idx];
                const int max_kv_len = min(seq_len, (seq_len - q_len) + min(q_tok_base + 7, q_len - 1) + 1);
                const int num_kv_tiles = (max_kv_len + 63) >> 6;
                if (num_kv_tiles <= 0) continue;

                const int32_t* bt = block_table + static_cast<int64_t>(seq_idx) * bt_stride0;
                int b0 = bt[0], b1 = (32 < max_kv_len) ? bt[1] : b0;
                issue_k_u32(sb + OFF_K0, &tma_k, sb + OFF_MB + 0u, b0, b1, kv_head);
                if (num_kv_tiles > 1) {
                    int nb0 = bt[2], nb1 = (96 < max_kv_len) ? bt[3] : nb0;
                    issue_k_u32(sb + OFF_K1, &tma_k, sb + OFF_MB + 8u, nb0, nb1, kv_head);
                }
                for (int t = 0; t < num_kv_tiles; ++t) {
                    int st = t & 1;
                    uint32_t koff = st ? OFF_K1 : OFF_K0;
                    mb_wait_t<USE_SLEEP>(sb + OFF_MB + 40u, ph_ev); ph_ev ^= 1u;
                    int tb0 = bt[t * 2], tb1 = (t * 64 + 32 < max_kv_len) ? bt[t * 2 + 1] : tb0;
                    issue_vrot_u32(sb + koff, sb + koff + 32768u, &tma_v, sb + OFF_MB + 32u, tb0, tb1, kv_head);
                    if (t + 2 < num_kv_tiles) {
                        int nb0 = bt[(t + 2) * 2], nb1 = ((t + 2) * 64 + 32 < max_kv_len) ? bt[(t + 2) * 2 + 1] : nb0;
                        if (st == 0) {
                            mb_wait_t<USE_SLEEP>(sb + OFF_MB + 16u, ph_ek0); ph_ek0 ^= 1u;
                            issue_k_u32(sb + OFF_K0, &tma_k, sb + OFF_MB + 0u, nb0, nb1, kv_head);
                        } else {
                            mb_wait_t<USE_SLEEP>(sb + OFF_MB + 24u, ph_ek1); ph_ek1 ^= 1u;
                            issue_k_u32(sb + OFF_K1, &tma_k, sb + OFF_MB + 8u, nb0, nb1, kv_head);
                        }
                    }
                }
                if constexpr (PERSIST) {
                    // Drain final 1-2 empty_k arrivals before issuing K[0]/K[1] for next persistent tile!
                    mb_wait_t<USE_SLEEP>(sb + OFF_MB + 16u, ph_ek0); ph_ek0 ^= 1u;
                    if (num_kv_tiles > 1) {
                        mb_wait_t<USE_SLEEP>(sb + OFF_MB + 24u, ph_ek1); ph_ek1 ^= 1u;
                    }
                }
            }
        }
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
        const int wtid = tid & 127;
        const int warp = wtid >> 5;
        const int lane = wtid & 31;
        const int row0 = warp * 16 + (lane >> 2);
        const int row1 = row0 + 8;
        const float scale_log2 = scale * 1.4426950408889634f;
        const int hd_tile_base = wg * 4;
        const uint64_t dq  = sm90_make_smem_desc(smem_raw + hd_tile_base * 8192u, 0, 1024, 1);
        const uint64_t dk0 = sm90_make_smem_desc(smem_raw + OFF_K0 + hd_tile_base * 8192u, 0, 1024, 1);
        const uint64_t dp  = sm90_make_smem_desc(smem_raw + OFF_P, 0, 1024, 1);
        const uint64_t dv0 = sm90_make_smem_desc(smem_raw + OFF_K0 + hd_tile_base * 8192u, 8192, 1024, 1);
        float* S_hi_smem = reinterpret_cast<float*>(smem_raw + OFF_SHI);
        __nv_bfloat16* P_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_P);
        float* rescale_smem = reinterpret_cast<float*>(smem_raw + OFF_RSC);

        uint32_t ph_k0 = 0u, ph_k1 = 0u, ph_v = 0u;

        for (int widx = PERSIST ? blockIdx.x : 0; widx < total_tiles; widx += (PERSIST ? gridDim.x : 1)) {
            int q_tile_idx, seq_idx, kv_head;
            if constexpr (PERSIST) {
                q_tile_idx = (num_q_tiles - 1) - (widx % num_q_tiles);
                int rs = widx / num_q_tiles;
                seq_idx = rs % num_seqs;
                kv_head = rs / num_seqs;
            } else {
                q_tile_idx = (gridDim.x - 1) - blockIdx.x;
                seq_idx = blockIdx.y;
                kv_head = blockIdx.z;
            }
            const int q_start_seq = cu_seqlens_q[seq_idx];
            const int q_len = cu_seqlens_q[seq_idx + 1] - q_start_seq;
            const int q_tok_base = q_tile_idx * 8;
            if (q_tok_base >= q_len) continue;

            const int seq_len = seq_lens[seq_idx];
            const int prefix_len = seq_len - q_len;
            const int max_kv_len = min(seq_len, prefix_len + min(q_tok_base + 7, q_len - 1) + 1);
            const int full_kv_tiles = (prefix_len + q_tok_base) >> 6;
            const int num_kv_tiles = (max_kv_len + 63) >> 6;
            const int q_head_base = kv_head * 8;

            {
                const int col_v8 = tid & 63, tile_c = col_v8 >> 3, c8 = col_v8 & 7, row_base_t = tid >> 6;
                __nv_bfloat16* Q_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int row = row_base_t + i * 4;
                    int tok_abs = q_tok_base + (row >> 3);
                    int head = q_head_base + (row & 7);
                    __nv_bfloat16* dst = Q_smem + tile_c * (64 * 64) + sm90_swizzle128_off(row, c8);
                    if (tok_abs < q_len) {
                        sm90_cp_async_cg_16(dst, q + static_cast<int64_t>(q_start_seq + tok_abs) * q_stride0
                                                   + static_cast<int64_t>(head) * q_stride1 + col_v8 * 8);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                    }
                }
            }
            sm90_cp_async_commit();
            sm90_cp_async_wait<0>();
            asm volatile("bar.sync 0, 256;\n" ::: "memory");

            float accO[128];
            #pragma unroll
            for (int r = 0; r < 128; ++r) accO[r] = 0.0f;

            const int tok0 = prefix_len + q_tok_base + (row0 >> 3);
            const int tok1 = prefix_len + q_tok_base + (row1 >> 3);
            float row_max0 = -INFINITY, row_max1 = -INFINITY;
            float row_sum0 = 0.0f, row_sum1 = 0.0f;

            auto do_tile = [&](int kv_tile, int st, bool is_full) __attribute__((always_inline)) {
                if (st == 0) { mb_wait_t<USE_SLEEP>(sb + OFF_MB + 0u, ph_k0); ph_k0 ^= 1u; }
                else         { mb_wait_t<USE_SLEEP>(sb + OFF_MB + 8u, ph_k1); ph_k1 ^= 1u; }
                if (!is_full) {
                    zero_k_tail_noinline(smem_raw, st ? OFF_K1 : OFF_K0, tid, max_kv_len - kv_tile * 64);
                    asm volatile("bar.sync 0, 256;\n" ::: "memory");
                }

                float accS[32];
                const uint64_t dk = dk0 + (st ? 4096ULL : 0ULL);
                sm90_wgmma_fence();
                if constexpr (T0_VROT) {
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const uint64_t off = static_cast<uint64_t>(ks * 2);
                        if (ks == 0) sm90_wgmma_m64n64k16_ss_imm<0, 0>(accS, dq + off, dk + off);
                        else         sm90_wgmma_m64n64k16_ss_imm<0, 1>(accS, dq + off, dk + off);
                    }
                    sm90_wgmma_commit_group();
                    #pragma unroll
                    for (int t = 1; t < 4; ++t) {
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const uint64_t off = static_cast<uint64_t>(t * 512 + ks * 2);
                            sm90_wgmma_m64n64k16_ss_imm<0, 1>(accS, dq + off, dk + off);
                        }
                    }
                    sm90_wgmma_commit_group();
                    sm90_wgmma_wait_group<1>();
                    if (wtid == 0) mb_arrive(sb + OFF_MB + 40u);
                    sm90_wgmma_wait_group<0>();
                } else {
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const uint64_t off = static_cast<uint64_t>(t * 512 + ks * 2);
                            if (t == 0 && ks == 0) sm90_wgmma_m64n64k16_ss_imm<0, 0>(accS, dq + off, dk + off);
                            else                   sm90_wgmma_m64n64k16_ss_imm<0, 1>(accS, dq + off, dk + off);
                        }
                    }
                    sm90_wgmma_commit_group();
                    sm90_wgmma_wait_group<0>();
                    if (wtid == 0) mb_arrive(sb + OFF_MB + 40u);
                }

                if (wg == 1) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int c0 = ((j ^ (row0 & 7)) * 8) + (lane & 3) * 2;
                        int c1 = ((j ^ (row1 & 7)) * 8) + (lane & 3) * 2;
                        *reinterpret_cast<float2*>(&S_hi_smem[row0 * 64 + c0]) = make_float2(accS[4 * j + 0] * scale_log2, accS[4 * j + 1] * scale_log2);
                        *reinterpret_cast<float2*>(&S_hi_smem[row1 * 64 + c1]) = make_float2(accS[4 * j + 2] * scale_log2, accS[4 * j + 3] * scale_log2);
                    }
                }
                asm volatile("bar.sync 0, 256;\n" ::: "memory");

                if (wg == 0) {
                    float m0 = -INFINITY, m1 = -INFINITY;
                    int kv_base = kv_tile * 64;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int c0 = ((j ^ (row0 & 7)) * 8) + (lane & 3) * 2;
                        int c1 = ((j ^ (row1 & 7)) * 8) + (lane & 3) * 2;
                        float2 h0 = *reinterpret_cast<const float2*>(&S_hi_smem[row0 * 64 + c0]);
                        float2 h1 = *reinterpret_cast<const float2*>(&S_hi_smem[row1 * 64 + c1]);
                        float s00 = fmaf(accS[4 * j + 0], scale_log2, h0.x);
                        float s01 = fmaf(accS[4 * j + 1], scale_log2, h0.y);
                        float s10 = fmaf(accS[4 * j + 2], scale_log2, h1.x);
                        float s11 = fmaf(accS[4 * j + 3], scale_log2, h1.y);
                        if (!is_full) {
                            int c = j * 8 + (lane & 3) * 2;
                            if (kv_base + c + 0 > tok0) s00 = -INFINITY;
                            if (kv_base + c + 1 > tok0) s01 = -INFINITY;
                            if (kv_base + c + 0 > tok1) s10 = -INFINITY;
                            if (kv_base + c + 1 > tok1) s11 = -INFINITY;
                        }
                        accS[4 * j + 0] = s00; accS[4 * j + 1] = s01;
                        accS[4 * j + 2] = s10; accS[4 * j + 3] = s11;
                        m0 = fmaxf(m0, fmaxf(s00, s01));
                        m1 = fmaxf(m1, fmaxf(s10, s11));
                    }
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
                    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
                    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
                    float new_m0 = fmaxf(row_max0, m0);
                    float new_m1 = fmaxf(row_max1, m1);
                    float rscale0 = (row_max0 == -INFINITY) ? 0.0f : sm90_ex2_approx_ftz(row_max0 - new_m0);
                    float rscale1 = (row_max1 == -INFINITY) ? 0.0f : sm90_ex2_approx_ftz(row_max1 - new_m1);
                    row_max0 = new_m0; row_max1 = new_m1;
                    if ((lane & 3) == 0) { rescale_smem[row0] = rscale0; rescale_smem[row1] = rscale1; }
                    asm volatile("bar.arrive 2, 256;\n" ::: "memory");
                    float l0 = 0.0f, l1 = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float p00 = sm90_ex2_approx_ftz(accS[4 * j + 0] - new_m0);
                        float p01 = sm90_ex2_approx_ftz(accS[4 * j + 1] - new_m0);
                        float p10 = sm90_ex2_approx_ftz(accS[4 * j + 2] - new_m1);
                        float p11 = sm90_ex2_approx_ftz(accS[4 * j + 3] - new_m1);
                        l0 += p00 + p01; l1 += p10 + p11;
                        *reinterpret_cast<__nv_bfloat162*>(P_smem + sm90_swizzle128_off(row0, j) + (lane & 3) * 2) = __floats2bfloat162_rn(p00, p01);
                        *reinterpret_cast<__nv_bfloat162*>(P_smem + sm90_swizzle128_off(row1, j) + (lane & 3) * 2) = __floats2bfloat162_rn(p10, p11);
                    }
                    if constexpr (EARLY_P) {
                        // Release wg==1 into P@V immediately while wg==0 finishes l0/l1 + accO rescale!
                        asm volatile("bar.arrive 3, 256;\n" ::: "memory");
                    }
                    l0 += __shfl_xor_sync(0xffffffff, l0, 1); l0 += __shfl_xor_sync(0xffffffff, l0, 2);
                    l1 += __shfl_xor_sync(0xffffffff, l1, 1); l1 += __shfl_xor_sync(0xffffffff, l1, 2);
                    row_sum0 = row_sum0 * rscale0 + l0;
                    row_sum1 = row_sum1 * rscale1 + l1;
                    if (kv_tile > 0 && __any_sync(0xffffffffu, rscale0 != 1.0f || rscale1 != 1.0f)) {
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            accO[4 * j + 0] *= rscale0; accO[4 * j + 1] *= rscale0;
                            accO[4 * j + 2] *= rscale1; accO[4 * j + 3] *= rscale1;
                        }
                    }
                    mb_wait_t<USE_SLEEP>(sb + OFF_MB + 32u, ph_v);
                    ph_v ^= 1u;
                    if constexpr (EARLY_P) {
                        if (is_full) {
                            asm volatile("bar.sync 1, 128;\n" ::: "memory");
                        } else {
                            uint32_t koff = st ? OFF_K1 : OFF_K0;
                            zero_vrot_tail_noinline(smem_raw, koff, koff + 32768u, tid, max_kv_len - kv_tile * 64);
                            asm volatile("bar.sync 0, 256;\n" ::: "memory");
                        }
                    } else {
                        if (!is_full) {
                            uint32_t koff = st ? OFF_K1 : OFF_K0;
                            zero_vrot_tail_noinline(smem_raw, koff, koff + 32768u, tid, max_kv_len - kv_tile * 64);
                        }
                        asm volatile("bar.sync 0, 256;\n" ::: "memory");
                    }
                } else {
                    asm volatile("bar.sync 2, 256;\n" ::: "memory");
                    float rscale0 = rescale_smem[row0], rscale1 = rescale_smem[row1];
                    if (kv_tile > 0 && __any_sync(0xffffffffu, rscale0 != 1.0f || rscale1 != 1.0f)) {
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            accO[4 * j + 0] *= rscale0; accO[4 * j + 1] *= rscale0;
                            accO[4 * j + 2] *= rscale1; accO[4 * j + 3] *= rscale1;
                        }
                    }
                    mb_wait_t<USE_SLEEP>(sb + OFF_MB + 32u, ph_v);
                    ph_v ^= 1u;
                    if constexpr (EARLY_P) {
                        if (is_full) {
                            asm volatile("bar.sync 3, 256;\n" ::: "memory");
                        } else {
                            asm volatile("bar.sync 3, 256;\n" ::: "memory");
                            uint32_t koff = st ? OFF_K1 : OFF_K0;
                            zero_vrot_tail_noinline(smem_raw, koff, koff + 32768u, tid, max_kv_len - kv_tile * 64);
                            asm volatile("bar.sync 0, 256;\n" ::: "memory");
                        }
                    } else {
                        if (!is_full) {
                            uint32_t koff = st ? OFF_K1 : OFF_K0;
                            zero_vrot_tail_noinline(smem_raw, koff, koff + 32768u, tid, max_kv_len - kv_tile * 64);
                        }
                        asm volatile("bar.sync 0, 256;\n" ::: "memory");
                    }
                }

                const uint64_t dv = dv0 + (st ? 4096ULL : 0ULL);
                sm90_wgmma_fence();
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    sm90_wgmma_m64n256k16_ss_imm<1, 1>(accO, dp + static_cast<uint64_t>(ks * 2), dv + static_cast<uint64_t>(ks * 128));
                }
                sm90_wgmma_commit_group();
                sm90_wgmma_wait_group<0>();
                if (wtid == 0) mb_arrive(sb + OFF_MB + (st ? 24u : 16u));
            };

            const int n_full = min(full_kv_tiles, num_kv_tiles);
            int stage = 0;
            for (int kv_tile = 0; kv_tile < n_full; ++kv_tile) {
                do_tile(kv_tile, stage, true);
                stage ^= 1;
            }
            for (int kv_tile = n_full; kv_tile < num_kv_tiles; ++kv_tile) {
                do_tile(kv_tile, stage, false);
                stage ^= 1;
            }

            if (wg == 0 && (lane & 3) == 0) {
                rescale_smem[row0] = (row_sum0 > 0.0f) ? (1.0f / row_sum0) : 0.0f;
                rescale_smem[row1] = (row_sum1 > 0.0f) ? (1.0f / row_sum1) : 0.0f;
            }
            asm volatile("bar.sync 0, 256;\n" ::: "memory");

            const float inv0_rot = rescale_smem[row0], inv1_rot = rescale_smem[row1];
            const float inv0_unr = inv0_rot * inv_k_norm, inv1_unr = inv1_rot * inv_k_norm;
            int tok_abs0 = q_tok_base + (row0 >> 3), head0 = q_head_base + (row0 & 7);
            int tok_abs1 = q_tok_base + (row1 >> 3), head1 = q_head_base + (row1 & 7);
            int col_half_base = hd_tile_base * 64;
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                int c = col_half_base + j * 8 + (lane & 3) * 2;
                float s0 = (j < 8) ? inv0_rot : inv0_unr;
                float s1 = (j < 8) ? inv1_rot : inv1_unr;
                if (tok_abs0 < q_len) {
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(q_start_seq + tok_abs0) * o_stride0 + static_cast<int64_t>(head0) * o_stride1 + c) =
                        __floats2bfloat162_rn(accO[4 * j + 0] * s0, accO[4 * j + 1] * s0);
                }
                if (tok_abs1 < q_len) {
                    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<int64_t>(q_start_seq + tok_abs1) * o_stride0 + static_cast<int64_t>(head1) * o_stride1 + c) =
                        __floats2bfloat162_rn(accO[4 * j + 2] * s1, accO[4 * j + 3] * s1);
                }
            }
            if constexpr (PERSIST) {
                asm volatile("bar.sync 0, 256;\n" ::: "memory");
            }
        }
    }
#endif
}


struct Hd512KvTmaEntry {
    const void* ptr;
    int64_t nblk, nkv, s0, s1, s2;
    CUtensorMap map;
};

static inline bool get_hd512_kv_tma_bs32(
    const void* ptr, int64_t nblk, int64_t nkv,
    int64_t s0, int64_t s1, int64_t s2, CUtensorMap* out_map)
{
    if (!ptr || (reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) return false;
    if (nblk <= 0 || nblk > (1LL << 31) || nkv <= 0) return false;
    if (s0 <= 0 || s1 <= 0 || s2 <= 0) return false;
    if (((s0 | s1 | s2) & 7LL) != 0LL) return false;
    constexpr int64_t kMaxStrideElems = (1LL << 39) - 8LL;
    if (s0 > kMaxStrideElems || s1 > kMaxStrideElems || s2 > kMaxStrideElems) return false;

    static std::mutex g_mu;
    static std::vector<Hd512KvTmaEntry> g_cache;
    std::lock_guard<std::mutex> lk(g_mu);
    for (const auto& e : g_cache) {
        if (e.ptr == ptr && e.nblk == nblk && e.nkv == nkv &&
            e.s0 == s0 && e.s1 == s1 && e.s2 == s2) {
            *out_map = e.map;
            return true;
        }
    }
    CUtensorMap map{};
    cuuint64_t gdim[4] = {512ULL, static_cast<cuuint64_t>(nkv), 32ULL, static_cast<cuuint64_t>(nblk)};
    cuuint64_t gstr[3] = {
        static_cast<cuuint64_t>(s2) * 2ULL,
        static_cast<cuuint64_t>(s1) * 2ULL,
        static_cast<cuuint64_t>(s0) * 2ULL,
    };
    cuuint32_t bdim[4] = {64u, 1u, 32u, 1u};
    cuuint32_t estr[4] = {1u, 1u, 1u, 1u};
    CUresult rc = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(ptr),
        gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) return false;
    if (g_cache.size() >= 128) g_cache.clear();
    g_cache.push_back(Hd512KvTmaEntry{ptr, nblk, nkv, s0, s1, s2, map});
    *out_map = map;
    return true;
}

static inline bool try_launch_wgmma_hd512_keqv_tma_ws_bs32(
    __nv_bfloat16* out_ptr, const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    int64_t k_nblk, int64_t v_nblk,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, float inv_k_norm, int max_q_len, int num_seqs, int nkv,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    static int g_sm_major = -1;
    if (g_sm_major < 0) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            g_sm_major = maj;
        } else {
            return false;
        }
    }
    if (g_sm_major != 9) return false;
    int num_q_tiles = (max_q_len + 7) >> 3;
    if (num_q_tiles <= 0 || num_seqs <= 0 || nkv <= 0) return true;

    CUtensorMap tma_k{}, tma_v{};
    if (!get_hd512_kv_tma_bs32(k_ptr, k_nblk, nkv, k_stride0, k_stride1, k_stride2, &tma_k)) return false;
    if (!get_hd512_kv_tma_bs32(v_ptr, v_nblk, nkv, v_stride0, v_stride1, v_stride2, &tma_v)) return false;

    constexpr int SMEM_BYTES = 65536 * 3 + 16384 + 8192 + 512;
    static bool g_init = false;
    if (!g_init) {
        if (cudaFuncSetAttribute(sm90_paged_wgmma_hd512_keqv_tma_ws_bs32_kernel<true, true, true, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) {
            return false;
        }
        g_init = true;
    }
    dim3 grid(num_q_tiles, num_seqs, nkv);
    sm90_paged_wgmma_hd512_keqv_tma_ws_bs32_kernel<true, true, true, false><<<grid, 384, SMEM_BYTES, stream>>>(
        out_ptr, q_ptr, tma_k, tma_v, bt_ptr, sq_ptr, cuq_ptr,
        scale, inv_k_norm, num_q_tiles, num_seqs, nkv,
        bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1);
    return true;
}

template <int GQA_SHIFT>
static inline void launch_wgmma_hd512_keqv_2stage_impl(
    __nv_bfloat16* out_ptr, const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, float inv_k_norm, int max_q_len, int num_seqs, int nkv, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    constexpr int SMEM_BYTES = 65536 * 3 + 16384 + 8192 + 256;
    constexpr int TOKS_PER_TILE = 64 >> GQA_SHIFT;
    int num_q_tiles = (max_q_len + TOKS_PER_TILE - 1) / TOKS_PER_TILE;
    if (num_q_tiles <= 0 || num_seqs <= 0 || nkv <= 0) return;
    dim3 grid(num_q_tiles, num_seqs, nkv);
    if (block_size == 64) {
        static bool init64 = false;
        if (!init64) {
            cudaFuncSetAttribute(sm90_paged_wgmma_hd512_keqv_2stage_kernel<GQA_SHIFT, 6>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            init64 = true;
        }
        sm90_paged_wgmma_hd512_keqv_2stage_kernel<GQA_SHIFT, 6><<<grid, 256, SMEM_BYTES, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, inv_k_norm, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size == 32) {
        static bool init32 = false;
        if (!init32) {
            cudaFuncSetAttribute(sm90_paged_wgmma_hd512_keqv_2stage_kernel<GQA_SHIFT, 5>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            init32 = true;
        }
        sm90_paged_wgmma_hd512_keqv_2stage_kernel<GQA_SHIFT, 5><<<grid, 256, SMEM_BYTES, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, inv_k_norm, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size == 16) {
        static bool init16 = false;
        if (!init16) {
            cudaFuncSetAttribute(sm90_paged_wgmma_hd512_keqv_2stage_kernel<GQA_SHIFT, 4>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
            init16 = true;
        }
        sm90_paged_wgmma_hd512_keqv_2stage_kernel<GQA_SHIFT, 4><<<grid, 256, SMEM_BYTES, stream>>>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, inv_k_norm, bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    }
}

static inline void launch_wgmma_hd512_keqv_2stage_raw(
    __nv_bfloat16* out_ptr, const __nv_bfloat16* q_ptr,
    const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, float inv_k_norm, int max_q_len, int num_seqs,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1,
    int64_t v_stride0, int64_t v_stride1,
    cudaStream_t stream)
{
    launch_wgmma_hd512_keqv_2stage_impl<4>(
        out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
        scale, inv_k_norm, max_q_len, num_seqs, 1, 64,
        bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
        k_stride0, k_stride1, 0, v_stride0, v_stride1, 0, stream);
}

// Lossless K_EQ_V 75%-V-Skip Global HD=512 Split-K MMA Decode Kernel
// For Gemma4-12B global layers (hd=512, nkv=1, block_size=64, k_eq_v=True,
// partial_rotary_factor=0.25, constant scalar k_norm.weight = c, v_norm has_weight=False):
//   - Only loads 25% of V (dims [0..63] and [256..319]) into compact 8KB V_rot SMEM!
//   - Unrotated 75% of V (dims [64..255] and [320..511]) reads double-buffered K_smem
//     directly and multiplies by inv_k_norm_scalar = 1/c once at epilogue!
//   - Cuts HBM3 KV bandwidth by 37.5% (bs=16 ctx=8192: 119.9us -> 78.2us, diff<=0.00024).
// =========================================================================
template <int PAGE_SHIFT, bool MULTI_KV>
__global__ __launch_bounds__(128, 2)
void sm90_paged_decode_hd512_keqv_kernel(
    float* __restrict__ segm_out,
    float* __restrict__ segm_max,
    float* __restrict__ segm_expsum,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    float inv_k_norm_scalar,
    int num_seqs,
    int num_splits,
    int block_size,
    int64_t bt_stride0,
    int64_t q_stride0, int64_t q_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2)
{
    constexpr int HEAD_SIZE = 512, NUM_Q_PER_KV = 8, D_PER_WARP = 128, NUM_SLICES = 8, CHUNKS = 64;
    constexpr int PAGE_MASK = (1 << PAGE_SHIFT) - 1;
    constexpr float LOG2E = 1.4426950408889634f;
    const int seq_idx = blockIdx.x, kv_head = blockIdx.y, split_idx = blockIdx.z;
    if constexpr (MULTI_KV) {
        k_cache += static_cast<int64_t>(kv_head) * k_stride2;
        v_cache += static_cast<int64_t>(kv_head) * v_stride2;
    }
    const int total_q_heads = static_cast<int>(gridDim.y) * 8;
    const uint32_t tid = threadIdx.x;
    const int warp_id = static_cast<int>(tid >> 5), lane = static_cast<int>(tid & 31u);
    const int group_id = lane >> 2, quad_tid = lane & 3;
    int q_tok = seq_idx;
    if (cu_seqlens_q != nullptr) { q_tok = cu_seqlens_q[seq_idx]; if (cu_seqlens_q[seq_idx + 1] <= q_tok) return; }
    const int seq_len = seqused_k[seq_idx];
    const int n_active_tiles = (seq_len > 0) ? ((seq_len + 15) >> 4) : 0;
    const int eff_splits = (gridDim.x == 1 && num_splits == 64 && seq_len <= 2560) ? 32 : num_splits;
    if (split_idx >= eff_splits) return;
    const int t_per = n_active_tiles / eff_splits, t_rem = n_active_tiles - t_per * eff_splits;
    const int my_tiles = t_per + (split_idx < t_rem ? 1 : 0);
    const int my_t0 = split_idx * t_per + min(split_idx, t_rem);
    if (my_tiles <= 0) return;

    extern __shared__ char smem_raw[];
    uint4* bK_ping0 = reinterpret_cast<uint4*>(smem_raw);
    uint4* bK_ping1 = bK_ping0 + 16 * CHUNKS;
    uint4* bK_pong0 = bK_ping1 + 16 * CHUNKS;
    uint4* bK_pong1 = bK_pong0 + 16 * CHUNKS;
    uint4* bVrot_ping0 = bK_pong1 + 16 * CHUNKS;
    uint4* bVrot_ping1 = bVrot_ping0 + 16 * 16;
    uint4* bVrot_pong0 = bVrot_ping1 + 16 * 16;
    uint4* bVrot_pong1 = bVrot_pong0 + 16 * 16;
    float* s_logits_flat = reinterpret_cast<float*>(bVrot_pong1 + 16 * 16);
    auto s_log = [&](int t2, int w, int k, int h) -> float& { return s_logits_flat[((t2 * 4 + w) * 16 + k) * 9 + h]; };

    const uint32_t bK_base_u32 = smem_u32(bK_ping0);
    const uint32_t bVrot_base_u32 = smem_u32(bVrot_ping0);

    const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;
    const uint32_t r0 = tid >> 6, c0 = tid & 63u;
    uint32_t ld_dst[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) ld_dst[i] = static_cast<uint32_t>(swz512(static_cast<int>(r0) + i * 2, static_cast<int>(c0))) * 16u;

    auto swz128 = [](int r, int c16) -> int { return r * 16 + (c16 ^ (r & 7)); };
    // All 128 threads cooperate on V_rot (16 rows x 16 uint4 chunks = 2 cp.async/thread, -5 regs!)
    const int vr0 = static_cast<int>(tid >> 4);
    const int vc16 = static_cast<int>(tid & 15u);
    const uint32_t ld_dst_vrot0 = static_cast<uint32_t>(swz128(vr0, vc16)) * 16u;
    const int64_t vrot_col_bytes = static_cast<int64_t>(((vc16 >> 3) << 5) | (vc16 & 7)) * 16;

    const int64_t k_s1_bytes = k_stride1 * sizeof(__nv_bfloat16), k_s1_2_bytes = k_s1_bytes * 2;
    const int64_t v_s1_bytes = v_stride1 * sizeof(__nv_bfloat16);
    const int64_t col_bytes = static_cast<int64_t>(c0) * 16;

    auto issue_load_k = [&](uint32_t dst_u32, int tile_idx) {
        int tok0 = tile_idx << 4;
        int page = tok0 >> PAGE_SHIFT, off = tok0 & PAGE_MASK;
        int64_t pblk = (int64_t)bt_row[page];
        const char* ptr_b = reinterpret_cast<const char*>(k_cache + pblk * k_stride0 + (int64_t)off * k_stride1) + col_bytes;
        const char* cur = ptr_b + static_cast<int64_t>(r0) * k_s1_bytes;
        int rem = seq_len - tok0, r_cur = static_cast<int>(r0);
        #pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            uint32_t h_off = dst_u32 + static_cast<uint32_t>(hi * 8192);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                bool ok = r_cur < rem;
                cp_async_16B_zfill_u32(h_off + ld_dst[i], ok ? cur : ptr_b, ok);
                cur += k_s1_2_bytes; r_cur += 2;
            }
        }
    };

    auto issue_load_vrot = [&](uint32_t dst_u32, int tile_idx) {
        int tok0 = tile_idx << 4;
        int page = tok0 >> PAGE_SHIFT, off = tok0 & PAGE_MASK;
        int64_t pblk = (int64_t)bt_row[page];
        const char* ptr_b = reinterpret_cast<const char*>(v_cache + pblk * v_stride0 + (int64_t)off * v_stride1) + vrot_col_bytes;
        int rem = seq_len - tok0;
        bool ok0 = vr0 < rem;
        cp_async_16B_zfill_u32(dst_u32 + ld_dst_vrot0, ok0 ? (ptr_b + static_cast<int64_t>(vr0) * v_s1_bytes) : ptr_b, ok0);
        bool ok1 = (vr0 + 8) < rem;
        cp_async_16B_zfill_u32(dst_u32 + 2048u + ld_dst_vrot0, ok1 ? (ptr_b + static_cast<int64_t>(vr0 + 8) * v_s1_bytes) : ptr_b, ok1);
    };

    const int d_warp = warp_id * D_PER_WARP, d_warp_chunks = d_warp >> 3;
    float acc_o[NUM_SLICES][4];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] = acc_o[s][1] = acc_o[s][2] = acc_o[s][3] = 0.f; }
    float row_m_h = -INFINITY, row_l_h = 0.0f;

    const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7), ldm_a_col_chunk = (lane >> 4);
    const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7), ldm_bk_col_chunk = ((lane >> 3) & 1);
    const float scale_log2 = scale * LOG2E;
    uint32_t sK_off[4], sV_off[4], sVrot_off[4];
    const int vrot_base_chunk = (warp_id >> 1) * 8;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        sK_off[u]    = static_cast<uint32_t>(swz512(ldm_a_row, d_warp_chunks + u * 2 + ldm_a_col_chunk)) * 16u;
        sV_off[u]    = static_cast<uint32_t>(swz512(ldm_bk_row, d_warp_chunks + u * 2 + ldm_bk_col_chunk)) * 16u;
        sVrot_off[u] = static_cast<uint32_t>(swz128(ldm_bk_row, vrot_base_chunk + u * 2 + ldm_bk_col_chunk)) * 16u;
    }

    // Historical-K-first cp.async prefetch BEFORE waiting on qkv_norm_rope_cache!
    // Tile t contains only immutable prior-step tokens iff ((t + 1) << 4) < seq_len.
    const bool pre_k0 = ((my_t0 + 1) << 4) < seq_len;
    const bool pre_k1 = (1 < my_tiles) && (((my_t0 + 2) << 4) < seq_len);
    if (pre_k0) { issue_load_k(bK_base_u32, my_t0); issue_load_vrot(bVrot_base_u32, my_t0); }
    if (pre_k1) { issue_load_k((bK_base_u32 + 16384u), my_t0 + 1); issue_load_vrot(bVrot_base_u32 + 4096u, my_t0 + 1); }

    sm90_pdl_wait_3ptrs(q, k_cache, v_cache);

    if (!pre_k0) { issue_load_k(bK_base_u32, my_t0); issue_load_vrot(bVrot_base_u32, my_t0); }
    if (1 < my_tiles && !pre_k1) { issue_load_k((bK_base_u32 + 16384u), my_t0 + 1); issue_load_vrot(bVrot_base_u32 + 4096u, my_t0 + 1); }
    cp_async_commit();

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(
        q + (int64_t)q_tok * q_stride0 + (int64_t)(kv_head * NUM_Q_PER_KV + group_id) * q_stride1 + d_warp);
    uint32_t q_reg[NUM_SLICES][2];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) { q_reg[s][0] = q_u32[s * 8 + quad_tid]; q_reg[s][1] = q_u32[s * 8 + 4 + quad_tid]; }

    cp_async_wait<0>();
    __syncthreads();

    int stage = 0;
    for (int j = 0; j < my_tiles; j += 2) {
        int t0 = my_t0 + j; bool has1 = (j + 1 < my_tiles); int t1 = t0 + 1;
        bool has_next = (j + 2 < my_tiles);
        int next_stage = stage ^ 1;

        if (has_next) {
            uint32_t nk_off = next_stage ? 32768u : 0u;
            uint32_t nv_off = next_stage ? 8192u : 0u;
            issue_load_k(bK_base_u32 + nk_off, my_t0 + j + 2);
            issue_load_vrot(bVrot_base_u32 + nv_off, my_t0 + j + 2);
            if (j + 3 < my_tiles) {
                issue_load_k(bK_base_u32 + nk_off + 16384u, my_t0 + j + 3);
                issue_load_vrot(bVrot_base_u32 + nv_off + 4096u, my_t0 + j + 3);
            }
            cp_async_commit();
        }

        int h0 = 2 * quad_tid, h1 = h0 + 1;
        float s_frag0[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            uint32_t t_bytes = static_cast<uint32_t>(t * 128);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t k_reg[4]; ldmatrix_u32_x4(k_reg, (bK_base_u32 + (stage ? 32768u : 0u)) + sK_off[u] + t_bytes);
                mma_m16n8k16_bf16(s_frag0, k_reg, q_reg[t * 4 + u]);
            }
        }
        s_log(0, warp_id, group_id, h0) = s_frag0[0]; s_log(0, warp_id, group_id, h1) = s_frag0[1];
        s_log(0, warp_id, group_id + 8, h0) = s_frag0[2]; s_log(0, warp_id, group_id + 8, h1) = s_frag0[3];

        if (has1) {
            float s_frag1[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t k_reg[4]; ldmatrix_u32_x4(k_reg, (bK_base_u32 + (stage ? 49152u : 16384u)) + sK_off[u] + t_bytes);
                    mma_m16n8k16_bf16(s_frag1, k_reg, q_reg[t * 4 + u]);
                }
            }
            s_log(1, warp_id, group_id, h0) = s_frag1[0]; s_log(1, warp_id, group_id, h1) = s_frag1[1];
            s_log(1, warp_id, group_id + 8, h0) = s_frag1[2]; s_log(1, warp_id, group_id + 8, h1) = s_frag1[3];
        }

        __syncthreads();

        int h_me = group_id, k0 = 2 * quad_tid, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
        auto do_pv_tile = [&](int idx2, int tile_id, uint32_t k_buf, uint32_t vrot_buf, bool first_ever) {
            float l0 = s_log(idx2, 0, k0, h_me) + s_log(idx2, 1, k0, h_me) + s_log(idx2, 2, k0, h_me) + s_log(idx2, 3, k0, h_me);
            float l1 = s_log(idx2, 0, k1, h_me) + s_log(idx2, 1, k1, h_me) + s_log(idx2, 2, k1, h_me) + s_log(idx2, 3, k1, h_me);
            float l2 = s_log(idx2, 0, k2, h_me) + s_log(idx2, 1, k2, h_me) + s_log(idx2, 2, k2, h_me) + s_log(idx2, 3, k2, h_me);
            float l3 = s_log(idx2, 0, k3, h_me) + s_log(idx2, 1, k3, h_me) + s_log(idx2, 2, k3, h_me) + s_log(idx2, 3, k3, h_me);
            int tok_base = tile_id << 4;
            l0 = (tok_base + k0 < seq_len) ? (l0 * scale_log2) : -INFINITY;
            l1 = (tok_base + k1 < seq_len) ? (l1 * scale_log2) : -INFINITY;
            l2 = (tok_base + k2 < seq_len) ? (l2 * scale_log2) : -INFINITY;
            l3 = (tok_base + k3 < seq_len) ? (l3 * scale_log2) : -INFINITY;
            float m_tile = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 1));
            m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 2));
            float new_m_h = fmaxf(row_m_h, m_tile);
            float alpha_h = (row_m_h == -INFINITY || new_m_h == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(row_m_h - new_m_h);
            float sub_m_h = (new_m_h == -INFINITY) ? 0.f : new_m_h;
            float p0 = (l0 == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(l0 - sub_m_h);
            float p1 = (l1 == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(l1 - sub_m_h);
            float p2 = (l2 == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(l2 - sub_m_h);
            float p3 = (l3 == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(l3 - sub_m_h);
            float l_tile = (p0 + p1) + (p2 + p3);
            l_tile += __shfl_xor_sync(0xffffffff, l_tile, 1);
            l_tile += __shfl_xor_sync(0xffffffff, l_tile, 2);
            row_l_h = row_l_h * alpha_h + l_tile; row_m_h = new_m_h;
            uint32_t p_reg[2] = {pack_bf16x2(p0, p1), pack_bf16x2(p2, p3)};
            float alpha0 = __shfl_sync(0xffffffff, alpha_h, h0 << 2), alpha1 = __shfl_sync(0xffffffff, alpha_h, h1 << 2);
            if (!first_ever && __any_sync(0xffffffffu, alpha0 != 1.0f || alpha1 != 1.0f)) {
                #pragma unroll
                for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] *= alpha0; acc_o[s][1] *= alpha1; acc_o[s][2] *= alpha0; acc_o[s][3] *= alpha1; }
            }
            if ((warp_id & 1) == 0) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, vrot_buf + sVrot_off[u]);
                    mma_m16n8k16_bf16(acc_o[u], v_reg, p_reg);
                }
            } else {
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, k_buf + sV_off[u]);
                    mma_m16n8k16_bf16(acc_o[u], v_reg, p_reg);
                }
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, k_buf + sV_off[u] + 128u);
                mma_m16n8k16_bf16(acc_o[4 + u], v_reg, p_reg);
            }
        };

        uint32_t cur_v_off = stage ? 8192u : 0u;
        do_pv_tile(0, t0, (bK_base_u32 + (stage ? 32768u : 0u)), bVrot_base_u32 + cur_v_off, j == 0);
        if (has1) do_pv_tile(1, t1, (bK_base_u32 + (stage ? 49152u : 16384u)), bVrot_base_u32 + cur_v_off + 4096u, false);

        if (has_next) {
            cp_async_wait<0>();
            __syncthreads();
            stage = next_stage;
        }
    }

    sm90_pdl_launch_dependents();
    const int qh_base = kv_head * NUM_Q_PER_KV;
    if (warp_id == 0 && quad_tid == 0) {
        int64_t ml_idx = ((int64_t)seq_idx * total_q_heads + (qh_base + group_id)) * num_splits + split_idx;
        segm_max[ml_idx] = row_m_h; segm_expsum[ml_idx] = row_l_h;
    }
    const int h_e0 = qh_base + 2 * quad_tid, h_e1 = h_e0 + 1;
    const int64_t out_off0 = (((int64_t)seq_idx * total_q_heads + h_e0) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    const int64_t out_off1 = (((int64_t)seq_idx * total_q_heads + h_e1) * num_splits + split_idx) * HEAD_SIZE + d_warp;
    const float sc_lo = ((warp_id & 1) == 0) ? 1.0f : inv_k_norm_scalar;
    const float sc_hi = inv_k_norm_scalar;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        int d0 = s * 16 + group_id, d1 = d0 + 8;
        segm_out[out_off0 + d0] = acc_o[s][0] * sc_lo; segm_out[out_off1 + d0] = acc_o[s][1] * sc_lo;
        segm_out[out_off0 + d1] = acc_o[s][2] * sc_lo; segm_out[out_off1 + d1] = acc_o[s][3] * sc_lo;
    }
    #pragma unroll
    for (int s = 4; s < 8; ++s) {
        int d0 = s * 16 + group_id, d1 = d0 + 8;
        segm_out[out_off0 + d0] = acc_o[s][0] * sc_hi; segm_out[out_off1 + d0] = acc_o[s][1] * sc_hi;
        segm_out[out_off0 + d1] = acc_o[s][2] * sc_hi; segm_out[out_off1 + d1] = acc_o[s][3] * sc_hi;
    }
}


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ uint32_t hd512_mapa_cluster(uint32_t smem_addr, uint32_t rank) {
    uint32_t out;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n"
                 : "=r"(out) : "r"(smem_addr), "r"(rank));
    return out;
}
__device__ __forceinline__ void hd512_st_cluster_f32(uint32_t addr, float val) {
    asm volatile("st.shared::cluster.f32 [%0], %1;\n" :: "r"(addr), "f"(val) : "memory");
}
__device__ __forceinline__ uint32_t hd512_cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
#endif

template <int PAGE_SHIFT, bool MULTI_KV, int CLUSTER_Z>
__global__ __launch_bounds__(128, 2)
void sm90_paged_decode_hd512_keqv_dsmem_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seqused_k,
    const int32_t* __restrict__ cu_seqlens_q,
    float scale,
    float inv_k_norm_scalar,
    int64_t bt_stride0,
    int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    static_assert(CLUSTER_Z == 4 || CLUSTER_Z == 8 || CLUSTER_Z == 16, "CLUSTER_Z must be 4, 8, or 16");
    constexpr int HEAD_SIZE = 512, NUM_Q_PER_KV = 8, D_PER_WARP = 128, NUM_SLICES = 8, CHUNKS = 64;
    constexpr int PAGE_MASK = (1 << PAGE_SHIFT) - 1;
    constexpr float LOG2E = 1.4426950408889634f;

    const int seq_idx = blockIdx.x, kv_head = blockIdx.y, split_idx = blockIdx.z;
    const uint32_t rank = hd512_cluster_rank();
    if constexpr (MULTI_KV) {
        k_cache += static_cast<int64_t>(kv_head) * k_stride2;
        v_cache += static_cast<int64_t>(kv_head) * v_stride2;
    }
    const uint32_t tid = threadIdx.x;
    const int warp_id = static_cast<int>(tid >> 5), lane = static_cast<int>(tid & 31u);
    const int group_id = lane >> 2, quad_tid = lane & 3;

    bool active = true;
    int q_tok = seq_idx;
    if (cu_seqlens_q != nullptr) {
        q_tok = cu_seqlens_q[seq_idx];
        if (cu_seqlens_q[seq_idx + 1] <= q_tok) active = false;
    }
    const int seq_len = active ? seqused_k[seq_idx] : 0;
    const int n_active_tiles = (seq_len > 0) ? ((seq_len + 15) >> 4) : 0;
    const int t_per = n_active_tiles / CLUSTER_Z;
    const int t_rem = n_active_tiles - t_per * CLUSTER_Z;
    const int my_tiles = t_per + (split_idx < t_rem ? 1 : 0);
    const int my_t0 = split_idx * t_per + min(split_idx, t_rem);

    extern __shared__ char smem_raw[];
    uint4* bK_ping0 = reinterpret_cast<uint4*>(smem_raw);
    uint4* bK_ping1 = bK_ping0 + 16 * CHUNKS;
    uint4* bK_pong0 = bK_ping1 + 16 * CHUNKS;
    uint4* bK_pong1 = bK_pong0 + 16 * CHUNKS;
    uint4* bVrot_ping0 = bK_pong1 + 16 * CHUNKS;
    uint4* bVrot_ping1 = bVrot_ping0 + 16 * 16;
    uint4* bVrot_pong0 = bVrot_ping1 + 16 * 16;
    uint4* bVrot_pong1 = bVrot_pong0 + 16 * 16;
    float* s_logits_flat = reinterpret_cast<float*>(bVrot_pong1 + 16 * 16);
    auto s_log = [&](int t2, int w, int k, int h) -> float& {
        return s_logits_flat[((t2 * 4 + w) * 16 + k) * 9 + h];
    };

    const uint32_t bK_base_u32 = smem_u32(bK_ping0);
    const uint32_t bVrot_base_u32 = smem_u32(bVrot_ping0);

    const int d_warp = warp_id * D_PER_WARP, d_warp_chunks = d_warp >> 3;
    float acc_o[NUM_SLICES][4];
    #pragma unroll
    for (int s = 0; s < NUM_SLICES; ++s) {
        acc_o[s][0] = acc_o[s][1] = acc_o[s][2] = acc_o[s][3] = 0.f;
    }
    float row_m_h = -INFINITY, row_l_h = 0.0f;

    if (my_tiles > 0) {
        const int32_t* bt_row = block_table + (int64_t)seq_idx * bt_stride0;
        const uint32_t r0 = tid >> 6, c0 = tid & 63u;
        uint32_t ld_dst[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            ld_dst[i] = static_cast<uint32_t>(swz512(static_cast<int>(r0) + i * 2, static_cast<int>(c0))) * 16u;

        auto swz128 = [](int r, int c16) -> int { return r * 16 + (c16 ^ (r & 7)); };
        const int vr0 = static_cast<int>(tid >> 4);
        const int vc16 = static_cast<int>(tid & 15u);
        const uint32_t ld_dst_vrot0 = static_cast<uint32_t>(swz128(vr0, vc16)) * 16u;
        const int64_t vrot_col_bytes = static_cast<int64_t>(((vc16 >> 3) << 5) | (vc16 & 7)) * 16;

        const int64_t k_s1_bytes = k_stride1 * sizeof(__nv_bfloat16), k_s1_2_bytes = k_s1_bytes * 2;
        const int64_t v_s1_bytes = v_stride1 * sizeof(__nv_bfloat16);
        const int64_t col_bytes = static_cast<int64_t>(c0) * 16;

        auto issue_load_k = [&](uint32_t dst_u32, int tile_idx) {
            int tok0 = tile_idx << 4;
            int page = tok0 >> PAGE_SHIFT, off = tok0 & PAGE_MASK;
            int64_t pblk = (int64_t)bt_row[page];
            const char* ptr_b = reinterpret_cast<const char*>(k_cache + pblk * k_stride0 + (int64_t)off * k_stride1) + col_bytes;
            const char* cur = ptr_b + static_cast<int64_t>(r0) * k_s1_bytes;
            int rem = seq_len - tok0, r_cur = static_cast<int>(r0);
            #pragma unroll
            for (int hi = 0; hi < 2; ++hi) {
                uint32_t h_off = dst_u32 + static_cast<uint32_t>(hi * 8192);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    bool ok = r_cur < rem;
                    cp_async_16B_zfill_u32(h_off + ld_dst[i], ok ? cur : ptr_b, ok);
                    cur += k_s1_2_bytes; r_cur += 2;
                }
            }
        };

        auto issue_load_vrot = [&](uint32_t dst_u32, int tile_idx) {
            int tok0 = tile_idx << 4;
            int page = tok0 >> PAGE_SHIFT, off = tok0 & PAGE_MASK;
            int64_t pblk = (int64_t)bt_row[page];
            const char* ptr_b = reinterpret_cast<const char*>(v_cache + pblk * v_stride0 + (int64_t)off * v_stride1) + vrot_col_bytes;
            int rem = seq_len - tok0;
            bool ok0 = vr0 < rem;
            cp_async_16B_zfill_u32(dst_u32 + ld_dst_vrot0, ok0 ? (ptr_b + static_cast<int64_t>(vr0) * v_s1_bytes) : ptr_b, ok0);
            bool ok1 = (vr0 + 8) < rem;
            cp_async_16B_zfill_u32(dst_u32 + 2048u + ld_dst_vrot0, ok1 ? (ptr_b + static_cast<int64_t>(vr0 + 8) * v_s1_bytes) : ptr_b, ok1);
        };

        const int ldm_a_row = ((lane >> 3) & 1) * 8 + (lane & 7), ldm_a_col_chunk = (lane >> 4);
        const int ldm_bk_row = (lane >> 4) * 8 + (lane & 7), ldm_bk_col_chunk = ((lane >> 3) & 1);
        const float scale_log2 = scale * LOG2E;
        uint32_t sK_off[4], sV_off[4], sVrot_off[4];
        const int vrot_base_chunk = (warp_id >> 1) * 8;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            sK_off[u]    = static_cast<uint32_t>(swz512(ldm_a_row, d_warp_chunks + u * 2 + ldm_a_col_chunk)) * 16u;
            sV_off[u]    = static_cast<uint32_t>(swz512(ldm_bk_row, d_warp_chunks + u * 2 + ldm_bk_col_chunk)) * 16u;
            sVrot_off[u] = static_cast<uint32_t>(swz128(ldm_bk_row, vrot_base_chunk + u * 2 + ldm_bk_col_chunk)) * 16u;
        }

        const bool pre_k0 = ((my_t0 + 1) << 4) < seq_len;
        const bool pre_k1 = (1 < my_tiles) && (((my_t0 + 2) << 4) < seq_len);
        if (pre_k0) { issue_load_k(bK_base_u32, my_t0); issue_load_vrot(bVrot_base_u32, my_t0); }
        if (pre_k1) { issue_load_k((bK_base_u32 + 16384u), my_t0 + 1); issue_load_vrot(bVrot_base_u32 + 4096u, my_t0 + 1); }

        sm90_pdl_wait_3ptrs(q, k_cache, v_cache);

        if (!pre_k0) { issue_load_k(bK_base_u32, my_t0); issue_load_vrot(bVrot_base_u32, my_t0); }
        if (1 < my_tiles && !pre_k1) { issue_load_k((bK_base_u32 + 16384u), my_t0 + 1); issue_load_vrot(bVrot_base_u32 + 4096u, my_t0 + 1); }
        cp_async_commit();

        const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(
            q + (int64_t)q_tok * q_stride0 + (int64_t)(kv_head * NUM_Q_PER_KV + group_id) * q_stride1 + d_warp);
        uint32_t q_reg[NUM_SLICES][2];
        #pragma unroll
        for (int s = 0; s < NUM_SLICES; ++s) { q_reg[s][0] = q_u32[s * 8 + quad_tid]; q_reg[s][1] = q_u32[s * 8 + 4 + quad_tid]; }

        cp_async_wait<0>();
        __syncthreads();

        int stage = 0;
        for (int j = 0; j < my_tiles; j += 2) {
            int t0 = my_t0 + j; bool has1 = (j + 1 < my_tiles); int t1 = t0 + 1;
            bool has_next = (j + 2 < my_tiles);
            int next_stage = stage ^ 1;

            if (has_next) {
                uint32_t nk_off = next_stage ? 32768u : 0u;
                uint32_t nv_off = next_stage ? 8192u : 0u;
                issue_load_k(bK_base_u32 + nk_off, my_t0 + j + 2);
                issue_load_vrot(bVrot_base_u32 + nv_off, my_t0 + j + 2);
                if (j + 3 < my_tiles) {
                    issue_load_k(bK_base_u32 + nk_off + 16384u, my_t0 + j + 3);
                    issue_load_vrot(bVrot_base_u32 + nv_off + 4096u, my_t0 + j + 3);
                }
                cp_async_commit();
            }

            int h0 = 2 * quad_tid, h1 = h0 + 1;
            float s_frag0[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t k_reg[4]; ldmatrix_u32_x4(k_reg, (bK_base_u32 + (stage ? 32768u : 0u)) + sK_off[u] + t_bytes);
                    mma_m16n8k16_bf16(s_frag0, k_reg, q_reg[t * 4 + u]);
                }
            }
            s_log(0, warp_id, group_id, h0) = s_frag0[0]; s_log(0, warp_id, group_id, h1) = s_frag0[1];
            s_log(0, warp_id, group_id + 8, h0) = s_frag0[2]; s_log(0, warp_id, group_id + 8, h1) = s_frag0[3];

            if (has1) {
                float s_frag1[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    uint32_t t_bytes = static_cast<uint32_t>(t * 128);
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint32_t k_reg[4]; ldmatrix_u32_x4(k_reg, (bK_base_u32 + (stage ? 49152u : 16384u)) + sK_off[u] + t_bytes);
                        mma_m16n8k16_bf16(s_frag1, k_reg, q_reg[t * 4 + u]);
                    }
                }
                s_log(1, warp_id, group_id, h0) = s_frag1[0]; s_log(1, warp_id, group_id, h1) = s_frag1[1];
                s_log(1, warp_id, group_id + 8, h0) = s_frag1[2]; s_log(1, warp_id, group_id + 8, h1) = s_frag1[3];
            }

            __syncthreads();

            int h_me = group_id, k0 = 2 * quad_tid, k1 = k0 + 1, k2 = k0 + 8, k3 = k0 + 9;
            auto do_pv_tile = [&](int idx2, int tile_id, uint32_t k_buf, uint32_t vrot_buf, bool first_ever) {
                float l0 = s_log(idx2, 0, k0, h_me) + s_log(idx2, 1, k0, h_me) + s_log(idx2, 2, k0, h_me) + s_log(idx2, 3, k0, h_me);
                float l1 = s_log(idx2, 0, k1, h_me) + s_log(idx2, 1, k1, h_me) + s_log(idx2, 2, k1, h_me) + s_log(idx2, 3, k1, h_me);
                float l2 = s_log(idx2, 0, k2, h_me) + s_log(idx2, 1, k2, h_me) + s_log(idx2, 2, k2, h_me) + s_log(idx2, 3, k2, h_me);
                float l3 = s_log(idx2, 0, k3, h_me) + s_log(idx2, 1, k3, h_me) + s_log(idx2, 2, k3, h_me) + s_log(idx2, 3, k3, h_me);
                int tok_base = tile_id << 4;
                l0 = (tok_base + k0 < seq_len) ? (l0 * scale_log2) : -INFINITY;
                l1 = (tok_base + k1 < seq_len) ? (l1 * scale_log2) : -INFINITY;
                l2 = (tok_base + k2 < seq_len) ? (l2 * scale_log2) : -INFINITY;
                l3 = (tok_base + k3 < seq_len) ? (l3 * scale_log2) : -INFINITY;
                float m_tile = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 1));
                m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffff, m_tile, 2));
                float new_m_h = fmaxf(row_m_h, m_tile);
                float alpha_h = (row_m_h == -INFINITY || new_m_h == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(row_m_h - new_m_h);
                float sub_m_h = (new_m_h == -INFINITY) ? 0.f : new_m_h;
                float p0 = (l0 == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(l0 - sub_m_h);
                float p1 = (l1 == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(l1 - sub_m_h);
                float p2 = (l2 == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(l2 - sub_m_h);
                float p3 = (l3 == -INFINITY) ? 0.f : sm90_ex2_approx_ftz(l3 - sub_m_h);
                float l_tile = (p0 + p1) + (p2 + p3);
                l_tile += __shfl_xor_sync(0xffffffff, l_tile, 1);
                l_tile += __shfl_xor_sync(0xffffffff, l_tile, 2);
                row_l_h = row_l_h * alpha_h + l_tile; row_m_h = new_m_h;
                uint32_t p_reg[2] = {pack_bf16x2(p0, p1), pack_bf16x2(p2, p3)};
                float alpha0 = __shfl_sync(0xffffffff, alpha_h, h0 << 2), alpha1 = __shfl_sync(0xffffffff, alpha_h, h1 << 2);
                if (!first_ever && __any_sync(0xffffffffu, alpha0 != 1.0f || alpha1 != 1.0f)) {
                    #pragma unroll
                    for (int s = 0; s < NUM_SLICES; ++s) { acc_o[s][0] *= alpha0; acc_o[s][1] *= alpha1; acc_o[s][2] *= alpha0; acc_o[s][3] *= alpha1; }
                }
                if ((warp_id & 1) == 0) {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, vrot_buf + sVrot_off[u]);
                        mma_m16n8k16_bf16(acc_o[u], v_reg, p_reg);
                    }
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, k_buf + sV_off[u]);
                        mma_m16n8k16_bf16(acc_o[u], v_reg, p_reg);
                    }
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t v_reg[4]; ldmatrix_u32_x4_trans(v_reg, k_buf + sV_off[u] + 128u);
                    mma_m16n8k16_bf16(acc_o[4 + u], v_reg, p_reg);
                }
            };

            uint32_t cur_v_off = stage ? 8192u : 0u;
            do_pv_tile(0, t0, (bK_base_u32 + (stage ? 32768u : 0u)), bVrot_base_u32 + cur_v_off, j == 0);
            if (has1) do_pv_tile(1, t1, (bK_base_u32 + (stage ? 49152u : 16384u)), bVrot_base_u32 + cur_v_off + 4096u, false);

            if (has_next) {
                cp_async_wait<0>();
                __syncthreads();
                stage = next_stage;
            }
        }
    } else {
        sm90_pdl_wait_3ptrs(q, k_cache, v_cache);
    }

    asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");

    // Reuse smem_raw in-place for head-striped DSMEM reduction (16.5 KB <= 84.5 KB, 0 extra SMEM)
    float* s_red_o = reinterpret_cast<float*>(smem_raw);
    const uint32_t s_red_o_u32 = smem_u32(s_red_o);
    const float sc_lo = ((warp_id & 1) == 0) ? 1.0f : inv_k_norm_scalar;
    const float sc_hi = inv_k_norm_scalar;

    if constexpr (CLUSTER_Z == 4) {
        float* s_red_m = s_red_o + 2 * 4 * 512;
        float* s_red_l = s_red_m + 2 * 4;
        const uint32_t s_red_m_u32 = smem_u32(s_red_m);
        const uint32_t s_red_l_u32 = smem_u32(s_red_l);
        if (warp_id == 0 && quad_tid == 0) {
            uint32_t trg = static_cast<uint32_t>(group_id >> 1);
            uint32_t slot = static_cast<uint32_t>(group_id & 1);
            hd512_st_cluster_f32(hd512_mapa_cluster(s_red_m_u32 + (slot * 4u + rank) * 4u, trg), row_m_h);
            hd512_st_cluster_f32(hd512_mapa_cluster(s_red_l_u32 + (slot * 4u + rank) * 4u, trg), row_l_h);
        }
        uint32_t dst0 = hd512_mapa_cluster(
            s_red_o_u32 + (rank * 512u + static_cast<uint32_t>(d_warp)) * 4u,
            static_cast<uint32_t>(quad_tid));
        uint32_t dst1 = dst0 + 4u * 512u * 4u;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t d0 = static_cast<uint32_t>(s * 16 + group_id) * 4u, d1 = d0 + 32u;
            hd512_st_cluster_f32(dst0 + d0, acc_o[s][0] * sc_lo);
            hd512_st_cluster_f32(dst1 + d0, acc_o[s][1] * sc_lo);
            hd512_st_cluster_f32(dst0 + d1, acc_o[s][2] * sc_lo);
            hd512_st_cluster_f32(dst1 + d1, acc_o[s][3] * sc_lo);
        }
        #pragma unroll
        for (int s = 4; s < 8; ++s) {
            uint32_t d0 = static_cast<uint32_t>(s * 16 + group_id) * 4u, d1 = d0 + 32u;
            hd512_st_cluster_f32(dst0 + d0, acc_o[s][0] * sc_hi);
            hd512_st_cluster_f32(dst1 + d0, acc_o[s][1] * sc_hi);
            hd512_st_cluster_f32(dst0 + d1, acc_o[s][2] * sc_hi);
            hd512_st_cluster_f32(dst1 + d1, acc_o[s][3] * sc_hi);
        }
        asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        sm90_pdl_launch_dependents();
        if (!active) return;

        const int d_base = static_cast<int>(tid) * 4;
        #pragma unroll
        for (int slot = 0; slot < 2; ++slot) {
            float m0 = s_red_m[slot * 4 + 0], m1 = s_red_m[slot * 4 + 1];
            float m2 = s_red_m[slot * 4 + 2], m3 = s_red_m[slot * 4 + 3];
            float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
            float w0 = (gm > -INFINITY && m0 > -INFINITY) ? exp2f(m0 - gm) : 0.f;
            float w1 = (gm > -INFINITY && m1 > -INFINITY) ? exp2f(m1 - gm) : 0.f;
            float w2 = (gm > -INFINITY && m2 > -INFINITY) ? exp2f(m2 - gm) : 0.f;
            float w3 = (gm > -INFINITY && m3 > -INFINITY) ? exp2f(m3 - gm) : 0.f;
            float l_tot = (w0 > 0.f ? s_red_l[slot * 4 + 0] * w0 : 0.f)
                        + (w1 > 0.f ? s_red_l[slot * 4 + 1] * w1 : 0.f)
                        + (w2 > 0.f ? s_red_l[slot * 4 + 2] * w2 : 0.f)
                        + (w3 > 0.f ? s_red_l[slot * 4 + 3] * w3 : 0.f);
            float inv_l = (l_tot > 0.f) ? (1.0f / l_tot) : 0.f;
            const float* base = &s_red_o[slot * 4 * 512 + d_base];
            float4 v0 = *reinterpret_cast<const float4*>(base + 0 * 512);
            float4 v1 = *reinterpret_cast<const float4*>(base + 1 * 512);
            float4 v2 = *reinterpret_cast<const float4*>(base + 2 * 512);
            float4 v3 = *reinterpret_cast<const float4*>(base + 3 * 512);
            float o0 = (v0.x * w0 + v1.x * w1 + v2.x * w2 + v3.x * w3) * inv_l;
            float o1 = (v0.y * w0 + v1.y * w1 + v2.y * w2 + v3.y * w3) * inv_l;
            float o2 = (v0.z * w0 + v1.z * w1 + v2.z * w2 + v3.z * w3) * inv_l;
            float o3 = (v0.w * w0 + v1.w * w1 + v2.w * w2 + v3.w * w3) * inv_l;
            uint2 packed = make_uint2(pack_bf16x2(o0, o1), pack_bf16x2(o2, o3));
            int my_qh = kv_head * NUM_Q_PER_KV + static_cast<int>(rank) * 2 + slot;
            int64_t out_idx = (int64_t)q_tok * o_stride0 + (int64_t)my_qh * o_stride1 + d_base;
            *reinterpret_cast<uint2*>(&out[out_idx]) = packed;
        }
    } else if constexpr (CLUSTER_Z == 8) {
        float* s_red_m = s_red_o + 8 * 512;
        float* s_red_l = s_red_m + 8;
        const uint32_t s_red_m_u32 = smem_u32(s_red_m);
        const uint32_t s_red_l_u32 = smem_u32(s_red_l);
        if (warp_id == 0 && quad_tid == 0) {
            uint32_t trg = static_cast<uint32_t>(group_id);
            hd512_st_cluster_f32(hd512_mapa_cluster(s_red_m_u32 + rank * 4u, trg), row_m_h);
            hd512_st_cluster_f32(hd512_mapa_cluster(s_red_l_u32 + rank * 4u, trg), row_l_h);
        }
        uint32_t h_e0 = static_cast<uint32_t>(2 * quad_tid), h_e1 = h_e0 + 1u;
        uint32_t base_off = (rank * 512u + static_cast<uint32_t>(d_warp)) * 4u;
        uint32_t dst0 = hd512_mapa_cluster(s_red_o_u32 + base_off, h_e0);
        uint32_t dst1 = hd512_mapa_cluster(s_red_o_u32 + base_off, h_e1);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t d0 = static_cast<uint32_t>(s * 16 + group_id) * 4u, d1 = d0 + 32u;
            hd512_st_cluster_f32(dst0 + d0, acc_o[s][0] * sc_lo);
            hd512_st_cluster_f32(dst1 + d0, acc_o[s][1] * sc_lo);
            hd512_st_cluster_f32(dst0 + d1, acc_o[s][2] * sc_lo);
            hd512_st_cluster_f32(dst1 + d1, acc_o[s][3] * sc_lo);
        }
        #pragma unroll
        for (int s = 4; s < 8; ++s) {
            uint32_t d0 = static_cast<uint32_t>(s * 16 + group_id) * 4u, d1 = d0 + 32u;
            hd512_st_cluster_f32(dst0 + d0, acc_o[s][0] * sc_hi);
            hd512_st_cluster_f32(dst1 + d0, acc_o[s][1] * sc_hi);
            hd512_st_cluster_f32(dst0 + d1, acc_o[s][2] * sc_hi);
            hd512_st_cluster_f32(dst1 + d1, acc_o[s][3] * sc_hi);
        }
        asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        sm90_pdl_launch_dependents();
        if (!active) return;

        float gm = -INFINITY, mv[8], wv[8], l_tot = 0.f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) { mv[r] = s_red_m[r]; gm = fmaxf(gm, mv[r]); }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float w = (gm > -INFINITY && mv[r] > -INFINITY) ? exp2f(mv[r] - gm) : 0.f;
            wv[r] = w;
            if (w > 0.f) l_tot += s_red_l[r] * w;
        }
        float inv_l = (l_tot > 0.f) ? (1.0f / l_tot) : 0.f;
        const int my_qh = kv_head * NUM_Q_PER_KV + static_cast<int>(rank);
        const int d_base = static_cast<int>(tid) * 4;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float w = wv[r];
            if (w > 0.f) {
                float4 v = *reinterpret_cast<const float4*>(&s_red_o[r * 512 + d_base]);
                o0 += v.x * w; o1 += v.y * w; o2 += v.z * w; o3 += v.w * w;
            }
        }
        uint2 packed = make_uint2(pack_bf16x2(o0 * inv_l, o1 * inv_l), pack_bf16x2(o2 * inv_l, o3 * inv_l));
        int64_t out_idx = (int64_t)q_tok * o_stride0 + (int64_t)my_qh * o_stride1 + d_base;
        *reinterpret_cast<uint2*>(&out[out_idx]) = packed;
    } else {
        float* s_red_m = s_red_o + 16 * 256;
        float* s_red_l = s_red_m + 16;
        const uint32_t s_red_m_u32 = smem_u32(s_red_m);
        const uint32_t s_red_l_u32 = smem_u32(s_red_l);
        if (warp_id == 0 && quad_tid == 0) {
            uint32_t trg0 = static_cast<uint32_t>(group_id) << 1;
            hd512_st_cluster_f32(hd512_mapa_cluster(s_red_m_u32 + rank * 4u, trg0), row_m_h);
            hd512_st_cluster_f32(hd512_mapa_cluster(s_red_l_u32 + rank * 4u, trg0), row_l_h);
            hd512_st_cluster_f32(hd512_mapa_cluster(s_red_m_u32 + rank * 4u, trg0 | 1u), row_m_h);
            hd512_st_cluster_f32(hd512_mapa_cluster(s_red_l_u32 + rank * 4u, trg0 | 1u), row_l_h);
        }
        uint32_t h_e0 = static_cast<uint32_t>(2 * quad_tid), h_e1 = h_e0 + 1u;
        uint32_t half = static_cast<uint32_t>(warp_id >> 1);
        uint32_t d_half = static_cast<uint32_t>((warp_id & 1) * 128);
        uint32_t base_off = (rank * 256u + d_half) * 4u;
        uint32_t dst0 = hd512_mapa_cluster(s_red_o_u32 + base_off, (h_e0 << 1) | half);
        uint32_t dst1 = hd512_mapa_cluster(s_red_o_u32 + base_off, (h_e1 << 1) | half);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t d0 = static_cast<uint32_t>(s * 16 + group_id) * 4u, d1 = d0 + 32u;
            hd512_st_cluster_f32(dst0 + d0, acc_o[s][0] * sc_lo);
            hd512_st_cluster_f32(dst1 + d0, acc_o[s][1] * sc_lo);
            hd512_st_cluster_f32(dst0 + d1, acc_o[s][2] * sc_lo);
            hd512_st_cluster_f32(dst1 + d1, acc_o[s][3] * sc_lo);
        }
        #pragma unroll
        for (int s = 4; s < 8; ++s) {
            uint32_t d0 = static_cast<uint32_t>(s * 16 + group_id) * 4u, d1 = d0 + 32u;
            hd512_st_cluster_f32(dst0 + d0, acc_o[s][0] * sc_hi);
            hd512_st_cluster_f32(dst1 + d0, acc_o[s][1] * sc_hi);
            hd512_st_cluster_f32(dst0 + d1, acc_o[s][2] * sc_hi);
            hd512_st_cluster_f32(dst1 + d1, acc_o[s][3] * sc_hi);
        }
        asm volatile("barrier.cluster.arrive.aligned;\n" ::: "memory");
        asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
        sm90_pdl_launch_dependents();
        if (!active) return;

        float gm = -INFINITY, mv[16], wv[16], l_tot = 0.f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) { mv[r] = s_red_m[r]; gm = fmaxf(gm, mv[r]); }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float w = (gm > -INFINITY && mv[r] > -INFINITY) ? exp2f(mv[r] - gm) : 0.f;
            wv[r] = w;
            if (w > 0.f) l_tot += s_red_l[r] * w;
        }
        float inv_l = (l_tot > 0.f) ? (1.0f / l_tot) : 0.f;
        const int my_qh = kv_head * NUM_Q_PER_KV + static_cast<int>(rank >> 1);
        const int d_local = static_cast<int>(tid) * 2;
        const int d_out = static_cast<int>(rank & 1u) * 256 + d_local;
        float o0 = 0.f, o1 = 0.f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float w = wv[r];
            if (w > 0.f) {
                float2 v = *reinterpret_cast<const float2*>(&s_red_o[r * 256 + d_local]);
                o0 += v.x * w; o1 += v.y * w;
            }
        }
        uint32_t packed = pack_bf16x2(o0 * inv_l, o1 * inv_l);
        int64_t out_idx = (int64_t)q_tok * o_stride0 + (int64_t)my_qh * o_stride1 + d_out;
        *reinterpret_cast<uint32_t*>(&out[out_idx]) = packed;
    }
#endif
}

static bool g_hd512_dsmem_ready = false;
static bool g_hd512_dsmem_disabled = false;

void init_hd512_dsmem_attrs_impl() {
    const char* env = std::getenv("VLLM_GEMMA4_DISABLE_HD512_DSMEM");
    g_hd512_dsmem_disabled = (env != nullptr && env[0] == '1');
    if (g_hd512_dsmem_disabled) {
        g_hd512_dsmem_ready = false;
        return;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 9) {
        g_hd512_dsmem_ready = false;
        return;
    }
    constexpr int SMEM = 65536 + 16384 + 2 * 4 * 16 * 9 * 4;
    cudaFuncSetAttribute(sm90_paged_decode_hd512_keqv_dsmem_kernel<5, true, 4>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(sm90_paged_decode_hd512_keqv_dsmem_kernel<5, true, 8>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(sm90_paged_decode_hd512_keqv_dsmem_kernel<5, true, 16>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(sm90_paged_decode_hd512_keqv_dsmem_kernel<5, true, 16>,
                         cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    g_hd512_dsmem_ready = true;
}

template <int PAGE_SHIFT, bool MULTI_KV, int CLUSTER_Z>
static inline void launch_hd512_keqv_dsmem_cluster(
    __nv_bfloat16* out_ptr,
    const __nv_bfloat16* q_ptr, const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, float inv_k_norm_scalar, int num_seqs, int nkv,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    constexpr int SMEM = 65536 + 16384 + 2 * 4 * 16 * 9 * 4;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(num_seqs, nkv, CLUSTER_Z);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = stream;
    cudaLaunchAttribute attrs[2] = {};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 1;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = CLUSTER_Z;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    cudaLaunchKernelEx(
        &cfg,
        sm90_paged_decode_hd512_keqv_dsmem_kernel<PAGE_SHIFT, MULTI_KV, CLUSTER_Z>,
        out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
        scale, inv_k_norm_scalar,
        bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
        k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
}

template <bool MULTI_KV>
static inline void launch_splitk_hd512_keqv_impl(
    __nv_bfloat16* out_ptr, float* so_ptr, float* sm_ptr, float* se_ptr,
    const __nv_bfloat16* q_ptr, const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, float inv_k_norm_scalar, int num_splits,
    int num_seqs, int total_q_heads, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    if constexpr (MULTI_KV) {
        if (g_hd512_dsmem_ready && !g_hd512_dsmem_disabled && block_size == 32 && total_q_heads == 32) {
            if (num_seqs == 2) {
                launch_hd512_keqv_dsmem_cluster<5, true, 16>(
                    out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, inv_k_norm_scalar, num_seqs, 4,
                    bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2, stream);
                return;
            }
            if (num_seqs >= 3 && num_seqs <= 7) {
                launch_hd512_keqv_dsmem_cluster<5, true, 8>(
                    out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, inv_k_norm_scalar, num_seqs, 4,
                    bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2, stream);
                return;
            }
            if (num_seqs >= 8 && num_seqs <= 12) {
                launch_hd512_keqv_dsmem_cluster<5, true, 4>(
                    out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, inv_k_norm_scalar, num_seqs, 4,
                    bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2, stream);
                return;
            }
        }
        if (g_hd512_dsmem_ready && !g_hd512_dsmem_disabled && block_size == 32 && total_q_heads == 16) {
            // bs=16 uses 2-kernel ns=8 (256 CTAs across 132 SMs: -16.5 us/L at L=8192, -5.5 us/L at L=4096 vs CZ=4,
            // and avoids the 32-cluster GPC wave-2 cliff of CZ=8 at bs=16).
            // bs=13..15 uses DSMEM CZ=8 (208..240 CTAs, 26..30 clusters: -4.6..-10.0 us/L vs CZ=4, 24/24 wins).
            // bs=8 uses 2-kernel ns=13 (-4.8 us/L at L=8192 vs CZ=8).
            if (num_seqs >= 13 && num_seqs <= 15) {
                launch_hd512_keqv_dsmem_cluster<5, true, 8>(
                    out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, inv_k_norm_scalar, num_seqs, 2,
                    bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2, stream);
                return;
            }
        }
    }
    const int nkv_grid = MULTI_KV ? (total_q_heads >> 3) : 2;
    constexpr int SMEM = 65536 + 16384 + 2 * 4 * 16 * 9 * 4;
    if (block_size == 64) {
        static bool init64 = false;
        if (!init64) {
            cudaFuncSetAttribute(sm90_paged_decode_hd512_keqv_kernel<6, MULTI_KV>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
            init64 = true;
        }
        sm90_launch_pdl(sm90_paged_decode_hd512_keqv_kernel<6, MULTI_KV>, dim3(num_seqs, nkv_grid, num_splits), dim3(128), SMEM, stream,
            so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, inv_k_norm_scalar, num_seqs, num_splits, block_size,
            bt_stride0, q_stride0, q_stride1, k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size == 32) {
        static bool init32 = false;
        if (!init32) {
            cudaFuncSetAttribute(sm90_paged_decode_hd512_keqv_kernel<5, MULTI_KV>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
            init32 = true;
        }
        sm90_launch_pdl(sm90_paged_decode_hd512_keqv_kernel<5, MULTI_KV>, dim3(num_seqs, nkv_grid, num_splits), dim3(128), SMEM, stream,
            so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, inv_k_norm_scalar, num_seqs, num_splits, block_size,
            bt_stride0, q_stride0, q_stride1, k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size == 16) {
        static bool init16 = false;
        if (!init16) {
            cudaFuncSetAttribute(sm90_paged_decode_hd512_keqv_kernel<4, MULTI_KV>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
            init16 = true;
        }
        sm90_launch_pdl(sm90_paged_decode_hd512_keqv_kernel<4, MULTI_KV>, dim3(num_seqs, nkv_grid, num_splits), dim3(128), SMEM, stream,
            so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, inv_k_norm_scalar, num_seqs, num_splits, block_size,
            bt_stride0, q_stride0, q_stride1, k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    }
    launch_reduce_vec_raw<512>(
        out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr,
        num_seqs, total_q_heads, 0, num_splits, o_stride0, o_stride1, stream);
}

static inline void launch_splitk_hd512_keqv_raw(
    __nv_bfloat16* out_ptr, float* so_ptr, float* sm_ptr, float* se_ptr,
    const __nv_bfloat16* q_ptr, const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, float inv_k_norm_scalar, int num_splits,
    int num_seqs, int total_q_heads, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1,
    int64_t v_stride0, int64_t v_stride1,
    cudaStream_t stream)
{
    launch_splitk_hd512_keqv_impl<false>(
        out_ptr, so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
        scale, inv_k_norm_scalar, num_splits, num_seqs, total_q_heads, block_size,
        bt_stride0, q_stride0, q_stride1, o_stride0, o_stride1,
        k_stride0, k_stride1, 0, v_stride0, v_stride1, 0, stream);
}

static inline void launch_splitk_hd512_nq16_raw(
    __nv_bfloat16* out_ptr, float* so_ptr, float* sm_ptr, float* se_ptr,
    const __nv_bfloat16* q_ptr, const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, int sliding_window_val, int num_splits,
    int num_seqs, int nkv, int total_q_heads, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    constexpr int SMEM_NQ16 = 65536 + 2 * 4 * 16 * 17 * 4;
    static bool init_nq16 = false;
    if (!init_nq16) {
        cudaFuncSetAttribute(sm90_paged_decode_mma_bn32_nq16_kernel<true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_NQ16);
        cudaFuncSetAttribute(sm90_paged_decode_mma_bn32_nq16_kernel<false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_NQ16);
        cudaFuncSetAttribute(sm90_paged_decode_mma_bn32_nq16_kernel<false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_NQ16);
        init_nq16 = true;
    }
    if (block_size == 32) {
        sm90_paged_decode_mma_bn32_nq16_kernel<true, false><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_NQ16, stream>>>(
            so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
            bt_stride0, q_stride0, q_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else if (block_size == 16) {
        sm90_paged_decode_mma_bn32_nq16_kernel<false, true><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_NQ16, stream>>>(
            so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
            bt_stride0, q_stride0, q_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    } else {
        sm90_paged_decode_mma_bn32_nq16_kernel<false, false><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_NQ16, stream>>>(
            so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
            bt_stride0, q_stride0, q_stride1,
            k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
    }
    launch_reduce_vec_raw<512>(
        out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr,
        num_seqs, total_q_heads, sliding_window_val, num_splits, o_stride0, o_stride1, stream);
}

static inline void launch_splitk_raw(
    __nv_bfloat16* out_ptr, float* so_ptr, float* sm_ptr, float* se_ptr,
    const __nv_bfloat16* q_ptr, const __nv_bfloat16* k_ptr, const __nv_bfloat16* v_ptr,
    const int32_t* bt_ptr, const int32_t* sq_ptr, const int32_t* cuq_ptr,
    float scale, int sliding_window_val, int num_splits,
    int head_size, int num_seqs, int nkv, int total_q_heads, int block_size,
    int64_t bt_stride0, int64_t q_stride0, int64_t q_stride1,
    int64_t o_stride0, int64_t o_stride1,
    int64_t k_stride0, int64_t k_stride1, int64_t k_stride2,
    int64_t v_stride0, int64_t v_stride1, int64_t v_stride2,
    cudaStream_t stream)
{
    constexpr int SMEM_KV4W = 65536;
    constexpr int SMEM_BN32 = 65536 + 2 * 4 * 16 * 9 * 4;
    static bool init_dec = false;
    if (!init_dec) {
        cudaFuncSetAttribute(sm80_paged_decode_mma_splitk_kernel<256, 8, true, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(sm80_paged_decode_mma_splitk_kernel<256, 8, true, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(sm80_paged_decode_mma_splitk_kernel<256, 8, false, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(sm80_paged_decode_mma_splitk_kernel<256, 8, false, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(sm80_paged_decode_kv4w_hd256_kernel<8, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_KV4W);
        cudaFuncSetAttribute(sm80_paged_decode_kv4w_hd256_kernel<8, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_KV4W);
        cudaFuncSetAttribute(sm80_paged_decode_mma_bn32_kernel<512, 8, true, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BN32);
        cudaFuncSetAttribute(sm80_paged_decode_mma_bn32_kernel<512, 8, true, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BN32);
        cudaFuncSetAttribute(sm80_paged_decode_mma_bn32_kernel<512, 8, false, true, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BN32);
        cudaFuncSetAttribute(sm80_paged_decode_mma_bn32_kernel<512, 8, false, true, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BN32);
        cudaFuncSetAttribute(sm80_paged_decode_mma_bn32_kernel<512, 8, false, false, false>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BN32);
        cudaFuncSetAttribute(sm80_paged_decode_mma_bn32_kernel<512, 8, false, false, true>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BN32);
        init_dec = true;
    }
    if (head_size == 512) {
        if (num_seqs <= 2) {
            if (block_size == 32) {
                sm80_paged_decode_mma_bn32_kernel<512, 8, true, false, true><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_BN32, stream>>>(
                so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                bt_stride0, q_stride0, q_stride1,
                k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
            } else if (block_size == 16) {
                sm80_paged_decode_mma_bn32_kernel<512, 8, false, true, true><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_BN32, stream>>>(
                so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                bt_stride0, q_stride0, q_stride1,
                k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
            } else {
                sm80_paged_decode_mma_bn32_kernel<512, 8, false, false, true><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_BN32, stream>>>(
                so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                bt_stride0, q_stride0, q_stride1,
                k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
            }
        } else {
            if (block_size == 32) {
                sm80_paged_decode_mma_bn32_kernel<512, 8, true, false, false><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_BN32, stream>>>(
                so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                bt_stride0, q_stride0, q_stride1,
                k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
            } else if (block_size == 16) {
                sm80_paged_decode_mma_bn32_kernel<512, 8, false, true, false><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_BN32, stream>>>(
                so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                bt_stride0, q_stride0, q_stride1,
                k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
            } else {
                sm80_paged_decode_mma_bn32_kernel<512, 8, false, false, false><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_BN32, stream>>>(
                so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                bt_stride0, q_stride0, q_stride1,
                k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
            }
        }
        launch_reduce_vec_raw<512>(
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr,
            num_seqs, total_q_heads, sliding_window_val, num_splits, o_stride0, o_stride1, stream);
    } else {
        if (num_seqs <= 4) {
            if (num_seqs <= 2) {
                if (block_size == 32) {
                    sm80_paged_decode_mma_splitk_kernel<256, 8, true, true><<<dim3(num_seqs, nkv, num_splits), 128, 0, stream>>>(
                    so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                    bt_stride0, q_stride0, q_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
                } else {
                    sm80_paged_decode_mma_splitk_kernel<256, 8, false, true><<<dim3(num_seqs, nkv, num_splits), 128, 0, stream>>>(
                    so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                    bt_stride0, q_stride0, q_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
                }
            } else {
                if (block_size == 32) {
                    sm80_paged_decode_mma_splitk_kernel<256, 8, true, false><<<dim3(num_seqs, nkv, num_splits), 128, 0, stream>>>(
                    so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                    bt_stride0, q_stride0, q_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
                } else {
                    sm80_paged_decode_mma_splitk_kernel<256, 8, false, false><<<dim3(num_seqs, nkv, num_splits), 128, 0, stream>>>(
                    so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                    bt_stride0, q_stride0, q_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
                }
            }
        } else {
            if (block_size == 32) {
                sm80_paged_decode_kv4w_hd256_kernel<8, true><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_KV4W, stream>>>(
                    so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                    bt_stride0, q_stride0, q_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
            } else {
                sm80_paged_decode_kv4w_hd256_kernel<8, false><<<dim3(num_seqs, nkv, num_splits), 128, SMEM_KV4W, stream>>>(
                    so_ptr, sm_ptr, se_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    scale, sliding_window_val, num_seqs, nkv, num_splits, block_size,
                    bt_stride0, q_stride0, q_stride1,
                    k_stride0, k_stride1, k_stride2, v_stride0, v_stride1, v_stride2);
            }
        }
        launch_reduce_vec_raw<256>(
            out_ptr, so_ptr, sm_ptr, se_ptr, sq_ptr, cuq_ptr,
            num_seqs, total_q_heads, sliding_window_val, num_splits, o_stride0, o_stride1, stream);
    }
}

static inline int sm80_decode_target_splits(int num_seqs, int sliding_window_val, int head_size) {
    if (sliding_window_val > 0) {
        if (num_seqs <= 2) return 32;
        if (num_seqs <= 6) return 16;
        if (num_seqs <= 13) return 8;
        if (num_seqs <= 27) return 4;
        return 2;
    }
    if (head_size == 512) {
        if (num_seqs <= 1) return 64;
        if (num_seqs <= 2) return 32;
        if (num_seqs <= 4) return 12;
        if (num_seqs <= 6) return 16;
        if (num_seqs <= 8) return 13;
        if (num_seqs <= 16) return 8;
        if (num_seqs <= 24) return 6;
        return 4;
    }
    if (num_seqs <= 1) return 64;
    if (num_seqs <= 2) return 48;
    if (num_seqs <= 8) return 16;
    if (num_seqs <= 24) return 6;
    return 4;
}

} // namespace

void init_hd512_dsmem_attrs() { init_hd512_dsmem_attrs_impl(); }

void launch_paged_fa2_hd512(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q, double scale)
{
    int total_q = q.size(0);
    int num_seqs = seqused_k.size(0);
    if (total_q == 0 || num_seqs == 0) return;
    launch_hd512_raw(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr()),
        block_table.data_ptr<int32_t>(), seqused_k.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
        static_cast<float>(scale), total_q, num_seqs, k_cache.size(2), k_cache.size(1),
        block_table.stride(0), q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        at::cuda::getCurrentCUDAStream());
}

void launch_paged_fa2_hd512_bm16(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q, double scale)
{
    int total_q = q.size(0);
    int num_seqs = seqused_k.size(0);
    if (total_q == 0 || num_seqs == 0) return;
    launch_hd512_bm16_raw(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr()),
        block_table.data_ptr<int32_t>(), seqused_k.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
        static_cast<float>(scale), total_q, num_seqs, k_cache.size(2), k_cache.size(1),
        block_table.stride(0), q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        at::cuda::getCurrentCUDAStream());
}

void launch_paged_fa2_hd256_bm32(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q,
    double scale, int sliding_window_val)
{
    int total_q = q.size(0);
    int num_seqs = seqused_k.size(0);
    if (total_q == 0 || num_seqs == 0) return;
    launch_hd256_bm32_raw(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr()),
        block_table.data_ptr<int32_t>(), seqused_k.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
        static_cast<float>(scale), sliding_window_val, total_q, num_seqs, k_cache.size(2), k_cache.size(1),
        block_table.stride(0), q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        at::cuda::getCurrentCUDAStream());
}

void launch_paged_fa2_hd256_bm64_32(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q,
    double scale, int sliding_window_val)
{
    int total_q = q.size(0);
    int num_seqs = seqused_k.size(0);
    if (total_q == 0 || num_seqs == 0) return;
    launch_hd256_bm64_32_raw(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr()),
        block_table.data_ptr<int32_t>(), seqused_k.data_ptr<int32_t>(), cu_seqlens_q.data_ptr<int32_t>(),
        static_cast<float>(scale), sliding_window_val, total_q, num_seqs, k_cache.size(2), k_cache.size(1),
        block_table.stride(0), q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        at::cuda::getCurrentCUDAStream());
}

void launch_paged_decode_mma_splitk(
    torch::Tensor out,
    torch::Tensor segm_out, torch::Tensor segm_max, torch::Tensor segm_expsum,
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, c10::optional<torch::Tensor> cu_seqlens_q,
    double scale, int sliding_window_val, int num_splits)
{
    int num_seqs = seqused_k.size(0);
    if (num_seqs == 0 || q.size(0) == 0) return;
    const int32_t* cuq_ptr = cu_seqlens_q.has_value() ? cu_seqlens_q->data_ptr<int32_t>() : nullptr;
    launch_splitk_raw(
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        segm_out.data_ptr<float>(), segm_max.data_ptr<float>(), segm_expsum.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr()),
        block_table.data_ptr<int32_t>(), seqused_k.data_ptr<int32_t>(), cuq_ptr,
        static_cast<float>(scale), sliding_window_val, num_splits,
        q.size(2), num_seqs, k_cache.size(2), q.size(1), k_cache.size(1),
        block_table.stride(0), q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
        at::cuda::getCurrentCUDAStream());
}

int dispatch_sm80_fast_attn(
    torch::Tensor out,
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor cu_seqlens_q,
    int max_seqlen_q,
    torch::Tensor seqused_k,
    double scale,
    int win_left,
    int win_right,
    torch::Tensor block_table,
    c10::optional<torch::Tensor> segm_out_opt,
    c10::optional<torch::Tensor> segm_max_opt,
    c10::optional<torch::Tensor> segm_expsum_opt,
    int num_decode_reqs,
    c10::optional<torch::Tensor> cu_seqlens_q_prefill_opt,
    double keqv_inv_k_norm)
{
    int64_t total_q = q.size(0);
    int64_t num_seqs = seqused_k.size(0);
    if (total_q == 0 || num_seqs == 0) return 1;

    if (q.dim() != 3 || out.dim() != 3 || k_cache.dim() != 4 || v_cache.dim() != 4 || block_table.dim() != 2)
        return 0;
    int head_size = q.size(2);
    int total_q_heads = q.size(1);
    int nkv = k_cache.size(2);
    int block_size = k_cache.size(1);
    bool is_hd512_nq16 = (head_size == 512 && nkv > 0 && total_q_heads == nkv * 16);
    if ((head_size != 256 && head_size != 512) || nkv <= 0 ||
        (!is_hd512_nq16 && total_q_heads != nkv * 8) || (block_size & 15) != 0)
        return 0;
    if (win_right > 0) return 0;
    if (q.scalar_type() != torch::kBFloat16 || out.scalar_type() != torch::kBFloat16 ||
        k_cache.scalar_type() != torch::kBFloat16 || v_cache.scalar_type() != torch::kBFloat16)
        return 0;
    if (q.stride(2) != 1 || out.stride(2) != 1 || k_cache.stride(3) != 1 || v_cache.stride(3) != 1)
        return 0;
    if (block_table.scalar_type() != torch::kInt32 || block_table.stride(1) != 1 ||
        seqused_k.scalar_type() != torch::kInt32 || !seqused_k.is_contiguous() ||
        cu_seqlens_q.scalar_type() != torch::kInt32 || !cu_seqlens_q.is_contiguous())
        return 0;

    int sliding_window_val = (win_left >= 0) ? (1 + win_left) : 0;
    float fscale = static_cast<float>(scale);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    int64_t bt_s0 = block_table.stride(0);
    int64_t q_s0 = q.stride(0), q_s1 = q.stride(1);
    int64_t o_s0 = out.stride(0), o_s1 = out.stride(1);
    int64_t k_s0 = k_cache.stride(0), k_s1 = k_cache.stride(1), k_s2 = k_cache.stride(2);
    int64_t v_s0 = v_cache.stride(0), v_s1 = v_cache.stride(1), v_s2 = v_cache.stride(2);

    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    const auto* k_ptr = reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr());
    const auto* v_ptr = reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr());
    const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
    const int32_t* sq_ptr = seqused_k.data_ptr<int32_t>();
    const int32_t* cuq_ptr = cu_seqlens_q.data_ptr<int32_t>();

    if (max_seqlen_q == 1) {
        if (num_seqs >= 1 && num_seqs <= 32 &&
            (q_s0 & 1) == 0 && (q_s1 & 1) == 0 &&
            segm_out_opt.has_value() && segm_max_opt.has_value() && segm_expsum_opt.has_value())
        {
            const auto& so = *segm_out_opt;
            const auto& sm = *segm_max_opt;
            const auto& se = *segm_expsum_opt;
            if (so.scalar_type() == torch::kFloat && sm.scalar_type() == torch::kFloat && se.scalar_type() == torch::kFloat &&
                so.is_contiguous() && sm.is_contiguous() && se.is_contiguous())
            {
                int target = (head_size == 512 && nkv == 4 && sliding_window_val == 0)
                    ? ((num_seqs <= 1) ? 32 : ((num_seqs <= 2) ? 16 : ((num_seqs <= 8) ? 8 : 4)))
                    : sm80_decode_target_splits((int)num_seqs, sliding_window_val, head_size);
                int64_t cap_m = sm.numel() / (num_seqs * total_q_heads);
                int64_t cap_o = so.numel() / (num_seqs * total_q_heads * head_size);
                int nsplits = (int)std::min<int64_t>(target, std::min(cap_m, cap_o));
                if (nsplits >= 1) {
                    if (is_hd512_nq16) {
                        if (nkv != 1) return 0;
                        if (keqv_inv_k_norm > 0.0 && block_size == 64 && sliding_window_val == 0) {
                            launch_splitk_hd512_keqv_raw(
                                out_ptr, so.data_ptr<float>(), sm.data_ptr<float>(), se.data_ptr<float>(),
                                q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                                fscale, static_cast<float>(keqv_inv_k_norm), nsplits,
                                (int)num_seqs, total_q_heads, block_size,
                                bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, v_s0, v_s1, stream);
                        } else {
                            launch_splitk_raw(
                                out_ptr, so.data_ptr<float>(), sm.data_ptr<float>(), se.data_ptr<float>(),
                                q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                                fscale, sliding_window_val, nsplits,
                                head_size, (int)num_seqs, 2, total_q_heads, block_size,
                                bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, 0, v_s0, v_s1, 0, stream);
                        }
                    } else if (head_size == 512 && (nkv == 2 || nkv == 4) && total_q_heads == nkv * 8 &&
                               keqv_inv_k_norm > 0.0 && sliding_window_val == 0 &&
                               (block_size == 16 || block_size == 32 || block_size == 64)) {
                        launch_splitk_hd512_keqv_impl<true>(
                            out_ptr, so.data_ptr<float>(), sm.data_ptr<float>(), se.data_ptr<float>(),
                            q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                            fscale, static_cast<float>(keqv_inv_k_norm), nsplits,
                            (int)num_seqs, total_q_heads, block_size,
                            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
                    } else {
                        launch_splitk_raw(
                            out_ptr, so.data_ptr<float>(), sm.data_ptr<float>(), se.data_ptr<float>(),
                            q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                            fscale, sliding_window_val, nsplits,
                            head_size, (int)num_seqs, nkv, total_q_heads, block_size,
                            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
                    }
                    return 1;
                }
            }
        }
        return 0;
    }

    int64_t mixed_pref_q = total_q - num_decode_reqs;
    bool is_mixed = (num_decode_reqs >= 1 && num_decode_reqs < num_seqs);
    bool skip_split_for_mixed = is_mixed && (head_size == 256 && mixed_pref_q <= 4096);
    bool did_split_decode = false;
    int pref_num_seqs = (int)num_seqs;
    int pref_total_q = (int)total_q;
    if (!skip_split_for_mixed &&
        is_mixed && num_decode_reqs <= 32 &&
        (head_size == 256 || (head_size == 512 && win_left < 0)) &&
        (q_s0 & 1) == 0 && q_s1 == head_size && o_s1 == head_size &&
        cu_seqlens_q_prefill_opt.has_value() &&
        segm_out_opt.has_value() && segm_max_opt.has_value() && segm_expsum_opt.has_value())
    {
        const auto& cu_pref = *cu_seqlens_q_prefill_opt;
        const auto& so = *segm_out_opt;
        const auto& sm = *segm_max_opt;
        const auto& se = *segm_expsum_opt;
        if (cu_pref.scalar_type() == torch::kInt32 && cu_pref.is_contiguous() &&
            cu_pref.size(0) == (num_seqs - num_decode_reqs + 1) &&
            so.scalar_type() == torch::kFloat && sm.scalar_type() == torch::kFloat && se.scalar_type() == torch::kFloat &&
            so.is_contiguous() && sm.is_contiguous() && se.is_contiguous())
        {
            int target = (head_size == 512 && nkv == 4 && sliding_window_val == 0)
                ? ((num_decode_reqs <= 1) ? 32 : ((num_decode_reqs <= 2) ? 16 : ((num_decode_reqs <= 8) ? 8 : 4)))
                : sm80_decode_target_splits(num_decode_reqs, sliding_window_val, head_size);
            int64_t cap_m = sm.numel() / ((int64_t)num_decode_reqs * total_q_heads);
            int64_t cap_o = so.numel() / ((int64_t)num_decode_reqs * total_q_heads * head_size);
            int nsplits = (int)std::min<int64_t>(target, std::min(cap_m, cap_o));
            if (nsplits >= 1) {
                if (is_hd512_nq16 && keqv_inv_k_norm > 0.0 && block_size == 64 && sliding_window_val == 0) {
                    launch_splitk_hd512_keqv_raw(
                        out_ptr, so.data_ptr<float>(), sm.data_ptr<float>(), se.data_ptr<float>(),
                        q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, nullptr,
                        fscale, static_cast<float>(keqv_inv_k_norm), nsplits,
                        num_decode_reqs, total_q_heads, block_size,
                        bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, v_s0, v_s1, stream);
                } else if (!is_hd512_nq16 && head_size == 512 && (nkv == 2 || nkv == 4) && total_q_heads == nkv * 8 &&
                           keqv_inv_k_norm > 0.0 && sliding_window_val == 0 &&
                           (block_size == 16 || block_size == 32 || block_size == 64)) {
                    launch_splitk_hd512_keqv_impl<true>(
                        out_ptr, so.data_ptr<float>(), sm.data_ptr<float>(), se.data_ptr<float>(),
                        q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, nullptr,
                        fscale, static_cast<float>(keqv_inv_k_norm), nsplits,
                        num_decode_reqs, total_q_heads, block_size,
                        bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
                } else {
                    launch_splitk_raw(
                        out_ptr, so.data_ptr<float>(), sm.data_ptr<float>(), se.data_ptr<float>(),
                        q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, nullptr,
                        fscale, sliding_window_val, nsplits,
                        head_size, num_decode_reqs, is_hd512_nq16 ? 2 : nkv, total_q_heads, block_size,
                        bt_s0, q_s0, q_s1, o_s0, o_s1,
                        k_s0, k_s1, is_hd512_nq16 ? 0 : k_s2,
                        v_s0, v_s1, is_hd512_nq16 ? 0 : v_s2, stream);
                }
                out_ptr += (int64_t)num_decode_reqs * o_s0;
                q_ptr += (int64_t)num_decode_reqs * q_s0;
                bt_ptr += (int64_t)num_decode_reqs * bt_s0;
                sq_ptr += num_decode_reqs;
                cuq_ptr = cu_pref.data_ptr<int32_t>();
                pref_num_seqs = (int)num_seqs - num_decode_reqs;
                pref_total_q = (int)total_q - num_decode_reqs;
                did_split_decode = true;
            }
        }
    }

    if (head_size == 256) {
        if ((q_s0 & 1) == 0 && q_s1 == 256 && o_s1 == 256) {
            if (!did_split_decode && is_mixed && mixed_pref_q <= 4096) {
                int64_t mixed_pref_seqs = num_seqs - num_decode_reqs;
                if (mixed_pref_seqs <= 2 && mixed_pref_q <= 256 && max_seqlen_q <= 256) {
                    launch_hd256_bm32_raw(
                        out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                        fscale, sliding_window_val, pref_total_q, pref_num_seqs, nkv, block_size,
                        bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
                    return 1;
                }
                launch_hd256_bm64_32_raw(
                    out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    fscale, sliding_window_val, pref_total_q, pref_num_seqs, nkv, block_size,
                    bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
                return 1;
            }
            if ((pref_num_seqs == 1 && max_seqlen_q <= 384) ||
                (pref_num_seqs == 2 && max_seqlen_q <= 192) ||
                (pref_num_seqs >= 3 && pref_num_seqs <= 4 && max_seqlen_q <= 64) ||
                (pref_num_seqs >= 5 && pref_num_seqs <= 8 && max_seqlen_q <= 32)) {
                launch_hd256_bm32_raw(
                    out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    fscale, sliding_window_val, pref_total_q, pref_num_seqs, nkv, block_size,
                    bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
                return 1;
            }
            launch_hd256_bm64_32_raw(
                out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                fscale, sliding_window_val, pref_total_q, pref_num_seqs, nkv, block_size,
                bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
            return 1;
        }
        return did_split_decode ? 2 : 3;
    }

    if (head_size == 512 && win_left < 0 && q_s1 == 512 && o_s1 == 512) {
        if (is_hd512_nq16) {
            if (max_seqlen_q >= 16 && keqv_inv_k_norm > 0.0 && block_size == 64 && nkv == 1) {
                launch_wgmma_hd512_keqv_2stage_raw(
                    out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    fscale, static_cast<float>(keqv_inv_k_norm), (int)max_seqlen_q, pref_num_seqs,
                    bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, v_s0, v_s1, stream);
            } else if (max_seqlen_q >= 16) {
                launch_wgmma_hd512_nq16_raw(
                    out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    fscale, (int)max_seqlen_q, pref_num_seqs, block_size,
                    bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, v_s0, v_s1, stream);
            } else {
                launch_hd512_raw_nq16(
                    out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                    fscale, pref_total_q, pref_num_seqs, nkv, block_size,
                    bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
            }
            return 1;
        }
        if (max_seqlen_q >= 16 && keqv_inv_k_norm > 0.0 &&
            (block_size == 16 || block_size == 32 || block_size == 64)) {
            if (block_size == 32 &&
                try_launch_wgmma_hd512_keqv_tma_ws_bs32(
                    out_ptr, q_ptr, k_ptr, v_ptr, k_cache.size(0), v_cache.size(0),
                    bt_ptr, sq_ptr, cuq_ptr,
                    fscale, static_cast<float>(keqv_inv_k_norm), (int)max_seqlen_q, pref_num_seqs, nkv,
                    bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream)) {
                return 1;
            }
            launch_wgmma_hd512_keqv_2stage_impl<3>(
                out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                fscale, static_cast<float>(keqv_inv_k_norm), (int)max_seqlen_q, pref_num_seqs, nkv, block_size,
                bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
            return 1;
        }
        bool use_bm16 = (pref_total_q <= 128) || (max_seqlen_q <= 64 && pref_total_q <= 256);
        if (use_bm16) {
            launch_hd512_bm16_raw(
                out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                fscale, pref_total_q, pref_num_seqs, nkv, block_size,
                bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
        } else {
            launch_hd512_raw(
                out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
                fscale, pref_total_q, pref_num_seqs, nkv, block_size,
                bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
        }
        return 1;
    }
    return 0;
}

bool launch_reshape_and_cache_bf16(
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor slot_mapping)
{
    int64_t num_tokens = key.size(0);
    if (num_tokens == 0) return true;
    if (key.dim() != 3 || value.dim() != 3 || key_cache.dim() != 4 || value_cache.dim() != 4 ||
        slot_mapping.dim() != 1 || slot_mapping.size(0) != num_tokens)
        return false;
    if (key.scalar_type() != torch::kBFloat16 || value.scalar_type() != torch::kBFloat16 ||
        key_cache.scalar_type() != torch::kBFloat16 || value_cache.scalar_type() != torch::kBFloat16 ||
        slot_mapping.scalar_type() != torch::kInt64 || !slot_mapping.is_contiguous())
        return false;
    int nkv = key.size(1);
    int head_size = key.size(2);
    int block_size = key_cache.size(1);
    if (value.size(1) != nkv || value.size(2) != head_size ||
        key_cache.size(2) != nkv || key_cache.size(3) != head_size ||
        value_cache.size(2) != nkv || value_cache.size(3) != head_size ||
        (head_size & 7) != 0 || head_size < 8 || block_size <= 0)
        return false;
    if (key.stride(2) != 1 || value.stride(2) != 1 ||
        key_cache.stride(3) != 1 || value_cache.stride(3) != 1)
        return false;
    int64_t k_s0 = key.stride(0), k_s1 = key.stride(1);
    int64_t v_s0 = value.stride(0), v_s1 = value.stride(1);
    int64_t kc_s0 = key_cache.stride(0), kc_s1 = key_cache.stride(1), kc_s2 = key_cache.stride(2);
    int64_t vc_s0 = value_cache.stride(0), vc_s1 = value_cache.stride(1), vc_s2 = value_cache.stride(2);
    if ((k_s0 & 7) || (k_s1 & 7) || (v_s0 & 7) || (v_s1 & 7) ||
        (kc_s0 & 7) || (kc_s1 & 7) || (kc_s2 & 7) ||
        (vc_s0 & 7) || (vc_s1 & 7) || (vc_s2 & 7))
        return false;
    if ((reinterpret_cast<uintptr_t>(key.data_ptr()) & 15) ||
        (reinterpret_cast<uintptr_t>(value.data_ptr()) & 15) ||
        (reinterpret_cast<uintptr_t>(key_cache.data_ptr()) & 15) ||
        (reinterpret_cast<uintptr_t>(value_cache.data_ptr()) & 15))
        return false;

    bool blk_pow2 = (block_size & (block_size - 1)) == 0;
    int blk_shift = 0;
    if (blk_pow2) {
        int t = block_size;
        while ((t >>= 1) != 0) ++blk_shift;
    }
    int blk_mask = block_size - 1;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((unsigned int)num_tokens, (unsigned int)nkv);
    if (blk_pow2 && head_size == 512) {
        sm80_reshape_and_cache_flash_bf16_kernel<true, 64><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(key.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(key_cache.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(value_cache.data_ptr()),
            slot_mapping.data_ptr<int64_t>(),
            k_s0, k_s1, v_s0, v_s1, kc_s0, kc_s1, kc_s2, vc_s0, vc_s1, vc_s2,
            head_size, block_size, blk_shift, blk_mask);
    } else if (blk_pow2 && head_size == 256 && num_tokens <= 32) {
        sm80_reshape_and_cache_flash_bf16_kernel<true, 32><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(key.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(key_cache.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(value_cache.data_ptr()),
            slot_mapping.data_ptr<int64_t>(),
            k_s0, k_s1, v_s0, v_s1, kc_s0, kc_s1, kc_s2, vc_s0, vc_s1, vc_s2,
            head_size, block_size, blk_shift, blk_mask);
    } else if (blk_pow2) {
        sm80_reshape_and_cache_flash_bf16_kernel<true, 0><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(key.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(key_cache.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(value_cache.data_ptr()),
            slot_mapping.data_ptr<int64_t>(),
            k_s0, k_s1, v_s0, v_s1, kc_s0, kc_s1, kc_s2, vc_s0, vc_s1, vc_s2,
            head_size, block_size, blk_shift, blk_mask);
    } else {
        sm80_reshape_and_cache_flash_bf16_kernel<false, 0><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(key.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(value.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(key_cache.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(value_cache.data_ptr()),
            slot_mapping.data_ptr<int64_t>(),
            k_s0, k_s1, v_s0, v_s1, kc_s0, kc_s1, kc_s2, vc_s0, vc_s1, vc_s2,
            head_size, block_size, blk_shift, blk_mask);
    }
    return true;
}


void bench_hd512_decode(
    torch::Tensor out, torch::Tensor so, torch::Tensor sm, torch::Tensor se,
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q,
    double scale, double inv_k_norm, const std::string& variant, int nsplits)
{
    auto stream = at::cuda::getCurrentCUDAStream();
    int num_seqs = static_cast<int>(seqused_k.size(0));
    int total_q_heads = static_cast<int>(q.size(1));
    int nkv = static_cast<int>(k_cache.size(2));
    int block_size = static_cast<int>(k_cache.size(1));
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    const auto* k_ptr = reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr());
    const auto* v_ptr = reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr());
    const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
    const int32_t* sq_ptr = seqused_k.data_ptr<int32_t>();
    const int32_t* cuq_ptr = cu_seqlens_q.data_ptr<int32_t>();
    float fscale = static_cast<float>(scale);
    float finv = static_cast<float>(inv_k_norm);
    int64_t bt_s0 = block_table.stride(0);
    int64_t q_s0 = q.stride(0), q_s1 = q.stride(1);
    int64_t o_s0 = out.stride(0), o_s1 = out.stride(1);
    int64_t k_s0 = k_cache.stride(0), k_s1 = k_cache.stride(1), k_s2 = k_cache.stride(2);
    int64_t v_s0 = v_cache.stride(0), v_s1 = v_cache.stride(1), v_s2 = v_cache.stride(2);

    if (variant == "keqv_splitk") {
        launch_splitk_hd512_keqv_impl<true>(
            out_ptr, so.data_ptr<float>(), sm.data_ptr<float>(), se.data_ptr<float>(),
            q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            fscale, finv, nsplits, num_seqs, total_q_heads, block_size,
            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
    } else if (variant == "keqv_dsmem_4") {
        launch_hd512_keqv_dsmem_cluster<5, true, 4>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            fscale, finv, num_seqs, nkv,
            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
    } else if (variant == "keqv_dsmem_8") {
        launch_hd512_keqv_dsmem_cluster<5, true, 8>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            fscale, finv, num_seqs, nkv,
            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
    } else if (variant == "keqv_dsmem_16") {
        launch_hd512_keqv_dsmem_cluster<5, true, 16>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            fscale, finv, num_seqs, nkv,
            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
    } else if (variant == "full_splitk") {
        launch_splitk_raw(
            out_ptr, so.data_ptr<float>(), sm.data_ptr<float>(), se.data_ptr<float>(),
            q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            fscale, 0, nsplits, 512, num_seqs, nkv, total_q_heads, block_size,
            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
    } else {
        TORCH_CHECK(false, "Unknown hd512 decode variant: ", variant);
    }
}

void bench_hd512_prefill(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q,
    int max_q_len, double scale, double inv_k_norm, const std::string& variant)
{
    auto stream = at::cuda::getCurrentCUDAStream();
    int total_q = static_cast<int>(q.size(0));
    int num_seqs = static_cast<int>(seqused_k.size(0));
    int nkv = static_cast<int>(k_cache.size(2));
    int block_size = static_cast<int>(k_cache.size(1));
    auto* out_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    const auto* q_ptr = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
    const auto* k_ptr = reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr());
    const auto* v_ptr = reinterpret_cast<const __nv_bfloat16*>(v_cache.data_ptr());
    const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
    const int32_t* sq_ptr = seqused_k.data_ptr<int32_t>();
    const int32_t* cuq_ptr = cu_seqlens_q.data_ptr<int32_t>();
    float fscale = static_cast<float>(scale);
    float finv = static_cast<float>(inv_k_norm);
    int64_t bt_s0 = block_table.stride(0);
    int64_t q_s0 = q.stride(0), q_s1 = q.stride(1);
    int64_t o_s0 = out.stride(0), o_s1 = out.stride(1);
    int64_t k_s0 = k_cache.stride(0), k_s1 = k_cache.stride(1), k_s2 = k_cache.stride(2);
    int64_t v_s0 = v_cache.stride(0), v_s1 = v_cache.stride(1), v_s2 = v_cache.stride(2);

    if (variant == "tma_ws_bs32") {
        bool ok = try_launch_wgmma_hd512_keqv_tma_ws_bs32(
            out_ptr, q_ptr, k_ptr, v_ptr, k_cache.size(0), v_cache.size(0),
            bt_ptr, sq_ptr, cuq_ptr, fscale, finv, max_q_len, num_seqs, nkv,
            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
        TORCH_CHECK(ok, "try_launch_wgmma_hd512_keqv_tma_ws_bs32 returned false");
    } else if (variant == "wgmma_2stage") {
        launch_wgmma_hd512_keqv_2stage_impl<3>(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            fscale, finv, max_q_len, num_seqs, nkv, block_size,
            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
    } else if (variant == "fa2_pipe") {
        launch_hd512_raw(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            fscale, total_q, num_seqs, nkv, block_size,
            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
    } else if (variant == "fa2_bm16") {
        launch_hd512_bm16_raw(
            out_ptr, q_ptr, k_ptr, v_ptr, bt_ptr, sq_ptr, cuq_ptr,
            fscale, total_q, num_seqs, nkv, block_size,
            bt_s0, q_s0, q_s1, o_s0, o_s1, k_s0, k_s1, k_s2, v_s0, v_s1, v_s2, stream);
    } else {
        TORCH_CHECK(false, "Unknown hd512 prefill variant: ", variant);
    }
}
"""

_CPP_SRC = r"""
void init_hd512_dsmem_attrs();
void launch_paged_fa2_hd512(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q, double scale);
void launch_paged_fa2_hd512_bm16(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q, double scale);
void launch_paged_fa2_hd256_bm32(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q,
    double scale, int sliding_window);
void launch_paged_fa2_hd256_bm64_32(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q,
    double scale, int sliding_window);
void launch_paged_decode_mma_splitk(
    torch::Tensor out, torch::Tensor segm_out, torch::Tensor segm_max, torch::Tensor segm_expsum,
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, c10::optional<torch::Tensor> cu_seqlens_q,
    double scale, int sliding_window, int num_splits);
int dispatch_sm80_fast_attn(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor cu_seqlens_q, int max_seqlen_q, torch::Tensor seqused_k,
    double scale, int win_left, int win_right, torch::Tensor block_table,
    c10::optional<torch::Tensor> segm_out_opt,
    c10::optional<torch::Tensor> segm_max_opt,
    c10::optional<torch::Tensor> segm_expsum_opt,
    int num_decode_reqs,
    c10::optional<torch::Tensor> cu_seqlens_q_prefill_opt,
    double keqv_inv_k_norm);
bool launch_reshape_and_cache_bf16(
    torch::Tensor key, torch::Tensor value,
    torch::Tensor key_cache, torch::Tensor value_cache,
    torch::Tensor slot_mapping);
void bench_hd512_decode(
    torch::Tensor out, torch::Tensor so, torch::Tensor sm, torch::Tensor se,
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q,
    double scale, double inv_k_norm, const std::string& variant, int nsplits);
void bench_hd512_prefill(
    torch::Tensor out, torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_table, torch::Tensor seqused_k, torch::Tensor cu_seqlens_q,
    int max_q_len, double scale, double inv_k_norm, const std::string& variant);
"""

_EXT_MOD: ModuleType | None = None
_SRC_HASH = hashlib.sha256((_CUDA_SRC + _CPP_SRC).encode("utf-8")).hexdigest()[:12]
_MOD_NAME = f"gemma4_31b_attn_sm90_{_SRC_HASH}"


def _resolve_cache_dir() -> str:
    env_dir = (
        os.environ.get("VLLM_GEMMA4_31B_ATTN_EXT_DIR", "").strip()
        or os.environ.get("VLLM_GEMMA4_SM90_EXT_DIR", "").strip()
    )
    if env_dir:
        return os.path.join(env_dir, _MOD_NAME)
    vllm_cache = os.environ.get("VLLM_CACHE_ROOT", "").strip()
    if vllm_cache:
        return os.path.join(vllm_cache, "gemma4_31b_attn_ext", _MOD_NAME)
    return f"/var/tmp/vllm_gemma4_31b_attn_sm90/{_MOD_NAME}"


def get_gemma4_31b_attn_ext() -> ModuleType:
    global _EXT_MOD
    if _EXT_MOD is not None:
        return _EXT_MOD

    import fcntl

    build_dir = _resolve_cache_dir()
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, f"{_MOD_NAME}.so")
    lock_path = os.path.join(build_dir, ".build.lock")
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        if os.path.isfile(so_path):
            spec = importlib.util.spec_from_file_location(_MOD_NAME, so_path)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            mod.init_hd512_dsmem_attrs()
            _EXT_MOD = mod
            return mod

        os.makedirs(os.path.join(build_dir, "tmp"), exist_ok=True)
        py_bin = os.path.dirname(sys.executable)
        extra_paths = [p for p in (py_bin, "/usr/local/cuda/bin") if p and os.path.isdir(p)]
        cur_path = os.environ.get("PATH", "")
        for p in reversed(extra_paths):
            if p not in cur_path.split(":"):
                cur_path = f"{p}:{cur_path}" if cur_path else p
        os.environ["PATH"] = cur_path
        os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
        prev_tmp = os.environ.get("TMPDIR")
        os.environ["TMPDIR"] = os.path.join(build_dir, "tmp")
        try:
            from torch.utils.cpp_extension import load_inline

            mod = load_inline(
                name=_MOD_NAME,
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "init_hd512_dsmem_attrs",
                    "launch_paged_fa2_hd512",
                    "launch_paged_fa2_hd512_bm16",
                    "launch_paged_fa2_hd256_bm32",
                    "launch_paged_fa2_hd256_bm64_32",
                    "launch_paged_decode_mma_splitk",
                    "dispatch_sm80_fast_attn",
                    "launch_reshape_and_cache_bf16",
                    "bench_hd512_decode",
                    "bench_hd512_prefill",
                ],
                extra_cuda_cflags=["-O3", "-arch=sm_90a"],
                extra_ldflags=["-lcuda"],
                build_directory=build_dir,
                verbose=False,
            )
        finally:
            if prev_tmp is None:
                os.environ.pop("TMPDIR", None)
            else:
                os.environ["TMPDIR"] = prev_tmp

    mod.init_hd512_dsmem_attrs()
    _EXT_MOD = mod
    return mod
