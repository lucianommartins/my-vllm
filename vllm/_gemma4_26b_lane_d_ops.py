# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper SM90a (H100) Lane D fused CUDA kernels for google/gemma-4-26B-A4B-it.

Provides 4 torch.ops.vllm custom ops (torch.compile + FULL CUDA-graph safe):
1. gemma4_26b_post_attn_pre_ffn_norms (D=2816):
   Single 352-thread (11-warp, 1 bf16x8/thread, zero-divergence) PDL + streaming
   kernel fusing:
     h_res    = post_attn_norm(attn_out) + residual
     h_ff1    = pre_ffn_norm_1(h_res)
     h_ff2    = pre_ffn_norm_2(h_res)
     h_router = rms_norm_no_weight(h_res) * bf16(H^-0.5) * router_scale
   Prefetches residual + all 4 norm/scale weights before griddepcontrol.wait.
2. gemma4_26b_post_ffn_cross_layer_norms (D=2816):
   Single 352-thread (11-warp, zero smem round-trip, 176 B smem) PDL + streaming
   kernel fusing:
     h1          = post_ffn_norm_1(mlp_out)
     h2          = post_ffn_norm_2(moe_out)
     h_out       = (post_ffn_norm(h1 + h2) + residual) * layer_scalar
     next_normed = next_input_norm(h_out)
3. gemma4_26b_mlp_gate_up_gelu (K=2816, N_half=2112):
   - M=1..2:  streaming ld.global.cs.L2::256B.v4.u32 fused gate_up + gelu_tanh_and_mul GEMV + PDL
   - M=3..16: 4-stage mma.sync.m16n8k16 k-split (K_SPLITS=4, TILES_N=1 -> exact 132 CTAs = 1 wave/H100!)
              with 2-stage weight cp.async prefetch before griddepcontrol.wait + PDL
   - M>16:    at::linear + streaming 3.35 TB/s gelu_tanh_and_mul_bf16x8
4. gemma4_26b_mlp_down_proj (K=2112, N=2816):
   - M=1..2:  streaming ld.global.cs.L2::256B.v4.u32 GEMV + PDL
   - M=3..16: 4-stage mma.sync.m16n8k16 k-split with 2-stage weight cp.async prefetch + PDL
   - M>16:    at::linear

CUDA 12.8 sm_90a safety:
- No cp.async.cg.L2::cache_hint (avoids odd-UR ptxas crash).
- All dependent global loads flow through pdl_wait_ptr (+l asm constraint).
- Compiled without --use_fast_math; bit-exact BF16 rounding vs stock PyTorch/vLLM.
"""

from __future__ import annotations

import hashlib
import os

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <cstdlib>
#include <math.h>
#include <cublasLt.h>
#include <unordered_map>

namespace gemma4_26b_lane_d {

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

template <bool STREAM>
__device__ __forceinline__ bf16x8 load_bf16x8(const bf16x8* p) {
    if constexpr (STREAM) {
        int4 raw = ld_cs_int4(reinterpret_cast<const int4*>(p));
        return *reinterpret_cast<const bf16x8*>(&raw);
    } else {
        return *p;
    }
}

template <bool STREAM>
__device__ __forceinline__ void store_bf16x8(bf16x8* p, const bf16x8& v) {
    if constexpr (STREAM) {
        st_cs_int4(reinterpret_cast<int4*>(p), *reinterpret_cast<const int4*>(&v));
    } else {
        *p = v;
    }
}

__device__ __forceinline__ bf16x8 ld_ro_bf16x8(const __nv_bfloat16* p, int tid) {
    int4 r = __ldg(reinterpret_cast<const int4*>(p) + tid);
    return *reinterpret_cast<const bf16x8*>(&r);
}
template <int LD>
__device__ __forceinline__ bf16x8 ld_stream_bf16x8(const bf16x8* p) {
    int4 r;
    if constexpr (LD == 0)
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "l"(p));
    else if constexpr (LD == 1)
        asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "l"(p));
    else if constexpr (LD == 2)
        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "l"(p));
    else if constexpr (LD == 3)
        asm volatile("ld.global.nc.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "l"(p));
    else
        asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x),"=r"(r.y),"=r"(r.z),"=r"(r.w) : "l"(p));
    return *reinterpret_cast<const bf16x8*>(&r);
}
template <int ST>
__device__ __forceinline__ void st_stream_bf16x8(bf16x8* p, const bf16x8& v) {
    const int4& r = *reinterpret_cast<const int4*>(&v);
    if constexpr (ST == 0)
        asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p),"r"(r.x),"r"(r.y),"r"(r.z),"r"(r.w) : "memory");
    else if constexpr (ST == 1)
        asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p),"r"(r.x),"r"(r.y),"r"(r.z),"r"(r.w) : "memory");
    else
        asm volatile("st.global.wb.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p),"r"(r.x),"r"(r.y),"r"(r.z),"r"(r.w) : "memory");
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

template <typename T1, typename T2>
__device__ __forceinline__ void pdl_wait_2(const T1*& p1, const T2*& p2) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" : "+l"(p1), "+l"(p2) :: "memory");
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

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Plain cp.async without L2::cache_hint (avoids CUDA 12.8 sm_90a odd-UR ptxas bug).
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

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float block_sum_352(float v, float (&s_warp)[11]) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    v = warp_sum(v);
    if (lane == 0) s_warp[wid] = v;
    __syncthreads();
    float tot = (lane < 11) ? s_warp[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        tot += __shfl_xor_sync(0xffffffffu, tot, off, 32);
    }
    return tot;
}

__device__ __forceinline__ __nv_bfloat16 exact_vllm_gelu_tanh_mul(float g_in, float u_in) {
    float g = __bfloat162float(__float2bfloat16_rn(g_in));
    float u = __bfloat162float(__float2bfloat16_rn(u_in));
    constexpr float kBeta = 0.7978845608028654f;
    constexpr float kKappa = 0.044715f;
    float inner = kBeta * (g + kKappa * g * g * g);
    // Match vllm/csrc/activation_kernels.cu packed_gelu_tanh_kernel:
    // casts gelu_tanh(g) to bf16 before multiplying by up in fp32.
    float act = __bfloat162float(__float2bfloat16_rn(0.5f * g * (1.0f + tanhf(inner))));
    return __float2bfloat16_rn(act * u);
}

// ============================================================================
// 1. Cross-Layer Pre-FFN Multi-RMSNorm (D=2816, 352 threads = 11 warps)
//    Fuses: post_attn_norm(attn_out) + residual -> (h_res, h_ff1, h_ff2, h_router)
// ============================================================================
template <bool STREAM>
__global__ __launch_bounds__(352, 3)
void post_attn_pre_ffn_norm_2816_kernel(
    __nv_bfloat16* __restrict__ h_res_out,
    __nv_bfloat16* __restrict__ h_ff1_out,
    __nv_bfloat16* __restrict__ h_ff2_out,
    __nv_bfloat16* __restrict__ h_router_out,
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ residual_in,
    const __nv_bfloat16* __restrict__ w_post_attn,
    const __nv_bfloat16* __restrict__ w_pre_ff1,
    const __nv_bfloat16* __restrict__ w_pre_ff2,
    const __nv_bfloat16* __restrict__ router_scale,
    const float* __restrict__ router_scale_fp32,
    float root_size_bf16_f,
    float eps) {
    constexpr int D = 2816;
    constexpr float INV_D = 1.0f / 2816.0f;

    __shared__ float s_w1[11];
    __shared__ float s_w2[11];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;  // 0..351 -> exact 1 bf16x8 chunk!

    // Prefetch residual + all 4 norm/scale weights BEFORE waiting on attn_out.
    const bf16x8* r_row = reinterpret_cast<const bf16x8*>(residual_in + row * D);
    bf16x8 r0  = load_bf16x8<STREAM>(r_row + tid);
    bf16x8 wpa = reinterpret_cast<const bf16x8*>(w_post_attn)[tid];
    bf16x8 wf1 = reinterpret_cast<const bf16x8*>(w_pre_ff1)[tid];
    bf16x8 wf2 = reinterpret_cast<const bf16x8*>(w_pre_ff2)[tid];
    bf16x8 rsc;
    if (router_scale != nullptr) {
        rsc = reinterpret_cast<const bf16x8*>(router_scale)[tid];
    }

    const __nv_bfloat16* a_ready = STREAM ? attn_out : pdl_wait_ptr(attn_out);
    bf16x8 a0 = load_bf16x8<STREAM>(reinterpret_cast<const bf16x8*>(a_ready + row * D) + tid);

    float sq_a = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(a0.v[j]);
        sq_a = __fmaf_rn(x, x, sq_a);
    }
    float inv_rms_a = rsqrtf(block_sum_352(sq_a, s_w1) / 2816.0f + eps);
    if constexpr (!STREAM) pdl_launch_dependents();

    bf16x8 h0;
    float sq_h = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(a0.v[j]);
        float w = __bfloat162float(wpa.v[j]);
        __nv_bfloat16 normed = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x, inv_rms_a), w));
        __nv_bfloat16 hr = __float2bfloat16_rn(__fadd_rn(__bfloat162float(normed), __bfloat162float(r0.v[j])));
        h0.v[j] = hr;
        float hf = __bfloat162float(hr);
        sq_h = __fmaf_rn(hf, hf, sq_h);
    }
    float inv_rms_h = rsqrtf(block_sum_352(sq_h, s_w2) / 2816.0f + eps);

    bf16x8 o1, o2, ort;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float scaled = __fmul_rn(__bfloat162float(h0.v[j]), inv_rms_h);
        o1.v[j] = __float2bfloat16_rn(__fmul_rn(scaled, __bfloat162float(wf1.v[j])));
        o2.v[j] = __float2bfloat16_rn(__fmul_rn(scaled, __bfloat162float(wf2.v[j])));
        __nv_bfloat16 s0 = __float2bfloat16_rn(scaled);
        __nv_bfloat16 s1 = __float2bfloat16_rn(__fmul_rn(__bfloat162float(s0), root_size_bf16_f));
        float sc_bf16 = (router_scale != nullptr)
            ? __bfloat162float(rsc.v[j])
            : __bfloat162float(__float2bfloat16_rn(router_scale_fp32[tid * 8 + j]));
        ort.v[j] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(s1), sc_bf16));
    }

    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_res_out + row * D) + tid, h0);
    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_ff1_out + row * D) + tid, o1);
    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_ff2_out + row * D) + tid, o2);
    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_router_out + row * D) + tid, ort);
}

// ============================================================================

// Verified 0-ULP bit-exact Hopper sm_90a streaming pre-FFN norm (eval-891c41c045e0):
//   MB=5 (1760t/SM), late weight loads, early h_res store, bucketed cache policy:
//   256..3071: <5,4,1,1,2>, 3072..10240: <5,0,0,0,2> (selective L2 retain on h_router_out:
//   -0.211 ms @ 4K, -0.264 ms @ 8K chained w/ router_proj, 20/20), >10240: <5,4,1,1,1> (-0.220 ms @ 16K).
template <int MB, int LD, int ST_H, int ST_FF, int ST_RT>
__global__ __launch_bounds__(352, MB)
void post_attn_pre_ffn_norm_2816_stream_kernel(
    __nv_bfloat16* __restrict__ h_res_out,
    __nv_bfloat16* __restrict__ h_ff1_out,
    __nv_bfloat16* __restrict__ h_ff2_out,
    __nv_bfloat16* __restrict__ h_router_out,
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ residual_in,
    const __nv_bfloat16* __restrict__ w_post_attn,
    const __nv_bfloat16* __restrict__ w_pre_ff1,
    const __nv_bfloat16* __restrict__ w_pre_ff2,
    const __nv_bfloat16* __restrict__ router_scale,
    float root_size_bf16_f,
    float eps) {
    constexpr int D = 2816;
    __shared__ float s_w1[11];
    __shared__ float s_w2[11];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    bf16x8 a0 = ld_stream_bf16x8<LD>(reinterpret_cast<const bf16x8*>(attn_out + row * D) + tid);
    float sq_a = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(a0.v[j]);
        sq_a = __fmaf_rn(x, x, sq_a);
    }
    bf16x8 r0 = ld_stream_bf16x8<LD>(reinterpret_cast<const bf16x8*>(residual_in + row * D) + tid);
    bf16x8 wpa = ld_ro_bf16x8(w_post_attn, tid);
    float inv_rms_a = rsqrtf(block_sum_352(sq_a, s_w1) / 2816.0f + eps);

    bf16x8 h0;
    float sq_h = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 normed = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(a0.v[j]), inv_rms_a), __bfloat162float(wpa.v[j])));
        __nv_bfloat16 hr = __float2bfloat16_rn(__fadd_rn(__bfloat162float(normed), __bfloat162float(r0.v[j])));
        h0.v[j] = hr;
        float hf = __bfloat162float(hr);
        sq_h = __fmaf_rn(hf, hf, sq_h);
    }
    st_stream_bf16x8<ST_H>(reinterpret_cast<bf16x8*>(h_res_out + row * D) + tid, h0);
    bf16x8 wf1 = ld_ro_bf16x8(w_pre_ff1, tid);
    bf16x8 wf2 = ld_ro_bf16x8(w_pre_ff2, tid);
    bf16x8 rsc = ld_ro_bf16x8(router_scale, tid);
    float inv_rms_h = rsqrtf(block_sum_352(sq_h, s_w2) / 2816.0f + eps);

    bf16x8 o1, o2, ort;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float scaled = __fmul_rn(__bfloat162float(h0.v[j]), inv_rms_h);
        o1.v[j] = __float2bfloat16_rn(__fmul_rn(scaled, __bfloat162float(wf1.v[j])));
        o2.v[j] = __float2bfloat16_rn(__fmul_rn(scaled, __bfloat162float(wf2.v[j])));
        __nv_bfloat16 s0 = __float2bfloat16_rn(scaled);
        __nv_bfloat16 s1 = __float2bfloat16_rn(__fmul_rn(__bfloat162float(s0), root_size_bf16_f));
        ort.v[j] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(s1), __bfloat162float(rsc.v[j])));
    }
    st_stream_bf16x8<ST_FF>(reinterpret_cast<bf16x8*>(h_ff1_out + row * D) + tid, o1);
    st_stream_bf16x8<ST_FF>(reinterpret_cast<bf16x8*>(h_ff2_out + row * D) + tid, o2);
    st_stream_bf16x8<ST_RT>(reinterpret_cast<bf16x8*>(h_router_out + row * D) + tid, ort);
}

// ============================================================================
// 1b. 5-Tensor Cross-Layer Pre-FFN Multi-RMSNorm (SKIP_ROUTER: v7_e3 + v7_e2)
//     Omits h_router[M, 2816], outputs inv_rms_h[M] FP32 (4 B/tok, 1408x smaller).
//     Sequential o1 then o2 eliminates all spills (SASS LDL=0, STL=0 even at MB=5!).
//     - Decode (M < 64): <4, 1> EARLY_PDL=1 (-4.9 us/30L @ M=1 [32/32], -12.2 us @ M=16 [30/32],
//       50x NaN-poisoned CUDAGraph race-free, eval-f7cf6fd5b2f0).
//     - Prefill (M >= 64, eval-24b65702cac3 strictly interleaved 32x paired A/B):
//         64..3071:    <5, cs, wb, wb, cs>  (-0.046..-0.086 ms Order B, -0.036..-0.070 ms Order A, 32/32)
//         3072..10240: <4, cs, wb, cs, cs>  (-0.193 ms @ 4K [40.3s], -0.206 ms @ 4112 [10.2s],
//                                            -0.293 ms @ 8K [26.3s], -0.171 ms @ 8208 w/ Order B)
//         >10240:      <5, nc256, cs, cs, cs> (-0.323..-0.384 ms @ 16K Order B, dSolo -0.120 ms [24/24])
// ============================================================================
template <int MIN_BLKS, int EARLY_PDL>
__global__ __launch_bounds__(352, MIN_BLKS)
void post_attn_pre_ffn_norm_5t_2816_dec_kernel(
    __nv_bfloat16* __restrict__ h_res_out,
    __nv_bfloat16* __restrict__ h_ff1_out,
    __nv_bfloat16* __restrict__ h_ff2_out,
    float* __restrict__ inv_rms_out,
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ residual_in,
    const __nv_bfloat16* __restrict__ w_post_attn,
    const __nv_bfloat16* __restrict__ w_pre_ff1,
    const __nv_bfloat16* __restrict__ w_pre_ff2,
    float eps) {
    constexpr int D = 2816;
    __shared__ float s_w1[11];
    __shared__ float s_w2[11];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    bf16x8 r0  = reinterpret_cast<const bf16x8*>(residual_in + row * D)[tid];
    bf16x8 wpa = ld_ro_bf16x8(w_post_attn, tid);
    bf16x8 wf1 = ld_ro_bf16x8(w_pre_ff1, tid);
    bf16x8 wf2 = ld_ro_bf16x8(w_pre_ff2, tid);
    const __nv_bfloat16* a_ready = pdl_wait_ptr(attn_out);
    bf16x8 a0  = reinterpret_cast<const bf16x8*>(a_ready + row * D)[tid];
    if constexpr (EARLY_PDL == 1) pdl_launch_dependents();

    float sq_a = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(a0.v[j]);
        sq_a = __fmaf_rn(x, x, sq_a);
    }
    float inv_rms_a = rsqrtf(block_sum_352(sq_a, s_w1) / 2816.0f + eps);
    if constexpr (EARLY_PDL == 0) pdl_launch_dependents();

    bf16x8 h0;
    float sq_h = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(a0.v[j]);
        float w = __bfloat162float(wpa.v[j]);
        __nv_bfloat16 normed = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x, inv_rms_a), w));
        __nv_bfloat16 hr = __float2bfloat16_rn(__fadd_rn(__bfloat162float(normed), __bfloat162float(r0.v[j])));
        h0.v[j] = hr;
        float hf = __bfloat162float(hr);
        sq_h = __fmaf_rn(hf, hf, sq_h);
    }
    reinterpret_cast<bf16x8*>(h_res_out + row * D)[tid] = h0;
    float inv_rms_h = rsqrtf(block_sum_352(sq_h, s_w2) / 2816.0f + eps);
    {
        bf16x8 o1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float scaled = __fmul_rn(__bfloat162float(h0.v[j]), inv_rms_h);
            o1.v[j] = __float2bfloat16_rn(__fmul_rn(scaled, __bfloat162float(wf1.v[j])));
        }
        reinterpret_cast<bf16x8*>(h_ff1_out + row * D)[tid] = o1;
    }
    {
        bf16x8 o2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float scaled = __fmul_rn(__bfloat162float(h0.v[j]), inv_rms_h);
            o2.v[j] = __float2bfloat16_rn(__fmul_rn(scaled, __bfloat162float(wf2.v[j])));
        }
        reinterpret_cast<bf16x8*>(h_ff2_out + row * D)[tid] = o2;
    }
    if (tid == 0) inv_rms_out[row] = inv_rms_h;
}

template <int MB, int LD, int ST_H, int ST_F1, int ST_F2>
__global__ __launch_bounds__(352, MB)
void post_attn_pre_ffn_norm_5t_2816_stream_kernel(
    __nv_bfloat16* __restrict__ h_res_out,
    __nv_bfloat16* __restrict__ h_ff1_out,
    __nv_bfloat16* __restrict__ h_ff2_out,
    float* __restrict__ inv_rms_out,
    const __nv_bfloat16* __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ residual_in,
    const __nv_bfloat16* __restrict__ w_post_attn,
    const __nv_bfloat16* __restrict__ w_pre_ff1,
    const __nv_bfloat16* __restrict__ w_pre_ff2,
    float eps) {
    constexpr int D = 2816;
    __shared__ float s_w1[11];
    __shared__ float s_w2[11];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    bf16x8 a0 = ld_stream_bf16x8<LD>(reinterpret_cast<const bf16x8*>(attn_out + row * D) + tid);
    float sq_a = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(a0.v[j]);
        sq_a = __fmaf_rn(x, x, sq_a);
    }
    bf16x8 r0 = ld_stream_bf16x8<LD>(reinterpret_cast<const bf16x8*>(residual_in + row * D) + tid);
    bf16x8 wpa = ld_ro_bf16x8(w_post_attn, tid);
    float inv_rms_a = rsqrtf(block_sum_352(sq_a, s_w1) / 2816.0f + eps);

    bf16x8 h0;
    float sq_h = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(a0.v[j]);
        float w = __bfloat162float(wpa.v[j]);
        __nv_bfloat16 normed = __float2bfloat16_rn(__fmul_rn(__fmul_rn(x, inv_rms_a), w));
        __nv_bfloat16 hr = __float2bfloat16_rn(__fadd_rn(__bfloat162float(normed), __bfloat162float(r0.v[j])));
        h0.v[j] = hr;
        float hf = __bfloat162float(hr);
        sq_h = __fmaf_rn(hf, hf, sq_h);
    }
    st_stream_bf16x8<ST_H>(reinterpret_cast<bf16x8*>(h_res_out + row * D) + tid, h0);
    float inv_rms_h = rsqrtf(block_sum_352(sq_h, s_w2) / 2816.0f + eps);
    {
        bf16x8 wf1 = ld_ro_bf16x8(w_pre_ff1, tid);
        bf16x8 o1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float scaled = __fmul_rn(__bfloat162float(h0.v[j]), inv_rms_h);
            o1.v[j] = __float2bfloat16_rn(__fmul_rn(scaled, __bfloat162float(wf1.v[j])));
        }
        st_stream_bf16x8<ST_F1>(reinterpret_cast<bf16x8*>(h_ff1_out + row * D) + tid, o1);
    }
    {
        bf16x8 wf2 = ld_ro_bf16x8(w_pre_ff2, tid);
        bf16x8 o2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float scaled = __fmul_rn(__bfloat162float(h0.v[j]), inv_rms_h);
            o2.v[j] = __float2bfloat16_rn(__fmul_rn(scaled, __bfloat162float(wf2.v[j])));
        }
        st_stream_bf16x8<ST_F2>(reinterpret_cast<bf16x8*>(h_ff2_out + row * D) + tid, o2);
    }
    if (tid == 0) inv_rms_out[row] = inv_rms_h;
}

// ============================================================================
// 1c. Fused Pre-Layer-0 Embedding + Normalizer + Layer-0 Input RMSNorm (D=2816)
//     Replaces 3 serial kernels (embedding + elementwise mul + RMSNorm) with 1
//     SM90a PDL kernel (0-ULP bit-exact, SASS LDL=0, STL=0, int32 & int64 IDs).
//     Verified (eval-24b65702cac3): -5.70 us @ M=1 (32/32), -15.12 us @ M=16 (32/32),
//     -35.8 us @ 4K, -79.4 us @ 8K, -163.9 us/step @ 16K (20/20).
// ============================================================================
template <typename IdT, bool USE_PDL, int MB, int LD, int ST_R, int ST_N>
__global__ __launch_bounds__(352, MB)
void embed_scale_norm_2816_kernel(
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ normed_out,
    const IdT* __restrict__ input_ids,
    const __nv_bfloat16* __restrict__ embed_weight,
    const __nv_bfloat16* __restrict__ w_in0,
    int64_t vocab_size,
    float normalizer_f,
    float eps) {
    constexpr int D = 2816;
    __shared__ float s_w[11];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    bf16x8 w0 = ld_ro_bf16x8(w_in0, tid);
    const IdT* ids_ready = USE_PDL ? pdl_wait_ptr(input_ids) : input_ids;
    int64_t tok = static_cast<int64_t>(ids_ready[row]);

    bf16x8 e0;
    if (tok >= 0 && tok < vocab_size) {
        const bf16x8* ep = reinterpret_cast<const bf16x8*>(embed_weight + tok * D) + tid;
        if constexpr (LD == 0) {
            int4 r = __ldg(reinterpret_cast<const int4*>(ep));
            e0 = *reinterpret_cast<const bf16x8*>(&r);
        } else {
            e0 = ld_stream_bf16x8<LD>(ep);
        }
    } else {
        int4 z = {0, 0, 0, 0};
        e0 = *reinterpret_cast<const bf16x8*>(&z);
    }
    if constexpr (USE_PDL) pdl_launch_dependents();

    bf16x8 h0;
    float sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 hr = __float2bfloat16_rn(__fmul_rn(__bfloat162float(e0.v[j]), normalizer_f));
        h0.v[j] = hr;
        float hf = __bfloat162float(hr);
        sq = __fmaf_rn(hf, hf, sq);
    }
    st_stream_bf16x8<ST_R>(reinterpret_cast<bf16x8*>(residual_out + row * D) + tid, h0);
    float inv_rms = rsqrtf(block_sum_352(sq, s_w) / 2816.0f + eps);

    bf16x8 on;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        on.v[j] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(h0.v[j]), inv_rms), __bfloat162float(w0.v[j])));
    }
    st_stream_bf16x8<ST_N>(reinterpret_cast<bf16x8*>(normed_out + row * D) + tid, on);
}

// 2. Cross-Layer Post-FFN Multi-RMSNorm (D=2816, 352 threads = 11 warps)
//    Zero shared-memory round-trip: keeps both mlp_out & moe_out in registers!
//    Fuses: post_ff1(mlp) + post_ff2(moe) -> post_ff + res -> * scalar -> next_in_norm
// ============================================================================
template <bool STREAM>
__global__ __launch_bounds__(352, 3)
void post_ffn_cross_layer_norm_2816_kernel(
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ next_normed_out,
    const __nv_bfloat16* __restrict__ mlp_out,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ residual_in,
    const __nv_bfloat16* __restrict__ w_post_ff1,
    const __nv_bfloat16* __restrict__ w_post_ff2,
    const __nv_bfloat16* __restrict__ w_post_ff,
    const void* __restrict__ layer_scalar_ptr,
    bool scalar_is_bf16,
    const __nv_bfloat16* __restrict__ w_next_in,
    float eps) {
    constexpr int D = 2816;
    constexpr float INV_D = 1.0f / 2816.0f;

    __shared__ float s_wm[11];
    __shared__ float s_we[11];
    __shared__ float s_wc[11];
    __shared__ float s_wn[11];

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // Prefetch residual, all 4 norm weights, and layer_scalar BEFORE PDL wait!
    bf16x8 res = load_bf16x8<STREAM>(reinterpret_cast<const bf16x8*>(residual_in + row * D) + tid);
    bf16x8 wp1 = reinterpret_cast<const bf16x8*>(w_post_ff1)[tid];
    bf16x8 wp2 = reinterpret_cast<const bf16x8*>(w_post_ff2)[tid];
    bf16x8 wpf = reinterpret_cast<const bf16x8*>(w_post_ff)[tid];
    bf16x8 wnx = reinterpret_cast<const bf16x8*>(w_next_in)[tid];
    const float l_scalar = scalar_is_bf16
        ? __bfloat162float(*static_cast<const __nv_bfloat16*>(layer_scalar_ptr))
        : (*static_cast<const float*>(layer_scalar_ptr));

    const __nv_bfloat16* m_ready = STREAM ? mlp_out : pdl_wait_ptr(mlp_out);
    const __nv_bfloat16* e_ready = STREAM ? moe_out : pdl_wait_ptr(moe_out);
    bf16x8 mv = load_bf16x8<STREAM>(reinterpret_cast<const bf16x8*>(m_ready + row * D) + tid);
    bf16x8 ev = load_bf16x8<STREAM>(reinterpret_cast<const bf16x8*>(e_ready + row * D) + tid);

    float sq_m = 0.0f, sq_e = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float xm = __bfloat162float(mv.v[j]);
        float xe = __bfloat162float(ev.v[j]);
        sq_m = __fmaf_rn(xm, xm, sq_m);
        sq_e = __fmaf_rn(xe, xe, sq_e);
    }
    sq_m = warp_sum(sq_m);
    sq_e = warp_sum(sq_e);
    if (lane == 0) {
        s_wm[wid] = sq_m;
        s_we[wid] = sq_e;
    }
    __syncthreads();

    float tot_m = (lane < 11) ? s_wm[lane] : 0.0f;
    float tot_e = (lane < 11) ? s_we[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        tot_m += __shfl_xor_sync(0xffffffffu, tot_m, off, 32);
        tot_e += __shfl_xor_sync(0xffffffffu, tot_e, off, 32);
    }
    if constexpr (!STREAM) pdl_launch_dependents();
    float inv_m = rsqrtf(tot_m / 2816.0f + eps);
    float inv_e = rsqrtf(tot_e / 2816.0f + eps);

    bf16x8 comb;
    float sq_c = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 h1 = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(mv.v[j]), inv_m), __bfloat162float(wp1.v[j])));
        __nv_bfloat16 h2 = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(ev.v[j]), inv_e), __bfloat162float(wp2.v[j])));
        __nv_bfloat16 cb = __float2bfloat16_rn(__fadd_rn(__bfloat162float(h1), __bfloat162float(h2)));
        comb.v[j] = cb;
        float cf = __bfloat162float(cb);
        sq_c = __fmaf_rn(cf, cf, sq_c);
    }
    float inv_c = rsqrtf(block_sum_352(sq_c, s_wc) / 2816.0f + eps);

    bf16x8 ho;
    float sq_n = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 pf = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(comb.v[j]), inv_c), __bfloat162float(wpf.v[j])));
        __nv_bfloat16 hr = __float2bfloat16_rn(__fadd_rn(__bfloat162float(pf), __bfloat162float(res.v[j])));
        __nv_bfloat16 hs = __float2bfloat16_rn(__fmul_rn(__bfloat162float(hr), l_scalar));
        ho.v[j] = hs;
        float hf = __bfloat162float(hs);
        sq_n = __fmaf_rn(hf, hf, sq_n);
    }
    float inv_n = rsqrtf(block_sum_352(sq_n, s_wn) / 2816.0f + eps);

    bf16x8 onx;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        onx.v[j] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(ho.v[j]), inv_n), __bfloat162float(wnx.v[j])));
    }

    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_out + row * D) + tid, ho);
    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(next_normed_out + row * D) + tid, onx);
}

template <bool STREAM, int PDL_POS = 1, int MB = 3>
__global__ __launch_bounds__(352, MB)
void post_ffn_fused_moesum_2816_kernel(
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ next_normed_out,
    const __nv_bfloat16* __restrict__ mlp_out,
    const __nv_bfloat16* __restrict__ cache3,
    const __nv_bfloat16* __restrict__ residual_in,
    const __nv_bfloat16* __restrict__ w_post_ff1,
    const __nv_bfloat16* __restrict__ w_post_ff2,
    const __nv_bfloat16* __restrict__ w_post_ff,
    const void* __restrict__ layer_scalar_ptr,
    bool scalar_is_bf16,
    const __nv_bfloat16* __restrict__ w_next_in,
    float eps) {
    constexpr int D = 2816;
    constexpr int D8 = D / 8;  // 352
    constexpr int TOPK = 8;

    __shared__ float s_wm[11];
    __shared__ float s_we[11];
    __shared__ float s_wc[11];
    __shared__ float s_wn[11];

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    bf16x8 res, wp1, wp2, wpf, wnx;
    float l_scalar = 0.0f;
    if constexpr (!STREAM) {
        res = load_bf16x8<false>(reinterpret_cast<const bf16x8*>(residual_in + row * D) + tid);
        wp1 = reinterpret_cast<const bf16x8*>(w_post_ff1)[tid];
        wp2 = reinterpret_cast<const bf16x8*>(w_post_ff2)[tid];
        wpf = reinterpret_cast<const bf16x8*>(w_post_ff)[tid];
        wnx = reinterpret_cast<const bf16x8*>(w_next_in)[tid];
        l_scalar = scalar_is_bf16
            ? __bfloat162float(*static_cast<const __nv_bfloat16*>(layer_scalar_ptr))
            : (*static_cast<const float*>(layer_scalar_ptr));
    }

    const __nv_bfloat16* m_ready = mlp_out;
    const __nv_bfloat16* c3_ready = cache3;
    if constexpr (!STREAM) {
        pdl_wait_2(m_ready, c3_ready);
        if constexpr (PDL_POS == 0) pdl_launch_dependents();
    }
    const bf16x8* c3_row = reinterpret_cast<const bf16x8*>(c3_ready + row * TOPK * D) + tid;
    bf16x8 mv = load_bf16x8<STREAM>(reinterpret_cast<const bf16x8*>(m_ready + row * D) + tid);

    float eacc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (STREAM) {
        // pipe4_cs_lateres_mb4: 2x4 pipelined c3 loads + bf16x2 unpack (-0.21/-0.41/-0.81 ms, mism=0/0)
        bf16x8 ca[4], cb[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) ca[s] = load_bf16x8<true>(c3_row + s * D8);
        #pragma unroll
        for (int s = 0; s < 4; ++s) cb[s] = load_bf16x8<true>(c3_row + (s + 4) * D8);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&ca[s]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                eacc[2 * k + 0] += f.x;
                eacc[2 * k + 1] += f.y;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&cb[s]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                eacc[2 * k + 0] += f.x;
                eacc[2 * k + 1] += f.y;
            }
        }
    } else {
        bf16x8 cv[8];
        #pragma unroll
        for (int s = 0; s < TOPK; ++s) cv[s] = load_bf16x8<false>(c3_row + s * D8);
        #pragma unroll
        for (int s = 0; s < TOPK; ++s) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&cv[s]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                eacc[2 * k + 0] += f.x;
                eacc[2 * k + 1] += f.y;
            }
        }
    }
    bf16x8 ev;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ev.v[j] = __float2bfloat16_rn(eacc[j]);
    }

    float sq_m = 0.0f, sq_e = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float xm = __bfloat162float(mv.v[j]);
        float xe = __bfloat162float(ev.v[j]);
        sq_m = __fmaf_rn(xm, xm, sq_m);
        sq_e = __fmaf_rn(xe, xe, sq_e);
    }
    sq_m = warp_sum(sq_m);
    sq_e = warp_sum(sq_e);
    if (lane == 0) {
        s_wm[wid] = sq_m;
        s_we[wid] = sq_e;
    }
    __syncthreads();
    // Early PDL after 1st reduction for M<=8 & 17<=M<192; deferred to after 3rd reduction for 9<=M<=16 (-29.9..-34.2 us @ M=16, 0/0 bit-exact!)
    if constexpr (!STREAM && PDL_POS == 1) pdl_launch_dependents();

    float tot_m = (lane < 11) ? s_wm[lane] : 0.0f;
    float tot_e = (lane < 11) ? s_we[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        tot_m += __shfl_xor_sync(0xffffffffu, tot_m, off, 32);
        tot_e += __shfl_xor_sync(0xffffffffu, tot_e, off, 32);
    }
    float inv_m = rsqrtf(tot_m / 2816.0f + eps);
    float inv_e = rsqrtf(tot_e / 2816.0f + eps);

    if constexpr (STREAM) {
        wp1 = reinterpret_cast<const bf16x8*>(w_post_ff1)[tid];
        wp2 = reinterpret_cast<const bf16x8*>(w_post_ff2)[tid];
    }
    bf16x8 comb;
    float sq_c = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 h1 = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(mv.v[j]), inv_m), __bfloat162float(wp1.v[j])));
        __nv_bfloat16 h2 = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(ev.v[j]), inv_e), __bfloat162float(wp2.v[j])));
        __nv_bfloat16 cb = __float2bfloat16_rn(__fadd_rn(__bfloat162float(h1), __bfloat162float(h2)));
        comb.v[j] = cb;
        float cf = __bfloat162float(cb);
        sq_c = __fmaf_rn(cf, cf, sq_c);
    }
    if constexpr (STREAM) {
        res = load_bf16x8<true>(reinterpret_cast<const bf16x8*>(residual_in + row * D) + tid);
    }
    float inv_c = rsqrtf(block_sum_352(sq_c, s_wc) / 2816.0f + eps);

    if constexpr (STREAM) {
        wpf = reinterpret_cast<const bf16x8*>(w_post_ff)[tid];
        l_scalar = scalar_is_bf16
            ? __bfloat162float(*static_cast<const __nv_bfloat16*>(layer_scalar_ptr))
            : (*static_cast<const float*>(layer_scalar_ptr));
    }
    bf16x8 ho;
    float sq_n = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 pf = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(comb.v[j]), inv_c), __bfloat162float(wpf.v[j])));
        __nv_bfloat16 hr = __float2bfloat16_rn(__fadd_rn(__bfloat162float(pf), __bfloat162float(res.v[j])));
        __nv_bfloat16 hs = __float2bfloat16_rn(__fmul_rn(__bfloat162float(hr), l_scalar));
        ho.v[j] = hs;
        float hf = __bfloat162float(hs);
        sq_n = __fmaf_rn(hf, hf, sq_n);
    }
    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_out + row * D) + tid, ho);
    float inv_n = rsqrtf(block_sum_352(sq_n, s_wn) / 2816.0f + eps);
    if constexpr (!STREAM && PDL_POS == 3) pdl_launch_dependents();

    if constexpr (STREAM) {
        wnx = reinterpret_cast<const bf16x8*>(w_next_in)[tid];
    }
    bf16x8 onx;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        onx.v[j] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(ho.v[j]), inv_n), __bfloat162float(wnx.v[j])));
    }

    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(next_normed_out + row * D) + tid, onx);
}


// Verified 0-ULP bit-exact Hopper sm_90a streaming post-FFN+moe_sum norm (eval-891c41c045e0):
//   MB=3 (1056t/SM), early h_out store, bucketed cache policy:
//   192..3071: <3,0,0,2> (cs avoids +0.05..0.07ms nc regression below 3K!),
//   3072..12287: <3,3,0,0> (nc.L2::128B: -0.037ms @ 4K, -0.189ms @ 8K chained w/ qkv_proj),
//   >=12288: <3,4,0,2> (nc.L2::256B + st.wb(next_normed): -0.520ms @ 16K chained w/ qkv_proj, 20/20!).
template <int MB, int LD, int ST_H, int ST_N, bool C3_EF = false, bool GATHER = false>
__global__ __launch_bounds__(352, MB)
void post_ffn_fused_moesum_2816_stream_kernel(
    __nv_bfloat16* __restrict__ h_out,
    __nv_bfloat16* __restrict__ next_normed_out,
    const __nv_bfloat16* __restrict__ mlp_out,
    const __nv_bfloat16* __restrict__ cache3,
    const __nv_bfloat16* __restrict__ residual_in,
    const __nv_bfloat16* __restrict__ w_post_ff1,
    const __nv_bfloat16* __restrict__ w_post_ff2,
    const __nv_bfloat16* __restrict__ w_post_ff,
    const void* __restrict__ layer_scalar_ptr,
    bool scalar_is_bf16,
    const __nv_bfloat16* __restrict__ w_next_in,
    float eps,
    const int32_t* __restrict__ rev_idx = nullptr,
    const float* __restrict__ topk_weights = nullptr) {
    constexpr int D = 2816;
    constexpr int D8 = D / 8;
    constexpr int TOPK = 8;

    __shared__ float s_wm[11], s_we[11], s_wc[11], s_wn[11];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    uint64_t pol_ef = 0;
    if constexpr (C3_EF) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
    }
    auto load_c3 = [&](const bf16x8* p) -> bf16x8 {
        if constexpr (C3_EF && GATHER) {
            int4 r;
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                         : "l"(p), "l"(pol_ef));
            return *reinterpret_cast<const bf16x8*>(&r);
        } else if constexpr (C3_EF) {
            int4 r;
            asm volatile("ld.global.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                         : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                         : "l"(p), "l"(pol_ef));
            return *reinterpret_cast<const bf16x8*>(&r);
        } else {
            return ld_stream_bf16x8<LD>(p);
        }
    };

    bf16x8 mv;
    float eacc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if constexpr (GATHER) {
        const int4 r0_4 = __ldg(reinterpret_cast<const int4*>(rev_idx + row * TOPK));
        if (r0_4.x < 0) return;  // Early-return on dummy padded rows (topk_ids == -1).
        const int4 r1_4 = __ldg(reinterpret_cast<const int4*>(rev_idx + row * TOPK + 4));
        const float4 w0_4 = __ldg(reinterpret_cast<const float4*>(topk_weights + row * TOPK));
        const float4 w1_4 = __ldg(reinterpret_cast<const float4*>(topk_weights + row * TOPK + 4));
        int32_t raw_i[8] = {r0_4.x, r0_4.y, r0_4.z, r0_4.w, r1_4.x, r1_4.y, r1_4.z, r1_4.w};
        float wt[8] = {w0_4.x, w0_4.y, w0_4.z, w0_4.w, w1_4.x, w1_4.y, w1_4.z, w1_4.w};
        int32_t idx[8];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            bool ok = (raw_i[s] >= 0);
            idx[s] = ok ? raw_i[s] : 0;
            if (!ok) wt[s] = 0.0f;
        }
        mv = ld_stream_bf16x8<LD>(reinterpret_cast<const bf16x8*>(mlp_out + row * D) + tid);
        bf16x8 ca[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            ca[s] = load_c3(reinterpret_cast<const bf16x8*>(cache3 + static_cast<int64_t>(idx[s]) * D) + tid);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&ca[s]);
            float ws = wt[s];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                eacc[2 * k + 0] += f.x * ws;
                eacc[2 * k + 1] += f.y * ws;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            ca[s] = load_c3(reinterpret_cast<const bf16x8*>(cache3 + static_cast<int64_t>(idx[s + 4]) * D) + tid);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&ca[s]);
            float ws = wt[s + 4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                eacc[2 * k + 0] += f.x * ws;
                eacc[2 * k + 1] += f.y * ws;
            }
        }
    } else {
        const bf16x8* c3_row = reinterpret_cast<const bf16x8*>(cache3 + row * TOPK * D) + tid;
        mv = ld_stream_bf16x8<LD>(reinterpret_cast<const bf16x8*>(mlp_out + row * D) + tid);
        bf16x8 ca[4], cb[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) ca[s] = load_c3(c3_row + s * D8);
        #pragma unroll
        for (int s = 0; s < 4; ++s) cb[s] = load_c3(c3_row + (s + 4) * D8);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&ca[s]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                eacc[2 * k + 0] += f.x;
                eacc[2 * k + 1] += f.y;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&cb[s]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(p2[k]);
                eacc[2 * k + 0] += f.x;
                eacc[2 * k + 1] += f.y;
            }
        }
    }
    bf16x8 ev;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ev.v[j] = __float2bfloat16_rn(eacc[j]);

    float sq_m = 0.0f, sq_e = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float xm = __bfloat162float(mv.v[j]);
        float xe = __bfloat162float(ev.v[j]);
        sq_m = __fmaf_rn(xm, xm, sq_m);
        sq_e = __fmaf_rn(xe, xe, sq_e);
    }
    sq_m = warp_sum(sq_m);
    sq_e = warp_sum(sq_e);
    if (lane == 0) { s_wm[wid] = sq_m; s_we[wid] = sq_e; }
    __syncthreads();
    float tot_m = (lane < 11) ? s_wm[lane] : 0.0f;
    float tot_e = (lane < 11) ? s_we[lane] : 0.0f;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        tot_m += __shfl_xor_sync(0xffffffffu, tot_m, off, 32);
        tot_e += __shfl_xor_sync(0xffffffffu, tot_e, off, 32);
    }
    float inv_m = rsqrtf(tot_m / 2816.0f + eps);
    float inv_e = rsqrtf(tot_e / 2816.0f + eps);

    bf16x8 wp1 = ld_ro_bf16x8(w_post_ff1, tid);
    bf16x8 wp2 = ld_ro_bf16x8(w_post_ff2, tid);
    bf16x8 comb;
    float sq_c = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 h1 = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(mv.v[j]), inv_m), __bfloat162float(wp1.v[j])));
        __nv_bfloat16 h2 = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(ev.v[j]), inv_e), __bfloat162float(wp2.v[j])));
        __nv_bfloat16 cbv = __float2bfloat16_rn(__fadd_rn(__bfloat162float(h1), __bfloat162float(h2)));
        comb.v[j] = cbv;
        float cf = __bfloat162float(cbv);
        sq_c = __fmaf_rn(cf, cf, sq_c);
    }
    bf16x8 res = ld_stream_bf16x8<LD>(reinterpret_cast<const bf16x8*>(residual_in + row * D) + tid);
    float inv_c = rsqrtf(block_sum_352(sq_c, s_wc) / 2816.0f + eps);

    bf16x8 wpf = ld_ro_bf16x8(w_post_ff, tid);
    float l_scalar = scalar_is_bf16
        ? __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(layer_scalar_ptr)))
        : __ldg(static_cast<const float*>(layer_scalar_ptr));
    bf16x8 ho;
    float sq_n = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 pf = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(comb.v[j]), inv_c), __bfloat162float(wpf.v[j])));
        __nv_bfloat16 hr = __float2bfloat16_rn(__fadd_rn(__bfloat162float(pf), __bfloat162float(res.v[j])));
        __nv_bfloat16 hs = __float2bfloat16_rn(__fmul_rn(__bfloat162float(hr), l_scalar));
        ho.v[j] = hs;
        float hf = __bfloat162float(hs);
        sq_n = __fmaf_rn(hf, hf, sq_n);
    }
    st_stream_bf16x8<ST_H>(reinterpret_cast<bf16x8*>(h_out + row * D) + tid, ho);
    bf16x8 wnx = ld_ro_bf16x8(w_next_in, tid);
    float inv_n = rsqrtf(block_sum_352(sq_n, s_wn) / 2816.0f + eps);

    bf16x8 onx;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        onx.v[j] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(__bfloat162float(ho.v[j]), inv_n), __bfloat162float(wnx.v[j])));
    }
    st_stream_bf16x8<ST_N>(reinterpret_cast<bf16x8*>(next_normed_out + row * D) + tid, onx);
}

static thread_local bool s_defer_moe_sum = false;
static thread_local torch::Tensor s_deferred_cache3;
static thread_local torch::Tensor s_deferred_rev_idx;
static thread_local torch::Tensor s_deferred_topk_w;

static inline bool fuse_moe_sum_enabled() {
    const char* v = std::getenv("VLLM_GEMMA4_26B_FUSE_MOE_SUM_NORM");
    return !(v != nullptr && v[0] == '0' && v[1] == '\0');
}

bool try_defer_moe_sum_cuda(const torch::Tensor& cache3) {
    s_deferred_rev_idx.reset();
    s_deferred_topk_w.reset();
    if (!s_defer_moe_sum) return false;
    if (cache3.dim() == 3 && cache3.size(1) == 8 && cache3.size(2) == 2816 &&
        cache3.is_contiguous() && cache3.scalar_type() == at::kBFloat16 &&
        cache3.is_cuda()) {
        s_defer_moe_sum = false;
        s_deferred_cache3 = cache3;
        return true;
    }
    return false;
}

bool attach_deferred_gather_cuda(
    const torch::Tensor& rev_idx,
    const torch::Tensor& topk_weights) {
    if (!s_deferred_cache3.defined()) return false;
    const int64_t M = s_deferred_cache3.size(0);
    if (M < 192) return false;
    if (rev_idx.dim() == 1 && rev_idx.size(0) == M * 8 &&
        rev_idx.scalar_type() == at::kInt && rev_idx.is_contiguous() &&
        rev_idx.device() == s_deferred_cache3.device() &&
        topk_weights.dim() == 2 && topk_weights.size(0) == M && topk_weights.size(1) == 8 &&
        topk_weights.scalar_type() == at::kFloat && topk_weights.is_contiguous() &&
        topk_weights.device() == s_deferred_cache3.device()) {
        s_deferred_rev_idx = rev_idx;
        s_deferred_topk_w = topk_weights;
        return true;
    }
    return false;
}

// ============================================================================
// 3. Shared Dense MLP gate_up + gelu_tanh_and_mul (K=2816, nh=2112)
// ============================================================================
template <int M_VAL, int ROWS, int TPR, int UNROLL, bool USE_CS256 = false, int PDL_POS = 0>
__global__ void gu_gemv_k2816_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    int nh) {
    constexpr int K = 2816;
    constexpr int K8 = K / 8;  // 352 = 11 * 32
    constexpr int STEP = TPR * UNROLL;
    constexpr int N_IT = (K8 + STEP - 1) / STEP;
    constexpr bool EXACT_DIV = (K8 % STEP == 0);
    constexpr int WPR = TPR / 32;

    const int tid = threadIdx.x;
    const int row_in_cta = tid / TPR;
    const int lane_in_row = tid % TPR;
    const int row = blockIdx.x * ROWS + row_in_cta;
    if (row >= nh) return;

    const int4* wg8 = reinterpret_cast<const int4*>(w_gate + static_cast<int64_t>(row) * K);
    const int4* wu8 = reinterpret_cast<const int4*>(w_up + static_cast<int64_t>(row) * K);
    int4 vg0[UNROLL], vu0[UNROLL];
    #pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
        int idx = lane_in_row + u * TPR;
        if (EXACT_DIV || idx < K8) {
            vg0[u] = USE_CS256 ? ld_cs_256b_int4(wg8 + idx) : ld_cs_int4(wg8 + idx);
            vu0[u] = USE_CS256 ? ld_cs_256b_int4(wu8 + idx) : ld_cs_int4(wu8 + idx);
        }
    }
    const __nv_bfloat16* x_ready = pdl_wait_ptr(x);
    if constexpr (PDL_POS == 0) pdl_launch_dependents();
    const int4* x8_0 = reinterpret_cast<const int4*>(x_ready);
    const int4* x8_1 = (M_VAL > 1) ? reinterpret_cast<const int4*>(x_ready + K) : nullptr;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int base = lane_in_row + it * STEP;
        int4 vg[UNROLL], vu[UNROLL], vx0[UNROLL], vx1[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT_DIV || idx < K8) {
                vg[u] = (it == 0) ? vg0[u] : (USE_CS256 ? ld_cs_256b_int4(wg8 + idx) : ld_cs_int4(wg8 + idx));
                vu[u] = (it == 0) ? vu0[u] : (USE_CS256 ? ld_cs_256b_int4(wu8 + idx) : ld_cs_int4(wu8 + idx));
                vx0[u] = ld_ca_int4(x8_0 + idx);
                if constexpr (M_VAL > 1) vx1[u] = ld_ca_int4(x8_1 + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT_DIV || idx < K8) {
                const __nv_bfloat162* wg2 = reinterpret_cast<const __nv_bfloat162*>(&vg[u]);
                const __nv_bfloat162* wu2 = reinterpret_cast<const __nv_bfloat162*>(&vu[u]);
                const __nv_bfloat162* a0  = reinterpret_cast<const __nv_bfloat162*>(&vx0[u]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float2 fg = __bfloat1622float2(wg2[c]);
                    float2 fu = __bfloat1622float2(wu2[c]);
                    float2 f0 = __bfloat1622float2(a0[c]);
                    g0 = fmaf(f0.x, fg.x, fmaf(f0.y, fg.y, g0));
                    u0 = fmaf(f0.x, fu.x, fmaf(f0.y, fu.y, u0));
                }
                if constexpr (M_VAL > 1) {
                    const __nv_bfloat162* a1 = reinterpret_cast<const __nv_bfloat162*>(&vx1[u]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float2 fg = __bfloat1622float2(wg2[c]);
                        float2 fu = __bfloat1622float2(wu2[c]);
                        float2 f1 = __bfloat1622float2(a1[c]);
                        g1 = fmaf(f1.x, fg.x, fmaf(f1.y, fg.y, g1));
                        u1 = fmaf(f1.x, fu.x, fmaf(f1.y, fu.y, u1));
                    }
                }
            }
        }
    }

    if constexpr (PDL_POS == 1) pdl_launch_dependents();
    g0 = warp_sum(g0);
    u0 = warp_sum(u0);
    if constexpr (M_VAL > 1) {
        g1 = warp_sum(g1);
        u1 = warp_sum(u1);
    }

    if constexpr (WPR == 1) {
        if (lane_in_row == 0) {
            out[row] = exact_vllm_gelu_tanh_mul(g0, u0);
            if constexpr (M_VAL > 1) out[nh + row] = exact_vllm_gelu_tanh_mul(g1, u1);
        }
    } else {
        __shared__ float sg[ROWS][WPR];
        __shared__ float su[ROWS][WPR];
        __shared__ float sg1[ROWS][WPR];
        __shared__ float su1[ROWS][WPR];
        int w_in_row = lane_in_row >> 5;
        int lane = lane_in_row & 31;
        if (lane == 0) {
            sg[row_in_cta][w_in_row] = g0;
            su[row_in_cta][w_in_row] = u0;
            if constexpr (M_VAL > 1) {
                sg1[row_in_cta][w_in_row] = g1;
                su1[row_in_cta][w_in_row] = u1;
            }
        }
        __syncthreads();
        if (lane_in_row == 0) {
            float tg = 0.0f, tu = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPR; ++w) { tg += sg[row_in_cta][w]; tu += su[row_in_cta][w]; }
            out[row] = exact_vllm_gelu_tanh_mul(tg, tu);
            if constexpr (M_VAL > 1) {
                float tg1 = 0.0f, tu1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < WPR; ++w) { tg1 += sg1[row_in_cta][w]; tu1 += su1[row_in_cta][w]; }
                out[nh + row] = exact_vllm_gelu_tanh_mul(tg1, tu1);
            }
        }
    }
}


// Verified PDL co-resident gu_ksplit (HALF_B=8, NT=1 -> 2112/8 = 264 = 2x132 CTAs,
// K_SPLITS=11 -> 44/11 = 4 even chunks/warp, STAGES=2 -> 90,112 B SMEM so mlp_dn's
// 90,112 B PDL prologue co-resides on the SM [180,224 B <= 232,448 B!], TAIL_PDL=2).
// Chained gu->mlp_dn (30L, 357 MB rotating weights, eval-1eedf26d1975):
//   M=3:-5.4, M=4:-5.4, M=8:-5.6, M=12:-6.4, M=16:-6.2 us/30L (112/120 wins!).
template <int K_DIM, int K_SPLITS, int STAGES, int TAIL_PDL>
__global__ void gu_ksplit_nt1_mma_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    int M,
    int nh) {
    constexpr int BK = 64;
    constexpr int A_ELEMS = 16 * BK;
    constexpr int HALF_B = 8;
    constexpr int B_ROWS = 16;
    constexpr int B_ELEMS = B_ROWS * BK;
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

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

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
        // Issue HBM3-miss W cp.async BEFORE L2-hit X cp.async (-2.03 us @ M=16 [24/24], 0-ULP!)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = r0_ld + i * 4, ru = HALF_B + r;
            cp_async_cg_uncond(&sb[r * BK + swz64_col(r, c8_ld)], wg_cur + static_cast<int64_t>(i * 4) * K_DIM);
            cp_async_cg_uncond(&sb[ru * BK + swz64_col(ru, c8_ld)], wu_cur + static_cast<int64_t>(i * 4) * K_DIM);
        }
        wg_cur += BK; wu_cur += BK;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = r0_ld + i * 4, valid = ((x_mask >> i) & 1u) ? 1 : 0;
            cp_async_ca_zero(&sa[r * BK + swz64_col(r, c8_ld)],
                             valid ? (x_cur + static_cast<int64_t>(i * 4) * K_DIM) : x, valid);
        }
        x_cur += BK;
        cp_async_commit();
    };

    int preload = min(STAGES - 1, n_ch);
    for (int p = w_pref; p < preload; ++p) issue_stage(p);
    const int a_r = lane & 15, a_c = ((lane >> 4) & 1) << 3;
    const int b_r8 = lane & 7, b_off_col = (((lane >> 3) & 1) << 3);

    for (int c = 0; c < n_ch; ++c) {
        if (c == max(0, n_ch - TAIL_PDL)) pdl_launch_dependents();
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
            uint32_t ra[4], bg[2], bu[2];
            ldmatrix_x4(ra, &sa[a_r * BK + swz64_col(a_r, kk + a_c)]);
            ldmatrix_x2(bg, &sb[b_r8 * BK + swz64_col(b_r8, kk + b_off_col)]);
            ldmatrix_x2(bu, &sb[(HALF_B + b_r8) * BK + swz64_col(HALF_B + b_r8, kk + b_off_col)]);
            mma_m16n8k16_bf16(acc_g, ra, bg);
            mma_m16n8k16_bf16(acc_u, ra, bu);
        }
    }

    if (n_ch <= 0) pdl_launch_dependents();
    __syncthreads();
    float* red_g = reinterpret_cast<float*>(dyn_smem);
    constexpr int PER_KS = 128;
    float* red_u = red_g + K_SPLITS * PER_KS;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        red_g[ks * PER_KS + lane * 4 + i] = acc_g[i];
        red_u[ks * PER_KS + lane * 4 + i] = acc_u[i];
    }
    __syncthreads();

    if (threadIdx.x < 64) {
        int p = threadIdx.x;
        int idx = p * 2, ln = (idx >> 2) & 31, hi = p & 1;
        int r = (ln >> 2) + (hi ? 8 : 0);
        int c = n_base + (ln & 3) * 2;
        if (r < M && c + 1 < nh) {
            float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < K_SPLITS; ++k) {
                float2 vg = *reinterpret_cast<const float2*>(&red_g[k * PER_KS + idx]);
                float2 vu = *reinterpret_cast<const float2*>(&red_u[k * PER_KS + idx]);
                sg0 += vg.x; sg1 += vg.y; su0 += vu.x; su1 += vu.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(r) * nh + c]) =
                __halves2bfloat162(exact_vllm_gelu_tanh_mul(sg0, su0),
                                   exact_vllm_gelu_tanh_mul(sg1, su1));
        }
    }
}

template <int K_DIM, int K_SPLITS, int TILES_N, int STAGES>
__global__ void gu_ksplit_mma_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    int M,
    int nh) {
    constexpr int BK = 64;
    constexpr int A_ELEMS = 16 * BK;
    constexpr int B_ROWS = 2 * TILES_N * 16;
    constexpr int B_ELEMS = B_ROWS * BK;
    constexpr int HALF_B = TILES_N * 16;
    constexpr int HALF_CH = (HALF_B * 8) / 32;
    constexpr int NT = TILES_N * 2;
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
    const __nv_bfloat16* wu_cur = w_up + static_cast<int64_t>(n_base + r0_ld) * K_DIM + ch_start * BK + c8_ld;

    uint32_t x_mask = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if ((r0_ld + i * 4) < M) x_mask |= (1u << i);
    }

    float acc_g[NT][4], acc_u[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) { acc_g[t][i] = 0.0f; acc_u[t][i] = 0.0f; }
    }

    const int w_pref = min(2, min(STAGES - 1, n_ch));
    for (int wp = 0; wp < w_pref; ++wp) {
        __nv_bfloat16* sb0 = wb + wp * B_ELEMS;
        #pragma unroll
        for (int i = 0; i < HALF_CH; ++i) {
            int r = r0_ld + i * 4, ru = HALF_B + r;
            cp_async_cg_uncond(&sb0[r * BK + swz64_col(r, c8_ld)],
                               wg_cur + static_cast<int64_t>(i * 4) * K_DIM);
            cp_async_cg_uncond(&sb0[ru * BK + swz64_col(ru, c8_ld)],
                               wu_cur + static_cast<int64_t>(i * 4) * K_DIM);
        }
        wg_cur += BK;
        wu_cur += BK;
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
            cp_async_cg_uncond(&sb[r * BK + swz64_col(r, c8_ld)],
                               wg_cur + static_cast<int64_t>(i * 4) * K_DIM);
            cp_async_cg_uncond(&sb[ru * BK + swz64_col(ru, c8_ld)],
                               wu_cur + static_cast<int64_t>(i * 4) * K_DIM);
        }
        wg_cur += BK;
        wu_cur += BK;
        cp_async_commit();
    };

    int preload = min(STAGES - 1, n_ch);
    for (int p = w_pref; p < preload; ++p) issue_stage(p);
    const int a_r = lane & 15, a_c = ((lane >> 4) & 1) << 3;
    const int b_off_row = (((lane >> 4) & 1) << 3) + (lane & 7);
    const int b_off_col = (((lane >> 3) & 1) << 3);

    for (int c = 0; c < n_ch; ++c) {
        if (c == n_ch - 1) pdl_launch_dependents();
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

    if (n_ch <= 0) pdl_launch_dependents();
    __syncthreads();
    float* red_g = reinterpret_cast<float*>(dyn_smem);
    constexpr int PER_KS = NT * 128;
    float* red_u = red_g + K_SPLITS * PER_KS;
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            red_g[ks * PER_KS + t * 128 + lane * 4 + i] = acc_g[t][i];
            red_u[ks * PER_KS + t * 128 + lane * 4 + i] = acc_u[t][i];
        }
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
            float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < K_SPLITS; ++k) {
                float2 vg = *reinterpret_cast<const float2*>(&red_g[k * PER_KS + idx]);
                float2 vu = *reinterpret_cast<const float2*>(&red_u[k * PER_KS + idx]);
                sg0 += vg.x; sg1 += vg.y;
                su0 += vu.x; su1 += vu.y;
            }
            __nv_bfloat162 packed = __halves2bfloat162(
                exact_vllm_gelu_tanh_mul(sg0, su0),
                exact_vllm_gelu_tanh_mul(sg1, su1));
            *reinterpret_cast<__nv_bfloat162*>(&out[static_cast<int64_t>(r) * nh + c]) = packed;
        }
    }
}

template <bool STREAM>
__global__ void gelu_tanh_and_mul_2112_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ in,
    int M) {
    constexpr int D = 2112;
    constexpr int D8 = D / 8;  // 264
    const int64_t row = blockIdx.x;
    const int col8 = threadIdx.x;
    if (row >= M || col8 >= D8) return;
    const int4* in8 = reinterpret_cast<const int4*>(in + row * (2 * D));
    int4* out8 = reinterpret_cast<int4*>(out + row * D);
    int4 g_raw = STREAM ? ld_cs_int4(in8 + col8) : in8[col8];
    int4 u_raw = STREAM ? ld_cs_int4(in8 + D8 + col8) : in8[D8 + col8];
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
        float act = __bfloat162float(__float2bfloat16_rn(0.5f * g * (1.0f + tanhf(inner))));
        ov.v[j] = __float2bfloat16_rn(act * u);
    }
    int4 raw = *reinterpret_cast<const int4*>(&ov);
    if constexpr (STREAM) st_cs_int4(out8 + col8, raw);
    else out8[col8] = raw;
}

template <int LD = 1, int ST = 2>
__global__ __launch_bounds__(256, 8)
void gelu_tanh_and_mul_2112_flat_cs256_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ in,
    int64_t total_chunks) {
    constexpr int D = 2112;
    constexpr int D8 = 264;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total_chunks) return;
    const int64_t row = idx / D8;
    const int col8 = static_cast<int>(idx - row * D8);
    const bf16x8* in8 = reinterpret_cast<const bf16x8*>(in + row * (2 * D));
    bf16x8* out8 = reinterpret_cast<bf16x8*>(out + row * D);
    bf16x8 gv = ld_stream_bf16x8<LD>(in8 + col8);
    bf16x8 uv = ld_stream_bf16x8<LD>(in8 + D8 + col8);
    bf16x8 ov;
    constexpr float kBeta = 0.7978845608028654f;
    constexpr float kKappa = 0.044715f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float g = __bfloat162float(gv.v[j]);
        float u = __bfloat162float(uv.v[j]);
        float inner = kBeta * (g + kKappa * g * g * g);
        float act = __bfloat162float(__float2bfloat16_rn(0.5f * g * (1.0f + tanhf(inner))));
        ov.v[j] = __float2bfloat16_rn(act * u);
    }
    st_stream_bf16x8<ST>(out8 + col8, ov);
}

// ============================================================================
// 4. Shared Dense MLP down_proj (K=2112, N=2816)
// ============================================================================
template <int M_VAL, int K_CONST, int ROWS, int TPR, int UNROLL, bool USE_CS256 = false, int PDL_POS = 0>
__global__ void lin_gemv_kconst_kernel(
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
            vw0[u] = USE_CS256 ? ld_cs_256b_int4(w8 + idx) : ld_cs_int4(w8 + idx);
        }
    }
    const __nv_bfloat16* x_ready = pdl_wait_ptr(x);
    if constexpr (PDL_POS == 0) pdl_launch_dependents();
    const int4* x8_0 = reinterpret_cast<const int4*>(x_ready);
    const int4* x8_1 = (M_VAL > 1) ? reinterpret_cast<const int4*>(x_ready + K_CONST) : nullptr;

    float a0_acc = 0.0f, a1_acc = 0.0f;
    #pragma unroll
    for (int it = 0; it < N_IT; ++it) {
        int base = it * STEP + lane_in_row;
        int4 vw[UNROLL], vx0[UNROLL], vx1[UNROLL];
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                vw[u] = (it == 0) ? vw0[u] : (USE_CS256 ? ld_cs_256b_int4(w8 + idx) : ld_cs_int4(w8 + idx));
                vx0[u] = ld_ca_int4(x8_0 + idx);
                if constexpr (M_VAL > 1) vx1[u] = ld_ca_int4(x8_1 + idx);
            }
        }
        #pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            int idx = base + u * TPR;
            if (EXACT || idx < K8) {
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&vw[u]);
                const __nv_bfloat162* x2_0 = reinterpret_cast<const __nv_bfloat162*>(&vx0[u]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float2 fw = __bfloat1622float2(w2[c]);
                    float2 fx = __bfloat1622float2(x2_0[c]);
                    a0_acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, a0_acc));
                }
                if constexpr (M_VAL > 1) {
                    const __nv_bfloat162* x2_1 = reinterpret_cast<const __nv_bfloat162*>(&vx1[u]);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float2 fw = __bfloat1622float2(w2[c]);
                        float2 fx = __bfloat1622float2(x2_1[c]);
                        a1_acc = fmaf(fx.x, fw.x, fmaf(fx.y, fw.y, a1_acc));
                    }
                }
            }
        }
    }

    if constexpr (PDL_POS == 1) pdl_launch_dependents();
    a0_acc = warp_sum(a0_acc);
    if constexpr (M_VAL > 1) a1_acc = warp_sum(a1_acc);

    if constexpr (WPR == 1) {
        if (lane_in_row == 0) {
            out[row] = __float2bfloat16_rn(a0_acc);
            if constexpr (M_VAL > 1) out[N + row] = __float2bfloat16_rn(a1_acc);
        }
    } else {
        __shared__ float s0[ROWS][WPR];
        __shared__ float s1[ROWS][WPR];
        int w_in_row = lane_in_row >> 5;
        int lane = lane_in_row & 31;
        if (lane == 0) {
            s0[row_in_cta][w_in_row] = a0_acc;
            if constexpr (M_VAL > 1) s1[row_in_cta][w_in_row] = a1_acc;
        }
        __syncthreads();
        if (lane_in_row == 0) {
            float t0 = 0.0f;
            #pragma unroll
            for (int w = 0; w < WPR; ++w) t0 += s0[row_in_cta][w];
            out[row] = __float2bfloat16_rn(t0);
            if constexpr (M_VAL > 1) {
                float t1 = 0.0f;
                #pragma unroll
                for (int w = 0; w < WPR; ++w) t1 += s1[row_in_cta][w];
                out[N + row] = __float2bfloat16_rn(t1);
            }
        }
    }
}

template <int K_DIM, int K_SPLITS, int TILES_N, int STAGES>
__global__ void lin_ksplit_mma_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w,
    int M,
    int N) {
    constexpr int BK = 64;
    constexpr int B_ROWS = TILES_N * 16;
    constexpr int B_CH = (B_ROWS * 8) / 32;
    const int tid = threadIdx.x, ks = tid >> 5, lane = tid & 31, n_base = blockIdx.x * B_ROWS;
    if (n_base >= N) return;

    extern __shared__ char dyn_smem[];
    __nv_bfloat16* smem_a = reinterpret_cast<__nv_bfloat16*>(dyn_smem);
    __nv_bfloat16* smem_b = reinterpret_cast<__nv_bfloat16*>(
        dyn_smem + static_cast<size_t>(K_SPLITS) * STAGES * (16 * BK) * sizeof(__nv_bfloat16));
    __nv_bfloat16* wa = smem_a + (ks * STAGES) * (16 * BK);
    __nv_bfloat16* wb = smem_b + (ks * STAGES) * (B_ROWS * BK);

    constexpr int chunks_total = K_DIM / BK;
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
        __nv_bfloat16* sb0 = wb + wp * (B_ROWS * BK);
        int k0 = (ch_start + wp) * BK;
        #pragma unroll
        for (int i = 0; i < B_CH; ++i) {
            int r = (lane >> 3) + i * 4, c8 = (lane & 7) << 3;
            cp_async_cg_uncond(&sb0[r * BK + swz64_col(r, c8)],
                               &w[static_cast<int64_t>(n_base + r) * K_DIM + k0 + c8]);
        }
    }

    const __nv_bfloat16* x = pdl_wait_ptr(x_in);
    pdl_launch_dependents();
    for (int wp = 0; wp < w_pref; ++wp) {
        __nv_bfloat16* sa0 = wa + wp * (16 * BK);
        int k0 = (ch_start + wp) * BK;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = (lane >> 3) + i * 4, c8 = (lane & 7) << 3;
            int valid = (r < M) ? 1 : 0;
            cp_async_ca_zero(&sa0[r * BK + swz64_col(r, c8)],
                             valid ? &x[static_cast<int64_t>(r) * K_DIM + k0 + c8] : x, valid);
        }
        cp_async_commit();
    }

    auto issue_stage = [&](int stage, int k0) {
        __nv_bfloat16* sa = wa + stage * (16 * BK);
        __nv_bfloat16* sb = wb + stage * (B_ROWS * BK);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = (lane >> 3) + i * 4, c8 = (lane & 7) << 3;
            int valid = (r < M) ? 1 : 0;
            cp_async_ca_zero(&sa[r * BK + swz64_col(r, c8)],
                             valid ? &x[static_cast<int64_t>(r) * K_DIM + k0 + c8] : x, valid);
        }
        #pragma unroll
        for (int i = 0; i < B_CH; ++i) {
            int r = (lane >> 3) + i * 4, c8 = (lane & 7) << 3;
            cp_async_cg_uncond(&sb[r * BK + swz64_col(r, c8)],
                               &w[static_cast<int64_t>(n_base + r) * K_DIM + k0 + c8]);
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

    __syncthreads();
    float* red = reinterpret_cast<float*>(dyn_smem);
    constexpr int PER_KS = TILES_N * 2 * 128;
    #pragma unroll
    for (int t = 0; t < TILES_N * 2; ++t)
        #pragma unroll
        for (int i = 0; i < 4; ++i) red[ks * PER_KS + t * 128 + lane * 4 + i] = acc[t][i];
    __syncthreads();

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
            float s0 = 0.0f, s1 = 0.0f;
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

// ============================================================================
// C++ Launchers & TORCH_LIBRARY bindings
// ============================================================================
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
post_attn_pre_ffn_norms_cuda(
    const torch::Tensor& attn_out,
    const torch::Tensor& residual_in,
    const torch::Tensor& w_post_attn,
    const torch::Tensor& w_pre_ff1,
    const torch::Tensor& w_pre_ff2,
    const torch::Tensor& router_scale,
    double root_size_bf16_f,
    double eps) {
    const int64_t M = attn_out.size(0);
    auto h_res = torch::empty_like(attn_out);
    auto h_ff1 = torch::empty_like(attn_out);
    auto h_ff2 = torch::empty_like(attn_out);
    auto h_rtr = torch::empty_like(attn_out);
    if (M == 0) return {h_res, h_ff1, h_ff2, h_rtr};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool rs_is_bf16 = (router_scale.scalar_type() == at::kBFloat16);
    const __nv_bfloat16* rs_bf16 = rs_is_bf16
        ? reinterpret_cast<const __nv_bfloat16*>(router_scale.data_ptr())
        : nullptr;
    const float* rs_fp32 = rs_is_bf16
        ? nullptr
        : router_scale.data_ptr<float>();

    if (M >= 256 && rs_is_bf16) {
        auto kpa = (M < 3072)   ? post_attn_pre_ffn_norm_2816_stream_kernel<5, 4, 1, 1, 2>
                 : (M <= 10240) ? post_attn_pre_ffn_norm_2816_stream_kernel<5, 0, 0, 0, 2>
                                : post_attn_pre_ffn_norm_2816_stream_kernel<5, 4, 1, 1, 1>;
        kpa<<<static_cast<uint32_t>(M), 352, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(h_res.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(h_ff1.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(h_ff2.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(h_rtr.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_post_attn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_pre_ff1.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_pre_ff2.data_ptr()),
            rs_bf16,
            static_cast<float>(root_size_bf16_f),
            static_cast<float>(eps));
    } else if (M >= 256) {
        post_attn_pre_ffn_norm_2816_kernel<true><<<static_cast<uint32_t>(M), 352, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(h_res.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(h_ff1.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(h_ff2.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(h_rtr.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_post_attn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_pre_ff1.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_pre_ff2.data_ptr()),
            rs_bf16, rs_fp32,
            static_cast<float>(root_size_bf16_f),
            static_cast<float>(eps));
    } else {
        launch_pdl(
            post_attn_pre_ffn_norm_2816_kernel<false>,
            dim3(static_cast<uint32_t>(M)), dim3(352), 0, stream,
            reinterpret_cast<__nv_bfloat16*>(h_res.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(h_ff1.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(h_ff2.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(h_rtr.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_post_attn.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_pre_ff1.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_pre_ff2.data_ptr()),
            rs_bf16, rs_fp32,
            static_cast<float>(root_size_bf16_f),
            static_cast<float>(eps));
    }
    s_deferred_cache3.reset();
    s_deferred_rev_idx.reset();
    s_deferred_topk_w.reset();
    s_defer_moe_sum = fuse_moe_sum_enabled();
    return {h_res, h_ff1, h_ff2, h_rtr};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
post_attn_pre_ffn_norms_5t_cuda(
    const torch::Tensor& attn_out,
    const torch::Tensor& residual_in,
    const torch::Tensor& w_post_attn,
    const torch::Tensor& w_pre_ff1,
    const torch::Tensor& w_pre_ff2,
    double eps) {
    const int64_t M = attn_out.size(0);
    auto h_res = torch::empty_like(attn_out);
    auto h_ff1 = torch::empty_like(attn_out);
    auto h_ff2 = torch::empty_like(attn_out);
    auto inv_rms = torch::empty({M}, attn_out.options().dtype(at::kFloat));
    if (M == 0) return {h_res, h_ff1, h_ff2, inv_rms};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto* hr = reinterpret_cast<__nv_bfloat16*>(h_res.data_ptr());
    auto* hf1 = reinterpret_cast<__nv_bfloat16*>(h_ff1.data_ptr());
    auto* hf2 = reinterpret_cast<__nv_bfloat16*>(h_ff2.data_ptr());
    float* ir = inv_rms.data_ptr<float>();
    const auto* ao = reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr());
    const auto* ri = reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr());
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w_post_attn.data_ptr());
    const auto* w1 = reinterpret_cast<const __nv_bfloat16*>(w_pre_ff1.data_ptr());
    const auto* w2 = reinterpret_cast<const __nv_bfloat16*>(w_pre_ff2.data_ptr());
    const float eps_f = static_cast<float>(eps);

    if (M >= 64) {
        auto k5 = (M < 3072)    ? post_attn_pre_ffn_norm_5t_2816_stream_kernel<5, 0, 2, 2, 0>
                : (M <= 10240)  ? post_attn_pre_ffn_norm_5t_2816_stream_kernel<4, 0, 2, 0, 0>
                                : post_attn_pre_ffn_norm_5t_2816_stream_kernel<5, 4, 0, 0, 0>;
        k5<<<static_cast<uint32_t>(M), 352, 0, stream>>>(
            hr, hf1, hf2, ir, ao, ri, wp, w1, w2, eps_f);
    } else {
        if (M <= 16) {
            launch_pdl(
                post_attn_pre_ffn_norm_5t_2816_dec_kernel<2, 1>,
                dim3(static_cast<uint32_t>(M)), dim3(352), 0, stream,
                hr, hf1, hf2, ir, ao, ri, wp, w1, w2, eps_f);
        } else {
            launch_pdl(
                post_attn_pre_ffn_norm_5t_2816_dec_kernel<4, 1>,
                dim3(static_cast<uint32_t>(M)), dim3(352), 0, stream,
                hr, hf1, hf2, ir, ao, ri, wp, w1, w2, eps_f);
        }
    }
    s_deferred_cache3.reset();
    s_deferred_rev_idx.reset();
    s_deferred_topk_w.reset();
    s_defer_moe_sum = fuse_moe_sum_enabled();
    return {h_res, h_ff1, h_ff2, inv_rms};
}

template <typename IdT>
static inline void launch_embed_scale_norm_t(
    __nv_bfloat16* ro, __nv_bfloat16* no, const IdT* ids,
    const __nv_bfloat16* ew, const __nv_bfloat16* wi,
    int64_t M, int64_t V, float nf, float ep, cudaStream_t stream) {
    const uint32_t grid = static_cast<uint32_t>(M);
    if (M < 64) {
        launch_pdl(
            embed_scale_norm_2816_kernel<IdT, true, 5, 0, 2, 2>,
            dim3(grid), dim3(352), 0, stream,
            ro, no, ids, ew, wi, V, nf, ep);
    } else if (M <= 8192) {
        embed_scale_norm_2816_kernel<IdT, false, 5, 4, 0, 2><<<grid, 352, 0, stream>>>(
            ro, no, ids, ew, wi, V, nf, ep);
    } else {
        embed_scale_norm_2816_kernel<IdT, false, 5, 0, 0, 2><<<grid, 352, 0, stream>>>(
            ro, no, ids, ew, wi, V, nf, ep);
    }
}

std::tuple<torch::Tensor, torch::Tensor>
embed_scale_norm_cuda(
    const torch::Tensor& input_ids,
    const torch::Tensor& embed_weight,
    const torch::Tensor& w_in0,
    double normalizer_f,
    double eps) {
    TORCH_CHECK(input_ids.is_cuda() && input_ids.dim() == 1,
                "gemma4_26b_embed_scale_norm expects 1D CUDA input_ids");
    TORCH_CHECK(embed_weight.is_cuda() && embed_weight.dim() == 2 &&
                embed_weight.size(1) == 2816 &&
                embed_weight.scalar_type() == at::kBFloat16 &&
                embed_weight.is_contiguous(),
                "gemma4_26b_embed_scale_norm expects contiguous [V, 2816] bf16 embed_weight");
    const int64_t M = input_ids.size(0);
    const int64_t V = embed_weight.size(0);
    auto res_out = torch::empty({M, 2816}, embed_weight.options());
    auto norm_out = torch::empty({M, 2816}, embed_weight.options());
    if (M == 0) return {res_out, norm_out};

    auto ids_c = input_ids.is_contiguous() ? input_ids : input_ids.contiguous();
    auto w0_c = w_in0.is_contiguous() ? w_in0 : w_in0.contiguous();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto* ro = reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr());
    auto* no = reinterpret_cast<__nv_bfloat16*>(norm_out.data_ptr());
    const auto* ew = reinterpret_cast<const __nv_bfloat16*>(embed_weight.data_ptr());
    const auto* wi = reinterpret_cast<const __nv_bfloat16*>(w0_c.data_ptr());
    const float nf = static_cast<float>(normalizer_f);
    const float ep = static_cast<float>(eps);
    if (ids_c.scalar_type() == at::kInt) {
        launch_embed_scale_norm_t<int32_t>(
            ro, no, ids_c.data_ptr<int32_t>(), ew, wi, M, V, nf, ep, stream);
    } else if (ids_c.scalar_type() == at::kLong) {
        launch_embed_scale_norm_t<int64_t>(
            ro, no, ids_c.data_ptr<int64_t>(), ew, wi, M, V, nf, ep, stream);
    } else {
        TORCH_CHECK(false, "gemma4_26b_embed_scale_norm expects int32 or int64 input_ids");
    }
    return {res_out, norm_out};
}

std::tuple<torch::Tensor, torch::Tensor>
post_ffn_cross_layer_norms_cuda(
    const torch::Tensor& mlp_out,
    const torch::Tensor& moe_out,
    const torch::Tensor& residual_in,
    const torch::Tensor& w_post_ff1,
    const torch::Tensor& w_post_ff2,
    const torch::Tensor& w_post_ff,
    const torch::Tensor& layer_scalar,
    const torch::Tensor& w_next_in,
    double eps) {
    const int64_t M = mlp_out.size(0);
    auto h_out = torch::empty_like(mlp_out);
    auto next_normed = torch::empty_like(mlp_out);
    if (M == 0) return {h_out, next_normed};

    s_defer_moe_sum = false;
    torch::Tensor c3 = std::move(s_deferred_cache3);
    torch::Tensor rev_i = std::move(s_deferred_rev_idx);
    torch::Tensor topk_w = std::move(s_deferred_topk_w);
    s_deferred_cache3.reset();
    s_deferred_rev_idx.reset();
    s_deferred_topk_w.reset();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool scalar_is_bf16 = (layer_scalar.scalar_type() == at::kBFloat16);
    if (c3.defined() && c3.size(0) == M && c3.size(1) == 8 && c3.size(2) == 2816 &&
        c3.is_contiguous() && c3.scalar_type() == at::kBFloat16 &&
        c3.device() == mlp_out.device()) {
        // STREAM threshold raised 64->192 (eval-0dbf7a9875b9: -14.4/-9.7/-6.5 us @ M=64/96/128, 0/0 bit-exact!)
        if (M >= 192) {
            const bool use_gather = (
                rev_i.defined() && topk_w.defined() &&
                rev_i.size(0) == M * 8 && topk_w.size(0) == M &&
                rev_i.device() == mlp_out.device() && topk_w.device() == mlp_out.device());
            if (use_gather) {
                // v12 e4: MB=4 + 4+4 register-pipelined gather + nc.L1::no_allocate.ev1.L2::128B
                // (2x occupancy 34.4%->68.8%, 0-ULP bit-exact, 20/20 wins -7.9..-10.2 us @ M=12K..16K!).
                static const bool g_pff_gather_v12 = []() {
                    const char* e = std::getenv("VLLM_GEMMA4_26B_PFF_GATHER_V12");
                    return !(e != nullptr && e[0] == '0' && e[1] == '\0');
                }();
                auto kg = g_pff_gather_v12
                    ? post_ffn_fused_moesum_2816_stream_kernel<4, 0, 0, 2, true, true>
                    : post_ffn_fused_moesum_2816_stream_kernel<2, 0, 0, 2, false, true>;
                kg<<<static_cast<uint32_t>(M), 352, 0, stream>>>(
                    reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(next_normed.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(c3.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(w_post_ff1.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(w_post_ff2.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(w_post_ff.data_ptr()),
                    layer_scalar.data_ptr(),
                    scalar_is_bf16,
                    reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr()),
                    static_cast<float>(eps),
                    rev_i.data_ptr<int32_t>(),
                    topk_w.data_ptr<float>());
            } else {
                // Preserves e3 #216 v11_e3_lane_d_dropin C3_EF=true (evict_first) for 2048 <= M < 12288!
                auto kpf = (M < 2048)  ? post_ffn_fused_moesum_2816_stream_kernel<3, 0, 0, 2, false, false>
                         : (M < 12288) ? post_ffn_fused_moesum_2816_stream_kernel<3, 3, 0, 2, true, false>
                                       : post_ffn_fused_moesum_2816_stream_kernel<3, 4, 0, 2, false, false>;
                kpf<<<static_cast<uint32_t>(M), 352, 0, stream>>>(
                    reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()),
                    reinterpret_cast<__nv_bfloat16*>(next_normed.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(c3.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(w_post_ff1.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(w_post_ff2.data_ptr()),
                    reinterpret_cast<const __nv_bfloat16*>(w_post_ff.data_ptr()),
                    layer_scalar.data_ptr(),
                    scalar_is_bf16,
                    reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr()),
                    static_cast<float>(eps),
                    nullptr,
                    nullptr);
            }
        } else if (M == 2) {
            launch_pdl(
                post_ffn_fused_moesum_2816_kernel<false, 1, 2>,
                dim3(static_cast<uint32_t>(M)), dim3(352), 0, stream,
                reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(next_normed.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(c3.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_post_ff1.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_post_ff2.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_post_ff.data_ptr()),
                layer_scalar.data_ptr(),
                scalar_is_bf16,
                reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr()),
                static_cast<float>(eps));
        } else if (M <= 16) {
            // MB=1 (<=16 CTAs across 132 SMs -> 0 occupancy loss) + pdl_wait_2 + early h_out store:
            // -5.89 us @ M=16 (-6.5s), -3.15 us @ M=12 (-5.6s), -2.50 us @ M=8 (-6.3s), 0-ULP exact.
            launch_pdl(
                post_ffn_fused_moesum_2816_kernel<false, 0, 1>,
                dim3(static_cast<uint32_t>(M)), dim3(352), 0, stream,
                reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(next_normed.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(c3.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_post_ff1.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_post_ff2.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_post_ff.data_ptr()),
                layer_scalar.data_ptr(),
                scalar_is_bf16,
                reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr()),
                static_cast<float>(eps));
        } else {
            // Zero-spill MB=3 (REG=56, STACK=0, LDL=0, STL=0) + PDL_POS=1 for 17 <= M < 192 (-40..-55 us).
            launch_pdl(
                post_ffn_fused_moesum_2816_kernel<false, 1, 3>,
                dim3(static_cast<uint32_t>(M)), dim3(352), 0, stream,
                reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(next_normed.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(c3.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_post_ff1.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_post_ff2.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_post_ff.data_ptr()),
                layer_scalar.data_ptr(),
                scalar_is_bf16,
                reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr()),
                static_cast<float>(eps));
        }
        return {h_out, next_normed};
    }
    if (M >= 256) {
        post_ffn_cross_layer_norm_2816_kernel<true><<<static_cast<uint32_t>(M), 352, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(next_normed.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(moe_out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_post_ff1.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_post_ff2.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_post_ff.data_ptr()),
            layer_scalar.data_ptr(),
            scalar_is_bf16,
            reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr()),
            static_cast<float>(eps));
    } else {
        launch_pdl(
            post_ffn_cross_layer_norm_2816_kernel<false>,
            dim3(static_cast<uint32_t>(M)), dim3(352), 0, stream,
            reinterpret_cast<__nv_bfloat16*>(h_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(next_normed.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(moe_out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_post_ff1.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_post_ff2.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_post_ff.data_ptr()),
            layer_scalar.data_ptr(),
            scalar_is_bf16,
            reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr()),
            static_cast<float>(eps));
    }
    return {h_out, next_normed};
}

static bool s_smem_init = false;
static void ensure_smem_attrs() {
    if (s_smem_init) return;
    constexpr size_t gu_smem = 11 * 2 * (16 * 64 + 16 * 64) * sizeof(__nv_bfloat16);  // 90112 B (PDL co-resident!)
    constexpr size_t dn_smem = 11 * 2 * (16 * 64 + 16 * 64) * sizeof(__nv_bfloat16);  // 90112 B
    cudaFuncSetAttribute(gu_ksplit_nt1_mma_kernel<2816, 11, 2, 1>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, gu_smem);
    cudaFuncSetAttribute(lin_ksplit_mma_kernel<2112, 11, 1, 2>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, dn_smem);
    s_smem_init = true;
}


struct LtCachedAlgo {
    bool valid = false;
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatrixLayout_t layA = nullptr;
    cublasLtMatrixLayout_t layB = nullptr;
    cublasLtMatrixLayout_t layC = nullptr;
};
struct LtDevCtx {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    void* ws = nullptr;
    static constexpr size_t WS_BYTES = 4096;
    std::unordered_map<uint64_t, LtCachedAlgo> cache;
};
static std::unordered_map<int, LtDevCtx> g_lt_ctx;

static LtDevCtx& get_lt_ctx(int dev) {
    auto it = g_lt_ctx.find(dev);
    if (it != g_lt_ctx.end()) return it->second;
    LtDevCtx ctx;
    cublasLtCreate(&ctx.handle);
    cublasLtMatmulDescCreate(&ctx.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(ctx.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(ctx.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cudaMalloc(&ctx.ws, LtDevCtx::WS_BYTES);
    cudaMemset(ctx.ws, 0, LtDevCtx::WS_BYTES);
    auto [ins, _] = g_lt_ctx.emplace(dev, std::move(ctx));
    return ins->second;
}

static void warmup_lt_ctx_cuda() {
    int dev = 0;
    cudaGetDevice(&dev);
    get_lt_ctx(dev);
}

static bool try_mlp_cublaslt(
    torch::Tensor& out, const torch::Tensor& x, const torch::Tensor& w, cudaStream_t stream) {
    static const bool enabled = []() {
        const char* v = std::getenv("VLLM_GEMMA4_26B_CUBLASLT");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    if (!enabled) return false;
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(w.size(0));
    struct Ent { int M, K, N, tile; uint16_t cl; uint32_t cust; size_t ws; };
    // Verified 0.000000 bit-exact >=3.6sigma winners (eval-78d082b2dd13, eval-cee9565107b1, eval-b27825bbc710)
    // ws=0 eliminates the 4B cudaMemsetAsync node inside piecewise CUDAGraphs via static scheduling.
    static constexpr Ent kMlpLt[] = {
        // Verified 0-ULP bit-exact >=3.6sigma warm-700W-TDP winners (eval-36c6075fd37f + eval-34d80729cbbb; 0 ws!=0!)
        {  512, 2816, 4224, 184, 9, 0,    0},
        {  512, 2112, 2816, 401, 2, 5,    0},
        {  640, 2816, 4224,  29, 2, 5,    0},
        {  640, 2112, 2816, 403, 2, 5,    0},
        {  768, 2816, 4224,  32, 5, 7,    0},
        {  896, 2816, 4224, 414, 2, 7,    0},
        {  896, 2112, 2816, 407, 3, 1,    0},
        { 1280, 2112, 2816, 413, 2, 5,    0},
        { 1536, 2816, 4224,  31, 5, 6,    0},
        { 1536, 2112, 2816,  19, 2, 1,    0},
        { 1792, 2816, 4224, 414, 2, 7,    0},
        { 1792, 2112, 2816, 407, 2, 3,    0},
        { 2048, 2816, 4224,  23, 5, 7,    0},
        { 3072, 2816, 4224,  23, 5, 6,    0},
        { 3072, 2112, 2816, 201, 5, 2,    0},
        { 4096, 2816, 4224, 201, 5, 2,    0},
        { 4096, 2112, 2816, 201, 5, 2,    0},
        { 4112, 2816, 4224, 201, 2, 0,    0},
        { 4112, 2112, 2816, 201, 3, 0,    0},
        { 8192, 2816, 4224,  20, 5, 3,    0},
        { 8192, 2112, 2816, 201, 5, 2,    0},
        { 8208, 2816, 4224, 201, 5, 2,    0},
        { 8208, 2112, 2816, 407, 3, 1,    0},
        {12288, 2816, 4224, 184, 5, 2,    0},
        {12288, 2112, 2816,  20, 3, 1,    0},
        {12289, 2816, 4224, 465, 5, 7,    0},
        {12289, 2112, 2816, 415, 3, 5,    0},
        {12304, 2816, 4224, 201, 5, 2,    0},
        {12304, 2112, 2816,  29, 3, 1,    0},
        {16368, 2816, 4224, 201, 5, 2,    0},
        {16368, 2112, 2816, 201, 5, 2,    0},
        {16384, 2816, 4224, 166, 3, 0,    0},
        {16384, 2112, 2816, 406, 3, 1,    0},
    };
    int tile = 0;
    uint16_t cl = 0;
    uint32_t cust = 0;
    size_t ws_use = LtDevCtx::WS_BYTES;
    bool hit = false;
    const int m_lu = (M >= 12289 && M <= 12303) ? 12289
                   : (M >= 16368 && M <= 16383) ? 16368 : M;
    for (const auto& e : kMlpLt) {
        if (e.M == m_lu && e.K == K && e.N == N) { tile = e.tile; cl = e.cl; cust = e.cust; ws_use = e.ws; hit = true; break; }
    }
    if (!hit) return false;
    const int dev = x.get_device();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_st);
    if (cap_st != cudaStreamCaptureStatusNone && g_lt_ctx.find(dev) == g_lt_ctx.end()) {
        return false;
    }
    LtDevCtx& ctx = get_lt_ctx(dev);
    uint64_t key = (static_cast<uint64_t>(M) << 32) | (static_cast<uint64_t>(K) << 16) | static_cast<uint64_t>(N);
    auto it = ctx.cache.find(key);
    if (it == ctx.cache.end()) {
        LtCachedAlgo ca{};
        cublasLtMatrixLayoutCreate(&ca.layA, CUDA_R_16BF, K, N, K);
        cublasLtMatrixLayoutCreate(&ca.layB, CUDA_R_16BF, K, M, K);
        cublasLtMatrixLayoutCreate(&ca.layC, CUDA_R_16BF, N, M, N);
        int st35 = 35;
        cublasLtMatmulHeuristicResult_t chk = {};
        if (cublasLtMatmulAlgoInit(ctx.handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, 66, &ca.algo) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&ca.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&ca.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st35, sizeof(st35)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&ca.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoConfigSetAttribute(&ca.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cust, sizeof(cust)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulAlgoCheck(ctx.handle, ctx.desc, ca.layA, ca.layB, ca.layC, ca.layC, &ca.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= LtDevCtx::WS_BYTES) {
            ca.valid = true;
        } else {
            cublasLtMatrixLayoutDestroy(ca.layA); ca.layA = nullptr;
            cublasLtMatrixLayoutDestroy(ca.layB); ca.layB = nullptr;
            cublasLtMatrixLayoutDestroy(ca.layC); ca.layC = nullptr;
        }
        it = ctx.cache.emplace(key, ca).first;
    }
    if (!it->second.valid) return false;
    float alpha = 1.0f, beta = 0.0f;
    return (cublasLtMatmul(ctx.handle, ctx.desc, &alpha,
            w.data_ptr(), it->second.layA, x.data_ptr(), it->second.layB, &beta,
            out.data_ptr(), it->second.layC, out.data_ptr(), it->second.layC,
            &it->second.algo, (ws_use > 0 ? ctx.ws : nullptr), ws_use, stream) == CUBLAS_STATUS_SUCCESS);
}

torch::Tensor mlp_gate_up_gelu_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight) {
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t nh = weight.size(0) / 2;
    auto out = x.new_empty({M, nh});
    if (M == 0) return out;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (K == 2816 && nh == 2112 &&
        x.is_contiguous() && weight.is_contiguous() &&
        x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16 &&
        (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0)) {
        const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
        const auto* wg = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
        const auto* wu = wg + nh * K;
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        if (M == 1) {
            // Early-PDL tuned M=1 config (eval-ff33a6eb215a, -24 us/step chained w/ down)
            launch_pdl(gu_gemv_k2816_kernel<1, 1, 64, 3>,
                       dim3(nh), dim3(64), 0, stream, op, xp, wg, wu, static_cast<int>(nh));
            return out;
        }
        if (M == 2) {
            launch_pdl(gu_gemv_k2816_kernel<2, 4, 32, 4, true, 1>,
                       dim3((nh + 3) / 4), dim3(128), 0, stream, op, xp, wg, wu, static_cast<int>(nh));
            return out;
        }
        if (M <= 16) {
            ensure_smem_attrs();
            // 2112 / 8 = 264 = 2x132 CTAs, K_SPLITS=11 (44/11=4 even chunks), 90112 B SMEM (PDL co-resident w/ mlp_dn!)
            constexpr size_t smem = 11 * 2 * (16 * 64 + 16 * 64) * sizeof(__nv_bfloat16);
            launch_pdl(gu_ksplit_nt1_mma_kernel<2816, 11, 2, 1>,
                       dim3(nh / 8), dim3(11 * 32), smem, stream,
                       op, xp, wg, wu, static_cast<int>(M), static_cast<int>(nh));
            return out;
        }
        auto gu = x.new_empty({M, weight.size(0)});
        if (!try_mlp_cublaslt(gu, x, weight, stream)) {
            at::mm_out(gu, x, weight.t());
        }
        if (M >= 4096) {
            const int64_t total_chunks = M * 264;
            auto kg = (M < 6144)  ? gelu_tanh_and_mul_2112_flat_cs256_kernel<1, 2>
                    : (M < 12288) ? gelu_tanh_and_mul_2112_flat_cs256_kernel<4, 2>
                                  : gelu_tanh_and_mul_2112_flat_cs256_kernel<2, 2>;
            kg<<<static_cast<uint32_t>((total_chunks + 255) / 256), 256, 0, stream>>>(
                op, reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()), total_chunks);
        } else {
            gelu_tanh_and_mul_2112_kernel<false><<<static_cast<uint32_t>(M), 264, 0, stream>>>(
                op, reinterpret_cast<const __nv_bfloat16*>(gu.data_ptr()), static_cast<int>(M));
        }
        return out;
    }
    auto gu = at::linear(x, weight);
    auto chunks = gu.chunk(2, -1);
    return at::gelu(chunks[0], "tanh") * chunks[1];
}

torch::Tensor mlp_down_proj_cuda(
    const torch::Tensor& x,
    const torch::Tensor& weight) {
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    const int64_t N = weight.size(0);
    if (M == 0) return x.new_empty({0, N});

    if (K == 2112 && N == 2816 && M <= 16 &&
        x.is_contiguous() && weight.is_contiguous() &&
        x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16 &&
        (reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0) &&
        (reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0)) {
        auto out = x.new_empty({M, N});
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
        const auto* wp = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
        if (M == 1) {
            launch_pdl(lin_gemv_kconst_kernel<1, 2112, 2, 64, 3>,
                       dim3((N + 1) / 2), dim3(128), 0, stream, op, xp, wp, static_cast<int>(N));
            return out;
        }
        if (M == 2) {
            launch_pdl(lin_gemv_kconst_kernel<2, 2112, 4, 32, 3, true, 1>,
                       dim3((N + 3) / 4), dim3(128), 0, stream, op, xp, wp, static_cast<int>(N));
            return out;
        }
        ensure_smem_attrs();
        constexpr size_t smem = 11 * 2 * (16 * 64 + 16 * 64) * sizeof(__nv_bfloat16);
        launch_pdl(lin_ksplit_mma_kernel<2112, 11, 1, 2>,
                   dim3(N / 16), dim3(11 * 32), smem, stream,
                   op, xp, wp, static_cast<int>(M), static_cast<int>(N));
        return out;
    }
    if (K == 2112 && N == 2816 && x.is_contiguous() && weight.is_contiguous() &&
        x.scalar_type() == at::kBFloat16 && weight.scalar_type() == at::kBFloat16) {
        auto out = x.new_empty({M, N});
        if (!try_mlp_cublaslt(out, x, weight, at::cuda::getCurrentCUDAStream())) {
            at::mm_out(out, x, weight.t());
        }
        return out;
    }
    return at::linear(x, weight);
}

}  // namespace gemma4_26b_lane_d

TORCH_LIBRARY_FRAGMENT(vllm, m) {
    m.def(
        "gemma4_26b_post_attn_pre_ffn_norms("
        "Tensor attn_out, Tensor residual_in, Tensor w_post_attn, "
        "Tensor w_pre_ff1, Tensor w_pre_ff2, Tensor router_scale, "
        "float root_size_bf16_f, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def(
        "gemma4_26b_post_ffn_cross_layer_norms("
        "Tensor mlp_out, Tensor moe_out, Tensor residual_in, "
        "Tensor w_post_ff1, Tensor w_post_ff2, Tensor w_post_ff, "
        "Tensor layer_scalar, Tensor w_next_in, float eps) -> (Tensor, Tensor)");
    m.def(
        "gemma4_26b_mlp_gate_up_gelu(Tensor x, Tensor weight) -> Tensor");
    m.def(
        "gemma4_26b_mlp_down_proj(Tensor x, Tensor weight) -> Tensor");
    m.def(
        "gemma4_26b_try_defer_moe_sum(Tensor cache3) -> bool");
    m.def(
        "gemma4_26b_attach_deferred_gather(Tensor rev_idx, Tensor topk_weights) -> bool");
    m.def(
        "gemma4_26b_post_attn_pre_ffn_norms_5t("
        "Tensor attn_out, Tensor residual_in, Tensor w_post_attn, "
        "Tensor w_pre_ff1, Tensor w_pre_ff2, float eps) -> (Tensor, Tensor, Tensor, Tensor)");
    m.def(
        "gemma4_26b_embed_scale_norm("
        "Tensor input_ids, Tensor embed_weight, Tensor w_in0, "
        "float normalizer_f, float eps) -> (Tensor, Tensor)");
    m.def("gemma4_26b_warmup_mlp_lt() -> ()");
}

TORCH_LIBRARY_IMPL(vllm, CUDA, m) {
    m.impl("gemma4_26b_post_attn_pre_ffn_norms",
           gemma4_26b_lane_d::post_attn_pre_ffn_norms_cuda);
    m.impl("gemma4_26b_post_attn_pre_ffn_norms_5t",
           gemma4_26b_lane_d::post_attn_pre_ffn_norms_5t_cuda);
    m.impl("gemma4_26b_embed_scale_norm",
           gemma4_26b_lane_d::embed_scale_norm_cuda);
    m.impl("gemma4_26b_post_ffn_cross_layer_norms",
           gemma4_26b_lane_d::post_ffn_cross_layer_norms_cuda);
    m.impl("gemma4_26b_mlp_gate_up_gelu",
           gemma4_26b_lane_d::mlp_gate_up_gelu_cuda);
    m.impl("gemma4_26b_mlp_down_proj",
           gemma4_26b_lane_d::mlp_down_proj_cuda);
    m.impl("gemma4_26b_try_defer_moe_sum",
           gemma4_26b_lane_d::try_defer_moe_sum_cuda);
    m.impl("gemma4_26b_attach_deferred_gather",
           gemma4_26b_lane_d::attach_deferred_gather_cuda);
}

TORCH_LIBRARY_IMPL(vllm, CompositeExplicitAutograd, m) {
    m.impl("gemma4_26b_warmup_mlp_lt",
           gemma4_26b_lane_d::warmup_lt_ctx_cuda);
}
"""

_CPP_SRC = ""
_EXT_LOADED = False
_FAKE_REGISTERED = False


def _resolve_cache_dir() -> str:
    base = (
        os.environ.get("VLLM_CACHE_ROOT")
        or os.environ.get("TORCH_EXTENSIONS_DIR")
        or os.path.expanduser("~/.cache/vllm")
    )
    return os.path.join(base, "gemma4_26b_lane_d_ext")


def get_gemma4_26b_lane_d_ext() -> bool:
    global _EXT_LOADED
    if _EXT_LOADED:
        return True
    h = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
    mod_name = f"_gemma4_26b_lane_d_ext_{h}"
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
            extra_ldflags=["-lcublasLt"],
            build_directory=build_dir,
            is_python_module=False,
            verbose=False,
        )
    torch.ops.load_library(so_path)
    if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        torch.ops.vllm.gemma4_26b_warmup_mlp_lt()
    _EXT_LOADED = True
    return True


def _register_ops() -> None:
    global _FAKE_REGISTERED
    get_gemma4_26b_lane_d_ext()
    if _FAKE_REGISTERED:
        return
    _FAKE_REGISTERED = True

    @torch.library.register_fake("vllm::gemma4_26b_post_attn_pre_ffn_norms")
    def _pre_fake(
        attn_out: torch.Tensor,
        residual_in: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_pre_ff1: torch.Tensor,
        w_pre_ff2: torch.Tensor,
        router_scale: torch.Tensor,
        root_size_bf16_f: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(attn_out),
            torch.empty_like(attn_out),
            torch.empty_like(attn_out),
            torch.empty_like(attn_out),
        )

    @torch.library.register_fake("vllm::gemma4_26b_post_attn_pre_ffn_norms_5t")
    def _pre_5t_fake(
        attn_out: torch.Tensor,
        residual_in: torch.Tensor,
        w_post_attn: torch.Tensor,
        w_pre_ff1: torch.Tensor,
        w_pre_ff2: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.empty_like(attn_out),
            torch.empty_like(attn_out),
            torch.empty_like(attn_out),
            attn_out.new_empty((attn_out.shape[0],), dtype=torch.float32),
        )

    @torch.library.register_fake("vllm::gemma4_26b_embed_scale_norm")
    def _embed_scale_norm_fake(
        input_ids: torch.Tensor,
        embed_weight: torch.Tensor,
        w_in0: torch.Tensor,
        normalizer_f: float,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (input_ids.shape[0], embed_weight.shape[1])
        return (
            embed_weight.new_empty(shape),
            embed_weight.new_empty(shape),
        )

    @torch.library.register_fake("vllm::gemma4_26b_post_ffn_cross_layer_norms")
    def _post_fake(
        mlp_out: torch.Tensor,
        moe_out: torch.Tensor,
        residual_in: torch.Tensor,
        w_post_ff1: torch.Tensor,
        w_post_ff2: torch.Tensor,
        w_post_ff: torch.Tensor,
        layer_scalar: torch.Tensor,
        w_next_in: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.empty_like(mlp_out), torch.empty_like(mlp_out)

    @torch.library.register_fake("vllm::gemma4_26b_mlp_gate_up_gelu")
    def _gu_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x.new_empty((x.shape[0], weight.shape[0] // 2))

    @torch.library.register_fake("vllm::gemma4_26b_mlp_down_proj")
    def _dn_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x.new_empty((x.shape[0], weight.shape[0]))

    @torch.library.register_fake("vllm::gemma4_26b_attach_deferred_gather")
    def _attach_gather_fake(
        rev_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> bool:
        return False


_register_ops()
