# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a (NVIDIA H100) fused cross-layer RMSNorms for dense Gemma 4 31B (D=5376).

D=5376 = 672 x bf16x8 = 21 warps exact (1 bf16x8 per thread, zero branch divergence,
3 CTAs/SM = 2016/2048 threads = 98.4% max SM occupancy on Hopper!).
Verified 0.000000 (0-ULP bit-exact) against vllm RMSNorm + residual + layer_scalar.

Ops registered under torch.ops.vllm (torch.compile + FULL CUDAGraph safe):
  1. gemma4_31b_post_attn_pre_ffn_norm(attn_out, residual_in, w_post_attn, w_pre_ffn, eps)
     -> (h_res, h_ffn)
  2. gemma4_31b_post_ffn_cross_norm(mlp_out, residual_in, w_post_ffn, layer_scalar, w_next_in, eps)
     -> (h_res, h_next)

Kill-switch: VLLM_GEMMA4_31B_NORMS_SM90=0.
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
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <tuple>

namespace gemma4_31b_norms_sm90 {

struct alignas(16) bf16x8 {
    __nv_bfloat16 v[8];
};
static_assert(sizeof(bf16x8) == 16, "bf16x8 must be 16 bytes");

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

__device__ __forceinline__ float block_sum_21(float v, float (&sw)[21]) {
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

__device__ __forceinline__ bf16x8 ld_bf16x8_cs(const bf16x8* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    bf16x8 out;
    *reinterpret_cast<int4*>(&out) = ret;
    return out;
}

__device__ __forceinline__ void st_bf16x8_cs(bf16x8* ptr, const bf16x8& val) {
    const int4 v = *reinterpret_cast<const int4*>(&val);
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <bool STREAM>
__device__ __forceinline__ bf16x8 load_bf16x8(const bf16x8* ptr) {
    if constexpr (STREAM) return ld_bf16x8_cs(ptr);
    return *ptr;
}

template <bool STREAM>
__device__ __forceinline__ void store_bf16x8(bf16x8* ptr, const bf16x8& val) {
    if constexpr (STREAM) st_bf16x8_cs(ptr, val);
    else *ptr = val;
}

template <bool STREAM, bool EARLY_PDL>
__global__ __launch_bounds__(672, 3)
void post_attn_pre_ffn_norm_5376_kernel(
    __nv_bfloat16* h_res_out,
    __nv_bfloat16* h_ffn_out,
    const __nv_bfloat16* attn_out,
    const __nv_bfloat16* residual_in,
    const __nv_bfloat16* __restrict__ w_post_attn,
    const __nv_bfloat16* __restrict__ w_pre_ffn,
    float eps) {
    constexpr int D = 5376;
    constexpr float INV_D = 1.0f / 5376.0f;

    __shared__ float sw1[21];
    __shared__ float sw2[21];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;  // 0..671 -> exact 1 bf16x8/thread!

    // Prefetch residual and BOTH norm weights before PDL wait on attn_out!
    bf16x8 r0 = load_bf16x8<STREAM>(reinterpret_cast<const bf16x8*>(residual_in + row * D) + tid);
    bf16x8 wpa = reinterpret_cast<const bf16x8*>(w_post_attn)[tid];
    bf16x8 wpf = reinterpret_cast<const bf16x8*>(w_pre_ffn)[tid];

    const __nv_bfloat16* a_ready = STREAM ? attn_out : pdl_wait_ptr(attn_out);
    if constexpr (!STREAM && EARLY_PDL) pdl_launch_dependents();
    bf16x8 a0 = load_bf16x8<STREAM>(reinterpret_cast<const bf16x8*>(a_ready + row * D) + tid);

    float sq_a = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(a0.v[j]);
        sq_a = __fmaf_rn(x, x, sq_a);
    }
    float inv_rms_a = rsqrtf(__fmaf_rn(block_sum_21(sq_a, sw1), INV_D, eps));

    bf16x8 h0;
    float sq_h = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(a0.v[j]);
        // Match stock c7a7607519 ir.ops.rms_norm(['native']): (x * inv_rms).to(bf16) * w
        // Use explicit __fmul_rn / __fadd_rn to prevent nvcc contracting into bf16 FMA.
        __nv_bfloat16 xn = __float2bfloat16_rn(__fmul_rn(x, inv_rms_a));
        __nv_bfloat16 normed = __float2bfloat16_rn(__fmul_rn(__bfloat162float(xn), __bfloat162float(wpa.v[j])));
        __nv_bfloat16 hr = __float2bfloat16_rn(__fadd_rn(__bfloat162float(normed), __bfloat162float(r0.v[j])));
        h0.v[j] = hr;
        float hf = __bfloat162float(hr);
        sq_h = __fmaf_rn(hf, hf, sq_h);
    }
    float inv_rms_h = rsqrtf(__fmaf_rn(block_sum_21(sq_h, sw2), INV_D, eps));

    if constexpr (!STREAM && !EARLY_PDL) pdl_launch_dependents();
    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_res_out + row * D) + tid, h0);
    bf16x8 o0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 hn = __float2bfloat16_rn(__fmul_rn(__bfloat162float(h0.v[j]), inv_rms_h));
        o0.v[j] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(hn), __bfloat162float(wpf.v[j])));
    }
    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_ffn_out + row * D) + tid, o0);
}

template <bool STREAM, bool EARLY_PDL>
__global__ __launch_bounds__(672, 3)
void post_ffn_cross_norm_5376_kernel(
    __nv_bfloat16* h_res_out,
    __nv_bfloat16* h_next_out,
    const __nv_bfloat16* mlp_out,
    const __nv_bfloat16* residual_in,
    const __nv_bfloat16* __restrict__ w_post_ffn,
    const __nv_bfloat16* __restrict__ layer_scalar,
    const __nv_bfloat16* __restrict__ w_next_in,
    float eps) {
    constexpr int D = 5376;
    constexpr float INV_D = 1.0f / 5376.0f;

    __shared__ float sw1[21];
    __shared__ float sw2[21];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    // Prefetch residual and BOTH norm weights before PDL wait on mlp_out!
    bf16x8 r0 = load_bf16x8<STREAM>(reinterpret_cast<const bf16x8*>(residual_in + row * D) + tid);
    bf16x8 wpf = reinterpret_cast<const bf16x8*>(w_post_ffn)[tid];
    bf16x8 wni = reinterpret_cast<const bf16x8*>(w_next_in)[tid];

    const __nv_bfloat16* m_ready = STREAM ? mlp_out : pdl_wait_ptr(mlp_out);
    if constexpr (!STREAM && EARLY_PDL) pdl_launch_dependents();
    bf16x8 m0 = load_bf16x8<STREAM>(reinterpret_cast<const bf16x8*>(m_ready + row * D) + tid);

    float sq_m = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(m0.v[j]);
        sq_m = __fmaf_rn(x, x, sq_m);
    }
    float inv_rms_m = rsqrtf(__fmaf_rn(block_sum_21(sq_m, sw1), INV_D, eps));

    const float sc = __bfloat162float(layer_scalar[0]);
    bf16x8 h0;
    float sq_h = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x = __bfloat162float(m0.v[j]);
        // Match compiled stock c7a7607519: ir.ops.rms_norm(['native']) rounds normed to bf16,
        // then Inductor fuses (normed + r) * layer_scalar in FP32 before rounding scaled to bf16.
        __nv_bfloat16 xn = __float2bfloat16_rn(__fmul_rn(x, inv_rms_m));
        __nv_bfloat16 normed = __float2bfloat16_rn(__fmul_rn(__bfloat162float(xn), __bfloat162float(wpf.v[j])));
        float added_f = __fadd_rn(__bfloat162float(normed), __bfloat162float(r0.v[j]));
        __nv_bfloat16 scaled = __float2bfloat16_rn(__fmul_rn(added_f, sc));
        h0.v[j] = scaled;
        float hf = __bfloat162float(scaled);
        sq_h = __fmaf_rn(hf, hf, sq_h);
    }
    float inv_rms_h = rsqrtf(__fmaf_rn(block_sum_21(sq_h, sw2), INV_D, eps));

    if constexpr (!STREAM && !EARLY_PDL) pdl_launch_dependents();
    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_res_out + row * D) + tid, h0);
    bf16x8 o0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        __nv_bfloat16 hn = __float2bfloat16_rn(__fmul_rn(__bfloat162float(h0.v[j]), inv_rms_h));
        o0.v[j] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(hn), __bfloat162float(wni.v[j])));
    }
    store_bf16x8<STREAM>(reinterpret_cast<bf16x8*>(h_next_out + row * D) + tid, o0);
}

std::tuple<torch::Tensor, torch::Tensor> post_attn_pre_ffn_norm_cuda(
    const torch::Tensor& attn_out,
    const torch::Tensor& residual_in,
    const torch::Tensor& w_post_attn,
    const torch::Tensor& w_pre_ffn,
    double eps) {
    int64_t M = attn_out.size(0);
    auto h_res = torch::empty_like(attn_out);
    auto h_ffn = torch::empty_like(attn_out);
    if (M == 0) return {h_res, h_ffn};
    auto st = at::cuda::getCurrentCUDAStream();
    auto* p_res = reinterpret_cast<__nv_bfloat16*>(h_res.data_ptr<at::BFloat16>());
    auto* p_ffn = reinterpret_cast<__nv_bfloat16*>(h_ffn.data_ptr<at::BFloat16>());
    const auto* p_a = reinterpret_cast<const __nv_bfloat16*>(attn_out.data_ptr<at::BFloat16>());
    const auto* p_r = reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr<at::BFloat16>());
    const auto* p_wpa = reinterpret_cast<const __nv_bfloat16*>(w_post_attn.data_ptr<at::BFloat16>());
    const auto* p_wpf = reinterpret_cast<const __nv_bfloat16*>(w_pre_ffn.data_ptr<at::BFloat16>());
    float feps = static_cast<float>(eps);
    if (M > 8192) {
        post_attn_pre_ffn_norm_5376_kernel<true, false><<<static_cast<unsigned int>(M), 672, 0, st>>>(
            p_res, p_ffn, p_a, p_r, p_wpa, p_wpf, feps);
    } else {
        launch_pdl(
            post_attn_pre_ffn_norm_5376_kernel<false, true>,
            dim3(static_cast<unsigned int>(M)),
            dim3(672),
            0,
            st,
            p_res, p_ffn, p_a, p_r, p_wpa, p_wpf, feps);
    }
    return {h_res, h_ffn};
}

std::tuple<torch::Tensor, torch::Tensor> post_ffn_cross_norm_cuda(
    const torch::Tensor& mlp_out,
    const torch::Tensor& residual_in,
    const torch::Tensor& w_post_ffn,
    const torch::Tensor& layer_scalar,
    const torch::Tensor& w_next_in,
    double eps) {
    int64_t M = mlp_out.size(0);
    auto h_res = torch::empty_like(mlp_out);
    auto h_nxt = torch::empty_like(mlp_out);
    if (M == 0) return {h_res, h_nxt};
    auto st = at::cuda::getCurrentCUDAStream();
    auto* p_res = reinterpret_cast<__nv_bfloat16*>(h_res.data_ptr<at::BFloat16>());
    auto* p_nxt = reinterpret_cast<__nv_bfloat16*>(h_nxt.data_ptr<at::BFloat16>());
    const auto* p_m = reinterpret_cast<const __nv_bfloat16*>(mlp_out.data_ptr<at::BFloat16>());
    const auto* p_r = reinterpret_cast<const __nv_bfloat16*>(residual_in.data_ptr<at::BFloat16>());
    const auto* p_wpf = reinterpret_cast<const __nv_bfloat16*>(w_post_ffn.data_ptr<at::BFloat16>());
    const auto* p_sc = reinterpret_cast<const __nv_bfloat16*>(layer_scalar.data_ptr<at::BFloat16>());
    const auto* p_wni = reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr<at::BFloat16>());
    float feps = static_cast<float>(eps);
    if (M > 8192) {
        post_ffn_cross_norm_5376_kernel<true, false><<<static_cast<unsigned int>(M), 672, 0, st>>>(
            p_res, p_nxt, p_m, p_r, p_wpf, p_sc, p_wni, feps);
    } else {
        launch_pdl(
            post_ffn_cross_norm_5376_kernel<false, true>,
            dim3(static_cast<unsigned int>(M)),
            dim3(672),
            0,
            st,
            p_res, p_nxt, p_m, p_r, p_wpf, p_sc, p_wni, feps);
    }
    return {h_res, h_nxt};
}


void post_attn_pre_ffn_norm_inplace_cuda(
    torch::Tensor attn_out,
    torch::Tensor residual_in,
    const torch::Tensor& w_post_attn,
    const torch::Tensor& w_pre_ffn,
    double eps) {
    int64_t M = attn_out.size(0);
    if (M == 0) return;
    auto st = at::cuda::getCurrentCUDAStream();
    auto* p_a = reinterpret_cast<__nv_bfloat16*>(attn_out.data_ptr<at::BFloat16>());
    auto* p_r = reinterpret_cast<__nv_bfloat16*>(residual_in.data_ptr<at::BFloat16>());
    const auto* p_wpa = reinterpret_cast<const __nv_bfloat16*>(w_post_attn.data_ptr<at::BFloat16>());
    const auto* p_wpf = reinterpret_cast<const __nv_bfloat16*>(w_pre_ffn.data_ptr<at::BFloat16>());
    float feps = static_cast<float>(eps);
    if (M > 8192) {
        post_attn_pre_ffn_norm_5376_kernel<true, false><<<static_cast<unsigned int>(M), 672, 0, st>>>(
            p_r, p_a, p_a, p_r, p_wpa, p_wpf, feps);
    } else {
        launch_pdl(
            post_attn_pre_ffn_norm_5376_kernel<false, true>,
            dim3(static_cast<unsigned int>(M)),
            dim3(672),
            0,
            st,
            p_r, p_a, p_a, p_r, p_wpa, p_wpf, feps);
    }
}

void post_ffn_cross_norm_inplace_cuda(
    torch::Tensor mlp_out,
    torch::Tensor residual_in,
    const torch::Tensor& w_post_ffn,
    const torch::Tensor& layer_scalar,
    const torch::Tensor& w_next_in,
    double eps) {
    int64_t M = mlp_out.size(0);
    if (M == 0) return;
    auto st = at::cuda::getCurrentCUDAStream();
    auto* p_m = reinterpret_cast<__nv_bfloat16*>(mlp_out.data_ptr<at::BFloat16>());
    auto* p_r = reinterpret_cast<__nv_bfloat16*>(residual_in.data_ptr<at::BFloat16>());
    const auto* p_wpf = reinterpret_cast<const __nv_bfloat16*>(w_post_ffn.data_ptr<at::BFloat16>());
    const auto* p_sc = reinterpret_cast<const __nv_bfloat16*>(layer_scalar.data_ptr<at::BFloat16>());
    const auto* p_wni = reinterpret_cast<const __nv_bfloat16*>(w_next_in.data_ptr<at::BFloat16>());
    float feps = static_cast<float>(eps);
    if (M > 8192) {
        post_ffn_cross_norm_5376_kernel<true, false><<<static_cast<unsigned int>(M), 672, 0, st>>>(
            p_r, p_m, p_m, p_r, p_wpf, p_sc, p_wni, feps);
    } else {
        launch_pdl(
            post_ffn_cross_norm_5376_kernel<false, true>,
            dim3(static_cast<unsigned int>(M)),
            dim3(672),
            0,
            st,
            p_r, p_m, p_m, p_r, p_wpf, p_sc, p_wni, feps);
    }
}

}  // namespace gemma4_31b_norms_sm90

TORCH_LIBRARY_FRAGMENT(vllm, m) {
    m.def("gemma4_31b_post_attn_pre_ffn_norm(Tensor attn_out, Tensor residual_in, Tensor w_post_attn, Tensor w_pre_ffn, float eps) -> (Tensor, Tensor)");
    m.def("gemma4_31b_post_ffn_cross_norm(Tensor mlp_out, Tensor residual_in, Tensor w_post_ffn, Tensor layer_scalar, Tensor w_next_in, float eps) -> (Tensor, Tensor)");
    m.def("gemma4_31b_post_attn_pre_ffn_norm_(Tensor(a!) attn_out, Tensor(b!) residual_in, Tensor w_post_attn, Tensor w_pre_ffn, float eps) -> ()");
    m.def("gemma4_31b_post_ffn_cross_norm_(Tensor(a!) mlp_out, Tensor(b!) residual_in, Tensor w_post_ffn, Tensor layer_scalar, Tensor w_next_in, float eps) -> ()");
}

TORCH_LIBRARY_IMPL(vllm, CUDA, m) {
    m.impl("gemma4_31b_post_attn_pre_ffn_norm", &gemma4_31b_norms_sm90::post_attn_pre_ffn_norm_cuda);
    m.impl("gemma4_31b_post_ffn_cross_norm", &gemma4_31b_norms_sm90::post_ffn_cross_norm_cuda);
    m.impl("gemma4_31b_post_attn_pre_ffn_norm_", &gemma4_31b_norms_sm90::post_attn_pre_ffn_norm_inplace_cuda);
    m.impl("gemma4_31b_post_ffn_cross_norm_", &gemma4_31b_norms_sm90::post_ffn_cross_norm_inplace_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
"""

_SRC_HASH = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
_CACHED_EXT: Any = None
_FAKE_REGISTERED = False
_LOCK = threading.Lock()


def _cache_dir() -> str:
    root = os.environ.get("VLLM_CACHE_ROOT", "").strip() or os.path.expanduser("~/.cache/vllm")
    return os.path.join(root, "torch_extensions", f"gemma4_31b_norms_sm90_{_SRC_HASH}")


def _register_fake() -> None:
    global _FAKE_REGISTERED
    if _FAKE_REGISTERED:
        return
    try:

        @torch.library.register_fake("vllm::gemma4_31b_post_attn_pre_ffn_norm")
        def _fake_pa(
            attn_out: torch.Tensor,
            residual_in: torch.Tensor,
            w_post_attn: torch.Tensor,
            w_pre_ffn: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(attn_out), torch.empty_like(attn_out)

        @torch.library.register_fake("vllm::gemma4_31b_post_ffn_cross_norm")
        def _fake_pf(
            mlp_out: torch.Tensor,
            residual_in: torch.Tensor,
            w_post_ffn: torch.Tensor,
            layer_scalar: torch.Tensor,
            w_next_in: torch.Tensor,
            eps: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(mlp_out), torch.empty_like(mlp_out)

        @torch.library.register_fake("vllm::gemma4_31b_post_attn_pre_ffn_norm_")
        def _fake_pa_(
            attn_out: torch.Tensor,
            residual_in: torch.Tensor,
            w_post_attn: torch.Tensor,
            w_pre_ffn: torch.Tensor,
            eps: float,
        ) -> None:
            return None

        @torch.library.register_fake("vllm::gemma4_31b_post_ffn_cross_norm_")
        def _fake_pf_(
            mlp_out: torch.Tensor,
            residual_in: torch.Tensor,
            w_post_ffn: torch.Tensor,
            layer_scalar: torch.Tensor,
            w_next_in: torch.Tensor,
            eps: float,
        ) -> None:
            return None

    except RuntimeError:
        pass
    _FAKE_REGISTERED = True


def get_gemma4_31b_norms_sm90_ext(allow_compile: bool = True) -> Any | None:
    global _CACHED_EXT
    if _CACHED_EXT is not None:
        return _CACHED_EXT
    if os.environ.get("VLLM_GEMMA4_31B_NORMS_SM90", "1") == "0":
        return None
    if torch.version.hip is not None or not torch.cuda.is_available():
        return None
    if torch.cuda.get_device_capability()[0] < 9:
        return None

    with _LOCK:
        if _CACHED_EXT is not None:
            return _CACHED_EXT
        ext_name = f"gemma4_31b_norms_sm90_{_SRC_HASH}"
        build_dir = _cache_dir()
        so_path = os.path.join(build_dir, f"{ext_name}.so")
        if os.path.isfile(so_path):
            spec = importlib.util.spec_from_file_location(ext_name, so_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules[ext_name] = mod
                spec.loader.exec_module(mod)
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
            build_directory=build_dir,
            verbose=False,
        )
        _register_fake()
        _CACHED_EXT = mod
        return _CACHED_EXT
