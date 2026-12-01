# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a (NVIDIA H100) fused I/O kernels for Gemma 4 31B lossless serving:
  1. fast_greedy_argmax_bf16(logits) -> [M] int64:
       Single-kernel PDL vectorized bf16x8 split-V argmax with exact uint64
       smallest-index tie-breaking and last-CTA atomic reduction (0 memset,
       0 per-step scratch alloc, CUDAGraph-replay-safe). Replaces Triton
       _gumbel_sample_kernel + ArgMaxOps + index_elementwise when all_greedy.
  2. embed_scale_into_bf16(input_ids, weight, scale_bf16, out):
       Single-kernel vectorized bf16x8 embedding gather + exact bf16 scale
       multiply directly into pre-allocated inputs_embeds (replaces
       embedding + mul + DtoD copy and eliminates 2x 168 MiB temporaries).
  3. rmsnorm_5376_pdl(x, weight, eps) -> [M, 5376] bf16:
       Single-kernel 224-thread (3x int4 exact) SM90a RMSNorm for L0 entry
       with Hopper griddepcontrol.launch_dependents (PDL) overlap into L0 qkv.

CUDA 12.8 sm_90a safety:
  - Zero cp.async L2::cache_hint.
  - Compiled without --use_fast_math.
  - Kill-switch: VLLM_GEMMA4_31B_IO_SM90=0.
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
#include <c10/util/Optional.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/PhiloxUtils.cuh>
#include <math.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <mutex>
#include <unordered_map>

namespace gemma4_31b_io_sm90 {

constexpr int kMaxArgmaxRows = 256;
constexpr int kMaxSplits = 32;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

template <typename T>
__device__ __forceinline__ const T* pdl_wait_ptr(const T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" : "+l"(p) :: "memory");
#endif
    return p;
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

// Total order on IEEE bfloat16 matching Triton tl.max(x.to(fp32), return_indices=True):
//   - NaN maps to 0x0000 (loses to any finite or -inf).
//   - -inf (0xFF80) maps to 0x007F.
//   - negative finites (0x8001..0xFF7F) map to 0x0080..0x7FFE.
//   - -0.0 (0x8000) and +0.0 (0x0000) both map to 0x8000 (tie-break by smallest idx).
//   - positive finites (0x0001..0x7F7F) map to 0x8001..0xFF7F.
//   - +inf (0x7F80) maps to 0xFF80.
__device__ __forceinline__ uint32_t bf16_to_ord(uint16_t u) {
    uint16_t abs_u = u & 0x7FFFu;
    if (abs_u == 0u) return 0x8000u;
    if (abs_u > 0x7F80u) return 0u;
    return (u & 0x8000u) ? static_cast<uint32_t>(static_cast<uint16_t>(~u))
                         : static_cast<uint32_t>(u ^ 0x8000u);
}

__device__ __forceinline__ uint64_t pack_key(uint32_t ord, uint32_t idx) {
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - idx);
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ uint64_t ld_cg_u64(const uint64_t* p) {
    unsigned long long r;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(r) : "l"(p));
    return static_cast<uint64_t>(r);
}

template <int THREADS, int SPLITS>
__global__ void __launch_bounds__(THREADS)
fast_greedy_argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    int64_t* __restrict__ out,
    uint64_t* __restrict__ partial,
    int32_t* __restrict__ done,
    int vocab_size
) {
    const int row = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;

    logits = pdl_wait_ptr(logits);
    const __nv_bfloat16* row_ptr = logits + static_cast<int64_t>(row) * vocab_size;

    uint64_t best = 0ull;
    const int vec_n = vocab_size >> 3;  // 8 bf16 per int4
    const int4* row_v = reinterpret_cast<const int4*>(row_ptr);
    const int stride = SPLITS * THREADS;
    const int start = split * THREADS + tid;

    for (int vi = start; vi < vec_n; vi += stride) {
        int4 v = row_v[vi];
        const uint32_t base = static_cast<uint32_t>(vi) << 3;
        const uint32_t w0 = static_cast<uint32_t>(v.x);
        const uint32_t w1 = static_cast<uint32_t>(v.y);
        const uint32_t w2 = static_cast<uint32_t>(v.z);
        const uint32_t w3 = static_cast<uint32_t>(v.w);
        uint64_t k;
        k = pack_key(bf16_to_ord(w0 & 0xFFFFu), base + 0u); if (k > best) best = k;
        k = pack_key(bf16_to_ord(w0 >> 16),     base + 1u); if (k > best) best = k;
        k = pack_key(bf16_to_ord(w1 & 0xFFFFu), base + 2u); if (k > best) best = k;
        k = pack_key(bf16_to_ord(w1 >> 16),     base + 3u); if (k > best) best = k;
        k = pack_key(bf16_to_ord(w2 & 0xFFFFu), base + 4u); if (k > best) best = k;
        k = pack_key(bf16_to_ord(w2 >> 16),     base + 5u); if (k > best) best = k;
        k = pack_key(bf16_to_ord(w3 & 0xFFFFu), base + 6u); if (k > best) best = k;
        k = pack_key(bf16_to_ord(w3 >> 16),     base + 7u); if (k > best) best = k;
    }

    // Handle tail elements (vocab_size % 8 != 0) on split 0, tid < 8.
    if (split == 0) {
        const int tail_idx = (vec_n << 3) + tid;
        if (tail_idx < vocab_size) {
            uint16_t u = __bfloat16_as_ushort(row_ptr[tail_idx]);
            uint64_t k = pack_key(bf16_to_ord(u), static_cast<uint32_t>(tail_idx));
            if (k > best) best = k;
        }
    }

    best = warp_max_u64(best);
    constexpr int NUM_WARPS = THREADS / 32;
    __shared__ uint64_t smem[NUM_WARPS];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = best;
    __syncthreads();

    if (warp == 0) {
        uint64_t v = (lane < NUM_WARPS) ? smem[lane] : 0ull;
        v = warp_max_u64(v);
        if (lane == 0) {
            if constexpr (SPLITS == 1) {
                uint32_t idx = (v == 0ull) ? 0u : (0xFFFFFFFFu - static_cast<uint32_t>(v & 0xFFFFFFFFull));
                out[row] = static_cast<int64_t>(idx);
            } else {
                partial[row * kMaxSplits + split] = v;
                __threadfence();
                int ticket = atomicAdd(&done[row], 1);
                smem[0] = (ticket == (SPLITS - 1)) ? 1ull : 0ull;
                if (ticket == (SPLITS - 1)) {
                    done[row] = 0;
                }
            }
        }
        if constexpr (SPLITS > 1) {
            __syncwarp();
            if (smem[0] != 0ull) {
                uint64_t pv = (lane < SPLITS) ? ld_cg_u64(&partial[row * kMaxSplits + lane]) : 0ull;
                pv = warp_max_u64(pv);
                if (lane == 0) {
                    uint32_t idx = (pv == 0ull) ? 0u : (0xFFFFFFFFu - static_cast<uint32_t>(pv & 0xFFFFFFFFull));
                    out[row] = static_cast<int64_t>(idx);
                }
            }
        }
    }
}

struct ArgmaxScratch {
    uint64_t* partial = nullptr;
    int32_t* done = nullptr;
};

static std::mutex g_scratch_mu;
static std::unordered_map<int, ArgmaxScratch> g_scratch_map;

static ArgmaxScratch get_scratch(int dev) {
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    auto it = g_scratch_map.find(dev);
    if (it != g_scratch_map.end()) return it->second;
    ArgmaxScratch s{};
    size_t p_bytes = static_cast<size_t>(kMaxArgmaxRows) * kMaxSplits * sizeof(uint64_t);
    size_t d_bytes = static_cast<size_t>(kMaxArgmaxRows) * sizeof(int32_t);
    cudaMalloc(&s.partial, p_bytes);
    cudaMalloc(&s.done, d_bytes);
    cudaMemset(s.partial, 0, p_bytes);
    cudaMemset(s.done, 0, d_bytes);
    g_scratch_map[dev] = s;
    return s;
}

template <int THREADS, int SPLITS>
static void launch_argmax_pdl(
    const __nv_bfloat16* logits,
    int64_t* out,
    uint64_t* partial,
    int32_t* done,
    int m,
    int v,
    cudaStream_t stream
) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(m, SPLITS, 1);
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, fast_greedy_argmax_bf16_kernel<THREADS, SPLITS>,
                       logits, out, partial, done, v);
}

torch::Tensor fast_greedy_argmax_bf16(const torch::Tensor& logits) {
    TORCH_CHECK(logits.dim() == 2 && logits.dtype() == torch::kBFloat16 && logits.is_contiguous());
    const int m = static_cast<int>(logits.size(0));
    const int v = static_cast<int>(logits.size(1));
    auto out = torch::empty({m}, logits.options().dtype(torch::kInt64));
    if (m == 0) return out;
    if (m > kMaxArgmaxRows || (v & 7) != 0 || (reinterpret_cast<uintptr_t>(logits.data_ptr()) & 15) != 0) {
        return logits.argmax(-1);
    }
    const int dev = logits.device().index();
    ArgmaxScratch sc = get_scratch(dev);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    const auto* ptr = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
    int64_t* out_ptr = out.data_ptr<int64_t>();
    if (m <= 4) {
        launch_argmax_pdl<256, 32>(ptr, out_ptr, sc.partial, sc.done, m, v, stream);
    } else if (m <= 8) {
        launch_argmax_pdl<256, 16>(ptr, out_ptr, sc.partial, sc.done, m, v, stream);
    } else if (m <= 16) {
        launch_argmax_pdl<512, 8>(ptr, out_ptr, sc.partial, sc.done, m, v, stream);
    } else if (m <= 32) {
        launch_argmax_pdl<512, 4>(ptr, out_ptr, sc.partial, sc.done, m, v, stream);
    } else {
        launch_argmax_pdl<512, 1>(ptr, out_ptr, sc.partial, sc.done, m, v, stream);
    }
    return out;
}

// ============================================================================
// 2. Fused vectorized embedding gather + exact bf16 scale multiply (H = 5376)
//    672 int4 vectors per row -> 224 threads x 3 int4 loads (0 branches!).
// ============================================================================
template <typename IndexT>
__global__ void __launch_bounds__(224)
embed_scale_5376_kernel(
    const IndexT* __restrict__ ids,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ out,
    int64_t vocab_size
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int64_t tok = static_cast<int64_t>(ids[row]);
    int4* dst = reinterpret_cast<int4*>(out + static_cast<int64_t>(row) * 5376);

    if (tok < 0 || tok >= vocab_size) {
        const int4 z = make_int4(0, 0, 0, 0);
        dst[tid]       = z;
        dst[tid + 224] = z;
        dst[tid + 448] = z;
        return;
    }

    const float sc = __bfloat162float(*scale_ptr);
    const int4* src = reinterpret_cast<const int4*>(weight + tok * 5376);

    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int idx = tid + u * 224;
        int4 v = __ldg(&src[idx]);
        __nv_bfloat16* b = reinterpret_cast<__nv_bfloat16*>(&v);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            b[i] = __float2bfloat16_rn(__bfloat162float(b[i]) * sc);
        }
        dst[idx] = v;
    }
}

void embed_scale_5376_into(
    const torch::Tensor& input_ids,
    const torch::Tensor& weight,
    const torch::Tensor& scale_bf16,
    torch::Tensor& out
) {
    const int m = static_cast<int>(input_ids.numel());
    if (m == 0) return;
    TORCH_CHECK(weight.dim() == 2 && weight.size(1) == 5376 && weight.dtype() == torch::kBFloat16 && weight.is_contiguous());
    TORCH_CHECK(out.dim() == 2 && out.size(0) == m && out.size(1) == 5376 && out.dtype() == torch::kBFloat16 && out.is_contiguous());
    TORCH_CHECK(scale_bf16.dtype() == torch::kBFloat16);
    const int64_t vocab_size = weight.size(0);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(out.device().index()).stream();
    const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>());
    const auto* s_ptr = reinterpret_cast<const __nv_bfloat16*>(scale_bf16.data_ptr<at::BFloat16>());
    auto* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    if (input_ids.dtype() == torch::kInt32) {
        embed_scale_5376_kernel<int32_t><<<m, 224, 0, stream>>>(
            input_ids.data_ptr<int32_t>(), w_ptr, s_ptr, o_ptr, vocab_size);
    } else if (input_ids.dtype() == torch::kInt64) {
        embed_scale_5376_kernel<int64_t><<<m, 224, 0, stream>>>(
            input_ids.data_ptr<int64_t>(), w_ptr, s_ptr, o_ptr, vocab_size);
    } else {
        TORCH_CHECK(false, "embed_scale_5376_into requires int32 or int64 input_ids");
    }
}

torch::Tensor embed_scale_5376(
    const torch::Tensor& input_ids,
    const torch::Tensor& weight,
    const torch::Tensor& scale_bf16
) {
    const int m = static_cast<int>(input_ids.numel());
    auto out = torch::empty({m, 5376}, weight.options());
    embed_scale_5376_into(input_ids, weight, scale_bf16, out);
    return out;
}

// ============================================================================
// 3. SM90a PDL RMSNorm for H = 5376 (L0 input_layernorm -> L0 qkv_proj)
//    224 threads x 3 int4 loads = exact 672 int4 (5376 bf16), 7 warps.
// ============================================================================
__global__ void __launch_bounds__(224)
rmsnorm_5376_pdl_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int4* xr = reinterpret_cast<const int4*>(x + static_cast<int64_t>(row) * 5376);
    const int4* wr = reinterpret_cast<const int4*>(weight);
    int4* orow = reinterpret_cast<int4*>(out + static_cast<int64_t>(row) * 5376);

    int4 xv[3];
    float ss = 0.0f;
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        xv[u] = xr[tid + u * 224];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&xv[u]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float fv = __bfloat162float(b[i]);
            ss += fv * fv;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
    }
    __shared__ float smem[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();

    float inv_rms;
    if (warp == 0) {
        float tot = (lane < 7) ? smem[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            tot += __shfl_xor_sync(0xFFFFFFFFu, tot, off);
        }
        if (lane == 0) smem[0] = rsqrtf(tot * (1.0f / 5376.0f) + eps);
    }
    __syncthreads();
    inv_rms = smem[0];

    pdl_launch_dependents();

    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        int4 wv = __ldg(&wr[tid + u * 224]);
        __nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(&xv[u]);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float y = __bfloat162float(xb[i]) * inv_rms * __bfloat162float(wb[i]);
            xb[i] = __float2bfloat16_rn(y);
        }
        orow[tid + u * 224] = xv[u];
    }
}

torch::Tensor rmsnorm_5376_pdl(
    const torch::Tensor& x,
    const torch::Tensor& weight,
    double eps
) {
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 5376 && x.dtype() == torch::kBFloat16 && x.is_contiguous());
    TORCH_CHECK(weight.numel() == 5376 && weight.dtype() == torch::kBFloat16 && weight.is_contiguous());
    const int m = static_cast<int>(x.size(0));
    auto out = torch::empty_like(x);
    if (m == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.device().index()).stream();
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(m, 1, 1);
    cfg.blockDim = dim3(224, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(
        &cfg,
        rmsnorm_5376_pdl_kernel,
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr<at::BFloat16>()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        static_cast<float>(eps)
    );
    return out;
}

__global__ void fused_decode_pre_meta_kernel(
    const int64_t* __restrict__ idx_mapping,
    const int32_t* __restrict__ num_computed_tokens,
    const int32_t* __restrict__ prefill_len,
    const int64_t* __restrict__ last_sampled_tokens,
    int64_t* __restrict__ pos,
    int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ input_ids,
    int num_reqs,
    int seq_lens_clear_end,
    const int64_t* __restrict__ src_bt_ptrs,
    const int64_t* __restrict__ dst_bt_ptrs,
    const int64_t* __restrict__ bt_strides,
    const int32_t* __restrict__ num_blocks_ptr,
    int64_t num_blocks_stride,
    const int32_t* __restrict__ swa_reach_ptr,
    const int32_t* __restrict__ block_sizes_ptr,
    const bool* __restrict__ mapping_enabled_ptr,
    int64_t* __restrict__ slot_mappings_ptr,
    int64_t slot_mappings_stride,
    int slot_clear_end,
    int mask_swa)
{
    const int group_id = blockIdx.x;
    const int batch_idx = blockIdx.y;
    const int tid = threadIdx.x;

    if (group_id == 0 && batch_idx == 0) {
        for (int r = tid; r < num_reqs; r += blockDim.x) {
            int64_t req_idx = idx_mapping[r];
            if (req_idx >= 0) {
                int32_t nct = num_computed_tokens[req_idx];
                int32_t sl = nct + 1;
                pos[r] = static_cast<int64_t>(nct);
                seq_lens[r] = sl;
                if (sl > prefill_len[req_idx]) {
                    input_ids[r] = static_cast<int32_t>(last_sampled_tokens[req_idx]);
                }
            } else {
                pos[r] = 0LL;
                seq_lens[r] = 0;
            }
        }
        for (int r = num_reqs + tid; r < seq_lens_clear_end; r += blockDim.x) {
            seq_lens[r] = 0;
        }
    }

    const int64_t stride = bt_strides[group_id];
    int32_t* dst_row = reinterpret_cast<int32_t*>(dst_bt_ptrs[group_id]) + static_cast<int64_t>(batch_idx) * stride;
    if (batch_idx >= num_reqs) {
        for (int i = tid; i < stride; i += blockDim.x) {
            dst_row[i] = 0;
        }
    } else {
        const int64_t req_idx = idx_mapping[batch_idx];
        if (req_idx < 0) {
            for (int i = tid; i < stride; i += blockDim.x) {
                dst_row[i] = 0;
            }
            if (tid == 0) {
                slot_mappings_ptr[static_cast<int64_t>(group_id) * slot_mappings_stride + batch_idx] = -1LL;
            }
        } else {
            const int32_t nb = num_blocks_ptr[static_cast<int64_t>(group_id) * num_blocks_stride + req_idx];
            const int32_t* src_row = reinterpret_cast<const int32_t*>(src_bt_ptrs[group_id]) + req_idx * stride;
            const int32_t bs = block_sizes_ptr[group_id];
            const int32_t nct = num_computed_tokens[req_idx];
            int32_t num_null = 0;
            if (mask_swa) {
                int32_t reach = swa_reach_ptr[group_id];
                if (reach > 0 && nct > reach) {
                    num_null = (nct - reach) / bs;
                }
            }
            for (int i = tid; i < nb; i += blockDim.x) {
                dst_row[i] = (i >= num_null) ? src_row[i] : 0;
            }
            if (tid == 0) {
                bool en = mapping_enabled_ptr[group_id];
                int64_t slot = -1LL;
                if (en) {
                    int32_t bi = nct / bs;
                    int32_t bo = nct % bs;
                    slot = static_cast<int64_t>(src_row[bi]) * static_cast<int64_t>(bs) + static_cast<int64_t>(bo);
                }
                slot_mappings_ptr[static_cast<int64_t>(group_id) * slot_mappings_stride + batch_idx] = slot;
            }
        }
    }

    if (batch_idx == 0 && slot_clear_end > num_reqs) {
        int64_t* sm_row = slot_mappings_ptr + static_cast<int64_t>(group_id) * slot_mappings_stride;
        for (int i = num_reqs + tid; i < slot_clear_end; i += blockDim.x) {
            sm_row[i] = -1LL;
        }
    }
}

template <typename TokT>
__global__ void fused_decode_post_update_kernel(
    const int64_t* __restrict__ idx_mapping,
    int32_t* __restrict__ num_computed_tokens,
    int64_t* __restrict__ last_sampled_tokens,
    int32_t* __restrict__ output_bin_counts,
    int64_t obc_stride,
    const TokT* __restrict__ sampled_tokens,
    int64_t sampled_stride,
    int32_t* __restrict__ all_token_ids,
    int64_t all_tok_stride,
    int32_t* __restrict__ total_len,
    int num_reqs)
{
    int req_id = blockIdx.x * blockDim.x + threadIdx.x;
    int64_t req_idx = (req_id < num_reqs) ? idx_mapping[req_id] : -1LL;
    int32_t tl = (req_idx >= 0) ? total_len[req_idx] : 0;
    int32_t nct = (req_idx >= 0) ? num_computed_tokens[req_idx] : 0;
    sampled_tokens = pdl_wait_ptr(sampled_tokens);
    if (req_idx < 0) return;
    int32_t tok = static_cast<int32_t>(sampled_tokens[static_cast<int64_t>(req_id) * sampled_stride]);
    last_sampled_tokens[req_idx] = static_cast<int64_t>(tok);
    total_len[req_idx] = tl + 1;
    all_token_ids[req_idx * all_tok_stride + tl] = tok;
    if (output_bin_counts != nullptr) {
        output_bin_counts[req_idx * obc_stride + tok] += 1;
    }
    num_computed_tokens[req_idx] = nct + 1;
}

void fused_decode_pre_meta(
    torch::Tensor idx_mapping,
    torch::Tensor num_computed_tokens,
    torch::Tensor prefill_len,
    torch::Tensor last_sampled_tokens,
    torch::Tensor pos,
    torch::Tensor seq_lens,
    torch::Tensor input_ids,
    int seq_lens_clear_end,
    torch::Tensor src_bt_ptrs,
    torch::Tensor dst_bt_ptrs,
    torch::Tensor bt_strides,
    torch::Tensor num_blocks,
    torch::Tensor swa_reach,
    torch::Tensor block_sizes,
    torch::Tensor mapping_enabled,
    torch::Tensor slot_mappings,
    int num_rows,
    int slot_clear_end,
    bool mask_swa)
{
    int num_groups = static_cast<int>(src_bt_ptrs.size(0));
    int num_reqs = static_cast<int>(idx_mapping.size(0));
    if (num_groups <= 0) return;
    dim3 grid(num_groups, num_rows > 0 ? num_rows : 1);
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(pos.device().index()).stream();
    fused_decode_pre_meta_kernel<<<grid, 256, 0, stream>>>(
        idx_mapping.data_ptr<int64_t>(),
        num_computed_tokens.data_ptr<int32_t>(),
        prefill_len.data_ptr<int32_t>(),
        last_sampled_tokens.data_ptr<int64_t>(),
        pos.data_ptr<int64_t>(),
        seq_lens.data_ptr<int32_t>(),
        input_ids.data_ptr<int32_t>(),
        num_reqs,
        seq_lens_clear_end,
        reinterpret_cast<const int64_t*>(src_bt_ptrs.data_ptr()),
        reinterpret_cast<const int64_t*>(dst_bt_ptrs.data_ptr()),
        bt_strides.data_ptr<int64_t>(),
        num_blocks.data_ptr<int32_t>(),
        num_blocks.stride(0),
        swa_reach.data_ptr<int32_t>(),
        block_sizes.data_ptr<int32_t>(),
        mapping_enabled.data_ptr<bool>(),
        slot_mappings.data_ptr<int64_t>(),
        slot_mappings.stride(0),
        slot_clear_end,
        mask_swa ? 1 : 0);
}

void fused_decode_post_update(
    torch::Tensor idx_mapping,
    torch::Tensor num_computed_tokens,
    torch::Tensor last_sampled_tokens,
    c10::optional<torch::Tensor> output_bin_counts,
    torch::Tensor sampled_tokens,
    torch::Tensor all_token_ids,
    torch::Tensor total_len)
{
    int num_reqs = static_cast<int>(idx_mapping.size(0));
    if (num_reqs <= 0) return;
    int32_t* obc = output_bin_counts.has_value() ? output_bin_counts->data_ptr<int32_t>() : nullptr;
    int64_t obc_s = output_bin_counts.has_value() ? output_bin_counts->stride(0) : 0;
    int64_t s_stride = sampled_tokens.dim() >= 2 ? sampled_tokens.stride(0) : 1;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(num_computed_tokens.device().index()).stream();
    int blocks = (num_reqs + 31) / 32;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(blocks, 1, 1);
    cfg.blockDim = dim3(32, 1, 1);
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    if (sampled_tokens.scalar_type() == torch::kInt32) {
        cudaLaunchKernelEx(&cfg, fused_decode_post_update_kernel<int32_t>,
            idx_mapping.data_ptr<int64_t>(),
            num_computed_tokens.data_ptr<int32_t>(),
            last_sampled_tokens.data_ptr<int64_t>(),
            obc, obc_s,
            sampled_tokens.data_ptr<int32_t>(), s_stride,
            all_token_ids.data_ptr<int32_t>(), all_token_ids.stride(0),
            total_len.data_ptr<int32_t>(), num_reqs);
    } else {
        cudaLaunchKernelEx(&cfg, fused_decode_post_update_kernel<int64_t>,
            idx_mapping.data_ptr<int64_t>(),
            num_computed_tokens.data_ptr<int32_t>(),
            last_sampled_tokens.data_ptr<int64_t>(),
            obc, obc_s,
            sampled_tokens.data_ptr<int64_t>(), s_stride,
            all_token_ids.data_ptr<int32_t>(), all_token_ids.stride(0),
            total_len.data_ptr<int32_t>(), num_reqs);
    }
}


// ============================================================================
// 5. fast_topk_topp_sample_bf16(logits, top_k, top_p, temperature) -> [M] int64
//    Hopper SM90a HMAX2 (max.bf16x2) threshold-filtered 3-barrier DSMEM cluster
//    exact bf16->fp32 top-k (1..64) + top-p nucleus categorical sampler.
//    - Zero Pass-1 histograms / __match_any_sync on the fast path (~99.97% of
//      vocab pruned via exact top_k-th warp-max lower bound tau; mathematically
//      guaranteed >= top_k distinct elements >= tau for every input).
//    - 3 cluster barriers on fast path via atom.shared::cluster.add.u32.
//    - 1-warp (32-thread) register bitonic sort (64/128) + exact IEEE expf
//      softmax + __ballot_sync top_p nucleus + Philox4x32-10 PRNG (0-ULP
//      bit-for-bit identical output to v7.10b split-V radix sampler).
//    - Exact hi8/lo8 + O(1) ascending-index cluster tie-breaking fallback when
//      total candidates > 1024 (handles 262,144-way all-zeros ties).
//    - Two 1-wave templates: <512, 16, 3> (M<=21, MaxActiveClusters=21) and
//      <512, 8, 3> (22<=M<=45, MaxActiveClusters=45), REG:40 STACK:0 LOCAL:0.
//    - Persistent global scratch: 0 bytes (frees 192 KiB vs v7.10b).
// ============================================================================
constexpr int kTopkMaxK = 64;
constexpr int kTopkMaxRows = 45;
constexpr int kTopkCandCap = 1024;

__device__ __forceinline__ uint32_t topk_hmax2_u32(uint32_t a, uint32_t b) {
    uint32_t r;
    asm volatile("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ float ord_to_float_bf16(uint32_t ord) {
    uint16_t b = (ord == 0u) ? 0x7FC0u
               : ((ord == 0x8000u) ? 0x0000u
               : ((ord > 0x8000u) ? static_cast<uint16_t>(ord ^ 0x8000u)
                                  : static_cast<uint16_t>(~ord)));
    __nv_bfloat16 bf;
    memcpy(&bf, &b, sizeof(bf));
    return __bfloat162float(bf);
}

__device__ __forceinline__ int4 ld_ca_v4_u32(const int4* p) {
    int4 r;
    asm volatile("ld.global.ca.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t topk_warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, off);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ void hist_inc_match_atomic(uint32_t* hist, uint32_t bin, int lane) {
    unsigned active = __activemask();
    unsigned m = __match_any_sync(active, bin);
    int leader = __ffs(m) - 1;
    if (lane == leader) {
        atomicAdd(&hist[bin], static_cast<uint32_t>(__popc(m)));
    }
}

__device__ __forceinline__ uint32_t philox4x32_10_u32(uint64_t seed, uint64_t offset) {
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    uint32_t c0 = static_cast<uint32_t>(offset);
    uint32_t c1 = static_cast<uint32_t>(offset >> 32);
    uint32_t c2 = 0u, c3 = 0u;
    constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        c0 = static_cast<uint32_t>(p1 >> 32) ^ c1 ^ k0;
        c1 = static_cast<uint32_t>(p1);
        c2 = static_cast<uint32_t>(p0 >> 32) ^ c3 ^ k1;
        c3 = static_cast<uint32_t>(p0);
        k0 += W0;
        k1 += W1;
    }
    return c0;
}

template <int NBINS>
__device__ __forceinline__ void topk_warp0_find_bucket_desc(
    const uint32_t* __restrict__ hist, int target, int lane,
    int* __restrict__ out_bucket, int* __restrict__ out_gt, int* __restrict__ out_ge
) {
    constexpr int CHUNK = NBINS / 32;
    uint32_t c[CHUNK];
    uint32_t local_sum = 0u;
    const int base_b = NBINS - 1 - lane * CHUNK;
    #pragma unroll
    for (int j = 0; j < CHUNK; ++j) {
        c[j] = hist[base_b - j];
        local_sum += c[j];
    }
    uint32_t v = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t o = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += o;
    }
    uint32_t excl_lane = v - local_sum;
    uint32_t t_u = static_cast<uint32_t>(target);
    if (excl_lane < t_u && v >= t_u) {
        uint32_t run = excl_lane;
        #pragma unroll
        for (int j = 0; j < CHUNK; ++j) {
            uint32_t nxt = run + c[j];
            if (run < t_u && nxt >= t_u) {
                *out_bucket = base_b - j;
                *out_gt = static_cast<int>(run);
                *out_ge = static_cast<int>(nxt);
                break;
            }
            run = nxt;
        }
    }
}

template <int NBINS>
__device__ __forceinline__ void topk_warp0_find_bucket_asc(
    const uint32_t* __restrict__ hist, int target, int lane,
    int* __restrict__ out_bucket, int* __restrict__ out_lt, int* __restrict__ out_le
) {
    constexpr int CHUNK = NBINS / 32;
    uint32_t c[CHUNK];
    uint32_t local_sum = 0u;
    const int base_b = lane * CHUNK;
    #pragma unroll
    for (int j = 0; j < CHUNK; ++j) {
        c[j] = hist[base_b + j];
        local_sum += c[j];
    }
    uint32_t v = local_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t o = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += o;
    }
    uint32_t excl_lane = v - local_sum;
    uint32_t t_u = static_cast<uint32_t>(target);
    if (excl_lane < t_u && v >= t_u) {
        uint32_t run = excl_lane;
        #pragma unroll
        for (int j = 0; j < CHUNK; ++j) {
            uint32_t nxt = run + c[j];
            if (run < t_u && nxt >= t_u) {
                *out_bucket = base_b + j;
                *out_lt = static_cast<int>(run);
                *out_le = static_cast<int>(nxt);
                break;
            }
            run = nxt;
        }
    }
}

template <typename T>
__device__ __forceinline__ void topk_cswap(T& a, T& b, bool desc) {
    T hi = (a >= b) ? a : b;
    T lo = (a >= b) ? b : a;
    a = desc ? hi : lo;
    b = desc ? lo : hi;
}

template <typename T>
__device__ __forceinline__ void topk_warp_bitonic_sort64_desc(T& v0, T& v1, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool desc0 = ((lane & size) == 0);
        const bool desc1 = (((lane + 32) & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const bool is_lo = ((lane & stride) == 0);
            T o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
            v0 = (is_lo == desc0) ? ((v0 >= o0) ? v0 : o0) : ((v0 <= o0) ? v0 : o0);
            T o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
            v1 = (is_lo == desc1) ? ((v1 >= o1) ? v1 : o1) : ((v1 <= o1) ? v1 : o1);
        }
    }
    topk_cswap(v0, v1, true);
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const bool is_lo = ((lane & stride) == 0);
        T o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        v0 = is_lo ? ((v0 >= o0) ? v0 : o0) : ((v0 <= o0) ? v0 : o0);
        T o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        v1 = is_lo ? ((v1 >= o1) ? v1 : o1) : ((v1 <= o1) ? v1 : o1);
    }
}

template <typename T>
__device__ __forceinline__ void topk_warp_bitonic_sort128_desc(T& v0, T& v1, T& v2, T& v3, int lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        const bool d0 = ((lane & size) == 0);
        const bool d1 = (((lane + 32) & size) == 0);
        const bool d2 = (((lane + 64) & size) == 0);
        const bool d3 = (((lane + 96) & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const bool is_lo = ((lane & stride) == 0);
            T o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
            v0 = (is_lo == d0) ? ((v0 >= o0) ? v0 : o0) : ((v0 <= o0) ? v0 : o0);
            T o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
            v1 = (is_lo == d1) ? ((v1 >= o1) ? v1 : o1) : ((v1 <= o1) ? v1 : o1);
            T o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, stride);
            v2 = (is_lo == d2) ? ((v2 >= o2) ? v2 : o2) : ((v2 <= o2) ? v2 : o2);
            T o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, stride);
            v3 = (is_lo == d3) ? ((v3 >= o3) ? v3 : o3) : ((v3 <= o3) ? v3 : o3);
        }
    }
    topk_cswap(v0, v1, true);
    topk_cswap(v2, v3, false);
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const bool is_lo = ((lane & stride) == 0);
        T o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        v0 = is_lo ? ((v0 >= o0) ? v0 : o0) : ((v0 <= o0) ? v0 : o0);
        T o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        v1 = is_lo ? ((v1 >= o1) ? v1 : o1) : ((v1 <= o1) ? v1 : o1);
        T o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, stride);
        v2 = (!is_lo) ? ((v2 >= o2) ? v2 : o2) : ((v2 <= o2) ? v2 : o2);
        T o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, stride);
        v3 = (!is_lo) ? ((v3 >= o3) ? v3 : o3) : ((v3 <= o3) ? v3 : o3);
    }
    topk_cswap(v0, v2, true);
    topk_cswap(v1, v3, true);
    topk_cswap(v0, v1, true);
    topk_cswap(v2, v3, true);
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        const bool is_lo = ((lane & stride) == 0);
        T o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        v0 = is_lo ? ((v0 >= o0) ? v0 : o0) : ((v0 <= o0) ? v0 : o0);
        T o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        v1 = is_lo ? ((v1 >= o1) ? v1 : o1) : ((v1 <= o1) ? v1 : o1);
        T o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, stride);
        v2 = is_lo ? ((v2 >= o2) ? v2 : o2) : ((v2 <= o2) ? v2 : o2);
        T o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, stride);
        v3 = is_lo ? ((v3 >= o3) ? v3 : o3) : ((v3 <= o3) ? v3 : o3);
    }
}

__device__ __forceinline__ void topk_warp0_sample_sorted64(
    uint64_t v0, uint64_t v1,
    int top_k, float top_p, float inv_temp,
    at::PhiloxCudaState philox_args, int row, int lane, int64_t* __restrict__ out
) {
    uint32_t ord0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(v0 >> 32), 0);
    float max_x = (ord0 == 0u) ? 0.0f : (ord_to_float_bf16(ord0) * inv_temp);

    float w0 = 0.0f;
    if (lane < top_k) {
        uint32_t ord = static_cast<uint32_t>(v0 >> 32);
        if (ord != 0u) {
            float x = ord_to_float_bf16(ord) * inv_temp;
            w0 = (isinf(max_x) && isinf(x) && ((max_x > 0) == (x > 0))) ? 1.0f : expf(x - max_x);
        }
    }
    float w1 = 0.0f;
    if ((lane + 32) < top_k) {
        uint32_t ord = static_cast<uint32_t>(v1 >> 32);
        if (ord != 0u) {
            float x = ord_to_float_bf16(ord) * inv_temp;
            w1 = (isinf(max_x) && isinf(x) && ((max_x > 0) == (x > 0))) ? 1.0f : expf(x - max_x);
        }
    }

    float cdf0 = w0, cdf1 = w1;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float o0 = __shfl_up_sync(0xFFFFFFFFu, cdf0, off);
        if (lane >= off) cdf0 += o0;
        float o1 = __shfl_up_sync(0xFFFFFFFFu, cdf1, off);
        if (lane >= off) cdf1 += o1;
    }
    float w0_tot = __shfl_sync(0xFFFFFFFFu, cdf0, 31);
    cdf1 += w0_tot;

    float total_w = (top_k <= 32)
        ? __shfl_sync(0xFFFFFFFFu, cdf0, top_k - 1)
        : __shfl_sync(0xFFFFFFFFu, cdf1, top_k - 33);

    if (!(total_w > 0.0f)) {
        if (lane == 0) out[row] = static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(v0));
        return;
    }

    int cut = top_k - 1;
    if (top_p < 1.0f) {
        float thresh = top_p * total_w;
        unsigned m0 = __ballot_sync(0xFFFFFFFFu, (lane < top_k) && (cdf0 >= thresh));
        unsigned m1 = __ballot_sync(0xFFFFFFFFu, ((lane + 32) < top_k) && (cdf1 >= thresh));
        if (m0) cut = __ffs(m0) - 1;
        else if (m1) cut = 32 + (__ffs(m1) - 1);
    }

    float cdf_cut = (cut < 32)
        ? __shfl_sync(0xFFFFFFFFu, cdf0, cut)
        : __shfl_sync(0xFFFFFFFFu, cdf1, cut - 32);

    float target = 0.0f;
    if (lane == 0) {
        auto seeds = at::cuda::philox::unpack(philox_args);
        uint32_t r = philox4x32_10_u32(std::get<0>(seeds), std::get<1>(seeds) + static_cast<uint64_t>(row));
        target = (static_cast<float>(r >> 8) * (1.0f / 16777216.0f)) * cdf_cut;
    }
    target = __shfl_sync(0xFFFFFFFFu, target, 0);

    unsigned p0 = __ballot_sync(0xFFFFFFFFu, (lane <= cut) && (cdf0 > target));
    unsigned p1 = __ballot_sync(0xFFFFFFFFu, ((lane + 32) <= cut) && (cdf1 > target));
    int pick = cut;
    if (p0) pick = __ffs(p0) - 1;
    else if (p1) pick = 32 + (__ffs(p1) - 1);

    if (lane == (pick & 31)) {
        uint64_t chosen = (pick < 32) ? v0 : v1;
        out[row] = static_cast<int64_t>(0xFFFFFFFFu - static_cast<uint32_t>(chosen));
    }
}

template <int THREADS>
__device__ __forceinline__ void topk_block_radix_select_u64(
    const uint64_t* __restrict__ keys, int n_items, int top_k,
    int tid, int warp, int lane,
    uint32_t* __restrict__ s_h2, int* __restrict__ s_out_cnt,
    int* __restrict__ s_b_star, int* __restrict__ s_gt, int* __restrict__ s_ge,
    uint64_t* __restrict__ out_topk
) {
    if (tid == 0) *s_out_cnt = 0;
    if (tid < 256) s_h2[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < n_items; i += THREADS) {
        hist_inc_match_atomic(s_h2, static_cast<uint32_t>(keys[i] >> 40), lane);
    }
    __syncthreads();
    if (warp == 0) topk_warp0_find_bucket_desc<256>(s_h2, top_k, lane, s_b_star, s_gt, s_ge);
    __syncthreads();
    const uint32_t gb = static_cast<uint32_t>(*s_b_star);
    const int gt_hi = *s_gt;
    const bool take_all = (*s_ge == top_k);

    if (tid < 256) s_h2[tid] = 0u;
    __syncthreads();
    for (int i = tid; i < n_items; i += THREADS) {
        uint64_t key = keys[i];
        uint32_t ord = static_cast<uint32_t>(key >> 32);
        uint32_t hi8 = ord >> 8;
        if (hi8 >= gb) {
            if (hi8 > gb || take_all) {
                int pos = atomicAdd(s_out_cnt, 1);
                out_topk[pos] = key;
            } else {
                hist_inc_match_atomic(s_h2, ord & 0xFFu, lane);
            }
        }
    }
    __syncthreads();
    if (!take_all) {
        const int rem_lo = top_k - gt_hi;
        if (warp == 0) topk_warp0_find_bucket_desc<256>(s_h2, rem_lo, lane, s_b_star, s_gt, s_ge);
        __syncthreads();
        const uint32_t gord = (gb << 8) | static_cast<uint32_t>(*s_b_star);
        const int rem_eq = rem_lo - *s_gt;
        const bool ties = (*s_ge > rem_lo);
        for (int i = tid; i < n_items; i += THREADS) {
            uint64_t key = keys[i];
            uint32_t ord = static_cast<uint32_t>(key >> 32);
            if ((ord > gord && (ord >> 8) == gb) || (!ties && ord == gord)) {
                int pos = atomicAdd(s_out_cnt, 1);
                out_topk[pos] = key;
            }
        }
        __syncthreads();
        if (ties) {
            uint32_t idx_prefix = 0u;
            int rem_t = rem_eq;
            #pragma unroll
            for (int shift = 16; shift >= 0 && rem_t > 0; shift -= 8) {
                if (tid < 256) s_h2[tid] = 0u;
                __syncthreads();
                uint32_t mask_hi = (shift == 16) ? 0u : (~((1u << (shift + 8)) - 1u));
                for (int i = tid; i < n_items; i += THREADS) {
                    uint64_t key = keys[i];
                    if (static_cast<uint32_t>(key >> 32) == gord) {
                        uint32_t idx = 0xFFFFFFFFu - static_cast<uint32_t>(key);
                        if ((idx & mask_hi) == idx_prefix) {
                            hist_inc_match_atomic(s_h2, (idx >> shift) & 0xFFu, lane);
                        }
                    }
                }
                __syncthreads();
                if (warp == 0) topk_warp0_find_bucket_asc<256>(s_h2, rem_t, lane, s_b_star, s_gt, s_ge);
                __syncthreads();
                uint32_t b_cut = static_cast<uint32_t>(*s_b_star);
                bool take_eq_b = (*s_ge == rem_t) || (shift == 0);
                for (int i = tid; i < n_items; i += THREADS) {
                    uint64_t key = keys[i];
                    if (static_cast<uint32_t>(key >> 32) == gord) {
                        uint32_t idx = 0xFFFFFFFFu - static_cast<uint32_t>(key);
                        if ((idx & mask_hi) == idx_prefix) {
                            uint32_t bv = (idx >> shift) & 0xFFu;
                            if (bv < b_cut || (take_eq_b && bv == b_cut)) {
                                int pos = atomicAdd(s_out_cnt, 1);
                                if (pos < top_k) out_topk[pos] = key;
                            }
                        }
                    }
                }
                __syncthreads();
                if (take_eq_b) rem_t = 0;
                else { idx_prefix |= (b_cut << shift); rem_t -= *s_gt; }
            }
        }
    }
}

template <int THREADS>
__device__ __forceinline__ int topk_block_prefix_sum(
    int c, int tid, uint32_t* __restrict__ warp_totals, int* __restrict__ total_out
) {
    constexpr int NWARPS = THREADS / 32;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t v = static_cast<uint32_t>(c);
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t o = __shfl_up_sync(0xFFFFFFFFu, v, off);
        if (lane >= off) v += o;
    }
    if (lane == 31) warp_totals[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < NWARPS) ? warp_totals[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < NWARPS; off <<= 1) {
            uint32_t o = __shfl_up_sync(0xFFFFFFFFu, wt, off);
            if (lane >= off) wt += o;
        }
        if (lane < NWARPS) warp_totals[lane] = wt;
    }
    __syncthreads();
    uint32_t base = (warp > 0) ? warp_totals[warp - 1] : 0u;
    if (tid == THREADS - 1) *total_out = static_cast<int>(base + v);
    return static_cast<int>(base + v - static_cast<uint32_t>(c));
}

__device__ __forceinline__ uint32_t topk_cluster_rank() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
__device__ __forceinline__ void topk_cluster_barrier_arrive() {
    asm volatile("barrier.cluster.arrive;" ::: "memory");
}
__device__ __forceinline__ void topk_cluster_barrier_wait() {
    asm volatile("barrier.cluster.wait;" ::: "memory");
}
__device__ __forceinline__ uint32_t topk_smem_read_remote_u32(const void* p, uint32_t r) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    uint32_t ra, val;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(sa), "r"(r));
    asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(val) : "r"(ra));
    return val;
}
__device__ __forceinline__ void topk_smem_write_remote_u32(void* p, uint32_t r, uint32_t val) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    uint32_t ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(sa), "r"(r));
    asm volatile("st.shared::cluster.u32 [%0], %1;" :: "r"(ra), "r"(val) : "memory");
}
__device__ __forceinline__ void topk_smem_write_remote_u64(void* p, uint32_t r, uint64_t val) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    uint32_t ra;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(sa), "r"(r));
    asm volatile("st.shared::cluster.u64 [%0], %1;" :: "r"(ra), "l"(val) : "memory");
}
__device__ __forceinline__ uint32_t topk_smem_atomic_add_remote_u32(void* p, uint32_t r, uint32_t val) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    uint32_t ra, old;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(sa), "r"(r));
    asm volatile("atom.shared::cluster.add.u32 %0, [%1], %2;" : "=r"(old) : "r"(ra), "r"(val) : "memory");
    return old;
}

template <int THREADS, int CZ, int MIN_BLOCKS>
__global__ void __launch_bounds__(THREADS, MIN_BLOCKS)
fast_topk_topp_bf16_dsmem_kernel(
    const __nv_bfloat16* __restrict__ logits_in,
    int64_t* __restrict__ out,
    int vocab_size,
    int top_k,
    float top_p,
    float inv_temp,
    at::PhiloxCudaState philox_args
) {
    constexpr int NWARPS = THREADS / 32;
    constexpr int TOT_WARPS = CZ * NWARPS;
    static_assert(TOT_WARPS == 128 || TOT_WARPS == 256, "TOT_WARPS must be 128 or 256");

    const int row = blockIdx.x;
    const uint32_t rank = topk_cluster_rank();
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint64_t s_local[kTopkCandCap];
    __shared__ uint64_t s_cand[kTopkCandCap];
    __shared__ uint64_t s_topk[kTopkMaxK];
    __shared__ uint32_t s_wmax[TOT_WARPS];
    __shared__ uint32_t s_cta_cnt[CZ];
    __shared__ uint32_t s_cta_eq[CZ];
    __shared__ uint32_t s_h[256];
    __shared__ uint32_t s_wt[16];
    __shared__ uint32_t s_tau;
    __shared__ uint32_t s_total_cnt;
    __shared__ uint32_t s_dst_off;
    __shared__ int s_local_cnt, s_out_cnt, s_local_eq, s_tile_tot;
    __shared__ int s_b_star, s_gt, s_ge;

    if (tid == 0) {
        s_local_cnt = 0;
        s_local_eq = 0;
        s_total_cnt = 0u;
    }
    const __nv_bfloat16* logits = pdl_wait_ptr(logits_in);
    const int v8 = vocab_size >> 3;
    const int chunk8 = (v8 + CZ - 1) / CZ;
    const int start8 = static_cast<int>(rank) * chunk8;
    const int end8 = min(start8 + chunk8, v8);
    const int n_tiles = (end8 > start8) ? ((end8 - start8 + THREADS - 1) / THREADS) : 0;
    const int4* row_ptr = reinterpret_cast<const int4*>(logits + static_cast<int64_t>(row) * vocab_size);

    uint32_t max2 = 0x7FC07FC0u;
    bool has_any = false;
    for (int t = 0; t < n_tiles; ++t) {
        int i8 = start8 + t * THREADS + tid;
        if (i8 < end8) {
            int4 v = ld_ca_v4_u32(row_ptr + i8);
            uint32_t m0 = topk_hmax2_u32(static_cast<uint32_t>(v.x), static_cast<uint32_t>(v.y));
            uint32_t m1 = topk_hmax2_u32(static_cast<uint32_t>(v.z), static_cast<uint32_t>(v.w));
            uint32_t m01 = topk_hmax2_u32(m0, m1);
            max2 = has_any ? topk_hmax2_u32(max2, m01) : m01;
            has_any = true;
        }
    }

    uint32_t my_max = 0u;
    if (has_any) {
        uint32_t o0 = bf16_to_ord(max2 & 0xFFFFu);
        uint32_t o1 = bf16_to_ord(max2 >> 16);
        my_max = (o0 >= o1) ? o0 : o1;
    }

    uint32_t wm = topk_warp_max_u32(my_max);
    if (lane == 0) {
        int slot = static_cast<int>(rank) * NWARPS + warp;
        if (rank == 0) s_wmax[slot] = wm;
        else topk_smem_write_remote_u32(&s_wmax[slot], 0, wm);
    }
    topk_cluster_barrier_arrive();
    topk_cluster_barrier_wait();

    if (rank == 0 && warp == 0) {
        uint32_t tau = 0u;
        int k_idx = top_k - 1;
        if constexpr (TOT_WARPS == 128) {
            uint32_t a0 = s_wmax[lane], a1 = s_wmax[lane + 32], a2 = s_wmax[lane + 64], a3 = s_wmax[lane + 96];
            topk_warp_bitonic_sort128_desc(a0, a1, a2, a3, lane);
            tau = (k_idx < 32) ? __shfl_sync(0xFFFFFFFFu, a0, k_idx)
                               : __shfl_sync(0xFFFFFFFFu, a1, k_idx - 32);
        } else {
            uint32_t a0 = s_wmax[lane], a1 = s_wmax[lane + 32], a2 = s_wmax[lane + 64], a3 = s_wmax[lane + 96];
            topk_warp_bitonic_sort128_desc(a0, a1, a2, a3, lane);
            s_wmax[lane] = a0;
            s_wmax[lane + 32] = a1;
            a0 = s_wmax[128 + lane]; a1 = s_wmax[160 + lane]; a2 = s_wmax[192 + lane]; a3 = s_wmax[224 + lane];
            topk_warp_bitonic_sort128_desc(a0, a1, a2, a3, lane);
            a2 = s_wmax[lane];
            a3 = s_wmax[lane + 32];
            topk_warp_bitonic_sort128_desc(a0, a1, a2, a3, lane);
            tau = (k_idx < 32) ? __shfl_sync(0xFFFFFFFFu, a0, k_idx)
                               : __shfl_sync(0xFFFFFFFFu, a1, k_idx - 32);
        }
        if (lane == 0) {
            s_tau = tau;
            #pragma unroll
            for (uint32_t r = 1; r < static_cast<uint32_t>(CZ); ++r) {
                topk_smem_write_remote_u32(&s_tau, r, tau);
            }
        }
    }
    topk_cluster_barrier_arrive();
    topk_cluster_barrier_wait();

    const uint32_t tau = s_tau;
    if (my_max >= tau && has_any) {
        for (int t = 0; t < n_tiles; ++t) {
            int i8 = start8 + t * THREADS + tid;
            if (i8 < end8) {
                int4 v = ld_ca_v4_u32(row_ptr + i8);
                const uint32_t base_idx = static_cast<uint32_t>(i8 << 3);
                const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t o = bf16_to_ord(u[j]);
                    if (o >= tau) {
                        int pos = atomicAdd(&s_local_cnt, 1);
                        if (pos < kTopkCandCap) s_local[pos] = pack_key(o, base_idx + j);
                    }
                }
            }
        }
    }
    __syncthreads();
    const int my_n = s_local_cnt;
    if (tid == 0) {
        if (my_n > 0) {
            s_dst_off = (rank == 0)
                ? atomicAdd(&s_total_cnt, static_cast<uint32_t>(my_n))
                : topk_smem_atomic_add_remote_u32(&s_total_cnt, 0, static_cast<uint32_t>(my_n));
        } else {
            s_dst_off = 0u;
        }
    }
    __syncthreads();
    const uint32_t dst_off = s_dst_off;
    const int push_n = min(my_n, kTopkCandCap);
    for (int i = tid; i < push_n; i += THREADS) {
        uint32_t d = dst_off + static_cast<uint32_t>(i);
        if (d < static_cast<uint32_t>(kTopkCandCap)) {
            if (rank == 0) s_cand[d] = s_local[i];
            else topk_smem_write_remote_u64(&s_cand[d], 0, s_local[i]);
        }
    }
    topk_cluster_barrier_arrive();
    topk_cluster_barrier_wait();

    const uint32_t total_cnt_u = (rank == 0) ? s_total_cnt : topk_smem_read_remote_u32(&s_total_cnt, 0);
    if (total_cnt_u <= static_cast<uint32_t>(kTopkCandCap)) {
        if (tid == 0) pdl_launch_dependents();
        const int total_cnt = static_cast<int>(total_cnt_u);
        if (rank == 0) {
            if (total_cnt <= 64) {
                if (warp == 0) {
                    uint64_t k0 = (lane < total_cnt) ? s_cand[lane] : 0ull;
                    uint64_t k1 = ((lane + 32) < total_cnt) ? s_cand[lane + 32] : 0ull;
                    topk_warp_bitonic_sort64_desc(k0, k1, lane);
                    topk_warp0_sample_sorted64(k0, k1, top_k, top_p, inv_temp, philox_args, row, lane, out);
                }
            } else if (total_cnt <= 128) {
                if (warp == 0) {
                    uint64_t k0 = (lane < total_cnt) ? s_cand[lane] : 0ull;
                    uint64_t k1 = ((lane + 32) < total_cnt) ? s_cand[lane + 32] : 0ull;
                    uint64_t k2 = ((lane + 64) < total_cnt) ? s_cand[lane + 64] : 0ull;
                    uint64_t k3 = ((lane + 96) < total_cnt) ? s_cand[lane + 96] : 0ull;
                    topk_warp_bitonic_sort128_desc(k0, k1, k2, k3, lane);
                    topk_warp0_sample_sorted64(k0, k1, top_k, top_p, inv_temp, philox_args, row, lane, out);
                }
            } else {
                topk_block_radix_select_u64<THREADS>(
                    s_cand, total_cnt, top_k, tid, warp, lane,
                    s_h, &s_out_cnt, &s_b_star, &s_gt, &s_ge, s_topk
                );
                if (warp == 0) {
                    uint64_t k0 = (lane < top_k) ? s_topk[lane] : 0ull;
                    uint64_t k1 = ((lane + 32) < top_k) ? s_topk[lane + 32] : 0ull;
                    topk_warp_bitonic_sort64_desc(k0, k1, lane);
                    topk_warp0_sample_sorted64(k0, k1, top_k, top_p, inv_temp, philox_args, row, lane, out);
                }
            }
        }
        return;
    }

    // Rare exact fallback (total_cnt > 1024, e.g. massive ties like all_zeros / +30.0 sat)
    if (tid == 0) { s_local_cnt = 0; s_local_eq = 0; }
    if (tid < 256) s_h[tid] = 0u;
    __syncthreads();
    if (my_max >= tau && has_any) {
        for (int t = 0; t < n_tiles; ++t) {
            int i8 = start8 + t * THREADS + tid;
            if (i8 < end8) {
                int4 v = ld_ca_v4_u32(row_ptr + i8);
                const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t o = bf16_to_ord(u[j]);
                    if (o >= tau) hist_inc_match_atomic(s_h, o >> 8, lane);
                }
            }
        }
    }
    topk_cluster_barrier_arrive();
    topk_cluster_barrier_wait();
    if (rank == 0) {
        if (tid < 256) {
            uint32_t sum = s_h[tid];
            #pragma unroll
            for (uint32_t r = 1; r < static_cast<uint32_t>(CZ); ++r) {
                sum += topk_smem_read_remote_u32(&s_h[tid], r);
            }
            s_h[tid] = sum;
        }
        __syncthreads();
        if (warp == 0) topk_warp0_find_bucket_desc<256>(s_h, top_k, lane, &s_b_star, &s_gt, &s_ge);
    }
    topk_cluster_barrier_arrive();
    topk_cluster_barrier_wait();
    const uint32_t b_star = (rank == 0) ? static_cast<uint32_t>(s_b_star) : topk_smem_read_remote_u32(&s_b_star, 0);
    const int gt_hi = (rank == 0) ? s_gt : static_cast<int>(topk_smem_read_remote_u32(&s_gt, 0));
    const int ge_hi = (rank == 0) ? s_ge : static_cast<int>(topk_smem_read_remote_u32(&s_ge, 0));
    const bool take_all_hi = (ge_hi == top_k);

    if (tid < 256) s_h[tid] = 0u;
    __syncthreads();
    if (my_max >= (b_star << 8) && has_any) {
        for (int t = 0; t < n_tiles; ++t) {
            int i8 = start8 + t * THREADS + tid;
            if (i8 < end8) {
                int4 v = ld_ca_v4_u32(row_ptr + i8);
                const uint32_t base_idx = static_cast<uint32_t>(i8 << 3);
                const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint32_t o = bf16_to_ord(u[j]);
                    uint32_t h8 = o >> 8;
                    if (h8 >= b_star) {
                        if (h8 > b_star || take_all_hi) {
                            int pos = atomicAdd(&s_local_cnt, 1);
                            s_local[pos] = pack_key(o, base_idx + j);
                        } else {
                            hist_inc_match_atomic(s_h, o & 0xFFu, lane);
                        }
                    }
                }
            }
        }
    }
    topk_cluster_barrier_arrive();
    topk_cluster_barrier_wait();

    if (!take_all_hi) {
        const int rem_lo = top_k - gt_hi;
        if (rank == 0) {
            if (tid < 256) {
                uint32_t sum = s_h[tid];
                #pragma unroll
                for (uint32_t r = 1; r < static_cast<uint32_t>(CZ); ++r) {
                    sum += topk_smem_read_remote_u32(&s_h[tid], r);
                }
                s_h[tid] = sum;
            }
            __syncthreads();
            if (warp == 0) topk_warp0_find_bucket_desc<256>(s_h, rem_lo, lane, &s_b_star, &s_gt, &s_ge);
        }
        topk_cluster_barrier_arrive();
        topk_cluster_barrier_wait();
        const uint32_t lo_star = (rank == 0) ? static_cast<uint32_t>(s_b_star) : topk_smem_read_remote_u32(&s_b_star, 0);
        const int gt_lo = (rank == 0) ? s_gt : static_cast<int>(topk_smem_read_remote_u32(&s_gt, 0));
        const int ge_lo = (rank == 0) ? s_ge : static_cast<int>(topk_smem_read_remote_u32(&s_ge, 0));
        const uint32_t ord_star = (b_star << 8) | lo_star;
        const int rem_eq = rem_lo - gt_lo;
        const bool need_tie = (ge_lo > rem_lo);

        if (my_max >= ord_star && has_any) {
            for (int t = 0; t < n_tiles; ++t) {
                int i8 = start8 + t * THREADS + tid;
                if (i8 < end8) {
                    int4 v = ld_ca_v4_u32(row_ptr + i8);
                    const uint32_t base_idx = static_cast<uint32_t>(i8 << 3);
                    const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
                    int meq = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        uint32_t o = bf16_to_ord(u[j]);
                        if ((o >> 8) == b_star) {
                            if (o > ord_star || (!need_tie && o == ord_star)) {
                                int pos = atomicAdd(&s_local_cnt, 1);
                                s_local[pos] = pack_key(o, base_idx + j);
                            } else if (o == ord_star) ++meq;
                        }
                    }
                    if (meq) atomicAdd(&s_local_eq, meq);
                }
            }
        }
        __syncthreads();
        if (need_tie) {
            if (tid == 0) topk_smem_write_remote_u32(&s_cta_eq[rank], 0, static_cast<uint32_t>(s_local_eq));
            topk_cluster_barrier_arrive();
            topk_cluster_barrier_wait();
            int cta_excl = 0;
            #pragma unroll
            for (uint32_t r = 0; r < static_cast<uint32_t>(CZ); ++r) {
                if (r < rank) cta_excl += static_cast<int>(topk_smem_read_remote_u32(&s_cta_eq[r], 0));
            }
            int cta_rem = min(s_local_eq, max(0, rem_eq - cta_excl));
            int taken = 0;
            for (int t = 0; t < n_tiles && taken < cta_rem; ++t) {
                int i8 = start8 + t * THREADS + tid;
                int eq_mask = 0;
                if (i8 < end8 && my_max >= ord_star) {
                    int4 v = ld_ca_v4_u32(row_ptr + i8);
                    const uint16_t* u = reinterpret_cast<const uint16_t*>(&v);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) if (bf16_to_ord(u[j]) == ord_star) eq_mask |= (1 << j);
                }
                int mc = __popc(eq_mask);
                int excl = topk_block_prefix_sum<THREADS>(mc, tid, s_wt, &s_tile_tot);
                __syncthreads();
                if (mc > 0 && taken + excl < cta_rem) {
                    int r = taken + excl;
                    const uint32_t base_idx = static_cast<uint32_t>(i8 << 3);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if ((eq_mask & (1 << j)) && r < cta_rem) {
                            int pos = atomicAdd(&s_local_cnt, 1);
                            s_local[pos] = pack_key(ord_star, base_idx + j);
                            ++r;
                        }
                    }
                }
                taken += s_tile_tot;
                __syncthreads();
            }
        }
    }
    if (tid == 0) topk_smem_write_remote_u32(&s_cta_cnt[rank], 0, static_cast<uint32_t>(s_local_cnt));
    topk_cluster_barrier_arrive();
    topk_cluster_barrier_wait();
    int d_off = 0;
    #pragma unroll
    for (uint32_t r = 0; r < static_cast<uint32_t>(CZ); ++r) {
        if (r < rank) d_off += static_cast<int>(topk_smem_read_remote_u32(&s_cta_cnt[r], 0));
    }
    int mn = s_local_cnt;
    if (tid < mn) {
        if (rank == 0) s_topk[d_off + tid] = s_local[tid];
        else topk_smem_write_remote_u64(&s_topk[d_off + tid], 0, s_local[tid]);
    }
    topk_cluster_barrier_arrive();
    topk_cluster_barrier_wait();
    if (tid == 0) pdl_launch_dependents();
    if (rank == 0 && warp == 0) {
        uint64_t k0 = (lane < top_k) ? s_topk[lane] : 0ull;
        uint64_t k1 = ((lane + 32) < top_k) ? s_topk[lane + 32] : 0ull;
        topk_warp_bitonic_sort64_desc(k0, k1, lane);
        topk_warp0_sample_sorted64(k0, k1, top_k, top_p, inv_temp, philox_args, row, lane, out);
    }
}

static std::mutex g_topk_attr_mu;
static uint32_t g_topk_attr_mask = 0u;

static inline void ensure_topk_dsmem_attrs(int dev) {
    uint32_t bit = (dev >= 0 && dev < 32) ? (1u << dev) : 0u;
    if (bit != 0u && (g_topk_attr_mask & bit) != 0u) return;
    std::lock_guard<std::mutex> lk(g_topk_attr_mu);
    if (bit != 0u && (g_topk_attr_mask & bit) != 0u) return;
    cudaFuncSetAttribute(
        fast_topk_topp_bf16_dsmem_kernel<512, 16, 3>,
        cudaFuncAttributeNonPortableClusterSizeAllowed,
        1
    );
    if (bit != 0u) g_topk_attr_mask |= bit;
}

template <int THREADS, int CZ, int MIN_BLOCKS>
static inline void launch_topk_dsmem_pdl(
    const __nv_bfloat16* lp,
    int64_t* op,
    int M,
    int V,
    int top_k,
    float top_p,
    float inv_temp,
    at::PhiloxCudaState pa,
    cudaStream_t st
) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(M, CZ, 1);
    cfg.blockDim = dim3(THREADS, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attrs[2]{};
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 1;
    attrs[0].val.clusterDim.y = CZ;
    attrs[0].val.clusterDim.z = 1;
    attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attrs;
    cfg.numAttrs = 2;
    cudaError_t err = cudaLaunchKernelEx(
        &cfg, fast_topk_topp_bf16_dsmem_kernel<THREADS, CZ, MIN_BLOCKS>,
        lp, op, V, top_k, top_p, inv_temp, pa
    );
    TORCH_CHECK(err == cudaSuccess, "fast_topk_topp_bf16_dsmem launch failed: ", cudaGetErrorString(err));
}

torch::Tensor fast_topk_topp_sample_bf16(
    const torch::Tensor& logits,
    int64_t top_k,
    double top_p,
    double temperature
) {
    TORCH_CHECK(logits.dim() == 2 && logits.dtype() == torch::kBFloat16 && logits.is_contiguous());
    const int64_t M = logits.size(0);
    const int64_t V = logits.size(1);
    auto out = torch::empty({M}, logits.options().dtype(torch::kInt64));
    if (M == 0) return out;
    TORCH_CHECK(
        M >= 1 && M <= kTopkMaxRows &&
        V >= 2048 && V <= 8388608 && (V & 7) == 0 &&
        top_k >= 1 && top_k <= kTopkMaxK && top_k <= V &&
        top_p > 0.0 && top_p <= 1.0 && temperature > 0.0 &&
        (reinterpret_cast<uintptr_t>(logits.data_ptr()) & 15u) == 0u
    );
    const int dev = logits.device().index();
    ensure_topk_dsmem_attrs(dev);
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev).stream();
    auto* lp = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
    auto* op = out.data_ptr<int64_t>();
    auto gen = at::check_generator<at::CUDAGeneratorImpl>(
        at::cuda::detail::getDefaultCUDAGenerator(dev)
    );
    at::PhiloxCudaState pa;
    {
        std::lock_guard<std::mutex> lk(gen->mutex_);
        pa = gen->philox_cuda_state(static_cast<uint64_t>(M));
    }
    const float tp = static_cast<float>(top_p);
    const float inv_t = static_cast<float>(1.0 / temperature);
    if (M <= 21) {
        launch_topk_dsmem_pdl<512, 16, 3>(lp, op, static_cast<int>(M), static_cast<int>(V), static_cast<int>(top_k), tp, inv_t, pa, st);
    } else {
        launch_topk_dsmem_pdl<512, 8, 3>(lp, op, static_cast<int>(M), static_cast<int>(V), static_cast<int>(top_k), tp, inv_t, pa, st);
    }
    return out;
}

void init_attrs() {
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        (void)get_scratch(dev);
        ensure_topk_dsmem_attrs(dev);
    }
}

}  // namespace gemma4_31b_io_sm90

TORCH_LIBRARY_FRAGMENT(vllm, m) {
    m.def("gemma4_31b_embed_scale(Tensor input_ids, Tensor weight, Tensor scale) -> Tensor");
    m.def("gemma4_31b_rmsnorm_5376_pdl(Tensor x, Tensor weight, float eps) -> Tensor");
}

TORCH_LIBRARY_IMPL(vllm, CUDA, m) {
    m.impl("gemma4_31b_embed_scale", &gemma4_31b_io_sm90::embed_scale_5376);
    m.impl("gemma4_31b_rmsnorm_5376_pdl", &gemma4_31b_io_sm90::rmsnorm_5376_pdl);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_attrs", &gemma4_31b_io_sm90::init_attrs);
    m.def("fast_greedy_argmax_bf16", &gemma4_31b_io_sm90::fast_greedy_argmax_bf16);
    m.def("fast_topk_topp_sample_bf16", &gemma4_31b_io_sm90::fast_topk_topp_sample_bf16);
    m.def("embed_scale_5376_into", &gemma4_31b_io_sm90::embed_scale_5376_into);
    m.def("embed_scale_5376", &gemma4_31b_io_sm90::embed_scale_5376);
    m.def("rmsnorm_5376_pdl", &gemma4_31b_io_sm90::rmsnorm_5376_pdl);
    m.def("fused_decode_pre_meta", &gemma4_31b_io_sm90::fused_decode_pre_meta);
    m.def("fused_decode_post_update", &gemma4_31b_io_sm90::fused_decode_post_update);
}
"""

_SRC_HASH = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:16]
_LOCK = threading.Lock()
_CACHED_EXT: Any = None
_FAILED = False
_FAKE_REGISTERED = False


def _cache_dir() -> str:
    root = os.environ.get("VLLM_CACHE_ROOT") or os.path.expanduser("~/.cache/vllm")
    return os.path.join(root, "gemma4_31b_io_sm90", _SRC_HASH)


def _register_fake() -> None:
    global _FAKE_REGISTERED
    if _FAKE_REGISTERED:
        return
    try:

        @torch.library.register_fake("vllm::gemma4_31b_embed_scale")
        def _embed_scale_fake(
            input_ids: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor
        ) -> torch.Tensor:
            return weight.new_empty((input_ids.numel(), 5376))

        @torch.library.register_fake("vllm::gemma4_31b_rmsnorm_5376_pdl")
        def _rmsnorm_fake(
            x: torch.Tensor, weight: torch.Tensor, eps: float
        ) -> torch.Tensor:
            return torch.empty_like(x)

        _FAKE_REGISTERED = True
    except Exception:
        _FAKE_REGISTERED = True


def is_io_sm90_enabled() -> bool:
    return os.environ.get("VLLM_GEMMA4_31B_IO_SM90", "1") != "0"


def get_gemma4_31b_io_sm90_ext(allow_compile: bool = True) -> Any:
    global _CACHED_EXT, _FAILED
    if _CACHED_EXT is not None:
        return _CACHED_EXT
    if _FAILED or not is_io_sm90_enabled():
        return None
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        _FAILED = True
        return None
    with _LOCK:
        if _CACHED_EXT is not None:
            return _CACHED_EXT
        if _FAILED:
            return None
        try:
            ext_name = f"gemma4_31b_io_sm90_{_SRC_HASH}"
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
                build_directory=build_dir,
                verbose=False,
            )
            mod.init_attrs()
            _register_fake()
            _CACHED_EXT = mod
            return _CACHED_EXT
        except Exception:
            _FAILED = True
            return None


def fast_greedy_argmax_bf16(logits: torch.Tensor) -> torch.Tensor | None:
    ext = get_gemma4_31b_io_sm90_ext()
    if ext is None:
        return None
    return ext.fast_greedy_argmax_bf16(logits)


def fast_topk_topp_sample_bf16(
    logits: torch.Tensor,
    top_k: int,
    top_p: float,
    temperature: float,
) -> torch.Tensor | None:
    ext = get_gemma4_31b_io_sm90_ext()
    if ext is None:
        return None
    return ext.fast_topk_topp_sample_bf16(logits, int(top_k), float(top_p), float(temperature))


def embed_scale_5376_into(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    scale_bf16: torch.Tensor,
    out: torch.Tensor,
) -> bool:
    ext = get_gemma4_31b_io_sm90_ext()
    if ext is None:
        return False
    ext.embed_scale_5376_into(input_ids, weight, scale_bf16, out)
    return True
