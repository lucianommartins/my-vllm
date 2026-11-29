# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native CUDA AOT zero-sync greedy & top-k/top-p Gumbel-max sampler (SM80/SM90a)."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from typing import Any

import torch

_CPP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <mutex>
#include <stdint.h>

extern void launch_fast_greedy_argmax(
    cudaStream_t stream,
    int64_t* out_ptr,
    const void* logits_ptr,
    int64_t row_stride,
    int32_t B,
    int32_t V,
    bool is_bf16,
    uint64_t* ws_keys,
    uint32_t* ws_done,
    const int32_t* idx_map_ptr,
    int32_t* num_computed,
    int64_t* last_sampled,
    int32_t* all_token_ids,
    int64_t all_token_stride,
    int32_t* total_len,
    int64_t* host_ring,
    int64_t host_ring_stride,
    uint32_t* ring_cursor,
    uint32_t* done_rows_ws,
    const int32_t* query_start_loc,
    const int32_t* prefill_len);

extern void launch_bf16_topk_topp_single(
    cudaStream_t stream,
    int64_t* out_ptr,
    const void* logits_ptr,
    int64_t row_stride,
    const int32_t* idx_map_ptr,
    const float* temps_ptr,
    const int32_t* top_k_ptr,
    const float* top_p_ptr,
    const int64_t* seeds_ptr,
    const int64_t* pos_ptr,
    int32_t B,
    int32_t V,
    int32_t max_k,
    int32_t bc,
    uint64_t* ws_cands,
    uint32_t* ws_meta,
    int32_t max_cands_per_row,
    int32_t* num_computed,
    int64_t* last_sampled,
    int32_t* all_token_ids,
    int64_t all_token_stride,
    int32_t* total_len,
    int64_t* host_ring,
    int64_t host_ring_stride,
    uint32_t* ring_cursor,
    uint32_t* done_rows_ws,
    const int32_t* query_start_loc,
    const int32_t* prefill_len);

extern void launch_general_topk_topp_gumbel(
    cudaStream_t stream,
    int64_t* out_ptr,
    const void* logits_ptr,
    int64_t row_stride,
    const int32_t* idx_map_ptr,
    const float* temps_ptr,
    const int32_t* top_k_ptr,
    const float* top_p_ptr,
    const int64_t* seeds_ptr,
    const int64_t* pos_ptr,
    int32_t B,
    int32_t V,
    int32_t max_k,
    bool is_bf16,
    int32_t bc,
    uint64_t* ws_cands,
    int32_t max_cands_per_row);

static torch::Tensor s_cands_ws[16];
static torch::Tensor s_meta_ws[16];
static torch::Tensor s_done_ws[16];
static torch::Tensor s_mega_done_ws[16];
static std::mutex s_ws_mu;

static void ensure_ws_unlocked(
    int dev, const torch::Device& device,
    int64_t need_u64, int64_t need_meta_u32, int64_t need_done_u32)
{
    if (!s_cands_ws[dev].defined() || s_cands_ws[dev].numel() < need_u64) {
        int64_t alloc_u64 = std::max<int64_t>(need_u64, 64LL * 128LL * 64LL);
        s_cands_ws[dev] = torch::empty(
            {alloc_u64}, torch::TensorOptions().dtype(torch::kInt64).device(device));
    }
    if (!s_meta_ws[dev].defined() || s_meta_ws[dev].numel() < need_meta_u32) {
        int64_t alloc_u32 = std::max<int64_t>(need_meta_u32, 1024LL * 4LL);
        s_meta_ws[dev] = torch::zeros(
            {alloc_u32}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    }
    if (!s_done_ws[dev].defined() || s_done_ws[dev].numel() < need_done_u32) {
        int64_t alloc_done = std::max<int64_t>(need_done_u32, 1024LL);
        s_done_ws[dev] = torch::zeros(
            {alloc_done}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    }
    if (!s_mega_done_ws[dev].defined()) {
        s_mega_done_ws[dev] = torch::zeros(
            {16}, torch::TensorOptions().dtype(torch::kInt32).device(device));
    }
}

void preallocate_sampler_workspace(int64_t dev_idx, int64_t max_batch, int64_t max_vocab) {
    int dev = (dev_idx >= 0 && dev_idx < 16) ? static_cast<int>(dev_idx) : 0;
    auto device = torch::Device(torch::kCUDA, dev);
    int64_t max_parts_64 = (max_vocab + 2047) / 2048;
    int64_t max_parts_256 = (max_vocab + 4095) / 4096;
    int64_t per_row = std::max<int64_t>(max_parts_64 * 64LL, max_parts_256 * 256LL);
    int64_t need_u64 = std::max<int64_t>(max_batch * per_row, 64LL * 128LL * 64LL);
    std::lock_guard<std::mutex> lk(s_ws_mu);
    ensure_ws_unlocked(dev, device, need_u64, max_batch * 4LL, max_batch);
}

torch::Tensor fast_greedy_argmax(torch::Tensor logits, c10::optional<torch::Tensor> out_opt) {
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.stride(1) == 1,
                "logits must be 2D CUDA tensor with stride(1)==1");
    bool is_bf16 = (logits.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_bf16 || logits.scalar_type() == torch::kFloat32,
                "logits must be bfloat16 or float32");
    int32_t B = static_cast<int32_t>(logits.size(0));
    int32_t V = static_cast<int32_t>(logits.size(1));
    torch::Tensor out = out_opt.has_value()
        ? *out_opt
        : torch::empty({B}, torch::TensorOptions().dtype(torch::kInt64).device(logits.device()));
    if (out_opt.has_value()) {
        TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kInt64 &&
                    out.is_contiguous() && out.numel() >= B);
    }
    if (B == 0 || V == 0) return out;
    int dev = logits.device().index();
    if (dev < 0 || dev >= 16) dev = 0;
    int32_t bc = 8192;
    int32_t num_parts = (V + bc - 1) / bc;
    int64_t need_u64 = static_cast<int64_t>(B) * num_parts;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_st);

    uint64_t* ws_keys = nullptr;
    uint32_t* ws_done = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_ws_mu);
        if (cap_st == cudaStreamCaptureStatusNone) {
            ensure_ws_unlocked(dev, logits.device(), need_u64, static_cast<int64_t>(B) * 4LL, B);
        } else {
            TORCH_CHECK(s_cands_ws[dev].defined() && s_cands_ws[dev].numel() >= need_u64 &&
                        s_done_ws[dev].defined() && s_done_ws[dev].numel() >= B,
                        "preallocate_sampler_workspace must be called before CUDA graph capture");
        }
        ws_keys = reinterpret_cast<uint64_t*>(s_cands_ws[dev].data_ptr());
        ws_done = reinterpret_cast<uint32_t*>(s_done_ws[dev].data_ptr());
    }
    launch_fast_greedy_argmax(
        stream, out.data_ptr<int64_t>(), logits.data_ptr(), logits.stride(0),
        B, V, is_bf16, ws_keys, ws_done,
        nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr,
        nullptr, nullptr);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "fast_greedy_argmax CUDA error: ", cudaGetErrorString(err));
    return out;
}

torch::Tensor fast_greedy_argmax_mega(
    torch::Tensor logits,
    torch::Tensor idx_map_i32,
    torch::Tensor out,
    torch::Tensor num_computed,
    torch::Tensor last_sampled,
    torch::Tensor all_token_ids,
    torch::Tensor total_len,
    torch::Tensor host_ring,
    torch::Tensor ring_cursor)
{
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.stride(1) == 1,
                "logits must be 2D CUDA tensor with stride(1)==1");
    bool is_bf16 = (logits.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_bf16 || logits.scalar_type() == torch::kFloat32,
                "logits must be bfloat16 or float32");
    int32_t B = static_cast<int32_t>(logits.size(0));
    int32_t V = static_cast<int32_t>(logits.size(1));
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kInt64 &&
                out.is_contiguous() && out.numel() >= B);
    TORCH_CHECK(idx_map_i32.is_cuda() && idx_map_i32.scalar_type() == torch::kInt32 &&
                idx_map_i32.is_contiguous() && idx_map_i32.numel() >= B);
    TORCH_CHECK(last_sampled.stride(0) == 1 && last_sampled.scalar_type() == torch::kInt64,
                "last_sampled must be contiguous int64");
    TORCH_CHECK(num_computed.scalar_type() == torch::kInt32 &&
                all_token_ids.scalar_type() == torch::kInt32 &&
                total_len.scalar_type() == torch::kInt32 &&
                host_ring.scalar_type() == torch::kInt64 &&
                ring_cursor.scalar_type() == torch::kInt32);
    if (B == 0 || V == 0) return out;
    int dev = logits.device().index();
    if (dev < 0 || dev >= 16) dev = 0;
    int32_t bc = 8192;
    int32_t num_parts = (V + bc - 1) / bc;
    int64_t need_u64 = static_cast<int64_t>(B) * num_parts;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_st);

    uint64_t* ws_keys = nullptr;
    uint32_t* ws_done = nullptr;
    uint32_t* mega_done = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_ws_mu);
        if (cap_st == cudaStreamCaptureStatusNone) {
            ensure_ws_unlocked(dev, logits.device(), need_u64, static_cast<int64_t>(B) * 4LL, B);
        } else {
            TORCH_CHECK(s_cands_ws[dev].defined() && s_cands_ws[dev].numel() >= need_u64 &&
                        s_done_ws[dev].defined() && s_done_ws[dev].numel() >= B &&
                        s_mega_done_ws[dev].defined(),
                        "preallocate_sampler_workspace must be called before CUDA graph capture");
        }
        ws_keys = reinterpret_cast<uint64_t*>(s_cands_ws[dev].data_ptr());
        ws_done = reinterpret_cast<uint32_t*>(s_done_ws[dev].data_ptr());
        mega_done = reinterpret_cast<uint32_t*>(s_mega_done_ws[dev].data_ptr());
    }
    launch_fast_greedy_argmax(
        stream, out.data_ptr<int64_t>(), logits.data_ptr(), logits.stride(0),
        B, V, is_bf16, ws_keys, ws_done,
        idx_map_i32.data_ptr<int32_t>(),
        num_computed.data_ptr<int32_t>(),
        last_sampled.data_ptr<int64_t>(),
        all_token_ids.data_ptr<int32_t>(),
        all_token_ids.stride(0),
        total_len.data_ptr<int32_t>(),
        host_ring.data_ptr<int64_t>(),
        host_ring.stride(0),
        reinterpret_cast<uint32_t*>(ring_cursor.data_ptr()),
        mega_done,
        nullptr,
        nullptr);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "fast_greedy_argmax_mega CUDA error: ", cudaGetErrorString(err));
    return out;
}

torch::Tensor fast_greedy_argmax_prefill(
    torch::Tensor logits,
    torch::Tensor idx_map_i32,
    torch::Tensor out,
    torch::Tensor num_computed,
    torch::Tensor last_sampled,
    torch::Tensor all_token_ids,
    torch::Tensor total_len,
    c10::optional<torch::Tensor> host_ring_opt,
    c10::optional<torch::Tensor> ring_cursor_opt,
    torch::Tensor query_start_loc,
    c10::optional<torch::Tensor> prefill_len_opt)
{
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.stride(1) == 1,
                "logits must be 2D CUDA tensor with stride(1)==1");
    bool is_bf16 = (logits.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_bf16 || logits.scalar_type() == torch::kFloat32,
                "logits must be bfloat16 or float32");
    int32_t B = static_cast<int32_t>(logits.size(0));
    int32_t V = static_cast<int32_t>(logits.size(1));
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kInt64 &&
                out.is_contiguous() && out.numel() >= B);
    TORCH_CHECK(idx_map_i32.is_cuda() && idx_map_i32.scalar_type() == torch::kInt32 &&
                idx_map_i32.is_contiguous() && idx_map_i32.numel() >= B);
    TORCH_CHECK(last_sampled.stride(0) == 1 && last_sampled.scalar_type() == torch::kInt64);
    TORCH_CHECK(num_computed.scalar_type() == torch::kInt32 &&
                all_token_ids.scalar_type() == torch::kInt32 &&
                total_len.scalar_type() == torch::kInt32 &&
                query_start_loc.scalar_type() == torch::kInt32 &&
                query_start_loc.is_contiguous() && query_start_loc.numel() > B);
    int64_t* hr_ptr = nullptr;
    int64_t hr_stride = 0;
    uint32_t* rc_ptr = nullptr;
    if (host_ring_opt.has_value() && ring_cursor_opt.has_value()) {
        TORCH_CHECK(host_ring_opt->scalar_type() == torch::kInt64 &&
                    host_ring_opt->stride(0) >= B &&
                    ring_cursor_opt->scalar_type() == torch::kInt32);
        hr_ptr = host_ring_opt->data_ptr<int64_t>();
        hr_stride = host_ring_opt->stride(0);
        rc_ptr = reinterpret_cast<uint32_t*>(ring_cursor_opt->data_ptr());
    }
    const int32_t* pl_ptr = nullptr;
    if (prefill_len_opt.has_value()) {
        TORCH_CHECK(prefill_len_opt->scalar_type() == torch::kInt32);
        pl_ptr = prefill_len_opt->data_ptr<int32_t>();
    }
    if (B == 0 || V == 0) return out;
    int dev = logits.device().index();
    if (dev < 0 || dev >= 16) dev = 0;
    int32_t bc = 8192;
    int32_t num_parts = (V + bc - 1) / bc;
    int64_t need_u64 = static_cast<int64_t>(B) * num_parts;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    uint64_t* ws_keys = nullptr;
    uint32_t* ws_done = nullptr;
    uint32_t* mega_done = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_ws_mu);
        ensure_ws_unlocked(dev, logits.device(), need_u64, static_cast<int64_t>(B) * 4LL, B);
        ws_keys = reinterpret_cast<uint64_t*>(s_cands_ws[dev].data_ptr());
        ws_done = reinterpret_cast<uint32_t*>(s_done_ws[dev].data_ptr());
        mega_done = reinterpret_cast<uint32_t*>(s_mega_done_ws[dev].data_ptr());
    }
    launch_fast_greedy_argmax(
        stream, out.data_ptr<int64_t>(), logits.data_ptr(), logits.stride(0),
        B, V, is_bf16, ws_keys, ws_done,
        idx_map_i32.data_ptr<int32_t>(),
        num_computed.data_ptr<int32_t>(),
        last_sampled.data_ptr<int64_t>(),
        all_token_ids.data_ptr<int32_t>(),
        all_token_ids.stride(0),
        total_len.data_ptr<int32_t>(),
        hr_ptr, hr_stride, rc_ptr,
        hr_ptr ? mega_done : nullptr,
        query_start_loc.data_ptr<int32_t>(),
        pl_ptr);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "fast_greedy_argmax_prefill CUDA error: ", cudaGetErrorString(err));
    return out;
}

torch::Tensor fast_topk_topp_gumbel_sample(
    torch::Tensor logits,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor temperatures,
    torch::Tensor top_k_gpu,
    c10::optional<torch::Tensor> top_p_gpu,
    torch::Tensor seeds_gpu,
    torch::Tensor pos_gpu,
    int64_t max_k,
    int64_t force_bc,
    c10::optional<torch::Tensor> out_opt)
{
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.stride(1) == 1,
                "logits must be 2D CUDA tensor with stride(1)==1");
    TORCH_CHECK(max_k >= 1 && max_k <= 256, "max_k must be in [1, 256]");
    bool is_bf16 = (logits.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(is_bf16 || logits.scalar_type() == torch::kFloat32,
                "logits must be bfloat16 or float32");
    int32_t B = static_cast<int32_t>(logits.size(0));
    int32_t V = static_cast<int32_t>(logits.size(1));
    torch::Tensor out = out_opt.has_value()
        ? *out_opt
        : torch::empty({B}, torch::TensorOptions().dtype(torch::kInt64).device(logits.device()));
    if (out_opt.has_value()) {
        TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kInt64 &&
                    out.is_contiguous() && out.numel() >= B);
    }
    if (B == 0 || V == 0) return out;

    torch::Tensor idx_i32 = (expanded_idx_mapping.scalar_type() == torch::kInt32)
        ? (expanded_idx_mapping.is_contiguous() ? expanded_idx_mapping : expanded_idx_mapping.contiguous())
        : expanded_idx_mapping.to(torch::kInt32).contiguous();
    torch::Tensor pos_c = (pos_gpu.is_contiguous() && pos_gpu.scalar_type() == torch::kInt64)
        ? pos_gpu
        : pos_gpu.to(torch::kInt64).contiguous();
    TORCH_CHECK(idx_i32.numel() >= B && pos_c.numel() >= B,
                "idx_mapping and pos_gpu must have at least B elements");
    TORCH_CHECK(temperatures.is_contiguous() && top_k_gpu.is_contiguous() && seeds_gpu.is_contiguous(),
                "sampling state tensors must be contiguous");
    if (top_p_gpu.has_value()) {
        TORCH_CHECK(top_p_gpu->is_contiguous(), "top_p_gpu must be contiguous");
    }
    const int32_t* idx_ptr = idx_i32.data_ptr<int32_t>();
    const float* temp_ptr = temperatures.data_ptr<float>();
    const int32_t* topk_ptr = top_k_gpu.data_ptr<int32_t>();
    const float* topp_ptr = top_p_gpu.has_value() ? top_p_gpu->data_ptr<float>() : nullptr;
    const int64_t* seeds_ptr = seeds_gpu.data_ptr<int64_t>();
    const int64_t* pos_ptr = pos_c.data_ptr<int64_t>();

    int32_t mk = static_cast<int32_t>(std::min<int64_t>(max_k, V));
    bool use_prune = is_bf16 && (mk <= 64);
    (void)force_bc;
    int32_t bc = 8192;
    int32_t num_blks = (V + bc - 1) / bc;
    int32_t max_cands_per_row = num_blks * mk;
    int64_t need_u64 = static_cast<int64_t>(B) * max_cands_per_row;

    int dev = logits.device().index();
    if (dev < 0 || dev >= 16) dev = 0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_st);

    uint64_t* ws_cands = nullptr;
    uint32_t* ws_meta = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_ws_mu);
        if (cap_st == cudaStreamCaptureStatusNone) {
            ensure_ws_unlocked(dev, logits.device(), need_u64, static_cast<int64_t>(B) * 4LL, B);
        } else {
            TORCH_CHECK(s_cands_ws[dev].defined() && s_cands_ws[dev].numel() >= need_u64 &&
                        s_meta_ws[dev].defined() && s_meta_ws[dev].numel() >= static_cast<int64_t>(B) * 4LL,
                        "preallocate_sampler_workspace must be called before CUDA graph capture");
        }
        ws_cands = reinterpret_cast<uint64_t*>(s_cands_ws[dev].data_ptr());
        ws_meta = reinterpret_cast<uint32_t*>(s_meta_ws[dev].data_ptr());
    }

    if (use_prune) {
        launch_bf16_topk_topp_single(
            stream, out.data_ptr<int64_t>(), logits.data_ptr(), logits.stride(0),
            idx_ptr, temp_ptr, topk_ptr, topp_ptr, seeds_ptr, pos_ptr,
            B, V, mk, bc, ws_cands, ws_meta, max_cands_per_row,
            nullptr, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr,
            nullptr, nullptr);
    } else {
        launch_general_topk_topp_gumbel(
            stream, out.data_ptr<int64_t>(), logits.data_ptr(), logits.stride(0),
            idx_ptr, temp_ptr, topk_ptr, topp_ptr, seeds_ptr, pos_ptr,
            B, V, mk, is_bf16, bc, ws_cands, max_cands_per_row);
    }
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "fast_topk_topp_gumbel_sample CUDA error: ", cudaGetErrorString(err));
    return out;
}

torch::Tensor fast_topk_topp_gumbel_sample_mega(
    torch::Tensor logits,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor temperatures,
    torch::Tensor top_k_gpu,
    c10::optional<torch::Tensor> top_p_gpu,
    torch::Tensor seeds_gpu,
    torch::Tensor pos_gpu,
    int64_t max_k,
    int64_t force_bc,
    torch::Tensor out,
    torch::Tensor num_computed,
    torch::Tensor last_sampled,
    torch::Tensor all_token_ids,
    torch::Tensor total_len,
    torch::Tensor host_ring,
    torch::Tensor ring_cursor)
{
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.stride(1) == 1 &&
                logits.scalar_type() == torch::kBFloat16,
                "fast_topk_topp_gumbel_sample_mega requires 2D bf16 CUDA logits");
    TORCH_CHECK(max_k >= 1 && max_k <= 64, "max_k must be in [1, 64]");
    int32_t B = static_cast<int32_t>(logits.size(0));
    int32_t V = static_cast<int32_t>(logits.size(1));
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kInt64 &&
                out.is_contiguous() && out.numel() >= B);
    TORCH_CHECK(expanded_idx_mapping.is_cuda() &&
                expanded_idx_mapping.scalar_type() == torch::kInt32 &&
                expanded_idx_mapping.is_contiguous() &&
                expanded_idx_mapping.numel() >= B);
    TORCH_CHECK(pos_gpu.is_cuda() && pos_gpu.scalar_type() == torch::kInt64 &&
                pos_gpu.is_contiguous() && pos_gpu.numel() >= B);
    TORCH_CHECK(temperatures.is_contiguous() && top_k_gpu.is_contiguous() && seeds_gpu.is_contiguous());
    if (top_p_gpu.has_value()) {
        TORCH_CHECK(top_p_gpu->is_contiguous());
    }
    TORCH_CHECK(last_sampled.stride(0) == 1 && last_sampled.scalar_type() == torch::kInt64,
                "last_sampled must be contiguous int64");
    TORCH_CHECK(num_computed.scalar_type() == torch::kInt32 &&
                all_token_ids.scalar_type() == torch::kInt32 &&
                total_len.scalar_type() == torch::kInt32 &&
                host_ring.scalar_type() == torch::kInt64 &&
                ring_cursor.scalar_type() == torch::kInt32);
    if (B == 0 || V == 0) return out;

    int32_t mk = static_cast<int32_t>(std::min<int64_t>(max_k, V));
    (void)force_bc;
    int32_t bc = 8192;
    int32_t num_blks = (V + bc - 1) / bc;
    int32_t max_cands_per_row = num_blks * mk;
    int64_t need_u64 = static_cast<int64_t>(B) * max_cands_per_row;

    int dev = logits.device().index();
    if (dev < 0 || dev >= 16) dev = 0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap_st);

    uint64_t* ws_cands = nullptr;
    uint32_t* ws_meta = nullptr;
    uint32_t* mega_done = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_ws_mu);
        if (cap_st == cudaStreamCaptureStatusNone) {
            ensure_ws_unlocked(dev, logits.device(), need_u64, static_cast<int64_t>(B) * 4LL, B);
        } else {
            TORCH_CHECK(s_cands_ws[dev].defined() && s_cands_ws[dev].numel() >= need_u64 &&
                        s_meta_ws[dev].defined() && s_meta_ws[dev].numel() >= static_cast<int64_t>(B) * 4LL &&
                        s_mega_done_ws[dev].defined(),
                        "preallocate_sampler_workspace must be called before CUDA graph capture");
        }
        ws_cands = reinterpret_cast<uint64_t*>(s_cands_ws[dev].data_ptr());
        ws_meta = reinterpret_cast<uint32_t*>(s_meta_ws[dev].data_ptr());
        mega_done = reinterpret_cast<uint32_t*>(s_mega_done_ws[dev].data_ptr());
    }

    launch_bf16_topk_topp_single(
        stream, out.data_ptr<int64_t>(), logits.data_ptr(), logits.stride(0),
        expanded_idx_mapping.data_ptr<int32_t>(),
        temperatures.data_ptr<float>(),
        top_k_gpu.data_ptr<int32_t>(),
        top_p_gpu.has_value() ? top_p_gpu->data_ptr<float>() : nullptr,
        seeds_gpu.data_ptr<int64_t>(),
        pos_gpu.data_ptr<int64_t>(),
        B, V, mk, bc, ws_cands, ws_meta, max_cands_per_row,
        num_computed.data_ptr<int32_t>(),
        last_sampled.data_ptr<int64_t>(),
        all_token_ids.data_ptr<int32_t>(),
        all_token_ids.stride(0),
        total_len.data_ptr<int32_t>(),
        host_ring.data_ptr<int64_t>(),
        host_ring.stride(0),
        reinterpret_cast<uint32_t*>(ring_cursor.data_ptr()),
        mega_done,
        nullptr,
        nullptr);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "fast_topk_topp_gumbel_sample_mega CUDA error: ", cudaGetErrorString(err));
    return out;
}

torch::Tensor fast_topk_topp_gumbel_sample_prefill(
    torch::Tensor logits,
    torch::Tensor expanded_idx_mapping,
    torch::Tensor temperatures,
    torch::Tensor top_k_gpu,
    c10::optional<torch::Tensor> top_p_gpu,
    torch::Tensor seeds_gpu,
    torch::Tensor pos_gpu,
    int64_t max_k,
    int64_t force_bc,
    torch::Tensor out,
    torch::Tensor num_computed,
    torch::Tensor last_sampled,
    torch::Tensor all_token_ids,
    torch::Tensor total_len,
    c10::optional<torch::Tensor> host_ring_opt,
    c10::optional<torch::Tensor> ring_cursor_opt,
    torch::Tensor query_start_loc,
    c10::optional<torch::Tensor> prefill_len_opt)
{
    TORCH_CHECK(logits.is_cuda() && logits.dim() == 2 && logits.stride(1) == 1 &&
                logits.scalar_type() == torch::kBFloat16,
                "fast_topk_topp_gumbel_sample_prefill requires 2D bf16 CUDA logits");
    TORCH_CHECK(max_k >= 1 && max_k <= 64, "max_k must be in [1, 64]");
    int32_t B = static_cast<int32_t>(logits.size(0));
    int32_t V = static_cast<int32_t>(logits.size(1));
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kInt64 &&
                out.is_contiguous() && out.numel() >= B);
    TORCH_CHECK(expanded_idx_mapping.is_cuda() &&
                expanded_idx_mapping.scalar_type() == torch::kInt32 &&
                expanded_idx_mapping.is_contiguous() &&
                expanded_idx_mapping.numel() >= B);
    TORCH_CHECK(pos_gpu.is_cuda() && pos_gpu.scalar_type() == torch::kInt64 &&
                pos_gpu.is_contiguous() && pos_gpu.numel() >= B);
    TORCH_CHECK(temperatures.is_contiguous() && top_k_gpu.is_contiguous() && seeds_gpu.is_contiguous());
    if (top_p_gpu.has_value()) {
        TORCH_CHECK(top_p_gpu->is_contiguous());
    }
    TORCH_CHECK(last_sampled.stride(0) == 1 && last_sampled.scalar_type() == torch::kInt64);
    TORCH_CHECK(num_computed.scalar_type() == torch::kInt32 &&
                all_token_ids.scalar_type() == torch::kInt32 &&
                total_len.scalar_type() == torch::kInt32 &&
                query_start_loc.scalar_type() == torch::kInt32 &&
                query_start_loc.is_contiguous() && query_start_loc.numel() > B);
    int64_t* hr_ptr = nullptr;
    int64_t hr_stride = 0;
    uint32_t* rc_ptr = nullptr;
    if (host_ring_opt.has_value() && ring_cursor_opt.has_value()) {
        TORCH_CHECK(host_ring_opt->scalar_type() == torch::kInt64 &&
                    host_ring_opt->stride(0) >= B &&
                    ring_cursor_opt->scalar_type() == torch::kInt32);
        hr_ptr = host_ring_opt->data_ptr<int64_t>();
        hr_stride = host_ring_opt->stride(0);
        rc_ptr = reinterpret_cast<uint32_t*>(ring_cursor_opt->data_ptr());
    }
    const int32_t* pl_ptr = nullptr;
    if (prefill_len_opt.has_value()) {
        TORCH_CHECK(prefill_len_opt->scalar_type() == torch::kInt32);
        pl_ptr = prefill_len_opt->data_ptr<int32_t>();
    }
    if (B == 0 || V == 0) return out;
    int32_t mk = static_cast<int32_t>(std::min<int64_t>(max_k, V));
    (void)force_bc;
    int32_t bc = 8192;
    int32_t num_blks = (V + bc - 1) / bc;
    int32_t max_cands_per_row = num_blks * mk;
    int64_t need_u64 = static_cast<int64_t>(B) * max_cands_per_row;
    int dev = logits.device().index();
    if (dev < 0 || dev >= 16) dev = 0;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    uint64_t* ws_cands = nullptr;
    uint32_t* ws_meta = nullptr;
    uint32_t* mega_done = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_ws_mu);
        ensure_ws_unlocked(dev, logits.device(), need_u64, static_cast<int64_t>(B) * 4LL, B);
        ws_cands = reinterpret_cast<uint64_t*>(s_cands_ws[dev].data_ptr());
        ws_meta = reinterpret_cast<uint32_t*>(s_meta_ws[dev].data_ptr());
        mega_done = reinterpret_cast<uint32_t*>(s_mega_done_ws[dev].data_ptr());
    }
    launch_bf16_topk_topp_single(
        stream, out.data_ptr<int64_t>(), logits.data_ptr(), logits.stride(0),
        expanded_idx_mapping.data_ptr<int32_t>(),
        temperatures.data_ptr<float>(),
        top_k_gpu.data_ptr<int32_t>(),
        top_p_gpu.has_value() ? top_p_gpu->data_ptr<float>() : nullptr,
        seeds_gpu.data_ptr<int64_t>(),
        pos_gpu.data_ptr<int64_t>(),
        B, V, mk, bc, ws_cands, ws_meta, max_cands_per_row,
        num_computed.data_ptr<int32_t>(),
        last_sampled.data_ptr<int64_t>(),
        all_token_ids.data_ptr<int32_t>(),
        all_token_ids.stride(0),
        total_len.data_ptr<int32_t>(),
        hr_ptr, hr_stride, rc_ptr,
        hr_ptr ? mega_done : nullptr,
        query_start_loc.data_ptr<int32_t>(),
        pl_ptr);
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "fast_topk_topp_gumbel_sample_prefill CUDA error: ", cudaGetErrorString(err));
    return out;
}
"""

_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

struct alignas(16) bf16x8_t {
    __nv_bfloat16 v[8];
};

// Monotonic unsigned ordinal encodings (0 reserved strictly for empty/padding).
// NaN maps to -inf bucket (0x007f / 0x007fffff). -0.0 normalized to +0.0.
__device__ __forceinline__ uint16_t bf16_u16_to_ord16(uint16_t b) {
    uint32_t is_nan = ((b & 0x7fffu) > 0x7f80u);
    uint16_t bn = (b == 0x8000u) ? 0x0000u : b;
    uint16_t ord = (bn & 0x8000u) ? static_cast<uint16_t>(~bn) : static_cast<uint16_t>(bn ^ 0x8000u);
    return is_nan ? 0x007fu : ord;
}

__device__ __forceinline__ uint16_t bf16_to_ord16(__nv_bfloat16 x) {
    return bf16_u16_to_ord16(__bfloat16_as_ushort(x));
}

__device__ __forceinline__ float ord16_to_fp32(uint16_t o) {
    if (o == 0u) return -INFINITY;
    uint16_t b = (o & 0x8000u) ? static_cast<uint16_t>(o ^ 0x8000u) : static_cast<uint16_t>(~o);
    return __bfloat162float(__ushort_as_bfloat16(b));
}

__device__ __forceinline__ uint32_t fp32_to_ord32(float x) {
    uint32_t b = __float_as_uint(x);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0x007fffffu;
    if (b == 0x80000000u) b = 0x00000000u;
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ float ord32_to_fp32(uint32_t o) {
    if (o == 0u) return -INFINITY;
    uint32_t b = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(b);
}

__device__ __forceinline__ uint64_t pack_key64_u32(uint32_t ord32, uint32_t col) {
    return (static_cast<uint64_t>(ord32) << 32) | static_cast<uint64_t>(0xffffffffu ^ col);
}

// Exact match to vllm/v1/worker/gpu/sample/gumbel.py (murmur3_uniform32 + _log1p_neg_stable).
__device__ __forceinline__ uint32_t _rotl32(uint32_t v, int s) {
    return (v << s) | (v >> (32 - s));
}
__device__ __forceinline__ uint32_t _mm3_mix(uint32_t h, uint32_t k) {
    k *= 0xCC9E2D51u;
    k = _rotl32(k, 15);
    k *= 0x1B873593u;
    h ^= k;
    h = _rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}
__device__ __forceinline__ float vllm_gumbel_noise_fp32(int64_t seed, int64_t pos, uint32_t tok) {
    uint32_t h = 0u;
    h = _mm3_mix(h, static_cast<uint32_t>(seed));
    h = _mm3_mix(h, static_cast<uint32_t>(static_cast<uint64_t>(seed) >> 32));
    h = _mm3_mix(h, static_cast<uint32_t>(pos));
    h = _mm3_mix(h, tok);
    h ^= 16u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    uint32_t hi16 = h >> 16;
    uint32_t lo16 = h & 0xFFFFu;
    float u = static_cast<float>(hi16) * 1.52587890625e-05f
            + (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
    float log1m;
    if (u < 0.25f) {
        float p = 1.0f / 8.0f;
        p = 1.0f / 7.0f + u * p;
        p = 1.0f / 6.0f + u * p;
        p = 1.0f / 5.0f + u * p;
        p = 1.0f / 4.0f + u * p;
        p = 1.0f / 3.0f + u * p;
        p = 1.0f / 2.0f + u * p;
        p = 1.0f + u * p;
        log1m = -u * p;
    } else {
        log1m = logf(fmaxf(1.0f - u, 5.960464477539063e-08f));
    }
    return -logf(-log1m);
}

__device__ __forceinline__ uint32_t _shfl_xor(uint32_t v, int mask) {
    return __shfl_xor_sync(0xffffffffu, v, mask);
}
__device__ __forceinline__ uint64_t _shfl_xor(uint64_t v, int mask) {
    uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v), mask);
    uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), mask);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

// L2-coherent read (bypasses SM-local L1 for cross-CTA communication inside a single kernel).
__device__ __forceinline__ uint64_t _ld_cg_u64(const uint64_t* ptr) {
    uint64_t val;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}
__device__ __forceinline__ uint32_t _ld_cg_u32(const uint32_t* ptr) {
    uint32_t val;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
    return val;
}
__device__ __forceinline__ void _st_cg_u64(uint64_t* ptr, uint64_t val) {
    asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
}
__device__ __forceinline__ void _st_rel_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}
__device__ __forceinline__ uint32_t _atom_acq_rel_add(uint32_t* ptr, uint32_t val) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(prev) : "l"(ptr), "r"(val) : "memory");
    return prev;
}
__device__ __forceinline__ void _fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
}

// ============================================================================
// Hopper sm_90a Programmatic Dependent Launch (PDL) helpers (SASS-verified)
// Uses non-.nc ld.global.cs + register dependency into griddepcontrol.wait so
// CUDA 12.8 ptxas pins independent prefetches BEFORE ACQBULK and coherent
// dependent loads AFTER ACQBULK (zero reordering hazard).
// ============================================================================
__device__ __forceinline__ void _sm90_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void _sm90_pdl_wait_pin(uint32_t dep) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("{\n.reg .u32 %%p;\nmov.u32 %%p, %0;\ngriddepcontrol.wait;\n}\n"
                 :: "r"(dep) : "memory");
#else
    (void)dep;
#endif
}
__device__ __forceinline__ void _sm90_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
__device__ __forceinline__ int32_t _ld_pre_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.ca.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float _ld_pre_f32(const float* p) {
    float v;
    asm volatile("ld.global.ca.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ int64_t _ld_pre_i64(const int64_t* p) {
    int64_t v;
    asm volatile("ld.global.ca.s64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ int32_t _ld_dep_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void _write_mega_post_update(
    int b, int B, int32_t req_idx, int64_t final_tok,
    int32_t* __restrict__ num_computed,
    int64_t* __restrict__ last_sampled,
    int32_t* __restrict__ all_token_ids,
    int64_t all_token_stride,
    int32_t* __restrict__ total_len,
    int64_t* __restrict__ host_ring,
    int64_t host_ring_stride,
    uint32_t* __restrict__ ring_cursor,
    uint32_t* __restrict__ done_rows_ws,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ prefill_len)
{
    const uint32_t rslot = (host_ring != nullptr) ? _ld_cg_u32(ring_cursor) : 0u;
    if (req_idx >= 0) {
        const int32_t nc = _ld_dep_i32(num_computed + req_idx);
        const int32_t qlen = (query_start_loc != nullptr)
            ? (_ld_dep_i32(query_start_loc + b + 1) - _ld_dep_i32(query_start_loc + b))
            : 1;
        const int32_t new_nc = nc + qlen;
        num_computed[req_idx] = new_nc;
        const bool do_sample = (prefill_len == nullptr) ||
                               (new_nc >= _ld_dep_i32(prefill_len + req_idx));
        if (do_sample) {
            const int32_t tl = _ld_dep_i32(total_len + req_idx);
            last_sampled[req_idx] = final_tok;
            total_len[req_idx] = tl + 1;
            all_token_ids[static_cast<int64_t>(req_idx) * all_token_stride + tl] =
                static_cast<int32_t>(final_tok);
        }
        if (host_ring != nullptr) {
            host_ring[static_cast<int64_t>(rslot & 15u) * host_ring_stride + b] = final_tok;
        }
    }
    if (host_ring != nullptr) {
        if (B == 1) {
            _st_rel_u32(ring_cursor, rslot + 1u);
        } else if (_atom_acq_rel_add(done_rows_ws, 1u) == static_cast<uint32_t>(B - 1)) {
            _st_rel_u32(done_rows_ws, 0u);
            _st_rel_u32(ring_cursor, rslot + 1u);
        }
    }
}
__device__ __forceinline__ uint4 _ld_dep_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint16_t _ld_dep_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.u16 %0, [%1];\n" : "=h"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float4 _ld_dep_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float _ld_dep_f32(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ int64_t _ld_dep_i64(const int64_t* p) {
    int64_t v;
    asm volatile("ld.global.s64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
    return v;
}

template <typename KernelFn, typename... Args>
static inline void _launch_pdl(
    cudaStream_t stream, dim3 grid, dim3 block, size_t smem,
    KernelFn fn, Args... args)
{
#if CUDART_VERSION >= 12000
    static int s_use_pdl = -1;
    if (s_use_pdl < 0) {
        int dev = 0, maj = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        const char* env = getenv("VLLM_GEMMA4_SM90_PDL");
        bool allow = (env == nullptr || env[0] != '0');
        s_use_pdl = (maj >= 9 && allow) ? 1 : 0;
    }
    if (s_use_pdl) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, fn, args...);
        return;
    }
#endif
    fn<<<grid, block, smem, stream>>>(args...);
}


// ============================================================================
// 1. Single-kernel last-CTA vectorized greedy argmax (bf16 & fp32) + optional Mega post-update
// ============================================================================
template <bool IS_BF16, int BLOCK_COLS>
__global__ __launch_bounds__(256)
void _greedy_argmax_fused_kernel(
    int64_t* __restrict__ out,
    const void* __restrict__ logits,
    int64_t row_stride,
    int32_t B,
    int32_t V,
    uint64_t* __restrict__ part_keys,
    uint32_t* __restrict__ done_cnt,
    const int32_t* __restrict__ idx_map,
    int32_t* __restrict__ num_computed,
    int64_t* __restrict__ last_sampled,
    int32_t* __restrict__ all_token_ids,
    int64_t all_token_stride,
    int32_t* __restrict__ total_len,
    int64_t* __restrict__ host_ring,
    int64_t host_ring_stride,
    uint32_t* __restrict__ ring_cursor,
    uint32_t* __restrict__ done_rows_ws,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ prefill_len)
{
    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int num_parts = gridDim.x;
    const int tid = threadIdx.x;
    if (tid == 0) _sm90_pdl_launch_dependents();
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int base_col = blk * BLOCK_COLS;
    const int32_t req_idx = (idx_map != nullptr) ? _ld_pre_i32(idx_map + b) : 0;

    uint64_t best_k = 0ull;
    if constexpr (IS_BF16) {
        const __nv_bfloat16* row = reinterpret_cast<const __nv_bfloat16*>(logits) +
                                   static_cast<int64_t>(b) * row_stride;
        constexpr int ITEMS = BLOCK_COLS / 256;
        constexpr int VECS = ITEMS / 8;
        const bool aligned = ((reinterpret_cast<uintptr_t>(row + base_col) & 15u) == 0u) &&
                             (base_col + BLOCK_COLS <= V);
        _sm90_pdl_wait_pin(static_cast<uint32_t>(req_idx));
        if (idx_map != nullptr && req_idx < 0) {
            if (blk == 0 && tid == 0) {
                out[b] = 0;
                if (num_computed != nullptr) {
                    _write_mega_post_update(
                        b, B, req_idx, 0, num_computed, last_sampled,
                        all_token_ids, all_token_stride, total_len,
                        host_ring, host_ring_stride, ring_cursor, done_rows_ws,
                query_start_loc, prefill_len);
                }
            }
            return;
        }
        uint32_t best32 = 0u;
        if (aligned) {
            const uint4* vptr = reinterpret_cast<const uint4*>(row + base_col);
            uint4 raws[VECS];
            #pragma unroll
            for (int u = 0; u < VECS; ++u) {
                raws[u] = _ld_dep_u4(vptr + u * 256 + tid);
            }
            #pragma unroll
            for (int u = 0; u < VECS; ++u) {
                const uint32_t rel0 = static_cast<uint32_t>((u * 256 + tid) * 8);
                uint32_t ws[4] = {raws[u].x, raws[u].y, raws[u].z, raws[u].w};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t o0 = bf16_u16_to_ord16(static_cast<uint16_t>(ws[q] & 0xffffu));
                    uint32_t o1 = bf16_u16_to_ord16(static_cast<uint16_t>(ws[q] >> 16));
                    uint32_t k0 = (o0 << 16) | (0xffffu ^ (rel0 + static_cast<uint32_t>(q * 2)));
                    uint32_t k1 = (o1 << 16) | (0xffffu ^ (rel0 + static_cast<uint32_t>(q * 2 + 1)));
                    if (k0 > best32) best32 = k0;
                    if (k1 > best32) best32 = k1;
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                int rel = i * 256 + tid;
                int col = base_col + rel;
                if (col < V) {
                    uint32_t o = bf16_u16_to_ord16(_ld_dep_u16(reinterpret_cast<const uint16_t*>(row + col)));
                    uint32_t k = (o << 16) | (0xffffu ^ static_cast<uint32_t>(rel));
                    if (k > best32) best32 = k;
                }
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            uint32_t o = __shfl_xor_sync(0xffffffffu, best32, mask);
            if (o > best32) best32 = o;
        }
        __shared__ uint32_t s_warp[8];
        if (lane == 0) s_warp[wid] = best32;
        __syncthreads();
        if (tid == 0) {
            uint32_t mx = s_warp[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_warp[w] > mx) mx = s_warp[w];
            }
            if (mx != 0u) {
                uint32_t o16 = mx >> 16;
                uint32_t rel = (mx & 0xffffu) ^ 0xffffu;
                best_k = (static_cast<uint64_t>(o16) << 32) |
                         static_cast<uint64_t>(0xffffffffu ^ static_cast<uint32_t>(base_col + rel));
            }
        }
    } else {
        const float* row = reinterpret_cast<const float*>(logits) +
                           static_cast<int64_t>(b) * row_stride;
        constexpr int ITEMS = BLOCK_COLS / 256;
        constexpr int VECS = ITEMS / 4;
        const bool aligned = ((reinterpret_cast<uintptr_t>(row + base_col) & 15u) == 0u) &&
                             (base_col + BLOCK_COLS <= V);
        _sm90_pdl_wait_pin(static_cast<uint32_t>(req_idx));
        if (idx_map != nullptr && req_idx < 0) {
            if (blk == 0 && tid == 0) {
                out[b] = 0;
                if (num_computed != nullptr) {
                    _write_mega_post_update(
                        b, B, req_idx, 0, num_computed, last_sampled,
                        all_token_ids, all_token_stride, total_len,
                        host_ring, host_ring_stride, ring_cursor, done_rows_ws,
                query_start_loc, prefill_len);
                }
            }
            return;
        }
        uint64_t bk = 0ull;
        if (aligned) {
            const float4* vptr = reinterpret_cast<const float4*>(row + base_col);
            #pragma unroll 2
            for (int u = 0; u < VECS; ++u) {
                const int vidx = u * 256 + tid;
                float4 fv = _ld_dep_f4(vptr + vidx);
                const uint32_t c0 = static_cast<uint32_t>(base_col + vidx * 4);
                uint64_t k0 = pack_key64_u32(fp32_to_ord32(fv.x), c0);
                uint64_t k1 = pack_key64_u32(fp32_to_ord32(fv.y), c0 + 1u);
                uint64_t k2 = pack_key64_u32(fp32_to_ord32(fv.z), c0 + 2u);
                uint64_t k3 = pack_key64_u32(fp32_to_ord32(fv.w), c0 + 3u);
                if (k0 > bk) bk = k0;
                if (k1 > bk) bk = k1;
                if (k2 > bk) bk = k2;
                if (k3 > bk) bk = k3;
            }
        } else {
            #pragma unroll 2
            for (int i = 0; i < ITEMS; ++i) {
                int col = base_col + i * 256 + tid;
                if (col < V) {
                    uint64_t k = pack_key64_u32(fp32_to_ord32(_ld_dep_f32(row + col)),
                                                static_cast<uint32_t>(col));
                    if (k > bk) bk = k;
                }
            }
        }
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            uint64_t o = _shfl_xor(bk, mask);
            if (o > bk) bk = o;
        }
        __shared__ uint64_t s_warp64[8];
        if (lane == 0) s_warp64[wid] = bk;
        __syncthreads();
        if (tid == 0) {
            uint64_t mx = s_warp64[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_warp64[w] > mx) mx = s_warp64[w];
            }
            best_k = mx;
        }
    }

    if (num_parts == 1) {
        if (tid == 0) {
            const int64_t final_tok = static_cast<int64_t>(0xffffffffu ^ static_cast<uint32_t>(best_k));
            out[b] = final_tok;
            if (num_computed != nullptr) {
                _write_mega_post_update(
                    b, B, req_idx, final_tok, num_computed, last_sampled,
                    all_token_ids, all_token_stride, total_len,
                    host_ring, host_ring_stride, ring_cursor, done_rows_ws,
                    query_start_loc, prefill_len);
            }
        }
        return;
    }

    __shared__ uint32_t s_is_last;
    if (tid == 0) {
        _st_cg_u64(part_keys + static_cast<int64_t>(b) * num_parts + blk, best_k);
        uint32_t prev = _atom_acq_rel_add(done_cnt + b, 1u);
        s_is_last = (prev == static_cast<uint32_t>(num_parts - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    const uint64_t* row_p = part_keys + static_cast<int64_t>(b) * num_parts;
    uint64_t my_k = 0ull;
    for (int i = tid; i < num_parts; i += 256) {
        uint64_t v = _ld_cg_u64(row_p + i);
        if (v > my_k) my_k = v;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        uint64_t o = _shfl_xor(my_k, mask);
        if (o > my_k) my_k = o;
    }
    __shared__ uint64_t s_fin[8];
    if (lane == 0) s_fin[wid] = my_k;
    __syncthreads();
    if (tid == 0) {
        uint64_t mx = s_fin[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_fin[w] > mx) mx = s_fin[w];
        }
        const int64_t final_tok = static_cast<int64_t>(0xffffffffu ^ static_cast<uint32_t>(mx));
        out[b] = final_tok;
        done_cnt[b] = 0u;
        if (num_computed != nullptr) {
            _write_mega_post_update(
                b, B, req_idx, final_tok, num_computed, last_sampled,
                all_token_ids, all_token_stride, total_len,
                host_ring, host_ring_stride, ring_cursor, done_rows_ws,
                query_start_loc, prefill_len);
        }
    }
}

void launch_fast_greedy_argmax(
    cudaStream_t stream, int64_t* out_ptr, const void* logits_ptr,
    int64_t row_stride, int32_t B, int32_t V, bool is_bf16,
    uint64_t* ws_keys, uint32_t* ws_done,
    const int32_t* idx_map_ptr,
    int32_t* num_computed, int64_t* last_sampled, int32_t* all_token_ids,
    int64_t all_token_stride, int32_t* total_len, int64_t* host_ring,
    int64_t host_ring_stride, uint32_t* ring_cursor, uint32_t* done_rows_ws,
    const int32_t* query_start_loc, const int32_t* prefill_len)
{
    if (is_bf16) {
        dim3 g((V + 8191) / 8192, B);
        _launch_pdl(stream, g, dim3(256), 0,
            _greedy_argmax_fused_kernel<true, 8192>,
            out_ptr, logits_ptr, row_stride, B, V, ws_keys, ws_done,
            idx_map_ptr, num_computed, last_sampled, all_token_ids, all_token_stride,
            total_len, host_ring, host_ring_stride, ring_cursor, done_rows_ws,
            query_start_loc, prefill_len);
    } else {
        dim3 g((V + 8191) / 8192, B);
        _launch_pdl(stream, g, dim3(256), 0,
            _greedy_argmax_fused_kernel<false, 8192>,
            out_ptr, logits_ptr, row_stride, B, V, ws_keys, ws_done,
            idx_map_ptr, num_computed, last_sampled, all_token_ids, all_token_stride,
            total_len, host_ring, host_ring_stride, ring_cursor, done_rows_ws,
            query_start_loc, prefill_len);
    }
}

// ============================================================================
// 2. Descending bitonic sort (sort_n power of 2 <= 256, 256 threads)
// ============================================================================
// Double-buffered ping-pong bitonic sort (requires s_buf size >= 512).
// Cuts __syncthreads() barriers in half vs single-buffered bitonic sort.
template <typename T>
__device__ __forceinline__ T _bitonic_desc_le256(T val, int sort_n, T* s_buf) {
    const int tid = threadIdx.x;
    if (tid < sort_n) {
        #pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            bool dir_desc = ((tid & size) == 0);
            #pragma unroll
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                T o = _shfl_xor(val, stride);
                bool want_min = (((tid & stride) != 0) == dir_desc);
                val = want_min ? ((o < val) ? o : val) : ((o > val) ? o : val);
            }
        }
    }
    int sb = 0;
    for (int size = 64; size <= sort_n; size <<= 1) {
        bool dir_desc = ((tid & size) == 0);
        for (int stride = size >> 1; stride >= 32; stride >>= 1) {
            T* cur = s_buf + (sb << 8);
            if (tid < sort_n) cur[tid] = val;
            __syncthreads();
            if (tid < sort_n) {
                T o = cur[tid ^ stride];
                bool want_min = (((tid & stride) != 0) == dir_desc);
                val = want_min ? ((o < val) ? o : val) : ((o > val) ? o : val);
            }
            sb ^= 1;
        }
        if (tid < sort_n) {
            #pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) {
                T o = _shfl_xor(val, stride);
                bool want_min = (((tid & stride) != 0) == dir_desc);
                val = want_min ? ((o < val) ? o : val) : ((o > val) ? o : val);
            }
        }
    }
    if (sort_n >= 64) __syncthreads();
    return val;
}

// Exact Top-64 Descending Bitonic Tree (5 barriers for 256, 3 for 128, 1 for 64, 0 for 32;
// no tail barrier — caller synchronizes before reusing s_buf).
template <typename T>
__device__ __forceinline__ T _warp_bitonic_merge(T val, bool dir_desc) {
    const int tid = threadIdx.x;
    #pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) {
        T o = _shfl_xor(val, stride);
        bool want_min = (((tid & stride) != 0) == dir_desc);
        val = want_min ? ((o < val) ? o : val) : ((o > val) ? o : val);
    }
    return val;
}

template <typename T>
__device__ __forceinline__ T _bitonic_top64_desc(T val, int sort_n, T* s_buf) {
    const int tid = threadIdx.x;
    if (tid < sort_n) {
        #pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            bool dir_desc = ((tid & size) == 0);
            #pragma unroll
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                T o = _shfl_xor(val, stride);
                bool want_min = (((tid & stride) != 0) == dir_desc);
                val = want_min ? ((o < val) ? o : val) : ((o > val) ? o : val);
            }
        }
    }
    if (sort_n <= 32) return val;

    T* b0 = s_buf;
    T* b1 = s_buf + 256;
    if (tid < sort_n) b0[tid] = val;
    __syncthreads();
    if (tid < sort_n) {
        bool dir_desc = ((tid & 64) == 0);
        T o = b0[tid ^ 32];
        bool want_min = (((tid & 32) != 0) == dir_desc);
        val = want_min ? ((o < val) ? o : val) : ((o > val) ? o : val);
        val = _warp_bitonic_merge(val, dir_desc);
    }
    if (sort_n <= 64) return val;

    if (tid < sort_n) b1[tid] = val;
    __syncthreads();
    const bool active_pair = (tid < 64) || (sort_n == 256 && tid >= 128 && tid < 192);
    if (active_pair) {
        T o = b1[tid + 64];
        if (o > val) val = o;
        b0[tid] = val;
    }
    __syncthreads();
    if (active_pair) {
        bool dir_desc = (tid < 64);
        T o = b0[tid ^ 32];
        bool want_min = (((tid & 32) != 0) == dir_desc);
        val = want_min ? ((o < val) ? o : val) : ((o > val) ? o : val);
        val = _warp_bitonic_merge(val, dir_desc);
    }
    if (sort_n <= 128) return val;

    if (active_pair) b1[tid] = val;
    __syncthreads();
    if (tid < 64) {
        T o = b1[tid + 128];
        if (o > val) val = o;
        b0[tid] = val;
    }
    __syncthreads();
    if (tid < 64) {
        T o = b0[tid ^ 32];
        bool want_min = ((tid & 32) != 0);
        val = want_min ? ((o < val) ? o : val) : ((o > val) ? o : val);
        val = _warp_bitonic_merge(val, true);
    }
    return val;
}

// Fast 1-pass tmax-pruned + streaming exact fallback top-K (K <= 64, any n).
// Requires s_scratch[512] and s_stage[512]. USE_CG=true reads global memory bypassing L1.
template <typename T, bool USE_CG>
__device__ __forceinline__ void _exact_topk_desc_stream_k64(
    const T* src, int n, int K,
    T* s_top, T* s_scratch, T* s_stage, uint32_t* s_stage_cnt)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    auto load_at = [&](int idx) -> T {
        if constexpr (USE_CG) {
            return _ld_cg_u64(reinterpret_cast<const uint64_t*>(src) + idx);
        } else {
            return src[idx];
        }
    };
    T small_v = static_cast<T>(0);
    int small_sn = 256;
    bool run_small = false;
    if (n <= 256) {
        small_sn = (n <= 32) ? 32 : ((n <= 64) ? 64 : ((n <= 128) ? 128 : 256));
        if (small_sn < K) small_sn = (K <= 32) ? 32 : 64;
        small_v = (tid < n) ? load_at(tid) : static_cast<T>(0);
        run_small = true;
    } else
    // Fast parallel tmax-prune for the common case 256 < n <= 2048 (<= 8 items/thread).
    // Guarded with tid < 256 so 512-thread wide-block kernels can call this helper directly.
    if (n <= 2048) {
        T reg[8];
        T tmax = static_cast<T>(0);
        if (tid < 256) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int p = i * 256 + tid;
                T v = (p < n) ? load_at(p) : static_cast<T>(0);
                reg[i] = v;
                if (v > tmax) tmax = v;
            }
        }
        T st = _bitonic_top64_desc<T>(tmax, 256, s_scratch);
        if (tid == K - 1) s_top[0] = st;
        if (tid == 0) *s_stage_cnt = 0u;
        __syncthreads();
        T th = s_top[0];
        if (th > static_cast<T>(0)) {
            if (tid < 256) {
                int my_c = 0;
                if (tmax >= th) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (reg[i] >= th) ++my_c;
                    }
                }
                int exc = my_c;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int y = __shfl_up_sync(0xffffffffu, exc, off);
                    if (lane >= off) exc += y;
                }
                int wtot = __shfl_sync(0xffffffffu, exc, 31);
                if (wtot > 0) {
                    int wbase = 0;
                    if (lane == 31) wbase = static_cast<int>(atomicAdd(s_stage_cnt, static_cast<uint32_t>(wtot)));
                    wbase = __shfl_sync(0xffffffffu, wbase, 31);
                    if (my_c > 0) {
                        int wp = wbase + (exc - my_c);
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            T rv = reg[i];
                            if (rv >= th && wp < 512) s_stage[wp++] = rv;
                        }
                    }
                }
            }
            __syncthreads();
            int g = static_cast<int>(*s_stage_cnt);
            if (g <= 256) {
                small_sn = (g <= 64) ? 64 : ((g <= 128) ? 128 : 256);
                small_v = (tid < g) ? s_stage[tid] : static_cast<T>(0);
                run_small = true;
            }
        }
    }
    if (run_small) {
        small_v = _bitonic_top64_desc<T>(small_v, small_sn, s_scratch);
        if (tid < K) s_top[tid] = small_v;
        __syncthreads();
        return;
    }
    {
        T v = (tid < 256) ? load_at(tid) : static_cast<T>(0);
        v = _bitonic_top64_desc<T>(v, 256, s_scratch);
        if (tid < K) s_top[tid] = v;
        __syncthreads();
    }
    T thresh = s_top[K - 1];
    if (tid == 0) *s_stage_cnt = 0u;
    __syncthreads();

    const int room = 256 - K; // >= 192 since K <= 64
    for (int pos = 256; pos < n; pos += 256) {
        int take = n - pos;
        if (take > 256) take = 256;
        if (tid < 256) {
            T v = (tid < take) ? load_at(pos + tid) : static_cast<T>(0);
            bool keep = (tid < take) && (v > thresh);
            uint32_t mask = __ballot_sync(0xffffffffu, keep);
            if (mask != 0u) {
                int wtot = __popc(mask);
                int wbase = 0;
                if (lane == 0) wbase = static_cast<int>(atomicAdd(s_stage_cnt, static_cast<uint32_t>(wtot)));
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                if (keep) {
                    int rank = __popc(mask & ((1u << lane) - 1u));
                    s_stage[wbase + rank] = v;
                }
            }
        }
        __syncthreads();
        int cur = static_cast<int>(*s_stage_cnt);
        bool is_last_chunk = (pos + 256 >= n);
        if (cur >= room || (is_last_chunk && cur > 0)) {
            int done = 0;
            while (done < cur) {
                int chunk = cur - done;
                if (chunk > room) chunk = room;
                T mv = (tid < K) ? s_top[tid]
                                 : ((tid < K + chunk) ? s_stage[done + (tid - K)] : static_cast<T>(0));
                mv = _bitonic_top64_desc<T>(mv, 256, s_scratch);
                if (tid < K) s_top[tid] = mv;
                __syncthreads();
                done += chunk;
            }
            thresh = s_top[K - 1];
            if (tid == 0) *s_stage_cnt = 0u;
            __syncthreads();
        } else {
            __syncthreads();
        }
    }
}

// ============================================================================
// Shared top-p + vLLM murmur3 Gumbel-max selector over sorted s_top[0..K-1]
// ============================================================================
template <bool KEYS_ARE_ORD16>
__device__ __forceinline__ void _topp_gumbel_argmax_finish(
    int64_t* __restrict__ sampled_out,
    const uint64_t* s_top,
    int b, int K, float temp, float p_thresh, int64_t seed, int64_t pos,
    float* s_excl_buf)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool do_scale = (temp > 0.0f && temp != 1.0f);

    float val_i = -INFINITY;
    int32_t tok_i = 0x7fffffff;
    if (tid < K) {
        uint64_t kv = s_top[tid];
        if (kv != 0ull) {
            tok_i = static_cast<int32_t>(0xffffffffu ^ static_cast<uint32_t>(kv));
            uint32_t hi = static_cast<uint32_t>(kv >> 32);
            val_i = KEYS_ARE_ORD16 ? ord16_to_fp32(static_cast<uint16_t>(hi))
                                   : ord32_to_fp32(hi);
            if (do_scale) val_i = val_i / temp;
        }
    }

    if (K == 1) {
        if (tid == 0) sampled_out[b] = static_cast<int64_t>(tok_i == 0x7fffffff ? 0 : tok_i);
        return;
    }

    bool keep = (tid == 0) || (tid < K && tok_i != 0x7fffffff && val_i > -INFINITY);
    if (p_thresh < 1.0f) {
        float max_v = -INFINITY;
        uint64_t kv0 = s_top[0];
        if (kv0 != 0ull) {
            uint32_t hi0 = static_cast<uint32_t>(kv0 >> 32);
            max_v = KEYS_ARE_ORD16 ? ord16_to_fp32(static_cast<uint16_t>(hi0))
                                   : ord32_to_fp32(hi0);
            if (do_scale) max_v = max_v / temp;
        }
        float p_val = 0.0f;
        if (tid < K && tok_i != 0x7fffffff) {
            if (isfinite(max_v) && val_i > -INFINITY) {
                p_val = expf(val_i - max_v);
            } else if (val_i == max_v && val_i > -INFINITY) {
                p_val = 1.0f;
            }
        }
        __shared__ float s_wsum[8];
        float ps = p_val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xffffffffu, ps, off);
            if (lane >= off) ps += up;
        }
        if (lane == 31) s_wsum[wid] = ps;
        __syncthreads();
        float wbase = 0.0f;
        for (int w = 0; w < wid; ++w) wbase += s_wsum[w];
        s_excl_buf[tid] = wbase + ps;
        __syncthreads();
        float z_topk = s_excl_buf[K - 1];
        float excl_cum = (tid == 0) ? 0.0f : s_excl_buf[tid - 1];
        keep = (tid == 0) || (tid < K && tok_i != 0x7fffffff && val_i > -INFINITY &&
                              (excl_cum < p_thresh * z_topk));
    }

    float noisy = -INFINITY;
    if (keep && tok_i != 0x7fffffff) {
        if (isfinite(val_i)) {
            noisy = val_i + vllm_gumbel_noise_fp32(seed, pos, static_cast<uint32_t>(tok_i));
        } else if (val_i > 0.0f) {
            noisy = INFINITY; // +inf logit beats finite logits deterministically (tie to min tok)
        } else if (tid == 0) {
            noisy = -3.4e38f; // entire row is -inf/NaN -> pick tok 0
        }
    }

    const int active_warps = (K + 31) >> 5;
    __shared__ float s_bv[8];
    __shared__ int32_t s_bt[8];
    float bv = noisy;
    int32_t bt = tok_i;
    if (wid < active_warps) {
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
            int32_t ot = __shfl_xor_sync(0xffffffffu, bt, mask);
            if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
        }
        if (lane == 0) { s_bv[wid] = bv; s_bt[wid] = bt; }
    }
    __syncthreads();
    if (tid == 0) {
        float best_v = s_bv[0];
        int32_t best_t = s_bt[0];
        for (int w = 1; w < active_warps; ++w) {
            float ov = s_bv[w];
            int32_t ot = s_bt[w];
            if (ov > best_v || (ov == best_v && ot < best_t)) { best_v = ov; best_t = ot; }
        }
        sampled_out[b] = static_cast<int64_t>(best_t == 0x7fffffff ? 0 : best_t);
    }
}

// 1-barrier K <= 64 top-p + Gumbel-max finish + optional fused Mega-Decode post-update.
__device__ __forceinline__ void _finish_k64_mega(
    int64_t* __restrict__ sampled_out,
    const uint64_t* s_top,
    int b, int B, int32_t req_idx, int K, float temp, float p_thresh, int64_t seed, int64_t pos,
    int32_t* __restrict__ num_computed,
    int64_t* __restrict__ last_sampled,
    int32_t* __restrict__ all_token_ids,
    int64_t all_token_stride,
    int32_t* __restrict__ total_len,
    int64_t* __restrict__ host_ring,
    int64_t host_ring_stride,
    uint32_t* __restrict__ ring_cursor,
    uint32_t* __restrict__ done_rows_ws,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ prefill_len)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool do_scale = (temp > 0.0f && temp != 1.0f);
    float val_i = -INFINITY;
    int32_t tok_i = 0x7fffffff;
    if (tid < K) {
        uint64_t kv = s_top[tid];
        if (kv != 0ull) {
            tok_i = static_cast<int32_t>(0xffffffffu ^ static_cast<uint32_t>(kv));
            val_i = ord16_to_fp32(static_cast<uint16_t>(kv >> 32));
            if (do_scale) val_i = val_i / temp;
        }
    }
    int64_t final_tok = 0;
    if (K == 1) {
        if (tid == 0) final_tok = static_cast<int64_t>(tok_i == 0x7fffffff ? 0 : tok_i);
    } else {
        bool keep = (tid == 0) || (tid < K && tok_i != 0x7fffffff && val_i > -INFINITY);
        if (p_thresh < 1.0f) {
            float max_v = -INFINITY;
            uint64_t kv0 = s_top[0];
            if (kv0 != 0ull) {
                max_v = ord16_to_fp32(static_cast<uint16_t>(kv0 >> 32));
                if (do_scale) max_v = max_v / temp;
            }
            float p_val = 0.0f;
            if (tid < K && tok_i != 0x7fffffff) {
                if (isfinite(max_v) && val_i > -INFINITY) p_val = expf(val_i - max_v);
                else if (val_i == max_v && val_i > -INFINITY) p_val = 1.0f;
            }
            __shared__ float s_fwsum[2];
            float fps = p_val;
            if (wid < 2) {
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    float up = __shfl_up_sync(0xffffffffu, fps, off);
                    if (lane >= off) fps += up;
                }
                if (lane == 31) s_fwsum[wid] = fps;
            }
            __syncthreads();
            if (wid < 2) {
                float fwbase = (wid == 1) ? s_fwsum[0] : 0.0f;
                float z_topk = s_fwsum[0] + ((K > 32) ? s_fwsum[1] : 0.0f);
                float prev = __shfl_up_sync(0xffffffffu, fps, 1);
                float excl_cum = (lane == 0) ? fwbase : (fwbase + prev);
                keep = (tid == 0) || (tid < K && tok_i != 0x7fffffff && val_i > -INFINITY &&
                                      (excl_cum < p_thresh * z_topk));
            }
        }
        float noisy = -INFINITY;
        if (keep && tok_i != 0x7fffffff) {
            if (isfinite(val_i)) {
                noisy = val_i + vllm_gumbel_noise_fp32(seed, pos, static_cast<uint32_t>(tok_i));
            } else if (val_i > 0.0f) {
                noisy = INFINITY;
            } else if (tid == 0) {
                noisy = -3.4e38f;
            }
        }
        __shared__ float s_bv[2];
        __shared__ int32_t s_bt[2];
        const int active_warps = (K + 31) >> 5;
        if (wid < active_warps) {
            float bv = noisy;
            int32_t bt = tok_i;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, mask);
                int32_t ot = __shfl_xor_sync(0xffffffffu, bt, mask);
                if (ov > bv || (ov == bv && ot < bt)) { bv = ov; bt = ot; }
            }
            if (lane == 0) { s_bv[wid] = bv; s_bt[wid] = bt; }
        }
        __syncthreads();
        if (tid == 0) {
            float best_v = s_bv[0];
            int32_t best_t = s_bt[0];
            if (active_warps > 1) {
                float ov = s_bv[1];
                int32_t ot = s_bt[1];
                if (ov > best_v || (ov == best_v && ot < best_t)) { best_v = ov; best_t = ot; }
            }
            final_tok = static_cast<int64_t>(best_t == 0x7fffffff ? 0 : best_t);
        }
    }
    if (tid == 0) {
        sampled_out[b] = final_tok;
        if (num_computed != nullptr) {
            _write_mega_post_update(
                b, B, req_idx, final_tok, num_computed, last_sampled,
                all_token_ids, all_token_stride, total_len,
                host_ring, host_ring_stride, ring_cursor, done_rows_ws,
                query_start_loc, prefill_len);
        }
    }
}

// ============================================================================
// 3. Single-kernel cross-CTA atomic-threshold pruned BF16 top-k/top-p sampler (K <= 64)
//    Adaptive Hopper occupancy (MIN_BLKS=1 @ B<=12, MIN_BLKS=4 @ B>12 -> 1-wave @ B=16!)
//    + Top-64 bitonic tree + batched u4 loads + optional fused Mega-Decode post-update.
// ============================================================================
template <int BLOCK_COLS, int COL_BITS, int MIN_BLKS>
__global__ __launch_bounds__(256, MIN_BLKS)
void _bf16_topk_topp_single_kernel(
    int64_t* __restrict__ sampled_out,
    const __nv_bfloat16* __restrict__ logits,
    int64_t row_stride,
    const int32_t* __restrict__ idx_map,
    const float* __restrict__ temps,
    const int32_t* __restrict__ top_k_gpu,
    const float* __restrict__ top_p_gpu,
    const int64_t* __restrict__ seeds_gpu,
    const int64_t* __restrict__ pos_gpu,
    int32_t B,
    int32_t V,
    int32_t max_k,
    uint64_t* __restrict__ ws_cands,
    uint32_t* __restrict__ ws_meta,
    int32_t max_cands_per_row,
    int32_t* __restrict__ num_computed,
    int64_t* __restrict__ last_sampled,
    int32_t* __restrict__ all_token_ids,
    int64_t all_token_stride,
    int32_t* __restrict__ total_len,
    int64_t* __restrict__ host_ring,
    int64_t host_ring_stride,
    uint32_t* __restrict__ ring_cursor,
    uint32_t* __restrict__ done_rows_ws,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ prefill_len)
{
    constexpr int ITEMS = BLOCK_COLS / 256;
    constexpr int VECS = ITEMS / 8;
    constexpr int MAX_LOCAL = (ITEMS <= 8) ? 512 : ((ITEMS <= 16) ? 1024 : 2048);
    constexpr uint32_t COL_MASK = (1u << COL_BITS) - 1u;

    union alignas(8) SharedBuf {
        struct {
            uint32_t cands[MAX_LOCAL];
            uint32_t scratch[512];
            uint32_t top[64];
            uint32_t stage[512];
        } s1;
        struct {
            uint64_t top[64];
            uint64_t scratch[512];
            uint64_t stage[512];
        } s2;
    };
    __shared__ SharedBuf sm;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_base_slot;
    __shared__ uint32_t s_is_last;
    __shared__ uint32_t s_emit_n;

    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int num_blks = gridDim.x;
    const int tid = threadIdx.x;
    if (tid == 0) {
        _sm90_pdl_launch_dependents();
        s_cnt = 0u;
    }
    const int lane = tid & 31;

    // Pre-ACQBULK pinned independent metadata loads (overlap with lm_head tail)
    const int32_t req_idx = _ld_pre_i32(idx_map + b);
    int K = max_k;
    float temp = 1.0f;
    float p_thresh = 1.0f;
    int64_t seed = 0ll;
    if (req_idx >= 0) {
        const int k_req = _ld_pre_i32(top_k_gpu + req_idx);
        K = min(max(k_req, 1), min(max_k, 64));
        if (K > V) K = V;
        temp = _ld_pre_f32(temps + req_idx);
        p_thresh = (top_p_gpu != nullptr) ? _ld_pre_f32(top_p_gpu + req_idx) : 1.0f;
        seed = _ld_pre_i64(seeds_gpu + req_idx);
    }

    const int base_col = blk * BLOCK_COLS;
    const __nv_bfloat16* row_ptr = logits + static_cast<int64_t>(b) * row_stride;
    const bool aligned = ((reinterpret_cast<uintptr_t>(row_ptr + base_col) & 15u) == 0u) &&
                         (base_col + BLOCK_COLS <= V);

    // Pin independent metadata loads strictly before ACQBULK, then wait for lm_head
    _sm90_pdl_wait_pin(
        static_cast<uint32_t>(K ^ req_idx) ^
        __float_as_uint(temp) ^ __float_as_uint(p_thresh) ^
        static_cast<uint32_t>(seed));

    if (req_idx < 0) {
        if (blk == 0 && tid == 0) {
            sampled_out[b] = 0;
            if (num_computed != nullptr) {
                _write_mega_post_update(
                    b, B, req_idx, 0, num_computed, last_sampled,
                    all_token_ids, all_token_stride, total_len,
                    host_ring, host_ring_stride, ring_cursor, done_rows_ws,
                query_start_loc, prefill_len);
            }
        }
        return;
    }

    uint32_t key_reg[ITEMS];
    uint32_t tmax = 0u;
    if (aligned) {
        const uint4* vptr = reinterpret_cast<const uint4*>(row_ptr + base_col);
        uint4 raws[VECS];
        #pragma unroll
        for (int u = 0; u < VECS; ++u) {
            raws[u] = _ld_dep_u4(vptr + u * 256 + tid);
        }
        #pragma unroll
        for (int u = 0; u < VECS; ++u) {
            const uint32_t rel0 = static_cast<uint32_t>((u * 256 + tid) * 8);
            uint32_t ws[4] = {raws[u].x, raws[u].y, raws[u].z, raws[u].w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t o0 = bf16_u16_to_ord16(static_cast<uint16_t>(ws[q] & 0xffffu));
                uint32_t o1 = bf16_u16_to_ord16(static_cast<uint16_t>(ws[q] >> 16));
                uint32_t k0 = (o0 << COL_BITS) | (COL_MASK ^ (rel0 + static_cast<uint32_t>(q * 2)));
                uint32_t k1 = (o1 << COL_BITS) | (COL_MASK ^ (rel0 + static_cast<uint32_t>(q * 2 + 1)));
                key_reg[u * 8 + q * 2] = k0;
                key_reg[u * 8 + q * 2 + 1] = k1;
                if (k0 > tmax) tmax = k0;
                if (k1 > tmax) tmax = k1;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int rel = i * 256 + tid;
            int col = base_col + rel;
            uint32_t k = 0u;
            if (col < V) {
                uint32_t o16 = bf16_u16_to_ord16(_ld_dep_u16(reinterpret_cast<const uint16_t*>(row_ptr + col)));
                k = (o16 << COL_BITS) | (COL_MASK ^ static_cast<uint32_t>(rel));
            }
            key_reg[i] = k;
            if (k > tmax) tmax = k;
        }
    }

    uint32_t* meta_row = ws_meta + b * 4;
    uint64_t* row_cands = ws_cands + static_cast<int64_t>(b) * max_cands_per_row;
    auto pack_u64 = [&](uint32_t k32) -> uint64_t {
        uint32_t o16 = k32 >> COL_BITS;
        uint32_t col = static_cast<uint32_t>(base_col) + ((k32 & COL_MASK) ^ COL_MASK);
        return (static_cast<uint64_t>(o16) << 32) | static_cast<uint64_t>(0xffffffffu ^ col);
    };

    // Peek global lower-bound ord16 via coherent L2 read (0 on first block).
    uint32_t cur_glob_o16 = 0u;
    if (num_blks > 1) {
        if (tid == 0) s_thresh = _ld_cg_u32(meta_row + 0);
        __syncthreads();
        cur_glob_o16 = s_thresh;
    }

    bool need_stage1 = true;
    uint32_t thresh_key = 0u;
    if (cur_glob_o16 > 0u) {
        uint32_t gk = cur_glob_o16 << COL_BITS;
        int hits = __syncthreads_count(tmax >= gk);
        if (hits == 0) {
            need_stage1 = false;
        } else if (hits < K) {
            thresh_key = gk;
        }
    }

    if (need_stage1 && thresh_key == 0u) {
        uint32_t st = _bitonic_top64_desc<uint32_t>(tmax, 256, sm.s1.scratch);
        if (tid == K - 1) {
            uint32_t l_key = (st > 0u) ? st : 1u;
            uint32_t l_o16 = l_key >> COL_BITS;
            if (num_blks > 1 && st > 0u && l_o16 > 0u) {
                uint32_t old_o16 = atomicMax(meta_row + 0, l_o16);
                s_thresh = (old_o16 > l_o16) ? (old_o16 << COL_BITS) : l_key;
            } else {
                s_thresh = l_key;
            }
        }
        __syncthreads();
        thresh_key = s_thresh;
    }

    if (need_stage1) {
        // s_cnt was zeroed at kernel entry and synchronized by >=1 barrier above.
        int my_c = 0;
        if (tmax >= thresh_key) {
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                if (key_reg[i] >= thresh_key) ++my_c;
            }
        }
        int exc = my_c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, exc, off);
            if (lane >= off) exc += y;
        }
        int wtot = __shfl_sync(0xffffffffu, exc, 31);
        if (wtot > 0) {
            int wbase = 0;
            if (lane == 31) wbase = static_cast<int>(atomicAdd(&s_cnt, static_cast<uint32_t>(wtot)));
            wbase = __shfl_sync(0xffffffffu, wbase, 31);
            if (my_c > 0) {
                int wp = wbase + (exc - my_c);
                #pragma unroll
                for (int i = 0; i < ITEMS; ++i) {
                    uint32_t kv = key_reg[i];
                    if (kv >= thresh_key) sm.s1.cands[wp++] = kv;
                }
            }
        }
        __syncthreads();

        int G = static_cast<int>(s_cnt);
        if (G > 0 && G <= K && num_blks > 1) {
            if (tid == 0) {
                s_base_slot = atomicAdd(meta_row + 1, static_cast<uint32_t>(G));
            }
            __syncthreads();
            if (tid < G) {
                uint32_t kv = sm.s1.cands[tid];
                _st_cg_u64(row_cands + s_base_slot + tid, pack_u64(kv));
            }
        } else if (G > K || num_blks == 1) {
            if (G <= K) {
                int sort_n = (K <= 32) ? 32 : 64;
                uint32_t sv = (tid < G) ? sm.s1.cands[tid] : 0u;
                sv = _bitonic_top64_desc<uint32_t>(sv, sort_n, sm.s1.scratch);
                if (tid < K) sm.s1.top[tid] = sv;
                __syncthreads();
            } else {
                _exact_topk_desc_stream_k64<uint32_t, false>(
                    sm.s1.cands, G, K, sm.s1.top, sm.s1.scratch, sm.s1.stage, &s_cnt);
            }
            if (num_blks == 1) {
                uint64_t my_top64 = (tid < K && sm.s1.top[tid] != 0u) ? pack_u64(sm.s1.top[tid]) : 0ull;
                __syncthreads();
                if (tid < K) sm.s2.top[tid] = my_top64;
                __syncthreads();
                goto finish_single;
            }
            if (tid == 0) {
                uint32_t kth_o16 = sm.s1.top[K - 1] >> COL_BITS;
                uint32_t old_o16 = atomicMax(meta_row + 0, kth_o16);
                uint32_t glob_o16 = (old_o16 > kth_o16) ? old_o16 : kth_o16;
                int emit_n = K;
                if (glob_o16 > kth_o16) {
                    int lo = 0, hi = K;
                    while (lo < hi) {
                        int mid = (lo + hi) >> 1;
                        if ((sm.s1.top[mid] >> COL_BITS) >= glob_o16) lo = mid + 1;
                        else hi = mid;
                    }
                    emit_n = lo;
                }
                s_emit_n = static_cast<uint32_t>(emit_n);
                if (emit_n > 0) {
                    s_base_slot = atomicAdd(meta_row + 1, static_cast<uint32_t>(emit_n));
                }
            }
            __syncthreads();
            int emit_n = static_cast<int>(s_emit_n);
            if (tid < emit_n) {
                _st_cg_u64(row_cands + s_base_slot + tid, pack_u64(sm.s1.top[tid]));
            }
        }
    }

    if (num_blks == 1) {
        return;
    }

    // Zero redundant fence.acq_rel.gpu: bar.sync + atom.acq_rel.gpu + bar.sync satisfies PTX §8.8.4 causality.
    __syncthreads();
    if (tid == 0) {
        uint32_t prev = _atom_acq_rel_add(meta_row + 2, 1u);
        s_is_last = (prev == static_cast<uint32_t>(num_blks - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    {
        int total_cnt = static_cast<int>(_ld_cg_u32(meta_row + 1));
        _exact_topk_desc_stream_k64<uint64_t, true>(
            row_cands, total_cnt, K, sm.s2.top, sm.s2.scratch, sm.s2.stage, &s_cnt);
        if (tid == 0) {
            meta_row[0] = 0u;
            meta_row[1] = 0u;
            meta_row[2] = 0u;
        }
    }
finish_single:
    const int64_t pos = _ld_dep_i64(pos_gpu + b);
    _finish_k64_mega(
        sampled_out, sm.s2.top, b, B, req_idx, K, temp, p_thresh, seed, pos,
        num_computed, last_sampled, all_token_ids, all_token_stride, total_len,
        host_ring, host_ring_stride, ring_cursor, done_rows_ws,
        query_start_loc, prefill_len);
}

// ============================================================================
// 3b. Wide-block 16K / 512-thread zero-fence BF16 top-k/top-p sampler (K <= 64)
//     16 CTAs/row at V=262144 -> <=1024 Stage-2 cands (half of 8K/256T!),
//     1 CTA/SM at B=8 (128 CTAs), 2 CTAs/SM at B=16 (256 CTAs), 32 items/thread.
// ============================================================================
template <int MIN_BLKS>
__global__ __launch_bounds__(512, MIN_BLKS)
void _bf16_topk_topp_single_16k_512_kernel(
    int64_t* __restrict__ sampled_out,
    const __nv_bfloat16* __restrict__ logits,
    int64_t row_stride,
    const int32_t* __restrict__ idx_map,
    const float* __restrict__ temps,
    const int32_t* __restrict__ top_k_gpu,
    const float* __restrict__ top_p_gpu,
    const int64_t* __restrict__ seeds_gpu,
    const int64_t* __restrict__ pos_gpu,
    int32_t B,
    int32_t V,
    int32_t max_k,
    uint64_t* __restrict__ ws_cands,
    uint32_t* __restrict__ ws_meta,
    int32_t max_cands_per_row,
    int32_t* __restrict__ num_computed,
    int64_t* __restrict__ last_sampled,
    int32_t* __restrict__ all_token_ids,
    int64_t all_token_stride,
    int32_t* __restrict__ total_len,
    int64_t* __restrict__ host_ring,
    int64_t host_ring_stride,
    uint32_t* __restrict__ ring_cursor,
    uint32_t* __restrict__ done_rows_ws,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ prefill_len)
{
    constexpr int BLOCK_COLS = 16384;
    constexpr int THREADS = 512;
    constexpr int COL_BITS = 14;
    constexpr int ITEMS = 32;
    constexpr int VECS = 4;
    constexpr int MAX_LOCAL = 2048;
    constexpr uint32_t COL_MASK = (1u << COL_BITS) - 1u;

    union alignas(8) SharedBuf {
        struct {
            uint32_t cands[MAX_LOCAL];
            uint32_t scratch[512];
            uint32_t top[64];
            uint32_t stage[512];
            uint32_t red[256];
        } s1;
        struct {
            uint64_t top[64];
            uint64_t scratch[512];
            uint64_t stage[512];
        } s2;
    };
    __shared__ SharedBuf sm;
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_base_slot;
    __shared__ uint32_t s_is_last;
    __shared__ uint32_t s_emit_n;

    const int blk = blockIdx.x;
    const int b = blockIdx.y;
    const int num_blks = gridDim.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    if (tid == 0) {
        _sm90_pdl_launch_dependents();
        s_cnt = 0u;
    }

    const int32_t req_idx = _ld_pre_i32(idx_map + b);
    int K = max_k;
    float temp = 1.0f;
    float p_thresh = 1.0f;
    int64_t seed = 0ll;
    if (req_idx >= 0) {
        const int k_req = _ld_pre_i32(top_k_gpu + req_idx);
        K = min(max(k_req, 1), min(max_k, 64));
        if (K > V) K = V;
        temp = _ld_pre_f32(temps + req_idx);
        p_thresh = (top_p_gpu != nullptr) ? _ld_pre_f32(top_p_gpu + req_idx) : 1.0f;
        seed = _ld_pre_i64(seeds_gpu + req_idx);
    }

    const int base_col = blk * BLOCK_COLS;
    const __nv_bfloat16* row_ptr = logits + static_cast<int64_t>(b) * row_stride;
    const bool aligned = ((reinterpret_cast<uintptr_t>(row_ptr + base_col) & 15u) == 0u) &&
                         (base_col + BLOCK_COLS <= V);

    _sm90_pdl_wait_pin(
        static_cast<uint32_t>(K ^ req_idx) ^
        __float_as_uint(temp) ^ __float_as_uint(p_thresh) ^
        static_cast<uint32_t>(seed));

    if (req_idx < 0) {
        if (blk == 0 && tid == 0) {
            sampled_out[b] = 0;
            if (num_computed != nullptr) {
                _write_mega_post_update(
                    b, B, req_idx, 0, num_computed, last_sampled,
                    all_token_ids, all_token_stride, total_len,
                    host_ring, host_ring_stride, ring_cursor, done_rows_ws,
                    query_start_loc, prefill_len);
            }
        }
        return;
    }

    uint32_t key_reg[ITEMS];
    uint32_t tmax = 0u;
    if (aligned) {
        const uint4* vptr = reinterpret_cast<const uint4*>(row_ptr + base_col);
        uint4 raws[VECS];
        #pragma unroll
        for (int u = 0; u < VECS; ++u) {
            raws[u] = _ld_dep_u4(vptr + u * THREADS + tid);
        }
        #pragma unroll
        for (int u = 0; u < VECS; ++u) {
            const uint32_t rel0 = static_cast<uint32_t>((u * THREADS + tid) * 8);
            uint32_t ws[4] = {raws[u].x, raws[u].y, raws[u].z, raws[u].w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t o0 = bf16_u16_to_ord16(static_cast<uint16_t>(ws[q] & 0xffffu));
                uint32_t o1 = bf16_u16_to_ord16(static_cast<uint16_t>(ws[q] >> 16));
                uint32_t k0 = (o0 << COL_BITS) | (COL_MASK ^ (rel0 + static_cast<uint32_t>(q * 2)));
                uint32_t k1 = (o1 << COL_BITS) | (COL_MASK ^ (rel0 + static_cast<uint32_t>(q * 2 + 1)));
                key_reg[u * 8 + q * 2] = k0;
                key_reg[u * 8 + q * 2 + 1] = k1;
                if (k0 > tmax) tmax = k0;
                if (k1 > tmax) tmax = k1;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < ITEMS; ++i) {
            int rel = i * THREADS + tid;
            int col = base_col + rel;
            uint32_t k = 0u;
            if (col < V) {
                uint32_t o16 = bf16_u16_to_ord16(_ld_dep_u16(reinterpret_cast<const uint16_t*>(row_ptr + col)));
                k = (o16 << COL_BITS) | (COL_MASK ^ static_cast<uint32_t>(rel));
            }
            key_reg[i] = k;
            if (k > tmax) tmax = k;
        }
    }

    uint32_t* meta_row = ws_meta + b * 4;
    uint64_t* row_cands = ws_cands + static_cast<int64_t>(b) * max_cands_per_row;
    auto pack_u64 = [&](uint32_t k32) -> uint64_t {
        uint32_t o16 = k32 >> COL_BITS;
        uint32_t col = static_cast<uint32_t>(base_col) + ((k32 & COL_MASK) ^ COL_MASK);
        return (static_cast<uint64_t>(o16) << 32) | static_cast<uint64_t>(0xffffffffu ^ col);
    };

    uint32_t cur_glob_o16 = 0u;
    if (num_blks > 1) {
        if (tid == 0) s_thresh = _ld_cg_u32(meta_row + 0);
        __syncthreads();
        cur_glob_o16 = s_thresh;
    }

    bool need_stage1 = true;
    uint32_t thresh_key = 0u;
    if (cur_glob_o16 > 0u) {
        uint32_t gk = cur_glob_o16 << COL_BITS;
        int hits = __syncthreads_count(tmax >= gk);
        if (hits == 0) {
            need_stage1 = false;
        } else if (hits < K) {
            thresh_key = gk;
        }
    }

    if (need_stage1 && thresh_key == 0u) {
        uint32_t m256 = tmax;
        if (tid >= 256) sm.s1.red[tid - 256] = tmax;
        __syncthreads();
        if (tid < 256) {
            uint32_t hi = sm.s1.red[tid];
            if (hi > m256) m256 = hi;
        }
        uint32_t st = _bitonic_top64_desc<uint32_t>(m256, 256, sm.s1.scratch);
        if (tid == K - 1) {
            uint32_t l_key = (st > 0u) ? st : 1u;
            uint32_t l_o16 = l_key >> COL_BITS;
            if (num_blks > 1 && st > 0u && l_o16 > 0u) {
                uint32_t old_o16 = atomicMax(meta_row + 0, l_o16);
                s_thresh = (old_o16 > l_o16) ? (old_o16 << COL_BITS) : l_key;
            } else {
                s_thresh = l_key;
            }
        }
        __syncthreads();
        thresh_key = s_thresh;
    }

    if (need_stage1) {
        int my_c = 0;
        if (tmax >= thresh_key) {
            #pragma unroll
            for (int i = 0; i < ITEMS; ++i) {
                if (key_reg[i] >= thresh_key) ++my_c;
            }
        }
        int exc = my_c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, exc, off);
            if (lane >= off) exc += y;
        }
        int wtot = __shfl_sync(0xffffffffu, exc, 31);
        if (wtot > 0) {
            int wbase = 0;
            if (lane == 31) wbase = static_cast<int>(atomicAdd(&s_cnt, static_cast<uint32_t>(wtot)));
            wbase = __shfl_sync(0xffffffffu, wbase, 31);
            if (my_c > 0) {
                int wp = wbase + (exc - my_c);
                #pragma unroll
                for (int i = 0; i < ITEMS; ++i) {
                    uint32_t kv = key_reg[i];
                    if (kv >= thresh_key) {
                        if (wp < MAX_LOCAL) sm.s1.cands[wp] = kv;
                        ++wp;
                    }
                }
            }
        }
        __syncthreads();

        int G = static_cast<int>(s_cnt);
        if (G > 0 && G <= K && num_blks > 1) {
            if (tid == 0) {
                s_base_slot = atomicAdd(meta_row + 1, static_cast<uint32_t>(G));
            }
            __syncthreads();
            if (tid < G) {
                _st_cg_u64(row_cands + s_base_slot + tid, pack_u64(sm.s1.cands[tid]));
            }
        } else if (G > K || num_blks == 1) {
            if (G <= K) {
                int sort_n = (K <= 32) ? 32 : 64;
                uint32_t sv = (tid < G) ? sm.s1.cands[tid] : 0u;
                sv = _bitonic_top64_desc<uint32_t>(sv, sort_n, sm.s1.scratch);
                if (tid < K) sm.s1.top[tid] = sv;
                __syncthreads();
            } else if (G <= MAX_LOCAL) {
                _exact_topk_desc_stream_k64<uint32_t, false>(
                    sm.s1.cands, G, K, sm.s1.top, sm.s1.scratch, sm.s1.stage, &s_cnt);
            } else {
                // Reload from row_ptr on ultra-rare dense ties (G > 2048) -> 0 local stack!
                if (tid == 0) s_cnt = 0u;
                if (tid < K) sm.s1.top[tid] = 0u;
                __syncthreads();
                #pragma unroll 1
                for (int i = 0; i < ITEMS; ++i) {
                    int rel = i * THREADS + tid;
                    int col = base_col + rel;
                    uint32_t kv = 0u;
                    if (col < V) {
                        uint32_t o16 = bf16_u16_to_ord16(_ld_dep_u16(reinterpret_cast<const uint16_t*>(row_ptr + col)));
                        kv = (o16 << COL_BITS) | (COL_MASK ^ static_cast<uint32_t>(rel));
                    }
                    bool keep = (col < V) && (kv >= thresh_key) && (kv > sm.s1.top[K - 1]);
                    uint32_t mask = __ballot_sync(0xffffffffu, keep);
                    if (mask != 0u) {
                        int wt = __popc(mask), wb = 0;
                        if (lane == 0) wb = static_cast<int>(atomicAdd(&s_cnt, static_cast<uint32_t>(wt)));
                        wb = __shfl_sync(0xffffffffu, wb, 0);
                        if (keep) sm.s1.cands[wb + __popc(mask & ((1u << lane) - 1u))] = kv;
                    }
                    __syncthreads();
                    int cur = static_cast<int>(s_cnt);
                    if (cur > 0) {
                        int done = 0, room = 256 - K;
                        while (done < cur) {
                            int ch = min(cur - done, room);
                            uint32_t mv = (tid < K) ? sm.s1.top[tid]
                                                    : ((tid < K + ch) ? sm.s1.cands[done + (tid - K)] : 0u);
                            mv = _bitonic_top64_desc<uint32_t>(mv, 256, sm.s1.scratch);
                            if (tid < K) sm.s1.top[tid] = mv;
                            __syncthreads();
                            done += ch;
                        }
                        if (tid == 0) s_cnt = 0u;
                        __syncthreads();
                    } else {
                        __syncthreads();
                    }
                }
            }
            if (num_blks == 1) {
                uint64_t my_top64 = (tid < K && sm.s1.top[tid] != 0u) ? pack_u64(sm.s1.top[tid]) : 0ull;
                __syncthreads();
                if (tid < K) sm.s2.top[tid] = my_top64;
                __syncthreads();
                goto finish_16k;
            }
            if (tid == 0) {
                uint32_t kth_o16 = sm.s1.top[K - 1] >> COL_BITS;
                uint32_t old_o16 = atomicMax(meta_row + 0, kth_o16);
                uint32_t glob_o16 = (old_o16 > kth_o16) ? old_o16 : kth_o16;
                int emit_n = K;
                if (glob_o16 > kth_o16) {
                    int lo = 0, hi = K;
                    while (lo < hi) {
                        int mid = (lo + hi) >> 1;
                        if ((sm.s1.top[mid] >> COL_BITS) >= glob_o16) lo = mid + 1;
                        else hi = mid;
                    }
                    emit_n = lo;
                }
                s_emit_n = static_cast<uint32_t>(emit_n);
                if (emit_n > 0) {
                    s_base_slot = atomicAdd(meta_row + 1, static_cast<uint32_t>(emit_n));
                }
            }
            __syncthreads();
            int emit_n = static_cast<int>(s_emit_n);
            if (tid < emit_n) {
                _st_cg_u64(row_cands + s_base_slot + tid, pack_u64(sm.s1.top[tid]));
            }
        }
    }

    if (num_blks == 1) return;

    __syncthreads();
    if (tid == 0) {
        uint32_t prev = _atom_acq_rel_add(meta_row + 2, 1u);
        s_is_last = (prev == static_cast<uint32_t>(num_blks - 1)) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    {
        int total_cnt = static_cast<int>(_ld_cg_u32(meta_row + 1));
        _exact_topk_desc_stream_k64<uint64_t, true>(
            row_cands, total_cnt, K, sm.s2.top, sm.s2.scratch, sm.s2.stage, &s_cnt);
        if (tid == 0) {
            meta_row[0] = 0u;
            meta_row[1] = 0u;
            meta_row[2] = 0u;
        }
    }
finish_16k:
    const int64_t pos = _ld_dep_i64(pos_gpu + b);
    _finish_k64_mega(
        sampled_out, sm.s2.top, b, B, req_idx, K, temp, p_thresh, seed, pos,
        num_computed, last_sampled, all_token_ids, all_token_stride, total_len,
        host_ring, host_ring_stride, ring_cursor, done_rows_ws,
        query_start_loc, prefill_len);
}

void launch_bf16_topk_topp_single(
    cudaStream_t stream, int64_t* out_ptr, const void* logits_ptr,
    int64_t row_stride, const int32_t* idx_map_ptr, const float* temps_ptr,
    const int32_t* top_k_ptr, const float* top_p_ptr,
    const int64_t* seeds_ptr, const int64_t* pos_ptr,
    int32_t B, int32_t V, int32_t max_k, int32_t bc,
    uint64_t* ws_cands, uint32_t* ws_meta, int32_t max_cands_per_row,
    int32_t* num_computed, int64_t* last_sampled, int32_t* all_token_ids,
    int64_t all_token_stride, int32_t* total_len, int64_t* host_ring,
    int64_t host_ring_stride, uint32_t* ring_cursor, uint32_t* done_rows_ws,
    const int32_t* query_start_loc, const int32_t* prefill_len)
{
    (void)bc;
    const __nv_bfloat16* lptr = reinterpret_cast<const __nv_bfloat16*>(logits_ptr);
    if (V >= 16384 && ((B >= 6 && B <= 8) || B >= 13)) {
        const int32_t nb16 = (V + 16383) / 16384;
        dim3 grid16(nb16, B);
        _launch_pdl(stream, grid16, dim3(512), 0,
            _bf16_topk_topp_single_16k_512_kernel<2>,
            out_ptr, lptr, row_stride, idx_map_ptr, temps_ptr, top_k_ptr, top_p_ptr,
            seeds_ptr, pos_ptr, B, V, max_k, ws_cands, ws_meta, max_cands_per_row,
            num_computed, last_sampled, all_token_ids, all_token_stride, total_len,
            host_ring, host_ring_stride, ring_cursor, done_rows_ws,
            query_start_loc, prefill_len);
        return;
    }
    const int32_t num_blks = (V + 8191) / 8192;
    dim3 grid(num_blks, B);
    _launch_pdl(stream, grid, dim3(256), 0,
        _bf16_topk_topp_single_kernel<8192, 13, 1>,
        out_ptr, lptr, row_stride, idx_map_ptr, temps_ptr, top_k_ptr, top_p_ptr,
        seeds_ptr, pos_ptr, B, V, max_k, ws_cands, ws_meta, max_cands_per_row,
        num_computed, last_sampled, all_token_ids, all_token_stride, total_len,
        host_ring, host_ring_stride, ring_cursor, done_rows_ws,
        query_start_loc, prefill_len);
}

// ============================================================================
// 4. General 2-stage exact top-k (1 <= K <= 256, bf16 & fp32)
// ============================================================================
__device__ __forceinline__ void _bitonic_merge_512_top256(
    uint64_t* s_arr, int n_new) // s_arr[0..255] holds current sorted top, s_arr[256..256+n_new) new
{
    const int tid = threadIdx.x;
    for (int i = n_new + tid; i < 256; i += 256) s_arr[256 + i] = 0ull;
    __syncthreads();
    // Standard 512-element bitonic sort in shared memory (descending).
    for (int size = 2; size <= 512; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            int p = tid;
            int q = p ^ stride;
            if (p < q) {
                bool dir_desc = ((p & size) == 0);
                uint64_t a = s_arr[p], b = s_arr[q];
                if (dir_desc ? (a < b) : (a > b)) { s_arr[p] = b; s_arr[q] = a; }
            }
            p = tid + 256;
            q = p ^ stride;
            if (p < q) {
                bool dir_desc = ((p & size) == 0);
                uint64_t a = s_arr[p], b = s_arr[q];
                if (dir_desc ? (a < b) : (a > b)) { s_arr[p] = b; s_arr[q] = a; }
            }
            __syncthreads();
        }
    }
}

template <bool IS_BF16, int BLOCK_COLS>
__global__ __launch_bounds__(256)
void _general_topk_stage1_kernel(
    uint64_t* __restrict__ ws_cands,
    const void* __restrict__ logits,
    int64_t row_stride,
    const int32_t* __restrict__ idx_map,
    const int32_t* __restrict__ top_k_gpu,
    int32_t V, int32_t max_k, int32_t max_cands_per_row)
{
    __shared__ uint64_t s_arr[512];
    __shared__ uint64_t s_scratch[512];
    __shared__ uint32_t s_cnt;
    const int b = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const int req_idx = __ldg(idx_map + b);
    const int k_req = (req_idx >= 0) ? __ldg(top_k_gpu + req_idx) : max_k;
    int K = min(max(k_req, 1), min(max_k, 256));
    if (K > V) K = V;
    const int base_col = blk * BLOCK_COLS;
    const int blk_end = min(base_col + BLOCK_COLS, V);
    const int n_elem = blk_end - base_col;
    uint64_t* dst = ws_cands + static_cast<int64_t>(b) * max_cands_per_row + static_cast<int64_t>(blk) * max_k;

    auto read_key = [&](int col) -> uint64_t {
        if (col >= V) return 0ull;
        float fv;
        if constexpr (IS_BF16) {
            const __nv_bfloat16* r = reinterpret_cast<const __nv_bfloat16*>(logits) + static_cast<int64_t>(b) * row_stride;
            fv = __bfloat162float(__ldg(r + col));
        } else {
            const float* r = reinterpret_cast<const float*>(logits) + static_cast<int64_t>(b) * row_stride;
            fv = __ldg(r + col);
        }
        return pack_key64_u32(fp32_to_ord32(fv), static_cast<uint32_t>(col));
    };

    // Seed with first 256 elements sorted desc.
    uint64_t v0 = read_key(base_col + tid);
    v0 = _bitonic_desc_le256<uint64_t>(v0, 256, s_scratch);
    s_arr[tid] = v0;
    __syncthreads();
    uint64_t thresh = s_arr[K - 1];
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    for (int off = 256; off < n_elem; off += 256) {
        int col = base_col + off + tid;
        uint64_t kv = read_key(col);
        bool keep = (col < blk_end) && (kv > thresh);
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (mask != 0u) {
            int wtot = __popc(mask);
            int wbase = 0;
            if (lane == 0) wbase = static_cast<int>(atomicAdd(&s_cnt, static_cast<uint32_t>(wtot)));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (keep) {
                int rank = __popc(mask & ((1u << lane) - 1u));
                if (wbase + rank < 256) {
                    s_arr[256 + wbase + rank] = kv;
                }
            }
        }
        __syncthreads();
        int cur = static_cast<int>(s_cnt);
        if (cur > 0) {
            _bitonic_merge_512_top256(s_arr, cur);
            thresh = s_arr[K - 1];
            if (tid == 0) s_cnt = 0u;
            __syncthreads();
        } else {
            __syncthreads();
        }
    }
    if (tid < max_k) {
        dst[tid] = (tid < K) ? s_arr[tid] : 0ull;
    }
}

__global__ __launch_bounds__(256)
void _general_topk_stage2_kernel(
    int64_t* __restrict__ out,
    const uint64_t* __restrict__ ws_cands,
    const int32_t* __restrict__ idx_map,
    const float* __restrict__ temps,
    const int32_t* __restrict__ top_k_gpu,
    const float* __restrict__ top_p_gpu,
    const int64_t* __restrict__ seeds_gpu,
    const int64_t* __restrict__ pos_gpu,
    int32_t V, int32_t num_blks, int32_t max_k, int32_t max_cands_per_row)
{
    __shared__ uint64_t s_arr[512];
    __shared__ uint64_t s_scratch[512];
    __shared__ float s_excl[256];
    __shared__ uint32_t s_cnt;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int req_idx = __ldg(idx_map + b);
    const int k_req = (req_idx >= 0) ? __ldg(top_k_gpu + req_idx) : max_k;
    int K = min(max(k_req, 1), min(max_k, 256));
    if (K > V) K = V;
    const uint64_t* row_cands = ws_cands + static_cast<int64_t>(b) * max_cands_per_row;
    const int total = num_blks * max_k;

    uint64_t v0 = (tid < total) ? row_cands[tid] : 0ull;
    v0 = _bitonic_desc_le256<uint64_t>(v0, 256, s_scratch);
    s_arr[tid] = v0;
    __syncthreads();
    uint64_t thresh = s_arr[K - 1];
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    for (int off = 256; off < total; off += 256) {
        uint64_t kv = (off + tid < total) ? row_cands[off + tid] : 0ull;
        bool keep = (kv > thresh) && (kv != 0ull);
        uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (mask != 0u) {
            int wtot = __popc(mask);
            int wbase = 0;
            if (lane == 0) wbase = static_cast<int>(atomicAdd(&s_cnt, static_cast<uint32_t>(wtot)));
            wbase = __shfl_sync(0xffffffffu, wbase, 0);
            if (keep) {
                int rank = __popc(mask & ((1u << lane) - 1u));
                s_arr[256 + wbase + rank] = kv;
            }
        }
        __syncthreads();
        int cur = static_cast<int>(s_cnt);
        if (cur > 0) {
            // Merge every chunk that added any item when > 0 to guarantee cur <= 256 ALWAYS!
            _bitonic_merge_512_top256(s_arr, cur);
            thresh = s_arr[K - 1];
            if (tid == 0) s_cnt = 0u;
            __syncthreads();
        } else {
            __syncthreads();
        }
    }
    const float temp = (req_idx >= 0) ? _ld_dep_f32(temps + req_idx) : 1.0f;
    const float p_thresh = (top_p_gpu != nullptr && req_idx >= 0) ? _ld_dep_f32(top_p_gpu + req_idx) : 1.0f;
    const int64_t seed = (req_idx >= 0) ? _ld_dep_i64(seeds_gpu + req_idx) : 0ll;
    const int64_t pos = _ld_dep_i64(pos_gpu + b);
    _topp_gumbel_argmax_finish<false>(out, s_arr, b, K, temp, p_thresh, seed, pos, s_excl);
}

void launch_general_topk_topp_gumbel(
    cudaStream_t stream, int64_t* out_ptr, const void* logits_ptr,
    int64_t row_stride, const int32_t* idx_map_ptr, const float* temps_ptr,
    const int32_t* top_k_ptr, const float* top_p_ptr,
    const int64_t* seeds_ptr, const int64_t* pos_ptr,
    int32_t B, int32_t V, int32_t max_k, bool is_bf16, int32_t bc,
    uint64_t* ws_cands, int32_t max_cands_per_row)
{
    (void)bc;
    int32_t num_blks = (V + 8191) / 8192;
    dim3 g(B, num_blks);
    if (is_bf16) {
        _general_topk_stage1_kernel<true, 8192><<<g, 256, 0, stream>>>(
            ws_cands, logits_ptr, row_stride, idx_map_ptr, top_k_ptr, V, max_k, max_cands_per_row);
    } else {
        _general_topk_stage1_kernel<false, 8192><<<g, 256, 0, stream>>>(
            ws_cands, logits_ptr, row_stride, idx_map_ptr, top_k_ptr, V, max_k, max_cands_per_row);
    }
    _general_topk_stage2_kernel<<<B, 256, 0, stream>>>(
        out_ptr, ws_cands, idx_map_ptr, temps_ptr, top_k_ptr, top_p_ptr,
        seeds_ptr, pos_ptr, V, num_blks, max_k, max_cands_per_row);
}
"""

def _arch_tag_and_flag() -> tuple[str, str]:
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        if (major, minor) == (9, 0):
            return "sm90a", "-gencode=arch=compute_90a,code=sm_90a"
        return f"sm{major}{minor}", f"-arch=sm_{major}{minor}"
    return "sm80", "-arch=sm_80"


_SRC_HASH = hashlib.sha256((_CPP_SRC + _CUDA_SRC).encode("utf-8")).hexdigest()[:12]
_CACHED_EXT: Any = None


def _ext_name(arch_tag: str) -> str:
    return f"v1_sampler_ops_{arch_tag}_{_SRC_HASH}"


def _candidate_ext_dirs() -> list[str]:
    dirs: list[str] = []
    for env_key in ("VLLM_GEMMA4_SM90_EXT_DIR", "VLLM_GEMMA4_SM80_EXT_DIR"):
        if d := os.environ.get(env_key):
            if d not in dirs:
                dirs.append(d)
    if c := os.environ.get("VLLM_CACHE_ROOT"):
        sub = os.path.join(c, "v1_sm90_ext")
        if sub not in dirs:
            dirs.append(sub)
    fallback = os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
        "vllm_v1_sampler",
    )
    if fallback not in dirs:
        dirs.append(fallback)
    return dirs


def _find_prebuilt_so(ext_name: str) -> str | None:
    so_name = f"{ext_name}.so"
    for d in _candidate_ext_dirs():
        candidate = os.path.join(d, so_name)
        if os.path.isfile(candidate):
            return candidate
    return None


def _load_so_direct(ext_name: str, so_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(ext_name, so_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def get_sampler_ext(allow_compile: bool = True, verbose: bool = False) -> Any | None:
    """Return compiled native SM80/SM90a sampler module (zero-JIT when `.so` cached)."""
    global _CACHED_EXT
    if _CACHED_EXT is not None:
        return _CACHED_EXT

    arch_tag, arch_flag = _arch_tag_and_flag()
    ext_name = _ext_name(arch_tag)
    so_path = _find_prebuilt_so(ext_name)
    if so_path is not None:
        _CACHED_EXT = _load_so_direct(ext_name, so_path)
        if _CACHED_EXT is not None:
            return _CACHED_EXT

    if (
        not allow_compile
        or os.environ.get("VLLM_GEMMA4_SM90_NO_COMPILE") == "1"
        or os.environ.get("VLLM_GEMMA4_SM80_NO_COMPILE") == "1"
    ):
        return None

    py_bin = os.path.dirname(sys.executable)
    cur_path = os.environ.get("PATH", "")
    parts = cur_path.split(":") if cur_path else []
    for p in ("/usr/local/cuda/bin", py_bin):
        if p and os.path.isdir(p) and p not in parts:
            parts.insert(0, p)
    os.environ["PATH"] = ":".join(parts)
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")

    build_dir = _candidate_ext_dirs()[0]
    os.makedirs(build_dir, exist_ok=True)

    from torch.utils.cpp_extension import load_inline

    cuda_flags = ["-O3", arch_flag]
    if verbose:
        cuda_flags.append("--ptxas-options=-v")

    _CACHED_EXT = load_inline(
        name=ext_name,
        cpp_sources=_CPP_SRC,
        cuda_sources=_CUDA_SRC,
        functions=[
            "preallocate_sampler_workspace",
            "fast_greedy_argmax",
            "fast_greedy_argmax_mega",
            "fast_greedy_argmax_prefill",
            "fast_topk_topp_gumbel_sample",
            "fast_topk_topp_gumbel_sample_mega",
            "fast_topk_topp_gumbel_sample_prefill",
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=cuda_flags,
        build_directory=build_dir,
        verbose=verbose,
    )
    return _CACHED_EXT


def preallocate_sampler_workspace(
    dev_idx: int, max_batch: int, max_vocab: int, allow_compile: bool = True
) -> bool:
    ext = get_sampler_ext(allow_compile=allow_compile)
    if ext is None:
        return False
    ext.preallocate_sampler_workspace(int(dev_idx), int(max_batch), int(max_vocab))
    return True


def fast_greedy_argmax(
    logits: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    ext = get_sampler_ext()
    assert ext is not None
    return ext.fast_greedy_argmax(logits, out)


def fast_topk_topp_gumbel_sample(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    temperatures: torch.Tensor,
    top_k_gpu: torch.Tensor,
    top_p_gpu: torch.Tensor | None,
    seeds_gpu: torch.Tensor,
    pos_gpu: torch.Tensor,
    max_k: int,
    force_bc: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_sampler_ext()
    assert ext is not None
    return ext.fast_topk_topp_gumbel_sample(
        logits,
        expanded_idx_mapping,
        temperatures,
        top_k_gpu,
        top_p_gpu,
        seeds_gpu,
        pos_gpu,
        max_k,
        force_bc,
        out,
    )
