# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM80 AOT C++/CUDA fused V1 decode input-prep, post-update, and async copy ops."""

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
#include <stdint.h>

extern void launch_prepare_decode_all(
    cudaStream_t stream,
    int32_t* input_ids,
    int64_t* positions,
    int32_t* seq_lens,
    int32_t seq_lens_size,
    int32_t* idx_mapping_i32,
    const int64_t* idx_mapping,
    const int32_t* num_computed,
    const int64_t* last_sampled,
    const int32_t* prefill_len,
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    const int64_t* src_strides,
    const int64_t* dst_strides,
    const int32_t* num_blocks,
    int64_t num_blocks_stride,
    const int32_t* sw_reach,
    const int32_t* block_sizes,
    const uint8_t* slot_enabled,
    int64_t* slot_mappings,
    int64_t slot_stride,
    int32_t num_reqs,
    int32_t num_reqs_padded,
    int32_t bt_rows,
    int32_t clear_end,
    int32_t num_groups,
    int32_t dcp_size,
    int32_t dcp_rank,
    int32_t cp_interleave);

extern void launch_prepare_decode_slim(
    cudaStream_t stream,
    int32_t* input_ids,
    int64_t* positions,
    int32_t* seq_lens,
    int32_t* idx_mapping_i32,
    const int64_t* idx_mapping,
    const int32_t* num_computed,
    const int64_t* last_sampled,
    const int32_t* prefill_len,
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    const int64_t* src_strides,
    const int64_t* dst_strides,
    const int32_t* num_blocks,
    int64_t num_blocks_stride,
    const int32_t* sw_reach,
    const int32_t* block_sizes,
    const uint8_t* slot_enabled,
    int64_t* slot_mappings,
    int64_t slot_stride,
    int32_t num_reqs,
    int32_t num_groups,
    int32_t dcp_size,
    int32_t dcp_rank,
    int32_t cp_interleave);

extern void launch_post_update_sm80(
    cudaStream_t stream,
    const int64_t* idx_mapping,
    int32_t* num_computed,
    int64_t* last_sampled,
    const int64_t* sampled,
    int64_t sampled_stride,
    const int32_t* num_sampled,
    const int32_t* query_start_loc,
    int32_t* all_token_ids,
    int64_t all_token_stride,
    int32_t* total_len,
    int32_t num_reqs);

extern void launch_post_update_sm80_mega(
    cudaStream_t stream,
    const int64_t* idx_mapping,
    int32_t* num_computed,
    int64_t* last_sampled,
    const int64_t* sampled,
    int64_t sampled_stride,
    int32_t* all_token_ids,
    int64_t all_token_stride,
    int32_t* total_len,
    int64_t* host_ring,
    int64_t host_ring_stride,
    uint32_t* ring_cursor,
    int32_t num_reqs);

extern void launch_prepare_prefill_all(
    cudaStream_t stream,
    int32_t* input_ids,
    int64_t* positions,
    int32_t* seq_lens,
    int32_t seq_lens_size,
    int32_t* idx_mapping_i32,
    int64_t* logits_indices,
    int64_t* sample_positions,
    int32_t* next_prefill,
    int64_t next_prefill_stride,
    int32_t num_lookahead,
    int32_t* fp_buf,
    int32_t fp_padded,
    int32_t* cross_qsl,
    const int64_t* idx_mapping,
    const int32_t* query_start_loc,
    const int32_t* all_token_ids,
    int64_t all_token_stride,
    const int32_t* prefill_len,
    const int32_t* num_computed,
    const int64_t* last_sampled,
    const uint64_t* src_ptrs,
    const uint64_t* dst_ptrs,
    const int64_t* src_strides,
    const int64_t* dst_strides,
    const int32_t* num_blocks,
    int64_t num_blocks_stride,
    const int32_t* sw_reach,
    const int32_t* block_sizes,
    const uint8_t* slot_enabled,
    int64_t* slot_mappings,
    int64_t slot_stride,
    int32_t num_reqs,
    int32_t num_reqs_padded,
    int32_t bt_rows,
    int32_t num_tokens,
    int32_t clear_end,
    int32_t num_groups);

void prepare_decode_all(
    torch::Tensor input_ids,
    torch::Tensor positions,
    torch::Tensor seq_lens,
    torch::Tensor idx_mapping_i32,
    torch::Tensor idx_mapping,
    torch::Tensor num_computed,
    torch::Tensor last_sampled,
    torch::Tensor prefill_len,
    torch::Tensor src_ptrs,
    torch::Tensor dst_ptrs,
    torch::Tensor src_strides,
    torch::Tensor dst_strides,
    torch::Tensor num_blocks,
    torch::Tensor sw_reach,
    torch::Tensor block_sizes,
    torch::Tensor slot_enabled,
    torch::Tensor slot_mappings,
    int64_t num_reqs,
    int64_t num_reqs_padded,
    int64_t bt_rows,
    int64_t clear_end,
    int64_t dcp_size,
    int64_t dcp_rank,
    int64_t cp_interleave)
{
    TORCH_CHECK(last_sampled.stride(0) == 1, "last_sampled stride(0) must be 1");
    TORCH_CHECK(positions.dim() == 1 && positions.scalar_type() == torch::kInt64, "positions must be 1D int64");
    TORCH_CHECK(input_ids.scalar_type() == torch::kInt32, "input_ids must be int32");
    TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32, "seq_lens must be int32");
    TORCH_CHECK(idx_mapping.scalar_type() == torch::kInt64, "idx_mapping must be int64");
    TORCH_CHECK(last_sampled.scalar_type() == torch::kInt64, "last_sampled must be int64");
    TORCH_CHECK(slot_enabled.scalar_type() == torch::kBool && slot_enabled.is_contiguous(),
                "slot_enabled must be contiguous bool");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_prepare_decode_all(
        stream,
        input_ids.data_ptr<int32_t>(),
        positions.data_ptr<int64_t>(),
        seq_lens.data_ptr<int32_t>(),
        static_cast<int32_t>(seq_lens.size(0)),
        idx_mapping_i32.data_ptr<int32_t>(),
        idx_mapping.data_ptr<int64_t>(),
        num_computed.data_ptr<int32_t>(),
        last_sampled.data_ptr<int64_t>(),
        prefill_len.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(src_ptrs.data_ptr()),
        reinterpret_cast<const uint64_t*>(dst_ptrs.data_ptr()),
        src_strides.data_ptr<int64_t>(),
        dst_strides.data_ptr<int64_t>(),
        num_blocks.data_ptr<int32_t>(),
        num_blocks.stride(0),
        sw_reach.data_ptr<int32_t>(),
        block_sizes.data_ptr<int32_t>(),
        reinterpret_cast<const uint8_t*>(slot_enabled.data_ptr()),
        slot_mappings.data_ptr<int64_t>(),
        slot_mappings.stride(0),
        static_cast<int32_t>(num_reqs),
        static_cast<int32_t>(num_reqs_padded),
        static_cast<int32_t>(bt_rows),
        static_cast<int32_t>(clear_end),
        static_cast<int32_t>(src_ptrs.size(0)),
        static_cast<int32_t>(dcp_size),
        static_cast<int32_t>(dcp_rank),
        static_cast<int32_t>(cp_interleave));
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "prepare_decode_all CUDA error: ", cudaGetErrorString(err));
}

void prepare_decode_slim(
    torch::Tensor input_ids,
    torch::Tensor positions,
    torch::Tensor seq_lens,
    torch::Tensor idx_mapping_i32,
    torch::Tensor idx_mapping,
    torch::Tensor num_computed,
    torch::Tensor last_sampled,
    torch::Tensor prefill_len,
    torch::Tensor src_ptrs,
    torch::Tensor dst_ptrs,
    torch::Tensor src_strides,
    torch::Tensor dst_strides,
    torch::Tensor num_blocks,
    torch::Tensor sw_reach,
    torch::Tensor block_sizes,
    torch::Tensor slot_enabled,
    torch::Tensor slot_mappings,
    int64_t num_reqs,
    int64_t dcp_size,
    int64_t dcp_rank,
    int64_t cp_interleave)
{
    TORCH_CHECK(last_sampled.stride(0) == 1, "last_sampled stride(0) must be 1");
    TORCH_CHECK(positions.dim() == 1 && positions.scalar_type() == torch::kInt64, "positions must be 1D int64");
    TORCH_CHECK(input_ids.scalar_type() == torch::kInt32, "input_ids must be int32");
    TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32, "seq_lens must be int32");
    TORCH_CHECK(idx_mapping.scalar_type() == torch::kInt64, "idx_mapping must be int64");
    TORCH_CHECK(last_sampled.scalar_type() == torch::kInt64, "last_sampled must be int64");
    TORCH_CHECK(slot_enabled.scalar_type() == torch::kBool && slot_enabled.is_contiguous(),
                "slot_enabled must be contiguous bool");
    if (num_reqs <= 0 || src_ptrs.size(0) <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_prepare_decode_slim(
        stream,
        input_ids.data_ptr<int32_t>(),
        positions.data_ptr<int64_t>(),
        seq_lens.data_ptr<int32_t>(),
        idx_mapping_i32.data_ptr<int32_t>(),
        idx_mapping.data_ptr<int64_t>(),
        num_computed.data_ptr<int32_t>(),
        last_sampled.data_ptr<int64_t>(),
        prefill_len.data_ptr<int32_t>(),
        reinterpret_cast<const uint64_t*>(src_ptrs.data_ptr()),
        reinterpret_cast<const uint64_t*>(dst_ptrs.data_ptr()),
        src_strides.data_ptr<int64_t>(),
        dst_strides.data_ptr<int64_t>(),
        num_blocks.data_ptr<int32_t>(),
        num_blocks.stride(0),
        sw_reach.data_ptr<int32_t>(),
        block_sizes.data_ptr<int32_t>(),
        reinterpret_cast<const uint8_t*>(slot_enabled.data_ptr()),
        slot_mappings.data_ptr<int64_t>(),
        slot_mappings.stride(0),
        static_cast<int32_t>(num_reqs),
        static_cast<int32_t>(src_ptrs.size(0)),
        static_cast<int32_t>(dcp_size),
        static_cast<int32_t>(dcp_rank),
        static_cast<int32_t>(cp_interleave));
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "prepare_decode_slim CUDA error: ", cudaGetErrorString(err));
}

void post_update_sm80(
    torch::Tensor idx_mapping,
    torch::Tensor num_computed,
    torch::Tensor last_sampled,
    torch::Tensor sampled,
    c10::optional<torch::Tensor> num_sampled,
    c10::optional<torch::Tensor> query_start_loc,
    torch::Tensor all_token_ids,
    torch::Tensor total_len)
{
    TORCH_CHECK(last_sampled.stride(0) == 1 && last_sampled.scalar_type() == torch::kInt64,
                "last_sampled must be contiguous int64");
    TORCH_CHECK(sampled.scalar_type() == torch::kInt64, "sampled must be int64");
    TORCH_CHECK(idx_mapping.scalar_type() == torch::kInt64, "idx_mapping must be int64");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int32_t* ns_ptr = num_sampled.has_value() ? num_sampled->data_ptr<int32_t>() : nullptr;
    const int32_t* qsl_ptr = query_start_loc.has_value() ? query_start_loc->data_ptr<int32_t>() : nullptr;
    launch_post_update_sm80(
        stream,
        idx_mapping.data_ptr<int64_t>(),
        num_computed.data_ptr<int32_t>(),
        last_sampled.data_ptr<int64_t>(),
        sampled.data_ptr<int64_t>(),
        sampled.stride(0),
        ns_ptr,
        qsl_ptr,
        all_token_ids.data_ptr<int32_t>(),
        all_token_ids.stride(0),
        total_len.data_ptr<int32_t>(),
        static_cast<int32_t>(idx_mapping.size(0)));
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "post_update_sm80 CUDA error: ", cudaGetErrorString(err));
}

void post_update_sm80_mega(
    torch::Tensor idx_mapping,
    torch::Tensor num_computed,
    torch::Tensor last_sampled,
    torch::Tensor sampled,
    torch::Tensor all_token_ids,
    torch::Tensor total_len,
    torch::Tensor host_ring,
    torch::Tensor ring_cursor)
{
    const int64_t num_reqs = idx_mapping.size(0);
    TORCH_CHECK(num_reqs >= 1 && num_reqs <= 32, "post_update_sm80_mega expects 1 <= num_reqs <= 32");
    TORCH_CHECK(last_sampled.stride(0) == 1 && last_sampled.scalar_type() == torch::kInt64,
                "last_sampled must be contiguous int64");
    TORCH_CHECK(sampled.scalar_type() == torch::kInt64, "sampled must be int64");
    TORCH_CHECK(idx_mapping.scalar_type() == torch::kInt64, "idx_mapping must be int64");
    TORCH_CHECK(host_ring.scalar_type() == torch::kInt64 && host_ring.is_contiguous(),
                "host_ring must be contiguous pinned int64");
    TORCH_CHECK(host_ring.dim() >= 2 && host_ring.size(0) == 16 && host_ring.size(1) >= num_reqs,
                "host_ring must have shape [16, >=num_reqs, ...]");
    TORCH_CHECK(ring_cursor.is_cuda() && ring_cursor.scalar_type() == torch::kInt32 && ring_cursor.numel() >= 1,
                "ring_cursor must be CUDA int32");
    void* host_dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&host_dev_ptr, host_ring.data_ptr(), 0);
    TORCH_CHECK(err == cudaSuccess && host_dev_ptr != nullptr,
                "cudaHostGetDevicePointer failed for host_ring: ", cudaGetErrorString(err));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_post_update_sm80_mega(
        stream,
        idx_mapping.data_ptr<int64_t>(),
        num_computed.data_ptr<int32_t>(),
        last_sampled.data_ptr<int64_t>(),
        sampled.data_ptr<int64_t>(),
        sampled.stride(0),
        all_token_ids.data_ptr<int32_t>(),
        all_token_ids.stride(0),
        total_len.data_ptr<int32_t>(),
        reinterpret_cast<int64_t*>(host_dev_ptr),
        host_ring.stride(0),
        reinterpret_cast<uint32_t*>(ring_cursor.data_ptr<int32_t>()),
        static_cast<int32_t>(num_reqs));
    err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "post_update_sm80_mega CUDA error: ", cudaGetErrorString(err));
}

void record_event_only(
    int64_t main_stream_ptr,
    int64_t copy_event_ptr)
{
    cudaStream_t ms = reinterpret_cast<cudaStream_t>(main_stream_ptr);
    cudaEvent_t cev = reinterpret_cast<cudaEvent_t>(copy_event_ptr);
    TORCH_CHECK(cev != nullptr, "CUDA event handle not initialized");
    cudaError_t err = cudaEventRecord(cev, ms);
    TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(only) failed: ", cudaGetErrorString(err));
}

void async_copy_sampled_and_record(
    torch::Tensor sampled_gpu,
    torch::Tensor dst_cpu,
    int64_t n,
    int64_t main_stream_ptr,
    int64_t copy_stream_ptr,
    int64_t wait_event_ptr,
    int64_t copy_event_ptr)
{
    TORCH_CHECK(sampled_gpu.scalar_type() == torch::kInt64 && sampled_gpu.stride(0) == 1,
                "sampled_gpu must be int64 with stride(0)==1");
    TORCH_CHECK(dst_cpu.scalar_type() == torch::kInt64 && dst_cpu.is_contiguous(),
                "dst_cpu must be contiguous int64");
    TORCH_CHECK(n >= 0 && n <= sampled_gpu.size(0) && n <= dst_cpu.size(0),
                "n out of bounds for sampled_gpu/dst_cpu");
    cudaStream_t ms = reinterpret_cast<cudaStream_t>(main_stream_ptr);
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(copy_stream_ptr);
    cudaEvent_t wev = reinterpret_cast<cudaEvent_t>(wait_event_ptr);
    cudaEvent_t cev = reinterpret_cast<cudaEvent_t>(copy_event_ptr);
    TORCH_CHECK(wev != nullptr && cev != nullptr, "CUDA event handle not initialized");
    cudaError_t err = cudaEventRecord(wev, ms);
    TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(wait) failed: ", cudaGetErrorString(err));
    err = cudaStreamWaitEvent(cs, wev, 0);
    TORCH_CHECK(err == cudaSuccess, "cudaStreamWaitEvent failed: ", cudaGetErrorString(err));
    if (n > 0) {
        err = cudaMemcpyAsync(
            dst_cpu.data_ptr(),
            sampled_gpu.data_ptr(),
            static_cast<size_t>(n) * sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            cs);
        TORCH_CHECK(err == cudaSuccess, "cudaMemcpyAsync D2H failed: ", cudaGetErrorString(err));
    }
    err = cudaEventRecord(cev, cs);
    TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(copy) failed: ", cudaGetErrorString(err));
}

void async_copy_sampled_same_stream(
    torch::Tensor sampled_gpu,
    torch::Tensor dst_cpu,
    int64_t n,
    int64_t main_stream_ptr,
    int64_t copy_event_ptr)
{
    TORCH_CHECK(sampled_gpu.scalar_type() == torch::kInt64 && sampled_gpu.stride(0) == 1,
                "sampled_gpu must be int64 with stride(0)==1");
    TORCH_CHECK(dst_cpu.scalar_type() == torch::kInt64 && dst_cpu.is_contiguous(),
                "dst_cpu must be contiguous int64");
    TORCH_CHECK(n >= 0 && n <= sampled_gpu.size(0) && n <= dst_cpu.size(0),
                "n out of bounds for sampled_gpu/dst_cpu");
    cudaStream_t ms = reinterpret_cast<cudaStream_t>(main_stream_ptr);
    cudaEvent_t cev = reinterpret_cast<cudaEvent_t>(copy_event_ptr);
    TORCH_CHECK(cev != nullptr, "CUDA event handle not initialized");
    if (n > 0) {
        cudaError_t err = cudaMemcpyAsync(
            dst_cpu.data_ptr(),
            sampled_gpu.data_ptr(),
            static_cast<size_t>(n) * sizeof(int64_t),
            cudaMemcpyDeviceToHost,
            ms);
        TORCH_CHECK(err == cudaSuccess, "cudaMemcpyAsync D2H (same_stream) failed: ", cudaGetErrorString(err));
    }
    cudaError_t err = cudaEventRecord(cev, ms);
    TORCH_CHECK(err == cudaSuccess, "cudaEventRecord(copy same_stream) failed: ", cudaGetErrorString(err));
}

void prepare_prefill_all(
    torch::Tensor input_ids,
    torch::Tensor positions,
    torch::Tensor seq_lens,
    torch::Tensor idx_mapping_i32,
    torch::Tensor logits_indices,
    torch::Tensor sample_positions,
    torch::Tensor next_prefill,
    c10::optional<torch::Tensor> fp_buf_opt,
    int64_t fp_padded,
    c10::optional<torch::Tensor> cross_qsl_opt,
    torch::Tensor idx_mapping,
    torch::Tensor query_start_loc,
    torch::Tensor all_token_ids,
    torch::Tensor prefill_len,
    torch::Tensor num_computed,
    torch::Tensor last_sampled,
    torch::Tensor src_ptrs,
    torch::Tensor dst_ptrs,
    torch::Tensor src_strides,
    torch::Tensor dst_strides,
    torch::Tensor num_blocks,
    torch::Tensor sw_reach,
    torch::Tensor block_sizes,
    torch::Tensor slot_enabled,
    torch::Tensor slot_mappings,
    int64_t num_reqs,
    int64_t num_reqs_padded,
    int64_t bt_rows,
    int64_t num_tokens,
    int64_t clear_end)
{
    TORCH_CHECK(last_sampled.stride(0) == 1 && last_sampled.scalar_type() == torch::kInt64,
                "last_sampled must be contiguous int64");
    TORCH_CHECK(positions.dim() == 1 && positions.scalar_type() == torch::kInt64,
                "positions must be 1D int64");
    TORCH_CHECK(input_ids.scalar_type() == torch::kInt32, "input_ids must be int32");
    TORCH_CHECK(seq_lens.scalar_type() == torch::kInt32, "seq_lens must be int32");
    TORCH_CHECK(idx_mapping.scalar_type() == torch::kInt64, "idx_mapping must be int64");
    TORCH_CHECK(query_start_loc.scalar_type() == torch::kInt32, "query_start_loc must be int32");
    TORCH_CHECK(logits_indices.scalar_type() == torch::kInt64, "logits_indices must be int64");
    TORCH_CHECK(sample_positions.scalar_type() == torch::kInt64, "sample_positions must be int64");
    TORCH_CHECK(all_token_ids.scalar_type() == torch::kInt32, "all_token_ids must be int32");
    TORCH_CHECK(slot_enabled.scalar_type() == torch::kBool && slot_enabled.is_contiguous(),
                "slot_enabled must be contiguous bool");
    int32_t* fp_ptr = nullptr;
    if (fp_buf_opt.has_value() && fp_padded > 0) {
        TORCH_CHECK(fp_buf_opt->scalar_type() == torch::kInt32 && fp_buf_opt->is_contiguous(),
                    "fp_buf must be contiguous int32");
        fp_ptr = fp_buf_opt->data_ptr<int32_t>();
    }
    int32_t* cross_qsl_ptr = nullptr;
    if (cross_qsl_opt.has_value() && fp_padded > 0) {
        TORCH_CHECK(cross_qsl_opt->scalar_type() == torch::kInt32 &&
                    cross_qsl_opt->is_contiguous() &&
                    cross_qsl_opt->numel() > fp_padded,
                    "cross_qsl must be contiguous int32 with numel > fp_padded");
        cross_qsl_ptr = cross_qsl_opt->data_ptr<int32_t>();
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_prepare_prefill_all(
        stream,
        input_ids.data_ptr<int32_t>(),
        positions.data_ptr<int64_t>(),
        seq_lens.data_ptr<int32_t>(),
        static_cast<int32_t>(seq_lens.size(0)),
        idx_mapping_i32.data_ptr<int32_t>(),
        logits_indices.data_ptr<int64_t>(),
        sample_positions.data_ptr<int64_t>(),
        next_prefill.data_ptr<int32_t>(),
        next_prefill.stride(0),
        static_cast<int32_t>(next_prefill.size(0)),
        fp_ptr,
        static_cast<int32_t>(fp_padded),
        cross_qsl_ptr,
        idx_mapping.data_ptr<int64_t>(),
        query_start_loc.data_ptr<int32_t>(),
        all_token_ids.data_ptr<int32_t>(),
        all_token_ids.stride(0),
        prefill_len.data_ptr<int32_t>(),
        num_computed.data_ptr<int32_t>(),
        last_sampled.data_ptr<int64_t>(),
        reinterpret_cast<const uint64_t*>(src_ptrs.data_ptr()),
        reinterpret_cast<const uint64_t*>(dst_ptrs.data_ptr()),
        src_strides.data_ptr<int64_t>(),
        dst_strides.data_ptr<int64_t>(),
        num_blocks.data_ptr<int32_t>(),
        num_blocks.stride(0),
        sw_reach.data_ptr<int32_t>(),
        block_sizes.data_ptr<int32_t>(),
        reinterpret_cast<const uint8_t*>(slot_enabled.data_ptr()),
        slot_mappings.data_ptr<int64_t>(),
        slot_mappings.stride(0),
        static_cast<int32_t>(num_reqs),
        static_cast<int32_t>(num_reqs_padded),
        static_cast<int32_t>(bt_rows),
        static_cast<int32_t>(num_tokens),
        static_cast<int32_t>(clear_end),
        static_cast<int32_t>(src_ptrs.size(0)));
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "prepare_prefill_all CUDA error: ", cudaGetErrorString(err));
}

extern void launch_write_two_i32(
    cudaStream_t stream,
    int32_t* dst_a, int32_t idx_a, int32_t val_a,
    int32_t* dst_b, int32_t idx_b, int32_t val_b);

extern void launch_apply_write_i32(
    cudaStream_t stream,
    int32_t* dst, int64_t row_stride,
    const int32_t* indices, const int32_t* starts,
    const int32_t* contents, const int32_t* cu_lens,
    int32_t n_writes, int32_t max_len);

extern void launch_apply_write_multi_i32(
    cudaStream_t stream,
    const uint64_t* output_ptrs, const int64_t* output_strides,
    const int32_t* group_ids, const int32_t* indices,
    const int32_t* starts, const int32_t* contents,
    const int32_t* cu_lens, int32_t n_writes, int32_t max_len);

void write_two_i32(
    torch::Tensor dst_a, int64_t idx_a, int64_t val_a,
    torch::Tensor dst_b, int64_t idx_b, int64_t val_b)
{
    TORCH_CHECK(dst_a.scalar_type() == torch::kInt32 && dst_b.scalar_type() == torch::kInt32);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_write_two_i32(
        stream,
        dst_a.data_ptr<int32_t>(), static_cast<int32_t>(idx_a), static_cast<int32_t>(val_a),
        dst_b.data_ptr<int32_t>(), static_cast<int32_t>(idx_b), static_cast<int32_t>(val_b));
}

void apply_write_i32(
    torch::Tensor dst, int64_t row_stride,
    torch::Tensor indices, torch::Tensor starts,
    torch::Tensor contents, torch::Tensor cu_lens,
    int64_t n_writes, int64_t max_len)
{
    if (n_writes <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_apply_write_i32(
        stream,
        dst.data_ptr<int32_t>(), row_stride,
        indices.data_ptr<int32_t>(), starts.data_ptr<int32_t>(),
        contents.data_ptr<int32_t>(), cu_lens.data_ptr<int32_t>(),
        static_cast<int32_t>(n_writes), static_cast<int32_t>(max_len));
}

void apply_write_multi_i32(
    torch::Tensor output_ptrs, torch::Tensor output_strides,
    torch::Tensor group_ids, torch::Tensor indices,
    torch::Tensor starts, torch::Tensor contents,
    torch::Tensor cu_lens, int64_t n_writes, int64_t max_len)
{
    if (n_writes <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    launch_apply_write_multi_i32(
        stream,
        reinterpret_cast<const uint64_t*>(output_ptrs.data_ptr()),
        output_strides.data_ptr<int64_t>(),
        group_ids.data_ptr<int32_t>(), indices.data_ptr<int32_t>(),
        starts.data_ptr<int32_t>(), contents.data_ptr<int32_t>(),
        cu_lens.data_ptr<int32_t>(),
        static_cast<int32_t>(n_writes), static_cast<int32_t>(max_len));
}
"""

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

__global__ void _prepare_decode_all_kernel(
    int32_t* __restrict__ input_ids,
    int64_t* __restrict__ positions,
    int32_t* __restrict__ seq_lens,
    int32_t seq_lens_size,
    int32_t* __restrict__ idx_mapping_i32,
    const int64_t* __restrict__ idx_mapping,
    const int32_t* __restrict__ num_computed,
    const int64_t* __restrict__ last_sampled,
    const int32_t* __restrict__ prefill_len,
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    const int64_t* __restrict__ src_strides,
    const int64_t* __restrict__ dst_strides,
    const int32_t* __restrict__ num_blocks,
    int64_t num_blocks_stride,
    const int32_t* __restrict__ sw_reach,
    const int32_t* __restrict__ block_sizes,
    const uint8_t* __restrict__ slot_enabled,
    int64_t* __restrict__ slot_mappings,
    int64_t slot_stride,
    int32_t num_reqs,
    int32_t num_reqs_padded,
    int32_t bt_rows,
    int32_t clear_end,
    int32_t dcp_size,
    int32_t dcp_rank,
    int32_t cp_interleave)
{
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    const int tid = threadIdx.x;

    // Zero tail of seq_lens[num_reqs..seq_lens_size) once on block (0, 0).
    if (g == 0 && r == 0 && seq_lens_size > num_reqs) {
        for (int idx = num_reqs + tid; idx < seq_lens_size; idx += blockDim.x) {
            seq_lens[idx] = 0;
        }
    }

    // Clear trailing slot_mappings if clear_end > num_reqs_padded.
    if (r == 0 && clear_end > num_reqs_padded) {
        int64_t* sm_g = slot_mappings + g * slot_stride;
        for (int idx = num_reqs_padded + tid; idx < clear_end; idx += blockDim.x) {
            sm_g[idx] = -1;
        }
    }

    if (r >= num_reqs) {
        if (tid == 0 && r < num_reqs_padded) {
            slot_mappings[g * slot_stride + r] = -1;
        }
        if (r < bt_rows) {
            const int32_t dst_stride = static_cast<int32_t>(__ldg(dst_strides + g));
            int32_t* __restrict__ dst =
                reinterpret_cast<int32_t*>(__ldg(dst_ptrs + g)) + r * dst_stride;
            for (int i = tid; i < dst_stride; i += blockDim.x) {
                dst[i] = 0;
            }
        }
        return;
    }

    const int64_t req_idx = __ldg(idx_mapping + r);
    if (req_idx < 0) {
        if (g == 0 && tid == 0) {
            idx_mapping_i32[r] = static_cast<int32_t>(req_idx);
            seq_lens[r] = 0;
            positions[r] = 0;
        }
        if (tid == 0) {
            slot_mappings[g * slot_stride + r] = -1;
        }
        return;
    }

    const int32_t nc = __ldg(num_computed + req_idx);

    if (g == 0 && tid == 0) {
        idx_mapping_i32[r] = static_cast<int32_t>(req_idx);
        seq_lens[r] = nc + 1;
        positions[r] = static_cast<int64_t>(nc);
        if (nc >= __ldg(prefill_len + req_idx)) {
            input_ids[r] = static_cast<int32_t>(__ldg(last_sampled + req_idx));
        }
    }

    const int32_t dst_stride = static_cast<int32_t>(__ldg(dst_strides + g));
    const int32_t n_blks_raw = __ldg(num_blocks + g * num_blocks_stride + req_idx);
    const int32_t n_blks = n_blks_raw < dst_stride ? n_blks_raw : dst_stride;
    const int32_t bs = __ldg(block_sizes + g);
    const int32_t* __restrict__ src =
        reinterpret_cast<const int32_t*>(__ldg(src_ptrs + g)) +
        req_idx * __ldg(src_strides + g);
    int32_t* __restrict__ dst =
        reinterpret_cast<int32_t*>(__ldg(dst_ptrs + g)) + r * dst_stride;

    if (tid == 0) {
        int64_t slot = -1;
        if (__ldg(slot_enabled + g)) {
            const int32_t pos = nc;
            int32_t b_idx = pos / bs;
            int32_t b_off = pos % bs;
            if (dcp_size > 1) {
                const int32_t dcp_bs = bs * dcp_size;
                const int32_t sub = pos % dcp_bs;
                if ((sub / cp_interleave) % dcp_size == dcp_rank) {
                    const int32_t local_sub =
                        (sub / (cp_interleave * dcp_size)) * cp_interleave +
                        (sub % cp_interleave);
                    b_idx = pos / dcp_bs;
                    b_off = local_sub;
                } else {
                    b_idx = -1;
                }
            }
            if (b_idx >= 0 && b_idx < n_blks_raw) {
                const int32_t blk_num = __ldg(src + b_idx);
                slot = static_cast<int64_t>(blk_num) * static_cast<int64_t>(bs) +
                       static_cast<int64_t>(b_off);
            }
        }
        slot_mappings[g * slot_stride + r] = slot;
    }

    const int32_t reach = __ldg(sw_reach + g);
    int32_t null_limit = 0;
    if (reach > 0 && nc > reach) {
        null_limit = (nc - reach) / bs;
    }

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(src) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15) == 0);
    if (aligned && null_limit == 0) {
        const int vec_n = n_blks >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(src);
        int4* dst4 = reinterpret_cast<int4*>(dst);
        for (int i = tid; i < vec_n; i += blockDim.x) {
            dst4[i] = __ldg(src4 + i);
        }
        for (int i = (vec_n << 2) + tid; i < n_blks; i += blockDim.x) {
            dst[i] = __ldg(src + i);
        }
    } else {
        for (int i = tid; i < n_blks; i += blockDim.x) {
            dst[i] = (i < null_limit) ? 0 : __ldg(src + i);
        }
    }
}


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
__device__ __forceinline__ int64_t _ld_pre_i64(const int64_t* p) {
    int64_t v;
    asm volatile("ld.global.ca.s64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t _ld_pre_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.global.ca.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint8_t _ld_pre_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.ca.u8 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return static_cast<uint8_t>(v);
}
__device__ __forceinline__ int32_t _ld_dep_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ int64_t _ld_dep_i64(const int64_t* p) {
    int64_t v;
    asm volatile("ld.global.s64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t _ld_dep_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t _ld_dep_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint8_t _ld_dep_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return static_cast<uint8_t>(v);
}
__device__ __forceinline__ int4 _ld_dep_i4(const int4* p) {
    int4 v;
    asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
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

__global__ void _prepare_decode_slim_kernel(
    int32_t* __restrict__ input_ids,
    int64_t* __restrict__ positions,
    int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ idx_mapping_i32,
    const int64_t* __restrict__ idx_mapping,
    const int32_t* __restrict__ num_computed,
    const int64_t* __restrict__ last_sampled,
    const int32_t* __restrict__ prefill_len,
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    const int64_t* __restrict__ src_strides,
    const int64_t* __restrict__ dst_strides,
    const int32_t* __restrict__ num_blocks,
    int64_t num_blocks_stride,
    const int32_t* __restrict__ sw_reach,
    const int32_t* __restrict__ block_sizes,
    const uint8_t* __restrict__ slot_enabled,
    int64_t* __restrict__ slot_mappings,
    int64_t slot_stride,
    int32_t num_reqs,
    int32_t num_groups,
    int32_t dcp_size,
    int32_t dcp_rank,
    int32_t cp_interleave)
{
    if (threadIdx.x == 0) _sm90_pdl_launch_dependents();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = num_reqs * num_groups;
    if (idx >= total) return;
    const int r = idx / num_groups;
    const int g = idx - r * num_groups;

    // Pre-ACQBULK pinned independent metadata loads (overlap with post_update_sm80 tail)
    const int64_t req_idx = _ld_pre_i64(idx_mapping + r);
    const int32_t bs = _ld_pre_i32(block_sizes + g);
    const uint8_t s_en = _ld_pre_u8(slot_enabled + g);
    const int32_t reach = _ld_pre_i32(sw_reach + g);
    const uint64_t src_base = _ld_pre_u64(src_ptrs + g);
    const int64_t src_st = _ld_pre_i64(src_strides + g);
    const uint64_t dst_base = _ld_pre_u64(dst_ptrs + g);
    const int32_t dst_stride = static_cast<int32_t>(_ld_pre_i64(dst_strides + g));
    int32_t prefill = 0;
    int32_t n_blks_raw = 0;
    if (req_idx >= 0) {
        prefill = _ld_pre_i32(prefill_len + req_idx);
        n_blks_raw = _ld_pre_i32(num_blocks + g * num_blocks_stride + req_idx);
    }

    const uint32_t pin = static_cast<uint32_t>(req_idx) ^ static_cast<uint32_t>(bs) ^
                         static_cast<uint32_t>(s_en) ^ static_cast<uint32_t>(reach) ^
                         static_cast<uint32_t>(src_base) ^ static_cast<uint32_t>(src_st) ^
                         static_cast<uint32_t>(dst_base) ^ static_cast<uint32_t>(dst_stride) ^
                         static_cast<uint32_t>(prefill) ^ static_cast<uint32_t>(n_blks_raw);
    _sm90_pdl_wait_pin(pin);

    if (req_idx < 0) {
        if (g == 0) {
            idx_mapping_i32[r] = static_cast<int32_t>(req_idx);
            seq_lens[r] = 0;
            positions[r] = 0;
            input_ids[r] = 0;
        }
        slot_mappings[g * slot_stride + r] = -1;
        return;
    }

    const int32_t nc = _ld_dep_i32(num_computed + req_idx);
    if (g == 0) {
        idx_mapping_i32[r] = static_cast<int32_t>(req_idx);
        seq_lens[r] = nc + 1;
        positions[r] = static_cast<int64_t>(nc);
        if (nc >= prefill) {
            input_ids[r] = static_cast<int32_t>(_ld_dep_i64(last_sampled + req_idx));
        }
    }

    const int32_t* __restrict__ src =
        reinterpret_cast<const int32_t*>(src_base) + req_idx * src_st;
    int32_t* __restrict__ dst =
        reinterpret_cast<int32_t*>(dst_base) + r * dst_stride;

    int64_t slot = -1;
    if (s_en) {
        const int32_t pos = nc;
        int32_t b_idx = pos / bs;
        int32_t b_off = pos % bs;
        if (dcp_size > 1) {
            const int32_t dcp_bs = bs * dcp_size;
            const int32_t sub = pos % dcp_bs;
            if ((sub / cp_interleave) % dcp_size == dcp_rank) {
                const int32_t local_sub =
                    (sub / (cp_interleave * dcp_size)) * cp_interleave +
                    (sub % cp_interleave);
                b_idx = pos / dcp_bs;
                b_off = local_sub;
            } else {
                b_idx = -1;
            }
        }
        if (b_idx >= 0 && b_idx < n_blks_raw) {
            const int32_t blk_num = _ld_dep_i32(src + b_idx);
            slot = static_cast<int64_t>(blk_num) * static_cast<int64_t>(bs) +
                   static_cast<int64_t>(b_off);
            if (b_off == 0 && b_idx < dst_stride) {
                dst[b_idx] = blk_num;
            }
        }
    }
    slot_mappings[g * slot_stride + r] = slot;

    if (reach > 0 && nc > reach) {
        const int32_t null_limit = (nc - reach) / bs;
        if (null_limit > 0) {
            const int32_t n_blks = n_blks_raw < dst_stride ? n_blks_raw : dst_stride;
            const int32_t evicted = null_limit - 1;
            if (evicted < n_blks) {
                if (dst[evicted] != 0) {
                    dst[evicted] = 0;
                }
            }
        }
    }
}

__global__ void _post_update_sm80_kernel(
    const int64_t* __restrict__ idx_mapping,
    int32_t* __restrict__ num_computed,
    int64_t* __restrict__ last_sampled,
    const int64_t* __restrict__ sampled,
    int64_t sampled_stride,
    const int32_t* __restrict__ num_sampled,
    const int32_t* __restrict__ query_start_loc,
    int32_t* __restrict__ all_token_ids,
    int64_t all_token_stride,
    int32_t* __restrict__ total_len,
    int32_t num_reqs)
{
    if (threadIdx.x == 0) _sm90_pdl_launch_dependents();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_reqs) return;

    // Pre-ACQBULK pinned independent metadata loads (overlap with sampler tail)
    const int64_t req_idx = _ld_pre_i64(idx_mapping + r);
    const int32_t ns = num_sampled ? _ld_pre_i32(num_sampled + r) : 1;
    const int32_t qlen = query_start_loc
        ? (_ld_pre_i32(query_start_loc + r + 1) - _ld_pre_i32(query_start_loc + r))
        : 0;

    _sm90_pdl_wait_pin(static_cast<uint32_t>(req_idx) ^ static_cast<uint32_t>(ns) ^ static_cast<uint32_t>(qlen));

    if (req_idx < 0) return;

    const int32_t nc = _ld_dep_i32(num_computed + req_idx);
    num_computed[req_idx] = nc + qlen;

    if (ns > 0) {
        const int64_t tok = _ld_dep_i64(sampled + r * sampled_stride);
        const int32_t tl = _ld_dep_i32(total_len + req_idx);
        last_sampled[req_idx] = tok;
        total_len[req_idx] = tl + 1;
        all_token_ids[req_idx * all_token_stride + tl] = static_cast<int32_t>(tok);
    }
}

__global__ void _post_update_sm80_mega_kernel(
    const int64_t* __restrict__ idx_mapping,
    int32_t* __restrict__ num_computed,
    int64_t* __restrict__ last_sampled,
    const int64_t* __restrict__ sampled,
    int64_t sampled_stride,
    int32_t* __restrict__ all_token_ids,
    int64_t all_token_stride,
    int32_t* __restrict__ total_len,
    int64_t* __restrict__ host_ring,
    int64_t host_ring_stride,
    uint32_t* __restrict__ ring_cursor,
    int32_t num_reqs)
{
    if (threadIdx.x == 0) _sm90_pdl_launch_dependents();
    const int r = threadIdx.x;
    const bool active = (r < num_reqs);
    const int64_t req_idx = active ? _ld_pre_i64(idx_mapping + r) : -1LL;
    _sm90_pdl_wait_pin(static_cast<uint32_t>(req_idx));

    const uint32_t ring_slot = _ld_dep_u32(ring_cursor);
    if (active && req_idx >= 0) {
        const int32_t nc = _ld_dep_i32(num_computed + req_idx);
        const int64_t tok = _ld_dep_i64(sampled + r * sampled_stride);
        const int32_t tl = _ld_dep_i32(total_len + req_idx);
        num_computed[req_idx] = nc + 1;
        last_sampled[req_idx] = tok;
        total_len[req_idx] = tl + 1;
        all_token_ids[req_idx * all_token_stride + tl] = static_cast<int32_t>(tok);
        host_ring[static_cast<int64_t>(ring_slot & 15u) * host_ring_stride + r] = tok;
    }
    __syncwarp();
    if (r == 0) {
        *ring_cursor = ring_slot + 1u;
    }
}

void launch_prepare_decode_all(
    cudaStream_t stream,
    int32_t* input_ids, int64_t* positions, int32_t* seq_lens, int32_t seq_lens_size,
    int32_t* idx_mapping_i32, const int64_t* idx_mapping,
    const int32_t* num_computed, const int64_t* last_sampled, const int32_t* prefill_len,
    const uint64_t* src_ptrs, const uint64_t* dst_ptrs,
    const int64_t* src_strides, const int64_t* dst_strides,
    const int32_t* num_blocks, int64_t num_blocks_stride,
    const int32_t* sw_reach, const int32_t* block_sizes, const uint8_t* slot_enabled,
    int64_t* slot_mappings, int64_t slot_stride,
    int32_t num_reqs, int32_t num_reqs_padded, int32_t bt_rows, int32_t clear_end, int32_t num_groups,
    int32_t dcp_size, int32_t dcp_rank, int32_t cp_interleave)
{
    int grid_x = num_reqs_padded > bt_rows ? num_reqs_padded : bt_rows;
    if (grid_x < 1) grid_x = 1;
    dim3 grid(grid_x, num_groups);
    _prepare_decode_all_kernel<<<grid, 128, 0, stream>>>(
        input_ids, positions, seq_lens, seq_lens_size, idx_mapping_i32,
        idx_mapping, num_computed, last_sampled, prefill_len,
        src_ptrs, dst_ptrs, src_strides, dst_strides,
        num_blocks, num_blocks_stride,
        sw_reach, block_sizes, slot_enabled,
        slot_mappings, slot_stride,
        num_reqs, num_reqs_padded, bt_rows, clear_end,
        dcp_size, dcp_rank, cp_interleave);
}

void launch_prepare_decode_slim(
    cudaStream_t stream,
    int32_t* input_ids, int64_t* positions, int32_t* seq_lens,
    int32_t* idx_mapping_i32, const int64_t* idx_mapping,
    const int32_t* num_computed, const int64_t* last_sampled, const int32_t* prefill_len,
    const uint64_t* src_ptrs, const uint64_t* dst_ptrs,
    const int64_t* src_strides, const int64_t* dst_strides,
    const int32_t* num_blocks, int64_t num_blocks_stride,
    const int32_t* sw_reach, const int32_t* block_sizes, const uint8_t* slot_enabled,
    int64_t* slot_mappings, int64_t slot_stride,
    int32_t num_reqs, int32_t num_groups,
    int32_t dcp_size, int32_t dcp_rank, int32_t cp_interleave)
{
    const int total = num_reqs * num_groups;
    if (total <= 0) return;
    const int threads = (total <= 32) ? 32 : ((total <= 64) ? 64 : 128);
    const int blocks = (total + threads - 1) / threads;
    _launch_pdl(stream, dim3(blocks), dim3(threads), 0,
        _prepare_decode_slim_kernel,
        input_ids, positions, seq_lens, idx_mapping_i32,
        idx_mapping, num_computed, last_sampled, prefill_len,
        src_ptrs, dst_ptrs, src_strides, dst_strides,
        num_blocks, num_blocks_stride,
        sw_reach, block_sizes, slot_enabled,
        slot_mappings, slot_stride,
        num_reqs, num_groups, dcp_size, dcp_rank, cp_interleave);
}

void launch_post_update_sm80(
    cudaStream_t stream,
    const int64_t* idx_mapping,
    int32_t* num_computed,
    int64_t* last_sampled,
    const int64_t* sampled,
    int64_t sampled_stride,
    const int32_t* num_sampled,
    const int32_t* query_start_loc,
    int32_t* all_token_ids,
    int64_t all_token_stride,
    int32_t* total_len,
    int32_t num_reqs)
{
    if (num_reqs <= 0) return;
    const int threads = 64;
    const int blocks = (num_reqs + threads - 1) / threads;
    _launch_pdl(stream, dim3(blocks), dim3(threads), 0,
        _post_update_sm80_kernel,
        idx_mapping, num_computed, last_sampled, sampled, sampled_stride,
        num_sampled, query_start_loc, all_token_ids, all_token_stride,
        total_len, num_reqs);
}

void launch_post_update_sm80_mega(
    cudaStream_t stream,
    const int64_t* idx_mapping,
    int32_t* num_computed,
    int64_t* last_sampled,
    const int64_t* sampled,
    int64_t sampled_stride,
    int32_t* all_token_ids,
    int64_t all_token_stride,
    int32_t* total_len,
    int64_t* host_ring,
    int64_t host_ring_stride,
    uint32_t* ring_cursor,
    int32_t num_reqs)
{
    if (num_reqs <= 0) return;
    _launch_pdl(stream, dim3(1), dim3(32), 0,
        _post_update_sm80_mega_kernel,
        idx_mapping, num_computed, last_sampled, sampled, sampled_stride,
        all_token_ids, all_token_stride, total_len,
        host_ring, host_ring_stride, ring_cursor, num_reqs);
}

struct PrefillAllArgs {
    int32_t* __restrict__ input_ids;
    int64_t* __restrict__ positions;
    int32_t* __restrict__ seq_lens;
    int32_t seq_lens_size;
    int32_t* __restrict__ idx_mapping_i32;
    int64_t* __restrict__ logits_indices;
    int64_t* __restrict__ sample_positions;
    int32_t* __restrict__ next_prefill;
    int64_t next_prefill_stride;
    int32_t num_lookahead;
    int32_t* __restrict__ fp_buf;
    int32_t fp_padded;
    int32_t* __restrict__ cross_qsl;
    const int64_t* __restrict__ idx_mapping;
    const int32_t* __restrict__ query_start_loc;
    const int32_t* __restrict__ all_token_ids;
    int64_t all_token_stride;
    const int32_t* __restrict__ prefill_len;
    const int32_t* __restrict__ num_computed;
    const int64_t* __restrict__ last_sampled;
    const uint64_t* __restrict__ src_ptrs;
    const uint64_t* __restrict__ dst_ptrs;
    const int64_t* __restrict__ src_strides;
    const int64_t* __restrict__ dst_strides;
    const int32_t* __restrict__ num_blocks;
    int64_t num_blocks_stride;
    const int32_t* __restrict__ sw_reach;
    const int32_t* __restrict__ block_sizes;
    const uint8_t* __restrict__ slot_enabled;
    int64_t* __restrict__ slot_mappings;
    int64_t slot_stride;
    int32_t num_reqs;
    int32_t bt_rows_eff;
    int32_t num_tokens;
    int32_t clear_end;
    int32_t num_groups;
    int32_t tok_blocks;
    int32_t clear_blocks;
    int32_t clear_blocks_per_g;
};

__global__ __launch_bounds__(256, 2)
void _prepare_prefill_all_sm90_kernel(const __grid_constant__ PrefillAllArgs a)
{
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    // Wait for any preceding PDL primary kernel (e.g. post_update_sm80) before
    // reading mutable request/block-table state, then release dependents (Early_after).
    _sm90_pdl_wait();
    if (tid == 0) _sm90_pdl_launch_dependents();

    // Partition 1: Token-parallel input_ids + positions + slot_mappings[0..num_groups).
    if (bid < a.tok_blocks) {
        const int t = bid * 256 + tid;
        if (t < a.num_tokens) {
            int r = 0;
            if (a.num_reqs > 1) {
                int lo = 0;
                int hi = a.num_reqs - 1;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (_ld_dep_i32(a.query_start_loc + mid + 1) <= t) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                r = lo;
            }
            const int32_t q_start = _ld_dep_i32(a.query_start_loc + r);
            const int32_t q_end = _ld_dep_i32(a.query_start_loc + r + 1);
            const int64_t req_idx = _ld_dep_i64(a.idx_mapping + r);
            if (req_idx < 0) {
                a.positions[t] = 0;
                for (int g = 0; g < a.num_groups; ++g) {
                    a.slot_mappings[static_cast<int64_t>(g) * a.slot_stride + t] = -1;
                }
            } else {
                const int32_t nc = _ld_dep_i32(a.num_computed + req_idx);
                const int32_t pl = _ld_dep_i32(a.prefill_len + req_idx);
                const int32_t pos = nc + (t - q_start);
                a.positions[t] = static_cast<int64_t>(pos);
                if (pos < pl) {
                    a.input_ids[t] = _ld_dep_i32(a.all_token_ids + req_idx * a.all_token_stride + pos);
                } else if (t == q_end - 1) {
                    a.input_ids[t] = static_cast<int32_t>(_ld_dep_i64(a.last_sampled + req_idx));
                }
                for (int g = 0; g < a.num_groups; ++g) {
                    int64_t slot = -1;
                    if (_ld_dep_u8(a.slot_enabled + g)) {
                        const int32_t bs = _ld_dep_i32(a.block_sizes + g);
                        int32_t b_idx, b_off;
                        if ((bs & (bs - 1)) == 0) {
                            const int sh = __ffs(bs) - 1;
                            b_idx = pos >> sh;
                            b_off = pos & (bs - 1);
                        } else {
                            b_idx = pos / bs;
                            b_off = pos - b_idx * bs;
                        }
                        const int64_t src_st = _ld_dep_i64(a.src_strides + g);
                        if (b_idx >= 0 && b_idx < src_st) {
                            const int32_t* src_bt =
                                reinterpret_cast<const int32_t*>(_ld_dep_u64(a.src_ptrs + g)) +
                                req_idx * src_st;
                            const int32_t blk_num = _ld_dep_i32(src_bt + b_idx);
                            slot = static_cast<int64_t>(blk_num) * static_cast<int64_t>(bs) +
                                   static_cast<int64_t>(b_off);
                        }
                    }
                    a.slot_mappings[static_cast<int64_t>(g) * a.slot_stride + t] = slot;
                }
            }
        }
        return;
    }

    // Partition 2: Parallel slot_mappings tail clear [num_tokens..clear_end).
    if (bid < a.tok_blocks + a.clear_blocks) {
        const int cb = bid - a.tok_blocks;
        const int g = cb / a.clear_blocks_per_g;
        const int chunk = cb - g * a.clear_blocks_per_g;
        const int t = a.num_tokens + chunk * 256 + tid;
        if (t < a.clear_end) {
            a.slot_mappings[static_cast<int64_t>(g) * a.slot_stride + t] = -1;
        }
        return;
    }

    // Partition 3: Per-(group, req) metadata + block-table gather + fast_prefill pad.
    const int rb = bid - a.tok_blocks - a.clear_blocks;
    const int g = rb / a.bt_rows_eff;
    const int r = rb - g * a.bt_rows_eff;

    if (g == 0 && r == 0) {
        if (a.seq_lens_size > a.num_reqs) {
            for (int idx = a.num_reqs + tid; idx < a.seq_lens_size; idx += 256) {
                a.seq_lens[idx] = 0;
            }
        }
        if (a.fp_buf != nullptr && a.fp_padded > a.num_reqs && a.num_reqs > 0) {
            const int32_t last_li = _ld_dep_i32(a.query_start_loc + a.num_reqs) - 1;
            for (int idx = a.num_reqs + tid; idx < a.fp_padded; idx += 256) {
                a.fp_buf[idx] = last_li;
            }
        }
        if (a.cross_qsl != nullptr && a.fp_padded > 0) {
            for (int idx = tid; idx <= a.fp_padded; idx += 256) {
                a.cross_qsl[idx] = (idx <= a.num_reqs) ? idx : a.num_reqs;
            }
        }
    }

    const int32_t dst_stride = static_cast<int32_t>(_ld_dep_i64(a.dst_strides + g));
    int32_t* __restrict__ dst =
        reinterpret_cast<int32_t*>(_ld_dep_u64(a.dst_ptrs + g)) +
        static_cast<int64_t>(r) * dst_stride;

    if (r >= a.num_reqs) {
        for (int i = tid; i < dst_stride; i += 256) {
            dst[i] = 0;
        }
        return;
    }

    const int64_t req_idx = _ld_dep_i64(a.idx_mapping + r);
    if (g == 0 && tid == 0) {
        const int32_t q_start = _ld_dep_i32(a.query_start_loc + r);
        const int32_t q_end = _ld_dep_i32(a.query_start_loc + r + 1);
        const int32_t qlen = q_end - q_start;
        a.idx_mapping_i32[r] = static_cast<int32_t>(req_idx);
        a.logits_indices[r] = static_cast<int64_t>(q_end - 1);
        if (a.fp_buf != nullptr && r < a.fp_padded) {
            a.fp_buf[r] = q_end - 1;
        }
        if (req_idx >= 0) {
            const int32_t nc = _ld_dep_i32(a.num_computed + req_idx);
            const int32_t pl = _ld_dep_i32(a.prefill_len + req_idx);
            a.seq_lens[r] = nc + qlen;
            a.sample_positions[r] = static_cast<int64_t>(nc + qlen - 1);
            if (nc < pl && a.num_lookahead > 0) {
                const int32_t* req_toks = a.all_token_ids + req_idx * a.all_token_stride;
                for (int l = 0; l < a.num_lookahead; ++l) {
                    const int32_t p = nc + qlen + l;
                    a.next_prefill[static_cast<int64_t>(l) * a.next_prefill_stride + req_idx] =
                        (p < pl) ? _ld_dep_i32(req_toks + p) : 0;
                }
            }
        } else {
            a.seq_lens[r] = 0;
            a.sample_positions[r] = 0;
        }
    }

    if (req_idx < 0) {
        for (int i = tid; i < dst_stride; i += 256) {
            dst[i] = 0;
        }
        return;
    }

    const int32_t nc = _ld_dep_i32(a.num_computed + req_idx);
    const int32_t n_blks_raw =
        _ld_dep_i32(a.num_blocks + static_cast<int64_t>(g) * a.num_blocks_stride + req_idx);
    const int32_t n_blks = n_blks_raw < dst_stride ? n_blks_raw : dst_stride;
    const int32_t bs = _ld_dep_i32(a.block_sizes + g);
    const int32_t reach = _ld_dep_i32(a.sw_reach + g);
    const int32_t null_limit = (reach > 0 && nc > reach) ? ((nc - reach) / bs) : 0;
    const int32_t* __restrict__ src =
        reinterpret_cast<const int32_t*>(_ld_dep_u64(a.src_ptrs + g)) +
        req_idx * _ld_dep_i64(a.src_strides + g);

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (aligned && null_limit == 0) {
        const int vec_n = n_blks >> 2;
        const int4* src4 = reinterpret_cast<const int4*>(src);
        int4* dst4 = reinterpret_cast<int4*>(dst);
        for (int i = tid; i < vec_n; i += 256) {
            dst4[i] = _ld_dep_i4(src4 + i);
        }
        for (int i = (vec_n << 2) + tid; i < n_blks; i += 256) {
            dst[i] = _ld_dep_i32(src + i);
        }
    } else {
        for (int i = tid; i < n_blks; i += 256) {
            dst[i] = (i < null_limit) ? 0 : _ld_dep_i32(src + i);
        }
    }
}

void launch_prepare_prefill_all(
    cudaStream_t stream,
    int32_t* input_ids, int64_t* positions, int32_t* seq_lens, int32_t seq_lens_size,
    int32_t* idx_mapping_i32, int64_t* logits_indices, int64_t* sample_positions,
    int32_t* next_prefill, int64_t next_prefill_stride, int32_t num_lookahead,
    int32_t* fp_buf, int32_t fp_padded, int32_t* cross_qsl,
    const int64_t* idx_mapping, const int32_t* query_start_loc,
    const int32_t* all_token_ids, int64_t all_token_stride,
    const int32_t* prefill_len, const int32_t* num_computed, const int64_t* last_sampled,
    const uint64_t* src_ptrs, const uint64_t* dst_ptrs,
    const int64_t* src_strides, const int64_t* dst_strides,
    const int32_t* num_blocks, int64_t num_blocks_stride,
    const int32_t* sw_reach, const int32_t* block_sizes, const uint8_t* slot_enabled,
    int64_t* slot_mappings, int64_t slot_stride,
    int32_t num_reqs, int32_t num_reqs_padded, int32_t bt_rows,
    int32_t num_tokens, int32_t clear_end, int32_t num_groups)
{
    if (num_groups <= 0) return;
    int32_t bt_rows_eff = num_reqs_padded > bt_rows ? num_reqs_padded : bt_rows;
    if (bt_rows_eff < num_reqs) bt_rows_eff = num_reqs;
    if (bt_rows_eff < 1) bt_rows_eff = 1;
    const int32_t tok_blocks = (num_tokens > 0) ? ((num_tokens + 255) / 256) : 0;
    const int32_t clear_tokens = (clear_end > num_tokens) ? (clear_end - num_tokens) : 0;
    const int32_t clear_blocks_per_g = (clear_tokens > 0) ? ((clear_tokens + 255) / 256) : 0;
    const int32_t clear_blocks = clear_blocks_per_g * num_groups;
    const int32_t req_blocks = bt_rows_eff * num_groups;
    const int32_t total_blocks = tok_blocks + clear_blocks + req_blocks;
    if (total_blocks <= 0) return;
    PrefillAllArgs args{
        input_ids, positions, seq_lens, seq_lens_size,
        idx_mapping_i32, logits_indices, sample_positions,
        next_prefill, next_prefill_stride, num_lookahead,
        fp_buf, fp_padded, cross_qsl,
        idx_mapping, query_start_loc,
        all_token_ids, all_token_stride,
        prefill_len, num_computed, last_sampled,
        src_ptrs, dst_ptrs, src_strides, dst_strides,
        num_blocks, num_blocks_stride,
        sw_reach, block_sizes, slot_enabled,
        slot_mappings, slot_stride,
        num_reqs, bt_rows_eff, num_tokens, clear_end, num_groups,
        tok_blocks, clear_blocks, clear_blocks_per_g
    };
    _launch_pdl(stream, dim3(total_blocks), dim3(256), 0,
        _prepare_prefill_all_sm90_kernel, args);
}

__global__ void _write_two_i32_kernel(
    int32_t* __restrict__ dst_a, int32_t idx_a, int32_t val_a,
    int32_t* __restrict__ dst_b, int32_t idx_b, int32_t val_b)
{
    dst_a[idx_a] = val_a;
    dst_b[idx_b] = val_b;
}

__global__ void _apply_write_i32_kernel(
    int32_t* __restrict__ dst, int64_t row_stride,
    const int32_t* __restrict__ indices, const int32_t* __restrict__ starts,
    const int32_t* __restrict__ contents, const int32_t* __restrict__ cu_lens,
    int32_t scalar_n)
{
    if (scalar_n > 0) {
        const int pid = threadIdx.x;
        if (pid < scalar_n) {
            const int32_t cu_start = (pid > 0) ? cu_lens[pid - 1] : 0;
            if (cu_lens[pid] > cu_start) {
                const int64_t row_idx = static_cast<int64_t>(indices[pid]);
                dst[row_idx * row_stride + starts[pid]] = contents[cu_start];
            }
        }
        return;
    }
    const int pid = blockIdx.x;
    const int64_t row_idx = static_cast<int64_t>(indices[pid]);
    const int32_t start_idx = starts[pid];
    const int32_t cu_start = (pid > 0) ? cu_lens[pid - 1] : 0;
    const int32_t len = cu_lens[pid] - cu_start;
    int32_t* __restrict__ out = dst + row_idx * row_stride + start_idx;
    const int32_t* __restrict__ in = contents + cu_start;
    const int base = blockIdx.y * 1024;
    for (int off = threadIdx.x; off < 1024; off += 256) {
        const int i = base + off;
        if (i < len) out[i] = in[i];
    }
}

__global__ void _apply_write_multi_i32_kernel(
    const uint64_t* __restrict__ output_ptrs, const int64_t* __restrict__ output_strides,
    const int32_t* __restrict__ group_ids, const int32_t* __restrict__ indices,
    const int32_t* __restrict__ starts, const int32_t* __restrict__ contents,
    const int32_t* __restrict__ cu_lens, int32_t scalar_n)
{
    if (scalar_n > 0) {
        const int pid = threadIdx.x;
        if (pid < scalar_n) {
            const int32_t cu_start = (pid > 0) ? cu_lens[pid - 1] : 0;
            if (cu_lens[pid] > cu_start) {
                const int32_t gid = group_ids[pid];
                const int64_t row_idx = static_cast<int64_t>(indices[pid]);
                reinterpret_cast<int32_t*>(output_ptrs[gid])[row_idx * output_strides[gid] + starts[pid]] =
                    contents[cu_start];
            }
        }
        return;
    }
    const int pid = blockIdx.x;
    const int32_t gid = group_ids[pid];
    const int64_t row_idx = static_cast<int64_t>(indices[pid]);
    const int32_t start_idx = starts[pid];
    const int32_t cu_start = (pid > 0) ? cu_lens[pid - 1] : 0;
    const int32_t len = cu_lens[pid] - cu_start;
    int32_t* __restrict__ out =
        reinterpret_cast<int32_t*>(output_ptrs[gid]) + row_idx * output_strides[gid] + start_idx;
    const int32_t* __restrict__ in = contents + cu_start;
    const int base = blockIdx.y * 1024;
    for (int off = threadIdx.x; off < 1024; off += 256) {
        const int i = base + off;
        if (i < len) out[i] = in[i];
    }
}

void launch_write_two_i32(
    cudaStream_t stream,
    int32_t* dst_a, int32_t idx_a, int32_t val_a,
    int32_t* dst_b, int32_t idx_b, int32_t val_b)
{
    _write_two_i32_kernel<<<1, 1, 0, stream>>>(dst_a, idx_a, val_a, dst_b, idx_b, val_b);
}

void launch_apply_write_i32(
    cudaStream_t stream,
    int32_t* dst, int64_t row_stride,
    const int32_t* indices, const int32_t* starts,
    const int32_t* contents, const int32_t* cu_lens,
    int32_t n_writes, int32_t max_len)
{
    if (max_len <= 1 && n_writes <= 256) {
        int32_t tpb = ((n_writes + 31) / 32) * 32;
        if (tpb < 32) tpb = 32;
        _apply_write_i32_kernel<<<1, tpb, 0, stream>>>(
            dst, row_stride, indices, starts, contents, cu_lens, n_writes);
        return;
    }
    int32_t n_chunks = (max_len > 0) ? ((max_len + 1023) / 1024) : 1;
    _apply_write_i32_kernel<<<dim3(n_writes, n_chunks), 256, 0, stream>>>(
        dst, row_stride, indices, starts, contents, cu_lens, 0);
}

void launch_apply_write_multi_i32(
    cudaStream_t stream,
    const uint64_t* output_ptrs, const int64_t* output_strides,
    const int32_t* group_ids, const int32_t* indices,
    const int32_t* starts, const int32_t* contents,
    const int32_t* cu_lens, int32_t n_writes, int32_t max_len)
{
    if (max_len <= 1 && n_writes <= 256) {
        int32_t tpb = ((n_writes + 31) / 32) * 32;
        if (tpb < 32) tpb = 32;
        _apply_write_multi_i32_kernel<<<1, tpb, 0, stream>>>(
            output_ptrs, output_strides, group_ids, indices, starts, contents, cu_lens, n_writes);
        return;
    }
    int32_t n_chunks = (max_len > 0) ? ((max_len + 1023) / 1024) : 1;
    _apply_write_multi_i32_kernel<<<dim3(n_writes, n_chunks), 256, 0, stream>>>(
        output_ptrs, output_strides, group_ids, indices, starts, contents, cu_lens, 0);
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
    return f"v1_sm80_ops_{arch_tag}_{_SRC_HASH}"


def _candidate_ext_dirs() -> list[str]:
    dirs: list[str] = []
    for env_key in ("VLLM_GEMMA4_SM90_EXT_DIR", "VLLM_GEMMA4_SM80_EXT_DIR"):
        if d := os.environ.get(env_key):
            if d not in dirs:
                dirs.append(d)
    if c := os.environ.get("VLLM_CACHE_ROOT"):
        for sub_name in ("v1_sm90_ext", "v1_sm80_ext"):
            sub = os.path.join(c, sub_name)
            if sub not in dirs:
                dirs.append(sub)
    fallback = os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
        "vllm_v1_sm80",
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


def get_ext(allow_compile: bool = True, verbose: bool = False) -> Any | None:
    """Return compiled native V1 extension module (zero-JIT when `.so` cached)."""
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
            "prepare_decode_all",
            "prepare_decode_slim",
            "prepare_prefill_all",
            "post_update_sm80",
            "post_update_sm80_mega",
            "record_event_only",
            "async_copy_sampled_and_record",
            "async_copy_sampled_same_stream",
            "write_two_i32",
            "apply_write_i32",
            "apply_write_multi_i32",
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=cuda_flags,
        build_directory=build_dir,
        verbose=verbose,
    )
    return _CACHED_EXT
