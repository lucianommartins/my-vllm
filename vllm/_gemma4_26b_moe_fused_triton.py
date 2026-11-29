# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper SM90a (H100) TMA Triton MoE fast path for Gemma-4 26B-A4B (M >= 64).

Architecture: E=128, top_k=8, K=2816, N_half=704 (w1: [128, 1408, 2816], w2: [128, 2816, 704]),
BF16 inputs/outputs, FP32 accumulation, exact gelu_tanh_and_mul (strictly lossless).

Two regimes selected by cold-L2 E2E benchmarking against Lane D tuned Triton JSON:
  1. 64 <= M <= 1536 (mixed prefill+decode / small prefill):
     - Fused w13 + gelu_tanh_and_mul kernel (BM=64, BN=64 exact 11 tiles for N_half=704,
       BK=64 exact, Hopper TMA weight loads, contiguous sorted intermediate c2 [EM, 704]).
       Eliminates act_and_mul_kernel and halves GEMM1 output traffic.
     - Contiguous-A TMA-B w2 kernel (BM=64, BN=128 for M<=512 else BN=256) + ops.moe_sum.
     - 1.04x-1.11x faster E2E cold-L2 (-0.43 to -1.44 ms per 30-layer step).
  2. M >= 1537 (medium/large prefill):
     - Unfused TMA-B w13 kernel (BM=128, BN=256, BK=64; Hopper TMA hardware zero-pads
       the partial 1408%256=128 tail tile, bypassing fused_moe.py modulo gate) +
       stock apply_moe_activation(GELU_TANH) + TMA-B w2 kernel (BM=128, BN=256, BK=64) +
       ops.moe_sum.
     - Zero extra GPU buffer allocation; bit-exact (max_abs=0.0000) vs stock fused_moe_kernel;
       1.01x-1.09x faster E2E cold-L2 (-0.56 to -2.79 ms per 30-layer step).

Toggle off with VLLM_GEMMA4_26B_MOE_TRITON_FAST=0.
"""
from __future__ import annotations

import os
import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.fused_moe import moe_align_block_size
from vllm.triton_utils.allocation import set_triton_allocator

_E = 128
_TOP_K = 8
_K_DIM = 2816
_N_HALF = 704
_N_FULL = 1408
_MAX_FUSED_M = 1536
_MAX_CONTIG_EM = 20480  # >= 1536*8 + 128*63 = 20352 (fixed ptr for CUDA graph safety)

_DESC_CACHE: dict[tuple[int, tuple[int, ...], tuple[int, ...]], TensorDescriptor] = {}
_CONTIG_C2_BUFS: dict[int, torch.Tensor] = {}
_ALLOC_SET_DEVICES: set[int] = set()
_SM90_CACHE: dict[int, bool] = {}


def is_sm90_cuda(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    idx = device.index if device.index is not None else 0
    v = _SM90_CACHE.get(idx)
    if v is None:
        major, _ = torch.cuda.get_device_capability(device)
        v = major == 9
        _SM90_CACHE[idx] = v
    return v


def _ensure_alloc(device: torch.device) -> None:
    idx = device.index if device.index is not None else 0
    if idx not in _ALLOC_SET_DEVICES:
        set_triton_allocator(device)
        _ALLOC_SET_DEVICES.add(idx)


def _get_desc(t: torch.Tensor, block_shape: tuple[int, ...]) -> TensorDescriptor:
    key = (t.data_ptr(), tuple(t.shape), block_shape)
    d = _DESC_CACHE.get(key)
    if d is None:
        d = TensorDescriptor.from_tensor(t, list(block_shape))
        _DESC_CACHE[key] = d
    return d


def _get_contig_c2(device: torch.device, min_rows: int) -> torch.Tensor:
    idx = device.index if device.index is not None else 0
    buf = _CONTIG_C2_BUFS.get(idx)
    rows = max(_MAX_CONTIG_EM, min_rows)
    if buf is None or buf.size(0) < rows:
        buf = torch.empty((rows, _N_HALF), dtype=torch.bfloat16, device=device)
        _CONTIG_C2_BUFS[idx] = buf
    return buf


@triton.jit
def _w13_gelu_contig_tma_kernel(
    a_ptr,
    b_desc,
    c_ptr,
    stids_ptr,
    eids_ptr,
    npp_ptr,
    EM,
    num_valid,
    sam,
    sak,
    scm,
    scn,
    N_HALF_C: tl.constexpr,
    K_C: tl.constexpr,
    TOP_K_C: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    npm = tl.cdiv(EM, BM)
    npn = tl.cdiv(N_HALF_C, BN)
    npig = GM * npn
    gid = pid // npig
    fpm = gid * GM
    gsm = min(npm - fpm, GM)
    pid_m = fpm + ((pid % npig) % gsm)
    pid_n = (pid % npig) // gsm

    if pid_m * BM >= tl.load(npp_ptr):
        return

    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_tok = tl.load(stids_ptr + offs_m).to(tl.int64)
    tmask = offs_tok < num_valid
    off_e = tl.load(eids_ptr + pid_m).to(tl.int32)
    offs_cn = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    c_ptrs = c_ptr + offs_m[:, None] * scm + offs_cn[None, :] * scn

    if off_e == -1:
        tl.store(c_ptrs, tl.zeros((BM, BN), dtype=tl.bfloat16))
        return

    offs_k = tl.arange(0, BK)
    a_base = a_ptr + (offs_tok[:, None] // TOP_K_C) * sam + offs_k[None, :] * sak
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    nb_g = pid_n * BN
    nb_u = N_HALF_C + nb_g

    for k in range(0, K_C // BK):
        a = tl.load(a_base + k * BK * sak, mask=tmask[:, None], other=0.0)
        bg = b_desc.load([off_e, nb_g, k * BK]).reshape((BN, BK)).T
        bu = b_desc.load([off_e, nb_u, k * BK]).reshape((BN, BK)).T
        acc_g = tl.dot(a, bg, acc=acc_g)
        acc_u = tl.dot(a, bu, acc=acc_u)

    g = acc_g.to(tl.bfloat16).to(tl.float32)
    u = acc_u.to(tl.bfloat16).to(tl.float32)
    inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    act = (0.5 * g * (1.0 + tl.extra.cuda.libdevice.tanh(inner))).to(tl.bfloat16).to(tl.float32)
    out = (act * u).to(tl.bfloat16)
    out = tl.where(tmask[:, None], out, 0.0).to(tl.bfloat16)
    tl.store(c_ptrs, out)


@triton.jit
def _w13_unfused_tma_kernel(
    a_ptr,
    b_desc,
    c_ptr,
    stids_ptr,
    eids_ptr,
    npp_ptr,
    EM,
    num_valid,
    sam,
    sak,
    scm,
    scn,
    N_C: tl.constexpr,
    K_C: tl.constexpr,
    TOP_K_C: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    npm = tl.cdiv(EM, BM)
    npn = tl.cdiv(N_C, BN)
    npig = GM * npn
    gid = pid // npig
    fpm = gid * GM
    gsm = min(npm - fpm, GM)
    pid_m = fpm + ((pid % npig) % gsm)
    pid_n = (pid % npig) // gsm

    if pid_m * BM >= tl.load(npp_ptr):
        return

    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_tok = tl.load(stids_ptr + offs_m).to(tl.int64)
    tmask = offs_tok < num_valid
    off_e = tl.load(eids_ptr + pid_m).to(tl.int32)
    offs_cn = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    c_ptrs = c_ptr + offs_tok[:, None] * scm + offs_cn[None, :] * scn

    if off_e == -1:
        tl.store(
            c_ptrs,
            tl.zeros((BM, BN), dtype=tl.bfloat16),
            mask=tmask[:, None] & (offs_cn[None, :] < N_C),
        )
        return

    offs_k = tl.arange(0, BK)
    a_base = a_ptr + (offs_tok[:, None] // TOP_K_C) * sam + offs_k[None, :] * sak
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    nb = pid_n * BN

    for k in range(0, K_C // BK):
        a = tl.load(a_base + k * BK * sak, mask=tmask[:, None], other=0.0)
        b = b_desc.load([off_e, nb, k * BK]).reshape((BN, BK)).T
        acc = tl.dot(a, b, acc=acc)

    tl.store(
        c_ptrs,
        acc.to(tl.bfloat16),
        mask=tmask[:, None] & (offs_cn[None, :] < N_C),
    )


@triton.jit
def _w2_tma_kernel(
    a_ptr,
    b_desc,
    c_ptr,
    wts_ptr,
    stids_ptr,
    eids_ptr,
    npp_ptr,
    EM,
    num_valid,
    sam,
    sak,
    scm,
    scn,
    N_C: tl.constexpr,
    K_C: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    CONTIG_IN: tl.constexpr,
):
    pid = tl.program_id(0)
    npm = tl.cdiv(EM, BM)
    npn = tl.cdiv(N_C, BN)
    npig = GM * npn
    gid = pid // npig
    fpm = gid * GM
    gsm = min(npm - fpm, GM)
    pid_m = fpm + ((pid % npig) % gsm)
    pid_n = (pid % npig) // gsm

    if pid_m * BM >= tl.load(npp_ptr):
        return

    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    offs_tok = tl.load(stids_ptr + offs_m).to(tl.int64)
    tmask = offs_tok < num_valid
    off_e = tl.load(eids_ptr + pid_m).to(tl.int32)
    offs_cn = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    c_ptrs = c_ptr + offs_tok[:, None] * scm + offs_cn[None, :] * scn

    if off_e == -1:
        tl.store(c_ptrs, tl.zeros((BM, BN), dtype=tl.bfloat16), mask=tmask[:, None])
        return

    offs_k = tl.arange(0, BK)
    row_in = offs_m if CONTIG_IN else offs_tok
    a_base = a_ptr + row_in[:, None] * sam + offs_k[None, :] * sak
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    nb = pid_n * BN

    for k in range(0, K_C // BK):
        if CONTIG_IN:
            a = tl.load(a_base + k * BK * sak)
        else:
            a = tl.load(a_base + k * BK * sak, mask=tmask[:, None], other=0.0)
        b = b_desc.load([off_e, nb, k * BK]).reshape((BN, BK)).T
        acc = tl.dot(a, b, acc=acc)

    mw = tl.load(wts_ptr + offs_tok, mask=tmask, other=0.0)
    tl.store(c_ptrs, (acc * mw[:, None]).to(tl.bfloat16), mask=tmask[:, None])



def _fast_moe_align(topk_ids: torch.Tensor, bm: int):
    if os.environ.get("VLLM_GEMMA4_26B_MOE_ALIGN_SM90", "1") != "0":
        from vllm._gemma4_26b_router_sm90 import moe_align_block_size_128_sm90

        res = moe_align_block_size_128_sm90(topk_ids, bm)
        if res is not None:
            return res
    return moe_align_block_size(topk_ids, bm, _E)


def gemma4_26b_moe_triton_fast(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    intermediate_cache1: torch.Tensor,
    intermediate_cache2: torch.Tensor,
    intermediate_cache3: torch.Tensor,
    skip_sum: bool = False,
) -> None:
    """Fast Hopper TMA Triton MoE for M >= 2 (Gemma-4 26B-A4B BF16)."""
    M = hidden_states.size(0)
    num_valid = M * _TOP_K
    dev = hidden_states.device
    _ensure_alloc(dev)

    if M < 64:
        # Bit-exact BM=16 Hopper TMA-B fused w13+gelu_tanh_and_mul (BN=32, BK=128, ns=5)
        # + contiguous-A TMA-B w2 (BN=64, BK=64 exact 11 chunks, ns=5) (eval-6bda3a2f6870).
        bm = 16
        stids, eids, npp = _fast_moe_align(topk_ids, bm)
        em = stids.numel()
        c_sort = _get_contig_c2(dev, em)
        b1_desc = _get_desc(w1, (1, 32, 128))
        _w13_gelu_contig_tma_kernel[((em // bm) * (_N_HALF // 32),)](
            hidden_states,
            b1_desc,
            c_sort,
            stids,
            eids,
            npp,
            em,
            num_valid,
            hidden_states.stride(0),
            hidden_states.stride(1),
            c_sort.stride(0),
            c_sort.stride(1),
            N_HALF_C=_N_HALF,
            K_C=_K_DIM,
            TOP_K_C=_TOP_K,
            BM=16,
            BN=32,
            BK=128,
            GM=1,
            num_warps=4,
            num_stages=5,
        )
        b2_desc = _get_desc(w2, (1, 64, 64))
        _w2_tma_kernel[((em // bm) * (_K_DIM // 64),)](
            c_sort,
            b2_desc,
            intermediate_cache3,
            topk_weights,
            stids,
            eids,
            npp,
            em,
            num_valid,
            c_sort.stride(0),
            c_sort.stride(1),
            intermediate_cache3.stride(1),
            intermediate_cache3.stride(2),
            N_C=_K_DIM,
            K_C=_N_HALF,
            BM=16,
            BN=64,
            BK=64,
            GM=1,
            CONTIG_IN=True,
            num_warps=4,
            num_stages=5,
        )
        if not skip_sum:
            ops.moe_sum(intermediate_cache3, output)
        return

    if M <= _MAX_FUSED_M:
        bm = 64
        stids, eids, npp = _fast_moe_align(topk_ids, bm)
        em = stids.numel()
        c_sort = _get_contig_c2(dev, em)
        b1_desc = _get_desc(w1, (1, 64, 64))
        _w13_gelu_contig_tma_kernel[((em // bm) * 11,)](
            hidden_states,
            b1_desc,
            c_sort,
            stids,
            eids,
            npp,
            em,
            num_valid,
            hidden_states.stride(0),
            hidden_states.stride(1),
            c_sort.stride(0),
            c_sort.stride(1),
            N_HALF_C=_N_HALF,
            K_C=_K_DIM,
            TOP_K_C=_TOP_K,
            BM=64,
            BN=64,
            BK=64,
            GM=4,
            num_warps=4,
            num_stages=3,
        )
        if M <= 512:
            bn2, nw2 = 128, 4
        else:
            bn2, nw2 = 256, 8
        b2_desc = _get_desc(w2, (1, bn2, 64))
        _w2_tma_kernel[((em // bm) * (_K_DIM // bn2),)](
            c_sort,
            b2_desc,
            intermediate_cache3,
            topk_weights,
            stids,
            eids,
            npp,
            em,
            num_valid,
            c_sort.stride(0),
            c_sort.stride(1),
            intermediate_cache3.stride(1),
            intermediate_cache3.stride(2),
            N_C=_K_DIM,
            K_C=_N_HALF,
            BM=64,
            BN=bn2,
            BK=64,
            GM=4,
            CONTIG_IN=True,
            num_warps=nw2,
            num_stages=4,
        )
        if not skip_sum:
            ops.moe_sum(intermediate_cache3, output)
        return

    # M > 1536: bit-exact unfused TMA w13 (BN=256) + stock act + TMA w2 (BN=256)
    bm = 128
    gm = 8 if M <= 8192 else 16
    stids, eids, npp = _fast_moe_align(topk_ids, bm)
    em = stids.numel()
    b1_desc = _get_desc(w1, (1, 256, 64))
    _w13_unfused_tma_kernel[((em // bm) * 6,)](
        hidden_states,
        b1_desc,
        intermediate_cache1,
        stids,
        eids,
        npp,
        em,
        num_valid,
        hidden_states.stride(0),
        hidden_states.stride(1),
        intermediate_cache1.stride(1),
        intermediate_cache1.stride(2),
        N_C=_N_FULL,
        K_C=_K_DIM,
        TOP_K_C=_TOP_K,
        BM=128,
        BN=256,
        BK=64,
        GM=gm,
        num_warps=8,
        num_stages=4,
    )
    apply_moe_activation(
        MoEActivation.GELU_TANH,
        intermediate_cache2,
        intermediate_cache1.view(-1, _N_FULL),
    )
    b2_desc = _get_desc(w2, (1, 256, 64))
    _w2_tma_kernel[((em // bm) * 11,)](
        intermediate_cache2,
        b2_desc,
        intermediate_cache3,
        topk_weights,
        stids,
        eids,
        npp,
        em,
        num_valid,
        intermediate_cache2.stride(0),
        intermediate_cache2.stride(1),
        intermediate_cache3.stride(1),
        intermediate_cache3.stride(2),
        N_C=_K_DIM,
        K_C=_N_HALF,
        BM=128,
        BN=256,
        BK=64,
        GM=gm,
        CONTIG_IN=False,
        num_warps=8,
        num_stages=4,
    )
    if not skip_sum:
        ops.moe_sum(intermediate_cache3, output)


def min_triton_fast_m() -> int:
    return int(os.environ.get("VLLM_GEMMA4_26B_MOE_TRITON_MIN_M", "2"))
