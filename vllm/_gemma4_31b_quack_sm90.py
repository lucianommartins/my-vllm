# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper (sm_90a) CuTe DSL (`quack`) prefill dense BF16 GEMMs for Gemma 4 31B
attention projections (`slid_qkv`, `glob_qk`, `slid_o`, `glob_o`).

All dispatch rules are backed by strict interleaved AB/BA H100 GPU 1
microbenchmarks (falling back to cuBLAS on non-aligned M where cuBLAS wins):
  - slid_qkv (5376 -> 16384, 50L): -1.07ms@4k, -3.82ms@5k, -5.76ms@8k,
    -2.84ms@8200, -1.13ms@8208, -4.74ms@9k, -5.60ms@11k, -4.06ms@12k,
    -6.51ms@14k, -9.55ms@16k (eliminates +1.2..+3.7ms regressions on odd M)
  - glob_qk  (5376 -> 18432, 10L): -0.22ms@4k, -0.56ms@5k, -1.00ms@8k,
    -0.88ms@8208, -1.45ms@10k, -0.63ms@10580, -1.06ms@12k, -1.30ms@16k
  - slid_o   (8192 -> 5376,  50L): -1.79ms@4k, -1.38ms@4112, -3.45ms@8k,
    -3.71ms@10k, -2.44ms@12k, -3.09ms@16k (cuBLAS on 5290/6144/8208/10580)
  - glob_o   (16384 -> 5376, 10L): -0.72ms@4k, -0.62ms@4112, -1.55ms@8k,
    -1.48ms@10k, -0.69ms@12k, -1.06ms@16k (cuBLAS on 5290/6144/8208/10580)

Registered as a `torch.library.custom_op` (`vllm::gemma4_31b_attn_proj_prefill`)
so `torch.compile` and piecewise CUDAGraphs capture cleanly with zero graph breaks.
Kill-switch: VLLM_GEMMA4_31B_QUACK_ATTN_SM90=0.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import torch

_DISABLED = os.environ.get("VLLM_GEMMA4_31B_QUACK_ATTN_SM90", "1") == "0"

if not _DISABLED and "QUACK_CACHE_DIR" not in os.environ:
    _vllm_cache = os.environ.get("VLLM_CACHE_ROOT", "").strip()
    _qcache = os.path.join(_vllm_cache, "quack") if _vllm_cache else os.path.expanduser("~/.cache/vllm/quack")
    os.makedirs(_qcache, exist_ok=True)
    os.environ["QUACK_CACHE_DIR"] = _qcache

_INIT_LOCK = threading.Lock()
_WARMED_DEVS: set[int] = set()
_FAILED = False
_RUN_GEMM_EPI_PLAN: Any = None
# dev_idx -> (pp_128x192_21, pp_128x192_12, pp_192x128_12, pp_128x208_21)
_PLANS: dict[int, tuple[Any, ...]] = {}


def warmup_quack_attn_31b(device: int | torch.device | None = None) -> bool:
    global _FAILED, _RUN_GEMM_EPI_PLAN
    if _DISABLED or _FAILED or not torch.cuda.is_available():
        return False
    if device is None:
        dev_idx = torch.cuda.current_device()
    elif isinstance(device, torch.device):
        dev_idx = 0 if device.index is None else int(device.index)
    else:
        dev_idx = int(device)
    if dev_idx in _WARMED_DEVS:
        return True
    if torch.cuda.get_device_capability(dev_idx) != (9, 0):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False

    with _INIT_LOCK:
        if dev_idx in _WARMED_DEVS:
            return True
        if _FAILED:
            return False
        try:
            from quack.epilogue.frontend import run_gemm_epi_plan
            from quack.epilogue.library import linear_act_mod
            from quack.gemm_config import GemmConfig

            _RUN_GEMM_EPI_PLAN = run_gemm_epi_plan
            dev = torch.device("cuda", dev_idx)
            with torch.cuda.device(dev_idx):
                mod_plain = linear_act_mod(
                    None,
                    gated=False,
                    has_c=False,
                    has_rowvec=False,
                    has_colvec=False,
                    sr=False,
                    has_alpha=False,
                )
                cfgs = (
                    GemmConfig(tile_m=128, tile_n=192, pingpong=True, is_dynamic_persistent=False, cluster_m=2, cluster_n=1, device_capacity=9),
                    GemmConfig(tile_m=128, tile_n=192, pingpong=True, is_dynamic_persistent=False, cluster_m=1, cluster_n=2, device_capacity=9),
                    GemmConfig(tile_m=192, tile_n=128, pingpong=True, is_dynamic_persistent=False, cluster_m=1, cluster_n=2, device_capacity=9),
                    GemmConfig(tile_m=128, tile_n=208, pingpong=True, is_dynamic_persistent=False, cluster_m=2, cluster_n=1, device_capacity=9),
                    GemmConfig(tile_m=128, tile_n=192, pingpong=True, is_dynamic_persistent=False, cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=9),
                    GemmConfig(tile_m=192, tile_n=128, pingpong=True, is_dynamic_persistent=False, cluster_m=1, cluster_n=2, max_swizzle_size=16, device_capacity=9),
                    GemmConfig(tile_m=192, tile_n=128, pingpong=True, is_dynamic_persistent=False, cluster_m=1, cluster_n=2, max_swizzle_size=32, device_capacity=9),
                    GemmConfig(tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=False, cluster_m=1, cluster_n=2, device_capacity=9),
                )
                xp = torch.empty((1024, 5376), dtype=torch.bfloat16, device=dev)
                wp = torch.empty((16384, 5376), dtype=torch.bfloat16, device=dev)
                op = torch.empty((1024, 16384), dtype=torch.bfloat16, device=dev)
                wpt = wp.t()
                _PLANS[dev_idx] = tuple(
                    mod_plain.plan(xp, wpt, out={"mAuxOut": op}, config=c) for c in cfgs
                )
                del xp, wp, op, wpt
                _WARMED_DEVS.add(dev_idx)
                return True
        except Exception:
            _FAILED = True
            return False


def _select_plan(plans: tuple[Any, ...], m: int, k: int, n: int) -> Any | None:
    (
        p_128x192_21,
        p_128x192_12,
        p_192x128_12,
        p_128x208_21,
        p_128x192_21_s16,
        p_192x128_12_s16,
        p_192x128_12_s32,
        p_co_128x256_12,
    ) = plans
    if k == 5376 and n == 16384:  # slid_qkv (50L)
        if m < 2048:
            return None
        if (m & 1023) == 0:
            if m == 2048:
                return p_128x208_21  # 14/14 -0.37 ms/50L vs cuBLAS
            if m == 3072:
                return p_192x128_12_s32  # 14/14 -1.95 ms/50L vs p_192x128_12
            if m == 4096:
                return p_128x192_21  # 14/14 -1.62 ms/50L (also 4x on M>=12288 chunk=4096!)
            if m == 9216:
                return p_192x128_12
            if m == 8192:
                return p_192x128_12_s16  # 14/14 -2.28 ms/50L
            if m == 14336:
                return p_128x192_21
            return p_128x208_21
        if m in (4097, 4224):
            return p_192x128_12_s32  # 4097: 14/14 -0.62; 4224: 14/14 -1.65 ms/50L
        if 4098 <= m <= 4116:
            return p_co_128x256_12  # 9..12/12 -0.49..-1.01 ms/50L across 4098..4116
        if m in (4160, 7296, 10592):
            return p_192x128_12  # 4160: 13/14 -1.42; 7296: 14/14 -3.87 ms/50L
        if m == 4504:
            return p_128x208_21  # 14/14 -1.45 ms/50L
        if m in (5248, 5504, 6272):
            return p_128x192_12  # 5248: -1.42, 5504: -0.93, 6272: -4.28 ms/50L
        if 8193 <= m <= 8224 or m == 8320:
            return p_192x128_12_s16  # 8193..8196: -2.97..-3.29; 8197..8200: -0.37..-0.84; 8213..8224: -4.83..-5.91; 8320: -4.38 ms/50L
        if 12289 <= m <= 12308 or 16385 <= m <= 16400:
            return p_192x128_12  # 12289..12308: -1.13..-2.28; 16385..16400: -2.38..-4.05 ms/50L
        return None
    if k == 5376 and n == 18432:  # glob_qk (10L, k_eq_v)
        if m < 2048:
            return None
        if (m & 1023) == 0:
            if m == 2048:
                return p_128x192_21_s16  # 13/14 -0.20 ms/10L vs cuBLAS
            if m in (5120, 10240):
                return p_128x208_21
            return p_128x192_21
        if 4097 <= m <= 4101 or 4111 <= m <= 4128 or m == 7296:
            return p_192x128_12_s32  # 13..14/14: 4098..4101 -0.28..-0.81 ms/10L vs s8
        if 4102 <= m <= 4110:
            return p_192x128_12
        if m in (4224, 5248, 8320):
            return p_192x128_12_s16  # 4224: -0.36, 5248: -0.72, 8320: -0.21 ms/10L
        if m < 5280:
            return None
        if 8201 <= m <= 8216:
            return p_192x128_12_s16  # 9..12/12 -0.03..-0.17 ms/10L vs p_192x128_12
        if 8193 <= m <= 8224 or 12289 <= m <= 12308 or 16385 <= m <= 16400:
            return p_192x128_12  # 12289..12304: -0.50..-0.56; 16385..16400: -0.47..-0.63 ms/10L
        if 10576 <= m <= 10608:
            return p_128x208_21
        return p_128x192_21
    if k == 8192 and n == 5376:  # slid_o (50L)
        if m < 3072:
            return None
        if (m & 1023) == 0:
            if m == 3072:
                return p_128x208_21  # 12/14 -0.10 ms/50L vs cuBLAS
            if m in (4096, 9216, 10240):
                return p_128x192_21  # 10240: 14/14 -1.48 ms/50L
            if m in (5120, 12288):
                return p_128x208_21
            if m in (7168, 8192, 14336, 16384):
                return p_128x192_21_s16  # 7168: 14/14 -1.01 ms/50L; 14336/16384: 14/14
            return None  # 6144, 11264 -> cuBLAS
        if 4097 <= m <= 4128 or 8193 <= m <= 8212 or m in (4224, 7296, 8224):
            return p_192x128_12  # 4224: -2.55, 7296: -2.82, 8224: -1.13, 8193..8200: -0.16 ms/50L
        if m == 4504:
            return p_128x192_21  # 14/14 -0.35 ms/50L
        if m == 5248:
            return p_128x192_12  # 14/14 -0.74 ms/50L
        if m in (8320, 16396):
            return p_128x192_21_s16  # 8320: 14/14 -4.79; 16396: 12/14 -0.66 ms/50L
        if 12292 <= m <= 12308:
            return p_128x192_12  # 12292..12308: -0.18..-2.05 ms/50L (12304: 10/10 -2.05)
        return None
    if k == 16384 and n == 5376:  # glob_o (10L)
        if m < 4096:
            return None
        if (m & 1023) == 0:
            if m in (4096, 8192, 14336, 16384):
                return p_128x192_21
            if m in (5120, 12288):
                return p_128x208_21
            if m == 7168:
                return p_128x192_21_s16  # 14/14 -0.44 ms/10L
            if m == 10240:
                return p_128x192_12
            if m == 9216:
                return p_192x128_12
            return None  # 6144, 11264 -> cuBLAS
        if 4097 <= m <= 4112 or m == 5248:
            return p_192x128_12  # 4097..4099: -0.87..-1.10; 4108: -0.69; 4111: -0.47; 5248: -0.13 ms/10L
        if 4113 <= m <= 4128 or m in (7296, 8320):
            return p_128x192_12  # 7296: -0.98; 8320: -1.73 ms/10L
        if m == 4224:
            return p_192x128_12_s32  # 14/14 -0.88 ms/10L
        if m == 12304:
            return p_128x192_12  # 10/10 -0.50 ms/10L
        return None
    return None


def try_quack_attn_proj_31b(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor | None:
    if _DISABLED or _FAILED:
        return None
    m = x.shape[0]
    if m < 2048:
        return None
    k = x.shape[1]
    n = weight.shape[0]
    if (
        x.ndim != 2
        or weight.ndim != 2
        or weight.shape[1] != k
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or (x.data_ptr() & 15) != 0
        or (weight.data_ptr() & 15) != 0
    ):
        return None
    dev_idx = x.device.index
    plans = _PLANS.get(dev_idx)
    if plans is None:
        return None
    plan = _select_plan(plans, m, k, n)
    if plan is None:
        return None
    if out is None:
        out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    elif (
        out.shape != (m, n)
        or out.dtype != torch.bfloat16
        or out.device != x.device
        or not out.is_contiguous()
        or (out.data_ptr() & 15) != 0
    ):
        return None
    _RUN_GEMM_EPI_PLAN(plan.gemm_plan, x, weight.t(), None, None, {"mAuxOut": out})
    return out
