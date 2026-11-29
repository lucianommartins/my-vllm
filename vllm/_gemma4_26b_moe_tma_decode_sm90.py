# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper SM90a (NVIDIA H100) zero-padding TMA+WGMMA fused MoE decode v4 kernel (+ fused 2-way top8+group_tiles_tma for 2<=M<=16)
for Gemma 4 26B-A4B (E=128, H=2816, I=704, W1=1408, topk=8, 2 <= M <= 160).

Upgrades over v2 (`_gemma4_26b_moe_tma_decode_sm90_v2.py`, 100% 0-ULP BIT-EXACT!):
  -3. (v8, 0-ULP bit-exact, funcs=6, STACK=0, LDL=0, STL=0):
      - Unified distributed parallel `cache3` pad-zeroing for ALL `2 <= M <= 160`:
        both `routing_128_top8_and_group_tma_v8_kernel` (`M<=16`, 1 atomic per
        padded token) and `group_tiles_tma_v8_kernel` (`M>16` / `skip_group=False`)
        record invalid slot indices (`e < 0 || e >= kE`) into
        `meta[kMPadSlots=4096..]` and unconditionally store `meta[kMPadCnt=4095]`.
        Eliminates the 1-CTA serial `cache3` zeroing loop in `group_tiles_tma_v3`;
        all `44 * (gridDim.y - num_tiles)` idle CTAs in `w2_tma64` zero padded
        slots in parallel while `w13` executes via PDL (`-72..-2,646 us/30L`,
        `160/160` wins on padded `M=24..160`; zero overhead on active tiles).
      - Enables `CU_TENSOR_MAP_L2_PROMOTION_L2_256B` on `tma_w2` for `9 <= M <= 96`
        (`total_slots > 64 && total_slots <= 768`; `NONE` outside).
      - Earlier `pdl_launch()` at `ki == 4` (was `ki == 7`) in `w2_tma64_s8c_u8_v8_kernel`
        (`14/14` full-chain wins across `M=2..96` w/ `post_ffn_fused_moesum_2816`).
  -2. (v7, 0-ULP bit-exact, funcs=6 [down from 7!], STACK=0, LDL=0, STL=0):
      - `pad_mask`-aware `routing_128_top8_and_group_tma_v7_kernel` with early
        `pdl_launch()` immediately after `pdl_wait(gating_in)` (fixes the live
        nsys bug where `get_moe_padding_mask(M)` is non-None inside every full
        CUDAGraph, causing 0/5,280 fused calls in v6/v6_r2!).
      - Writes `topk_ids=-1, topk_weights=0.0f` for `pad_mask[tok]==true` and
        stores `uint32_t pad_bits` in `meta[kMPadMask=8191]`. When `pad_bits!=0`,
        the guaranteed-idle `tile == num_tiles` CTA in `w2_tma64_s8c_u8_v8_kernel`
        zeroes `cache3` for padded slots across all 44 `blockIdx.x` tiles before
        `pdl_launch()` (zero extra instructions on the active `tile < num_tiles`
        fast path; `group_tiles_tma_v3_kernel` resets `meta[kMPadMask]=0`).
      - Removes dead `w2_tma128_s5_ev1_v3_kernel` (retains `use_w2_128` ABI arg;
        `w2_tma64_s8c_u8_v6` wins across all `M=2..160`), shrinking `.so` from
        7 -> 6 kernels and cutting cold compile time.
  -1. (v6, 0-ULP bit-exact, funcs=7, STACK=0, LDL=0, STL=0):
      - Early TMA prologue in `w13_tma64_s5_ev1_v6_kernel`: `tid == 0` fires
        all 4 initial `W_gate` + `W_up` TMA prefetches (`s = 0..3`) before
        `s_slot`/`s_tok` global loads and `__syncthreads()`.
      - `w2_tma64_s8c_u8_v8_kernel<bool EARLY_TMA>`: keeps 3-CTA/SM `74,752 B`
        compact stage layout (`8x9,216 B` for `cnt<=8`, `7x10,240 B` for
        `cnt=9..16`), prefetches all `8/8` (`7/7`) TMA weight stages before
        `pdl_wait(inter_in)`, fully unrolls `K_ITERS=11` with compile-time
        mbarrier parity (`w2_tail_n8` / `w2_tail_n16`), skips `cp_commit`/
        `cp_wait` on warps 2 & 3 (`r_base >= 8`) in `n8`, and omits tail
        `wgmma_wait<1>()` and dummy `cp_commit()`. Dispatches `EARLY_TMA=true`
        for `M <= 8` (`total_slots <= 64`, all tiles `n8`) and `EARLY_TMA=false`
        for `M >= 9`.
  0. (v5, 0-ULP bit-exact, funcs=6==6, STACK=0, LDL=0, STL=0):
     - Non-volatile `asm("tanh.approx.f32 ...")` in `gelu_tanh_mul_exact` (lets
       nvcc overlap SFU `MUFU.TANH` across the 4/8 elements/thread in `w13`).
     - Compact 3-CTA/SM `w2_tma64_s8c_ev1_v5_kernel` (`74,752 B` dyn SMEM):
       `8` compact stages x `(64+8)*64*2 = 9,216 B` (`9x1024 B`, 128B-swizzle
       aligned) for `cnt <= 8` + `7` full stages x `(64+16)*64*2 = 10,240 B`
       (`10x1024 B`) for `cnt = 9..16`, with early `pdl_launch()` at `ki == 7`
       (once all 11 K-tile TMAs are issued).
  1. Early `w13` `griddepcontrol.launch_dependents` immediately after
     `pdl_wait(meta_in)` + `tile >= meta[kMNum]` check: lets freed SMs on
     `w13`'s tail wave launch `w2` CTAs and execute `4`-stage TMA `w2` weight
     prefetches concurrently before `pdl_wait(inter_in)` (-45..-91 us/step!).
  2. Asymmetric TMA L2 promotion (`w13`: `L2_256B` matching exact 256B-aligned
     `kH=2816` rows = 22x256B; `w2`: `L2_PROMOTION_NONE` avoiding sector
     over-fetch & L2 thrash on odd `kI=704` rows = 11x128B, -10..-105 us/step!).
  3. Micro-arch cleanups: pre-`pdl_wait` `s_cnt=0` in `group_tiles` &
     `mbar_init`+`fence` in `w13`, incremental `st/nst/ph` (eliminating inner-loop
     `ki % 5` / `ki / 5` integer division), bank-conflict-free `OUT_STRIDE = 72`
     (replacing 64), and `use_w2_128 = (M >= 144)` (so 52 KB `w2_64` co-schedules
     cleanly alongside 93 KB `w13` during early PDL overlap).

Disable fallback toggle: `VLLM_GEMMA4_26B_MOE_TMA_DECODE=0`.
"""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import os
import sys
from typing import Any

import torch

_E = 128
_H = 2816
_N_HALF = 704
_W1_N = 1408
_TOPK = 8
_MIN_M = 2
_MAX_M = int(os.environ.get("VLLM_GEMMA4_26B_MOE_TMA_DECODE_MAX_M", "192"))
_META_LEN = 8192  # 1 + 3*240 + 192*8 = 2257 ints << 4095; 4096 + 192*8 = 5632 << 8192

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <mutex>
#include <unordered_map>

namespace gemma4_moe_tma_decode_sm90_v4 {

constexpr int kE = 128, kH = 2816, kH8 = 352, kI = 704, kW1 = 1408;
constexpr int kMaxTilesCap = 240;  // exact worst-case for M=224: 128 + (224*8)/16 = 240
constexpr int kMNum = 0;
constexpr int kME = 1;
constexpr int kMOff = 1 + kMaxTilesCap;
constexpr int kMCnt = 1 + 2 * kMaxTilesCap;
constexpr int kMSlots = 1 + 3 * kMaxTilesCap;
constexpr int kMPadCnt = 4095;    // kMSlots + 224*8 = 2513 << 4095
constexpr int kMPadSlots = 4096;  // 4096 + 224*8 = 5888 << _META_LEN=8192

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int swz128_off(int r, int c_v8) {
    return (r * 8 + (c_v8 ^ (r & 7))) * 8;
}
__device__ __forceinline__ void cp_ca_zero(void* dst, const void* src, int valid) {
    int sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ __nv_bfloat16 gelu_tanh_mul_exact(float g_f, float u_f) {
    constexpr float kBeta = 0.7978845834732056f;
    constexpr float kKappa = 0.044714998453855515f;
    float gb = __bfloat162float(__float2bfloat16_rn(g_f));
    float ub = __bfloat162float(__float2bfloat16_rn(u_f));
    float inner = kBeta * (gb + kKappa * gb * gb * gb);
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(inner));
    float act_b = __bfloat162float(__float2bfloat16_rn(0.5f * gb * (1.0f + th)));
    return __float2bfloat16_rn(act_b * ub);
}
__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}
template <typename T>
__device__ __forceinline__ const T* pdl_wait(const T* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" : "+l"(p) :: "memory");
#endif
    return p;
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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbar_init(uint64_t* mbar, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(mbar)), "r"(cnt));
}
__device__ __forceinline__ void mbar_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(smem_u32(mbar)), "r"(tx_bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* mbar, uint32_t phase) {
    uint32_t a = smem_u32(mbar);
    asm volatile("{\n.reg .pred P1;\nL_W:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n@!P1 bra L_W;\n}\n"
                 :: "r"(a), "r"(phase) : "memory");
}
__device__ __forceinline__ uint64_t make_ev1() {
    uint64_t h;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(h));
    return h;
}
__device__ __forceinline__ void tma_3d_ev1(
    void* dst, const CUtensorMap* desc, uint64_t* mbar,
    int32_t c0, int32_t c1, int32_t c2, uint64_t hint) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%3, %4, %5}], [%2], %6;\n"
        :: "r"(smem_u32(dst)), "l"(reinterpret_cast<uint64_t>(desc)), "r"(smem_u32(mbar)),
           "r"(c0), "r"(c1), "r"(c2), "l"(hint) : "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void bar_wg(int wg) {
    if (wg == 0) asm volatile("bar.sync 2, 128;\n" ::: "memory");
    else asm volatile("bar.sync 3, 128;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence_acc4(float (&d)[4]) {
    asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) :: "memory");
}
__device__ __forceinline__ void wgmma_fence_acc8(float (&d)[8]) {
    asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
                      "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) :: "memory");
}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n8k64_ss(float (&d)[4], uint32_t da_lo, uint32_t db_lo) {
    wgmma_fence_acc4(d);
    asm volatile(
        "{\n.reg .u32 a0, b0, hi;\n.reg .u64 ta, tb;\n"
        "mov.u32 hi, 0x40000040;\nmov.u32 a0, %4;\nmov.u32 b0, %5;\n"
        "wgmma.fence.sync.aligned;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, ta, tb, %6, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, ta, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, ta, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, ta, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc4(d);
}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n8k64_dual_ss(
    float (&dg)[4], float (&du)[4], uint32_t dag_lo, uint32_t dau_lo, uint32_t db_lo) {
    wgmma_fence_acc4(dg); wgmma_fence_acc4(du);
    asm volatile(
        "{\n.reg .u32 ag, au, b0, hi;\n.reg .u64 tg, tu, tb;\n"
        "mov.u32 hi, 0x40000040;\nmov.u32 ag, %8;\nmov.u32 au, %9;\nmov.u32 b0, %10;\n"
        "wgmma.fence.sync.aligned;\n"
        "mov.b64 tg, {ag, hi}; mov.b64 tu, {au, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, tg, tb, %11, 1, 1, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%4,%5,%6,%7}, tu, tb, %11, 1, 1, 0, 0;\n"
        "add.u32 ag, ag, 2; add.u32 au, au, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 tg, {ag, hi}; mov.b64 tu, {au, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, tg, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%4,%5,%6,%7}, tu, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 ag, ag, 2; add.u32 au, au, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 tg, {ag, hi}; mov.b64 tu, {au, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, tg, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%4,%5,%6,%7}, tu, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 ag, ag, 2; add.u32 au, au, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 tg, {ag, hi}; mov.b64 tu, {au, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, tg, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%4,%5,%6,%7}, tu, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(dg[0]), "+f"(dg[1]), "+f"(dg[2]), "+f"(dg[3]),
          "+f"(du[0]), "+f"(du[1]), "+f"(du[2]), "+f"(du[3])
        : "r"(dag_lo), "r"(dau_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc4(dg); wgmma_fence_acc4(du);
}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n16k64_ss(float (&d)[8], uint32_t da_lo, uint32_t db_lo) {
    wgmma_fence_acc8(d);
    asm volatile(
        "{\n.reg .u32 a0, b0, hi;\n.reg .u64 ta, tb;\n"
        "mov.u32 hi, 0x40000040;\nmov.u32 a0, %8;\nmov.u32 b0, %9;\n"
        "wgmma.fence.sync.aligned;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, ta, tb, %10, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, ta, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, ta, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 a0, a0, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 ta, {a0, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, ta, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(da_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc8(d);
}
template <int SD0>
__device__ __forceinline__ void wgmma_m64n16k64_dual_ss(
    float (&dg)[8], float (&du)[8], uint32_t dag_lo, uint32_t dau_lo, uint32_t db_lo) {
    wgmma_fence_acc8(dg); wgmma_fence_acc8(du);
    asm volatile(
        "{\n.reg .u32 ag, au, b0, hi;\n.reg .u64 tg, tu, tb;\n"
        "mov.u32 hi, 0x40000040;\nmov.u32 ag, %16;\nmov.u32 au, %17;\nmov.u32 b0, %18;\n"
        "wgmma.fence.sync.aligned;\n"
        "mov.b64 tg, {ag, hi}; mov.b64 tu, {au, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, tg, tb, %19, 1, 1, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, tu, tb, %19, 1, 1, 0, 0;\n"
        "add.u32 ag, ag, 2; add.u32 au, au, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 tg, {ag, hi}; mov.b64 tu, {au, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, tg, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, tu, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 ag, ag, 2; add.u32 au, au, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 tg, {ag, hi}; mov.b64 tu, {au, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, tg, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, tu, tb, 1, 1, 1, 0, 0;\n"
        "add.u32 ag, ag, 2; add.u32 au, au, 2; add.u32 b0, b0, 2;\n"
        "mov.b64 tg, {ag, hi}; mov.b64 tu, {au, hi}; mov.b64 tb, {b0, hi};\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, tg, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%8,%9,%10,%11,%12,%13,%14,%15}, tu, tb, 1, 1, 1, 0, 0;\n"
        "wgmma.commit_group.sync.aligned;\n}\n"
        : "+f"(dg[0]), "+f"(dg[1]), "+f"(dg[2]), "+f"(dg[3]),
          "+f"(dg[4]), "+f"(dg[5]), "+f"(dg[6]), "+f"(dg[7]),
          "+f"(du[0]), "+f"(du[1]), "+f"(du[2]), "+f"(du[3]),
          "+f"(du[4]), "+f"(du[5]), "+f"(du[6]), "+f"(du[7])
        : "r"(dag_lo), "r"(dau_lo), "r"(db_lo), "n"(SD0) : "memory");
    wgmma_fence_acc8(dg); wgmma_fence_acc8(du);
}
#endif


__device__ __forceinline__ uint32_t warp_redux_min_u32(uint32_t v) {
    uint32_t r;
    asm volatile("redux.sync.min.u32 %0, %1, 0xffffffff;\n" : "=r"(r) : "r"(v));
    return r;
}
__device__ __forceinline__ uint32_t f32_to_desc_key(float x) {
    uint32_t bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? bits : (bits ^ 0x7FFFFFFFu);
}
__device__ __forceinline__ float desc_key_to_f32(uint32_t key) {
    uint32_t bits = (key & 0x80000000u) ? key : (key ^ 0x7FFFFFFFu);
    return __uint_as_float(bits);
}

template <int THREADS>
__global__ __launch_bounds__(THREADS)
void routing_128_top8_and_group_tma_v8_kernel(
    float* __restrict__ topk_weights,
    int32_t* __restrict__ topk_ids,
    int* __restrict__ meta,
    const float* __restrict__ gating_in,
    const void* __restrict__ per_expert_scale,
    const bool* __restrict__ pad_mask,
    bool scale_is_bf16,
    int M) {
    constexpr int WARPS = THREADS / 32;
    __shared__ float s_sc[128];
    __shared__ int s_cnt[kE], s_cur[kE], s_wc[4], s_wt[4];
    __shared__ int32_t s_ids[16 * 8];
    __shared__ int s_pad_cnt;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    if (tid < kE) {
        s_cnt[tid] = 0;
        s_sc[tid] = scale_is_bf16
            ? __bfloat162float(static_cast<const __nv_bfloat16*>(per_expert_scale)[tid])
            : static_cast<const float*>(per_expert_scale)[tid];
    }
    if (tid == 0) s_pad_cnt = 0;
    __syncthreads();

    const float* logits = pdl_wait(gating_in);
    pdl_launch();
    if (wid < M && wid < WARPS) {
        bool is_pad = (pad_mask != nullptr) && pad_mask[wid];
        if (is_pad) {
            int p_base = 0;
            if (lane == 0) p_base = atomicAdd(&s_pad_cnt, 8);
            p_base = __shfl_sync(0xffffffffu, p_base, 0);
            if (lane < 8) {
                int slot = wid * 8 + lane;
                topk_ids[slot] = -1;
                topk_weights[slot] = 0.0f;
                s_ids[slot] = -1;
                meta[kMPadSlots + p_base + lane] = slot;
            }
        } else {
            float4 lv = reinterpret_cast<const float4*>(logits + static_cast<int64_t>(wid) * 128)[lane];
            uint32_t k0 = f32_to_desc_key(lv.x), k1 = f32_to_desc_key(lv.y);
            uint32_t k2 = f32_to_desc_key(lv.z), k3 = f32_to_desc_key(lv.w);
            float my_top_val = 0.0f, max_l = 0.0f;
            int32_t my_top_id = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t m01 = (k0 < k1) ? k0 : k1, m23 = (k2 < k3) ? k2 : k3;
                uint32_t lm = (m01 < m23) ? m01 : m23;
                uint32_t best = warp_redux_min_u32(lm);
                unsigned mask = __ballot_sync(0xffffffffu, lm == best);
                int win_lane = __ffs(mask) - 1;
                int my_j = (k0 == best) ? 0 : ((k1 == best) ? 1 : ((k2 == best) ? 2 : 3));
                int win_j = __shfl_sync(0xffffffffu, my_j, win_lane);
                float bv = desc_key_to_f32(best);
                if (k == 0) max_l = bv;
                if (lane == k) { my_top_id = win_lane * 4 + win_j; my_top_val = bv; }
                if (lane == win_lane) {
                    if (my_j == 0) k0 = 0xFFFFFFFFu;
                    else if (my_j == 1) k1 = 0xFFFFFFFFu;
                    else if (my_j == 2) k2 = 0xFFFFFFFFu;
                    else k3 = 0xFFFFFFFFu;
                }
            }
            float raw_exp = (lane < 8) ? exp2f((my_top_val - max_l) * 1.4426950408889634f) : 0.0f;
            float renorm_raw = raw_exp;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                renorm_raw += __shfl_xor_sync(0xffffffffu, renorm_raw, off, 32);
            }
            float inv_renorm = (renorm_raw > 0.0f) ? (1.0f / renorm_raw) : 1.0f;
            if (lane < 8) {
                int slot = wid * 8 + lane;
                topk_ids[slot] = my_top_id;
                topk_weights[slot] = raw_exp * inv_renorm * s_sc[my_top_id];
                s_ids[slot] = my_top_id;
                atomicAdd(&s_cnt[my_top_id], 1);
            }
        }
    }
    __syncthreads();

    int c = 0, nt = 0, ic = 0, it = 0;
    if (tid < kE) {
        c = s_cnt[tid]; nt = (c + 15) >> 4; ic = c; it = nt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int vc = __shfl_up_sync(0xffffffffu, ic, o);
            int vt = __shfl_up_sync(0xffffffffu, it, o);
            if ((tid & 31) >= o) { ic += vc; it += vt; }
        }
        if ((tid & 31) == 31) { s_wc[tid >> 5] = ic; s_wt[tid >> 5] = it; }
    }
    __syncthreads();

    if (tid < kE) {
        int bc = 0, bt = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (w < (tid >> 5)) { bc += s_wc[w]; bt += s_wt[w]; }
        int off = bc + ic - c, t0 = bt + it - nt;
        s_cur[tid] = off;
        for (int k = 0; k < nt; ++k) {
            meta[kME + t0 + k] = tid;
            meta[kMOff + t0 + k] = off + k * 16;
            meta[kMCnt + t0 + k] = min(16, c - k * 16);
        }
        if (tid == kE - 1) {
            meta[kMNum] = t0 + nt;
            meta[kMPadCnt] = s_pad_cnt;
        }
    }
    __syncthreads();

    int total_slots = M * 8;
    if (tid < total_slots) {
        int e = s_ids[tid];
        if (e >= 0) meta[kMSlots + atomicAdd(&s_cur[e], 1)] = tid;
    }
}

__global__ __launch_bounds__(256)
void group_tiles_tma_v8_kernel(
    int* __restrict__ meta,
    const int32_t* __restrict__ topk_ids,
    int total_slots) {
    __shared__ int s_cnt[kE], s_cur[kE], s_wc[4], s_wt[4], s_pad_cnt;
    const int tid = threadIdx.x;
    if (tid < kE) s_cnt[tid] = 0;
    if (tid == 0) s_pad_cnt = 0;
    __syncthreads();

    const int32_t* ids = pdl_wait(topk_ids);
    for (int i = tid; i < total_slots; i += 256) {
        int e = ids[i];
        if (e >= 0 && e < kE) {
            atomicAdd(&s_cnt[e], 1);
        } else {
            int p = atomicAdd(&s_pad_cnt, 1);
            meta[kMPadSlots + p] = i;
        }
    }
    __syncthreads();

    int c = 0, nt = 0, ic = 0, it = 0;
    if (tid < kE) {
        c = s_cnt[tid]; nt = (c + 15) >> 4; ic = c; it = nt;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int vc = __shfl_up_sync(0xffffffffu, ic, o);
            int vt = __shfl_up_sync(0xffffffffu, it, o);
            if ((tid & 31) >= o) { ic += vc; it += vt; }
        }
        if ((tid & 31) == 31) { s_wc[tid >> 5] = ic; s_wt[tid >> 5] = it; }
    }
    __syncthreads();

    if (tid < kE) {
        int bc = 0, bt = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) if (w < (tid >> 5)) { bc += s_wc[w]; bt += s_wt[w]; }
        int off = bc + ic - c, t0 = bt + it - nt;
        s_cur[tid] = off;
        for (int k = 0; k < nt; ++k) {
            meta[kME + t0 + k] = tid;
            meta[kMOff + t0 + k] = off + k * 16;
            meta[kMCnt + t0 + k] = min(16, c - k * 16);
        }
        if (tid == kE - 1) {
            meta[kMNum] = t0 + nt;
            meta[kMPadCnt] = s_pad_cnt;
        }
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        int e = ids[i];
        if (e >= 0 && e < kE) meta[kMSlots + atomicAdd(&s_cur[e], 1)] = i;
    }
    pdl_launch();
}

template <bool SKIP_WAIT = false>
__global__ __launch_bounds__(128)
void w13_tma64_s5_ev1_v6_kernel(
    __nv_bfloat16* __restrict__ inter,
    const __nv_bfloat16* __restrict__ x,
    const __grid_constant__ CUtensorMap tma_w1,
    const int* __restrict__ meta_in) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int STAGES = 5, BK = 64, K_ITERS = kH / BK, OUT_STRIDE = 72;
    constexpr int STAGE_ELEMS = (64 + 64 + 16) * 64;
    constexpr uint32_t STAGE_STEP = (STAGE_ELEMS * 2) >> 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n_base = blockIdx.x * 64;

    __shared__ int s_tok[16], s_slot[16];
    __shared__ alignas(8) uint64_t mbar[STAGES];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) mbar_init(&mbar[s], 1);
        mbar_fence_init();
    }
    const int* meta = SKIP_WAIT ? meta_in : pdl_wait(meta_in);
    pdl_launch();  // meta is finalized; let freed tail-wave SMs start w2 TMA weight prefetch!
    const int tile = blockIdx.y;
    if (tile >= meta[kMNum]) return;

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    const uint32_t s_base_u32 = smem_u32(s_base);
    const uint32_t dg0 = (s_base_u32 >> 4) & 0x3FFFu;
    const uint32_t du0 = ((s_base_u32 + 64u * 64u * 2u) >> 4) & 0x3FFFu;
    const uint32_t dx0 = ((s_base_u32 + 128u * 64u * 2u) >> 4) & 0x3FFFu;
    const uint64_t hint = make_ev1();

    const int e = meta[kME + tile], off = meta[kMOff + tile], cnt = meta[kMCnt + tile];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            __nv_bfloat16* sg = s_base + s * STAGE_ELEMS;
            mbar_expect_tx(&mbar[s], 16384u);
            tma_3d_ev1(sg, &tma_w1, &mbar[s], s * BK, n_base, e, hint);
            tma_3d_ev1(sg + 4096, &tma_w1, &mbar[s], s * BK, n_base + kI, e, hint);
        }
    }
    if (tid < 16) {
        if (tid < cnt) { int sl = meta[kMSlots + off + tid]; s_slot[tid] = sl; s_tok[tid] = sl >> 3; }
        else { s_slot[tid] = -1; s_tok[tid] = 0; }
    }
    __syncthreads();

    const int c_v8 = tid & 7, r_base = tid >> 3, valid_x = (r_base < cnt) ? 1 : 0, tok_x = s_tok[r_base];

    auto issue = [&](int st, int k0, bool n8) {
        __nv_bfloat16* sg = s_base + st * STAGE_ELEMS;
        if (tid == 0) {
            mbar_expect_tx(&mbar[st], 16384u);
            tma_3d_ev1(sg, &tma_w1, &mbar[st], k0, n_base, e, hint);
            tma_3d_ev1(sg + 4096, &tma_w1, &mbar[st], k0, n_base + kI, e, hint);
        }
        if (!n8 || r_base < 8) {
            cp_ca_zero(sg + 8192 + swz128_off(r_base, c_v8),
                       &x[static_cast<int64_t>(tok_x) * kH + k0 + c_v8 * 8], valid_x);
        }
        cp_commit();
    };

    if (cnt <= 8) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (r_base < 8) {
                cp_ca_zero(s_base + s * STAGE_ELEMS + 8192 + swz128_off(r_base, c_v8),
                           &x[static_cast<int64_t>(tok_x) * kH + s * BK + c_v8 * 8], valid_x);
            }
            cp_commit();
        }
        float acc_g[4], acc_u[4];
        mbar_wait(&mbar[0], 0); cp_wait<3>(); __syncthreads();
        wgmma_m64n8k64_dual_ss<0>(acc_g, acc_u, dg0, du0, dx0);
        issue(4, 4 * BK, true);
        int st = 1, nst = 0, ph = 0;
        for (int ki = 1; ki < K_ITERS; ++ki) {
            mbar_wait(&mbar[st], ph); cp_wait<3>(); __syncthreads();
            uint32_t dof = static_cast<uint32_t>(st) * STAGE_STEP;
            wgmma_m64n8k64_dual_ss<1>(acc_g, acc_u, dg0 + dof, du0 + dof, dx0 + dof);
            int nki = ki + 4;
            if (nki < K_ITERS) { wgmma_wait<1>(); issue(nst, nki * BK, true); if (++nst == 5) nst = 0; }
            else cp_commit();
            if (++st == 5) { st = 0; ph ^= 1; }
        }
        cp_wait<0>(); wgmma_wait<0>(); wgmma_fence_acc4(acc_g); wgmma_fence_acc4(acc_u); __syncthreads();
        __nv_bfloat16* s_out = s_base;
        int row0 = warp * 16 + (lane >> 2), row1 = row0 + 8, c = (lane & 3) * 2;
        s_out[(c + 0) * OUT_STRIDE + row0] = gelu_tanh_mul_exact(acc_g[0], acc_u[0]);
        s_out[(c + 1) * OUT_STRIDE + row0] = gelu_tanh_mul_exact(acc_g[1], acc_u[1]);
        s_out[(c + 0) * OUT_STRIDE + row1] = gelu_tanh_mul_exact(acc_g[2], acc_u[2]);
        s_out[(c + 1) * OUT_STRIDE + row1] = gelu_tanh_mul_exact(acc_g[3], acc_u[3]);
        __syncthreads();
        if (valid_x) {
            *reinterpret_cast<int4*>(&inter[static_cast<int64_t>(s_slot[r_base]) * kI + n_base + c_v8 * 8]) =
                *reinterpret_cast<const int4*>(&s_out[r_base * OUT_STRIDE + c_v8 * 8]);
        }
        return;
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        cp_ca_zero(s_base + s * STAGE_ELEMS + 8192 + swz128_off(r_base, c_v8),
                   &x[static_cast<int64_t>(tok_x) * kH + s * BK + c_v8 * 8], valid_x);
        cp_commit();
    }
    float acc_g[8], acc_u[8];
    mbar_wait(&mbar[0], 0); cp_wait<3>(); __syncthreads();
    wgmma_m64n16k64_dual_ss<0>(acc_g, acc_u, dg0, du0, dx0);
    issue(4, 4 * BK, false);
    int st = 1, nst = 0, ph = 0;
    for (int ki = 1; ki < K_ITERS; ++ki) {
        mbar_wait(&mbar[st], ph); cp_wait<3>(); __syncthreads();
        uint32_t dof = static_cast<uint32_t>(st) * STAGE_STEP;
        wgmma_m64n16k64_dual_ss<1>(acc_g, acc_u, dg0 + dof, du0 + dof, dx0 + dof);
        int nki = ki + 4;
        if (nki < K_ITERS) { wgmma_wait<1>(); issue(nst, nki * BK, false); if (++nst == 5) nst = 0; }
        else cp_commit();
        if (++st == 5) { st = 0; ph ^= 1; }
    }
    cp_wait<0>(); wgmma_wait<0>(); wgmma_fence_acc8(acc_g); wgmma_fence_acc8(acc_u); __syncthreads();
    __nv_bfloat16* s_out = s_base;
    int row0 = warp * 16 + (lane >> 2), row1 = row0 + 8;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int c = j * 8 + (lane & 3) * 2;
        s_out[(c + 0) * OUT_STRIDE + row0] = gelu_tanh_mul_exact(acc_g[4 * j + 0], acc_u[4 * j + 0]);
        s_out[(c + 1) * OUT_STRIDE + row0] = gelu_tanh_mul_exact(acc_g[4 * j + 1], acc_u[4 * j + 1]);
        s_out[(c + 0) * OUT_STRIDE + row1] = gelu_tanh_mul_exact(acc_g[4 * j + 2], acc_u[4 * j + 2]);
        s_out[(c + 1) * OUT_STRIDE + row1] = gelu_tanh_mul_exact(acc_g[4 * j + 3], acc_u[4 * j + 3]);
    }
    __syncthreads();
    if (valid_x) {
        *reinterpret_cast<int4*>(&inter[static_cast<int64_t>(s_slot[r_base]) * kI + n_base + c_v8 * 8]) =
            *reinterpret_cast<const int4*>(&s_out[r_base * OUT_STRIDE + c_v8 * 8]);
    }
#endif
}

template <int KI>
__device__ __forceinline__ void w2_tail_n8_v6(
    float (&acc)[4], uint64_t* mbar, uint32_t dw0, uint32_t dx0, uint32_t ss8, int r_base) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int st = KI & 7;
    constexpr uint32_t ph = (KI >= 8) ? 1u : 0u;
    mbar_wait(&mbar[st], ph);
    if (r_base < 8) cp_wait<10 - KI>();
    __syncthreads();
    uint32_t dof = static_cast<uint32_t>(st) * ss8;
    wgmma_m64n8k64_ss<1>(acc, dw0 + dof, dx0 + dof);
    if constexpr (KI == 4) pdl_launch();
    if constexpr (KI + 1 < 11) {
        w2_tail_n8_v6<KI + 1>(acc, mbar, dw0, dx0, ss8, r_base);
    }
#endif
}

template <int KI>
__device__ __forceinline__ void w2_tail_n16_v6(
    float (&acc)[8], uint64_t* mbar, uint32_t dw0, uint32_t dx0, uint32_t ss16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr int st = (KI < 7) ? KI : (KI - 7);
    constexpr uint32_t ph = (KI >= 7) ? 1u : 0u;
    mbar_wait(&mbar[st], ph);
    cp_wait<10 - KI>();
    __syncthreads();
    uint32_t dof = static_cast<uint32_t>(st) * ss16;
    wgmma_m64n16k64_ss<1>(acc, dw0 + dof, dx0 + dof);
    if constexpr (KI + 1 < 11) {
        w2_tail_n16_v6<KI + 1>(acc, mbar, dw0, dx0, ss16);
    }
#endif
}

template <bool EARLY_TMA>
__global__ __launch_bounds__(128)
void w2_tma64_s8c_u8_v8_kernel(
    __nv_bfloat16* __restrict__ cache3,
    const __nv_bfloat16* __restrict__ inter_in,
    const __grid_constant__ CUtensorMap tma_w2,
    const float* __restrict__ topk_weights,
    const int* __restrict__ meta) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const int tile = blockIdx.y;
    const int num_tiles = meta[kMNum];
    if (tile >= num_tiles) {
        const int n_pad = meta[kMPadCnt];
        if (n_pad > 0) {
            const int idle_id = tile - num_tiles;
            const int n_idle = static_cast<int>(gridDim.y) - num_tiles;
            const int r = threadIdx.x >> 3;
            const int c8 = (threadIdx.x & 7) * 8;
            const int n_base_z = blockIdx.x * 64;
            const int4 z = make_int4(0, 0, 0, 0);
            for (int p = idle_id * 16 + r; p < n_pad; p += n_idle * 16) {
                int sl = meta[kMPadSlots + p];
                *reinterpret_cast<int4*>(&cache3[static_cast<int64_t>(sl) * kH + n_base_z + c8]) = z;
            }
        }
        pdl_launch();
        return;
    }

    constexpr int BK = 64, OUT_STRIDE = 72;
    constexpr int SE8 = (64 + 8) * 64;    // 9,216 B = 9 x 1024 B (128B swizzle aligned)
    constexpr int SE16 = (64 + 16) * 64;  // 10,240 B = 10 x 1024 B
    constexpr uint32_t SS8 = (SE8 * 2) >> 4;
    constexpr uint32_t SS16 = (SE16 * 2) >> 4;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n_base = blockIdx.x * 64;
    const int e = meta[kME + tile], off = meta[kMOff + tile], cnt = meta[kMCnt + tile];
    const bool n8 = (cnt <= 8);

    extern __shared__ __align__(128) char dyn_smem[];
    uint32_t pad_b = (1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u;
    __nv_bfloat16* s_base = reinterpret_cast<__nv_bfloat16*>(dyn_smem + pad_b);
    const uint32_t s_base_u32 = smem_u32(s_base);
    const uint32_t dw0 = (s_base_u32 >> 4) & 0x3FFFu;
    const uint32_t dx0 = ((s_base_u32 + 64u * 64u * 2u) >> 4) & 0x3FFFu;
    const uint64_t hint = make_ev1();

    __shared__ int s_slot[16];
    __shared__ float s_wt[16];
    __shared__ alignas(8) uint64_t mbar[8];
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < 8; ++s) mbar_init(&mbar[s], 1);
        mbar_fence_init();
        if constexpr (EARLY_TMA) {
            if (n8) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    mbar_expect_tx(&mbar[s], 8192u);
                    tma_3d_ev1(s_base + s * SE8, &tma_w2, &mbar[s], s * BK, n_base, e, hint);
                }
            } else {
                #pragma unroll
                for (int s = 0; s < 7; ++s) {
                    mbar_expect_tx(&mbar[s], 8192u);
                    tma_3d_ev1(s_base + s * SE16, &tma_w2, &mbar[s], s * BK, n_base, e, hint);
                }
            }
        }
    }
    if (tid < 16) {
        if (tid < cnt) { int sl = meta[kMSlots + off + tid]; s_slot[tid] = sl; s_wt[tid] = topk_weights[sl]; }
        else { s_slot[tid] = 0; s_wt[tid] = 0.0f; }
    }
    __syncthreads();

    const int c_v8 = tid & 7, r_base = tid >> 3, valid_x = (r_base < cnt) ? 1 : 0, sl_x = s_slot[r_base];
    const int row0 = warp * 16 + (lane >> 2), row1 = row0 + 8;

    if (n8) {
        if constexpr (!EARLY_TMA) {
            if (tid == 0) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    mbar_expect_tx(&mbar[s], 8192u);
                    tma_3d_ev1(s_base + s * SE8, &tma_w2, &mbar[s], s * BK, n_base, e, hint);
                }
            }
        }
        const __nv_bfloat16* inter = pdl_wait(inter_in);
        if (r_base < 8) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                cp_ca_zero(s_base + s * SE8 + 4096 + swz128_off(r_base, c_v8),
                           &inter[static_cast<int64_t>(sl_x) * kI + s * BK + c_v8 * 8], valid_x);
                cp_commit();
            }
        }
        float acc[4];
        mbar_wait(&mbar[0], 0);
        if (r_base < 8) cp_wait<7>();
        __syncthreads();
        wgmma_m64n8k64_ss<0>(acc, dw0, dx0);
        #pragma unroll
        for (int ki = 1; ki <= 3; ++ki) {
            mbar_wait(&mbar[ki], 0);
            if (r_base < 8) cp_wait<6>();
            __syncthreads();
            uint32_t dof = static_cast<uint32_t>(ki) * SS8;
            wgmma_m64n8k64_ss<1>(acc, dw0 + dof, dx0 + dof);
            wgmma_wait<1>();
            const int nst = ki - 1, nki = ki + 7;
            if (tid == 0) {
                mbar_expect_tx(&mbar[nst], 8192u);
                tma_3d_ev1(s_base + nst * SE8, &tma_w2, &mbar[nst], nki * BK, n_base, e, hint);
            }
            if (r_base < 8) {
                cp_ca_zero(s_base + nst * SE8 + 4096 + swz128_off(r_base, c_v8),
                           &inter[static_cast<int64_t>(sl_x) * kI + nki * BK + c_v8 * 8], valid_x);
                cp_commit();
            }
        }
        w2_tail_n8_v6<4>(acc, mbar, dw0, dx0, SS8, r_base);
        wgmma_wait<0>(); wgmma_fence_acc4(acc); __syncthreads();
        __nv_bfloat16* s_out = s_base;
        int c = (lane & 3) * 2;
        float w0 = s_wt[c + 0], w1v = s_wt[c + 1];
        s_out[(c + 0) * OUT_STRIDE + row0] = __float2bfloat16_rn(acc[0] * w0);
        s_out[(c + 1) * OUT_STRIDE + row0] = __float2bfloat16_rn(acc[1] * w1v);
        s_out[(c + 0) * OUT_STRIDE + row1] = __float2bfloat16_rn(acc[2] * w0);
        s_out[(c + 1) * OUT_STRIDE + row1] = __float2bfloat16_rn(acc[3] * w1v);
        __syncthreads();
        if (valid_x) *reinterpret_cast<int4*>(&cache3[static_cast<int64_t>(sl_x) * kH + n_base + c_v8 * 8]) = *reinterpret_cast<const int4*>(&s_out[r_base * OUT_STRIDE + c_v8 * 8]);
        return;
    }

    if constexpr (!EARLY_TMA) {
        if (tid == 0) {
            #pragma unroll
            for (int s = 0; s < 7; ++s) {
                mbar_expect_tx(&mbar[s], 8192u);
                tma_3d_ev1(s_base + s * SE16, &tma_w2, &mbar[s], s * BK, n_base, e, hint);
            }
        }
    }
    const __nv_bfloat16* inter = pdl_wait(inter_in);
    #pragma unroll
    for (int s = 0; s < 7; ++s) {
        cp_ca_zero(s_base + s * SE16 + 4096 + swz128_off(r_base, c_v8),
                   &inter[static_cast<int64_t>(sl_x) * kI + s * BK + c_v8 * 8], valid_x);
        cp_commit();
    }
    float acc[8];
    mbar_wait(&mbar[0], 0); cp_wait<6>(); __syncthreads();
    wgmma_m64n16k64_ss<0>(acc, dw0, dx0);
    #pragma unroll
    for (int ki = 1; ki <= 4; ++ki) {
        mbar_wait(&mbar[ki], 0); cp_wait<5>(); __syncthreads();
        uint32_t dof = static_cast<uint32_t>(ki) * SS16;
        wgmma_m64n16k64_ss<1>(acc, dw0 + dof, dx0 + dof);
        wgmma_wait<1>();
        const int nst = ki - 1, nki = ki + 6;
        if (tid == 0) {
            mbar_expect_tx(&mbar[nst], 8192u);
            tma_3d_ev1(s_base + nst * SE16, &tma_w2, &mbar[nst], nki * BK, n_base, e, hint);
        }
        cp_ca_zero(s_base + nst * SE16 + 4096 + swz128_off(r_base, c_v8),
                   &inter[static_cast<int64_t>(sl_x) * kI + nki * BK + c_v8 * 8], valid_x);
        cp_commit();
    }
    pdl_launch();
    w2_tail_n16_v6<5>(acc, mbar, dw0, dx0, SS16);
    wgmma_wait<0>(); wgmma_fence_acc8(acc); __syncthreads();
    __nv_bfloat16* s_out = s_base;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int c = j * 8 + (lane & 3) * 2;
        float w0 = s_wt[c + 0], w1v = s_wt[c + 1];
        s_out[(c + 0) * OUT_STRIDE + row0] = __float2bfloat16_rn(acc[4 * j + 0] * w0);
        s_out[(c + 1) * OUT_STRIDE + row0] = __float2bfloat16_rn(acc[4 * j + 1] * w1v);
        s_out[(c + 0) * OUT_STRIDE + row1] = __float2bfloat16_rn(acc[4 * j + 2] * w0);
        s_out[(c + 1) * OUT_STRIDE + row1] = __float2bfloat16_rn(acc[4 * j + 3] * w1v);
    }
    __syncthreads();
    if (valid_x) *reinterpret_cast<int4*>(&cache3[static_cast<int64_t>(sl_x) * kH + n_base + c_v8 * 8]) = *reinterpret_cast<const int4*>(&s_out[r_base * OUT_STRIDE + c_v8 * 8]);
#endif
}

static std::mutex g_mu;
static std::unordered_map<uint64_t, CUtensorMap> g_tma;

static CUtensorMap get_tma_3d(
    const void* ptr, uint64_t dk, uint64_t dn, uint64_t de, uint32_t bn, bool promo_256b) {
    uint64_t key = reinterpret_cast<uint64_t>(ptr) ^ (dn << 1) ^ (dk << 17) ^
                   (uint64_t(bn) << 33) ^ (uint64_t(promo_256b) << 49);
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_tma.find(key);
    if (it != g_tma.end()) return it->second;
    CUtensorMap map{};
    cuuint64_t gdim[3] = {dk, dn, de}, gstr[2] = {dk * 2ULL, dn * dk * 2ULL};
    cuuint32_t bdim[3] = {64u, bn, 1u}, estr[3] = {1u, 1u, 1u};
    CUtensorMapL2promotion promo = promo_256b
        ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B
        : CU_TENSOR_MAP_L2_PROMOTION_NONE;
    CUresult r = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr),
        gdim, gstr, bdim, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", static_cast<int>(r));
    g_tma.emplace(key, map);
    return map;
}

constexpr int kSmemW13 = 5 * (64 + 64 + 16) * 64 * 2 + 1024;
constexpr int kSmemW2_64 = 8 * (64 + 8) * 64 * 2 + 1024;  // 74,752 B (3 CTAs/SM; covers 7x10,240+1024)

void init_attrs() {
    auto set_s = [](const void* fn, int bytes, const char* nm) {
        cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        TORCH_CHECK(e == cudaSuccess, "cudaFuncSetAttribute failed for ", nm, ": ", cudaGetErrorString(e));
    };
    set_s((const void*)w13_tma64_s5_ev1_v6_kernel<false>, kSmemW13, "w13_tma64_s5_ev1_v6");
    set_s((const void*)w13_tma64_s5_ev1_v6_kernel<true>, kSmemW13, "w13_tma64_s5_ev1_v6_nw");
    set_s((const void*)w2_tma64_s8c_u8_v8_kernel<true>, kSmemW2_64, "w2_tma64_s8c_u8_v6_et");
    set_s((const void*)w2_tma64_s8c_u8_v8_kernel<false>, kSmemW2_64, "w2_tma64_s8c_u8_v6");
}

void launch_routing_and_group_tma(
    torch::Tensor topk_weights, torch::Tensor topk_ids,
    torch::Tensor meta, torch::Tensor gating_output, torch::Tensor per_expert_scale,
    c10::optional<torch::Tensor> pad_mask = c10::nullopt) {
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    int M = static_cast<int>(gating_output.size(0));
    bool bf16 = (per_expert_scale.scalar_type() == at::kBFloat16);
    const bool* pmp = (pad_mask.has_value() && pad_mask->defined()) ? pad_mask->data_ptr<bool>() : nullptr;
    if (M <= 8) {
        launch_pdl(routing_128_top8_and_group_tma_v8_kernel<256>, dim3(1), dim3(256), 0, st,
                   topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
                   meta.data_ptr<int>(), gating_output.data_ptr<float>(),
                   per_expert_scale.data_ptr(), pmp, bf16, M);
    } else {
        launch_pdl(routing_128_top8_and_group_tma_v8_kernel<512>, dim3(1), dim3(512), 0, st,
                   topk_weights.data_ptr<float>(), topk_ids.data_ptr<int32_t>(),
                   meta.data_ptr<int>(), gating_output.data_ptr<float>(),
                   per_expert_scale.data_ptr(), pmp, bf16, M);
    }
}

void launch_moe_tma_decode(
    torch::Tensor cache3, torch::Tensor inter, torch::Tensor x,
    torch::Tensor w1, torch::Tensor w2, torch::Tensor topk_ids,
    torch::Tensor topk_weights, torch::Tensor meta, bool use_w2_128, bool skip_group,
    bool skip_w13_wait = false) {
    cudaStream_t st = at::cuda::getCurrentCUDAStream();
    int total_slots = static_cast<int>(topk_ids.numel());
    int max_tiles = min(kE + (total_slots >> 4), total_slots);
    auto* c3p = reinterpret_cast<__nv_bfloat16*>(cache3.data_ptr());
    auto* ip = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
    auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    int* mp = meta.data_ptr<int>();
    if (!skip_group) {
        launch_pdl(group_tiles_tma_v8_kernel, dim3(1), dim3(256), 0, st,
                   mp, topk_ids.data_ptr<int32_t>(), total_slots);
    }
    // w13: kH=2816 = 22x256B -> L2_256B; w2: kI=704 = 11x128B (odd) -> NONE
    CUtensorMap m1 = get_tma_3d(w1.data_ptr(), kH, kW1, kE, 64u, true);
    if (skip_w13_wait && skip_group) {
        launch_pdl(w13_tma64_s5_ev1_v6_kernel<true>, dim3(11, max_tiles), dim3(128), kSmemW13, st,
                   ip, xp, m1, mp);
    } else {
        launch_pdl(w13_tma64_s5_ev1_v6_kernel<false>, dim3(11, max_tiles), dim3(128), kSmemW13, st,
                   ip, xp, m1, mp);
    }
    (void)use_w2_128;
    if (total_slots <= 64) {
        CUtensorMap m2 = get_tma_3d(w2.data_ptr(), kI, kH, kE, 64u, false);
        launch_pdl(w2_tma64_s8c_u8_v8_kernel<true>, dim3(44, max_tiles), dim3(128), kSmemW2_64, st,
                   c3p, ip, m2, topk_weights.data_ptr<float>(), mp);
    } else {
        // L2_256B promotion on tma_w2 wins 11/11 across 9 <= M <= 96 (eval-1efbb501f32a)
        const bool w2_promo_256b = (total_slots <= 768);
        CUtensorMap m2 = get_tma_3d(w2.data_ptr(), kI, kH, kE, 64u, w2_promo_256b);
        launch_pdl(w2_tma64_s8c_u8_v8_kernel<false>, dim3(44, max_tiles), dim3(128), kSmemW2_64, st,
                   c3p, ip, m2, topk_weights.data_ptr<float>(), mp);
    }
}

}  // namespace gemma4_moe_tma_decode_sm90_v4

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_attrs", &gemma4_moe_tma_decode_sm90_v4::init_attrs);
    m.def("launch_routing_and_group_tma", &gemma4_moe_tma_decode_sm90_v4::launch_routing_and_group_tma,
          py::arg("topk_weights"), py::arg("topk_ids"), py::arg("meta"),
          py::arg("gating_output"), py::arg("per_expert_scale"),
          py::arg("pad_mask") = c10::nullopt);
    m.def("launch_moe_tma_decode", &gemma4_moe_tma_decode_sm90_v4::launch_moe_tma_decode,
          py::arg("cache3"), py::arg("inter"), py::arg("x"), py::arg("w1"), py::arg("w2"),
          py::arg("topk_ids"), py::arg("topk_weights"), py::arg("meta"),
          py::arg("use_w2_128"), py::arg("skip_group"), py::arg("skip_w13_wait") = false);
}
"""

_SRC_HASH = hashlib.sha256(_CUDA_SRC.encode("utf-8")).hexdigest()[:12]
_MOD: Any | None = None
_MOD_FAILED = False
_SM90_CACHE: dict[int, bool] = {}
_META_BUFS: dict[int, torch.Tensor] = {}
_META_READY_IDS_PTR: dict[int, tuple[int, int]] = {}
_ORDER_C_W13_NOWAIT_PTR: dict[int, tuple[int, int]] = {}


def set_order_c_w13_nowait_tma(dev_idx: int, ids_ptr: int, m: int) -> None:
    _ORDER_C_W13_NOWAIT_PTR[dev_idx] = (ids_ptr, m)


def clear_order_c_w13_nowait_tma(dev_idx: int) -> None:
    _ORDER_C_W13_NOWAIT_PTR.pop(dev_idx, None)
_TMA_DECODE_DISABLED = os.environ.get("VLLM_GEMMA4_26B_MOE_TMA_DECODE", "1") == "0"


def _is_sm90(dev: torch.device) -> bool:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ok = _SM90_CACHE.get(idx)
    if ok is None:
        maj, _ = torch.cuda.get_device_capability(idx)
        ok = maj == 9
        _SM90_CACHE[idx] = ok
    return ok


def _get_meta_buf(dev: torch.device) -> torch.Tensor:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    buf = _META_BUFS.get(idx)
    if buf is None:
        buf = torch.zeros((_META_LEN,), dtype=torch.int32, device=dev)
        _META_BUFS[idx] = buf
    return buf


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a0 = a.data_ptr()
    a1 = a0 + a.numel() * a.element_size()
    b0 = b.data_ptr()
    b1 = b0 + b.numel() * b.element_size()
    return a0 < b1 and b0 < a1


def get_moe_tma_decode_sm90_ext():
    global _MOD, _MOD_FAILED
    if _MOD is not None:
        return _MOD
    if _MOD_FAILED:
        return None
    if _TMA_DECODE_DISABLED:
        return None
    if not torch.cuda.is_available():
        _MOD_FAILED = True
        return None
    dev = torch.device("cuda", torch.cuda.current_device())
    if not _is_sm90(dev):
        _MOD_FAILED = True
        return None
    name = f"gemma4_26b_moe_tma_decode_sm90_v4_{_SRC_HASH}"
    cache_root = os.environ.get(
        "VLLM_CACHE_ROOT",
        os.path.join(os.path.expanduser("~"), ".cache", "vllm"),
    )
    build_dir = os.path.join(cache_root, "torch_extensions", name)
    os.makedirs(build_dir, exist_ok=True)
    lock_path = os.path.join(build_dir, ".build.flock")
    so_path = os.path.join(build_dir, f"{name}.so")
    try:
        with open(lock_path, "w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            if os.path.isfile(so_path):
                spec = importlib.util.spec_from_file_location(name, so_path)
                mod = importlib.util.module_from_spec(spec)
                sys.modules[name] = mod
                spec.loader.exec_module(mod)
            else:
                from torch.utils.cpp_extension import load_inline
                mod = load_inline(
                    name=name,
                    cpp_sources="",
                    cuda_sources=_CUDA_SRC,
                    extra_cuda_cflags=["-O3", "-arch=sm_90a", "--expt-relaxed-constexpr"],
                    extra_ldflags=["-lcuda"],
                    build_directory=build_dir,
                    verbose=False,
                )
        mod.init_attrs()
        _MOD = mod
        if not torch.cuda.is_current_stream_capturing():
            _get_meta_buf(dev)
        return _MOD
    except Exception:
        _MOD_FAILED = True
        return None



def try_gemma4_26b_routing_and_group_tma_sm90(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    per_expert_scale: torch.Tensor,
    pad_mask: torch.Tensor | None = None,
) -> bool:
    """Fused 1-CTA routing_128_top8_redux + group_tiles_tma for 2 <= M <= 16 (incl. bool[M] pad_mask).
    Hands off pre-grouped `meta` via `_META_READY_IDS_PTR` so the immediately following
    `try_gemma4_26b_moe_tma_decode_sm90` skips `group_tiles_tma_v3_kernel` (-14..-23 us/30L, 0-ULP!).
    """
    dev = gating_output.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    _META_READY_IDS_PTR.pop(idx, None)
    _ORDER_C_W13_NOWAIT_PTR.pop(idx, None)
    if _TMA_DECODE_DISABLED:
        return False
    if gating_output.ndim != 2:
        return False
    M = int(gating_output.shape[0])
    if M < 2 or M > 16 or int(gating_output.shape[1]) != _E:
        return False
    if pad_mask is not None and (
        pad_mask.dtype != torch.bool
        or pad_mask.ndim != 1
        or int(pad_mask.shape[0]) != M
        or not pad_mask.is_contiguous()
        or pad_mask.device != dev
    ):
        return False
    if (
        gating_output.dtype != torch.float32
        or topk_weights.dtype != torch.float32
        or topk_ids.dtype != torch.int32
        or per_expert_scale.dtype not in (torch.bfloat16, torch.float32)
        or topk_weights.shape != (M, _TOPK)
        or topk_ids.shape != (M, _TOPK)
        or per_expert_scale.shape != (_E,)
        or not gating_output.is_contiguous()
        or not topk_weights.is_contiguous()
        or not topk_ids.is_contiguous()
        or not per_expert_scale.is_contiguous()
    ):
        return False
    ext = get_moe_tma_decode_sm90_ext()
    if ext is None:
        return False
    meta = _get_meta_buf(dev)
    ext.launch_routing_and_group_tma(topk_weights, topk_ids, meta, gating_output, per_expert_scale, pad_mask)
    _META_READY_IDS_PTR[idx] = (int(topk_ids.data_ptr()), M)
    return True


def try_gemma4_26b_moe_tma_decode_sm90(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    intermediate_cache2: torch.Tensor,
    intermediate_cache3: torch.Tensor,
    skip_sum: bool = False,
    expert_map: torch.Tensor | None = None,
) -> bool:
    if hidden_states.is_cuda:
        _idx = hidden_states.device.index if hidden_states.device.index is not None else torch.cuda.current_device()
    else:
        _idx = -1
    oc_ready = _ORDER_C_W13_NOWAIT_PTR.pop(_idx, None)
    if expert_map is not None:
        _META_READY_IDS_PTR.pop(_idx, None)
        return False
    if _TMA_DECODE_DISABLED:
        return False
    M = int(hidden_states.shape[0])
    if M < _MIN_M or M > _MAX_M:
        return False
    if (
        hidden_states.dtype != torch.bfloat16
        or w1.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or intermediate_cache2.dtype != torch.bfloat16
        or intermediate_cache3.dtype != torch.bfloat16
        or topk_ids.dtype != torch.int32
        or topk_weights.dtype != torch.float32
        or hidden_states.shape[1] != _H
        or w1.shape != (_E, _W1_N, _H)
        or w2.shape != (_E, _H, _N_HALF)
        or topk_ids.shape != (M, _TOPK)
        or topk_weights.shape != (M, _TOPK)
        or intermediate_cache2.numel() < M * _TOPK * _N_HALF
        or intermediate_cache3.numel() < M * _TOPK * _H
        or not hidden_states.is_contiguous()
        or not w1.is_contiguous()
        or not w2.is_contiguous()
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
        or not intermediate_cache2.is_contiguous()
        or not intermediate_cache3.is_contiguous()
        or _tensors_overlap(intermediate_cache2, intermediate_cache3)
    ):
        return False
    ext = get_moe_tma_decode_sm90_ext()
    if ext is None:
        return False
    dev = hidden_states.device
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ready = _META_READY_IDS_PTR.pop(idx, None)
    skip_group = (
        ready is not None
        and ready[0] == int(topk_ids.data_ptr())
        and ready[1] == M
    )
    meta = _get_meta_buf(dev)
    ext.launch_moe_tma_decode(
        intermediate_cache3,
        intermediate_cache2,
        hidden_states,
        w1,
        w2,
        topk_ids,
        topk_weights,
        meta,
        False,  # v6 w2_tma64_s8c_u8_v6 beats w2_tma128 on all M=144..160 (eval-721b2d90b711)
        skip_group,
        bool(skip_group and oc_ready is not None and oc_ready == (int(topk_ids.data_ptr()), M)),
    )
    if not skip_sum:
        from vllm import _custom_ops as ops
        ops.moe_sum(intermediate_cache3, output)
    return True
