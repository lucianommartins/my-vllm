# SPDX-License-Identifier: Apache-2.0
"""Lossless SM90a Last-Layer (L59) Global hd=512 k_eq_v Prefill Pruning for Gemma 4 31B.

On the final decoder layer (layer 59: full_attention, nq=32, nkv=4, hd=512, k_eq_v=True):
During prefill steps without prompt_logprobs / aux hidden states:
  1. Compute K-only projection ([n_act, 5376] @ [5376, 2048]) + fused k_norm / v_norm /
     proportional RoPE / LBNHC KV-cache write for all n_act scheduled tokens.
  2. If num_logits == 0 (pure intermediate chunked-prefill step): return empty buffer
     immediately (skipping 100% of Q, attention, o_proj, MLP, and final norm on L59!).
  3. Otherwise (num_logits == num_reqs, 1..32): gather ONLY logits_indices rows, run Q-only
     projection + q_norm/RoPE, run max_seqlen_q=1 global decode attention (SM90a kernel if
     present, else stock unified_attention), o_proj, post_attn_norm, pre_ffn_norm, MLP,
     post_ffn_norm, layer_scalar, and final_norm on just those num_reqs rows, and scatter
     back into out[logits_indices].

Eliminates ~10% of all quadratic hd=512 global prefill attention FLOPs and ~1.67% of all
dense prefill GEMM FLOPs with 0-ULP mathematical equivalence on sampled logits.
Kill-switch: VLLM_GEMMA4_LAST_LAYER_PRUNE=0.
"""
from __future__ import annotations

import atexit
import hashlib
import logging
import os
import threading

import torch
from torch.utils.cpp_extension import load_inline

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace gemma4_31b_l59 {

struct alignas(16) bf16x8 {
    __nv_bfloat16 v[8];
};

__device__ __forceinline__ int4 ld_cs_int4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ void st_wt_int4(int4* ptr, const int4& v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <int NKV, bool WRITE_V>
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
    for (int kh = 0; kh < NKV; ++kh) {
        const __nv_bfloat16* bi = in_t + kh * HD;
        int4 u1 = ld_cs_int4(reinterpret_cast<const int4*>(bi) + lane);
        int4 u2 = ld_cs_int4(reinterpret_cast<const int4*>(bi + HALF) + lane);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        float x1[8], x2[8], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x1[j] = __bfloat162float(b1[j]);
            x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq);
            sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x8 o1, o2, v1, v2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bw2[j]);
            float c = __bfloat162float(bc[j]);
            float s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
            if constexpr (WRITE_V) {
                v1.v[j] = __float2bfloat16_rn(x1[j] * ir);
                v2.v[j] = __float2bfloat16_rn(x2[j] * ir);
            }
        }
        __nv_bfloat16* dk = kv_cache + blk * kv_sblk + kh * kv_sh + boff * kv_ss;
        st_wt_int4(reinterpret_cast<int4*>(dk) + lane, *reinterpret_cast<const int4*>(&o1));
        st_wt_int4(reinterpret_cast<int4*>(dk + HALF) + lane, *reinterpret_cast<const int4*>(&o2));
        if constexpr (WRITE_V) {
            st_wt_int4(reinterpret_cast<int4*>(dk + HD) + lane, *reinterpret_cast<const int4*>(&v1));
            st_wt_int4(reinterpret_cast<int4*>(dk + HD + HALF) + lane, *reinterpret_cast<const int4*>(&v2));
        }
    }
}

template <int NQ>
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
    for (int k = 0; k < (NQ / 8); ++k) {
        int hid = w + k * 8;
        const __nv_bfloat16* bi = in_t + hid * HD;
        int4 u1 = ld_cs_int4(reinterpret_cast<const int4*>(bi) + lane);
        int4 u2 = ld_cs_int4(reinterpret_cast<const int4*>(bi + HALF) + lane);
        const __nv_bfloat16* b1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
        const __nv_bfloat16* b2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        float x1[8], x2[8], sq = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            x1[j] = __bfloat162float(b1[j]);
            x2[j] = __bfloat162float(b2[j]);
            sq = fmaf(x1[j], x1[j], sq);
            sq = fmaf(x2[j], x2[j], sq);
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, off, 32);
        float ir = rsqrtf(fmaf(sq, INV_HD, eps));
        bf16x8 o1, o2;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float n1 = x1[j] * ir * __bfloat162float(bw1[j]);
            float n2 = x2[j] * ir * __bfloat162float(bw2[j]);
            float c = __bfloat162float(bc[j]);
            float s = __bfloat162float(bs[j]);
            o1.v[j] = __float2bfloat16_rn(n1 * c - n2 * s);
            o2.v[j] = __float2bfloat16_rn(n2 * c + n1 * s);
        }
        __nv_bfloat16* dst = q_out + static_cast<int64_t>(tok) * qo_st + hid * HD;
        st_wt_int4(reinterpret_cast<int4*>(dst) + lane, *reinterpret_cast<const int4*>(&o1));
        st_wt_int4(reinterpret_cast<int4*>(dst + HALF) + lane, *reinterpret_cast<const int4*>(&o2));
    }
}

}  // namespace gemma4_31b_l59

void k_only_norm_rope_cache_hd512_31b(
    torch::Tensor k_raw,
    torch::Tensor positions,
    torch::Tensor k_weight,
    torch::Tensor cos_sin,
    torch::Tensor slot_mapping,
    torch::Tensor kv_cache,
    int64_t num_actual_tokens,
    double eps)
{
    TORCH_CHECK(k_raw.size(1) == 2048 && k_raw.stride(1) == 1, "expected [T, 2048]");
    TORCH_CHECK(kv_cache.dim() == 4 && kv_cache.size(1) == 4 && kv_cache.stride(3) == 1,
                "expected LBNHC [B, 4, block_size, 512|1024]");
    const int64_t bs = kv_cache.size(2);
    TORCH_CHECK((bs & (bs - 1)) == 0 && bs > 0, "block_size must be pow2");
    int blk_shift = 0;
    while ((1LL << blk_shift) < bs) ++blk_shift;
    const int blk_mask = static_cast<int>(bs - 1);
    const int n_tok = static_cast<int>(num_actual_tokens);
    if (n_tok <= 0) return;
    const int grid = (n_tok + 3) / 4;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const bool write_v = (kv_cache.size(3) == 1024);
    if (write_v) {
        gemma4_31b_l59::k_only_norm_rope_cache_hd512_keqv_kernel<4, true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_raw.data_ptr()),
            positions.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr()),
            slot_mapping.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(kv_cache.data_ptr()),
            k_raw.stride(0), positions.stride(0), slot_mapping.stride(0), cos_sin.stride(0),
            kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
            n_tok, static_cast<int>(slot_mapping.size(0)), blk_shift, blk_mask,
            static_cast<float>(eps));
    } else {
        TORCH_CHECK(kv_cache.size(3) == 512, "expected kv_cache last dim 512 or 1024");
        gemma4_31b_l59::k_only_norm_rope_cache_hd512_keqv_kernel<4, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(k_raw.data_ptr()),
            positions.data_ptr<int64_t>(),
            reinterpret_cast<const __nv_bfloat16*>(k_weight.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr()),
            slot_mapping.data_ptr<int64_t>(),
            reinterpret_cast<__nv_bfloat16*>(kv_cache.data_ptr()),
            k_raw.stride(0), positions.stride(0), slot_mapping.stride(0), cos_sin.stride(0),
            kv_cache.stride(0), kv_cache.stride(1), kv_cache.stride(2),
            n_tok, static_cast<int>(slot_mapping.size(0)), blk_shift, blk_mask,
            static_cast<float>(eps));
    }
}

void q_only_norm_rope_hd512_31b(
    torch::Tensor q_raw,
    torch::Tensor positions,
    torch::Tensor q_weight,
    torch::Tensor cos_sin,
    torch::Tensor q_out,
    double eps)
{
    const int n_tok = static_cast<int>(q_raw.size(0));
    if (n_tok <= 0) return;
    TORCH_CHECK(q_raw.size(1) == 16384 && q_raw.stride(1) == 1, "expected [L, 16384]");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    gemma4_31b_l59::q_only_norm_rope_hd512_kernel<32><<<n_tok, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q_raw.data_ptr()),
        positions.data_ptr<int64_t>(),
        reinterpret_cast<const __nv_bfloat16*>(q_weight.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(cos_sin.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
        q_raw.stride(0), positions.stride(0), q_out.stride(0), cos_sin.stride(0),
        static_cast<float>(eps));
}
"""

_CPP_SRC = r"""
void k_only_norm_rope_cache_hd512_31b(
    torch::Tensor k_raw, torch::Tensor positions, torch::Tensor k_weight,
    torch::Tensor cos_sin, torch::Tensor slot_mapping, torch::Tensor kv_cache,
    int64_t num_actual_tokens, double eps);
void q_only_norm_rope_hd512_31b(
    torch::Tensor q_raw, torch::Tensor positions, torch::Tensor q_weight,
    torch::Tensor cos_sin, torch::Tensor q_out, double eps);
"""

_EXT = None
_EXT_LOCK = threading.Lock()
_TLS = threading.local()
_ARANGE_CACHE: dict[torch.device, torch.Tensor] = {}


def is_enabled() -> bool:
    return os.environ.get("VLLM_GEMMA4_LAST_LAYER_PRUNE", "1") != "0"


_LOGGER = logging.getLogger(__name__)


def set_pending(
    logits_indices: torch.Tensor | None,
    num_reqs: int = 0,
    num_actual_tokens: int = 0,
    num_logits: int = 0,
    req_indices: torch.Tensor | None = None,
) -> None:
    if logits_indices is None:
        _TLS.pending = None
    else:
        _TLS.pending = (
            logits_indices,
            int(num_reqs),
            int(num_actual_tokens),
            int(num_logits),
            req_indices,
        )


def pop_pending():
    p = getattr(_TLS, "pending", None)
    _TLS.pending = None
    return p


def get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    with _EXT_LOCK:
        if _EXT is not None:
            return _EXT
        h = hashlib.sha256(_CUDA_SRC.encode()).hexdigest()[:12]
        base = os.environ.get("VLLM_CACHE_ROOT") or os.path.expanduser("~/.cache/vllm")
        build_dir = os.path.join(base, f"gemma4_31b_l59_{h}")
        os.makedirs(build_dir, exist_ok=True)
        _EXT = load_inline(
            name=f"gemma4_31b_l59_{h}",
            cpp_sources=[_CPP_SRC],
            cuda_sources=[_CUDA_SRC],
            functions=["k_only_norm_rope_cache_hd512_31b", "q_only_norm_rope_hd512_31b"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
            build_directory=build_dir,
            verbose=False,
        )
        return _EXT


def get_arange_i32(device: torch.device, n: int) -> torch.Tensor:
    t = _ARANGE_CACHE.get(device)
    if t is None or t.shape[0] < n:
        t = torch.arange(max(64, n), dtype=torch.int32, device=device)
        _ARANGE_CACHE[device] = t
    return t[:n]


_LAYER_REGISTRY: dict[str, tuple] = {}
_OPS_REGISTERED = False
_STATS = [0, 0, 0, 0]  # [pruned_eq, pruned_mixed_subset, pruned_zero_logits, fallback]
_LOGGED_FIRST_HIT = False


def _log_stats_atexit() -> None:
    if any(_STATS):
        _LOGGER.info(
            "gemma4_31b_last_layer_prune stats: pruned_eq=%d pruned_mixed_subset=%d "
            "pruned_zero_logits=%d fallback=%d",
            _STATS[0],
            _STATS[1],
            _STATS[2],
            _STATS[3],
        )


atexit.register(_log_stats_atexit)


def register_last_layer(layer_name: str, layer, final_norm) -> None:
    _LAYER_REGISTRY[layer_name] = (layer, final_norm)
    if is_enabled():
        get_ext()


def _pruned_forward_impl(
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    final_norm_weight: torch.Tensor,
    layer_name: str,
    normed_in: torch.Tensor | None = None,
) -> torch.Tensor:
    layer, final_norm = _LAYER_REGISTRY[layer_name]
    pend = pop_pending()
    if (
        pend is not None
        and is_enabled()
        and not torch.cuda.is_current_stream_capturing()
    ):
        logits_indices, num_reqs, n_act, num_logits, req_indices = pend
        sa = layer.self_attn
        if (
            not getattr(layer, "enable_moe_block", False)
            and getattr(sa, "num_heads", 0) == 32
            and getattr(sa, "num_kv_heads", 0) == 4
            and getattr(sa, "head_dim", 0) == 512
            and not getattr(sa, "is_sliding", True)
            and n_act >= 256
            and n_act <= hidden_states.shape[0]
            and hidden_states.dtype == torch.bfloat16
            and positions.dtype == torch.int64
            and sa.qkv_proj.weight.dtype == torch.bfloat16
            and sa.qkv_proj.weight.shape[0] in (18432, 20480)
            and (
                num_logits == 0
                or (
                    1 <= num_reqs <= 32
                    and 1 <= num_logits <= num_reqs
                    and n_act > num_reqs
                    and logits_indices.shape[0] == num_logits
                    and logits_indices.dtype == torch.int64
                    and (
                        num_logits == num_reqs
                        or (
                            req_indices is not None
                            and req_indices.shape[0] == num_logits
                            and req_indices.dtype == torch.int64
                        )
                    )
                )
            )
        ):
            from vllm.model_executor.layers.attention.attention import (
                get_attention_context,
            )
            attn_meta, attn_layer, kv_cache, slot_map = get_attention_context(
                layer_name
            )
            impl = getattr(attn_layer, "impl", None) if attn_layer is not None else None
            if (
                attn_meta is not None
                and kv_cache is not None
                and kv_cache.numel() > 0
                and kv_cache.ndim == 4
                and kv_cache.shape[1] == 4
                and kv_cache.shape[3] in (512, 1024)
                and kv_cache.stride(3) == 1
                and kv_cache.dtype == torch.bfloat16
                and slot_map is not None
                and slot_map.dtype == torch.int64
                and impl is not None
                and getattr(attn_meta, "mm_prefix_range_tensor", None) is None
                and getattr(attn_meta, "rswa_prefix_lens", None) is None
                and getattr(attn_meta, "causal", False) is True
                and attn_meta.seq_lens.shape[0] >= num_reqs
                and attn_meta.block_table.shape[0] >= num_reqs
            ):
                ext = get_ext()
                pos_flat = positions.reshape(-1)
                normed_cur = (
                    normed_in[:n_act]
                    if normed_in is not None
                    else layer.input_layernorm(hidden_states[:n_act])
                )
                w_q = sa.qkv_proj.weight[:16384]
                w_k = sa.qkv_proj.weight[16384:18432]
                m_mm = min(normed_cur.shape[0], (n_act + 7) & ~7)
                x_k = normed_cur if normed_cur.shape[0] == m_mm else normed_cur[:m_mm]
                k_all = torch.mm(x_k, w_k.t())
                cos_sin = sa.rotary_emb._match_cos_sin_cache_dtype(normed_cur)
                ext.k_only_norm_rope_cache_hd512_31b(
                    k_all,
                    pos_flat,
                    sa.k_norm.weight,
                    cos_sin,
                    slot_map,
                    kv_cache,
                    n_act,
                    sa.k_norm.variance_epsilon,
                )
                global _LOGGED_FIRST_HIT
                if num_logits == 0:
                    _STATS[2] += 1
                    if not _LOGGED_FIRST_HIT:
                        _LOGGED_FIRST_HIT = True
                        _LOGGER.info(
                            "gemma4_31b_last_layer_prune active (first hit: zero_logits n_act=%d)",
                            n_act,
                        )
                    return torch.empty_like(hidden_states)

                if req_indices is None:
                    seq_lens_sel = attn_meta.seq_lens[:num_reqs]
                    block_table_sel = attn_meta.block_table[:num_reqs]
                else:
                    seq_lens_sel = attn_meta.seq_lens.index_select(0, req_indices)
                    block_table_sel = attn_meta.block_table.index_select(0, req_indices)

                normed_sel = normed_cur.index_select(0, logits_indices)
                res_sel = hidden_states.index_select(0, logits_indices)
                pos_sel = pos_flat.index_select(0, logits_indices)
                if (
                    getattr(sa, "_use_31b_sm90_attn_proj", False)
                    and normed_sel.dtype == torch.bfloat16
                    and w_q.dtype == torch.bfloat16
                ):
                    q_raw_sel = torch.ops.vllm.gemma4_31b_attn_proj_dispatch(
                        normed_sel, w_q
                    )
                else:
                    q_raw_sel = torch.mm(normed_sel, w_q.t())
                q_sel = torch.empty((num_logits, 32, 512), dtype=torch.bfloat16, device=hidden_states.device)
                ext.q_only_norm_rope_hd512_31b(
                    q_raw_sel,
                    pos_sel,
                    sa.q_norm.weight,
                    cos_sin,
                    q_sel,
                    sa.q_norm.variance_epsilon,
                )
                attn_sel = torch.empty((num_logits, 32, 512), dtype=torch.bfloat16, device=hidden_states.device)
                cu_q_sel = get_arange_i32(hidden_states.device, num_logits + 1)
                dispatched = False
                kv_t = kv_cache.transpose(1, 2)
                if kv_cache.shape[3] == 1024:
                    key_cache, value_cache = kv_t.split(512, dim=-1)
                else:
                    key_cache = kv_t
                    value_cache = kv_t
                if (
                    kv_cache.shape[3] == 512
                    and getattr(impl, "_keqv_k_only_cache", False)
                    and getattr(impl, "_keqv_konly_dispatch_fn", None) is not None
                    and getattr(impl, "_keqv_cos_sin_128", None) is not None
                ):
                    rc = impl._keqv_konly_dispatch_fn(
                        attn_sel, q_sel, key_cache, impl._keqv_cos_sin_128,
                        cu_q_sel, 1, seq_lens_sel, impl.scale, block_table_sel,
                        attn_meta.softmax_segm_output, attn_meta.softmax_segm_max,
                        attn_meta.softmax_segm_expsum, num_logits, None,
                        getattr(impl, "_keqv_inv_k_norm", 0.0),
                    )
                    dispatched = (rc == 1)
                elif getattr(impl, "_sm80_fast_layer", False) and getattr(impl, "_sm80_dispatch_fn", None) is not None:
                    rc = impl._sm80_dispatch_fn(
                        attn_sel, q_sel, key_cache, value_cache, cu_q_sel, 1,
                        seq_lens_sel, impl.scale, impl._win_left, impl._win_right,
                        block_table_sel, attn_meta.softmax_segm_output,
                        attn_meta.softmax_segm_max, attn_meta.softmax_segm_expsum,
                        num_logits, None, getattr(impl, "_keqv_inv_k_norm", 0.0),
                    )
                    dispatched = (rc == 1)
                if not dispatched and kv_cache.shape[3] == 1024:
                    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
                    unified_attention(
                        q=q_sel, k=key_cache, v=value_cache, out=attn_sel,
                        cu_seqlens_q=cu_q_sel, max_seqlen_q=1,
                        seqused_k=seq_lens_sel,
                        max_seqlen_k=attn_meta.max_seq_len,
                        softmax_scale=impl.scale, causal=True,
                        alibi_slopes=impl.alibi_slopes,
                        use_alibi_sqrt=impl.use_alibi_sqrt,
                        window_size=impl.sliding_window,
                        block_table=block_table_sel,
                        softcap=impl.logits_soft_cap,
                        q_descale=None,
                        k_descale=attn_layer._k_scale.expand((num_logits, 4)),
                        v_descale=attn_layer._v_scale.expand((num_logits, 4)),
                        seq_threshold_3D=attn_meta.seq_threshold_3D,
                        num_par_softmax_segments=attn_meta.num_par_softmax_segments,
                        softmax_segm_output=attn_meta.softmax_segm_output,
                        softmax_segm_max=attn_meta.softmax_segm_max,
                        softmax_segm_expsum=attn_meta.softmax_segm_expsum,
                        sinks=impl.sinks, output_scale=None,
                    )
                    dispatched = True
                if dispatched:
                    attn_flat = attn_sel.view(num_logits, 16384)
                    if (
                        getattr(sa, "_use_31b_sm90_attn_proj", False)
                        and attn_flat.dtype == torch.bfloat16
                        and sa.o_proj.weight.dtype == torch.bfloat16
                    ):
                        o_sel = torch.ops.vllm.gemma4_31b_attn_proj_dispatch(
                            attn_flat, sa.o_proj.weight
                        )
                    else:
                        o_sel, _ = sa.o_proj(attn_flat)
                    if (
                        getattr(layer, "_use_31b_sm90_dense_norms", False)
                        and o_sel.dtype == torch.bfloat16
                        and res_sel.dtype == torch.bfloat16
                        and final_norm_weight.dtype == torch.bfloat16
                    ):
                        h_res, h_ffn = torch.ops.vllm.gemma4_31b_post_attn_pre_ffn_norm(
                            o_sel,
                            res_sel,
                            layer.post_attention_layernorm.weight,
                            layer.pre_feedforward_layernorm.weight,
                            layer.post_attention_layernorm.variance_epsilon,
                        )
                        mlp_out = layer.mlp(h_ffn)
                        _, h = torch.ops.vllm.gemma4_31b_post_ffn_cross_norm(
                            mlp_out,
                            h_res,
                            layer.post_feedforward_layernorm.weight,
                            layer.layer_scalar,
                            final_norm_weight,
                            layer.post_feedforward_layernorm.variance_epsilon,
                        )
                    else:
                        h = layer.post_attention_layernorm(o_sel) + res_sel
                        r = h
                        h = layer.pre_feedforward_layernorm(h)
                        h = layer.mlp(h)
                        h = layer.post_feedforward_layernorm(h) + r
                        h = h * layer.layer_scalar
                        h = final_norm(h)
                    out = torch.empty_like(hidden_states)
                    out.index_copy_(0, logits_indices, h)
                    _STATS[0 if req_indices is None else 1] += 1
                    if not _LOGGED_FIRST_HIT:
                        _LOGGED_FIRST_HIT = True
                        _LOGGER.info(
                            "gemma4_31b_last_layer_prune active (first hit: n_act=%d num_reqs=%d num_logits=%d)",
                            n_act,
                            num_reqs,
                            num_logits,
                        )
                    return out

    use_sm90_norms = (
        getattr(layer, "_use_31b_sm90_dense_norms", False)
        and hidden_states.dtype == torch.bfloat16
        and final_norm_weight.dtype == torch.bfloat16
    )
    if not torch.cuda.is_current_stream_capturing():
        _STATS[3] += 1
        if hidden_states.shape[0] > 2048:
            # Chunk eager norms & MLP in 2048-row slices so profile_run(16384)
            # / PLP fallback never materializes [M, 43008] gate_up or 2x336 MiB
            # fp32 layernorm.py:forward_native temporaries.
            residual = hidden_states
            step = 2048
            _sa = layer.self_attn
            from vllm import envs as _vllm_envs
            from vllm.model_executor.layers.linear import (
                QKVParallelLinear as _QKVLin,
                RowParallelLinear as _RowLin,
            )
            _use_l59_lowmem = (
                residual.shape[0] > 12288
                and use_sm90_norms
                and not getattr(_sa, "is_kv_shared_layer", False)
                and getattr(_sa, "_use_31b_sm90_attn_proj", False)
                and getattr(_sa, "_use_fused_qkv_norm_rope_cache", False)
                and getattr(_sa, "_use_keqv_inplace_out", False)
                and type(_sa.qkv_proj) is _QKVLin
                and _sa.qkv_proj.weight.dtype == torch.bfloat16
                and type(_sa.o_proj) is _RowLin
                and _sa.o_proj.weight.dtype == torch.bfloat16
                and not _vllm_envs.VLLM_BATCH_INVARIANT
                and normed_in is not None
                and normed_in.dtype == torch.bfloat16
                and normed_in.is_contiguous()
            )
            if _use_l59_lowmem:
                h = _sa(
                    positions=positions,
                    hidden_states=normed_in,
                    inplace_hidden=True,
                    residual=residual,
                    input_norm_weight=layer.input_layernorm.weight,
                    input_norm_eps=layer.input_layernorm.variance_epsilon,
                    post_attn_w=layer.post_attention_layernorm.weight,
                    pre_ffn_w=layer.pre_feedforward_layernorm.weight,
                    post_norm_eps=layer.post_attention_layernorm.variance_epsilon,
                )
            else:
                if normed_in is not None:
                    h_in = normed_in
                else:
                    h_in = torch.empty_like(residual)
                    for s0 in range(0, residual.shape[0], step):
                        s1 = min(s0 + step, residual.shape[0])
                        h_in[s0:s1].copy_(layer.input_layernorm(residual[s0:s1]))
                h = _sa(positions=positions, hidden_states=h_in, inplace_hidden=True)
                if normed_in is None:
                    del h_in
            for s0 in range(0, h.shape[0], step):
                s1 = min(s0 + step, h.shape[0])
                if use_sm90_norms:
                    if _use_l59_lowmem:
                        hr = residual[s0:s1]
                        hf = h[s0:s1]
                    else:
                        hr, hf = torch.ops.vllm.gemma4_31b_post_attn_pre_ffn_norm(
                            h[s0:s1],
                            residual[s0:s1],
                            layer.post_attention_layernorm.weight,
                            layer.pre_feedforward_layernorm.weight,
                            layer.post_attention_layernorm.variance_epsilon,
                        )
                    mo = layer.mlp(hf)
                    _, out_c = torch.ops.vllm.gemma4_31b_post_ffn_cross_norm(
                        mo,
                        hr,
                        layer.post_feedforward_layernorm.weight,
                        layer.layer_scalar,
                        final_norm_weight,
                        layer.post_feedforward_layernorm.variance_epsilon,
                    )
                    h[s0:s1].copy_(out_c)
                else:
                    r_c = layer.post_attention_layernorm(h[s0:s1]) + residual[s0:s1]
                    m_c = layer.pre_feedforward_layernorm(r_c)
                    m_c = layer.mlp(m_c)
                    m_c = (layer.post_feedforward_layernorm(m_c) + r_c) * layer.layer_scalar
                    h[s0:s1].copy_(final_norm(m_c))
            return h
    if use_sm90_norms:
        _n_in = normed_in if normed_in is not None else layer.input_layernorm(hidden_states)
        _, h_out = layer.forward_31b_sm90_cross_norm(
            positions, _n_in, hidden_states, final_norm_weight
        )
        return h_out
    h, _ = layer(positions, hidden_states, None)
    return final_norm(h)


def register_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op
    direct_register_custom_op(
        op_name="gemma4_31b_last_layer_prune",
        op_func=_pruned_forward_impl,
        fake_impl=lambda positions, hidden_states, final_norm_weight, layer_name, normed_in=None: torch.empty_like(hidden_states),
    )
    _OPS_REGISTERED = True
