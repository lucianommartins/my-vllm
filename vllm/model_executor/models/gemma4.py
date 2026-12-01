# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2025 The vLLM team.
# Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
#
#

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Gemma 4 model implementation for vLLM."""

from collections.abc import Iterable
from dataclasses import replace
from itertools import islice
import os

import torch
from torch import nn

import vllm.envs as envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.config.utils import getattr_iter
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import get_act_and_mul_fn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import (
    get_attention_context,
    unified_attention_with_output,
)
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.model_executor.layers.fused_moe import (
    FusedMoEFactory,
    GateLinear,
    MoERunner,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    get_moe_padding_mask,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import KVSharingFastPrefillMetadata

from .interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsLoRA,
    SupportsPP,
    SupportsQuant,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    ShardIds,
    WeightsMapper,
    extract_layer_index,
    make_layers,
    maybe_prefix,
)

logger = init_logger(__name__)


def _gemma4_layer_weights_mapper(config) -> WeightsMapper:
    """Stack each decoder layer's projections the way its modules are built.

    gate/up pack into `mlp.gate_up_proj`. Layers with a qkv_proj pack q/k/v
    into it; `attention_k_eq_v` full-attention layers ship k_proj only, so K
    is loaded into both the K and V shards and no v_proj is expected. KV-shared
    layers only have q_proj; the K/V tensors original checkpoints still ship
    for them are dropped.
    """
    num_layers = config.num_hidden_layers
    first_kv_shared = num_layers - getattr(config, "num_kv_shared_layers", 0)
    k_eq_v_layers = (
        {
            i
            for i, layer_type in enumerate(config.layer_types[:first_kv_shared])
            if layer_type == "full_attention"
        }
        if getattr(config, "attention_k_eq_v", False)
        else set()
    )
    qkv_shards: tuple[tuple[str, ShardIds], ...] = (("q", "q"), ("k", "k"), ("v", "v"))
    k_eq_v_shards: tuple[tuple[str, ShardIds], ...] = (("q", "q"), ("k", ["k", "v"]))
    stacked: dict[str, tuple[str, ShardIds]] = {
        ".mlp.gate_proj.": (".mlp.gate_up_proj.", 0),
        ".mlp.up_proj.": (".mlp.gate_up_proj.", 1),
    }
    stacked |= {
        f"layers.{i}.self_attn.{shard}_proj.": (
            f"layers.{i}.self_attn.qkv_proj.",
            shard_id,
        )
        for i in range(first_kv_shared)
        for shard, shard_id in (k_eq_v_shards if i in k_eq_v_layers else qkv_shards)
    }
    return WeightsMapper(
        orig_to_new_substr={
            f"layers.{i}.self_attn.{name}.": None
            for i in range(first_kv_shared, num_layers)
            for name in ("k_proj", "v_proj", "k_norm")
        },
        orig_to_new_stacked=stacked,
    )


@triton.jit
def _gemma4_routing_kernel(
    gating_ptr,
    per_expert_scale_ptr,
    topk_weights_ptr,
    topk_ids_ptr,
    is_padding_ptr,
    E: tl.constexpr,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_e = tl.arange(0, BLOCK_E)
    valid = offs_e < E

    logits = tl.load(
        gating_ptr + pid * E + offs_e,
        mask=valid,
        other=-float("inf"),
    ).to(tl.float32)

    max_l = tl.max(logits, axis=0)

    # Float32 → ascending-sortable bijection
    MIN32 = -2147483648
    logit_bits = logits.to(tl.int32, bitcast=True)
    sign_b = logit_bits >> 31
    key = tl.where(sign_b == 0, logit_bits ^ -1, logit_bits ^ MIN32)
    key = tl.where(valid, key, 0x7FFFFFFF)
    sk64 = key.to(tl.int64) & 0x00000000FFFFFFFF
    packed = (sk64 << 32) | offs_e.to(tl.int64)
    sorted_p = tl.sort(packed, descending=False)

    # Vectorized extraction of ALL sorted elements — no K-loop, no cross-lane reductions
    all_keys = ((sorted_p >> 32) & 0x00000000FFFFFFFF).to(tl.int32)
    all_ids = (sorted_p & 0x00000000FFFFFFFF).to(tl.int32)

    # Inverse bijection: recover original logit bits
    sign_k = all_keys >> 31
    all_bits = tl.where(sign_k < 0, all_keys ^ -1, all_keys ^ MIN32)
    all_logits = all_bits.to(tl.float32, bitcast=True)

    # Compute raw_exp for ALL BLOCK_E elements — vectorized, ~2 VALU clocks
    all_raw_exp = tl.math.exp2((all_logits - max_l) * 1.4426950408889634)

    # Sum only top-K for renorm — ONE masked reduction
    top_mask = offs_e < K
    renorm_raw = tl.sum(tl.where(top_mask, all_raw_exp, 0.0), axis=0)
    renorm_raw = tl.where(renorm_raw > 0.0, renorm_raw, 1.0)
    inv_renorm = 1.0 / renorm_raw

    # Load scales for top-K only (masked gather; scale array is tiny → L1 cached)
    all_scales = tl.load(
        per_expert_scale_ptr + all_ids.to(tl.int64),
        mask=top_mask,
        other=1.0,
    ).to(tl.float32)

    # Final weights: vectorized multiply (only top-K will be stored)
    all_weights = (all_raw_exp * inv_renorm * all_scales).to(tl.float32)

    if HAS_PADDING:
        # CUDA-graph padding rows hold stale activations; route them to the
        # -1 skip sentinel so they don't pull real experts' weights.
        is_pad = tl.load(is_padding_ptr + pid).to(tl.int1)
        all_ids = tl.where(is_pad, -1, all_ids)
        all_weights = tl.where(is_pad, 0.0, all_weights)

    # Write results with TWO masked stores — replaces K × 2 serial scalar stores
    base_off = pid * K + offs_e
    tl.store(topk_ids_ptr + base_off, all_ids, mask=top_mask)
    tl.store(topk_weights_ptr + base_off, all_weights, mask=top_mask)


def gemma4_fused_routing_kernel_triton(
    gating_output: torch.Tensor,
    topk: int,
    per_expert_scale: torch.Tensor,
    num_warps: int = 1,
    *,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    gating_output = gating_output.contiguous()
    per_expert_scale = per_expert_scale.contiguous()
    T, E = gating_output.shape
    weights = torch.empty(T, topk, dtype=torch.float32, device=gating_output.device)
    ids = torch.empty(T, topk, dtype=torch.int32, device=gating_output.device)
    BLOCK_E = triton.next_power_of_2(E)
    _gemma4_routing_kernel[(T,)](
        gating_output,
        per_expert_scale,
        weights,
        ids,
        is_padding if is_padding is not None else ids,
        E,
        topk,
        BLOCK_E,
        is_padding is not None,
        num_warps=num_warps,
    )
    return weights, ids


def gemma4_routing_function_torch(
    gating_output: torch.Tensor,
    topk: int,
    per_expert_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, topk_ids = torch.topk(gating_output, k=topk, dim=-1)
    router_probabilities = torch.nn.functional.softmax(gating_output, dim=-1)
    indicator = torch.nn.functional.one_hot(
        topk_ids, num_classes=gating_output.size(-1)
    ).sum(dim=-2)
    gate_weights = indicator * router_probabilities
    renorm_factor = torch.sum(gate_weights, dim=-1, keepdim=True)
    renorm_factor = torch.where(renorm_factor > 0.0, renorm_factor, 1.0)
    dispatch_weights = gate_weights / renorm_factor

    topk_weights = dispatch_weights.gather(1, topk_ids)

    # Fold per_expert_scale into routing weights
    expert_scales = per_expert_scale[topk_ids].to(topk_weights.dtype)
    topk_weights = topk_weights * expert_scales
    return topk_weights.to(torch.float32), topk_ids.to(torch.int32)


def _get_text_config(config):
    """Dereference text_config if config is a nested Gemma4Config.

    Gemma4 checkpoints use architectures=["Gemma4ForConditionalGeneration"]
    which yields a Gemma4Config with nested text_config. This function
    transparently returns the text config regardless of nesting.
    """
    if hasattr(config, "text_config"):
        return config.text_config
    return config



_QKV_SM90_INIT = False
_QKV_SM90_LAUNCH_FN = None
_QKV_SM90_TAIL_FN = None
_SET_PENDING_CONTIG_QKV = None
_EMPTY_DEP_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_qkv_sm90_launch():
    global _QKV_SM90_INIT, _QKV_SM90_LAUNCH_FN, _QKV_SM90_TAIL_FN, _SET_PENDING_CONTIG_QKV
    if not _QKV_SM90_INIT:
        _QKV_SM90_INIT = True
        if (
            os.environ.get("VLLM_GEMMA4_FUSED_QKV_SM90", "1") != "0"
            and current_platform.is_cuda()
            and current_platform.is_device_capability_family(90)
        ):
            from vllm._gemma4_31b_qkv_sm90 import (
                get_qkv_sm90_ext,
                set_pending_contig_qkv,
            )

            _ext = get_qkv_sm90_ext()
            _QKV_SM90_LAUNCH_FN = _ext.launch_qkv_norm_rope_cache_sm90
            _QKV_SM90_TAIL_FN = getattr(_ext, "launch_qkv_norm_rope_tail_inplace_sm90", None)
            _SET_PENDING_CONTIG_QKV = set_pending_contig_qkv
    return _QKV_SM90_LAUNCH_FN


def _get_empty_dep(t: torch.Tensor) -> torch.Tensor:
    key = (t.device, t.dtype)
    dep = _EMPTY_DEP_CACHE.get(key)
    if dep is None:
        dep = t.new_empty(0)
        _EMPTY_DEP_CACHE[key] = dep
    return dep


def gemma4_qkv_norm_rope_cache(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_out: torch.Tensor,
    layer_name: LayerNameType,
    eps: float,
) -> torch.Tensor:
    resolved = _resolve_layer_name(layer_name)
    attn_metadata, attn_layer, kv_cache, layer_slot_mapping = get_attention_context(
        resolved
    )
    if layer_slot_mapping is None or kv_cache is None or kv_cache.numel() == 0:
        q_out.zero_()
        return _get_empty_dep(qkv)
    num_tokens = qkv.shape[0]
    if num_tokens == 0:
        return _get_empty_dep(qkv)
    nq = q_out.shape[1]
    hd = q_out.shape[2]
    nkv = kv_cache.shape[1]
    bs = kv_cache.shape[2]
    sm90_fn = _get_qkv_sm90_launch()
    assert sm90_fn is not None, "gemma4_qkv_norm_rope_cache requires SM90 extension"
    n_tail_reqs = (
        getattr(attn_metadata, "sliding_tail_contig_num_reqs", 0)
        if attn_metadata is not None
        else 0
    )
    if (
        n_tail_reqs > 0
        and _QKV_SM90_TAIL_FN is not None
        and hd == 256
        and nq in (16, 32)
        and nkv == (nq // 2)
        and qkv.shape[1] == (nq + 2 * nkv) * hd
        and (bs & (bs - 1)) == 0
        and attn_layer is not None
        and getattr(attn_layer, "output_scale", None) is None
        and not torch.cuda.is_current_stream_capturing()
    ):
        impl = getattr(attn_layer, "impl", None)
        if (
            impl is not None
            and getattr(impl, "_sm90_fa3_fast_layer", False)
            and 0 <= getattr(impl, "_win_left", -1) <= 1023
            and getattr(impl, "_win_right", -1) == 0
            and attn_metadata.num_actual_tokens > 0
            and attn_metadata.num_actual_tokens <= num_tokens
        ):
            _QKV_SM90_TAIL_FN(
                qkv,
                positions,
                q_weight,
                k_weight,
                cos_sin_cache,
                layer_slot_mapping,
                kv_cache,
                attn_metadata.query_start_loc,
                n_tail_reqs,
                impl._win_left + 1,
                attn_metadata.num_actual_tokens,
                eps,
            )
            _SET_PENDING_CONTIG_QKV(kv_cache.data_ptr(), q_out.data_ptr(), qkv)
            return _get_empty_dep(qkv)
    if hd == 512 and kv_cache.shape[3] == 512:
        konly_fn = _get_konly_qkv_sm90_launch()
        konly_fn(
            qkv,
            positions,
            q_weight,
            k_weight,
            cos_sin_cache,
            layer_slot_mapping,
            q_out,
            kv_cache,
            eps,
        )
        return _get_empty_dep(qkv)
    sm90_fn(
        qkv,
        positions,
        q_weight,
        k_weight,
        cos_sin_cache,
        layer_slot_mapping,
        q_out,
        kv_cache,
        eps,
    )
    return _get_empty_dep(qkv)


def gemma4_qkv_norm_rope_cache_fake(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_out: torch.Tensor,
    layer_name: LayerNameType,
    eps: float,
) -> torch.Tensor:
    return qkv.new_empty(0)


direct_register_custom_op(
    op_name="gemma4_qkv_norm_rope_cache",
    op_func=gemma4_qkv_norm_rope_cache,
    mutates_args=["q_out"],
    fake_impl=gemma4_qkv_norm_rope_cache_fake,
)


_STATIC_Q_OUT_MAX_TOKENS: int | None = None
_STATIC_Q_OUT_MAX_Q_SIZE = 32 * 512  # covers sliding (32*256) and global (32*512)
_STATIC_Q_OUT_BUF: dict[tuple[torch.dtype, torch.device], torch.Tensor] = {}


def preallocate_gemma4_static_bufs(
    dtype: torch.dtype, device: torch.device, hidden_size: int = 5376
) -> None:
    max_toks = _get_static_q_out_max_tokens()
    if max_toks <= 0 or torch.cuda.is_current_stream_capturing():
        return
    key = (dtype, device)
    need_q = max_toks * _STATIC_Q_OUT_MAX_Q_SIZE
    need_o = max_toks * hidden_size
    if (
        _STATIC_Q_OUT_BUF.get(key) is None
        or _STATIC_Q_OUT_BUF[key].numel() < need_q
        or _STATIC_OPROJ_OUT_BUF.get(key) is None
        or _STATIC_OPROJ_OUT_BUF[key].numel() < need_o
    ):
        torch.cuda.empty_cache()
        if _STATIC_Q_OUT_BUF.get(key) is None or _STATIC_Q_OUT_BUF[key].numel() < need_q:
            _STATIC_Q_OUT_BUF[key] = torch.empty((need_q,), dtype=dtype, device=device)
        if (
            _STATIC_OPROJ_OUT_BUF.get(key) is None
            or _STATIC_OPROJ_OUT_BUF[key].numel() < need_o
        ):
            _STATIC_OPROJ_OUT_BUF[key] = torch.empty(
                (need_o,), dtype=dtype, device=device
            )


def _get_static_q_out_max_tokens() -> int:
    global _STATIC_Q_OUT_MAX_TOKENS
    if _STATIC_Q_OUT_MAX_TOKENS is None:
        env_v = os.environ.get("VLLM_GEMMA4_STATIC_Q_OUT_MAX_TOKENS")
        if env_v is not None:
            _STATIC_Q_OUT_MAX_TOKENS = int(env_v)
        else:
            try:
                from vllm.config import get_current_vllm_config

                sizes = get_current_vllm_config().compilation_config.cudagraph_capture_sizes
                _STATIC_Q_OUT_MAX_TOKENS = max(sizes) if sizes else 0
            except Exception:
                _STATIC_Q_OUT_MAX_TOKENS = 256
    return _STATIC_Q_OUT_MAX_TOKENS


def _alloc_q_out(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    # For piecewise CUDAGraph sizes (num_tokens <= max capture size), return a
    # contiguous view of a lazily allocated persistent buffer (8 MiB at max=256)
    # so downstream CUDAGraphWrapper input_addresses remain strictly invariant
    # across capture and replay (fixes 3dc117d6e1 stale-ptr NaN). Larger eager
    # batches (incl. M=16384 profile_run) allocate dynamically inside this
    # splitting op AFTER the prior layer's attn_out is freed (-256 MiB peak).
    q_size = num_heads * head_dim
    max_toks = _get_static_q_out_max_tokens()
    if 0 < num_tokens <= max_toks and q_size <= _STATIC_Q_OUT_MAX_Q_SIZE:
        key = (dtype, device)
        buf = _STATIC_Q_OUT_BUF.get(key)
        need = max_toks * _STATIC_Q_OUT_MAX_Q_SIZE
        if buf is None or buf.numel() < need:
            buf = torch.empty((need,), dtype=dtype, device=device)
            _STATIC_Q_OUT_BUF[key] = buf
        return buf[: num_tokens * q_size].view(num_tokens, num_heads, head_dim)
    return torch.empty((num_tokens, num_heads, head_dim), dtype=dtype, device=device)


_QKV_CHUNK_MIN_TOKENS = int(
    os.environ.get("VLLM_GEMMA4_QKV_CHUNK_MIN_TOKENS", "10240")
)

_TRY_QUACK_ATTN_PROJ_31B = None
_VLLM_CUSTOM_OPS = None


def _get_try_quack_attn_proj_31b():
    global _TRY_QUACK_ATTN_PROJ_31B
    fn = _TRY_QUACK_ATTN_PROJ_31B
    if fn is None:
        from vllm._gemma4_31b_quack_sm90 import try_quack_attn_proj_31b

        _TRY_QUACK_ATTN_PROJ_31B = fn = try_quack_attn_proj_31b
    return fn


def _get_vllm_ops():
    global _VLLM_CUSTOM_OPS
    mod = _VLLM_CUSTOM_OPS
    if mod is None:
        from vllm import _custom_ops as vllm_ops

        _VLLM_CUSTOM_OPS = mod = vllm_ops
    return mod


def _attn_proj_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    if x.shape[0] >= 2048 and _get_try_quack_attn_proj_31b()(x, w, out=out) is not None:
        return
    torch.ops.vllm.gemma4_31b_attn_proj_linear_into(x, w, out)


def _release_tensor_storage_if_dynamic(t: torch.Tensor) -> bool:
    if (
        torch.cuda.is_current_stream_capturing()
        or t.storage_offset() != 0
        or not t.is_contiguous()
    ):
        return False
    st = t.untyped_storage()
    if st.nbytes() == 0:
        return True
    ptr = t.data_ptr()
    for b in _STATIC_Q_OUT_BUF.values():
        if b.data_ptr() == ptr:
            return False
    for b in _STATIC_OPROJ_OUT_BUF.values():
        if b.data_ptr() == ptr:
            return False
    st.resize_(0)
    return True


def gemma4_qkv_proj_norm_rope_cache(
    hidden_states: torch.Tensor,
    w_qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_heads: int,
    head_dim: int,
    layer_name: LayerNameType,
    eps: float,
    residual: torch.Tensor | None = None,
    input_norm_weight: torch.Tensor | None = None,
    input_norm_eps: float = 1e-6,
) -> torch.Tensor:
    num_tokens = hidden_states.shape[0]
    dtype = hidden_states.dtype
    device = hidden_states.device
    if num_tokens == 0:
        return _alloc_q_out(0, num_heads, head_dim, dtype, device)
    chunk_min = _QKV_CHUNK_MIN_TOKENS
    resolved = _resolve_layer_name(layer_name)
    attn_metadata, attn_layer, kv_cache, layer_slot_mapping = get_attention_context(
        resolved
    )
    n_tail_reqs = (
        getattr(attn_metadata, "sliding_tail_contig_num_reqs", 0)
        if attn_metadata is not None
        else 0
    )
    if (
        chunk_min <= 0
        or num_tokens < chunk_min
        or (chunk_min >= 10240 and head_dim <= 256 and num_tokens <= 12288)
        or n_tail_reqs > 0
    ):
        qkv = torch.ops.vllm.gemma4_31b_attn_proj_dispatch(hidden_states, w_qkv)
        if (
            n_tail_reqs > 0
            and layer_slot_mapping is not None
            and kv_cache is not None
            and kv_cache.numel() > 0
            and kv_cache.stride(-1) == 1
            and head_dim == 256
            and num_heads in (16, 32)
            and qkv.dtype in (torch.bfloat16, torch.float16)
            and kv_cache.dtype == qkv.dtype
            and qkv.is_contiguous()
            and attn_layer is not None
            and getattr(attn_layer, "output_scale", None) is None
            and not torch.cuda.is_current_stream_capturing()
        ):
            _get_qkv_sm90_launch()
            nkv = kv_cache.shape[1]
            bs = kv_cache.shape[2]
            impl = getattr(attn_layer, "impl", None)
            if (
                _QKV_SM90_TAIL_FN is not None
                and _SET_PENDING_CONTIG_QKV is not None
                and nkv == (num_heads // 2)
                and qkv.shape[1] == (num_heads + 2 * nkv) * head_dim
                and bs >= 16
                and (bs & (bs - 1)) == 0
                and impl is not None
                and not getattr(impl, "_is_per_token_head_quant", False)
                and getattr(impl, "_sm90_fa3_fast_layer", False)
                and getattr(impl, "_pop_pending_contig_qkv", None) is not None
                and 0 <= getattr(impl, "_win_left", -1) <= 1023
                and getattr(impl, "_win_right", -1) == 0
                and getattr(attn_metadata, "mm_prefix_range_tensor", None) is None
                and getattr(attn_metadata, "rswa_prefix_lens", None) is None
                and getattr(attn_metadata, "causal", False) is True
                and getattr(attn_metadata, "max_query_len", 0) > 1
                and getattr(attn_metadata, "max_seq_len", 0) > 0
                and attn_metadata.seq_lens.shape[0] > 0
                and attn_metadata.num_actual_tokens > 0
                and attn_metadata.num_actual_tokens <= num_tokens
            ):
                _QKV_SM90_TAIL_FN(
                    qkv,
                    positions,
                    q_weight,
                    k_weight,
                    cos_sin_cache,
                    layer_slot_mapping,
                    kv_cache,
                    attn_metadata.query_start_loc,
                    n_tail_reqs,
                    impl._win_left + 1,
                    attn_metadata.num_actual_tokens,
                    eps,
                )
                # Alias q_out to a 0-byte contiguous view of qkv: triton_attn pops
                # contig_qkv via q_in.data_ptr() and never reads q_out elements
                # (-200 MiB at M=12800 warmup, -256 MiB at M=16384 live serving).
                q_out = qkv.view(-1)[: num_tokens * num_heads * head_dim].view(
                    num_tokens, num_heads, head_dim
                )
                _SET_PENDING_CONTIG_QKV(kv_cache.data_ptr(), q_out.data_ptr(), qkv)
                return q_out
        q_out = _alloc_q_out(num_tokens, num_heads, head_dim, dtype, device)
        gemma4_qkv_norm_rope_cache(
            qkv,
            positions,
            q_weight,
            k_weight,
            cos_sin_cache,
            q_out,
            layer_name,
            eps,
        )
        return q_out
    # For global hd=512 batches with M > 12288, release dead normed_in (168 MiB)
    # BEFORE allocating q_out (512 MiB) and recompute RMSNorm per 1024/2048-row
    # slice from residual. Downstream gemma4_keqv_attn_oproj_post_norm_into
    # resizes hidden_states's storage back after freeing q_out (peak 726.5 MiB).
    recompute_norm = (
        head_dim == 512
        and num_tokens > 12288
        and residual is not None
        and input_norm_weight is not None
        and hidden_states.data_ptr() != residual.data_ptr()
        and _release_tensor_storage_if_dynamic(hidden_states)
    )
    q_out = _alloc_q_out(num_tokens, num_heads, head_dim, dtype, device)
    if recompute_norm:
        vllm_ops = _get_vllm_ops()

        assert residual is not None and input_norm_weight is not None
        # Keep peak <= 866 MiB: at M<=13824, 573.8 + 279.0 = 852.8 MiB (ch=6144: -1.27ms/10L @ 12300);
        # at M=16384, 680.0 + 186.0 = 866.0 MiB (ch=4096). Reuse a single qkv_buf across chunks.
        chunk = 6144 if num_tokens <= 13824 else 4096
        buf_rows = min(chunk, num_tokens)
        x_buf = torch.empty((buf_rows, residual.shape[1]), dtype=dtype, device=device)
        qkv_buf = torch.empty((buf_rows, w_qkv.shape[0]), dtype=dtype, device=device)
        no_kv = layer_slot_mapping is None or kv_cache is None or kv_cache.numel() == 0
        fn = None
        if not no_kv:
            is_konly = head_dim == 512 and kv_cache.shape[3] == 512
            fn = _get_konly_qkv_sm90_launch() if is_konly else _get_qkv_sm90_launch()
            assert fn is not None, (
                "gemma4_qkv_proj_norm_rope_cache requires SM90 extension"
            )
        for s0 in range(0, num_tokens, chunk):
            s1 = min(s0 + chunk, num_tokens)
            cur = s1 - s0
            x_sl = x_buf[:cur]
            qkv_sl = qkv_buf[:cur]
            vllm_ops.rms_norm(x_sl, residual[s0:s1], input_norm_weight, input_norm_eps)
            _attn_proj_into(x_sl, w_qkv, qkv_sl)
            if fn is not None:
                fn(
                    qkv_sl,
                    positions[s0:s1],
                    q_weight,
                    k_weight,
                    cos_sin_cache,
                    layer_slot_mapping[s0:s1],
                    q_out[s0:s1],
                    kv_cache,
                    eps,
                )
        del x_buf, qkv_buf
        if no_kv:
            q_out.zero_()
        return q_out
    if head_dim >= 512:
        chunk = 4096 if num_tokens <= 12288 else 2048
    else:
        # Sliding hd=256 M>12288: residual(168)+hidden(168)+q_out(256)+qkv_buf(256)=848 MiB < 866 MiB.
        chunk = 8192 if num_tokens <= 16384 else 4096
    qkv_buf = torch.empty(
        (min(chunk, num_tokens), w_qkv.shape[0]), dtype=dtype, device=device
    )
    if layer_slot_mapping is None or kv_cache is None or kv_cache.numel() == 0:
        for s0 in range(0, num_tokens, chunk):
            s1 = min(s0 + chunk, num_tokens)
            _attn_proj_into(hidden_states[s0:s1], w_qkv, qkv_buf[: s1 - s0])
        del qkv_buf
        q_out.zero_()
        return q_out
    is_konly = head_dim == 512 and kv_cache.shape[3] == 512
    fn = _get_konly_qkv_sm90_launch() if is_konly else _get_qkv_sm90_launch()
    assert fn is not None, "gemma4_qkv_proj_norm_rope_cache requires SM90 extension"
    for s0 in range(0, num_tokens, chunk):
        s1 = min(s0 + chunk, num_tokens)
        qkv_sl = qkv_buf[: s1 - s0]
        _attn_proj_into(hidden_states[s0:s1], w_qkv, qkv_sl)
        fn(
            qkv_sl,
            positions[s0:s1],
            q_weight,
            k_weight,
            cos_sin_cache,
            layer_slot_mapping[s0:s1],
            q_out[s0:s1],
            kv_cache,
            eps,
        )
    del qkv_buf
    return q_out


def gemma4_qkv_proj_norm_rope_cache_fake(
    hidden_states: torch.Tensor,
    w_qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    num_heads: int,
    head_dim: int,
    layer_name: LayerNameType,
    eps: float,
    residual: torch.Tensor | None = None,
    input_norm_weight: torch.Tensor | None = None,
    input_norm_eps: float = 1e-6,
) -> torch.Tensor:
    return hidden_states.new_empty((hidden_states.shape[0], num_heads, head_dim))


direct_register_custom_op(
    op_name="gemma4_qkv_proj_norm_rope_cache",
    op_func=gemma4_qkv_proj_norm_rope_cache,
    mutates_args=["hidden_states"],
    fake_impl=gemma4_qkv_proj_norm_rope_cache_fake,
)


def gemma4_keqv_attn_inplace(
    q_out: torch.Tensor,
    layer_name: LayerNameType,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    unified_attention_with_output(
        q_out,
        None,
        None,
        q_out,
        layer_name,
        kv_cache_dummy_dep=kv_cache_dummy_dep,
    )


def gemma4_keqv_attn_inplace_fake(
    q_out: torch.Tensor,
    layer_name: LayerNameType,
    kv_cache_dummy_dep: torch.Tensor | None = None,
) -> None:
    return None


direct_register_custom_op(
    op_name="gemma4_keqv_attn_inplace",
    op_func=gemma4_keqv_attn_inplace,
    mutates_args=["q_out"],
    fake_impl=gemma4_keqv_attn_inplace_fake,
)


_STATIC_OPROJ_OUT_BUF: dict[tuple[torch.dtype, torch.device], torch.Tensor] = {}


def gemma4_keqv_attn_oproj(
    q_out: torch.Tensor,
    w_o: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    # Run global k_eq_v attention in-place on q_out (512 MiB at M=16384) and
    # immediately execute o_proj inside the same splitting op so q_out is freed
    # BEFORE entering the downstream piecewise subgraph containing MLP (-512 MiB
    # overlap at M=16384 profile_run). For piecewise CUDAGraph sizes (M <= max
    # capture size), copy into a lazily allocated 2.625 MiB persistent buffer so
    # downstream CUDAGraphWrapper input_addresses remain strictly invariant.
    unified_attention_with_output(q_out, None, None, q_out, layer_name)
    num_tokens = q_out.shape[0]
    hidden_size = w_o.shape[0]
    if num_tokens == 0:
        return q_out.new_empty((0, hidden_size))
    q_size = q_out.shape[1] * q_out.shape[2]
    q_flat = q_out.view(num_tokens, q_size)
    max_toks = _get_static_q_out_max_tokens()
    if num_tokens <= max_toks:
        key = (q_out.dtype, q_out.device)
        buf = _STATIC_OPROJ_OUT_BUF.get(key)
        need = max_toks * hidden_size
        if buf is None or buf.numel() < need:
            if not torch.cuda.is_current_stream_capturing():
                torch.cuda.empty_cache()
            buf = torch.empty((need,), dtype=q_out.dtype, device=q_out.device)
            _STATIC_OPROJ_OUT_BUF[key] = buf
        dst = buf[: num_tokens * hidden_size].view(num_tokens, hidden_size)
        torch.ops.vllm.gemma4_31b_attn_proj_linear_into(q_flat, w_o, dst)
        return dst
    return torch.ops.vllm.gemma4_31b_attn_proj_dispatch(q_flat, w_o)


def gemma4_keqv_attn_oproj_fake(
    q_out: torch.Tensor,
    w_o: torch.Tensor,
    layer_name: LayerNameType,
) -> torch.Tensor:
    return q_out.new_empty((q_out.shape[0], w_o.shape[0]))


direct_register_custom_op(
    op_name="gemma4_keqv_attn_oproj",
    op_func=gemma4_keqv_attn_oproj,
    mutates_args=["q_out"],
    fake_impl=gemma4_keqv_attn_oproj_fake,
)


def gemma4_keqv_attn_oproj_into(
    q_out: torch.Tensor,
    w_o: torch.Tensor,
    o_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    # Zero-allocation variant of gemma4_keqv_attn_oproj: writes o_proj directly
    # into the dead normed_in buffer (o_out, [M, 5376]), eliminating the final
    # 168 MiB normed_in + o_out overlap at M=16384 (1,016 -> 848 MiB / 0.83 GiB).
    unified_attention_with_output(q_out, None, None, q_out, layer_name)
    num_tokens = q_out.shape[0]
    if num_tokens == 0:
        return
    q_size = q_out.shape[1] * q_out.shape[2]
    q_flat = q_out.view(num_tokens, q_size)
    if num_tokens >= 3072 and _get_try_quack_attn_proj_31b()(q_flat, w_o, out=o_out) is not None:
        return
    torch.ops.vllm.gemma4_31b_attn_proj_linear_into(q_flat, w_o, o_out)


def gemma4_keqv_attn_oproj_into_fake(
    q_out: torch.Tensor,
    w_o: torch.Tensor,
    o_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    return None


direct_register_custom_op(
    op_name="gemma4_keqv_attn_oproj_into",
    op_func=gemma4_keqv_attn_oproj_into,
    mutates_args=["q_out", "o_out"],
    fake_impl=gemma4_keqv_attn_oproj_into_fake,
)


def gemma4_keqv_attn_oproj_post_norm_into(
    q_out: torch.Tensor,
    w_o: torch.Tensor,
    o_out: torch.Tensor,
    residual: torch.Tensor,
    post_attn_w: torch.Tensor,
    pre_ffn_w: torch.Tensor,
    norm_eps: float,
    layer_name: LayerNameType,
) -> None:
    # Identical kernel stream to gemma4_keqv_attn_oproj_into + post_attn_pre_ffn_norm_
    # for M <= 12288. For M > 12288, chunks o_proj + post_attn_norm in 2048-row
    # slices (21 MiB), releases q_out (512 MiB), restores o_out (168 MiB), and
    # computes pre_ffn_norm(residual) into o_out -> peak 701 MiB instead of 1016 MiB.
    unified_attention_with_output(q_out, None, None, q_out, layer_name)
    num_tokens = q_out.shape[0]
    if num_tokens == 0:
        return
    q_size = q_out.shape[1] * q_out.shape[2]
    q_flat = q_out.view(num_tokens, q_size)
    hidden_size = o_out.shape[1]
    need_bytes = num_tokens * hidden_size * o_out.element_size()
    # At M<=16384, q_out(512)+residual(168)+o_out(168)=848 MiB < 866 MiB recompute_norm peak,
    # so restoring o_out before o_proj avoids chunked o_buf + wasted pre_ffn_norm + trailing rms_norm.
    if num_tokens <= 16384:
        st = o_out.untyped_storage()
        if st.nbytes() < need_bytes:
            st.resize_(need_bytes)
        ran_quack = (
            num_tokens >= 3072
            and _get_try_quack_attn_proj_31b()(q_flat, w_o, out=o_out) is not None
        )
        if not ran_quack:
            torch.ops.vllm.gemma4_31b_attn_proj_linear_into(q_flat, w_o, o_out)
        torch.ops.vllm.gemma4_31b_post_attn_pre_ffn_norm_(
            o_out, residual, post_attn_w, pre_ffn_w, norm_eps
        )
        if num_tokens > 12288:
            _release_tensor_storage_if_dynamic(q_out)
        return
    vllm_ops = _get_vllm_ops()
    try_quack = _get_try_quack_attn_proj_31b()

    chunk = 8192
    o_buf = torch.empty((chunk, hidden_size), dtype=o_out.dtype, device=o_out.device)
    for s0 in range(0, num_tokens, chunk):
        s1 = min(s0 + chunk, num_tokens)
        o_sl = o_buf[: s1 - s0]
        if try_quack(q_flat[s0:s1], w_o, out=o_sl) is None:
            torch.ops.vllm.gemma4_31b_attn_proj_linear_into(q_flat[s0:s1], w_o, o_sl)
        torch.ops.vllm.gemma4_31b_post_attn_pre_ffn_norm_(
            o_sl, residual[s0:s1], post_attn_w, pre_ffn_w, norm_eps
        )
    del o_buf
    _release_tensor_storage_if_dynamic(q_out)
    st = o_out.untyped_storage()
    if st.nbytes() < need_bytes:
        st.resize_(need_bytes)
    vllm_ops.rms_norm(o_out, residual, pre_ffn_w, norm_eps)


def gemma4_keqv_attn_oproj_post_norm_into_fake(
    q_out: torch.Tensor,
    w_o: torch.Tensor,
    o_out: torch.Tensor,
    residual: torch.Tensor,
    post_attn_w: torch.Tensor,
    pre_ffn_w: torch.Tensor,
    norm_eps: float,
    layer_name: LayerNameType,
) -> None:
    return None


direct_register_custom_op(
    op_name="gemma4_keqv_attn_oproj_post_norm_into",
    op_func=gemma4_keqv_attn_oproj_post_norm_into,
    mutates_args=["q_out", "o_out", "residual"],
    fake_impl=gemma4_keqv_attn_oproj_post_norm_into_fake,
)


def gemma4_31b_oproj_consume_into(
    attn_output: torch.Tensor,
    w_o: torch.Tensor,
    o_out: torch.Tensor,
) -> None:
    need_bytes = o_out.numel() * o_out.element_size()
    st = o_out.untyped_storage()
    if st.nbytes() < need_bytes:
        st.resize_(need_bytes)
    _attn_proj_into(attn_output, w_o, o_out)
    if attn_output.shape[0] > 12288:
        _release_tensor_storage_if_dynamic(attn_output)


def gemma4_31b_oproj_consume_into_fake(
    attn_output: torch.Tensor,
    w_o: torch.Tensor,
    o_out: torch.Tensor,
) -> None:
    return None


direct_register_custom_op(
    op_name="gemma4_31b_oproj_consume_into",
    op_func=gemma4_31b_oproj_consume_into,
    mutates_args=["attn_output", "o_out"],
    fake_impl=gemma4_31b_oproj_consume_into_fake,
)


_KONLY_QKV_SM90_FN = None


def _get_konly_qkv_sm90_launch():
    global _KONLY_QKV_SM90_FN
    if _KONLY_QKV_SM90_FN is None:
        from vllm._gemma4_31b_konly_sm90 import get_gemma4_31b_konly_ext

        _KONLY_QKV_SM90_FN = get_gemma4_31b_konly_ext().launch_qkv_norm_rope_cache_hd512_konly_sm90
    return _KONLY_QKV_SM90_FN


def _init_gemma4_keqv_inv_k_norm(model: nn.Module) -> int:
    count = 0
    konly_count = 0
    want_konly = (
        os.environ.get("VLLM_GEMMA4_KEQV_K_ONLY_CACHE", "1") != "0"
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(90)
    )
    shared_cs_128 = None
    konly_ext = None
    for m in model.modules():
        if not isinstance(m, Gemma4Attention):
            continue
        if (
            not getattr(m, "is_sliding", True)
            and getattr(m, "head_dim", 0) == 512
            and getattr(m, "num_kv_heads", 0) in (1, 2, 4)
            and getattr(m.config, "attention_k_eq_v", False)
            and hasattr(m, "k_norm")
            and hasattr(m, "v_norm")
            and not getattr(m.v_norm, "has_weight", True)
            and getattr(m, "rotary_emb", None) is not None
            and getattr(m.rotary_emb, "rope_angles", -1) == 64
            and getattr(m.rotary_emb, "is_neox_style", False)
            and hasattr(m, "attn")
            and hasattr(m.attn, "impl")
            and hasattr(m.attn.impl, "_keqv_inv_k_norm")
        ):
            w = m.k_norm.weight.detach()
            if w.numel() == 512 and bool((w == w[0]).all().item()):
                c = float(w[0].float().item())
                if abs(c) > 1e-4:
                    m.attn.impl._keqv_inv_k_norm = 1.0 / c
                    count += 1
                    if (
                        want_konly
                        and getattr(m, "num_heads", 0) == 32
                        and getattr(m, "num_kv_heads", 0) == 4
                        and getattr(m, "_use_fused_qkv_norm_rope_cache", False)
                        and getattr(m.attn.impl, "_sm80_fast_layer", False)
                        and hasattr(m.attn.impl, "_keqv_k_only_cache")
                    ):
                        if konly_ext is None:
                            from vllm._gemma4_31b_konly_sm90 import (
                                build_keqv_cos_sin_128_bf16,
                                get_gemma4_31b_konly_ext,
                            )

                            konly_ext = get_gemma4_31b_konly_ext()
                            global _KONLY_QKV_SM90_FN
                            _KONLY_QKV_SM90_FN = (
                                konly_ext.launch_qkv_norm_rope_cache_hd512_konly_sm90
                            )
                            shared_cs_128 = build_keqv_cos_sin_128_bf16(m.rotary_emb)
                        m.attn.impl._keqv_k_only_cache = True
                        m.attn.impl._keqv_cos_sin_128 = shared_cs_128
                        m.attn.impl._keqv_konly_dispatch_fn = (
                            konly_ext.dispatch_hd512_konly_bs64_attn
                        )
                        konly_count += 1
    if konly_count > 0:
        logger.info(
            "Enabled lossless k_eq_v K-only global hd=512 KV cache (head_size_v=0, bs=64) on %d layers",
            konly_count,
        )
    elif count > 0:
        logger.info(
            "Enabled lossless k_eq_v 75%%-V-skip global hd=512 attention on %d layers",
            count,
        )
    return count


class Gemma4MLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = get_act_and_mul_fn(hidden_activation)
        self._use_31b_sm90_mlp = (
            os.environ.get("VLLM_GEMMA4_31B_MLP_SM90", "1") != "0"
            and current_platform.is_cuda()
            and current_platform.is_device_capability((9, 0))
            and get_tensor_model_parallel_world_size() == 1
            and hidden_size == 5376
            and intermediate_size == 21504
            and hidden_activation == "gelu_pytorch_tanh"
            and isinstance(self.gate_up_proj.quant_method, UnquantizedLinearMethod)
            and isinstance(self.down_proj.quant_method, UnquantizedLinearMethod)
        )
        if self._use_31b_sm90_mlp:
            from vllm._gemma4_31b_mlp_sm90 import warmup_gemma4_31b_mlp_sm90

            w_gu = self.gate_up_proj.weight
            w_dn = self.down_proj.weight
            warmup_gemma4_31b_mlp_sm90(
                device=w_gu.device if w_gu.is_cuda else None,
                w_gu=w_gu if w_gu.is_cuda else None,
                w_dn=w_dn if w_dn.is_cuda else None,
            )
            logger.info_once(
                "Enabled SM90a Gemma4 31B fused dense MLP kernels (PDL decode + QuACK WGMMA prefill)"
            )

    def forward(
        self, x: torch.Tensor, inplace_x: bool = False, chunk_10k: bool = False
    ) -> torch.Tensor:
        if (
            self._use_31b_sm90_mlp
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and type(self.gate_up_proj) is MergedColumnParallelLinear
            and type(self.down_proj) is RowParallelLinear
            and self.gate_up_proj.weight.dtype == torch.bfloat16
            and self.down_proj.weight.dtype == torch.bfloat16
            and not envs.VLLM_BATCH_INVARIANT
        ):
            if inplace_x:
                if chunk_10k:
                    torch.ops.vllm.gemma4_31b_mlp_forward_inplace_10k(
                        x, self.gate_up_proj.weight, self.down_proj.weight
                    )
                else:
                    torch.ops.vllm.gemma4_31b_mlp_forward_inplace(
                        x, self.gate_up_proj.weight, self.down_proj.weight
                    )
                return x
            return torch.ops.vllm.gemma4_31b_mlp_forward(
                x, self.gate_up_proj.weight, self.down_proj.weight
            )
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        return x


class Gemma4Router(nn.Module):
    """Router for Gemma4 MoE that preprocesses input before projection.

    Applies RMSNorm (no learned weight), root_size scaling
    (hidden_size^{-0.5}), then a learned per-dimension scale before
    projecting to expert logits.

    This preprocessing is applied ONLY to the router's input, not to
    the expert MLPs' input.
    """

    def __init__(
        self,
        config,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size

        # RMSNorm without learned weight — pure normalization only
        self.norm = RMSNorm(self.hidden_size, eps=config.rms_norm_eps, has_weight=False)
        # Per-dimension learned scale, applied after norm + root_size
        self.scale = nn.Parameter(torch.ones(self.hidden_size))
        # Per-expert output scale folded into routing weights so that
        # MoERunner's fused kernel computes: Σ_e (expert_e * w_e * scale_e)
        self.per_expert_scale = nn.Parameter(torch.ones(config.num_experts))
        # Constant 1/sqrt(hidden_size) scaling factor
        self.register_buffer(
            "root_size",
            torch.tensor(self.hidden_size**-0.5),
            persistent=False,
        )
        # Project to expert logits; replicated across TP for consistent routing
        # GateLinear supports bf16 W/A → fp32 output, which is important
        # because the topk kernel often needs fp32 for stable routing.
        self.proj = GateLinear(
            self.hidden_size,
            config.num_experts,
            bias=False,
            out_dtype=torch.float32,
            prefix=f"{prefix}.proj",
        )

    def routing_function(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Softmax over ALL experts → top-k → renormalize.

        MoERunner's built-in fused_topk scopes softmax differently, so Gemma4
        needs its own routing for numerical correctness.

        NOTE: self.per_expert_scale is read at call time (not captured into a
        local) so that torch.func.functional_call parameter substitution
        reaches the routing function correctly.
        """
        if current_platform.is_cuda_alike() or current_platform.is_xpu():
            return gemma4_fused_routing_kernel_triton(
                gating_output,
                topk,
                self.per_expert_scale,
                is_padding=get_moe_padding_mask(gating_output.shape[0]),
            )

        return gemma4_routing_function_torch(gating_output, topk, self.per_expert_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw router logits [T, E]."""
        x = self.norm(x)
        x = x * self.root_size.to(x.dtype)
        x = x * self.scale.to(x.dtype)
        router_logits, _ = self.proj(x)
        return router_logits


class Gemma4Attention(nn.Module):
    def __init__(
        self,
        config,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_position_embeddings: int,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        attn_logits_soft_cap: float | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = hidden_size

        tp_size = get_tensor_model_parallel_world_size()
        self.tp_rank = get_tensor_model_parallel_rank()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        # Gemma4 uses scaling=1.0.
        # Unlike Gemma2/3, query_pre_attn_scalar is NOT used here;
        # Q/K norms with learnable weights handle scaling implicitly.
        self.scaling = 1.0

        layer_idx = extract_layer_index(prefix)
        layer_type = config.layer_types[layer_idx]
        num_kv_shared_layers = getattr(config, "num_kv_shared_layers", 0)
        attention_k_eq_v = getattr(config, "attention_k_eq_v", False)
        first_kv_shared_layer_idx = config.num_hidden_layers - num_kv_shared_layers
        self.is_kv_shared_layer = (
            num_kv_shared_layers > 0 and layer_idx >= first_kv_shared_layer_idx
        )
        self.is_sliding = layer_type == "sliding_attention"
        self.attention_k_eq_v = bool(attention_k_eq_v and not self.is_sliding)

        if self.is_kv_shared_layer:
            # K/V come from the target layer's cache, so like HF this layer
            # only has q_proj (and no k_norm/v_norm).
            self.q_proj = ColumnParallelLinear(
                hidden_size,
                self.total_num_heads * self.head_dim,
                bias=config.attention_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.q_proj",
            )
        else:
            # QKVParallelLinear handles GQA correctly for all layer types.
            # k_eq_v layers load K weights into both K and V slots via
            # hf_to_vllm_mapper — no structural difference needed.
            self.qkv_proj = QKVParallelLinear(
                hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=config.attention_bias,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            if attention_k_eq_v and not self.is_sliding:
                # k_proj LoRA must be applied to the V slice
                self.qkv_proj.lora_packed_modules = ["q_proj", "k_proj", "k_proj"]
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            # V norm: no learnable scale (pure normalization only)
            self.v_norm = RMSNorm(
                self.head_dim, eps=config.rms_norm_eps, has_weight=False
            )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=config.attention_bias,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        # Q norm: output = norm(x) * weight (learnable per-head scale)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        sliding_window = config.sliding_window if self.is_sliding else None

        # Initialize RoPE based on layer type.
        # Gemma4 uses different RoPE parameters for sliding vs full attention.
        if layer_type in config.rope_parameters:
            # Per-layer-type rope config (dict format).
            # rope_parameters already contains the correct
            # partial_rotary_factor per layer type (1.0 for full
            # attention, 1.0 for sliding). Do NOT override with
            # global_partial_rotary_factor — that config key is
            # not needed for Gemma4 — config uses per-layer rope_parameters.
            rope_parameters = dict(config.rope_parameters[layer_type])
        else:
            # Legacy config format fallback.
            rope_parameters = dict(config.rope_parameters.copy())
            if self.is_sliding:
                rope_parameters["rope_theta"] = getattr(
                    config, "rope_local_base_freq", 10000.0
                )

        # KV sharing: layers in the last `num_kv_shared_layers` share KV
        # cache with earlier layers of the same type.
        kv_sharing_target_layer_name = None
        if self.is_kv_shared_layer:
            # Find the last non-shared layer of the same attention type
            prev_layers = config.layer_types[:first_kv_shared_layer_idx]
            current_layer_type = config.layer_types[layer_idx]
            kv_shared_layer_index = (
                len(prev_layers) - 1 - prev_layers[::-1].index(current_layer_type)
            )
            if kv_shared_layer_index >= 0:
                if ".layers." in prefix:
                    param_name_before_layers = prefix.split(".layers.")[0]
                else:
                    raise ValueError(
                        "Unexpected prefix format for Gemma4Attention: "
                        f"'{prefix}'. Expected to contain '.layers.'."
                    )
                kv_sharing_target_layer_name = (
                    f"{param_name_before_layers}.layers."
                    f"{kv_shared_layer_index}.self_attn.attn"
                )

        rope_max_position = max_position_embeddings
        rope_type = rope_parameters.get(
            "rope_type", rope_parameters.get("type", "default")
        )
        if os.environ.get("VLLM_GEMMA4_TRIM_ROPE_CACHE", "1") != "0" and rope_type in (
            "default",
            "proportional",
        ):
            try:
                vllm_cfg = get_current_vllm_config()
                mc = getattr(vllm_cfg, "model_config", None)
                sc = getattr(vllm_cfg, "scheduler_config", None)
                max_model_len = getattr(mc, "max_model_len", None)
                max_batched = getattr(sc, "max_num_batched_tokens", 0) or 0
                if isinstance(max_model_len, int) and max_model_len > 0:
                    rope_max_position = min(
                        max_position_embeddings,
                        max(max_model_len, int(max_batched)) + 64,
                    )
            except AssertionError:
                pass
        if rope_max_position < max_position_embeddings:
            logger.info_once(
                "Trimmed Gemma4 RoPE cos_sin_cache max_position: %d -> %d",
                max_position_embeddings,
                rope_max_position,
            )

        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=rope_max_position,
            rope_parameters=rope_parameters,
            is_neox_style=True,
        )
        self._use_31b_sm90_attn_proj = False
        if (
            os.environ.get("VLLM_GEMMA4_31B_ATTN_PROJ_SM90", "1") != "0"
            and current_platform.is_cuda()
            and current_platform.is_device_capability((9, 0))
            and tp_size == 1
            and hidden_size == 5376
            and not config.attention_bias
            and not self.is_kv_shared_layer
            and isinstance(self.qkv_proj.quant_method, UnquantizedLinearMethod)
            and isinstance(self.o_proj.quant_method, UnquantizedLinearMethod)
            and self.q_size in (8192, 16384)
        ):
            from vllm._gemma4_31b_attn_proj_sm90 import (
                get_gemma4_31b_attn_proj_sm90_ext,
            )

            if get_gemma4_31b_attn_proj_sm90_ext() is not None:
                self._use_31b_sm90_attn_proj = True
                logger.info_once(
                    "Enabled SM90a Gemma4 31B attention projection kernels"
                )

        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            logits_soft_cap=attn_logits_soft_cap,
            per_layer_sliding_window=sliding_window,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            # Gemma4 vision bidi: on sliding layers the bidirectional image
            # block must stay within the sliding window, matching HF's
            # (causal OR blockwise) AND sliding_window. Without this the image
            # span (~1100 soft tokens at max_soft_tokens=1120) exceeds the 1024
            # window; the runner keeps the full range and the kernel bounds it
            # per-query here.
            mm_prefix_clamp_sliding_window=self.is_sliding,
            prefix=f"{prefix}.attn",
        )
        self._is_keqv_global = bool(attention_k_eq_v and not self.is_sliding)
        self._use_fused_qkv_norm_rope_cache = (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(90)
            and os.environ.get("VLLM_GEMMA4_FUSED_QKV_SM90", "1") != "0"
            and not self.is_kv_shared_layer
            and not self.attn.attn_backend.forward_includes_kv_cache_update
            and self.attn.kv_sharing_target_layer_name is None
            and self.attn.kv_cache_dtype in ("auto", "bfloat16")
            and self.attn.query_quant is None
            and not getattr(self.attn.impl, "_is_per_token_head_quant", False)
            and getattr(self.rotary_emb, "is_neox_style", False)
            and getattr(self.rotary_emb, "rotary_dim", -1) == self.head_dim
            and self.head_dim in (256, 512)
            and self.v_norm.variance_epsilon == self.q_norm.variance_epsilon
            and self.k_norm.variance_epsilon == self.q_norm.variance_epsilon
            and self.attn.impl.__class__.__name__ in ("TritonAttentionImpl", "FlashAttentionImpl")
        )
        if self._use_fused_qkv_norm_rope_cache:
            if self.rotary_emb.cos_sin_cache.dtype != torch.bfloat16:
                self.rotary_emb.cos_sin_cache = self.rotary_emb.cos_sin_cache.to(
                    torch.bfloat16
                )
            _get_qkv_sm90_launch()
            logger.info_once(
                "Enabled fused SM90a Gemma4 QKV-Norm+RoPE+Cache on head_dim=%d",
                self.head_dim,
            )
        self._use_keqv_inplace_out = (
            self._is_keqv_global
            and self._use_fused_qkv_norm_rope_cache
            and os.environ.get("VLLM_GEMMA4_KEQV_K_ONLY_CACHE", "1") != "0"
            and os.environ.get("VLLM_GEMMA4_KEQV_INPLACE_OUT", "1") != "0"
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inplace_hidden: bool = False,
        residual: torch.Tensor | None = None,
        input_norm_weight: torch.Tensor | None = None,
        input_norm_eps: float = 1e-6,
        post_attn_w: torch.Tensor | None = None,
        pre_ffn_w: torch.Tensor | None = None,
        post_norm_eps: float = 1e-6,
        **kwargs,
    ) -> torch.Tensor:
        _consume_attn_out = False
        if self.is_kv_shared_layer:
            # Shared KV: only Q is projected; K/V come from the target layer.
            q, _ = self.q_proj(hidden_states)
            q = q.unflatten(-1, (self.num_heads, self.head_dim))
            q = self.q_norm(q)
            q = q.flatten(-2, -1)
            q, _ = self.rotary_emb(positions, q, None)
            attn_output = self.attn(q, None, None)
        elif (
            self._use_31b_sm90_attn_proj
            and self._use_fused_qkv_norm_rope_cache
            and hidden_states.dtype == torch.bfloat16
            and type(self.qkv_proj) is QKVParallelLinear
            and self.qkv_proj.weight.dtype == torch.bfloat16
            and not envs.VLLM_BATCH_INVARIANT
        ):
            w_qkv = self.qkv_proj.weight
            if (
                self.attention_k_eq_v
                and w_qkv.shape[0] == self.q_size + 2 * self.kv_size
            ):
                w_qkv = w_qkv[: self.q_size + self.kv_size]
            num_tokens = hidden_states.shape[0]
            pos_flat = positions.reshape(-1)
            cos_sin_cache = self.rotary_emb._match_cos_sin_cache_dtype(hidden_states)
            _fuse_post_norm = (
                self._use_keqv_inplace_out
                and self._use_31b_sm90_attn_proj
                and type(self.o_proj) is RowParallelLinear
                and self.o_proj.weight.dtype == torch.bfloat16
                and not envs.VLLM_BATCH_INVARIANT
                and inplace_hidden
                and hidden_states.is_contiguous()
                and residual is not None
                and post_attn_w is not None
                and pre_ffn_w is not None
            )
            if self.attn.use_direct_call:
                q_out = gemma4_qkv_proj_norm_rope_cache(
                    hidden_states,
                    w_qkv,
                    pos_flat,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    cos_sin_cache,
                    self.num_heads,
                    self.head_dim,
                    self.attn.layer_name,
                    self.q_norm.variance_epsilon,
                    residual if _fuse_post_norm else None,
                    input_norm_weight if _fuse_post_norm else None,
                    input_norm_eps,
                )
                if self._use_keqv_inplace_out:
                    if (
                        self._use_31b_sm90_attn_proj
                        and type(self.o_proj) is RowParallelLinear
                        and self.o_proj.weight.dtype == torch.bfloat16
                        and not envs.VLLM_BATCH_INVARIANT
                    ):
                        if _fuse_post_norm:
                            assert (
                                residual is not None
                                and post_attn_w is not None
                                and pre_ffn_w is not None
                            )
                            gemma4_keqv_attn_oproj_post_norm_into(
                                q_out,
                                self.o_proj.weight,
                                hidden_states,
                                residual,
                                post_attn_w,
                                pre_ffn_w,
                                post_norm_eps,
                                self.attn.layer_name,
                            )
                            return hidden_states
                        if inplace_hidden and hidden_states.is_contiguous():
                            gemma4_keqv_attn_oproj_into(
                                q_out,
                                self.o_proj.weight,
                                hidden_states,
                                self.attn.layer_name,
                            )
                            return hidden_states
                        return gemma4_keqv_attn_oproj(
                            q_out,
                            self.o_proj.weight,
                            self.attn.layer_name,
                        )
                    gemma4_keqv_attn_inplace(
                        q_out,
                        self.attn.layer_name,
                    )
                    attn_output = q_out.view(num_tokens, self.q_size)
                else:
                    attn_out = q_out.new_empty((num_tokens, self.num_heads, self.head_dim))
                    unified_attention_with_output(
                        q_out,
                        None,
                        None,
                        attn_out,
                        self.attn.layer_name,
                    )
                    del q_out
                    attn_output = attn_out.view(num_tokens, self.q_size)
            else:
                encoded = _encode_layer_name(self.attn.layer_name)
                if _fuse_post_norm:
                    q_out = torch.ops.vllm.gemma4_qkv_proj_norm_rope_cache(
                        hidden_states,
                        w_qkv,
                        pos_flat,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        cos_sin_cache,
                        self.num_heads,
                        self.head_dim,
                        encoded,
                        self.q_norm.variance_epsilon,
                        residual,
                        input_norm_weight,
                        input_norm_eps,
                    )
                else:
                    q_out = torch.ops.vllm.gemma4_qkv_proj_norm_rope_cache(
                        hidden_states,
                        w_qkv,
                        pos_flat,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        cos_sin_cache,
                        self.num_heads,
                        self.head_dim,
                        encoded,
                        self.q_norm.variance_epsilon,
                    )
                if self._use_keqv_inplace_out:
                    if (
                        self._use_31b_sm90_attn_proj
                        and type(self.o_proj) is RowParallelLinear
                        and self.o_proj.weight.dtype == torch.bfloat16
                        and not envs.VLLM_BATCH_INVARIANT
                    ):
                        if _fuse_post_norm:
                            assert (
                                residual is not None
                                and post_attn_w is not None
                                and pre_ffn_w is not None
                            )
                            torch.ops.vllm.gemma4_keqv_attn_oproj_post_norm_into(
                                q_out,
                                self.o_proj.weight,
                                hidden_states,
                                residual,
                                post_attn_w,
                                pre_ffn_w,
                                post_norm_eps,
                                encoded,
                            )
                            return hidden_states
                        if inplace_hidden and hidden_states.is_contiguous():
                            torch.ops.vllm.gemma4_keqv_attn_oproj_into(
                                q_out,
                                self.o_proj.weight,
                                hidden_states,
                                encoded,
                            )
                            return hidden_states
                        return torch.ops.vllm.gemma4_keqv_attn_oproj(
                            q_out,
                            self.o_proj.weight,
                            encoded,
                        )
                    torch.ops.vllm.gemma4_keqv_attn_inplace(
                        q_out,
                        encoded,
                    )
                    attn_output = q_out.view(num_tokens, self.q_size)
                else:
                    attn_out = q_out.new_empty((num_tokens, self.num_heads, self.head_dim))
                    torch.ops.vllm.unified_attention_with_output(
                        q_out,
                        None,
                        None,
                        attn_out,
                        encoded,
                    )
                    del q_out
                    attn_output = attn_out.view(num_tokens, self.q_size)
                    _consume_attn_out = True
        else:
            # For k_eq_v, K weights are loaded into both K and V slots of
            # qkv_proj, so V == K automatically (or V rows are pruned after load).
            if (
                self._use_31b_sm90_attn_proj
                and hidden_states.dtype == torch.bfloat16
                and type(self.qkv_proj) is QKVParallelLinear
                and self.qkv_proj.weight.dtype == torch.bfloat16
                and not envs.VLLM_BATCH_INVARIANT
            ):
                w_qkv = self.qkv_proj.weight
                if (
                    self.attention_k_eq_v
                    and w_qkv.shape[0] == self.q_size + 2 * self.kv_size
                ):
                    w_qkv = w_qkv[: self.q_size + self.kv_size]
                qkv = torch.ops.vllm.gemma4_31b_attn_proj_dispatch(
                    hidden_states, w_qkv
                )
            else:
                qkv, _ = self.qkv_proj(hidden_states)
            if (
                self._use_fused_qkv_norm_rope_cache
                and qkv.dtype == torch.bfloat16
                and qkv.stride(-1) == 1
            ):
                num_tokens = qkv.shape[0]
                pos_flat = positions.reshape(-1)
                cos_sin_cache = self.rotary_emb._match_cos_sin_cache_dtype(qkv)
                qkv_in = (
                    qkv[:, : self.q_size + self.kv_size]
                    if (self._is_keqv_global and qkv.shape[1] == self.q_size + 2 * self.kv_size)
                    else qkv
                )
                q_out = torch.empty(
                    (num_tokens, self.num_heads, self.head_dim),
                    dtype=qkv.dtype,
                    device=qkv.device,
                )
                if self.attn.use_direct_call:
                    kv_dep = gemma4_qkv_norm_rope_cache(
                        qkv_in,
                        pos_flat,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        cos_sin_cache,
                        q_out,
                        self.attn.layer_name,
                        self.q_norm.variance_epsilon,
                    )
                    del qkv, qkv_in
                    attn_out = kv_dep.new_empty((num_tokens, self.num_heads, self.head_dim), dtype=q_out.dtype, device=q_out.device)
                    unified_attention_with_output(
                        q_out,
                        None,
                        None,
                        attn_out,
                        self.attn.layer_name,
                        kv_cache_dummy_dep=kv_dep,
                    )
                else:
                    encoded = _encode_layer_name(self.attn.layer_name)
                    kv_dep = torch.ops.vllm.gemma4_qkv_norm_rope_cache(
                        qkv_in,
                        pos_flat,
                        self.q_norm.weight,
                        self.k_norm.weight,
                        cos_sin_cache,
                        q_out,
                        encoded,
                        self.q_norm.variance_epsilon,
                    )
                    del qkv, qkv_in
                    attn_out = kv_dep.new_empty((num_tokens, self.num_heads, self.head_dim), dtype=q_out.dtype, device=q_out.device)
                    torch.ops.vllm.unified_attention_with_output(
                        q_out,
                        None,
                        None,
                        attn_out,
                        encoded,
                        kv_cache_dummy_dep=kv_dep,
                    )
                del q_out
                attn_output = attn_out.view(num_tokens, self.q_size)
            else:
                if qkv.shape[-1] == self.q_size + self.kv_size:
                    q, k = qkv.split([self.q_size, self.kv_size], dim=-1)
                    v = k
                else:
                    q, k, v = qkv.split(
                        [self.q_size, self.kv_size, self.kv_size], dim=-1
                    )

                q = q.unflatten(-1, (self.num_heads, self.head_dim))
                q = self.q_norm(q)
                q = q.flatten(-2, -1)

                k = k.unflatten(-1, (self.num_kv_heads, self.head_dim))
                k = self.k_norm(k)
                k = k.flatten(-2, -1)
                q, k = self.rotary_emb(positions, q, k)

                v = v.unflatten(-1, (self.num_kv_heads, self.head_dim))
                v = self.v_norm(v)
                v = v.flatten(-2, -1)
                attn_output = self.attn(q, k, v)

        if (
            self._use_31b_sm90_attn_proj
            and attn_output.dtype == torch.bfloat16
            and type(self.o_proj) is RowParallelLinear
            and self.o_proj.weight.dtype == torch.bfloat16
            and not envs.VLLM_BATCH_INVARIANT
        ):
            if _consume_attn_out and inplace_hidden and hidden_states.is_contiguous():
                torch.ops.vllm.gemma4_31b_oproj_consume_into(
                    attn_output, self.o_proj.weight, hidden_states
                )
                return hidden_states
            output = torch.ops.vllm.gemma4_31b_attn_proj_dispatch(
                attn_output, self.o_proj.weight
            )
        else:
            output, _ = self.o_proj(attn_output)

        return output


class Gemma4DecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )

        layer_idx = extract_layer_index(prefix)
        self.layer_idx = layer_idx

        # Gemma4 uses different head dimensions for sliding vs full attention
        layer_config = config.per_layer_config[layer_idx]
        head_dim = layer_config.head_dim
        num_kv_heads = layer_config.num_key_value_heads

        self.self_attn = Gemma4Attention(
            config=config,
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_position_embeddings=config.max_position_embeddings,
            cache_config=cache_config,
            quant_config=quant_config,
            attn_logits_soft_cap=getattr(config, "attn_logit_softcapping", None),
            prefix=f"{prefix}.self_attn",
        )

        # Compute per-layer intermediate_size from config.
        # When use_double_wide_mlp is set, intermediate_size doubles for
        # KV-shared layers (layers >= first_kv_shared_layer_idx).
        first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )
        is_kv_shared_layer = layer_idx >= first_kv_shared_layer_idx > 0
        use_double_wide_mlp = (
            getattr(config, "use_double_wide_mlp", False) and is_kv_shared_layer
        )
        layer_intermediate_size = config.intermediate_size * (
            2 if use_double_wide_mlp else 1
        )

        self.mlp = Gemma4MLP(
            hidden_size=self.hidden_size,
            intermediate_size=layer_intermediate_size,
            hidden_activation=config.hidden_activation,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )

        # Layer norms: output = norm(x) * weight
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # MoE (Mixture of Experts) — router + expert block parallel to MLP
        self.enable_moe_block = getattr(config, "num_experts", None) is not None
        self.router: Gemma4Router | None
        self.experts: MoERunner | None
        self.post_feedforward_layernorm_1: RMSNorm | None
        self.post_feedforward_layernorm_2: RMSNorm | None
        self.pre_feedforward_layernorm_2: RMSNorm | None
        if self.enable_moe_block:
            self.router = Gemma4Router(
                config,
                quant_config=quant_config,
                prefix=f"{prefix}.router",
            )
            names = ("moe_intermediate_size", "expert_intermediate_size")
            intermediate_size = getattr_iter(config, names)
            if intermediate_size is None:
                raise ValueError("Gemma4 MoE requires an expert intermediate size")
            self.experts = FusedMoEFactory(
                num_experts=config.num_experts,
                top_k=config.top_k_experts,
                hidden_size=config.hidden_size,
                intermediate_size=intermediate_size,
                renormalize=True,
                quant_config=quant_config,
                prefix=f"{prefix}.experts",
                custom_routing_function=self.router.routing_function,
                activation="gelu_tanh",
            )
            self.post_feedforward_layernorm_1 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.post_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.pre_feedforward_layernorm_2 = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.router = None
            self.experts = None
            self.post_feedforward_layernorm_1 = None
            self.post_feedforward_layernorm_2 = None
            self.pre_feedforward_layernorm_2 = None

        # Per-Layer Embedding (PLE) components — present in each decoder layer
        self.per_layer_input_gate: ReplicatedLinear | None
        self.per_layer_projection: ReplicatedLinear | None
        self.post_per_layer_input_norm: RMSNorm | None
        if (
            self.hidden_size_per_layer_input is not None
            and self.hidden_size_per_layer_input > 0
        ):
            # Gate: projects hidden_states → per-layer dim for gating
            self.per_layer_input_gate = ReplicatedLinear(
                self.hidden_size,
                self.hidden_size_per_layer_input,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.per_layer_input_gate",
                return_bias=False,
            )
            # Projection: projects gated per-layer input back → hidden size
            self.per_layer_projection = ReplicatedLinear(
                self.hidden_size_per_layer_input,
                self.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.per_layer_projection",
                return_bias=False,
            )
            # Post-PLE norm: output = norm(x) * weight
            self.post_per_layer_input_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
        else:
            self.per_layer_input_gate = None
            self.per_layer_projection = None
            self.post_per_layer_input_norm = None

        # Layer scalar (loaded from checkpoint) — applies to ALL text layers
        self.register_buffer("layer_scalar", torch.ones(1))

        self._use_31b_sm90_dense_norms = False
        if (
            os.environ.get("VLLM_GEMMA4_31B_NORMS_SM90", "1") != "0"
            and current_platform.is_cuda()
            and current_platform.is_device_capability((9, 0))
            and self.hidden_size == 5376
            and not self.enable_moe_block
            and self.per_layer_input_gate is None
            and self.layer_scalar.dtype == torch.bfloat16
        ):
            from vllm._gemma4_31b_norms_sm90 import get_gemma4_31b_norms_sm90_ext

            if get_gemma4_31b_norms_sm90_ext() is not None:
                self._use_31b_sm90_dense_norms = True

    def forward_31b_sm90_cross_norm(
        self,
        positions: torch.Tensor,
        normed_in: torch.Tensor,
        residual: torch.Tensor,
        next_norm_weight: torch.Tensor,
        inplace_residual: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _sa = self.self_attn
        _fuse_global_post_norm = (
            inplace_residual
            and not _sa.is_kv_shared_layer
            and _sa._use_31b_sm90_attn_proj
            and _sa._use_fused_qkv_norm_rope_cache
            and _sa._use_keqv_inplace_out
            and normed_in.dtype == torch.bfloat16
            and normed_in.is_contiguous()
            and type(_sa.qkv_proj) is QKVParallelLinear
            and _sa.qkv_proj.weight.dtype == torch.bfloat16
            and type(_sa.o_proj) is RowParallelLinear
            and _sa.o_proj.weight.dtype == torch.bfloat16
            and not envs.VLLM_BATCH_INVARIANT
        )
        if _fuse_global_post_norm:
            attn_out = _sa(
                positions=positions,
                hidden_states=normed_in,
                inplace_hidden=True,
                residual=residual,
                input_norm_weight=self.input_layernorm.weight,
                input_norm_eps=self.input_layernorm.variance_epsilon,
                post_attn_w=self.post_attention_layernorm.weight,
                pre_ffn_w=self.pre_feedforward_layernorm.weight,
                post_norm_eps=self.post_attention_layernorm.variance_epsilon,
                **kwargs,
            )
            h_res, h_ffn = residual, attn_out
        elif inplace_residual:
            attn_out = _sa(
                positions=positions,
                hidden_states=normed_in,
                inplace_hidden=True,
                **kwargs,
            )
            torch.ops.vllm.gemma4_31b_post_attn_pre_ffn_norm_(
                attn_out,
                residual,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
            )
            h_res, h_ffn = residual, attn_out
        else:
            attn_out = _sa(
                positions=positions,
                hidden_states=normed_in,
                inplace_hidden=False,
                **kwargs,
            )
            h_res, h_ffn = torch.ops.vllm.gemma4_31b_post_attn_pre_ffn_norm(
                attn_out,
                residual,
                self.post_attention_layernorm.weight,
                self.pre_feedforward_layernorm.weight,
                self.post_attention_layernorm.variance_epsilon,
            )
        _mlp = self.mlp
        if (
            _mlp._use_31b_sm90_mlp
            and type(_mlp.gate_up_proj) is MergedColumnParallelLinear
            and type(_mlp.down_proj) is RowParallelLinear
            and _mlp.gate_up_proj.weight.dtype == torch.bfloat16
            and _mlp.down_proj.weight.dtype == torch.bfloat16
            and not envs.VLLM_BATCH_INVARIANT
        ):
            if inplace_residual:
                torch.ops.vllm.gemma4_31b_mlp_cross_norm_inplace_10k(
                    h_ffn,
                    h_res,
                    _mlp.gate_up_proj.weight,
                    _mlp.down_proj.weight,
                    self.post_feedforward_layernorm.weight,
                    self.layer_scalar,
                    next_norm_weight,
                    self.post_feedforward_layernorm.variance_epsilon,
                )
            else:
                torch.ops.vllm.gemma4_31b_mlp_cross_norm_inplace(
                    h_ffn,
                    h_res,
                    _mlp.gate_up_proj.weight,
                    _mlp.down_proj.weight,
                    self.post_feedforward_layernorm.weight,
                    self.layer_scalar,
                    next_norm_weight,
                    self.post_feedforward_layernorm.variance_epsilon,
                )
            return h_res, h_ffn
        mlp_out = _mlp(h_ffn, inplace_x=True, chunk_10k=inplace_residual)
        torch.ops.vllm.gemma4_31b_post_ffn_cross_norm_(
            mlp_out,
            h_res,
            self.post_feedforward_layernorm.weight,
            self.layer_scalar,
            next_norm_weight,
            self.post_feedforward_layernorm.variance_epsilon,
        )
        return h_res, mlp_out

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        per_layer_input: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Gemma4 residual pattern:
        # 1. input_norm(x) → attn → post_attn_norm → ADD residual
        # 2. pre_ff_norm → mlp → post_ff_norm → ADD residual
        residual = hidden_states

        hidden_states = self.input_layernorm(residual)

        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            **kwargs,
        )

        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = hidden_states + residual
        residual = hidden_states

        # MLP runs unconditionally (same inputs for MoE and non-MoE)
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)

        if self.enable_moe_block:
            assert self.post_feedforward_layernorm_1 is not None
            assert self.pre_feedforward_layernorm_2 is not None
            assert self.router is not None
            assert self.experts is not None
            assert self.post_feedforward_layernorm_2 is not None
            hidden_states_1 = self.post_feedforward_layernorm_1(hidden_states)

            hidden_states_2 = self.pre_feedforward_layernorm_2(residual)
            router_logits = self.router(residual)
            hidden_states_2 = self.experts(hidden_states_2, router_logits)
            hidden_states_2 = self.post_feedforward_layernorm_2(hidden_states_2)

            # Combine MLP and MoE outputs
            hidden_states = hidden_states_1 + hidden_states_2

        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = hidden_states + residual

        # Apply PLE (Per-Layer Embedding) if configured
        if per_layer_input is not None and self.per_layer_input_gate is not None:
            assert self.per_layer_projection is not None
            assert self.post_per_layer_input_norm is not None
            gate = self.per_layer_input_gate(hidden_states)
            gate = torch.nn.functional.gelu(gate, approximate="tanh")
            gated_per_layer = gate * per_layer_input
            per_layer_contribution = self.per_layer_projection(gated_per_layer)
            per_layer_contribution = self.post_per_layer_input_norm(
                per_layer_contribution
            )
            hidden_states = hidden_states + per_layer_contribution

        # Apply layer scalar for full-attention layers
        # Apply per-layer scalar (all text layers)
        hidden_states = hidden_states * self.layer_scalar

        return hidden_states, None


def _run_decoder_layers(
    decoder_layers: list[Gemma4DecoderLayer],
    layer_idx_start: int,
    positions: torch.Tensor,
    hidden_states: torch.Tensor,
    per_layer_inputs: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Run a slice of decoder layers with PLE extraction."""
    residual = None
    for idx, layer in enumerate(decoder_layers):
        layer_idx = idx + layer_idx_start
        layer_per_input = (
            per_layer_inputs[:, layer_idx, :] if per_layer_inputs is not None else None
        )
        hidden_states, residual = layer(
            positions,
            hidden_states,
            residual,
            per_layer_input=layer_per_input,
            **kwargs,
        )
    return hidden_states


@support_torch_compile(
    enable_if=lambda vllm_config: vllm_config.cache_config.kv_sharing_fast_prefill
)
class Gemma4SelfDecoderLayers(nn.Module):
    """Compiled wrapper: embedding + non-KV-shared layers (YOCO first half).

    Owns the embedding and PLE modules so they are inside the compiled
    graph. Gemma4Model delegates embedding methods here.
    """

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layers: list[Gemma4DecoderLayer],
        layer_idx_start: int,
        embed_tokens: VocabParallelEmbedding,
        normalizer: torch.Tensor,
        embed_tokens_per_layer: VocabParallelEmbedding | None,
        embed_scale_per_layer: torch.Tensor | None,
        per_layer_model_projection: ColumnParallelLinear | None,
        per_layer_projection_norm: RMSNorm | None,
        per_layer_input_scale: torch.Tensor | None,
        per_layer_projection_scale: torch.Tensor | None,
    ):
        super().__init__()
        self.decoder_layers = decoder_layers
        self.layer_idx_start = layer_idx_start

        config = _get_text_config(vllm_config.model_config.hf_config)
        self.config = config
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )
        self.vocab_size_per_layer_input = getattr(
            config, "vocab_size_per_layer_input", config.vocab_size
        )

        # Shared references to modules owned by Gemma4Model — must be
        # inside this nn.Module so torch.compile captures them.
        self.embed_tokens = embed_tokens
        self.embed_tokens_per_layer = embed_tokens_per_layer
        self.per_layer_model_projection = per_layer_model_projection
        self.per_layer_projection_norm = per_layer_projection_norm

        # Register the shared scalars as buffers so they follow the model on
        # .to(device); plain attributes stay on CPU.
        self.register_buffer("normalizer", normalizer, persistent=False)
        self.register_buffer(
            "embed_scale_per_layer", embed_scale_per_layer, persistent=False
        )
        self.register_buffer(
            "per_layer_input_scale", per_layer_input_scale, persistent=False
        )
        self.register_buffer(
            "per_layer_projection_scale", per_layer_projection_scale, persistent=False
        )

    def embed_input_ids_into(
        self, input_ids: torch.Tensor, out: torch.Tensor
    ) -> bool:
        if (
            self.config.hidden_size == 5376
            and get_tensor_model_parallel_world_size() == 1
            and input_ids.dim() == 1
            and input_ids.is_contiguous()
            and input_ids.dtype in (torch.int32, torch.int64)
            and self.embed_tokens.weight.dtype == torch.bfloat16
            and self.embed_tokens.weight.is_contiguous()
            and self.normalizer.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and out.is_contiguous()
            and out.shape == (input_ids.numel(), 5376)
        ):
            from vllm._gemma4_31b_io_sm90 import embed_scale_5376_into

            return embed_scale_5376_into(
                input_ids, self.embed_tokens.weight, self.normalizer, out
            )
        return False

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids) * self.normalizer

    def get_per_layer_inputs(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        """Get per-layer embeddings from embed_tokens_per_layer.

        Returns:
            Per-layer embeddings (num_tokens, num_layers,
            hidden_size_per_layer_input)

        """
        if self.embed_tokens_per_layer is None:
            return None
        per_layer_inputs_mask = torch.logical_and(
            input_ids >= 0,
            input_ids < self.vocab_size_per_layer_input,
        )
        per_layer_inputs_tokens = torch.where(
            per_layer_inputs_mask, input_ids, torch.zeros_like(input_ids)
        )
        per_layer_embeds = self.embed_tokens_per_layer(per_layer_inputs_tokens)
        per_layer_embeds = per_layer_embeds * self.embed_scale_per_layer
        return per_layer_embeds.reshape(
            *input_ids.shape,
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )

    def project_per_layer_inputs(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Project inputs_embeds and combine with per_layer_inputs.

        Steps:
        1. Project inputs_embeds: hidden_size → total_ple_dim
        2. Scale by hidden_size^{-0.5}
        3. Reshape to (num_tokens, num_layers, per_layer_dim)
        4. Normalize with per_layer_projection_norm
        5. Combine: (projection + per_layer_inputs) * 1/sqrt(2)
        """
        if self.per_layer_model_projection is None:
            return None
        assert self.per_layer_projection_norm is not None
        per_layer_projection = self.per_layer_model_projection(inputs_embeds)
        per_layer_projection = per_layer_projection * self.per_layer_projection_scale
        per_layer_projection = per_layer_projection.reshape(
            *inputs_embeds.shape[:-1],
            self.config.num_hidden_layers,
            self.hidden_size_per_layer_input,
        )
        per_layer_projection = self.per_layer_projection_norm(per_layer_projection)
        if per_layer_inputs is None:
            return per_layer_projection
        return (per_layer_projection + per_layer_inputs) * self.per_layer_input_scale

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
            per_layer_inputs = self.project_per_layer_inputs(
                hidden_states, per_layer_inputs
            )
        else:
            hidden_states = self.embed_input_ids(input_ids)
            per_layer_embeds = self.get_per_layer_inputs(input_ids)
            per_layer_inputs = self.project_per_layer_inputs(
                hidden_states, per_layer_embeds
            )

        hidden_states = _run_decoder_layers(
            self.decoder_layers,
            self.layer_idx_start,
            positions,
            hidden_states,
            per_layer_inputs,
            **kwargs,
        )
        return hidden_states, per_layer_inputs


@support_torch_compile(
    enable_if=lambda vllm_config: vllm_config.cache_config.kv_sharing_fast_prefill
)
class Gemma4CrossDecoderLayers(nn.Module):
    """Cross-decoder layers (YOCO second half, KV-shared)."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        decoder_layers: list[Gemma4DecoderLayer],
        layer_idx_start: int,
    ):
        super().__init__()
        self.decoder_layers = decoder_layers
        self.layer_idx_start = layer_idx_start

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        return _run_decoder_layers(
            self.decoder_layers,
            self.layer_idx_start,
            positions,
            hidden_states,
            per_layer_inputs,
            **kwargs,
        )


@support_torch_compile(
    enable_if=lambda vllm_config: not vllm_config.cache_config.kv_sharing_fast_prefill
)
class Gemma4Model(nn.Module, EagleModelMixin, SupportsQuant):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = _get_text_config(vllm_config.model_config.hf_config)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config
        self.hf_to_vllm_mapper = _gemma4_layer_weights_mapper(config)

        # PLE config values (default to 0 if not present — disables PLE)
        self.hidden_size_per_layer_input = getattr(
            config, "hidden_size_per_layer_input", 0
        )
        self.vocab_size_per_layer_input = getattr(
            config, "vocab_size_per_layer_input", config.vocab_size
        )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )

        # Per-Layer Embedding (PLE) components
        self.embed_tokens_per_layer: VocabParallelEmbedding | None
        self.per_layer_model_projection: ColumnParallelLinear | None
        self.per_layer_projection_norm: RMSNorm | None
        if (
            self.hidden_size_per_layer_input is not None
            and self.hidden_size_per_layer_input > 0
        ):
            total_ple_dim = self.hidden_size_per_layer_input * config.num_hidden_layers
            self.embed_tokens_per_layer = VocabParallelEmbedding(
                self.vocab_size_per_layer_input,
                total_ple_dim,
                quant_config=quant_config,
                prefix=f"{prefix}.embed_tokens_per_layer",
            )
            # Scaled embedding factor (from config, not hardcoded)
            # Register as buffer so it moves to GPU with the model
            # and interacts correctly with torch.compile AOT caching.
            self.register_buffer(
                "embed_scale_per_layer",
                torch.tensor(self.hidden_size_per_layer_input**0.5),
                persistent=False,
            )
            # Projection: hidden_size → total_ple_dim
            # ColumnParallelLinear with gather_output=True
            self.per_layer_model_projection = ColumnParallelLinear(
                config.hidden_size,
                total_ple_dim,
                bias=False,
                gather_output=True,
                return_bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.per_layer_model_projection",
            )
            # PLE projection norm: output = norm(x) * weight
            self.per_layer_projection_norm = RMSNorm(
                self.hidden_size_per_layer_input,
                eps=config.rms_norm_eps,
            )
            # Scale factor for combining projection + per_layer_inputs
            # Register as buffer so it moves to GPU with the model
            # and interacts correctly with torch.compile AOT caching.
            self.register_buffer(
                "per_layer_input_scale",
                torch.rsqrt(torch.tensor(2.0)),
                persistent=False,
            )
            # Scaled projection: multiply output by hidden_size**-0.5.
            # Register as buffer for GPU placement and torch.compile.
            self.register_buffer(
                "per_layer_projection_scale",
                torch.tensor(config.hidden_size**-0.5),
                persistent=False,
            )
        else:
            self.embed_tokens_per_layer = None
            self.embed_scale_per_layer = None
            self.per_layer_model_projection = None
            self.per_layer_projection_norm = None
            self.per_layer_input_scale = None
            self.per_layer_projection_scale = None

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: Gemma4DecoderLayer(
                config,
                cache_config=cache_config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=f"{prefix}.layers",
        )
        # Final norm: output = norm(x) * weight
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._l59_prune_layer_name: str | None = None
        self._use_31b_sm90_io: bool = False
        if get_pp_group().is_last_rank and self.end_layer > self.start_layer:
            _last = self.layers[self.end_layer - 1]
            _sa = getattr(_last, "self_attn", None)
            if (
                _sa is not None
                and not getattr(_last, "enable_moe_block", False)
                and getattr(_last, "per_layer_input_gate", None) is None
                and not getattr(_sa, "is_sliding", True)
                and getattr(_sa, "num_heads", 0) == 32
                and getattr(_sa, "num_kv_heads", 0) == 4
                and getattr(_sa, "head_dim", 0) == 512
                and hasattr(_sa, "attn")
                and hasattr(_sa.attn, "layer_name")
            ):
                from vllm._gemma4_31b_last_layer_prune import (
                    register_last_layer as _reg_l59,
                    register_ops as _reg_l59_ops,
                )
                _reg_l59_ops()
                _reg_l59(_sa.attn.layer_name, _last, self.norm)
                self._l59_prune_layer_name = _sa.attn.layer_name

        # Embedding scale = sqrt(hidden_size), cast to model dtype to avoid
        # mixed-precision drift from bf16 * fp32 across deep stacks.
        self.register_buffer(
            "normalizer",
            torch.tensor(
                config.hidden_size**0.5,
                dtype=vllm_config.model_config.dtype,
            ),
            persistent=False,
        )

        # --- You Only Cache Once (YOCO) split for fast prefill ---
        first_kv_shared_layer_idx = config.num_hidden_layers - getattr(
            config, "num_kv_shared_layers", 0
        )

        from vllm.compilation.backends import set_model_tag

        # Layers 0..(K-1) are self-decoder layers in YOCO
        with set_model_tag("self_decoder"):
            self.self_decoder = Gemma4SelfDecoderLayers(
                vllm_config=vllm_config,
                prefix=f"{prefix}.self_decoder",
                decoder_layers=self.layers[:first_kv_shared_layer_idx],
                layer_idx_start=0,
                embed_tokens=self.embed_tokens,
                normalizer=self.normalizer,
                embed_tokens_per_layer=getattr(self, "embed_tokens_per_layer", None),
                embed_scale_per_layer=getattr(self, "embed_scale_per_layer", None),
                per_layer_model_projection=getattr(
                    self, "per_layer_model_projection", None
                ),
                per_layer_projection_norm=getattr(
                    self, "per_layer_projection_norm", None
                ),
                per_layer_input_scale=getattr(self, "per_layer_input_scale", None),
                per_layer_projection_scale=getattr(
                    self, "per_layer_projection_scale", None
                ),
            )
        # Layers K..(N-1) are cross-decoder layers in YOCO
        with set_model_tag("cross_decoder"):
            self.cross_decoder = Gemma4CrossDecoderLayers(
                vllm_config=vllm_config,
                prefix=f"{prefix}.cross_decoder",
                decoder_layers=self.layers[first_kv_shared_layer_idx:],
                layer_idx_start=first_kv_shared_layer_idx,
            )

        self.fast_prefill_enabled = cache_config.kv_sharing_fast_prefill

        if self.fast_prefill_enabled:
            # Allocate static buffers for CUDAGraph
            max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            device = next(self.parameters()).device
            self.positions = torch.zeros(
                max_num_tokens, dtype=torch.int64, device=device
            )
            self.hidden_states = torch.zeros(
                (max_num_tokens, config.hidden_size),
                dtype=vllm_config.model_config.dtype,
                device=device,
            )
            if (
                self.hidden_size_per_layer_input
                and self.hidden_size_per_layer_input > 0
            ):
                self.per_layer_inputs = torch.zeros(
                    (
                        max_num_tokens,
                        config.num_hidden_layers,
                        self.hidden_size_per_layer_input,
                    ),
                    dtype=vllm_config.model_config.dtype,
                    device=device,
                )
            else:
                self.per_layer_inputs = None

        # Custom factory that includes per_layer_inputs for PLE-enabled PP.
        # per_layer_inputs has shape (batch, num_layers, per_layer_dim),
        # which differs from the standard (batch, hidden_size) shape,
        # so we can't use the default factory.
        ple_dim = self.hidden_size_per_layer_input
        num_layers = config.num_hidden_layers
        hidden_size = config.hidden_size

        def _make_empty_intermediate_tensors(
            batch_size: int,
            dtype: torch.dtype,
            device: torch.device,
        ) -> IntermediateTensors:
            tensors: dict[str, torch.Tensor] = {
                "hidden_states": torch.zeros(
                    (batch_size, hidden_size),
                    dtype=dtype,
                    device=device,
                ),
            }
            if ple_dim and ple_dim > 0:
                tensors["per_layer_inputs"] = torch.zeros(
                    (batch_size, num_layers, ple_dim),
                    dtype=dtype,
                    device=device,
                )
            return IntermediateTensors(tensors)

        self.make_empty_intermediate_tensors = _make_empty_intermediate_tensors

        self._use_31b_sm90_cross_layer_norms = (
            current_platform.is_cuda()
            and current_platform.is_device_capability((9, 0))
            and not self.fast_prefill_enabled
            and get_pp_group().is_first_rank
            and get_pp_group().is_last_rank
            and self.end_layer > self.start_layer
            and all(
                not isinstance(l, PPMissingLayer)
                and getattr(l, "_use_31b_sm90_dense_norms", False)
                for l in self.layers[self.start_layer : self.end_layer]
            )
        )
        if self._use_31b_sm90_cross_layer_norms:
            logger.info_once(
                "Enabled SM90a Gemma4 31B fused cross-layer dense RMSNorms"
            )
        if (
            current_platform.is_cuda()
            and current_platform.is_device_capability((9, 0))
            and config.hidden_size == 5376
            and get_tensor_model_parallel_world_size() == 1
        ):
            from vllm._gemma4_31b_attn_proj_sm90 import warmup_gemma4_31b_lane_c

            warmup_gemma4_31b_lane_c()
            from vllm._gemma4_31b_io_sm90 import get_gemma4_31b_io_sm90_ext

            self._use_31b_sm90_io = get_gemma4_31b_io_sm90_ext() is not None

    def embed_input_ids_into(
        self, input_ids: torch.Tensor, out: torch.Tensor
    ) -> bool:
        return self.self_decoder.embed_input_ids_into(input_ids, out)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.self_decoder.embed_input_ids(input_ids)

    def get_per_layer_inputs(self, input_ids: torch.Tensor) -> torch.Tensor | None:
        """Get per-layer embeddings from embed_tokens_per_layer.

        Returns:
            Per-layer embeddings (num_tokens, num_layers,
            hidden_size_per_layer_input)

        """
        return self.self_decoder.get_per_layer_inputs(input_ids)

    def project_per_layer_inputs(
        self,
        inputs_embeds: torch.Tensor,
        per_layer_inputs: torch.Tensor | None,
    ) -> torch.Tensor | None:
        """Project inputs_embeds and combine with per_layer_inputs.

        Steps:
        1. Project inputs_embeds: hidden_size → total_ple_dim
        2. Scale by hidden_size^{-0.5}
        3. Reshape to (num_tokens, num_layers, per_layer_dim)
        4. Normalize with per_layer_projection_norm
        5. Combine: (projection + per_layer_inputs) * 1/sqrt(2)
        """
        return self.self_decoder.project_per_layer_inputs(
            inputs_embeds, per_layer_inputs
        )

    def fast_prefill_forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        logits_indices_padded, num_logits_indices = None, None
        attn_metadata = get_forward_context().attn_metadata

        if attn_metadata is not None:
            assert isinstance(attn_metadata, dict)
            layer_attn_metadata = attn_metadata[
                self.layers[-1].self_attn.attn.layer_name
            ]
            if isinstance(layer_attn_metadata, KVSharingFastPrefillMetadata):
                logits_indices_padded = layer_attn_metadata.logits_indices_padded
                num_logits_indices = layer_attn_metadata.num_logits_indices

        batch_size = positions.size(0)
        self.positions[:batch_size].copy_(positions)
        self_decoder_hidden_states, per_layer_inputs = self.self_decoder(
            input_ids=input_ids,
            positions=self.positions[:batch_size],
            inputs_embeds=inputs_embeds,
            per_layer_inputs=per_layer_inputs,
            **kwargs,
        )

        if logits_indices_padded is None:
            logits_indices_padded = torch.arange(
                batch_size,
                dtype=positions.dtype,
                device=positions.device,
            )

        # NOTE: Keep .clone() until fix in
        # https://github.com/vllm-project/vllm/pull/22282
        hidden_states = self_decoder_hidden_states.clone()

        num_padded = logits_indices_padded.size(0)
        self.positions[:num_padded].copy_(positions[logits_indices_padded])
        self.hidden_states[:num_padded].copy_(
            self_decoder_hidden_states[logits_indices_padded]
        )
        if self.per_layer_inputs is not None and per_layer_inputs is not None:
            self.per_layer_inputs[:num_padded].copy_(
                per_layer_inputs[logits_indices_padded]
            )

        # Update batch_descriptor so the cross-decoder's piecewise
        # CUDAGraphWrapper dispatches to the correct (reduced) batch size.
        forward_context = get_forward_context()
        orig_batch_desc = forward_context.batch_descriptor
        if orig_batch_desc is not None:
            forward_context.batch_descriptor = replace(
                orig_batch_desc, num_tokens=num_padded
            )

        cross_per_layer = (
            self.per_layer_inputs[:num_padded]
            if self.per_layer_inputs is not None
            else None
        )
        cross_hidden_states = self.cross_decoder(
            self.positions[:num_padded],
            self.hidden_states[:num_padded],
            cross_per_layer,
            **kwargs,
        )

        # Restore the original batch_descriptor
        forward_context.batch_descriptor = orig_batch_desc

        if num_logits_indices is not None:
            assert num_logits_indices > 0
            hidden_states[logits_indices_padded[:num_logits_indices]] = (
                cross_hidden_states[:num_logits_indices]
            )
        else:
            hidden_states = cross_hidden_states

        return hidden_states

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        per_layer_inputs: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if self.fast_prefill_enabled:
            hidden_states = self.fast_prefill_forward(
                input_ids,
                positions,
                inputs_embeds,
                per_layer_inputs,
                **kwargs,
            )
            hidden_states = self.norm(hidden_states)
            return hidden_states

        # Normal (non-fast-prefill) path with PP support
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
                # When called from the multimodal wrapper, raw PLE
                # embeddings are pre-computed and passed explicitly.
                # Project them through per_layer_model_projection.
                per_layer_inputs = self.project_per_layer_inputs(
                    hidden_states, per_layer_inputs
                )
            else:
                hidden_states = self.embed_input_ids(input_ids)
                # Compute per-layer inputs for PLE
                per_layer_embeds = self.get_per_layer_inputs(input_ids)
                per_layer_inputs = self.project_per_layer_inputs(
                    hidden_states, per_layer_embeds
                )
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            if per_layer_inputs is not None:
                per_layer_inputs = intermediate_tensors["per_layer_inputs"]
        if (
            self._use_31b_sm90_cross_layer_norms
            and per_layer_inputs is None
            and len(self.aux_hidden_state_layers) == 0
            and hidden_states.dtype == torch.bfloat16
            and not envs.VLLM_BATCH_INVARIANT
        ):
            active_layers = self.layers[self.start_layer : self.end_layer]
            num_active = len(active_layers)
            _use_l59_op = self._l59_prune_layer_name is not None and num_active >= 2
            loop_count = num_active - 1 if _use_l59_op else num_active
            residual_cur = hidden_states
            if (
                self._use_31b_sm90_io
                and residual_cur.shape[-1] == 5376
                and residual_cur.is_contiguous()
            ):
                normed_cur = torch.ops.vllm.gemma4_31b_rmsnorm_5376_pdl(
                    residual_cur,
                    active_layers[0].input_layernorm.weight,
                    active_layers[0].input_layernorm.variance_epsilon,
                )
            else:
                normed_cur = active_layers[0].input_layernorm(residual_cur)
            for idx in range(loop_count):
                layer = active_layers[idx]
                nxt_w = (
                    active_layers[idx + 1].input_layernorm.weight
                    if idx + 1 < num_active
                    else self.norm.weight
                )
                residual_cur, normed_cur = layer.forward_31b_sm90_cross_norm(
                    positions,
                    normed_cur,
                    residual_cur,
                    nxt_w,
                    inplace_residual=(idx > 0),
                    **kwargs,
                )
            if _use_l59_op:
                return torch.ops.vllm.gemma4_31b_last_layer_prune(
                    positions,
                    residual_cur,
                    self.norm.weight,
                    self._l59_prune_layer_name,
                    normed_cur,
                )
            return normed_cur
        residual = None
        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        _use_l59_op = (
            self._l59_prune_layer_name is not None
            and per_layer_inputs is None
            and not self.aux_hidden_state_layers
        )
        _loop_end = self.end_layer - 1 if _use_l59_op else self.end_layer
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, _loop_end)
        ):
            # Extract the per-layer embedding for this specific layer
            if per_layer_inputs is not None:
                actual_layer_idx = self.start_layer + layer_idx
                layer_per_input = per_layer_inputs[
                    :, actual_layer_idx, :
                ]  # (num_tokens, per_layer_dim)
            else:
                layer_per_input = None
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                per_layer_input=layer_per_input,
                **kwargs,
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, residual
            )
        if not get_pp_group().is_last_rank:
            tensors: dict[str, torch.Tensor] = {
                "hidden_states": hidden_states,
            }
            if per_layer_inputs is not None:
                tensors["per_layer_inputs"] = per_layer_inputs
            return IntermediateTensors(tensors)
        if _use_l59_op:
            hidden_states = torch.ops.vllm.gemma4_31b_last_layer_prune(
                positions,
                hidden_states,
                self.norm.weight,
                self._l59_prune_layer_name,
            )
        elif residual is None:
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, _ = self.norm(hidden_states, residual)

        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        _init_gemma4_keqv_inv_k_norm(self)
        return loaded


class Gemma4ForCausalLM(
    nn.Module, SupportsLoRA, SupportsPP, MixtureOfExperts, SupportsEagle3
):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_substr={
            # Multimodal weights are handled by the multimodal wrapper.
            "audio_tower.": None,
            "vision_tower.": None,
            "embed_audio.": None,
            "embed_vision.": None,
        },
        orig_to_new_prefix={
            # Gemma4ForConditionalGeneration already loads the text stack
            # from `model.language_model.*`. We reuse that same checkpoint
            # and adapter naming for the text-only Gemma4ForCausalLM path,
            # so LoRA keys from the conditional wrapper map onto `model.*`.
            "model.language_model.": "model.",
        },
    )
    # KV-shared layers only have q_proj, so qkv_proj packing applies to
    # the other layers.
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": [
            "gate_proj",
            "up_proj",
        ],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = _get_text_config(vllm_config.model_config.hf_config)
        quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self.model = Gemma4Model(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )

        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)

        self.logits_processor = LogitsProcessor(
            config.vocab_size,
            soft_cap=getattr(config, "final_logit_softcapping", None),
        )
        self._31b_fused_lm_head_fn = None
        self._31b_lm_head_soft_cap = 0.0
        if (
            os.environ.get("VLLM_GEMMA4_31B_LM_HEAD_SM90", "1") != "0"
            and current_platform.is_cuda()
            and current_platform.is_device_capability((9, 0))
            and not self.logits_processor.logits_as_input
            and self.logits_processor.soft_cap is not None
            and float(self.logits_processor.scale) == 1.0
            and self.lm_head.tp_size == 1
            and isinstance(
                self.lm_head.quant_method,
                (UnquantizedLinearMethod, UnquantizedEmbeddingMethod),
            )
            and getattr(self.lm_head, "bias", None) is None
            and self.logits_processor.org_vocab_size == self.lm_head.weight.shape[0]
            and self.lm_head.weight.dtype == torch.bfloat16
            and (
                self.logits_processor.head_dtype is None
                or self.logits_processor.head_dtype == torch.bfloat16
            )
            and self.lm_head.weight.shape[1] == 5376
            and (self.lm_head.weight.shape[0] & 31) == 0
        ):
            from vllm._gemma4_31b_lm_head_sm90 import (
                gemma4_31b_lm_head_softcap,
                get_gemma4_31b_lm_sm90_ext,
            )

            if get_gemma4_31b_lm_sm90_ext() is not None:
                self._31b_fused_lm_head_fn = gemma4_31b_lm_head_softcap
                self._31b_lm_head_soft_cap = float(self.logits_processor.soft_cap)
                logger.info_once(
                    "Enabled SM90a Gemma4 31B fused lm_head + softcap"
                )
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        # --- MixtureOfExperts protocol ---
        self.moe_layers: list[nn.Module] = [
            layer.experts
            for layer in self.model.layers
            if not isinstance(layer, PPMissingLayer) and layer.experts is not None
        ]
        self.num_moe_layers = len(self.moe_layers)

        num_experts = config.num_experts if self.num_moe_layers else 0
        self.num_logical_experts = num_experts
        self.num_physical_experts = num_experts
        self.num_local_physical_experts = num_experts
        self.num_routed_experts = num_experts

        self.num_expert_groups = 1
        self.num_shared_experts = 0
        self.num_redundant_experts = 0

    def embed_input_ids_into(
        self, input_ids: torch.Tensor, out: torch.Tensor
    ) -> bool:
        return self.model.embed_input_ids_into(input_ids, out)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states = self.model(
            input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | None:
        if (
            self._31b_fused_lm_head_fn is not None
            and hidden_states.dtype == torch.bfloat16
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return self._31b_fused_lm_head_fn(
                hidden_states, self.lm_head.weight, self._31b_lm_head_soft_cap
            )
        return self.logits_processor(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        _init_gemma4_keqv_inv_k_norm(self)
        if not getattr(self, "_defer_keqv_shrink", False):
            _shrink_gemma4_keqv_qkv_weights(self)
        return loaded


def _shrink_gemma4_keqv_qkv_weights(model: nn.Module) -> int:
    """Free duplicate V rows from global k_eq_v QKVParallelLinear weights."""
    try:
        _p0 = next(model.parameters(), None)
        if _p0 is not None and _p0.is_cuda:
            preallocate_gemma4_static_bufs(_p0.dtype, _p0.device)
    except Exception:
        pass
    if os.environ.get("VLLM_GEMMA4_SHRINK_KEQV_WEIGHT", "1") == "0":
        return 0
    try:
        vllm_cfg = get_current_vllm_config()
        if getattr(vllm_cfg, "lora_config", None) is not None:
            return 0
    except AssertionError:
        pass
    freed_bytes = 0
    count = 0
    for m in model.modules():
        if not isinstance(m, Gemma4Attention):
            continue
        if (
            getattr(m, "attention_k_eq_v", False)
            and not getattr(m, "is_kv_shared_layer", True)
            and hasattr(m, "qkv_proj")
            and type(m.qkv_proj) is QKVParallelLinear
            and isinstance(m.qkv_proj.quant_method, UnquantizedLinearMethod)
            and getattr(m.qkv_proj, "bias", None) is None
        ):
            w = m.qkv_proj.weight.data
            qk_rows = m.q_size + m.kv_size
            full_rows = m.q_size + 2 * m.kv_size
            if (
                w.dim() == 2
                and w.shape[0] == full_rows
                and w.is_cuda
                and torch.equal(w[m.q_size : qk_rows], w[qk_rows:full_rows])
            ):
                old_bytes = w.numel() * w.element_size()
                shrunk = w[:qk_rows].detach().clone().contiguous()
                new_bytes = shrunk.numel() * shrunk.element_size()
                m.qkv_proj.weight.data = shrunk
                del w
                freed_bytes += old_bytes - new_bytes
                count += 1
    if count > 0:
        torch.cuda.empty_cache()
        logger.info(
            "Pruned duplicate k_eq_v V-projection weights on %d layers (freed %.1f MiB)",
            count,
            freed_bytes / (1024.0 * 1024.0),
        )
    return count
