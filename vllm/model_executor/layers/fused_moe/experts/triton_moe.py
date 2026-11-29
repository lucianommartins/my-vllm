import os
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton-based MoE expert implementations."""

import torch

# Hoisted Gemma-4 26B-A4B SM90a fast-path flags & lazy caches (zero 30x/step env/import lookups)
_G4_TMA_DEC_ENABLED = os.environ.get("VLLM_GEMMA4_26B_MOE_TMA_DECODE", "1") != "0"
_G4_TMA_DEC_MIN_M = int(os.environ.get("VLLM_GEMMA4_26B_MOE_TMA_DECODE_MIN_M", "2"))
_G4_TMA_DEC_MAX_M = int(os.environ.get("VLLM_GEMMA4_26B_MOE_TMA_DECODE_MAX_M", "192"))
_G4_MOE_SM90_ENABLED = os.environ.get("VLLM_GEMMA4_26B_MOE_SM90", "1") != "0"
_G4_MOE_SM90_MAX_M = int(os.environ.get("VLLM_GEMMA4_26B_MOE_SM90_MAX_M", "96"))
_G4_MOE_SM90_VARIANT = int(os.environ.get("VLLM_GEMMA4_26B_MOE_SM90_VARIANT", "1"))
_G4_TRITON_FAST_ENABLED = os.environ.get("VLLM_GEMMA4_26B_MOE_TRITON_FAST", "1") != "0"
_G4_ANY_FAST_ENABLED = _G4_TMA_DEC_ENABLED or _G4_MOE_SM90_ENABLED or _G4_TRITON_FAST_ENABLED

_G4_TMA_DEC_CACHE = None
_G4_MOE_SM90_CACHE = None
_G4_PREFILL_TRITON_CACHE = None
_G4_DEFER_MOE_SUM_OP = None
_G4_SM90_DEV_OK: dict[int, bool] = {}


def _g4_try_defer_moe_sum(cache3: torch.Tensor) -> bool:
    global _G4_DEFER_MOE_SUM_OP
    op = _G4_DEFER_MOE_SUM_OP
    if op is None:
        if not hasattr(torch.ops.vllm, "gemma4_26b_try_defer_moe_sum"):
            return False
        op = torch.ops.vllm.gemma4_26b_try_defer_moe_sum
        _G4_DEFER_MOE_SUM_OP = op
    return bool(op(cache3))


def _g4_is_sm90_dev(dev: torch.device, check_fn) -> bool:
    if not dev.type == "cuda":
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    ok = _G4_SM90_DEV_OK.get(idx)
    if ok is None:
        ok = bool(check_fn(dev))
        _G4_SM90_DEV_OK[idx] = ok
    return ok


def _g4_get_tma_dec():
    global _G4_TMA_DEC_CACHE
    c = _G4_TMA_DEC_CACHE
    if c is None:
        from vllm._gemma4_26b_moe_tma_decode_sm90 import (
            _is_sm90 as _is_sm90_tma_dec,
            get_moe_tma_decode_sm90_ext,
            try_gemma4_26b_moe_tma_decode_sm90,
        )
        c = (get_moe_tma_decode_sm90_ext, _is_sm90_tma_dec, try_gemma4_26b_moe_tma_decode_sm90)
        _G4_TMA_DEC_CACHE = c
    return c


def _g4_get_moe_sm90():
    global _G4_MOE_SM90_CACHE
    c = _G4_MOE_SM90_CACHE
    if c is None:
        from vllm._gemma4_26b_moe_sm90_ops import (
            gemma4_26b_moe_decode_sm90,
            is_sm90_device,
        )
        c = (gemma4_26b_moe_decode_sm90, is_sm90_device)
        _G4_MOE_SM90_CACHE = c
    return c


def _g4_get_prefill_triton():
    global _G4_PREFILL_TRITON_CACHE
    c = _G4_PREFILL_TRITON_CACHE
    if c is None:
        from vllm._gemma4_26b_moe_fused_triton import (
            gemma4_26b_moe_triton_fast,
            is_sm90_cuda,
            min_triton_fast_m,
        )
        from vllm._gemma4_26b_moe_prefill_sm90 import (
            try_gemma4_26b_moe_prefill_sm90,
        )
        c = (
            try_gemma4_26b_moe_prefill_sm90,
            gemma4_26b_moe_triton_fast,
            is_sm90_cuda,
            int(min_triton_fast_m()),
        )
        _G4_PREFILL_TRITON_CACHE = c
    return c


import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.activation import (
    MoEActivation,
    apply_moe_activation_supported,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.lora_experts_mixin import (
    LoRAExpertsMixin,
)
from vllm.model_executor.layers.fused_moe.fused_moe import (
    _prepare_expert_assignment,
    _weights_host_resident,
    invoke_fused_moe_triton_kernel,
    invoke_fused_moe_wna16_triton_kernel,
    try_get_optimal_moe_config,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_output import route_major_moe_output
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.utils import (
    _resize_cache,
    moe_kernel_quantize_input,
    swiglu_limit_func,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    is_deep_gemm_e8m0_used,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    FP8_DTYPE,
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8DynamicTokenSym,
    kFp8Static128BlockSym,
    kFp8StaticChannelSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt4Static32,
    kInt4Static32Asym,
    kInt4StaticAsym,
    kInt8DynamicTensorSym,
    kInt8DynamicTokenSym,
    kInt8Static,
    kInt8StaticChannelSym,
    kInt8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl
from vllm.utils.multi_stream_utils import maybe_execute_in_parallel


class TritonExperts(LoRAExpertsMixin, mk.FusedMoEExpertsModular):
    """Triton-based fused MoE expert implementation."""

    @staticmethod
    def is_supported_config(
        cls: type[mk.FusedMoEExperts],
        moe_config: FusedMoEConfig,
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
        activation_format: mk.FusedMoEActivationFormat,
    ) -> tuple[bool, str | None]:
        supported, reason = mk.FusedMoEExperts.is_supported_config(
            cls,
            moe_config,
            weight_key,
            activation_key,
            activation_format,
        )
        if not supported or not current_platform.is_cuda_alike():
            return supported, reason

        padded_num_experts = (moe_config.num_experts + 31) // 32 * 32
        if padded_num_experts >= 1024:
            return False, (
                "kernel's moe_align_block_size requires fewer than 1024 padded experts"
            )
        return True, None

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        # Whether quantized MOE runs natively, or through
        # higher-precision + activation QDQ.
        self.quantization_emulation = False
        super().__init__(moe_config, quant_config)

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @property
    def expects_unquantized_inputs(self) -> bool:
        # Defer activation quantization to apply() only when LoRA is active AND
        # tokens are dispatched across ranks (DP+EP all2all).
        return (
            self._lora_context is not None
            and self.quant_dtype is not None
            and self.moe_config.moe_parallel_config.use_all2all_kernels
        )

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_cuda_alike() or current_platform.is_xpu()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        # INT8 requires at least 7.5 (Turing) on CUDA. ROCm CDNA GPUs
        # (e.g. MI2xx/MI3xx/gfx950) provide native INT8 matrix-core support and
        # the Triton int8_w8a8 fused MoE kernel handles them.
        # XPU reaches the same Triton kernel through the same launcher, and both
        # int8 activation-quant paths work there: per-token uses the Triton
        # `per_token_quant_int8`, per-tensor resolves to the XPU branch of
        # `scaled_int8_quant`, which is plain elementwise arithmetic.
        device_supports_int8 = (
            (
                current_platform.is_cuda()
                and current_platform.has_device_capability((7, 5))
            )
            or current_platform.is_rocm()
            or current_platform.is_xpu()
        )

        supported: list[tuple[QuantKey | None, QuantKey | None]] = [(None, None)]
        if device_supports_int8:
            # Activations are consumed as float and quantized to int8
            # dynamically inside the kernel, so only dynamic-activation int8
            # schemes are supported (static-activation int8 is not).
            supported += [
                # per-channel weight + dynamic per-token activation
                (kInt8StaticChannelSym, kInt8DynamicTokenSym),
                # per-tensor weight + dynamic per-tensor activation
                (kInt8StaticTensorSym, kInt8DynamicTensorSym),
            ]
        if current_platform.supports_fp8():
            supported += [
                (kFp8Static128BlockSym, kFp8Dynamic128Sym),
                (kFp8StaticChannelSym, kFp8DynamicTokenSym),
                (kFp8StaticTensorSym, kFp8DynamicTokenSym),
                (kFp8StaticTensorSym, kFp8StaticTensorSym),
                (kFp8StaticTensorSym, kFp8DynamicTensorSym),
            ]
            # Block-quantized FP8 with arbitrary block shape: the Triton
            # kernels take the block shape as a runtime argument.
            if (
                weight_key is not None
                and activation_key == kFp8Dynamic128Sym
                and weight_key.dtype == FP8_DTYPE
                and weight_key.symmetric
                and weight_key.scale.static
                and weight_key.scale.dtype == torch.float32
                and weight_key.scale.group_shape.row > 1
                and weight_key.scale.group_shape.col > 1
            ):
                return True
        return (weight_key, activation_key) in supported

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return apply_moe_activation_supported(activation)

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    @staticmethod
    def _supports_batch_invariance():
        return True

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _apply_router_weight_in_gemm2(self, apply_router_weight_on_input: bool) -> bool:
        return not apply_router_weight_on_input

    def _finalize_expert_output(
        self,
        expert_output: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> None:
        self.moe_sum(expert_output, output, topk_ids, expert_map)

    def activation(
        self,
        activation: MoEActivation,
        output: torch.Tensor,
        input: torch.Tensor,
        **kwargs,
    ) -> None:
        activation_config = self.activation_config
        if (
            activation == MoEActivation.SILU
            and activation_config.clamp_limit is not None
        ):
            swiglu_limit_func(output, input, activation_config.clamp_limit)
            return

        # SWIGLUOAI_UNINTERLEAVE routes to torch.ops._C.silu_and_mul_with_clamp
        # via apply_moe_activation() and requires clamp_limit to be set.
        if activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE:
            assert activation_config.clamp_limit is not None, (
                "SWIGLUOAI_UNINTERLEAVE requires gemm1_clamp_limit"
            )

        super().activation(
            activation,
            output,
            input,
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        workspace1 = (M, topk, max(activation_out_dim, K))
        workspace2 = (M, topk, max(N, K))
        output = (M, K)
        return (workspace1, workspace2, output)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        # Check constraints.
        if self.quant_config.use_int4_w4a16:
            assert hidden_states.size(-1) // 2 == w1.size(2), "Hidden size mismatch"
        else:
            assert hidden_states.size(-1) == w1.size(2), (
                f"Hidden size mismatch {hidden_states.size(-1)} != {w1.size(2)}"
            )

        assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
        assert hidden_states.dim() == 2
        assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
        assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
        assert hidden_states.dtype in [
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.int8,
        ]

        # We declared expects_unquantized_inputs (LoRA + DP/EP all2all), so the
        # prepare step deferred activation quantization to this kernel:
        # `hidden_states` arrives unquantized. Keep the unquantized tensor for
        # the LoRA shrink input and quantize a copy here for the base GEMM
        # (mirrors what the prepare step would have done, but after the
        # all-gather so the layout matches the gathered topk_ids / token map).
        lora_unquantized_hidden_states: torch.Tensor | None = None
        if self.expects_unquantized_inputs:
            assert a1q_scale is None
            lora_unquantized_hidden_states = hidden_states
            hidden_states, a1q_scale = moe_kernel_quantize_input(
                hidden_states,
                self.a1_scale,
                self.quant_dtype,
                self.per_act_token_quant,
                self.block_shape,
                quantization_emulation=self.quantization_emulation,
            )

        E, num_tokens, N, K, top_k_num = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )

        if global_num_experts == -1:
            global_num_experts = E

        if hidden_states.dtype == torch.bfloat16:
            compute_type = tl.bfloat16
        elif hidden_states.dtype == torch.float16:
            compute_type = tl.float16
        elif hidden_states.dtype == torch.float32:
            compute_type = tl.float32
        elif (
            hidden_states.dtype == torch.float8_e4m3fn
            or hidden_states.dtype == torch.float8_e4m3fnuz
            or hidden_states.dtype == torch.int8
        ):
            compute_type = tl.bfloat16
        else:
            raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

        # Note that the output tensor might be in workspace1
        intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
        cache2_dim = self.adjust_N_for_activation(N, activation)
        intermediate_cache2 = _resize_cache(
            workspace13, (num_tokens * top_k_num, cache2_dim)
        )
        intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))
        hooked = self._uses_post_gemm2_hook(num_tokens)
        if hooked and (apply_router_weight_on_input or self._lora_context is not None):
            raise NotImplementedError(
                "post_gemm2_hook needs unweighted GEMM2 rows; it supports neither "
                "router weights on the input nor LoRA."
            )

        if (
            _G4_ANY_FAST_ENABLED
            and E == 128
            and N == 1408
            and K == 2816
            and top_k_num == 8
            and hidden_states.dtype == torch.bfloat16
            and w1.dtype == torch.bfloat16
            and w2.dtype == torch.bfloat16
            and w1.is_contiguous()
            and w2.is_contiguous()
            and topk_ids.is_contiguous()
            and topk_weights.is_contiguous()
            and topk_weights.dtype == torch.float32
            and activation == MoEActivation.GELU_TANH
            and self.quant_dtype is None
            and not self.quant_config.is_quantized
            and not self.quantization_emulation
            and a1q_scale is None
            and a2_scale is None
            and self.w1_bias is None
            and self.w2_bias is None
            and self._lora_context is None
            and expert_map is None
            and not hooked
            and not apply_router_weight_on_input
        ):
            dev = hidden_states.device
            if (
                _G4_TMA_DEC_ENABLED
                and _G4_TMA_DEC_MIN_M <= num_tokens <= _G4_TMA_DEC_MAX_M
                and topk_ids.dtype == torch.int32
                and hidden_states.is_contiguous()
                and intermediate_cache2.is_contiguous()
                and intermediate_cache3.is_contiguous()
                and output.is_contiguous()
                and intermediate_cache2.data_ptr() != intermediate_cache3.data_ptr()
                and intermediate_cache3.data_ptr() != output.data_ptr()
            ):
                get_ext_tm, is_sm90_tm, try_tm = _g4_get_tma_dec()
                if _g4_is_sm90_dev(dev, is_sm90_tm) and get_ext_tm() is not None:
                    defer_tm = _g4_try_defer_moe_sum(intermediate_cache3)
                    if try_tm(
                        output,
                        hidden_states,
                        w1,
                        w2,
                        topk_ids,
                        topk_weights,
                        intermediate_cache2,
                        intermediate_cache3,
                        skip_sum=defer_tm,
                    ):
                        return

            if _G4_MOE_SM90_ENABLED and 1 <= num_tokens <= _G4_MOE_SM90_MAX_M:
                decode_sm90, is_sm90_dec = _g4_get_moe_sm90()
                if _g4_is_sm90_dev(dev, is_sm90_dec):
                    variant = _G4_MOE_SM90_VARIANT
                    if num_tokens == 1 and variant == 0:
                        inter_buf = _resize_cache(workspace2, (num_tokens * top_k_num, cache2_dim))
                        cache3_buf = intermediate_cache3
                        safe = inter_buf.data_ptr() != output.data_ptr()
                    else:
                        inter_buf = intermediate_cache2
                        cache3_buf = intermediate_cache3
                        safe = (
                            inter_buf.is_contiguous()
                            and cache3_buf.is_contiguous()
                            and output.is_contiguous()
                            and inter_buf.data_ptr() != cache3_buf.data_ptr()
                            and cache3_buf.data_ptr() != output.data_ptr()
                        )
                    if safe:
                        eff_variant = variant
                        if variant == 1 and _g4_try_defer_moe_sum(cache3_buf):
                            eff_variant = 11
                        decode_sm90(
                            output,
                            hidden_states,
                            w1,
                            w2,
                            topk_ids,
                            topk_weights,
                            inter_buf,
                            cache3_buf,
                            variant=eff_variant,
                        )
                        return

            if _G4_TRITON_FAST_ENABLED and num_tokens >= 2:
                try_pf, triton_fast, is_sm90_pf, min_tf_m = _g4_get_prefill_triton()
                if num_tokens >= min_tf_m and _g4_is_sm90_dev(dev, is_sm90_pf):
                    defer = _g4_try_defer_moe_sum(intermediate_cache3)
                    if try_pf(
                        output,
                        hidden_states,
                        w1,
                        w2,
                        topk_ids,
                        topk_weights,
                        workspace13,
                        intermediate_cache3,
                        skip_sum=defer,
                    ):
                        return
                    triton_fast(
                        output,
                        hidden_states,
                        w1,
                        w2,
                        topk_ids,
                        topk_weights,
                        intermediate_cache1,
                        intermediate_cache2,
                        intermediate_cache3,
                        skip_sum=defer,
                    )
                    return

        config = try_get_optimal_moe_config(
            w1.size(),
            w2.size(),
            top_k_num,
            self.quant_config.config_name(hidden_states.dtype),
            num_tokens,
            block_shape=self.block_shape,
        )

        # Under EP, drop the top-k slots routed to remote experts at alignment
        # time instead of launching `off_experts == -1` GEMM blocks that only
        # write zeros; the pad-aware `moe_sum` below skips the same slots.
        # Their rows in the workspace caches are then never written, so every
        # consumer of those caches must be row-local: a dynamic per-tensor
        # scale for the second GEMM's activation would take its amax over the
        # untouched rows, and LoRA aligns the full `topk_ids` itself.
        a2_scale_is_global = (
            self.quant_dtype is not None
            and a2_scale is None
            and self.block_shape is None
            and (not self.per_act_token_quant or self.quantization_emulation)
        )
        skip_invalid = (
            expert_map is not None
            and self._lora_context is None
            and not a2_scale_is_global
        )

        # Include fused shared-expert rows while preserving EP remapping.
        num_align_experts = w1.shape[0] if expert_map is None else global_num_experts
        sorted_token_ids, expert_ids, num_tokens_post_padded = (
            _prepare_expert_assignment(
                topk_ids,
                config,
                num_tokens,
                top_k_num,
                num_align_experts,
                expert_map,
                use_int8_w8a16=self.quant_config.use_int8_w8a16,
                use_int4_w4a16=self.quant_config.use_int4_w4a16,
                block_shape=self.block_shape,
                ignore_invalid_experts=skip_invalid,
                weights_host_resident=_weights_host_resident(w1, w2),
            )
        )

        # LoRA w13: applied to intermediate_cache1 before activation. When
        # the LoRA layer requested a dual-stream schedule, we run base w13
        # GEMM on the default stream and the LoRA fast-path on aux_stream;
        # the LoRA writes its delta into a fresh zero buffer (add_inputs=
        # False) and we sum it into intermediate_cache1 after both finish.
        #
        # The LoRA shrink kernel needs unquantized, gathered-layout
        # activations. When activation quant was deferred to this kernel
        # (expects_unquantized_inputs), the input we quantized above is exactly
        # that, so use it directly. Otherwise fall back to the context stash
        # (e.g. weight-only quant), guarding on a row-count match so a
        # DP-gathered layout never indexes a local stash out of bounds.
        sorted_token_ids_lora = None
        expert_ids_lora = None
        num_tokens_post_padded_lora = None
        token_lora_mapping = None
        lora_context = self._lora_context
        if lora_unquantized_hidden_states is not None:
            lora_x = lora_unquantized_hidden_states
        elif (
            lora_context is not None
            and lora_context.original_hidden_states is not None
            and lora_context.original_hidden_states.shape[0] == hidden_states.shape[0]
        ):
            lora_x = lora_context.original_hidden_states
        else:
            lora_x = hidden_states

        # TODO: The fallback to self.a1_scale was added for deferred static
        # activation quantization in https://github.com/vllm-project/vllm/pull/40857.
        # Activation emulation relies solely on `a1q_scale` output of
        # `moe_kernel_quantize_input` - this should be adapted to
        # always solely rely on `a1q_scale`.
        input_scale = (
            a1q_scale
            if self.quantization_emulation
            else (a1q_scale if a1q_scale is not None else self.a1_scale)
        )

        def _base_w13_fn():
            invoke_fused_moe_triton_kernel(
                hidden_states,
                w1,
                intermediate_cache1,
                input_scale,
                self.w1_scale,
                None,  # topk_weights
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                False,  # mul_routed_weights
                top_k_num,
                config,
                compute_type=compute_type,
                use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
                use_int8_w8a8=self.quant_config.use_int8_w8a8,
                use_int8_w8a16=self.quant_config.use_int8_w8a16,
                use_int4_w4a16=self.quant_config.use_int4_w4a16,
                per_channel_quant=self.per_act_token_quant,
                block_shape=self.block_shape,
                B_bias=self.w1_bias,
            )

        if lora_context is not None and lora_context.aux_stream is not None:
            # add_inputs=False: kernel overwrites lora_delta_w13. zeros (not
            # empty) so untouched rows -- e.g. blocks where every program
            # early-exits because lora_id<0 -- stay at zero and the trailing
            # add_() is a no-op there.
            lora_delta_w13 = torch.zeros_like(intermediate_cache1)

            def _lora_w13_fn():
                return self.apply_w13_lora(
                    lora_context,
                    y=lora_delta_w13,
                    x=lora_x,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    expert_map=expert_map,
                    w1=w1,
                    w2=w2,
                    num_tokens=num_tokens,
                    top_k_num=top_k_num,
                    add_inputs=False,
                )

            assert lora_context.events is not None
            _, lora_meta = maybe_execute_in_parallel(
                _base_w13_fn,
                _lora_w13_fn,
                lora_context.events[0],
                lora_context.events[1],
                lora_context.aux_stream,
            )
            (
                sorted_token_ids_lora,
                expert_ids_lora,
                num_tokens_post_padded_lora,
                token_lora_mapping,
            ) = lora_meta
            intermediate_cache1.add_(lora_delta_w13)
        else:
            _base_w13_fn()
            if lora_context is not None:
                (
                    sorted_token_ids_lora,
                    expert_ids_lora,
                    num_tokens_post_padded_lora,
                    token_lora_mapping,
                ) = self.apply_w13_lora(
                    lora_context,
                    y=intermediate_cache1,
                    x=lora_x,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    expert_map=expert_map,
                    w1=w1,
                    w2=w2,
                    num_tokens=num_tokens,
                    top_k_num=top_k_num,
                )

        a2q_scale: torch.Tensor | None = None

        # Fuse SiLU+Mul + FP8 block quantize into a single kernel
        # when conditions permit (gated SiLU, fp8 block quant with
        # group_size=128, no LoRA requiring the BF16 intermediate).
        # The fused kernel has no clamp parameter, so a configured
        # SwiGLU clamp limit falls through to the unfused path.
        if (
            activation == MoEActivation.SILU
            and self.activation_config.clamp_limit is None
            and self.quant_config.use_fp8_w8a8
            and self.block_shape == [128, 128]
            and lora_context is None
            and not is_deep_gemm_e8m0_used()
        ):
            qintermediate_cache2, a2q_scale = ops.silu_and_mul_per_block_quant(
                intermediate_cache1.view(-1, N),
                group_size=128,
                quant_dtype=current_platform.fp8_dtype(),
            )
        else:
            self.activation(
                activation, intermediate_cache2, intermediate_cache1.view(-1, N)
            )

            qintermediate_cache2, a2q_scale = moe_kernel_quantize_input(
                intermediate_cache2,
                a2_scale,
                self.quant_dtype,
                self.per_act_token_quant,
                self.block_shape,
                quantization_emulation=self.quantization_emulation,
            )

        # LoRA w2: applied to intermediate_cache3 before moe_sum, using the
        # unquantized intermediate_cache2 as the lora_a input.  Reuses the
        # sorted_token_ids_lora computed above. Same dual-stream pattern as
        # the w13 pair: base GEMM on default stream, LoRA delta on aux,
        # join via .add_() into intermediate_cache3.
        w2_config = config.get("gemm2", config)

        def _base_w2_fn():
            invoke_fused_moe_triton_kernel(
                qintermediate_cache2,
                w2,
                intermediate_cache3,
                a2q_scale,
                self.w2_scale,
                topk_weights,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                not hooked
                and self._apply_router_weight_in_gemm2(apply_router_weight_on_input),
                1,
                w2_config,
                compute_type=compute_type,
                use_fp8_w8a8=self.quant_config.use_fp8_w8a8,
                use_int8_w8a8=self.quant_config.use_int8_w8a8,
                use_int8_w8a16=self.quant_config.use_int8_w8a16,
                use_int4_w4a16=self.quant_config.use_int4_w4a16,
                per_channel_quant=self.per_act_token_quant,
                block_shape=self.block_shape,
                B_bias=self.w2_bias,
            )

        if lora_context is not None and lora_context.aux_stream is not None:
            lora_delta_w2 = torch.zeros_like(intermediate_cache3)

            def _lora_w2_fn():
                self.apply_w2_lora(
                    lora_context,
                    y=lora_delta_w2,
                    x=intermediate_cache2,
                    topk_weights=topk_weights,
                    sorted_token_ids_lora=sorted_token_ids_lora,
                    expert_ids_lora=expert_ids_lora,
                    num_tokens_post_padded_lora=num_tokens_post_padded_lora,
                    token_lora_mapping=token_lora_mapping,
                    num_tokens=num_tokens,
                    w1=w1,
                    w2=w2,
                    top_k_num=top_k_num,
                    add_inputs=False,
                )

            assert lora_context.events is not None
            maybe_execute_in_parallel(
                _base_w2_fn,
                _lora_w2_fn,
                lora_context.events[2],
                lora_context.events[3],
                lora_context.aux_stream,
            )
            intermediate_cache3.add_(lora_delta_w2)
        else:
            _base_w2_fn()
            if lora_context is not None:
                self.apply_w2_lora(
                    lora_context,
                    y=intermediate_cache3,
                    x=intermediate_cache2,
                    topk_weights=topk_weights,
                    sorted_token_ids_lora=sorted_token_ids_lora,
                    expert_ids_lora=expert_ids_lora,
                    num_tokens_post_padded_lora=num_tokens_post_padded_lora,
                    token_lora_mapping=token_lora_mapping,
                    num_tokens=num_tokens,
                    w1=w1,
                    w2=w2,
                    top_k_num=top_k_num,
                )

        if hooked:
            self._run_post_gemm2_hook(
                route_major_moe_output(
                    intermediate_cache3, topk_weights, topk_ids, expert_map
                ),
                output,
            )
        else:
            self._finalize_expert_output(
                intermediate_cache3, output, topk_ids, expert_map
            )

    def moe_sum(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> None:
        if expert_map is not None:
            # Skip the slots whose expert is not on this rank: the rows the
            # alignment dropped, or the zeros the `-1` blocks wrote.
            ops.moe_sum(input, output, topk_ids, expert_map)
        else:
            ops.moe_sum(input, output)


class TritonWNA16Experts(TritonExperts):
    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_cuda_alike() or current_platform.is_xpu()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W = [
            kInt4Static,
            kInt4StaticAsym,
            kInt8Static,
            kInt4Static32,
            kInt4Static32Asym,
            # other group sizes?
        ]
        return weight_key in SUPPORTED_W

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in [
            MoEActivation.SILU,
            MoEActivation.GELU,
            MoEActivation.GELU_TANH,
            MoEActivation.SWIGLUOAI,
            MoEActivation.SWIGLUOAI_UNINTERLEAVE,
            MoEActivation.SWIGLUSTEP,
            MoEActivation.SILU_NO_MUL,
            MoEActivation.GELU_NO_MUL,
            MoEActivation.GELU_TANH_NO_MUL,
            MoEActivation.RELU2_NO_MUL,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return not (
            moe_parallel_config.use_fi_nvl_two_sided_kernels
            or moe_parallel_config.use_fi_nvl_one_sided_kernels
        )

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        # Check constraints.
        if self.quant_config.use_int4_w4a16:
            assert hidden_states.size(-1) // 2 == w1.size(2), (
                f"Hidden size mismatch {hidden_states.size(-1) // 2} == {w1.size(2)}"
            )
        else:
            assert hidden_states.size(-1) == w1.size(2), (
                f"Hidden size mismatch {hidden_states.size(-1)} != {w1.size(2)}"
            )

        assert hidden_states.is_contiguous(), "Hidden_states must be contiguous"
        assert hidden_states.dim() == 2
        assert w1.stride(-1) == 1, "Stride of last dimension must be 1"
        assert w2.stride(-1) == 1, "Stride of last dimension must be 1"
        assert hidden_states.dtype in [
            torch.float32,
            torch.float16,
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
        ]

        E, num_tokens, N, K, top_k_num = self.moe_problem_size(
            hidden_states, w1, w2, topk_ids
        )

        if global_num_experts == -1:
            global_num_experts = E

        config = try_get_optimal_moe_config(
            w1.size(),
            w2.size(),
            top_k_num,
            self.quant_config.config_name(hidden_states.dtype),
            num_tokens,
            block_shape=self.block_shape,
        )

        if hidden_states.dtype == torch.bfloat16:
            compute_type = tl.bfloat16
        elif hidden_states.dtype == torch.float16:
            compute_type = tl.float16
        elif hidden_states.dtype == torch.float32:
            compute_type = tl.float32
        elif (
            hidden_states.dtype == torch.float8_e4m3fn
            or hidden_states.dtype == torch.float8_e4m3fnuz
        ):
            compute_type = tl.bfloat16
        else:
            raise ValueError(f"Unsupported compute_type: {hidden_states.dtype}")

        # Note that the output tensor might be in workspace1
        intermediate_cache1 = _resize_cache(workspace2, (num_tokens, top_k_num, N))
        activation_out_dim = self.adjust_N_for_activation(N, activation)
        intermediate_cache2 = _resize_cache(
            workspace13, (num_tokens * top_k_num, activation_out_dim)
        )
        intermediate_cache3 = _resize_cache(workspace2, (num_tokens, top_k_num, K))

        # Include fused shared-expert rows while preserving EP remapping.
        num_align_experts = w1.shape[0] if expert_map is None else global_num_experts
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, config["BLOCK_SIZE_M"], num_align_experts, expert_map
        )

        invoke_fused_moe_wna16_triton_kernel(
            hidden_states,
            w1,
            intermediate_cache1,
            self.w1_scale,
            self.quant_config.w1_zp,
            None,  # topk_weights
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            False,  # mul_routed_weights
            top_k_num,
            config,
            compute_type=compute_type,
            use_int8_w8a16=self.quant_config.use_int8_w8a16,
            use_int4_w4a16=self.quant_config.use_int4_w4a16,
            block_shape=self.block_shape,
        )

        self.activation(
            activation, intermediate_cache2, intermediate_cache1.view(-1, N)
        )

        a2q_scale: torch.Tensor | None = None

        qintermediate_cache2, a2q_scale = moe_kernel_quantize_input(
            intermediate_cache2,
            a2_scale,
            self.quant_dtype,
            self.per_act_token_quant,
            self.block_shape,
        )

        invoke_fused_moe_wna16_triton_kernel(
            qintermediate_cache2,
            w2,
            intermediate_cache3,
            self.w2_scale,
            self.quant_config.w2_zp,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            not apply_router_weight_on_input,
            1,
            config,
            compute_type=compute_type,
            use_int8_w8a16=self.quant_config.use_int8_w8a16,
            use_int4_w4a16=self.quant_config.use_int4_w4a16,
            block_shape=self.block_shape,
        )

        # separate function is required for MoE + LoRA
        self.moe_sum(intermediate_cache3, output)
