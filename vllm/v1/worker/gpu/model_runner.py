# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NOTE: Coding style guide for this file:
This model runner is shared by all models: text and multimodal, generative
and embedding, public and private. As a result, this file must only contain
code that is common to every model. Model-specific behavior belongs in the
appropriate model-specific files.

In other words:
* Be paranoid about changing this file. It should remain stable.
* Be even more paranoid about adding new lines. It should remain minimal.

Even for shared features (for example, different parallelism modes), keep the
complexity out of this path. The less common the feature, the more it should be
hidden. Prefer utility functions defined elsewhere and call them from here,
instead of embedding feature-specific logic directly.
"""

import functools
import gc
import os
import time
from collections.abc import Iterable
from contextlib import AbstractContextManager, nullcontext
from copy import deepcopy
from dataclasses import replace
from operator import itemgetter
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import (
    BreakableCUDAGraphWrapper,
    is_breakable_cudagraph_enabled,
)
from vllm.compilation.counter import compilation_counter
from vllm.compilation.cuda_graph import CUDAGraphStat, CUDAGraphWrapper
from vllm.compilation.wrapper import compile_model_with_stock_torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.device_allocator import get_mem_allocator_instance
from vllm.distributed.aux_output_connector.worker import (
    AuxOutputWorkerConnector,
    get_aux_output_connector,
)
from vllm.distributed.parallel_state import get_dcp_group, get_pp_group
from vllm.forward_context import BatchDescriptor, set_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.all2all_utils import get_ep_all2all_manager
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    initialize_mamba_ssu_backend,
)
from vllm.model_executor.layers.quantization.online.lm_head import (
    refresh_quantized_lm_heads,
)
from vllm.model_executor.model_loader import get_model_loader
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.model_executor.models.interfaces import requires_raw_input_tokens
import vllm.model_executor.offloader.base as _offloader_base
from vllm.model_executor.offloader import (
    create_offloader,
    get_offloader,
    set_offloader,
)
from vllm.model_executor.offloader.base import NoopOffloader
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.encoder_budget import (
    MultiModalBudget,
)
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.sequence import IntermediateTensors
from vllm.tasks import SupportedTask
from vllm.utils.gc_utils import freeze_gc_for_cudagraph_capture
from vllm.utils.mem_utils import DeviceMemoryProfiler, format_gib
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE, async_tensor_h2d
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import (
    DraftTokenIds,
    ECConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.watermarking import create_watermarker
from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
from vllm.v1.watermarking.spec_decode import (
    create_speculative_target_watermarker,
    speculative_target_watermark_key,
)
from vllm.v1.worker.block_table import get_block_table_width
from vllm.v1.worker.cp_utils import check_attention_cp_compatibility
from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache
from vllm.v1.worker.gpu import pcp_manager as pcp
from vllm.v1.worker.gpu.async_utils import (
    AsyncOutput,
    AsyncOutputPool,
    AsyncPoolingOutput,
    StepTimingCollector,
)
from vllm.v1.worker.gpu.attn_utils import (
    FastPrefillHelper,
    build_slot_mappings_by_layer,
    get_kv_cache_spec,
    init_attn_backend,
    init_kv_cache,
)
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import set_default_max_concurrency
from vllm.v1.worker.gpu.cp_utils import prepare_dcp_local_seq_lens
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    ModelCudaGraphManager,
    has_compiled_submodule,
    make_cudagraph_stats,
)
from vllm.v1.worker.gpu.cudagraph_utils import (
    profile_cudagraph_memory as _profile_cudagraph_memory,
)
from vllm.v1.worker.gpu.dp_utils import DPSyncState, dispatch_cg_and_sync_dp
from vllm.v1.worker.gpu.ec_connector import get_ec_connector
from vllm.v1.worker.gpu.eplb_utils import EPLBController, step_eplb_after
from vllm.v1.worker.gpu.input_batch import (
    InputBatch,
    InputBuffers,
    combine_sampled_and_draft_tokens,
    expand_idx_mapping,
    post_update,
    post_update_num_computed_tokens,
    prepare_decode_inputs_and_logits,
    prepare_pos_seq_lens,
    prepare_prefill_inputs,
    set_dummy_context,
)
from vllm.v1.worker.gpu.kv_connector import (
    NO_OP_KV_CONNECTOR,
    KVConnector,
    get_kv_connector,
)
from vllm.v1.worker.gpu.lora_utils import (
    LoraState,
    create_lora_capture_hook,
    get_lora_capture_cases,
    get_num_active_loras_for_dispatch,
)
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.mm.lora import set_active_mm_loras
from vllm.v1.worker.gpu.model_states import init_model_state
from vllm.v1.worker.gpu.pool.pooling_runner import PoolingRunner
from vllm.v1.worker.gpu.pp_utils import PPHandler
from vllm.v1.worker.gpu.sample.batch_shard import (
    BatchSharder,
    all_to_all_vocab_shards,
    batch_sharded_sampling_enabled,
    gather_sampler_output,
)
from vllm.v1.worker.gpu.sample.logits_processor import build_custom_logits_processors
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.shutdown import free_before_shutdown
from vllm.v1.worker.gpu.spec_decode import init_speculator
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    maybe_create_adaptive_verification_manager,
    resolve_adaptive_cudagraph_mode,
)
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    set_eagle3_aux_hidden_state_layers,
)
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler,
    get_max_chunk_logits,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator
from vllm.v1.worker.gpu.spec_decode.utils import (
    DraftTokensHandler,
    get_drafter_hidden_states,
)
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker
from vllm.v1.worker.gpu.ubatch_utils import (
    UBatchRunner,
    UBatchState,
    maybe_build_ubatch_runner,
)
from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin
from vllm.v1.worker.utils import (
    KVBlockZeroer,
    clear_layer_kv_caches,
    copy_kv_cache_blocks_inplace,
    get_uniform_decode_token_count,
)
from vllm.v1.worker.workspace import lock_workspace, use_workspace_lane

logger = init_logger(__name__)

_envs_dict = envs.__dict__
_INIT_ENVIRON = os.environ
_INIT_ENV_DATA = _INIT_ENVIRON.__dict__.get("_data")
if isinstance(_INIT_ENV_DATA, dict) and hasattr(_INIT_ENVIRON, "encodekey"):
    _MOE_SKIP_ENV_KEY: bytes | str = _INIT_ENVIRON.encodekey("VLLM_MOE_SKIP_PADDING")
else:
    _INIT_ENV_DATA = None
    _MOE_SKIP_ENV_KEY = "VLLM_MOE_SKIP_PADDING"


def _get_moe_skip_padding() -> bool:
    cached = _envs_dict.get("VLLM_MOE_SKIP_PADDING")
    if cached is not None:
        return bool(cached)
    environ = os.environ
    if environ is _INIT_ENVIRON and _INIT_ENV_DATA is not None:
        if _MOE_SKIP_ENV_KEY in _INIT_ENV_DATA:
            return bool(envs.VLLM_MOE_SKIP_PADDING)
        return True
    if "VLLM_MOE_SKIP_PADDING" in environ:
        return bool(envs.VLLM_MOE_SKIP_PADDING)
    return True


def _inference_mode_if_needed(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if torch.is_inference_mode_enabled():
            return fn(*args, **kwargs)
        with torch.inference_mode():
            return fn(*args, **kwargs)

    return wrapper


class GPUModelRunner(LoRAModelRunnerMixin):
    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.cache_config = vllm_config.cache_config
        self.compilation_config = vllm_config.compilation_config
        self.lora_config = vllm_config.lora_config
        self.load_config = vllm_config.load_config
        self.parallel_config = vllm_config.parallel_config
        self.scheduler_config = vllm_config.scheduler_config
        self.speculative_config = vllm_config.speculative_config
        self._draft_workspace_lane = int(
            self.speculative_config is not None
            and self.speculative_config.uses_separate_workspace_lane
        )
        self.observability_config = vllm_config.observability_config
        self.jit_warmup_registry = JitWarmupRegistry(vllm_config)

        self.device = device
        self.dtype = self.model_config.dtype
        self.kv_cache_dtype = self.dtype
        if self.cache_config.cache_dtype != "auto":
            # Quantized KV cache.
            self.kv_cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[
                self.cache_config.cache_dtype
            ]

        # Lazily initialized in _init_kv_zero_meta() when the KV cache needs
        # zeroing (e.g. hybrid models with fp8 KV cache).
        self.kv_block_zeroer: KVBlockZeroer | None = None

        self.vocab_size = self.model_config.get_vocab_size()
        self.max_model_len = self.model_config.max_model_len
        self.max_num_tokens = self.scheduler_config.max_num_batched_tokens
        self.max_num_reqs = self.scheduler_config.max_num_seqs
        self.is_encoder_decoder = self.model_config.is_encoder_decoder

        self.output_copy_stream = torch.cuda.Stream(self.device)

        # Pipeline parallelism.
        self.use_pp = self.parallel_config.pipeline_parallel_size > 1
        self.is_first_pp_rank = get_pp_group().is_first_rank
        self.is_last_pp_rank = get_pp_group().is_last_rank

        # Size the UVA buffer pools to the max number of concurrent in-flight
        # steps. Must run before any pooled buffer is constructed
        set_default_max_concurrency(vllm_config.max_concurrent_batches)

        # PP broadcast/recv helper. Runs the collective on a side stream.
        self.pp_handler: PPHandler | None = None

        # Persistent buffer for intermediate tensors (non-first PP ranks).
        self.intermediate_tensors: IntermediateTensors | None = None

        # Dual batch overlap. Created in initialize_kv_cache(), once everything
        # it runs the microbatched forward with exists.
        self.ubatch_runner: UBatchRunner | None = None

        # Detect EP all2all peer faults to prevent emitting corrupted output.
        # Only meaningful for MoE + DP with an FT-capable all2all backend.
        self.check_ep_fault = False
        if self.dp_size > 1 and self.model_config.is_moe:
            self.check_ep_fault = get_ep_all2all_manager().support_fault_tolerance

        # Decode context parallelism.
        self.dcp_size = self.parallel_config.decode_context_parallel_size
        self.use_dcp = self.dcp_size > 1
        self.dcp_rank = get_dcp_group().rank_in_group if self.use_dcp else 0
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size

        # Multimodal
        self.mm_registry = MULTIMODAL_REGISTRY
        self.supports_mm_inputs = self.model_config.supports_multimodal_inputs
        self.uses_inputs_embeds = (
            self.supports_mm_inputs or self.model_config.enable_prompt_embeds
        )
        self.encoder_cache = None
        if self.supports_mm_inputs and self.is_first_pp_rank:
            self.encoder_cache = EncoderCache()
        self.ec_connector = get_ec_connector(vllm_config, self.encoder_cache)

        self.num_speculative_steps = vllm_config.num_speculative_tokens
        num_prefill_lookahead = max(1, vllm_config.num_prefill_lookahead_tokens)
        use_dense_all_token_ids = (
            self.speculative_config is not None
            and self.speculative_config.speculator_config.prefer_dense_token_history
        )

        # General request states.
        self.req_states = RequestState(
            max_num_reqs=self.max_num_reqs,
            max_model_len=self.max_model_len,
            max_num_batched_tokens=self.max_num_tokens,
            num_speculative_steps=self.num_speculative_steps,
            vocab_size=self.vocab_size,
            device=self.device,
            num_prefill_lookahead=num_prefill_lookahead,
            use_dense_all_token_ids=use_dense_all_token_ids,
        )

        # Speculative decoding.
        self.speculator = None
        self.use_aux_hidden_state_outputs = False
        if self.speculative_config is not None:
            if self.is_last_pp_rank:
                self.speculator = init_speculator(
                    self.vllm_config, self.device, self.req_states
                )

            self.use_aux_hidden_state_outputs = (
                self.speculative_config.uses_aux_hidden_states
            )

        # Draft tokens propagation - for spec-dec + struct outputs.
        self.draft_tokens_handler = DraftTokensHandler(self.device)

        # Built before memory profiling; block tables are attached at KV init.
        self.pcp_manager = pcp.maybe_build_pcp_manager(
            self.vllm_config,
            self.device,
            self.supports_mm_inputs,
            cls=self.pcp_manager_cls,
        )

        # Pooling models.
        self.is_pooling_model = self.model_config.runner_type == "pooling"
        self.pooling_runner: PoolingRunner | None = None

        self.step_timing = StepTimingCollector()
        self.adaptive_verification: AdaptiveVerificationManager | None = None
        self.input_buffers = InputBuffers(
            max_num_reqs=self.max_num_reqs,
            max_num_tokens=self.max_num_tokens,
            device=self.device,
        )
        self.async_output_pool = AsyncOutputPool(self.max_num_reqs)
        self._precomputed_attn: tuple[tuple[torch.Tensor, ...], torch.Tensor] | None = None
        self.fast_prefill: FastPrefillHelper | None = None
        self._can_use_input_ids_without_mm: bool = False
        self._steady_num_tokens_map: dict[str, int] | None = None
        self._steady_batch_res: tuple[BatchReqState, int | None] | None = None
        self._steady_upd_req_ids: list[str] | None = None
        self._steady_upd_indices: list[int] | None = None
        self._steady_has_prefill_pending: bool = True
        self._steady_prep_brs: BatchReqState | None = None
        self._steady_prep_reqs_padded: int = 0
        self._steady_prep_toks_padded: int = 0
        self._steady_prep_batch: InputBatch | None = None
        self._steady_prep_idx_is_identity: bool = False
        self._steady_prep_nct_np = np.empty(self.max_num_reqs, dtype=np.int32)
        self._ib_has_split_ring = hasattr(self.input_buffers, "next_idx_h2d_slot")
        self._ib_has_ring = self._ib_has_split_ring or hasattr(
            self.input_buffers, "next_h2d_slot"
        )
        self._ib_has_uniform_qstart = hasattr(
            self.input_buffers, "get_uniform_decode_query_start_loc"
        )
        self._ib_has_view_cache = hasattr(self.input_buffers, "get_tok_views")
        self._last_mro_req_ids: list[str] | None = None
        self._last_mro_req_id_to_index: dict[str, int] | None = None
        self._active_penalty_reqs: set[str] = set()
        self._mega_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self._mega_sampled_out: torch.Tensor | None = None
        self._mega_sampled_views: dict[int, torch.Tensor] = {}
        self._mega_host_ring: torch.Tensor | None = None
        self._mega_host_ring_views: tuple[dict[int, np.ndarray], ...] = ()
        self._mega_ring_cursor: torch.Tensor | None = None
        self._mega_ring_idx: int = 0
        self._mega_ones: torch.Tensor | None = None
        self._mega_zeros: torch.Tensor | None = None
        self._static_prefill_len: torch.Tensor | None = None
        self._static_temperature: torch.Tensor | None = None
        self._static_top_k: torch.Tensor | None = None
        self._static_top_p: torch.Tensor | None = None
        self._static_seeds: torch.Tensor | None = None
        self._static_sampling_epoch: int = -1
        self._cross_decoder_mod: Any = None
        self._last_step_used_prefill_fast: bool = False
        self._cached_sampler_ext: Any = None
        self._enable_first_step_mega: bool = (
            os.environ.get("VLLM_FIRST_STEP_MEGA_DECODE", "1") != "0"
        )
        self._enable_prefill_fused_sampler: bool = (
            os.environ.get("VLLM_PREFILL_FUSED_SAMPLER", "1") != "0"
        )
        self._enable_chunked_fused_sampler: bool = (
            os.environ.get("VLLM_CHUNKED_PREFILL_FUSED_SAMPLER", "1") != "0"
        )
        self._noop_postprocess_state: bool = False
        if self.use_pp:
            self.pp_handler = PPHandler(
                max_num_reqs=self.max_num_reqs,
                num_speculative_steps=self.num_speculative_steps,
                device=self.device,
            )

        # Samplers and decode_query_len created in load_model() after
        # model_state exists (num_new_sampled_tokens_per_step from ModelState).
        self.sampler: Sampler | None = None
        self.rejection_sampler: RejectionSampler | None = None
        self.batch_sharder: BatchSharder | None = None
        self.prompt_logprobs_worker: PromptLogprobsWorker | None = None
        self.structured_outputs_worker: StructuredOutputsWorker | None = None
        self.cudagraph_manager: ModelCudaGraphManager | None = None

        # LoRA-related workers.
        self.lora_state = LoraState(max_num_reqs=self.max_num_reqs)
        self.lora_capture_cases = [0]
        if self.lora_config:
            self.lora_capture_cases = get_lora_capture_cases(
                self.lora_config, self.compilation_config
            )

        # KV Connector if configured.
        self.kv_connector: KVConnector = NO_OP_KV_CONNECTOR

        # For transferring state from execute_model to subsequent sample_tokens call.
        self.execute_model_state: ExecuteModelState | None = None

        # Expert parallelism load balancer.
        self.eplb = EPLBController(self.parallel_config, self.device)
        # The AuxOutput Connector owns R3 capture, copying, and storage.
        self.aux_output_connector: AuxOutputWorkerConnector | None = None

        set_offloader(create_offloader(self.vllm_config.offload_config))

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len
        self.req_states.max_model_len = max_model_len

    def get_supported_tasks(self) -> tuple[SupportedTask, ...]:
        tasks: list[SupportedTask] = []
        if self.model_config.runner_type == "generate":
            tasks.extend(self.model_state.get_supported_generation_tasks())
        if self.is_pooling_model:
            # Do not rely on pooling_runner here, since this information is needed
            # on the first PP rank, while pooling_runner is only initialized
            # on the last PP rank.
            tasks.extend(PoolingRunner.get_supported_tasks(self.model))
        return tuple(tasks)

    def load_model(
        self,
        load_dummy_weights: bool = False,
        *args,
        model: nn.Module | None = None,
        **kwargs,
    ) -> None:
        time_before_load = time.perf_counter()
        if model is None and load_dummy_weights:
            self.load_config.load_format = "dummy"
        self.eplb.prepare_load()
        eplb_models_added = False
        with DeviceMemoryProfiler() as m:
            model_loader = get_model_loader(self.vllm_config.load_config)
            logger.info_once("Loading model from scratch...")

            # Capture warmup providers selected while constructing the model.
            with self.jit_warmup_registry.activate():
                self.model = model or model_loader.load_model(
                    vllm_config=self.vllm_config,
                    model_config=self.vllm_config.model_config,
                )
            if self.lora_config:
                self.model = self.load_lora_model(
                    self.model, self.vllm_config, self.device
                )

            if self.use_aux_hidden_state_outputs:
                assert self.speculative_config is not None
                set_eagle3_aux_hidden_state_layers(
                    self.model, self.speculative_config, self.use_pp
                )
                if self.pp_handler is not None:
                    self.pp_handler.configure_aux_hidden_state_relay(self.model)
            if isinstance(self.speculator, DraftModelSpeculator):
                with use_workspace_lane(self._draft_workspace_lane):
                    self.speculator.load_model(self.model)
                    eplb_models_added = self.eplb.maybe_register_speculator(
                        self.speculator, self.speculative_config, load_dummy_weights
                    )
        time_after_load = time.perf_counter()

        self.model_memory_usage = m.consumed_memory
        logger.info(
            "Model loading took %s GiB memory and %.6f seconds",
            format_gib(m.consumed_memory),
            time_after_load - time_before_load,
        )

        # Keep the model state out of the weights pool, which level-2 sleep discards.
        pool = (
            get_mem_allocator_instance().use_memory_pool(tag="runtime")
            if self.vllm_config.model_config.enable_sleep_mode
            and current_platform.is_cuda_alike()
            else nullcontext()
        )
        with pool:
            self.model_state = init_model_state(
                self.vllm_config, self.model, self.encoder_cache, self.device
            )

        self.decode_query_len = (
            self.num_speculative_steps
            + self.model_state.num_new_sampled_tokens_per_step
        )

        draft_logits = (
            self.speculator.draft_logits
            if isinstance(self.speculator, DraftModelSpeculator)
            else None
        )
        if self.parallel_config.enable_batch_sharded_sampling:
            if batch_sharded_sampling_enabled(self.vllm_config, self.model):
                self.batch_sharder = BatchSharder(
                    max_num_reqs=self.max_num_reqs,
                    max_num_logits_per_req=self.decode_query_len,
                    device=self.device,
                    adaptive_verification_enabled=(
                        self.speculative_config is not None
                        and self.speculative_config.enable_adaptive_verification
                    ),
                    draft_logits=draft_logits,
                )
                logger.info("Batch-sharded sampling enabled.")
            else:
                logger.warning_once(
                    "Disabling batch-sharded sampling: %s does not implement "
                    "compute_logits_local",
                    type(self.model).__name__,
                )

        # Initialize samplers. Model states may override via custom_sampler().
        config_processors = self.model_config.logits_processors or ()
        custom_logits_processors = build_custom_logits_processors(
            self.vllm_config, self.req_states, self.is_pooling_model, config_processors
        )
        if self.is_last_pp_rank and not self.is_pooling_model:
            # Speculative verification uses native top-k/top-p masking even
            # when target-only sampling can use FlashInfer's fused sampler.
            if current_platform.is_rocm() or (
                current_platform.is_cuda() and self.speculative_config is not None
            ):
                from vllm.v1.sample.ops.topk_topp_sampler import (
                    register_top_k_top_p_warmups,
                )

                with self.jit_warmup_registry.activate():
                    register_top_k_top_p_warmups()

            sampler_kwargs: dict[str, Any] = {
                "vllm_config": self.vllm_config,
                "max_num_reqs": self.max_num_reqs,
                "vocab_size": self.vocab_size,
                "device": self.device,
                "req_states": self.req_states,
                "logprobs_mode": self.model_config.logprobs_mode,
                "num_speculative_tokens": self.decode_query_len,
                "use_fp64_gumbel": self.model_config.use_fp64_gumbel,
                "enable_trace_replay": self.model_config.enable_trace_replay,
                "return_sampling_mask": self.model_config.return_sampling_mask,
                "custom_logits_processors": custom_logits_processors,
            }
            if self.vllm_config.watermark_config is None:
                self.sampler = Sampler(**sampler_kwargs)
            else:
                wm_config = self.vllm_config.watermark_config
                watermarker = create_watermarker(wm_config)
                if self.speculative_config is not None:
                    watermarker = create_speculative_target_watermarker(watermarker)
                self.sampler = GPUWatermarkSampler(
                    watermarker,
                    deduplicate_contexts=wm_config.deduplicate_contexts,
                    deduplicate_contexts_max_history=(
                        wm_config.deduplicate_contexts_max_history
                    ),
                    **sampler_kwargs,
                )
            custom = self.model_state.custom_sampler(self.sampler)

            if custom:
                assert draft_logits is None or draft_logits.row_mapping is None, (
                    "A custom rejection sampler cannot read batch-sharded draft logits"
                )
                self.vllm_config._check_supports_watermarking(custom_sampler=True)
                self.sampler, self.rejection_sampler = custom
            elif self.speculative_config is not None:
                self.rejection_sampler = RejectionSampler(
                    self.sampler,
                    self.speculative_config,
                    self.device,
                    watermark_key=speculative_target_watermark_key(
                        self.vllm_config.watermark_config
                    ),
                )
            self.prompt_logprobs_worker = PromptLogprobsWorker(
                self.max_num_reqs,
                self.device,
                logprobs_mode=self.model_config.logprobs_mode,
            )
            self.structured_outputs_worker = StructuredOutputsWorker(
                max_num_logits=self.max_num_reqs * self.decode_query_len,
                vocab_size=self.vocab_size,
                device=self.device,
                mask_stride=self.decode_query_len,
            )

        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)
        eplb_models_added |= self.eplb.maybe_register_model(
            self.model, self.model_config
        )
        self.eplb.maybe_start_async_loop(eplb_models_added, load_dummy_weights)

        if not self.is_first_pp_rank:
            # For non-first PP ranks, create intermediate tensors sized
            # for the max capture size so they can be sliced per batch.
            # Save as persistent member so runtime can copy received data
            # into the same addresses that the CUDA graphs captured.
            self.intermediate_tensors = self.model.make_empty_intermediate_tensors(
                batch_size=self.max_num_tokens,
                dtype=self.model_config.dtype,
                device=self.device,
            )

        get_offloader().post_init()

        if self.compilation_config.mode == CompilationMode.STOCK_TORCH_COMPILE:
            compile_model_with_stock_torch(self.model, self.vllm_config)

        self._can_use_input_ids_without_mm = (
            self.uses_inputs_embeds
            and self.is_first_pp_rank
            and bool(getattr(self.model_state, "can_use_input_ids_without_mm", False))
        )

    @property
    def dp_size(self) -> int:
        # Not cached: elastic EP rewrites parallel_config in place on reconfigure.
        return self.parallel_config.data_parallel_size

    @property
    def dp_rank(self) -> int:
        # Not cached: elastic EP rewrites parallel_config in place on reconfigure.
        return self.parallel_config.data_parallel_rank

    def get_model(self) -> nn.Module:
        return self.model

    def get_draft_model(self) -> nn.Module | None:
        speculator = self.speculator
        if not isinstance(speculator, DraftModelSpeculator):
            return None
        return speculator.model

    def reset_lora_state(self) -> None:
        super().reset_lora_state()
        # Called whenever the target's weights are replaced (reload, weight
        # transfer), so draft weights derived from them must follow.
        draft_model = self.get_draft_model()
        if draft_model is not None:
            with set_current_vllm_config(self.vllm_config):
                refresh_quantized_lm_heads(draft_model)

    def reload_weights(
        self,
        weights_iterator: Iterable[tuple[str, torch.Tensor]] | None = None,
        weights_path: str | None = None,
        is_checkpoint_format: bool = True,
    ) -> None:
        """Reload weights in place."""
        vllm_config = self.vllm_config
        model = self.get_model()
        reload_weights(
            vllm_config, model, weights_iterator, weights_path, is_checkpoint_format
        )
        self.reset_lora_state()
        self.reset_encoder_cache()
        self.reset_mm_cache()

    @functools.cached_property
    def main_stream(self) -> torch.cuda.Stream:
        # Cache the default CUDA stream to avoid lookup overhead.
        return torch.cuda.current_stream(self.device)

    def get_encoder_timing_stats(self) -> dict[str, dict[str, float | int]]:
        encoder_runner = getattr(self.model_state, "encoder_runner", None)
        return encoder_runner.get_encoder_timing_stats() if encoder_runner else {}

    def get_kv_cache_spec(self):
        kv_cache_spec = get_kv_cache_spec(self.vllm_config)
        # A draft running at DCP=1 under a DCP target keeps a replicated cache.
        if (
            isinstance(self.speculator, DraftModelSpeculator)
            and self.speculator.dcp_size == 1
            and self.dcp_size > 1
        ):
            for name in self.speculator.draft_attn_layer_names & kv_cache_spec.keys():
                kv_cache_spec[name] = replace(kv_cache_spec[name], dcp_sharded=False)
        return kv_cache_spec

    def initialize_kv_cache(
        self,
        kv_cache_config: KVCacheConfig,
        is_profiling: bool = False,
        kv_cache_allocation_context: AbstractContextManager | None = None,
        extensible: bool = False,
    ) -> None:
        """Initialize the KV cache and everything that depends on its layout.

        With `extensible=True`, num_blocks is a capacity: address space is
        reserved for it but only the null block is committed before capture.
        """
        # GPUWorker finalizes the PD interleave before KV cache initialization.
        self.cp_interleave = self.parallel_config.cp_kv_cache_interleave_size
        kv_cache_config = deepcopy(kv_cache_config)
        self.kv_cache_config = kv_cache_config
        self.extensible_kv_cache: ExtensibleKVCache | None = None
        if extensible:
            self.extensible_kv_cache = ExtensibleKVCache(
                kv_cache_config,
                self.device,
                self.cache_config.get_resolved_kv_cache_layout(),
            )

        block_table_max_model_len = self.max_model_len
        if self.is_encoder_decoder:
            # Cross-attention block tables need to index encoder tokens, which
            # can exceed the decoder's max_model_len.
            block_table_max_model_len = max(
                block_table_max_model_len,
                self.scheduler_config.max_num_encoder_input_tokens,
                getattr(self.model_config.hf_config, "max_source_positions", 0),
            )

        block_sizes = []
        max_num_blocks_per_group = []
        slot_mapping_enabled = []
        dcp_sharded = []
        sliding_window_reach = []
        for kv_cache_group in kv_cache_config.kv_cache_groups:
            spec = kv_cache_group.kv_cache_spec
            block_sizes.append(spec.block_size)
            layer_spec = (
                spec.first_spec if isinstance(spec, UniformTypeKVCacheSpecs) else spec
            )
            slot_mapping_enabled.append(layer_spec.uses_slot_mapping)
            dcp_sharded.append(spec.dcp_sharded)
            sliding_window_reach.append(
                layer_spec.num_retained_tokens
                if isinstance(layer_spec, SlidingWindowSpec)
                else 0
            )
            # Let each cache type account for CP. Attention KV is DCP-sharded,
            # while Mamba/GDN recurrent state is replicated across DCP ranks.
            max_num_blocks = spec.max_num_blocks_per_req(
                self.vllm_config, block_table_max_model_len
            )
            # Preserve each cache type's alignment requirements after applying
            # its topology-aware block-table width.
            max_num_blocks = get_block_table_width(
                max_num_blocks,
                spec.block_size,
                token_alignment=spec.block_table_token_alignment,
            )
            max_num_blocks_per_group.append(max_num_blocks)

        target_attn_layer_names = None
        if isinstance(self.speculator, DraftModelSpeculator):
            # Adaptive verification validates target attention separately.
            target_attn_layer_names = {
                layer_name
                for group in self.kv_cache_config.kv_cache_groups
                for layer_name in group.layer_names
            } - self.speculator.draft_attn_layer_names
        draft_attn_layer_names = None
        if isinstance(self.speculator, DraftModelSpeculator):
            draft_attn_layer_names = self.speculator.draft_attn_layer_names
        # Metadata builders select attention kernels that need JIT warmup.
        with self.jit_warmup_registry.activate():
            (
                self.attn_groups,
                attn_cg_support,
                self.kernel_block_sizes,
            ) = init_attn_backend(
                self.kv_cache_config,
                self.vllm_config,
                self.device,
                draft_layer_names=draft_attn_layer_names,
            )
        additional_attn_cg_support = self.model_state.get_additional_cg_support()
        attn_cg_support = attn_cg_support.narrow(*additional_attn_cg_support)
        # The speculator clears the flag at load time when the checkpoint has
        # no confidence head, so it holds the effective value.
        self.adaptive_verification = maybe_create_adaptive_verification_manager(
            enable_adaptive_verification=getattr(
                self.speculator, "enable_adaptive_verification", False
            ),
            attn_groups=self.attn_groups,
            req_states=self.req_states,
            query_start_loc=self.input_buffers.query_start_loc,
            num_bonus_tokens=self.model_state.num_new_sampled_tokens_per_step,
            max_total_logits=get_max_chunk_logits(self.vocab_size),
            vllm_config=self.vllm_config,
            target_layer_names=target_attn_layer_names,
            additional_attn_cg_support=additional_attn_cg_support,
            copy_admitted_drafts_to_host=self.batch_sharder is not None,
        )

        self.block_tables = BlockTables(
            block_sizes=block_sizes,
            max_num_reqs=self.max_num_reqs,
            max_num_batched_tokens=self.max_num_tokens,
            max_num_blocks_per_group=max_num_blocks_per_group,
            device=self.device,
            slot_mapping_enabled=slot_mapping_enabled,
            dcp_sharded=dcp_sharded,
            sliding_window_reach=sliding_window_reach,
            cp_size=self.dcp_size,
            cp_rank=self.dcp_rank,
            cp_interleave=self.cp_interleave,
        )
        if self.pcp_manager is not None:
            self.pcp_manager.set_block_tables(self.block_tables)
        self.ubatch_runner = maybe_build_ubatch_runner(
            self.vllm_config,
            self.device,
            self.model_state,
            self.attn_groups,
            self.kv_cache_config,
            self.max_num_reqs,
        )
        if self.speculator is not None:
            self.speculator.pcp_manager = self.pcp_manager
        initialize_mamba_ssu_backend(
            self.vllm_config.mamba_config,
            self.kv_cache_config,
            use_replayssm=self.cache_config.use_replayssm,
        )
        piecewise_capture_available = bool(
            is_breakable_cudagraph_enabled(self.vllm_config.compilation_config)
            or has_compiled_submodule(self.model)
        )
        if self.adaptive_verification is not None:
            self.compilation_config.cudagraph_mode = resolve_adaptive_cudagraph_mode(
                self.compilation_config.cudagraph_mode,
                piecewise_capture_available=piecewise_capture_available,
            )
        cudagraph_mode = self.compilation_config.resolve_cudagraph_mode_and_sizes(
            attn_cg_support.min_cg_support,
            attn_cg_support.min_cg_attn_backend,
            self.decode_query_len,
            use_v2_model_runner=True,
            kv_cache_config=self.kv_cache_config,
            max_num_reqs=self.max_num_reqs,
            is_profiling=is_profiling,
            piecewise_capture_available=piecewise_capture_available,
        )
        self.cudagraph_manager = ModelCudaGraphManager(
            self.vllm_config,
            self.device,
            cudagraph_mode,
            decode_query_len=self.decode_query_len,
            lora_capture_cases=self.lora_capture_cases,
            varlen_decode=self.adaptive_verification is not None,
            ubatch_runner=self.ubatch_runner,
        )
        if self.cache_config.kv_sharing_fast_prefill and self.pcp_manager is None:
            self.fast_prefill = FastPrefillHelper(
                self.cudagraph_manager, self.max_num_tokens
            )
        check_attention_cp_compatibility(self.vllm_config, target_attn_layer_names)
        if isinstance(self.speculator, DraftModelSpeculator):
            # HACK(woosuk)
            self.speculator.set_attn(
                self.model_state,
                self.kv_cache_config,
                self.block_tables,
                self.input_buffers,
                self.attn_groups,
            )
        if self.speculator is not None:
            # After set_attn, so the speculator can size its cudagraph mode
            # to its own attention support.
            self.speculator.init_cudagraph_manager(cudagraph_mode)

        allocate_fn = None
        if self.extensible_kv_cache is not None:
            allocate_fn = self.extensible_kv_cache.allocate

        # Capture warmup providers that depend on allocated KV-cache strides.
        with self.jit_warmup_registry.activate():
            kv_caches_dict = init_kv_cache(
                self.compilation_config.static_forward_context,
                self.kv_cache_config,
                self.device,
                self.kernel_block_sizes,
                self.vllm_config,
                kv_cache_allocation_context=kv_cache_allocation_context,
                block_tables=self.block_tables,
                # Draft groups build their own metadata, so they map the views too.
                attn_groups=(
                    g
                    for groups in self.attn_groups
                    + getattr(self.speculator, "attn_groups", [])
                    for g in groups
                ),
                allocate=allocate_fn,
            )
        self.kv_caches = [
            cache for cache in kv_caches_dict.values() if cache.device == self.device
        ]
        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)
        if is_profiling:
            self.kv_connector = NO_OP_KV_CONNECTOR
        else:
            self.kv_connector = get_kv_connector(self.vllm_config, kv_caches_dict)

            # AuxOutput connector requires resolved kv_cache_config.
            if self.vllm_config.aux_output_config.enabled:
                if self.aux_output_connector is None:
                    self.aux_output_connector = get_aux_output_connector(
                        self.model, self.vllm_config
                    )
                self.aux_output_connector.initialize_output_storage(kv_cache_config)

        from vllm.v1.worker.gpu.model_states.default import DefaultModelState

        self._can_skip_fullgraph_attn_metadata = (
            self.kv_connector is NO_OP_KV_CONNECTOR
            and type(self.model_state) is DefaultModelState
            and self.speculator is None
            and self.pcp_manager is None
            and bool(self.attn_groups)
            and not self.use_aux_hidden_state_outputs
            and (
                not self.model_config.is_mm_prefix_lm
                or self.model_state.can_use_input_ids_without_mm
            )
            and all(
                any(
                    cls.__name__ == "TritonAttentionMetadataBuilder"
                    for cls in type(group.get_metadata_builder(0)).__mro__
                )
                and getattr(group.get_metadata_builder(0), "rswa_window", None) is None
                for groups in self.attn_groups
                for group in groups
            )
        )

    def _init_kv_zero_meta(self) -> None:
        """Build KV-block zeroing metadata; invoked from gpu_worker."""
        self.kv_block_zeroer = KVBlockZeroer(
            self.device,
            attn_groups_iter=(g for groups in self.attn_groups for g in groups),
            kernel_block_sizes=self.kernel_block_sizes,
            static_forward_context=self.compilation_config.static_forward_context,
            num_blocks=self.kv_cache_config.num_blocks,
        )

    @torch.inference_mode()
    @step_eplb_after(is_dummy=True)
    def _dummy_run(
        self,
        num_tokens: int,
        *args,
        skip_attn: bool = False,
        uniform_decode: bool = False,
        context_len: int = 0,
        skip_eplb: bool = False,
        is_profile: bool = False,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if skip_attn and not is_profile:
            raise ValueError(
                "skip_attn must only be True for initial memory profiling."
            )

        # Create a dummy scheduler output. Standalone AR speculation adds
        # one correction slot per request during prefill. The scheduler
        # accounts for these slots, while dummy runs bypass the scheduler.
        # Adjust the dummy token count only when the expanded draft batch
        # would exceed the token budget.
        num_reqs = min(num_tokens, self.max_num_reqs)
        if uniform_decode:
            # HACK(lucas): for now since the worker is shared between MRV1 and MRV2,
            # and for spec-decode with MTP we want to make sure the dummy runs use
            # 1+num_speculative_tokens we use max here, this will likely be eventually
            # changed in the worker: https://github.com/vllm-project/vllm/pull/35243
            num_tokens = max(num_tokens, self.decode_query_len)
            num_reqs = num_tokens // self.decode_query_len
            assert num_tokens % self.decode_query_len == 0
        elif self.speculator is not None:
            num_reqs = min(
                num_reqs, self.max_num_tokens // self.speculator.num_query_per_req
            )
            num_tokens = min(
                num_tokens,
                self.max_num_tokens
                - num_reqs * self.speculator.num_extra_query_per_req,
            )

        assert num_tokens <= self.max_num_tokens, (
            f"Dummy run with {num_tokens} tokens exceeds max_num_batched_tokens "
            f"({self.max_num_tokens})"
        )

        # Distribute the remainder evenly so no dummy request exceeds
        # ceil(num_tokens / num_reqs) <= max_model_len tokens.

        num_tokens_per_request = [
            num_tokens // num_reqs + (i >= num_reqs - num_tokens % num_reqs)
            for i in range(num_reqs)
        ]

        assert sum(num_tokens_per_request) == num_tokens
        num_scheduled_tokens = {
            f"_dummy_req_{i}": n for i, n in enumerate(num_tokens_per_request)
        }
        dummy_scheduler_output = SchedulerOutput.make_empty()
        dummy_scheduler_output.total_num_scheduled_tokens = num_tokens
        dummy_scheduler_output.num_scheduled_tokens = num_scheduled_tokens

        # Disable any use of KVConnector for dummy runs.
        self.kv_connector.set_disabled(True)

        # Get the intermediate tensors for the dummy run.
        intermediate_tensors = None
        if not self.is_first_pp_rank:
            assert self.intermediate_tensors is not None
            intermediate_tensors = self.intermediate_tensors[:num_tokens]

        max_loras = self.lora_config.max_loras if self.lora_config is not None else 0
        with self.maybe_dummy_run_with_lora(
            self.lora_config,
            num_scheduled_tokens=np.array(num_tokens_per_request, dtype=np.int32),
            num_sampled_tokens=None,
            remove_lora=True,
            num_active_loras=max_loras,
        ):
            # Execute the model.
            self.execute_model(
                dummy_scheduler_output,
                intermediate_tensors=intermediate_tensors,
                dummy_run=True,
                skip_attn_for_dummy_run=skip_attn,
                is_profile=is_profile,
                context_len=context_len,
                valid_dummy_state_slots=valid_dummy_state_slots,
                randomize_inputs=randomize_inputs,
            )
        self.kv_connector.set_disabled(False)

        # Non-last PP ranks don't produce output for sampling.
        if not self.is_last_pp_rank:
            return None, None

        assert self.execute_model_state is not None
        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        self.execute_model_state = None

        self.step_timing.forward_end()

        # dummy run the eagle speculator's propose to ensure DP/EP sync.
        if self.speculator is not None:
            assert self.sampler is not None
            self.step_timing.drafter_start()
            mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
            if self.speculator.supports_mm_inputs:
                all_false = torch.zeros(
                    input_batch.num_tokens, dtype=torch.bool, device="cpu"
                )
                mm_inputs = [], all_false

            spec_hidden_states = get_drafter_hidden_states(self.model, hidden_states)
            if isinstance(self.sampler, GPUWatermarkSampler):
                self.speculator.prepare_watermarking(
                    self.sampler, input_batch.idx_mapping
                )
            with use_workspace_lane(self._draft_workspace_lane):
                self.speculator.propose(
                    input_batch=input_batch,
                    attn_metadata=attn_metadata,
                    slot_mappings=slot_mappings_by_layer,
                    last_hidden_states=spec_hidden_states,
                    aux_hidden_states=aux_hidden_states,
                    num_sampled=torch.ones(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    num_rejected=torch.zeros(
                        input_batch.num_reqs, dtype=torch.int32, device=self.device
                    ),
                    last_sampled=self.req_states.last_sampled_tokens,
                    next_prefill_tokens=self.req_states.next_prefill_tokens,
                    temperature=self.sampler.sampling_states.temperature.gpu,
                    seeds=self.sampler.sampling_states.seeds.gpu,
                    dp_sync_state=dp_sync_state,
                    dummy_run=True,
                    skip_attn_for_dummy_run=skip_attn,
                    mm_inputs=mm_inputs,
                    is_profile=is_profile,
                )
            self.step_timing.drafter_end()

        assert hidden_states is not None  # Last PP rank always has hidden_states
        sample_hidden_states = hidden_states[input_batch.logits_indices]
        return hidden_states, sample_hidden_states

    @torch.inference_mode()
    def _dummy_sampler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.sampler is not None
        if self.model_state.dummy_sampler_run(self.sampler, hidden_states):
            return
        num_reqs = hidden_states.shape[0]
        logits = self.model.compute_logits(hidden_states)
        dummy_input_batch = InputBatch.make_dummy(
            num_reqs, num_reqs, self.input_buffers
        )

        # Default pass: compiles the kernels the first real step uses (logits in
        # the model dtype, no per-request processing).
        self.sampler(logits, dummy_input_batch)
        if current_platform.is_cpu():
            # The CPU worker sizes the KV cache from process RSS, which would
            # keep the extra pass's buffers, and has no warmup OOM to prevent.
            return
        # Warmup-param pass: warmup_kernels (run after the KV cache is sized)
        # pays for the fp32 logits pipeline, so the profiled peak must too.
        warmup_params = SamplingParams.for_sampler_warmup()
        for req_idx in range(num_reqs):
            self.sampler.add_request(req_idx, warmup_params)
        self.sampler.apply_staged_writes()
        self.sampler(logits, dummy_input_batch)

    @torch.inference_mode()
    def _dummy_pooler_run(self, hidden_states: torch.Tensor) -> None:
        assert self.pooling_runner is not None
        self.pooling_runner.dummy_pooler_run(hidden_states)

    @torch.inference_mode()
    def profile_run(self, randomize_inputs: bool = False) -> None:
        if self.vllm_config.aux_output_config.enabled:
            self.aux_output_connector = get_aux_output_connector(
                self.model, self.vllm_config
            )
        if self.supports_mm_inputs and self.is_first_pp_rank:
            mm_config = self.model_config.multimodal_config
            if mm_config is not None and not mm_config.skip_mm_profiling:
                mm_budget = MultiModalBudget(
                    self.vllm_config, self.mm_registry, enable_cache=False
                )
                dummy_mm_inputs = mm_budget.get_dummy_encoder_profile_inputs()
                self.model_state.encoder_runner.profile_encoder_cache(
                    dummy_mm_inputs, mm_budget
                )

        hidden_states, sample_hidden_states = self._dummy_run(
            self.max_num_tokens,
            skip_attn=True,
            is_profile=True,
            randomize_inputs=randomize_inputs,
        )

        # Only run sampler/pooler on last PP rank (non-last ranks return None).
        if self.is_last_pp_rank:
            assert sample_hidden_states is not None
            if self.pooling_runner is None:
                self._dummy_sampler_run(sample_hidden_states)
            else:
                self._dummy_pooler_run(hidden_states)

        torch.accelerator.synchronize()
        del hidden_states, sample_hidden_states
        self.reset_encoder_cache()
        gc.collect()

    def reset_mm_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_mm_cache()

    def reset_encoder_cache(self) -> None:
        if self.encoder_cache is not None:
            self.encoder_cache.reset_encoder_cache()
        if self.pooling_runner is not None:
            self.pooling_runner.clear()

    def release_late_interaction_query_cache(self, query_keys: list[str]) -> None:
        if self.pooling_runner is not None:
            self.pooling_runner.release_late_interaction_query_cache(query_keys)

    @torch.inference_mode()
    def profile_cudagraph_memory(self) -> int:
        """Estimate the GPU memory required to capture CUDA graphs."""
        if self.cache_config.enable_extensible_kv_cache:
            # The extensible KV cache measures the capture footprint after warmup.
            return 0
        # Runs before the KV cache exists, outside compile_or_warm_up_model.
        with self.eplb.suppress():
            return _profile_cudagraph_memory(self)

    def needs_cudagraph_capture(self) -> bool:
        """Whether capture_model() has any CUDA graphs left to capture."""
        return (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        ) or (
            self.cudagraph_manager is not None
            and self.cudagraph_manager.needs_capture()
        )

    @torch.inference_mode()
    def capture_model(self, *, profile_only: bool = False) -> int:
        assert self.cudagraph_manager is not None
        capture_encoder = (
            self.model_state.supports_mm_inputs
            and self.model_state.encoder_runner.has_cudagraph()
        )
        capture_decoder = self.cudagraph_manager.needs_capture()
        if not capture_encoder and not capture_decoder:
            logger.warning(
                "Skipping encoder and decoder CUDA graph capture. To enable "
                "encoder capture, ensure `cudagraph_mm_encoder` is enabled; "
                "to enable decoder capture, ensure `cudagraph_mode` is not `NONE`."
            )
            return 0

        compilation_counter.num_gpu_runner_capture_triggers += 1

        start_time = time.perf_counter()
        with freeze_gc_for_cudagraph_capture():
            torch.accelerator.empty_cache()
            start_free_gpu_memory = torch.accelerator.get_memory_info()[0]

            with self.maybe_setup_dummy_loras(self.lora_config):
                if capture_encoder:
                    self.model_state.encoder_runner.capture()

                if capture_decoder:
                    input_buffers = self.input_buffers
                    if self.pcp_manager is not None:
                        input_buffers = self.pcp_manager.input_buffers
                    self.cudagraph_manager.capture(
                        self.model,
                        self.model_state,
                        input_buffers,
                        self.intermediate_tensors,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        pcp_manager=self.pcp_manager,
                        has_lora=self.lora_config is not None,
                        use_aux_hidden_state_outputs=self.use_aux_hidden_state_outputs,
                        lora_capture_hook=create_lora_capture_hook(
                            self.lora_config, self
                        ),
                    )
                    self.model_state.capture_inner_cudagraphs(
                        input_buffers,
                        self.block_tables,
                        self.attn_groups,
                        self.kv_cache_config,
                        self.cudagraph_manager.capture_stream,
                    )
                    if self.speculator is not None:
                        with use_workspace_lane(self._draft_workspace_lane):
                            self.speculator.capture()
                    if self.adaptive_verification is not None and not profile_only:
                        with self.step_timing.collect() as timings:
                            for batch in self.adaptive_verification.batches_to_profile(
                                self.cudagraph_manager.captured_token_counts()
                            ):
                                self._dummy_run(**batch)
                        self.adaptive_verification.set_initial_cost_curves(timings)
                        # Release the profiling runs' activations, or the
                        # allocator cache is counted as graph memory below.
                        torch.accelerator.empty_cache()
                    self.kv_connector.reset_capture_state()

            # Warmup activations stay cached on the capture streams, which
            # nothing allocates from after capture; release them.
            torch.accelerator.empty_cache()
            end_free_gpu_memory = torch.accelerator.get_memory_info()[0]

        if not profile_only:
            # Lock workspace to prevent resizing during execution. A resize after
            # capture frees the static cuda graph buffer.
            lock_workspace()
            if self.device.type == "cuda" and torch.version.hip is None:
                from vllm.v1.worker.gpu._v1_cpu_fast_ops import get_copy_pylist_i32
                from vllm.v1.worker.gpu._v1_sampler_ops import (
                    preallocate_sampler_workspace,
                )
                from vllm.v1.worker.gpu._v1_sm80_ops import get_ext

                get_copy_pylist_i32()
                get_ext()
                if self.sampler is not None:
                    dev_idx = self.device.index if self.device.index is not None else 0
                    preallocate_sampler_workspace(
                        dev_idx,
                        self.max_num_reqs,
                        self.model_config.get_vocab_size(),
                    )
                if os.environ.get("VLLM_MEGA_DECODE_GRAPH", "1") != "0":
                    self._capture_mega_decode_graphs()

        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        cuda_graph_size = start_free_gpu_memory - end_free_gpu_memory
        # This usually takes 5~20 seconds.
        logger.info(
            "Graph capturing finished in %.0f secs, took %.2f GiB",
            elapsed_time,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size

    def _sync_static_mirrors(self) -> None:
        rs = self.req_states
        if self._static_prefill_len is not None and rs._static_prefill_dirty:
            self._static_prefill_len.copy_(rs.prefill_len.gpu, non_blocking=True)
            rs._static_prefill_dirty = False
        if self._static_temperature is not None and self.sampler is not None:
            ss = self.sampler.sampling_states
            if ss.epoch != self._static_sampling_epoch:
                smask = ss._static_dirty_mask
                if smask & 1:
                    self._static_temperature.copy_(
                        ss.temperature.gpu, non_blocking=True
                    )
                if smask & 2:
                    assert self._static_top_p is not None
                    self._static_top_p.copy_(ss.top_p.gpu, non_blocking=True)
                if smask & 4:
                    assert self._static_top_k is not None
                    self._static_top_k.copy_(ss.top_k.gpu, non_blocking=True)
                if smask & 16:
                    assert self._static_seeds is not None
                    self._static_seeds.copy_(ss.seeds.gpu, non_blocking=True)
                ss._static_dirty_mask = 0
                self._static_sampling_epoch = ss.epoch

    def _capture_mega_decode_graphs(self) -> None:
        """Capture startup end-to-end decode CUDA graphs fusing
        prepare_decode_slim -> 42L model -> compute_sample_logits -> sampler ->
        post_update_sm80 into one single cudaGraphLaunch with full intra-graph
        Hopper PDL and zero runtime capture stalls."""
        self._mega_graphs.clear()
        if self._cross_decoder_mod is not None:
            self._cross_decoder_mod._full_replay_entries.clear()
            self._cross_decoder_mod._full_armed_b_pad = 0
            self._cross_decoder_mod._last_full_output = None
            self._cross_decoder_mod = None
        if not (
            self.device.type == "cuda"
            and torch.version.hip is None
            and self.is_first_pp_rank
            and self.is_last_pp_rank
            and not self.is_pooling_model
            and self.speculator is None
            and self.pcp_manager is None
            and not self.use_aux_hidden_state_outputs
            and self.lora_config is None
            and self.dcp_size == 1
            and self.dp_size == 1
            and self.decode_query_len == 1
            and self.sampler is not None
            and self.kv_connector is NO_OP_KV_CONNECTOR
            and getattr(self, "_can_skip_fullgraph_attn_metadata", False)
            and self.cudagraph_manager is not None
            and self.cudagraph_manager.cudagraph_mode.decode_mode() == CUDAGraphMode.FULL
            and self.cudagraph_manager.pool is not None
            and self.ubatch_runner is None
            and self.aux_output_connector is None
            and self.model_config.rswa_window is None
            and not self.sampler.return_sampling_mask
            and not self.sampler.use_fp64_gumbel
            and not envs.VLLM_BATCH_INVARIANT
            and self.vocab_size <= 262144
            and self.block_tables.num_kv_cache_groups > 0
            and self.block_tables.cp_size == 1
            and self.req_states.last_sampled_tokens.dtype == torch.int64
            and self.req_states.last_sampled_tokens.stride(0) == 1
            and self.input_buffers.positions.ndim == 1
            and self.input_buffers.positions.dtype == torch.int64
        ):
            return

        from vllm.compilation.cudagraph_pool import capture_pool
        from vllm.distributed.parallel_state import graph_capture
        from vllm.v1.worker.gpu._v1_sampler_ops import get_sampler_ext
        from vllm.v1.worker.gpu._v1_sm80_ops import get_ext
        from vllm.v1.worker.gpu.block_table import PAD_SLOT_ID
        from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture

        ext_sm80 = get_ext()
        ext_samp = get_sampler_ext()
        if ext_sm80 is None or ext_samp is None:
            return

        mega_sizes = sorted(
            {
                d.num_tokens
                for d in self.cudagraph_manager.graphs
                if d.cg_mode == CUDAGraphMode.FULL
                and d.num_active_loras == 0
                and d.num_ubatches == 1
                and d.uniform_token_count == 1
                and d.num_reqs == d.num_tokens
                and 1 <= d.num_tokens <= 16
            },
            reverse=True,
        )
        if not mega_sizes:
            return

        max_b = mega_sizes[0]
        if max_b > self.max_num_reqs:
            return

        self._mega_sampled_out = torch.zeros(
            (max_b, 1), dtype=torch.int64, device=self.device
        )
        self._mega_sampled_views = {
            b: self._mega_sampled_out[:b] for b in range(1, max_b + 1)
        }
        self._mega_host_ring = torch.empty(
            (16, max_b, 1), dtype=torch.int64, device="cpu", pin_memory=True
        )
        ring_np = self._mega_host_ring.numpy()
        self._mega_host_ring_views = tuple(
            {b: ring_np[s, :b] for b in range(1, max_b + 1)} for s in range(16)
        )
        self._mega_ring_cursor = torch.zeros(1, dtype=torch.int32, device=self.device)
        self._mega_ring_idx = 0
        self._mega_ones = torch.ones(max_b, dtype=torch.int32, device=self.device)
        self._mega_zeros = torch.zeros(max_b, dtype=torch.int32, device=self.device)
        self._static_prefill_len = torch.zeros(
            self.max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._static_temperature = torch.ones(
            self.max_num_reqs, dtype=torch.float32, device=self.device
        )
        self._static_top_k = torch.full(
            (self.max_num_reqs,), 64, dtype=torch.int32, device=self.device
        )
        self._static_top_p = torch.full(
            (self.max_num_reqs,), 0.95, dtype=torch.float32, device=self.device
        )
        self._static_seeds = torch.zeros(
            self.max_num_reqs, dtype=torch.int64, device=self.device
        )
        self._static_sampling_epoch = -1
        self.req_states._static_prefill_dirty = True
        self.sampler.sampling_states._static_dirty_mask = 0x1F

        ib = self.input_buffers
        bt = self.block_tables
        rs = self.req_states
        dummy_idx = torch.arange(max_b, dtype=torch.int64, device=self.device)
        bt._static_num_blocks.fill_(1)
        captured_keys: list[tuple[int, int]] = []
        use_zero_copy_ring = hasattr(ext_sm80, "post_update_sm80_mega")
        use_fused_mega_sampler = (
            use_zero_copy_ring
            and os.environ.get("VLLM_MEGA_FUSED_SAMPLER", "1") != "0"
            and hasattr(ext_samp, "fast_topk_topp_gumbel_sample_mega")
            and hasattr(ext_samp, "fast_greedy_argmax_mega")
        )

        t0 = time.perf_counter()
        with graph_capture(self.device, self.cudagraph_manager.capture_stream) as ctx:
            cap_stream = ctx.stream
            for b_pad in mega_sizes:
                attn_metadata, slot_mappings = prepare_inputs_to_capture(
                    b_pad,
                    b_pad,
                    self.model_state,
                    ib,
                    bt,
                    self.attn_groups,
                    self.kv_cache_config,
                    full_cudagraph=True,
                    max_query_len=1,
                    pcp_manager=None,
                )
                model_inputs = {
                    "input_ids": ib.input_ids[:b_pad],
                    "positions": ib.positions[:b_pad],
                    "intermediate_tensors": None,
                    **self.model_state.prepare_dummy_inputs(b_pad, b_pad),
                }
                ib.is_padding.fill_(True)
                is_padding = ib.is_padding[:b_pad]
                idx_map_b = ib.idx_mapping[:b_pad]
                idx_map_i32_b = ib.idx_mapping_i32[:b_pad]
                pos_b = ib.positions[:b_pad]
                qsl_b = ib.cu_num_logits_arange[: b_pad + 1]
                out_b = self._mega_sampled_out[:b_pad]

                for mode in (2, 1):
                    idx_map_b.copy_(dummy_idx[:b_pad])
                    rs.num_computed_tokens.gpu[:b_pad].zero_()
                    rs.total_len.gpu[:b_pad].zero_()
                    rs.last_sampled_tokens[:b_pad].zero_()

                    def _run_step() -> torch.Tensor:
                        ext_sm80.prepare_decode_slim(
                            ib.input_ids,
                            ib.positions,
                            ib.seq_lens,
                            ib.idx_mapping_i32,
                            idx_map_b,
                            rs.num_computed_tokens.gpu,
                            rs.last_sampled_tokens,
                            self._static_prefill_len,
                            bt.block_table_ptrs,
                            bt.input_block_table_ptrs,
                            bt.block_table_strides,
                            bt.input_block_table_strides,
                            bt._static_num_blocks,
                            bt.sliding_window_reach,
                            bt.block_sizes_tensor,
                            bt.slot_mapping_enabled,
                            bt.slot_mappings,
                            b_pad,
                            1,
                            0,
                            1,
                        )
                        with set_forward_context(
                            attn_metadata,
                            self.vllm_config,
                            num_tokens=b_pad,
                            cudagraph_runtime_mode=CUDAGraphMode.NONE,
                            num_tokens_across_dp=None,
                            slot_mapping=slot_mappings,
                            batch_descriptor=None,
                            is_padding=is_padding,
                        ):
                            hs = self.model(**model_inputs)
                        logits = self.model_state.compute_sample_logits(hs)
                        if mode == 2:
                            if (
                                use_fused_mega_sampler
                                and logits.dtype == torch.bfloat16
                            ):
                                ext_samp.fast_topk_topp_gumbel_sample_mega(
                                    logits,
                                    idx_map_i32_b,
                                    self._static_temperature,
                                    self._static_top_k,
                                    self._static_top_p,
                                    self._static_seeds,
                                    pos_b,
                                    64,
                                    0,
                                    out_b,
                                    rs.num_computed_tokens.gpu,
                                    rs.last_sampled_tokens,
                                    rs.all_token_ids.gpu,
                                    rs.total_len.gpu,
                                    self._mega_host_ring,
                                    self._mega_ring_cursor,
                                )
                                return logits
                            ext_samp.fast_topk_topp_gumbel_sample(
                                logits,
                                idx_map_i32_b,
                                self._static_temperature,
                                self._static_top_k,
                                self._static_top_p,
                                self._static_seeds,
                                pos_b,
                                64,
                                0,
                                out_b,
                            )
                        else:
                            if use_fused_mega_sampler:
                                ext_samp.fast_greedy_argmax_mega(
                                    logits,
                                    idx_map_i32_b,
                                    out_b,
                                    rs.num_computed_tokens.gpu,
                                    rs.last_sampled_tokens,
                                    rs.all_token_ids.gpu,
                                    rs.total_len.gpu,
                                    self._mega_host_ring,
                                    self._mega_ring_cursor,
                                )
                                return logits
                            ext_samp.fast_greedy_argmax(logits, out_b)
                        if use_zero_copy_ring:
                            ext_sm80.post_update_sm80_mega(
                                idx_map_b,
                                rs.num_computed_tokens.gpu,
                                rs.last_sampled_tokens,
                                out_b,
                                rs.all_token_ids.gpu,
                                rs.total_len.gpu,
                                self._mega_host_ring,
                                self._mega_ring_cursor,
                            )
                        else:
                            ext_sm80.post_update_sm80(
                                idx_map_b,
                                rs.num_computed_tokens.gpu,
                                rs.last_sampled_tokens,
                                out_b,
                                None,
                                qsl_b,
                                rs.all_token_ids.gpu,
                                rs.total_len.gpu,
                            )
                        return logits

                    # Warmup once on capture stream.
                    warm_logits = _run_step()
                    if mode == 2 and warm_logits.dtype != torch.bfloat16:
                        continue
                    del warm_logits

                    # Reset mutable dummy slots before capture.
                    idx_map_b.copy_(dummy_idx[:b_pad])
                    rs.num_computed_tokens.gpu[:b_pad].zero_()
                    rs.total_len.gpu[:b_pad].zero_()
                    rs.last_sampled_tokens[:b_pad].zero_()

                    g = torch.cuda.CUDAGraph()
                    get_offloader().sync_prev_onload()
                    with (
                        capture_pool(
                            self.cudagraph_manager.pool, self.vllm_config
                        ) as pool,
                        torch.cuda.graph(g, pool, stream=cap_stream),
                    ):
                        _run_step()
                        get_offloader().join_after_forward()
                    self._mega_graphs[(b_pad, mode)] = g
                    captured_keys.append((b_pad, mode))

        # Restore all dummy state cleanly before real serving begins.
        torch.accelerator.synchronize()
        self._mega_ring_cursor.zero_()
        self._mega_ring_idx = 0
        rs.num_computed_tokens.gpu[:max_b].zero_()
        rs.total_len.gpu[:max_b].zero_()
        rs.last_sampled_tokens[:max_b].zero_()
        rs.all_token_ids.gpu[:max_b, :8].zero_()
        ib.idx_mapping.zero_()
        ib.idx_mapping_i32.zero_()
        ib.input_ids[:max_b].zero_()
        ib.positions[:max_b].zero_()
        ib.seq_lens[:max_b].zero_()
        ib._last_is_padding_state = None
        ib._last_idx_mapping_bytes = None
        ib._last_idx_mapping_np = None
        ib._last_idx_mapping_padded = 0
        ib._last_uniform_q_start_key = None
        bt.num_blocks.np.fill(0)
        bt.num_blocks.copy_to_uva()
        bt._static_num_blocks.zero_()
        bt._num_blocks_dirty = False
        bt._use_static_num_blocks = bool(captured_keys)
        bt.slot_mappings.fill_(PAD_SLOT_ID)
        bt._last_bt_sig = None
        bt._last_slim_sig = None
        bt._bt_needs_full_gather = True
        self._sync_static_mirrors()
        self._invalidate_steady_state()
        logger.info(
            "Captured %d unified end-to-end Mega-Decode CUDA graphs (sizes=%s) in %.2f s",
            len(captured_keys),
            sorted({k[0] for k in captured_keys}),
            time.perf_counter() - t0,
        )
        self._cached_sampler_ext = ext_samp
        from vllm.v1.worker.gpu.model_states.interface import (
            ModelState as _BaseModelState,
        )
        self._noop_postprocess_state = (
            type(self.model_state).postprocess_state
            is _BaseModelState.postprocess_state
        )
        self._capture_cross_decoder_full_graphs(mega_sizes)

    def _capture_cross_decoder_full_graphs(self, sizes: list[int]) -> None:
        """Capture single FULL CUDA graphs for the KV-sharing cross_decoder
        sub-module across fast-prefill reduced batch sizes (e.g. [1..16])."""
        self._cross_decoder_mod = None
        if (
            os.environ.get("VLLM_CROSS_DECODER_FULL_GRAPH", "1") == "0"
            or self.fast_prefill is None
            or not sizes
        ):
            return
        cd_mods = [
            m
            for m in self.model.modules()
            if getattr(m, "_cross_decoder_full_graph", False)
            and getattr(m, "aot_compiled_fn", None) is not None
        ]
        if len(cd_mods) != 1:
            return
        cd = cd_mods[0]
        cap_args_map = getattr(cd, "_pw_capture_args", None)
        if not cap_args_map:
            return

        import vllm.compilation.cuda_graph as _cg_mod
        from vllm.compilation.cudagraph_pool import capture_pool
        from vllm.distributed.parallel_state import graph_capture
        from vllm.utils.torch_utils import weak_ref_tensors
        from vllm.v1.worker.gpu.cudagraph_utils import prepare_inputs_to_capture

        ib = self.input_buffers
        bt = self.block_tables
        cross_qsl = getattr(ib, "cross_query_start_loc", None)
        if cross_qsl is None:
            return

        cd._full_replay_entries.clear()
        cd._full_armed_b_pad = 0
        cd._last_full_output = None
        t0 = time.perf_counter()
        orig_qsl_gpu = ib.query_start_loc
        captured_sizes: list[int] = []
        try:
            ib.query_start_loc = cross_qsl
            with graph_capture(self.device, self.cudagraph_manager.capture_stream) as ctx:
                cap_stream = ctx.stream
                for b_pad in sorted(sizes, reverse=True):
                    args_b = cap_args_map.get(b_pad)
                    if args_b is None:
                        continue
                    attn_metadata, slot_mappings = prepare_inputs_to_capture(
                        b_pad,
                        b_pad,
                        self.model_state,
                        ib,
                        bt,
                        self.attn_groups,
                        self.kv_cache_config,
                        full_cudagraph=True,
                        max_query_len=1,
                        pcp_manager=None,
                    )
                    ib.seq_lens[:b_pad].fill_(1)
                    cross_qsl[: b_pad + 1].copy_(ib.cu_num_logits_arange[: b_pad + 1])

                    def _run_cd() -> Any:
                        with set_forward_context(
                            attn_metadata,
                            self.vllm_config,
                            num_tokens=b_pad,
                            cudagraph_runtime_mode=CUDAGraphMode.NONE,
                            num_tokens_across_dp=None,
                            slot_mapping=slot_mappings,
                            batch_descriptor=None,
                            is_padding=ib.is_padding[:b_pad],
                        ):
                            return cd.aot_compiled_fn(cd, *args_b)

                    warm_out = _run_cd()
                    del warm_out

                    g = torch.cuda.CUDAGraph()
                    with (
                        capture_pool(
                            self.cudagraph_manager.pool, self.vllm_config
                        ) as pool,
                        torch.cuda.graph(g, pool, stream=cap_stream),
                    ):
                        out_g = _run_cd()
                    out_ref = weak_ref_tensors(out_g)
                    sigs = tuple(
                        None
                        if x is None
                        else (x.data_ptr(), x.shape, x.stride(), x.dtype)
                        for x in args_b
                    )
                    cd._full_replay_entries[b_pad] = (g, out_ref, sigs)
                    captured_sizes.append(b_pad)
        finally:
            ib.query_start_loc = orig_qsl_gpu
            cap_args_map.clear()

        torch.accelerator.synchronize()
        ib.seq_lens.zero_()
        if captured_sizes:
            cd._full_clear_gen = _cg_mod._CUDAGRAPH_CLEAR_GEN
            self._cross_decoder_mod = cd
            logger.info(
                "Captured %d FULL cross_decoder fast-prefill CUDA graphs (sizes=%s) in %.2f s",
                len(captured_sizes),
                sorted(captured_sizes),
                time.perf_counter() - t0,
            )

    def _invalidate_steady_state(self) -> None:
        self._steady_num_tokens_map = None
        self._steady_batch_res = None
        self._steady_upd_req_ids = None
        self._steady_upd_indices = None
        self._steady_prep_brs = None
        self._steady_prep_batch = None
        block_tables = getattr(self, "block_tables", None)
        if block_tables is not None:
            block_tables._last_bt_sig = None
            block_tables._last_slim_sig = None
            block_tables._bt_needs_full_gather = True

    def _remove_request(self, req_id: str) -> bool:
        # Call model_state.remove_request *before* req_states.remove_request
        # so the model_state can still look up the slot index.
        self._active_penalty_reqs.discard(req_id)
        self.model_state.remove_request(req_id)
        self.draft_tokens_handler.discard(req_id)
        req_idx = self.req_states.remove_request(req_id)
        if req_idx is None:
            return False
        self._invalidate_steady_state()
        if self.pooling_runner is not None:
            self.pooling_runner.remove_request(req_idx)
        if self.pp_handler is not None:
            self.pp_handler.on_req_idx_freed(req_idx)
        if self.encoder_cache is not None:
            self.encoder_cache.remove_request(req_id)
        if self.prompt_logprobs_worker is not None:
            self.prompt_logprobs_worker.remove_request(req_id)
        self.lora_state.remove_request(req_id)
        return True

    def finish_requests(self, scheduler_output: SchedulerOutput) -> None:
        finished_req_ids = scheduler_output.finished_req_ids
        preempted_req_ids = scheduler_output.preempted_req_ids
        if not finished_req_ids and not preempted_req_ids and self.pooling_runner is None:
            return
        if self.pooling_runner is not None:
            # Preempted docs keep their query-use reservation until rescheduled.
            self.pooling_runner.on_requests_finished(finished_req_ids)
        if self.speculator is not None and finished_req_ids:
            self.speculator.on_requests_finished(finished_req_ids)
        if preempted_req_ids:
            finished_req_ids = finished_req_ids.union(preempted_req_ids)
        # Sorted so every TP rank frees request slots in the same order.
        # Features like batch-sharded sampling derive rank request ownership
        # from the slot index.
        for req_id in sorted(finished_req_ids):
            self._remove_request(req_id)

    def free_states(self, scheduler_output: SchedulerOutput) -> None:
        if self.encoder_cache is not None:
            for mm_hash in scheduler_output.free_encoder_mm_hashes:
                self.encoder_cache.free_encoder_cache(mm_hash)

    def update_pp_decode_requests(self):
        # For non-last PP ranks, update decode requests with sampler output from
        # the prior step in which they were scheduled (pp_size steps ago).
        if self.pp_handler is not None:
            outputs = self.pp_handler.get_prev_sampled_outputs()
            if outputs is not None:
                self.postprocess_sampled(**outputs)

    def add_requests(self, scheduler_output: SchedulerOutput) -> None:
        if not scheduler_output.scheduled_new_reqs:
            return
        self._invalidate_steady_state()
        self._steady_has_prefill_pending = True
        for new_req_data in scheduler_output.scheduled_new_reqs:
            assert new_req_data.prefill_token_ids is not None
            req_id = new_req_data.req_id

            # Streaming input update: request already exists from a prior
            # chunk. Remove old state so it can be cleanly re-added below
            # with the updated prompt_token_ids and mm_features.
            self._remove_request(req_id)

            prompt_len = new_req_data.prompt_len
            sampling_params = new_req_data.sampling_params
            self.req_states.add_request(
                req_id=req_id,
                prompt_len=prompt_len,
                all_token_ids=new_req_data.prefill_token_ids,
                num_computed_tokens=new_req_data.num_computed_tokens,
                max_tokens=sampling_params.max_tokens if sampling_params else 1,  # type: ignore[arg-type]
            )
            req_index = self.req_states.req_id_to_index[req_id]
            if self.adaptive_verification is not None:
                self.adaptive_verification.add_request(req_index)
            if self.speculator is not None:
                self.speculator.add_request(req_index)

            if self.pooling_runner is not None:
                assert new_req_data.pooling_params is not None
                self.pooling_runner.add_request(
                    req_id,
                    req_index,
                    new_req_data.pooling_params,
                    new_req_data.prompt_token_ids,
                )

            if self.encoder_cache is not None:
                self.encoder_cache.add_request(req_id, new_req_data.mm_features)

            self.model_state.add_request(req_index, new_req_data)
            self.block_tables.append_block_ids(
                req_index, new_req_data.block_ids, overwrite=True
            )
            self.lora_state.add_request(req_id, req_index, new_req_data.lora_request)

            if self.is_last_pp_rank and new_req_data.sampling_params is not None:
                assert self.sampler is not None
                sp = new_req_data.sampling_params
                self.sampler.add_request(req_index, sp)
                if (
                    sp.repetition_penalty != 1.0
                    or sp.frequency_penalty != 0.0
                    or sp.presence_penalty != 0.0
                ):
                    self._active_penalty_reqs.add(req_id)
                assert self.prompt_logprobs_worker is not None
                self.prompt_logprobs_worker.add_request(
                    req_id, req_index, sp
                )

        if scheduler_output.scheduled_new_reqs:
            self.req_states.apply_staged_writes()
            self.model_state.apply_staged_writes()
            if self.sampler is not None:
                self.sampler.apply_staged_writes()
            self._sync_static_mirrors()

    @staticmethod
    def _is_steady_batch_step(scheduler_output: SchedulerOutput) -> bool:
        return not (
            scheduler_output.scheduled_new_reqs
            or scheduler_output.finished_req_ids
            or scheduler_output.preempted_req_ids
            or scheduler_output.scheduled_cached_reqs.resumed_req_ids
        )

    def update_requests(self, scheduler_output: SchedulerOutput) -> None:
        # Add new blocks and update num_computed_tokens for the existing requests.
        reqs = scheduler_output.scheduled_cached_reqs
        num_computed_tokens_np = self.req_states.num_computed_tokens_np
        upd_req_ids = reqs.req_ids
        is_steady = bool(upd_req_ids) and self._is_steady_batch_step(scheduler_output)
        if upd_req_ids:
            if is_steady and getattr(self, "_steady_upd_req_ids", None) == upd_req_ids:
                upd_indices = self._steady_upd_indices
                self._steady_last_upd_req_ids = upd_req_ids
            else:
                self._steady_last_upd_req_ids = None
                req_id_to_index = self.req_states.req_id_to_index
                upd_indices = [req_id_to_index[req_id] for req_id in upd_req_ids]
                if is_steady:
                    self._steady_upd_req_ids = list(upd_req_ids)
                    self._steady_upd_indices = upd_indices
                else:
                    self._steady_upd_req_ids = None
                    self._steady_upd_indices = None
                self._steady_has_prefill_pending = True
                self._steady_batch_res = None

            append_blocks = self.block_tables.append_block_ids
            for req_index, num_computed_tokens, req_new_block_ids in zip(
                upd_indices, reqs.num_computed_tokens, reqs.new_block_ids
            ):
                num_computed_tokens_np[req_index] = num_computed_tokens
                if req_new_block_ids is not None:
                    append_blocks(req_index, req_new_block_ids, overwrite=False)
        elif not self._is_steady_batch_step(scheduler_output):
            self._invalidate_steady_state()
            self._steady_has_prefill_pending = True

        # Update CPU num_computed_prefill_tokens.
        if getattr(self, "_steady_has_prefill_pending", True):
            np.minimum(
                num_computed_tokens_np,
                self.req_states.prefill_len.np,
                out=self.req_states.num_computed_prefill_tokens,
            )

        # Zero GPU memory for freshly allocated cache blocks to prevent
        # stale NaN/data from corrupting attention or SSM computation.
        if scheduler_output.new_block_ids_to_zero:
            assert self.kv_block_zeroer is not None
            self.kv_block_zeroer.zero_block_ids(scheduler_output.new_block_ids_to_zero)

        # Apply copy-on-write block copies for partial prefix-cache hits, after
        # zeroing new blocks and before the forward pass reads them.
        if scheduler_output.kv_cache_block_copies:
            copy_kv_cache_blocks_inplace(
                self.kv_caches,
                self.kv_cache_config.num_blocks,
                scheduler_output.kv_cache_block_copies,
            )

    def gather_batch_req_state(
        self,
        scheduler_output: SchedulerOutput,
        dummy_run: bool,
        _max_query_len: int | None = None,
    ) -> tuple["BatchReqState | None", int | None]:
        """Gather CPU request state for the scheduled batch, in batch order.
        Returns (batch_state, uniform_decode_token_count)
        """
        num_tokens_per_req = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_tokens_per_req)
        num_toks = scheduler_output.total_num_scheduled_tokens
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        if (
            not dummy_run
            and num_toks == num_reqs
            and not draft_tokens
            and (cached_res := getattr(self, "_steady_batch_res", None)) is not None
            and (
                scheduler_output.scheduled_cached_reqs.req_ids
                is getattr(self, "_steady_last_upd_req_ids", None)
                or self._is_steady_batch_step(scheduler_output)
            )
            and (
                scheduler_output.scheduled_cached_reqs.req_ids
                is getattr(self, "_steady_last_upd_req_ids", None)
                or (
                    len(num_tokens_per_req) == len(cached_res[0].req_ids)
                    and all(
                        a == b
                        for a, b in zip(num_tokens_per_req, cached_res[0].req_ids)
                    )
                )
            )
            and num_tokens_per_req == self._steady_num_tokens_map
        ):
            return cached_res

        max_query_len = (
            _max_query_len
            if _max_query_len is not None
            else max(num_tokens_per_req.values())
        )

        if dummy_run:
            # Dummy batches are uniform by construction.
            return None, get_uniform_decode_token_count(
                num_reqs, num_toks, max_query_len, decode_graph_eligible=True
            )

        # batch_idx -> req_id
        req_ids = sort_batch_req_ids(
            num_tokens_per_req, draft_tokens, self.decode_query_len
        )

        numtoks_iter = map(num_tokens_per_req.__getitem__, req_ids)
        num_scheduled_tokens = np.fromiter(numtoks_iter, dtype=np.int32, count=num_reqs)

        idx_mapping_iter = map(self.req_states.req_id_to_index.__getitem__, req_ids)
        idx_mapping_np = np.fromiter(idx_mapping_iter, dtype=np.intp, count=num_reqs)
        prefill_len_np = self.req_states.prefill_len.np[idx_mapping_np]
        num_computed_prefill_tokens_np = self.req_states.num_computed_prefill_tokens[
            idx_mapping_np
        ]
        is_prefilling_np = num_computed_prefill_tokens_np < prefill_len_np
        has_prefill = bool(is_prefilling_np.any())
        max_seq_len_np = None
        if self.use_pp and has_prefill:
            # consumed by the PP `compute_need_sampled_mask` for batches with prefill.
            max_seq_len_np = self.req_states.max_seq_len[idx_mapping_np]

        num_draft_tokens_np = None
        if draft_tokens:
            num_drafts_iter = (len(draft_tokens.get(req_id, ())) for req_id in req_ids)
            num_draft_tokens_np = np.fromiter(
                num_drafts_iter, dtype=np.int32, count=num_reqs
            )
            if self.adaptive_verification is not None:
                num_toks = self.adaptive_verification.get_num_tokens(
                    num_tokens_per_req, draft_tokens
                )

        prefill_runs_as_decode_np = None
        decode_graph_eligible = not has_prefill
        if has_prefill and self.pcp_manager is None:
            # One new prompt token over existing context (possibly padded with
            # placeholder drafts) runs as a decode. PCP partitions prefill rows.
            num_new_tokens = num_scheduled_tokens
            if num_draft_tokens_np is not None:
                num_new_tokens = num_new_tokens - num_draft_tokens_np
            one_token_ext = (num_new_tokens == 1) & (num_computed_prefill_tokens_np > 0)
            prefill_runs_as_decode_np = is_prefilling_np & one_token_ext
            decode_graph_eligible = bool(
                (prefill_runs_as_decode_np | ~is_prefilling_np).all()
            )

        batch_state = BatchReqState(
            req_ids=req_ids,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_toks,
            num_draft_tokens_np=num_draft_tokens_np,
            idx_mapping_np=idx_mapping_np,
            prefill_len_np=prefill_len_np,
            num_computed_prefill_tokens_np=num_computed_prefill_tokens_np,
            is_prefilling_np=is_prefilling_np,
            has_prefill=has_prefill,
            prefill_runs_as_decode_np=prefill_runs_as_decode_np,
            decode_graph_eligible=decode_graph_eligible,
            max_seq_len_np=max_seq_len_np,
        )
        uniform_tok_count = get_uniform_decode_token_count(
            num_reqs, num_toks, max_query_len, decode_graph_eligible
        )
        if has_prefill:
            self._steady_has_prefill_pending = True
        elif num_reqs == len(self.req_states.req_id_to_index):
            self._steady_has_prefill_pending = False
        if (
            not has_prefill
            and not draft_tokens
            and uniform_tok_count == 1
            and self.decode_query_len == 1
            and not self.use_pp
        ):
            self._steady_num_tokens_map = dict(num_tokens_per_req)
            self._steady_batch_res = (batch_state, uniform_tok_count)
        else:
            self._steady_num_tokens_map = None
            self._steady_batch_res = None
        return batch_state, uniform_tok_count

    def prepare_inputs(
        self,
        scheduler_output: SchedulerOutput,
        batch_req_state: "BatchReqState",
        batch_desc: BatchExecutionDescriptor,
        num_active_loras: int,
    ) -> InputBatch:
        self._precomputed_attn = None
        self._last_step_used_prefill_fast = False
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        assert num_tokens > 0
        ib = self.input_buffers
        num_reqs_padded = batch_desc.num_reqs or len(batch_req_state.req_ids)
        if (
            batch_req_state is self._steady_prep_brs
            and num_tokens_after_padding == self._steady_prep_toks_padded
            and num_reqs_padded == self._steady_prep_reqs_padded
            and num_active_loras == 0
            and not scheduler_output.scheduled_spec_decode_tokens
        ):
            cached_batch = self._steady_prep_batch
            if (
                cached_batch is not None
                and cached_batch.has_structured_output_reqs
                == scheduler_output.has_structured_output_requests
                and ib._last_idx_mapping_bytes == cached_batch.idx_mapping_bytes
                and ib._last_uniform_q_start_key
                == (cached_batch.num_reqs, num_reqs_padded)
            ):
                if _get_moe_skip_padding():
                    pad_state = (num_tokens, num_tokens_after_padding)
                    if ib._last_is_padding_state != pad_state:
                        is_pad = cached_batch.is_padding
                        is_pad[:num_tokens].fill_(False)
                        if num_tokens < num_tokens_after_padding:
                            is_pad[num_tokens:].fill_(True)
                        ib._last_is_padding_state = pad_state
                n_reqs = cached_batch.num_reqs
                precomp = self.block_tables.prepare_decode_fast(
                    ib.input_ids,
                    ib.positions,
                    ib.seq_lens,
                    ib.idx_mapping_i32,
                    cached_batch.idx_mapping,
                    self.req_states.num_computed_tokens.gpu,
                    self.req_states.last_sampled_tokens,
                    self.req_states.prefill_len.gpu,
                    n_reqs,
                    num_reqs_padded,
                    num_tokens_after_padding,
                    idx_mapping_bytes=cached_batch.idx_mapping_bytes,
                )
                assert precomp is not None
                self._precomputed_attn = precomp
                nct_src = self.req_states.num_computed_tokens_np
                nct_dst = cached_batch.num_computed_tokens_np
                if self._steady_prep_idx_is_identity:
                    np.copyto(nct_dst, nct_src[:n_reqs])
                else:
                    np.take(nct_src, batch_req_state.idx_mapping_np, out=nct_dst)
                seq_ub_np = cached_batch.seq_lens_cpu_upper_bound_np
                np.add(nct_dst, 1, out=seq_ub_np[:n_reqs])
                if n_reqs < num_reqs_padded:
                    seq_ub_np[n_reqs:].fill(0)
                return cached_batch

        if self._ib_has_view_cache:
            is_padding, input_ids_view, positions_view = ib.get_tok_views(
                num_tokens_after_padding
            )
        else:
            is_padding = ib.is_padding[:num_tokens_after_padding]
            input_ids_view = ib.input_ids[:num_tokens_after_padding]
            positions_view = ib.positions[:num_tokens_after_padding]
        if _get_moe_skip_padding():
            pad_state = (num_tokens, num_tokens_after_padding)
            if (
                getattr(ib, "_last_is_padding_state", None) != pad_state
                or self.pcp_manager is not None
                or self.speculator is not None
            ):
                is_padding[:num_tokens].fill_(False)
                if num_tokens < num_tokens_after_padding:
                    is_padding[num_tokens:].fill_(True)
                ib._last_is_padding_state = pad_state

        req_ids = batch_req_state.req_ids
        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        num_reqs = len(req_ids)
        has_split_ring = self._ib_has_split_ring
        has_ring = self._ib_has_ring
        if self._ib_has_view_cache:
            (
                idx_mapping_view,
                idx_mapping_i32_view,
                cu_num_logits_arange_view,
                cu_num_logits_arange_np_view,
                expanded_local_pos_view,
            ) = ib.get_req_views(num_reqs)
        else:
            idx_mapping_view = None
            idx_mapping_i32_view = None
            cu_num_logits_arange_view = None
            cu_num_logits_arange_np_view = None
            expanded_local_pos_view = None
        idx_bytes: bytes | None = None
        if has_split_ring:
            idx_mapping = (
                idx_mapping_view
                if idx_mapping_view is not None
                else ib.idx_mapping[:num_reqs]
            )
            if (
                getattr(ib, "_last_idx_mapping_np", None) is not idx_mapping_np
                or getattr(ib, "_last_idx_mapping_padded", 0) != num_reqs_padded
            ):
                idx_bytes = idx_mapping_np.tobytes()
                if (
                    getattr(ib, "_last_idx_mapping_bytes", None) != idx_bytes
                    or getattr(ib, "_last_idx_mapping_padded", 0) != num_reqs_padded
                ):
                    idx_cpu_slot, idx_cpu_np = ib.next_idx_h2d_slot()
                    idx_cpu_np[:num_reqs] = idx_mapping_np
                    if num_reqs < num_reqs_padded:
                        idx_cpu_np[num_reqs:num_reqs_padded] = -1
                        ib.idx_mapping[:num_reqs_padded].copy_(
                            idx_cpu_slot[:num_reqs_padded], non_blocking=True
                        )
                    else:
                        idx_mapping.copy_(idx_cpu_slot[:num_reqs], non_blocking=True)
                    ib._last_idx_mapping_bytes = idx_bytes
                    ib._last_idx_mapping_padded = num_reqs_padded
                ib._last_idx_mapping_np = idx_mapping_np
            else:
                idx_bytes = ib._last_idx_mapping_bytes
            q_start_cpu_slot = None
            q_start_cpu_np = None
        elif has_ring:
            q_start_cpu_slot, idx_cpu_slot = None, None  # cleared below
            ib._last_idx_mapping_np = None
            ib._last_idx_mapping_bytes = None
            idx_cpu_slot, idx_cpu_np, q_start_cpu_slot, q_start_cpu_np = (
                ib.next_h2d_slot()
            )
            idx_cpu_np[:num_reqs] = idx_mapping_np
            idx_mapping = (
                idx_mapping_view
                if idx_mapping_view is not None
                else ib.idx_mapping[:num_reqs]
            )
            idx_mapping.copy_(idx_cpu_slot[:num_reqs], non_blocking=True)
        else:
            ib._last_idx_mapping_np = None
            ib._last_idx_mapping_bytes = None
            idx_mapping = async_tensor_h2d(
                idx_mapping_np, device=self.device, dtype=torch.int64
            )
            q_start_cpu_slot = None
            q_start_cpu_np = np.empty(self.max_num_reqs + 1, dtype=np.int32)

        # Get the number of draft tokens for each request.
        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        num_draft_tokens_per_req = None
        if not draft_tokens and self.model_state.num_new_sampled_tokens_per_step == 1:
            # No draft token scheduled (common case).
            total_num_draft_tokens = 0
            total_num_logits = num_reqs
            if has_ring:
                if cu_num_logits_arange_np_view is not None:
                    cu_num_logits_np = cu_num_logits_arange_np_view
                    cu_num_logits = cu_num_logits_arange_view
                    expanded_local_pos = expanded_local_pos_view
                else:
                    cu_num_logits_np = ib.cu_num_logits_arange_np[: num_reqs + 1]
                    cu_num_logits = ib.cu_num_logits_arange[: num_reqs + 1]
                    expanded_local_pos = ib.expanded_local_pos_zeros[:num_reqs]
            else:
                cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
                cu_num_logits = torch.arange(
                    num_reqs + 1, device=self.device, dtype=torch.int32
                )
                expanded_local_pos = torch.zeros(
                    num_reqs, dtype=torch.int32, device=self.device
                )
            expanded_idx_mapping = idx_mapping
        else:
            num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)
            num_bonus_tokens = self.model_state.num_new_sampled_tokens_per_step
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            num_logits = num_draft_tokens_per_req + num_bonus_tokens
            # combine_sampled_and_draft_tokens places a request's logits rows
            # at [query_end - num_logits, query_end). Fewer query rows than
            # that would silently select the preceding request's hidden states.
            assert (num_scheduled_tokens_np >= num_logits).all()
            cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
            cu_num_logits_np[0] = 0
            np.cumsum(num_logits, out=cu_num_logits_np[1:])
            cu_num_logits = async_tensor_h2d(cu_num_logits_np, device=self.device)

        # The general branch also serves a no-draft batch with k != 1, and
        # compact_batch's budget is only primed when drafts are scheduled.
        adaptive_verification = self.adaptive_verification if draft_tokens else None
        num_scheduled_tokens_upper_bound = num_scheduled_tokens_np
        num_admitted_draft_tokens = None
        if adaptive_verification is not None:
            # num_scheduled_tokens represents the draft budget evenly distributed across
            # all verification requests, `reallocate_drafts` will unevenly assign the
            # draft budget to requests on the GPU side only.
            num_scheduled_tokens_np, cu_num_logits_np = (
                adaptive_verification.compact_batch(
                    num_draft_tokens_per_req,
                    num_scheduled_tokens_np,
                    cu_num_logits_np,
                )
            )

        # Get query_start_loc.
        # num_reqs_padded is None for PIECEWISE graphs (no request padding needed)
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        if (
            not batch_req_state.has_prefill
            and num_tokens == num_reqs
            and num_draft_tokens_per_req is None
            and adaptive_verification is None
            and self.pcp_manager is None
            and self.speculator is None
            and self._ib_has_uniform_qstart
        ):
            q_slot, query_start_loc_np, needs_copy = (
                ib.get_uniform_decode_query_start_loc(num_reqs, num_reqs_padded)
            )
            query_start_loc = ib.query_start_loc
            if needs_copy:
                query_start_loc.copy_(q_slot, non_blocking=True)
            query_start_loc = query_start_loc[: num_reqs_padded + 1]
        else:
            if hasattr(ib, "_last_uniform_q_start_key"):
                ib._last_uniform_q_start_key = None
            if has_split_ring:
                q_start_cpu_slot, q_start_cpu_np = ib.next_qstart_h2d_slot()
            assert q_start_cpu_np is not None
            query_start_loc_np = q_start_cpu_np
            query_start_loc_np[0] = 0
            np.cumsum(
                num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1]
            )
            # Pad for full CUDA graph mode.
            # Some attention backends like FA3 require query_start_loc to be non-decreasing.
            query_start_loc_np[num_reqs + 1 :] = num_tokens
            query_start_loc = ib.query_start_loc
            if q_start_cpu_slot is not None:
                query_start_loc.copy_(q_start_cpu_slot, non_blocking=True)
            else:
                async_tensor_h2d(query_start_loc_np, out=query_start_loc)
            if adaptive_verification is not None:
                (
                    cu_num_logits,
                    query_start_loc,
                    total_num_draft_tokens,
                    num_admitted_draft_tokens,
                ) = adaptive_verification.reallocate_drafts(req_ids, idx_mapping)
                total_num_logits = (
                    num_reqs * num_bonus_tokens + total_num_draft_tokens
                )
            if num_draft_tokens_per_req is not None:
                expanded_idx_mapping, expanded_local_pos = expand_idx_mapping(
                    idx_mapping,
                    total_num_logits,
                    cu_num_logits,
                    self.decode_query_len,
                )
            query_start_loc_np = query_start_loc_np[: num_reqs_padded + 1]
            query_start_loc = query_start_loc[: num_reqs_padded + 1]

        idx_mapping_i32_buf = getattr(ib, "idx_mapping_i32", None)
        logits_indices_arange = getattr(ib, "logits_indices_arange", None)
        used_decode_fast = False
        sample_positions: torch.Tensor | None = None
        fast_prefill = None
        if (
            not batch_req_state.has_prefill
            and num_tokens == num_reqs
            and num_reqs <= 256
            and num_draft_tokens_per_req is None
            and adaptive_verification is None
            and self.model_state.num_new_sampled_tokens_per_step == 1
            and idx_mapping_i32_buf is not None
            and logits_indices_arange is not None
            and total_num_logits <= logits_indices_arange.shape[0]
        ):
            last_sampled = self.req_states.last_sampled_tokens
            pos_buf = ib.positions
            if (
                self.pcp_manager is None
                and last_sampled.dtype == torch.int64
                and last_sampled.stride(0) == 1
                and pos_buf.ndim == 1
                and pos_buf.dtype == torch.int64
                and (
                    precomp := self.block_tables.prepare_decode_fast(
                        ib.input_ids,
                        pos_buf,
                        ib.seq_lens,
                        idx_mapping_i32_buf,
                        idx_mapping,
                        self.req_states.num_computed_tokens.gpu,
                        last_sampled,
                        self.req_states.prefill_len.gpu,
                        num_reqs,
                        num_reqs_padded,
                        num_tokens_after_padding,
                        idx_mapping_bytes=idx_bytes,
                    )
                )
                is not None
            ):
                self._precomputed_attn = precomp
                used_decode_fast = True
            else:
                prepare_decode_inputs_and_logits(
                    ib.input_ids,
                    pos_buf,
                    ib.seq_lens,
                    idx_mapping,
                    idx_mapping_i32_buf,
                    self.req_states.num_computed_tokens.gpu,
                    last_sampled,
                    self.req_states.prefill_len.gpu,
                )
            if self._ib_has_view_cache:
                seq_lens = ib.get_seq_lens_view(num_reqs_padded)
                logits_indices = ib.get_logits_arange_view(total_num_logits)
            else:
                seq_lens = ib.seq_lens[:num_reqs_padded]
                logits_indices = logits_indices_arange[:total_num_logits]
        else:
            logits_indices_out = getattr(self.input_buffers, "logits_indices", None)
            if (
                logits_indices_out is not None
                and total_num_logits > logits_indices_out.shape[0]
            ):
                logits_indices_out = None
            sample_pos_buf = getattr(self.input_buffers, "sample_positions", None)
            if (
                sample_pos_buf is not None
                and total_num_logits > sample_pos_buf.shape[0]
            ):
                sample_pos_buf = None

            has_prompt_logprobs = False
            fp_buf: torch.Tensor | None = None
            fp_padded = 0
            if self.fast_prefill is not None:
                if (
                    batch_req_state.has_prefill
                    and self.prompt_logprobs_worker is not None
                    and (
                        self.prompt_logprobs_worker.in_progress_prompt_logprobs
                        or self.prompt_logprobs_worker.token_id_scores
                    )
                ):
                    is_pref = batch_req_state.is_prefilling_np
                    has_prompt_logprobs = bool(
                        np.any(
                            self.prompt_logprobs_worker.uses_prompt_logprobs[
                                idx_mapping_np
                            ]
                            & is_pref
                        )
                        or any(
                            is_pref[i]
                            and rid in self.prompt_logprobs_worker.token_id_scores
                            for i, rid in enumerate(req_ids)
                        )
                    )
                if (
                    batch_req_state.has_prefill
                    and not has_prompt_logprobs
                    and batch_desc.cg_mode != CUDAGraphMode.FULL
                    and batch_desc.num_ubatches <= 1
                    and num_active_loras == 0
                ):
                    fp_padded = self.fast_prefill.compute_padded_size(
                        num_reqs, total_num_logits, num_active_loras
                    )
                    fp_buf = self.fast_prefill.logits_indices_buf

            used_prefill_fast = False
            last_sampled = self.req_states.last_sampled_tokens
            pos_buf = ib.positions
            if (
                os.environ.get("VLLM_PREFILL_FAST_PREP", "1") != "0"
                and self.pcp_manager is None
                and num_draft_tokens_per_req is None
                and adaptive_verification is None
                and self.model_state.num_new_sampled_tokens_per_step == 1
                and idx_mapping_i32_buf is not None
                and logits_indices_out is not None
                and sample_pos_buf is not None
                and total_num_logits == num_reqs
                and last_sampled.dtype == torch.int64
                and last_sampled.stride(0) == 1
                and pos_buf.ndim == 1
                and pos_buf.dtype == torch.int64
                and (
                    precomp := self.block_tables.prepare_prefill_fast(
                        ib.input_ids,
                        pos_buf,
                        ib.seq_lens,
                        idx_mapping_i32_buf,
                        logits_indices_out,
                        sample_pos_buf,
                        self.req_states.next_prefill_tokens,
                        fp_buf,
                        fp_padded,
                        idx_mapping,
                        query_start_loc,
                        self.req_states.all_token_ids.gpu,
                        self.req_states.prefill_len.gpu,
                        self.req_states.num_computed_tokens.gpu,
                        last_sampled,
                        num_reqs,
                        num_reqs_padded,
                        num_tokens,
                        num_tokens_after_padding,
                        cross_qsl=(
                            ib.cross_query_start_loc
                            if (
                                fp_buf is not None
                                and fp_padded > 0
                                and self._cross_decoder_mod is not None
                            )
                            else None
                        ),
                    )
                )
                is not None
            ):
                self._precomputed_attn = precomp
                seq_lens = ib.seq_lens[:num_reqs_padded]
                logits_indices = logits_indices_out[:total_num_logits]
                sample_positions = sample_pos_buf[:total_num_logits]
                used_prefill_fast = True
                self._last_step_used_prefill_fast = True
            else:
                # Get prefill tokens if any.
                if batch_req_state.has_prefill:
                    prepare_prefill_inputs(
                        self.input_buffers.input_ids,
                        self.req_states.next_prefill_tokens,
                        idx_mapping,
                        query_start_loc,
                        self.req_states.all_token_ids.gpu,
                        self.req_states.prefill_len.gpu,
                        self.req_states.num_computed_tokens.gpu,
                    )

                # Prepare positions and seq_lens.
                prepare_pos_seq_lens(
                    idx_mapping,
                    query_start_loc,
                    self.req_states.num_computed_tokens.gpu,
                    self.input_buffers.positions,
                    self.input_buffers.seq_lens,
                    idx_mapping_i32=idx_mapping_i32_buf,
                )
                seq_lens = self.input_buffers.seq_lens[:num_reqs_padded]

                # Some input token ids are directly read from the last sampled tokens
                # and draft tokens. Also, get the logits indices to sample tokens from.
                logits_indices = combine_sampled_and_draft_tokens(
                    self.input_buffers.input_ids,
                    idx_mapping,
                    self.req_states.last_sampled_tokens,
                    query_start_loc,
                    seq_lens,
                    self.req_states.prefill_len.gpu,
                    self.req_states.draft_tokens,
                    cu_num_logits,
                    total_num_logits,
                    self.model_state.num_new_sampled_tokens_per_step,
                    out=logits_indices_out,
                )

            if self.fast_prefill is not None:
                fast_prefill = self.fast_prefill.prepare(
                    logits_indices,
                    num_reqs,
                    cu_num_logits_np,
                    batch_req_state.has_prefill,
                    batch_desc,
                    num_active_loras=num_active_loras,
                    has_prompt_logprobs=has_prompt_logprobs,
                    cu_num_logits=cu_num_logits if adaptive_verification is None else None,
                    pre_filled_padded=fp_padded if (used_prefill_fast and fp_padded > 0) else None,
                    max_logits_per_req_override=1 if used_prefill_fast else None,
                )

        # CPU upper bound on seq_lens; padded entries left at zero.
        can_cache_steady_prep = (
            used_decode_fast
            and has_split_ring
            and self._ib_has_uniform_qstart
            and self._steady_batch_res is not None
            and batch_req_state is self._steady_batch_res[0]
            and num_active_loras == 0
            and self.pcp_manager is None
            and self.speculator is None
            and not self.use_pp
            and self.model_config.rswa_window is None
            and self.lora_config is None
            and self.dcp_size == 1
            and fast_prefill is None
        )
        if can_cache_steady_prep:
            num_computed_tokens_np = self._steady_prep_nct_np[:num_reqs]
            is_identity = bool(
                (num_reqs == 1 and idx_mapping_np[0] == 0)
                or np.array_equal(
                    idx_mapping_np, np.arange(num_reqs, dtype=idx_mapping_np.dtype)
                )
            )
            if is_identity:
                np.copyto(
                    num_computed_tokens_np,
                    self.req_states.num_computed_tokens_np[:num_reqs],
                )
            else:
                np.take(
                    self.req_states.num_computed_tokens_np,
                    idx_mapping_np,
                    out=num_computed_tokens_np,
                )
        else:
            num_computed_tokens_np = self.req_states.num_computed_tokens_np[
                idx_mapping_np
            ]
        seq_lens_cpu_upper_bound, seq_lens_cpu_upper_bound_np = (
            ib.seq_lens_ub_buffer(num_reqs_padded)
        )
        np.add(
            num_computed_tokens_np,
            num_scheduled_tokens_upper_bound,
            out=seq_lens_cpu_upper_bound_np[:num_reqs],
        )
        if num_reqs < num_reqs_padded:
            seq_lens_cpu_upper_bound_np[num_reqs:].fill(0)

        prompt_lens = None
        if self.model_config.rswa_window is not None:
            # prompt_lens is only used in R-SWA case.
            prompt_lens = self.req_states.prompt_len.gpu[idx_mapping]

        expanded_idx_mapping_i32 = None
        if idx_mapping_i32_buf is not None and expanded_idx_mapping is idx_mapping:
            expanded_idx_mapping_i32 = (
                idx_mapping_i32_view
                if idx_mapping_i32_view is not None
                else idx_mapping_i32_buf[:num_reqs]
            )

        input_batch = InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens_upper_bound,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            num_admitted_draft_tokens=num_admitted_draft_tokens,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=batch_req_state.max_seq_len_np,
            input_ids=input_ids_view,
            positions=positions_view,
            is_padding=is_padding,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=prompt_lens,
            fast_prefill=fast_prefill,
            max_query_len=(
                int(num_scheduled_tokens_upper_bound.max())
                if adaptive_verification is not None
                else None
            ),
            expanded_idx_mapping_i32=expanded_idx_mapping_i32,
            idx_mapping_bytes=idx_bytes,
            seq_lens_cpu_upper_bound_np=seq_lens_cpu_upper_bound_np,
            sample_positions=sample_positions,
        )
        if self.pcp_manager is not None:
            input_batch = self.pcp_manager.partition_batch(input_batch, batch_desc)
        elif can_cache_steady_prep:
            self._steady_prep_brs = batch_req_state
            self._steady_prep_reqs_padded = num_reqs_padded
            self._steady_prep_toks_padded = num_tokens_after_padding
            self._steady_prep_batch = input_batch
            self._steady_prep_idx_is_identity = is_identity
        return input_batch

    def prepare_attn(
        self, input_batch: InputBatch
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        if self._precomputed_attn is not None:
            attn = self._precomputed_attn
            self._precomputed_attn = None
            return attn
        if self.pcp_manager is not None:
            return self.pcp_manager.prepare_attn(input_batch)

        # Block tables: num_kv_cache_groups x [num_reqs_padded, max_num_blocks].
        block_tables = self.block_tables.gather_block_tables(
            input_batch.idx_mapping,
            num_reqs_padded=input_batch.num_reqs_after_padding,
            num_computed_tokens=self.req_states.num_computed_tokens.gpu,
        )
        # Slot mappings: [num_kv_cache_groups, num_tokens_padded].
        # Kernel pads beyond num_tokens with PAD_SLOT_ID.
        slot_mappings = self.block_tables.compute_slot_mappings(
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            num_tokens_padded=input_batch.num_tokens_after_padding,
        )
        return block_tables, slot_mappings

    def prepare_dummy_attn(
        self, input_batch: InputBatch, valid_state_slots: bool = False
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        block_table_provider = self.pcp_manager or self.block_tables
        block_tables = block_table_provider.get_dummy_block_tables(input_batch.num_reqs)
        if valid_state_slots:
            state_slots = torch.arange(
                1, input_batch.num_reqs + 1, dtype=torch.int32, device=self.device
            )
            for block_table in block_tables:
                block_table[:, 0].copy_(state_slots)
        slot_mappings = block_table_provider.get_dummy_slot_mappings(
            input_batch.num_tokens
        )
        return block_tables, slot_mappings

    def sample(
        self,
        hidden_states: torch.Tensor,
        input_batch: InputBatch,
        grammar_output: GrammarOutput | None,
    ) -> tuple[SamplerOutput, torch.Tensor, torch.Tensor]:
        shard_metadata = None
        global_input_batch = input_batch
        cd_mod = self._cross_decoder_mod
        cd_last_out = None
        if cd_mod is not None:
            cd_last_out = cd_mod._last_full_output
            cd_mod._last_full_output = None
        if self.batch_sharder is not None:
            # Shard the inputs along the batch dimension to sample in parallel
            # across TP ranks.
            input_batch, sorted_logits_indices, grammar_output, shard_metadata = (
                self.batch_sharder.shard_sampler_inputs(input_batch, grammar_output)
            )
            # The hidden states must be gathered in rank-owner-sorted order
            # before computing the partial-vocab logits, so that the all-to-all
            # produces full-vocab logits for just the locally-owned requests.
            sample_hidden_states = hidden_states[sorted_logits_indices]
            local_logits = self.model.compute_logits_local(sample_hidden_states)
            logits = all_to_all_vocab_shards(
                local_logits,
                shard_metadata.num_logits_per_rank,
                shard_metadata.num_local_logits,
            )
            logits = logits[:, : self.vocab_size]
        else:
            if (
                not input_batch.has_prefill
                and input_batch.num_draft_tokens == 0
                and self.model_state.num_new_sampled_tokens_per_step == 1
                and input_batch.num_tokens == input_batch.num_reqs
            ):
                sample_hidden_states = hidden_states[: input_batch.num_reqs]
            elif (
                cd_last_out is not None
                and isinstance(cd_last_out, torch.Tensor)
                and input_batch.fast_prefill is not None
                and input_batch.num_draft_tokens == 0
                and self.speculator is None
                and input_batch.fast_prefill.max_logits_per_req == 1
                and input_batch.fast_prefill.num_logits_indices == input_batch.num_reqs
                and cd_last_out.shape[0] >= input_batch.num_reqs
                and cd_last_out.shape[1:] == hidden_states.shape[1:]
                and cd_last_out.dtype == hidden_states.dtype
            ):
                sample_hidden_states = cd_last_out[: input_batch.num_reqs]
            else:
                sample_hidden_states = hidden_states[input_batch.logits_indices]
            logits = self.model_state.compute_sample_logits(sample_hidden_states)

        # A diffusion prefill has no logit rows even when a bitmask row
        # arrived for it.
        if grammar_output is not None and logits.shape[0] > 0:
            # Apply grammar bitmask to the logits in-place.
            assert self.structured_outputs_worker is not None
            self.structured_outputs_worker.apply_grammar_bitmask(
                logits,
                input_batch,
                grammar_output.structured_output_request_ids,
                grammar_output.grammar_bitmask,
            )

        sampler_output: SamplerOutput | None
        if input_batch.num_reqs == 0:
            # This rank owns no requests this step. It contributes an
            # all-padding block to the gather below.
            sampler_output = None
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            assert self.sampler is not None
            sampler_output = self.sampler(logits, input_batch)
        else:
            # Rejection sampling for spec decoding.
            assert self.rejection_sampler is not None
            assert self.speculator is not None
            sampler_output = self.rejection_sampler(
                logits,
                input_batch,
                # Draft logits are needed for probabilistic rejection sampling.
                self.speculator.draft_logits,
            )

        if shard_metadata is not None:
            # Gather the sharded sampler outputs from the TP ranks into a single
            # sampler output.
            assert self.sampler is not None
            sampler_output = gather_sampler_output(
                sampler_output,
                shard_metadata,
                device=self.device,
                global_batch=global_input_batch,
                local_batch=input_batch,
                gather_num_nans=self.sampler.compute_nans,
                logprobs_dims=self.sampler.get_logprobs_dims(
                    global_input_batch.idx_mapping_np
                ),
            )

        assert sampler_output is not None
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

    def postprocess_sampled(
        self,
        idx_mapping: torch.Tensor,  # May include -1 for masked entries
        sampled_tokens: torch.Tensor,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        query_start_loc: torch.Tensor | None = None,
        # Drafts received from the last PP rank (non-last ranks only).
        draft_tokens: torch.Tensor | None = None,
        assume_no_rejected: bool = False,
    ) -> None:
        # Update the number of computed tokens. Only materialize penalty bin counts
        # when at least one active request uses penalties; otherwise pass None so
        # post_update can dispatch to ext.post_update_sm80.
        output_bin_counts = None
        if self.is_last_pp_rank and getattr(self, "_active_penalty_reqs", True):
            assert self.sampler is not None
            output_bin_counts = self.sampler.penalties_state.output_bin_counts
        post_update(
            idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            self.req_states.last_sampled_tokens,
            output_bin_counts,
            sampled_tokens,
            num_sampled,
            num_rejected,
            query_start_loc,
            self.req_states.all_token_ids.gpu,
            self.req_states.total_len.gpu,
            draft_tokens,
            self.req_states.draft_tokens,
            assume_no_rejected=assume_no_rejected,
        )

        self.model_state.postprocess_state(
            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu
        )

    def _merge_ec_connector_no_forward(
        self, scheduler_output: SchedulerOutput, output: ModelRunnerOutput
    ) -> ModelRunnerOutput:
        """Let the EC connector send/recv on a step with no work to run."""
        return ModelRunnerOutput.with_ec_conn_output(
            output,
            self.ec_connector.no_forward(scheduler_output).ec_connector_output,
        )

    @_inference_mode_if_needed
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        is_profile: bool = False,
        context_len: int = 0,
        valid_dummy_state_slots: bool = False,
        randomize_inputs: bool = False,
    ) -> ModelRunnerOutput | IntermediateTensors | None:
        if not dummy_run:
            self.req_states.advance_step()
            self.draft_tokens_handler.begin_step(scheduler_output)
            # Update the request states.
            if self.pp_handler is not None:
                self.update_pp_decode_requests()
            if (
                scheduler_output.finished_req_ids
                or scheduler_output.preempted_req_ids
                or self.pooling_runner is not None
            ):
                self.finish_requests(scheduler_output)
            if (
                self.encoder_cache is not None
                and scheduler_output.free_encoder_mm_hashes
            ):
                self.free_states(scheduler_output)
            if scheduler_output.scheduled_new_reqs:
                self.add_requests(scheduler_output)
            self.update_requests(scheduler_output)
            if self.encoder_cache is not None and scheduler_output.encoder_input_updates:
                # add_requests initializes RoPE positions from CPU metadata first.
                for req_id, updates in scheduler_output.encoder_input_updates.items():
                    self.encoder_cache.update_encoder_inputs(req_id, updates)
            bt = self.block_tables
            if bt._writes_dirty or bt._num_blocks_dirty:
                bt.apply_staged_writes()
            if self.aux_output_connector is not None:
                # Register this step before the GPU forward.
                self.aux_output_connector.begin_step(
                    scheduler_output.aux_output_connector_metadata
                )
            if scheduler_output.total_num_scheduled_tokens == 0:
                # No need to run the model.
                empty_output = self.kv_connector.no_forward(scheduler_output)
                return self._merge_ec_connector_no_forward(
                    scheduler_output, empty_output
                )

        # Get batch descriptor and sync across DP ranks.
        num_scheduled_dict = scheduler_output.num_scheduled_tokens
        num_reqs = len(num_scheduled_dict)
        num_toks = scheduler_output.total_num_scheduled_tokens
        max_query_len: int | None = (
            1
            if (not dummy_run and num_toks == num_reqs)
            else max(num_scheduled_dict.values())
        )
        batch_req_state, uniform_tok_count = self.gather_batch_req_state(
            scheduler_output, dummy_run, _max_query_len=max_query_len
        )
        if batch_req_state is not None:
            num_toks = batch_req_state.num_tokens
            if not batch_req_state.decode_graph_eligible:
                # A query-length bound alone would admit a short prefill.
                max_query_len = None
            if self.pcp_manager is not None:
                num_toks = self.pcp_manager.get_num_tokens_for_dispatch(
                    batch_req_state.num_scheduled_tokens,
                    batch_req_state.is_prefilling_np,
                )

        num_active_loras = 0
        if self.lora_config:
            req_ids = list(scheduler_output.num_scheduled_tokens.keys())
            num_active_loras = get_num_active_loras_for_dispatch(
                self.lora_config, self.lora_state, req_ids, dummy_run
            )

        skip_compiled = False
        if self.is_encoder_decoder and scheduler_output.scheduled_encoder_inputs:
            # Encoder-decoder models such as Whisper should run eager/non-compiled
            # when encoder inputs are scheduled, because this step updates
            # cross-attention cache with dynamic encoder outputs.
            skip_compiled = True
        needs_mm_embeds = (
            not dummy_run
            and self._can_use_input_ids_without_mm is True
            and self.model_state.needs_inputs_embeds_for_step(
                scheduler_output, self.req_states
            )
        )
        if needs_mm_embeds:
            skip_compiled = True

        batch_desc, dp_sync_state = dispatch_cg_and_sync_dp(
            self.cudagraph_manager,
            num_reqs,
            num_toks,
            uniform_tok_count,
            self.dp_size,
            self.dp_rank,
            max_query_len=max_query_len,
            need_eager=is_profile or skip_compiled,
            num_active_loras=num_active_loras,
            parallel_config=self.parallel_config,
            allow_ubatching=(
                self.ubatch_runner is not None and not skip_attn_for_dummy_run
            ),
            uniform_decode=uniform_tok_count == self.decode_query_len,
            allow_skip_drafts=scheduler_output.skip_drafts,
        )

        if batch_desc.num_tokens == 0:
            # All DP ranks have zero tokens to run.
            empty_output = self.kv_connector.no_forward(scheduler_output)
            return self._merge_ec_connector_no_forward(scheduler_output, empty_output)

        cudagraph_stats = None
        if (
            not dummy_run
            and self._mega_graphs
            and batch_desc.cg_mode == CUDAGraphMode.FULL
            and batch_req_state is not None
            and batch_req_state is self._steady_prep_brs
            and not batch_req_state.has_prefill
            and num_active_loras == 0
            and not scheduler_output.scheduled_spec_decode_tokens
            and not scheduler_output.has_structured_output_requests
            and not self._active_penalty_reqs
            and self.eplb.state is None
            and not self.step_timing._collecting
            and self.sampler is not None
            and self.sampler.trace_replay_state is None
            and not self.sampler.compute_nans
            and self.prompt_logprobs_worker is not None
            and not self.prompt_logprobs_worker.in_progress_prompt_logprobs
            and not self.prompt_logprobs_worker.token_id_scores
            and not needs_mm_embeds
            and not getattr(self.model_state, "_mm_req_ids", None)
            and not scheduler_output.scheduled_encoder_inputs
            and scheduler_output.ec_connector_metadata is None
        ):
            cached_batch = self._steady_prep_batch
            ib = self.input_buffers
            bt = self.block_tables
            num_tokens_after_padding = max(num_toks, batch_desc.num_tokens)
            num_reqs_padded = batch_desc.num_reqs or len(batch_req_state.req_ids)
            if (
                cached_batch is not None
                and num_tokens_after_padding == self._steady_prep_toks_padded
                and num_reqs_padded == self._steady_prep_reqs_padded
                and not cached_batch.has_structured_output_reqs
                and ib._last_idx_mapping_bytes == cached_batch.idx_mapping_bytes
                and getattr(ib, "_last_idx_mapping_padded", 0) == num_reqs_padded
                and ib._last_uniform_q_start_key
                == (cached_batch.num_reqs, num_reqs_padded)
                and not bt._bt_needs_full_gather
                and bt._last_slim_sig
                == (
                    cached_batch.idx_mapping_bytes,
                    cached_batch.num_reqs,
                    num_reqs_padded,
                    num_tokens_after_padding,
                )
            ):
                s_mode, s_max_k, _, s_has_lp = self.sampler.get_sm80_plan(
                    batch_req_state.idx_mapping_np, cached_batch.idx_mapping_bytes
                )
                mega_mode = (
                    0
                    if s_has_lp
                    else (
                        1 if s_mode == 1 else (2 if s_mode == 2 and s_max_k <= 64 else 0)
                    )
                )
                mega_graph = (
                    self._mega_graphs.get((num_reqs_padded, mega_mode))
                    if mega_mode
                    else None
                )
                if mega_graph is not None:
                    if bt._writes_dirty or bt._num_blocks_dirty:
                        bt.apply_staged_writes()
                    if self.observability_config.cudagraph_metrics:
                        cudagraph_stats = make_cudagraph_stats(batch_desc, num_toks)
                    n_reqs = cached_batch.num_reqs
                    slot = self._mega_ring_idx & 15
                    self._mega_ring_idx += 1
                    if _get_moe_skip_padding():
                        pad_state = (num_toks, num_tokens_after_padding)
                        if ib._last_is_padding_state != pad_state:
                            is_pad = cached_batch.is_padding
                            is_pad[:num_toks].fill_(False)
                            if num_toks < num_tokens_after_padding:
                                is_pad[num_toks:].fill_(True)
                            ib._last_is_padding_state = pad_state
                    if type(_offloader_base._instance) is not NoopOffloader:
                        offloader = get_offloader()
                        if offloader is not None:
                            offloader.sync_prev_onload()
                    mega_graph.replay()
                    self.execute_model_state = ExecuteModelState(
                        input_batch=cached_batch,
                        attn_metadata=None,
                        slot_mappings_by_layer=None,
                        hidden_states=None,
                        aux_hidden_states=None,
                        dp_sync_state=dp_sync_state,
                        finished_req_ids=scheduler_output.finished_req_ids,
                        ec_connector_output=None,
                        cudagraph_stats=cudagraph_stats,
                        num_spec_tokens_to_schedule=0,
                        mega_sampled_ids=self._mega_sampled_views[n_reqs],
                        mega_slot=slot,
                    )
                    return None

        if not dummy_run:
            # Common case.
            # Prepare all the inputs and copy to the input buffers.
            if self.observability_config.cudagraph_metrics:
                cudagraph_stats = make_cudagraph_stats(batch_desc, num_toks)
            assert batch_req_state is not None
            input_batch = self.prepare_inputs(
                scheduler_output, batch_req_state, batch_desc, num_active_loras
            )
            if (
                self._mega_graphs
                and self._precomputed_attn is not None
                and batch_desc.cg_mode == CUDAGraphMode.FULL
                and not input_batch.has_prefill
                and not input_batch.has_structured_output_reqs
                and input_batch.num_draft_tokens == 0
                and num_active_loras == 0
                and not scheduler_output.scheduled_spec_decode_tokens
                and not self._active_penalty_reqs
                and self.eplb.state is None
                and not self.step_timing._collecting
                and self.sampler is not None
                and self.sampler.trace_replay_state is None
                and not self.sampler.compute_nans
                and self.prompt_logprobs_worker is not None
                and not self.prompt_logprobs_worker.in_progress_prompt_logprobs
                and not self.prompt_logprobs_worker.token_id_scores
                and not needs_mm_embeds
                and not getattr(self.model_state, "_mm_req_ids", None)
                and not scheduler_output.scheduled_encoder_inputs
                and scheduler_output.ec_connector_metadata is None
                and self.pcp_manager is None
                and self.speculator is None
                and not self.use_pp
                and self.dcp_size == 1
                and self._enable_first_step_mega
            ):
                ib = self.input_buffers
                bt = self.block_tables
                n_reqs = input_batch.num_reqs
                nr_pad = input_batch.num_reqs_after_padding
                nt_pad = input_batch.num_tokens_after_padding
                ib_bytes = input_batch.idx_mapping_bytes
                if (
                    ib_bytes is not None
                    and not bt._bt_needs_full_gather
                    and ib._last_idx_mapping_bytes == ib_bytes
                    and getattr(ib, "_last_idx_mapping_padded", 0) == nr_pad
                    and ib._last_uniform_q_start_key == (n_reqs, nr_pad)
                    and bt._last_slim_sig == (ib_bytes, n_reqs, nr_pad, nt_pad)
                ):
                    s_mode, s_max_k, _, s_has_lp = self.sampler.get_sm80_plan(
                        input_batch.idx_mapping_np, ib_bytes
                    )
                    mega_mode = (
                        0
                        if s_has_lp
                        else (
                            1
                            if s_mode == 1
                            else (2 if s_mode == 2 and s_max_k <= 64 else 0)
                        )
                    )
                    mega_graph = (
                        self._mega_graphs.get((nr_pad, mega_mode))
                        if mega_mode
                        else None
                    )
                    if mega_graph is not None:
                        self._precomputed_attn = None
                        slot = self._mega_ring_idx & 15
                        self._mega_ring_idx += 1
                        if type(_offloader_base._instance) is not NoopOffloader:
                            offloader = get_offloader()
                            if offloader is not None:
                                offloader.sync_prev_onload()
                        mega_graph.replay()
                        self.execute_model_state = ExecuteModelState(
                            input_batch=input_batch,
                            attn_metadata=None,
                            slot_mappings_by_layer=None,
                            hidden_states=None,
                            aux_hidden_states=None,
                            dp_sync_state=dp_sync_state,
                            finished_req_ids=scheduler_output.finished_req_ids,
                            ec_connector_output=None,
                            cudagraph_stats=cudagraph_stats,
                            num_spec_tokens_to_schedule=0,
                            mega_sampled_ids=self._mega_sampled_views[n_reqs],
                            mega_slot=slot,
                        )
                        return None
            block_tables, slot_mappings = self.prepare_attn(input_batch)
            # Mamba "align" pre-copy: migrate recurrent state across block
            # boundaries before the forward. Runs only on real batches, and
            # before model_state.prepare_attn gathers num_accepted_tokens so the
            # boundary reset is visible to the attention metadata.
            self.model_state.preprocess_state(
                input_batch,
                block_tables,
                self.kv_cache_config,
                self.req_states.num_computed_tokens.gpu,
            )

            if self.lora_config:
                # Activate LoRA adapters.
                lora_inputs = self.lora_state.make_lora_inputs(
                    input_batch.req_ids,
                    input_batch.idx_mapping_np,
                    input_batch.num_scheduled_tokens,
                    np.diff(input_batch.cu_num_logits_np),
                )
                self._set_active_loras(*lora_inputs)
        else:
            # No actual tokens to run. A dummy run for DP or memory profiling.
            dummy_num_reqs = batch_desc.num_reqs or num_reqs
            input_batch = InputBatch.make_dummy(
                dummy_num_reqs,
                batch_desc.num_tokens,
                self.input_buffers,
                max_query_len=batch_desc.max_query_len,
                # Profiling and warmup must route the dummy tokens to experts
                # so MoE memory is measured and MoE kernels are exercised.
                is_padding=not is_profile,
            )
            if randomize_inputs:
                # All-zero input_ids route every token to the same experts.
                input_batch.input_ids.random_(0, self.vocab_size)
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.prepare_inputs_for_capture_or_profile(
                    input_batch
                )
            if skip_attn_for_dummy_run:
                assert batch_desc.cg_mode != CUDAGraphMode.FULL, (
                    "Attention metadata must be prepared for dummy runs when using "
                    "FULL cudagraph mode."
                )
                block_tables, slot_mappings = None, None
            else:
                block_tables, slot_mappings = self.prepare_dummy_attn(
                    input_batch, valid_dummy_state_slots
                )
                if context_len:
                    if self.extensible_kv_cache is not None:
                        num_blocks = self.extensible_kv_cache.num_committed_blocks
                    else:
                        num_blocks = self.kv_cache_config.num_blocks
                    set_dummy_context(
                        input_batch,
                        self.block_tables,
                        context_len,
                        num_blocks,
                        self.max_model_len,
                        input_block_tables=block_tables,
                    )

        if self.dcp_size > 1 and not (dummy_run and skip_attn_for_dummy_run):
            input_buffers = self.input_buffers
            if self.pcp_manager is not None:
                input_buffers = self.pcp_manager.input_buffers
            input_batch.dcp_local_seq_lens = prepare_dcp_local_seq_lens(
                input_buffers.dcp_local_seq_lens,
                input_batch.seq_lens,
                input_batch.num_reqs,
                self.dcp_size,
                self.dcp_rank,
                self.cp_interleave,
                num_reqs_padded=input_batch.num_reqs_after_padding,
            )

        attn_metadata = None
        slot_mappings_by_layer = None
        ubatch_state: UBatchState | None = None
        if batch_desc.num_ubatches > 1:
            assert self.ubatch_runner is not None
            assert block_tables is not None and slot_mappings is not None
            ubatch_state = self.ubatch_runner.prepare(
                input_batch,
                block_tables,
                slot_mappings,
                batch_desc,
                dp_sync_state,
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )
        elif not (dummy_run and skip_attn_for_dummy_run) and not (
            not dummy_run
            and batch_desc.cg_mode == CUDAGraphMode.FULL
            and self.kv_connector is NO_OP_KV_CONNECTOR
            and getattr(self, "_can_skip_fullgraph_attn_metadata", False)
            and not getattr(self.model_state, "_mm_req_ids", None)
        ):
            assert slot_mappings is not None
            slot_mappings_by_layer = build_slot_mappings_by_layer(
                slot_mappings, self.kv_cache_config
            )
            assert block_tables is not None
            attn_groups = self.attn_groups
            if dummy_run and is_profile and not valid_dummy_state_slots:
                # Mamba layers take a cheap warmup path with no metadata;
                # attention metadata is still built so those kernels tune.
                # valid_dummy_state_slots runs the real Mamba kernels on distinct
                # state slots; the caller must restore that state afterwards.
                attn_groups = [
                    [g for g in groups if not isinstance(g.kv_cache_spec, MambaSpec)]
                    for groups in attn_groups
                ]
            attn_metadata = self.model_state.prepare_attn(
                input_batch,
                batch_desc.cg_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                self.kv_cache_config,
                # FULL replay reads capture-time metadata buffers. Re-stage them
                # from the zeroed dummy block tables instead of retaining state
                # indices from the previous real batch.
                for_capture=dummy_run and batch_desc.cg_mode == CUDAGraphMode.FULL,
            )

        input_ids = input_batch.input_ids
        inputs_embeds = None
        ec_connector_output = None
        if self.uses_inputs_embeds and self.is_first_pp_rank:
            # Prepare inputs_embeds (MM encoder outputs and/or prompt_embeds
            # overlay). Only first PP rank prepares them.
            if dummy_run:
                # Obtain embeddings of correct shape for compiled model.
                inputs_embeds = self.model_state.dummy_inputs_embeds(
                    input_batch.num_tokens_after_padding
                )
            else:
                scheduled_encoder_inputs = scheduler_output.scheduled_encoder_inputs
                if self._can_use_input_ids_without_mm is True:
                    if (
                        needs_mm_embeds
                        or scheduled_encoder_inputs
                        or scheduler_output.ec_connector_metadata is not None
                    ):
                        with self.ec_connector.maybe_get_output(
                            scheduler_output
                        ) as ec_connector_output:
                            if needs_mm_embeds:
                                inputs_embeds = self.model_state.prepare_inputs_embeds(
                                    scheduled_encoder_inputs,
                                    input_batch,
                                    self.req_states,
                                )
                            elif scheduled_encoder_inputs:
                                self.model_state.execute_mm_encoder(
                                    scheduled_encoder_inputs
                                )
                else:
                    if self.supports_mm_inputs and self.lora_config is not None:
                        set_active_mm_loras(
                            model=self.model,
                            lora_manager=self.lora_manager,
                            encoder_cache=self.encoder_cache,
                            req_id_to_index=self.req_states.req_id_to_index,
                            lora_state=self.lora_state,
                            scheduled_encoder_inputs=scheduled_encoder_inputs,
                        )
                    with self.ec_connector.maybe_get_output(
                        scheduler_output
                    ) as ec_connector_output:
                        inputs_embeds = self.model_state.prepare_inputs_embeds(
                            scheduled_encoder_inputs, input_batch, self.req_states
                        )
            if inputs_embeds is not None and not requires_raw_input_tokens(self.model):
                input_ids = None

        if (
            batch_desc.cg_mode != CUDAGraphMode.FULL
            or not self.is_first_pp_rank
            or getattr(self.model_state, "rope_state", None) is not None
        ):
            model_inputs = {
                "input_ids": input_ids,
                "positions": input_batch.positions,
                "inputs_embeds": inputs_embeds,
                "intermediate_tensors": None,
                # NOTE: Values returned by `prepare_inputs` will override the default
                # values above.
                **self.model_state.prepare_inputs(input_batch, self.req_states),
            }
            if not self.is_first_pp_rank:
                # Update for non-first PP ranks.
                if not requires_raw_input_tokens(self.model):
                    model_inputs["input_ids"] = None
                model_inputs["inputs_embeds"] = None

                # Prepare the intermediate tensors.
                assert intermediate_tensors is not None
                assert self.intermediate_tensors is not None
                n = input_batch.num_tokens_after_padding
                new_tensors = {
                    k: v[:n]
                    if dummy_run
                    else v[:n].copy_(intermediate_tensors.tensors[k][:n])
                    for k, v in self.intermediate_tensors.tensors.items()
                }
                model_inputs["intermediate_tensors"] = IntermediateTensors(new_tensors)
                del intermediate_tensors

        # Update the EPLB meta.
        ubatch_slices = ubatch_state.slices if ubatch_state is not None else None
        self.eplb.prepare_forward(
            self.model_config, input_batch.num_tokens, ubatch_slices
        )

        self.step_timing.record_batch(
            input_batch, batch_desc.cg_mode == CUDAGraphMode.FULL
        )
        self.step_timing.forward_start()

        # Run model.
        if batch_desc.cg_mode == CUDAGraphMode.FULL:
            # Use explicit cudagraph replay for FULL mode.
            # NOTE(woosuk): Here, we don't need to pass the input tensors,
            # because they are already copied to the CUDA graph input buffers.
            assert self.cudagraph_manager is not None
            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
            model_output = self.cudagraph_manager.run_fullgraph(batch_desc)
        else:
            # For piecewise and eager mode, just call model().
            batch_descriptor = BatchDescriptor(
                num_tokens=input_batch.num_tokens_after_padding,
                has_lora=self.lora_config is not None,
                num_active_loras=batch_desc.num_active_loras,
            )

            with set_forward_context(
                attn_metadata,
                self.vllm_config,
                num_tokens=input_batch.num_tokens_after_padding,
                cudagraph_runtime_mode=batch_desc.cg_mode,
                num_tokens_across_dp=dp_sync_state
                and dp_sync_state.num_tokens_across_dp,
                batch_descriptor=batch_descriptor,
                ubatch_slices=ubatch_slices,
                slot_mapping=slot_mappings_by_layer,
                skip_compiled=skip_compiled,
                is_padding=input_batch.is_padding,
            ):
                self.kv_connector.pre_forward(scheduler_output, input_batch)
                cd_mod = self._cross_decoder_mod
                armed_cd = False
                if (
                    cd_mod is not None
                    and not dummy_run
                    and self._last_step_used_prefill_fast
                    and ubatch_state is None
                    and num_active_loras == 0
                    and not skip_compiled
                    and input_batch.fast_prefill is not None
                    and input_batch.fast_prefill.max_logits_per_req == 1
                    and input_batch.fast_prefill.num_logits_indices
                    == input_batch.num_reqs
                ):
                    fp_b_pad = input_batch.fast_prefill.logits_indices_padded.shape[0]
                    if fp_b_pad in cd_mod._full_replay_entries:
                        cd_mod._full_armed_b_pad = fp_b_pad
                        cd_mod._last_full_output = None
                        armed_cd = True
                armed_l29_prune = False
                if (
                    not dummy_run
                    and not skip_compiled
                    and ubatch_state is None
                    and num_active_loras == 0
                    and self.is_last_pp_rank
                    and not self.use_aux_hidden_state_outputs
                    and self.pcp_manager is None
                    and self.batch_sharder is None
                    and self.aux_output_connector is None
                    and self.eplb.state is None
                    and self.speculator is None
                    and self.num_speculative_steps == 0
                    and input_batch.num_draft_tokens == 0
                    and batch_desc.cg_mode != CUDAGraphMode.FULL
                    and self._last_step_used_prefill_fast
                    and self.model_state.num_new_sampled_tokens_per_step == 1
                    and input_batch.cu_num_logits_np[-1] == input_batch.num_reqs
                    and 1 <= input_batch.num_reqs <= 32
                    and input_batch.num_tokens >= 256
                    and input_batch.num_tokens > input_batch.num_reqs
                    and (
                        self.prompt_logprobs_worker is None
                        or (
                            not self.prompt_logprobs_worker.in_progress_prompt_logprobs
                            and not self.prompt_logprobs_worker.token_id_scores
                            and not bool(
                                np.any(
                                    self.prompt_logprobs_worker.uses_prompt_logprobs[
                                        input_batch.idx_mapping_np
                                    ]
                                )
                            )
                        )
                    )
                ):
                    from vllm.model_executor.models.gemma4 import set_pending_last_layer_prune
                    set_pending_last_layer_prune(
                        input_batch.logits_indices,
                        input_batch.num_reqs,
                        input_batch.num_tokens,
                    )
                    armed_l29_prune = True
                try:
                    if ubatch_state is not None:
                        assert self.ubatch_runner is not None
                        model_output = self.ubatch_runner.run(
                            self.model, model_inputs, ubatch_state
                        )
                    elif batch_desc.cg_mode == CUDAGraphMode.PIECEWISE:
                        # Run the PIECEWISE graph (compiled PW cudagraph or breakable
                        # cudagraph, chosen inside run_pw_graph). cg_mode is only
                        # PIECEWISE after the cudagraph manager exists.
                        assert self.cudagraph_manager is not None
                        model_output = self.cudagraph_manager.run_pw_graph(
                            self.model, model_inputs
                        )
                    else:
                        # Eager (NONE): call the raw model directly.
                        model_output = self.model(**model_inputs)
                finally:
                    if armed_l29_prune:
                        from vllm.model_executor.models.gemma4 import set_pending_last_layer_prune
                        set_pending_last_layer_prune(None)
                    if armed_cd:
                        cd_mod._full_armed_b_pad = 0

        self.kv_connector.finish_forward()

        if self.is_last_pp_rank:
            if self.use_aux_hidden_state_outputs:
                assert isinstance(model_output, tuple)
                hidden_states, aux_hidden_states = model_output
            else:
                assert isinstance(model_output, torch.Tensor)
                hidden_states = model_output
                aux_hidden_states = None
            output_intermediate_tensors = None
        else:
            assert isinstance(model_output, IntermediateTensors)
            hidden_states = None
            aux_hidden_states = None
            output_intermediate_tensors = model_output

        finished_req_ids = scheduler_output.finished_req_ids
        # Propose no drafts (K=0) when no DP rank's scheduled requests can use them.
        skip_drafts = (
            dp_sync_state.skip_drafts
            if dp_sync_state is not None
            else scheduler_output.skip_drafts
        )
        self.execute_model_state = ExecuteModelState(
            input_batch=input_batch,
            attn_metadata=attn_metadata,
            slot_mappings_by_layer=slot_mappings_by_layer,
            hidden_states=hidden_states,
            aux_hidden_states=aux_hidden_states,
            dp_sync_state=dp_sync_state,
            finished_req_ids=finished_req_ids,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=cudagraph_stats,
            num_spec_tokens_to_schedule=(
                0 if skip_drafts else scheduler_output.num_spec_tokens_to_schedule
            ),
        )

        if not self.is_last_pp_rank:
            # Non-last PP rank: return IntermediateTensors for sending.
            assert output_intermediate_tensors is not None
            assert self.pp_handler is not None
            return self.pp_handler.relay_aux_hidden_states(
                model_inputs["intermediate_tensors"], output_intermediate_tensors
            )
        return None

    @torch.inference_mode()
    def sample_tokens(
        self, grammar_output: GrammarOutput | None
    ) -> AsyncOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        attn_metadata = self.execute_model_state.attn_metadata
        slot_mappings_by_layer = self.execute_model_state.slot_mappings_by_layer
        hidden_states = self.execute_model_state.hidden_states
        aux_hidden_states = self.execute_model_state.aux_hidden_states
        dp_sync_state = self.execute_model_state.dp_sync_state
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        cudagraph_stats = self.execute_model_state.cudagraph_stats
        num_spec_tokens = self.execute_model_state.num_spec_tokens_to_schedule
        mega_sampled_ids = self.execute_model_state.mega_sampled_ids
        mega_slot = self.execute_model_state.mega_slot
        self.execute_model_state = None

        if mega_sampled_ids is not None and grammar_output is None:
            n_reqs = input_batch.num_reqs
            mro_req_ids = input_batch.req_ids
            if (
                mro_req_ids is getattr(self, "_last_mro_req_ids", None)
                and (
                    mro_req_id_to_index := getattr(
                        self, "_last_mro_req_id_to_index", None
                    )
                )
                is not None
            ):
                pass
            else:
                mro_req_id_to_index = {
                    req_id: i for i, req_id in enumerate(mro_req_ids)
                }
                self._last_mro_req_ids = mro_req_ids
                self._last_mro_req_id_to_index = mro_req_id_to_index
            assert self._mega_ones is not None and self._mega_zeros is not None
            num_sampled = self._mega_ones[:n_reqs]
            sampler_output = SamplerOutput(
                sampled_token_ids=mega_sampled_ids,
                logprobs_tensors=None,
                num_nans=None,
                num_sampled=num_sampled,
                num_rejected=self._mega_zeros[:n_reqs],
                sampling_mask_tensors=None,
                num_sampled_all_ones=True,
            )
            model_runner_output = ModelRunnerOutput(
                req_ids=mro_req_ids,
                req_id_to_index=mro_req_id_to_index,
                sampled_token_ids=None,  # type: ignore
                prompt_logprobs_dict={},  # type: ignore[arg-type]
                prompt_token_id_logprobs_dict={},
                cudagraph_stats=cudagraph_stats,
            )
            return AsyncOutput(
                model_runner_output=model_runner_output,
                sampler_output=sampler_output,
                num_sampled_tokens=num_sampled,
                main_stream=self.main_stream,
                copy_stream=self.output_copy_stream,
                check_ep_fault=False,
                pending_aux_output=None,
                pool=self.async_output_pool,
                pre_copied_np=self._mega_host_ring_views[mega_slot][n_reqs],
            )

        if not self.is_last_pp_rank:
            # Non-last PP rank: hidden_states is None because this rank produced
            # IntermediateTensors instead of final hidden states. Receive the
            # sampled tokens broadcast from the last rank and update local state.
            if self.pcp_manager is not None:
                input_batch = self.pcp_manager.global_batch
            assert self.pp_handler is not None
            all_decode_next = self.pp_handler.receive(
                input_batch, recv_drafts=num_spec_tokens > 0
            )
            # Optimistically update num_computed_tokens for entire batch here.
            # Will be adjusted for rejections if necessary in update_requests.
            self.postprocess_num_computed_tokens(input_batch)
            if not all_decode_next:
                # Might contain non-final prefill chunks, which will be scheduled
                # in the immediate next step (rather than in pp_size steps).
                self.model_state.postprocess_state(input_batch.idx_mapping, 0)

            # Post-step KV connector related operations.
            kv_connector_output = self.kv_connector.post_forward(finished_req_ids)
            # The first PP rank holds the encoder cache, so pass its EC output on.
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            res = ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)
            if self.eplb.state is not None:
                self.eplb.step(is_dummy=False, is_profile=False)
            return res

        # Last rank: sample tokens
        assert hidden_states is not None
        ext_samp = self._cached_sampler_ext
        plp_worker = self.prompt_logprobs_worker
        if (
            ext_samp is not None
            and grammar_output is None
            and self.pcp_manager is None
            and self.pp_handler is None
            and self.batch_sharder is None
            and self.speculator is None
            and self.num_speculative_steps == 0
            and not self.check_ep_fault
            and self.aux_output_connector is None
            and not self._active_penalty_reqs
            and self.eplb.state is None
            and plp_worker is not None
            and not plp_worker.in_progress_prompt_logprobs
            and not plp_worker.token_id_scores
            and self.sampler is not None
            and not self.sampler.compute_nans
            and self.sampler.trace_replay_state is None
            and self.model_state.num_new_sampled_tokens_per_step == 1
            and self._mega_host_ring is not None
            and self._mega_ones is not None
            and self._mega_zeros is not None
            and 0 < (n_reqs := input_batch.num_reqs) <= self._mega_host_ring.shape[1]
            and input_batch.num_draft_tokens == 0
            and input_batch.expanded_idx_mapping_i32 is not None
            and input_batch.cu_num_logits_np[-1] == n_reqs
            and hasattr(ext_samp, "fast_topk_topp_gumbel_sample_prefill")
            and hasattr(ext_samp, "fast_greedy_argmax_prefill")
            and self._enable_prefill_fused_sampler
        ):
            seq_ub_np = input_batch.seq_lens_cpu_upper_bound_np
            pref_len_np = input_batch.prefill_len_np
            ns_mask_np = None
            if not input_batch.has_prefill:
                all_sampled_one = True
            elif seq_ub_np is not None and pref_len_np is not None:
                ns_mask_np = seq_ub_np[:n_reqs] >= pref_len_np
                all_sampled_one = bool(np.all(ns_mask_np))
            else:
                all_sampled_one = False
            can_chunked_fused = (
                not all_sampled_one
                and ns_mask_np is not None
                and self._enable_chunked_fused_sampler
                and self._noop_postprocess_state
            )
            if all_sampled_one or can_chunked_fused:
                s_mode, s_max_k, s_do_top_p, s_has_lp = self.sampler.get_sm80_plan(
                    input_batch.idx_mapping_np, input_batch.idx_mapping_bytes
                )
                if (
                    not s_has_lp
                    and (
                        s_mode == 1
                        or (
                            s_mode == 2
                            and s_max_k <= 64
                            and hidden_states.dtype == torch.bfloat16
                        )
                    )
                ):
                    cd_mod = self._cross_decoder_mod
                    cd_last_out = None
                    if cd_mod is not None:
                        cd_last_out = cd_mod._last_full_output
                        cd_mod._last_full_output = None
                    if (
                        not input_batch.has_prefill
                        and input_batch.num_tokens == n_reqs
                    ):
                        sample_hidden_states = hidden_states[:n_reqs]
                    elif (
                        cd_last_out is not None
                        and isinstance(cd_last_out, torch.Tensor)
                        and input_batch.fast_prefill is not None
                        and input_batch.fast_prefill.max_logits_per_req == 1
                        and input_batch.fast_prefill.num_logits_indices == n_reqs
                        and cd_last_out.shape[0] >= n_reqs
                        and cd_last_out.shape[1:] == hidden_states.shape[1:]
                        and cd_last_out.dtype == hidden_states.dtype
                    ):
                        sample_hidden_states = cd_last_out[:n_reqs]
                    else:
                        sample_hidden_states = hidden_states[
                            input_batch.logits_indices
                        ]
                    logits = self.model_state.compute_sample_logits(
                        sample_hidden_states
                    )
                    if s_mode == 1 or logits.dtype == torch.bfloat16:
                        out_b = self._mega_sampled_views[n_reqs]
                        slot = self._mega_ring_idx & 15
                        self._mega_ring_idx += 1
                        rs = self.req_states
                        pl_gpu = None if all_sampled_one else rs.prefill_len.gpu
                        if s_mode == 1:
                            ext_samp.fast_greedy_argmax_prefill(
                                logits,
                                input_batch.expanded_idx_mapping_i32,
                                out_b,
                                rs.num_computed_tokens.gpu,
                                rs.last_sampled_tokens,
                                rs.all_token_ids.gpu,
                                rs.total_len.gpu,
                                self._mega_host_ring,
                                self._mega_ring_cursor,
                                input_batch.query_start_loc,
                                pl_gpu,
                            )
                        else:
                            ss = self.sampler.sampling_states
                            pos_b = (
                                input_batch.positions[:n_reqs]
                                if (
                                    not input_batch.has_prefill
                                    and input_batch.num_tokens == n_reqs
                                )
                                else (
                                    input_batch.sample_positions
                                    if input_batch.sample_positions is not None
                                    else input_batch.positions[
                                        input_batch.logits_indices
                                    ]
                                )
                            )
                            ext_samp.fast_topk_topp_gumbel_sample_prefill(
                                logits,
                                input_batch.expanded_idx_mapping_i32,
                                ss.temperature.gpu,
                                ss.top_k.gpu,
                                ss.top_p.gpu if s_do_top_p else None,
                                ss.seeds.gpu,
                                pos_b,
                                s_max_k,
                                0,
                                out_b,
                                rs.num_computed_tokens.gpu,
                                rs.last_sampled_tokens,
                                rs.all_token_ids.gpu,
                                rs.total_len.gpu,
                                self._mega_host_ring,
                                self._mega_ring_cursor,
                                input_batch.query_start_loc,
                                pl_gpu,
                            )
                        mro_req_ids = input_batch.req_ids
                        if (
                            mro_req_ids is getattr(self, "_last_mro_req_ids", None)
                            and (
                                mro_req_id_to_index := getattr(
                                    self, "_last_mro_req_id_to_index", None
                                )
                            )
                            is not None
                        ):
                            pass
                        else:
                            mro_req_id_to_index = {
                                req_id: i for i, req_id in enumerate(mro_req_ids)
                            }
                            self._last_mro_req_ids = mro_req_ids
                            self._last_mro_req_id_to_index = mro_req_id_to_index
                        num_sampled = self._mega_ones[:n_reqs]
                        pre_num_np = (
                            None
                            if all_sampled_one
                            else ns_mask_np.astype(np.int32)
                        )
                        sampler_output = SamplerOutput(
                            sampled_token_ids=out_b,
                            logprobs_tensors=None,
                            num_nans=None,
                            num_sampled=num_sampled,
                            num_rejected=self._mega_zeros[:n_reqs],
                            sampling_mask_tensors=None,
                            num_sampled_all_ones=all_sampled_one,
                        )
                        model_runner_output = ModelRunnerOutput(
                            req_ids=mro_req_ids,
                            req_id_to_index=mro_req_id_to_index,
                            sampled_token_ids=None,  # type: ignore
                            prompt_logprobs_dict={},  # type: ignore[arg-type]
                            prompt_token_id_logprobs_dict={},
                            cudagraph_stats=cudagraph_stats,
                        )
                        async_output = AsyncOutput(
                            model_runner_output=model_runner_output,
                            sampler_output=sampler_output,
                            num_sampled_tokens=num_sampled,
                            main_stream=self.main_stream,
                            copy_stream=self.output_copy_stream,
                            check_ep_fault=False,
                            pending_aux_output=None,
                            pool=self.async_output_pool,
                            pre_copied_np=self._mega_host_ring_views[slot][n_reqs],
                            pre_copied_num_np=pre_num_np,
                        )
                        model_runner_output.kv_connector_output = (
                            self.kv_connector.post_forward(
                                finished_req_ids, defer_finalize=False
                            )
                        )
                        self.model_state.postprocess_state(
                            input_batch.idx_mapping,
                            num_sampled,
                            rs.num_computed_tokens.gpu,
                        )
                        return async_output

        draft_hidden_states = hidden_states
        if self.pcp_manager is not None:
            hidden_states, aux_hidden_states, input_batch = (
                self.pcp_manager.restore_for_sampling(hidden_states, aux_hidden_states)
            )

        sampler_output, num_sampled, num_rejected = self.sample(
            hidden_states, input_batch, grammar_output
        )

        if self.pp_handler is not None:
            # Broadcast to non-last PP ranks (handles spec decode multi-token).
            self.pp_handler.broadcast(
                sampler_output.sampled_token_ids,
                num_sampled,
                num_rejected,
                input_batch,
            )

        plp_worker = self.prompt_logprobs_worker
        assert plp_worker is not None
        prompt_logprobs_dict = (
            plp_worker.compute_prompt_logprobs(
                self.model.compute_logits,
                hidden_states,
                input_batch,
                self.req_states.all_token_ids.gpu,
                self.req_states.num_computed_tokens.gpu,
                self.req_states.prompt_len.np,
            )
            if plp_worker.in_progress_prompt_logprobs
            else {}
        )
        prompt_token_id_logprobs_dict = (
            plp_worker.compute_prompt_token_id_logprobs(
                self.model.compute_logits,
                hidden_states,
                input_batch,
                self.req_states.prompt_len.np,
            )
            if plp_worker.token_id_scores
            else {}
        )

        mro_req_ids = input_batch.req_ids
        if (
            mro_req_ids is getattr(self, "_last_mro_req_ids", None)
            and (mro_req_id_to_index := getattr(self, "_last_mro_req_id_to_index", None))
            is not None
        ):
            pass
        else:
            mro_req_id_to_index = {
                req_id: i for i, req_id in enumerate(mro_req_ids)
            }
            self._last_mro_req_ids = mro_req_ids
            self._last_mro_req_id_to_index = mro_req_id_to_index

        # Prepare the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=mro_req_ids,
            # NOTE(woosuk): req_id_to_index is unused in this model runner.
            # Only for compatibility with the existing model runner and scheduler.
            req_id_to_index=mro_req_id_to_index,
            sampled_token_ids=None,  # type: ignore
            prompt_logprobs_dict=prompt_logprobs_dict,  # type: ignore[arg-type]
            prompt_token_id_logprobs_dict=prompt_token_id_logprobs_dict,
            cudagraph_stats=cudagraph_stats,
        )
        pending_aux_output = None
        if self.aux_output_connector is not None:
            pending_aux_output = self.aux_output_connector.prepare_output(input_batch)

        # Start async output copy here so that it can overlap with speculator proposal.
        async_output = AsyncOutput(
            model_runner_output=model_runner_output,
            sampler_output=sampler_output,
            num_sampled_tokens=num_sampled,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
            check_ep_fault=self.check_ep_fault,
            pending_aux_output=pending_aux_output,
            pool=getattr(self, "async_output_pool", None),
        )

        # Collect KV transfer results now; finalize saves after the drafter runs.
        defer_kv_finalize = self.speculator is not None
        model_runner_output.kv_connector_output = self.kv_connector.post_forward(
            finished_req_ids, defer_finalize=defer_kv_finalize
        )

        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None
        # The encoder runner exists only on the first PP rank, so later ranks
        # have no cached embeddings to gather.
        if (
            self.speculator is not None
            and self.speculator.supports_mm_inputs
            and self.model_state.supports_mm_inputs
        ):
            # Get cached multimodal embeddings for draft forward.
            # NOTE: This is done here because postprocess updates
            # num_computed_prefill_tokens.
            # The EAGLE/MTP drafter reads one position ahead of the target.
            # TODO(TheEpicDolphin): Gather MM embeddings for all speculative
            # steps during multi-module MTP.
            mm_inputs = self.model_state.gather_mm_embeddings(
                input_batch, draft_lookahead=1
            )

        # Postprocess results and update request states.
        # NOTE: This is intentionally done after creating the AsyncOutput,
        # ensuring that `copy_event` is recorded before calling postprocess.
        # This sequencing may slightly reduce latency as async D2H copy does not
        # need to wait for the postprocess to finish.
        self.postprocess_sampled(
            input_batch.idx_mapping,
            sampler_output.sampled_token_ids,
            num_sampled,
            num_rejected,
            input_batch.query_start_loc,
            assume_no_rejected=(
                input_batch.num_draft_tokens == 0 and self.num_speculative_steps == 0
            ),
        )

        if self.speculator is not None:
            assert self.sampler is not None
            if isinstance(self.speculator, DraftModelSpeculator):
                self.speculator.prepare_propose(
                    input_batch, num_sampled, num_rejected, self.sampler
                )
            spec_hidden_states = get_drafter_hidden_states(
                self.model, draft_hidden_states
            )
            with use_workspace_lane(self._draft_workspace_lane):
                draft_tokens = self.speculator.propose(
                    input_batch,
                    attn_metadata,
                    slot_mappings_by_layer,
                    spec_hidden_states,
                    aux_hidden_states,
                    num_sampled,
                    num_rejected,
                    self.req_states.last_sampled_tokens,
                    self.req_states.next_prefill_tokens,
                    self.sampler.sampling_states.temperature.gpu,
                    self.sampler.sampling_states.seeds.gpu,
                    num_speculative_tokens=num_spec_tokens,
                    dp_sync_state=dp_sync_state,
                    mm_inputs=mm_inputs,
                )
            if self.pcp_manager is not None:
                self.pcp_manager.sync_drafts(
                    draft_tokens, input_batch.idx_mapping, self.speculator.draft_logits
                )
            if num_spec_tokens < self.num_speculative_steps:
                draft_tokens[:, num_spec_tokens:] = -1
            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens
            if self.adaptive_verification is not None:
                self.adaptive_verification.record_confidences(
                    self.speculator.draft_token_confidence_probs, input_batch
                )

        if self.num_speculative_steps > 0:
            # Spec-decode and diffusion LLMs both use draft tokens but the latter does
            # not have a speculator (i.e. self.speculator is None)
            draft_tokens = self.req_states.draft_tokens[input_batch.idx_mapping]
            self.draft_tokens_handler.set_draft_tokens(
                input_batch, draft_tokens[:, :num_spec_tokens]
            )
            # Drafts aren't used when none were proposed this step (e.g. skip_drafts).
            if self.pp_handler is not None and num_spec_tokens > 0:
                self.pp_handler.broadcast_drafts(draft_tokens)

        if defer_kv_finalize:
            self.kv_connector.finalize_step()
        model_runner_output.ec_connector_output = ec_connector_output

        if self.eplb.state is not None:
            self.eplb.step(is_dummy=False, is_profile=False)
        return async_output

    def take_draft_token_ids(self) -> DraftTokenIds | None:
        return self.draft_tokens_handler.get_draft_tokens()

    @torch.inference_mode()
    @step_eplb_after()
    def pool(self) -> AsyncPoolingOutput | ModelRunnerOutput | None:
        if self.execute_model_state is None:
            # The prior execute_model call must have failed.
            return None

        input_batch = self.execute_model_state.input_batch
        hidden_states = self.execute_model_state.hidden_states
        finished_req_ids = self.execute_model_state.finished_req_ids
        ec_connector_output = self.execute_model_state.ec_connector_output
        self.execute_model_state = None

        # Post-step KV connector related operations.
        kv_connector_output = self.kv_connector.post_forward(finished_req_ids)

        if not self.is_last_pp_rank:
            self.postprocess_num_computed_tokens(input_batch)
            output = ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            return ModelRunnerOutput.with_ec_conn_output(output, ec_connector_output)

        assert self.pooling_runner is not None
        pooler_output, finished_mask = self.pooling_runner.pool(
            hidden_states, input_batch, self.req_states
        )

        # Build the model runner output.
        model_runner_output = ModelRunnerOutput(
            req_ids=input_batch.req_ids,
            req_id_to_index={req_id: i for i, req_id in enumerate(input_batch.req_ids)},
            kv_connector_output=kv_connector_output,
            ec_connector_output=ec_connector_output,
        )
        async_output = AsyncPoolingOutput(
            model_runner_output=model_runner_output,
            pooler_output=pooler_output,
            finished_mask=finished_mask,
            main_stream=self.main_stream,
            copy_stream=self.output_copy_stream,
        )

        self.postprocess_num_computed_tokens(input_batch)
        return async_output

    def postprocess_num_computed_tokens(self, input_batch: InputBatch) -> None:
        # Update the number of computed tokens.
        post_update_num_computed_tokens(
            input_batch.idx_mapping,
            self.req_states.num_computed_tokens.gpu,
            input_batch.query_start_loc,
        )

    def shutdown(self) -> None:
        """Release GPU tensors (model weights, KV caches, workspace) so that
        memory is reclaimable when running in the same process."""
        torch.accelerator.synchronize()
        if current_platform.is_rocm():
            # RCCL's ncclCommAbort waits for live graphs that captured the comm:
            # https://github.com/ROCm/rocm-systems/issues/13018
            CUDAGraphWrapper.clear_all_graphs()
            BreakableCUDAGraphWrapper.clear_all_graphs()
        if self.aux_output_connector is not None:
            self.aux_output_connector.close()
        set_offloader(None)
        self._mega_graphs.clear()
        if self._cross_decoder_mod is not None:
            self._cross_decoder_mod._full_replay_entries.clear()
            self._cross_decoder_mod._full_armed_b_pad = 0
            self._cross_decoder_mod._last_full_output = None
            self._cross_decoder_mod = None
        self.cudagraph_manager = None
        self.fast_prefill = None
        self.pooling_runner = None
        if hasattr(self, "kv_caches"):
            self.kv_caches.clear()
        if hasattr(self, "attn_groups"):
            self.attn_groups.clear()
        if hasattr(self, "kv_cache_config"):
            del self.kv_cache_config
        if hasattr(self, "model_state") and self.model_state.supports_mm_inputs:
            self.model_state.encoder_runner.clear()
        free_before_shutdown(self.vllm_config)
        if hasattr(self, "model_state"):
            del self.model_state
        # Detach the layer-level KV/state cache tensors before dropping the
        # models; the model objects can outlive this runner.
        speculator = getattr(self, "speculator", None)
        if speculator is not None:
            if draft_model := getattr(speculator, "model", None):
                clear_layer_kv_caches(draft_model.modules())
            self.speculator = None
        if hasattr(self, "model"):
            clear_layer_kv_caches(self.model.modules())
            del self.model
        # Its views do not keep it alive, and the runner can outlive shutdown
        # (an in-process engine), so unmap the extensible KV cache explicitly.
        if (kv_cache := getattr(self, "extensible_kv_cache", None)) is not None:
            kv_cache.free()
            self.extensible_kv_cache = None

        gc.collect()
        torch.accelerator.empty_cache()
        logger.debug("Cleaned up model weights, KV caches, and workspace")

    ########### EPLB methods start ###########
    @property
    def eplb_state(self):
        return self.eplb.state

    @eplb_state.setter
    def eplb_state(self, state) -> None:
        self.eplb.state = state

    @property
    def eep_eplb_suppressed(self) -> bool:
        return self.eplb.suppressed

    @eep_eplb_suppressed.setter
    def eep_eplb_suppressed(self, suppressed: bool) -> None:
        self.eplb.suppressed = suppressed

    def setup_eplb_from_mapping(
        self, expanded_physical_to_logical: torch.Tensor
    ) -> None:
        self.eplb.setup_from_mapping(self.model_config, expanded_physical_to_logical)

    ########### EPLB methods end ###########

    # Out-of-tree hardware runners can select a PCP manager class.
    @property
    def pcp_manager_cls(self) -> type[pcp.PCPManager]:
        return pcp.PCPManager


class ExecuteModelState(NamedTuple):
    input_batch: InputBatch
    attn_metadata: dict[str, Any] | None
    slot_mappings_by_layer: dict[str, torch.Tensor] | None
    hidden_states: torch.Tensor | None
    aux_hidden_states: list[torch.Tensor] | None
    dp_sync_state: DPSyncState | None
    finished_req_ids: set[str]
    ec_connector_output: ECConnectorOutput | None
    cudagraph_stats: CUDAGraphStat | None
    num_spec_tokens_to_schedule: int
    mega_sampled_ids: torch.Tensor | None = None
    mega_slot: int = 0


class BatchReqState(NamedTuple):
    """CPU request state for a scheduled batch, in batch (sorted) order."""

    req_ids: list[str]
    num_scheduled_tokens: np.ndarray  # [num_reqs]
    # May be less than scheduler_output.total_num_scheduled_tokens:
    # adaptive verification trims the draft budget before running.
    num_tokens: int
    num_draft_tokens_np: np.ndarray | None  # [num_reqs], None if no drafts
    idx_mapping_np: np.ndarray  # [num_reqs]
    prefill_len_np: np.ndarray  # [num_reqs]
    num_computed_prefill_tokens_np: np.ndarray  # [num_reqs]
    is_prefilling_np: np.ndarray  # [num_reqs]
    max_seq_len_np: np.ndarray | None  # [num_reqs], None in non-pp case
    has_prefill: bool
    prefill_runs_as_decode_np: np.ndarray | None  # [num_reqs]
    decode_graph_eligible: bool


def sort_batch_req_ids(
    num_tokens_per_req: dict[str, int],
    draft_tokens: dict[str, list[int]],
    decode_query_len: int,
) -> list[str]:
    # Order verification/decode -> short_extend -> prefill;
    # split_decodes_and_prefills relies on decode-like requests leading.
    if not draft_tokens:
        n_reqs = len(num_tokens_per_req)
        if n_reqs <= 1:
            return list(num_tokens_per_req)
        decodes: list[str] = []
        others: list[tuple[int, str]] = []
        for req_id, num in num_tokens_per_req.items():
            if num == decode_query_len:
                decodes.append(req_id)
            else:
                others.append((num, req_id))
        if not others:
            return decodes
        if len(others) == 1:
            decodes.append(others[0][1])
            return decodes
        others.sort(key=itemgetter(0))
        decodes.extend(req_id for _, req_id in others)
        return decodes

    key = lambda r: (
        not draft_tokens.get(r),
        (num := num_tokens_per_req[r]) != decode_query_len,
        num,
    )
    return sorted(num_tokens_per_req, key=key)
