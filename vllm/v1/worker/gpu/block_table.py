# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.buffer_utils import (
    FusedStagedWriter,
    StagedWriteTensor,
    UvaBackedTensor,
    _load_ptr,
)
from vllm.v1.worker.gpu.triton_fast_launch import FastTritonLauncher


_V1_EXT_UNSET = object()
_V1_EXT = _V1_EXT_UNSET


def _get_v1_ext():
    global _V1_EXT
    if _V1_EXT is _V1_EXT_UNSET:
        from vllm.v1.worker.gpu._v1_sm80_ops import get_ext

        _V1_EXT = get_ext()
    return _V1_EXT


class BlockTables:
    # Set by the elastic EP warmup so KV writes land in the null block.
    redirect_writes_to_null_block = False

    def __init__(
        self,
        block_sizes: list[int],
        max_num_reqs: int,
        max_num_batched_tokens: int,
        max_num_blocks_per_group: list[int],
        device: torch.device,
        cp_size: int = 1,
        cp_rank: int = 0,
        cp_interleave: int = 1,
        slot_mapping_enabled: list[bool] | None = None,
        dcp_sharded: list[bool] | None = None,
        sliding_window_reach: list[int] | None = None,
    ):
        self.block_sizes = block_sizes
        self.max_num_reqs = max_num_reqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.device = device

        self.cp_size = cp_size
        self.cp_rank = cp_rank
        self.cp_interleave = cp_interleave

        self.num_kv_cache_groups = len(self.block_sizes)
        assert len(max_num_blocks_per_group) == self.num_kv_cache_groups
        if slot_mapping_enabled is None:
            slot_mapping_enabled = [True] * self.num_kv_cache_groups
        assert len(slot_mapping_enabled) == self.num_kv_cache_groups
        self._slot_mapping_enabled = slot_mapping_enabled
        if dcp_sharded is None:
            dcp_sharded = [True] * self.num_kv_cache_groups
        assert len(dcp_sharded) == self.num_kv_cache_groups
        self.dcp_sharded = torch.tensor(dcp_sharded, dtype=torch.bool, device=device)
        # Per group, how many tokens below a request's first scheduled position
        # attention can still read (SlidingWindowSpec.num_retained_tokens);
        # 0 disables it for the group. Under context parallelism a
        # block-table column does not map to a contiguous token range, so the
        # masking in gather_block_tables is disabled.
        if sliding_window_reach is None or cp_size > 1:
            sliding_window_reach = [0] * self.num_kv_cache_groups
        assert len(sliding_window_reach) == self.num_kv_cache_groups
        self._sliding_window_reach = sliding_window_reach
        self.has_sliding_window_groups = any(r > 0 for r in sliding_window_reach)

        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.block_tables: list[StagedWriteTensor] = []
        for max_num_blocks in max_num_blocks_per_group:
            block_table = StagedWriteTensor(
                (self.max_num_reqs, max_num_blocks), dtype=torch.int32, device=device
            )
            self.block_tables.append(block_table)

        self.num_blocks = UvaBackedTensor(
            (self.num_kv_cache_groups, self.max_num_reqs), dtype=torch.int32
        )
        self._static_num_blocks = torch.zeros(
            (self.num_kv_cache_groups, self.max_num_reqs),
            dtype=torch.int32,
            device=self.device,
        )
        self._use_static_num_blocks = False
        self.fused_writer: FusedStagedWriter | None = None
        if self.num_kv_cache_groups > 1:
            # Only the multi-group path uses the fused writer.
            self.fused_writer = FusedStagedWriter(
                self.device, self.num_kv_cache_groups * self.max_num_reqs
            )

        # Block tables used for model's forward pass.
        # num_kv_cache_groups x [max_num_reqs, max_num_blocks]
        self.input_block_tables: list[torch.Tensor] = [
            torch.zeros_like(b.gpu) for b in self.block_tables
        ]
        self._num_dirty_rows = 0
        self._dirty_slot_tokens = self.max_num_batched_tokens
        self._writes_dirty = False
        self._num_blocks_dirty = False
        self._bt_gen = 0
        self._bt_needs_full_gather = True
        self._last_bt_sig: tuple[int, bytes, int, int, int] | None = None
        self._last_slim_sig: tuple[bytes, int, int, int] | None = None
        self._input_block_tables_tuple = tuple(self.input_block_tables)
        self._bt_views_cache: dict[int, tuple[torch.Tensor, ...]] = {}
        self._slot_views_cache: dict[int, torch.Tensor] = {}

        self.slot_mappings = torch.zeros(
            self.num_kv_cache_groups,
            self.max_num_batched_tokens,
            dtype=torch.int64,
            device=self.device,
        )

        self.init_block_table_layout_tensors()

    def _make_ptr_tensor(self, x: Iterable[torch.Tensor]) -> torch.Tensor:
        # NOTE(woosuk): Use uint64 instead of int64 to cover all possible addresses.
        return torch.tensor(
            [t.data_ptr() for t in x], dtype=torch.uint64, device=self.device
        )

    def init_block_table_layout_tensors(self) -> None:
        self.block_table_ptrs = self._make_ptr_tensor(
            [b.gpu for b in self.block_tables]
        )
        self.block_table_strides = torch.tensor(
            [b.gpu.stride(0) for b in self.block_tables],
            dtype=torch.int64,
            device=self.device,
        )
        self.block_sizes_tensor = torch.tensor(
            self.block_sizes, dtype=torch.int32, device=self.device
        )
        self.slot_mapping_enabled = torch.tensor(
            self._slot_mapping_enabled, dtype=torch.bool, device=self.device
        )
        self.sliding_window_reach = torch.tensor(
            self._sliding_window_reach, dtype=torch.int32, device=self.device
        )
        self.input_block_table_ptrs = self._make_ptr_tensor(self.input_block_tables)
        self.input_block_table_strides = torch.tensor(
            [t.stride(0) for t in self.input_block_tables],
            dtype=torch.int64,
            device=self.device,
        )
        self._row_capacities = tuple(b.gpu.shape[1] for b in self.block_tables)
        self._last_bt_sig = None
        self._last_slim_sig = None
        self._bt_needs_full_gather = True

    def append_block_ids(
        self,
        req_index: int,
        new_block_ids: tuple[list[int], ...],
        overwrite: bool,
    ) -> None:
        if overwrite:
            self._bt_needs_full_gather = True
        num_blocks_np = self.num_blocks.np
        block_tables = self.block_tables
        row_caps = self._row_capacities
        redirect = self.redirect_writes_to_null_block
        bt_gen = self._bt_gen
        writes_dirty = self._writes_dirty
        nb_dirty = self._num_blocks_dirty
        for i in range(self.num_kv_cache_groups):
            cur_nb = int(num_blocks_np[i, req_index])
            start = 0 if overwrite else cur_nb
            block_ids = new_block_ids[i]
            n_new = len(block_ids)
            if redirect:
                block_ids = [0] * n_new
            end = start + n_new
            row_capacity = row_caps[i]
            if end > row_capacity:
                raise RuntimeError(
                    f"Block table write for request {req_index}, group {i} exceeds "
                    f"row capacity ({end} > {row_capacity})"
                )
            if n_new > 0:
                block_tables[i].stage_write(req_index, start, block_ids)
                writes_dirty = True
                bt_gen += 1
            if cur_nb != end:
                num_blocks_np[i, req_index] = end
                nb_dirty = True
                bt_gen += 1
        self._writes_dirty = writes_dirty
        self._num_blocks_dirty = nb_dirty
        self._bt_gen = bt_gen

    def apply_staged_writes(self) -> None:
        if self.num_kv_cache_groups == 0:
            return
        if self._writes_dirty:
            if self.num_kv_cache_groups == 1:
                # Single group: write directly, skipping the per-write group lookup.
                self.block_tables[0].apply_write()
            elif self.num_kv_cache_groups > 1:
                # Multiple groups: apply all block tables with one fused kernel.
                assert self.fused_writer is not None
                self.fused_writer.apply(
                    self.block_tables, self.block_table_ptrs, self.block_table_strides
                )
            self._writes_dirty = False
            self._last_bt_sig = None
        if self._num_blocks_dirty:
            self.num_blocks.copy_to_uva()
            if self._use_static_num_blocks:
                self._static_num_blocks.copy_(self.num_blocks.gpu, non_blocking=True)
            self._num_blocks_dirty = False
            self._last_bt_sig = None

    def _get_cached_bt_views(self, num_reqs: int) -> tuple[torch.Tensor, ...]:
        views = self._bt_views_cache.get(num_reqs)
        if views is None:
            views = tuple(bt[:num_reqs] for bt in self._input_block_tables_tuple)
            if len(self._bt_views_cache) < 128:
                self._bt_views_cache[num_reqs] = views
        return views

    def _get_cached_slot_view(self, num_tokens: int) -> torch.Tensor:
        view = self._slot_views_cache.get(num_tokens)
        if view is None:
            view = self.slot_mappings[:, :num_tokens]
            if len(self._slot_views_cache) < 128:
                self._slot_views_cache[num_tokens] = view
        return view

    def gather_block_tables(
        self,
        idx_mapping: torch.Tensor,
        num_reqs_padded: int,
        out: tuple[torch.Tensor, ...] | None = None,
        out_ptrs: torch.Tensor | None = None,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Gather the batch's block-table rows into the forward-pass tables.

        When num_computed_tokens ([max_num_reqs], indexed like the block tables)
        is given, sliding-window groups get every entry wholly below the window
        of the request's first scheduled token replaced by the null block. Those
        blocks may already have been freed by the sliding-window manager and
        reused, while attention kernels can still load them as part of a KV
        tile that straddles the window start: masked-out NaN in such a tile
        propagates into the output.
        """
        if self.num_kv_cache_groups == 0:
            return ()
        mask_sliding_window = (
            self.has_sliding_window_groups and num_computed_tokens is not None
        )
        if not mask_sliding_window:
            # Unused by the kernel; any int32 tensor satisfies the signature.
            num_computed_tokens = self.sliding_window_reach
        num_reqs = idx_mapping.shape[0]
        num_rows = num_reqs_padded
        use_cached_views = out is None
        if use_cached_views:
            out = self._input_block_tables_tuple
            out_ptrs = self.input_block_table_ptrs
            num_rows = max(num_rows, self._num_dirty_rows)
            self._num_dirty_rows = num_reqs
            self._last_bt_sig = None
            self._last_slim_sig = None
            self._bt_needs_full_gather = True
        else:
            assert out is not None
            assert out_ptrs is not None
            assert len(out) == self.num_kv_cache_groups
        # Also clear rows left by a larger batch in the shared buffer.
        _GATHER_BLOCK_TABLES_LAUNCHER.launch_on_device(
            self.num_kv_cache_groups,
            num_rows,
            1,
            idx_mapping.device,
            idx_mapping,
            self.block_table_ptrs,
            out_ptrs,
            self.block_table_strides,
            self.num_blocks.gpu,
            self.num_blocks.gpu.stride(0),
            num_reqs,
            num_computed_tokens,
            self.sliding_window_reach,
            self.block_sizes_tensor,
            mask_sliding_window,
            1024,
        )
        if use_cached_views:
            return self._get_cached_bt_views(num_reqs_padded)
        return tuple(bt[:num_reqs_padded] for bt in out)

    def get_dummy_block_tables(self, num_reqs: int) -> tuple[torch.Tensor, ...]:
        # NOTE(woosuk): The output may be used for CUDA graph capture.
        # Therefore, this method must return the persistent tensor
        # with the same memory address as that used during the model's forward pass,
        # rather than allocating a new tensor.
        #
        # Zero the rows so dummy runs write mamba state to the reserved null
        # block rather than through the previous real step's (stale) block
        # ids, which may point at blocks since freed and reallocated.
        num_rows = max(num_reqs, self._num_dirty_rows)
        for block_table in self.input_block_tables:
            block_table[:num_rows].zero_()
        # Profiling may populate the returned rows with valid block IDs.
        self._num_dirty_rows = num_reqs
        self._last_bt_sig = None
        self._last_slim_sig = None
        self._bt_needs_full_gather = True
        return self._get_cached_bt_views(num_reqs)

    def compute_slot_mappings(
        self,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        positions: torch.Tensor,
        num_tokens_padded: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        use_cached_view = out is None
        if self.num_kv_cache_groups == 0:
            if use_cached_view:
                return self._get_cached_slot_view(num_tokens_padded)
            assert out is not None
            return out[:, :num_tokens_padded]
        num_reqs = idx_mapping.shape[0]
        num_groups = self.num_kv_cache_groups
        slot_mappings = self.slot_mappings if use_cached_view else out
        assert slot_mappings is not None
        _COMPUTE_SLOT_MAPPINGS_LAUNCHER.launch_on_device(
            num_groups,
            num_reqs + 1,
            1,
            idx_mapping.device,
            slot_mappings.shape[1],
            idx_mapping,
            query_start_loc,
            positions,
            self.block_table_ptrs,
            self.block_table_strides,
            self.block_sizes_tensor,
            self.slot_mapping_enabled,
            self.dcp_sharded,
            slot_mappings,
            slot_mappings.stride(0),
            self.cp_rank,
            self.cp_size,
            self.cp_interleave,
            PAD_SLOT_ID,
            1024,
        )
        if use_cached_view:
            self._dirty_slot_tokens = num_tokens_padded
            self._last_bt_sig = None
            self._last_slim_sig = None
            self._bt_needs_full_gather = True
            return self._get_cached_slot_view(num_tokens_padded)
        return slot_mappings[:, :num_tokens_padded]

    def get_dummy_slot_mappings(self, num_tokens: int) -> torch.Tensor:
        # Fill the entire slot_mappings tensor, not just the first `num_tokens` entries.
        # This is because the padding logic is complex and kernels may access beyond
        # the requested range.
        self.slot_mappings.fill_(PAD_SLOT_ID)
        self._dirty_slot_tokens = 0
        self._last_bt_sig = None
        self._last_slim_sig = None
        self._bt_needs_full_gather = True
        # NOTE(woosuk): The output may be used for CUDA graph capture.
        # Therefore, this method must return the persistent tensor
        # with the same memory address as that used during the model's forward pass,
        # rather than allocating a new tensor.
        return self._get_cached_slot_view(num_tokens)

    def prepare_decode_fast(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        idx_mapping_i32: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_computed: torch.Tensor,
        last_sampled: torch.Tensor,
        prefill_len: torch.Tensor,
        num_reqs: int,
        num_reqs_padded: int,
        num_tokens_padded: int,
        idx_mapping_bytes: bytes | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor] | None:
        ext = _get_v1_ext()
        if ext is None or self.num_kv_cache_groups == 0 or self.cp_size > 1:
            return None
        bt_rows = max(num_reqs_padded, self._num_dirty_rows)
        clear_end = max(num_tokens_padded, num_reqs_padded, self._dirty_slot_tokens)
        can_slim = (
            idx_mapping_bytes is not None
            and not self._writes_dirty
            and not self._num_blocks_dirty
            and not self._bt_needs_full_gather
            and bt_rows <= num_reqs_padded
            and clear_end <= max(num_tokens_padded, num_reqs_padded)
        )
        slim_sig = (
            (
                idx_mapping_bytes,
                num_reqs,
                num_reqs_padded,
                num_tokens_padded,
            )
            if idx_mapping_bytes is not None
            else None
        )
        sig = (
            (
                self._bt_gen,
                idx_mapping_bytes,
                num_reqs,
                num_reqs_padded,
                num_tokens_padded,
            )
            if idx_mapping_bytes is not None
            else None
        )
        num_blocks_t = (
            self._static_num_blocks
            if self._use_static_num_blocks
            else self.num_blocks.gpu
        )
        if can_slim and slim_sig is not None and slim_sig == self._last_slim_sig:
            ext.prepare_decode_slim(
                input_ids,
                positions,
                seq_lens,
                idx_mapping_i32,
                idx_mapping,
                num_computed,
                last_sampled,
                prefill_len,
                self.block_table_ptrs,
                self.input_block_table_ptrs,
                self.block_table_strides,
                self.input_block_table_strides,
                num_blocks_t,
                self.sliding_window_reach,
                self.block_sizes_tensor,
                self.slot_mapping_enabled,
                self.slot_mappings,
                num_reqs,
                self.cp_size,
                self.cp_rank,
                self.cp_interleave,
            )
        else:
            ext.prepare_decode_all(
                input_ids,
                positions,
                seq_lens,
                idx_mapping_i32,
                idx_mapping,
                num_computed,
                last_sampled,
                prefill_len,
                self.block_table_ptrs,
                self.input_block_table_ptrs,
                self.block_table_strides,
                self.input_block_table_strides,
                num_blocks_t,
                self.sliding_window_reach,
                self.block_sizes_tensor,
                self.slot_mapping_enabled,
                self.slot_mappings,
                num_reqs,
                num_reqs_padded,
                bt_rows,
                clear_end,
                self.cp_size,
                self.cp_rank,
                self.cp_interleave,
            )
            if not self._writes_dirty and not self._num_blocks_dirty:
                self._last_bt_sig = sig
                self._last_slim_sig = slim_sig
                self._bt_needs_full_gather = False
            else:
                self._last_bt_sig = None
                self._last_slim_sig = None
                self._bt_needs_full_gather = True
        self._num_dirty_rows = num_reqs
        self._dirty_slot_tokens = num_reqs
        return (
            self._get_cached_bt_views(num_reqs_padded),
            self._get_cached_slot_view(num_tokens_padded),
        )

    def prepare_prefill_fast(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        idx_mapping_i32: torch.Tensor,
        logits_indices: torch.Tensor,
        sample_positions: torch.Tensor,
        next_prefill: torch.Tensor,
        fp_buf: torch.Tensor | None,
        fp_padded: int,
        idx_mapping: torch.Tensor,
        query_start_loc: torch.Tensor,
        all_token_ids: torch.Tensor,
        prefill_len: torch.Tensor,
        num_computed: torch.Tensor,
        last_sampled: torch.Tensor,
        num_reqs: int,
        num_reqs_padded: int,
        num_tokens: int,
        num_tokens_padded: int,
        cross_qsl: torch.Tensor | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor] | None:
        ext = _get_v1_ext()
        if (
            ext is None
            or not hasattr(ext, "prepare_prefill_all")
            or self.num_kv_cache_groups == 0
            or self.cp_size > 1
        ):
            return None
        bt_rows = max(num_reqs_padded, self._num_dirty_rows)
        if cross_qsl is not None and fp_padded > bt_rows:
            bt_rows = fp_padded
        clear_end = max(num_tokens_padded, self._dirty_slot_tokens)
        num_blocks_t = (
            self._static_num_blocks
            if self._use_static_num_blocks
            else self.num_blocks.gpu
        )
        ext.prepare_prefill_all(
            input_ids,
            positions,
            seq_lens,
            idx_mapping_i32,
            logits_indices,
            sample_positions,
            next_prefill,
            fp_buf,
            fp_padded,
            cross_qsl,
            idx_mapping,
            query_start_loc,
            all_token_ids,
            prefill_len,
            num_computed,
            last_sampled,
            self.block_table_ptrs,
            self.input_block_table_ptrs,
            self.block_table_strides,
            self.input_block_table_strides,
            num_blocks_t,
            self.sliding_window_reach,
            self.block_sizes_tensor,
            self.slot_mapping_enabled,
            self.slot_mappings,
            num_reqs,
            num_reqs_padded,
            bt_rows,
            num_tokens,
            clear_end,
        )
        self._num_dirty_rows = num_reqs
        self._dirty_slot_tokens = num_tokens
        self._last_bt_sig = None
        self._last_slim_sig = None
        self._bt_needs_full_gather = True
        return (
            self._get_cached_bt_views(num_reqs_padded),
            self._get_cached_slot_view(num_tokens_padded),
        )


@triton.jit(do_not_specialize=["num_reqs"])
def _gather_block_tables_kernel(
    batch_idx_to_req_idx,  # [batch_size]
    src_block_table_ptrs,  # [num_kv_cache_groups]
    dst_block_table_ptrs,  # [num_kv_cache_groups]
    block_table_strides,  # [num_kv_cache_groups]
    num_blocks_ptr,  # [num_kv_cache_groups, max_num_reqs]
    num_blocks_stride,
    num_reqs,  # actual number of requests (for padding)
    num_computed_tokens_ptr,  # [max_num_reqs]
    sliding_window_reach_ptr,  # [num_kv_cache_groups]
    block_sizes_ptr,  # [num_kv_cache_groups]
    MASK_SLIDING_WINDOW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # kv cache group id
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)

    stride = tl.load(block_table_strides + group_id)
    max_num_blocks = stride  # stride equals max_num_blocks for this group.
    dst_block_table_ptr = _load_ptr(dst_block_table_ptrs + group_id, tl.int32)
    dst_row_ptr = dst_block_table_ptr + batch_idx * stride

    if batch_idx >= num_reqs:
        # Zero out padded rows.
        for i in tl.range(0, max_num_blocks, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + offset, 0, mask=offset < max_num_blocks)
        return

    req_idx = tl.load(batch_idx_to_req_idx + batch_idx)
    group_num_blocks_ptr = num_blocks_ptr + group_id * num_blocks_stride
    num_blocks = tl.load(group_num_blocks_ptr + req_idx)

    src_block_table_ptr = _load_ptr(src_block_table_ptrs + group_id, tl.int32)
    src_row_ptr = src_block_table_ptr + req_idx * stride

    # Leading entries no query of this step can attend: null them (see
    # BlockTables.gather_block_tables).
    num_null = 0
    if MASK_SLIDING_WINDOW:
        reach = tl.load(sliding_window_reach_ptr + group_id)
        first_pos = tl.load(num_computed_tokens_ptr + req_idx)
        block_size = tl.load(block_sizes_ptr + group_id)
        num_null = tl.where(
            reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0
        )

    for i in tl.range(0, num_blocks, BLOCK_SIZE):
        offset = i + tl.arange(0, BLOCK_SIZE)
        block_ids = tl.load(
            src_row_ptr + offset,
            mask=(offset >= num_null) & (offset < num_blocks),
            other=0,
        )
        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)


@triton.jit
def _compute_slot_mappings_kernel(
    max_num_tokens,
    idx_mapping,  # [num_reqs]
    query_start_loc,  # [num_reqs + 1]
    pos,  # [num_tokens]
    block_table_ptrs,  # [num_kv_cache_groups]
    block_table_strides,  # [num_kv_cache_groups]
    block_sizes,  # [num_kv_cache_groups]
    slot_mapping_enabled,  # [num_kv_cache_groups]
    dcp_sharded,  # [num_kv_cache_groups]
    slot_mappings_ptr,  # [num_kv_cache_groups, max_num_tokens]
    slot_mappings_stride,
    cp_rank,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    PAD_ID: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
):
    # kv cache group id
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)
    slot_mapping_ptr = slot_mappings_ptr + group_id * slot_mappings_stride

    if batch_idx == tl.num_programs(1) - 1:
        # Pad remaining slots to -1. This is needed for CUDA graphs.
        # Start from actual token count (not padded) to cover the gap
        # between actual tokens and padded tokens that can contain stale
        # valid slot IDs from previous chunks during chunked prefill.
        actual_num_tokens = tl.load(query_start_loc + batch_idx)
        for i in range(actual_num_tokens, max_num_tokens, TRITON_BLOCK_SIZE):
            offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
            tl.store(slot_mapping_ptr + offset, PAD_ID, mask=offset < max_num_tokens)
        return

    block_table_ptr = _load_ptr(block_table_ptrs + group_id, tl.int32)
    block_table_stride = tl.load(block_table_strides + group_id)
    kv_block_size = tl.load(block_sizes + group_id)
    mapping_enabled = tl.load(slot_mapping_enabled + group_id)
    if CP_SIZE != 1:
        sharded = tl.load(dcp_sharded + group_id)

    req_state_idx = tl.load(idx_mapping + batch_idx)
    # idx_mapping == -1 marks a dummy (or CUDA-graph padding) request that owns
    # no blocks: never read its block-table row and emit PAD for its tokens.
    is_real_req = req_state_idx >= 0
    start_idx = tl.load(query_start_loc + batch_idx)
    end_idx = tl.load(query_start_loc + batch_idx + 1)
    for i in range(start_idx, end_idx, TRITON_BLOCK_SIZE):
        offset = i + tl.arange(0, TRITON_BLOCK_SIZE)
        positions = tl.load(pos + offset, mask=offset < end_idx, other=0)

        if CP_SIZE == 1:
            # Common case: Context parallelism is not used.
            local_positions = positions
            is_local = True
        else:
            # Context parallelism is used.
            virtual_block_size = kv_block_size * CP_SIZE
            virtual_block_indices = positions // virtual_block_size
            virtual_block_offsets = positions % virtual_block_size
            is_local = virtual_block_offsets // CP_INTERLEAVE % CP_SIZE == cp_rank
            rounds = virtual_block_offsets // (CP_INTERLEAVE * CP_SIZE)
            remainder = virtual_block_offsets % CP_INTERLEAVE
            local_offsets = rounds * CP_INTERLEAVE + remainder
            local_positions = virtual_block_indices * kv_block_size + local_offsets
            local_positions = tl.where(sharded, local_positions, positions)
            is_local = ~sharded | is_local

        block_indices = tl.where(mapping_enabled, local_positions // kv_block_size, 0)
        block_offsets = local_positions % kv_block_size
        block_numbers = tl.load(
            block_table_ptr + req_state_idx * block_table_stride + block_indices,
            mask=is_local & is_real_req,
            other=0,
        )
        slot_ids = block_numbers * kv_block_size + block_offsets
        if CP_SIZE != 1:
            slot_ids = tl.where(is_local, slot_ids, PAD_ID)

        slot_ids = tl.where(mapping_enabled & is_real_req, slot_ids, PAD_ID)
        tl.store(slot_mapping_ptr + offset, slot_ids, mask=offset < end_idx)


_GATHER_BLOCK_TABLES_LAUNCHER = FastTritonLauncher(
    _gather_block_tables_kernel,
    constexpr_names=("MASK_SLIDING_WINDOW", "BLOCK_SIZE"),
)
_COMPUTE_SLOT_MAPPINGS_LAUNCHER = FastTritonLauncher(
    _compute_slot_mappings_kernel,
    constexpr_names=(
        "CP_SIZE",
        "CP_INTERLEAVE",
        "PAD_ID",
        "TRITON_BLOCK_SIZE",
    ),
)
