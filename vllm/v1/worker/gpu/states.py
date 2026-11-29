# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import deque
import os

import numpy as np
import torch

from vllm.v1.worker.gpu.buffer_utils import (
    StagedWriteTensor,
    UvaBackedTensor,
    _cached_sm80_ext,
)


_USE_DIRECT_UVA_ALL_TOKENS = os.environ.get("VLLM_DIRECT_UVA_TOKENS", "1") != "0"


class RequestState:
    def __init__(
        self,
        max_num_reqs: int,
        max_model_len: int,
        max_num_batched_tokens: int,
        num_speculative_steps: int,
        vocab_size: int,
        device: torch.device,
        num_prefill_lookahead: int = 1,
        use_dense_all_token_ids: bool = False,
    ):
        self.max_num_reqs = max_num_reqs
        self.max_model_len = max_model_len
        self.max_num_batched_tokens = max_num_batched_tokens
        self.num_speculative_steps = num_speculative_steps
        self.vocab_size = vocab_size
        self.device = device

        self.req_id_to_index: dict[str, int] = {}
        self.index_to_req_id: dict[int, str] = {}
        # FIFO free-slot queue maximizes reuse distance so freed rows are
        # quiescent (>= 4 steps since last GPU touch) before direct UVA writes.
        self.free_indices: deque[int] = deque(range(max_num_reqs))
        self._step_counter: int = 0
        self._slot_freed_step = np.full(max_num_reqs, -1000, dtype=np.int64)

        # NOTE(woosuk): This tensor can be extremely large (e.g., several GBs)
        # depending on the configured max_num_reqs and max_model_len.
        # To save GPU memory, we use UVA instead of GPU by default, but
        # ngram_gpu and suffix decoding benefit from dense device residency because
        # they scan active rows repeatedly during proposal.
        self.all_token_ids = StagedWriteTensor(
            (self.max_num_reqs, self.max_model_len),
            dtype=torch.int32,
            device=device,
            uva_instead_of_gpu=not use_dense_all_token_ids,
        )
        # NOTE(woosuk): Distinguish clearly between prompt_len and prefill_len:
        # - prompt_len: Number of tokens in the user-provided prompt.
        # - prefill_len: Number of tokens passed into the model runner.
        #   This can include the prompt and additional partial output tokens,
        #   so prefill_len >= prompt_len.
        # Usually, prefill_len equals prompt_len, but in cases such as resumption after
        # preemption, prefill_len may be greater. Differentiating between these values
        # is crucial, as certain features such as prompt logprobs or frequency penalties
        # must treat prompt and output tokens separately.
        self.prompt_len = UvaBackedTensor(self.max_num_reqs, dtype=torch.int32)
        self.prefill_len = UvaBackedTensor(self.max_num_reqs, dtype=torch.int32)
        self._prompt_len_dirty = False
        self._prefill_len_dirty = False
        self._static_prefill_dirty = True
        # total_len = prompt_len + output_len. It grows as the request progresses.
        self.total_len = StagedWriteTensor(
            self.max_num_reqs, dtype=torch.int32, device=device
        )

        # Number of computed tokens.
        self.num_computed_prefill_tokens = np.zeros(self.max_num_reqs, dtype=np.int32)
        self.num_computed_tokens = StagedWriteTensor(
            self.max_num_reqs, dtype=torch.int32, device=device
        )
        # Optimistic CPU mirror of num_computed_tokens (upper bound on GPU value).
        self.num_computed_tokens_np = np.zeros(self.max_num_reqs, dtype=np.int32)

        # Last sampled tokens.
        self.last_sampled_tokens = torch.zeros(
            self.max_num_reqs, 1, dtype=torch.int64, device=device
        )

        # Max total seq length (prompt_len + max_tokens).
        self.max_seq_len = np.zeros(self.max_num_reqs, dtype=np.int32)

        # Draft tokens.
        self.draft_tokens = torch.zeros(
            self.max_num_reqs,
            self.num_speculative_steps,
            dtype=torch.int64,
            device=device,
        )

        self.next_prefill_tokens = torch.zeros(
            num_prefill_lookahead, self.max_num_reqs, dtype=torch.int32, device=device
        )

    @property
    def num_reqs(self) -> int:
        return len(self.req_id_to_index)

    def advance_step(self) -> None:
        self._step_counter += 1

    def add_request(
        self,
        req_id: str,
        prompt_len: int,
        all_token_ids: list[int],
        num_computed_tokens: int,
        max_tokens: int,
    ) -> None:
        assert len(self.free_indices) > 0, "No free indices"
        req_idx = self.free_indices.popleft()
        self.req_id_to_index[req_id] = req_idx
        self.index_to_req_id[req_idx] = req_id

        self.max_seq_len[req_idx] = prompt_len + max_tokens
        if self.prompt_len.np[req_idx] != prompt_len:
            self.prompt_len.np[req_idx] = prompt_len
            self._prompt_len_dirty = True
        prefill_len = len(all_token_ids)
        assert prefill_len >= prompt_len, (
            f"prefill_len {prefill_len} < prompt_len {prompt_len}"
        )
        if self.prefill_len.np[req_idx] != prefill_len:
            self.prefill_len.np[req_idx] = prefill_len
            self._prefill_len_dirty = True
            self._static_prefill_dirty = True
        self.total_len.stage_write_elem(req_idx, prefill_len)
        if not (
            _USE_DIRECT_UVA_ALL_TOKENS
            and (self._step_counter - int(self._slot_freed_step[req_idx])) >= 4
            and self.all_token_ids.write_uva_direct(req_idx, 0, all_token_ids)
        ):
            self.all_token_ids.stage_write(req_idx, 0, all_token_ids)
        self.num_computed_prefill_tokens[req_idx] = num_computed_tokens
        self.num_computed_tokens_np[req_idx] = num_computed_tokens
        self.num_computed_tokens.stage_write_elem(req_idx, num_computed_tokens)

        if self.num_speculative_steps > 0:
            self.draft_tokens[req_idx].zero_()

    def apply_staged_writes(self) -> None:
        if self._prompt_len_dirty:
            self.prompt_len.copy_to_uva()
            self._prompt_len_dirty = False
        if self._prefill_len_dirty:
            self.prefill_len.copy_to_uva()
            self._prefill_len_dirty = False
        tl = self.total_len
        nct = self.num_computed_tokens
        if (
            self.device.type == "cuda"
            and len(tl._staged_write_indices) == 1
            and len(nct._staged_write_indices) == 1
            and tl._staged_write_len == 1
            and nct._staged_write_len == 1
            and len(tl._staged_write_contents) == 1
            and len(nct._staged_write_contents) == 1
            and tl._staged_write_starts[0] == 0
            and nct._staged_write_starts[0] == 0
            and not tl._staged_write_chunks
            and not nct._staged_write_chunks
            and (ext := _cached_sm80_ext()) is not None
            and hasattr(ext, "write_two_i32")
        ):
            ext.write_two_i32(
                tl.gpu,
                tl._staged_write_indices[0],
                tl._staged_write_contents[0],
                nct.gpu,
                nct._staged_write_indices[0],
                nct._staged_write_contents[0],
            )
            tl.clear_staged_writes()
            nct.clear_staged_writes()
        else:
            tl.apply_write()
            nct.apply_write()
        self.all_token_ids.apply_write()

    def remove_request(self, req_id: str) -> int | None:
        """Return the freed slot index, or None if the request was not found."""
        req_idx = self.req_id_to_index.pop(req_id, None)
        if req_idx is None:
            return None
        self.index_to_req_id.pop(req_idx, None)
        self._slot_freed_step[req_idx] = self._step_counter
        self.free_indices.append(req_idx)
        return req_idx
