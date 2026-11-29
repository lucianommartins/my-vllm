# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import random

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.sample.gumbel import apply_temperature
from vllm.v1.worker.gpu.sample.min_p import apply_min_p

NO_LOGPROBS = -1
_INT64_SIGN_OFFSET = 1 << 63
_getrandbits = random.getrandbits


class SamplingStates:
    def __init__(self, max_num_reqs: int, vocab_size: int):
        self.max_num_reqs = max_num_reqs
        self.vocab_size = vocab_size

        self.temperature = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.top_k = UvaBackedTensor(max_num_reqs, dtype=torch.int32)
        self.top_p = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.min_p = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.seeds = UvaBackedTensor(max_num_reqs, dtype=torch.int64)
        # Tracks whether `seed` was set explicitly by the user, so callers
        # can fall back from RNG paths that don't honor per-request seeds.
        self.seeds_set = np.zeros(max_num_reqs, dtype=bool)

        # Initialize top_k and top_p manually because 0 is an invalid value for them.
        self.top_k.np.fill(self.vocab_size)
        self.top_k.copy_to_uva()
        self.top_p.np.fill(1.0)
        self.top_p.copy_to_uva()

        self.num_logprobs = np.empty(self.max_num_reqs, dtype=np.int32)
        # -1 means no logprobs are requested.
        self.num_logprobs.fill(NO_LOGPROBS)
        self._has_any_logprobs = False
        self.epoch = 0
        self._dirty_mask = 0
        self._static_dirty_mask = 0x1F
        self._uva_buffers = (
            self.temperature,
            self.top_p,
            self.top_k,
            self.min_p,
            self.seeds,
        )
        self._py_temp = [0.0] * max_num_reqs
        self._py_top_p = [1.0] * max_num_reqs
        self._py_top_k = [self.vocab_size] * max_num_reqs
        self._py_min_p = [0.0] * max_num_reqs
        self._py_seeds = [0] * max_num_reqs
        self._py_seeds_set = [False] * max_num_reqs
        self._py_num_logprobs = [NO_LOGPROBS] * max_num_reqs

    def _set_uva(self, idx: int, req_idx: int, value: float | int) -> None:
        buf = self._uva_buffers[idx]
        if buf.np[req_idx] != value:
            buf.np[req_idx] = value
            bit = 1 << idx
            self._dirty_mask |= bit
            self._static_dirty_mask |= bit

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        self.epoch += 1
        temperature = sampling_params.temperature
        top_k = sampling_params.top_k
        top_p = sampling_params.top_p
        min_p = sampling_params.min_p
        if top_k <= 0 or top_k > self.vocab_size:
            top_k = self.vocab_size

        dirty = self._dirty_mask
        if self._py_temp[req_idx] != temperature:
            self._py_temp[req_idx] = temperature
            self.temperature.np[req_idx] = temperature
            dirty |= 1
        if self._py_top_p[req_idx] != top_p:
            self._py_top_p[req_idx] = top_p
            self.top_p.np[req_idx] = top_p
            dirty |= 2
        if self._py_top_k[req_idx] != top_k:
            self._py_top_k[req_idx] = top_k
            self.top_k.np[req_idx] = top_k
            dirty |= 4
        if self._py_min_p[req_idx] != min_p:
            self._py_min_p[req_idx] = min_p
            self.min_p.np[req_idx] = min_p
            dirty |= 8

        seed = sampling_params.seed
        is_seed_set = seed is not None
        if self._py_seeds_set[req_idx] != is_seed_set:
            self._py_seeds_set[req_idx] = is_seed_set
            self.seeds_set[req_idx] = is_seed_set
        if not is_seed_set:
            seed = _getrandbits(64) - _INT64_SIGN_OFFSET
        if self._py_seeds[req_idx] != seed:
            self._py_seeds[req_idx] = seed
            self.seeds.np[req_idx] = seed
            dirty |= 16
        self._dirty_mask = dirty
        self._static_dirty_mask |= dirty

        num_logprobs = sampling_params.logprobs
        if num_logprobs is None:
            num_logprobs = NO_LOGPROBS
        else:
            self._has_any_logprobs = True
            if num_logprobs == -1:
                num_logprobs = self.vocab_size
        if self._py_num_logprobs[req_idx] != num_logprobs:
            self._py_num_logprobs[req_idx] = num_logprobs
            self.num_logprobs[req_idx] = num_logprobs

        return temperature != 0.0 and (
            temperature != 1.0
            or min_p != 0.0
            or top_k != self.vocab_size
            or top_p != 1.0
        )

    def apply_staged_writes(self) -> None:
        mask = self._dirty_mask
        if not mask:
            return
        for idx, buf in enumerate(self._uva_buffers):
            if mask & (1 << idx):
                buf.copy_to_uva()
        self._dirty_mask = 0

    def apply_temperature(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> None:
        temp_np = self.temperature.np[idx_mapping_np]
        if np.all((temp_np == 0.0) | (temp_np == 1.0)):
            # No request requires temperature. Skip the kernel launch.
            return

        apply_temperature(logits, expanded_idx_mapping, self.temperature.gpu)

    def apply_min_p(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> None:
        if np.all(self.min_p.np[idx_mapping_np] == 0.0):
            # No request uses min_p. Skip the kernel launch.
            return
        apply_min_p(logits, expanded_idx_mapping, self.min_p.gpu)

    def get_top_k_top_p(
        self,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
        vocab_size: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, bool]:
        """Returns (top_k, top_p, has_topp_only_rows)."""
        top_k_np = self.top_k.np[idx_mapping_np]
        top_p_np = self.top_p.np[idx_mapping_np]
        do_top_k = np.any(top_k_np != self.vocab_size)
        do_top_p = np.any(top_p_np != 1.0)
        top_k = self.top_k.gpu[expanded_idx_mapping] if do_top_k else None
        top_p = self.top_p.gpu[expanded_idx_mapping] if do_top_p else None
        has_topp_only_rows = bool(
            do_top_p and np.any((top_k_np >= vocab_size) & (top_p_np < 1.0))
        )
        return top_k, top_p, has_topp_only_rows

    def apply_top_k_top_p(
        self,
        logits: torch.Tensor,
        expanded_idx_mapping: torch.Tensor,
        idx_mapping_np: np.ndarray,
    ) -> torch.Tensor:
        top_k, top_p, has_topp_only_rows = self.get_top_k_top_p(
            expanded_idx_mapping, idx_mapping_np, logits.shape[-1]
        )
        if top_k is None and top_p is None:
            return logits
        return apply_top_k_top_p(
            logits, top_k, top_p, has_topp_only_rows=has_topp_only_rows
        )

    def any_greedy(self, idx_mapping_np: np.ndarray) -> bool:
        return bool(np.any(self.temperature.np[idx_mapping_np] == 0.0))

    def any_explicit_seed(self, idx_mapping_np: np.ndarray) -> bool:
        return bool(np.any(self.seeds_set[idx_mapping_np]))

    def max_num_logprobs(self, idx_mapping_np: np.ndarray) -> int:
        if not self._has_any_logprobs:
            return NO_LOGPROBS
        return int(np.max(self.num_logprobs[idx_mapping_np]))
