# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.triton_fast_launch import FastTritonLauncher


@triton.jit
def _argmax_partial(
    X,
    PV,
    PI,
    N: tl.constexpr,
    SX: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + row.to(tl.int64) * SX + col, col < N, float("-inf"))
    value = value.to(tl.float32)
    # NaN breaks tl.argmax index bounds, as in the rejection sampler.
    value = tl.where(value != value, float("-inf"), value)
    index = tl.argmax(value, axis=0)
    tl.store(PV + row * SPLITS + part, tl.max(value, axis=0))
    tl.store(PI + row * SPLITS + part, part * BLOCK + index)


@triton.jit
def _argmax_finish(PV, PI, OUT, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    value = tl.load(PV + row * SPLITS + col, col < SPLITS, float("-inf"))
    part = tl.argmax(value, axis=0)
    tl.store(OUT + row, tl.load(PI + row * SPLITS + part).to(tl.int64))


_SAMPLER_EXT_UNSET = object()
_SAMPLER_EXT = _SAMPLER_EXT_UNSET


def _get_sampler_ext():
    global _SAMPLER_EXT
    if _SAMPLER_EXT is _SAMPLER_EXT_UNSET:
        from vllm.v1.worker.gpu._v1_sampler_ops import get_sampler_ext

        _SAMPLER_EXT = get_sampler_ext()
    return _SAMPLER_EXT


def greedy_argmax(logits: torch.Tensor) -> torch.Tensor:
    """``logits.argmax(dim=-1)`` over a large vocabulary, split across CTAs.

    Ties resolve to the first index. NaN logits are treated as -inf, so a row
    with NaN may differ from ``torch.argmax``, which returns the NaN's index.
    """
    if (
        not logits.is_cuda
        or torch.version.hip is not None
        or logits.dtype not in (torch.bfloat16, torch.float32)
        or logits.ndim != 2
        or logits.stride(1) != 1
        or logits.shape[1] < 4096
    ):
        return logits.argmax(dim=-1)
    rows, vocab = logits.shape
    if rows == 0:
        return torch.empty(0, dtype=torch.int64, device=logits.device)
    if (ext := _get_sampler_ext()) is not None:
        return ext.fast_greedy_argmax(logits, None)
    out = torch.empty(rows, dtype=torch.int64, device=logits.device)
    block = 4096
    splits = triton.cdiv(vocab, block)
    values = torch.empty((rows, splits), dtype=torch.float32, device=logits.device)
    indices = torch.empty((rows, splits), dtype=torch.int32, device=logits.device)
    _ARGMAX_PARTIAL_LAUNCHER.launch_on_device(
        rows,
        splits,
        1,
        logits.device,
        logits,
        values,
        indices,
        vocab,
        logits.stride(0),
        splits,
        block,
    )
    _ARGMAX_FINISH_LAUNCHER.launch_on_device(
        rows,
        1,
        1,
        logits.device,
        values,
        indices,
        out,
        splits,
        triton.next_power_of_2(splits),
    )
    return out


_ARGMAX_PARTIAL_LAUNCHER = FastTritonLauncher(
    _argmax_partial,
    constexpr_names=("N", "SX", "SPLITS", "BLOCK"),
    compile_kwargs={"num_warps": 4},
)
_ARGMAX_FINISH_LAUNCHER = FastTritonLauncher(
    _argmax_finish,
    constexpr_names=("SPLITS", "BLOCK"),
    compile_kwargs={"num_warps": 1},
)
