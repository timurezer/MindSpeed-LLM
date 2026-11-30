# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Chunk plan invariants for the bnb dequantize patch (``--bnb-dequant-patch``).

The prebuilt AscendC kernel in libbitsandbytes_npu.so launches with a fixed
blockDim=40 and does not guard blocks with blockIdx >= coreNum, so a kernel
call with fewer than 1561 64-element packages writes out of bounds.
``_plan_dequant_chunks`` must therefore guarantee for every kernel call:

* at least 1561 * 64 = 99904 elements (MIN_CHUNK = 102400), and
* full chunks are multiples of 2560 (= 40 packages of blocksize 64), keeping
  coreNum exactly 40 and the A/absmax slice pointers 32-byte aligned.
"""

import pytest

bnb = pytest.importorskip("bitsandbytes")

from mindspeed_llm.tasks.checkpoint.patch_bnb import _plan_dequant_chunks

MIN_CHUNK = 102400
BLOCKSIZE = 64
# The kernel's ghost-block guard fails below 1561 packages.
MIN_PACKAGES = 1561


def _kernel_calls(n, chunks, chunk_numel):
    """Element counts of the dequantize kernel calls implied by the plan."""
    calls = []
    for start in range(0, n, chunk_numel):
        calls.append(min(start + chunk_numel, n) - start)
    assert len(calls) == chunks
    return calls


@pytest.mark.parametrize("n", [
    1, 64, 99903, 99904, MIN_CHUNK - 1, MIN_CHUNK,
    MIN_CHUNK + 1, 2 * MIN_CHUNK - 1, 2 * MIN_CHUNK,
    16 * 1024 * 1024 - 1, 16 * 1024 * 1024, 16 * 1024 * 1024 + 1,
    128 * 1024 * 1024,  # multi-chunk regime
    64 * 2048 * 2048,   # w1/w2 scale of one full expert weight
    8 * 2048 * 4096,    # per-expert-chunk slice scale
])
def test_chunk_plan_keeps_every_kernel_call_above_the_ghost_block_floor(n):
    chunks, chunk_numel = _plan_dequant_chunks(n)
    assert chunks >= 1
    assert chunk_numel >= 1
    if chunks == 1:
        # Single full-size call: identical to the stock path, the patch does
        # not reshape it (real dequantize inputs are >> MIN_CHUNK anyway).
        assert chunk_numel == n
        return
    for call_numel in _kernel_calls(n, chunks, chunk_numel):
        packages = -(-call_numel // BLOCKSIZE)
        assert packages >= MIN_PACKAGES, (
            f"n={n}: kernel call of {call_numel} elements has only {packages} packages"
        )


def test_single_call_below_min_chunk():
    for n in (1, 99904, MIN_CHUNK):
        assert _plan_dequant_chunks(n) == (1, n)


def test_full_chunks_are_aligned_to_40_packages():
    for n in (MIN_CHUNK + 1, 16 * 1024 * 1024 + 1, 128 * 1024 * 1024, 64 * 2048 * 2048):
        chunks, chunk_numel = _plan_dequant_chunks(n)
        if chunks > 1:
            assert chunk_numel % 2560 == 0
            assert (chunk_numel * 4) % 32 == 0  # fp32 staging buffer is 32-byte aligned


def test_chunk_count_capped_at_128():
    chunks, _ = _plan_dequant_chunks(64 * 2048 * 2048)
    assert chunks <= 128


def test_plan_covers_exactly_n():
    for n in (MIN_CHUNK + 1, 2 * MIN_CHUNK + 12345, 16 * 1024 * 1024 - 7, 128 * 1024 * 1024 + 640):
        chunks, chunk_numel = _plan_dequant_chunks(n)
        assert chunks * chunk_numel >= n
        assert (chunks - 1) * chunk_numel < n
        assert sum(_kernel_calls(n, chunks, chunk_numel)) == n
