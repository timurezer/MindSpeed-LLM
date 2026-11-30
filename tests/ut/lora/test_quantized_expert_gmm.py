# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Chunk dispatcher of ``quantized_expert_gmm`` (``--expert-chunk-size``).

With --expert-chunk-size E the local experts of an nf4 GroupedMLP weight are
processed in chunks of E: per-chunk packed-data/absmax slices become cheap
per-chunk QuantStates, empty chunks (no routed tokens) are skipped, and chunk
outputs are concatenated back in permuted-token order. Without the argument
(or E >= num_local_experts) a single full-weight QuantizedExpertGMMFunction
call is used. QuantizedExpertGMMFunction.apply is stubbed here; the tests
check the slicing, QuantState metadata and skip/concat logic only.
"""

from types import SimpleNamespace

import pytest
import torch

try:
    from mindspeed_llm.tasks.posttrain.lora import qlora
except Exception as exc:  # megatron / mindspeed ops / bnb stack unavailable
    pytest.skip(f"qlora module cannot be imported here: {exc}", allow_module_level=True)

from bitsandbytes.utils import QuantState

E, D1, D2, BLOCKSIZE = 4, 128, 64, 64
PER_EXPERT_NUMEL = D1 * D2


def _make_weight():
    data = torch.arange(E * PER_EXPERT_NUMEL // 2, dtype=torch.uint8).reshape(-1)
    absmax = torch.ones(E * PER_EXPERT_NUMEL // BLOCKSIZE, dtype=torch.float32)
    qs = QuantState(
        absmax=absmax, shape=(E, D1, D2), dtype=torch.bfloat16,
        blocksize=BLOCKSIZE, quant_type="nf4",
    )
    return SimpleNamespace(data=data, quant_state=qs)


class ApplyRecorder:
    def __init__(self):
        self.calls = []

    def apply(self, x, weight_data, quant_state, tokens_per_expert):
        self.calls.append((x, weight_data, quant_state, tokens_per_expert))
        return x


def _patch_apply(monkeypatch, recorder):
    monkeypatch.setattr(
        qlora.QuantizedExpertGMMFunction, "apply", staticmethod(recorder.apply)
    )


def _run(monkeypatch, recorder, x, tokens_per_expert, chunk):
    _patch_apply(monkeypatch, recorder)
    monkeypatch.setattr(qlora, "expert_chunk_size", lambda: chunk)
    return qlora.quantized_expert_gmm(x, _make_weight(), torch.tensor(tokens_per_expert))


def test_full_weight_call_without_chunk(monkeypatch):
    recorder = ApplyRecorder()
    x = torch.zeros(6, 16)
    out = _run(monkeypatch, recorder, x, [1, 2, 0, 3], chunk=0)
    assert len(recorder.calls) == 1
    call_x, call_data, call_qs, _ = recorder.calls[0]
    assert call_qs.shape == (E, D1, D2)
    assert call_data.numel() == E * PER_EXPERT_NUMEL // 2
    assert out is call_x


def test_chunk_larger_than_expert_count_falls_back_to_full(monkeypatch):
    recorder = ApplyRecorder()
    x = torch.zeros(6, 16)
    _run(monkeypatch, recorder, x, [1, 2, 0, 3], chunk=E)
    assert len(recorder.calls) == 1
    assert recorder.calls[0][2].shape == (E, D1, D2)


def test_chunked_slices_and_quantstate_metadata(monkeypatch):
    recorder = ApplyRecorder()
    tokens = [3, 1, 0, 2]  # bounds: 3, 4, 4, 6
    x = torch.arange(6 * 16, dtype=torch.float32).reshape(6, 16)
    out = _run(monkeypatch, recorder, x, tokens, chunk=2)

    # chunks [0,2) and [2,4): both non-empty
    assert len(recorder.calls) == 2
    expected_slices = [(0, 4), (4, 6)]
    for call, (start, end) in zip(recorder.calls, expected_slices):
        call_x, call_data, call_qs, call_tpe = call
        assert torch.equal(call_x, x[start:end])
        assert call_qs.shape == (2, D1, D2)
        assert call_qs.dtype == torch.bfloat16
        assert call_qs.quant_type == "nf4"
        assert call_qs.blocksize == BLOCKSIZE
    assert torch.equal(recorder.calls[0][3], torch.tensor([3, 1]))
    assert torch.equal(recorder.calls[1][3], torch.tensor([0, 2]))
    # outputs concatenate back in permuted-token order
    assert torch.equal(out, x)


def test_empty_chunks_are_skipped(monkeypatch):
    recorder = ApplyRecorder()
    tokens = [0, 0, 2, 3]  # bounds: 0, 0, 2, 5 -> chunk [0,1] is empty
    x = torch.arange(5 * 16, dtype=torch.float32).reshape(5, 16)
    out = _run(monkeypatch, recorder, x, tokens, chunk=2)

    assert len(recorder.calls) == 1
    call_x, _, call_qs, _ = recorder.calls[0]
    assert torch.equal(call_x, x[0:5])
    assert call_qs.shape == (2, D1, D2)
    # single surviving chunk is returned directly, not torch.cat-ed
    assert out is call_x


def test_per_expert_absmax_slice_offsets(monkeypatch):
    recorder = ApplyRecorder()
    tokens = [1, 1, 1, 1]
    x = torch.zeros(4, 16)
    _run(monkeypatch, recorder, x, tokens, chunk=2)

    absmax_len = 2 * PER_EXPERT_NUMEL // BLOCKSIZE
    packed_len = 2 * PER_EXPERT_NUMEL // 2
    for call_data, call_qs, _, _ in [(c[1], c[2], c[0], c[3]) for c in recorder.calls]:
        assert call_data.numel() == packed_len
        assert call_qs.absmax.numel() == absmax_len
