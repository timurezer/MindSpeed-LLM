# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""ndim-aware shape exchange of ``communicate_shapes_in_mhc`` (NOPAD p2p fix).

With --no-pad-to-seq-lengths the pipeline stages exchange boundary-tensor
shapes via ``_communicate_shapes``, whose shape buffer is hardcoded to 3
elements. mHC boundary tensors are 4-D ``[s, b, hc_mult, hidden]``, so the
receiver used to allocate a wrong 3-D buffer and crash in hc_pre. The mHC
patch sizes the buffer by the boundary tensor's ndim: 4 with ``--enable-mhc``,
3 otherwise. These tests stub the distributed layer and verify the exchanged
shape tensors on both the ring-exchange and the P2POp path.
"""

from types import SimpleNamespace

import pytest
import torch

from mindspeed_llm.tasks.models.transformer.deepseek4 import mhc


@pytest.fixture
def stub_cpu_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)


@pytest.fixture
def stub_pipeline_ranks(monkeypatch):
    monkeypatch.setattr(
        mhc.p2p_communication, "get_pipeline_model_parallel_prev_rank", lambda: 0
    )
    monkeypatch.setattr(
        mhc.p2p_communication, "get_pipeline_model_parallel_next_rank", lambda: 1
    )
    monkeypatch.setattr(
        mhc.p2p_communication, "get_pipeline_model_parallel_group", lambda: None
    )


def _config(use_ring_exchange_p2p):
    return SimpleNamespace(use_ring_exchange_p2p=use_ring_exchange_p2p)


def _set_enable_mhc(monkeypatch, enabled):
    monkeypatch.setattr(mhc, "get_args", lambda: SimpleNamespace(enable_mhc=enabled))


class _FakeP2POp:
    """P2POp construction checks the default process group; we only need the
    tensor each op carries, so record it without touching torch.distributed."""

    def __init__(self, op, tensor, peer):
        self.op = op
        self.tensor = tensor
        self.peer = peer


def _ring_exchange_copy(**kwargs):
    """Fake ring exchange: each rank's send tensor is delivered to the peer's
    recv tensor, so the receiver sees the sender's full shape."""
    send_prev = kwargs["tensor_send_prev"]
    send_next = kwargs["tensor_send_next"]
    recv_prev = kwargs["tensor_recv_prev"]
    recv_next = kwargs["tensor_recv_next"]
    assert send_prev is not None and send_next is not None
    assert send_prev.numel() == recv_prev.numel() if recv_prev is not None else True
    assert send_next.numel() == recv_next.numel() if recv_next is not None else True
    if recv_prev is not None:
        recv_prev.copy_(send_prev)
    if recv_next is not None:
        recv_next.copy_(send_next)


def test_shape_exchange_carries_4d_mhc_boundary_tensor(stub_cpu_device, stub_pipeline_ranks, monkeypatch):
    _set_enable_mhc(monkeypatch, True)
    monkeypatch.setattr(torch.distributed, "ring_exchange", _ring_exchange_copy, raising=False)

    send_prev = torch.zeros(4, 2, 4, 32)  # [s, b, hc_mult, hidden]
    send_next = torch.zeros(3, 2, 4, 32)
    recv_prev_shape, recv_next_shape = mhc.communicate_shapes_in_mhc(
        send_next, send_prev, recv_prev=True, recv_next=True, config=_config(True)
    )
    assert recv_prev_shape == list(send_prev.size())
    assert recv_next_shape == list(send_next.size())
    assert len(recv_next_shape) == 4


def test_shape_exchange_stays_3d_without_mhc(stub_cpu_device, stub_pipeline_ranks, monkeypatch):
    _set_enable_mhc(monkeypatch, False)
    monkeypatch.setattr(torch.distributed, "ring_exchange", _ring_exchange_copy, raising=False)

    send_next = torch.zeros(3, 2, 32)  # [s, b, hidden]
    recv_prev_shape, recv_next_shape = mhc.communicate_shapes_in_mhc(
        send_next, None, recv_prev=False, recv_next=True, config=_config(True)
    )
    assert recv_next_shape == list(send_next.size())
    assert len(recv_next_shape) == 3
    assert recv_prev_shape == [0, 0, 0]


def test_p2pop_path_allocates_ndim_sized_buffers(stub_cpu_device, stub_pipeline_ranks, monkeypatch):
    _set_enable_mhc(monkeypatch, True)
    monkeypatch.setattr(torch.distributed, "P2POp", _FakeP2POp)

    captured = []
    def fake_batch_isend_irecv(ops):
        captured.extend(ops)
        return []
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", fake_batch_isend_irecv)

    send_next = torch.zeros(4, 2, 4, 32)
    recv_prev_shape, recv_next_shape = mhc.communicate_shapes_in_mhc(
        send_next, None, recv_prev=False, recv_next=True, config=_config(False)
    )
    # recv buffer sized by ndim (4 with mHC), not the hardcoded 3 of stock
    assert len(recv_next_shape) == 4
    assert recv_prev_shape == [0, 0, 0, 0]
    for op in captured:
        assert op.tensor.numel() == 4


def test_p2pop_path_stays_3d_without_mhc(stub_cpu_device, stub_pipeline_ranks, monkeypatch):
    _set_enable_mhc(monkeypatch, False)
    monkeypatch.setattr(torch.distributed, "P2POp", _FakeP2POp)

    captured = []
    def fake_batch_isend_irecv(ops):
        captured.extend(ops)
        return []
    monkeypatch.setattr(torch.distributed, "batch_isend_irecv", fake_batch_isend_irecv)

    send_next = torch.zeros(3, 2, 32)
    _, recv_next_shape = mhc.communicate_shapes_in_mhc(
        send_next, None, recv_prev=False, recv_next=True, config=_config(False)
    )
    assert len(recv_next_shape) == 3
    for op in captured:
        assert op.tensor.numel() == 3
