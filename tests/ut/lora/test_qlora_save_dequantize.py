# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""``--qlora-save-dequantize`` state-dict contract of the QLoRA save paths.

Two implementations exist, and both are live in the DeepSeek-V4 QLoRA model:

* ``parallel_linear_save_to_state_dict_wrapper`` (tasks/posttrain/lora/qlora.py),
  patched onto ``ColumnParallelLinear`` / ``RowParallelLinear``. Non-mutating:
  with the flag on it writes the dequantized bf16 weight into the destination
  and leaves the module's ``Params4bit`` untouched.
* ``LinearNoTP._save_to_state_dict`` (core/tensor_parallel/layers.py), used by
  the DSA indexer (wq_b / wk / weights_proj) and the compressor. It replaces
  ``self.weight`` with the dequantized ``Parameter`` and does not restore it —
  see the mutation test below, which documents the current behavior.

With the flag off both save the packed uint8 data plus the bitsandbytes
quant-state sidecar keys that ``_load_from_state_dict`` reads back; the wrapper
roundtrip test closes that loop.

Requires NPU: nf4 quantization/dequantization runs on the device in the bnb
NPU build (same as test_deepseek4_qlora_store_weight.py).
"""

from types import SimpleNamespace

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")

if not hasattr(torch, "npu"):
    pytest.skip("nf4 quantization/dequantization runs on the npu device",
                allow_module_level=True)

try:
    from mindspeed_llm.tasks.posttrain.lora import qlora
except Exception as exc:  # megatron / mindspeed ops / bnb stack unavailable
    pytest.skip(f"qlora module cannot be imported here: {exc}", allow_module_level=True)

try:
    from mindspeed_llm.core.tensor_parallel import layers as msl_layers
except Exception as exc:
    pytest.skip(f"mindspeed_llm layers cannot be imported here: {exc}", allow_module_level=True)


def _fake_args(monkeypatch, module, qlora_save_dequantize):
    monkeypatch.setattr(
        module, "get_args",
        lambda: SimpleNamespace(qlora_save_dequantize=qlora_save_dequantize),
    )


def _quantized_weight(rows=64, cols=64):
    """Real nf4 Params4bit on npu, quantized from a known bf16 source."""
    source = torch.randn(rows, cols, dtype=torch.bfloat16)
    weight = bnb.nn.Params4bit(source, requires_grad=False, quant_type="nf4").to("npu")
    return source, weight


def _assert_dequantized_matches(saved, source):
    assert saved.dtype == torch.bfloat16
    assert saved.shape == source.shape
    # nf4 is lossy (~5-10% relative for gaussian data) but must not be garbage
    rel_err = (saved.float().cpu() - source.float()).norm() / source.float().norm()
    assert rel_err < 0.15


def _fake_save_fn(self, destination, prefix, keep_vars):
    """Mimics torch's Module._save_to_state_dict: stores the packed data."""
    destination[prefix + "weight"] = self.weight.data


def _fake_load_fn(self, state_dict, prefix, local_metadata, strict,
                  missing_keys, unexpected_keys, error_msgs):
    pass


def test_wrapper_save_dequantize_writes_plain_bf16_weight(monkeypatch):
    _fake_args(monkeypatch, qlora, qlora_save_dequantize=True)
    source, weight = _quantized_weight()
    self = SimpleNamespace(weight=weight)
    destination = {}

    wrapped = qlora.parallel_linear_save_to_state_dict_wrapper(_fake_save_fn)
    wrapped(self, destination, "", False)

    # dequantized weight replaces the packed data; no quant-state sidecars
    _assert_dequantized_matches(destination["weight"], source)
    assert not any(k.startswith("weight.") for k in destination)
    # non-mutating: the module weight stays the Params4bit
    assert self.weight is weight
    assert hasattr(self.weight, "quant_state")


def test_wrapper_default_save_writes_sidecars_and_load_roundtrips(monkeypatch):
    _fake_args(monkeypatch, qlora, qlora_save_dequantize=False)
    source, weight = _quantized_weight(256, 128)
    self = SimpleNamespace(weight=weight)
    destination = {}

    wrapped_save = qlora.parallel_linear_save_to_state_dict_wrapper(_fake_save_fn)
    wrapped_save(self, destination, "linear.", False)

    for sidecar in ("absmax", "quant_map", "quant_state.bitsandbytes__nf4"):
        assert f"linear.weight.{sidecar}" in destination, destination.keys()

    self2 = SimpleNamespace(weight=None)
    wrapped_load = qlora.parallel_linear_load_from_state_dict_wrapper(_fake_load_fn)
    wrapped_load(self2, destination, "linear.", {}, True, [], [], [])

    restored = self2.weight
    assert hasattr(restored, "quant_state")
    dequant = bnb.functional.dequantize_4bit(restored.data, restored.quant_state).cpu()
    _assert_dequantized_matches(dequant, source)


def _make_linenotp(weight):
    config = SimpleNamespace(params_dtype=torch.bfloat16, sequence_parallel=False)
    module = msl_layers.LinearNoTP(64, 64, config, bias=False)
    module.weight = weight
    return module


def test_linenotp_save_dequantize_writes_plain_weight(monkeypatch):
    _fake_args(monkeypatch, msl_layers, qlora_save_dequantize=True)
    source, weight = _quantized_weight()
    module = _make_linenotp(weight)
    destination = {}

    module._save_to_state_dict(destination, "", False)

    _assert_dequantized_matches(destination["weight"], source)
    assert not any(k.startswith("weight.") for k in destination)

    # current behavior: unlike the wrapper above, LinearNoTP replaces
    # self.weight with the dequantized Parameter and does not restore it, so
    # a module that keeps training after a mid-run save silently switches to
    # the plain bf16 matmul path. Documented here; candidate for a fix.
    assert not hasattr(module.weight, "quant_state")


def test_linenotp_default_save_writes_sidecars(monkeypatch):
    _fake_args(monkeypatch, msl_layers, qlora_save_dequantize=False)
    _, weight = _quantized_weight()
    module = _make_linenotp(weight)
    destination = {}

    module._save_to_state_dict(destination, "linear.", False)

    for sidecar in ("absmax", "quant_map", "quant_state.bitsandbytes__nf4"):
        assert f"linear.weight.{sidecar}" in destination, destination.keys()
    assert hasattr(module.weight, "quant_state")
