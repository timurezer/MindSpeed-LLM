# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""NF4 key contract of ``DeepSeek4Hf2MgConvert._store_weight`` (``--qlora-nf4``).

With qlora-nf4 enabled, every stored weight must land in the checkpoint as
packed uint8 data plus the bitsandbytes quant-state sidecar keys that
``_load_bnb_nf4_weight`` (tasks/posttrain/lora/qlora.py) reads back:

* ``<key>``                                packed uint8 data
* ``<key>.absmax``                         fp32 block scales
* ``<key>.quant_map``                      nf4 codebook
* ``<key>.quant_state.bitsandbytes__nf4``  packed quant state

Without qlora-nf4 the weight must be stored as an untouched bf16 clone and
no sidecar keys must appear.

Requires NPU: the nf4 packing runs on the device (Params4bit(...).to('npu')).
"""

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")

if not hasattr(torch, "npu"):
    pytest.skip("DeepSeek4Hf2MgConvert._store_weight packs nf4 on the npu device",
                allow_module_level=True)

from mindspeed_llm.tasks.checkpoint.convert_ckpt_deepseek4 import DeepSeek4Hf2MgConvert


def _make_converter(qlora_nf4):
    """Bare instance: _store_weight only reads self.qlora_nf4."""
    conv = object.__new__(DeepSeek4Hf2MgConvert)
    conv.qlora_nf4 = qlora_nf4
    return conv


def test_nf4_store_writes_packed_uint8_and_quant_state_keys():
    conv = _make_converter(qlora_nf4=True)
    weight = torch.randn(64, 64, dtype=torch.bfloat16)
    state_dict = {}
    conv._store_weight(state_dict, "layer.weight", weight)

    packed = state_dict["layer.weight"]
    assert packed.dtype == torch.uint8
    assert packed.numel() * 2 == weight.numel()  # two nf4 codes per byte

    for sidecar in ("absmax", "quant_map", "quant_state.bitsandbytes__nf4"):
        assert f"layer.weight.{sidecar}" in state_dict, state_dict.keys()
    # the bnb npu build stores block scales in the input dtype
    assert state_dict["layer.weight.absmax"].dtype == torch.bfloat16
    assert state_dict["layer.weight.quant_map"].dtype == torch.float32


def test_nf4_roundtrip_matches_input_within_quantization_noise():
    conv = _make_converter(qlora_nf4=True)
    weight = torch.randn(256, 128, dtype=torch.bfloat16)
    state_dict = {}
    conv._store_weight(state_dict, "w", weight)

    restored = bnb.nn.Params4bit.from_prequantized(
        data=state_dict["w"],
        quantized_stats={
            k[len("w."):]: v for k, v in state_dict.items() if k.startswith("w.")
        },
        requires_grad=False,
        device="npu",
    )
    dequant = bnb.functional.dequantize_4bit(restored.data, restored.quant_state).cpu()
    assert dequant.shape == weight.shape
    # nf4 is lossy (~5-10% relative for gaussian data) but must not be garbage
    rel_err = (dequant.float() - weight.float()).norm() / weight.float().norm()
    assert rel_err < 0.15


def test_plain_store_keeps_bf16_clone_and_no_sidecar_keys():
    conv = _make_converter(qlora_nf4=False)
    weight = torch.randn(64, 64, dtype=torch.bfloat16)
    state_dict = {}
    conv._store_weight(state_dict, "layer.weight", weight)

    stored = state_dict["layer.weight"]
    assert stored.dtype == torch.bfloat16
    assert torch.equal(stored, weight)
    stored[0, 0] += 1  # stored must be a clone, not a view of the source
    assert not torch.equal(stored, weight)
    assert list(state_dict.keys()) == ["layer.weight"]
