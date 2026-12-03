# 修改 ascend-toolkit 路径
source /usr/local/Ascend/ascend-toolkit/set_env.sh

# The bnb NPU quantizer keeps large transients reserved; expandable segments
# return them between tensors (without it the conversion can OOM).
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

python convert_ckpt_v2.py \
  --load-model-type hf \
  --save-model-type mg \
  --model-type-hf deepseek4 \
  --load-dir ./model_from_hf/deepseek4_flash_hf/ \
  --save-dir ./model_weights/deepseek4_flash_mcore_nf4/ \
  --target-tensor-parallel-size 1 \
  --target-pipeline-parallel-size 2 \
  --target-expert-parallel-size 4 \
  --moe-grouped-gemm \
  --noop-layers 43 \
  --qlora-nf4

# Converts the bf16 HF model into an mcore checkpoint with NF4-quantized
# (bitsandbytes) weights for QLoRA training with
# qlora_finetune_deepseek4_flash_4k_A3_ptd.sh (same TP1/PP2/EP4 layout).
# --qlora-nf4 requires --transformer-impl local (the default).
