#!/usr/bin/env bash
# QLoRA fine-tuning example (4-bit quantization) with DeepSpeed ZeRO-2.
#
# QLoRA reduces memory requirements by ~4x, enabling fine-tuning of
# 7B+ models on consumer GPUs with 16-24 GB VRAM.
#
# Usage:
#   DATA_PATH=path/to/data.json bash scripts/train_qlora.sh
#
# Note: QLoRA is incompatible with ZeRO-3 and FSDP. Use ZeRO-2.
#
# Environment variables:
#   DATA_PATH         - Path to training data JSON (default: data/dummy_conversation.json)
#   DEEPSPEED_CONFIG  - Path to DeepSpeed config (default: config/deepspeed/zero2.json)
#   OUTPUT_DIR        - Output directory (default: ./checkpoints_qlora)
#   MODEL_PATH        - Model to fine-tune (default: lmsys/vicuna-7b-v1.5)

set -euo pipefail

DATA_PATH="${DATA_PATH:-data/dummy_conversation.json}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-config/deepspeed/zero2.json}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints_qlora}"
MODEL_PATH="${MODEL_PATH:-lmsys/vicuna-7b-v1.5}"

deepspeed scripts/train.py \
    --model_name_or_path "$MODEL_PATH" \
    --lora_r 8 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --data_path "$DATA_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --num_train_epochs 3 \
    --fp16 True \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 1 \
    --evaluation_strategy "steps" \
    --eval_steps 100 \
    --save_strategy "steps" \
    --save_steps 200 \
    --save_total_limit 2 \
    --learning_rate 2e-5 \
    --weight_decay 0.0 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --model_max_length 2048 \
    --q_lora True \
    --deepspeed "$DEEPSPEED_CONFIG" \
    --gradient_checkpointing True \
    --flash_attn False
