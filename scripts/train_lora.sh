#!/usr/bin/env bash
# LoRA fine-tuning example with DeepSpeed ZeRO-2.
#
# Usage:
#   DATA_PATH=path/to/data.json bash scripts/train_lora.sh
#
# Requires:
#   - GPU with >= 16 GB VRAM (for 7B model with LoRA)
#   - DeepSpeed installed
#
# Environment variables:
#   DATA_PATH         - Path to training data JSON (default: data/dummy_conversation.json)
#   DEEPSPEED_CONFIG  - Path to DeepSpeed config (default: config/deepspeed/zero2.json)
#   OUTPUT_DIR        - Output directory (default: ./checkpoints)
#   MODEL_PATH        - Model to fine-tune (default: lmsys/vicuna-7b-v1.5)

set -euo pipefail

DATA_PATH="${DATA_PATH:-data/dummy_conversation.json}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-config/deepspeed/zero2.json}"
OUTPUT_DIR="${OUTPUT_DIR:-./checkpoints}"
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
    --q_lora False \
    --deepspeed "$DEEPSPEED_CONFIG" \
    --gradient_checkpointing True \
    --flash_attn False
