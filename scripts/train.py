#!/usr/bin/env python3
"""
LoRA/QLoRA fine-tuning entry point.

Orchestrates the full training pipeline:
  1. Parse arguments (model, data, training, LoRA config)
  2. Load base model (optionally quantized for QLoRA)
  3. Inject LoRA adapters
  4. Load and tokenize conversation data
  5. Train with HuggingFace Trainer + DeepSpeed
  6. Save adapter weights

Usage:
    # Standard LoRA training
    deepspeed scripts/train.py \\
        --model_name_or_path lmsys/vicuna-7b-v1.5 \\
        --data_path data/dummy_conversation.json \\
        --output_dir ./checkpoints \\
        --deepspeed config/deepspeed/zero2.json \\
        --fp16 True \\
        --num_train_epochs 3

    # QLoRA training (4-bit quantization)
    deepspeed scripts/train.py \\
        --model_name_or_path lmsys/vicuna-7b-v1.5 \\
        --data_path data/dummy_conversation.json \\
        --output_dir ./checkpoints \\
        --deepspeed config/deepspeed/zero2.json \\
        --fp16 True \\
        --q_lora True \\
        --num_train_epochs 3

    # Single GPU without DeepSpeed
    python scripts/train.py \\
        --model_name_or_path facebook/opt-125m \\
        --data_path data/dummy_conversation.json \\
        --output_dir ./checkpoints \\
        --num_train_epochs 1

    # Show all options
    python scripts/train.py --help
"""

import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.args import parse_arguments
from src.models.loader import load_base_model, load_tokenizer
from src.models.lora import configure_lora, inject_lora_adapters
from src.data.dataset import make_supervised_data_module
from src.training.trainer import run_training
from src.training.save import save_lora_adapters

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    # Step 1: Parse arguments
    model_args, data_args, training_args, lora_args = parse_arguments()
    logger.info("=" * 60)
    logger.info("LoRA/QLoRA Fine-Tuning Pipeline")
    logger.info("=" * 60)
    logger.info("Model: %s", model_args.model_name_or_path)
    logger.info("QLoRA: %s", lora_args.q_lora)
    logger.info("LoRA rank: %d, alpha: %d", lora_args.lora_r, lora_args.lora_alpha)
    logger.info("Data: %s", data_args.data_path)
    logger.info("Output: %s", training_args.output_dir)

    # Step 2: Load base model (with optional quantization)
    logger.info("-" * 60)
    logger.info("Step 1/4: Loading base model")
    model = load_base_model(
        model_name_or_path=model_args.model_name_or_path,
        q_lora=lora_args.q_lora,
        fp16=training_args.fp16,
        bf16=training_args.bf16,
        cache_dir=training_args.cache_dir,
        trust_remote_code=model_args.trust_remote_code,
    )

    # Step 3: Inject LoRA adapters
    logger.info("-" * 60)
    logger.info("Step 2/4: Injecting LoRA adapters")
    lora_config = configure_lora(
        r=lora_args.lora_r,
        lora_alpha=lora_args.lora_alpha,
        target_modules=lora_args.lora_target_modules,
        lora_dropout=lora_args.lora_dropout,
        bias=lora_args.lora_bias,
    )
    model = inject_lora_adapters(
        model=model,
        lora_config=lora_config,
        q_lora=lora_args.q_lora,
        gradient_checkpointing=training_args.gradient_checkpointing,
        flash_attn=training_args.flash_attn,
        fp16=training_args.fp16,
        bf16=training_args.bf16,
        local_rank=training_args.local_rank,
    )

    # Step 4: Load tokenizer and data
    logger.info("-" * 60)
    logger.info("Step 3/4: Loading tokenizer and data")
    tokenizer = load_tokenizer(
        model_name_or_path=model_args.model_name_or_path,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        cache_dir=training_args.cache_dir,
    )
    data_module = make_supervised_data_module(
        tokenizer=tokenizer,
        data_path=data_args.data_path,
        eval_data_path=data_args.eval_data_path,
        lazy_preprocess=data_args.lazy_preprocess,
    )

    # Step 5: Train
    logger.info("-" * 60)
    logger.info("Step 4/4: Training")
    trainer = run_training(
        model=model,
        tokenizer=tokenizer,
        training_args=training_args,
        train_dataset=data_module["train_dataset"],
        eval_dataset=data_module["eval_dataset"],
        data_collator=data_module["data_collator"],
    )

    # Step 6: Save adapters
    logger.info("-" * 60)
    logger.info("Saving LoRA adapters")
    save_lora_adapters(
        model=model,
        trainer=trainer,
        output_dir=training_args.output_dir,
        lora_bias=lora_args.lora_bias,
        local_rank=training_args.local_rank,
    )

    logger.info("=" * 60)
    logger.info("Pipeline complete! Adapters saved to: %s", training_args.output_dir)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
