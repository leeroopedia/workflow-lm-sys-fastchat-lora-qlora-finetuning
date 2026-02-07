#!/usr/bin/env python3
"""
Merge LoRA adapter weights back into a base model.

After training, the adapter weights are stored separately. This script
merges them into the base model to produce a single standalone model
that can be used without the PEFT library.

Usage:
    python scripts/merge_lora.py \\
        --base-model-path lmsys/vicuna-7b-v1.5 \\
        --lora-path ./checkpoints \\
        --output-path ./merged_model

    python scripts/merge_lora.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def merge_lora(
    base_model_path: str,
    lora_path: str,
    output_path: str,
) -> None:
    """Load base model, apply LoRA weights, and save the merged result.

    Args:
        base_model_path: HuggingFace model ID or local path to the base model.
        lora_path: Path to the saved LoRA adapter directory.
        output_path: Directory to save the merged model.
    """
    logger.info("Loading base model from %s", base_model_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        base_model_path,
        use_fast=False,
    )

    logger.info("Loading LoRA adapter from %s", lora_path)
    lora_model = PeftModel.from_pretrained(base_model, lora_path)

    logger.info("Merging LoRA weights into base model")
    merged_model = lora_model.merge_and_unload()

    logger.info("Saving merged model to %s", output_path)
    merged_model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)

    logger.info("Merge complete!")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base-model-path",
        type=str,
        required=True,
        help="HuggingFace model ID or local path to the base model",
    )
    parser.add_argument(
        "--lora-path",
        type=str,
        required=True,
        help="Path to the saved LoRA adapter directory",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        required=True,
        help="Directory to save the merged model",
    )
    args = parser.parse_args()

    merge_lora(
        base_model_path=args.base_model_path,
        lora_path=args.lora_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
