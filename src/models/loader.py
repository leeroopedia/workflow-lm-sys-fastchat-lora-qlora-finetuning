"""
Base model and tokenizer loading with optional 4-bit quantization for QLoRA.

Handles BitsAndBytes quantization configuration, device mapping for
distributed training, and compute dtype selection (fp16/bf16/fp32).
"""

import logging
import os
from typing import Optional

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

logger = logging.getLogger(__name__)


def load_base_model(
    model_name_or_path: str,
    q_lora: bool = False,
    fp16: bool = True,
    bf16: bool = False,
    cache_dir: Optional[str] = None,
    trust_remote_code: bool = False,
) -> AutoModelForCausalLM:
    """Load a causal language model with optional 4-bit quantization.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        q_lora: Enable 4-bit NF4 quantization for QLoRA.
        fp16: Use float16 compute dtype.
        bf16: Use bfloat16 compute dtype (overrides fp16 if both set).
        cache_dir: HuggingFace cache directory.
        trust_remote_code: Allow custom model code from Hub.

    Returns:
        Loaded PreTrainedModel, optionally quantized to 4-bit.
    """
    # Determine compute dtype
    compute_dtype = (
        torch.float16
        if fp16
        else (torch.bfloat16 if bf16 else torch.float32)
    )

    # Configure device map for distributed QLoRA
    device_map = None
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    if q_lora:
        device_map = (
            {"": int(os.environ.get("LOCAL_RANK") or 0)} if ddp else None
        )

    # Build quantization config
    quantization_config = None
    if q_lora:
        logger.info(
            "QLoRA enabled: loading model in 4-bit NF4 with double quantization "
            "(compute_dtype=%s)",
            compute_dtype,
        )
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
    else:
        logger.info("Loading model in full precision for standard LoRA")

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        device_map=device_map,
        quantization_config=quantization_config,
        trust_remote_code=trust_remote_code,
    )

    logger.info("Model loaded: %s", model_name_or_path)
    return model


def load_tokenizer(
    model_name_or_path: str,
    model_max_length: int = 2048,
    padding_side: str = "right",
    cache_dir: Optional[str] = None,
) -> AutoTokenizer:
    """Load a tokenizer and set the pad token.

    Args:
        model_name_or_path: HuggingFace model ID or local path.
        model_max_length: Maximum sequence length for padding/truncation.
        padding_side: Side to pad on ("right" for causal LM training).
        cache_dir: HuggingFace cache directory.

    Returns:
        Configured tokenizer with pad_token set to unk_token.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        cache_dir=cache_dir,
        model_max_length=model_max_length,
        padding_side=padding_side,
        use_fast=False,
    )
    tokenizer.pad_token = tokenizer.unk_token

    logger.info(
        "Tokenizer loaded (max_length=%d, padding_side=%s)",
        model_max_length,
        padding_side,
    )
    return tokenizer
