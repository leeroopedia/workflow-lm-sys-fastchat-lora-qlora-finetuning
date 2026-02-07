"""
LoRA adapter configuration and injection using the PEFT library.

Supports both standard LoRA (full-precision base model) and QLoRA
(4-bit quantized base model with k-bit training preparation).
"""

import logging
import os
from typing import List, Optional

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

logger = logging.getLogger(__name__)


def configure_lora(
    r: int = 8,
    lora_alpha: int = 16,
    target_modules: Optional[List[str]] = None,
    lora_dropout: float = 0.05,
    bias: str = "none",
) -> LoraConfig:
    """Create a LoRA configuration.

    Args:
        r: LoRA rank (dimension of the low-rank matrices).
        lora_alpha: LoRA alpha scaling factor.
        target_modules: List of module names to apply LoRA to.
            Defaults to ["q_proj", "v_proj"] for LLaMA-style models.
        lora_dropout: Dropout probability for LoRA layers.
        bias: Bias training strategy ("none", "all", or "lora_only").

    Returns:
        Configured LoraConfig for CAUSAL_LM task.
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias=bias,
        task_type="CAUSAL_LM",
    )

    logger.info(
        "LoRA config: r=%d, alpha=%d, target=%s, dropout=%.3f, bias=%s",
        r,
        lora_alpha,
        target_modules,
        lora_dropout,
        bias,
    )
    return config


def inject_lora_adapters(
    model,
    lora_config: LoraConfig,
    q_lora: bool = False,
    gradient_checkpointing: bool = False,
    flash_attn: bool = False,
    fp16: bool = True,
    bf16: bool = False,
    local_rank: int = 0,
):
    """Inject LoRA adapters into a base model.

    For QLoRA, the model is first prepared for k-bit training to enable
    gradient computation through quantized weights. Then LoRA adapter
    layers are injected into the specified target modules.

    Args:
        model: Base language model (optionally 4-bit quantized).
        lora_config: LoRA configuration from configure_lora().
        q_lora: Whether QLoRA mode is active.
        gradient_checkpointing: Enable gradient checkpointing to save memory.
        flash_attn: Cast norm/embedding layers to compute dtype for Flash Attention.
        fp16: Using fp16 training.
        bf16: Using bf16 training.
        local_rank: Local process rank for logging.

    Returns:
        PEFT-wrapped model with trainable LoRA adapters.
    """
    compute_dtype = (
        torch.float16
        if fp16
        else (torch.bfloat16 if bf16 else torch.float32)
    )

    # Prepare quantized model for gradient computation
    if q_lora:
        logger.info("Preparing model for k-bit training (QLoRA)")
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing
        )
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        ddp = world_size != 1
        if not ddp and torch.cuda.device_count() > 1:
            model.is_parallelizable = True
            model.model_parallel = True

    # Inject LoRA adapters
    model = get_peft_model(model, lora_config)

    # Cast layers for Flash Attention compatibility
    if flash_attn:
        for name, module in model.named_modules():
            if "norm" in name:
                module = module.to(compute_dtype)
            if "lm_head" in name or "embed_tokens" in name:
                if hasattr(module, "weight"):
                    module = module.to(compute_dtype)

    # Log trainable parameters (rank 0 only)
    if local_rank == 0:
        model.print_trainable_parameters()

    # Enable gradient computation on inputs for gradient checkpointing
    if gradient_checkpointing:
        model.enable_input_require_grads()

    return model
