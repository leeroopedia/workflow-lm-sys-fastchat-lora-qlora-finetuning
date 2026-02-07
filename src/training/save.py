"""
Adapter weight saving with DeepSpeed ZeRO compatibility.

Handles the different save strategies required for ZeRO-2 vs. ZeRO-3,
extracting only the LoRA adapter parameters for lightweight storage.
"""

import logging

import torch
from transformers import deepspeed as transformers_deepspeed

logger = logging.getLogger(__name__)


def maybe_zero_3(param: torch.nn.Parameter) -> torch.Tensor:
    """Gather a potentially ZeRO-3 partitioned parameter to CPU.

    Args:
        param: Model parameter, possibly partitioned across ranks.

    Returns:
        Detached CPU copy of the full parameter tensor.
    """
    if hasattr(param, "ds_id"):
        from deepspeed import zero
        from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus

        assert param.ds_status == ZeroParamStatus.NOT_AVAILABLE
        with zero.GatheredParameters([param]):
            param = param.data.detach().cpu().clone()
    else:
        param = param.detach().cpu().clone()
    return param


def get_peft_state_maybe_zero_3(named_params, bias: str) -> dict:
    """Extract LoRA adapter state dict, handling ZeRO parameter partitioning.

    Args:
        named_params: Iterator of (name, parameter) from model.named_parameters().
        bias: Bias saving strategy - "none", "all", or "lora_only".

    Returns:
        State dict containing only LoRA adapter weights (and optionally biases).
    """
    if bias == "none":
        to_return = {k: t for k, t in named_params if "lora_" in k}
    elif bias == "all":
        to_return = {
            k: t for k, t in named_params if "lora_" in k or "bias" in k
        }
    elif bias == "lora_only":
        to_return = {}
        maybe_lora_bias = {}
        lora_bias_names = set()
        for k, t in named_params:
            if "lora_" in k:
                to_return[k] = t
                bias_name = k.split("lora_")[0] + "bias"
                lora_bias_names.add(bias_name)
            elif "bias" in k:
                maybe_lora_bias[k] = t
        for k, t in maybe_lora_bias.items():
            if k in lora_bias_names:
                to_return[k] = t
    else:
        raise ValueError(
            f"Unknown bias strategy: {bias}. Use 'none', 'all', or 'lora_only'."
        )

    to_return = {k: maybe_zero_3(v) for k, v in to_return.items()}
    return to_return


def save_lora_adapters(
    model,
    trainer,
    output_dir: str,
    lora_bias: str = "none",
    local_rank: int = 0,
) -> None:
    """Save LoRA adapter weights to disk.

    In ZeRO-3 mode, uses the engine's consolidated state dict.
    In ZeRO-2 or non-DeepSpeed mode, extracts only the LoRA parameters.
    Only rank 0 performs the save.

    Args:
        model: PEFT model with LoRA adapters.
        trainer: HuggingFace Trainer instance.
        output_dir: Directory to save adapter weights.
        lora_bias: Bias saving strategy.
        local_rank: Local process rank.
    """
    if transformers_deepspeed.is_deepspeed_zero3_enabled():
        logger.info("Saving with ZeRO-3 consolidated state dict")
        state_dict = (
            trainer.model_wrapped._zero3_consolidated_16bit_state_dict()
        )
    else:
        logger.info("Extracting LoRA adapter state dict (bias=%s)", lora_bias)
        state_dict = get_peft_state_maybe_zero_3(
            model.named_parameters(), lora_bias
        )

    if local_rank == 0:
        model.save_pretrained(output_dir, state_dict=state_dict)
        logger.info("LoRA adapters saved to %s", output_dir)
