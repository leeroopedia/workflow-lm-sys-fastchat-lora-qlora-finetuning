"""
Dataclass-based argument definitions for the LoRA/QLoRA training pipeline.

Uses HuggingFace's HfArgumentParser to parse CLI arguments into typed
dataclasses for model, data, training, and LoRA configuration.
"""

import typing
from dataclasses import dataclass, field

import transformers


@dataclass
class ModelArguments:
    """Arguments for model loading."""

    model_name_or_path: typing.Optional[str] = field(
        default="facebook/opt-125m",
        metadata={"help": "HuggingFace model ID or local path"},
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={"help": "Allow custom model code from HuggingFace Hub"},
    )
    padding_side: str = field(
        default="right",
        metadata={"help": "Tokenizer padding side"},
    )


@dataclass
class DataArguments:
    """Arguments for data loading."""

    data_path: str = field(
        default=None,
        metadata={"help": "Path to the training data JSON file (ShareGPT format)"},
    )
    eval_data_path: str = field(
        default=None,
        metadata={"help": "Path to the evaluation data JSON file"},
    )
    lazy_preprocess: bool = field(
        default=False,
        metadata={"help": "Use lazy tokenization to reduce memory at init"},
    )


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    """Extended training arguments with LoRA-specific fields."""

    cache_dir: typing.Optional[str] = field(default=None)
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(
        default=512,
        metadata={
            "help": "Maximum sequence length. Sequences will be right padded "
            "(and possibly truncated)."
        },
    )
    flash_attn: bool = field(
        default=False,
        metadata={"help": "Enable Flash Attention for LLaMA models"},
    )


@dataclass
class LoraArguments:
    """Arguments for LoRA adapter configuration."""

    lora_r: int = field(
        default=8,
        metadata={"help": "LoRA rank (dimension of low-rank matrices)"},
    )
    lora_alpha: int = field(
        default=16,
        metadata={"help": "LoRA alpha scaling factor"},
    )
    lora_dropout: float = field(
        default=0.05,
        metadata={"help": "Dropout probability for LoRA layers"},
    )
    lora_target_modules: typing.List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"],
        metadata={"help": "Linear modules to inject LoRA adapters into"},
    )
    lora_weight_path: str = field(
        default="",
        metadata={"help": "Path to pretrained LoRA weights to resume from"},
    )
    lora_bias: str = field(
        default="none",
        metadata={
            "help": "Bias training strategy: 'none', 'all', or 'lora_only'"
        },
    )
    q_lora: bool = field(
        default=False,
        metadata={"help": "Enable 4-bit QLoRA quantization"},
    )


def parse_arguments():
    """Parse CLI arguments into typed dataclasses.

    Returns:
        Tuple of (ModelArguments, DataArguments, TrainingArguments, LoraArguments).
    """
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments, LoraArguments)
    )
    return parser.parse_args_into_dataclasses()
