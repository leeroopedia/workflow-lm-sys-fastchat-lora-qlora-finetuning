# FastChat LoRA/QLoRA Fine-Tuning

> Parameter-efficient fine-tuning of LLaMA-based language models using LoRA and QLoRA (4-bit quantization) with DeepSpeed, based on [lm-sys/FastChat](https://github.com/lm-sys/FastChat).

## Overview

### What is this?

This workflow fine-tunes large language models by training only a small set of adapter weights (LoRA) instead of updating all model parameters. When QLoRA mode is enabled, the base model is additionally compressed to 4-bit precision, reducing GPU memory requirements by roughly 4x. The result is a lightweight adapter file that can be loaded on top of the original model for inference.

### Why use this?

Full fine-tuning of a 7B-parameter model requires 4+ high-end GPUs with 80 GB VRAM each. LoRA reduces trainable parameters to less than 1% of the total, and QLoRA further cuts memory by quantizing the frozen base weights. This makes it possible to fine-tune 7B+ models on a single consumer GPU with 16-24 GB VRAM while achieving quality comparable to full fine-tuning.

### When to use this?

Use this workflow when you want to:

- Adapt a pretrained LLM to your domain or conversational style
- Train on limited GPU hardware (single GPU with 16-24 GB VRAM)
- Maintain the base model unchanged and create swappable task-specific adapters
- Iterate quickly on experiments without the cost of full fine-tuning

**Example use cases:**
- Fine-tune Vicuna/LLaMA for a customer support chatbot using your conversation logs
- Create a domain-specific assistant (medical, legal, technical) from a general-purpose model
- Experiment with different training data or hyperparameters using lightweight adapters

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA support (16 GB+ VRAM recommended)
- For QLoRA: `bitsandbytes` requires a CUDA-capable GPU

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-lm-sys-fastchat-lora-qlora-finetuning.git
cd workflow-lm-sys-fastchat-lora-qlora-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Quick test with a small model (no GPU required for OPT-125M)
python scripts/train.py \
    --model_name_or_path facebook/opt-125m \
    --data_path data/dummy_conversation.json \
    --output_dir ./checkpoints \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --model_max_length 512

# LoRA training with DeepSpeed (requires GPU)
bash scripts/train_lora.sh

# QLoRA training with 4-bit quantization (requires GPU)
bash scripts/train_qlora.sh
```

---

## Project Structure

```
workflow-lm-sys-fastchat-lora-qlora-finetuning/
├── README.md
├── requirements.txt
├── config/
│   ├── default.yaml               # Default hyperparameters reference
│   └── deepspeed/
│       ├── zero2.json              # DeepSpeed ZeRO-2 config (use with QLoRA)
│       └── zero3.json              # DeepSpeed ZeRO-3 config (LoRA only, not QLoRA)
├── src/
│   ├── data/
│   │   ├── conversation.py         # Vicuna conversation prompt template
│   │   ├── preprocessing.py        # Tokenization and label masking
│   │   └── dataset.py              # PyTorch datasets (eager and lazy)
│   ├── models/
│   │   ├── loader.py               # Model/tokenizer loading with quantization
│   │   └── lora.py                 # LoRA adapter configuration and injection
│   ├── training/
│   │   ├── trainer.py              # HuggingFace Trainer wrapper
│   │   └── save.py                 # Adapter saving with ZeRO compatibility
│   └── utils/
│       └── args.py                 # CLI argument dataclasses
├── scripts/
│   ├── train.py                    # Main training entry point
│   ├── merge_lora.py               # Merge adapter weights into base model
│   ├── train_lora.sh               # LoRA training shell script
│   └── train_qlora.sh              # QLoRA training shell script
├── data/
│   └── dummy_conversation.json     # Sample data for testing
└── tests/
    └── test_data.py                # Data and conversation tests
```

**Why this structure?** The code is organized by responsibility — data processing, model configuration, and training logic are separated into distinct modules. This follows standard ML project conventions and makes it straightforward to swap components (e.g., try different data formats or model architectures) without touching unrelated code.

---

## Configuration

All training parameters are passed via CLI arguments using HuggingFace's argument parser. The `config/default.yaml` file serves as a reference for available parameters and their defaults.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model_name_or_path` | HuggingFace model ID or local path | `facebook/opt-125m` |
| `--data_path` | Path to training data JSON (ShareGPT format) | — |
| `--output_dir` | Directory for checkpoints and saved adapters | — |
| `--q_lora` | Enable 4-bit QLoRA quantization | `False` |
| `--lora_r` | LoRA rank (low-rank matrix dimension) | `8` |
| `--lora_alpha` | LoRA alpha scaling factor | `16` |
| `--lora_dropout` | Dropout probability for LoRA layers | `0.05` |
| `--lora_target_modules` | Modules to apply LoRA to | `["q_proj", "v_proj"]` |
| `--model_max_length` | Maximum sequence length | `512` |
| `--deepspeed` | Path to DeepSpeed config JSON | — |
| `--gradient_checkpointing` | Enable gradient checkpointing (saves memory) | `False` |
| `--flash_attn` | Enable Flash Attention for LLaMA models | `False` |

### DeepSpeed Configuration

Two DeepSpeed configs are provided:

- **`config/deepspeed/zero2.json`** — ZeRO Stage 2 with CPU optimizer offloading. Compatible with both LoRA and QLoRA. Recommended default.
- **`config/deepspeed/zero3.json`** — ZeRO Stage 3 with full parameter and optimizer offloading. Compatible with standard LoRA only (not QLoRA).

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Prepare Training Data

Training data must be in ShareGPT JSON format — a list of conversation objects with alternating `human`/`gpt` turns:

```json
[
  {
    "id": "example_0",
    "conversations": [
      {"from": "human", "value": "What is machine learning?"},
      {"from": "gpt", "value": "Machine learning is a subset of AI..."}
    ]
  }
]
```

#### 2. Choose LoRA vs QLoRA

| Mode | Base Model Precision | GPU Memory (7B model) | DeepSpeed |
|------|---------------------|-----------------------|-----------|
| LoRA | Full (fp16/bf16) | ~32 GB | ZeRO-2 or ZeRO-3 |
| QLoRA | 4-bit NF4 | ~12 GB | ZeRO-2 only |

#### 3. Run Training

```bash
# Standard LoRA
deepspeed scripts/train.py \
    --model_name_or_path lmsys/vicuna-7b-v1.5 \
    --data_path path/to/your/data.json \
    --output_dir ./checkpoints \
    --deepspeed config/deepspeed/zero2.json \
    --fp16 True \
    --lora_r 8 \
    --lora_alpha 16 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 2 \
    --learning_rate 2e-5 \
    --gradient_checkpointing True \
    --model_max_length 2048

# QLoRA (add --q_lora True)
deepspeed scripts/train.py \
    --model_name_or_path lmsys/vicuna-7b-v1.5 \
    --data_path path/to/your/data.json \
    --output_dir ./checkpoints_qlora \
    --deepspeed config/deepspeed/zero2.json \
    --fp16 True \
    --q_lora True \
    --lora_r 8 \
    --lora_alpha 16 \
    --num_train_epochs 3 \
    --gradient_checkpointing True \
    --model_max_length 2048
```

#### 4. Merge Adapters (Optional)

To create a standalone model without requiring PEFT at inference time:

```bash
python scripts/merge_lora.py \
    --base-model-path lmsys/vicuna-7b-v1.5 \
    --lora-path ./checkpoints \
    --output-path ./merged_model
```

### Advanced Options

- **Multi-GPU training**: DeepSpeed automatically handles distributed training. Use `deepspeed --num_gpus N scripts/train.py ...`
- **Checkpoint resumption**: Training automatically resumes from the latest checkpoint if one exists in `output_dir`
- **Custom target modules**: Override `--lora_target_modules` to inject adapters into different layers (e.g., `q_proj v_proj k_proj o_proj` for all attention projections)
- **Wandb logging**: Install `wandb` and set `WANDB_PROJECT` environment variable to enable experiment tracking

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

---

## References

- [FastChat Repository](https://github.com/lm-sys/FastChat) — Original implementation by LMSYS
- [LoRA Paper](https://arxiv.org/abs/2106.09685) — Low-Rank Adaptation of Large Language Models (Hu et al., 2021)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314) — Efficient Finetuning of Quantized LLMs (Dettmers et al., 2023)
- [PEFT Library](https://huggingface.co/docs/peft) — HuggingFace Parameter-Efficient Fine-Tuning
- [BitsAndBytes](https://github.com/TimDettmers/bitsandbytes) — 4-bit quantization library
- [DeepSpeed](https://www.deepspeed.ai/) — Microsoft distributed training library

---

## License

This project is based on [FastChat](https://github.com/lm-sys/FastChat), which is released under the Apache License 2.0.
