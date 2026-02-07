"""
Training loop using HuggingFace Trainer with DeepSpeed backend.

Wraps the Trainer API to handle checkpoint resumption and training
state management for LoRA/QLoRA fine-tuning.
"""

import logging
import pathlib

import transformers
from transformers import Trainer

logger = logging.getLogger(__name__)


def run_training(
    model,
    tokenizer: transformers.PreTrainedTokenizer,
    training_args: transformers.TrainingArguments,
    train_dataset,
    eval_dataset=None,
    data_collator=None,
) -> Trainer:
    """Run the training loop with automatic checkpoint resumption.

    If existing checkpoints are found in output_dir, training resumes
    from the latest one. Otherwise, training starts from scratch.

    Args:
        model: PEFT model with LoRA adapters.
        tokenizer: Tokenizer instance.
        training_args: HuggingFace TrainingArguments.
        train_dataset: Training dataset.
        eval_dataset: Optional evaluation dataset.
        data_collator: Optional data collator (None uses default).

    Returns:
        The Trainer instance after training completes.
    """
    # Disable KV cache during training (incompatible with gradient checkpointing)
    model.config.use_cache = False

    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # Resume from checkpoint if available
    output_dir = pathlib.Path(training_args.output_dir)
    checkpoints = list(output_dir.glob("checkpoint-*"))
    if checkpoints:
        logger.info(
            "Found %d existing checkpoint(s) in %s, resuming training",
            len(checkpoints),
            output_dir,
        )
        trainer.train(resume_from_checkpoint=True)
    else:
        logger.info("Starting training from scratch")
        trainer.train()

    trainer.save_state()
    logger.info("Training complete. Trainer state saved.")
    return trainer
