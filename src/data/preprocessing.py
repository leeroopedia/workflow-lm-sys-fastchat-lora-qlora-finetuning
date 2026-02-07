"""
Tokenization and label masking for supervised conversation fine-tuning.

Converts multi-turn conversations into (input_ids, labels, attention_mask) tensors.
User instructions are masked with IGNORE_TOKEN_ID so the loss is only computed
on the assistant's responses.
"""

import logging
from typing import Dict, List

import torch
import transformers

from src.data.conversation import Conversation, get_default_conversation

logger = logging.getLogger(__name__)

IGNORE_TOKEN_ID = -100  # transformers.trainer_pt_utils.LabelSmoother.ignore_index


def preprocess(
    sources: List[list],
    tokenizer: transformers.PreTrainedTokenizer,
) -> Dict[str, torch.Tensor]:
    """Tokenize conversations and mask user turns in labels.

    Args:
        sources: List of conversations. Each conversation is a list of dicts
            with "from" (human/gpt) and "value" keys.
        tokenizer: HuggingFace tokenizer with model_max_length set.

    Returns:
        Dict with "input_ids", "labels", and "attention_mask" tensors,
        each of shape (num_conversations, model_max_length).
    """
    conv = get_default_conversation()
    roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

    # Build prompt strings
    conversations = []
    for i, source in enumerate(sources):
        if roles.get(source[0]["from"]) != conv.roles[0]:
            source = source[1:]

        conv.messages = []
        for j, sentence in enumerate(source):
            role = roles[sentence["from"]]
            assert role == conv.roles[j % 2], f"Role mismatch at conversation {i}"
            conv.append_message(role, sentence["value"])
        conversations.append(conv.get_prompt())

    # Tokenize
    input_ids = tokenizer(
        conversations,
        return_tensors="pt",
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
    ).input_ids
    targets = input_ids.clone()

    # Mask user instructions so loss is only on assistant outputs
    sep = conv.sep + conv.roles[1] + ": "
    for conversation, target in zip(conversations, targets):
        total_len = int(target.ne(tokenizer.pad_token_id).sum())

        turns = conversation.split(conv.sep2)
        cur_len = 1
        target[:cur_len] = IGNORE_TOKEN_ID

        for i, turn in enumerate(turns):
            if turn == "":
                break
            turn_len = len(tokenizer(turn).input_ids)

            parts = turn.split(sep)
            if len(parts) != 2:
                break
            parts[0] += sep

            # Offset correction for LLaMA tokenizer behavior
            instruction_len = len(tokenizer(parts[0]).input_ids) - 2

            if i != 0 and not getattr(tokenizer, "legacy", True):
                instruction_len -= 1

            target[cur_len : cur_len + instruction_len] = IGNORE_TOKEN_ID
            cur_len += turn_len

            if i != 0 and not getattr(tokenizer, "legacy", True):
                cur_len -= 1

        target[cur_len:] = IGNORE_TOKEN_ID

        if cur_len < tokenizer.model_max_length:
            if cur_len != total_len:
                target[:] = IGNORE_TOKEN_ID
                logger.warning(
                    "Tokenization mismatch: %d vs. %d. #turns = %d. (ignored)",
                    cur_len,
                    total_len,
                    len(turns) - 1,
                )

    return dict(
        input_ids=input_ids,
        labels=targets,
        attention_mask=input_ids.ne(tokenizer.pad_token_id),
    )
