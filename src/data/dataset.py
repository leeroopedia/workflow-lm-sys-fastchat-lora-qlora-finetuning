"""
PyTorch datasets for supervised fine-tuning on conversation data.

Provides two dataset implementations:
  - SupervisedDataset: Preprocesses all data eagerly at init (fast training, more memory).
  - LazySupervisedDataset: Preprocesses on-the-fly with caching (lower init memory).
"""

import json
import logging
from typing import Dict

import torch
from torch.utils.data import Dataset
import transformers

from src.data.preprocessing import preprocess

logger = logging.getLogger(__name__)


class SupervisedDataset(Dataset):
    """Eager-loading dataset that tokenizes all conversations at initialization.

    Args:
        raw_data: List of conversation dicts with "conversations" key.
        tokenizer: HuggingFace tokenizer.
    """

    def __init__(
        self,
        raw_data: list,
        tokenizer: transformers.PreTrainedTokenizer,
    ) -> None:
        super().__init__()
        logger.info("Preprocessing %d conversations (eager mode)...", len(raw_data))
        sources = [example["conversations"] for example in raw_data]
        data_dict = preprocess(sources, tokenizer)

        self.input_ids = data_dict["input_ids"]
        self.labels = data_dict["labels"]
        self.attention_mask = data_dict["attention_mask"]

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        return dict(
            input_ids=self.input_ids[i],
            labels=self.labels[i],
            attention_mask=self.attention_mask[i],
        )


class LazySupervisedDataset(Dataset):
    """Lazy-loading dataset that tokenizes conversations on first access.

    Caches results in memory after first access to avoid re-tokenization.

    Args:
        raw_data: List of conversation dicts with "conversations" key.
        tokenizer: HuggingFace tokenizer.
    """

    def __init__(
        self,
        raw_data: list,
        tokenizer: transformers.PreTrainedTokenizer,
    ) -> None:
        super().__init__()
        logger.info("Preparing %d conversations (lazy mode)...", len(raw_data))
        self.tokenizer = tokenizer
        self.raw_data = raw_data
        self.cached_data_dict: Dict[int, Dict[str, torch.Tensor]] = {}

    def __len__(self) -> int:
        return len(self.raw_data)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        if i in self.cached_data_dict:
            return self.cached_data_dict[i]

        ret = preprocess([self.raw_data[i]["conversations"]], self.tokenizer)
        ret = dict(
            input_ids=ret["input_ids"][0],
            labels=ret["labels"][0],
            attention_mask=ret["attention_mask"][0],
        )
        self.cached_data_dict[i] = ret
        return ret


def make_supervised_data_module(
    tokenizer: transformers.PreTrainedTokenizer,
    data_path: str,
    eval_data_path: str = None,
    lazy_preprocess: bool = False,
) -> Dict:
    """Create train/eval datasets and collator for the HuggingFace Trainer.

    Args:
        tokenizer: Tokenizer instance.
        data_path: Path to training data JSON file (ShareGPT format).
        eval_data_path: Optional path to evaluation data JSON file.
        lazy_preprocess: If True, use lazy tokenization.

    Returns:
        Dict with "train_dataset", "eval_dataset", and "data_collator" keys.
    """
    dataset_cls = LazySupervisedDataset if lazy_preprocess else SupervisedDataset

    logger.info("Loading training data from %s", data_path)
    with open(data_path, "r") as f:
        train_json = json.load(f)
    train_dataset = dataset_cls(train_json, tokenizer=tokenizer)

    eval_dataset = None
    if eval_data_path:
        logger.info("Loading evaluation data from %s", eval_data_path)
        with open(eval_data_path, "r") as f:
            eval_json = json.load(f)
        eval_dataset = dataset_cls(eval_json, tokenizer=tokenizer)

    return dict(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=None,
    )
