"""
Dataset classes for LLM training.
"""
import pandas as pd
import torch
from torch.utils.data import Dataset
from typing import Optional, Dict, List
from transformers import PreTrainedTokenizer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMTrainingDataset(Dataset):
    """PyTorch Dataset for LLM fine-tuning."""

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        text_column: str = "text",
        label_column: str = "label"
    ):
        """
        Initialize dataset.

        Args:
            data_path: Path to parquet file with training data
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            text_column: Name of input text column
            label_column: Name of label/target column
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_column = text_column
        self.label_column = label_column

        # Load data
        logger.info(f"Loading data from {data_path}")
        self.data = pd.read_parquet(data_path)

        # Validate columns
        if text_column not in self.data.columns:
            raise ValueError(f"Column '{text_column}' not found in data")

        if label_column not in self.data.columns:
            logger.warning(f"Column '{label_column}' not found, using text as labels")
            self.data[label_column] = self.data[text_column]

        logger.info(f"Loaded {len(self.data)} samples")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single training sample.

        Returns:
            Dictionary with input_ids, attention_mask, and labels
        """
        row = self.data.iloc[idx]
        text = str(row[self.text_column])
        label = str(row[self.label_column])

        # For instruction-response format
        # Combine input and output for causal LM training
        full_text = f"{text}\n{label}"

        # Tokenize
        encoding = self.tokenizer(
            full_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # Get input length (for masking loss on input portion)
        input_encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True
        )
        input_length = len(input_encoding["input_ids"])

        # Prepare labels (mask input portion, only compute loss on output)
        labels = encoding["input_ids"].clone()
        labels[0, :input_length] = -100  # Ignore loss for input tokens

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels.squeeze(0)
        }


class InstructionDataset(Dataset):
    """Dataset for instruction-following format (e.g., Alpaca, Dolly)."""

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        instruction_template: str = "### Instruction:\n{text}\n\n### Response:\n{label}"
    ):
        """
        Initialize instruction dataset.

        Args:
            data_path: Path to data file
            tokenizer: Tokenizer
            max_length: Max sequence length
            instruction_template: Format template for instruction-response pairs
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.template = instruction_template

        self.data = pd.read_parquet(data_path)
        logger.info(f"Loaded {len(self.data)} instruction samples")

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.data.iloc[idx]

        # Format with template
        text = self.template.format(
            text=row["text"],
            label=row.get("label", "")
        )

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        # For causal LM, labels are the same as input_ids
        labels = encoding["input_ids"].clone()

        # Find "### Response:" and mask everything before it
        response_start = text.find("### Response:")
        if response_start != -1:
            response_tokens = self.tokenizer(
                text[:response_start],
                add_special_tokens=False
            )["input_ids"]
            labels[0, :len(response_tokens)] = -100

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": labels.squeeze(0)
        }


class StreamingDataset:
    """
    Streaming dataset that reads from Iceberg incrementally.
    Useful for very large datasets that don't fit in memory.
    """

    def __init__(
        self,
        iceberg_reader,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 512,
        batch_size: int = 1000
    ):
        """
        Initialize streaming dataset.

        Args:
            iceberg_reader: IcebergDataReader instance
            tokenizer: Tokenizer
            max_length: Max sequence length
            batch_size: Number of rows to read per batch
        """
        self.reader = iceberg_reader
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.batch_size = batch_size

    def __iter__(self):
        """Iterate over data batches."""
        for batch_df in self.reader.iter_batches(
            batch_size=self.batch_size,
            columns=["text", "label"]
        ):
            for _, row in batch_df.iterrows():
                text = f"{row['text']}\n{row['label']}"

                encoding = self.tokenizer(
                    text,
                    max_length=self.max_length,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt"
                )

                yield {
                    "input_ids": encoding["input_ids"].squeeze(0),
                    "attention_mask": encoding["attention_mask"].squeeze(0),
                    "labels": encoding["input_ids"].squeeze(0)
                }


def create_dataloaders(
    train_path: str,
    val_path: str,
    tokenizer: PreTrainedTokenizer,
    batch_size: int = 4,
    max_length: int = 512,
    num_workers: int = 4,
    dataset_type: str = "standard"
) -> tuple:
    """
    Create training and validation dataloaders.

    Args:
        train_path: Path to training data
        val_path: Path to validation data
        tokenizer: Tokenizer instance
        batch_size: Batch size
        max_length: Max sequence length
        num_workers: Number of data loading workers
        dataset_type: Type of dataset ('standard' or 'instruction')

    Returns:
        Tuple of (train_loader, val_loader)
    """
    from torch.utils.data import DataLoader

    # Choose dataset class
    if dataset_type == "instruction":
        DatasetClass = InstructionDataset
    else:
        DatasetClass = LLMTrainingDataset

    # Create datasets
    train_dataset = DatasetClass(
        train_path,
        tokenizer,
        max_length=max_length
    )

    val_dataset = DatasetClass(
        val_path,
        tokenizer,
        max_length=max_length
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    logger.info(f"Created dataloaders: train_size={len(train_dataset)}, val_size={len(val_dataset)}")

    return train_loader, val_loader
