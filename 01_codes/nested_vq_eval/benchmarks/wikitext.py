"""
WikiText-2 and WikiText-103 Benchmark

Standard language modeling benchmarks from Salesforce Research.
"""

import torch
import numpy as np
from typing import Dict, Iterator, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class WikiTextDataset:
    """
    WikiText-2 and WikiText-103 dataset loader.

    Downloads from: https://s3.amazonaws.com/research.metamind.io/wikitext/
    """

    def __init__(self,
                 split: str = 'test',
                 max_length: int = 2048,
                 batch_size: int = 1,
                 tokenizer=None,
                 cache_dir: str = './data/wikitext',
                 dataset_version: str = 'wikitext2'):
        """
        Args:
            split: 'train', 'valid', or 'test'
            max_length: Maximum sequence length
            batch_size: Batch size for processing
            tokenizer: HuggingFace tokenizer
            cache_dir: Directory to cache data
            dataset_version: 'wikitext2' or 'wikitext103'
        """
        self.split = split
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = tokenizer
        self.cache_dir = cache_dir
        self.dataset_version = dataset_version

        # Load dataset
        try:
            from datasets import load_dataset

            # Map user-friendly names to actual HuggingFace dataset names
            dataset_name_map = {
                'wikitext2': 'wikitext-2-raw-v1',
                'wikitext-2': 'wikitext-2-raw-v1',
                'wikitext-2-raw-v1': 'wikitext-2-raw-v1',
                'wikitext103': 'wikitext-103-raw-v1',
                'wikitext-103': 'wikitext-103-raw-v1',
                'wikitext-103-raw-v1': 'wikitext-103-raw-v1',
            }

            hf_dataset_name = dataset_name_map.get(dataset_version, dataset_version)
            logger.info(f"Loading wikitext ({hf_dataset_name}, {split} split)...")

            self.dataset = load_dataset(
                'wikitext',
                hf_dataset_name,
                split=split,
                cache_dir=cache_dir,
                trust_remote_code=True,
            )
            logger.info(f"Loaded {len(self.dataset)} samples")
        except Exception as e:
            logger.error(f"Failed to load dataset: {e}")
            raise

    def __len__(self) -> int:
        """Total number of samples."""
        return len(self.dataset)

    def process_text(self, text: str) -> torch.Tensor:
        """
        Process text into token IDs.

        Args:
            text: Raw text

        Returns:
            Token IDs tensor
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer must be provided")

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            return_tensors='pt',
        )
        return encoding['input_ids'].squeeze(0)

    def __iter__(self) -> Iterator[Dict]:
        """
        Iterate over dataset in batches.

        Yields:
            Dict with 'input_ids' and 'attention_mask'
        """
        batch_input_ids = []
        batch_attention_mask = []

        for sample in self.dataset:
            text = sample['text']
            token_ids = self.process_text(text)

            if len(token_ids) == 0:
                continue

            batch_input_ids.append(token_ids)

            # Create attention mask
            attention_mask = torch.ones_like(token_ids)
            batch_attention_mask.append(attention_mask)

            # Yield when batch is full
            if len(batch_input_ids) == self.batch_size:
                # Pad sequences to same length
                max_len = max(ids.shape[0] for ids in batch_input_ids)
                padded_ids = []
                padded_masks = []

                for ids, mask in zip(batch_input_ids, batch_attention_mask):
                    pad_len = max_len - len(ids)
                    padded_ids.append(
                        torch.cat([ids, torch.zeros(pad_len, dtype=ids.dtype)])
                    )
                    padded_masks.append(
                        torch.cat([mask, torch.zeros(pad_len, dtype=mask.dtype)])
                    )

                yield {
                    'input_ids': torch.stack(padded_ids),
                    'attention_mask': torch.stack(padded_masks),
                }

                batch_input_ids = []
                batch_attention_mask = []

        # Yield remaining
        if batch_input_ids:
            max_len = max(ids.shape[0] for ids in batch_input_ids)
            padded_ids = []
            padded_masks = []

            for ids, mask in zip(batch_input_ids, batch_attention_mask):
                pad_len = max_len - len(ids)
                padded_ids.append(
                    torch.cat([ids, torch.zeros(pad_len, dtype=ids.dtype)])
                )
                padded_masks.append(
                    torch.cat([mask, torch.zeros(pad_len, dtype=mask.dtype)])
                )

            yield {
                'input_ids': torch.stack(padded_ids),
                'attention_mask': torch.stack(padded_masks),
            }

    def evaluate(self,
                 model,
                 device: str = 'cuda',
                 max_samples: Optional[int] = None) -> Dict:
        """
        Evaluate model on dataset.

        Args:
            model: Language model to evaluate
            device: Device to run on
            max_samples: Max samples to evaluate (for quick testing)

        Returns:
            Dict with perplexity and other metrics
        """
        from ..metrics.perplexity import PerplexityMetric

        model.eval()
        metric = PerplexityMetric(device=device)

        sample_count = 0

        with torch.no_grad():
            for batch in self:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)

                # Forward pass
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=input_ids,
                )
                loss = outputs.loss

                # Count tokens (non-padded)
                num_tokens = attention_mask.sum().item()

                metric.update(loss, int(num_tokens))

                sample_count += len(input_ids)

                if max_samples and sample_count >= max_samples:
                    break

                logger.info(f"Processed {sample_count} samples...")

        return metric.compute()
