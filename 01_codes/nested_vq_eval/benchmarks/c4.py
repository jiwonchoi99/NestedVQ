"""
C4 Benchmark Dataset

The Colossal Clean Crawled Corpus (C4) dataset.
"""

import torch
import numpy as np
from typing import Dict, Iterator, Optional
import logging

logger = logging.getLogger(__name__)


class C4Dataset:
    """
    C4 dataset loader for language model evaluation.

    Downloads from: https://huggingface.co/datasets/allenai/c4
    """

    def __init__(self,
                 split: str = 'validation',
                 max_length: int = 2048,
                 batch_size: int = 1,
                 tokenizer=None,
                 cache_dir: str = './data/c4',
                 language: str = 'en'):
        """
        Args:
            split: 'train', 'validation'
            max_length: Maximum sequence length
            batch_size: Batch size
            tokenizer: HuggingFace tokenizer
            cache_dir: Cache directory
            language: Language version (en, ...)
        """
        self.split = split
        self.max_length = max_length
        self.batch_size = batch_size
        self.tokenizer = tokenizer
        self.cache_dir = cache_dir
        self.language = language

        # Load dataset
        try:
            from datasets import load_dataset
            logger.info(f"Loading C4 ({split} split, language={language})...")

            # C4 uses language as config name (e.g., 'en' for English)
            # Use streaming to avoid downloading the entire ~800GB dataset
            self.dataset = load_dataset(
                'allenai/c4',
                name=language,  # 'en', 'realnewslike', etc.
                split=split,
                cache_dir=cache_dir,
                streaming=True,
                trust_remote_code=True,
            )
            logger.info(f"C4 dataset loaded (streaming mode)")
        except Exception as e:
            logger.error(f"Failed to load C4 dataset: {e}")
            # Try alternative: use c4 from HuggingFace datasets directly
            try:
                logger.info("Trying alternative C4 loading method...")
                self.dataset = load_dataset(
                    'c4',
                    name=language,
                    split=split,
                    cache_dir=cache_dir,
                    streaming=True,
                )
                logger.info(f"C4 dataset loaded via alternative method")
            except Exception as e2:
                logger.error(f"Alternative loading also failed: {e2}")
                raise e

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
        batch_count = 0

        for sample in self.dataset:
            text = sample.get('text', '')
            if not text or len(text.strip()) < 10:
                continue

            try:
                token_ids = self.process_text(text)
            except Exception as e:
                logger.warning(f"Error processing sample: {e}")
                continue

            if len(token_ids) == 0:
                continue

            batch_input_ids.append(token_ids)
            attention_mask = torch.ones_like(token_ids)
            batch_attention_mask.append(attention_mask)

            # Yield when batch is full
            if len(batch_input_ids) == self.batch_size:
                # Pad sequences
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
                batch_count += 1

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
        Evaluate model on C4 dataset.

        Args:
            model: Language model
            device: Device to run on
            max_samples: Max samples to evaluate

        Returns:
            Dict with perplexity metrics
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

                # Count tokens
                num_tokens = attention_mask.sum().item()

                metric.update(loss, int(num_tokens))

                sample_count += len(input_ids)

                if max_samples and sample_count >= max_samples:
                    break

                if sample_count % 100 == 0:
                    logger.info(f"Processed {sample_count} samples...")

        return metric.compute()
