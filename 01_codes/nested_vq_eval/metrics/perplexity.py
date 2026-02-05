"""
Perplexity and Language Modeling Metrics

Core metrics for evaluating language model performance.
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class PerplexityMetric:
    """
    Compute perplexity and related language modeling metrics.

    Perplexity = exp(total_loss / total_tokens)

    Note: When using HuggingFace models with labels, outputs.loss is the
    mean cross-entropy over tokens. To get correct perplexity across batches
    of different sizes, we accumulate (loss * num_tokens) and divide by total tokens.
    """

    def __init__(self, device: str = 'cuda'):
        self.device = device
        self.total_loss = 0.0  # Sum of (batch_loss * batch_tokens)
        self.total_tokens = 0

    def reset(self):
        """Reset accumulated metrics."""
        self.total_loss = 0.0
        self.total_tokens = 0

    def update(self,
               loss: torch.Tensor,
               num_tokens: int):
        """
        Update metrics with batch loss.

        Args:
            loss: Cross-entropy loss (scalar, mean over tokens in batch)
            num_tokens: Number of tokens in batch
        """
        # HuggingFace returns mean loss, so multiply by num_tokens to get sum
        self.total_loss += loss.item() * num_tokens
        self.total_tokens += num_tokens

    def compute(self) -> Dict[str, float]:
        """
        Compute perplexity and related metrics.

        Returns:
            Dict with:
              - 'perplexity': exp(total_loss / total_tokens)
              - 'cross_entropy': total_loss / total_tokens
              - 'bits_per_byte': log2(e) * cross_entropy
              - 'total_tokens': number of tokens evaluated
        """
        if self.total_tokens == 0:
            return {
                'perplexity': float('nan'),
                'cross_entropy': float('nan'),
                'bits_per_byte': float('nan'),
                'total_tokens': 0,
            }

        mean_loss = self.total_loss / self.total_tokens

        return {
            'perplexity': np.exp(mean_loss),
            'cross_entropy': mean_loss,
            'bits_per_byte': np.log2(np.e) * mean_loss,
            'total_tokens': self.total_tokens,
        }


class TokenAccuracy:
    """
    Compute token-level accuracy metrics.
    """

    def __init__(self):
        self.correct = 0
        self.total = 0
        self.top5_correct = 0

    def reset(self):
        """Reset metrics."""
        self.correct = 0
        self.total = 0
        self.top5_correct = 0

    def update(self,
               logits: torch.Tensor,
               labels: torch.Tensor):
        """
        Update accuracy with batch predictions.

        Args:
            logits: [batch_size, seq_len, vocab_size]
            labels: [batch_size, seq_len]
        """
        # Flatten for accuracy computation
        logits_flat = logits.reshape(-1, logits.shape[-1])  # [batch*seq, vocab]
        labels_flat = labels.reshape(-1)  # [batch*seq]

        # Filter out padding/special tokens if needed
        valid_mask = labels_flat >= 0
        logits_valid = logits_flat[valid_mask]
        labels_valid = labels_flat[valid_mask]

        if len(labels_valid) == 0:
            return

        # Top-1 accuracy
        predictions = torch.argmax(logits_valid, dim=-1)
        self.correct += (predictions == labels_valid).sum().item()

        # Top-5 accuracy
        _, top5_preds = torch.topk(logits_valid, 5, dim=-1)
        top5_correct = (top5_preds == labels_valid.unsqueeze(-1)).any(dim=-1)
        self.top5_correct += top5_correct.sum().item()

        self.total += len(labels_valid)

    def compute(self) -> Dict[str, float]:
        """Compute accuracy metrics."""
        if self.total == 0:
            return {
                'accuracy': 0.0,
                'top5_accuracy': 0.0,
            }

        return {
            'accuracy': self.correct / self.total,
            'top5_accuracy': self.top5_correct / self.total,
        }


class QuantizationErrorMetric:
    """
    Compute quantization-specific error metrics.
    """

    def __init__(self):
        self.fp32_loss = None
        self.quant_loss = None
        self.losses_fp32 = []
        self.losses_quant = []

    def update(self,
               fp32_logits: Optional[torch.Tensor] = None,
               quant_logits: torch.Tensor = None,
               labels: torch.Tensor = None,
               loss_fn=None):
        """
        Update quantization error metrics.

        Args:
            fp32_logits: Full precision logits (for comparison)
            quant_logits: Quantized logits
            labels: Ground truth labels
            loss_fn: Loss function to use
        """
        if loss_fn is None:
            loss_fn = torch.nn.CrossEntropyLoss()

        if fp32_logits is not None and labels is not None:
            loss_fp32 = loss_fn(
                fp32_logits.reshape(-1, fp32_logits.shape[-1]),
                labels.reshape(-1)
            )
            self.losses_fp32.append(loss_fp32.item())

        if quant_logits is not None and labels is not None:
            loss_quant = loss_fn(
                quant_logits.reshape(-1, quant_logits.shape[-1]),
                labels.reshape(-1)
            )
            self.losses_quant.append(loss_quant.item())

    def compute(self) -> Dict[str, float]:
        """
        Compute quantization error metrics.

        Returns:
            Dict with degradation metrics
        """
        if not self.losses_fp32 or not self.losses_quant:
            return {}

        mean_fp32 = np.mean(self.losses_fp32)
        mean_quant = np.mean(self.losses_quant)

        loss_increase = mean_quant - mean_fp32
        loss_increase_percent = (loss_increase / mean_fp32) * 100 if mean_fp32 > 0 else 0

        ppl_fp32 = np.exp(mean_fp32)
        ppl_quant = np.exp(mean_quant)
        ppl_increase_percent = ((ppl_quant - ppl_fp32) / ppl_fp32) * 100 if ppl_fp32 > 0 else 0

        return {
            'fp32_loss': mean_fp32,
            'quant_loss': mean_quant,
            'loss_increase': loss_increase,
            'loss_increase_percent': loss_increase_percent,
            'fp32_perplexity': ppl_fp32,
            'quant_perplexity': ppl_quant,
            'perplexity_increase_percent': ppl_increase_percent,
        }
