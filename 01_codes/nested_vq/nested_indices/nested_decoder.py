"""
Nested Quantization Decoder

Handles decoding of nested indices at different precision levels
with optional error compensation.
"""

import numpy as np
from typing import Optional, Dict
import logging

logger = logging.getLogger(__name__)


class NestedQuantizationDecoder:
    """
    Decode nested quantized indices at different precision levels.
    """

    def __init__(self, codebooks: Dict[int, np.ndarray], error_manager=None, verbose: bool = False):
        """
        Args:
            codebooks: Dict mapping bit_level -> codebook [k, dim]
            error_manager: Optional ErrorPropagationManager for error compensation
            verbose: Enable verbose logging
        """
        self.codebooks = codebooks
        self.error_manager = error_manager
        self.verbose = verbose

        self.bit_levels = sorted(codebooks.keys())
        self.max_bits = max(self.bit_levels)
        self.min_bits = min(self.bit_levels)

    def decode(self,
               indices_max_precision: np.ndarray,
               target_bits: int,
               apply_error_compensation: bool = False,
               ) -> np.ndarray:
        """
        Decode indices at target precision level.

        Args:
            indices_max_precision: [n_samples] indices at max precision
            target_bits: Target precision level
            apply_error_compensation: Apply GPTQ-style error compensation

        Returns:
            reconstructed: [n_samples, dim] reconstructed data
        """
        if target_bits not in self.bit_levels:
            raise ValueError(f"Target bits {target_bits} not in available levels {self.bit_levels}")

        # Extract indices for target precision
        if target_bits < self.max_bits:
            shift = self.max_bits - target_bits
            indices_target = indices_max_precision >> shift
        else:
            indices_target = indices_max_precision

        # Get codebook
        codebook = self.codebooks[target_bits]
        reconstructed = codebook[indices_target]

        # Apply error compensation if requested
        if apply_error_compensation and self.error_manager is not None:
            error_compensation = self._compute_cumulative_error_compensation(
                indices_max_precision,
                target_bits,
            )
            if error_compensation is not None:
                reconstructed += error_compensation

        return reconstructed

    def _compute_cumulative_error_compensation(self,
                                              indices_max_precision: np.ndarray,
                                              target_bits: int,
                                              ) -> Optional[np.ndarray]:
        """
        Compute cumulative error compensation from all merging levels
        down to target precision.

        Args:
            indices_max_precision: [n_samples] indices at max precision
            target_bits: Target precision level

        Returns:
            error_compensation: [n_samples, dim] or None
        """
        if self.error_manager is None:
            return None

        compensation = None
        n_samples = len(indices_max_precision)

        # bit_levels is sorted descending (e.g., [12, 10, 8])
        # We need to accumulate errors from levels above target_bits
        for level_idx in range(len(self.bit_levels) - 1):
            current_bits = self.bit_levels[level_idx]
            next_bits = self.bit_levels[level_idx + 1]

            # Only include error from levels at or above target precision
            if next_bits < target_bits:
                break  # No more relevant levels

            level_name = f"{current_bits}_{next_bits}"

            # Get indices at the current (higher) precision level
            shift_to_current = self.max_bits - current_bits
            current_level_indices = indices_max_precision >> shift_to_current

            for group_id in np.unique(current_level_indices):
                mask = current_level_indices == group_id
                error = self.error_manager.get_propagation_error(
                    level_name,
                    int(group_id),
                    aggregation='mean',
                )

                if error is not None:
                    if compensation is None:
                        compensation = np.zeros((n_samples, len(error)), dtype=np.float32)
                    compensation[mask] += error

        return compensation

    def compute_reconstruction_metrics(self,
                                       data_original: np.ndarray,
                                       indices_max_precision: np.ndarray,
                                       target_bits: int,
                                       hessian_diag: Optional[np.ndarray] = None,
                                       apply_error_compensation: bool = False,
                                       ) -> Dict:
        """
        Compute reconstruction error metrics.

        Args:
            data_original: [n_samples, dim] original data
            indices_max_precision: [n_samples] indices at max precision
            target_bits: Target precision level
            hessian_diag: [dim] Hessian diagonal for weighted metrics
            apply_error_compensation: Apply error compensation

        Returns:
            Dict with various error metrics
        """
        reconstructed = self.decode(
            indices_max_precision,
            target_bits,
            apply_error_compensation=apply_error_compensation,
        )

        error = data_original - reconstructed

        metrics = {
            'bit_level': target_bits,
            'mse': np.mean(error ** 2),
            'rmse': np.sqrt(np.mean(error ** 2)),
            'l2_norm': np.linalg.norm(error),
            'max_error': np.max(np.abs(error)),
            'mean_error': np.mean(np.abs(error)),
            'signal_power': np.mean(data_original ** 2),
        }

        # Compute SQNR (Signal-to-Quantization-Noise Ratio)
        if metrics['mse'] > 0:
            metrics['sqnr_db'] = 10 * np.log10(metrics['signal_power'] / metrics['mse'])
        else:
            metrics['sqnr_db'] = np.inf

        if hessian_diag is not None:
            H_sqrt = np.sqrt(np.abs(hessian_diag) + 1e-8)
            weighted_error = error * H_sqrt[np.newaxis, :]
            metrics['hessian_weighted_mse'] = np.mean(weighted_error ** 2)
            metrics['hessian_weighted_rmse'] = np.sqrt(metrics['hessian_weighted_mse'])
            metrics['hessian_weighted_sqnr_db'] = 10 * np.log10(
                np.mean((data_original * H_sqrt[np.newaxis, :]) ** 2) /
                (metrics['hessian_weighted_mse'] + 1e-8)
            )

        return metrics
