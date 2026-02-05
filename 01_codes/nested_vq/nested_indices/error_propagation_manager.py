"""
Error Propagation Manager

Tracks and manages quantization errors for GPTQ-style error propagation.
When merging centroids introduces error, we can:
1. Track the error per dimension
2. Propagate it to subsequent quantization steps
3. Compensate by adjusting data in next level
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class ErrorPropagationManager:
    """
    Manages quantization error tracking and propagation across nested levels.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.error_store: Dict[str, Dict] = {}

    def store_group_error(self,
                         level_name: str,
                         group_id: int,
                         error: np.ndarray,
                         stats: Dict,
                         ) -> None:
        """
        Store quantization error from merging a group.

        Args:
            level_name: Name of quantization level (e.g., '12_10', '10_8')
            group_id: ID of the merged group
            error: [n_samples, dim] reconstruction error
            stats: Dictionary of error statistics
        """
        if level_name not in self.error_store:
            self.error_store[level_name] = {}

        if error is not None:
            # Compute error statistics
            mean_error = np.mean(error, axis=0)
            std_error = np.std(error, axis=0)
            magnitude = np.linalg.norm(error)

            self.error_store[level_name][group_id] = {
                'error': error,
                'mean': mean_error,
                'std': std_error,
                'magnitude': magnitude,
                'n_samples': len(error),
                'stats': stats,
            }
        else:
            self.error_store[level_name][group_id] = {
                'error': None,
                'mean': None,
                'std': None,
                'magnitude': 0.0,
                'n_samples': 0,
                'stats': stats,
            }

    def get_propagation_error(self,
                             level_name: str,
                             group_id: int,
                             aggregation: str = 'mean',
                             ) -> Optional[np.ndarray]:
        """
        Get stored error for propagation to next level.

        Args:
            level_name: Name of quantization level
            group_id: ID of the group
            aggregation: How to aggregate ('mean', 'max', 'median')

        Returns:
            Error vector to propagate, or None if not available
        """
        if level_name not in self.error_store or group_id not in self.error_store[level_name]:
            return None

        error_data = self.error_store[level_name][group_id]

        if aggregation == 'mean':
            return error_data.get('mean', None)
        elif aggregation == 'std':
            return error_data.get('std', None)
        elif aggregation == 'max':
            if error_data['error'] is not None:
                return np.max(np.abs(error_data['error']), axis=0)
            return None
        elif aggregation == 'median':
            if error_data['error'] is not None:
                return np.median(error_data['error'], axis=0)
            return None
        else:
            raise ValueError(f"Unknown aggregation method: {aggregation}")

    def apply_error_compensation(self,
                                data: np.ndarray,
                                indices: np.ndarray,
                                level_name: str,
                                compensation_strength: float = 1.0,
                                ) -> np.ndarray:
        """
        Apply error compensation to data before next quantization step.

        Similar to GPTQ: subtract propagated error from data to compensate
        for previous level's quantization error.

        Args:
            data: [n_samples, dim] data to compensate
            indices: [n_samples] which group each sample belongs to
            level_name: Name of error level to retrieve
            compensation_strength: Scale factor (1.0 = full compensation)

        Returns:
            compensated_data: [n_samples, dim] data with error removed
        """
        compensated_data = data.copy()

        if level_name not in self.error_store:
            return compensated_data

        for group_id in self.error_store[level_name].keys():
            mask = indices == group_id
            if np.sum(mask) == 0:
                continue

            mean_error = self.get_propagation_error(level_name, group_id, aggregation='mean')
            if mean_error is not None:
                compensated_data[mask] -= compensation_strength * mean_error[np.newaxis, :]

        return compensated_data

    def compute_cumulative_error(self,
                                data: np.ndarray,
                                assignments_per_level: Dict[str, np.ndarray],
                                ) -> Dict:
        """
        Compute cumulative error across all levels.

        Args:
            data: [n_samples, dim] original data
            assignments_per_level: Dict mapping level_name -> assignments

        Returns:
            Dict with cumulative error statistics
        """
        cumulative_error = np.zeros_like(data)

        for level_name, assignments in assignments_per_level.items():
            for group_id in np.unique(assignments):
                mask = assignments == group_id
                mean_error = self.get_propagation_error(level_name, group_id)
                if mean_error is not None:
                    cumulative_error[mask] += mean_error[np.newaxis, :]

        total_error_norm = np.linalg.norm(cumulative_error)
        mse = np.mean(cumulative_error ** 2)

        return {
            'cumulative_error': cumulative_error,
            'total_error_norm': total_error_norm,
            'mse': mse,
            'rmse': np.sqrt(mse),
        }

    def get_level_summary(self, level_name: str) -> Dict:
        """
        Get summary statistics for a quantization level.

        Args:
            level_name: Name of quantization level

        Returns:
            Dict with level statistics
        """
        if level_name not in self.error_store:
            return {}

        errors = self.error_store[level_name]
        magnitudes = [e['magnitude'] for e in errors.values()]
        n_samples = [e['n_samples'] for e in errors.values()]

        return {
            'level_name': level_name,
            'num_groups': len(errors),
            'avg_magnitude': np.mean(magnitudes),
            'max_magnitude': np.max(magnitudes),
            'total_samples': np.sum(n_samples),
            'mean_samples_per_group': np.mean(n_samples),
        }

    def print_summary(self) -> None:
        """Print summary of all stored errors."""
        logger.info("=" * 80)
        logger.info("Error Propagation Summary")
        logger.info("=" * 80)

        for level_name in sorted(self.error_store.keys()):
            summary = self.get_level_summary(level_name)
            logger.info(f"\nLevel: {level_name}")
            logger.info(f"  Groups: {summary.get('num_groups', 0)}")
            logger.info(f"  Avg Error Magnitude: {summary.get('avg_magnitude', 0):.6f}")
            logger.info(f"  Max Error Magnitude: {summary.get('max_magnitude', 0):.6f}")
            logger.info(f"  Total Samples: {summary.get('total_samples', 0)}")

    def get_error_compensation_schedule(self,
                                       levels: List[str],
                                       schedule_type: str = 'uniform',
                                       ) -> Dict[str, float]:
        """
        Get compensation strength for each level.

        Args:
            levels: List of level names in order (e.g., ['12_10', '10_8'])
            schedule_type: Type of schedule ('uniform', 'decreasing', 'increasing')

        Returns:
            Dict mapping level_name -> compensation_strength
        """
        n_levels = len(levels)

        if schedule_type == 'uniform':
            return {level: 1.0 for level in levels}

        elif schedule_type == 'decreasing':
            # More compensation for earlier levels
            return {
                level: (n_levels - i) / n_levels
                for i, level in enumerate(levels)
            }

        elif schedule_type == 'increasing':
            # More compensation for later levels
            return {
                level: (i + 1) / n_levels
                for i, level in enumerate(levels)
            }

        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")

    def clear(self) -> None:
        """Clear all stored error data."""
        self.error_store.clear()
