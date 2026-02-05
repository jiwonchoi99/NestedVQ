"""
Hessian-Aware Centroid Merging

Derives new centroids from groups using:
1. Hessian-weighted averaging
2. Error computation and tracking
3. Data-aware optimal centroid computation
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class HessianAwareMerger:
    """
    Merge centroid groups using Hessian-weighted optimization.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def merge_group_hessian_weighted(self,
                                    group_indices: List[int],
                                    centroids: np.ndarray,
                                    frequency: np.ndarray,
                                    hessian_diag: np.ndarray,
                                    data: Optional[np.ndarray] = None,
                                    assignments: Optional[np.ndarray] = None,
                                    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Merge a group of centroids using Hessian-weighted method.

        Two strategies:
        1. If data and assignments available: Compute optimal centroid from actual data points
        2. Otherwise: Weighted average of centroids (weighted by frequency and Hessian)

        Args:
            group_indices: Indices of centroids to merge
            centroids: [k, dim] all centroids
            frequency: [k] usage frequency of each centroid
            hessian_diag: [dim] Hessian diagonal
            data: [n_samples, dim] original data points
            assignments: [n_samples] which centroid each point is assigned to

        Returns:
            merged_centroid: [dim] new merged centroid
            error: [n_samples_in_group, dim] reconstruction error for points in group
            stats: Dict containing statistics
        """
        group_indices = list(group_indices)
        k, dim = centroids.shape

        # Ensure valid types
        centroids = np.asarray(centroids, dtype=np.float32)
        hessian_diag = np.asarray(hessian_diag, dtype=np.float32)

        if data is not None and assignments is not None:
            # Data-aware optimal centroid
            merged_centroid, error, stats = self._merge_with_data(
                group_indices, centroids, frequency, hessian_diag, data, assignments
            )
        else:
            # Data-free Hessian-weighted average
            merged_centroid, error, stats = self._merge_hessian_weighted(
                group_indices, centroids, frequency, hessian_diag
            )

        return merged_centroid, error, stats

    def _merge_with_data(self,
                        group_indices: List[int],
                        centroids: np.ndarray,
                        frequency: np.ndarray,
                        hessian_diag: np.ndarray,
                        data: np.ndarray,
                        assignments: np.ndarray,
                        ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Merge using actual data points assigned to the group.

        Computes centroid that minimizes Hessian-weighted reconstruction error
        over all data points assigned to any centroid in the group.

        Args:
            group_indices: Which centroids to merge
            centroids: [k, dim] all centroids
            frequency: [k] centroid frequencies
            hessian_diag: [dim] Hessian diagonal
            data: [n_samples, dim] data points
            assignments: [n_samples] centroid assignments

        Returns:
            merged_centroid: [dim] optimal centroid
            error: [n_points, dim] error for each point
            stats: Dictionary of statistics
        """
        # Find all data points assigned to this group
        mask = np.isin(assignments, group_indices)
        group_data = data[mask]  # [n_group, dim]

        if len(group_data) == 0:
            # No data in group, fall back to weighted average
            return self._merge_hessian_weighted(group_indices, centroids, frequency, hessian_diag)

        n_group = len(group_data)

        # Compute Hessian-weighted optimal centroid
        # For per-dimension weighted optimization:
        # argmin_c Σ_i Σ_d H[d] * (data[i,d] - c[d])^2
        # Solution: c[d] = mean(data[:,d]) for each dimension
        # The Hessian weights the importance of each dimension in the objective,
        # but the optimal c[d] is still the simple mean of data in dimension d.
        #
        # For sample-weighted optimization (if samples have different importance):
        # c = Σ_i (w[i] * data[i]) / Σ_i w[i]

        # Simple mean is optimal for L2 reconstruction
        merged_centroid = np.mean(group_data, axis=0)

        # Compute error
        reconstructed = merged_centroid[np.newaxis, :]  # Broadcast
        error = group_data - reconstructed

        # Compute Hessian-weighted error for statistics
        H_sqrt = np.sqrt(np.abs(hessian_diag) + 1e-8)

        # Compute statistics
        stats = {
            'n_points': n_group,
            'error_mean': np.mean(error),
            'error_std': np.std(error),
            'error_l2': np.linalg.norm(error),
            'error_hessian_weighted': np.sqrt(np.sum((error * H_sqrt[np.newaxis, :]) ** 2)) / n_group,
            'method': 'data_aware',
        }

        return merged_centroid, error, stats

    def _merge_hessian_weighted(self,
                               group_indices: List[int],
                               centroids: np.ndarray,
                               frequency: np.ndarray,
                               hessian_diag: np.ndarray,
                               ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Hessian-weighted average of centroids when data is unavailable.

        Args:
            group_indices: Which centroids to merge
            centroids: [k, dim] all centroids
            frequency: [k] centroid frequencies
            hessian_diag: [dim] Hessian diagonal

        Returns:
            merged_centroid: [dim] weighted average
            error: None (not computed without data)
            stats: Dictionary of statistics
        """
        group_indices = list(group_indices)

        # Frequency-weighted average of centroids
        group_centroids = centroids[group_indices]  # [n_group, dim]
        group_frequency = frequency[group_indices]  # [n_group]

        # Weighted average by frequency: Σ (freq[i] * c[i]) / Σ freq[i]
        # This gives more weight to centroids that represent more data points
        total_freq = np.sum(group_frequency) + 1e-8
        weights = group_frequency / total_freq  # [n_group]
        merged_centroid = np.sum(weights[:, np.newaxis] * group_centroids, axis=0)

        stats = {
            'n_centroids': len(group_indices),
            'total_frequency': np.sum(group_frequency),
            'method': 'hessian_weighted',
        }

        return merged_centroid, None, stats

    def merge_all_groups(self,
                        groups: List[List[int]],
                        centroids: np.ndarray,
                        frequency: np.ndarray,
                        hessian_diag: np.ndarray,
                        data: Optional[np.ndarray] = None,
                        assignments: Optional[np.ndarray] = None,
                        ) -> Tuple[np.ndarray, np.ndarray, Dict[int, Dict]]:
        """
        Merge all groups to create new level of codebook.

        Args:
            groups: List of groups, each containing centroid indices to merge
            centroids: [k, dim] current centroids
            frequency: [k] current frequencies
            hessian_diag: [dim] Hessian diagonal
            data: [n_samples, dim] original data
            assignments: [n_samples] centroid assignments

        Returns:
            new_centroids: [n_groups, dim] merged centroids
            new_frequency: [n_groups] merged frequencies
            error_stats: Dict mapping group_id -> error statistics
        """
        new_centroids = []
        new_frequency = []
        error_stats = {}

        for group_id, group_indices in enumerate(groups):
            merged_centroid, error, stats = self.merge_group_hessian_weighted(
                group_indices,
                centroids,
                frequency,
                hessian_diag,
                data,
                assignments,
            )

            new_centroids.append(merged_centroid)
            new_frequency.append(np.sum(frequency[list(group_indices)]))
            error_stats[group_id] = {
                'stats': stats,
                'error': error,  # May be None if data not available
            }

            if self.verbose and group_id % 100 == 0:
                logger.info(f"Merged group {group_id}/{len(groups)}: {stats}")

        new_centroids = np.array(new_centroids, dtype=np.float32)
        new_frequency = np.array(new_frequency, dtype=np.float32)

        if self.verbose:
            logger.info(f"Merged {len(groups)} groups: "
                       f"{len(centroids)} -> {len(new_centroids)} centroids")

        return new_centroids, new_frequency, error_stats

    def compute_reconstruction_error(self,
                                     data: np.ndarray,
                                     assignments: np.ndarray,
                                     centroids: np.ndarray,
                                     hessian_diag: Optional[np.ndarray] = None,
                                     ) -> Dict:
        """
        Compute reconstruction error statistics.

        Args:
            data: [n_samples, dim] data points
            assignments: [n_samples] centroid assignments
            centroids: [k, dim] centroids
            hessian_diag: [dim] Hessian diagonal for weighted error

        Returns:
            Dict with error metrics
        """
        reconstructed = centroids[assignments]
        error = data - reconstructed

        metrics = {
            'mse': np.mean(error ** 2),
            'rmse': np.sqrt(np.mean(error ** 2)),
            'l2_norm': np.linalg.norm(error),
            'max_error': np.max(np.abs(error)),
            'mean_error': np.mean(np.abs(error)),
        }

        if hessian_diag is not None:
            H_sqrt = np.sqrt(np.abs(hessian_diag) + 1e-8)
            weighted_error = error * H_sqrt[np.newaxis, :]
            metrics['hessian_weighted_mse'] = np.mean(weighted_error ** 2)
            metrics['hessian_weighted_rmse'] = np.sqrt(np.mean(weighted_error ** 2))

        return metrics
