"""
Hessian-Weighted Optimal Centroid Grouping

This module implements optimal grouping of centroids using:
1. Hessian-weighted distance metric
2. Frequency weighting (importance of centroids)
3. Hungarian algorithm for global optimality or greedy with 2-opt improvement
"""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


class HessianWeightedGrouping:
    """
    Find optimal grouping of centroids using Hessian-weighted distance and frequency weighting.
    """

    def __init__(self,
                 use_hungarian: bool = True,
                 freq_sensitivity: float = 0.5,
                 verbose: bool = False):
        """
        Args:
            use_hungarian: Use Hungarian algorithm (True) or greedy+2opt (False)
            freq_sensitivity: Weight factor for frequency penalty (0.0-1.0)
            verbose: Enable verbose logging
        """
        self.use_hungarian = use_hungarian
        self.freq_sensitivity = freq_sensitivity
        self.verbose = verbose

    def compute_hessian_weighted_distance(self,
                                         centroids: np.ndarray,
                                         hessian_diag: np.ndarray,
                                         data: Optional[np.ndarray] = None,
                                         assignments: Optional[np.ndarray] = None,
                                         ) -> np.ndarray:
        """
        Compute Hessian-weighted pairwise distances between centroids.

        Args:
            centroids: [k, dim] centroid vectors
            hessian_diag: [dim] Hessian diagonal values
            data: [n_samples, dim] original data (optional, for per-centroid H weighting)
            assignments: [n_samples] which centroid each sample is assigned to

        Returns:
            distance_matrix: [k, k] pairwise Hessian-weighted distances
        """
        k, dim = centroids.shape

        # Ensure types
        centroids = np.asarray(centroids, dtype=np.float32)
        hessian_diag = np.asarray(hessian_diag, dtype=np.float32)

        if len(hessian_diag) != dim:
            raise ValueError(f"Hessian diagonal dim {len(hessian_diag)} != centroid dim {dim}")

        # Compute Hessian-weighted distances: (c_i - c_j)^T * H * (c_i - c_j)
        distances = np.zeros((k, k), dtype=np.float32)

        # Broadcast H weighting
        H_sqrt = np.sqrt(np.abs(hessian_diag) + 1e-8)  # Add small epsilon for stability
        centroids_weighted = centroids * H_sqrt[np.newaxis, :]

        # Compute pairwise L2 distance on weighted space
        for i in range(k):
            for j in range(i + 1, k):
                dist = np.sum((centroids_weighted[i] - centroids_weighted[j]) ** 2)
                distances[i, j] = dist
                distances[j, i] = dist

        return distances

    def compute_frequency_importance(self,
                                     frequency: np.ndarray,
                                     hessian_diag: np.ndarray,
                                     data: Optional[np.ndarray] = None,
                                     assignments: Optional[np.ndarray] = None,
                                     ) -> np.ndarray:
        """
        Compute importance score for each centroid based on frequency and Hessian.

        Args:
            frequency: [k] how often each centroid is used
            hessian_diag: [dim] Hessian diagonal
            data: [n_samples, dim] original data
            assignments: [n_samples] centroid assignments

        Returns:
            importance: [k] importance score for each centroid
        """
        k = len(frequency)
        importance = np.zeros(k, dtype=np.float32)

        # Base importance from frequency
        frequency_norm = frequency / (frequency.sum() + 1e-8)
        importance = frequency_norm

        # Optionally boost by Hessian sensitivity
        if data is not None and assignments is not None:
            for i in range(k):
                mask = assignments == i
                if np.sum(mask) > 0:
                    # Average Hessian weight for samples assigned to this centroid
                    h_sensitivity = np.mean(hessian_diag[np.any(data[mask] != 0, axis=0)])
                    importance[i] *= (1.0 + h_sensitivity)

        return importance / (importance.sum() + 1e-8)

    def build_cost_matrix_pairwise(self,
                                   distance_matrix: np.ndarray,
                                   frequency: np.ndarray,
                                   importance: Optional[np.ndarray] = None,
                                   ) -> np.ndarray:
        """
        Build cost matrix for pairwise matching (k -> k/2).

        Penalty high-frequency important centroids from being merged.

        Args:
            distance_matrix: [k, k] pairwise distances
            frequency: [k] centroid frequencies
            importance: [k] centroid importance scores

        Returns:
            cost_matrix: [k, k] cost for pairing each centroid i with j
        """
        k = len(frequency)
        cost_matrix = np.zeros((k, k), dtype=np.float32)

        if importance is None:
            importance = frequency / (frequency.sum() + 1e-8)

        # Frequency penalty: penalize merging high-importance centroids
        freq_penalty = np.maximum(frequency, 1.0) / (frequency.max() + 1e-8)

        for i in range(k):
            for j in range(k):
                if i == j:
                    cost_matrix[i, j] = np.inf
                else:
                    # Distance dominates, but penalize high-freq pairing
                    freq_cost = (freq_penalty[i] + freq_penalty[j]) * self.freq_sensitivity
                    cost_matrix[i, j] = distance_matrix[i, j] * (1.0 + freq_cost)

        return cost_matrix

    def greedy_matching_2opt(self,
                            distance_matrix: np.ndarray,
                            cost_matrix: np.ndarray,
                            ) -> List[Tuple[int, int]]:
        """
        Greedy pairwise matching with 2-opt improvement.

        Args:
            distance_matrix: [k, k] pairwise distances
            cost_matrix: [k, k] cost matrix

        Returns:
            pairs: List of (i, j) pairs with i < j
        """
        k = distance_matrix.shape[0]

        # Sort edges by distance (greedy)
        edges = []
        for i in range(k):
            for j in range(i + 1, k):
                edges.append((distance_matrix[i, j], i, j))
        edges.sort()

        used = np.zeros(k, dtype=bool)
        pairs = []

        for dist, i, j in edges:
            if not used[i] and not used[j]:
                pairs.append((i, j))
                used[i] = True
                used[j] = True
                if len(pairs) == k // 2:
                    break

        # Handle remaining unpaired vertices
        unpaired = np.where(~used)[0]
        while len(unpaired) >= 2:
            i, j = unpaired[0], unpaired[1]
            pairs.append((min(i, j), max(i, j)))
            unpaired = unpaired[2:]

        # 2-opt improvement: try swapping
        improved = True
        max_iterations = 10
        iteration = 0

        while improved and iteration < max_iterations:
            improved = False
            iteration += 1

            for idx1, (a, b) in enumerate(pairs):
                for idx2, (c, d) in enumerate(pairs):
                    if idx1 >= idx2:
                        continue

                    # Try swap: (a,b) + (c,d) vs (a,c) + (b,d)
                    current_cost = distance_matrix[a, b] + distance_matrix[c, d]
                    new_cost = distance_matrix[a, c] + distance_matrix[b, d]

                    if new_cost < current_cost:
                        pairs[idx1] = (min(a, c), max(a, c))
                        pairs[idx2] = (min(b, d), max(b, d))
                        improved = True
                        break

                if improved:
                    break

        return pairs

    def find_optimal_pairings(self,
                             distance_matrix: np.ndarray,
                             cost_matrix: np.ndarray,
                             ) -> List[Tuple[int, int]]:
        """
        Find optimal pairwise matching using greedy algorithm with 2-opt improvement.

        Note: The Hungarian algorithm (linear_sum_assignment) is designed for bipartite
        matching, not for min-weight perfect matching on a general graph. For truly
        optimal general graph matching, we would need the Blossom algorithm (Edmonds' algorithm).

        For practical purposes, greedy with 2-opt provides good results and is more reliable.

        Args:
            distance_matrix: [k, k] pairwise distances
            cost_matrix: [k, k] cost matrix

        Returns:
            pairs: List of (i, j) pairs with i < j
        """
        k = distance_matrix.shape[0]

        if self.use_hungarian and k <= 512:
            # For small k, try Hungarian with careful extraction
            if self.verbose:
                logger.info(f"Using Hungarian algorithm for k={k}")

            try:
                pairs = self._hungarian_matching(cost_matrix, k)
                if len(pairs) == k // 2:
                    return sorted(pairs)
                else:
                    if self.verbose:
                        logger.warning(f"Hungarian gave {len(pairs)} pairs, expected {k // 2}. "
                                       f"Falling back to greedy.")
            except Exception as e:
                if self.verbose:
                    logger.warning(f"Hungarian failed: {e}. Falling back to greedy.")

        # Use greedy + 2-opt (more reliable for large k)
        if self.verbose:
            logger.info(f"Using greedy+2opt matching for k={k}")
        pairs = self.greedy_matching_2opt(distance_matrix, cost_matrix)

        return sorted(pairs)

    def _hungarian_matching(self, cost_matrix: np.ndarray, k: int) -> List[Tuple[int, int]]:
        """
        Extract pairwise matching using Hungarian algorithm.

        For min-weight perfect matching, we interpret the bipartite assignment as:
        - Row i is assigned to column j means vertex i wants to pair with vertex j
        - We extract consistent pairs where both vertices agree
        """
        # Make sure diagonal is infinity (can't pair with self)
        cost_for_hungarian = cost_matrix.copy()
        np.fill_diagonal(cost_for_hungarian, np.inf)

        row_ind, col_ind = linear_sum_assignment(cost_for_hungarian)

        # Build assignment: vertex i wants to pair with col_ind[i]
        # A valid pair (i, j) exists when i wants j AND j wants i
        pairs = []
        used = set()

        for i in range(k):
            if i in used:
                continue
            j = col_ind[i]
            if j in used or i == j:
                continue
            # Check if j also wants i (symmetric match)
            if col_ind[j] == i:
                pairs.append((min(i, j), max(i, j)))
                used.add(i)
                used.add(j)

        # If we still don't have enough pairs, greedily pair remaining
        remaining = [i for i in range(k) if i not in used]
        while len(remaining) >= 2:
            # Find best pair among remaining
            best_cost = np.inf
            best_pair = None
            for idx1, i in enumerate(remaining):
                for j in remaining[idx1 + 1:]:
                    if cost_matrix[i, j] < best_cost:
                        best_cost = cost_matrix[i, j]
                        best_pair = (i, j)
            if best_pair:
                pairs.append(best_pair)
                remaining.remove(best_pair[0])
                remaining.remove(best_pair[1])
            else:
                break

        return pairs

    def find_groups_hierarchical(self,
                                centroids: np.ndarray,
                                frequency: np.ndarray,
                                hessian_diag: np.ndarray,
                                target_group_size: int = 4,
                                data: Optional[np.ndarray] = None,
                                assignments: Optional[np.ndarray] = None,
                                ) -> List[List[int]]:
        """
        Create groups of target_group_size using hierarchical merging.

        For target_group_size=4: 4096 -> 2048 (pairs) -> 1024 (pairs of pairs)

        Args:
            centroids: [k, dim] centroid vectors
            frequency: [k] centroid frequencies
            hessian_diag: [dim] Hessian diagonal
            target_group_size: Size of each group (typically 4)
            data: [n_samples, dim] original data
            assignments: [n_samples] centroid assignments

        Returns:
            groups: List of groups, each containing target_group_size centroid indices
        """
        k = len(centroids)
        assert k % target_group_size == 0, f"k={k} not divisible by target_group_size={target_group_size}"

        # Hierarchical grouping: log2(target_group_size) iterations
        current_indices = np.arange(k)
        current_centroids = centroids.copy()
        current_frequency = frequency.copy()

        num_iterations = int(np.log2(target_group_size))

        for iteration in range(num_iterations):
            if self.verbose:
                logger.info(f"Hierarchical grouping iteration {iteration + 1}/{num_iterations}: "
                           f"{len(current_indices)} -> {len(current_indices) // 2}")

            # Compute distances and costs
            distances = self.compute_hessian_weighted_distance(
                current_centroids, hessian_diag, data, assignments
            )
            importance = self.compute_frequency_importance(
                current_frequency, hessian_diag, data, assignments
            )
            cost_matrix = self.build_cost_matrix_pairwise(distances, current_frequency, importance)

            # Find pairings
            pairs = self.find_optimal_pairings(distances, cost_matrix)

            # Group for next iteration
            next_indices = []
            next_centroids = []
            next_frequency = []

            for i, j in pairs:
                # Keep track of original indices
                next_indices.append([current_indices[i], current_indices[j]])

                # Merge centroids
                fi, fj = current_frequency[i], current_frequency[j]
                merged_centroid = (fi * current_centroids[i] + fj * current_centroids[j]) / (fi + fj + 1e-8)
                next_centroids.append(merged_centroid)
                next_frequency.append(fi + fj)

            current_indices = next_indices
            current_centroids = np.array(next_centroids)
            current_frequency = np.array(next_frequency)

        # Flatten to get groups of original centroid indices
        groups = []

        def flatten(node):
            # Handle numpy integers and Python integers
            if isinstance(node, (int, np.integer)):
                return [int(node)]
            elif isinstance(node, (list, np.ndarray)):
                result = []
                for item in node:
                    result.extend(flatten(item))
                return result
            else:
                raise TypeError(f"Unexpected type in flatten: {type(node)}")

        for group_node in current_indices:
            group = flatten(group_node)
            groups.append(group)

        if self.verbose:
            logger.info(f"Created {len(groups)} groups of size {len(groups[0]) if groups else 0}")

        return groups

    def reorder_centroids_by_groups(self,
                                    centroids: np.ndarray,
                                    groups: List[List[int]],
                                    frequency: Optional[np.ndarray] = None,
                                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Reorder centroids to create nested structure.

        Args:
            centroids: [k, dim] original centroid vectors
            groups: List of groups
            frequency: [k] centroid frequencies (for sorting within groups)

        Returns:
            centroids_reordered: [k, dim] reordered centroids
            permutation: [k] mapping from old to new indices
            old_to_new: [k] inverse mapping (for remapping indices)
        """
        new_order = []

        for group in groups:
            if frequency is not None:
                # Sort within group by frequency (high freq first - keep important at low indices)
                group_sorted = sorted(group, key=lambda i: -frequency[i])
            else:
                group_sorted = sorted(group)
            new_order.extend(group_sorted)

        permutation = np.array(new_order, dtype=np.int64)
        centroids_reordered = centroids[permutation]

        # Compute inverse mapping
        old_to_new = np.empty(len(permutation), dtype=np.int64)
        old_to_new[permutation] = np.arange(len(permutation))

        if self.verbose:
            logger.info(f"Reordered {len(centroids)} centroids")

        return centroids_reordered, permutation, old_to_new
