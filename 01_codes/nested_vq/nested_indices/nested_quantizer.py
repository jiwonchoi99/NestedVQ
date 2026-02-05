"""
Nested Vector Quantizer

Main orchestrator for hierarchical nested quantization with:
- Hessian-weighted grouping
- Hessian-aware merging
- Error propagation
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass

from .hessian_weighted_grouping import HessianWeightedGrouping
from .hessian_aware_merger import HessianAwareMerger
from .error_propagation_manager import ErrorPropagationManager

logger = logging.getLogger(__name__)


@dataclass
class NestedQuantizationConfig:
    """Configuration for nested quantization."""
    min_bits: int = 8
    max_bits: int = 12
    bit_interval: int = 2
    use_hungarian: bool = True
    freq_sensitivity: float = 0.5
    use_error_propagation: bool = True
    error_compensation_strength: float = 1.0
    error_aggregation: str = 'mean'
    verbose: bool = True


class NestedVectorQuantizer:
    """
    Main nested vector quantizer with Hessian weighting and error propagation.
    """

    def __init__(self, config: NestedQuantizationConfig):
        self.config = config
        self.logger = logger

        # Get bit levels to generate
        self.bit_levels = list(range(config.min_bits, config.max_bits + 1, config.bit_interval))
        if config.max_bits not in self.bit_levels:
            self.bit_levels.append(config.max_bits)
        self.bit_levels.sort(reverse=True)  # Start from highest

        if self.config.verbose:
            self.logger.info(f"Nested VQ bit levels: {self.bit_levels}")

        self.grouper = HessianWeightedGrouping(
            use_hungarian=config.use_hungarian,
            freq_sensitivity=config.freq_sensitivity,
            verbose=config.verbose,
        )
        self.merger = HessianAwareMerger(verbose=config.verbose)
        self.error_manager = ErrorPropagationManager(verbose=config.verbose)

        # Storage for results
        self.codebooks: Dict[int, np.ndarray] = {}
        self.frequencies: Dict[int, np.ndarray] = {}
        self.permutations: Dict[int, np.ndarray] = {}
        self.old_to_new_mappings: Dict[int, np.ndarray] = {}
        self.error_stats: Dict[str, Dict] = {}

    def build_nested_hierarchy(self,
                              centroids_high_precision: np.ndarray,
                              frequency_high_precision: np.ndarray,
                              hessian_diag: np.ndarray,
                              data: np.ndarray,
                              assignments_high_precision: np.ndarray,
                              ) -> Dict:
        """
        Build complete nested hierarchy from highest precision down to lowest.

        Args:
            centroids_high_precision: [k, dim] high-precision centroids
            frequency_high_precision: [k] frequencies of each centroid
            hessian_diag: [dim] Hessian diagonal
            data: [n_samples, dim] training data
            assignments_high_precision: [n_samples] assignments to centroids

        Returns:
            Dict with nested quantization results
        """
        max_bits = self.bit_levels[0]  # Highest precision
        k_max = 2 ** max_bits

        if len(centroids_high_precision) != k_max:
            raise ValueError(
                f"High-precision centroids size {len(centroids_high_precision)} "
                f"doesn't match 2^{max_bits} = {k_max}"
            )

        # Start with highest precision
        current_centroids = centroids_high_precision.copy()
        current_frequency = frequency_high_precision.copy()
        current_assignments = assignments_high_precision.copy()
        current_data = data.copy()

        # Store highest precision
        self.codebooks[max_bits] = current_centroids.copy()
        self.frequencies[max_bits] = current_frequency.copy()

        if self.config.verbose:
            self.logger.info(f"\nLevel {max_bits}-bit: k={len(current_centroids)}")

        # Build hierarchy from high to low precision
        for level_idx in range(1, len(self.bit_levels)):
            current_bits = self.bit_levels[level_idx - 1]
            next_bits = self.bit_levels[level_idx]
            level_name = f"{current_bits}_{next_bits}"

            if self.config.verbose:
                self.logger.info(f"\n--- Building level {level_name} ---")

            # 1. Build optimal groups
            target_group_size = 2 ** (current_bits - next_bits)

            if self.config.verbose:
                self.logger.info(f"Building groups: {len(current_centroids)} -> "
                               f"{len(current_centroids) // target_group_size} "
                               f"(group size {target_group_size})")

            groups = self.grouper.find_groups_hierarchical(
                centroids=current_centroids,
                frequency=current_frequency,
                hessian_diag=hessian_diag,
                target_group_size=target_group_size,
                data=current_data,
                assignments=current_assignments,
            )

            # 2. Merge groups to create next level
            if self.config.verbose:
                self.logger.info(f"Merging {len(groups)} groups...")

            next_centroids, next_frequency, group_errors = self.merger.merge_all_groups(
                groups=groups,
                centroids=current_centroids,
                frequency=current_frequency,
                hessian_diag=hessian_diag,
                data=current_data,
                assignments=current_assignments,
            )

            # 3. Store error statistics
            for group_id, error_info in group_errors.items():
                self.error_manager.store_group_error(
                    level_name=level_name,
                    group_id=group_id,
                    error=error_info['error'],
                    stats=error_info['stats'],
                )
            self.error_stats[level_name] = group_errors

            # 4. Reorder current centroids to enable nesting
            centroids_reordered, permutation, old_to_new = self.grouper.reorder_centroids_by_groups(
                centroids=current_centroids,
                groups=groups,
                frequency=current_frequency,
            )

            # Store reordering info
            self.permutations[current_bits] = permutation
            self.old_to_new_mappings[current_bits] = old_to_new

            # 5. Create mapping from current-level centroid to next-level group
            # Each group in 'groups' will become one centroid in next_centroids
            centroid_to_group = np.zeros(len(current_centroids), dtype=np.int64)
            for group_idx, group in enumerate(groups):
                for centroid_idx in group:
                    centroid_to_group[centroid_idx] = group_idx

            # 6. Update assignments to map to group indices (next level)
            current_assignments = centroid_to_group[current_assignments]

            # 7. Prepare for next level
            current_centroids = next_centroids
            current_frequency = next_frequency

            # Apply error compensation if enabled
            if self.config.use_error_propagation:
                current_data = self.error_manager.apply_error_compensation(
                    data=current_data,
                    indices=current_assignments,
                    level_name=level_name,
                    compensation_strength=self.config.error_compensation_strength,
                )

            # Store this level's codebook
            self.codebooks[next_bits] = current_centroids.copy()
            self.frequencies[next_bits] = current_frequency.copy()

            if self.config.verbose:
                self.logger.info(f"Level {next_bits}-bit: k={len(current_centroids)}")
                error_summary = self.error_manager.get_level_summary(level_name)
                self.logger.info(f"  Error - Avg Mag: {error_summary.get('avg_magnitude', 0):.6f}, "
                               f"Max Mag: {error_summary.get('max_magnitude', 0):.6f}")

        # Final reordering for lowest precision
        if len(self.bit_levels) > 1:
            # Find which groups were used for lowest level
            lowest_bits = self.bit_levels[-1]
            # Already handled above, no need to reorder lowest level

        if self.config.verbose:
            self.logger.info("\n" + "=" * 80)
            self.logger.info("Nested hierarchy complete!")
            self.error_manager.print_summary()

        return {
            'codebooks': self.codebooks,
            'frequencies': self.frequencies,
            'permutations': self.permutations,
            'old_to_new_mappings': self.old_to_new_mappings,
            'error_stats': self.error_stats,
            'bit_levels': self.bit_levels,
        }

    def get_indices_for_precision(self,
                                  indices_original: np.ndarray,
                                  source_bits: int,
                                  target_bits: int,
                                  ) -> np.ndarray:
        """
        Get indices for a specific precision level.

        From highest precision indices, extract target precision via bit-shift.

        Args:
            indices_original: [n_samples] original indices at source_bits precision
            source_bits: Source precision (highest, where indices are stored)
            target_bits: Target precision to extract

        Returns:
            indices_target: [n_samples] indices for target precision
        """
        if source_bits < target_bits:
            raise ValueError(f"Source precision {source_bits} < target {target_bits}")

        if source_bits == target_bits:
            return indices_original.copy()

        # Right-shift to extract lower precision
        shift = source_bits - target_bits
        indices_target = indices_original >> shift

        return indices_target

    def get_codebook(self, bits: int) -> Optional[np.ndarray]:
        """Get codebook for specific precision."""
        return self.codebooks.get(bits, None)

    def get_frequency(self, bits: int) -> Optional[np.ndarray]:
        """Get frequency array for specific precision."""
        return self.frequencies.get(bits, None)

    def save_quantization(self, save_dir: str) -> None:
        """
        Save nested quantization results.

        Args:
            save_dir: Directory to save to
        """
        import os
        os.makedirs(save_dir, exist_ok=True)

        for bits, codebook in self.codebooks.items():
            np.save(f"{save_dir}/codebook_{bits}bit.npy", codebook)
            np.save(f"{save_dir}/frequency_{bits}bit.npy", self.frequencies[bits])

        # Save permutations
        for bits, perm in self.permutations.items():
            np.save(f"{save_dir}/permutation_{bits}bit.npy", perm)

        # Save mappings
        for bits, mapping in self.old_to_new_mappings.items():
            np.save(f"{save_dir}/old_to_new_{bits}bit.npy", mapping)

        if self.config.verbose:
            self.logger.info(f"Saved nested quantization to {save_dir}")

    def load_quantization(self, load_dir: str) -> None:
        """Load nested quantization results."""
        import os

        self.codebooks.clear()
        self.frequencies.clear()
        self.permutations.clear()
        self.old_to_new_mappings.clear()

        for bits in self.bit_levels:
            codebook_path = f"{load_dir}/codebook_{bits}bit.npy"
            if os.path.exists(codebook_path):
                self.codebooks[bits] = np.load(codebook_path)
                self.frequencies[bits] = np.load(f"{load_dir}/frequency_{bits}bit.npy")

                perm_path = f"{load_dir}/permutation_{bits}bit.npy"
                if os.path.exists(perm_path):
                    self.permutations[bits] = np.load(perm_path)

                mapping_path = f"{load_dir}/old_to_new_{bits}bit.npy"
                if os.path.exists(mapping_path):
                    self.old_to_new_mappings[bits] = np.load(mapping_path)

        if self.config.verbose:
            self.logger.info(f"Loaded nested quantization from {load_dir}")
