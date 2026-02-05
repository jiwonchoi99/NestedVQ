"""
Compression and Memory Utilities for Nested Quantization
"""

import numpy as np
import os
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def compute_memory_footprint(codebooks: Dict[int, np.ndarray],
                            indices_max_bits: int,
                            num_samples: int,
                            ) -> Dict[int, Dict]:
    """
    Compute memory footprint for nested quantization at each precision level.

    Args:
        codebooks: Dict mapping bit_level -> codebook [k, dim]
        indices_max_bits: Maximum precision used for index storage
        num_samples: Number of data samples

    Returns:
        Dict mapping bit_level -> memory breakdown
    """
    results = {}
    dtype_size = 4  # float32 = 4 bytes

    for bits, codebook in sorted(codebooks.items()):
        k, dim = codebook.shape

        # Codebook size
        codebook_size_bytes = codebook.nbytes  # Already in bytes
        codebook_size_mb = codebook_size_bytes / (1024 ** 2)

        # Index size (stored at max_bits precision)
        index_dtype_bytes = int(np.ceil(indices_max_bits / 8))
        indices_size_bytes = num_samples * index_dtype_bytes
        indices_size_mb = indices_size_bytes / (1024 ** 2)

        # Total for this level
        total_mb = codebook_size_mb + indices_size_mb

        results[bits] = {
            'codebook_size_mb': codebook_size_mb,
            'codebook_num_centroids': k,
            'codebook_dim': dim,
            'indices_size_mb': indices_size_mb,
            'indices_num_samples': num_samples,
            'total_mb': total_mb,
            'compression_ratio': codebook_size_mb / (num_samples * dim * dtype_size / (1024 ** 2)),
        }

    return results


def analyze_memory_savings(codebooks: Dict[int, np.ndarray],
                          indices_max_bits: int,
                          num_samples: int,
                          baseline_bits: Optional[int] = None,
                          ) -> Dict:
    """
    Analyze memory savings compared to baseline.

    Args:
        codebooks: Dict mapping bit_level -> codebook
        indices_max_bits: Maximum precision for index storage
        num_samples: Number of samples
        baseline_bits: Baseline precision for comparison (if None, use max_bits)

    Returns:
        Dict with savings analysis
    """
    from typing import Optional

    footprints = compute_memory_footprint(codebooks, indices_max_bits, num_samples)

    if baseline_bits is None:
        baseline_bits = max(codebooks.keys())

    baseline_footprint = footprints[baseline_bits]

    analysis = {
        'baseline_bits': baseline_bits,
        'baseline_memory_mb': baseline_footprint['total_mb'],
        'comparisons': {}
    }

    for bits, footprint in footprints.items():
        savings_mb = baseline_footprint['total_mb'] - footprint['total_mb']
        savings_percent = (savings_mb / baseline_footprint['total_mb']) * 100 if baseline_footprint['total_mb'] > 0 else 0

        analysis['comparisons'][bits] = {
            'memory_mb': footprint['total_mb'],
            'savings_vs_baseline_mb': savings_mb,
            'savings_percent': savings_percent,
        }

    return analysis


def save_nested_quantization_compact(save_dir: str,
                                    quantization_data: Dict,
                                    ) -> None:
    """
    Save nested quantization with optimal compression.

    Args:
        save_dir: Directory to save to
        quantization_data: Dict from NestedVectorQuantizer.build_nested_hierarchy()
    """
    os.makedirs(save_dir, exist_ok=True)

    # Save codebooks
    for bits, codebook in quantization_data['codebooks'].items():
        np.save(f"{save_dir}/codebook_{bits}bit.npy", codebook.astype(np.float32))

    # Save frequencies
    for bits, freq in quantization_data['frequencies'].items():
        np.save(f"{save_dir}/frequency_{bits}bit.npy", freq.astype(np.float32))

    # Save permutations (store as int32 for space efficiency)
    for bits, perm in quantization_data.get('permutations', {}).items():
        np.save(f"{save_dir}/permutation_{bits}bit.npy", perm.astype(np.int32))

    # Save old_to_new mappings
    for bits, mapping in quantization_data.get('old_to_new_mappings', {}).items():
        np.save(f"{save_dir}/old_to_new_{bits}bit.npy", mapping.astype(np.int32))

    # Save metadata
    metadata = {
        'bit_levels': quantization_data['bit_levels'],
        'num_levels': len(quantization_data['bit_levels']),
    }

    import json
    with open(f"{save_dir}/metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved nested quantization to {save_dir}")


def load_nested_quantization_compact(load_dir: str) -> Dict:
    """
    Load nested quantization from disk.

    Args:
        load_dir: Directory to load from

    Returns:
        Dict with loaded data
    """
    import json

    # Load metadata
    with open(f"{load_dir}/metadata.json", 'r') as f:
        metadata = json.load(f)

    bit_levels = metadata['bit_levels']

    codebooks = {}
    frequencies = {}
    permutations = {}
    old_to_new_mappings = {}

    for bits in bit_levels:
        codebook_path = f"{load_dir}/codebook_{bits}bit.npy"
        if os.path.exists(codebook_path):
            codebooks[bits] = np.load(codebook_path)
            frequencies[bits] = np.load(f"{load_dir}/frequency_{bits}bit.npy")

        perm_path = f"{load_dir}/permutation_{bits}bit.npy"
        if os.path.exists(perm_path):
            permutations[bits] = np.load(perm_path)

        mapping_path = f"{load_dir}/old_to_new_{bits}bit.npy"
        if os.path.exists(mapping_path):
            old_to_new_mappings[bits] = np.load(mapping_path)

    logger.info(f"Loaded nested quantization from {load_dir}")

    return {
        'codebooks': codebooks,
        'frequencies': frequencies,
        'permutations': permutations,
        'old_to_new_mappings': old_to_new_mappings,
        'bit_levels': bit_levels,
    }


def compute_index_shift(max_bits: int, target_bits: int) -> int:
    """
    Compute bit shift amount for extracting lower precision indices.

    Args:
        max_bits: Maximum precision (where indices are stored)
        target_bits: Target precision to extract

    Returns:
        Shift amount (right shift)
    """
    if max_bits < target_bits:
        raise ValueError(f"Max bits {max_bits} < target bits {target_bits}")
    return max_bits - target_bits


def estimate_model_memory_reduction(original_model_size_mb: float,
                                   weight_fraction_quantized: float,
                                   baseline_bits: int,
                                   target_bits: int,
                                   ) -> Dict:
    """
    Estimate total model memory reduction.

    Args:
        original_model_size_mb: Original model size in MB
        weight_fraction_quantized: Fraction of weights that are quantized (0-1)
        baseline_bits: Baseline precision (usually max_bits)
        target_bits: Target precision for comparison

    Returns:
        Dict with reduction estimates
    """
    quantized_fraction = weight_fraction_quantized
    unquantized_fraction = 1 - weight_fraction_quantized

    # Baseline: all quantized weights at baseline_bits precision (roughly float32)
    baseline_size = original_model_size_mb * quantized_fraction

    # Target: quantized weights at target_bits precision
    # Rough estimate: each centroid is stored once, indices are at target_bits
    # This is very conservative - actual savings depend on codebook reuse
    compression_ratio = baseline_bits / target_bits
    target_size = baseline_size / compression_ratio

    # Unquantized weights stay the same
    total_original = original_model_size_mb
    total_target = (unquantized_fraction * original_model_size_mb) + target_size

    reduction_mb = total_original - total_target
    reduction_percent = (reduction_mb / total_original) * 100 if total_original > 0 else 0

    return {
        'original_size_mb': total_original,
        'target_size_mb': total_target,
        'reduction_mb': reduction_mb,
        'reduction_percent': reduction_percent,
        'compression_ratio': original_model_size_mb / total_target if total_target > 0 else 1.0,
    }
