#!/usr/bin/env python3
"""
Build Nested Codebooks from VPTQ Quantization

Takes existing VPTQ quantized centroids and creates nested hierarchy
with Hessian-weighted grouping and error propagation.
"""

import argparse
import logging
import os
import sys
import json
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from nested_indices import (
    NestedVectorQuantizer,
    NestedQuantizationConfig,
)
from nested_indices.nested_decoder import NestedQuantizationDecoder
from nested_indices.compression_utils import (
    save_nested_quantization_compact,
    compute_memory_footprint,
    analyze_memory_savings,
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_vptq_centroids_indices(data_dir: str,
                               layer_idx: int,
                               module_type: str,
                               ) -> Dict:
    """
    Load VPTQ centroids and indices for a specific layer/module.

    Args:
        data_dir: Directory containing VPTQ saved data
        layer_idx: Layer index
        module_type: Module type (v, k, q, o, up, down, gate)

    Returns:
        Dict with centroids, indices, and frequencies
    """
    # Load centroids
    centroid_file = f"{data_dir}/layer_{layer_idx}_{module_type}_proj_centroids.npy"
    indices_file = f"{data_dir}/layer_{layer_idx}_{module_type}_proj_indices.npy"

    if not os.path.exists(centroid_file):
        raise FileNotFoundError(f"Centroids not found: {centroid_file}")
    if not os.path.exists(indices_file):
        raise FileNotFoundError(f"Indices not found: {indices_file}")

    centroids = np.load(centroid_file)
    indices = np.load(indices_file)

    logger.info(f"Loaded centroids: {centroids.shape}, indices: {indices.shape}")

    # Compute frequencies
    if len(indices.shape) == 1:
        unique, counts = np.unique(indices, return_counts=True)
        frequency = np.zeros(len(centroids[0]), dtype=np.float32)
        frequency[unique] = counts
    else:
        # indices might be [groups, vectors]
        unique, counts = np.unique(indices, return_counts=True)
        frequency = np.zeros(centroids.shape[0] if len(centroids.shape) == 2 else centroids.shape[1],
                            dtype=np.float32)
        frequency[unique] = counts

    return {
        'centroids': centroids.astype(np.float32),
        'indices': indices,
        'frequency': frequency,
    }


def load_hessian(hessian_path: str) -> np.ndarray:
    """Load Hessian diagonal for a layer."""
    if not os.path.exists(hessian_path):
        logger.warning(f"Hessian file not found: {hessian_path}, using uniform weights")
        return None

    hessian_dict = torch.load(hessian_path, map_location='cpu')
    hessian = hessian_dict.get('hessian', None)

    if hessian is None:
        logger.warning(f"No 'hessian' key in {hessian_path}")
        return None

    return hessian.cpu().numpy().astype(np.float32)


def build_nested_for_module(centroids: np.ndarray,
                           indices: np.ndarray,
                           frequency: np.ndarray,
                           hessian_diag: Optional[np.ndarray],
                           config: NestedQuantizationConfig,
                           ) -> Dict:
    """
    Build nested quantization for a single module.

    Args:
        centroids: [k, dim] centroid vectors
        indices: [n_samples] or [groups, samples] index assignments
        frequency: [k] frequency of each centroid
        hessian_diag: [dim] Hessian diagonal
        config: Configuration object

    Returns:
        Nested quantization result
    """
    # Flatten indices if multi-dimensional
    if len(indices.shape) > 1:
        indices = indices.flatten()

    # Ensure Hessian
    if hessian_diag is None:
        hessian_diag = np.ones(centroids.shape[1], dtype=np.float32)
        logger.info("Using uniform Hessian weights")

    # Create dummy data for error computation (would be actual weight data in production)
    # For now, we'll use None which disables error computation
    data = None
    assignments = indices

    # Build nested hierarchy
    quantizer = NestedVectorQuantizer(config)

    result = quantizer.build_nested_hierarchy(
        centroids_high_precision=centroids,
        frequency_high_precision=frequency,
        hessian_diag=hessian_diag,
        data=data,
        assignments_high_precision=assignments,
    )

    return result, quantizer


def main():
    parser = argparse.ArgumentParser(
        description='Build nested codebooks from VPTQ quantization'
    )

    parser.add_argument('--vptq_data_dir', type=str, required=True,
                       help='Directory containing VPTQ saved centroids and indices')
    parser.add_argument('--hessian_dir', type=str, default=None,
                       help='Directory containing Hessian files')
    parser.add_argument('--output_dir', type=str, required=True,
                       help='Directory to save nested quantization results')
    parser.add_argument('--layer_idx', type=int, required=True,
                       help='Layer index to process')
    parser.add_argument('--module_type', type=str, required=True,
                       choices=['v', 'k', 'q', 'o', 'up', 'down', 'gate'],
                       help='Module type')
    parser.add_argument('--min_bits', type=int, default=8,
                       help='Minimum precision bits')
    parser.add_argument('--max_bits', type=int, default=12,
                       help='Maximum precision bits')
    parser.add_argument('--bit_interval', type=int, default=2,
                       help='Interval between bit precisions')
    parser.add_argument('--use_hungarian', action='store_true', default=True,
                       help='Use Hungarian algorithm for optimal grouping')
    parser.add_argument('--freq_sensitivity', type=float, default=0.5,
                       help='Frequency sensitivity in grouping cost')
    parser.add_argument('--error_propagation', action='store_true', default=True,
                       help='Use error propagation')
    parser.add_argument('--verbose', action='store_true', default=True,
                       help='Verbose logging')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("=" * 80)
    logger.info("Building Nested Codebooks for VPTQ")
    logger.info("=" * 80)
    logger.info(f"Configuration:")
    logger.info(f"  Layer: {args.layer_idx}, Module: {args.module_type}")
    logger.info(f"  Bit precision: {args.min_bits}-{args.max_bits} (interval {args.bit_interval})")
    logger.info(f"  Hungarian: {args.use_hungarian}")
    logger.info(f"  Frequency sensitivity: {args.freq_sensitivity}")
    logger.info(f"  Error propagation: {args.error_propagation}")

    try:
        # Load VPTQ quantization data
        logger.info("\n--- Loading VPTQ Data ---")
        vptq_data = load_vptq_centroids_indices(
            args.vptq_data_dir,
            args.layer_idx,
            args.module_type,
        )

        centroids = vptq_data['centroids']
        indices = vptq_data['indices']
        frequency = vptq_data['frequency']

        logger.info(f"Centroids shape: {centroids.shape}")
        logger.info(f"Indices shape: {indices.shape}")
        logger.info(f"Frequency shape: {frequency.shape}")

        # Load Hessian if available
        hessian_diag = None
        if args.hessian_dir:
            hessian_file = f"{args.hessian_dir}/{args.layer_idx}_{args.module_type}.pt"
            hessian_diag = load_hessian(hessian_file)
            if hessian_diag is not None:
                logger.info(f"Hessian loaded: {hessian_diag.shape}")

        # Configuration
        config = NestedQuantizationConfig(
            min_bits=args.min_bits,
            max_bits=args.max_bits,
            bit_interval=args.bit_interval,
            use_hungarian=args.use_hungarian,
            freq_sensitivity=args.freq_sensitivity,
            use_error_propagation=args.error_propagation,
            verbose=args.verbose,
        )

        # Build nested hierarchy
        logger.info("\n--- Building Nested Hierarchy ---")
        result, quantizer = build_nested_for_module(
            centroids=centroids,
            indices=indices,
            frequency=frequency,
            hessian_diag=hessian_diag,
            config=config,
        )

        # Save results
        logger.info("\n--- Saving Results ---")
        save_nested_quantization_compact(args.output_dir, result)

        # Compute and save memory analysis
        logger.info("\n--- Memory Analysis ---")
        memory_analysis = analyze_memory_savings(
            result['codebooks'],
            args.max_bits,
            len(indices),
        )

        with open(f"{args.output_dir}/memory_analysis.json", 'w') as f:
            # Convert to JSON-serializable format
            json_data = {
                'baseline_bits': memory_analysis['baseline_bits'],
                'baseline_memory_mb': float(memory_analysis['baseline_memory_mb']),
                'comparisons': {
                    str(bits): {
                        'memory_mb': float(data['memory_mb']),
                        'savings_mb': float(data['savings_vs_baseline_mb']),
                        'savings_percent': float(data['savings_percent']),
                    }
                    for bits, data in memory_analysis['comparisons'].items()
                }
            }
            json.dump(json_data, f, indent=2)

        logger.info(f"\nMemory Analysis:")
        logger.info(f"  Baseline ({memory_analysis['baseline_bits']}-bit): "
                   f"{memory_analysis['baseline_memory_mb']:.2f} MB")
        for bits, data in sorted(memory_analysis['comparisons'].items()):
            logger.info(f"  {bits:2d}-bit: {data['memory_mb']:8.2f} MB "
                       f"({-data['savings_percent']:6.1f}% vs baseline)")

        logger.info("\n" + "=" * 80)
        logger.info("Nested codebook building complete!")
        logger.info(f"Results saved to: {args.output_dir}")
        logger.info("=" * 80)

        return 0

    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
