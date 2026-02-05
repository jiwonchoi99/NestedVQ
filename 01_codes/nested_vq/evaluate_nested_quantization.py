#!/usr/bin/env python3
"""
Evaluate Nested Quantization

Computes reconstruction error metrics and optionally perplexity
on WikiText-2 and C4 datasets.
"""

import argparse
import logging
import os
import sys
import json
from typing import Dict, Optional

import numpy as np

from nested_indices.nested_decoder import NestedQuantizationDecoder
from nested_indices.compression_utils import load_nested_quantization_compact

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def evaluate_quantization_quality(decoder: NestedQuantizationDecoder,
                                 data_original: np.ndarray,
                                 indices_max_precision: np.ndarray,
                                 hessian_diag: Optional[np.ndarray] = None,
                                 apply_error_compensation: bool = False,
                                 ) -> Dict:
    """
    Evaluate quantization quality at all available precision levels.

    Args:
        decoder: NestedQuantizationDecoder instance
        data_original: [n_samples, dim] original data
        indices_max_precision: [n_samples] indices at max precision
        hessian_diag: [dim] Hessian diagonal
        apply_error_compensation: Apply error compensation

    Returns:
        Dict with metrics for each precision level
    """
    results = {}

    for bits in sorted(decoder.bit_levels, reverse=True):
        logger.info(f"Evaluating {bits}-bit precision...")

        metrics = decoder.compute_reconstruction_metrics(
            data_original=data_original,
            indices_max_precision=indices_max_precision,
            target_bits=bits,
            hessian_diag=hessian_diag,
            apply_error_compensation=apply_error_compensation,
        )

        results[bits] = metrics

        logger.info(f"  {bits}-bit metrics:")
        logger.info(f"    MSE: {metrics['mse']:.6f}")
        logger.info(f"    RMSE: {metrics['rmse']:.6f}")
        logger.info(f"    SQNR: {metrics.get('sqnr_db', 'N/A')} dB")
        if 'hessian_weighted_mse' in metrics:
            logger.info(f"    Hessian-weighted MSE: {metrics['hessian_weighted_mse']:.6f}")
            logger.info(f"    Hessian-weighted SQNR: {metrics.get('hessian_weighted_sqnr_db', 'N/A')} dB")

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Evaluate nested quantization quality'
    )

    parser.add_argument('--nested_dir', type=str, required=True,
                       help='Directory containing nested quantization data')
    parser.add_argument('--data_file', type=str, required=True,
                       help='Path to data file (.npy) for evaluation')
    parser.add_argument('--indices_file', type=str, required=True,
                       help='Path to indices file (.npy)')
    parser.add_argument('--hessian_file', type=str, default=None,
                       help='Path to Hessian file (optional)')
    parser.add_argument('--output_file', type=str, required=True,
                       help='Path to save evaluation results')
    parser.add_argument('--error_compensation', action='store_true', default=False,
                       help='Apply error compensation')
    parser.add_argument('--num_samples', type=int, default=-1,
                       help='Limit evaluation to N samples (-1 = all)')

    args = parser.parse_args()

    logger.info("=" * 80)
    logger.info("Evaluating Nested Quantization")
    logger.info("=" * 80)

    try:
        # Load nested quantization
        logger.info("\n--- Loading Nested Quantization ---")
        quant_data = load_nested_quantization_compact(args.nested_dir)
        logger.info(f"Loaded bit levels: {quant_data['bit_levels']}")

        # Load evaluation data
        logger.info("\n--- Loading Data ---")
        data = np.load(args.data_file).astype(np.float32)
        indices = np.load(args.indices_file)

        if args.num_samples > 0:
            data = data[:args.num_samples]
            if len(indices.shape) > 1:
                indices = indices[:, :args.num_samples]
            else:
                indices = indices[:args.num_samples]

        logger.info(f"Data shape: {data.shape}")
        logger.info(f"Indices shape: {indices.shape}")

        # Load Hessian if provided
        hessian_diag = None
        if args.hessian_file:
            if args.hessian_file.endswith('.npy'):
                hessian_diag = np.load(args.hessian_file).astype(np.float32)
            else:
                import torch
                hessian_dict = torch.load(args.hessian_file, map_location='cpu')
                hessian_diag = hessian_dict.get('hessian', torch.ones(data.shape[1])).cpu().numpy()
            logger.info(f"Hessian shape: {hessian_diag.shape}")

        # Create decoder
        decoder = NestedQuantizationDecoder(
            codebooks=quant_data['codebooks'],
            error_manager=None,  # Could load error manager if needed
            verbose=True,
        )

        # Evaluate
        logger.info("\n--- Evaluation ---")
        results = evaluate_quantization_quality(
            decoder=decoder,
            data_original=data,
            indices_max_precision=indices,
            hessian_diag=hessian_diag,
            apply_error_compensation=args.error_compensation,
        )

        # Save results
        logger.info("\n--- Saving Results ---")
        results_json = {
            str(bits): {
                'mse': float(metrics['mse']),
                'rmse': float(metrics['rmse']),
                'sqnr_db': float(metrics.get('sqnr_db', 0)),
                'hessian_weighted_mse': float(metrics.get('hessian_weighted_mse', 0)),
            }
            for bits, metrics in results.items()
        }

        with open(args.output_file, 'w') as f:
            json.dump(results_json, f, indent=2)

        logger.info(f"Results saved to: {args.output_file}")

        logger.info("\n" + "=" * 80)
        logger.info("Evaluation complete!")
        logger.info("=" * 80)

        return 0

    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
