#!/usr/bin/env python3
"""
Example: Building and Evaluating Nested Quantization

Demonstrates the complete workflow for nested vector quantization
with Hessian-weighted grouping and error propagation.
"""

import numpy as np
import logging
from typing import Tuple

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import nested VQ components
from nested_indices import NestedVectorQuantizer, NestedQuantizationConfig
from nested_indices.nested_decoder import NestedQuantizationDecoder
from nested_indices.compression_utils import analyze_memory_savings


def generate_synthetic_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic weight data with Hessian for demonstration.

    Returns:
        Tuple of (data, centroids_12bit, frequency_12bit, hessian_diag)
    """
    np.random.seed(42)

    # Synthetic weight data [10000 samples, 256 dimensions]
    data = np.random.randn(10000, 256).astype(np.float32)

    # Synthetic Hessian diagonal (importance per dimension)
    hessian_diag = np.abs(np.random.randn(256)).astype(np.float32)
    hessian_diag = hessian_diag / hessian_diag.max()  # Normalize to [0, 1]

    # Synthetic 12-bit codebook (4096 centroids)
    centroids_12bit = np.random.randn(4096, 256).astype(np.float32)

    # Synthetic assignments (which centroid for each sample)
    assignments = np.random.randint(0, 4096, size=10000)

    # Compute frequencies
    unique, counts = np.unique(assignments, return_counts=True)
    frequency = np.zeros(4096, dtype=np.float32)
    frequency[unique] = counts

    return data, centroids_12bit, frequency, hessian_diag


def main():
    logger.info("=" * 80)
    logger.info("Nested Vector Quantization Example")
    logger.info("=" * 80)

    # 1. Generate synthetic data
    logger.info("\n1. Generating synthetic data...")
    data, centroids_12bit, frequency, hessian_diag = generate_synthetic_data()
    assignments_12bit = np.random.randint(0, 4096, size=len(data))

    logger.info(f"   Data shape: {data.shape}")
    logger.info(f"   Centroids shape: {centroids_12bit.shape}")
    logger.info(f"   Frequency shape: {frequency.shape}")
    logger.info(f"   Hessian shape: {hessian_diag.shape}")

    # 2. Configure nested quantization
    logger.info("\n2. Configuring nested quantization...")
    config = NestedQuantizationConfig(
        min_bits=8,
        max_bits=12,
        bit_interval=2,
        use_hungarian=True,
        freq_sensitivity=0.5,
        use_error_propagation=True,
        error_compensation_strength=1.0,
        verbose=True,
    )

    logger.info(f"   Min bits: {config.min_bits}")
    logger.info(f"   Max bits: {config.max_bits}")
    logger.info(f"   Bit interval: {config.bit_interval}")
    logger.info(f"   Bit levels to generate: {list(range(config.min_bits, config.max_bits + 1, config.bit_interval))}")

    # 3. Build nested hierarchy
    logger.info("\n3. Building nested hierarchy...")
    logger.info("   This may take a minute for large codebooks...")

    quantizer = NestedVectorQuantizer(config)

    result = quantizer.build_nested_hierarchy(
        centroids_high_precision=centroids_12bit,
        frequency_high_precision=frequency,
        hessian_diag=hessian_diag,
        data=data,
        assignments_high_precision=assignments_12bit,
    )

    logger.info(f"   Built {len(result['codebooks'])} codebooks")
    for bits in sorted(result['codebooks'].keys()):
        cb = result['codebooks'][bits]
        logger.info(f"   {bits}-bit: {cb.shape[0]} centroids × {cb.shape[1]} dimensions")

    # 4. Analyze memory savings
    logger.info("\n4. Memory analysis...")
    memory_analysis = analyze_memory_savings(
        result['codebooks'],
        config.max_bits,
        len(assignments_12bit),
    )

    logger.info(f"   Baseline ({memory_analysis['baseline_bits']}-bit): "
               f"{memory_analysis['baseline_memory_mb']:.2f} MB")
    for bits, comparison in sorted(memory_analysis['comparisons'].items()):
        logger.info(f"   {bits:2d}-bit: {comparison['memory_mb']:8.2f} MB "
                   f"({comparison['savings_percent']:6.1f}% savings)")

    # 5. Decode at different precisions
    logger.info("\n5. Decoding at different precision levels...")

    decoder = NestedQuantizationDecoder(
        codebooks=result['codebooks'],
        error_manager=None,
        verbose=False,
    )

    for bits in sorted(decoder.bit_levels, reverse=True):
        reconstructed = decoder.decode(
            indices_max_precision=assignments_12bit,
            target_bits=bits,
            apply_error_compensation=False,
        )

        error = data - reconstructed
        mse = np.mean(error ** 2)
        rmse = np.sqrt(mse)
        sqnr_db = 10 * np.log10(np.mean(data ** 2) / (mse + 1e-10))

        logger.info(f"   {bits}-bit: MSE={mse:.6f}, RMSE={rmse:.6f}, SQNR={sqnr_db:.2f} dB")

    # 6. With error compensation
    logger.info("\n6. With error compensation...")

    if quantizer.error_manager.error_store:
        for bits in sorted(decoder.bit_levels, reverse=True):
            reconstructed_with_comp = decoder.decode(
                indices_max_precision=assignments_12bit,
                target_bits=bits,
                apply_error_compensation=True,
            )

            error = data - reconstructed_with_comp
            mse = np.mean(error ** 2)
            rmse = np.sqrt(mse)
            sqnr_db = 10 * np.log10(np.mean(data ** 2) / (mse + 1e-10))

            logger.info(f"   {bits}-bit: MSE={mse:.6f}, RMSE={rmse:.6f}, SQNR={sqnr_db:.2f} dB")
    else:
        logger.info("   No error data available for compensation")

    # 7. Summary
    logger.info("\n" + "=" * 80)
    logger.info("Summary")
    logger.info("=" * 80)
    logger.info("✓ Successfully built nested quantization hierarchy")
    logger.info(f"✓ Generated {len(result['codebooks'])} codebooks")
    logger.info(f"✓ Memory savings: {memory_analysis['comparisons'][8]['savings_percent']:.1f}% "
               f"for 8-bit precision")
    logger.info("✓ Error propagation: Enabled")
    logger.info("\nNext steps:")
    logger.info("  1. Save results: quantizer.save_quantization('output_dir')")
    logger.info("  2. Evaluate on real data with evaluate_nested_quantization.py")
    logger.info("  3. Integrate with VPTQ layer quantizer")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()
