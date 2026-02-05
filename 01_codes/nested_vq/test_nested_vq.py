#!/usr/bin/env python3
"""
Test Suite for Nested Vector Quantization

Validates all components work correctly together.
"""

import numpy as np
import logging
import sys

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_imports():
    """Test that all modules can be imported."""
    logger.info("Testing imports...")
    try:
        from nested_indices import (
            HessianWeightedGrouping,
            HessianAwareMerger,
            ErrorPropagationManager,
            NestedVectorQuantizer,
            NestedQuantizationConfig,
        )
        from nested_indices.nested_decoder import NestedQuantizationDecoder
        from nested_indices.compression_utils import analyze_memory_savings
        logger.info("✓ All imports successful")
        return True
    except Exception as e:
        logger.error(f"✗ Import failed: {e}")
        return False


def test_hessian_grouping():
    """Test Hessian-weighted grouping."""
    logger.info("\nTesting Hessian-weighted grouping...")
    try:
        from nested_indices import HessianWeightedGrouping

        # Generate test data
        k, dim = 256, 64
        centroids = np.random.randn(k, dim).astype(np.float32)
        frequency = np.ones(k, dtype=np.float32)
        hessian = np.ones(dim, dtype=np.float32)

        grouper = HessianWeightedGrouping(use_hungarian=False, verbose=False)

        # Test distance computation
        distances = grouper.compute_hessian_weighted_distance(centroids, hessian)
        assert distances.shape == (k, k), f"Distance shape mismatch: {distances.shape}"
        assert np.all(np.diag(distances) == 0), "Diagonal should be 0"
        logger.info("  ✓ Distance computation")

        # Test frequency importance
        importance = grouper.compute_frequency_importance(frequency, hessian)
        assert len(importance) == k, f"Importance length mismatch: {len(importance)}"
        assert np.isclose(np.sum(importance), 1.0), "Importance should sum to 1"
        logger.info("  ✓ Frequency importance")

        # Test grouping
        groups = grouper.find_groups_hierarchical(
            centroids, frequency, hessian, target_group_size=4
        )
        assert len(groups) == k // 4, f"Num groups mismatch: {len(groups)}"
        assert all(len(g) == 4 for g in groups), "All groups should have size 4"
        logger.info("  ✓ Hierarchical grouping")

        # Test reordering
        reordered, perm, old_to_new = grouper.reorder_centroids_by_groups(
            centroids, groups, frequency
        )
        assert reordered.shape == centroids.shape, "Shape mismatch after reordering"
        assert len(perm) == k, "Permutation length mismatch"
        logger.info("  ✓ Centroid reordering")

        logger.info("✓ Hessian grouping tests passed")
        return True
    except Exception as e:
        logger.error(f"✗ Hessian grouping test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_hessian_merger():
    """Test Hessian-aware merging."""
    logger.info("\nTesting Hessian-aware merger...")
    try:
        from nested_indices import HessianAwareMerger

        # Generate test data
        k, dim = 64, 32
        centroids = np.random.randn(k, dim).astype(np.float32)
        frequency = np.random.rand(k).astype(np.float32)
        hessian = np.ones(dim, dtype=np.float32)

        merger = HessianAwareMerger(verbose=False)

        # Test merging without data
        group = list(range(4))
        merged, error, stats = merger.merge_group_hessian_weighted(
            group, centroids, frequency, hessian
        )
        assert merged.shape == (dim,), f"Merged shape mismatch: {merged.shape}"
        assert isinstance(stats, dict), "Stats should be dict"
        logger.info("  ✓ Hessian-weighted merging (data-free)")

        # Test merging with data
        data = np.random.randn(100, dim).astype(np.float32)
        assignments = np.random.randint(0, k, 100)
        merged_data, error_data, stats_data = merger.merge_group_hessian_weighted(
            group, centroids, frequency, hessian, data, assignments
        )
        assert merged_data.shape == (dim,), "Merged shape mismatch with data"
        logger.info("  ✓ Data-aware merging")

        # Test batch merging
        groups = [[i, i+1, i+2, i+3] for i in range(0, k-3, 4)]
        new_centroids, new_freq, errors = merger.merge_all_groups(
            groups, centroids, frequency, hessian
        )
        assert len(new_centroids) == len(groups), "Num new centroids mismatch"
        logger.info("  ✓ Batch merging")

        # Test error computation
        error_metrics = merger.compute_reconstruction_error(
            data, assignments, centroids, hessian
        )
        assert 'mse' in error_metrics, "MSE not in metrics"
        assert error_metrics['mse'] >= 0, "MSE should be non-negative"
        logger.info("  ✓ Error metrics")

        logger.info("✓ Hessian merger tests passed")
        return True
    except Exception as e:
        logger.error(f"✗ Hessian merger test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_error_propagation():
    """Test error propagation manager."""
    logger.info("\nTesting error propagation manager...")
    try:
        from nested_indices import ErrorPropagationManager

        manager = ErrorPropagationManager(verbose=False)

        # Test storing errors
        error = np.random.randn(100, 32).astype(np.float32)
        stats = {'mse': 0.01}
        manager.store_group_error('12_10', 0, error, stats)
        logger.info("  ✓ Store error")

        # Test retrieval
        retrieved = manager.get_propagation_error('12_10', 0, aggregation='mean')
        assert retrieved is not None, "Should retrieve mean error"
        assert retrieved.shape == (32,), f"Retrieved shape mismatch: {retrieved.shape}"
        logger.info("  ✓ Retrieve error")

        # Test compensation
        data = np.random.randn(100, 32).astype(np.float32)
        indices = np.zeros(100, dtype=int)
        compensated = manager.apply_error_compensation(data, indices, '12_10')
        assert compensated.shape == data.shape, "Shape mismatch after compensation"
        logger.info("  ✓ Error compensation")

        # Test summary
        summary = manager.get_level_summary('12_10')
        assert 'num_groups' in summary, "Summary missing num_groups"
        logger.info("  ✓ Level summary")

        logger.info("✓ Error propagation tests passed")
        return True
    except Exception as e:
        logger.error(f"✗ Error propagation test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_nested_quantizer():
    """Test main nested quantizer."""
    logger.info("\nTesting nested quantizer...")
    try:
        from nested_indices import (
            NestedVectorQuantizer,
            NestedQuantizationConfig,
        )

        # Generate small test data
        k, dim, n_samples = 512, 32, 1000
        centroids = np.random.randn(k, dim).astype(np.float32)
        frequency = np.random.rand(k).astype(np.float32)
        hessian = np.ones(dim, dtype=np.float32)
        data = np.random.randn(n_samples, dim).astype(np.float32)
        assignments = np.random.randint(0, k, n_samples)

        config = NestedQuantizationConfig(
            min_bits=6,  # 64 centroids
            max_bits=9,  # 512 centroids
            bit_interval=3,
            use_hungarian=False,
            verbose=False,
        )

        quantizer = NestedVectorQuantizer(config)
        logger.info("  ✓ Quantizer created")

        # Build hierarchy
        result = quantizer.build_nested_hierarchy(
            centroids_high_precision=centroids,
            frequency_high_precision=frequency,
            hessian_diag=hessian,
            data=data,
            assignments_high_precision=assignments,
        )

        assert 'codebooks' in result, "Missing codebooks in result"
        assert len(result['codebooks']) > 1, "Should have multiple codebooks"
        logger.info(f"  ✓ Built {len(result['codebooks'])} codebooks")

        # Check nesting property
        max_bits = max(result['codebooks'].keys())
        for bits in result['codebooks']:
            if bits < max_bits:
                # Lower precision should have fewer centroids
                assert result['codebooks'][bits].shape[0] < result['codebooks'][max_bits].shape[0]
        logger.info("  ✓ Nesting hierarchy verified")

        logger.info("✓ Nested quantizer tests passed")
        return True
    except Exception as e:
        logger.error(f"✗ Nested quantizer test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_nested_decoder():
    """Test nested decoder."""
    logger.info("\nTesting nested decoder...")
    try:
        from nested_indices.nested_decoder import NestedQuantizationDecoder

        # Generate test codebooks
        codebooks = {
            8: np.random.randn(256, 32).astype(np.float32),
            10: np.random.randn(1024, 32).astype(np.float32),
            12: np.random.randn(4096, 32).astype(np.float32),
        }

        decoder = NestedQuantizationDecoder(codebooks, verbose=False)
        logger.info("  ✓ Decoder created")

        # Test decoding at different precisions
        indices_12bit = np.random.randint(0, 4096, 100)

        for bits in [8, 10, 12]:
            reconstructed = decoder.decode(indices_12bit, target_bits=bits)
            assert reconstructed.shape == (100, 32), f"Shape mismatch at {bits}-bit"
        logger.info("  ✓ Decoding at multiple precisions")

        # Test metrics
        data = np.random.randn(100, 32).astype(np.float32)
        hessian = np.ones(32, dtype=np.float32)
        metrics = decoder.compute_reconstruction_metrics(
            data, indices_12bit, 8, hessian
        )
        assert 'mse' in metrics, "MSE not in metrics"
        assert metrics['mse'] >= 0, "MSE should be non-negative"
        logger.info("  ✓ Reconstruction metrics")

        logger.info("✓ Nested decoder tests passed")
        return True
    except Exception as e:
        logger.error(f"✗ Nested decoder test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    logger.info("=" * 80)
    logger.info("Nested Vector Quantization Test Suite")
    logger.info("=" * 80)

    tests = [
        ("Imports", test_imports),
        ("Hessian Grouping", test_hessian_grouping),
        ("Hessian Merger", test_hessian_merger),
        ("Error Propagation", test_error_propagation),
        ("Nested Quantizer", test_nested_quantizer),
        ("Nested Decoder", test_nested_decoder),
    ]

    results = []
    for name, test_func in tests:
        try:
            passed = test_func()
            results.append((name, passed))
        except Exception as e:
            logger.error(f"Unexpected error in {name}: {e}")
            results.append((name, False))

    logger.info("\n" + "=" * 80)
    logger.info("Test Results")
    logger.info("=" * 80)

    passed = sum(1 for _, p in results if p)
    total = len(results)

    for name, passed_test in results:
        status = "✓ PASS" if passed_test else "✗ FAIL"
        logger.info(f"{status:7} | {name}")

    logger.info("=" * 80)
    logger.info(f"Total: {passed}/{total} tests passed")
    logger.info("=" * 80)

    return 0 if passed == total else 1


if __name__ == '__main__':
    sys.exit(main())
