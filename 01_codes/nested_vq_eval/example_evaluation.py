#!/usr/bin/env python3
"""
Example: Evaluate Nested Quantized Model Programmatically

Demonstrates how to use the evaluation framework via Python API.
"""

import logging
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluator import NestedQuantizationEvaluator, EvaluationConfig

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_1_quick_test():
    """Example 1: Quick test with WikiText-2 only."""
    logger.info("\n" + "=" * 80)
    logger.info("Example 1: Quick Test with WikiText-2")
    logger.info("=" * 80)

    # Load model (using a small model for demo)
    model_name = "gpt2"  # Small model for demo
    logger.info(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Configure for quick test
    config = EvaluationConfig(
        benchmarks=['wikitext2'],
        batch_size=8,
        max_seq_length=512,
        device='cuda',
    )

    # Evaluate
    evaluator = NestedQuantizationEvaluator(config)
    results = evaluator.evaluate_all_precisions(
        model=model,
        bit_levels=[12, 10, 8],
        tokenizer=tokenizer,
    )

    # Save results
    evaluator.save_results(results, 'example1_results.json')
    logger.info("Results saved to: example1_results.json")


def example_2_single_precision():
    """Example 2: Evaluate single precision level."""
    logger.info("\n" + "=" * 80)
    logger.info("Example 2: Single Precision Level Evaluation")
    logger.info("=" * 80)

    model_name = "gpt2"
    logger.info(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    config = EvaluationConfig(
        benchmarks=['wikitext2'],
        batch_size=8,
        device='cuda',
    )

    evaluator = NestedQuantizationEvaluator(config)

    # Evaluate only 8-bit precision
    results = evaluator.evaluate_precision_level(
        model=model,
        bit_level=8,
        tokenizer=tokenizer,
        benchmarks=['wikitext2'],
    )

    logger.info("\nResults for 8-bit precision:")
    if 'wikitext2' in results:
        metrics = results['wikitext2']
        logger.info(f"  Perplexity: {metrics.get('perplexity', 'N/A'):.2f}")
        logger.info(f"  Cross-entropy: {metrics.get('cross_entropy', 'N/A'):.4f}")


def example_3_single_benchmark():
    """Example 3: Evaluate single benchmark only."""
    logger.info("\n" + "=" * 80)
    logger.info("Example 3: Single Benchmark Evaluation")
    logger.info("=" * 80)

    model_name = "gpt2"
    logger.info(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    config = EvaluationConfig(
        benchmarks=['wikitext2'],
        batch_size=8,
        device='cuda',
    )

    evaluator = NestedQuantizationEvaluator(config)

    # Evaluate only WikiText-2 at 12-bit
    metrics = evaluator.evaluate_benchmark(
        model=model,
        benchmark_name='wikitext2',
        tokenizer=tokenizer,
        bit_level=12,
    )

    logger.info("\nWikiText-2 Results:")
    for key, value in metrics.items():
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")


def example_4_custom_config():
    """Example 4: Using custom configuration."""
    logger.info("\n" + "=" * 80)
    logger.info("Example 4: Custom Configuration")
    logger.info("=" * 80)

    model_name = "gpt2"
    logger.info(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Custom config
    config = EvaluationConfig(
        benchmarks=['wikitext2', 'arc'],  # Multiple benchmarks
        batch_size=4,                      # Smaller batch
        max_seq_length=1024,               # Longer sequences
        device='cuda',
        max_samples=100,                   # Limit samples for quick test
    )

    evaluator = NestedQuantizationEvaluator(config)

    results = evaluator.evaluate_all_precisions(
        model=model,
        bit_levels=[12, 10],  # Fewer precision levels
        tokenizer=tokenizer,
    )

    # Print summary
    evaluator.print_summary(results)

    # Generate comparison
    comparison = evaluator.compare_precisions(results)
    logger.info("\nComparison results:")
    for benchmark, levels in comparison['benchmark_comparisons'].items():
        logger.info(f"  {benchmark}:")
        for bit_level, data in levels.items():
            logger.info(f"    {bit_level}-bit: {data}")


def example_5_memory_constrained():
    """Example 5: Memory-constrained evaluation."""
    logger.info("\n" + "=" * 80)
    logger.info("Example 5: Memory-Constrained Evaluation")
    logger.info("=" * 80)

    model_name = "gpt2"
    logger.info(f"Loading model: {model_name} (small batch, short sequences)")

    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Memory-efficient config
    config = EvaluationConfig(
        benchmarks=['wikitext2'],
        batch_size=1,              # Batch size of 1
        max_seq_length=256,        # Short sequences
        device='cuda',
        max_samples=50,            # Few samples
    )

    evaluator = NestedQuantizationEvaluator(config)

    results = evaluator.evaluate_all_precisions(
        model=model,
        bit_levels=[12],
        tokenizer=tokenizer,
    )

    logger.info("Completed memory-constrained evaluation")
    evaluator.save_results(results, 'example5_results.json')


def main():
    """Run all examples."""
    logger.info("=" * 80)
    logger.info("Nested Quantization Evaluation Framework - Examples")
    logger.info("=" * 80)

    logger.info("\nThis script demonstrates common usage patterns.")
    logger.info("Note: Using GPT-2 for quick demo. Use your quantized model in practice.\n")

    try:
        # Uncomment examples to run

        # Example 1: Quick test
        example_1_quick_test()

        # Example 2: Single precision
        # example_2_single_precision()

        # Example 3: Single benchmark
        # example_3_single_benchmark()

        # Example 4: Custom config
        # example_4_custom_config()

        # Example 5: Memory constrained
        # example_5_memory_constrained()

        logger.info("\n" + "=" * 80)
        logger.info("Examples Complete!")
        logger.info("=" * 80)
        logger.info("\nNext steps:")
        logger.info("1. Check example*_results.json files")
        logger.info("2. Modify examples for your model")
        logger.info("3. See README.md for more details")

    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1

    return 0


if __name__ == '__main__':
    import sys
    sys.exit(main())
