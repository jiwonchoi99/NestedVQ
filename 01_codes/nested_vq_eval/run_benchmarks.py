#!/usr/bin/env python3
"""
Run Benchmark Evaluation on Nested Quantized Models

Evaluates models quantized with nested vector quantization
on standard benchmarks: WikiText-2, C4, ARC.
"""

import argparse
import logging
import sys
import json
from pathlib import Path
from typing import List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluator import NestedQuantizationEvaluator, EvaluationConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run benchmark evaluation on nested quantized models'
    )

    parser.add_argument(
        '--model_name',
        type=str,
        required=True,
        help='Model name or path (e.g., meta-llama/Llama-2-7b)'
    )

    parser.add_argument(
        '--benchmarks',
        type=str,
        nargs='+',
        default=['wikitext2', 'c4'],
        choices=['wikitext2', 'wikitext103', 'c4', 'arc'],
        help='Benchmarks to run'
    )

    parser.add_argument(
        '--bit_levels',
        type=int,
        nargs='+',
        default=[8, 10, 12],
        help='Precision levels to evaluate'
    )

    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='Batch size for evaluation'
    )

    parser.add_argument(
        '--max_seq_length',
        type=int,
        default=2048,
        help='Maximum sequence length'
    )

    parser.add_argument(
        '--max_samples',
        type=int,
        default=None,
        help='Maximum samples to evaluate (for quick testing)'
    )

    parser.add_argument(
        '--output_file',
        type=str,
        default='evaluation_results.json',
        help='Path to save results'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to run on'
    )

    parser.add_argument(
        '--tokenizer_name',
        type=str,
        default=None,
        help='Tokenizer name (if different from model)'
    )

    parser.add_argument(
        '--load_in_8bit',
        action='store_true',
        help='Load model in 8-bit mode'
    )

    parser.add_argument(
        '--load_in_4bit',
        action='store_true',
        help='Load model in 4-bit mode'
    )

    return parser.parse_args()


def load_model_and_tokenizer(model_name: str,
                            tokenizer_name: Optional[str] = None,
                            device: str = 'cuda',
                            load_in_8bit: bool = False,
                            load_in_4bit: bool = False):
    """
    Load model and tokenizer from HuggingFace.

    Args:
        model_name: Model name or path
        tokenizer_name: Tokenizer name (defaults to model_name)
        device: Device to load on
        load_in_8bit: Load in 8-bit
        load_in_4bit: Load in 4-bit

    Returns:
        Tuple of (model, tokenizer)
    """
    if tokenizer_name is None:
        tokenizer_name = model_name

    logger.info(f"Loading tokenizer from {tokenizer_name}...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    logger.info(f"Loading model from {model_name}...")
    load_kwargs = {
        'trust_remote_code': True,
        'device_map': device,
    }

    if load_in_8bit:
        load_kwargs['load_in_8bit'] = True
    elif load_in_4bit:
        load_kwargs['load_in_4bit'] = True

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **load_kwargs
    )

    model.eval()
    logger.info(f"Model loaded successfully")

    return model, tokenizer


def main():
    args = parse_args()

    logger.info("=" * 80)
    logger.info("Nested Quantization Benchmark Evaluation")
    logger.info("=" * 80)
    logger.info(f"Model: {args.model_name}")
    logger.info(f"Benchmarks: {args.benchmarks}")
    logger.info(f"Precision levels: {args.bit_levels}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Max samples: {args.max_samples}")

    try:
        # Load model and tokenizer
        logger.info("\n--- Loading Model ---")
        model, tokenizer = load_model_and_tokenizer(
            args.model_name,
            tokenizer_name=args.tokenizer_name,
            device=args.device,
            load_in_8bit=args.load_in_8bit,
            load_in_4bit=args.load_in_4bit,
        )

        # Configure evaluator
        config = EvaluationConfig(
            benchmarks=args.benchmarks,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            max_samples=args.max_samples,
            device=args.device,
        )

        evaluator = NestedQuantizationEvaluator(config)

        # Run evaluation
        logger.info("\n--- Running Evaluation ---")
        results = evaluator.evaluate_all_precisions(
            model,
            args.bit_levels,
            tokenizer,
            benchmarks=args.benchmarks,
        )

        # Compare precisions
        logger.info("\n--- Comparison ---")
        comparison = evaluator.compare_precisions(results)
        results['comparison'] = comparison

        # Print summary
        evaluator.print_summary(results)

        # Save results
        logger.info("\n--- Saving Results ---")
        evaluator.save_results(results, args.output_file)

        logger.info("\n" + "=" * 80)
        logger.info("Evaluation Complete!")
        logger.info("=" * 80)

        return 0

    except Exception as e:
        logger.error(f"Error: {e}", exc_info=True)
        return 1


if __name__ == '__main__':
    sys.exit(main())
