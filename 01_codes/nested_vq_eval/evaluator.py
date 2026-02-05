"""
Main Evaluator for Nested Quantization

Orchestrates benchmark evaluation with multiple precision levels.
"""

import torch
import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import time

from benchmarks.wikitext import WikiTextDataset
from benchmarks.c4 import C4Dataset
from benchmarks.arc import ARCBenchmark

logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation."""
    benchmarks: List[str] = None  # ['wikitext2', 'c4', 'arc']
    wikitext_split: str = 'test'
    c4_split: str = 'validation'
    batch_size: int = 8
    max_seq_length: int = 2048
    device: str = 'cuda'
    max_samples: Optional[int] = None
    verbose: bool = True

    def __post_init__(self):
        if self.benchmarks is None:
            self.benchmarks = ['wikitext2', 'c4']


class NestedQuantizationEvaluator:
    """
    Main evaluator for nested quantization models.

    Evaluates at different precision levels on multiple benchmarks.
    """

    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.results = {}
        self.device = config.device

    def _load_benchmark(self, benchmark_name: str, tokenizer) -> Any:
        """Load benchmark dataset."""
        if benchmark_name == 'wikitext2':
            return WikiTextDataset(
                split=self.config.wikitext_split,
                batch_size=self.config.batch_size,
                max_length=self.config.max_seq_length,
                tokenizer=tokenizer,
                dataset_version='wikitext2',
            )
        elif benchmark_name == 'wikitext103':
            return WikiTextDataset(
                split=self.config.wikitext_split,
                batch_size=self.config.batch_size,
                max_length=self.config.max_seq_length,
                tokenizer=tokenizer,
                dataset_version='wikitext103',
            )
        elif benchmark_name == 'c4':
            return C4Dataset(
                split=self.config.c4_split,
                batch_size=self.config.batch_size,
                max_length=self.config.max_seq_length,
                tokenizer=tokenizer,
            )
        elif benchmark_name == 'arc':
            return ARCBenchmark(
                tokenizer=tokenizer,
                max_length=self.config.max_seq_length,
            )
        else:
            raise ValueError(f"Unknown benchmark: {benchmark_name}")

    def evaluate_benchmark(self,
                          model,
                          benchmark_name: str,
                          tokenizer,
                          bit_level: Optional[int] = None) -> Dict:
        """
        Evaluate model on single benchmark.

        Args:
            model: Model to evaluate
            benchmark_name: Name of benchmark
            tokenizer: Tokenizer
            bit_level: Precision level (for logging)

        Returns:
            Dict with metrics
        """
        logger.info(f"\n{'='*80}")
        logger.info(f"Evaluating on {benchmark_name}")
        if bit_level:
            logger.info(f"Precision: {bit_level}-bit")
        logger.info(f"{'='*80}")

        try:
            benchmark = self._load_benchmark(benchmark_name, tokenizer)
        except Exception as e:
            logger.error(f"Failed to load {benchmark_name}: {e}")
            return {'error': str(e)}

        start_time = time.time()

        try:
            metrics = benchmark.evaluate(
                model,
                device=self.config.device,
                max_samples=self.config.max_samples,
            )
            elapsed = time.time() - start_time

            metrics['elapsed_time'] = elapsed
            metrics['benchmark'] = benchmark_name
            if bit_level:
                metrics['bit_level'] = bit_level

            logger.info(f"Results for {benchmark_name}:")
            for key, value in metrics.items():
                if isinstance(value, float):
                    logger.info(f"  {key}: {value:.4f}")
                else:
                    logger.info(f"  {key}: {value}")

            return metrics

        except Exception as e:
            logger.error(f"Error evaluating {benchmark_name}: {e}")
            import traceback
            traceback.print_exc()
            return {'error': str(e)}

    def evaluate_precision_level(self,
                                model,
                                bit_level: int,
                                tokenizer,
                                benchmarks: Optional[List[str]] = None) -> Dict:
        """
        Evaluate model at specific precision level.

        Args:
            model: Model to evaluate
            bit_level: Precision bits
            tokenizer: Tokenizer
            benchmarks: List of benchmarks to run

        Returns:
            Dict with all results for this precision level
        """
        if benchmarks is None:
            benchmarks = self.config.benchmarks

        logger.info(f"\n{'#'*80}")
        logger.info(f"# Evaluating Precision Level: {bit_level}-bit")
        logger.info(f"{'#'*80}")

        results = {'bit_level': bit_level}

        for benchmark in benchmarks:
            metrics = self.evaluate_benchmark(
                model,
                benchmark,
                tokenizer,
                bit_level=bit_level,
            )
            results[benchmark] = metrics

        return results

    def evaluate_all_precisions(self,
                               model,
                               bit_levels: List[int],
                               tokenizer,
                               benchmarks: Optional[List[str]] = None) -> Dict:
        """
        Evaluate model at all precision levels.

        Args:
            model: Model to evaluate
            bit_levels: List of precision levels to test
            tokenizer: Tokenizer
            benchmarks: List of benchmarks

        Returns:
            Dict with all results
        """
        if benchmarks is None:
            benchmarks = self.config.benchmarks

        all_results = {
            'config': asdict(self.config),
            'bit_levels': bit_levels,
            'evaluations': [],
        }

        for bit_level in sorted(bit_levels, reverse=True):
            results = self.evaluate_precision_level(
                model,
                bit_level,
                tokenizer,
                benchmarks,
            )
            all_results['evaluations'].append(results)

        return all_results

    def compare_precisions(self, results: Dict) -> Dict:
        """
        Compare results across precision levels.

        Args:
            results: Output from evaluate_all_precisions

        Returns:
            Comparison table
        """
        logger.info(f"\n{'='*80}")
        logger.info("Precision Comparison Summary")
        logger.info(f"{'='*80}")

        comparison = {
            'baseline_bits': results['bit_levels'][0],
            'benchmark_comparisons': {},
        }

        evaluations = results['evaluations']
        baseline_eval = evaluations[0]  # Highest precision

        for benchmark in results['config']['benchmarks']:
            baseline_metrics = baseline_eval.get(benchmark, {})

            if 'error' in baseline_metrics:
                continue

            comparison['benchmark_comparisons'][benchmark] = {}

            baseline_ppl = baseline_metrics.get('perplexity', None)

            for eval_result in evaluations:
                bit_level = eval_result['bit_level']
                metrics = eval_result.get(benchmark, {})

                if 'error' in metrics:
                    continue

                current_ppl = metrics.get('perplexity', None)

                if baseline_ppl and current_ppl:
                    ppl_increase = current_ppl - baseline_ppl
                    ppl_increase_percent = (ppl_increase / baseline_ppl) * 100

                    comparison['benchmark_comparisons'][benchmark][bit_level] = {
                        'perplexity': current_ppl,
                        'ppl_increase': ppl_increase,
                        'ppl_increase_percent': ppl_increase_percent,
                    }

                    logger.info(
                        f"{benchmark:15} {bit_level:3d}-bit: "
                        f"PPL={current_ppl:.2f} "
                        f"(+{ppl_increase_percent:.2f}% vs {results['bit_levels'][0]}-bit)"
                    )

        return comparison

    def save_results(self, results: Dict, output_file: str) -> None:
        """
        Save evaluation results to JSON.

        Args:
            results: Evaluation results
            output_file: Path to save to
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Convert to JSON-serializable format
        json_results = self._to_json_serializable(results)

        with open(output_path, 'w') as f:
            json.dump(json_results, f, indent=2)

        logger.info(f"\nResults saved to: {output_path}")

    @staticmethod
    def _to_json_serializable(obj: Any) -> Any:
        """Convert object to JSON-serializable format."""
        if isinstance(obj, dict):
            return {k: NestedQuantizationEvaluator._to_json_serializable(v)
                    for k, v in obj.items()}
        elif isinstance(obj, list):
            return [NestedQuantizationEvaluator._to_json_serializable(v) for v in obj]
        elif isinstance(obj, float):
            return float(obj)
        elif isinstance(obj, bool):
            return obj
        elif obj is None:
            return None
        else:
            return str(obj)

    def print_summary(self, results: Dict) -> None:
        """
        Print summary of evaluation results.

        Args:
            results: Evaluation results
        """
        logger.info(f"\n{'='*80}")
        logger.info("EVALUATION SUMMARY")
        logger.info(f"{'='*80}")

        for eval_result in results['evaluations']:
            bit_level = eval_result['bit_level']
            logger.info(f"\n{bit_level}-bit Precision:")

            for benchmark, metrics in eval_result.items():
                if benchmark == 'bit_level' or 'error' in metrics:
                    continue

                logger.info(f"  {benchmark}:")
                for key, value in metrics.items():
                    if isinstance(value, float):
                        logger.info(f"    {key}: {value:.4f}")
                    elif key not in ['benchmark', 'bit_level']:
                        logger.info(f"    {key}: {value}")

        logger.info(f"\n{'='*80}")
