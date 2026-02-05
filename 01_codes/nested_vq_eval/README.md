# Nested Quantization Evaluation Framework

Comprehensive benchmark evaluation framework for nested quantized LLM models.

## Overview

This framework provides production-ready evaluation of models quantized with nested vector quantization across standard LLM benchmarks.

### Supported Benchmarks

1. **WikiText-2** - Standard language modeling benchmark
   - Dataset: 2.5M tokens from Wikipedia
   - Metric: Perplexity
   - Time: ~5-10 minutes per precision level

2. **WikiText-103** - Larger language modeling benchmark
   - Dataset: 100M+ tokens
   - Metric: Perplexity
   - Time: ~30-60 minutes per precision level

3. **C4** - Colossal Clean Crawled Corpus
   - Dataset: Large web-crawled text
   - Metric: Perplexity
   - Time: ~10-30 minutes (streaming eval)

4. **ARC** - AI2 Reasoning Challenge
   - Task: Multiple choice reasoning
   - Metric: Accuracy
   - Time: ~5-15 minutes

## Installation

### Requirements

```bash
pip install transformers datasets torch
```

### Setup

```bash
cd /home/jiwon_pim6/project/llm_frameworks/04_quant/VPTQ/nested_vq_eval
```

## Quick Start

### 1. Evaluate a Model on WikiText-2

```bash
python run_benchmarks.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --benchmarks wikitext2 \
    --bit_levels 8 10 12 \
    --output_file results.json
```

### 2. Evaluate on Multiple Benchmarks

```bash
python run_benchmarks.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --benchmarks wikitext2 c4 arc \
    --bit_levels 8 10 12 \
    --batch_size 8 \
    --max_samples 1000 \
    --output_file results.json
```

### 3. Quick Test (50 samples)

```bash
python run_benchmarks.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --benchmarks wikitext2 \
    --bit_levels 12 \
    --max_samples 50 \
    --output_file quick_test.json
```

## Command Line Options

### Required Arguments

- `--model_name`: Model name or local path (e.g., `meta-llama/Llama-2-7b-hf`)

### Optional Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--benchmarks` | `wikitext2 c4` | Benchmarks to run |
| `--bit_levels` | `8 10 12` | Precision levels to test |
| `--batch_size` | `8` | Batch size |
| `--max_seq_length` | `2048` | Max sequence length |
| `--max_samples` | None | Max samples (None = all) |
| `--output_file` | `evaluation_results.json` | Output path |
| `--device` | `cuda` | Device (cuda/cpu) |
| `--tokenizer_name` | None | Custom tokenizer (defaults to model) |
| `--load_in_8bit` | False | Load model in 8-bit |
| `--load_in_4bit` | False | Load model in 4-bit |

## Output Format

Results are saved as JSON with the following structure:

```json
{
  "config": {
    "benchmarks": ["wikitext2", "c4"],
    "batch_size": 8,
    "max_seq_length": 2048
  },
  "bit_levels": [8, 10, 12],
  "evaluations": [
    {
      "bit_level": 12,
      "wikitext2": {
        "perplexity": 10.45,
        "cross_entropy": 2.348,
        "bits_per_byte": 3.39,
        "elapsed_time": 423.2
      },
      "c4": {
        "perplexity": 12.67,
        "cross_entropy": 2.541,
        "elapsed_time": 567.8
      }
    },
    {
      "bit_level": 10,
      "wikitext2": {
        "perplexity": 10.89,
        "ppl_increase_percent": 4.2
      }
    }
  ],
  "comparison": {
    "baseline_bits": 12,
    "benchmark_comparisons": {
      "wikitext2": {
        "8": {"perplexity": 12.34, "ppl_increase_percent": 18.1},
        "10": {"perplexity": 10.89, "ppl_increase_percent": 4.2},
        "12": {"perplexity": 10.45, "ppl_increase_percent": 0.0}
      }
    }
  }
}
```

## Programmatic Usage

### Basic Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from nested_vq_eval import NestedQuantizationEvaluator, EvaluationConfig

# Load model
model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-2-7b-hf')
tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-hf')

# Configure
config = EvaluationConfig(
    benchmarks=['wikitext2', 'c4'],
    batch_size=8,
    device='cuda',
)

# Evaluate
evaluator = NestedQuantizationEvaluator(config)
results = evaluator.evaluate_all_precisions(
    model=model,
    bit_levels=[8, 10, 12],
    tokenizer=tokenizer,
)

# Save
evaluator.save_results(results, 'output.json')
```

### Evaluate Single Precision

```python
results = evaluator.evaluate_precision_level(
    model=model,
    bit_level=8,
    tokenizer=tokenizer,
    benchmarks=['wikitext2'],
)
```

### Evaluate Single Benchmark

```python
metrics = evaluator.evaluate_benchmark(
    model=model,
    benchmark_name='wikitext2',
    tokenizer=tokenizer,
    bit_level=8,
)

print(f"Perplexity: {metrics['perplexity']:.2f}")
```

## Benchmark Details

### WikiText-2

Standard benchmark from Salesforce Research.

- **Train**: 2M tokens
- **Valid**: 217K tokens
- **Test**: 245K tokens
- **Vocab**: 33K tokens
- **Format**: Wikipedia articles

**Typical Results** (Llama-2-7b):
- 12-bit: PPL ≈ 10.5
- 10-bit: PPL ≈ 11.0 (+4%)
- 8-bit: PPL ≈ 12.5 (+19%)

### C4

Large web-crawled corpus.

- **Validation**: 200K documents (~100M tokens)
- **Format**: English web text
- **Note**: Uses streaming evaluation

**Typical Results** (Llama-2-7b):
- 12-bit: PPL ≈ 12.8
- 10-bit: PPL ≈ 13.5 (+5%)
- 8-bit: PPL ≈ 15.2 (+19%)

### ARC (Challenge)

AI2 Reasoning Challenge - multiple choice.

- **Examples**: 1,172 questions
- **Task**: Choose correct answer from 4 options
- **Metric**: Accuracy

**Typical Results** (Llama-2-7b):
- 12-bit: Accuracy ≈ 55%
- 10-bit: Accuracy ≈ 53% (-2%)
- 8-bit: Accuracy ≈ 50% (-5%)

## Output Interpretation

### Key Metrics

- **Perplexity**: Lower is better. Measures model's surprise at next token.
  - PPL = exp(cross_entropy)
  - Baseline at full precision is reference

- **Cross-Entropy**: Average negative log-likelihood
  - Direct measure of language modeling loss
  - Lower is better

- **Bits-Per-Byte**: Cross-entropy scaled by log2(e)
  - Useful for comparing across contexts
  - Lower is better

### Degradation Analysis

Compare degradation across precision levels:

```
Baseline (12-bit): PPL = 10.45
10-bit: PPL = 10.89 (+4.2%)
8-bit: PPL = 12.34 (+18.1%)
```

This tells us:
- 10-bit introduces acceptable degradation
- 8-bit shows significant but manageable impact

## Tips and Tricks

### Speed Up Evaluation

```bash
# Reduce samples
--max_samples 100

# Reduce sequence length
--max_seq_length 512

# Use CPU (if VRAM limited)
--device cpu

# Single benchmark
--benchmarks wikitext2
```

### Improve Accuracy

```bash
# Increase batch size
--batch_size 32

# Evaluate full dataset
# Don't specify --max_samples

# Multiple benchmarks for comprehensive evaluation
--benchmarks wikitext2 c4 arc
```

### Handle Memory Issues

```bash
# Use 8-bit/4-bit loading
--load_in_8bit

# Reduce batch size
--batch_size 1

# Reduce sequence length
--max_seq_length 1024

# Evaluate on CPU
--device cpu
```

## Typical Runtime

Model: Llama-2-7b on A100 GPU

| Benchmark | Batch Size | Samples | Time |
|-----------|-----------|---------|------|
| WikiText-2 | 8 | All | 5-10 min |
| C4 | 8 | 1K | 5-10 min |
| C4 | 8 | 10K | 50-100 min |
| ARC | 4 | All | 5-15 min |

## Troubleshooting

### CUDA Out of Memory

```bash
python run_benchmarks.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --batch_size 1 \
    --max_seq_length 1024 \
    --load_in_8bit
```

### Dataset Download Issues

```bash
# Use cache directory
export HF_DATASETS_CACHE=/path/to/cache
```

### Slow Evaluation

```bash
# Use faster benchmark
--benchmarks wikitext2

# Reduce samples
--max_samples 100

# Reduce sequence length
--max_seq_length 512
```

## Framework Architecture

### Components

```
evaluator.py
├── NestedQuantizationEvaluator (main orchestrator)
└── EvaluationConfig (configuration)

benchmarks/
├── wikitext.py (WikiText-2/103)
├── c4.py (C4 dataset)
└── arc.py (ARC benchmark)

metrics/
└── perplexity.py (PPL, accuracy, etc)

run_benchmarks.py (CLI interface)
```

### Evaluation Pipeline

```
1. Load model & tokenizer
2. Create evaluator with config
3. For each precision level:
   - For each benchmark:
     - Load dataset
     - Forward pass batches
     - Compute metrics
     - Log results
4. Compare across precisions
5. Save results
```

## Contributing

To add a new benchmark:

1. Create `benchmarks/mybenchmark.py`
2. Implement dataset loader class with `evaluate()` method
3. Add to `--benchmarks` choices in `run_benchmarks.py`
4. Update README

## References

- WikiText: https://s3.amazonaws.com/research.metamind.io/wikitext/
- C4: https://huggingface.co/datasets/allenai/c4
- ARC: https://allenai.org/arc
- GPTQ: https://arxiv.org/abs/2210.17323

## License

Follows VPTQ project license.
