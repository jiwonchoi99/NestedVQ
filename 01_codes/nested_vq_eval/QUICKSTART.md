# Quick Start Guide - Nested Quantization Evaluation

## 30-Second Setup

```bash
cd /home/jiwon_pim6/project/llm_frameworks/04_quant/VPTQ/nested_vq_eval

# Evaluate a model
python run_benchmarks.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --benchmarks wikitext2 \
    --bit_levels 12 \
    --max_samples 100 \
    --output_file results.json
```

## Common Use Cases

### 1. Quick Test (5 minutes)

```bash
python run_benchmarks.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --benchmarks wikitext2 \
    --bit_levels 12 10 8 \
    --max_samples 50
```

**Output**: Quick PPL comparison across precisions

### 2. Full WikiText-2 Evaluation (15 minutes)

```bash
python run_benchmarks.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --benchmarks wikitext2 \
    --bit_levels 12 10 8 \
    --output_file wikitext_results.json
```

**Output**: Complete PPL metrics for each precision level

### 3. Comprehensive Evaluation (1 hour)

```bash
python run_benchmarks.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --benchmarks wikitext2 c4 arc \
    --bit_levels 12 10 8 \
    --batch_size 8 \
    --output_file comprehensive_results.json
```

**Output**: Multi-benchmark comparison with accuracy/PPL metrics

### 4. Memory Constrained (Low VRAM)

```bash
python run_benchmarks.py \
    --model_name meta-llama/Llama-2-7b-hf \
    --benchmarks wikitext2 \
    --batch_size 1 \
    --max_seq_length 512 \
    --load_in_8bit \
    --output_file results.json
```

**Output**: Same results, uses 8-bit loading to save memory

## Understanding Results

### Console Output

```
================================================================================
Nested Quantization Benchmark Evaluation
================================================================================
Model: meta-llama/Llama-2-7b-hf
Benchmarks: ['wikitext2', 'c4']
Precision levels: [8, 10, 12]

--- Loading Model ---
Loading tokenizer from meta-llama/Llama-2-7b-hf...
Loading model from meta-llama/Llama-2-7b-hf...
Model loaded successfully

--- Running Evaluation ---

################################################################################
# Evaluating Precision Level: 12-bit
################################################################################

================================================================================
Evaluating on wikitext2
================================================================================
Results for wikitext2:
  perplexity: 10.4521
  cross_entropy: 2.3481
  bits_per_byte: 3.3918
  elapsed_time: 423.5

...

================================================================================
Precision Comparison Summary
================================================================================
wikitext2      12-bit: PPL=10.45 (+0.00% vs 12-bit)
wikitext2      10-bit: PPL=10.89 (+4.20% vs 12-bit)
wikitext2       8-bit: PPL=12.34 (+18.10% vs 12-bit)
```

### Output JSON

```json
{
  "bit_levels": [12, 10, 8],
  "evaluations": [
    {
      "bit_level": 12,
      "wikitext2": {
        "perplexity": 10.45,
        "cross_entropy": 2.348,
        "elapsed_time": 423.5
      }
    },
    {
      "bit_level": 10,
      "wikitext2": {
        "perplexity": 10.89,
        "cross_entropy": 2.389
      }
    }
  ],
  "comparison": {
    "benchmark_comparisons": {
      "wikitext2": {
        "12": {"perplexity": 10.45, "ppl_increase_percent": 0.0},
        "10": {"perplexity": 10.89, "ppl_increase_percent": 4.2},
        "8": {"perplexity": 12.34, "ppl_increase_percent": 18.1}
      }
    }
  }
}
```

## Key Metrics Explained

| Metric | Formula | Interpretation |
|--------|---------|-----------------|
| **Perplexity** | exp(cross_entropy) | Lower is better. Baseline is full precision. |
| **Cross-Entropy** | -log(P(next_token)) | Average loss. Lower = better predictions. |
| **Bits-Per-Byte** | log2(e) * CE | Normalized entropy. Useful for comparison. |
| **PPL Increase %** | ((PPL_quant - PPL_fp) / PPL_fp) * 100 | Degradation from quantization. |

## Interpreting Degradation

```
Baseline (12-bit): PPL = 10.45
10-bit: PPL = 10.89 (+4.2%)
8-bit: PPL = 12.34 (+18.1%)
```

- **0-5% PPL increase**: Excellent, imperceptible quality loss
- **5-15% PPL increase**: Good, acceptable trade-off
- **15-30% PPL increase**: Moderate, noticeable but usable
- **>30% PPL increase**: Poor, likely not practical

## Comparing Different Models

```bash
# Model A
python run_benchmarks.py \
    --model_name model_a \
    --benchmarks wikitext2 \
    --output_file results_a.json

# Model B
python run_benchmarks.py \
    --model_name model_b \
    --benchmarks wikitext2 \
    --output_file results_b.json
```

Then compare `results_a.json` vs `results_b.json`

## Batch Processing Multiple Precisions

```python
import json
from run_benchmarks import main, parse_args

# Evaluate multiple configurations
configs = [
    {'bit_levels': [12], 'output': 'baseline.json'},
    {'bit_levels': [10, 8], 'output': 'quantized.json'},
    {'bit_levels': [6, 4], 'output': 'extreme.json'},
]

for config in configs:
    sys.argv = [
        'run_benchmarks.py',
        '--model_name', 'meta-llama/Llama-2-7b-hf',
        '--bit_levels', *map(str, config['bit_levels']),
        '--output_file', config['output'],
    ]
    main()
```

## Troubleshooting

### "CUDA out of memory"

```bash
# Reduce batch size
--batch_size 1

# Use 8-bit loading
--load_in_8bit

# Reduce sequence length
--max_seq_length 512

# Evaluate on CPU
--device cpu
```

### "Dataset not found"

```bash
# Manually download
python -c "from datasets import load_dataset; load_dataset('wikitext', 'wikitext2')"

# Or use local path
--model_name /path/to/local/model
```

### "Evaluation too slow"

```bash
# Use fewer samples
--max_samples 100

# Reduce sequence length
--max_seq_length 1024

# Use single benchmark
--benchmarks wikitext2

# Reduce batch processing
--batch_size 4
```

## Output Files

After evaluation, check:

1. **results.json**: Complete evaluation data
   - All metrics per precision level
   - Comparison table
   - Configuration used

2. **Console output**: Real-time progress
   - Benchmark loading
   - Per-batch results
   - Summary comparison

## Next Steps

1. **Run quick test**: `python run_benchmarks.py --model_name <model> --benchmarks wikitext2 --max_samples 50`
2. **Check results**: `cat results.json | python -m json.tool`
3. **Compare precisions**: Review PPL increases in output
4. **Full evaluation**: Remove `--max_samples` for complete benchmark

## API Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from nested_vq_eval import NestedQuantizationEvaluator, EvaluationConfig

# Load
model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-2-7b-hf')
tokenizer = AutoTokenizer.from_pretrained('meta-llama/Llama-2-7b-hf')

# Evaluate
config = EvaluationConfig(benchmarks=['wikitext2'], batch_size=8)
evaluator = NestedQuantizationEvaluator(config)
results = evaluator.evaluate_all_precisions(model, [8, 10, 12], tokenizer)

# Results
print(results['evaluations'][0]['wikitext2']['perplexity'])
```

## Tips

- **WikiText-2**: Fast, standard benchmark (~5 min)
- **C4**: Thorough but slower (~30 min)
- **ARC**: Tests reasoning, not just language modeling
- **Combine benchmarks** for comprehensive evaluation
- **Save results** for later analysis
- **Use `--max_samples`** for quick validation runs

## Help

```bash
python run_benchmarks.py --help
```

For detailed documentation, see `README.md`
