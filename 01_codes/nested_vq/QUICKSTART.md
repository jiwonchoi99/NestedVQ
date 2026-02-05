# Nested VQ Quick Start Guide

## Installation

```bash
cd /home/jiwon_pim6/project/llm_frameworks/04_quant/VPTQ/nested_vq
```

No additional dependencies required beyond VPTQ's existing requirements.

## Quick Example

Run the example to see everything in action:

```bash
cd nested_vq
python example_usage.py
```

This will:
1. Generate synthetic weight data and Hessian
2. Build nested codebooks (8-bit, 10-bit, 12-bit)
3. Show memory savings
4. Demonstrate decoding at different precisions
5. Display reconstruction quality metrics

## Building Nested Codebooks from VPTQ

### Step 1: Prepare Data
You need:
- VPTQ centroids and indices from quantization
- (Optional) Hessian diagonal for importance weighting

```bash
# Structure should be:
vptq_data/
├── layer_0_v_proj_centroids.npy
├── layer_0_v_proj_indices.npy
├── layer_0_k_proj_centroids.npy
├── layer_0_k_proj_indices.npy
└── ...
```

### Step 2: Build for Single Module

```bash
python build_nested_codebooks.py \
    --vptq_data_dir vptq_data/ \
    --hessian_dir hessian/ \
    --output_dir output/layer_0_v/ \
    --layer_idx 0 \
    --module_type v \
    --min_bits 8 \
    --max_bits 12 \
    --bit_interval 2
```

### Step 3: Build for All Modules

Use the shell script:

```bash
./run_build_nested.sh vptq_data/ hessian/ output/ 0
```

This will process all 7 module types (v, k, q, o, up, down, gate).

### Step 4: Evaluate

```bash
python evaluate_nested_quantization.py \
    --nested_dir output/layer_0_v/ \
    --data_file weights.npy \
    --indices_file indices.npy \
    --hessian_file hessian.pt \
    --output_file results.json
```

Or:

```bash
./run_evaluate_nested.sh output/layer_0_v/ weights.npy indices.npy results.json hessian.pt
```

## Output Files

After building:

```
output/layer_0_v/
├── codebook_8bit.npy          (256 centroids)
├── codebook_10bit.npy         (1024 centroids)
├── codebook_12bit.npy         (4096 centroids)
├── frequency_*.npy
├── permutation_*.npy          (for index reordering)
├── old_to_new_*.npy           (for index mapping)
├── metadata.json              (bit levels, configuration)
└── memory_analysis.json       (memory footprint breakdown)
```

## Understanding Results

### Memory Analysis

```json
{
  "baseline_bits": 12,
  "baseline_memory_mb": 128.5,
  "comparisons": {
    "8": {
      "memory_mb": 20.1,
      "savings_vs_baseline_mb": 108.4,
      "savings_percent": 84.4
    },
    "10": {
      "memory_mb": 50.25,
      "savings_vs_baseline_mb": 78.25,
      "savings_percent": 60.9
    },
    "12": {
      "memory_mb": 128.5,
      "savings_vs_baseline_mb": 0,
      "savings_percent": 0
    }
  }
}
```

**Interpretation:**
- 8-bit uses 84.4% less memory than 12-bit
- 10-bit uses 60.9% less memory than 12-bit
- Memory includes codebooks + shared index matrix

### Evaluation Results

```json
{
  "8": {
    "mse": 0.001234,
    "rmse": 0.03513,
    "sqnr_db": 28.4,
    "hessian_weighted_mse": 0.000567
  },
  "10": {
    "mse": 0.000456,
    "rmse": 0.02135,
    "sqnr_db": 33.2,
    "hessian_weighted_mse": 0.000234
  },
  "12": {
    "mse": 0.0001,
    "rmse": 0.01,
    "sqnr_db": 40.0,
    "hessian_weighted_mse": 0.00004
  }
}
```

**Metrics:**
- **MSE**: Mean squared error (lower is better)
- **RMSE**: Root mean squared error
- **SQNR**: Signal-to-quantization-noise ratio in dB (higher is better)
- **Hessian-weighted MSE**: Error weighted by dimension importance

## Key Configuration Parameters

| Parameter | Default | Notes |
|-----------|---------|-------|
| `min_bits` | 8 | Minimum precision level |
| `max_bits` | 12 | Maximum precision level |
| `bit_interval` | 2 | Generates 8, 10, 12-bit (not 9, 10, 11, 12) |
| `use_hungarian` | True | Optimal grouping (slower but better quality) |
| `freq_sensitivity` | 0.5 | How much to avoid merging frequent centroids |
| `error_propagation` | True | GPTQ-style error compensation |

## Advanced: Custom Configuration

```python
from nested_indices import NestedVectorQuantizer, NestedQuantizationConfig

config = NestedQuantizationConfig(
    min_bits=6,
    max_bits=16,
    bit_interval=2,
    use_hungarian=False,  # Use faster greedy
    freq_sensitivity=1.0,  # Strong frequency penalty
    use_error_propagation=True,
    error_compensation_strength=0.8,  # 80% compensation
)

quantizer = NestedVectorQuantizer(config)
result = quantizer.build_nested_hierarchy(...)
```

## Troubleshooting

### Out of Memory
- Reduce `max_bits` (requires fewer centroids)
- Use `use_hungarian=False` for greedy matching (less memory)
- Process fewer samples at a time

### Slow Performance
- Use `use_hungarian=False` for faster greedy matching
- Reduce `max_bits` (fewer centroids to group)
- Disable `error_propagation` if not needed

### Low Quality at Low Precision
- Increase `freq_sensitivity` to preserve important centroids
- Ensure Hessian is provided (importance weighting)
- Use more data for better centroid optimization

## Integration with VPTQ

To integrate with full VPTQ pipeline:

1. After VPTQ quantization generates centroids
2. Run `build_nested_codebooks.py` for each layer/module
3. Replace single-precision codebooks with nested hierarchy
4. Modify layer quantizer to support multi-precision inference

## Next Steps

1. **Run Example**: `python example_usage.py`
2. **Build for Your Data**: Use `./run_build_nested.sh`
3. **Evaluate Quality**: Use `evaluate_nested_quantization.py`
4. **Benchmark**: Compare with single-precision baseline
5. **Deploy**: Integrate into inference engine

## Getting Help

For detailed algorithm explanations, see README.md.

For API documentation, see docstrings in:
- `nested_indices/nested_quantizer.py`
- `nested_indices/hessian_weighted_grouping.py`
- `nested_indices/hessian_aware_merger.py`
- `nested_indices/error_propagation_manager.py`
