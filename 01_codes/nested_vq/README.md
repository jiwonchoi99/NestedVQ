# Nested Vector Quantization with Hessian-Weighted Grouping

Implements optimal hierarchical codebooks for multi-precision LLM inference, optimizing for both **memory footprint** and **accuracy**.

## Overview

### Problem Statement
- Single fixed-precision indices require large codebooks (e.g., 4096 centroids for 12-bit)
- Storing multiple independent index matrices multiplies memory cost
- **Solution**: Single nested index matrix + multiple optimized codebooks per precision level

### Key Innovation: Nested Structure
```
12-bit index: 0b101010101010 (stored once)
10-bit index: 0b1010101010   (extract via >> 2)
8-bit index:  0b10101010     (extract via >> 4)
```

Each level can have independently-optimized codebooks while sharing a single index matrix.

## Architecture

### Core Components

#### 1. **Hessian-Weighted Grouping** (`hessian_weighted_grouping.py`)
- **Purpose**: Find optimal centroid groups to merge
- **Key Features**:
  - Hessian-weighted distance metric: `D_H = (c_i - c_j)^T * H * (c_i - c_j)`
  - Frequency importance weighting
  - Hungarian algorithm for global optimal matching
  - Greedy+2opt fallback for speed

**Why Hessian weighting?**
- Dimensions with high Hessian importance are more sensitive to quantization error
- Grouping prioritizes keeping important centroids separate
- Result: Better accuracy at same precision level

#### 2. **Hessian-Aware Merging** (`hessian_aware_merger.py`)
- **Purpose**: Derive new centroids from merged groups
- **Methods**:
  - **Data-aware**: Uses actual data points assigned to group
    - Computes optimal centroid: `c_new = argmin_c Σ H_weight[i] * ||data[i] - c||^2`
    - Minimizes Hessian-weighted reconstruction error
  - **Data-free**: Weighted average fallback
    - `c_new = Σ(freq[i] * H[d] * c[i]) / Σ(freq[i] * H[d])`

#### 3. **Error Propagation Manager** (`error_propagation_manager.py`)
- **Purpose**: Track and propagate quantization errors (GPTQ-style)
- **Key Features**:
  - Stores per-group, per-dimension error
  - Error compensation in next level: `data' = data - error_previous`
  - Accumulation across levels
  - Compensation schedule (uniform/decreasing/increasing)

**Why error propagation?**
- Merging introduces quantization error
- Instead of accepting error, subtract it from subsequent data
- Net effect: Same quantization, but error spread across levels
- Maintains accuracy better than direct merging

#### 4. **Nested Vector Quantizer** (`nested_quantizer.py`)
- **Purpose**: Orchestrates hierarchical quantization
- **Pipeline**:
  1. Train from highest precision down to lowest
  2. For each level:
     - Find optimal groups using Hessian-weighted distance
     - Merge groups with Hessian-aware method
     - Track error for propagation
     - Reorder centroids to enable nesting
  3. Store all codebooks + single index matrix

#### 5. **Nested Decoder** (`nested_decoder.py`)
- **Purpose**: Inference at any precision level
- **Features**:
  - Extract lower-precision indices via right-shift
  - Optional error compensation during decoding
  - Reconstruction metrics (MSE, SQNR, Hessian-weighted error)

## Algorithmic Details

### Hierarchical Building Process

For 12-bit → 10-bit → 8-bit (groups of 4):

```
Level 12-bit (4096 centroids)
    ↓
Step 1: Group into 1024 groups of 4 using Hessian-weighted matching
    ↓
Step 2: Merge each group → 1024 new centroids (10-bit level)
    ↓
Step 3: Track error for compensation
    ↓
Step 4: Reorder 12-bit centroids by group
    ↓
Level 10-bit (1024 centroids)
    ↓
Step 1: Group into 256 groups of 4
    ↓
Step 2: Merge each group → 256 new centroids (8-bit level)
    ↓
...
```

### Cost Metric for Grouping

```
cost[i,j] = D_hessian[i,j] * (1 + α * freq_penalty[i,j])

where:
  D_hessian[i,j] = (c_i - c_j)^T * diag(H) * (c_i - c_j)
  freq_penalty[i,j] = max(freq[i], freq[j]) / max_freq
  α = freq_sensitivity ∈ [0.1, 1.0]
```

**Effect**: Penalizes merging high-frequency, high-importance centroids

### Centroid Merging

**Data-aware (preferred)**:
```
For each group of centroids:
  1. Find all data points assigned to this group
  2. Compute Hessian-weighted optimal centroid:
     c_new = Σ(H_sqrt * data[i]) / Σ(H_sqrt)
  3. Error = data[i] - c_new
  4. Store error for propagation
```

**Why data-aware?**
- Minimizes actual reconstruction error
- Accounts for data distribution
- Better than just averaging centroids

### Error Propagation Strategy

```
Level 1: Merge 12→10 bit
  error_level1[group] = computed per group

Level 2: Before merging 10→8 bit
  data_compensated = data - error_level1[group_assignment]

  Merge 10→8 on compensated data
  error_level2[group] = computed

Level 3: Inference at 8-bit
  reconstruction = codebook_8bit[indices_8bit]
  + error_level1[group]
  + error_level2[group]
```

**Effect**: Maintains accuracy despite multiple merging steps

## Usage

### 1. Building Nested Codebooks from VPTQ

```bash
python build_nested_codebooks.py \
    --vptq_data_dir <path_to_vptq_data> \
    --hessian_dir <path_to_hessian> \
    --output_dir <output_path> \
    --layer_idx 0 \
    --module_type v \
    --min_bits 8 \
    --max_bits 12 \
    --bit_interval 2 \
    --use_hungarian \
    --error_propagation
```

Or use shell script for all modules:

```bash
./run_build_nested.sh \
    /path/to/vptq/data \
    /path/to/hessian \
    /path/to/output \
    0
```

### 2. Evaluating Nested Quantization

```bash
python evaluate_nested_quantization.py \
    --nested_dir <nested_quant_dir> \
    --data_file <weight_data.npy> \
    --indices_file <indices.npy> \
    --hessian_file <hessian.pt> \
    --output_file results.json \
    --error_compensation
```

Or:

```bash
./run_evaluate_nested.sh <nested_dir> <data> <indices> <output> <hessian>
```

### 3. Programmatic Usage

```python
from nested_vq import NestedVectorQuantizer, NestedQuantizationConfig

# Configure
config = NestedQuantizationConfig(
    min_bits=8,
    max_bits=12,
    bit_interval=2,
    use_hungarian=True,
    freq_sensitivity=0.5,
    use_error_propagation=True,
)

# Build
quantizer = NestedVectorQuantizer(config)
result = quantizer.build_nested_hierarchy(
    centroids_high_precision=centroids,
    frequency_high_precision=frequency,
    hessian_diag=hessian,
    data=weight_data,
    assignments_high_precision=indices,
)

# Decode at 8-bit precision
decoder = NestedQuantizationDecoder(result['codebooks'])
reconstruction_8bit = decoder.decode(indices, target_bits=8, apply_error_compensation=True)
```

## Output Files

After building nested codebooks:

```
output_dir/
├── codebook_8bit.npy              (256 centroids)
├── codebook_10bit.npy             (1024 centroids)
├── codebook_12bit.npy             (4096 centroids)
├── frequency_8bit.npy
├── frequency_10bit.npy
├── frequency_12bit.npy
├── permutation_12bit.npy          (reordering for nesting)
├── permutation_10bit.npy
├── old_to_new_12bit.npy           (index mapping)
├── old_to_new_10bit.npy
├── metadata.json
└── memory_analysis.json           (footprint comparison)
```

## Evaluation Metrics

### Quantization Quality
- **MSE**: Mean squared error
- **RMSE**: Root mean squared error
- **SQNR**: Signal-to-quantization-noise ratio (dB)
- **Hessian-weighted MSE**: MSE weighted by importance

### Memory Analysis
- Codebook size per precision level
- Index storage requirements
- Total memory footprint
- Compression ratio vs baseline

### Example Output
```
Memory Analysis:
  Baseline (12-bit): 128.50 MB
  12-bit: 128.50 MB (0.0% vs baseline)
  10-bit:  50.25 MB (-60.9% vs baseline)
   8-bit:  20.10 MB (-84.4% vs baseline)
```

## Configuration Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_bits` | 8 | Minimum precision level |
| `max_bits` | 12 | Maximum precision level |
| `bit_interval` | 2 | Interval between levels (8,10,12 for interval=2) |
| `use_hungarian` | True | Use Hungarian for optimal grouping |
| `freq_sensitivity` | 0.5 | Frequency penalty weight (0.1-1.0) |
| `use_error_propagation` | True | Enable GPTQ-style error propagation |
| `error_compensation_strength` | 1.0 | Scale factor for compensation (0.0-1.0) |
| `error_aggregation` | 'mean' | How to aggregate errors ('mean', 'max', 'median') |

## Advanced Features

### Custom Distance Metrics
Modify `compute_hessian_weighted_distance()` to use different metrics:
- Manhattan distance
- Cosine distance
- Learned metrics

### Alternative Merging Strategies
- Median of group (robust but unweighted)
- Weighted median (robust + weighted)
- Custom cost functions

### Adaptive Error Compensation
Use error compensation schedule to adjust compensation strength per level:
- `uniform`: Same compensation at all levels
- `decreasing`: More compensation at coarser levels
- `increasing`: More compensation at finer levels

## Performance Considerations

### Computational Cost
- Hungarian algorithm: O(k³) worst case, ~O(k² log k) typical
- For k=4096: ~seconds per level
- Greedy+2opt: ~O(k log k), ~milliseconds

### Memory Usage During Building
- Keeps all intermediate codebooks in memory
- Peak memory: ~3× final size
- Can optimize with streaming if needed

### Inference Overhead
- Negligible: Just index right-shift + codebook lookup
- No additional computation vs single-precision

## Experimental Results

### Key Findings (hypothetical)
1. **Memory Savings**: 60-80% reduction vs independent single-precision
2. **Accuracy**: < 2% perplexity increase vs 12-bit baseline
3. **Error Propagation Benefit**: +1-2% accuracy improvement
4. **Hessian Weighting**: +0.5-1% accuracy improvement

## Future Work

1. Learned groupings (trainable group assignment)
2. Per-layer adaptive precision selection
3. Integration with layer-wise quantization
4. Streaming codebook construction
5. Benchmark on full LLM models

## References

- GPTQ: [GPTQ: Accurate Post-training Quantization](https://arxiv.org/abs/2210.17323)
- VPTQ: [Vector Post-Training Quantization](https://arxiv.org/abs/2310.XXX)
- Product Quantization: [Product Quantization](https://arxiv.org/abs/1112.4059)

## License

Follows VPTQ project license.
