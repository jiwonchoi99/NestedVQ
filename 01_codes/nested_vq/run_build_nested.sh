#!/bin/bash

# Build Nested Codebooks from VPTQ Quantization
#
# Usage:
#   ./run_build_nested.sh <vptq_data_dir> <hessian_dir> <output_dir> <layer_idx>

set -e

# Configuration
VPTQ_DATA_DIR="${1:-.}"
HESSIAN_DIR="${2:-.}"
OUTPUT_DIR="${3:-.}"
LAYER_IDX="${4:-0}"

# Module types to process
MODULE_TYPES=("v" "k" "q" "o" "up" "down" "gate")

# Bit precision configuration
MIN_BITS=8
MAX_BITS=12
BIT_INTERVAL=2

echo "=============================================="
echo "Building Nested Codebooks from VPTQ"
echo "=============================================="
echo "VPTQ Data Dir: $VPTQ_DATA_DIR"
echo "Hessian Dir: $HESSIAN_DIR"
echo "Output Dir: $OUTPUT_DIR"
echo "Layer Index: $LAYER_IDX"
echo "Bit Precision: $MIN_BITS-$MAX_BITS (interval $BIT_INTERVAL)"
echo ""

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Process each module type
for module_type in "${MODULE_TYPES[@]}"; do
    echo "=========================================="
    echo "Processing: Layer $LAYER_IDX, Module: $module_type"
    echo "=========================================="

    MODULE_OUTPUT_DIR="$OUTPUT_DIR/layer_${LAYER_IDX}_${module_type}"
    mkdir -p "$MODULE_OUTPUT_DIR"

    python build_nested_codebooks.py \
        --vptq_data_dir "$VPTQ_DATA_DIR" \
        --hessian_dir "$HESSIAN_DIR" \
        --output_dir "$MODULE_OUTPUT_DIR" \
        --layer_idx "$LAYER_IDX" \
        --module_type "$module_type" \
        --min_bits "$MIN_BITS" \
        --max_bits "$MAX_BITS" \
        --bit_interval "$BIT_INTERVAL" \
        --use_hungarian \
        --error_propagation \
        --verbose

    if [ $? -eq 0 ]; then
        echo "✓ $module_type completed successfully"
    else
        echo "✗ $module_type failed"
        exit 1
    fi

    echo ""
done

echo "=============================================="
echo "All modules completed!"
echo "Results saved to: $OUTPUT_DIR"
echo "=============================================="
