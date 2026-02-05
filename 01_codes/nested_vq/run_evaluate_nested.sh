#!/bin/bash

# Evaluate Nested Quantization
#
# Usage:
#   ./run_evaluate_nested.sh <nested_dir> <data_file> <indices_file> <output_file>

set -e

NESTED_DIR="${1:-.}"
DATA_FILE="${2:-.}"
INDICES_FILE="${3:-.}"
OUTPUT_FILE="${4:-evaluation_results.json}"
HESSIAN_FILE="${5:-.}"

echo "=============================================="
echo "Evaluating Nested Quantization"
echo "=============================================="
echo "Nested Dir: $NESTED_DIR"
echo "Data File: $DATA_FILE"
echo "Indices File: $INDICES_FILE"
echo "Output File: $OUTPUT_FILE"
echo "Hessian File: $HESSIAN_FILE"
echo ""

python evaluate_nested_quantization.py \
    --nested_dir "$NESTED_DIR" \
    --data_file "$DATA_FILE" \
    --indices_file "$INDICES_FILE" \
    --output_file "$OUTPUT_FILE" \
    --hessian_file "$HESSIAN_FILE" \
    --error_compensation \
    --num_samples -1

if [ $? -eq 0 ]; then
    echo "✓ Evaluation completed successfully"
    echo "Results saved to: $OUTPUT_FILE"
else
    echo "✗ Evaluation failed"
    exit 1
fi
