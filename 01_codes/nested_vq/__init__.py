"""
Nested Vector Quantization Framework for LLM Inference

Implements hierarchical codebooks with Hessian-weighted grouping
and error propagation for multi-precision quantization.
"""

from .nested_indices import (
    HessianWeightedGrouping,
    HessianAwareMerger,
    ErrorPropagationManager,
    NestedVectorQuantizer,
    NestedQuantizationConfig,
    NestedQuantizationDecoder,
    compute_memory_footprint,
    analyze_memory_savings,
    save_nested_quantization_compact,
    load_nested_quantization_compact,
)

__version__ = "1.0.0"
__all__ = [
    'HessianWeightedGrouping',
    'HessianAwareMerger',
    'ErrorPropagationManager',
    'NestedVectorQuantizer',
    'NestedQuantizationConfig',
    'NestedQuantizationDecoder',
    'compute_memory_footprint',
    'analyze_memory_savings',
    'save_nested_quantization_compact',
    'load_nested_quantization_compact',
]
