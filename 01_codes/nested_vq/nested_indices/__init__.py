"""
Nested Vector Quantization with Hessian-Weighted Grouping and Error Propagation
"""

from .hessian_weighted_grouping import HessianWeightedGrouping
from .hessian_aware_merger import HessianAwareMerger
from .error_propagation_manager import ErrorPropagationManager
from .nested_quantizer import NestedVectorQuantizer, NestedQuantizationConfig
from .nested_decoder import NestedQuantizationDecoder
from .compression_utils import (
    compute_memory_footprint,
    analyze_memory_savings,
    save_nested_quantization_compact,
    load_nested_quantization_compact,
)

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
