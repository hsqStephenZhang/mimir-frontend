"""MimIR IR primitives: types, symbolic shapes, scalar expressions, and pipelines."""

from . import expr
from .pipeline import (
    EXEC_PLUGINS,
    get_high_level_phase,
    install_execution_compile_phase,
    make_driver,
)
from .shapes import (
    ReduceShapeSpec,
    Shape,
    ShapeEnv,
    ShapeRules,
    is_sym_placeholder,
    placeholder_value,
    shape_from_meta_value,
    shape_to_mimir_dims,
    symbol_dim,
    symbol_names,
    tensor_type_from_shape,
)
from .types import (
    bool_type,
    element_type_for_dtype,
    f32_type,
    f64_type,
    i64_type,
    lit_i64,
    lit_nat,
    tensor_type,
    tensor_type_parts,
)

__all__ = [
    "EXEC_PLUGINS",
    "ReduceShapeSpec",
    "Shape",
    "ShapeEnv",
    "ShapeRules",
    "bool_type",
    "element_type_for_dtype",
    "expr",
    "f32_type",
    "f64_type",
    "get_high_level_phase",
    "i64_type",
    "install_execution_compile_phase",
    "is_sym_placeholder",
    "lit_i64",
    "lit_nat",
    "make_driver",
    "placeholder_value",
    "shape_from_meta_value",
    "shape_to_mimir_dims",
    "symbol_dim",
    "symbol_names",
    "tensor_type",
    "tensor_type_from_shape",
    "tensor_type_parts",
]
