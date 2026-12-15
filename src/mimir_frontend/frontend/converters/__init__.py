"""Domain-organized FX node converters and target registration hooks."""

from .creation import register_creation
from .nn import register_nn
from .pointwise import register_pointwise
from .reduction import register_reduction
from .view_index import register_view_index

REGISTER_ALL = (
    register_pointwise,
    register_reduction,
    register_nn,
    register_view_index,
    register_creation,
)

__all__ = [
    "REGISTER_ALL",
    "register_creation",
    "register_nn",
    "register_pointwise",
    "register_reduction",
    "register_view_index",
]
