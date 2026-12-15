"""PyTorch FX frontend and `torch.compile` backend for MimIR."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .backend import mimir_backend
    from .decomposition import DecompositionPolicy
    from .frontend import FXGraphTranslator
    from .io import ExportSpec, export, model_to_mimir
    from .ops import OperatorLibrary

__all__ = [
    "DecompositionPolicy",
    "ExportSpec",
    "FXGraphTranslator",
    "OperatorLibrary",
    "export",
    "mimir_backend",
    "model_to_mimir",
]

_LAZY_EXPORTS = {
    "DecompositionPolicy": (".decomposition", "DecompositionPolicy"),
    "ExportSpec": (".io", "ExportSpec"),
    "FXGraphTranslator": (".frontend", "FXGraphTranslator"),
    "OperatorLibrary": (".ops", "OperatorLibrary"),
    "export": (".io", "export"),
    "mimir_backend": (".backend", "mimir_backend"),
    "model_to_mimir": (".io", "model_to_mimir"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name, __package__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
