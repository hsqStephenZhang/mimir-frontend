"""Declarative FX target-to-converter dispatch table."""

from __future__ import annotations

from collections.abc import Callable

from torch import fx

from .converters import REGISTER_ALL

NodeConverter = Callable[[fx.Node], object]


class TargetRegistry:
    """Collects PyTorch callables, method names, and ATen overload keys for FX dispatch."""

    def __init__(self) -> None:
        self.entries: dict[str | Callable, NodeConverter] = {}

    def bind(self, converter: NodeConverter, *targets: str | Callable | None) -> None:
        """Bind `converter` to every non-`None` target key in `targets`."""
        for target in targets:
            if target is not None:
                self.entries[target] = converter


def build_convert_map(translator) -> dict[str | Callable, NodeConverter]:
    """Build the complete FX target dispatch map for `translator`."""
    registry = TargetRegistry()
    for register_fn in REGISTER_ALL:
        register_fn(registry, translator)
    return registry.entries
